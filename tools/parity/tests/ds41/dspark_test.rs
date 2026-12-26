use tessera_graph::{DimName, Graph, Op, Parts, PathSeg, Placement, Stage, verify};
use tessera_graph_passes::MoeShard;
use tessera_interp::{Store, Tensor, run, run_kept, run_parts};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, Wants, lower, lower_upto};
use tessera_models::dflash_shard;
use tessera_models::ds41::dspark::{Config, stepper, stepper_host_embed};
use tessera_models::ds41::{Config as TargetCfg, Moe, RotatedMoe};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;

fn fill_weights(g: &Graph, cfg: &Config) -> Vec<Tensor> {
    let [pc, ps] = cfg.plain_rope();
    let dims = cfg.dims();
    let eval = |e: &tessera_graph::DimExpr| -> usize {
        e.value(&dims, &|n| {
            dims.iter().find(|d| d.name == n).map(|d| d.size.max())
        })
        .unwrap() as usize
    };
    g.weights
        .iter()
        .enumerate()
        .map(|(wi, w)| {
            let sh: Vec<usize> = w.ty.shape.0.iter().map(eval).collect();
            let n: usize = sh.iter().product();
            let name = PathSeg::dotted(&w.path);
            let data = match name.as_str() {
                "plain_cos" => pc.clone(),
                "plain_sin" => ps.clone(),
                "confidence_head.bias" => vec![0.0f32; n],
                _ if name.ends_with("_norm") || name == "norm" => vec![1.0f32; n],
                _ if name.ends_with(".scale") => vec![0.1f32; n],
                _ => (0..n)
                    .map(|i| {
                        let mut x = (i as u32).wrapping_mul(0x9e37_79b9)
                            ^ (wi as u32).wrapping_mul(0x85eb_ca6b)
                            ^ 0xc2b2_ae35;
                        x ^= x >> 16;
                        x = x.wrapping_mul(0x7feb_352d);
                        x ^= x >> 15;
                        ((x & 0xffff) as f32 / 32768.0 - 1.0) * 0.25
                    })
                    .collect(),
            };
            Tensor::f32(sh, data)
        })
        .collect()
}

fn check_out(want: &[Tensor], got: &[Tensor], tol: f32, tag: &str) {
    assert_eq!(
        want[0].indices().unwrap(),
        got[0].indices().unwrap(),
        "{tag}"
    );
    for (idx, label) in [(1, "conf"), (2, "logits")] {
        let e = want[idx]
            .floats()
            .unwrap()
            .iter()
            .zip(got[idx].floats().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(e < tol, "{tag} {label}={e}");
    }
}

fn assert_sharded(g: &Graph, names: &[&str], replicated: bool) {
    for &must in names {
        let wt = g
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == must)
            .unwrap();
        assert_eq!(
            matches!(wt.ty.placement, Placement::Replicated),
            replicated,
            "{must}"
        );
    }
}

#[test]
fn dspark_shard_and_parity() {
    let tcfg = TargetCfg::ds41_small();
    let parts = Parts::even(4);
    for shortlist in [0u64, 16u64, 256] {
        let mut cfg = Config::small(&tcfg);
        cfg.markov_shortlist = shortlist;
        let g = stepper::<Moe>(&cfg);
        verify(&g).unwrap();
        verify(&stepper_host_embed::<Moe>(&cfg)).unwrap();
        verify(&stepper::<RotatedMoe>(&cfg)).unwrap();

        let sh = dflash_shard::shard(&g, &parts, &|_, _, _, _| true).unwrap();
        verify(&sh.graph).unwrap();
        assert_sharded(
            &sh.graph,
            &[
                "fc",
                "head",
                "layers.0.attn.wq_b",
                "layers.0.attn.attn_sink",
                "layers.0.attn.wo_a",
                "layers.0.attn.wo_b",
                "layers.0.ffn.gate",
                "layers.0.ffn.shared.gate",
            ],
            false,
        );
        assert_sharded(
            &sh.graph,
            &["markov_head.markov_w2"],
            shortlist > 0 && shortlist < cfg.stack.vocab,
        );

        let ws = fill_weights(&g, &cfg);
        let (blk, tap_w, ctx_len, picks) =
            (cfg.block_size as usize, cfg.tap_width() as usize, 4, 2);
        let taps_data: Vec<f32> = (0..ctx_len * tap_w)
            .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let blk_toks = vec![
            5u32,
            cfg.noise_token,
            cfg.noise_token,
            12,
            cfg.noise_token,
            cfg.noise_token,
        ];
        let (blk_pos, blk_slots) = (vec![2u32, 3, 4, 2, 3, 4], vec![0u32, 0, 0, 1, 1, 1]);
        let att_pos = vec![4u32; picks * blk];
        let kv_pos = vec![0u32, 1, 0, 1, 2, 3, 4, 2, 3, 4];
        let kv_slots = vec![0u32, 0, 1, 1, 0, 0, 0, 1, 1, 1];
        let ins = [
            Tensor::u32(vec![picks * blk], blk_toks.clone()),
            Tensor::u32(vec![picks * blk], blk_pos.clone()),
            Tensor::u32(vec![picks * blk], blk_slots.clone()),
            Tensor::u32(vec![picks * blk], att_pos.clone()),
            Tensor::f32(vec![ctx_len, tap_w], taps_data.clone()),
            Tensor::u32(vec![ctx_len + picks * blk], kv_pos),
            Tensor::u32(vec![ctx_len + picks * blk], kv_slots),
        ];
        let want = run_kept(&g, &ws, &mut Store::default(), 0, &ins).unwrap();
        let got4 = run_parts(&sh.graph, &ws, 0, &ins, &parts).unwrap();
        check_out(&want, &got4, 1e-4, "tp4");

        if shortlist == 16 {
            let ctx_in = [
                Tensor::f32(vec![ctx_len, tap_w], taps_data),
                Tensor::u32(vec![ctx_len], vec![0, 1, 0, 1]),
                Tensor::u32(vec![ctx_len], vec![0, 0, 1, 1]),
            ];
            let q_in = [
                Tensor::u32(vec![picks * blk], blk_toks),
                Tensor::u32(vec![picks * blk], blk_pos.clone()),
                Tensor::u32(vec![picks * blk], blk_slots.clone()),
                Tensor::u32(vec![picks * blk], att_pos),
                Tensor::u32(vec![picks * blk], blk_pos),
                Tensor::u32(vec![picks * blk], blk_slots),
            ];
            for s in runs() {
                let dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
                let sizes = [
                    (DimName::Seqs, cfg.stack.max_seqs),
                    (DimName::Context, cfg.stack.max_context),
                    (DimName::Rows, ctx_len as u64),
                    (DimName::Segments, picks as u64),
                    (DimName::Picks, picks as u64),
                ];
                let plan0 = lower(&g, 0, &sizes, &dev).unwrap();
                let load_r = || {
                    let mut r: Box<dyn Run> = open(plan0.clone(), &s).unwrap();
                    for (i, t) in ws.iter().enumerate() {
                        r.load(i as u32, t.view()).unwrap();
                    }
                    r
                };
                let mut r0 = load_r();
                let v0: Vec<_> = ins.iter().map(Tensor::view).collect();
                check_out(&want, &r0.run(&v0).unwrap(), 1e-3, s.backend.name());
                let mut rs = load_r();
                rs.replan(&lower_upto(&g, 2, Wants::NONE, &sizes, &[], &dev).unwrap())
                    .unwrap();
                let cv: Vec<_> = ctx_in.iter().map(Tensor::view).collect();
                rs.run(&cv).unwrap();
                rs.replan(&lower(&g, 1, &sizes, &dev).unwrap()).unwrap();
                let qv: Vec<_> = q_in.iter().map(Tensor::view).collect();
                check_out(&want, &rs.run(&qv).unwrap(), 1e-3, "split");
            }
        }
    }

    // Released 3-layer DS4.1-Flash MTP graph traces and shards to TP=4.
    let fg = stepper_host_embed::<Moe>(&Config::ds41_flash(4, 256));
    verify(&fg).unwrap();
    let fsh = dflash_shard::shard(&fg, &parts, &|_, _, _, _| true).unwrap();
    verify(&fsh.graph).unwrap();
    assert_sharded(
        &fsh.graph,
        &["fc", "head", "layers.2.attn.wo_b", "layers.2.ffn.gate"],
        false,
    );
    assert_sharded(&fsh.graph, &["markov_head.markov_w2"], false);
}

fn shift_inputs(cfg: &Config, blk: usize, with_ctx: bool) -> Vec<Tensor> {
    let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let (picks, tw) = (2usize, cfg.tap_width() as usize);
    let ctx = if with_ctx { 2 } else { 0 };
    let mut toks = vec![cfg.noise_token; picks * blk];
    (toks[0], toks[blk]) = (5, 11);
    let (mut bp, mut bs, mut kp, mut ks) = (vec![], vec![], vec![], vec![]);
    for s in 0..picks as u32 {
        kp.extend(0..ctx as u32);
        ks.extend(vec![s; ctx]);
        bp.extend(ctx as u32..(ctx + blk) as u32);
        bs.extend(vec![s; blk]);
    }
    kp.extend(&bp);
    ks.extend(&bs);
    let att = vec![(ctx + blk - 1) as u32; picks * blk];
    let mut x = vec![u(toks), u(bp), u(bs), u(att)];
    if with_ctx {
        let t: Vec<f32> = (0..picks * ctx * tw)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.05)
            .collect();
        x.push(Tensor::f32(vec![picks * ctx, tw], t));
    }
    x.extend([u(kp), u(ks)]);
    x
}

fn check_shift_run(cfg: &Config, g0: &Graph, g1: &Graph, sh: &Graph, parts: &Parts) {
    let mut ws1 = fill_weights(g1, cfg);
    let w0: Vec<_> = g0
        .weights
        .iter()
        .map(|w| ws1[g1.weights.iter().position(|x| x.path == w.path).unwrap()].clone())
        .collect();
    let set_bias = |ws: &mut [Tensor], b: &[f32]| {
        for (w, t) in g1.weights.iter().zip(ws.iter_mut()) {
            let n = PathSeg::dotted(&w.path);
            if n == "markov_head.w2_bias" || n == "markov_head.w2_bias_rep" {
                *t = Tensor::f32(t.shape.clone(), b.to_vec());
            }
        }
    };
    let entries = [(0, 3, true), (1, 3, false), (3, 5, true), (4, 5, false)];
    set_bias(&mut ws1, &vec![0.0; cfg.stack.vocab as usize]);
    for (e, blk, ctx) in entries {
        let x = shift_inputs(cfg, blk, ctx);
        let (a, b) = (run(g0, &w0, e, &x).unwrap(), run(g1, &ws1, e, &x).unwrap());
        check_out(&a, &b, 1e-5, "zero-bias");
    }
    let bias: Vec<f32> = (0..cfg.stack.vocab as usize)
        .map(|i| if i % 2 == 0 { 5.0 } else { -5.0 })
        .collect();
    set_bias(&mut ws1, &bias);
    let mut changed = false;
    for (e, blk, ctx) in entries {
        let x = shift_inputs(cfg, blk, ctx);
        let (a, b) = (run(g0, &w0, e, &x).unwrap(), run(g1, &ws1, e, &x).unwrap());
        let tp2 = run_parts(sh, &ws1, e, &x, parts).unwrap();
        check_out(&b, &tp2, 1e-4, "shift-tp2");
        if a[0].indices().unwrap() == b[0].indices().unwrap() {
            let d = a[2]
                .floats()
                .unwrap()
                .iter()
                .zip(b[2].floats().unwrap())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(d < 1e-4, "logits diff={d}");
        } else {
            changed = true;
        }
    }
    assert!(changed, "nonzero shift bias must alter screening");
}

#[test]
fn dspark_shift_parity() {
    let mut cfg = Config::small(&TargetCfg::ds41_small());
    (cfg.stack.ffn, cfg.markov_shortlist, cfg.markov_shift) = (512, 16, true);
    cfg.wide_block_size = Some(5);
    let mut c0 = cfg.clone();
    c0.markov_shift = false;
    let (g0, g1) = (stepper::<Moe>(&c0), stepper::<Moe>(&cfg));
    verify(&g0).unwrap();
    verify(&g1).unwrap();
    let parts = Parts::even(2);
    let sh = dflash_shard::shard_with(&g1, &parts, &|_, _, _, _| true, MoeShard::Tp, 0).unwrap();
    verify(&sh.graph).unwrap();
    let pl = |name: &str| {
        sh.graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap()
            .ty
            .placement
    };
    assert_eq!(pl("layers.0.ffn.gate"), Placement::split(1));
    assert_eq!(pl("layers.0.ffn.down"), Placement::split(2));
    assert_eq!(pl("markov_head.w2_bias"), Placement::split(0));
    assert_eq!(pl("markov_head.w2_bias_rep"), Placement::Replicated);
    assert!(sh.graph.nodes.iter().any(|n| {
        matches!(&n.op, Op::Row(r) if r.0 == [Stage::AllGather]) && n.ty.shape.0.len() == 3
    }));
    check_shift_run(&cfg, &g0, &g1, &sh.graph, &parts);
}
