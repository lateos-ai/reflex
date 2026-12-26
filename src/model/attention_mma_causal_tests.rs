//! The causal tensor-core prefill attention kernels (`kernels_cuda/attention_mma.cuh`,
//! `CausalMmaKernels`) against an f64 host reference on random Q/K/V. The tests cover
//! head dims 64 and 128, GQA groups 1-12 (including the padded 3/6/7), odd row counts
//! and tile edges, resumed prefills and sliding windows, and both cache types, which
//! must agree bit for bit. Then a whole long-prompt prefill with tensor cores against
//! the f32 tiled kernel, and crossover timings. `#[ignore]`d: they need a GPU and a
//! dense model (`REFLEX_TEST_GGUF`, e.g. Qwen3-0.6B); the kernel tests only use its
//! kernels.

use super::*;
use crate::gguf::GgufFile;
use cudarc::driver::CudaDevice;
use rand::{Rng, SeedableRng};

fn load_test_model(weights: WeightsDtype) -> Model {
    let path = std::env::var("REFLEX_TEST_GGUF").expect("set REFLEX_TEST_GGUF to a dense GGUF");
    let file = GgufFile::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let device = CudaDevice::new(0).expect("failed to init CUDA device 0");
    let opts = LoadOptions {
        weights,
        lora_adapter: None,
    };
    Model::load_with_options(device, &file, &opts).expect("failed to load model")
}

/// f32 -> f16 -> f32 as the kernels round: nearest even, saturating at +-65504.
fn round_f16(x: f32) -> f32 {
    half::f16::from_f32(x.clamp(-65504.0, 65504.0)).to_f32()
}

struct Case {
    rows: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    window: usize,
}

/// Causal attention in f64 on the host, attention_online's layout and masking.
fn host_attention(c: &Case, q: &[f32], k: &[f32], v: &[f32], scale: f32) -> Vec<f32> {
    let (d, nqh, nkv) = (c.head_dim, c.num_q_heads, c.num_kv_heads);
    let g = nqh / nkv;
    let mut out = vec![0.0f32; c.rows * nqh * d];
    let mut w = Vec::new();
    for r in 0..c.rows {
        let qpos = c.start_pos + r;
        let lo = if c.window != 0 && qpos + 1 > c.window {
            qpos + 1 - c.window
        } else {
            0
        };
        for h in 0..nqh {
            let kvh = h / g;
            let qv = &q[(r * nqh + h) * d..][..d];
            w.clear();
            let mut mx = f64::NEG_INFINITY;
            for j in lo..=qpos {
                let kv = &k[(j * nkv + kvh) * d..][..d];
                let s: f64 = qv.iter().zip(kv).map(|(&a, &b)| a as f64 * b as f64).sum();
                let s = s * scale as f64;
                mx = mx.max(s);
                w.push(s);
            }
            let mut sum = 0.0f64;
            for s in w.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let mut acc = vec![0.0f64; d];
            for (i, j) in (lo..=qpos).enumerate() {
                let vv = &v[(j * nkv + kvh) * d..][..d];
                let p = w[i] / sum;
                for (x, &y) in acc.iter_mut().zip(vv) {
                    *x += p * y as f64;
                }
            }
            for (o, a) in out[(r * nqh + h) * d..][..d].iter_mut().zip(&acc) {
                *o = *a as f32;
            }
        }
    }
    out
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let norm: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
}

fn shape_of(c: &Case, scale: f32) -> OnlineAttnShape {
    let kv_stride = c.num_kv_heads * c.head_dim;
    OnlineAttnShape {
        rows: c.rows,
        start_pos: c.start_pos,
        num_q_heads: c.num_q_heads,
        group_size: c.num_q_heads / c.num_kv_heads,
        qk_dim: c.head_dim,
        v_dim: c.head_dim,
        k_pos_stride: kv_stride,
        k_head_stride: c.head_dim,
        v_pos_stride: kv_stride,
        v_head_stride: c.head_dim,
        scale,
        window: c.window,
    }
}

#[test]
#[ignore]
fn causal_mma_attention_matches_host_reference() {
    let model = load_test_model(WeightsDtype::DEFAULT);
    let dev = &model.device;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xc3a7);
    let case = |rows, start_pos, num_q_heads, num_kv_heads, head_dim, window| Case {
        rows,
        start_pos,
        num_q_heads,
        num_kv_heads,
        head_dim,
        window,
    };
    let cases = [
        // Qwen3-0.6B (group 2): tile edges of BC = 32 and of its 32 rows per block.
        case(31, 0, 16, 8, 128, 0),
        case(32, 0, 16, 8, 128, 0),
        case(33, 0, 16, 8, 128, 0),
        case(65, 0, 16, 8, 128, 0),
        case(530, 0, 16, 8, 128, 0),
        // Groups 1, 4 (Mistral, Llama 3 8B), 8 (TinyLlama) and 12 (Kolibri-1).
        case(127, 0, 8, 8, 128, 0),
        case(301, 0, 32, 8, 128, 0),
        case(200, 0, 32, 4, 64, 0),
        case(150, 0, 48, 4, 128, 0),
        // Padded groups: Qwen2.5-1.5B (6), Granite 4.0-H (3), Qwen2.5-7B (7), and
        // Qwen2.5-0.5B (7) at d 64.
        case(257, 0, 12, 2, 128, 0),
        case(200, 0, 12, 4, 128, 0),
        case(150, 0, 28, 4, 128, 0),
        case(333, 0, 14, 2, 64, 0),
        // The smallest shapes, and a long one.
        case(2, 0, 16, 8, 128, 0),
        case(17, 0, 32, 4, 64, 0),
        case(1000, 0, 8, 2, 128, 0),
        // Resumed prefills (a pinned prefix or an imported cache), including the
        // short ones only this kernel takes below the tiled rule.
        case(41, 1489, 16, 8, 128, 0),
        case(17, 1489, 16, 8, 128, 0),
        case(2, 1500, 16, 8, 128, 0),
        case(5, 5, 16, 8, 128, 0),
        case(64, 64, 32, 8, 128, 0),
        case(9, 600, 12, 2, 128, 0),
        case(3, 700, 14, 2, 64, 0),
        case(63, 1000, 32, 4, 64, 0),
        // Sliding windows: below, at and above a tile, a Kolibri-1-sized one, fresh
        // and resumed, and a window larger than the whole context.
        case(200, 0, 16, 8, 128, 16),
        case(200, 0, 32, 4, 64, 64),
        case(129, 300, 32, 8, 128, 96),
        case(7, 900, 32, 8, 128, 96),
        case(700, 0, 48, 4, 128, 513),
        case(40, 600, 48, 4, 128, 513),
        case(100, 0, 16, 8, 128, 5000),
    ];
    let mut worst = (0.0f64, 0.0f64);
    for c in cases {
        let kv_len = c.start_pos + c.rows;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mut gen =
            |n: usize, amp: f32| -> Vec<f32> { (0..n).map(|_| rng.gen_range(-amp..amp)).collect() };
        let q = gen(c.rows * c.num_q_heads * c.head_dim, 2.0);
        let k = gen(kv_len * c.num_kv_heads * c.head_dim, 2.0);
        let v = gen(kv_len * c.num_kv_heads * c.head_dim, 1.0);
        let label = format!(
            "rows={} start={} heads={}/{} d={} window={}",
            c.rows, c.start_pos, c.num_q_heads, c.num_kv_heads, c.head_dim, c.window
        );
        let shape = shape_of(&c, scale);
        assert!(
            attn_tiled_fits(&shape),
            "{label}: shape should be supported"
        );
        assert!(
            model.attn_mma.usable(dev, &shape),
            "{label}: kernel unusable"
        );

        let q_d = dev.htod_sync_copy(&q).unwrap();
        let (k_d, v_d) = (
            dev.htod_sync_copy(&k).unwrap(),
            dev.htod_sync_copy(&v).unwrap(),
        );
        let to16 = |x: &[f32]| -> Vec<half::f16> {
            x.iter()
                .map(|&a| half::f16::from_f32(a.clamp(-65504.0, 65504.0)))
                .collect()
        };
        let (k16_d, v16_d) = (
            dev.htod_sync_copy(&to16(&k)).unwrap(),
            dev.htod_sync_copy(&to16(&v)).unwrap(),
        );
        let run = |f16_cache: bool| -> Vec<f32> {
            let (kv, vv) = if f16_cache {
                (KvView::F16(k16_d.slice(..)), KvView::F16(v16_d.slice(..)))
            } else {
                (KvView::F32(k_d.slice(..)), KvView::F32(v_d.slice(..)))
            };
            let out = model
                .attention_mma_causal(&q_d, &kv, &vv, &shape)
                .unwrap_or_else(|e| panic!("{label}: launch: {e}"));
            dev.dtoh_sync_copy(&out).unwrap()
        };
        let copy = run(false);
        let f16 = run(true);
        assert!(
            copy.iter().all(|x| x.is_finite()),
            "{label}: non-finite output"
        );
        assert!(
            copy.iter()
                .zip(&f16)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{label}: f32 and f16 caches differ"
        );

        let r = |x: &[f32]| -> Vec<f32> { x.iter().map(|&a| round_f16(a)).collect() };
        let ref_rounded = host_attention(&c, &r(&q), &r(&k), &r(&v), scale);
        let ref_raw = host_attention(&c, &q, &k, &v, scale);
        let (e_rounded, e_raw) = (rel_l2(&copy, &ref_rounded), rel_l2(&copy, &ref_raw));
        eprintln!("{label}: rel L2 {e_rounded:.2e} (f16 inputs), {e_raw:.2e} (f32 inputs)");
        assert!(
            e_rounded < 5e-4,
            "{label}: rel L2 {e_rounded:e} vs rounded reference"
        );
        assert!(e_raw < 1e-3, "{label}: rel L2 {e_raw:e} vs raw reference");
        worst = (worst.0.max(e_rounded), worst.1.max(e_raw));
    }
    eprintln!(
        "worst rel L2: {:.2e} (f16 inputs), {:.2e} (f32 inputs)",
        worst.0, worst.1
    );
}

/// A whole prefill of a prompt above `ATTN_TILED_MIN_ROWS` with f16 weights, tensor
/// cores against the f32 tiled kernel: the first token's logits agree closely and the
/// greedy ids match. Also checks that a short prompt doesn't load the module and that
/// f32 weights never do.
#[test]
#[ignore]
fn causal_mma_prefill_matches_tiled_end_to_end() {
    let readme = std::fs::read_to_string("README.md").expect("read README.md");
    let prompt: String = readme.chars().take(3000).collect();
    let run = |model: &Model, on: bool| {
        model.attn_mma.set_enabled(on);
        let mut logits = Vec::new();
        let (ids, _) = model
            .generate(
                &prompt,
                8,
                None,
                &SamplingParams::default(),
                |l| logits = l.to_vec(),
                |_, _| {},
            )
            .expect("generate");
        (ids, logits)
    };
    {
        let model = load_test_model(WeightsDtype::F16);
        let rows = model.encoded_prompt_len(&prompt).unwrap();
        assert!(
            rows >= 4 * ATTN_TILED_MIN_ROWS,
            "prompt too short: {rows} tokens"
        );
        let head_dim = model.cfg.head_dim;
        model
            .generate("Hi", 2, None, &SamplingParams::default(), |_| {}, |_, _| {})
            .expect("short generate");
        assert!(
            !model.attn_mma.loaded(head_dim),
            "a short prompt loaded the tensor-core module"
        );
        let (tiled_ids, tiled_logits) = run(&model, false);
        assert!(
            !model.attn_mma.loaded(head_dim),
            "disabled, but the module loaded"
        );
        let (mma_ids, mma_logits) = run(&model, true);
        assert!(
            model.attn_mma.loaded(head_dim),
            "the long prompt didn't use the tensor-core path"
        );
        let e = rel_l2(&mma_logits, &tiled_logits);
        eprintln!("{rows} tokens, d {head_dim}: first-token logits rel_l2={e:e}, ids {mma_ids:?}");
        assert!(e < 3e-3, "rel_l2 {e:e}");
        assert_eq!(mma_ids, tiled_ids);
    }
    let model = load_test_model(WeightsDtype::F32);
    let head_dim = model.cfg.head_dim;
    run(&model, true);
    assert!(
        !model.attn_mma.loaded(head_dim),
        "f32 weights loaded the tensor-core module"
    );
}

fn time_us(dev: &Arc<CudaDevice>, f: &dyn Fn()) -> f64 {
    f();
    dev.synchronize().unwrap();
    let iters = 20;
    let t = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    dev.synchronize().unwrap();
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

/// Prints the tensor-core kernel's times (f32 cache through its f16 copy, and an f16
/// cache) next to the tiled and online kernels', fresh prefills
/// from 8 to 8,192 rows. Asserts only that they ran.
#[test]
#[ignore]
fn attention_mma_crossover_timings() {
    let model = load_test_model(WeightsDtype::DEFAULT);
    timings(
        &model,
        &[0],
        &[8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
    );
}

/// Like [`attention_mma_crossover_timings`] for resumed prefills: few rows after
/// `start_pos` cached positions. The data behind [`ATTN_MMA_RESUMED_MIN_ROWS`].
#[test]
#[ignore]
fn attention_mma_crossover_timings_resumed() {
    let model = load_test_model(WeightsDtype::DEFAULT);
    timings(
        &model,
        &[64, 512, 1489, 2048],
        &[2, 4, 8, 17, 32, 41, 63, 82],
    );
}

fn timings(model: &Model, starts: &[usize], row_counts: &[usize]) {
    let dev = &model.device;
    for (num_q_heads, num_kv_heads, head_dim) in [(16, 8, 128), (32, 8, 128), (32, 4, 64)] {
        let tiled = model
            .attn_tiled
            .kernel(dev, head_dim, crate::kv_io::KvDtype::F32)
            .unwrap()
            .unwrap();
        for &start_pos in starts {
            for &rows in row_counts {
                let c = Case {
                    rows,
                    start_pos,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    window: 0,
                };
                let shape = || shape_of(&c, 0.1);
                let n = (start_pos + rows) * num_kv_heads * head_dim;
                let q = dev
                    .alloc_zeros::<f32>(rows * num_q_heads * head_dim)
                    .unwrap();
                let (k, v) = (
                    dev.alloc_zeros::<f32>(n).unwrap(),
                    dev.alloc_zeros::<f32>(n).unwrap(),
                );
                let (k16, v16) = (
                    dev.alloc_zeros::<half::f16>(n).unwrap(),
                    dev.alloc_zeros::<half::f16>(n).unwrap(),
                );
                let (kv, vv) = (KvView::F32(k.slice(..)), KvView::F32(v.slice(..)));
                let (kv16, vv16) = (KvView::F16(k16.slice(..)), KvView::F16(v16.slice(..)));
                let mma_us = time_us(dev, &|| {
                    model.attention_mma_causal(&q, &kv, &vv, &shape()).unwrap();
                });
                let f16_us = time_us(dev, &|| {
                    model
                        .attention_mma_causal(&q, &kv16, &vv16, &shape())
                        .unwrap();
                });
                let tiled_us = if rows >= 2 {
                    time_us(dev, &|| {
                        launch_attention_tiled(dev, tiled, &q, &kv, &vv, &shape()).unwrap();
                    })
                } else {
                    f64::NAN
                };
                // The online kernel is quadratic per (row, head): skip it where it
                // would take seconds.
                let online_us = if rows * (start_pos + rows) <= 4096 * 4096 / 4 {
                    time_us(dev, &|| {
                        model.attention_online(&q, &kv, &vv, shape()).unwrap();
                    })
                } else {
                    f64::NAN
                };
                eprintln!(
                    "MMA heads {num_q_heads}/{num_kv_heads} d {head_dim} start {start_pos} rows {rows}: f32 cache {mma_us:.1} us, f16 cache {f16_us:.1} us, tiled {tiled_us:.1} us, online {online_us:.1} us"
                );
            }
        }
    }
}

/// The dispatch rule: wherever the tiled kernel runs, and on short resumed prefills
/// from [`ATTN_MMA_RESUMED_MIN_ROWS`] rows; never on a fresh prompt below
/// `ATTN_TILED_MIN_ROWS`, so short prompts don't load a module.
#[test]
fn attn_mma_preferred_follows_the_tiled_rule_and_resumed_prefills() {
    assert!(!attn_mma_preferred(41, 0, 2));
    assert!(!attn_mma_preferred(63, 0, 8));
    assert!(attn_mma_preferred(64, 0, 2));
    assert!(attn_mma_preferred(41, 1489, 2));
    assert!(attn_mma_preferred(17, 1489, 2));
    assert!(attn_mma_preferred(2, 64, 2));
    assert!(!attn_mma_preferred(1, 1489, 2));
    assert!(!attn_mma_preferred(17, 63, 2));
}
