//! `rope_freqs.weight` (Llama 3.1+ RoPE frequency factors) on the generic
//! dense path: the config check (host-only, on a real Llama 3.2 header) and
//! `rope_norm_ff*_kernel` against a host reference (GPU, `#[ignore]`d; run with
//! `cargo test --release --lib -- --ignored rope_freqs_`).

use super::*;
use crate::gguf::GgufFile;
use cudarc::driver::LaunchAsync;
use rand::{Rng, SeedableRng};

/// `test-data/llama-3.2-1b-header.gguf`: bartowski/Llama-3.2-1B-Instruct-GGUF
/// Q4_K_M's metadata and tensor table, no tensor data
/// (`scripts/gguf_tokenizer_only.py --keep-tensor-table`).
fn llama32_header() -> Option<GgufFile> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("test-data/llama-3.2-1b-header.gguf");
    if !path.exists() {
        eprintln!("skipping: {} not present", path.display());
        return None;
    }
    Some(GgufFile::open(&path).expect("open llama-3.2-1b header"))
}

/// The "llama3" RoPE scaling factors `convert_hf_to_gguf.py` writes as
/// `rope_freqs.weight`, from HF's `rope_scaling`. Llama 3.2 1B: base 500000,
/// 64 rotary dims, factor 32, low/high frequency factors 1/4, original context
/// 8192. These match the real file's 32 values to within 2e-6.
fn llama3_freq_factors() -> Vec<f32> {
    let (base, dim, factor, lo, hi, orig) = (500_000f64, 64usize, 32f64, 1f64, 4f64, 8192f64);
    let (low_wavelen, high_wavelen) = (orig / lo, orig / hi);
    (0..dim)
        .step_by(2)
        .map(|i| {
            let wavelen = 2.0 * std::f64::consts::PI * base.powf(i as f64 / dim as f64);
            if wavelen < high_wavelen {
                1.0
            } else if wavelen > low_wavelen {
                factor as f32
            } else {
                let smooth = (orig / wavelen - lo) / (hi - lo);
                (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
            }
        })
        .collect()
}

#[test]
fn rope_freqs_llama32_header_is_accepted_with_half_rotary_entries() {
    let Some(file) = llama32_header() else { return };
    let (cfg, _, moe) = parse_model_config(&file).expect("Llama 3.2 parses");
    assert!(moe.is_none());
    assert_eq!(cfg.rope_type, RopeType::Norm);
    assert_eq!((cfg.head_dim, cfg.rotary_dim), (64, 64));
    assert_eq!(cfg.rope_base, 500_000.0);
    assert!(rope_freqs_check(&file, "llama", &cfg).expect("check"));
    let info = file.tensor_info(ROPE_FREQS).expect("rope_freqs present");
    assert_eq!(info.element_count() as usize, cfg.rotary_dim / 2);
}

#[test]
fn rope_freqs_refused_for_neox_and_wrong_length() {
    let Some(file) = llama32_header() else { return };
    let (cfg, _, _) = parse_model_config(&file).expect("Llama 3.2 parses");
    let neox = LayerConfig {
        rope_type: RopeType::Neox,
        ..cfg.clone()
    };
    let err = rope_freqs_check(&file, "llama", &neox).expect_err("NEOX + rope_freqs");
    assert!(err.to_string().contains("rope_freqs.weight"), "{err}");
    let wider = LayerConfig {
        rotary_dim: 128,
        ..cfg
    };
    let err = rope_freqs_check(&file, "llama", &wider).expect_err("length mismatch");
    assert!(err.to_string().contains("expected F32 with 64"), "{err}");
}

#[test]
fn rope_freqs_reference_factors_are_llama3_shaped() {
    let f = llama3_freq_factors();
    assert_eq!(f.len(), 32);
    assert!(f[..15].iter().all(|&x| x == 1.0));
    assert!(f[18..].iter().all(|&x| x == 32.0));
    assert!((f[15] - 1.6513).abs() < 1e-3 && (f[17] - 9.6667).abs() < 1e-3);
}

/// Consecutive-pair RoPE with divisors, the way `rope_norm_ff*_kernel` write it.
#[allow(clippy::too_many_arguments)]
fn rope_norm_ff_ref(
    t: &mut [f32],
    factors: &[f32],
    start_pos: usize,
    rows: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    base: f32,
) {
    for r in 0..rows {
        let position = (start_pos + r) as f32;
        for h in 0..num_heads {
            let row = &mut t[(r * num_heads + h) * head_dim..][..head_dim];
            for i in 0..rotary_dim / 2 {
                let exponent = 2.0 * i as f32 / rotary_dim as f32;
                let theta = position / base.powf(exponent) / factors[i];
                let (x1, x2) = (row[2 * i], row[2 * i + 1]);
                row[2 * i] = x1 * theta.cos() - x2 * theta.sin();
                row[2 * i + 1] = x1 * theta.sin() + x2 * theta.cos();
            }
        }
    }
}

fn launch_cfg(pairs: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((pairs as u32).div_ceil(256).max(1), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `rope_norm_ff_batch_kernel` and `rope_norm_ff_kernel` against the host
/// reference with Llama 3.2's factors; with all-ones factors both must be
/// bit-identical to the plain `rope_norm*_kernel` (x / 1.0 is exact), so
/// files without `rope_freqs` lose nothing by the split.
#[test]
#[ignore]
fn rope_freqs_kernels_match_reference_and_plain_rope() {
    let device = CudaDevice::new(0).expect("CUDA device 0");
    let names = [
        "rope_norm_batch_kernel",
        "rope_norm_ff_kernel",
        "rope_norm_ff_batch_kernel",
    ];
    let mut fns = aot::load_kernel_module(
        &device,
        include_bytes!(env!("REFLEX_KERNEL_ROPE")),
        "rope",
        &names,
    )
    .expect("load rope module")
    .into_iter();
    let (plain_batch, ff, ff_batch) = (
        fns.next().unwrap(),
        fns.next().unwrap(),
        fns.next().unwrap(),
    );
    let (num_heads, head_dim, rot, base) = (8usize, 64usize, 64usize, 500_000f32);
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x11a3);
    for factors in [llama3_freq_factors(), vec![1.0; rot / 2]] {
        let d_ff = device.htod_sync_copy(&factors).expect("htod factors");
        for (start_pos, rows) in [(0usize, 5usize), (100_000, 3), (8_191, 1)] {
            let orig: Vec<f32> = (0..rows * num_heads * head_dim)
                .map(|_| rng.gen_range(-2.0..2.0))
                .collect();
            let pairs = rows * num_heads * rot / 2;

            let mut got = device.htod_sync_copy(&orig).expect("htod");
            unsafe {
                ff_batch.function.clone().launch(
                    launch_cfg(pairs),
                    (
                        &mut got,
                        start_pos as u32,
                        num_heads as u32,
                        head_dim as u32,
                        rot as u32,
                        rows as u32,
                        base,
                        &d_ff,
                    ),
                )
            }
            .expect("ff batch launch");
            let got = device.dtoh_sync_copy(&got).expect("dtoh");

            let mut want = orig.clone();
            rope_norm_ff_ref(
                &mut want, &factors, start_pos, rows, num_heads, head_dim, rot, base,
            );
            // theta is an f32 the size of the position, so host and device
            // powf/cos can differ by a few ulps of theta (see the Gemma 4 test).
            let tol = 1e-4 + 4.0 * (start_pos + rows) as f32 * f32::EPSILON;
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= tol * (1.0 + w.abs()),
                    "start {start_pos} elem {i}: {g} vs {w}"
                );
            }

            // The decode kernel, one row at a time, must equal the batched one.
            for r in 0..rows {
                let row = &orig[r * num_heads * head_dim..][..num_heads * head_dim];
                let mut d = device.htod_sync_copy(row).expect("htod row");
                unsafe {
                    ff.function.clone().launch(
                        launch_cfg(num_heads * rot / 2),
                        (
                            &mut d,
                            (start_pos + r) as u32,
                            num_heads as u32,
                            head_dim as u32,
                            rot as u32,
                            base,
                            &d_ff,
                        ),
                    )
                }
                .expect("ff launch");
                let one = device.dtoh_sync_copy(&d).expect("dtoh row");
                assert_eq!(
                    &one[..],
                    &got[r * num_heads * head_dim..][..num_heads * head_dim]
                );
            }

            if factors.iter().all(|&f| f == 1.0) {
                let mut p = device.htod_sync_copy(&orig).expect("htod");
                unsafe {
                    plain_batch.function.clone().launch(
                        launch_cfg(pairs),
                        (
                            &mut p,
                            start_pos as u32,
                            num_heads as u32,
                            head_dim as u32,
                            rot as u32,
                            rows as u32,
                            base,
                        ),
                    )
                }
                .expect("plain batch launch");
                let p = device.dtoh_sync_copy(&p).expect("dtoh");
                assert_eq!(
                    p, got,
                    "unit factors must equal rope_norm_batch_kernel bit for bit"
                );
            }
        }
    }
}
