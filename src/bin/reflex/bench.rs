//! Warm-latency microbenchmark: loads a real GGUF file once, then measures
//! isolated forward-pass latency (no process-launch/GGUF-load/dequant cost,
//! unlike every other measurement in README.md) across a few prompt-length
//! buckets, to establish a real baseline before System1's gather-GEMV path
//! is compared against it.
//!
//! Also benchmarks `Model::system1_evaluate` (single-token candidates) the
//! same way when `--candidate` is passed at least once, so the two numbers
//! -- ordinary `forward_prompt` vs. System1 -- can be compared directly on
//! the same hardware/model/prompt-length buckets. Both pay the identical
//! sequential per-token prefill cost and differ only in the final step
//! (full-vocab GEMV+D2H vs. gather-GEMV+small D2H); the delta between the
//! two is System1's actual, measured win.
//!
//! Usage: `reflex bench <path-to-gguf> [--warmup N] [--iters N]
//! [--candidate <text> ...] [--lora <adapter.gguf>] [--json]`
//!
//! `--json` (needs `cargo build --features json-output`) prints each result
//! as one line of JSON instead of the plain `REFLEX_*_OK key=value` text --
//! see `reflex_engine::cli_output`'s doc comment for the exact shapes.
//!
//! **Additive per-phase energy for the load sequence.** `bench`'s *timed*
//! metric deliberately excludes process/GGUF-load cost (that is the whole
//! point of a warm-latency microbenchmark), but the load sequence a bench run
//! still performs before its first timed pass -- `gguf_open`, `cuda_init`,
//! `model_load` -- is the same set of real cold-start phases
//! `generate`/`system1` report, so it now emits the same additive
//! `REFLEX_PHASE_OK phase=<name> duration_ms=<ms> energy_joules=<j>
//! energy_method=<m>` lines (three phases, not four: bench has no single
//! `prompt_eval` phase -- its warm loops run per prompt-length bucket, are
//! already bracketed by the existing `REFLEX_BENCH_ENERGY_OK` line, and stay
//! unchanged). The latency samples and every existing `REFLEX_BENCH_*` field
//! are untouched; see `src/energy.rs`'s doc comment for the per-phase
//! (delta-from-cumulative) semantics and the counter-vs-polled caveat.

#[cfg(not(feature = "json-output"))]
use crate::phase::json_output_unavailable;
use crate::phase::{phase_energy_delta, print_phase_ok};
use reflex_engine::diagnostics;
use reflex_engine::energy;
use reflex_engine::gguf::GgufFile;
use reflex_engine::model::System1Candidate;
use std::time::Instant;

/// Approximate token-count buckets this bench reports latency for. Built by
/// repeating a filler phrase rather than targeting an exact token count --
/// there's no "encode to exactly N tokens" primitive -- so the printed
/// `prompt_tokens` is the real `Model::encoded_prompt_len` measurement, not
/// this constant.
const PROMPT_WORD_COUNTS: [usize; 3] = [24, 96, 384];

fn build_prompt(word_count: usize) -> String {
    "The quick brown fox jumps over the lazy dog near the river bank. "
        .repeat(word_count.div_ceil(12))
}

fn percentile(sorted_ms: &[f64], p: f64) -> f64 {
    let idx = ((sorted_ms.len() as f64 - 1.0) * p).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

fn print_lora_ok(json: bool, path: &str, tensors_applied: usize) {
    if !json {
        println!("REFLEX_LORA_OK path={path:?} tensors_applied={tensors_applied}");
        return;
    }
    #[cfg(feature = "json-output")]
    reflex_engine::cli_output::print_json_line(&reflex_engine::cli_output::LoraAppliedJson {
        path: path.to_string(),
        tensors_applied,
    });
    #[cfg(not(feature = "json-output"))]
    json_output_unavailable();
}

/// `prefix` (e.g. `"REFLEX_BENCH_WARM_OK"`/`"REFLEX_BENCH_SYSTEM1_OK"`) is
/// this line's plain-text tag; `kind` (e.g. `"warm"`/`"system1"`) is its
/// `--json` `BenchStatsJson::kind` discriminator -- both name the same
/// distinction, just in each output mode's own naming convention.
#[allow(clippy::too_many_arguments)]
fn print_stats(
    json: bool,
    prefix: &str,
    kind: &'static str,
    prompt_tokens: usize,
    warmup: usize,
    iters: usize,
    mut samples_ms: Vec<f64>,
    weights_dtype: &'static str,
) {
    // `kind` is only read from the `#[cfg(feature = "json-output")]` branch
    // below -- referenced here too so a build without that feature doesn't
    // warn about an unused parameter.
    let _ = kind;
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min_ms = samples_ms[0];
    let max_ms = samples_ms[samples_ms.len() - 1];
    let p50_ms = percentile(&samples_ms, 0.50);
    let p90_ms = percentile(&samples_ms, 0.90);
    let p99_ms = percentile(&samples_ms, 0.99);
    if !json {
        println!(
            "{prefix} prompt_tokens={prompt_tokens} warmup={warmup} iters={iters} \
             p50_ms={p50_ms:.3} p90_ms={p90_ms:.3} p99_ms={p99_ms:.3} min_ms={min_ms:.3} max_ms={max_ms:.3} weights_dtype={weights_dtype}"
        );
        return;
    }
    #[cfg(feature = "json-output")]
    reflex_engine::cli_output::print_json_line(&reflex_engine::cli_output::BenchStatsJson {
        kind,
        prompt_tokens,
        warmup,
        iters,
        p50_ms,
        p90_ms,
        p99_ms,
        min_ms,
        max_ms,
        weights_dtype,
    });
    #[cfg(not(feature = "json-output"))]
    json_output_unavailable();
}

pub fn run(args: Vec<String>) {
    let t0 = Instant::now();
    let sampler = energy::EnergySampler::start(0);
    let mut gguf_path: Option<String> = None;
    let mut warmup: usize = 5;
    let mut iters: usize = 50;
    let mut candidate_texts: Vec<String> = Vec::new();
    let mut lora_path: Option<String> = None;
    let mut weights_flag: Option<String> = None;
    let mut json = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--candidate" => candidate_texts.push(args.next().expect("--candidate requires text")),
            "--lora" => lora_path = Some(args.next().expect("--lora requires a file path")),
            "--weights" => {
                weights_flag = Some(args.next().expect("--weights requires `f16` or `f32`"))
            }
            "--warmup" => {
                let raw = args.next().expect("--warmup requires a number");
                warmup = raw.parse().unwrap_or_else(|_| {
                    panic!("--warmup must be a non-negative integer, got {raw:?}")
                });
            }
            "--iters" => {
                let raw = args.next().expect("--iters requires a number");
                iters = raw
                    .parse()
                    .unwrap_or_else(|_| panic!("--iters must be a positive integer, got {raw:?}"));
            }
            _ if gguf_path.is_none() => gguf_path = Some(arg),
            other => panic!("unexpected argument: {other}"),
        }
    }
    let gguf_path =
        gguf_path.unwrap_or_else(|| panic!("usage: reflex bench <path-to-gguf> [--warmup N] [--iters N] [--candidate <text> ...] [--lora <adapter.gguf>] [--weights f16|f32] [--json]"));
    if iters == 0 {
        panic!("--iters must be at least 1");
    }

    let file =
        GgufFile::open(&gguf_path).unwrap_or_else(|e| panic!("failed to open {gguf_path}: {e}"));
    reflex_engine::preflight::inspect(&file)
        .unwrap_or_else(|e| panic!("cannot bench {gguf_path}: {e}"));
    let gguf_open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let e_gguf_open = sampler.measure();
    let device = diagnostics::init_device_with_diagnostics(0).unwrap_or_else(|e| panic!("{e}"));
    let cuda_init_ms = t0.elapsed().as_secs_f64() * 1000.0 - gguf_open_ms;
    let e_cuda_init = sampler.measure();
    if let Ok(diag) = diagnostics::probe(&device) {
        eprintln!("{diag}");
    }
    // Snapshot free VRAM before/after `Model::load` for `REFLEX_BENCH_VRAM_OK`
    // below -- a load-time free/total snapshot (`cuMemGetInfo`), not a true
    // allocator-tracked peak (that would need NVML polling, out of scope here).
    let vram_before = diagnostics::probe(&device).ok();
    let device_for_vram = device.clone();
    let mut model = crate::load_model(
        device,
        &file,
        weights_flag.as_deref(),
        reflex_engine::model::WeightsDtype::DEFAULT,
        lora_path.as_deref(),
    )
    .expect("failed to load model");
    let weights_dtype = model.weights_dtype().as_str();
    let model_load_ms = t0.elapsed().as_secs_f64() * 1000.0 - gguf_open_ms - cuda_init_ms;
    let e_model_load = sampler.measure();
    if let Some(before) = vram_before {
        if let Ok(after) = diagnostics::probe(&device_for_vram) {
            let free_before_load_mib = before.vram_free_bytes / (1024 * 1024);
            let free_after_load_mib = after.vram_free_bytes / (1024 * 1024);
            let model_resident_mib =
                before.vram_free_bytes.saturating_sub(after.vram_free_bytes) / (1024 * 1024);
            if json {
                #[cfg(feature = "json-output")]
                reflex_engine::cli_output::print_json_line(
                    &reflex_engine::cli_output::BenchVramJson {
                        model_resident_mib,
                        free_before_load_mib,
                        free_after_load_mib,
                        weights_dtype,
                    },
                );
                #[cfg(not(feature = "json-output"))]
                json_output_unavailable();
            } else {
                println!(
                    "REFLEX_BENCH_VRAM_OK model_resident_mib={model_resident_mib} free_before_load_mib={free_before_load_mib} free_after_load_mib={free_after_load_mib} weights_dtype={weights_dtype}"
                );
            }
        }
    }

    // Additive load-phase energy, same three phases `generate`/`system1`
    // report for the identical load sequence -- emitted before the warm-loop
    // measurements below. See this file's module doc comment and `crate::phase`.
    print_phase_ok(json, "gguf_open", gguf_open_ms, e_gguf_open.as_ref());
    let bench_cuda = phase_energy_delta(&e_cuda_init, &e_gguf_open);
    print_phase_ok(json, "cuda_init", cuda_init_ms, bench_cuda.as_ref());
    let bench_load = phase_energy_delta(&e_model_load, &e_cuda_init);
    print_phase_ok(json, "model_load", model_load_ms, bench_load.as_ref());

    if let Some(lora_path) = &lora_path {
        let applied = model
            .apply_lora(std::path::Path::new(lora_path))
            .expect("failed to apply LoRA adapter");
        print_lora_ok(json, lora_path, applied);
    }

    let candidates: Vec<System1Candidate> = candidate_texts
        .iter()
        .map(|text| System1Candidate { text: text.clone() })
        .collect();

    for &word_count in &PROMPT_WORD_COUNTS {
        let prompt = build_prompt(word_count);
        let prompt_tokens = model
            .encoded_prompt_len(&prompt)
            .expect("encoded_prompt_len failed");

        for _ in 0..warmup {
            model
                .forward_prompt(&prompt)
                .expect("forward_prompt failed (warmup)");
        }
        let mut samples_ms = Vec::with_capacity(iters);
        let energy_sampler = energy::EnergySampler::start(0);
        for _ in 0..iters {
            let t0 = Instant::now();
            model
                .forward_prompt(&prompt)
                .expect("forward_prompt failed");
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        // NVML's counter update granularity is coarser than a single forward
        // pass at bench's scale (single-digit ms) -- bracket the whole
        // iters-loop instead of trying to attribute energy per-sample.
        if let Some(m) = energy_sampler.measure() {
            let joules_per_forward_pass = m.joules / iters as f64;
            if json {
                #[cfg(feature = "json-output")]
                reflex_engine::cli_output::print_json_line(
                    &reflex_engine::cli_output::BenchEnergyJson {
                        prompt_tokens,
                        iters,
                        total_joules: m.joules,
                        joules_per_forward_pass,
                        energy_method: m.method.as_str(),
                        weights_dtype,
                    },
                );
                #[cfg(not(feature = "json-output"))]
                json_output_unavailable();
            } else {
                println!(
                    "REFLEX_BENCH_ENERGY_OK prompt_tokens={prompt_tokens} iters={iters} total_joules={:.3} joules_per_forward_pass={joules_per_forward_pass:.6} energy_method={} weights_dtype={weights_dtype}",
                    m.joules,
                    m.method.as_str(),
                );
            }
        }
        print_stats(
            json,
            "REFLEX_BENCH_WARM_OK",
            "warm",
            prompt_tokens,
            warmup,
            iters,
            samples_ms,
            weights_dtype,
        );

        // Decode throughput: `generate` past the first token measures pure per-token
        // decode cost, isolated from the one-time prefill via `on_first_token`.
        const DECODE_STEPS: usize = 16;
        let sampling = reflex_engine::sampling::SamplingParams::default();
        for _ in 0..warmup {
            model
                .generate(
                    &prompt,
                    DECODE_STEPS + 1,
                    None,
                    &sampling,
                    |_logits| {},
                    |_id, _text| {},
                )
                .expect("generate failed (throughput warmup)");
        }
        let mut ms_per_token_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut first_token_ms = 0.0;
            let t0 = Instant::now();
            let (tokens, _text) = model
                .generate(
                    &prompt,
                    DECODE_STEPS + 1,
                    None,
                    &sampling,
                    |_logits| {
                        first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    },
                    |_id, _text| {},
                )
                .expect("generate failed (throughput)");
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let decode_count = tokens.len().saturating_sub(1);
            if decode_count > 0 {
                ms_per_token_samples.push((total_ms - first_token_ms) / decode_count as f64);
            }
        }
        if !ms_per_token_samples.is_empty() {
            ms_per_token_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let ms_per_token = percentile(&ms_per_token_samples, 0.50);
            let tokens_per_sec = 1000.0 / ms_per_token;
            if json {
                #[cfg(feature = "json-output")]
                reflex_engine::cli_output::print_json_line(
                    &reflex_engine::cli_output::BenchThroughputJson {
                        prompt_tokens,
                        decode_tokens: DECODE_STEPS,
                        warmup,
                        iters,
                        tokens_per_sec,
                        ms_per_token,
                        weights_dtype,
                    },
                );
                #[cfg(not(feature = "json-output"))]
                json_output_unavailable();
            } else {
                println!(
                    "REFLEX_BENCH_THROUGHPUT_OK prompt_tokens={prompt_tokens} decode_tokens={DECODE_STEPS} warmup={warmup} iters={iters} \
                     tokens_per_sec={tokens_per_sec:.3} ms_per_token={ms_per_token:.3} weights_dtype={weights_dtype}"
                );
            }
        }

        if !candidates.is_empty() {
            for _ in 0..warmup {
                model
                    .system1_evaluate(&prompt, &candidates, 1.0)
                    .expect("system1_evaluate failed (warmup)");
            }
            let mut samples_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                model
                    .system1_evaluate(&prompt, &candidates, 1.0)
                    .expect("system1_evaluate failed");
                samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            print_stats(
                json,
                "REFLEX_BENCH_SYSTEM1_OK",
                "system1",
                prompt_tokens,
                warmup,
                iters,
                samples_ms,
                weights_dtype,
            );
        }
    }
    crate::report_f16_activation_stats(&model);
    reflex_engine::fast_exit(0);
}
