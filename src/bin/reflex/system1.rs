//! System1 cold-start measurement: loads a real GGUF file, scores a fixed
//! set of candidate continuations of `prompt` in a single pass via
//! `model::Model::system1_evaluate` (no argmax-then-feedback decode loop),
//! and reports wall-clock time from process start to the scored result.
//!
//! **`score`/`probability` are relative to this run's candidate set only**,
//! not vocab-normalized log-probabilities/probabilities comparable across
//! different prompts or runs -- see `Model::system1_evaluate`'s doc comment.
//!
//! Usage: `reflex system1 <path-to-gguf> <prompt> --candidate <text>
//! [--candidate <text> ...] [--temperature T] [--lora <adapter.gguf>] [--json]
//! [--json-schema <file> | --regex <pattern>]
//! [--save-state <file> | --load-state <file>]
//! [--signing-key <der> [--attestation-out <file>] [--audit-log <file>]]`
//!
//! Candidate constraints filter the candidate list to full matches (a
//! constrained request with no matching candidate is an error), rather than
//! masking logits. `--signing-key` needs `--features attestation`.
//!
//! `--json` (needs `cargo build --features json-output`) prints each result
//! as one line of JSON instead of the plain `REFLEX_*_OK key=value` text --
//! see `reflex_engine::cli_output`'s doc comment for the exact shapes.
//!
//! **Phase breakdown** (same fields/rationale as `reflex generate`'s -- see
//! that binary's doc comment; added here so the TypeSafe Jev warm-vs-cold
//! comparison (docs/benchmarks.md) can be re-run with a real per-phase split
//! instead of guessing from the aggregate number): the `REFLEX_SYSTEM1_OK`
//! line also reports `gguf_open_ms`, `cuda_init_ms`, `model_load_ms`, and
//! `prompt_eval_ms` (the single-pass scoring forward pass, including any
//! `--lora` application time -- same bucketing asymmetry `generate.rs`
//! already has, not a new inconsistency). `scripts/
//! bench_cold_start_phases_system1.sh` runs this N times and reports
//! per-phase p50/p95 across runs, mirroring `bench_cold_start_phases.sh`.
//!
//! Each phase is additionally emitted as its own additive `REFLEX_PHASE_OK
//! phase=<name> duration_ms=<ms> energy_joules=<j> energy_method=<m>` line,
//! printed *before* the aggregate `REFLEX_SYSTEM1_OK` line (the `energy_*`
//! fields appear only when a measurement is available) -- the existing
//! aggregate line and its fields are unchanged. See `src/energy.rs`'s doc
//! comment for the per-phase (delta-from-cumulative) semantics and the
//! counter-vs-polled granularity caveat.
//!
//! One `REFLEX_RUN_REPORT` line follows the `REFLEX_SYSTEM1_OK` line: the run's context
//! (GPU, driver, kernel image, weight mode, model file) next to its timings,
//! collected after the timed work (`crate::phase::RunReport`; fields in
//! docs/reference.md's "Run report").
//!
//! Exits via `reflex_engine::fast_exit` after printing the result instead
//! of returning from `run` normally -- see that function's doc comment for
//! why a graceful return costs several extra seconds of CUDA-context-
//! teardown wall-clock time on GPU-virtualized rented instances.
//!
//! Supports dense/MoE Qwen3, Qwen3.5 hybrid Gated DeltaNet, and DeepSeek-V2/V3
//! MLA models (see `Model::system1_evaluate`'s doc comment for how each
//! architecture is dispatched). Every architecture supports both single- and
//! multi-token candidates; on the recurrent hybrids (Qwen3.5, Granite 4.0-H)
//! a multi-token candidate's continuation starts from a copy of the
//! post-prompt state (see `Model::system1_evaluate_hybrid`'s doc comment).

#[cfg(not(feature = "json-output"))]
use crate::phase::json_output_unavailable;
use crate::phase::{energy_suffix, print_phase_report, print_run_report, Phases, RunReport};
use reflex_engine::diagnostics;
use reflex_engine::energy;
use reflex_engine::gguf::GgufFile;
use reflex_engine::model::System1Candidate;
use std::time::Instant;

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

pub fn run(args: Vec<String>) {
    let t0 = Instant::now();
    let sampler = energy::EnergySampler::start(0);

    let mut gguf_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut candidate_texts: Vec<String> = Vec::new();
    let mut temperature: f32 = 1.0;
    let mut lora_path: Option<String> = None;
    let mut weights_flag: Option<String> = None;
    let mut load_state: Option<String> = None;
    let mut save_state: Option<String> = None;
    let mut json_schema_path: Option<String> = None;
    let mut regex_pattern: Option<String> = None;
    let mut signing_key: Option<String> = None;
    let mut attestation_out: Option<String> = None;
    let mut audit_log: Option<String> = None;
    let mut json = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--candidate" => candidate_texts.push(args.next().expect("--candidate requires text")),
            "--lora" => lora_path = Some(args.next().expect("--lora requires a file path")),
            "--load-state" => {
                load_state = Some(args.next().expect("--load-state requires a file path"))
            }
            "--save-state" => {
                save_state = Some(args.next().expect("--save-state requires a file path"))
            }
            "--json-schema" => {
                json_schema_path = Some(args.next().expect("--json-schema requires a file path"))
            }
            "--regex" => regex_pattern = Some(args.next().expect("--regex requires a pattern")),
            "--signing-key" => {
                signing_key = Some(args.next().expect("--signing-key requires a key path"))
            }
            "--attestation-out" => {
                attestation_out = Some(args.next().expect("--attestation-out requires a file path"))
            }
            "--audit-log" => {
                audit_log = Some(args.next().expect("--audit-log requires a file path"))
            }
            "--weights" => {
                weights_flag = Some(args.next().expect("--weights requires `f16` or `f32`"))
            }
            "--temperature" => {
                let raw = args.next().expect("--temperature requires a number");
                temperature = raw.parse().unwrap_or_else(|_| {
                    panic!("--temperature must be a positive number, got {raw:?}")
                });
            }
            _ if gguf_path.is_none() => gguf_path = Some(arg),
            _ if prompt.is_none() => prompt = Some(arg),
            other => panic!("unexpected argument: {other}"),
        }
    }
    let gguf_path = gguf_path.unwrap_or_else(|| {
        panic!(
            "usage: reflex system1 <path-to-gguf> <prompt> --candidate <text> [--candidate <text> ...] \
             [--temperature T] [--lora <adapter.gguf>] [--weights f16|f32] \
             [--json-schema <file> | --regex <pattern>] \
             [--save-state <file> | --load-state <file>] \
             [--signing-key <der> [--attestation-out <file>] [--audit-log <file>]]"
        )
    });
    let prompt = prompt.unwrap_or_else(|| panic!("a prompt is required"));
    if candidate_texts.is_empty() {
        panic!("at least one --candidate is required");
    }
    if load_state.is_some() && save_state.is_some() {
        panic!("--load-state and --save-state cannot be combined in the same run");
    }
    if json_schema_path.is_some() && regex_pattern.is_some() {
        panic!("--json-schema and --regex are mutually exclusive constraints");
    }
    if (attestation_out.is_some() || audit_log.is_some()) && signing_key.is_none() {
        panic!("--attestation-out/--audit-log require --signing-key");
    }
    if signing_key.is_some() {
        #[cfg(not(feature = "attestation"))]
        panic!(
            "--signing-key/--attestation-out/--audit-log require a binary built with \
             `cargo build --features attestation`"
        );
    }

    let file =
        GgufFile::open(&gguf_path).unwrap_or_else(|e| panic!("failed to open {gguf_path}: {e}"));
    reflex_engine::preflight::inspect(&file)
        .unwrap_or_else(|e| panic!("cannot run {gguf_path}: {e}"));
    let gguf_open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let e_gguf_open = sampler.measure();
    let device = diagnostics::init_device_with_diagnostics(0).unwrap_or_else(|e| panic!("{e}"));
    let cuda_init_ms = t0.elapsed().as_secs_f64() * 1000.0 - gguf_open_ms;
    let e_cuda_init = sampler.measure();
    let gpu = diagnostics::probe(&device).ok();
    if let Some(diag) = &gpu {
        eprintln!("{diag}");
    }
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
    let model_ready_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(lora_path) = &lora_path {
        let applied = model
            .apply_lora(std::path::Path::new(lora_path))
            .expect("failed to apply LoRA adapter");
        print_lora_ok(json, lora_path, applied);
    }

    let schema = if let Some(path) = &json_schema_path {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| crate::fail(&format!("failed to read --json-schema {path}"), e));
        Some(
            model
                .compile_json_schema(&text)
                .unwrap_or_else(|e| crate::fail("invalid --json-schema", e)),
        )
    } else {
        None
    };
    let regex = regex_pattern.as_ref().map(|pattern| {
        model
            .compile_regex(pattern)
            .unwrap_or_else(|e| crate::fail("invalid --regex", e))
    });
    let original_candidates = candidate_texts.len();
    candidate_texts.retain(|text| {
        schema.as_ref().is_none_or(|s| s.accepts(text))
            && regex.as_ref().is_none_or(|r| r.accepts(text))
    });
    if candidate_texts.len() != original_candidates {
        eprintln!(
            "constraint filtered candidates: {} kept, {} removed",
            candidate_texts.len(),
            original_candidates - candidate_texts.len()
        );
    }
    if candidate_texts.is_empty() {
        crate::fail(
            "no candidates satisfy the constraint",
            "every --candidate was rejected by the --json-schema/--regex constraint",
        );
    }

    if let Some(path) = &save_state {
        let model_sha = reflex_engine::snapshot::file_sha256(&gguf_path)
            .unwrap_or_else(|e| crate::fail("failed to hash the model file", e));
        let (_token_ids, _text, state, _) = model
            .generate_pin_prefix(
                &prompt,
                reflex_engine::model::Resume::Fresh,
                &reflex_engine::sampling::SamplingParams::default(),
                |_logits| {},
                |_id, _text| {},
            )
            .unwrap_or_else(|e| crate::fail("--save-state failed", e));
        let prompt_ids = model
            .encode_prompt_ids(&prompt)
            .unwrap_or_else(|e| crate::fail("--save-state failed", e));
        let dtype = model.kv_cache_dtype();
        let cache = model
            .download_prefix_as(&state, dtype)
            .unwrap_or_else(|e| crate::fail("--save-state failed", e));
        let (seq_len, num_layers) = cache.shape();
        drop(state);
        let header = reflex_engine::snapshot::SnapshotHeader {
            arch: model.architecture_kind().as_str().to_string(),
            quant: model.weights_dtype().as_str().to_string(),
            model_sha256: model_sha,
            prefix_text: prompt.clone(),
            token_ids: prompt_ids.clone(),
        };
        reflex_engine::snapshot::save(path, &header, &cache)
            .unwrap_or_else(|e| crate::fail("failed to save state", e));
        println!(
            "REFLEX_SYSTEM1_STATE_SAVE_OK path={path:?} seq_len={seq_len} num_layers={num_layers} tokens={} model_sha256={}",
            prompt_ids.len(),
            reflex_engine::sha256::to_hex(&model_sha),
        );
    }

    let candidates: Vec<System1Candidate> = candidate_texts
        .iter()
        .map(|text| System1Candidate { text: text.clone() })
        .collect();
    let loaded = if let Some(path) = &load_state {
        let model_sha = reflex_engine::snapshot::file_sha256(&gguf_path)
            .unwrap_or_else(|e| crate::fail("failed to hash the model file", e));
        let snapshot = reflex_engine::snapshot::load(path)
            .unwrap_or_else(|e| crate::fail("failed to load state", e));
        snapshot
            .validate_for(&model, &model_sha)
            .unwrap_or_else(|e| crate::fail("state file rejected", e));
        eprintln!(
            "loaded state: {} prompt tokens, arch={}, quant={}",
            snapshot.header.token_ids.len(),
            snapshot.header.arch,
            snapshot.header.quant,
        );
        Some(snapshot.kv)
    } else {
        None
    };
    let (response, _copy_ms) = match &loaded {
        Some(kv) => model
            .system1_evaluate_resumed(
                &prompt,
                reflex_engine::model::Resume::File(kv),
                &candidates,
                temperature,
            )
            .unwrap_or_else(|e| crate::fail("system1_evaluate failed", e)),
        None => (
            model
                .system1_evaluate(&prompt, &candidates, temperature)
                .unwrap_or_else(|e| crate::fail("system1_evaluate failed", e)),
            None,
        ),
    };
    let prompt_eval_ms = t0.elapsed().as_secs_f64() * 1000.0 - model_ready_ms;

    #[cfg(feature = "attestation")]
    if let Some(key_path) = &signing_key {
        let key = reflex_engine::attestation::SigningKey::from_file(key_path)
            .unwrap_or_else(|e| crate::fail("failed to load signing key", e));
        let model_sha = reflex_engine::snapshot::file_sha256(&gguf_path)
            .unwrap_or_else(|e| crate::fail("failed to hash the model file", e));
        let token_ids: Vec<u32> = response
            .results
            .iter()
            .flat_map(|r| r.token_ids.iter().copied())
            .collect();
        let text = response
            .results
            .iter()
            .map(|r| r.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let record = reflex_engine::attestation::sign(
            &reflex_engine::attestation::AttestationInput {
                kind: reflex_engine::attestation::AttestationKind::System1,
                model_sha256: model_sha,
                prompt: &prompt,
                token_ids: &token_ids,
                text: &text,
                request_id: None,
            },
            &key,
        );
        reflex_engine::attestation::write_outputs(
            &record,
            attestation_out.as_deref(),
            audit_log.as_deref(),
        )
        .unwrap_or_else(|e| crate::fail("failed to write attestation", e));
        if attestation_out.is_none() && audit_log.is_none() {
            println!("REFLEX_ATTESTATION {record}");
        } else {
            println!(
                "REFLEX_ATTESTATION_OK key_id={} attestation_out={:?} audit_log={:?}",
                key.key_id(),
                attestation_out,
                audit_log
            );
        }
    }

    for (idx, (result, &probability)) in response
        .results
        .iter()
        .zip(&response.probabilities)
        .enumerate()
    {
        if json {
            #[cfg(feature = "json-output")]
            reflex_engine::cli_output::print_json_line(
                &reflex_engine::cli_output::System1CandidateJson {
                    idx,
                    text: result.text.clone(),
                    token_ids: result.token_ids.clone(),
                    score: result.score,
                    probability,
                },
            );
            #[cfg(not(feature = "json-output"))]
            json_output_unavailable();
        } else {
            let token_ids: Vec<String> = result.token_ids.iter().map(|t| t.to_string()).collect();
            println!(
                "REFLEX_SYSTEM1_CANDIDATE_OK idx={idx} text={:?} token_ids=[{}] score={:.6} probability={:.6}",
                result.text,
                token_ids.join(","),
                result.score,
                probability,
            );
        }
    }

    let (best_idx, best) = response
        .probabilities
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| (idx, &response.results[idx]))
        .expect("system1_evaluate returned no results");

    let elapsed = t0.elapsed();
    let energy_measurement = sampler.measure();
    let process_start_to_result_ms = elapsed.as_secs_f64() * 1000.0;
    print_phase_report(
        json,
        gguf_open_ms,
        cuda_init_ms,
        model_load_ms,
        prompt_eval_ms,
        &e_gguf_open,
        &e_cuda_init,
        &e_model_load,
        &energy_measurement,
    );
    if json {
        #[cfg(feature = "json-output")]
        reflex_engine::cli_output::print_json_line(&reflex_engine::cli_output::System1ResultJson {
            schema_version: reflex_engine::cli_output::SCHEMA_VERSION,
            process_start_to_result_ms,
            gguf_open_ms,
            cuda_init_ms,
            model_load_ms,
            prompt_eval_ms,
            num_candidates: response.results.len(),
            best_idx,
            best_text: best.text.clone(),
            entropy: response.entropy,
            joules: energy_measurement.as_ref().map(|m| m.joules),
            energy_method: energy_measurement.as_ref().map(|m| m.method.as_str()),
            weights_dtype,
        });
        #[cfg(not(feature = "json-output"))]
        json_output_unavailable();
    } else {
        println!(
            "REFLEX_SYSTEM1_OK process_start_to_result_ms={process_start_to_result_ms:.3} gguf_open_ms={gguf_open_ms:.3} cuda_init_ms={cuda_init_ms:.3} model_load_ms={model_load_ms:.3} prompt_eval_ms={prompt_eval_ms:.3} num_candidates={} best_idx={best_idx} best_text={:?} entropy={:.6}{} weights_dtype={weights_dtype}",
            response.results.len(),
            best.text,
            response.entropy,
            energy_suffix(energy_measurement.as_ref()),
        );
    }
    let report = RunReport::collect(
        "system1",
        process_start_to_result_ms,
        None,
        Phases {
            gguf_open_ms,
            cuda_init_ms,
            model_load_ms,
            prompt_eval_ms,
        },
        gpu.as_ref(),
        &sampler,
        &model,
        &file,
        &gguf_path,
        energy_measurement.as_ref(),
    );
    print_run_report(json, &report);
    crate::report_f16_activation_stats(&model);
    crate::report_lazy_experts(&model);
    reflex_engine::fast_exit(0);
}
