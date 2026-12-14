//! Dense/MoE/hybrid Qwen3 cold-start measurement: loads a real GGUF file,
//! runs the prompt through `model::Model::generate`, and reports wall-clock
//! time from process start to the first generated token -- the project's
//! actual target metric.
//!
//! **Phase breakdown** (requested by real user feedback -- a single aggregate
//! number hides where the time actually goes): the `REFLEX_GENERATE_OK` line
//! also reports `gguf_open_ms` (mmap + header/metadata parse), `cuda_init_ms`
//! (`CudaDevice::new` -- driver init + primary context creation), `model_load_ms`
//! (dequantize-and-upload every weight tensor), and `prompt_eval_ms` (forward
//! pass through the prompt to the first sampled token) -- each a delta between
//! consecutive `Instant::now()` checkpoints around the corresponding call, not
//! an independently-measured wall clock. **Deliberately not included: a
//! "process launch" phase.** That covers OS `exec`/dynamic-linking/CRT init
//! *before* `main()` runs at all, which nothing inside this process can
//! observe -- get it the same way this project's own README benchmark table
//! already does, by wrapping the whole process in an external timer
//! (`/usr/bin/time -v`, `hyperfine`, etc.) and subtracting
//! `process_start_to_first_token_ms` from that external total.
//! `scripts/bench_cold_start_phases.sh` runs this N times and reports
//! per-phase p50/p95 across runs.
//!
//! Each phase is additionally emitted as its own additive `REFLEX_PHASE_OK
//! phase=<name> duration_ms=<ms> energy_joules=<j> energy_method=<m>` line,
//! printed *before* the aggregate `REFLEX_GENERATE_OK` line (the `energy_*`
//! fields appear only when a measurement is available) -- the existing
//! aggregate line and its fields are unchanged. See `src/energy.rs`'s doc
//! comment for the per-phase (delta-from-cumulative) semantics and the
//! counter-vs-polled granularity caveat.
//!
//! One `REFLEX_RUN_REPORT` line follows the `REFLEX_GENERATE_OK` line: the run's context
//! (GPU, driver, kernel image, weight mode, model file) next to its timings,
//! collected after the timed work (`crate::phase::RunReport`; fields in
//! docs/reference.md's "Run report").
//!
//! Exits via `reflex_engine::fast_exit` after printing the result instead
//! of returning from `run` normally -- see that function's doc comment for
//! why a graceful return costs several extra seconds of CUDA-context-
//! teardown wall-clock time on GPU-virtualized rented instances.
//!
//! Also the entry point for KV-cache export/import: `--export-kv <file>`
//! downloads the K/V cache produced by this run's initial prompt pass and
//! writes it to `<file>` (dense/MoE, hybrid Qwen3.5, and DeepSeek-V2/V3 MLA
//! models). `--import-kv <file>` loads a previously-exported cache, uploads
//! it as the starting state, and resumes generation from it -- `prompt` is
//! then the continuation text appended after the cached positions, not a
//! fresh prompt. `--max-tokens N` (default 1) generates up to N tokens,
//! feeding each one back in, stopping early on the tokenizer's EOS. With either
//! flag, `REFLEX_GENERATE_OK` gains `kv_io_ms`: the file write (export), or the
//! file read (import), which includes the upload into the model's cache since
//! the payload is read straight into the upload's staging buffers. The two
//! flags can't be combined in one run (IPC's `import_kv`+`export_kv` can).
//! `--export-kv-dtype f16` writes an f16 file, half the size (`f32` resumes
//! exactly); the default is the working cache's type, f32 unless
//! `REFLEX_KV_CACHE=f16`. `--import-kv` reads either.
//!
//! Usage: `reflex generate <path-to-gguf> [prompt] [--max-tokens N] [--export-kv <file> [--export-kv-dtype f32|f16]] [--json]`
//!        `reflex generate <path-to-gguf> [continuation-prompt] [--max-tokens N] --import-kv <file>`
//!        `reflex generate <path-to-gguf> <prompt> --save-state <file> [--state-dtype f32|f16]`
//!        `reflex generate <path-to-gguf> <continuation> --load-state <file>`
//!        `reflex generate <path-to-gguf> <prompt> (--json-schema <file> | --regex <pattern>)`
//!        `reflex generate <path-to-gguf> <prompt> --signing-key <der> [--attestation-out <file>] [--audit-log <file>]`
//!
//! `--save-state`/`--load-state` are caller-managed KV prefix snapshots: a single
//! file with the model digest, token ids and the exported cache. The engine never
//! stores them itself. `--signing-key` (needs `--features attestation`) writes an
//! Ed25519-signed one-line portable attestation of the prompt/model/output.
//!
//! `--json` (needs `cargo build --features json-output`) prints each result
//! as one line of JSON instead of the plain `REFLEX_*_OK key=value` text --
//! see `reflex_engine::cli_output`'s doc comment for the exact shapes.
//!
//! `--temperature F` (omitted, or `0.0`, keeps this project's original greedy-argmax
//! behavior -- the byte-exact-reproducible default `reflex check`'s
//! methodology depends on). Any positive value switches to temperature/top-k/top-p
//! sampling (`--top-k N`, `--top-p F`, `--seed N` for a reproducible draw) -- see
//! `reflex_engine::sampling`'s doc comment.
//!
//! `--json-schema <file>` constrains the output to one JSON value (compact but for
//! an optional space after each `:` and `,`) that validates against the schema in
//! `<file>` (see `reflex_engine::grammar` for the
//! supported subset); `token_text` is then the value alone. If `--max-tokens` runs
//! out first, the run fails with a `grammar_dead_end` error and prints the partial
//! text. It can't be combined with `--export-kv`.
//!
//! `--lora <adapter.gguf>` applies a llama.cpp-format LoRA adapter to the
//! loaded model's weights once, at load time, before any forward pass runs
//! (see `model::Model::apply_lora` and `lora`'s module doc comment for the
//! file format and scope).
//!
//! `--model <repo_id[:filename]>` and `--quickstart` (both require `cargo
//! build --features download`) resolve a Hugging Face repo spec to a local
//! GGUF path via `reflex_engine::hf::resolve_gguf_path`/`resolve_quickstart`
//! *before* the usual `GgufFile::open` -- hf-hub is used strictly as a
//! downloader/cache here, never a new tensor-format ingestion path; see
//! `src/hf.rs`'s module doc comment. Exactly one of a positional
//! `<path-to-gguf>`, `--model`, or `--quickstart` must be given.

#[cfg(not(feature = "json-output"))]
use crate::phase::json_output_unavailable;
use crate::phase::{energy_suffix, print_phase_report, print_run_report, Phases, RunReport};
use reflex_engine::diagnostics;
use reflex_engine::energy;
use reflex_engine::gguf::GgufFile;
use reflex_engine::kv_io;
use reflex_engine::model::ArchitectureKind;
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

fn print_kv_export_ok(
    json: bool,
    path: &str,
    kind: &'static str,
    seq_len: usize,
    num_layers: usize,
) {
    if !json {
        println!("REFLEX_GENERATE_KV_EXPORT_OK path={path:?} kind={kind} seq_len={seq_len} num_layers={num_layers}");
        return;
    }
    #[cfg(feature = "json-output")]
    reflex_engine::cli_output::print_json_line(&reflex_engine::cli_output::GenerateKvExportJson {
        path: path.to_string(),
        kind,
        seq_len,
        num_layers,
    });
    #[cfg(not(feature = "json-output"))]
    json_output_unavailable();
}

/// Resolves `--model`/`--quickstart` to a local GGUF path, or returns `None` if
/// neither was passed (the caller falls back to the positional `<path-to-gguf>`
/// argument in that case). Panics with a clear "rebuild with --features download"
/// message if either flag is used on a binary built without that feature, rather
/// than failing to compile at all (the flags themselves always parse).
fn resolve_model_flag(model_spec: Option<&str>, quickstart: bool) -> Option<String> {
    if !quickstart && model_spec.is_none() {
        return None;
    }
    #[cfg(feature = "download")]
    {
        let resolved = if quickstart {
            reflex_engine::hf::resolve_quickstart()
        } else {
            reflex_engine::hf::resolve_gguf_path(model_spec.unwrap())
        };
        Some(
            resolved
                .unwrap_or_else(|e| panic!("{e}"))
                .to_string_lossy()
                .into_owned(),
        )
    }
    #[cfg(not(feature = "download"))]
    {
        let _ = (model_spec, quickstart);
        panic!("--model/--quickstart require this binary to be built with `cargo build --features download`");
    }
}

pub fn run(args: Vec<String>) {
    let t0 = Instant::now();
    let sampler = energy::EnergySampler::start(0);

    let mut positional: Vec<String> = Vec::new();
    let mut export_kv: Option<String> = None;
    let mut export_kv_dtype: Option<String> = None;
    let mut import_kv: Option<String> = None;
    let mut max_tokens: usize = 1;
    let mut lora_path: Option<String> = None;
    let mut weights_flag: Option<String> = None;
    let mut model_spec: Option<String> = None;
    let mut quickstart = false;
    let mut temperature: f32 = 0.0;
    let mut top_k: Option<usize> = None;
    let mut top_p: Option<f32> = None;
    let mut seed: Option<u64> = None;
    let mut json = false;
    let mut json_schema_path: Option<String> = None;
    let mut regex_pattern: Option<String> = None;
    let mut save_state: Option<String> = None;
    let mut load_state: Option<String> = None;
    let mut state_dtype: Option<String> = None;
    let mut signing_key: Option<String> = None;
    let mut attestation_out: Option<String> = None;
    let mut audit_log: Option<String> = None;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--export-kv" => {
                export_kv = Some(args.next().expect("--export-kv requires a file path"))
            }
            "--export-kv-dtype" => {
                export_kv_dtype = Some(
                    args.next()
                        .expect("--export-kv-dtype requires `f32` or `f16`"),
                )
            }
            "--import-kv" => {
                import_kv = Some(args.next().expect("--import-kv requires a file path"))
            }
            "--lora" => lora_path = Some(args.next().expect("--lora requires a file path")),
            "--json-schema" => {
                json_schema_path = Some(args.next().expect("--json-schema requires a file path"))
            }
            "--regex" => regex_pattern = Some(args.next().expect("--regex requires a pattern")),
            "--save-state" => {
                save_state = Some(args.next().expect("--save-state requires a file path"))
            }
            "--load-state" => {
                load_state = Some(args.next().expect("--load-state requires a file path"))
            }
            "--state-dtype" => {
                state_dtype = Some(args.next().expect("--state-dtype requires `f32` or `f16`"))
            }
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
            "--model" => {
                model_spec = Some(
                    args.next()
                        .expect("--model requires a repo spec, e.g. org/repo:file.gguf"),
                )
            }
            "--quickstart" => quickstart = true,
            "--max-tokens" => {
                let raw = args.next().expect("--max-tokens requires a number");
                max_tokens = raw.parse().unwrap_or_else(|_| {
                    panic!("--max-tokens must be a positive integer, got {raw:?}")
                });
            }
            "--temperature" => {
                let raw = args.next().expect("--temperature requires a number");
                temperature = raw
                    .parse()
                    .unwrap_or_else(|_| panic!("--temperature must be a number, got {raw:?}"));
            }
            "--top-k" => {
                let raw = args.next().expect("--top-k requires a number");
                top_k =
                    Some(raw.parse().unwrap_or_else(|_| {
                        panic!("--top-k must be a positive integer, got {raw:?}")
                    }));
            }
            "--top-p" => {
                let raw = args.next().expect("--top-p requires a number");
                top_p = Some(
                    raw.parse()
                        .unwrap_or_else(|_| panic!("--top-p must be a number, got {raw:?}")),
                );
            }
            "--seed" => {
                let raw = args.next().expect("--seed requires a number");
                seed = Some(raw.parse().unwrap_or_else(|_| {
                    panic!("--seed must be a non-negative integer, got {raw:?}")
                }));
            }
            other => positional.push(other.to_string()),
        }
    }
    let mut sampling = reflex_engine::sampling::SamplingParams {
        temperature,
        top_k,
        top_p,
        seed,
        json_schema: None,
        regex: None,
        stop_token_ids: Vec::new(),
    };
    if quickstart && model_spec.is_some() {
        panic!("--quickstart and --model cannot be combined in the same run");
    }
    let mut positional = positional.into_iter();
    let (gguf_path, prompt) = match resolve_model_flag(model_spec.as_deref(), quickstart) {
        Some(resolved_path) => (resolved_path, positional.next()),
        None => {
            let gguf_path = positional.next().unwrap_or_else(|| {
                panic!(
                    "usage: reflex generate <path-to-gguf> [prompt] [--max-tokens N] [--export-kv <file>] [--json-schema <file> | --regex <pattern>] [--lora <adapter.gguf>] [--weights f16|f32] [--save-state <file> [--state-dtype f32|f16]] [--load-state <file>] [--signing-key <der> [--attestation-out <file>] [--audit-log <file>]] | \
                     reflex generate --model <org/repo:file.gguf> [prompt] | reflex generate --quickstart [prompt]"
                )
            });
            (gguf_path, positional.next())
        }
    };
    let prompt = prompt.unwrap_or_else(|| "Once upon a time".to_string());
    if max_tokens == 0 {
        panic!("--max-tokens must be at least 1");
    }
    if export_kv.is_some() && import_kv.is_some() {
        panic!("--export-kv and --import-kv cannot be combined in the same run");
    }
    if export_kv.is_some() && json_schema_path.is_some() {
        panic!("--json-schema can't be combined with --export-kv: the export keeps the state after the prompt, before any value is generated");
    }
    if export_kv.is_some() && max_tokens != 1 {
        panic!("--export-kv only captures the cache after the initial prompt pass -- omit --max-tokens (defaults to 1) when exporting");
    }
    if regex_pattern.is_some() && json_schema_path.is_some() {
        panic!("--regex and --json-schema are mutually exclusive constraints");
    }
    if save_state.is_some() && load_state.is_some() {
        panic!("--save-state and --load-state cannot be combined in the same run");
    }
    if save_state.is_some() && export_kv.is_some() {
        panic!("--save-state and --export-kv both capture the post-prompt state; pass only one");
    }
    if load_state.is_some() && import_kv.is_some() {
        panic!("--load-state and --import-kv both resume from a saved state; pass only one");
    }
    if save_state.is_some() && json_schema_path.is_some() {
        panic!("--save-state can't be combined with --json-schema: the state is captured after the prompt, before any value is generated");
    }
    if save_state.is_some() && max_tokens != 1 {
        panic!("--save-state captures the state after the initial prompt pass -- omit --max-tokens (defaults to 1) when saving");
    }
    if state_dtype.is_some() && save_state.is_none() {
        panic!("--state-dtype applies only with --save-state");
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
        #[cfg(feature = "attestation")]
        if save_state.is_some() {
            panic!("--signing-key attests a generation; it cannot be combined with --save-state");
        }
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

    let export_dtype = match (&export_kv_dtype, &export_kv) {
        (None, _) => model.kv_cache_dtype(),
        (Some(_), None) => crate::fail("--export-kv-dtype", "applies only with --export-kv"),
        (Some(d), Some(_)) => {
            kv_io::KvDtype::parse(d).unwrap_or_else(|e| crate::fail("--export-kv-dtype", e))
        }
    };
    if let Some(export_path) = &export_kv {
        let kind = match model.architecture_kind() {
            ArchitectureKind::Hybrid => "hybrid",
            ArchitectureKind::Dense => "dense",
            ArchitectureKind::Mla => "mla",
            ArchitectureKind::Gemma4 => {
                crate::fail("--export-kv failed", "not supported for Gemma 4 models yet")
            }
            ArchitectureKind::GraniteHybrid => crate::fail(
                "--export-kv failed",
                "not supported for granitehybrid (Granite 4.0-H) models yet",
            ),
        };
        // `Model::generate_capture_kv` with the file's dtype: one token after the
        // prompt, then the state right after the prompt.
        let (token_ids, text, state, _) = model
            .generate_pin_prefix(
                &prompt,
                reflex_engine::model::Resume::Fresh,
                &reflex_engine::sampling::SamplingParams::default(),
                |_logits| {},
                |_id, _text| {},
            )
            .unwrap_or_else(|e| crate::fail("--export-kv failed", e));
        let cache = model
            .download_prefix_as(&state, export_dtype)
            .unwrap_or_else(|e| crate::fail("--export-kv failed", e));
        drop(state);
        let start = Instant::now();
        kv_io::export_kv(export_path, &cache)
            .unwrap_or_else(|e| crate::fail("failed to export KV cache", e));
        let write_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (seq_len, num_layers) = cache.shape();
        print_kv_export_ok(json, export_path, kind, seq_len, num_layers);
        let (token_id, text) = (token_ids[0], text);
        let elapsed = t0.elapsed();
        let energy_measurement = sampler.measure();
        let prompt_eval_ms = elapsed.as_secs_f64() * 1000.0 - model_ready_ms;
        let process_start_to_first_token_ms = elapsed.as_secs_f64() * 1000.0;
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
            reflex_engine::cli_output::print_json_line(
                &reflex_engine::cli_output::GenerateResultJson {
                    schema_version: reflex_engine::cli_output::SCHEMA_VERSION,
                    process_start_to_first_token_ms,
                    process_start_to_last_token_ms: None,
                    gguf_open_ms,
                    cuda_init_ms,
                    model_load_ms,
                    prompt_eval_ms,
                    num_generated: None,
                    token_id,
                    token_ids: None,
                    token_text: text,
                    joules: energy_measurement.as_ref().map(|m| m.joules),
                    energy_method: energy_measurement.as_ref().map(|m| m.method.as_str()),
                    weights_dtype,
                    kv_io_ms: Some(write_ms),
                },
            );
            #[cfg(not(feature = "json-output"))]
            json_output_unavailable();
        } else {
            println!(
                "REFLEX_GENERATE_OK process_start_to_first_token_ms={process_start_to_first_token_ms:.3} gguf_open_ms={gguf_open_ms:.3} cuda_init_ms={cuda_init_ms:.3} model_load_ms={model_load_ms:.3} prompt_eval_ms={prompt_eval_ms:.3} token_id={token_id} token_text={text:?}{} weights_dtype={weights_dtype} kv_io_ms={write_ms:.3}",
                energy_suffix(energy_measurement.as_ref()),
            );
        }
        let report = RunReport::collect(
            "generate",
            process_start_to_first_token_ms,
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

    if let Some(save_path) = &save_state {
        let dtype = match &state_dtype {
            None => model.kv_cache_dtype(),
            Some(d) => kv_io::KvDtype::parse(d).unwrap_or_else(|e| crate::fail("--state-dtype", e)),
        };
        let start = Instant::now();
        let model_sha = reflex_engine::snapshot::file_sha256(&gguf_path)
            .unwrap_or_else(|e| crate::fail("failed to hash the model file", e));
        let model_sha_ms = start.elapsed().as_secs_f64() * 1000.0;
        let (token_ids, text, state, _) = model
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
        let start = Instant::now();
        reflex_engine::snapshot::save(save_path, &header, &cache)
            .unwrap_or_else(|e| crate::fail("failed to save state", e));
        let write_ms = start.elapsed().as_secs_f64() * 1000.0;
        println!(
            "REFLEX_GENERATE_STATE_SAVE_OK path={save_path:?} seq_len={seq_len} num_layers={num_layers} tokens={} model_sha256={} state_write_ms={write_ms:.3} model_sha_ms={model_sha_ms:.3}",
            prompt_ids.len(),
            reflex_engine::sha256::to_hex(&model_sha),
        );
        let (token_id, text) = (token_ids[0], text);
        let elapsed = t0.elapsed();
        let energy_measurement = sampler.measure();
        let prompt_eval_ms = elapsed.as_secs_f64() * 1000.0 - model_ready_ms;
        let process_start_to_first_token_ms = elapsed.as_secs_f64() * 1000.0;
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
            reflex_engine::cli_output::print_json_line(
                &reflex_engine::cli_output::GenerateResultJson {
                    schema_version: reflex_engine::cli_output::SCHEMA_VERSION,
                    process_start_to_first_token_ms,
                    process_start_to_last_token_ms: None,
                    gguf_open_ms,
                    cuda_init_ms,
                    model_load_ms,
                    prompt_eval_ms,
                    num_generated: None,
                    token_id,
                    token_ids: None,
                    token_text: text,
                    joules: energy_measurement.as_ref().map(|m| m.joules),
                    energy_method: energy_measurement.as_ref().map(|m| m.method.as_str()),
                    weights_dtype,
                    kv_io_ms: Some(write_ms),
                },
            );
            #[cfg(not(feature = "json-output"))]
            json_output_unavailable();
        } else {
            println!(
                "REFLEX_GENERATE_OK process_start_to_first_token_ms={process_start_to_first_token_ms:.3} gguf_open_ms={gguf_open_ms:.3} cuda_init_ms={cuda_init_ms:.3} model_load_ms={model_load_ms:.3} prompt_eval_ms={prompt_eval_ms:.3} token_id={token_id} token_text={text:?}{} weights_dtype={weights_dtype} kv_io_ms={write_ms:.3}",
                energy_suffix(energy_measurement.as_ref()),
            );
        }
        let report = RunReport::collect(
            "generate",
            process_start_to_first_token_ms,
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

    let mut read_ms: Option<f64> = None;
    let imported = if let Some(path) = &load_state {
        let start = Instant::now();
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
        let kv = snapshot.kv;
        read_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        Some(kv)
    } else if let Some(path) = &import_kv {
        let start = Instant::now();
        let kv =
            kv_io::import_kv(path).unwrap_or_else(|e| crate::fail("failed to import KV cache", e));
        read_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        Some(kv)
    } else {
        None
    };
    if let Some(path) = &json_schema_path {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| crate::fail(&format!("failed to read --json-schema {path}"), e));
        sampling.json_schema = Some(
            model
                .compile_json_schema(&text)
                .unwrap_or_else(|e| crate::fail("invalid --json-schema", e)),
        );
    }
    if let Some(pattern) = &regex_pattern {
        sampling.regex = Some(
            model
                .compile_regex(pattern)
                .unwrap_or_else(|e| crate::fail("invalid --regex", e)),
        );
    }

    let mut first_token_ms: Option<f64> = None;
    let mut first_token_energy: Option<energy::EnergyMeasurement> = None;
    // `import_kv` reads only the header; the payload is read as it is
    // uploaded, so `kv_io_ms` adds the upload (`upload_ms`).
    let resume = imported.as_ref().map_or(
        reflex_engine::model::Resume::Fresh,
        reflex_engine::model::Resume::File,
    );
    let (tokens, text, upload_ms) = model
        .generate_resumed(
            &prompt,
            max_tokens,
            resume,
            &sampling,
            |_logits| {
                first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                first_token_energy = sampler.measure();
            },
            |_id, _text| {},
        )
        .unwrap_or_else(|e| {
            if let reflex_engine::error::ReflexError::GrammarDeadEnd { text, .. } = &e {
                eprintln!("partial_text={text:?}");
            }
            crate::fail(&format!("generate failed ({})", e.kind()), e)
        });
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let energy_measurement = sampler.measure();
    let prompt_eval_ms = first_token_ms.unwrap_or(total_ms) - model_ready_ms;
    let read_ms = read_ms.map(|ms| ms + upload_ms.unwrap_or(0.0));
    if std::env::var("REFLEX_GRAMMAR_PROFILE").is_ok_and(|v| v == "1") {
        if let Some(schema) = &sampling.json_schema {
            eprintln!(
                "REFLEX_GRAMMAR_PROFILE mask_ms_total={:.3}",
                schema.mask_ms_total()
            );
        }
        if let Some(regex) = &sampling.regex {
            eprintln!(
                "REFLEX_GRAMMAR_PROFILE mask_ms_total={:.3}",
                regex.mask_ms_total()
            );
        }
    }

    print_phase_report(
        json,
        gguf_open_ms,
        cuda_init_ms,
        model_load_ms,
        prompt_eval_ms,
        &e_gguf_open,
        &e_cuda_init,
        &e_model_load,
        &first_token_energy,
    );

    #[cfg(feature = "attestation")]
    if let Some(key_path) = &signing_key {
        let key = reflex_engine::attestation::SigningKey::from_file(key_path)
            .unwrap_or_else(|e| crate::fail("failed to load signing key", e));
        let model_sha = reflex_engine::snapshot::file_sha256(&gguf_path)
            .unwrap_or_else(|e| crate::fail("failed to hash the model file", e));
        let record = reflex_engine::attestation::sign(
            &reflex_engine::attestation::AttestationInput {
                kind: reflex_engine::attestation::AttestationKind::Generate,
                model_sha256: model_sha,
                prompt: &prompt,
                token_ids: &tokens,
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

    if json {
        #[cfg(feature = "json-output")]
        reflex_engine::cli_output::print_json_line(
            &reflex_engine::cli_output::GenerateResultJson {
                schema_version: reflex_engine::cli_output::SCHEMA_VERSION,
                process_start_to_first_token_ms: first_token_ms.unwrap_or(total_ms),
                process_start_to_last_token_ms: Some(total_ms),
                gguf_open_ms,
                cuda_init_ms,
                model_load_ms,
                prompt_eval_ms,
                num_generated: Some(tokens.len()),
                token_id: tokens[0],
                token_ids: Some(tokens.clone()),
                token_text: text,
                joules: energy_measurement.as_ref().map(|m| m.joules),
                energy_method: energy_measurement.as_ref().map(|m| m.method.as_str()),
                weights_dtype,
                kv_io_ms: read_ms,
            },
        );
        #[cfg(not(feature = "json-output"))]
        json_output_unavailable();
    } else {
        let token_ids: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
        println!(
            "REFLEX_GENERATE_OK process_start_to_first_token_ms={:.3} process_start_to_last_token_ms={:.3} gguf_open_ms={gguf_open_ms:.3} cuda_init_ms={cuda_init_ms:.3} model_load_ms={model_load_ms:.3} prompt_eval_ms={prompt_eval_ms:.3} num_generated={} token_id={} token_ids=[{}] token_text={text:?}{} weights_dtype={weights_dtype}{}",
            first_token_ms.unwrap_or(total_ms),
            total_ms,
            tokens.len(),
            tokens[0],
            token_ids.join(","),
            energy_suffix(energy_measurement.as_ref()),
            read_ms.map_or(String::new(), |ms| format!(" kv_io_ms={ms:.3}")),
        );
    }
    let report = RunReport::collect(
        "generate",
        first_token_ms.unwrap_or(total_ms),
        Some(total_ms),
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
