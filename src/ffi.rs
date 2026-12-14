//! Rust C-FFI surface (the "Embeddability" phase in CHANGELOG.md). Lets an external
//! orchestrator process link against this crate directly (`cdylib`/
//! `staticlib`, see Cargo.toml's `[lib]` section) and call
//! load -> generate -> free, instead of `exec`-ing `reflex generate` and
//! parsing its stdout.
//!
//! Deliberately narrow, matching this project's round-by-round precedent:
//! `reflex_load` (GGUF path, optional load-time LoRA adapter path --
//! `--lora` is load-time-only already per Phase 4 round 1, so it folds into
//! the load call rather than needing its own FFI entry point),
//! `reflex_generate` (prompt in, token ids + text out),
//! `reflex_system1_evaluate` (prompt + candidate strings in, per-candidate
//! scores/probabilities out -- see `crate::model::Model::system1_evaluate`'s
//! doc comment), `reflex_embed` (text in, embedding out, for an embedding
//! model -- see `crate::model::Model::embed`), `reflex_free`. KV state I/O is
//! exposed as caller-managed snapshots (`reflex_save_state`/`reflex_load_state`,
//! the same files as the CLI's `--save-state`/`--load-state`); the raw
//! `--export-kv`/`--import-kv` payload format stays CLI/IPC-only, a separable
//! capability an embedding host may not need.
//!
//! **Panics never cross the FFI boundary.** Every entry point wraps its body
//! in `catch_unwind` and converts both an `Err(ReflexError)` and a caught panic
//! into the same thread-local last-error convention: a message
//! (`reflex_last_error`) and a stable category (`reflex_last_error_code`, a
//! `ReflexErrorCode`) -- unwinding a Rust panic across an `extern "C"` boundary
//! is undefined behavior in the C caller. Each entry point clears both on entry,
//! so they always describe the most recent call.
//!
//! **Concurrency**: matches README's Non-goals -- `batch_size` is still
//! always 1 and there is still no request queue/scheduler inside this
//! engine. A single `ReflexModel` handle must not be used from more than
//! one thread concurrently (nothing here is `Sync`-safe); a host wanting
//! concurrency runs multiple processes/handles itself.
//!
//! **Header generation**: the C header (`include/reflex_engine.h`) is
//! generated from this file with `cbindgen` and checked in, not regenerated
//! on every build (this file changes far less often than `.cu` kernels, and
//! build.rs's nvcc invocation should not gain a second toolchain
//! dependency). Regenerate it after editing this file's public surface with:
//! `cbindgen --config cbindgen.toml --crate reflex-engine --output include/reflex_engine.h`

use crate::error::{ReflexError, ReflexErrorCode};
use crate::gguf::GgufFile;
use crate::model::{LoadOptions, Model, System1Candidate, WeightsDtype};
use cudarc::driver::CudaDevice;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, CStr, CString};
use std::os::raw::c_int;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::ptr;

/// Opaque handle to a loaded model, obtained from `reflex_load` and freed
/// with `reflex_free`. C callers only ever see a pointer to this type --
/// never its layout.
pub struct ReflexModel {
    model: Model,
    /// The load path, kept so `reflex_save_state`/`reflex_load_state` can hash
    /// the exact model file without the caller passing it again.
    gguf_path: String,
    /// A state loaded by `reflex_load_state`, reused as the prefix for every
    /// subsequent `reflex_generate` until replaced or the handle is freed.
    loaded_state: Option<crate::kv_io::ImportedKv>,
}

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
    static LAST_ERROR_CODE: Cell<ReflexErrorCode> = const { Cell::new(ReflexErrorCode::Ok) };
}

/// Called on entry to every fallible `reflex_*` function, so the last-error state
/// describes the most recent call, as `reflex_last_error` documents.
fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
    LAST_ERROR_CODE.with(|code| code.set(ReflexErrorCode::Ok));
}

fn set_last_error(e: ReflexError) {
    LAST_ERROR_CODE.with(|code| code.set(e.code()));
    set_last_error_message(e.to_string());
}

fn set_last_panic(payload: Box<dyn std::any::Any + Send>) {
    LAST_ERROR_CODE.with(|code| code.set(ReflexErrorCode::Panic));
    set_last_error_message(panic_message(payload));
}

fn set_last_error_message(msg: String) {
    // An embedded NUL would make CString::new fail outright; strip rather
    // than lose the message entirely (error text is host-controlled data --
    // a GGUF path, an error from model.rs/lora.rs -- not
    // attacker input, but still not guaranteed NUL-free).
    let sanitized = if msg.contains('\0') {
        msg.replace('\0', "")
    } else {
        msg
    };
    let c = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("reflex-engine: error message unrepresentable").unwrap());
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(c));
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("panic: {s}")
    } else {
        "panic: <non-string panic payload>".to_string()
    }
}

/// Returns the last error message set by this thread's most recent failing
/// `reflex_*` call, or NULL if the most recent call succeeded (or none
/// has run yet on this thread). The returned pointer is valid only until the
/// next `reflex_*` call on this thread -- copy it if it needs to outlive
/// that.
#[no_mangle]
pub extern "C" fn reflex_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match &*slot.borrow() {
        Some(c) => c.as_ptr(),
        None => ptr::null(),
    })
}

/// Returns the category of this thread's most recent `reflex_*` failure, or
/// `REFLEX_ERROR_CODE_OK` (0) if the most recent call succeeded (or none has run
/// yet on this thread). Use it to branch on *why* a call failed -- e.g. retry a
/// smaller request on `REFLEX_ERROR_CODE_CONTEXT_OVERFLOW`, back off on
/// `REFLEX_ERROR_CODE_OUT_OF_MEMORY` -- instead of matching `reflex_last_error`'s
/// text. Codes are stable: existing values never change meaning, and new ones are
/// only appended.
#[no_mangle]
pub extern "C" fn reflex_last_error_code() -> ReflexErrorCode {
    LAST_ERROR_CODE.with(Cell::get)
}

/// Loads a GGUF model from `gguf_path` onto CUDA device 0, optionally
/// applying a llama.cpp-format LoRA adapter from `lora_path` first (pass
/// NULL to skip -- see `Model::apply_lora`'s doc comment in `model.rs` for
/// which architectures/tensors are accepted; DeepSeek-V2/V3 MLA rejects any
/// LoRA path).
///
/// Matrix weights are stored in the dtype `REFLEX_WEIGHTS` names (`f16` or
/// `f32`), or `WeightsDtype::DEFAULT` when it is unset -- this entry point
/// takes no options struct, so the environment is how a C host picks f32.
///
/// Returns an opaque handle to free with `reflex_free`, or NULL on
/// failure (call `reflex_last_error` for why). `gguf_path` must be
/// non-NULL; `lora_path` may be NULL. Both, when non-NULL, must be
/// NUL-terminated UTF-8 C strings; this function does not take ownership of
/// either and they may be freed by the caller as soon as it returns.
///
/// # Safety
/// `gguf_path` and, when non-NULL, `lora_path` must each point to a valid
/// NUL-terminated C string readable for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn reflex_load(
    gguf_path: *const c_char,
    lora_path: *const c_char,
) -> *mut ReflexModel {
    clear_last_error();
    let result = panic::catch_unwind(AssertUnwindSafe(|| -> Result<ReflexModel, ReflexError> {
        if gguf_path.is_null() {
            return Err(ReflexError::InvalidInput(
                "reflex_load: gguf_path must not be NULL".to_string(),
            ));
        }
        let gguf_path_str = unsafe { CStr::from_ptr(gguf_path) }.to_str().map_err(|e| {
            crate::reflex_err!(
                InvalidInput,
                "reflex_load: gguf_path is not valid UTF-8: {e}"
            )
        })?;
        let lora_path_str = if lora_path.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(lora_path) }.to_str().map_err(|e| {
                crate::reflex_err!(
                    InvalidInput,
                    "reflex_load: lora_path is not valid UTF-8: {e}"
                )
            })?)
        };

        let file = GgufFile::open(gguf_path_str).map_err(|e| {
            e.rewrap(format!(
                "reflex_load: failed to open {gguf_path_str:?}: {e}"
            ))
        })?;
        crate::preflight::inspect(&file).map_err(|e| {
            e.rewrap(format!(
                "reflex_load: {gguf_path_str:?} cannot run on this build: {e}"
            ))
        })?;
        let device = CudaDevice::new(0)
            .map_err(|e| crate::gpu_err!(e, "reflex_load: failed to init CUDA device 0: {e}"))?;
        let opts = LoadOptions {
            weights: WeightsDtype::resolve(None)?,
            lora_adapter: lora_path_str.map(std::path::PathBuf::from),
        };
        let mut model = Model::load_with_options(device, &file, &opts)?;
        if let Some(lora_path_str) = lora_path_str {
            model.apply_lora(Path::new(lora_path_str))?;
        }
        Ok(ReflexModel {
            model,
            gguf_path: gguf_path_str.to_string(),
            loaded_state: None,
        })
    }));

    match result {
        Ok(Ok(handle)) => Box::into_raw(Box::new(handle)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(payload) => {
            set_last_panic(payload);
            ptr::null_mut()
        }
    }
}

/// Output of `reflex_generate`. `token_ids`/`text` are heap buffers owned
/// by this crate -- free them (and reset this struct to all-zero/NULL) with
/// `reflex_free_generate_result`, never with the C caller's own
/// `free`/`libc::free`.
#[repr(C)]
pub struct ReflexGenerateResult {
    /// Array of `num_tokens` generated token ids.
    pub token_ids: *mut u32,
    pub num_tokens: usize,
    /// NUL-terminated UTF-8 decoded text of the generated tokens.
    pub text: *mut c_char,
}

/// Runs a forward pass and up to `max_new_tokens` greedy-decoded generation
/// steps (feeding each generated id back in, stopping early on the
/// tokenizer's EOS) -- the same behavior as
/// `reflex generate <gguf> <prompt> --max-tokens <max_new_tokens>`. Starts
/// fresh unless `reflex_load_state` was called on this handle, in which case
/// `prompt` is the continuation after the loaded prefix.
///
/// `handle` must come from `reflex_load` and not have been freed yet.
/// `prompt` must be a non-NULL, NUL-terminated UTF-8 C string; `max_new_tokens`
/// must be at least 1. `out` must be a non-NULL pointer to a
/// `ReflexGenerateResult` the caller owns (its initial contents are
/// ignored, not read).
///
/// On success, fills `*out` and returns 0 -- the caller must eventually pass
/// `out` to `reflex_free_generate_result`. On failure, leaves `*out`
/// untouched and returns -1 (call `reflex_last_error` for why).
///
/// # Safety
/// `handle` must be a live pointer from `reflex_load`, not yet freed, and not
/// used concurrently from another thread. `prompt` must point to a valid
/// NUL-terminated C string readable for the duration of this call. `out`
/// must point to writable, properly aligned `ReflexGenerateResult` storage.
#[no_mangle]
pub unsafe extern "C" fn reflex_generate(
    handle: *mut ReflexModel,
    prompt: *const c_char,
    max_new_tokens: usize,
    out: *mut ReflexGenerateResult,
) -> c_int {
    clear_last_error();
    let result = panic::catch_unwind(AssertUnwindSafe(
        || -> Result<ReflexGenerateResult, ReflexError> {
            if handle.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_generate: handle must not be NULL".to_string(),
                ));
            }
            if prompt.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_generate: prompt must not be NULL".to_string(),
                ));
            }
            if out.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_generate: out must not be NULL".to_string(),
                ));
            }
            if max_new_tokens == 0 {
                return Err(ReflexError::InvalidInput(
                    "reflex_generate: max_new_tokens must be at least 1".to_string(),
                ));
            }
            let prompt_str = unsafe { CStr::from_ptr(prompt) }.to_str().map_err(|e| {
                crate::reflex_err!(
                    InvalidInput,
                    "reflex_generate: prompt is not valid UTF-8: {e}"
                )
            })?;
            let handle = unsafe { &*handle };
            let model = &handle.model;

            let (tokens, text) = model.generate(
                prompt_str,
                max_new_tokens,
                handle.loaded_state.as_ref(),
                &crate::sampling::SamplingParams::default(),
                |_logits| {},
                |_id, _text| {},
            )?;

            let mut boxed_tokens = tokens.into_boxed_slice();
            let token_ids = boxed_tokens.as_mut_ptr();
            let num_tokens = boxed_tokens.len();
            std::mem::forget(boxed_tokens);

            let text_c =
                CString::new(text.replace('\0', "")).unwrap_or_else(|_| CString::new("").unwrap());

            Ok(ReflexGenerateResult {
                token_ids,
                num_tokens,
                text: text_c.into_raw(),
            })
        },
    ));

    match result {
        Ok(Ok(r)) => {
            unsafe { ptr::write(out, r) };
            0
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(payload) => {
            set_last_panic(payload);
            -1
        }
    }
}

/// Captures the KV state after `prompt` and writes a self-describing state file
/// to `state_path` (see `crate::snapshot` for the format). The file records the
/// model's GGUF SHA-256, architecture, weight dtype and the exact prompt token
/// ids; `reflex_load_state` rejects it unless all of them match.
///
/// This is caller-managed state: the engine does not remember, name or index
/// the file after this call. Returns 0 on success, -1 on failure (call
/// `reflex_last_error`).
///
/// # Safety
/// `handle` must be live and not used concurrently. `prompt` and `state_path`
/// must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn reflex_save_state(
    handle: *mut ReflexModel,
    prompt: *const c_char,
    state_path: *const c_char,
) -> c_int {
    clear_last_error();
    let result = panic::catch_unwind(AssertUnwindSafe(|| -> Result<(), ReflexError> {
        if handle.is_null() {
            return Err(ReflexError::InvalidInput(
                "reflex_save_state: handle must not be NULL".to_string(),
            ));
        }
        let prompt_str = unsafe { CStr::from_ptr(prompt) }.to_str().map_err(|e| {
            crate::reflex_err!(
                InvalidInput,
                "reflex_save_state: prompt is not valid UTF-8: {e}"
            )
        })?;
        let path = unsafe { CStr::from_ptr(state_path) }
            .to_str()
            .map_err(|e| {
                crate::reflex_err!(
                    InvalidInput,
                    "reflex_save_state: state_path is not valid UTF-8: {e}"
                )
            })?;
        let handle = unsafe { &*handle };
        let model = &handle.model;
        let model_sha = crate::snapshot::file_sha256(&handle.gguf_path)?;
        let (_ids, _text, state, _) = model.generate_pin_prefix(
            prompt_str,
            crate::model::Resume::Fresh,
            &crate::sampling::SamplingParams::default(),
            |_logits| {},
            |_id, _text| {},
        )?;
        let prompt_ids = model.encode_prompt_ids(prompt_str)?;
        let cache = model.download_prefix_as(&state, model.kv_cache_dtype())?;
        drop(state);
        crate::snapshot::save(
            path,
            &crate::snapshot::SnapshotHeader {
                arch: model.architecture_kind().as_str().to_string(),
                quant: model.weights_dtype().as_str().to_string(),
                model_sha256: model_sha,
                prefix_text: prompt_str.to_string(),
                token_ids: prompt_ids,
            },
            &cache,
        )
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(payload) => {
            set_last_panic(payload);
            -1
        }
    }
}

/// Loads a state file written by `reflex_save_state` and uses it as the prefix
/// for every subsequent `reflex_generate` on this handle. `prompt` passed to
/// those calls is then the continuation after the saved prefix, exactly as with
/// the CLI's `--load-state`.
///
/// The state is validated against this handle's model file, architecture,
/// weight dtype and tokenizer before it is accepted. Returns 0 on success, -1
/// on failure (call `reflex_last_error`).
///
/// # Safety
/// `handle` must be live and not used concurrently. `state_path` must be a
/// valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn reflex_load_state(
    handle: *mut ReflexModel,
    state_path: *const c_char,
) -> c_int {
    clear_last_error();
    let result = panic::catch_unwind(AssertUnwindSafe(|| -> Result<(), ReflexError> {
        if handle.is_null() {
            return Err(ReflexError::InvalidInput(
                "reflex_load_state: handle must not be NULL".to_string(),
            ));
        }
        let path = unsafe { CStr::from_ptr(state_path) }
            .to_str()
            .map_err(|e| {
                crate::reflex_err!(
                    InvalidInput,
                    "reflex_load_state: state_path is not valid UTF-8: {e}"
                )
            })?;
        let handle = unsafe { &mut *handle };
        let model_sha = crate::snapshot::file_sha256(&handle.gguf_path)?;
        let snapshot = crate::snapshot::load(path)?;
        snapshot.validate_for(&handle.model, &model_sha)?;
        handle.loaded_state = Some(snapshot.kv);
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(payload) => {
            set_last_panic(payload);
            -1
        }
    }
}

/// Frees the buffers inside a `ReflexGenerateResult` previously filled by
/// `reflex_generate`, and zeroes the struct out. Safe to call on a
/// zeroed/all-NULL struct (no-op), and safe to call more than once on the
/// same struct for that reason -- but never on two different copies of the
/// same non-zeroed struct (double free).
///
/// # Safety
/// `result`, if non-NULL, must point to a `ReflexGenerateResult` either
/// zeroed or previously filled by `reflex_generate` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn reflex_free_generate_result(result: *mut ReflexGenerateResult) {
    if result.is_null() {
        return;
    }
    let r = unsafe { &mut *result };
    if !r.token_ids.is_null() {
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                r.token_ids,
                r.num_tokens,
            )))
        };
        r.token_ids = ptr::null_mut();
        r.num_tokens = 0;
    }
    if !r.text.is_null() {
        unsafe { drop(CString::from_raw(r.text)) };
        r.text = ptr::null_mut();
    }
}

/// One candidate's scored result within a `ReflexSystem1Result`. `text`/
/// `token_ids` are heap buffers owned by this crate, freed only via the
/// outer struct's `reflex_free_system1_result` -- never individually.
/// `score`/`probability` are relative to the candidate set in this one
/// call, not vocab-normalized log-probabilities -- see
/// `crate::model::Model::system1_evaluate`'s doc comment.
#[repr(C)]
pub struct ReflexSystem1CandidateResult {
    pub text: *mut c_char,
    pub token_ids: *mut u32,
    pub num_token_ids: usize,
    pub score: f32,
    pub probability: f32,
}

/// Output of `reflex_system1_evaluate`. `candidates` is a heap buffer
/// owned by this crate -- free it (and reset this struct to all-zero/NULL)
/// with `reflex_free_system1_result`, never with the C caller's own
/// `free`/`libc::free`. `entropy` (Shannon entropy, bits, of the `probability`
/// distribution across `candidates`) is a single confidence/escalation signal
/// alongside the per-candidate probabilities -- see
/// `crate::model::System1Response::entropy`'s doc comment.
#[repr(C)]
pub struct ReflexSystem1Result {
    pub candidates: *mut ReflexSystem1CandidateResult,
    pub num_candidates: usize,
    pub entropy: f32,
}

/// Runs System1 (single-pass, non-autoregressive candidate scoring, see
/// `crate::model::Model::system1_evaluate`'s doc comment) against `prompt`
/// for each of `num_candidates` candidate strings in `candidate_texts`. No
/// argmax-then-feedback decode loop runs -- single-token candidates are
/// scored in one batched gather-GEMV, multi-token candidates via a short
/// teacher-forced continuation. Every architecture is supported.
///
/// `handle` must come from `reflex_load` and not have been freed yet.
/// `prompt` must be a non-NULL, NUL-terminated UTF-8 C string. `candidate_texts`
/// must be a non-NULL pointer to `num_candidates` non-NULL, NUL-terminated
/// UTF-8 C string pointers, with `num_candidates` at least 1. `temperature`
/// (`1.0` = no-op) is passed through to the calibrated `probability` field
/// on each result. `out` must be a non-NULL pointer to a
/// `ReflexSystem1Result` the caller owns (its initial contents are
/// ignored, not read).
///
/// On success, fills `*out` and returns 0 -- the caller must eventually pass
/// `out` to `reflex_free_system1_result`. On failure, leaves `*out`
/// untouched and returns -1 (call `reflex_last_error` for why).
///
/// # Safety
/// `handle` must be a live pointer from `reflex_load`, not yet freed, and not
/// used concurrently from another thread. `prompt` must point to a valid
/// NUL-terminated C string readable for the duration of this call.
/// `candidate_texts` must point to `num_candidates` valid, non-NULL,
/// NUL-terminated C string pointers. `out` must point to writable, properly
/// aligned `ReflexSystem1Result` storage.
#[no_mangle]
pub unsafe extern "C" fn reflex_system1_evaluate(
    handle: *mut ReflexModel,
    prompt: *const c_char,
    candidate_texts: *const *const c_char,
    num_candidates: usize,
    temperature: f32,
    out: *mut ReflexSystem1Result,
) -> c_int {
    clear_last_error();
    let result = panic::catch_unwind(AssertUnwindSafe(
        || -> Result<ReflexSystem1Result, ReflexError> {
            if handle.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_system1_evaluate: handle must not be NULL".to_string(),
                ));
            }
            if prompt.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_system1_evaluate: prompt must not be NULL".to_string(),
                ));
            }
            if candidate_texts.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_system1_evaluate: candidate_texts must not be NULL".to_string(),
                ));
            }
            if num_candidates == 0 {
                return Err(ReflexError::InvalidInput(
                    "reflex_system1_evaluate: num_candidates must be at least 1".to_string(),
                ));
            }
            if out.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_system1_evaluate: out must not be NULL".to_string(),
                ));
            }
            let prompt_str = unsafe { CStr::from_ptr(prompt) }.to_str().map_err(|e| {
                crate::reflex_err!(
                    InvalidInput,
                    "reflex_system1_evaluate: prompt is not valid UTF-8: {e}"
                )
            })?;

            let candidate_ptrs =
                unsafe { std::slice::from_raw_parts(candidate_texts, num_candidates) };
            let candidates: Vec<System1Candidate> = candidate_ptrs
            .iter()
            .enumerate()
            .map(|(i, &ptr)| {
                if ptr.is_null() {
                    return Err(crate::reflex_err!(InvalidInput, "reflex_system1_evaluate: candidate_texts[{i}] must not be NULL"));
                }
                let text = unsafe { CStr::from_ptr(ptr) }
                    .to_str()
                    .map_err(|e| crate::reflex_err!(InvalidInput, "reflex_system1_evaluate: candidate_texts[{i}] is not valid UTF-8: {e}"))?
                    .to_string();
                Ok(System1Candidate { text })
            })
            .collect::<Result<_, ReflexError>>()?;

            let model = unsafe { &(*handle).model };
            let response = model.system1_evaluate(prompt_str, &candidates, temperature)?;
            let entropy = response.entropy;

            let mut boxed_candidates: Vec<ReflexSystem1CandidateResult> = response
                .results
                .into_iter()
                .zip(response.probabilities)
                .map(|(r, probability)| {
                    let text_c = CString::new(r.text.replace('\0', ""))
                        .unwrap_or_else(|_| CString::new("").unwrap());
                    let mut boxed_ids = r.token_ids.into_boxed_slice();
                    let token_ids = boxed_ids.as_mut_ptr();
                    let num_token_ids = boxed_ids.len();
                    std::mem::forget(boxed_ids);
                    ReflexSystem1CandidateResult {
                        text: text_c.into_raw(),
                        token_ids,
                        num_token_ids,
                        score: r.score,
                        probability,
                    }
                })
                .collect();
            let candidates_ptr = boxed_candidates.as_mut_ptr();
            let num_candidates = boxed_candidates.len();
            std::mem::forget(boxed_candidates);

            Ok(ReflexSystem1Result {
                candidates: candidates_ptr,
                num_candidates,
                entropy,
            })
        },
    ));

    match result {
        Ok(Ok(r)) => {
            unsafe { ptr::write(out, r) };
            0
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(payload) => {
            set_last_panic(payload);
            -1
        }
    }
}

/// Frees the buffers inside a `ReflexSystem1Result` previously filled by
/// `reflex_system1_evaluate` (including every candidate's own `text`/
/// `token_ids`), and zeroes the struct out. Safe to call on a zeroed/
/// all-NULL struct (no-op), and safe to call more than once on the same
/// struct for that reason -- but never on two different copies of the same
/// non-zeroed struct (double free).
///
/// # Safety
/// `result`, if non-NULL, must point to a `ReflexSystem1Result` either
/// zeroed or previously filled by `reflex_system1_evaluate` and not yet
/// freed.
#[no_mangle]
pub unsafe extern "C" fn reflex_free_system1_result(result: *mut ReflexSystem1Result) {
    if result.is_null() {
        return;
    }
    let r = unsafe { &mut *result };
    if !r.candidates.is_null() {
        let candidates = unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                r.candidates,
                r.num_candidates,
            ))
        };
        for c in candidates.into_vec() {
            if !c.text.is_null() {
                unsafe { drop(CString::from_raw(c.text)) };
            }
            if !c.token_ids.is_null() {
                unsafe {
                    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                        c.token_ids,
                        c.num_token_ids,
                    )))
                };
            }
        }
        r.candidates = ptr::null_mut();
        r.num_candidates = 0;
    }
}

/// Output of `reflex_embed`. `values` is a heap buffer owned by this crate --
/// free it (and reset this struct to all-zero/NULL) with
/// `reflex_free_embed_result`, never with the C caller's own `free`.
#[repr(C)]
pub struct ReflexEmbedResult {
    /// Array of `dims` floats: the mean-pooled, L2-normalized embedding.
    pub values: *mut f32,
    pub dims: usize,
    /// How many tokens `text` encoded to.
    pub prompt_tokens: usize,
}

/// Embeds `text` with an embedding model (a GGUF with
/// `<arch>.attention.causal = false`, e.g. Nemotron-3.5-Embed) -- the same
/// behavior as `reflex embed <gguf> <text>`. The text is embedded as given:
/// add the model's input prefix yourself (Nemotron: `"query: "` or
/// `"passage: "`). A language model fails with
/// `REFLEX_ERROR_CODE_INVALID_INPUT`, as do `reflex_generate` and
/// `reflex_system1_evaluate` on an embedding model.
///
/// `handle` must come from `reflex_load` and not have been freed yet. `text`
/// must be a non-NULL, NUL-terminated UTF-8 C string. `out` must be a
/// non-NULL pointer to a `ReflexEmbedResult` the caller owns (its initial
/// contents are ignored, not read).
///
/// On success, fills `*out` and returns 0 -- the caller must eventually pass
/// `out` to `reflex_free_embed_result`. On failure, leaves `*out` untouched
/// and returns -1 (call `reflex_last_error` for why).
///
/// # Safety
/// `handle` must be a live pointer from `reflex_load`, not yet freed, and not
/// used concurrently from another thread. `text` must point to a valid
/// NUL-terminated C string readable for the duration of this call. `out`
/// must point to writable, properly aligned `ReflexEmbedResult` storage.
#[no_mangle]
pub unsafe extern "C" fn reflex_embed(
    handle: *mut ReflexModel,
    text: *const c_char,
    out: *mut ReflexEmbedResult,
) -> c_int {
    clear_last_error();
    let result = panic::catch_unwind(AssertUnwindSafe(
        || -> Result<ReflexEmbedResult, ReflexError> {
            if handle.is_null() || text.is_null() || out.is_null() {
                return Err(ReflexError::InvalidInput(
                    "reflex_embed: handle, text and out must not be NULL".to_string(),
                ));
            }
            let text_str = unsafe { CStr::from_ptr(text) }.to_str().map_err(|e| {
                crate::reflex_err!(InvalidInput, "reflex_embed: text is not valid UTF-8: {e}")
            })?;
            let model = unsafe { &(*handle).model };
            let embedding = model.embed(text_str)?;
            let mut boxed = embedding.vector.into_boxed_slice();
            let values = boxed.as_mut_ptr();
            let dims = boxed.len();
            std::mem::forget(boxed);
            Ok(ReflexEmbedResult {
                values,
                dims,
                prompt_tokens: embedding.prompt_tokens,
            })
        },
    ));
    match result {
        Ok(Ok(r)) => {
            unsafe { ptr::write(out, r) };
            0
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(payload) => {
            set_last_panic(payload);
            -1
        }
    }
}

/// Frees the buffer inside a `ReflexEmbedResult` previously filled by
/// `reflex_embed`, and zeroes the struct out. Safe to call on a zeroed/all-NULL
/// struct (no-op), and more than once on the same struct for that reason --
/// but never on two different copies of the same non-zeroed struct.
///
/// # Safety
/// `result`, if non-NULL, must point to a `ReflexEmbedResult` either zeroed or
/// previously filled by `reflex_embed` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn reflex_free_embed_result(result: *mut ReflexEmbedResult) {
    if result.is_null() {
        return;
    }
    let r = unsafe { &mut *result };
    if !r.values.is_null() {
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                r.values, r.dims,
            )))
        };
        r.values = ptr::null_mut();
    }
    r.dims = 0;
    r.prompt_tokens = 0;
}

/// Frees a handle obtained from `reflex_load`. Safe to call with NULL
/// (no-op). The handle must not be used again afterward.
///
/// # Safety
/// `handle`, if non-NULL, must be a live pointer from `reflex_load` not yet
/// freed, and must not be in use on any other thread.
#[no_mangle]
pub unsafe extern "C" fn reflex_free(handle: *mut ReflexModel) {
    clear_last_error();
    if handle.is_null() {
        return;
    }
    let result = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(handle));
    }));
    if let Err(payload) = result {
        set_last_panic(payload);
    }
}
