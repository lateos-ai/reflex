//! Dense and MoE Qwen3 forward pass (MVP steps 1-2, see README.md's MVP
//! order): loads a GGUF file's weights, runs embedding -> every transformer
//! layer -> final RMSNorm -> LM head -> next-token choice for the *first*
//! generated token only. No KV cache reuse across separate calls, no
//! batching -- those stay permanent constraints (see README.md's
//! Non-goals) -- but next-token choice is no longer greedy-only: greedy
//! argmax is still the default and is what this project's own byte-exact-
//! vs-llama.cpp verification methodology depends on, but `crate::sampling`
//! adds temperature/top-k/top-p sampling as an explicit opt-in (sampling
//! strategy was never in README.md's permanent-constraints list, only
//! unimplemented scope). The target metric is still process-start-to-
//! first-token latency, not sustained decode throughput (see README.md's
//! "Why this exists").
//!
//! Architecture and math ported from RustFeference's own most mature, most-
//! verified model code (`rft-gpu/src/generate.rs` + `dispatch.rs` +
//! `moe.rs`, git history around commits `d8ed273` "minimal end-to-end dense
//! forward pass", `1459330` "Qwen3 architecture support", and `6a70287`
//! "qwen3moe support") as the correctness oracle, not copied wholesale:
//! RustFeference's serving/paged-KV-cache/tensor-parallel machinery is all
//! out of scope here (see MVP scope discussion) -- kernels below are
//! deliberately fresh, simple, from-scratch AOT kernels, not ports of
//! RustFeference's own (far more complex, paged/batched/fused) CUDA source.
//!
//! MoE scope (MVP step 2): naive per-token expert dispatch -- one `gemv`
//! call per selected expert per FFN matrix, no batched/grouped-by-expert
//! GEMM -- which RustFeference's own docs call the correct starting point.
//! The attention block is byte-for-byte identical between dense and MoE
//! layers (shared via `Model::forward_attn_block`); MoE only replaces the
//! single shared FFN with a router (softmax + top-k, `crate::moe::route_top_k`)
//! over per-expert-stacked SwiGLU weights. No real small `qwen3moe`-
//! architecture GGUF was available to test against, so this was verified
//! against a real (Mixtral-style, `general.architecture = "llama"`, no
//! QK-Norm) `Tiny-Moe.Q4_K_M.gguf` fixture instead -- the MoE routing/dispatch
//! math is architecture-agnostic (see `crate::moe`'s doc comment), and the
//! shared attention block already covers Qwen3's QK-Norm separately (dense
//! Qwen3 MVP step 1).
//!
//! GEMM convention throughout: `y = x @ W^T` (`nn.Linear`), where a real
//! GGUF weight tensor's parsed `shape` is `[in_features, out_features]`
//! (confirmed against RustFeference's own `parse_model_config`/`gemm_shape`
//! usage of the identical, unmodified `gguf.rs` parser this crate salvaged)
//! and its flat dequantized bytes are already row-major
//! `(out_features, in_features)` -- exactly `gemv_kernel`'s expected layout,
//! no transpose needed. A per-expert-stacked MoE tensor's shape is
//! `[in_features, out_features, expert_count]` (confirmed against
//! llama.cpp's `qwen3moe.cpp`), and expert `e`'s `in_features * out_features`
//! chunk is contiguous and already in that same 2-D layout -- see
//! `Model::gemv_expert`.
//!
//! Layout: this file holds the `Model` struct, its public API and the dispatch to
//! each architecture. `config` parses GGUF metadata into the config types,
//! `loading` uploads and dequantizes weights, `kernels` wraps the AOT CUDA kernels
//! and cuBLAS calls, and `dense` (dense and MoE Qwen3, Llama/Mistral), `hybrid`
//! (Qwen3.5 Gated DeltaNet) and `mla` (DeepSeek-V2/V3) hold each architecture's
//! loading and forward passes. All of them are `impl Model` blocks or types private
//! to this module.

use crate::aot::{self, AotKernel};
use crate::dequant;
use crate::diagnostics;
use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::lora;
use crate::moe::{route_sigmoid_logit_add, route_top_k, route_top_k_with_norm};
use crate::sampling::SamplingParams;
use crate::tokenizer::Tokenizer;
use cudarc::cublas::sys as cublas_sys;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{
    result, sys, CudaDevice, CudaSlice, CudaView, DevicePtr, DeviceRepr, DeviceSlice, LaunchAsync,
    LaunchConfig,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::ScopedJoinHandle;

mod attention_mma_causal;
mod config;
mod decode_step;
mod dense;
mod encoder;
mod gemma4;
mod granite_hybrid;
mod hybrid;
mod kernels;
mod kv_cache;
mod label_logits;
mod loading;
mod mla;
mod prefill_profile;
mod prefix;
pub mod preflight;

use self::attention_mma_causal::*;
use self::config::*;
pub use self::config::{parse_model_config, LayerConfig, MoeMetaConfig, RopeType};
use self::decode_step::*;
use self::dense::*;
pub use self::encoder::Embedding;
use self::encoder::*;
use self::gemma4::*;
use self::granite_hybrid::*;
use self::hybrid::*;
use self::kernels::*;
use self::kv_cache::*;
pub use self::label_logits::{LabelLogits, LabelPrompt, LabelPromptResult, PromptPart};
use self::loading::*;
pub use self::loading::{F16ActivationStats, LoadOptions, WeightsDtype};
use self::mla::*;
use self::prefill_profile::*;
use self::prefix::*;
pub use self::prefix::{PinnedPrefix, Resume};
use crate::error::ReflexError;

#[cfg(test)]
mod attention_decode_tests;
#[cfg(test)]
mod attention_mma_causal_tests;
#[cfg(test)]
mod attention_online_tests;
#[cfg(test)]
mod attention_tiled_dense_tests;
#[cfg(test)]
mod attention_tiled_tests;
#[cfg(test)]
mod decision_encoder_config_tests;
#[cfg(test)]
mod decision_encoder_tests;
#[cfg(test)]
mod decode_step_tests;
#[cfg(test)]
mod encoder_config_tests;
#[cfg(test)]
mod encoder_tests;
#[cfg(test)]
mod f16_kernel_tests;
#[cfg(test)]
mod gdn_rows_tests;
#[cfg(test)]
mod gemma4_config_tests;
#[cfg(test)]
mod gemma4_kernel_tests;
#[cfg(test)]
mod gemma4_model_tests;
#[cfg(test)]
mod granite_hybrid_kernel_tests;
#[cfg(test)]
mod granite_hybrid_tests;
#[cfg(test)]
mod hybrid_batching_tests;
#[cfg(test)]
mod hybrid_system1_tests;
#[cfg(test)]
mod iq_dequant_host_vs_device_tests;
#[cfg(test)]
mod kolibri_config_tests;
#[cfg(test)]
mod kolibri_forward_tests;
#[cfg(test)]
mod kv_cache_f16_tests;
#[cfg(test)]
mod kv_f16_tests;
#[cfg(test)]
mod label_logits_tests;
#[cfg(test)]
#[path = "../../reference/mamba2_reference.rs"]
mod mamba2_reference;
#[cfg(test)]
mod mla_batching_tests;
#[cfg(test)]
mod mla_widening_tests;
#[cfg(test)]
mod moe_fixture_tests;
#[cfg(test)]
mod muse_config_tests;
#[cfg(test)]
mod muse_forward_tests;
#[cfg(test)]
mod prefill_batching_tests;
#[cfg(test)]
mod quant_mma_tests;
#[cfg(test)]
mod quant_resident_tests;
#[cfg(test)]
mod qwen2_tests;
#[cfg(test)]
mod rmsnorm_tests;
#[cfg(test)]
mod rope_freqs_tests;
#[cfg(test)]
mod rope_type_tests;
#[cfg(test)]
mod system1_tests;

/// What Muse Glimmer (`muse-glimmer`) adds around the dense path's layers:
/// the weightless RMSNorm on embedding rows, and the scale and soft-cap on
/// the LM head's output. See `Model::muse` and docs/design/muse-glimmer.md.
struct MuseExtras {
    /// `hidden_size` ones: the embedding norm is `Self::rmsnorm` with this
    /// as the weight (`x * 1.0` is exact, so no weightless kernel is needed).
    ones: CudaSlice<f32>,
    /// `logit_scale`, applied to every logit before the soft-cap.
    logit_scale: f32,
    /// `final_logit_softcapping`, or `None`.
    softcap: Option<f32>,
}

impl MuseExtras {
    /// One logit through llama.cpp's op order: `x * scale`, then
    /// `x * (1 / cap)`, `tanh`, `x * cap`.
    fn finish_logit(&self, x: f32) -> f32 {
        let x = x * self.logit_scale;
        match self.softcap {
            Some(cap) => (x * (1.0 / cap)).tanh() * cap,
            None => x,
        }
    }
}

/// `rope_freqs.weight` on the device plus `rope_norm_ff_kernel`/
/// `rope_norm_ff_batch_kernel` (`kernels_cuda/rope.cu`), see `Model::rope_ff`.
struct RopeFreqFactors {
    factors: Weight,
    k: AotKernel,
    batch_k: AotKernel,
}

/// Host-side logistic sigmoid, for `qwen35moe`'s per-token shared-expert
/// gate (a single scalar per row -- see `Model::forward_hybrid_moe_ffn`).
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A loaded dense Qwen3 model, ready to [`Model::forward_prompt`] from.
pub struct Model {
    device: Arc<CudaDevice>,
    /// Handle for the batched-prefill GEMM projections (`Self::gemm`) --
    /// created once at load time with math mode pinned to
    /// `CUBLAS_PEDANTIC_MATH` (see `Self::load`'s construction site) so
    /// cuBLAS's summation order can be trusted not to silently drift from
    /// `gemv_kernel`'s naive per-row dot product via a TF32/reduced-precision
    /// tensor-core path. Only prefill (`rows > 1`) uses this; the per-token
    /// decode loop still uses `gemv_k` (a GEMM with n=1 buys nothing). The
    /// f16-weight GEMM switches it to default math for its own call only
    /// (`Self::gemm_ex_f16`).
    cublas: CudaBlas,
    rmsnorm_k: AotKernel,
    rope_k: AotKernel,
    /// Batched-prefill variant of `rope_k` (`rope_batch_kernel`,
    /// `kernels_cuda/rope.cu`) -- rotates all of a prefill batch's rows in
    /// one launch, each at its own absolute position, instead of one
    /// `rope_k` launch per row.
    rope_batch_k: AotKernel,
    /// `rope_norm_kernel` (`kernels_cuda/rope.cu`) -- the consecutive-pair
    /// ([`RopeType::Norm`]) rotation Llama/Mistral need, loaded from the same
    /// `REFLEX_KERNEL_ROPE` module as `rope_k` (unlike `MlaModel`'s separate
    /// copy). `None` for models that never use the Norm convention (hybrid,
    /// MLA), so no module lookup is paid where it isn't used.
    rope_norm_k: Option<AotKernel>,
    /// Batched-prefill variant of `rope_norm_k` (`rope_norm_batch_kernel`,
    /// `kernels_cuda/rope.cu`).
    rope_norm_batch_k: Option<AotKernel>,
    /// A generic dense/MoE file's `rope_freqs.weight` (Llama 3.1+) and the
    /// kernels that apply it; `None` for every other file. When set, every
    /// [`RopeType::Norm`] rotation through `Self::rope_at`/`Self::rope_batch`
    /// divides its frequencies by these factors.
    rope_ff: Option<RopeFreqFactors>,
    /// Muse Glimmer's embedding norm and logit scale/soft-cap; `None` for
    /// every other model. Its layers are `LayerWeights::Muse`.
    muse: Option<MuseExtras>,
    silu_k: AotKernel,
    gemv_k: AotKernel,
    /// `gemv_k` for an f16 weight matrix (`gemv_f16_kernel`, same module).
    gemv_f16_k: AotKernel,
    /// Gathers only caller-chosen output rows of a GEMV instead of every row
    /// -- System1's candidate-subset LM-head scoring (see
    /// `Self::gemv_gather`/`Self::system1_evaluate`), never used by the
    /// ordinary dense/MoE/hybrid/MLA forward paths.
    gemv_gather_k: AotKernel,
    /// `gemv_gather_k` for an f16 weight matrix (`gemv_gather_f16_kernel`).
    gemv_gather_f16_k: AotKernel,
    /// Fused Q/K/V projections (`gemv_qkv_kernel`, `kernels_cuda/gemv_fused.cu`):
    /// one launch reads x once and writes q, k, v outputs with separate weight
    /// pointers. `REFLEX_DECODE_FUSE=0` turns fusion off for A/B runs.
    gemv_qkv_k: AotKernel,
    /// `gemv_qkv_kernel` for an f16 weight matrix.
    gemv_qkv_f16_k: AotKernel,
    /// Fused gate + up FFN projections (`gemv_gate_up_kernel`, same module):
    /// one launch reads x once and writes gate, up outputs with separate weight
    /// pointers.
    gemv_gate_up_k: AotKernel,
    /// `gemv_gate_up_kernel` for an f16 weight matrix.
    gemv_gate_up_f16_k: AotKernel,
    /// `gemv_q4k_kernel` (`kernels_cuda/gemv_q4k.cu`), loaded only when the
    /// dense path keeps weights quantized (QR is the default).
    gemv_q4k_k: Option<AotKernel>,
    /// `gemv_q4k_r1_kernel` (same module): the one-row (decode) form of
    /// `gemv_q4k_k`, several output rows per warp.
    gemv_q4k_r1_k: Option<AotKernel>,
    /// `dequantize_q4k_coalesced_kernel` (same module), for the
    /// quantized-resident prefill path's scratch buffer with `--weights f32`.
    dequant_q4k_coalesced_k: Option<AotKernel>,
    /// `dequantize_q4k_coalesced_f16_kernel` (same module): the same, writing
    /// the `--weights f16` scratch buffer.
    dequant_q4k_coalesced_f16_k: Option<AotKernel>,
    /// `dequantize_q6k_coalesced_kernel`/`_f16_kernel` (same module): Q6_K
    /// layer tensors' prefill scratch, `--weights f32` and `f16`.
    dequant_q6k_coalesced_k: Option<AotKernel>,
    dequant_q6k_coalesced_f16_k: Option<AotKernel>,
    /// `gemv_q6k_kernel` (same module), for a quantized-resident LM head.
    gemv_q6k_k: Option<AotKernel>,
    /// `gemv_q6k_r1_kernel` (same module): 4 output rows per warp, faster
    /// decode path for Q6_K layer tensors and LM head in QR mode.
    gemv_q6k_r1_k: Option<AotKernel>,
    /// `kernels_cuda/gemv_q8_0.cu`, loaded only when the Gemma 4 path keeps
    /// Q8_0 weights quantized (QR is the default). `None` everywhere
    /// else, so no other architecture can reach a Q8_0 kernel.
    q8_0_k: Option<Q8_0Kernels>,
    /// Reused scratch for the quantized-resident prefill path above the fused
    /// kernel's row threshold (dequantize one weight, then cuBLAS), in the
    /// model's `--weights` dtype: `F16` read by `cublasGemmEx`, `F32` by
    /// `Sgemm`. Grown, never shrunk. See `Model::gemm`.
    quant_scratch: RefCell<Option<WeightData>>,
    /// Grouped-GEMM MoE batching (`Self::forward_layer_moe_batched`,
    /// `Self::forward_mla_moe_ffn_batched`): gathers one expert's assigned rows out of
    /// a batched-prefill hidden buffer into a contiguous group before running that
    /// group through the expert's weights as one real GEMM (`moe_gather_kernel`,
    /// `kernels_cuda/elementwise.cu`).
    moe_gather_k: AotKernel,
    /// Inverse of `moe_gather_k`: weighted scatter-add of one expert group's
    /// down-projected output back into each selected row's output slot
    /// (`moe_scatter_add_kernel`, `kernels_cuda/elementwise.cu`).
    moe_scatter_add_k: AotKernel,
    attn_k: AotKernel,
    /// Batched-prefill variant of `attn_k` (`attention_prefill_kernel`,
    /// `kernels_cuda/attention_prefill.cu`) -- scores every row of a prefill
    /// batch in one launch (grid gains a query-row dimension), each row
    /// causally masked to its own position, instead of one `attn_k` launch
    /// per row.
    attn_prefill_k: AotKernel,
    /// `attention_online_kernel` and its split-K combine kernel
    /// (`kernels_cuda/attention_online.cu`), the default attention implementation for
    /// every architecture -- see `Model::attention_online`.
    attn_online_k: AotKernel,
    attn_online_combine_k: AotKernel,
    /// Which attention kernels to launch: `REFLEX_ATTN_KERNEL` at load time.
    attn_impl: AttnImpl,
    /// Tiled batched-prefill attention, loaded lazily; see [`TiledAttnKernels`].
    attn_tiled: TiledAttnKernels,
    /// Causal tensor-core prefill attention, loaded lazily; see [`CausalMmaKernels`].
    attn_mma: CausalMmaKernels,
    /// GQA decode attention, loaded lazily; see [`DecodeAttnKernels`].
    attn_decode: DecodeAttnKernels,
    /// Fused decode norms, loaded lazily; see [`DecodeOpKernels`].
    decode_ops: DecodeOpKernels,
    /// Tensor-core prefill GEMMs on quantized-resident weights, loaded lazily;
    /// see [`QuantMmaKernels`].
    quant_mma: QuantMmaKernels,
    /// Reused buffers for the dense decode step, allocated on the first one;
    /// see `decode_step.rs`.
    decode_ws: DecodeWorkspaceSlot,
    /// The working K/V cache's element type (`REFLEX_KV_CACHE`, read at load);
    /// see `kv_cache.rs`. A `Cell` only so tests can compare both on one model.
    kv_dtype: Cell<crate::kv_io::KvDtype>,
    /// The f16 cache's own kernels, loaded the first time it needs them.
    kv_f16: KvF16Kernels,
    /// In-place residual add (`a[i] += b[i]`, see `kernels_cuda/elementwise.cu`)
    /// -- keeps residual-stream adds device-resident (Phase 2 round 2)
    /// instead of downloading both operands to host just to add two vectors.
    add_k: AotKernel,
    /// Splits Qwen3.5 hybrid Gated Attention's fused query+gate projection
    /// output into separate q/gate buffers (`split_qg_kernel`, same
    /// `kernels_cuda/elementwise.cu` module as `add_k`) -- used by
    /// `Model::forward_gated_attn_mixer`/`forward_gated_attn_mixer_batched`
    /// instead of a per-call host round trip.
    split_qg_k: AotKernel,
    /// In-place `out[i] *= sigmoid(gate[i])` (`sigmoid_gate_kernel`) -- Gated
    /// Attention's post-attention gating, row-count-agnostic like `add_k` so
    /// the same kernel serves both the decode step and batched prefill.
    sigmoid_gate_k: AotKernel,
    cfg: LayerConfig,
    layers: Vec<LayerWeights>,
    /// `k` (top-k expert count), `Some` iff this is an MoE model.
    expert_used_count: Option<usize>,
    /// Kept host-resident (unlike every other weight) for embedding lookup
    /// (host-side gather; batch is always 1 in this MVP, so a GPU gather
    /// kernel buys nothing) -- lazily dequantized row-by-row, see
    /// [`LazyTokenEmbedding`]. When no separate `output.weight` tensor
    /// exists, `lm_head` reuses this same lazy source instead of
    /// dequantizing it twice (see [`LmHead::TiedLazy`]/
    /// `Model::lm_head_resident`/`Model::gemv_gather_lm_head`).
    token_embd: LazyTokenEmbedding,
    /// Kept alive past load solely so [`Self::lm_head_resident`] can
    /// dequantize a tied `token_embd`/`lm_head` on-device on first use
    /// (`dequantize_tensor_to_device`, the same on-device path every other
    /// weight tensor uses) instead of falling back to a slow host-side
    /// dequant loop. `RefCell` because `lm_head_resident` takes `&self`; safe
    /// without further synchronization for the same reason `LmHead::TiedLazy`'s
    /// `OnceLock` is -- this project never runs more than one request at a
    /// time (see docs/DEVELOPMENT.md's Non-goals).
    dequant_kernels: DequantKernels,
    dequant_pipeline: RefCell<WeightLoadPipeline>,
    output_norm: Weight,
    lm_head: LmHead,
    /// Element type of the matrix weights (`LoadOptions::weights`). The tied
    /// LM head's lazy upload and System1's compact row gather follow it too.
    weights_dtype: WeightsDtype,
    /// Whether matrix weights loaded quantized-resident (`WeightData::Quant`
    /// in an arena). False for paths without QR or with `REFLEX_QUANT_RESIDENT=0`.
    quant_resident: bool,
    /// Two `u32`s the f16 activation cast folds into: max |x| (as f32 bits)
    /// and the saturated-element count. See [`Self::f16_activation_stats`].
    f16_act_stats: CudaSlice<u32>,
    tokenizer: Tokenizer,
    /// The vocabulary trie `json_schema` masking walks, built on the first
    /// constrained request (see [`Self::token_picker`]), so cold start and
    /// unconstrained requests never pay for it.
    grammar_index: std::cell::OnceCell<crate::grammar::TokenIndex>,
    /// `Some` iff this is a Qwen3.5 hybrid model (see `Self::load_hybrid`);
    /// `cfg`/`layers`/`expert_used_count` above are unused garbage in that
    /// case (`forward_prompt` branches on this before touching them).
    hybrid: Option<HybridModel>,
    /// `Some` iff this is a DeepSeek-V2/V3 MLA model (see `Self::load_mla`); like
    /// `hybrid`, `cfg`/`layers`/`expert_used_count` are unused garbage in that case.
    mla: Option<MlaModel>,
    /// `Some` iff this is a Gemma 4 model (see `Self::load_gemma4`); like
    /// `hybrid`, `cfg`/`layers`/`expert_used_count` are unused in that case.
    gemma4: Option<Gemma4Model>,
    /// `Some` iff this is a Granite 4.0-H model (see
    /// `Self::load_granite_hybrid`); like `hybrid`, `cfg`/`layers`/
    /// `expert_used_count` are unused in that case.
    granite: Option<GraniteHybridModel>,
    /// `Some` iff this is an embedding model (`<arch>.attention.causal =
    /// false`, dense path only; see `encoder.rs`): attention is bidirectional
    /// and [`Self::embed`] is the only entry point.
    encoder: Option<EncoderModel>,
}

/// Which forward path a loaded [`Model`] dispatches to -- used by callers
/// (currently `reflex generate`'s `--export-kv`/`--import-kv` handling) that
/// need to pick an architecture-specific KV-cache capture/resume function
/// without reaching into `Model`'s private `hybrid`/`mla` fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchitectureKind {
    Dense,
    Hybrid,
    Mla,
    Gemma4,
    GraniteHybrid,
}

impl ArchitectureKind {
    /// Stable identifier used in snapshots and diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            ArchitectureKind::Dense => "dense",
            ArchitectureKind::Hybrid => "hybrid",
            ArchitectureKind::Mla => "mla",
            ArchitectureKind::Gemma4 => "gemma4",
            ArchitectureKind::GraniteHybrid => "granitehybrid",
        }
    }
}

/// One candidate continuation to score against a shared prompt, for
/// [`Model::system1_evaluate`]. `text` is tokenized as `prompt + text` and
/// diffed against `encode(prompt)` -- never tokenized standalone (see
/// `Model::resolve_candidate_token_ids`).
#[derive(Debug, Clone)]
pub struct System1Candidate {
    pub text: String,
}

/// One candidate's scored result from [`Model::system1_evaluate`]. `score`
/// is the sum of each resolved token's raw gathered lm_head logit -- the
/// first token's from the shared prefill hidden state, any subsequent ones
/// (multi-token candidates only) from a teacher-forced continuation feeding
/// the KNOWN candidate token, never sampled. `score` is NOT a
/// vocab-normalized log-probability -- it is only meaningful relative to
/// other candidates in the SAME `system1_evaluate` call; see
/// [`System1Response::probabilities`] for a calibrated distribution over
/// just this candidate set.
#[derive(Debug, Clone)]
pub struct System1CandidateResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub score: f32,
}

/// Result of [`Model::system1_evaluate`].
#[derive(Debug, Clone)]
pub struct System1Response {
    /// Same order as the `candidates` slice passed to `system1_evaluate`.
    pub results: Vec<System1CandidateResult>,
    /// `crate::calibration::softmax_scores_with_temperature` over `results[i].score`.
    pub probabilities: Vec<f32>,
    /// `crate::calibration::shannon_entropy` of `probabilities` (bits) -- `0.0` when
    /// one candidate completely dominates, `log2(probabilities.len())` when every
    /// candidate is equally likely. A single scalar confidence/escalation signal
    /// alongside the raw distribution.
    pub entropy: f32,
}

impl Model {
    pub fn architecture_kind(&self) -> ArchitectureKind {
        if self.hybrid.is_some() {
            ArchitectureKind::Hybrid
        } else if self.mla.is_some() {
            ArchitectureKind::Mla
        } else if self.gemma4.is_some() {
            ArchitectureKind::Gemma4
        } else if self.granite.is_some() {
            ArchitectureKind::GraniteHybrid
        } else {
            ArchitectureKind::Dense
        }
    }

    /// Number of tokens `prompt` encodes to with this model's tokenizer
    /// (BOS not included) -- a narrow, derived-value accessor for callers
    /// like `reflex bench` that need to report actual prompt length,
    /// without exposing the private `tokenizer` field itself.
    pub fn encoded_prompt_len(&self, prompt: &str) -> Result<usize, ReflexError> {
        Ok(self.tokenizer.encode(prompt)?.len())
    }

    /// The ids `prompt` encodes to (BOS not included), for snapshot validation
    /// and callers that must record exactly what a state was built from.
    pub fn encode_prompt_ids(&self, prompt: &str) -> Result<Vec<u32>, ReflexError> {
        self.tokenizer.encode(prompt)
    }

    /// The ids `prompt` encodes to as a fresh prompt (BOS not included).
    #[cfg(all(test, feature = "ipc"))]
    pub(crate) fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>, ReflexError> {
        self.tokenizer.encode(prompt)
    }

    /// Each of `parts`' ids as a chain of requests encodes them, each resuming
    /// after the parts before it (BOS not included): for tests that check a
    /// split falls on a token boundary.
    #[cfg(all(test, feature = "ipc"))]
    pub(crate) fn encode_split(&self, parts: &[&str]) -> Result<Vec<Vec<u32>>, ReflexError> {
        let mut after_special = true;
        parts
            .iter()
            .map(|p| {
                let ids = self.tokenizer.encode_continuation(p, after_special)?;
                after_special = self.tokenizer.ends_after_special(p, after_special);
                Ok(ids)
            })
            .collect()
    }

    /// Compiles a `json_schema` for generation with this model
    /// (`SamplingParams::json_schema`). Errs with `InvalidInput` on a schema
    /// outside the supported subset (see `crate::grammar`), or one this model's
    /// tokenizer can't produce.
    pub fn compile_json_schema(
        &self,
        text: &str,
    ) -> Result<Arc<crate::grammar::JsonSchema>, ReflexError> {
        let schema = crate::grammar::JsonSchema::compile(text)?;
        schema.check_tokenizer(&self.tokenizer)?;
        Ok(Arc::new(schema))
    }

    /// Compiles a regular expression (see [`crate::grammar::RegexSchema`]) for
    /// generation. Errs with `InvalidInput` on syntax outside the supported
    /// subset or a tokenizer that can't end a constrained value.
    pub fn compile_regex(
        &self,
        text: &str,
    ) -> Result<Arc<crate::grammar::RegexSchema>, ReflexError> {
        let regex = crate::grammar::RegexSchema::compile(text)?;
        regex.check_tokenizer(&self.tokenizer)?;
        Ok(Arc::new(regex))
    }

    /// Time spent building the `json_schema` vocabulary index and its trie node
    /// count, or `None` if no constrained request has built it yet.
    pub fn grammar_index_stats(&self) -> Option<(f64, usize)> {
        self.grammar_index
            .get()
            .map(|i| (i.build_ms, i.node_count()))
    }

    /// One generation's token chooser (`crate::sampling::TokenPicker`). The first
    /// `json_schema` request builds the vocabulary index and keeps it.
    pub(crate) fn token_picker<'a>(
        &'a self,
        sampling: &'a SamplingParams,
    ) -> Result<crate::sampling::TokenPicker<'a>, ReflexError> {
        if sampling.json_schema.is_some() && sampling.regex.is_some() {
            return Err(crate::reflex_err!(
                InvalidInput,
                "json_schema and regex are mutually exclusive constraints"
            ));
        }
        let constraint = if sampling.json_schema.is_none() && sampling.regex.is_none() {
            None
        } else {
            let mut built = false;
            let index = self.grammar_index.get_or_init(|| {
                built = true;
                crate::grammar::TokenIndex::build(&self.tokenizer)
            });
            // `REFLEX_GRAMMAR_PROFILE=1`: the build isn't in `mask_ms_total`.
            if built && std::env::var("REFLEX_GRAMMAR_PROFILE").is_ok_and(|v| v == "1") {
                eprintln!(
                    "REFLEX_GRAMMAR_PROFILE index_build_ms={:.3} nodes={}",
                    index.build_ms,
                    index.node_count()
                );
            }
            Some(match (&sampling.json_schema, &sampling.regex) {
                (Some(schema), None) => crate::grammar::Constrained::new(schema, index)?,
                (None, Some(regex)) => crate::grammar::Constrained::new_regex(regex, index)?,
                _ => unreachable!("checked above"),
            })
        };
        Ok(crate::sampling::TokenPicker::new(
            sampling,
            constraint,
            self.tokenizer.eos_token_id,
        ))
    }

    /// Decodes each id in `ids` to its own individual text piece (unlike
    /// `Model::generate`'s combined whole-sequence `text`, which merges every
    /// generated id's bytes into one string) -- for callers like
    /// `check_correctness` that want to display/compare each generated token
    /// separately, without exposing the private `tokenizer` field itself.
    pub fn decode_tokens(&self, ids: &[u32]) -> Vec<String> {
        ids.iter().map(|&id| self.tokenizer.decode(&[id])).collect()
    }

    /// Applies a llama.cpp-format LoRA adapter GGUF (see `crate::lora`'s
    /// module doc comment for the file format and the `W' = W + scale * (B @
    /// A)` math) to this already-loaded model's GPU-resident weights, once,
    /// in place -- `crate::lora::load` does the host-side `B @ A` math and
    /// hands back a full-size delta per targeted tensor; this method only
    /// uploads each delta once and adds it in with the existing in-place-add
    /// kernel (`add_k`, launched directly with `m == n`; see
    /// `Model::add_inplace`). No new kernel, and
    /// the forward pass itself is completely unmodified afterward -- exactly
    /// the "load-time adapter application, no runtime hot-swap multiplexer"
    /// scope README.md's Non-goals section commits this feature to.
    ///
    /// Deliberately narrow (see `Self::find_lora_target_mut`'s doc comment
    /// for the exact accepted tensor set): dense/MoE attention tensors, MoE's
    /// three per-expert-stacked FFN tensors (`ffn_gate_exps`/`ffn_up_exps`/
    /// `ffn_down_exps` -- added after this round; see `lora.rs`'s module doc
    /// comment for the exact adapter format this expects and why a
    /// fused/grouped-expert LoRA representation some training frameworks
    /// produce doesn't qualify), Qwen3.5 hybrid Gated-Attention-layer
    /// tensors, and the hybrid Gated DeltaNet mixer's five 2-D
    /// Linear-shaped tensors (`attn_qkv`/`attn_gate`/`ssm_alpha`/`ssm_beta`/
    /// `ssm_out`) only. DeepSeek-V2/V3 MLA is rejected outright below,
    /// matching every other MLA-excluded feature in this codebase. Any
    /// adapter tensor that doesn't resolve to a supported base weight, or
    /// whose shape doesn't match that weight's, is a hard error -- never a
    /// silent skip.
    pub fn apply_lora(&mut self, path: &std::path::Path) -> Result<usize, ReflexError> {
        if self.gemma4.is_some() {
            return Err(ReflexError::Lora(
                "--lora is not supported for Gemma 4 models yet".to_string(),
            ));
        }
        if self.muse.is_some() {
            return Err(ReflexError::Lora(
                "--lora is not supported for muse-glimmer models yet".to_string(),
            ));
        }
        if self.granite.is_some() {
            return Err(ReflexError::Lora(
                "--lora is not supported for granitehybrid (Granite 4.0-H) models yet".to_string(),
            ));
        }
        if self.mla.is_some() {
            return Err(ReflexError::Lora(
                "--lora is not supported for DeepSeek-V2/V3 MLA models in this round -- only dense/MoE Qwen3 \
                 and the Qwen3.5 hybrid architecture are supported LoRA base models"
                    .to_string(),
            ));
        }

        let adapter = lora::load(path)?;
        // Cloned out before the loop's per-target `&mut self` borrow (via
        // `find_lora_target_mut`) starts, so the in-place-add launch below
        // doesn't need to re-borrow `self` (which `Self::add_inplace`, a
        // `&self` method, would) while that borrow is still live.
        let device = self.device.clone();
        let add_fn = self.add_k.function.clone();
        let to_f16 = AotKernel {
            function: self.dequant_kernels.f32_to_f16.function.clone(),
        };
        let to_f32 = AotKernel {
            function: self.dequant_kernels.f16_to_f32.function.clone(),
        };
        let target_dtype = self.weights_dtype;
        let q4k_dequant = self.dequant_kernels.f32.q4k.function.clone();
        let q6k_dequant = self.dequant_kernels.f32.q6k.function.clone();

        let mut applied = 0usize;
        for target in &adapter.targets {
            let delta_dev = device
                .htod_sync_copy(&target.delta)
                .map_err(|e| crate::gpu_err!(e, "upload LoRA delta for '{}': {e}", target.name))?;

            let weight = self.find_lora_target_mut(&target.name).ok_or_else(|| {
                crate::reflex_err!(Lora,
                    "LoRA adapter targets '{}' but this project's Model has no matching weight for it \
                     (dense/MoE attention+FFN including MoE's per-expert-stacked ffn_*_exps tensors, Qwen3.5 \
                     hybrid Gated-Attention-layer tensors, and the hybrid Gated DeltaNet mixer's \
                     attn_qkv/attn_gate/ssm_alpha/ssm_beta/ssm_out are the only supported LoRA targets in this \
                     round -- the mixer's remaining non-Linear state-space tensors (ssm_dt/ssm_a/ssm_conv1d/ \
                     ssm_norm), embeddings, norms, and MLA are not)",
                    target.name
                )
            })?;
            let shape_ok = match weight.shape.as_slice() {
                [in_f, out_f] => {
                    target.expert_count.is_none()
                        && *in_f as usize == target.in_features
                        && *out_f as usize == target.out_features
                }
                [in_f, out_f, expert_count] => {
                    target.expert_count == Some(*expert_count as usize)
                        && *in_f as usize == target.in_features
                        && *out_f as usize == target.out_features
                }
                _ => false,
            };
            if !shape_ok {
                return Err(crate::reflex_err!(Lora,
                    "LoRA adapter tensor '{}' has shape [in={}, out={}, experts={:?}] but the base model's tensor has shape {:?} -- wrong base model?",
                    target.name, target.in_features, target.out_features, target.expert_count, weight.shape
                ));
            }

            // The add always happens in f32. A quantized-resident target is
            // dequantized to f32 first. A target loaded as f32 for this
            // (`LoadOptions::lora_adapter`) is merged, then rounded to f16
            // once. One that is already f16 (an adapter the load wasn't told
            // about) is widened exactly, merged, and rounded again.
            materialize_f32(&device, &q4k_dequant, &q6k_dequant, weight)?;
            let data = &mut weight.data;
            if let WeightData::F16(w16) = data {
                let widened = f16_to_f32_on_device(&device, &to_f32, w16)?;
                *data = WeightData::F32(widened);
            }
            let WeightData::F32(w32) = data else {
                return Err(crate::reflex_err!(
                    Other,
                    "internal: LoRA target '{}' is not f32 after materializing",
                    target.name
                ));
            };
            let n = w32.len() as u32;
            let threads = 256u32;
            let blocks = n.div_ceil(threads).max(1);
            let launch_cfg = LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                add_fn
                    .clone()
                    // `add_kernel(a, b, n, m)`: m == n is the plain elementwise add.
                    .launch(launch_cfg, (&mut *w32, &delta_dev, n, n))
                    .map_err(|e| {
                        crate::gpu_err!(e, "LoRA add launch for '{}': {e}", target.name)
                    })?;
            }
            if target_dtype == WeightsDtype::F16 {
                let narrowed = f32_to_f16_on_device(&device, &to_f16, w32)?;
                *data = WeightData::F16(narrowed);
            }
            applied += 1;
        }

        if applied == 0 {
            return Err(ReflexError::Lora("LoRA adapter matched no tensors in the base model -- check it targets a compatible architecture/checkpoint".to_string()));
        }
        Ok(applied)
    }

    /// Locates the mutable device-resident [`Weight`] a LoRA adapter target
    /// name (`blk.{i}.{suffix}.weight`) refers to, across whichever
    /// architecture is loaded (dense/MoE via `self.layers`, Qwen3.5 hybrid
    /// via `self.hybrid`). Matches every 2-D `nn.Linear`-shaped tensor each
    /// supported layer kind has, plus MoE's three per-expert-stacked 3-D FFN
    /// tensors (`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` -- see
    /// `lora.rs`'s module doc comment for how a standard per-expert-`Linear`
    /// PEFT adapter's `lora_a`/`lora_b` end up as matching 3-D tensors after
    /// llama.cpp's `convert_lora_to_gguf.py`, and `Self::apply_lora`'s shape
    /// check for how the two are told apart). Anything outside a `blk.N.*`
    /// tensor (`token_embd`/`output`/norms), and the mixer's non-Linear
    /// state-space tensors, fall through to the `None` arm and are rejected
    /// by `Self::apply_lora` with a clear error, rather than silently
    /// mismatched or misapplied.
    ///
    /// The Gated DeltaNet mixer's `attn_qkv`/`attn_gate`/`ssm_alpha`/
    /// `ssm_beta`/`ssm_out` *are* matched here despite an earlier version of
    /// this comment calling the whole mixer "non-Linear": those five are
    /// plain 2-D `Weight`s driven by the same `gemv` every other Linear
    /// projection uses (see `forward_gated_attn_mixer`) -- only
    /// `ssm_dt`/`ssm_a`/`ssm_conv1d`/`ssm_norm` (a bias vector, a decay
    /// vector, a conv1d kernel, and a norm weight -- none of them a PEFT
    /// `nn.Linear` module, confirmed by a real downloaded adapter's tensor
    /// names never including any of the four) are genuinely non-Linear and
    /// stay unmatched. Confirmed against a real adapter
    /// (`Tilakoid/qwen3.5-0.8b-hoasa-lora`, targets `Qwen/Qwen3.5-0.8B`
    /// exactly): its safetensors header's `linear_attn.in_proj_qkv` /
    /// `.in_proj_z` / `.in_proj_a` / `.in_proj_b` / `.out_proj` module names
    /// map onto `attn_qkv` / `attn_gate` / `ssm_alpha` / `ssm_beta` /
    /// `ssm_out` respectively (llama.cpp's `convert_lora_to_gguf.py` reuses
    /// the base model's own name-mapping table, so the GGUF base tensor
    /// names line up with this project's own base-model loader above).
    fn find_lora_target_mut(&mut self, name: &str) -> Option<&mut Weight> {
        let rest = name.strip_prefix("blk.")?;
        let (idx_str, rest) = rest.split_once('.')?;
        let idx: usize = idx_str.parse().ok()?;
        let suffix = rest.strip_suffix(".weight")?;

        if let Some(hybrid) = &mut self.hybrid {
            let layer = hybrid.layers.get_mut(idx)?;
            return match (layer, suffix) {
                (HybridLayerWeights::GatedAttention(l), "attn_q") => Some(&mut l.attn_q),
                (HybridLayerWeights::GatedAttention(l), "attn_k") => Some(&mut l.attn_k),
                (HybridLayerWeights::GatedAttention(l), "attn_v") => Some(&mut l.attn_v),
                (HybridLayerWeights::GatedAttention(l), "attn_output") => Some(&mut l.attn_output),
                (HybridLayerWeights::GatedAttention(l), "ffn_gate" | "ffn_up" | "ffn_down") => {
                    l.ffn.dense_weight_mut(suffix)
                }
                (HybridLayerWeights::GatedDeltaNet(l), "ffn_gate" | "ffn_up" | "ffn_down") => {
                    l.ffn.dense_weight_mut(suffix)
                }
                (HybridLayerWeights::GatedDeltaNet(l), "attn_qkv") => Some(&mut l.attn_qkv),
                (HybridLayerWeights::GatedDeltaNet(l), "attn_gate") => Some(&mut l.attn_gate),
                (HybridLayerWeights::GatedDeltaNet(l), "ssm_alpha") => Some(&mut l.ssm_alpha),
                (HybridLayerWeights::GatedDeltaNet(l), "ssm_beta") => Some(&mut l.ssm_beta),
                (HybridLayerWeights::GatedDeltaNet(l), "ssm_out") => Some(&mut l.ssm_out),
                _ => None,
            };
        }

        let layer = self.layers.get_mut(idx)?;
        match (layer, suffix) {
            (LayerWeights::Dense(l), "attn_q") => Some(&mut l.attn_q),
            (LayerWeights::Dense(l), "attn_k") => Some(&mut l.attn_k),
            (LayerWeights::Dense(l), "attn_v") => Some(&mut l.attn_v),
            (LayerWeights::Dense(l), "attn_output") => Some(&mut l.attn_output),
            (LayerWeights::Dense(l), "ffn_gate") => Some(&mut l.ffn_gate),
            (LayerWeights::Dense(l), "ffn_up") => Some(&mut l.ffn_up),
            (LayerWeights::Dense(l), "ffn_down") => Some(&mut l.ffn_down),
            (LayerWeights::Moe(l), "attn_q") => Some(&mut l.attn_q),
            (LayerWeights::Moe(l), "attn_k") => Some(&mut l.attn_k),
            (LayerWeights::Moe(l), "attn_v") => Some(&mut l.attn_v),
            (LayerWeights::Moe(l), "attn_output") => Some(&mut l.attn_output),
            (LayerWeights::Moe(l), "ffn_gate_exps") => Some(&mut l.ffn_gate_exps),
            (LayerWeights::Moe(l), "ffn_up_exps") => Some(&mut l.ffn_up_exps),
            (LayerWeights::Moe(l), "ffn_down_exps") => Some(&mut l.ffn_down_exps),
            (LayerWeights::Kolibri(l), "attn_q") => Some(&mut l.attn_q),
            (LayerWeights::Kolibri(l), "attn_k") => Some(&mut l.attn_k),
            (LayerWeights::Kolibri(l), "attn_v") => Some(&mut l.attn_v),
            (LayerWeights::Kolibri(l), "attn_output") => Some(&mut l.attn_output),
            (LayerWeights::Kolibri(l), "ffn_gate_exps") => Some(&mut l.ffn_gate_exps),
            (LayerWeights::Kolibri(l), "ffn_up_exps") => Some(&mut l.ffn_up_exps),
            (LayerWeights::Kolibri(l), "ffn_down_exps") => Some(&mut l.ffn_down_exps),
            (LayerWeights::Kolibri(l), "ffn_gate_shexp") => Some(&mut l.ffn_gate_shexp),
            (LayerWeights::Kolibri(l), "ffn_up_shexp") => Some(&mut l.ffn_up_shexp),
            (LayerWeights::Kolibri(l), "ffn_down_shexp") => Some(&mut l.ffn_down_shexp),
            _ => None,
        }
    }

    /// [`Self::load_with_options`] with the weights dtype from `REFLEX_WEIGHTS`
    /// (or [`WeightsDtype::DEFAULT`]) and no LoRA adapter.
    pub fn load(device: Arc<CudaDevice>, file: &GgufFile) -> Result<Self, ReflexError> {
        let opts = LoadOptions {
            weights: WeightsDtype::resolve(None)?,
            lora_adapter: None,
        };
        Self::load_with_options(device, file, &opts)
    }

    /// Loads `file` with matrix weights stored as `opts.weights`. When
    /// `opts.lora_adapter` names the adapter the caller is about to pass to
    /// [`Self::apply_lora`], the weights it targets are loaded as `f32`, so the
    /// merge happens in f32 and is rounded to f16 once, afterwards.
    pub fn load_with_options(
        device: Arc<CudaDevice>,
        file: &GgufFile,
        opts: &LoadOptions,
    ) -> Result<Self, ReflexError> {
        let policy = WeightPolicy::from_options(opts)?;
        diagnostics::check_kernel_compute_capability(&device)?;
        let architecture = file
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        // Reject an unsupported f16 KV cache before loading any weights.
        if kv_dtype_from_env()? == crate::kv_io::KvDtype::F16
            && matches!(architecture, "gemma4" | "granitehybrid")
        {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "REFLEX_KV_CACHE=f16 is not supported for {architecture}; use the default f32 cache"
            ));
        }
        let model = if architecture == "qwen35" || architecture == "qwen35moe" {
            Self::load_hybrid(device, file, &policy)?
        } else if architecture == "deepseek2" {
            Self::load_mla(device, file, &policy)?
        } else if architecture == "gemma4" {
            Self::load_gemma4(device, file, &policy)?
        } else if architecture == "granitehybrid" {
            Self::load_granite_hybrid(device, file, &policy)?
        } else {
            // `kolibri1` also goes through the dense/MoE path, as its own layer
            // variant (`LayerWeights::Kolibri`).
            Self::load_dense(device, file, &policy)?
        };
        model.check_kv_dtype_supported()?;
        Ok(model)
    }

    /// The element type this model's matrix weights are stored in.
    pub fn weights_dtype(&self) -> WeightsDtype {
        self.weights_dtype
    }

    /// Whether this load kept its matrix weights quantized-resident, the
    /// same value `REFLEX_LOAD_PROFILE` prints as `quant_resident`.
    pub fn quant_resident(&self) -> bool {
        self.quant_resident
    }

    /// The range of every prefill activation cast to f16 for a GEMM since
    /// load, or `None` for an f32 model. Reading it synchronizes the device,
    /// so call it after the timed work. `saturated > 0` means some values
    /// exceeded f16's range and were clamped to +-65504: the output is then not
    /// what f32 weights would give, and `--weights f32` is the fix.
    pub fn f16_activation_stats(&self) -> Result<Option<F16ActivationStats>, ReflexError> {
        if self.weights_dtype != WeightsDtype::F16 {
            return Ok(None);
        }
        let raw = self
            .device
            .dtoh_sync_copy(&self.f16_act_stats)
            .map_err(|e| crate::gpu_err!(e, "read f16 activation stats: {e}"))?;
        Ok(Some(F16ActivationStats {
            max_abs: f32::from_bits(raw[0]),
            saturated: raw[1],
        }))
    }

    /// Builds the cuBLAS handle (with `CUBLAS_PEDANTIC_MATH` pinned) and runs the
    /// f16 warm-up, on whichever thread [`LoadInit`] gives it to. `CudaBlas::new`
    /// binds the primary context to the calling thread itself
    /// (`device.bind_to_thread`). `thread` only labels the profile line.
    fn build_cublas(
        device: &Arc<CudaDevice>,
        weights: WeightsDtype,
        thread: &str,
    ) -> Result<CudaBlas, ReflexError> {
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1000.0;
        let t_start = std::time::Instant::now();
        let cublas = CudaBlas::new(device.clone())
            .map_err(|e| crate::gpu_err!(e, "cublas handle: {e:?}"))?;
        let cublas_new_ms = ms(t_start);
        let t_math = std::time::Instant::now();
        unsafe {
            cublas_sys::lib()
                .cublasSetMathMode(
                    *cublas.handle(),
                    cublas_sys::cublasMath_t::CUBLAS_PEDANTIC_MATH,
                )
                .result()
                .map_err(|e| crate::gpu_err!(e, "cublasSetMathMode: {e:?}"))?;
        }
        let math_mode_ms = ms(t_math);
        let (warm_gemm_ms, warm_sync_ms) = Self::warm_cublas(device, &cublas, weights)?;
        if load_profile_enabled() {
            eprintln!(
                "\nREFLEX_LOAD_CUBLAS thread={thread} cublas_new_ms={cublas_new_ms:.2} math_mode_ms={math_mode_ms:.2} warm_gemm_ms={warm_gemm_ms:.2} warm_sync_ms={warm_sync_ms:.2} total_ms={:.2}",
                ms(t_start)
            );
        }
        Ok(cublas)
    }

    /// With f16 weights, one tiny `cublasGemmEx` (the call f16 prefill makes), so
    /// cuBLAS's one-time first-launch cost for it is paid here, overlapped with the
    /// weight load, instead of inside the first prefill. On a T4 with Qwen3-0.6B the
    /// first GemmEx took 34.7 ms (every later call < 0.1 ms); with this warm-up the
    /// cold `system1` scoring pass went 44.0 -> 9.8 ms for +14 ms of model load.
    /// f32 gets none: a tiny `Sgemm` didn't shorten its 21 ms first call
    /// (scoring 39.1 -> 37.7 ms), so it would only add load time.
    /// Returns the host time of the setup + GemmEx call and of the final sync, in ms.
    fn warm_cublas(
        device: &Arc<CudaDevice>,
        cublas: &CudaBlas,
        weights: WeightsDtype,
    ) -> Result<(f64, f64), ReflexError> {
        if weights != WeightsDtype::F16 {
            return Ok((0.0, 0.0));
        }
        let t_gemm = std::time::Instant::now();
        const M: usize = 64;
        const N: usize = 8;
        const K: usize = 64;
        let alloc_err = |e| crate::gpu_err!(e, "warm_cublas alloc: {e}");
        let w = device.alloc_zeros::<half::f16>(M * K).map_err(alloc_err)?;
        let x = device.alloc_zeros::<half::f16>(K * N).map_err(alloc_err)?;
        let mut y = device.alloc_zeros::<f32>(M * N).map_err(alloc_err)?;
        kernels::gemm_ex_f16_raw(cublas, *w.device_ptr(), &x, &mut y, M, N, K)?;
        let gemm_ms = t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_sync = std::time::Instant::now();
        device
            .synchronize()
            .map_err(|e| crate::gpu_err!(e, "warm_cublas sync: {e}"))?;
        Ok((gemm_ms, t_sync.elapsed().as_secs_f64() * 1000.0))
    }

    /// Encodes `prompt`, runs it through every layer one position at a time
    /// (real causal self-attention throughout, matching RustFeference's own
    /// documented scope choice for its minimal forward pass), and returns
    /// the argmax-sampled first generated token id plus its decoded text.
    pub fn forward_prompt(&self, prompt: &str) -> Result<(u32, String), ReflexError> {
        self.check_generative()?;
        if let Some(h) = &self.hybrid {
            return self.forward_prompt_hybrid(h, prompt);
        }
        if let Some(m) = &self.mla {
            return self.forward_prompt_mla(m, prompt);
        }
        if let Some(g) = &self.gemma4 {
            let (generated, text) = self.generate_gemma4_impl(
                g,
                prompt,
                1,
                &SamplingParams::default(),
                |_logits| {},
                |_id, _text| {},
            )?;
            return Ok((generated[0], text));
        }
        if let Some(g) = &self.granite {
            let (generated, text) = self.generate_granite_impl(
                g,
                prompt,
                1,
                &SamplingParams::default(),
                |_logits| {},
                |_id, _text| {},
            )?;
            return Ok((generated[0], text));
        }
        let (generated, text, _k_caches, _v_caches, _seq_len) = self.generate_dense_impl(
            prompt,
            None,
            1,
            &SamplingParams::default(),
            |_logits| {},
            |_id, _text| {},
        )?;
        Ok((generated[0], text))
    }

    /// Phase 3 (State I/O) round 2's generation entry point: like
    /// `forward_prompt`, but produces up to `max_new_tokens` tokens (feeding
    /// each generated id back in as the next position's input embedding,
    /// stopping early on the tokenizer's `eos_token_id`) and, when
    /// `imported` is `Some`, resumes from a previously exported cache
    /// instead of starting at position 0 -- `prompt` is then the
    /// continuation text appended after the imported cache's positions, not
    /// a fresh prompt (no BOS is inserted). `sampling` selects the next-token
    /// choice strategy every generated position uses -- `&SamplingParams::default()`
    /// (greedy argmax) is byte-identical to this function's behavior before
    /// `crate::sampling` existed; see that module's doc comment for
    /// temperature/top-k/top-p. `on_first_token` is called exactly once,
    /// right after the first new token is produced, with that token's full
    /// logits vector -- callers can ignore the argument to just capture
    /// accurate "time to first token" timing (as `src/bin/reflex/generate.rs`
    /// does), or inspect the logits themselves (as `src/bin/check_correctness.rs`
    /// does) -- even when `max_new_tokens > 1` keeps the call running past
    /// that point. `on_token` is called once per generated token (including
    /// the first, alongside `on_first_token`), with that token's id and its
    /// incrementally-decoded text (`Tokenizer::decode_stream`) -- this is
    /// the hook `crate::ipc::handle_request_streaming` uses to emit each
    /// token over the wire as soon as it's ready, instead of buffering the
    /// whole response.
    ///
    /// Dense/MoE and the Qwen3.5 hybrid mixer support resume as of round 2
    /// (the hybrid `GatedDeltaNet` sublayers' `conv_state`/`recurrent` need
    /// no `start_pos` handling at all -- see `kv_io.rs`'s doc comment); MLA
    /// as of round 3, via `generate_mla_impl`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        imported: Option<&crate::kv_io::ImportedKv>,
        sampling: &SamplingParams,
        on_first_token: impl FnMut(&[f32]),
        on_token: impl FnMut(u32, &str),
    ) -> Result<(Vec<u32>, String), ReflexError> {
        let resume = imported.map_or(Resume::Fresh, Resume::File);
        let (token_ids, text, _copy_ms) = self.generate_resumed(
            prompt,
            max_new_tokens,
            resume,
            sampling,
            on_first_token,
            on_token,
        )?;
        Ok((token_ids, text))
    }

    /// Like [`Self::generate`] with `max_new_tokens == 1`, but also returns the
    /// model's state right after the prompt (the imported positions, if any,
    /// plus the prompt's own), ready for `crate::kv_io::export_kv`. It's one
    /// token because that state is what a later request resumes from: the
    /// Qwen3.5 hybrid's recurrent state can't be rolled back past tokens
    /// generated after the prompt. Used by IPC's `export_kv` field; the CLI's
    /// `--export-kv` predates it and calls the per-architecture
    /// `forward_prompt_capture_kv*` functions directly. Gemma 4 and
    /// granitehybrid have no cache file format yet. This is
    /// [`Self::generate_pin_prefix`] followed by [`Self::download_prefix`].
    pub fn generate_capture_kv(
        &self,
        prompt: &str,
        imported: Option<&crate::kv_io::ImportedKv>,
        sampling: &SamplingParams,
        on_first_token: impl FnMut(&[f32]),
        on_token: impl FnMut(u32, &str),
    ) -> Result<(Vec<u32>, String, crate::kv_io::ImportedKv), ReflexError> {
        let resume = imported.map_or(Resume::Fresh, Resume::File);
        let (token_ids, text, pinned, _copy_ms) =
            self.generate_pin_prefix(prompt, resume, sampling, on_first_token, on_token)?;
        Ok((token_ids, text, self.download_prefix(&pinned)?))
    }

    /// Copies row `rows - 1` (the last prompt position) out of a batched
    /// `[rows, hidden_size]` prefill output (`Self::prefill_dense_batched`)
    /// into its own owned buffer. Every current caller only wants that row
    /// to continue generation/scoring from, but needs it as an owned
    /// `CudaSlice` rather than a borrowed view, since callers go on to
    /// reassign it from `Self::forward_one_token_dense`'s per-token decode
    /// loop.
    fn last_row(
        &self,
        hidden_batched: &CudaSlice<f32>,
        rows: usize,
        hidden_size: usize,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let offset = (rows - 1) * hidden_size;
        let mut out = self
            .device
            .alloc_zeros::<f32>(hidden_size)
            .map_err(|e| crate::gpu_err!(e, "last_row alloc: {e}"))?;
        let src = hidden_batched.slice(offset..offset + hidden_size);
        self.device
            .dtod_copy(&src, &mut out)
            .map_err(|e| crate::gpu_err!(e, "last_row dtod: {e}"))?;
        Ok(out)
    }

    /// Resolves `candidate`'s actual continuation token ids given `prompt`,
    /// by tokenizing `prompt` and `prompt + candidate` together and diffing
    /// -- tokenizing `candidate` alone does not reliably give the token(s)
    /// the model would actually emit as a continuation, since BPE/
    /// SentencePiece merge boundaries depend on what precedes the candidate
    /// text. Errs if `encode(prompt)` is not an exact prefix of
    /// `encode(prompt + candidate)`, or the candidate contributes zero new
    /// tokens. `after_special` is the state `prompt` is encoded with
    /// (`Tokenizer::encode_continuation`): `true` for a fresh prompt, and what
    /// the cached prefix ended on when `prompt` resumes one.
    fn resolve_candidate_token_ids(
        &self,
        prompt: &str,
        candidate: &str,
        after_special: bool,
    ) -> Result<Vec<u32>, ReflexError> {
        let prompt_ids = self.tokenizer.encode_continuation(prompt, after_special)?;
        let full_ids = self
            .tokenizer
            .encode_continuation(&format!("{prompt}{candidate}"), after_special)?;
        if full_ids.len() <= prompt_ids.len() || full_ids[..prompt_ids.len()] != prompt_ids[..] {
            return Err(crate::reflex_err!(InvalidInput, "system1: candidate {candidate:?} does not tokenize as a clean continuation of the prompt"));
        }
        Ok(full_ids[prompt_ids.len()..].to_vec())
    }

    /// System1: single-pass, non-autoregressive candidate scoring. Runs
    /// `prompt` through the same prefill path `generate` uses exactly once,
    /// then scores every one of `candidates` from that single prefill -- no
    /// argmax-then-feedback decode loop for single-token candidates (one
    /// batched gather-GEMV covers all of them, `Self::gemv_gather`), and
    /// only a short teacher-forced continuation for multi-token ones
    /// (feeding each candidate's own known next token, never a sampled
    /// one) -- see [`Self::system1_evaluate_dense`]/
    /// [`Self::system1_evaluate_hybrid`]/[`Self::system1_evaluate_mla`],
    /// dispatched to here exactly the way `forward_prompt`/`generate`
    /// dispatch to their own `_dense`/`_hybrid`/`_mla` impls.
    ///
    /// `score` is relative to this candidate set only, not a vocab-wide
    /// log-probability -- computing the latter for a single-token candidate
    /// would require the exact full-vocab GEMV + D2H transfer this method
    /// exists to avoid. `temperature` (`1.0` = no-op) is passed through to
    /// `crate::calibration::softmax_scores_with_temperature` to produce
    /// `System1Response::probabilities`.
    ///
    /// Every candidate must resolve to at least one token (see
    /// `Self::resolve_candidate_token_ids`); a resolution failure for one
    /// candidate fails the whole call.
    ///
    /// [`Self::system1_evaluate_resumed`] scores after a cached prefix instead.
    pub fn system1_evaluate(
        &self,
        prompt: &str,
        candidates: &[System1Candidate],
        temperature: f32,
    ) -> Result<System1Response, ReflexError> {
        self.check_generative()?;
        self.system1_evaluate_resumed(prompt, Resume::Fresh, candidates, temperature)
            .map(|(response, _copy_ms)| response)
    }

    /// Shared tail of every `system1_evaluate_*` impl: turns raw per-candidate
    /// `scores` into a [`System1Response`] (calibrated `probabilities` +
    /// `entropy`). Factored out since it's identical across all three
    /// architectures -- unlike the prefill/continuation logic above it,
    /// which differs enough per architecture (different state shapes,
    /// different hazards) to be worth keeping separate.
    fn finish_system1_response(
        candidates: &[System1Candidate],
        resolved: Vec<Vec<u32>>,
        scores: Vec<f32>,
        temperature: f32,
    ) -> Result<System1Response, ReflexError> {
        let probabilities =
            crate::calibration::softmax_scores_with_temperature(&scores, temperature)?;
        let entropy = crate::calibration::shannon_entropy(&probabilities)?;
        let results = candidates
            .iter()
            .zip(resolved)
            .zip(scores)
            .map(|((c, token_ids), score)| System1CandidateResult {
                text: c.text.clone(),
                token_ids,
                score,
            })
            .collect();
        Ok(System1Response {
            results,
            probabilities,
            entropy,
        })
    }

    /// Final RMSNorm -> LM head -> argmax. `crate::sampling::sample`'s greedy
    /// path now covers this same computation for every architecture's
    /// generation loop (`lm_head_logits` + `Self::argmax`, same as here) --
    /// this wrapper is kept only as `prefill_batching_tests`' batched-vs-
    /// sequential-prefill oracle (`hidden_size`/`eps` differ by architecture;
    /// the `output_norm`/`lm_head` weights are shared across all of them),
    /// hence `#[cfg(test)]`.
    #[cfg(test)]
    fn lm_head_argmax(
        &self,
        hidden: &CudaSlice<f32>,
        hidden_size: usize,
        eps: f32,
    ) -> Result<u32, ReflexError> {
        let logits = self.lm_head_logits(hidden, hidden_size, eps)?;
        Self::argmax(&logits)
    }

    /// Like [`Self::lm_head_argmax`], but returns the full host-resident logits
    /// vector instead of collapsing it to an argmax index -- used by the first
    /// generated token's step only (see `Self::generate_dense_impl`/
    /// `generate_hybrid_impl`/`generate_mla_impl`'s `on_first_token` call sites),
    /// so `Model::generate`'s callers (e.g. `check_correctness`, see
    /// `src/bin/check_correctness.rs`) can inspect the real logits a byte-exact
    /// verification needs without adding a second full generation API.
    fn lm_head_logits(
        &self,
        hidden: &CudaSlice<f32>,
        hidden_size: usize,
        eps: f32,
    ) -> Result<Vec<f32>, ReflexError> {
        let normed = self.rmsnorm(hidden, self.output_norm.f32()?, 1, hidden_size, eps)?;
        let logits_dev = self.gemv(&normed, self.lm_head_resident()?)?;
        let mut logits = self
            .device
            .dtoh_sync_copy(&logits_dev)
            .map_err(|e| crate::gpu_err!(e, "logits dtoh: {e}"))?;
        self.finish_logits(&mut logits);
        Ok(logits)
    }

    /// Applies the architecture's transform on raw LM-head outputs, in place:
    /// Muse Glimmer's scale and soft-cap ([`MuseExtras::finish_logit`]); a
    /// no-op for every other model on this path. Every logit the dense path
    /// hands out (full vocab or gathered candidate rows) goes through it.
    pub(super) fn finish_logits(&self, logits: &mut [f32]) {
        if let Some(m) = &self.muse {
            for l in logits {
                *l = m.finish_logit(*l);
            }
        }
    }

    /// Forces the LM head fully device-resident, on-device-dequantizing
    /// `token_embd`'s raw quantized bytes if it hasn't been already (see
    /// [`LmHead`]'s doc comment) -- needed by [`Self::lm_head_logits`], which
    /// (unlike [`Self::gemv_gather_lm_head`]) genuinely needs every vocab
    /// row. Uses the same on-device `dequantize_tensor_to_device` path (and
    /// the `dequant_kernels`/`dequant_pipeline` kept alive on `Model` for
    /// exactly this) every other weight tensor's dequant goes through,
    /// instead of a slow single-threaded host dequant loop -- the host path this
    /// replaced was a real, measured regression (see docs/DEVELOPMENT.md's
    /// "Model loading"). A no-op past the
    /// first call (`Resident`, or a `TiedLazy` some earlier call already
    /// forced): `OnceLock::get`/`set` rather than the still-unstable
    /// `get_or_try_init`, safe without a race check because this project
    /// never runs more than one request at a time (`batch_size` is a
    /// permanent constraint, see docs/DEVELOPMENT.md's Non-goals) -- there is never a
    /// second caller to race against.
    fn lm_head_resident(&self) -> Result<&Weight, ReflexError> {
        match &self.lm_head {
            LmHead::Resident(w) => Ok(w),
            LmHead::TiedLazy { shape, cell } => {
                if let Some(w) = cell.get() {
                    return Ok(w);
                }
                let element_count =
                    self.token_embd.vocab_size as u64 * self.token_embd.hidden_size as u64;
                if self.gemv_q6k_k.is_some() && self.token_embd.ggml_type == GgmlType::Q6K {
                    // Quantized-resident (`REFLEX_QUANT_RESIDENT=1`): upload the
                    // raw Q6_K blocks (~1/5 of the f32 size) and let
                    // `gemv_q6k_kernel` read them directly.
                    let raw: &[u8] = &self.token_embd.raw;
                    let buf = self
                        .device
                        .htod_sync_copy(raw)
                        .map_err(|e| crate::gpu_err!(e, "upload quantized LM head: {e}"))?;
                    let _ = cell.set(Weight {
                        data: WeightData::Quant {
                            ty: GgmlType::Q6K,
                            arena: Arc::new(buf),
                            offset: 0,
                            len: raw.len(),
                        },
                        shape: shape.clone(),
                    });
                    return Ok(cell.get().expect("just set"));
                }
                if self.q8_0_k.is_some() && self.token_embd.ggml_type == GgmlType::Q8_0 {
                    // Quantized-resident Gemma 4: the raw Q8_0 blocks (about
                    // half the f16 size) for `gemv_q8_0_kernel`, through the
                    // pinned chunked pipeline (1-1.5 GB for real Gemma 4).
                    let raw: &[u8] = &self.token_embd.raw;
                    let cap = raw.len().next_multiple_of(QUANT_ARENA_ALIGN);
                    let buf = unsafe { self.device.alloc::<u8>(cap) }
                        .map_err(|e| crate::gpu_err!(e, "alloc quantized LM head: {e}"))?;
                    let mut arena = QuantArena {
                        buf: Arc::new(buf),
                        used: 0,
                    };
                    let (offset, len) = self
                        .dequant_pipeline
                        .borrow_mut()
                        .upload_raw(&mut arena, raw)
                        .map_err(|e| e.rewrap(format!("upload quantized LM head: {e}")))?;
                    let _ = cell.set(Weight {
                        data: WeightData::Quant {
                            ty: GgmlType::Q8_0,
                            arena: arena.buf,
                            offset,
                            len,
                        },
                        shape: shape.clone(),
                    });
                    return Ok(cell.get().expect("just set"));
                }
                let data = dequantize_matrix_to_device(
                    &mut self.dequant_pipeline.borrow_mut(),
                    &self.dequant_kernels,
                    self.weights_dtype,
                    self.token_embd.ggml_type,
                    &self.token_embd.raw,
                    element_count,
                )
                .map_err(|e| {
                    e.rewrap(format!("upload weight 'token_embd.weight' to device: {e}"))
                })?;
                let _ = cell.set(Weight {
                    data,
                    shape: shape.clone(),
                });
                Ok(cell.get().expect("just set"))
            }
        }
    }

    /// [`Self::gemv_gather`], but for the LM head specifically -- avoids
    /// forcing a still-lazy tied LM head fully device-resident just to
    /// gather a handful of rows (System1's whole reason for existing; see
    /// [`LmHead`]'s doc comment). If the LM head is already fully resident
    /// (a real `output.weight` tensor, or a tied one some earlier full-vocab
    /// call already forced), this is exactly [`Self::gemv_gather`] with no
    /// extra cost. Otherwise, uploads only the requested rows -- typically a
    /// handful of candidate tokens, a few KB, not the full matrix's hundreds
    /// of MB -- straight from the host-resident `token_embd` bytes (same
    /// row-major `(vocab_size, hidden_size)` layout `output.weight` would
    /// have, since they're the same tensor when tied), then reuses
    /// `gemv_gather_kernel` against that compact buffer with trivial indices
    /// `0..row_indices.len()` (the buffer already IS exactly the selected
    /// rows, in order) -- same kernel, same math, just a much smaller upload.
    fn gemv_gather_lm_head(
        &self,
        x: &CudaSlice<f32>,
        row_indices: &[u32],
    ) -> Result<Vec<f32>, ReflexError> {
        let (shape, cell) = match &self.lm_head {
            LmHead::Resident(w) => return self.gemv_gather(x, w, row_indices),
            LmHead::TiedLazy { shape, cell } => (shape, cell),
        };
        if let Some(w) = cell.get() {
            return self.gemv_gather(x, w, row_indices);
        }

        let hidden_size = shape[0] as usize;
        let vocab_size = shape[1] as usize;
        if let Some(&bad) = row_indices.iter().find(|&&r| r as usize >= vocab_size) {
            return Err(crate::reflex_err!(
                Other,
                "gemv_gather_lm_head: row index {bad} out of range (vocab_size={vocab_size})"
            ));
        }
        let mut compact = Vec::with_capacity(row_indices.len() * hidden_size);
        for &r in row_indices {
            compact.extend_from_slice(&self.token_embd.row(r)?);
        }
        // The same element values the fully resident LM head would hold, so a
        // System1 score doesn't depend on whether something forced it first.
        let upload_err = |e| crate::gpu_err!(e, "gemv_gather_lm_head upload compact rows: {e}");
        // A head that will go resident as raw Q8_0 blocks (see
        // `lm_head_resident`) computes with the exact Q8_0 values, so the rows
        // stay exact f32 here too, whatever `--weights` says.
        let q8_0_head = self.q8_0_k.is_some() && self.token_embd.ggml_type == GgmlType::Q8_0;
        let data = match self.weights_dtype {
            _ if q8_0_head => {
                WeightData::F32(self.device.htod_sync_copy(&compact).map_err(upload_err)?)
            }
            WeightsDtype::F16 => {
                let compact: Vec<half::f16> =
                    compact.into_iter().map(half::f16::from_f32).collect();
                WeightData::F16(self.device.htod_sync_copy(&compact).map_err(upload_err)?)
            }
            WeightsDtype::F32 => {
                if f16_roundtrip_enabled() {
                    for v in &mut compact {
                        *v = half::f16::from_f32(*v).to_f32();
                    }
                }
                WeightData::F32(self.device.htod_sync_copy(&compact).map_err(upload_err)?)
            }
        };
        let compact_w = Weight {
            data,
            shape: vec![hidden_size as u64, row_indices.len() as u64],
        };
        let trivial_indices: Vec<u32> = (0..row_indices.len() as u32).collect();
        self.gemv_gather(x, &compact_w, &trivial_indices)
    }

    /// `pub(crate)` (not private) so [`crate::sampling::sample`]'s greedy
    /// path can delegate straight here instead of duplicating this scan.
    pub(crate) fn argmax(logits: &[f32]) -> Result<u32, ReflexError> {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| {
                ReflexError::InvalidInput("cannot argmax an empty logits slice".to_string())
            })
    }
}
