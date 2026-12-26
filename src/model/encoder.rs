//! Embedding (encoder) models on the dense path: bidirectional attention, YaRN
//! RoPE, the query temperature scale and mean pooling, behind [`Model::embed`].
//! Nemotron-3.5-Embed (`mistral3`, `attention.causal = false`) is the model this
//! was built for. See docs/design/embeddings.md.

use super::*;
use crate::error::ReflexError;

/// One input's embedding, from [`Model::embed`].
#[derive(Debug, Clone)]
pub struct Embedding {
    /// The mean-pooled, L2-normalized final hidden state (`hidden_size` floats).
    pub vector: Vec<f32>,
    /// Tokens the input encoded to: the mean runs over all of them.
    pub prompt_tokens: usize,
}

/// An encoder's settings and kernels. `Some` on [`Model`] iff the GGUF says
/// `<arch>.attention.causal = false` ([`is_encoder`]).
pub(super) struct EncoderModel {
    pub(super) cfg: EncoderConfig,
    /// `rope_norm_yarn_batch_kernel` (`kernels_cuda/rope.cu`), iff `cfg.yarn`.
    rope_yarn_batch_k: Option<AotKernel>,
    /// `kernels_cuda/encoder.cu`.
    attn_bidir_k: AotKernel,
    temp_scale_k: AotKernel,
    mean_pool_k: AotKernel,
    /// `kernels_cuda/attention_tiled_bidir.cu`, `[d64, d128]`, loaded on the first
    /// prefill long enough to use one (same rule as [`TiledAttnKernels`]).
    tiled: [std::sync::OnceLock<AotKernel>; 2],
    /// The tensor-core kernels ([`Model::attention_mma_bidir`]).
    pub(super) mma: MmaAttnKernels,
}

impl EncoderModel {
    /// Loads `encoder.cu`. `rope_yarn_batch_k` comes from the dense loader's
    /// `rope` module (requested there iff `cfg.yarn` is set).
    pub(super) fn load(
        device: &Arc<CudaDevice>,
        cfg: EncoderConfig,
        rope_yarn_batch_k: Option<AotKernel>,
    ) -> Result<Self, ReflexError> {
        if cfg.yarn.is_some() != rope_yarn_batch_k.is_some() {
            return Err(crate::reflex_err!(
                Other,
                "internal: encoder YaRN config and kernel disagree"
            ));
        }
        let mut fns = aot::load_kernel_module(
            device,
            include_bytes!(env!("REFLEX_KERNEL_ENCODER")),
            "encoder",
            &[
                "attention_online_bidir_kernel",
                "attn_temp_scale_kernel",
                "mean_pool_kernel",
            ],
        )?
        .into_iter();
        let mut next = |name: &str| {
            fns.next()
                .ok_or_else(|| crate::reflex_err!(Cuda, "missing {name} in module encoder"))
        };
        Ok(Self {
            cfg,
            rope_yarn_batch_k,
            attn_bidir_k: next("attention_online_bidir_kernel")?,
            temp_scale_k: next("attn_temp_scale_kernel")?,
            mean_pool_k: next("mean_pool_kernel")?,
            tiled: Default::default(),
            mma: MmaAttnKernels::from_env()?,
        })
    }

    /// The bidirectional tiled kernel for `head_dim`, loading its module on first
    /// use; `None` for head dims without one.
    pub(super) fn tiled_kernel(
        &self,
        device: &Arc<CudaDevice>,
        head_dim: usize,
    ) -> Result<Option<&AotKernel>, ReflexError> {
        let (i, name) = match head_dim {
            64 => (0, "attention_tiled_bidir_d64_kernel"),
            128 => (1, "attention_tiled_bidir_d128_kernel"),
            _ => return Ok(None),
        };
        if let Some(k) = self.tiled[i].get() {
            return Ok(Some(k));
        }
        let module = "attention_tiled_bidir";
        let kernel = match device.get_func(module, name) {
            Some(function) => AotKernel { function },
            None => aot::load_kernel_module(
                device,
                include_bytes!(env!("REFLEX_KERNEL_ATTENTION_TILED_BIDIR")),
                module,
                &[name],
            )?
            .pop()
            .ok_or_else(|| crate::reflex_err!(Cuda, "missing kernel in module {module}"))?,
        };
        Ok(Some(self.tiled[i].get_or_init(|| kernel)))
    }
}

/// Must match `MmaAttnParams` in `kernels_cuda/attention_mma_bidir.cu` field for
/// field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MmaAttnParams {
    rows: u32,
    kv_len: u32,
    num_q_heads: u32,
    group_size: u32,
    kv_stride: u32,
    scale: f32,
}

// SAFETY: a plain-old-data #[repr(C)] struct, passed to the kernel by value.
unsafe impl DeviceRepr for MmaAttnParams {}

/// `attention_mma_bidir.cu`'s functions, in module order.
const MMA_KERNELS: [&str; 3] = [
    "attention_mma_bidir_d64_kernel",
    "attention_mma_bidir_d128_kernel",
    "attn_mma_kv_to_f16_kernel",
];
const MMA_CONVERT: usize = 2;
/// Query vectors per block (4 warps of one m16 tile each).
const MMA_QUERIES_PER_BLOCK: usize = 64;

/// The tensor-core bidirectional attention kernels (`kernels_cuda/
/// attention_mma_bidir.cu`), the module loaded on the first encoder prefill that
/// uses them. They run when the model's weights are f16 and the GPU is sm_75+;
/// `REFLEX_ATTN_MMA=0` turns them off (the f32 tiled kernel runs instead). See
/// docs/design/bidir-mma-attention.md.
pub(super) struct MmaAttnKernels {
    enabled: Cell<bool>,
    module: std::sync::OnceLock<Vec<AotKernel>>,
    cc: std::sync::OnceLock<(i32, i32)>,
}

impl MmaAttnKernels {
    fn from_env() -> Result<Self, ReflexError> {
        let enabled = match std::env::var("REFLEX_ATTN_MMA").as_deref() {
            Err(_) | Ok("") | Ok("1") | Ok("on") => true,
            Ok("0") | Ok("off") => false,
            Ok(other) => {
                return Err(crate::reflex_err!(
                    InvalidInput,
                    "REFLEX_ATTN_MMA must be `1`/`on` (the default) or `0`/`off`, got {other:?}"
                ))
            }
        };
        Ok(Self {
            enabled: Cell::new(enabled),
            module: std::sync::OnceLock::new(),
            cc: std::sync::OnceLock::new(),
        })
    }

    /// For tests that compare the kernels on one loaded model.
    #[cfg(test)]
    pub(super) fn set_enabled(&self, on: bool) {
        self.enabled.set(on);
    }

    /// Whether the module has been loaded (tests).
    #[cfg(test)]
    pub(super) fn loaded(&self) -> bool {
        self.module.get().is_some()
    }

    /// Whether these kernels can run `s` on this device: enabled, sm_75+, head
    /// dim 64 or 128 and the contiguous `[pos, kv_head, d]` layout of an
    /// encoder's cache. The caller also checks the weight type and
    /// [`attn_tiled_fits`] (which covers the GQA group).
    pub(super) fn usable(&self, device: &Arc<CudaDevice>, s: &OnlineAttnShape) -> bool {
        let num_kv_heads = s.num_q_heads / s.group_size.max(1);
        self.enabled.get()
            && matches!(s.qk_dim, 64 | 128)
            && s.v_dim == s.qk_dim
            && s.k_head_stride == s.qk_dim
            && s.v_head_stride == s.qk_dim
            && s.k_pos_stride == num_kv_heads * s.qk_dim
            && s.v_pos_stride == num_kv_heads * s.qk_dim
            && self.compute_capability(device) >= (7, 5)
    }

    fn compute_capability(&self, device: &Arc<CudaDevice>) -> (i32, i32) {
        *self.cc.get_or_init(|| {
            device
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .and_then(|major| {
                    device
                        .attribute(
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        )
                        .map(|minor| (major, minor))
                })
                .unwrap_or((0, 0))
        })
    }

    fn module(&self, device: &Arc<CudaDevice>) -> Result<&[AotKernel], ReflexError> {
        if let Some(m) = self.module.get() {
            return Ok(m);
        }
        let kernels = aot::load_kernel_module(
            device,
            include_bytes!(env!("REFLEX_KERNEL_ATTENTION_MMA_BIDIR")),
            "attention_mma_bidir",
            &MMA_KERNELS,
        )?;
        if kernels.len() != MMA_KERNELS.len() {
            return Err(crate::reflex_err!(
                Cuda,
                "missing kernels in module attention_mma_bidir"
            ));
        }
        Ok(self.module.get_or_init(|| kernels))
    }
}

impl Model {
    /// Whether this model is an embedding model ([`Self::embed`]) rather than a
    /// language model.
    pub fn is_embedding_model(&self) -> bool {
        self.encoder.is_some()
    }

    /// Whether this is a bidirectional decision model ([`Pooling::DecisionReadout`]),
    /// read only through [`Self::label_logits`].
    pub fn is_decision_encoder(&self) -> bool {
        self.encoder
            .as_ref()
            .is_some_and(|e| e.cfg.pooling == Pooling::DecisionReadout)
    }

    /// Errors on an embedding model: it has no next-token logits, so
    /// generation, System1 scoring and prefix caching don't apply.
    pub(super) fn check_generative(&self) -> Result<(), ReflexError> {
        if self.is_decision_encoder() {
            return Err(ReflexError::InvalidInput(
                "this is a decision model (bidirectional attention): it only answers label \
                 prompts (IPC `label_prompts`, the sidecar's /v1/systemone), not generation \
                 or candidate scoring"
                    .to_string(),
            ));
        }
        if self.encoder.is_some() {
            return Err(ReflexError::InvalidInput(
                "this is an embedding model (bidirectional attention, pooled output): \
                 use embed (`reflex embed`, IPC `\"embed\": true`), not generation or scoring"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Encodes `text` as is (no BOS unless the tokenizer asks for one, no
    /// template: callers add the model's input prefix, e.g. Nemotron's
    /// `"query: "`/`"passage: "`), runs every token through the layers with
    /// bidirectional attention, applies the final norm, averages the rows and
    /// L2-normalizes the result.
    pub fn embed(&self, text: &str) -> Result<Embedding, ReflexError> {
        let enc = self.encoder.as_ref().ok_or_else(|| {
            ReflexError::InvalidInput(
                "embed needs an embedding model (a GGUF with <arch>.attention.causal = false); \
                 this is a language model"
                    .to_string(),
            )
        })?;
        if enc.cfg.pooling == Pooling::DecisionReadout {
            return Err(ReflexError::InvalidInput(
                "this is a decision model: it has no embedding output, read it with label \
                 prompts (IPC `label_prompts`, the sidecar's /v1/systemone)"
                    .to_string(),
            ));
        }
        let (ids, hidden, _k, _v, _seq_len) = self.prefill_dense_batched(text, None, 0)?;
        let rows = ids.len();
        let hidden_size = self.cfg.hidden_size;
        let normed = self.rmsnorm(
            &hidden,
            self.output_norm.f32()?,
            rows,
            hidden_size,
            self.cfg.rmsnorm_eps,
        )?;
        let pooled = match enc.cfg.pooling {
            Pooling::Mean => self.mean_pool(enc, &normed, rows, hidden_size)?,
            Pooling::DecisionReadout => unreachable!("checked before the prefill"),
        };
        let mut vector = self
            .device
            .dtoh_sync_copy(&pooled)
            .map_err(|e| crate::gpu_err!(e, "embedding dtoh: {e}"))?;
        l2_normalize(&mut vector);
        Ok(Embedding {
            vector,
            prompt_tokens: rows,
        })
    }

    /// A decision read ([`Pooling::DecisionReadout`]): `ids` through every layer
    /// with bidirectional attention, returning only the last row's final hidden
    /// state (before the output norm), the one the label logits come from.
    /// The last layer still writes every row's K and V (each row is a key the
    /// last query attends to), but its query, attention, output projection and
    /// FFN run on the last row alone, as llama.cpp prunes a graph to its
    /// output rows. Those 1-row matmuls take the GEMV path, so the last row
    /// differs from a full batched layer by summation order only.
    pub(super) fn decision_read(&self, ids: &[u32]) -> Result<CudaSlice<f32>, ReflexError> {
        let Some((last_layer, layers)) = self.layers.split_last() else {
            return Err(crate::reflex_err!(Other, "internal: model has no layers"));
        };
        let LayerWeights::Dense(last_layer) = last_layer else {
            let (_ids, hidden, _k, _v, _seq_len) =
                self.prefill_dense_batched_ids(ids.to_vec(), None, 0)?;
            return self.last_row(&hidden, ids.len(), self.cfg.hidden_size);
        };
        if ids.is_empty() {
            return Err(ReflexError::InvalidInput(
                "encode produced no tokens".to_string(),
            ));
        }
        let rows = ids.len();
        let (mut k_caches, mut v_caches) = self.alloc_dense_kv_caches(None, 0, rows, 0)?;

        let prof = prefill_profile_begin(&self.device)?;
        let hidden_size = self.cfg.hidden_size;
        let mut host_embd = vec![0.0f32; rows * hidden_size];
        for (row, &token_id) in ids.iter().enumerate() {
            host_embd[row * hidden_size..(row + 1) * hidden_size]
                .copy_from_slice(&self.token_embd.row(token_id)?);
        }
        let mut hidden = self
            .device
            .htod_sync_copy(&host_embd)
            .map_err(|e| crate::gpu_err!(e, "embedding htod: {e}"))?;
        prof_mark(PrefillPhase::Embed, LayerKind::Layer)?;

        for (layer_idx, layer) in layers.iter().enumerate() {
            hidden = self.forward_layer_batched(
                layer,
                hidden,
                0,
                rows,
                &mut k_caches[layer_idx],
                &mut v_caches[layer_idx],
            )?;
        }
        let n = layers.len();
        let last = self.forward_layer_dense_readout(
            last_layer,
            &hidden,
            rows,
            &mut k_caches[n],
            &mut v_caches[n],
        )?;
        if let Some(p) = prof {
            p.finish(rows)?;
        }
        Ok(last)
    }

    /// [`Self::forward_layer_dense_batched`] over `rows` rows of `hidden`
    /// that keeps only the last row: K and V for every row, everything else
    /// for the last one. Returns that row's layer output.
    fn forward_layer_dense_readout(
        &self,
        layer: &DenseLayerWeights,
        hidden: &CudaSlice<f32>,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let cfg = &self.cfg;
        let (hd, eps) = (cfg.hidden_size, cfg.rmsnorm_eps);
        let last_pos = rows - 1;
        let normed = self.rmsnorm(hidden, layer.attn_norm.f32()?, rows, hd, eps)?;
        let normed_last = self.last_row(&normed, rows, hd)?;
        let mut k = self.gemm(&normed, &layer.attn_k, rows)?;
        let mut v = self.gemm(&normed, &layer.attn_v, rows)?;
        let mut q = self.gemm(&normed_last, &layer.attn_q, 1)?;
        if let Some(b) = &layer.attn_bias {
            self.add_rows_inplace(&mut q, b.q.f32()?)?;
            self.add_rows_inplace(&mut k, b.k.f32()?)?;
            self.add_rows_inplace(&mut v, b.v.f32()?)?;
        }
        prof_mark(PrefillPhase::QkvGemm, LayerKind::Layer)?;
        if let Some(qn) = &layer.attn_q_norm {
            q = self.rmsnorm(&q, qn.f32()?, cfg.num_q_heads, cfg.head_dim, eps)?;
        }
        if let Some(kn) = &layer.attn_k_norm {
            k = self.rmsnorm(&k, kn.f32()?, rows * cfg.num_kv_heads, cfg.head_dim, eps)?;
        }
        self.rope_batch(
            &mut q,
            last_pos,
            cfg.num_q_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            1,
            cfg.rope_base,
            cfg.rope_type,
        )?;
        self.rope_batch(
            &mut k,
            0,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            rows,
            cfg.rope_base,
            cfg.rope_type,
        )?;
        self.encoder_temp_scale(&mut q, last_pos, 1, cfg.num_q_heads * cfg.head_dim)?;
        prof_mark(PrefillPhase::NormRope, LayerKind::Layer)?;

        let kv_stride = cfg.num_kv_heads * cfg.head_dim;
        self.kv_store_kv(
            *k.device_ptr(),
            *v.device_ptr(),
            k_cache,
            v_cache,
            0,
            rows * kv_stride,
        )?;
        prof_mark(PrefillPhase::KvCopy, LayerKind::Layer)?;
        let k_view = k_cache.view(0..rows * kv_stride);
        let v_view = v_cache.view(0..rows * kv_stride);
        // One query row at the last position: bidirectional attention lets
        // it see all `rows` positions.
        let attn_out = self.attention_prefill(
            &q,
            &k_view,
            &v_view,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            last_pos,
            1,
            0,
        )?;
        prof_mark(PrefillPhase::Attention, LayerKind::Layer)?;
        let o_proj = self.gemm(&attn_out, &layer.attn_output, 1)?;
        let mut post_attn = self.last_row(hidden, rows, hd)?;
        self.add_inplace(&mut post_attn, &o_proj)?;
        prof_mark(PrefillPhase::OProj, LayerKind::Layer)?;

        let ffn_normed = self.rmsnorm(&post_attn, layer.ffn_norm.f32()?, 1, hd, eps)?;
        let gate = self.gemm(&ffn_normed, &layer.ffn_gate, 1)?;
        let up = self.gemm(&ffn_normed, &layer.ffn_up, 1)?;
        let activated = self.silu_and_mul(&gate, &up, cfg.ffn_hidden_size)?;
        let down = self.gemm(&activated, &layer.ffn_down, 1)?;
        self.add_inplace(&mut post_attn, &down)?;
        prof_mark(PrefillPhase::Ffn, LayerKind::Layer)?;
        Ok(post_attn)
    }

    pub(super) fn mean_pool(
        &self,
        enc: &EncoderModel,
        x: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let out = self.alloc_out(cols, "mean_pool")?;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: ((cols as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            enc.mean_pool_k
                .function
                .clone()
                .launch(cfg, (x, *out.device_ptr(), rows as u32, cols as u32))
                .map_err(|e| crate::gpu_err!(e, "mean_pool launch: {e}"))?;
        }
        Ok(out)
    }

    /// The encoder's YaRN rotation for a batch of rows, if it has one: `Ok(true)`
    /// when it ran (so [`Self::rope_batch`] skips the plain kernel).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_yarn_batch(
        &self,
        t: &mut CudaSlice<f32>,
        start_pos: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rows: usize,
        base: f32,
    ) -> Result<bool, ReflexError> {
        let Some(enc) = &self.encoder else {
            return Ok(false);
        };
        let (Some(y), Some(kernel)) = (enc.cfg.yarn, &enc.rope_yarn_batch_k) else {
            return Ok(false);
        };
        let total_pairs = (rows * num_heads * (rotary_dim / 2)) as u32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (total_pairs.div_ceil(threads).max(1), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            kernel
                .function
                .clone()
                .launch(
                    cfg,
                    (
                        t,
                        start_pos as u32,
                        num_heads as u32,
                        head_dim as u32,
                        rotary_dim as u32,
                        rows as u32,
                        base,
                        y.freq_scale,
                        y.ext_factor,
                        y.attn_factor,
                        y.corr_dim_start,
                        y.corr_dim_end,
                    ),
                )
                .map_err(|e| crate::gpu_err!(e, "rope_norm_yarn_batch launch: {e}"))?;
        }
        Ok(true)
    }

    /// The encoder's query temperature scale on `q` (`[rows, row_len]`, already
    /// RoPE'd). A no-op for other models and while every row is below the floor
    /// scale, where the factor is exactly 1.
    pub(super) fn encoder_temp_scale(
        &self,
        q: &mut CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        row_len: usize,
    ) -> Result<(), ReflexError> {
        let Some(enc) = &self.encoder else {
            return Ok(());
        };
        let Some(t) = enc.cfg.temperature else {
            return Ok(());
        };
        if ((start_pos + rows) as f32) <= t.floor_scale {
            return Ok(());
        }
        let total = (rows * row_len) as u32;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(threads).clamp(1, 65_535), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            enc.temp_scale_k
                .function
                .clone()
                .launch(
                    cfg,
                    (
                        q,
                        start_pos as u32,
                        rows as u32,
                        row_len as u32,
                        t.beta,
                        t.floor_scale,
                    ),
                )
                .map_err(|e| crate::gpu_err!(e, "attn_temp_scale launch: {e}"))?;
        }
        Ok(())
    }

    /// [`Self::attention_prefill`] for an encoder: every row sees all
    /// `start_pos + rows` positions. Tiled kernels from the same row count up
    /// as the causal path, the online kernel below. f32 cache only (checked at
    /// load).
    pub(super) fn attention_prefill_bidir(
        &self,
        enc: &EncoderModel,
        q: &CudaSlice<f32>,
        k_cache: &KvView,
        v_cache: &KvView,
        shape: OnlineAttnShape,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        if shape.window != 0 {
            return Err(crate::reflex_err!(
                Other,
                "internal: bidirectional attention has no sliding window"
            ));
        }
        if attn_tiled_preferred(shape.rows, shape.start_pos, shape.group_size)
            && self.attn_tiled.enabled()
            && attn_tiled_fits(&shape)
        {
            if self.weights_dtype == WeightsDtype::F16 && enc.mma.usable(&self.device, &shape) {
                return self.attention_mma_bidir(enc, q, k_cache, v_cache, &shape);
            }
            if let Some(kernel) = enc.tiled_kernel(&self.device, shape.qk_dim)? {
                return launch_attention_tiled(&self.device, kernel, q, k_cache, v_cache, &shape);
            }
        }
        if shape.qk_dim > ATTN_ONLINE_MAX_DIM || shape.v_dim > ATTN_ONLINE_MAX_DIM {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "attention head dims qk={} v={} exceed the online attention kernel's limit of {ATTN_ONLINE_MAX_DIM}",
                shape.qk_dim,
                shape.v_dim
            ));
        }
        let out = self.alloc_out(shape.rows * shape.num_q_heads * shape.v_dim, "attn_bidir")?;
        let cfg = LaunchConfig {
            grid_dim: (shape.rows as u32, shape.num_q_heads as u32, 1),
            block_dim: ((ATTN_ONLINE_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: ((shape.qk_dim + ATTN_ONLINE_WARPS * (shape.v_dim + 2))
                * std::mem::size_of::<f32>()) as u32,
        };
        let (k, v) = (k_cache.f32()?, v_cache.f32()?);
        unsafe {
            enc.attn_bidir_k
                .function
                .clone()
                .launch(cfg, (q, k, v, *out.device_ptr(), shape.unsplit_params()))
                .map_err(|e| crate::gpu_err!(e, "attn_bidir launch: {e}"))?;
        }
        Ok(out)
    }
}

impl Model {
    /// Bidirectional attention on tensor cores (`attention_mma_bidir.cu`): K and V
    /// copied to f16 once, then Q/K/V/P in f16 with f32 accumulation and an f32
    /// softmax. Same layout and output as [`Self::attention_prefill_bidir`]'s other
    /// kernels; `s` must pass [`MmaAttnKernels::usable`] and [`attn_tiled_fits`].
    pub(super) fn attention_mma_bidir(
        &self,
        enc: &EncoderModel,
        q: &CudaSlice<f32>,
        k_cache: &KvView,
        v_cache: &KvView,
        s: &OnlineAttnShape,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let d = s.qk_dim;
        let g = s.group_size;
        let index = match d {
            64 => 0,
            128 => 1,
            _ => {
                return Err(crate::reflex_err!(
                    Other,
                    "no tensor-core attention kernel for d {d}"
                ))
            }
        };
        let module = enc.mma.module(&self.device)?;
        let (rows, nqh) = (s.rows, s.num_q_heads);
        let nkv = nqh / g;
        let kv_len = s.start_pos + rows;

        // K and V of this layer to f16.
        let n = kv_len * nkv * d;
        let (k32, v32) = (k_cache.f32()?, v_cache.f32()?);
        if k32.len() < n || v32.len() < n {
            return Err(crate::reflex_err!(
                Other,
                "internal: K/V view shorter than {kv_len} positions"
            ));
        }
        // SAFETY: f16 has no invalid bit patterns, and the conversion writes all
        // `n` elements before the attention kernel reads them.
        let alloc16 = || {
            unsafe { self.device.alloc::<half::f16>(n) }
                .map_err(|e| crate::gpu_err!(e, "attn_mma K/V f16 alloc: {e}"))
        };
        let (k16, v16) = (alloc16()?, alloc16()?);
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (((n / 4) as u32).div_ceil(threads).clamp(1, 4096), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            module[MMA_CONVERT]
                .function
                .clone()
                .launch(cfg, (k32, v32, &k16, &v16, n as u64))
                .map_err(|e| crate::gpu_err!(e, "attn_mma kv_to_f16 launch: {e}"))?;
        }

        let hpb = g.min(MMA_QUERIES_PER_BLOCK);
        let rpb = MMA_QUERIES_PER_BLOCK / hpb;
        let params = MmaAttnParams {
            rows: rows as u32,
            kv_len: kv_len as u32,
            num_q_heads: nqh as u32,
            group_size: g as u32,
            kv_stride: (nkv * d) as u32,
            scale: s.scale,
        };
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(rpb) as u32, (nkv * (g / hpb)) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let out = self.alloc_out(rows * nqh * d, "attn_mma")?;
        unsafe {
            module[index]
                .function
                .clone()
                .launch(cfg, (q, &k16, &v16, *out.device_ptr(), params))
                .map_err(|e| crate::gpu_err!(e, "attn_mma launch: {e}"))?;
        }
        Ok(out)
    }
}

/// Scales `v` to unit L2 norm (the sum of squares in f64); leaves an all-zero
/// vector as is.
pub(super) fn l2_normalize(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
}
