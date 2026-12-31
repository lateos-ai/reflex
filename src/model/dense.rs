//! Dense and MoE transformer models (Qwen3, Qwen3-MoE, Llama/Mistral): loading and
//! forward passes.

use super::*;
use crate::error::ReflexError;

/// Prefill result: encoded prompt ids, the final position's hidden state,
/// the filled per-layer K/V caches (separate K and V buffers), and the next
/// absolute position a caller may write into. Shared by `prefill_dense` and
/// `prefill_dense_batched`.
pub(super) type DensePrefillResult = (Vec<u32>, CudaSlice<f32>, Vec<KvBuf>, Vec<KvBuf>, usize);

/// Generate result: generated token ids, their concatenated decoded text,
/// the final per-layer K/V caches, and the total sequence length reached.
/// Returned by `generate_dense_impl`.
pub(super) type DenseGenerateResult = (Vec<u32>, String, Vec<KvBuf>, Vec<KvBuf>, usize);

/// Per-layer K and V cache buffers, from `alloc_dense_kv_caches`.
pub(super) type DenseKvBuffers = (Vec<KvBuf>, Vec<KvBuf>);

pub(super) struct DenseLayerWeights {
    pub(super) attn_norm: Weight,
    pub(super) attn_q: Weight,
    pub(super) attn_k: Weight,
    pub(super) attn_v: Weight,
    pub(super) attn_output: Weight,
    /// Per-head RMSNorm on Q before RoPE (Qwen3's QK-Norm). `None` for
    /// architectures without it -- presence of the tensor, not a separate
    /// config flag, gates whether the forward pass applies it.
    pub(super) attn_q_norm: Option<Weight>,
    pub(super) attn_k_norm: Option<Weight>,
    /// Qwen2's Q/K/V biases; `None` for architectures without them.
    pub(super) attn_bias: Option<QkvBias>,
    pub(super) ffn_norm: Weight,
    pub(super) ffn_gate: Weight,
    pub(super) ffn_up: Weight,
    pub(super) ffn_down: Weight,
}

/// One layer's Q/K/V projection biases (`attn_{q,k,v}.bias`, f32), added right
/// after each projection and before QK-Norm/RoPE, where llama.cpp's
/// `build_qkv` adds them. All three or none (`qkv_bias_names`). Used by
/// `qwen2` (docs/design/qwen2.md).
pub(super) struct QkvBias {
    pub(super) q: Weight,
    pub(super) k: Weight,
    pub(super) v: Weight,
}

/// One MoE transformer layer's weights: an attention block identical in
/// shape/meaning to [`DenseLayerWeights`]'s (shared at forward time via
/// `Model::forward_attn_block`), plus a router (`ffn_gate_inp`, `[hidden_size,
/// expert_count]`) and per-expert-stacked SwiGLU weights (`ffn_gate_exps`/
/// `ffn_up_exps`/`ffn_down_exps`, each `[in_features, out_features,
/// expert_count]`) in place of the dense path's single shared FFN.
pub(super) struct MoeLayerWeights {
    pub(super) attn_norm: Weight,
    pub(super) attn_q: Weight,
    pub(super) attn_k: Weight,
    pub(super) attn_v: Weight,
    pub(super) attn_output: Weight,
    pub(super) attn_q_norm: Option<Weight>,
    pub(super) attn_k_norm: Option<Weight>,
    pub(super) attn_bias: Option<QkvBias>,
    pub(super) ffn_norm: Weight,
    pub(super) ffn_gate_inp: Weight,
    pub(super) ffn_gate_exps: Weight,
    pub(super) ffn_up_exps: Weight,
    pub(super) ffn_down_exps: Weight,
}

/// One Kolibri-1 (`kolibri1`) layer: Qwen3-MoE-style attention with sandwich
/// norms around both blocks, a `SIGMOID_LOGIT_ADD` router
/// (`crate::moe::route_sigmoid_logit_add`), and one ungated shared expert added
/// to the routed output before `post_ffw_norm`:
///
/// ```text
/// h   = x + post_attention_norm( attn( attn_norm(x) ) )
/// out = h + post_ffw_norm( moe( ffn_norm(h) ) + shared_expert( ffn_norm(h) ) )
/// ```
///
/// Sliding layers apply RoPE and a sliding attention window; full-attention
/// layers apply neither (NoPE). Conventions: docs/design/kolibri.md.
pub(super) struct KolibriLayerWeights {
    pub(super) attn_norm: Weight,
    pub(super) attn_q: Weight,
    pub(super) attn_k: Weight,
    pub(super) attn_v: Weight,
    pub(super) attn_output: Weight,
    /// Always present in `kolibri1`; `Option` only to share
    /// `Model::forward_attn_block`'s signature.
    pub(super) attn_q_norm: Option<Weight>,
    pub(super) attn_k_norm: Option<Weight>,
    pub(super) post_attention_norm: Weight,
    pub(super) ffn_norm: Weight,
    pub(super) ffn_gate_inp: Weight,
    /// `exp_probs_b.bias`, kept host-side: it is only ever added to the router
    /// logits, which the host-side top-k already downloads.
    pub(super) exp_probs_b: Vec<f32>,
    pub(super) ffn_gate_exps: Weight,
    pub(super) ffn_up_exps: Weight,
    pub(super) ffn_down_exps: Weight,
    pub(super) ffn_gate_shexp: Weight,
    pub(super) ffn_up_shexp: Weight,
    pub(super) ffn_down_shexp: Weight,
    pub(super) post_ffw_norm: Weight,
    /// RoPE on/off and sliding window for this layer.
    pub(super) attn_mode: AttnMode,
    /// `expert_weights_norm` (off in real Kolibri-1).
    pub(super) normalize_top_k: bool,
    /// `REFLEX_LAZY_EXPERTS=1`: the expert stacks still to upload, one expert
    /// at a time as the router picks it (see [`Model::ensure_experts`]).
    /// `None` when every expert was loaded up front.
    pub(super) lazy: Option<LazyExperts>,
}

/// Kolibri-1's per-layer matmul tensors (`blk.{i}.<name>.weight`): the ones
/// kept as raw Q4_K/Q6_K blocks (QR is the default). `ffn_gate_inp`
/// (the router) is F32 in the file and stays dequantized.
pub(super) const KOLIBRI_MATMUL_TENSORS: [&str; 10] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
];

/// Per-layer attention variant for [`Model::forward_attn_block`]: whether Q/K
/// get RoPE, and the sliding window (`0` = plain causal attention). Every
/// architecture but Kolibri-1 uses [`AttnMode::STANDARD`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttnMode {
    pub(super) rope: bool,
    pub(super) window: usize,
}

impl AttnMode {
    pub(super) const STANDARD: AttnMode = AttnMode {
        rope: true,
        window: 0,
    };

    /// The `REFLEX_PREFILL_PROFILE` layer kind for a layer in this mode.
    pub(super) fn profile_kind(self) -> LayerKind {
        if self.window > 0 {
            LayerKind::Sliding
        } else {
            LayerKind::Layer
        }
    }
}

/// A per-row MoE router: one row's expert logits to its `(expert, weight)`
/// picks. See `Model::moe_ffn_grouped`.
pub(super) type MoeRouter<'a> = dyn Fn(&[f32]) -> Result<Vec<(usize, f32)>, ReflexError> + 'a;

pub(super) enum LayerWeights {
    Dense(DenseLayerWeights),
    Moe(MoeLayerWeights),
    Kolibri(Box<KolibriLayerWeights>),
    Muse(Box<MuseLayerWeights>),
}

/// One Muse Glimmer (`muse-glimmer`) layer: Kolibri-1's attention layout
/// (`attn_mode`, sandwich norms) with an output gate, and a dense SwiGLU FFN:
///
/// ```text
/// a   = attn_norm(x)
/// h   = x + post_attention_norm( Wo( attn(a) * sigmoid(Wgate a) ) )
/// out = h + post_ffw_norm( swiglu( ffn_norm(h) ) )
/// ```
///
/// Both post norms use [`MUSE_POST_NORM_EPS`]. Conventions:
/// docs/design/muse-glimmer.md.
pub(super) struct MuseLayerWeights {
    pub(super) attn_norm: Weight,
    pub(super) attn_q: Weight,
    pub(super) attn_k: Weight,
    pub(super) attn_v: Weight,
    pub(super) attn_output: Weight,
    /// Always present; `Option` only to share `Model::forward_attn_block`'s
    /// signature.
    pub(super) attn_q_norm: Option<Weight>,
    pub(super) attn_k_norm: Option<Weight>,
    pub(super) attn_gate: Weight,
    pub(super) post_attention_norm: Weight,
    pub(super) ffn_norm: Weight,
    pub(super) ffn_gate: Weight,
    pub(super) ffn_up: Weight,
    pub(super) ffn_down: Weight,
    pub(super) post_ffw_norm: Weight,
    /// RoPE on/off and sliding window for this layer.
    pub(super) attn_mode: AttnMode,
}

/// Muse Glimmer's per-layer matmul tensors (`blk.{i}.<name>.weight`), the
/// ones that may stay quantized-resident.
pub(super) const MUSE_MATMUL_TENSORS: [&str; 8] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_gate",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// What [`Model::forward_attn_block`] adds around plain dense attention: an
/// output gate (Muse Glimmer: `attn * sigmoid(Wgate a)` before O-proj, from
/// the attention-norm output `a`) and a post-O-proj norm with its epsilon
/// (Kolibri-1, Muse Glimmer).
#[derive(Clone, Copy, Default)]
pub(super) struct AttnExtras<'w> {
    pub(super) gate: Option<&'w Weight>,
    pub(super) post_norm: Option<(&'w Weight, f32)>,
}

impl Model {
    pub(super) fn load_dense(
        device: Arc<CudaDevice>,
        file: &GgufFile,
        policy: &WeightPolicy,
    ) -> Result<Self, ReflexError> {
        std::thread::scope(|scope| {
            let init = LoadInit::spawn(scope, file, device.clone(), policy.matrix_dtype);
            Self::load_dense_inner(device, file, policy, init)
        })
    }

    pub(super) fn load_dense_inner<'scope>(
        device: Arc<CudaDevice>,
        file: &GgufFile,
        policy: &WeightPolicy,
        init: LoadInit<'scope>,
    ) -> Result<Self, ReflexError> {
        let architecture = file
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str);
        let kolibri = match architecture {
            Some("kolibri1") => Some(parse_kolibri_config(file)?.0),
            _ => None,
        };
        let muse = match architecture {
            Some("muse-glimmer") => Some(parse_muse_config(file)?.0),
            _ => None,
        };
        let (cfg, block_count, expert_used_count) = match (&kolibri, &muse) {
            (Some(kc), _) => (
                kc.layer.clone(),
                kc.sliding_layers.len(),
                Some(kc.expert_used_count),
            ),
            (None, Some(mc)) => (mc.layer.clone(), mc.sliding_layers.len(), None),
            (None, None) => {
                let (cfg, block_count, moe) = parse_model_config(file)?;
                (cfg, block_count, moe.map(|m| m.expert_used_count))
            }
        };
        // An embedding model's settings (`encoder.rs`), checked before any upload.
        let encoder_cfg = match (&kolibri, &muse, file.metadata.get("general.architecture")) {
            (None, None, Some(GgufValue::String(arch))) => parse_encoder_config(file, arch, &cfg)?,
            _ => None,
        };
        if encoder_cfg.is_some() && AttnImpl::from_env()? == AttnImpl::Legacy {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "REFLEX_ATTN_KERNEL=legacy is not supported for embedding models"
            ));
        }
        // Qwen2's Q/K/V biases, checked for every layer before any upload.
        let qkv_bias_by_layer = (0..block_count)
            .map(|i| qkv_bias_names(file, i, &cfg))
            .collect::<Result<Vec<_>, _>>()?;
        let profile_on = load_profile_enabled();
        let t_modules = std::time::Instant::now();

        let rmsnorm_k = aot::load_kernel(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_RMSNORM")),
            "rmsnorm",
            "rmsnorm_kernel",
        )?;
        let mut rope_names = vec![
            "rope_kernel",
            "rope_batch_kernel",
            "rope_norm_kernel",
            "rope_norm_batch_kernel",
        ];
        let encoder_yarn = encoder_cfg.is_some_and(|e| e.yarn.is_some());
        if encoder_yarn {
            rope_names.push("rope_norm_yarn_batch_kernel");
        }
        // Validated by `parse_model_config` (`rope_freqs_check`). Kolibri-1 has
        // its own config and never carries the tensor.
        let has_rope_freqs = kolibri.is_none() && file.tensor_info(ROPE_FREQS).is_some();
        if has_rope_freqs {
            rope_names.extend(["rope_norm_ff_kernel", "rope_norm_ff_batch_kernel"]);
        }
        let mut rope_fns = aot::load_kernel_module(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_ROPE")),
            "rope",
            &rope_names,
        )?
        .into_iter();
        let rope_k = rope_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing rope_kernel".to_string()))?;
        let rope_batch_k = rope_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing rope_batch_kernel".to_string()))?;
        let rope_norm_k = rope_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing rope_norm_kernel".to_string()))?;
        let rope_norm_batch_k = rope_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing rope_norm_batch_kernel".to_string()))?;
        let encoder = match encoder_cfg {
            Some(ec) => {
                let yarn_k = if encoder_yarn {
                    Some(rope_fns.next().ok_or_else(|| {
                        ReflexError::Other("missing rope_norm_yarn_batch_kernel".to_string())
                    })?)
                } else {
                    None
                };
                Some(EncoderModel::load(&device, ec, yarn_k)?)
            }
            None => None,
        };
        let rope_ff_kernels = if has_rope_freqs {
            let mut next = |name: &str| {
                rope_fns
                    .next()
                    .ok_or_else(|| ReflexError::Other(format!("missing {name}")))
            };
            Some((
                next("rope_norm_ff_kernel")?,
                next("rope_norm_ff_batch_kernel")?,
            ))
        } else {
            None
        };
        let silu_k = aot::load_kernel(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_SILU_AND_MUL")),
            "silu_and_mul",
            "silu_and_mul_kernel",
        )?;
        let [gemv_k, gemv_f16_k] = load_kernel_pair(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_GEMV")),
            "gemv",
            ["gemv_kernel", "gemv_f16_kernel"],
        )?;
        let [gemv_gather_k, gemv_gather_f16_k] = load_kernel_pair(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_GEMV_GATHER")),
            "gemv_gather",
            ["gemv_gather_kernel", "gemv_gather_f16_kernel"],
        )?;
        let [gemv_qkv_k, gemv_qkv_f16_k] = load_kernel_pair(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_GEMV_FUSED")),
            "gemv_fused",
            ["gemv_qkv_kernel", "gemv_qkv_f16_kernel"],
        )?;
        let [gemv_gate_up_k, gemv_gate_up_f16_k] = load_kernel_pair(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_GEMV_FUSED")),
            "gemv_fused",
            ["gemv_gate_up_kernel", "gemv_gate_up_f16_kernel"],
        )?;
        let attn_k = aot::load_kernel(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_ATTENTION")),
            "attention",
            "attention_kernel",
        )?;
        let attn_prefill_k = aot::load_kernel(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_ATTENTION_PREFILL")),
            "attention_prefill",
            "attention_prefill_kernel",
        )?;
        let mut attn_online_fns = aot::load_kernel_module(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_ATTENTION_ONLINE")),
            "attention_online",
            &["attention_online_kernel", "attention_online_combine_kernel"],
        )?;
        let attn_online_combine_k = attn_online_fns.pop().expect("two kernels requested");
        let attn_online_k = attn_online_fns.pop().expect("two kernels requested");
        let attn_impl = AttnImpl::from_env()?;
        let mut elementwise_fns = aot::load_kernel_module(
            &device,
            include_bytes!(env!("REFLEX_KERNEL_ELEMENTWISE")),
            "elementwise",
            &[
                "add_kernel",
                "split_qg_kernel",
                "sigmoid_gate_kernel",
                "moe_gather_kernel",
                "moe_scatter_add_kernel",
            ],
        )?
        .into_iter();
        let add_k = elementwise_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing add_kernel".to_string()))?;
        let split_qg_k = elementwise_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing split_qg_kernel".to_string()))?;
        let sigmoid_gate_k = elementwise_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing sigmoid_gate_kernel".to_string()))?;
        let moe_gather_k = elementwise_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing moe_gather_kernel".to_string()))?;
        let moe_scatter_add_k = elementwise_fns
            .next()
            .ok_or_else(|| ReflexError::Other("missing moe_scatter_add_kernel".to_string()))?;
        let dequant_kernels = load_dequant_kernels(&device)?;
        let mut pipeline = WeightLoadPipeline::new(&device)?;
        // Lazy expert upload (docs/design/kolibri.md, Phase 4 step 2):
        // Kolibri-1 with quantized-resident weights only.
        let lazy_experts = lazy_experts_enabled() && quant_resident_enabled() && kolibri.is_some();
        if lazy_experts_enabled() && !lazy_experts {
            eprintln!(
                "note: REFLEX_LAZY_EXPERTS=1 needs quantized-resident weights (REFLEX_QUANT_RESIDENT must not be 0) and a Kolibri-1 model; loading every weight up front"
            );
        }
        if lazy_experts {
            // The prefetch readers walk the data section in file order, so
            // they would read the expert bytes this load skips.
            pipeline.keep_fill_workers = true;
            init.no_prefetch();
        } else {
            pipeline.prefetch_from(file, &init)?;
        }
        if profile_on {
            pipeline.profile = Some(LoadProfile::default());
        }

        // Quantized-resident weights (docs/design/quantized-resident-weights.md):
        // dense layers and Kolibri-1's layers; other MoE models keep f32 and
        // say so.
        let quant_on = quant_resident_enabled();
        if quant_resident_explicit() && quant_on && expert_used_count.is_some() && kolibri.is_none()
        {
            eprintln!("note: quantized-resident weights are not supported for this MoE model yet; using f32 weights");
        }
        // Layer matmuls stay quantized if Q4_K or Q6_K (a Q4_K_M file has Q6_K
        // `attn_v`/`ffn_down` in half the layers; Kolibri-1 also has Q6_K
        // `ffn_down_exps`/`ffn_down_shexp`), stacked experts included; an
        // untied `output.weight` (the LM head) if Q6_K or Q4_K. A tied LM head
        // is handled lazily in `Model::lm_head_resident`.
        let quant_dense = quant_on && (expert_used_count.is_none() || kolibri.is_some());
        let layer_quant_types: &[GgmlType] = &[GgmlType::Q4K, GgmlType::Q6K];
        let mut arena = if quant_dense {
            let layer_tensors: &[&str] = if kolibri.is_some() {
                &KOLIBRI_MATMUL_TENSORS
            } else if muse.is_some() {
                &MUSE_MATMUL_TENSORS
            } else {
                &[
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_gate",
                    "ffn_up",
                    "ffn_down",
                ]
            };
            let mut names: Vec<String> = (0..block_count)
                .flat_map(|i| {
                    layer_tensors
                        .iter()
                        .map(move |t| format!("blk.{i}.{t}.weight"))
                })
                .collect();
            names.push("output.weight".to_string());
            // LoRA targets load in f32 for the merge, so they need no arena space.
            QuantArena::for_tensors(&device, file, &names, |name, ty| {
                !policy.keep_f32.contains(name)
                    && (layer_quant_types.contains(&ty)
                        || (name == "output.weight" && ty == GgmlType::Q6K))
            })?
        } else {
            None
        };
        let (
            gemv_q4k_k,
            gemv_q4k_r1_k,
            dequant_q4k_coalesced_k,
            dequant_q4k_coalesced_f16_k,
            dequant_q6k_coalesced_k,
            dequant_q6k_coalesced_f16_k,
            gemv_q6k_k,
            gemv_q6k_r1_k,
        ) = if quant_dense {
            let mut fns = aot::load_kernel_module(
                &device,
                include_bytes!(env!("REFLEX_KERNEL_GEMV_Q4K")),
                "gemv_q4k",
                &[
                    "gemv_q4k_kernel",
                    "gemv_q4k_r1_kernel",
                    "dequantize_q4k_coalesced_kernel",
                    "dequantize_q4k_coalesced_f16_kernel",
                    "dequantize_q6k_coalesced_kernel",
                    "dequantize_q6k_coalesced_f16_kernel",
                    "gemv_q6k_kernel",
                    "gemv_q6k_r1_kernel",
                ],
            )?
            .into_iter()
            .map(Some);
            let mut next = || fns.next().expect("eight kernels requested");
            (
                next(),
                next(),
                next(),
                next(),
                next(),
                next(),
                next(),
                next(),
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };
        let modules_ms = t_modules.elapsed().as_secs_f64() * 1000.0;
        let t_weights = std::time::Instant::now();

        // Dequantizes straight from the mmap'd GGUF bytes (on-device for
        // every format but the IQ family, Phase 2 round 3 + post-MVP
        // extensions; host `Vec<f32>` scratch, immediately dropped, for IQ)
        // into device memory -- unlike before round 1, no dequantized weight
        // stays host-resident for the model's lifetime, and no forward-pass
        // call re-uploads it (see `Weight`'s doc comment). Pipelined across
        // successive calls via `pipeline` (see `WeightLoadPipeline`'s doc
        // comment) instead of the old sequential blocking-H2D-copy path.
        // `matmul` = an `nn.Linear` weight that may stay quantized; norms and
        // everything else follow `policy` (f32, or the `--weights` dtype for a
        // matrix weight).
        // Expert stacks reserved but not uploaded (lazy mode), collected per
        // layer and moved into that layer's `KolibriLayerWeights::lazy`.
        let lazy_pending: RefCell<Vec<LazyStackedTensor>> = RefCell::new(Vec::new());
        let mut load_weight_kind = |name: &str, matmul: bool| -> Result<Weight, ReflexError> {
            match arena.as_mut() {
                Some(a) if matmul && lazy_experts && name.ends_with("_exps.weight") => {
                    match reserve_expert_stack_quant(policy, file, name, a, layer_quant_types)? {
                        Some((w, stack)) => {
                            lazy_pending.borrow_mut().push(stack);
                            Ok(w)
                        }
                        None => load_weight_device_quant(
                            &mut pipeline,
                            &dequant_kernels,
                            policy,
                            file,
                            name,
                            a,
                            layer_quant_types,
                        ),
                    }
                }
                Some(a) if matmul => load_weight_device_quant(
                    &mut pipeline,
                    &dequant_kernels,
                    policy,
                    file,
                    name,
                    a,
                    layer_quant_types,
                ),
                _ => load_weight_device(&mut pipeline, &dequant_kernels, policy, file, name),
            }
        };

        let mut layers = Vec::with_capacity(block_count);
        for (i, bias_names) in qkv_bias_by_layer.iter().enumerate() {
            eprint!("\rLoading weights: layer {}/{block_count}", i + 1);
            let attn_norm = load_weight_kind(&format!("blk.{i}.attn_norm.weight"), false)?;
            let attn_q = load_weight_kind(&format!("blk.{i}.attn_q.weight"), true)?;
            let attn_k = load_weight_kind(&format!("blk.{i}.attn_k.weight"), true)?;
            let attn_v = load_weight_kind(&format!("blk.{i}.attn_v.weight"), true)?;
            let attn_output = load_weight_kind(&format!("blk.{i}.attn_output.weight"), true)?;
            let attn_q_norm = load_weight_kind(&format!("blk.{i}.attn_q_norm.weight"), false).ok();
            let attn_k_norm = load_weight_kind(&format!("blk.{i}.attn_k_norm.weight"), false).ok();
            let attn_bias = match bias_names {
                Some([q, k, v]) => Some(QkvBias {
                    q: load_weight_kind(q, false)?,
                    k: load_weight_kind(k, false)?,
                    v: load_weight_kind(v, false)?,
                }),
                None => None,
            };
            let ffn_norm = load_weight_kind(&format!("blk.{i}.ffn_norm.weight"), false)?;

            let layer = if let Some(kc) = &kolibri {
                if attn_bias.is_some() {
                    return Err(crate::reflex_err!(
                        UnsupportedArchitecture,
                        "kolibri1 layer {i} has Q/K/V biases, which its path doesn't apply"
                    ));
                }
                let bias_name = format!("blk.{i}.exp_probs_b.bias");
                let bias_info = file
                    .tensor_info(&bias_name)
                    .ok_or_else(|| crate::reflex_err!(Gguf, "missing tensor '{bias_name}'"))?;
                let exp_probs_b = dequant::dequantize(
                    bias_info.ggml_type,
                    file.tensor_bytes(bias_info)?,
                    bias_info.element_count(),
                )?;
                if exp_probs_b.len() != kc.expert_count {
                    return Err(crate::reflex_err!(
                        Gguf,
                        "{bias_name} has {} entries, expected expert_count = {}",
                        exp_probs_b.len(),
                        kc.expert_count
                    ));
                }
                let sliding = kc.sliding_layers[i];
                LayerWeights::Kolibri(Box::new(KolibriLayerWeights {
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_norm: Some(attn_q_norm.ok_or_else(|| {
                        crate::reflex_err!(Gguf, "missing weight 'blk.{i}.attn_q_norm.weight'")
                    })?),
                    attn_k_norm: Some(attn_k_norm.ok_or_else(|| {
                        crate::reflex_err!(Gguf, "missing weight 'blk.{i}.attn_k_norm.weight'")
                    })?),
                    post_attention_norm: load_weight_kind(
                        &format!("blk.{i}.post_attention_norm.weight"),
                        false,
                    )?,
                    ffn_norm,
                    ffn_gate_inp: load_weight_kind(&format!("blk.{i}.ffn_gate_inp.weight"), false)?,
                    exp_probs_b,
                    ffn_gate_exps: load_weight_kind(
                        &format!("blk.{i}.ffn_gate_exps.weight"),
                        true,
                    )?,
                    ffn_up_exps: load_weight_kind(&format!("blk.{i}.ffn_up_exps.weight"), true)?,
                    ffn_down_exps: load_weight_kind(
                        &format!("blk.{i}.ffn_down_exps.weight"),
                        true,
                    )?,
                    ffn_gate_shexp: load_weight_kind(
                        &format!("blk.{i}.ffn_gate_shexp.weight"),
                        true,
                    )?,
                    ffn_up_shexp: load_weight_kind(&format!("blk.{i}.ffn_up_shexp.weight"), true)?,
                    ffn_down_shexp: load_weight_kind(
                        &format!("blk.{i}.ffn_down_shexp.weight"),
                        true,
                    )?,
                    post_ffw_norm: load_weight_kind(
                        &format!("blk.{i}.post_ffw_norm.weight"),
                        false,
                    )?,
                    attn_mode: AttnMode {
                        rope: sliding,
                        window: if sliding { kc.sliding_window } else { 0 },
                    },
                    normalize_top_k: kc.normalize_top_k,
                    lazy: LazyExperts::new(
                        lazy_pending.borrow_mut().drain(..).collect(),
                        kc.expert_count,
                    ),
                }))
            } else if let Some(mc) = &muse {
                if attn_bias.is_some() {
                    return Err(crate::reflex_err!(
                        UnsupportedArchitecture,
                        "muse-glimmer layer {i} has Q/K/V biases, which its path doesn't apply"
                    ));
                }
                let sliding = mc.sliding_layers[i];
                let required = |w: Option<Weight>, name: &str| {
                    w.ok_or_else(|| {
                        crate::reflex_err!(Gguf, "missing weight 'blk.{i}.{name}.weight'")
                    })
                };
                LayerWeights::Muse(Box::new(MuseLayerWeights {
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_norm: Some(required(attn_q_norm, "attn_q_norm")?),
                    attn_k_norm: Some(required(attn_k_norm, "attn_k_norm")?),
                    attn_gate: load_weight_kind(&format!("blk.{i}.attn_gate.weight"), true)?,
                    post_attention_norm: load_weight_kind(
                        &format!("blk.{i}.post_attention_norm.weight"),
                        false,
                    )?,
                    ffn_norm,
                    ffn_gate: load_weight_kind(&format!("blk.{i}.ffn_gate.weight"), true)?,
                    ffn_up: load_weight_kind(&format!("blk.{i}.ffn_up.weight"), true)?,
                    ffn_down: load_weight_kind(&format!("blk.{i}.ffn_down.weight"), true)?,
                    post_ffw_norm: load_weight_kind(
                        &format!("blk.{i}.post_ffw_norm.weight"),
                        false,
                    )?,
                    attn_mode: AttnMode {
                        rope: sliding,
                        window: if sliding { mc.sliding_window } else { 0 },
                    },
                }))
            } else if expert_used_count.is_some() {
                LayerWeights::Moe(MoeLayerWeights {
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_norm,
                    attn_k_norm,
                    attn_bias,
                    ffn_norm,
                    ffn_gate_inp: load_weight_kind(&format!("blk.{i}.ffn_gate_inp.weight"), false)?,
                    ffn_gate_exps: load_weight_kind(
                        &format!("blk.{i}.ffn_gate_exps.weight"),
                        false,
                    )?,
                    ffn_up_exps: load_weight_kind(&format!("blk.{i}.ffn_up_exps.weight"), false)?,
                    ffn_down_exps: load_weight_kind(
                        &format!("blk.{i}.ffn_down_exps.weight"),
                        false,
                    )?,
                })
            } else {
                LayerWeights::Dense(DenseLayerWeights {
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_norm,
                    attn_k_norm,
                    attn_bias,
                    ffn_norm,
                    ffn_gate: load_weight_kind(&format!("blk.{i}.ffn_gate.weight"), true)?,
                    ffn_up: load_weight_kind(&format!("blk.{i}.ffn_up.weight"), true)?,
                    ffn_down: load_weight_kind(&format!("blk.{i}.ffn_down.weight"), true)?,
                })
            };
            layers.push(layer);
        }
        eprintln!();
        let weights_enqueue_ms = t_weights.elapsed().as_secs_f64() * 1000.0;

        let t_embd = std::time::Instant::now();
        let token_embd_info = file
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ReflexError::Gguf("missing weight 'token_embd.weight'".to_string()))?;
        let token_embd_bytes = file.tensor_bytes_shared(token_embd_info)?;
        let token_embd = LazyTokenEmbedding::new(
            token_embd_info.ggml_type,
            token_embd_bytes,
            &token_embd_info.shape,
        )?;
        let token_embd_ms = t_embd.elapsed().as_secs_f64() * 1000.0;

        let output_norm = load_weight_kind("output_norm.weight", false)?;
        let muse = match &muse {
            Some(mc) => Some(MuseExtras {
                ones: device
                    .htod_sync_copy(&vec![1.0f32; cfg.hidden_size])
                    .map_err(|e| crate::gpu_err!(e, "muse embedding-norm ones htod: {e}"))?,
                logit_scale: mc.logit_scale,
                softcap: mc.final_logit_softcap,
            }),
            None => None,
        };
        let rope_ff = match rope_ff_kernels {
            Some((k, batch_k)) => Some(RopeFreqFactors {
                factors: load_weight_kind(ROPE_FREQS, false)?,
                k,
                batch_k,
            }),
            None => None,
        };

        // Tied-embedding models have no separate `output.weight` tensor --
        // rather than eagerly re-uploading `token_embd`'s already-dequantized
        // host bytes as a second full device copy (wasted work for a
        // `reflex system1` run, which only ever gathers a handful of rows --
        // see `LmHead`'s doc comment), defer that upload until something
        // actually needs the full matrix.
        let lm_head = match file.tensor_info("output.weight") {
            Some(_) if arena.is_some() => LmHead::Resident(load_weight_device_quant(
                &mut pipeline,
                &dequant_kernels,
                policy,
                file,
                "output.weight",
                arena.as_mut().expect("checked by the guard"),
                &[GgmlType::Q4K, GgmlType::Q6K],
            )?),
            Some(info) => {
                let bytes = file.tensor_bytes(info)?;
                let data = dequantize_matrix_to_device(
                    &mut pipeline,
                    &dequant_kernels,
                    policy.matrix_dtype,
                    info.ggml_type,
                    bytes,
                    info.element_count(),
                )
                .map_err(|e| e.rewrap(format!("load weight 'output.weight': {e}")))?;
                LmHead::Resident(Weight {
                    data,
                    shape: info.shape.clone(),
                })
            }
            None => LmHead::TiedLazy {
                shape: token_embd_info.shape.clone(),
                cell: std::sync::OnceLock::new(),
            },
        };

        pipeline.end_load();
        let t_join = std::time::Instant::now();
        let (tokenizer, cublas) = init.join()?;
        let init_join_wait_ms = t_join.elapsed().as_secs_f64() * 1000.0;

        report_load_profile(
            &device,
            &mut pipeline,
            LoadTimes {
                quant_resident: arena.is_some(),
                modules_ms,
                weights_enqueue_ms,
                token_embd_ms,
                init_join_wait_ms,
            },
        )?;

        let f16_act_stats = device
            .alloc_zeros::<u32>(2)
            .map_err(|e| crate::gpu_err!(e, "alloc f16 activation stats: {e}"))?;
        Ok(Model {
            device,
            cublas,
            rmsnorm_k,
            rope_k,
            rope_batch_k,
            rope_norm_k: Some(rope_norm_k),
            rope_norm_batch_k: Some(rope_norm_batch_k),
            rope_ff,
            muse,
            silu_k,
            gemv_k,
            gemv_f16_k,
            gemv_gather_k,
            gemv_gather_f16_k,
            gemv_qkv_k,
            gemv_qkv_f16_k,
            gemv_gate_up_k,
            gemv_gate_up_f16_k,
            gemv_q4k_k,
            gemv_q4k_r1_k,
            dequant_q4k_coalesced_k,
            dequant_q4k_coalesced_f16_k,
            dequant_q6k_coalesced_k,
            dequant_q6k_coalesced_f16_k,
            gemv_q6k_k,
            gemv_q6k_r1_k,
            q8_0_k: None,
            quant_scratch: RefCell::new(None),
            moe_gather_k,
            moe_scatter_add_k,
            attn_k,
            attn_prefill_k,
            attn_online_k,
            attn_online_combine_k,
            attn_impl,
            attn_tiled: TiledAttnKernels::from_env()?,
            attn_mma: CausalMmaKernels::from_env()?,
            attn_decode: DecodeAttnKernels::from_env()?,
            decode_ops: DecodeOpKernels::from_env()?,
            quant_mma: QuantMmaKernels::from_env()?,
            decode_ws: DecodeWorkspaceSlot::from_env()?,
            kv_dtype: Cell::new(kv_dtype_from_env()?),
            kv_f16: KvF16Kernels::new(),
            add_k,
            split_qg_k,
            sigmoid_gate_k,
            cfg,
            layers,
            expert_used_count,
            token_embd,
            dequant_kernels,
            dequant_pipeline: RefCell::new(pipeline),
            output_norm,
            lm_head,
            weights_dtype: policy.matrix_dtype,
            quant_resident: arena.is_some(),
            f16_act_stats,
            tokenizer,
            grammar_index: Default::default(),
            hybrid: None,
            mla: None,
            gemma4: None,
            granite: None,
            encoder,
        })
    }

    /// RMSNorm -> QKV (+ bias, if present) -> QK-Norm (if present) -> RoPE -> causal attention ->
    /// O-proj (residual), for one layer at `position`, writing this
    /// position's K/V directly into `k_cache`/`v_cache` (preallocated
    /// device buffers, see `Model::forward_prompt`). Shared byte-for-byte by
    /// dense and MoE layers -- MoE only replaces what comes after this (see
    /// `forward_layer_moe`). Takes ownership of `hidden` and mutates it
    /// in place for the final residual add, returning it back to the
    /// caller -- the whole block stays device-resident end to end (Phase 2
    /// round 2), no host round-trip. `mode` turns RoPE off and/or sets a
    /// sliding window (Kolibri-1, Muse Glimmer); `extras.gate` gates the
    /// attention output before O-proj (Muse Glimmer), and `extras.post_norm`
    /// is applied to the O-proj output before the residual add (the sandwich
    /// norm of Kolibri-1 and Muse Glimmer).
    ///
    /// `residual_in` is the previous layer's FFN output, not yet added to
    /// `hidden`: the add happens here, fused with `attn_norm`
    /// ([`Self::residual_rmsnorm`]). The O-proj residual add is fused the same
    /// way with `ffn_norm`, whose output is returned next to `hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attn_block(
        &self,
        attn_norm: &Weight,
        attn_q: &Weight,
        attn_k: &Weight,
        attn_v: &Weight,
        attn_output: &Weight,
        attn_q_norm: &Option<Weight>,
        attn_k_norm: &Option<Weight>,
        attn_bias: Option<&QkvBias>,
        mode: AttnMode,
        extras: AttnExtras<'_>,
        ffn_norm: &Weight,
        mut hidden: CudaSlice<f32>,
        residual_in: Option<CudaSlice<f32>>,
        position: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), ReflexError> {
        let cfg = &self.cfg;
        let normed = match residual_in {
            Some(delta) => self.residual_rmsnorm(
                &mut hidden,
                &delta,
                attn_norm.f32()?,
                cfg.hidden_size,
                cfg.rmsnorm_eps,
            )?,
            None => self.rmsnorm(
                &hidden,
                attn_norm.f32()?,
                1,
                cfg.hidden_size,
                cfg.rmsnorm_eps,
            )?,
        };

        let mut q = self.gemv(&normed, attn_q)?;
        let mut k = self.gemv(&normed, attn_k)?;
        let mut v = self.gemv(&normed, attn_v)?;
        let gate = match extras.gate {
            Some(g) => Some(self.gemv(&normed, g)?),
            None => None,
        };
        if let Some(b) = attn_bias {
            self.add_inplace(&mut q, b.q.f32()?)?;
            self.add_inplace(&mut k, b.k.f32()?)?;
            self.add_inplace(&mut v, b.v.f32()?)?;
        }

        match (attn_q_norm, attn_k_norm) {
            (Some(qn), Some(kn)) => {
                (q, k) = self.rmsnorm_pair(
                    &q,
                    qn.f32()?,
                    cfg.num_q_heads,
                    &k,
                    kn.f32()?,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rmsnorm_eps,
                )?;
            }
            (qn, kn) => {
                if let Some(qn) = qn {
                    q = self.rmsnorm(
                        &q,
                        qn.f32()?,
                        cfg.num_q_heads,
                        cfg.head_dim,
                        cfg.rmsnorm_eps,
                    )?;
                }
                if let Some(kn) = kn {
                    k = self.rmsnorm(
                        &k,
                        kn.f32()?,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        cfg.rmsnorm_eps,
                    )?;
                }
            }
        }

        if mode.rope {
            self.rope(
                &mut q,
                cfg.num_q_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                position,
                cfg.rope_base,
                cfg.rope_type,
            )?;
            self.rope(
                &mut k,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                position,
                cfg.rope_base,
                cfg.rope_type,
            )?;
        }

        let kv_stride = cfg.num_kv_heads * cfg.head_dim;
        let offset = position * kv_stride;
        self.kv_store_kv(
            *k.device_ptr(),
            *v.device_ptr(),
            k_cache,
            v_cache,
            offset,
            kv_stride,
        )?;
        let seq_len = position + 1;

        let k_view = k_cache.view(0..seq_len * kv_stride);
        let v_view = v_cache.view(0..seq_len * kv_stride);
        let mut attn_out = self.attention(
            &q,
            &k_view,
            &v_view,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            seq_len,
            mode.window,
        )?;
        if let Some(gate) = &gate {
            self.sigmoid_gate_inplace(&mut attn_out, gate)?;
        }
        let mut o_proj = self.gemv(&attn_out, attn_output)?;
        if let Some((w, eps)) = extras.post_norm {
            o_proj = self.rmsnorm(&o_proj, w.f32()?, 1, cfg.hidden_size, eps)?;
        }
        let ffn_normed = self.residual_rmsnorm(
            &mut hidden,
            &o_proj,
            ffn_norm.f32()?,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;
        Ok((hidden, ffn_normed))
    }

    pub(super) fn forward_layer_dense(
        &self,
        layer: &DenseLayerWeights,
        hidden: CudaSlice<f32>,
        residual_in: Option<CudaSlice<f32>>,
        position: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), ReflexError> {
        let (post_attn, ffn_normed) = self.forward_attn_block(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            layer.attn_bias.as_ref(),
            AttnMode::STANDARD,
            AttnExtras::default(),
            &layer.ffn_norm,
            hidden,
            residual_in,
            position,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;
        let gate = self.gemv(&ffn_normed, &layer.ffn_gate)?;
        let up = self.gemv(&ffn_normed, &layer.ffn_up)?;
        let activated = self.silu_and_mul(&gate, &up, cfg.ffn_hidden_size)?;
        let down = self.gemv(&activated, &layer.ffn_down)?;

        Ok((post_attn, down))
    }

    /// Same attention block as [`Self::forward_layer_dense`], but the shared
    /// FFN is replaced by a router (softmax + top-k over `ffn_gate_inp`'s
    /// logits, `crate::moe::route_top_k`) dispatching to each selected
    /// expert's SwiGLU FFN (naive per-expert `gemv` calls, no batched/grouped
    /// GEMM -- see this module's MoE scope doc comment), weighted-summed by
    /// the router's renormalized combination weights. The router's top-k is
    /// an inherently host-side sort (small expert count, already flagged as
    /// naive/unoptimized), but the weighted accumulate itself is device-resident
    /// via [`Self::moe_scatter_add`] (the same kernel the batched/grouped prefill
    /// path uses, called once per selected expert with a single-row group) --
    /// no expert's `down`-projected output round-trips through the host the way
    /// it did before this was wired in.
    pub(super) fn forward_layer_moe(
        &self,
        layer: &MoeLayerWeights,
        hidden: CudaSlice<f32>,
        residual_in: Option<CudaSlice<f32>>,
        position: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), ReflexError> {
        let (post_attn, ffn_normed) = self.forward_attn_block(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            layer.attn_bias.as_ref(),
            AttnMode::STANDARD,
            AttnExtras::default(),
            &layer.ffn_norm,
            hidden,
            residual_in,
            position,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;

        let router_logits_dev = self.gemv(&ffn_normed, &layer.ffn_gate_inp)?;
        let router_logits = self
            .device
            .dtoh_sync_copy(&router_logits_dev)
            .map_err(|e| crate::gpu_err!(e, "moe router dtoh: {e}"))?;
        let k = self.expert_used_count.ok_or_else(|| {
            ReflexError::Other(
                "forward_layer_moe called on a model with no expert_used_count".to_string(),
            )
        })?;
        let routed = route_top_k(&router_logits, k)?;

        let mut ffn_out_dev = self
            .device
            .alloc_zeros::<f32>(cfg.hidden_size)
            .map_err(|e| crate::gpu_err!(e, "moe ffn_out alloc: {e}"))?;
        self.moe_ffn_routed(
            &ffn_normed,
            &routed,
            &layer.ffn_gate_exps,
            &layer.ffn_up_exps,
            &layer.ffn_down_exps,
            &mut ffn_out_dev,
        )?;

        Ok((post_attn, ffn_out_dev))
    }

    /// Single-token routed-expert FFN: for each `(expert, weight)` in `routed`,
    /// runs that expert's SwiGLU on `ffn_normed` (`Self::gemv_expert`) and
    /// adds `weight *` its output into `ffn_out` on the device
    /// (`Self::moe_scatter_add` with a one-row group). The router itself is the
    /// caller's (softmax top-k for Qwen3-MoE, `SIGMOID_LOGIT_ADD` for
    /// Kolibri-1).
    pub(super) fn moe_ffn_routed(
        &self,
        ffn_normed: &CudaSlice<f32>,
        routed: &[(usize, f32)],
        ffn_gate_exps: &Weight,
        ffn_up_exps: &Weight,
        ffn_down_exps: &Weight,
        ffn_out: &mut CudaSlice<f32>,
    ) -> Result<(), ReflexError> {
        let hidden_size = ffn_normed.len();
        let ffn_hidden_size = ffn_gate_exps.shape[1] as usize;
        let dest_row0 = self
            .device
            .htod_sync_copy(&[0u32])
            .map_err(|e| crate::gpu_err!(e, "moe dest_row htod: {e}"))?;
        for &(expert_idx, weight) in routed {
            let gate = self.expert_gemv(ffn_normed, ffn_gate_exps, expert_idx)?;
            let up = self.expert_gemv(ffn_normed, ffn_up_exps, expert_idx)?;
            let activated = self.silu_and_mul(&gate, &up, ffn_hidden_size)?;
            let down = self.expert_gemv(&activated, ffn_down_exps, expert_idx)?;
            let weight_dev = self
                .device
                .htod_sync_copy(&[weight])
                .map_err(|e| crate::gpu_err!(e, "moe weight htod: {e}"))?;
            self.moe_scatter_add(&down, &dest_row0, &weight_dev, ffn_out, hidden_size)?;
        }
        Ok(())
    }

    /// One-row [`Self::gemv_expert`] for any storage of a stacked per-expert
    /// tensor: a quantized-resident one goes through [`Self::gemv`] on that
    /// expert's slice ([`Self::quant_expert_weight`]).
    pub(super) fn expert_gemv(
        &self,
        x: &CudaSlice<f32>,
        w: &Weight,
        expert_idx: usize,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        match Self::quant_expert_weight(w, expert_idx)? {
            Some(ew) => self.gemv(x, &ew),
            None => self.gemv_expert(x, w, expert_idx),
        }
    }

    /// `x[rows, in_features] @ w[expert_idx]^T` for one expert group of
    /// batched prefill: a quantized-resident tensor goes through
    /// [`Self::gemm`] on that expert's slice, an f32/f16 one through
    /// [`Self::gemm_view`] on its zero-copy view (cuBLAS even for a one-row
    /// group, as before quantized experts existed).
    pub(super) fn expert_gemm(
        &self,
        x: &CudaSlice<f32>,
        w: &Weight,
        expert_idx: usize,
        rows: usize,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        if let Some(ew) = Self::quant_expert_weight(w, expert_idx)? {
            return self.gemm(x, &ew, rows);
        }
        let (view, in_features, out_features) = Self::expert_weight_view(w, expert_idx)?;
        self.gemm_view(x, &view, in_features, out_features, rows)
    }

    /// One `REFLEX_EXPERT_TRACE` line (see [`expert_trace_enabled`]).
    /// `router_logits` holds `rows` rows of `bias.len()` logits. Besides the
    /// picks, prints each row's margin between the `k`-th and `(k+1)`-th
    /// biased logit: a margin near zero is a routing near-tie, where another
    /// implementation's rounding can pick a different expert.
    fn print_expert_trace(router_logits: &[f32], bias: &[f32], k: usize, normalize: bool) {
        let mut experts = Vec::new();
        let mut margins = Vec::new();
        for row in router_logits.chunks(bias.len()) {
            if let Ok(routed) = route_sigmoid_logit_add(row, bias, k, normalize) {
                experts.extend(routed.iter().map(|&(e, _)| e.to_string()));
            }
            let mut biased: Vec<f32> = row.iter().zip(bias).map(|(l, b)| l + b).collect();
            biased.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            margins.push(match biased.get(k) {
                Some(next) => format!("{:.4}", biased[k - 1] - next),
                None => "inf".to_string(),
            });
        }
        eprintln!(
            "REFLEX_EXPERT_TRACE rows={} experts={} topk_margin={}",
            router_logits.len() / bias.len(),
            experts.join(","),
            margins.join(",")
        );
    }

    /// Kolibri-1 decode step for one layer; see [`KolibriLayerWeights`] for the
    /// data flow. The shared expert seeds the FFN accumulator, the routed
    /// experts add onto it, and `post_ffw_norm` is applied to the sum before
    /// the residual add.
    /// Uploads whichever of `experts` this lazily loaded layer doesn't have
    /// on the GPU yet (all of each one's stacked slices), and marks them
    /// resident. The compute stream waits for the copies, so the expert
    /// matmuls that follow read the real weights. Byte-identical to the
    /// eager load, so the output is too (docs/design/kolibri.md, Phase 4
    /// step 2).
    pub(super) fn ensure_experts(
        &self,
        lazy: &LazyExperts,
        experts: impl Iterator<Item = usize>,
    ) -> Result<(), ReflexError> {
        let mut resident = lazy.resident.borrow_mut();
        let mut missing: Vec<usize> = Vec::new();
        for e in experts {
            if e >= resident.len() {
                return Err(crate::reflex_err!(
                    Other,
                    "ensure_experts: expert {e} of {}",
                    resident.len()
                ));
            }
            if !resident[e] && !missing.contains(&e) {
                missing.push(e);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        let mut slices = Vec::with_capacity(missing.len() * lazy.stacks.len());
        for &e in &missing {
            for st in &lazy.stacks {
                let start = e * st.expert_len;
                slices.push((
                    st.device_base + start as u64,
                    &st.bytes[start..start + st.expert_len],
                ));
            }
        }
        self.dequant_pipeline.borrow_mut().upload_slices(&slices)?;
        for e in missing {
            resident[e] = true;
        }
        Ok(())
    }

    /// `(resident, total)` experts over every lazily loaded layer, or `None`
    /// when this model loaded its experts up front.
    pub fn lazy_expert_counts(&self) -> Option<(usize, usize)> {
        let mut any = false;
        let (mut r, mut t) = (0, 0);
        for layer in &self.layers {
            if let LayerWeights::Kolibri(l) = layer {
                if let Some(lazy) = &l.lazy {
                    let (lr, lt) = lazy.counts();
                    r += lr;
                    t += lt;
                    any = true;
                }
            }
        }
        any.then_some((r, t))
    }

    pub(super) fn forward_layer_kolibri(
        &self,
        layer: &KolibriLayerWeights,
        hidden: CudaSlice<f32>,
        residual_in: Option<CudaSlice<f32>>,
        position: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), ReflexError> {
        let (post_attn, ffn_normed) = self.forward_attn_block(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            None,
            layer.attn_mode,
            AttnExtras {
                gate: None,
                post_norm: Some((&layer.post_attention_norm, self.cfg.rmsnorm_eps)),
            },
            &layer.ffn_norm,
            hidden,
            residual_in,
            position,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;

        let shared_hidden_size = layer.ffn_gate_shexp.shape[1] as usize;
        let shared_gate = self.gemv(&ffn_normed, &layer.ffn_gate_shexp)?;
        let shared_up = self.gemv(&ffn_normed, &layer.ffn_up_shexp)?;
        let shared_activated = self.silu_and_mul(&shared_gate, &shared_up, shared_hidden_size)?;
        let mut ffn_out = self.gemv(&shared_activated, &layer.ffn_down_shexp)?;

        let router_logits_dev = self.gemv(&ffn_normed, &layer.ffn_gate_inp)?;
        let router_logits = self
            .device
            .dtoh_sync_copy(&router_logits_dev)
            .map_err(|e| crate::gpu_err!(e, "kolibri router dtoh: {e}"))?;
        let k = self.expert_used_count.ok_or_else(|| {
            ReflexError::Other("forward_layer_kolibri: no expert_used_count".to_string())
        })?;
        let routed =
            route_sigmoid_logit_add(&router_logits, &layer.exp_probs_b, k, layer.normalize_top_k)?;
        if let Some(lazy) = &layer.lazy {
            self.ensure_experts(lazy, routed.iter().map(|&(e, _)| e))?;
        }
        if expert_trace_enabled() {
            Self::print_expert_trace(&router_logits, &layer.exp_probs_b, k, layer.normalize_top_k);
        }
        self.moe_ffn_routed(
            &ffn_normed,
            &routed,
            &layer.ffn_gate_exps,
            &layer.ffn_up_exps,
            &layer.ffn_down_exps,
            &mut ffn_out,
        )?;

        let ffn_out = self.rmsnorm(
            &ffn_out,
            layer.post_ffw_norm.f32()?,
            1,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;
        Ok((post_attn, ffn_out))
    }

    /// Muse Glimmer decode step for one layer; see [`MuseLayerWeights`]. Returns
    /// the FFN output after `post_ffw_norm`, not yet added (as every decode
    /// layer does).
    pub(super) fn forward_layer_muse(
        &self,
        layer: &MuseLayerWeights,
        hidden: CudaSlice<f32>,
        residual_in: Option<CudaSlice<f32>>,
        position: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), ReflexError> {
        let (post_attn, ffn_normed) = self.forward_attn_block(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            None,
            layer.attn_mode,
            AttnExtras {
                gate: Some(&layer.attn_gate),
                post_norm: Some((&layer.post_attention_norm, MUSE_POST_NORM_EPS)),
            },
            &layer.ffn_norm,
            hidden,
            residual_in,
            position,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;
        let gate = self.gemv(&ffn_normed, &layer.ffn_gate)?;
        let up = self.gemv(&ffn_normed, &layer.ffn_up)?;
        let activated = self.silu_and_mul(&gate, &up, cfg.ffn_hidden_size)?;
        let down = self.gemv(&activated, &layer.ffn_down)?;
        let ffn_out = self.rmsnorm(
            &down,
            layer.post_ffw_norm.f32()?,
            1,
            cfg.hidden_size,
            MUSE_POST_NORM_EPS,
        )?;
        Ok((post_attn, ffn_out))
    }

    /// Batched-prefill variant of [`Self::forward_layer_muse`].
    pub(super) fn forward_layer_muse_batched(
        &self,
        layer: &MuseLayerWeights,
        hidden: CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let mut post_attn = self.forward_attn_block_batched(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            None,
            layer.attn_mode,
            AttnExtras {
                gate: Some(&layer.attn_gate),
                post_norm: Some((&layer.post_attention_norm, MUSE_POST_NORM_EPS)),
            },
            hidden,
            start_pos,
            rows,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;
        let ffn_normed = self.rmsnorm(
            &post_attn,
            layer.ffn_norm.f32()?,
            rows,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;
        let gate = self.gemm(&ffn_normed, &layer.ffn_gate, rows)?;
        let up = self.gemm(&ffn_normed, &layer.ffn_up, rows)?;
        let activated = self.silu_and_mul(&gate, &up, rows * cfg.ffn_hidden_size)?;
        let down = self.gemm(&activated, &layer.ffn_down, rows)?;
        let kind = layer.attn_mode.profile_kind();
        prof_mark(PrefillPhase::Ffn, kind)?;
        let ffn_out = self.rmsnorm(
            &down,
            layer.post_ffw_norm.f32()?,
            rows,
            cfg.hidden_size,
            MUSE_POST_NORM_EPS,
        )?;
        self.add_inplace(&mut post_attn, &ffn_out)?;
        prof_mark(PrefillPhase::FfnTail, kind)?;
        Ok(post_attn)
    }

    /// One decode layer. Returns `hidden` and the layer's FFN output *not yet
    /// added* to it: pass that as the next layer's `residual_in`, which adds it
    /// inside its attention norm (one launch instead of two), and add the last
    /// layer's yourself.
    pub(super) fn forward_layer(
        &self,
        layer: &LayerWeights,
        hidden: CudaSlice<f32>,
        residual_in: Option<CudaSlice<f32>>,
        position: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), ReflexError> {
        match layer {
            LayerWeights::Dense(l) => {
                self.forward_layer_dense(l, hidden, residual_in, position, k_cache, v_cache)
            }
            LayerWeights::Moe(l) => {
                self.forward_layer_moe(l, hidden, residual_in, position, k_cache, v_cache)
            }
            LayerWeights::Kolibri(l) => {
                self.forward_layer_kolibri(l, hidden, residual_in, position, k_cache, v_cache)
            }
            LayerWeights::Muse(l) => {
                self.forward_layer_muse(l, hidden, residual_in, position, k_cache, v_cache)
            }
        }
    }

    /// Batched-prefill variant of [`Self::forward_attn_block`]: normalizes,
    /// projects, RoPEs, and attends over `rows` positions at once (`rows *
    /// hidden_size` flat `hidden`, row-major) instead of one position per
    /// call -- see `Self::gemm`/`Self::rope_batch`/`Self::attention_prefill`.
    /// `start_pos` is this batch's first row's absolute position (row `r` is
    /// `start_pos + r`), matching `Self::prefill_dense_batched`'s resume
    /// convention (`--import-kv`'s `start_pos > 0` case).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attn_block_batched(
        &self,
        attn_norm: &Weight,
        attn_q: &Weight,
        attn_k: &Weight,
        attn_v: &Weight,
        attn_output: &Weight,
        attn_q_norm: &Option<Weight>,
        attn_k_norm: &Option<Weight>,
        attn_bias: Option<&QkvBias>,
        mode: AttnMode,
        extras: AttnExtras<'_>,
        mut hidden: CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let cfg = &self.cfg;
        let kind = mode.profile_kind();
        let normed = self.rmsnorm(
            &hidden,
            attn_norm.f32()?,
            rows,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;

        let mut q = self.gemm(&normed, attn_q, rows)?;
        let mut k = self.gemm(&normed, attn_k, rows)?;
        let mut v = self.gemm(&normed, attn_v, rows)?;
        let gate = match extras.gate {
            Some(g) => Some(self.gemm(&normed, g, rows)?),
            None => None,
        };
        if let Some(b) = attn_bias {
            self.add_rows_inplace(&mut q, b.q.f32()?)?;
            self.add_rows_inplace(&mut k, b.k.f32()?)?;
            self.add_rows_inplace(&mut v, b.v.f32()?)?;
        }
        prof_mark(PrefillPhase::QkvGemm, kind)?;

        if let Some(qn) = attn_q_norm {
            q = self.rmsnorm(
                &q,
                qn.f32()?,
                rows * cfg.num_q_heads,
                cfg.head_dim,
                cfg.rmsnorm_eps,
            )?;
        }
        if let Some(kn) = attn_k_norm {
            k = self.rmsnorm(
                &k,
                kn.f32()?,
                rows * cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rmsnorm_eps,
            )?;
        }

        if mode.rope {
            self.rope_batch(
                &mut q,
                start_pos,
                cfg.num_q_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                rows,
                cfg.rope_base,
                cfg.rope_type,
            )?;
            self.rope_batch(
                &mut k,
                start_pos,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                rows,
                cfg.rope_base,
                cfg.rope_type,
            )?;
        }
        self.encoder_temp_scale(&mut q, start_pos, rows, cfg.num_q_heads * cfg.head_dim)?;
        prof_mark(PrefillPhase::NormRope, kind)?;

        let kv_stride = cfg.num_kv_heads * cfg.head_dim;
        let offset = start_pos * kv_stride;
        let write_len = rows * kv_stride;
        self.kv_store_kv(
            *k.device_ptr(),
            *v.device_ptr(),
            k_cache,
            v_cache,
            offset,
            write_len,
        )?;
        prof_mark(PrefillPhase::KvCopy, kind)?;
        let seq_len = start_pos + rows;

        let k_view = k_cache.view(0..seq_len * kv_stride);
        let v_view = v_cache.view(0..seq_len * kv_stride);
        let mut attn_out = self.attention_prefill(
            &q,
            &k_view,
            &v_view,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            start_pos,
            rows,
            mode.window,
        )?;
        prof_mark(PrefillPhase::Attention, kind)?;
        if let Some(gate) = &gate {
            self.sigmoid_gate_inplace(&mut attn_out, gate)?;
        }
        let mut o_proj = self.gemm(&attn_out, attn_output, rows)?;
        if let Some((w, eps)) = extras.post_norm {
            o_proj = self.rmsnorm(&o_proj, w.f32()?, rows, cfg.hidden_size, eps)?;
        }
        self.add_inplace(&mut hidden, &o_proj)?;
        prof_mark(PrefillPhase::OProj, kind)?;
        Ok(hidden)
    }

    /// Batched-prefill variant of [`Self::forward_layer_dense`]: every
    /// projection in both the attention block and the FFN becomes one GEMM
    /// over all `rows` positions instead of `rows` separate GEMV launches --
    /// `Self::silu_and_mul`/`Self::add_inplace` need no change (already flat
    /// elementwise ops, see their doc comments).
    pub(super) fn forward_layer_dense_batched(
        &self,
        layer: &DenseLayerWeights,
        hidden: CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let mut post_attn = self.forward_attn_block_batched(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            layer.attn_bias.as_ref(),
            AttnMode::STANDARD,
            AttnExtras::default(),
            hidden,
            start_pos,
            rows,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;
        let ffn_normed = self.rmsnorm(
            &post_attn,
            layer.ffn_norm.f32()?,
            rows,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;
        let gate = self.gemm(&ffn_normed, &layer.ffn_gate, rows)?;
        let up = self.gemm(&ffn_normed, &layer.ffn_up, rows)?;
        let activated = self.silu_and_mul(&gate, &up, rows * cfg.ffn_hidden_size)?;
        let down = self.gemm(&activated, &layer.ffn_down, rows)?;

        self.add_inplace(&mut post_attn, &down)?;
        prof_mark(PrefillPhase::Ffn, LayerKind::Layer)?;
        Ok(post_attn)
    }

    /// Grouped-GEMM MoE FFN batching core, shared by [`Self::forward_layer_moe_batched`]
    /// (dense/MoE Qwen3) and [`Self::forward_mla_moe_ffn_batched`] (DeepSeek-V2/V3
    /// MLA): each of `rows` tokens routes to a different, data-dependent top-k subset
    /// of experts (host-side `route`, one call per row's logits), so
    /// there's no single shared weight matrix to run one GEMM against like the
    /// attention block's projections. Instead this groups rows by *which expert they
    /// selected* (bounded by `expert_count`, not by `rows * k`), and for every expert
    /// with at least one assigned row: gathers that group's rows out of `ffn_normed`
    /// (`Self::moe_gather`), runs the group through the expert's gate/up/down weights
    /// as one real GEMM apiece (`Self::gemm_view` against `Self::expert_weight_view`'s
    /// zero-copy per-expert slice) instead of `group_size` separate `Self::gemv_expert`
    /// launches, and weighted-scatter-adds the down-projected result straight into
    /// `ffn_out` (`Self::moe_scatter_add`) -- no host round trip anywhere in this loop,
    /// unlike the single-token/per-row path this replaces. `ffn_out` must already be
    /// allocated to `[rows, hidden_size]` and seeded with whatever this should
    /// accumulate on top of (zero for dense/MoE, MLA's always-on shared-expert output
    /// for `MlaFfn::Moe`, Kolibri-1's shared expert); this function only ever adds into
    /// it. `route` maps one row's `expert_count` logits to its `(expert, weight)` picks
    /// (softmax top-k for Qwen3-MoE/MLA, `SIGMOID_LOGIT_ADD` for Kolibri-1). `weight_scale` folds
    /// in a caller-side scalar (MLA's `routed_scaling_factor`; `1.0` -- a no-op -- for
    /// dense/MoE, which has no such knob) so the scatter kernel itself stays
    /// architecture-agnostic.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_ffn_grouped(
        &self,
        ffn_normed: &CudaSlice<f32>,
        rows: usize,
        hidden_size: usize,
        router_logits: &[f32],
        expert_count: usize,
        route: &MoeRouter,
        weight_scale: f32,
        ffn_gate_exps: &Weight,
        ffn_up_exps: &Weight,
        ffn_down_exps: &Weight,
        ffn_out: &mut CudaSlice<f32>,
    ) -> Result<(), ReflexError> {
        let mut groups: Vec<Vec<(u32, f32)>> = vec![Vec::new(); expert_count];
        for row in 0..rows {
            let row_logits = &router_logits[row * expert_count..(row + 1) * expert_count];
            let routed = route(row_logits)?;
            for (expert_idx, weight) in routed {
                groups[expert_idx].push((row as u32, weight * weight_scale));
            }
        }

        for (expert_idx, group) in groups.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let rows_e: Vec<u32> = group.iter().map(|&(r, _)| r).collect();
            let weights_e: Vec<f32> = group.iter().map(|&(_, w)| w).collect();

            let perm_row = self
                .device
                .htod_sync_copy(&rows_e)
                .map_err(|e| crate::gpu_err!(e, "moe_ffn_grouped upload rows_e: {e}"))?;
            let weight_dev = self
                .device
                .htod_sync_copy(&weights_e)
                .map_err(|e| crate::gpu_err!(e, "moe_ffn_grouped upload weights_e: {e}"))?;
            let group_size = rows_e.len();

            let x_e = self.moe_gather(ffn_normed, &perm_row, hidden_size)?;
            let gate_out_features = ffn_gate_exps.shape[1] as usize;
            let gate = self.expert_gemm(&x_e, ffn_gate_exps, expert_idx, group_size)?;
            let up = self.expert_gemm(&x_e, ffn_up_exps, expert_idx, group_size)?;
            let activated = self.silu_and_mul(&gate, &up, group_size * gate_out_features)?;
            let down = self.expert_gemm(&activated, ffn_down_exps, expert_idx, group_size)?;

            self.moe_scatter_add(&down, &perm_row, &weight_dev, ffn_out, hidden_size)?;
        }
        Ok(())
    }

    /// Batched-prefill variant of [`Self::forward_layer_moe`]: the attention block
    /// batches identically to the dense case (`Self::forward_attn_block_batched`), and
    /// the FFN tail now batches too, via grouped-GEMM MoE batching
    /// (`Self::moe_ffn_grouped`) instead of `Self::forward_layer_moe`'s per-row
    /// `Self::gemv_expert` loop.
    pub(super) fn forward_layer_moe_batched(
        &self,
        layer: &MoeLayerWeights,
        hidden: CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let mut post_attn = self.forward_attn_block_batched(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            layer.attn_bias.as_ref(),
            AttnMode::STANDARD,
            AttnExtras::default(),
            hidden,
            start_pos,
            rows,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;
        let ffn_normed = self.rmsnorm(
            &post_attn,
            layer.ffn_norm.f32()?,
            rows,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;
        let router_logits_dev = self.gemm(&ffn_normed, &layer.ffn_gate_inp, rows)?;
        let router_logits = self
            .device
            .dtoh_sync_copy(&router_logits_dev)
            .map_err(|e| crate::gpu_err!(e, "moe router dtoh: {e}"))?;
        let k = self.expert_used_count.ok_or_else(|| {
            ReflexError::Other(
                "forward_layer_moe_batched called on a model with no expert_used_count".to_string(),
            )
        })?;
        let num_experts = router_logits.len() / rows;

        let mut ffn_out = self
            .device
            .alloc_zeros::<f32>(rows * cfg.hidden_size)
            .map_err(|e| crate::gpu_err!(e, "moe ffn_out alloc: {e}"))?;
        self.moe_ffn_grouped(
            &ffn_normed,
            rows,
            cfg.hidden_size,
            &router_logits,
            num_experts,
            // Qwen3-MoE's convention: renormalize the selected top-k weights (crate::moe::route_top_k).
            &|logits| route_top_k_with_norm(logits, k, true),
            1.0, // no routed_scaling_factor-equivalent knob for dense/MoE.
            &layer.ffn_gate_exps,
            &layer.ffn_up_exps,
            &layer.ffn_down_exps,
            &mut ffn_out,
        )?;

        self.add_inplace(&mut post_attn, &ffn_out)?;
        prof_mark(PrefillPhase::Ffn, LayerKind::Layer)?;
        Ok(post_attn)
    }

    /// Batched-prefill variant of [`Self::forward_layer_kolibri`]: the shared
    /// expert runs as one GEMM over every row and seeds the accumulator; the
    /// routed experts batch through [`Self::moe_ffn_grouped`] with the
    /// `SIGMOID_LOGIT_ADD` router.
    pub(super) fn forward_layer_kolibri_batched(
        &self,
        layer: &KolibriLayerWeights,
        hidden: CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let mut post_attn = self.forward_attn_block_batched(
            &layer.attn_norm,
            &layer.attn_q,
            &layer.attn_k,
            &layer.attn_v,
            &layer.attn_output,
            &layer.attn_q_norm,
            &layer.attn_k_norm,
            None,
            layer.attn_mode,
            AttnExtras {
                gate: None,
                post_norm: Some((&layer.post_attention_norm, self.cfg.rmsnorm_eps)),
            },
            hidden,
            start_pos,
            rows,
            k_cache,
            v_cache,
        )?;

        let cfg = &self.cfg;
        let ffn_normed = self.rmsnorm(
            &post_attn,
            layer.ffn_norm.f32()?,
            rows,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;

        let shared_hidden_size = layer.ffn_gate_shexp.shape[1] as usize;
        let shared_gate = self.gemm(&ffn_normed, &layer.ffn_gate_shexp, rows)?;
        let shared_up = self.gemm(&ffn_normed, &layer.ffn_up_shexp, rows)?;
        let shared_activated =
            self.silu_and_mul(&shared_gate, &shared_up, rows * shared_hidden_size)?;
        let mut ffn_out = self.gemm(&shared_activated, &layer.ffn_down_shexp, rows)?;

        let router_logits_dev = self.gemm(&ffn_normed, &layer.ffn_gate_inp, rows)?;
        let router_logits = self
            .device
            .dtoh_sync_copy(&router_logits_dev)
            .map_err(|e| crate::gpu_err!(e, "kolibri router dtoh: {e}"))?;
        let k = self.expert_used_count.ok_or_else(|| {
            ReflexError::Other("forward_layer_kolibri_batched: no expert_used_count".to_string())
        })?;
        let num_experts = layer.exp_probs_b.len();
        if let Some(lazy) = &layer.lazy {
            // Every expert any row routes to: the union `moe_ffn_grouped`
            // is about to read. Routing is cheap host work, so it runs twice.
            let mut needed = Vec::new();
            for row in router_logits.chunks(num_experts) {
                let routed =
                    route_sigmoid_logit_add(row, &layer.exp_probs_b, k, layer.normalize_top_k)?;
                needed.extend(routed.into_iter().map(|(e, _)| e));
            }
            self.ensure_experts(lazy, needed.into_iter())?;
        }
        if expert_trace_enabled() {
            Self::print_expert_trace(&router_logits, &layer.exp_probs_b, k, layer.normalize_top_k);
        }
        self.moe_ffn_grouped(
            &ffn_normed,
            rows,
            cfg.hidden_size,
            &router_logits,
            num_experts,
            &|logits| route_sigmoid_logit_add(logits, &layer.exp_probs_b, k, layer.normalize_top_k),
            1.0,
            &layer.ffn_gate_exps,
            &layer.ffn_up_exps,
            &layer.ffn_down_exps,
            &mut ffn_out,
        )?;
        let kind = layer.attn_mode.profile_kind();
        prof_mark(PrefillPhase::Ffn, kind)?;

        let ffn_out = self.rmsnorm(
            &ffn_out,
            layer.post_ffw_norm.f32()?,
            rows,
            cfg.hidden_size,
            cfg.rmsnorm_eps,
        )?;
        self.add_inplace(&mut post_attn, &ffn_out)?;
        prof_mark(PrefillPhase::FfnTail, kind)?;
        Ok(post_attn)
    }

    /// Batched-prefill variant of [`Self::forward_layer`].
    pub(super) fn forward_layer_batched(
        &self,
        layer: &LayerWeights,
        hidden: CudaSlice<f32>,
        start_pos: usize,
        rows: usize,
        k_cache: &mut KvBuf,
        v_cache: &mut KvBuf,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        match layer {
            LayerWeights::Dense(l) => {
                self.forward_layer_dense_batched(l, hidden, start_pos, rows, k_cache, v_cache)
            }
            LayerWeights::Moe(l) => {
                self.forward_layer_moe_batched(l, hidden, start_pos, rows, k_cache, v_cache)
            }
            LayerWeights::Kolibri(l) => {
                self.forward_layer_kolibri_batched(l, hidden, start_pos, rows, k_cache, v_cache)
            }
            LayerWeights::Muse(l) => {
                self.forward_layer_muse_batched(l, hidden, start_pos, rows, k_cache, v_cache)
            }
        }
    }

    /// Sequential dense prefill: encodes `prompt` (a continuation, not a fresh
    /// prompt, when `imported.is_some()` -- no BOS is inserted in that
    /// case), seeds the K/V cache from `imported` first when resuming, then
    /// runs every prompt position through `forward_one_token_dense`
    /// sequentially, exactly like a from-scratch run just offset by
    /// `imported`'s `seq_len` -- the pre-batching behavior, kept unchanged
    /// as the verification oracle for [`Self::prefill_dense_batched`]
    /// (`prefill_batching_tests` below), the same role [`Self::prefill_hybrid`]
    /// plays for `prefill_hybrid_batched`. Not used by `generate_dense_impl`/
    /// `system1_evaluate` any more (both switched to `prefill_dense_batched`) -- kept only
    /// for the oracle role and any future direct caller. `extra_headroom` sizes the
    /// K/V cache with that many additional position slots beyond the
    /// encoded prompt itself. Returns the encoded prompt ids (including any
    /// inserted BOS), the final position's hidden state, the filled K/V
    /// caches, and the next absolute position a caller may write into.
    #[cfg(test)]
    pub(super) fn prefill_dense(
        &self,
        prompt: &str,
        imported: Option<DensePrefix<'_>>,
        extra_headroom: usize,
    ) -> Result<DensePrefillResult, ReflexError> {
        let start_pos = start_pos_of(imported);

        let mut ids = self
            .tokenizer
            .encode_continuation(prompt, dense_after_special(imported))?;
        if start_pos == 0 {
            if let Some(bos) = self.tokenizer.prompt_bos() {
                if ids.first() != Some(&bos) {
                    ids.insert(0, bos);
                }
            }
        }
        if ids.is_empty() {
            return Err(ReflexError::InvalidInput(
                "encode produced no tokens".to_string(),
            ));
        }

        let (mut k_caches, mut v_caches) =
            self.alloc_dense_kv_caches(imported, start_pos, ids.len(), extra_headroom)?;

        let mut position = start_pos;
        let mut hidden_dev: Option<CudaSlice<f32>> = None;
        for &token_id in &ids {
            hidden_dev = Some(self.forward_one_token_dense(
                token_id,
                position,
                &mut k_caches,
                &mut v_caches,
            )?);
            position += 1;
        }
        let hidden =
            hidden_dev.ok_or_else(|| ReflexError::Other("no tokens processed".to_string()))?;

        Ok((ids, hidden, k_caches, v_caches, position))
    }

    /// Shared K/V cache allocation behind [`Self::prefill_dense`] and
    /// [`Self::prefill_dense_batched`]: allocates every layer's `k_cache`/`v_cache`
    /// for `start_pos + rows + extra_headroom` positions and seeds the first
    /// `start_pos` from `imported` when resuming -- uploaded from a cache file, or
    /// copied device-to-device from a pinned prefix (`super::prefix`).
    pub(super) fn alloc_dense_kv_caches(
        &self,
        imported: Option<DensePrefix<'_>>,
        start_pos: usize,
        rows: usize,
        extra_headroom: usize,
    ) -> Result<DenseKvBuffers, ReflexError> {
        crate::limits::check_positions_up_to(
            start_pos,
            rows,
            extra_headroom,
            self.attn_impl.max_positions(),
        )?;

        let kv_stride = self.cfg.num_kv_heads * self.cfg.head_dim;
        let total_len = start_pos + rows + extra_headroom;
        // Both prefix paths below write all of `0..imported_len` (`kv_copy_prefix`
        // copies exactly that many; `check_state_len` makes every upload job that
        // long) or return an error, so only the rest is zeroed. Fresh prompts
        // (`start_pos == 0`) zero the whole cache.
        let imported_len = start_pos * kv_stride;
        let mut k_caches: Vec<KvBuf> = (0..self.layers.len())
            .map(|_| self.alloc_kv_zero_from(total_len * kv_stride, imported_len, "k_cache"))
            .collect::<Result<_, _>>()?;
        let mut v_caches: Vec<KvBuf> = (0..self.layers.len())
            .map(|_| self.alloc_kv_zero_from(total_len * kv_stride, imported_len, "v_cache"))
            .collect::<Result<_, _>>()?;

        match imported {
            None => {}
            Some(PrefixSource::Host { cache, copy_ms }) => {
                if cache.num_kv_heads != self.cfg.num_kv_heads
                    || cache.head_dim != self.cfg.head_dim
                {
                    return Err(crate::reflex_err!(KvCache,
                    "imported KV cache shape mismatch: file has num_kv_heads={} head_dim={}, model expects num_kv_heads={} head_dim={}",
                    cache.num_kv_heads, cache.head_dim, self.cfg.num_kv_heads, self.cfg.head_dim
                ));
                }
                if cache.k_caches.len() != self.layers.len() {
                    return Err(crate::reflex_err!(
                        KvCache,
                        "imported KV cache has {} layers, model has {}",
                        cache.k_caches.len(),
                        self.layers.len()
                    ));
                }
                let mut jobs = Vec::with_capacity(2 * k_caches.len());
                for (layer_idx, (k_host, v_host)) in
                    cache.k_caches.iter().zip(&cache.v_caches).enumerate()
                {
                    check_state_len(k_host, imported_len, "k_cache", layer_idx)?;
                    check_state_len(v_host, imported_len, "v_cache", layer_idx)?;
                    let k = &k_caches[layer_idx];
                    let v = &v_caches[layer_idx];
                    jobs.push((k.ptr_at(0), k.dtype(), k_host));
                    jobs.push((v.ptr_at(0), v.dtype(), v_host));
                }
                let narrow = self.kv_narrow_kernel()?;
                self.timed_prefix_copy(copy_ms, || {
                    self.dequant_pipeline.borrow_mut().upload_state(
                        &jobs,
                        &self.dequant_kernels.f16_to_f32_runs,
                        narrow,
                    )
                })?;
            }
            Some(PrefixSource::Device { state, copy_ms }) => {
                if state.k_caches.len() != self.layers.len() {
                    return Err(crate::reflex_err!(
                        KvCache,
                        "pinned prefix has {} layers, model has {}",
                        state.k_caches.len(),
                        self.layers.len()
                    ));
                }
                self.timed_prefix_copy(copy_ms, || {
                    for (layer_idx, (k_src, v_src)) in
                        state.k_caches.iter().zip(&state.v_caches).enumerate()
                    {
                        self.kv_copy_prefix(
                            k_src,
                            &mut k_caches[layer_idx],
                            imported_len,
                            &format!("fork k_cache layer {layer_idx}"),
                        )?;
                        self.kv_copy_prefix(
                            v_src,
                            &mut v_caches[layer_idx],
                            imported_len,
                            &format!("fork v_cache layer {layer_idx}"),
                        )?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok((k_caches, v_caches))
    }

    /// Batched-prefill variant of [`Self::prefill_dense`]: same signature and
    /// KV-cache allocation/import logic (kept byte-identical to `prefill_dense`
    /// so the two stay directly comparable -- see
    /// `prefill_dense_batched_matches_sequential_prefill` below), but runs
    /// every prompt token through each layer in one batched pass
    /// (`Self::forward_layer_batched`, `rows = ids.len()`) instead of looping
    /// `forward_one_token_dense` once per token. Unlike `prefill_dense`,
    /// whose returned `hidden` is already the single last-position vector,
    /// this returns the *whole* `[rows, hidden_size]` batched hidden state --
    /// callers that only want the last prompt position (every current
    /// caller) must slice it out with [`Self::last_row`].
    pub(super) fn prefill_dense_batched(
        &self,
        prompt: &str,
        imported: Option<DensePrefix<'_>>,
        extra_headroom: usize,
    ) -> Result<DensePrefillResult, ReflexError> {
        let start_pos = start_pos_of(imported);

        let mut ids = self
            .tokenizer
            .encode_continuation(prompt, dense_after_special(imported))?;
        if start_pos == 0 {
            if let Some(bos) = self.tokenizer.prompt_bos() {
                if ids.first() != Some(&bos) {
                    ids.insert(0, bos);
                }
            }
        }
        self.prefill_dense_batched_ids(ids, imported, extra_headroom)
    }

    /// [`Self::prefill_dense_batched`] on already-encoded `ids` (BOS, if any,
    /// already in place).
    pub(super) fn prefill_dense_batched_ids(
        &self,
        ids: Vec<u32>,
        imported: Option<DensePrefix<'_>>,
        extra_headroom: usize,
    ) -> Result<DensePrefillResult, ReflexError> {
        let start_pos = start_pos_of(imported);
        if ids.is_empty() {
            return Err(ReflexError::InvalidInput(
                "encode produced no tokens".to_string(),
            ));
        }
        let rows = ids.len();
        let (mut k_caches, mut v_caches) =
            self.alloc_dense_kv_caches(imported, start_pos, rows, extra_headroom)?;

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
        hidden = self.embedding_norm(hidden, rows)?;
        prof_mark(PrefillPhase::Embed, LayerKind::Layer)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden = self.forward_layer_batched(
                layer,
                hidden,
                start_pos,
                rows,
                &mut k_caches[layer_idx],
                &mut v_caches[layer_idx],
            )?;
        }
        if let Some(p) = prof {
            p.finish(rows)?;
        }

        Ok((ids, hidden, k_caches, v_caches, start_pos + rows))
    }

    /// Shared dense/MoE implementation behind `forward_prompt`,
    /// `forward_prompt_capture_kv`, and `generate` (Phase 3 round 2):
    /// decodes new tokens one at a time (via `Self::prefill_dense` for the
    /// prompt, then the same `forward_one_token_dense`/`lm_head_logits`/
    /// `crate::sampling::sample` trio per generated token) until
    /// `max_new_tokens` have been produced or `eos_token_id` comes up.
    /// `sampling.is_greedy()` (the default) makes `sample` delegate straight
    /// to the same `Self::argmax` this loop always used, so this stays
    /// byte-identical to the pre-sampling implementation in that case.
    /// Returns the generated token ids, their concatenated decoded text, the
    /// final per-layer K/V caches (still device-resident, sized with
    /// headroom for up to `max_new_tokens` generated positions -- callers
    /// downloading them for export must slice to `0..seq_len * kv_stride`,
    /// not the whole buffer), and the total sequence length reached.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_dense_impl(
        &self,
        prompt: &str,
        imported: Option<DensePrefix<'_>>,
        max_new_tokens: usize,
        sampling: &SamplingParams,
        mut on_first_token: impl FnMut(&[f32]),
        mut on_token: impl FnMut(u32, &str),
    ) -> Result<DenseGenerateResult, ReflexError> {
        if max_new_tokens == 0 {
            return Err(ReflexError::InvalidInput(
                "max_new_tokens must be at least 1".to_string(),
            ));
        }

        let (ids, hidden_batched, mut k_caches, mut v_caches, mut position) =
            self.prefill_dense_batched(prompt, imported, max_new_tokens)?;
        let mut hidden = self.last_row(&hidden_batched, ids.len(), self.cfg.hidden_size)?;

        let mut picker = self.token_picker(sampling)?;
        let mut pending_bytes: Vec<u8> = Vec::new();
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut first_logits =
            self.lm_head_logits(&hidden, self.cfg.hidden_size, self.cfg.rmsnorm_eps)?;
        let mut next_id = picker.pick(&mut first_logits)?;
        on_first_token(&first_logits);
        generated.push(next_id);
        on_token(
            next_id,
            &picker.stream_text(&self.tokenizer, &mut pending_bytes, next_id),
        );

        let use_ws = self.decode_ws_enabled();
        let mut logits = Vec::new();
        while generated.len() < max_new_tokens && !picker.stops_at(next_id) {
            if use_ws {
                self.decode_step_dense_ws(
                    next_id,
                    position,
                    &mut k_caches,
                    &mut v_caches,
                    &mut logits,
                )?;
            } else {
                hidden =
                    self.forward_one_token_dense(next_id, position, &mut k_caches, &mut v_caches)?;
                logits =
                    self.lm_head_logits(&hidden, self.cfg.hidden_size, self.cfg.rmsnorm_eps)?;
            }
            position += 1;
            next_id = picker.pick(&mut logits)?;
            generated.push(next_id);
            on_token(
                next_id,
                &picker.stream_text(&self.tokenizer, &mut pending_bytes, next_id),
            );
        }

        let text = picker.finish(&self.tokenizer, &generated)?;
        Ok((generated, text, k_caches, v_caches, position))
    }

    /// Dense/MoE Qwen3 path (the original, and still the only path with a
    /// committed real-GGUF test fixture) -- see [`Self::system1_evaluate`]'s
    /// doc comment for the overall approach. Supports both single- and
    /// multi-token candidates: multi-token continuation reuses the shared
    /// post-prompt KV headroom sequentially per candidate, safe since K/V is
    /// position-indexed and each candidate is scored to completion before
    /// the next one starts. `imported` resumes `prompt` after a cached prefix
    /// (`Model::system1_evaluate_resumed`), through the same prefill
    /// `generate_dense_impl` uses; the prefix itself is never written.
    pub(super) fn system1_evaluate_dense(
        &self,
        prompt: &str,
        imported: Option<DensePrefix<'_>>,
        candidates: &[System1Candidate],
        temperature: f32,
    ) -> Result<System1Response, ReflexError> {
        if candidates.is_empty() {
            return Err(ReflexError::InvalidInput(
                "system1_evaluate: candidates must not be empty".to_string(),
            ));
        }

        let after_special = dense_after_special(imported);
        let resolved: Vec<Vec<u32>> = candidates
            .iter()
            .map(|c| self.resolve_candidate_token_ids(prompt, &c.text, after_special))
            .collect::<Result<_, _>>()?;
        let max_len = resolved.iter().map(Vec::len).max().unwrap_or(1);

        let (ids, hidden_batched, mut k_caches, mut v_caches, base_position) =
            self.prefill_dense_batched(prompt, imported, max_len.saturating_sub(1))?;
        let hidden = self.last_row(&hidden_batched, ids.len(), self.cfg.hidden_size)?;

        // Batched first-token gather: the sub-50ms win for the common
        // single-token case (Yes/No, A-D, a 1-10 scale).
        let normed = self.rmsnorm(
            &hidden,
            self.output_norm.f32()?,
            1,
            self.cfg.hidden_size,
            self.cfg.rmsnorm_eps,
        )?;
        let first_tokens: Vec<u32> = resolved.iter().map(|ids| ids[0]).collect();
        let mut scores = self.gemv_gather_lm_head(&normed, &first_tokens)?;
        self.finish_logits(&mut scores);

        // Multi-token candidates: teacher-forced continuation, reusing the
        // shared post-prompt KV headroom sequentially per candidate (safe
        // since each candidate is scored to completion before the next one
        // starts).
        for (i, ids) in resolved.iter().enumerate() {
            if ids.len() < 2 {
                continue;
            }
            for (position, w) in (base_position..).zip(ids.windows(2)) {
                let (prev, next) = (w[0], w[1]);
                let h =
                    self.forward_one_token_dense(prev, position, &mut k_caches, &mut v_caches)?;
                let normed_step = self.rmsnorm(
                    &h,
                    self.output_norm.f32()?,
                    1,
                    self.cfg.hidden_size,
                    self.cfg.rmsnorm_eps,
                )?;
                let mut step = self.gemv_gather_lm_head(&normed_step, &[next])?;
                self.finish_logits(&mut step);
                scores[i] += step[0];
            }
        }

        Self::finish_system1_response(candidates, resolved, scores, temperature)
    }

    /// Muse Glimmer's weightless RMSNorm over `rows` embedding rows (eps
    /// `rmsnorm_eps`, as llama.cpp's `build_norm(.., LLM_NORM_RMS, -1)`); the
    /// input unchanged for every other model.
    pub(super) fn embedding_norm(
        &self,
        hidden: CudaSlice<f32>,
        rows: usize,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        match &self.muse {
            Some(m) => self.rmsnorm(
                &hidden,
                &m.ones,
                rows,
                self.cfg.hidden_size,
                self.cfg.rmsnorm_eps,
            ),
            None => Ok(hidden),
        }
    }

    /// Embeds `token_id` and runs it through every dense/MoE layer at
    /// absolute `position`, writing this position's K/V into `k_caches`/
    /// `v_caches` (preallocated device buffers, see `generate_dense_impl`).
    pub(super) fn forward_one_token_dense(
        &self,
        token_id: u32,
        position: usize,
        k_caches: &mut [KvBuf],
        v_caches: &mut [KvBuf],
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let hidden = self
            .device
            .htod_sync_copy(&self.token_embd.row(token_id)?)
            .map_err(|e| crate::gpu_err!(e, "embedding htod: {e}"))?;
        let mut hidden = self.embedding_norm(hidden, 1)?;
        let mut residual = None;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (h, ffn_out) = self.forward_layer(
                layer,
                hidden,
                residual,
                position,
                &mut k_caches[layer_idx],
                &mut v_caches[layer_idx],
            )?;
            hidden = h;
            residual = Some(ffn_out);
        }
        if let Some(ffn_out) = residual {
            self.add_inplace(&mut hidden, &ffn_out)?;
        }
        Ok(hidden)
    }

    /// Dense/MoE-only: runs the same forward pass as `forward_prompt` but
    /// also downloads the per-layer K/V caches (sliced to exactly the
    /// positions actually written -- `generate_dense_impl`'s buffers carry
    /// extra headroom this capture doesn't use) to host memory for
    /// `--export-kv` to serialize. Hybrid models use
    /// `forward_prompt_capture_kv_hybrid` instead, MLA models
    /// `forward_prompt_capture_kv_mla`.
    pub fn forward_prompt_capture_kv(
        &self,
        prompt: &str,
    ) -> Result<((u32, String), crate::kv_io::DenseKvCache), ReflexError> {
        self.check_generative()?;
        if self.hybrid.is_some() {
            return Err(ReflexError::Other("--export-kv on a hybrid Qwen3.5 model needs forward_prompt_capture_kv_hybrid, not this function".to_string()));
        }
        if self.mla.is_some() {
            return Err(ReflexError::Other("--export-kv on an MLA model needs forward_prompt_capture_kv_mla, not this function".to_string()));
        }
        if self.gemma4.is_some() {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "--export-kv is not supported for Gemma 4 models yet"
            ));
        }
        if self.muse.is_some() {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "--export-kv is not supported for muse-glimmer models yet"
            ));
        }
        if self.granite.is_some() {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "--export-kv is not supported for granitehybrid (Granite 4.0-H) models yet"
            ));
        }
        let (generated, text, cache) = self.generate_capture_kv_dense(
            prompt,
            None,
            &SamplingParams::default(),
            |_logits| {},
            |_id, _text| {},
        )?;
        Ok(((generated[0], text), cache))
    }

    /// The body of [`Self::forward_prompt_capture_kv`], also reached through
    /// `Model::generate_capture_kv`: generates one token after `prompt`
    /// (resuming from `imported` when given) and downloads the caches, which
    /// then hold exactly the imported positions plus the prompt's.
    pub(super) fn generate_capture_kv_dense(
        &self,
        prompt: &str,
        imported: Option<&crate::kv_io::DenseKvCache>,
        sampling: &SamplingParams,
        on_first_token: impl FnMut(&[f32]),
        on_token: impl FnMut(u32, &str),
    ) -> Result<(Vec<u32>, String, crate::kv_io::DenseKvCache), ReflexError> {
        let copy_ms = Cell::new(None);
        let src = imported.map(|cache| PrefixSource::Host {
            cache,
            copy_ms: &copy_ms,
        });
        let space_prefix_next = self
            .tokenizer
            .ends_after_special(prompt, dense_after_special(src));
        let (generated, text, k_caches, v_caches, seq_len) =
            self.generate_dense_impl(prompt, src, 1, sampling, on_first_token, on_token)?;
        let cache = self.download_dense_kv(
            &DenseDeviceKv {
                seq_len,
                k_caches,
                v_caches,
                space_prefix_next,
            },
            self.kv_cache_dtype(),
        )?;
        Ok((generated, text, cache))
    }

    /// Downloads a device-resident dense/MoE state's first `seq_len` positions
    /// (its buffers may carry generation headroom past that) for export, as
    /// `dtype` (see [`StateDownload`]).
    pub(super) fn download_dense_kv(
        &self,
        d: &DenseDeviceKv,
        dtype: crate::kv_io::KvDtype,
    ) -> Result<crate::kv_io::DenseKvCache, ReflexError> {
        let per_layer_len = d.seq_len * self.cfg.num_kv_heads * self.cfg.head_dim;
        let mut dl = StateDownload::new(self, dtype)?;
        let mut download = |caches: &[KvBuf], what: &str| {
            caches
                .iter()
                .map(|c| dl.get_kv(c, per_layer_len, dtype, what))
                .collect::<Result<Vec<_>, _>>()
        };
        let k_caches = download(&d.k_caches, "k_cache")?;
        let v_caches = download(&d.v_caches, "v_cache")?;
        dl.finish()?;
        Ok(crate::kv_io::DenseKvCache {
            seq_len: d.seq_len,
            num_kv_heads: self.cfg.num_kv_heads,
            head_dim: self.cfg.head_dim,
            k_caches,
            v_caches,
            space_prefix_next: Some(d.space_prefix_next),
        })
    }
}
