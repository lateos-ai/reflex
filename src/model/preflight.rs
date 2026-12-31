//! Host-only GGUF preflight: everything that can be checked about a file
//! *before* a CUDA device is initialized or a single weight is uploaded.
//!
//! `Model::load` already rejects unsupported files, but it runs after the
//! caller has paid `CudaDevice::new` (driver init + primary context, hundreds
//! of milliseconds on a cold rented GPU). The checks here are pure metadata and
//! tensor-table work, so the CLI subcommands call this right after
//! `GgufFile::open` and fail with the same message without touching CUDA.
//!
//! It also produces the bits `reflex doctor --model` reports: the tensor quant
//! mix, an f16/f32 resident-memory estimate, and which attention path the
//! architecture can take. Keeping the architecture dispatch here in sync with
//! `Model::load_with_options` is deliberate; a new loader must be added in both
//! places (a mismatch fails safe: the model load still validates).

use super::config::{
    is_encoder, parse_encoder_config, parse_gemma4_config, parse_granite_hybrid_config,
    parse_hybrid_layer_kinds, parse_hybrid_moe_config, parse_kolibri_config, parse_mla_config,
    parse_model_config, parse_muse_config, Pooling,
};
use crate::error::ReflexError;
use crate::gguf::{GgufFile, GgufValue};

/// Metadata + tensor-table facts a file exposes without a GPU.
#[derive(Debug, Clone)]
pub struct Report {
    pub architecture: String,
    /// Dispatch name matching [`super::ArchitectureKind::as_str`].
    pub kind: &'static str,
    pub context_length: Option<u64>,
    pub tensor_count: usize,
    /// `(ggml type name, tensor count)`, sorted by type name.
    pub quant_counts: Vec<(String, usize)>,
    /// Every tensor's element count at 2 bytes each (how much the default f16
    /// matrix residency would need, ignoring lazy/quant-resident modes).
    pub resident_f16_bytes: u64,
    /// The same at 4 bytes each (`--weights f32`).
    pub resident_f32_bytes: u64,
    /// Which attention kernel family this architecture gets.
    pub attention: String,
    /// Human-readable caveats (quant-residency support, encoder restrictions).
    pub notes: Vec<String>,
}

impl Report {
    pub fn quant_summary(&self) -> String {
        self.quant_counts
            .iter()
            .map(|(name, n)| format!("{name}:{n}"))
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Runs every host-side check and builds the report. Errors use the same
/// categories/messages the real load would, so a caller can surface them
/// verbatim.
pub fn inspect(file: &GgufFile) -> Result<Report, ReflexError> {
    let architecture = file
        .metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .ok_or_else(|| crate::reflex_err!(Gguf, "missing general.architecture metadata key"))?
        .to_string();
    let key = |suffix: &str| format!("{architecture}.{suffix}");

    // Reject a quant type no dequantizer knows about before any upload: the
    // later load would otherwise fail mid-pipeline after a partial upload.
    let mut quant_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for t in &file.tensors {
        let name = t.ggml_type.name();
        if let crate::gguf::GgmlType::Unknown(code) = t.ggml_type {
            return Err(crate::reflex_err!(
                UnsupportedArchitecture,
                "tensor '{}' uses ggml_type {code}, which this build has no dequantizer for",
                t.name
            ));
        }
        *quant_counts.entry(name).or_default() += 1;
    }

    let mut element_count = 0u64;
    for t in &file.tensors {
        element_count = element_count.saturating_add(t.element_count());
    }

    let mut notes = Vec::new();
    let head_dim;
    let kind;
    match architecture.as_str() {
        "qwen35" | "qwen35moe" => {
            kind = "hybrid";
            let block_count = meta_u64(file, &key("block_count"))
                .ok_or_else(|| crate::reflex_err!(Gguf, "missing {}", key("block_count")))?
                as usize;
            let nextn = meta_u64(file, &key("nextn_predict_layers")).unwrap_or(0);
            if nextn != 0 {
                return Err(crate::reflex_err!(
                    UnsupportedArchitecture,
                    "{} MTP/NextN blocks (nextn_predict_layers={nextn}) are not supported \
                     (reconvert with convert_hf_to_gguf.py --no-mtp to drop them)",
                    key("nextn_predict_layers")
                ));
            }
            parse_hybrid_layer_kinds(file, &architecture, block_count)?;
            if architecture == "qwen35moe" {
                parse_hybrid_moe_config(file, &architecture)?;
            }
            head_dim = meta_u64(file, &key("attention.key_length"))
                .map(|v| v as usize)
                .unwrap_or(0);
            notes.push(
                "Gated DeltaNet + gated-attention hybrid; SSM prefill walks rows inside each \
                 kernel (no chunked scan)"
                    .to_string(),
            );
        }
        "deepseek2" => {
            kind = "mla";
            parse_mla_config(file)?;
            head_dim = 0;
            notes.push(
                "MLA compressed-KV path; tiled/decode attention kernels do not apply \
                 (`mla_attention` runs instead)"
                    .to_string(),
            );
        }
        "gemma4" => {
            kind = "gemma4";
            parse_gemma4_config(file)?;
            head_dim = 0;
            notes.push(
                "Gemma 4 per-layer head dims (256 sliding / 512 global); prefill uses \
                 attention_tiled, decode uses the online kernel"
                    .to_string(),
            );
        }
        "granitehybrid" => {
            kind = "granitehybrid";
            head_dim = parse_granite_hybrid_config(file)?.head_dim;
            notes.push(
                "Granite 4.0-H Mamba-2 hybrid: prefill attention passes its own \
                 attention.scale to the tensor-core/tiled kernels; decode uses the online kernel"
                    .to_string(),
            );
        }
        "kolibri1" => {
            kind = "dense";
            let (_, layers) = parse_kolibri_config(file)?;
            head_dim = 0;
            notes.push(format!(
                "Kolibri-1 stacked experts ({layers} layers); REFLEX_QUANT_RESIDENT=1 and \
                 REFLEX_LAZY_EXPERTS=1 are supported"
            ));
        }
        "muse-glimmer" => {
            kind = "dense";
            let (mc, layers) = parse_muse_config(file)?;
            head_dim = mc.layer.head_dim;
            let global = mc.sliding_layers.iter().filter(|&&s| !s).count();
            notes.push(format!(
                "Muse Glimmer: {layers} dense layers, {global} full-attention (no RoPE) and the \
                 rest sliding-window ({}); text only. LoRA, KV cache files and an f16 KV cache \
                 are not supported yet",
                mc.sliding_window
            ));
        }
        _ => {
            kind = "dense";
            let (cfg, _, moe) = parse_model_config(file)?;
            head_dim = cfg.head_dim;
            if is_encoder(file, &architecture) {
                let enc = parse_encoder_config(file, &architecture, &cfg)?;
                notes.push(
                    if enc.is_some_and(|e| e.pooling == Pooling::DecisionReadout) {
                        "Decision model (attention.causal=false, decision.type set): only IPC \
                         label_prompts / the sidecar's /v1/systemone work, one full \
                         bidirectional read per question"
                    } else {
                        "Embedding model (attention.causal=false): generation/System1 are \
                         rejected; only `reflex embed`/IPC embed/FFI reflex_embed work"
                    }
                    .to_string(),
                );
            } else if moe.is_some() {
                notes.push("Generic MoE: routed experts via top-k, no shared experts".to_string());
            }
        }
    }

    let attention = attention_path(kind, head_dim);
    let quant_names: Vec<&str> = quant_counts.keys().map(|s| s.as_str()).collect();
    if quant_names.iter().any(|n| *n == "Q4_K" || *n == "Q6_K") && kind != "gemma4" {
        notes.push(
            "Q4_K/Q6_K weights can stay quantized-resident with REFLEX_QUANT_RESIDENT=1"
                .to_string(),
        );
    }
    if kind == "gemma4" {
        notes.push(
            "Gemma 4 keeps Q8_0 matrix weights quantized; other quants load by dequant".into(),
        );
    }

    let context_length = meta_u64(file, &key("context_length"));
    Ok(Report {
        architecture,
        kind,
        context_length,
        tensor_count: file.tensors.len(),
        quant_counts: quant_counts.into_iter().collect(),
        resident_f16_bytes: element_count.saturating_mul(2),
        resident_f32_bytes: element_count.saturating_mul(4),
        attention,
        notes,
    })
}

fn attention_path(kind: &str, head_dim: usize) -> String {
    match kind {
        "mla" => "mla_attention (compressed KV)".to_string(),
        "gemma4" => "tiled prefill (d256/d512) + online decode".to_string(),
        "granitehybrid" => match head_dim {
            64 | 128 => format!(
                "tensor-core prefill with f16 weights on sm_75+, else tiled prefill (d{head_dim}) + online decode (online prefill below 64 rows)"
            ),
            d => format!("online prefill and decode (head dim {d} has no tiled kernel)"),
        },
        _ => match head_dim {
            64 | 128 => format!(
                "tensor-core prefill with f16 weights on sm_75+, else tiled prefill (d{head_dim}) + fused decode (online fallback below 64 rows)"
            ),
            256 => format!(
                "tiled prefill (d{head_dim}) + fused decode (online fallback below 64 rows)"
            ),
            0 => "online (head dim not read host-side)".to_string(),
            d => format!("online fallback (head dim {d} has no tiled/decode kernel)"),
        },
    }
}

fn meta_u64(file: &GgufFile, name: &str) -> Option<u64> {
    file.metadata.get(name).and_then(GgufValue::as_u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_on_a_dense_fixture_if_present() {
        let path = std::path::Path::new("test-data/tiny-qwen3moe.gguf");
        let Ok(file) = GgufFile::open(path) else {
            return;
        };
        let r = inspect(&file).expect("preflight accepts a supported fixture");
        assert_eq!(r.architecture, "qwen3moe");
        assert!(!r.quant_counts.is_empty());
        assert!(r.resident_f16_bytes > 0 && r.resident_f32_bytes == r.resident_f16_bytes * 2);
    }

    #[test]
    fn supported_fixture_families_pass_host_preflight() {
        for name in [
            "test-data/tiny-qwen3moe.gguf",
            "test-data/tiny-qwen2.gguf",
            "test-data/tiny-qwen35moe.gguf",
            "test-data/tiny-gemma4.gguf",
            "test-data/tiny-granitehybrid.gguf",
            "test-data/tiny-kolibri1.gguf",
            "test-data/deepseek-tiny-mla.gguf",
            "test-data/tiny-mla-v3.gguf",
            "test-data/tiny-mistral3-embed.gguf",
        ] {
            let Ok(file) = GgufFile::open(name) else {
                continue;
            };
            let r = inspect(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!r.architecture.is_empty());
            assert!(r.resident_f16_bytes > 0, "{name} has no tensors");
        }
    }

    #[test]
    fn explicitly_unsupported_ssm_headers_are_rejected() {
        for name in [
            "test-data/mamba2-130m-header.gguf",
            "test-data/jamba-900m-header.gguf",
            "test-data/falcon-h1-tiny-90m-header.gguf",
        ] {
            let Ok(file) = GgufFile::open(name) else {
                continue;
            };
            assert!(inspect(&file).is_err(), "{name} should be rejected");
        }
    }

    #[test]
    fn head_dim_drives_the_attention_note() {
        assert!(attention_path("dense", 128).contains("tiled prefill"));
        assert!(attention_path("dense", 64).contains("tensor-core prefill"));
        assert!(!attention_path("dense", 256).contains("tensor-core"));
        assert!(attention_path("dense", 96).contains("online fallback"));
        assert_eq!(attention_path("mla", 0), "mla_attention (compressed KV)");
    }
}
