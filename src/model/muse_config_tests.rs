//! Host-only tests for [`parse_muse_config`]: the real Muse Glimmer 1.5 header
//! (`test-data/muse-glimmer-1.5-30b-ud-q4kxl-header.gguf`, unsloth's
//! `UD-Q4_K_XL` through `scripts/gguf_tokenizer_only.py --keep-tensor-table`)
//! and synthetic headers for the refusals. Conventions:
//! docs/design/muse-glimmer.md.

use super::config::{parse_muse_config, MuseConfig};
use super::kolibri_config_tests::{Header, Val};
use super::*;
use crate::gguf::GgufFile;

fn real_header() -> Option<GgufFile> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("test-data/muse-glimmer-1.5-30b-ud-q4kxl-header.gguf");
    if !path.exists() {
        eprintln!("skipping: {} not present", path.display());
        return None;
    }
    Some(GgufFile::open(&path).expect("open Muse Glimmer header"))
}

#[test]
fn muse_real_header_parses_to_the_published_shape() {
    let Some(file) = real_header() else { return };
    let (cfg, blocks): (MuseConfig, usize) = parse_muse_config(&file).expect("parse");
    assert_eq!(blocks, 52);
    let l = &cfg.layer;
    assert_eq!((l.hidden_size, l.ffn_hidden_size), (6656, 19968));
    assert_eq!((l.num_q_heads, l.num_kv_heads, l.head_dim), (32, 2, 128));
    assert_eq!(l.rotary_dim, 128);
    assert_eq!(l.rope_type, RopeType::Norm);
    assert_eq!(l.rope_base, 500_000.0);
    assert!((l.rmsnorm_eps - 1e-5).abs() < 1e-12);
    assert_eq!(cfg.sliding_window, 2048);
    let want: Vec<bool> = (0..52).map(|i| i % 4 != 3).collect();
    assert_eq!(cfg.sliding_layers, want, "[T, T, T, F] x 13");
    assert!((cfg.logit_scale - 1.0 / 26f32.sqrt()).abs() < 1e-7);
    assert_eq!(cfg.final_logit_softcap, Some(20.0));
}

/// The generic dense path must refuse the file instead of loading it without
/// the gate, post norms and sliding pattern.
#[test]
fn muse_real_header_is_refused_by_the_generic_dense_parser() {
    let Some(file) = real_header() else { return };
    match parse_model_config(&file) {
        Ok(_) => panic!("the generic path must refuse muse-glimmer"),
        Err(err) => assert!(err.to_string().contains("parse_muse_config"), "{err}"),
    }
}

/// `reflex check`/`bench`/`doctor` run [`preflight::inspect`] before loading,
/// so it must route `muse-glimmer` to its own parser too.
#[test]
fn muse_real_header_passes_preflight() {
    let Some(file) = real_header() else { return };
    let report = preflight::inspect(&file).expect("preflight");
    assert_eq!(report.kind, "dense");
}

/// A small header with Muse Glimmer's keys and tensor names (4 layers, one
/// global), for the refusal tests.
fn tiny() -> Header {
    let (h, ff, q, kv, d) = (64u64, 128u64, 4u64, 2u64, 16u64);
    let a = |s: &str| format!("muse-glimmer.{s}");
    let kvs = vec![
        ("general.architecture".to_string(), Val::Str("muse-glimmer")),
        (a("block_count"), Val::U32(4)),
        (a("embedding_length"), Val::U32(h as u32)),
        (a("feed_forward_length"), Val::U32(ff as u32)),
        (a("attention.head_count"), Val::U32(q as u32)),
        (a("attention.head_count_kv"), Val::U32(kv as u32)),
        (a("attention.key_length"), Val::U32(d as u32)),
        (a("attention.value_length"), Val::U32(d as u32)),
        (a("attention.layer_norm_rms_epsilon"), Val::F32(1e-5)),
        (a("rope.freq_base"), Val::F32(500_000.0)),
        (a("attention.sliding_window"), Val::U32(16)),
        (
            a("attention.sliding_window_pattern"),
            Val::Bools(vec![true, true, true, false]),
        ),
        (a("logit_scale"), Val::F32(0.25)),
        (a("final_logit_softcapping"), Val::F32(20.0)),
    ];
    let t = |n: &str, s: &[u64]| (format!("blk.0.{n}.weight"), s.to_vec());
    let tensors = vec![
        t("attn_q", &[h, q * d]),
        t("attn_k", &[h, kv * d]),
        t("attn_v", &[h, kv * d]),
        t("attn_gate", &[h, q * d]),
        t("attn_output", &[q * d, h]),
        t("ffn_gate", &[h, ff]),
        t("ffn_up", &[h, ff]),
        t("ffn_down", &[ff, h]),
        t("attn_q_norm", &[d]),
        t("attn_k_norm", &[d]),
        t("post_attention_norm", &[h]),
        t("post_ffw_norm", &[h]),
    ];
    Header { kv: kvs, tensors }
}

fn refusal(h: &Header) -> String {
    match parse_muse_config(&h.open()) {
        Ok(_) => panic!("expected a refusal"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn muse_tiny_header_parses() {
    let (cfg, blocks) = parse_muse_config(&tiny().open()).expect("parse");
    assert_eq!(blocks, 4);
    assert_eq!(cfg.sliding_layers, [true, true, true, false]);
    assert_eq!(cfg.logit_scale, 0.25);
}

#[test]
fn muse_refuses_a_missing_or_short_sliding_pattern() {
    let mut h = tiny();
    h.remove("muse-glimmer.attention.sliding_window_pattern");
    assert!(refusal(&h).contains("missing muse-glimmer.attention.sliding_window_pattern"));
    h.set(
        "muse-glimmer.attention.sliding_window_pattern",
        Val::Bools(vec![true, false]),
    );
    assert!(refusal(&h).contains("has 2 entries but block_count is 4"));
}

#[test]
fn muse_refuses_rope_scaling_mtp_biases_and_rope_freqs() {
    let mut h = tiny();
    h.set("muse-glimmer.rope.scaling.type", Val::Str("yarn"));
    assert!(refusal(&h).contains("rope.scaling.type"));

    let mut h = tiny();
    h.set("muse-glimmer.nextn_predict_layers", Val::U32(1));
    assert!(refusal(&h).contains("MTP"));

    for extra in ["rope_freqs.weight", "blk.0.attn_q.bias", "output.bias"] {
        let mut h = tiny();
        h.tensors.push((extra.to_string(), vec![8]));
        assert!(refusal(&h).contains(extra), "{extra}");
    }
}

#[test]
fn muse_refuses_shapes_that_disagree_with_the_metadata() {
    let mut h = tiny();
    h.tensors.retain(|(n, _)| n != "blk.0.attn_gate.weight");
    assert!(refusal(&h).contains("missing blk.0.attn_gate.weight"));

    let mut h = tiny();
    for t in &mut h.tensors {
        if t.0 == "blk.0.attn_gate.weight" {
            t.1 = vec![64, 32];
        }
    }
    assert!(refusal(&h).contains("blk.0.attn_gate.weight has shape"));

    let mut h = tiny();
    h.set("muse-glimmer.attention.value_length", Val::U32(32));
    assert!(refusal(&h).contains("value_length"));
}

#[test]
fn muse_refuses_a_missing_logit_scale() {
    let mut h = tiny();
    h.remove("muse-glimmer.logit_scale");
    assert!(refusal(&h).contains("missing muse-glimmer.logit_scale"));
}
