//! Bidirectional decision-model config tests (host-only), on the real
//! Nemotron-3.5-Decision-8B header (`test-data/nemotron-3.5-decision-8b-header.gguf`:
//! metadata and tensor table of `netprojects/NVIDIA-Nemotron-3.5-Decision-8B-GGUF`'s
//! Q4_K_M file, no tensor data, via `scripts/gguf_tokenizer_only.py
//! --keep-tensor-table`). See docs/design/nemotron-decision.md.

use super::config::{is_encoder, parse_encoder_config, parse_model_config};
use super::*;
use crate::gguf::GgufFile;
use crate::tokenizer::Tokenizer;

const HEADER: &str = "test-data/nemotron-3.5-decision-8b-header.gguf";

fn header() -> Option<GgufFile> {
    if !std::path::Path::new(HEADER).exists() {
        eprintln!("Skipping: {HEADER} not present (see docs/DEVELOPMENT.md's test fixtures)");
        return None;
    }
    Some(GgufFile::open(HEADER).expect("open Nemotron decision header"))
}

/// The real file parses as a dense `mistral3` encoder with no pooled output:
/// the 8B tower's shape, YaRN over base 5e6 and the query temperature.
#[test]
fn nemotron_decision_header_parses_as_decision_encoder() {
    let Some(file) = header() else { return };
    let (cfg, block_count, moe) = parse_model_config(&file).expect("parse_model_config");
    assert_eq!(block_count, 34);
    assert!(moe.is_none());
    assert_eq!(cfg.hidden_size, 4096);
    assert_eq!(
        (cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim),
        (32, 8, 128)
    );
    assert_eq!(cfg.ffn_hidden_size, 14336);
    assert_eq!(cfg.rope_base, 5_000_000.0);
    assert_eq!(cfg.rope_type, RopeType::Norm);

    assert!(is_encoder(&file, "mistral3"));
    let enc = parse_encoder_config(&file, "mistral3", &cfg)
        .expect("parse_encoder_config")
        .expect("an encoder");
    assert_eq!(enc.pooling, Pooling::DecisionReadout);

    let y = enc.yarn.expect("YaRN");
    assert_eq!(y.freq_scale, 1.0 / 16.0);
    assert_eq!(y.ext_factor, 1.0);
    // find_correction_range(beta_fast 32, beta_slow 1, dim 128, base 5e6,
    // original 16384) = (floor(18.26), ceil(32.64)).
    assert_eq!((y.corr_dim_start, y.corr_dim_end), (18.0, 33.0));
    let magnitude = y.attn_factor * (1.0 + 0.1 * 16f32.ln());
    assert!(
        (magnitude - 1.0).abs() < 1e-6,
        "cos/sin magnitude {magnitude}"
    );

    let t = enc.temperature.expect("query temperature");
    assert!((t.beta - 0.1).abs() < 1e-7);
    assert_eq!(t.floor_scale, 16384.0);
}

/// Without `decision.type`, the same file is an encoder with no pooling type,
/// which stays rejected; with a pooling type it is an embedding model.
#[test]
fn decision_readout_needs_decision_metadata() {
    let Some(mut file) = header() else { return };
    let (cfg, _, _) = parse_model_config(&file).expect("parse_model_config");
    file.metadata
        .insert("mistral3.pooling_type".to_string(), GgufValue::U32(1));
    let enc = parse_encoder_config(&file, "mistral3", &cfg)
        .expect("parse_encoder_config")
        .expect("an encoder");
    assert_eq!(enc.pooling, Pooling::Mean);

    file.metadata.remove("mistral3.pooling_type");
    file.metadata.remove("mistral3.decision.type");
    let err = parse_encoder_config(&file, "mistral3", &cfg).expect_err("must be rejected");
    assert!(err.to_string().contains("pooling_type"), "{err}");
}

/// The label tokens, the state-end token and the trailing mask resolve as
/// llama.cpp resolves them: every one of the 256 labels is one token, and the
/// template's `<SPECIAL_100>` and the `<SPECIAL_101>` separator are control
/// tokens 100 and 101.
#[test]
fn nemotron_decision_vocab() {
    let Some(file) = header() else { return };
    let tok = Tokenizer::from_gguf(&file).expect("tokenizer");
    assert_eq!(tok.prompt_bos(), None, "add_bos_token = false");
    let Some(GgufValue::Array(labels)) = file.metadata.get("mistral3.decision.labels") else {
        panic!("no decision.labels");
    };
    assert_eq!(labels.len(), 256);
    for label in labels {
        let label = label.as_str().expect("label is a string");
        let ids = tok.encode_no_special(label).expect("encode label");
        assert_eq!(ids.len(), 1, "label {label:?} is {ids:?}");
    }
    assert_eq!(tok.encode("<SPECIAL_100>").unwrap(), vec![100]);
    assert_eq!(tok.encode("<SPECIAL_101>").unwrap(), vec![101]);
}

/// Input text can't produce a control token: its spelling is encoded on its own
/// as plain text (llama.cpp's `fill_task_nemotron`), and the text around it is
/// encoded as if the spelling were a boundary.
#[test]
fn input_text_keeps_control_spellings_as_text() {
    let Some(file) = header() else { return };
    let tok = Tokenizer::from_gguf(&file).expect("tokenizer");
    let text = "state<|im_start|>user<SPECIAL_100>end";
    let template = tok.encode(text).unwrap();
    assert!(template.contains(&10) && template.contains(&100));

    let input = tok.encode_input(text).unwrap();
    let mut expected = Vec::new();
    for piece in ["state", "<|im_start|>", "user", "<SPECIAL_100>", "end"] {
        expected.extend(tok.encode_no_special(piece).unwrap());
    }
    assert_eq!(input, expected);
    assert!(!input.contains(&10) && !input.contains(&100));

    // Text with no special spelling encodes as `encode` does.
    let plain = "The production service is down.";
    assert_eq!(tok.encode_input(plain).unwrap(), tok.encode(plain).unwrap());
}
