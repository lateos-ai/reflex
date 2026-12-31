//! GPU tests for Muse Glimmer (`muse-glimmer`) on `test-data/tiny-muse-f32.gguf`:
//! a random-weight `MuseGlimmerForConditionalGeneration` (8 layers in the real
//! [sliding x3, global] pattern, hidden 256, 8 query and 2 KV heads of 64,
//! window 32, sigmoid attention gate, sandwich norms with their own epsilon,
//! weightless embedding norm, q-scale, logit scale 0.5 then soft-cap 2.0, the
//! real 202,048-token Muse tokenizer), converted by llama.cpp `2bbde6c`'s unmodified
//! `convert_hf_to_gguf.py --outtype f32`. Source, the llama.cpp reference tool
//! (`ref.cpp`) and the ablation script: `test-data/tiny-muse-src.tar.gz`.
//! Dropping the gate, the sliding pattern, the window, the q-scale or either
//! post norm changes llama.cpp's greedy output; the logit scale and soft-cap
//! keep the ranking, so only [`tiny_muse_system1_matches_llamacpp_logit_sums`]
//! catches those. Conventions: docs/design/muse-glimmer.md.

use super::*;
use crate::sampling::SamplingParams;
use cudarc::driver::CudaDevice;

const FIXTURE: &str = "test-data/tiny-muse-f32.gguf";
const CANDIDATE: &str = " the end of the story";
const REP: &str = "The quick brown fox jumps over the lazy dog while the cat watches. ";

/// The comparison prompts: two short ones, a 100-token one and a 534-token one
/// (both past the 32-token window; the long one also takes the tiled prefill
/// kernel). The archive's fifth prompt (a literal `<|begin_of_text|>`) is left
/// out: llama.cpp adds a second BOS in front of it and Reflex's dense path
/// doesn't, for every model.
fn prompts() -> [(&'static str, String); 4] {
    let p100 = REP.repeat(7);
    let p400: String = (1..=28).map(|i| format!("{REP} Chapter {i}. ")).collect();
    [
        ("capital", "The capital of France is".to_string()),
        ("once", "Once upon a time".to_string()),
        ("p100", p100),
        ("p400", p400),
    ]
}

/// llama.cpp `2bbde6c` greedy ids for [`prompts`], 40 tokens, f32 weights and
/// KV cache, flash attention off, EOS-only stopping (`ref.cpp` with
/// `REF_NO_FA=1 REF_KV_F32=1 REF_EOS_ONLY=1`), CUDA build: `p400` on a T4, the
/// others on an A10G (the T4 run gave the same ids for them). On Ampere, add
/// `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`: without it llama.cpp's f32-weight matmuls
/// aren't strict f32 there, and `p400` splits from these ids at step 4.
const GOLDEN: [&[u32]; 4] = [
    &[
        31201, 123678, 755, 27040, 188609, 199076, 95888, 27221, 180982, 195103, 153370, 194438,
        195364, 31409, 123550, 52257, 97461, 8676, 168060, 29137, 27316, 169212, 27786, 87680,
        30880, 140951, 134548, 181227, 137684, 191315, 139005, 147775, 174040, 125728, 180083,
        103238, 9225, 152401, 98143, 180459,
    ],
    &[
        45351, 24031, 61708, 31192, 134930, 138440, 149563, 48894, 39231, 138134, 44609, 98367,
        81020, 100669, 58487, 47163, 33131, 37466, 97934, 18197, 133207, 8617, 124376, 148068,
        104220, 59764, 192421, 184737, 21140, 3465, 168796, 162635, 61904, 79538, 90881, 152166,
        128275, 125370, 186433, 201998,
    ],
    &[
        1214, 195004, 75734, 99633, 181099, 184115, 11622, 15502, 194012, 191786, 166820, 25182,
        77154, 173667, 42666, 80109, 104628, 35265, 171854, 16283, 67501, 137288, 139346, 66999,
        71769, 1640, 12270, 50185, 162122, 169011, 133915, 173517, 33450, 58858, 153412, 60893,
        133118, 29638, 19245, 150519,
    ],
    &[
        186161, 44943, 156079, 114721, 190814, 92988, 136475, 117553, 66237, 110416, 175530, 58571,
        151884, 85414, 100982, 53445, 11732, 184813, 85022, 186587, 114959, 190723, 65189, 140635,
        88906, 3248, 187014, 97540, 45443, 152997, 126500, 43669, 145023, 33933, 154574, 72620,
        27498, 198293, 168793, 82122,
    ],
];

/// llama.cpp's sum of [`CANDIDATE`]'s token logits after each prompt (same
/// run, printed to 4 decimals).
const GOLDEN_LOGIT_SUM: [f32; 4] = [0.3453, -1.5038, -1.1578, -1.5292];

fn load() -> Option<Model> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    if !path.exists() {
        eprintln!("Skipping: {FIXTURE} not present (test-data/tiny-muse-src.tar.gz)");
        return None;
    }
    let file = crate::gguf::GgufFile::open(&path).expect("open tiny-muse-f32");
    let device = CudaDevice::new(0).expect("failed to init CUDA device 0");
    let opts = LoadOptions {
        weights: WeightsDtype::F32,
        lora_adapter: None,
    };
    let model = Model::load_with_options(device, &file, &opts).expect("load tiny-muse-f32");
    assert!(model.muse.is_some(), "tiny-muse-f32 loads as Muse Glimmer");
    Some(model)
}

fn greedy(model: &Model, prompt: &str, n: usize) -> Vec<u32> {
    model
        .generate(
            prompt,
            n,
            None,
            &SamplingParams::default(),
            |_| {},
            |_, _| {},
        )
        .expect("generate")
        .0
}

/// Token-for-token greedy agreement with llama.cpp, f32 weights.
#[test]
#[ignore]
fn tiny_muse_fixture_matches_llamacpp() {
    let Some(model) = load() else { return };
    let mut failures = Vec::new();
    for ((name, prompt), want) in prompts().iter().zip(GOLDEN) {
        assert!(!want.is_empty(), "{name}: golden not recorded");
        let got = greedy(&model, prompt, want.len());
        let agree = got.iter().zip(want).take_while(|(a, b)| a == b).count();
        eprintln!("{name}: {agree}/{} agree", want.len());
        if got != want {
            failures.push(format!(
                "{name}\n  reflex:    {got:?}\n  llama.cpp: {want:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "mismatches:\n{}", failures.join("\n"));
}

/// System1's score for a 5-token candidate equals llama.cpp's logit sum: the
/// check that sees the logit scale and soft-cap. llama.cpp prints 4 decimals;
/// the T4 run differed by at most 1.2e-4.
#[test]
#[ignore]
fn tiny_muse_system1_matches_llamacpp_logit_sums() {
    const TOL: f32 = 3e-4;
    let Some(model) = load() else { return };
    let candidates = [System1Candidate {
        text: CANDIDATE.to_string(),
    }];
    let mut failures = Vec::new();
    for ((name, prompt), want) in prompts().iter().zip(GOLDEN_LOGIT_SUM) {
        let r = model
            .system1_evaluate(prompt, &candidates, 1.0)
            .expect("system1_evaluate");
        let got = r.results[0].score;
        assert_eq!(r.results[0].token_ids.len(), 5, "{name}: candidate tokens");
        eprintln!("{name}: reflex {got:.6} llama.cpp {want:.4}");
        if (got - want).abs() > TOL {
            failures.push(format!("{name}: reflex {got} llama.cpp {want}"));
        }
    }
    assert!(
        failures.is_empty(),
        "score mismatches:\n{}",
        failures.join("\n")
    );
}

/// The online prefill kernel gives the tiled kernel's tokens on the long
/// prompt (a regression check on the window handling in both).
#[test]
#[ignore]
fn tiny_muse_online_attention_matches_tiled() {
    let Some(model) = load() else { return };
    let (_, prompt) = &prompts()[3];
    model.attn_tiled.set_enabled(false);
    let online = greedy(&model, prompt, GOLDEN[3].len());
    model.attn_tiled.set_enabled(true);
    assert_eq!(online, GOLDEN[3], "online attention vs llama.cpp");
}
