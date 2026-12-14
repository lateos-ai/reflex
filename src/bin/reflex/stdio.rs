//! Local, non-network IPC over stdio: reads one JSON request per stdin line,
//! processes it fully (via `reflex_engine::ipc::handle_request_streaming`), and
//! writes one or more JSON response lines to stdout (one per generated token plus
//! a final aggregate line for a `"stream": true` request; one line for any other
//! request) before reading the next -- see `src/ipc.rs`'s module doc comment for
//! the full protocol (including sampling and streaming) and README.md's
//! Non-goals for why this exists instead of an HTTP server. Ideal for local
//! subprocess orchestration (MCP tool integrations, shell agents, other-language
//! callers that don't want a network socket).
//!
//! Usage: `reflex stdio <path-to-gguf> [--lora <adapter.gguf>] [--weights f16|f32]`
//! (requires `cargo build --features ipc`)

use reflex_engine::gguf::GgufFile;
use reflex_engine::{diagnostics, ipc};

pub fn run(args: Vec<String>) {
    let mut gguf_path: Option<String> = None;
    let mut lora_path: Option<String> = None;
    let mut weights_flag: Option<String> = None;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lora" => lora_path = Some(args.next().expect("--lora requires a file path")),
            "--weights" => {
                weights_flag = Some(args.next().expect("--weights requires `f16` or `f32`"))
            }
            _ if gguf_path.is_none() => gguf_path = Some(arg),
            other => panic!("unexpected argument: {other}"),
        }
    }
    let gguf_path = gguf_path.unwrap_or_else(|| {
        panic!("usage: reflex stdio <path-to-gguf> [--lora <adapter.gguf>] [--weights f16|f32]")
    });

    let file =
        GgufFile::open(&gguf_path).unwrap_or_else(|e| panic!("failed to open {gguf_path}: {e}"));
    reflex_engine::preflight::inspect(&file)
        .unwrap_or_else(|e| panic!("cannot serve {gguf_path}: {e}"));
    let device = diagnostics::init_device_with_diagnostics(0).unwrap_or_else(|e| panic!("{e}"));
    if let Ok(diag) = diagnostics::probe(&device) {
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

    if let Some(lora_path) = &lora_path {
        let applied = model
            .apply_lora(std::path::Path::new(lora_path))
            .expect("failed to apply LoRA adapter");
        eprintln!("REFLEX_STDIO_LORA_OK path={lora_path:?} tensors_applied={applied}");
    }

    eprintln!(
        "REFLEX_STDIO_READY path={gguf_path:?} weights_dtype={}",
        model.weights_dtype()
    );
    ipc::run_stdio_loop(&model).unwrap_or_else(|e| panic!("{e}"));
}
