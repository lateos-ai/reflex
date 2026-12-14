# Reflex Python bindings (ctypes)

A dependency-free wrapper over the engine's C FFI (`include/reflex_engine.h`).
It uses only the standard library, so it works in the smallest Python images
where the engine's shared library is present.

Build the library (the default release build produces `libreflex_engine.so` /
`reflex_engine.dll` / `libreflex_engine.dylib` next to the `reflex` binary):

```sh
cargo build --release
export REFLEX_LIBRARY=$PWD/target/release/libreflex_engine.so
```

Install the package from this directory (`pip install ./bindings/python`) or put
`bindings/python` on `PYTHONPATH`, then:

```python
from reflex_engine import Model

with Model.load("Qwen3-0.6B-Q4_K_M.gguf") as model:
    ids, text = model.generate("Once upon a time", max_new_tokens=16)
    print(ids, text)

    scored = model.system1("The answer is", [" yes", " no"])
    for c in scored.candidates:
        print(c.text, c.probability)

# Caller-managed KV prefix snapshots, same files as `reflex --save-state`:
model = Model.load("Qwen3-0.6B-Q4_K_M.gguf")
model.save_state("You are a helpful assistant.", "prefix.rflxsn")
model.close()

with Model.load("Qwen3-0.6B-Q4_K_M.gguf") as model:
    model.load_state("prefix.rflxsn")
    print(model.generate("Summarize the doc.", max_new_tokens=32))
```

Errors raise `ReflexError` with `.kind` one of `ERROR_CODES` (for example
`context_overflow` or `out_of_memory`). The engine is `batch_size` 1 by design,
so use one `Model` per process/thread and serialize calls; a host orchestrator
is responsible for concurrency, never the engine or this wrapper.
