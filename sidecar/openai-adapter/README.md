# reflex-openai-adapter

An OpenAI-compatible `POST /v1/chat/completions` HTTP sidecar in front of the Reflex
core engine. This is the escape-hatch pattern the root project's `README.md`/
`docs/DEVELOPMENT.md` Non-goals sections describe and defer: **the core `reflex` engine never
grows a network socket or a thread pool** — this crate is a separate process, in its
own Cargo project, that translates real HTTP traffic (OpenRouter, the OpenAI Python/
JS SDKs, curl, anything that speaks the OpenAI Chat Completions API) into calls
against one managed `reflex stdio <gguf>` child process over the JSON-line IPC
protocol `src/ipc.rs` (in the repo root) defines.

## Why a separate crate

- **No new dependencies enter the core engine's dependency graph.** This crate has
  its own `Cargo.toml`/`Cargo.lock` and is deliberately *not* a member of the root
  `Cargo.toml` workspace (the root crate has no `[workspace]` table at all) and does
  not depend on the `reflex-engine` library crate. It never invokes `nvcc` and builds
  with a plain stable Rust toolchain — no CUDA toolkit required.
- **The core engine's `batch_size == 1`/strictly-sequential contract is preserved
  underneath.** This sidecar's HTTP side happily accepts concurrent connections
  (axum + tokio), but every request is funneled through a single background worker
  task that owns the one managed `reflex stdio` process's stdin/stdout exclusively —
  see `src/reflex_client.rs`'s module doc comment. The worker never dequeues the next
  HTTP-originated request until it has read the previous one's `"event": "final"` IPC
  line, so two racing HTTP requests can never interleave writes to the same IPC
  connection, and only ever one `reflex` process is spawned, not one per request.

## Usage

Build the core engine with the `ipc` feature first (from the repo root):

```
cargo build --release --features ipc
```

Then, from this directory:

```
cargo build --release
./target/release/reflex-openai-adapter <path-to-gguf> \
  --reflex-bin ../../target/release/reflex \
  --host 127.0.0.1 --port 8000
```

`--reflex-bin` defaults to `reflex` (resolved via `PATH`) if omitted. Full flag list:

```
reflex-openai-adapter <path-to-gguf> [--reflex-bin <path>] [--host <addr>]
  [--port <port>] [--lora <adapter.gguf>] [--weights f16|f32] [--model-name <name>]
  [--default-max-tokens <n>] [--no-chat-template] [--chat-template-file <path>]
  [--owned-by <name>] [--pricing-prompt <str>] [--pricing-completion <str>]
  [--region <str>] [--max-tokens-cap <n>] [--max-prompt-bytes <n>]
  [--max-queue-depth <n>] [--request-timeout-secs <n>]
```

- `--lora <adapter.gguf>` is forwarded straight through to `reflex stdio`'s own
  `--lora` flag (see Phase 4/Embeddability in the root `README.md`).
- `--weights f16|f32` is forwarded to `reflex stdio --weights`: how the engine stores
  matrix weights on the GPU (`f16`, its default, or the exact `f32` reference mode). Left
  out, the child uses its own default or an inherited `REFLEX_WEIGHTS`.
- `--model-name` sets the `model` field returned in responses when a request doesn't
  specify one of its own; defaults to the GGUF file's stem.
- `--default-max-tokens` (default `256`) is used when a request omits `max_tokens`.
  It must not exceed `--max-tokens-cap` (a startup error otherwise).
- `--no-chat-template` forces the old generic role-labeled flattening
  (`"System: ...\nUser: ...\nAssistant:"`) even when the loaded GGUF ships its own
  `tokenizer.chat_template`. Useful as an A/B-comparison switch and as an escape
  hatch if a template is misbehaving.
- `--chat-template-file <path>` supplies an explicit Jinja2 chat-template file
  (same syntax as a GGUF's `tokenizer.chat_template` string) for a GGUF that doesn't
  ship one of its own. Mutually exclusive with `--no-chat-template`.
- `--owned-by <name>` (default `reflex`), `--pricing-prompt`/`--pricing-completion
  <str>` (default `"0"` each), `--region <str>` (no default) populate the
  `GET /v1/models` metadata described below. None of these affect inference; they're
  informational fields a caller (or an OpenRouter provider-listing application) reads.

#### Request limits

The engine behind this sidecar runs one job at a time, so without limits a single
request (say, `max_tokens: 100000`) would block every other caller. Each limit has a
default and a flag; every rejection is an OpenAI-shaped `{"error": {"message",
"type", "code"}}` body:

| Flag | Default | Over the limit |
|---|---|---|
| `--max-tokens-cap <n>` | `2048` | `400`, code `max_tokens_exceeded`. Rejected, never silently clamped. |
| `--max-prompt-bytes <n>` | `262144` | `400`, code `context_length_exceeded`. Measured on the rendered prompt, in bytes, since the sidecar has no tokenizer. Request bodies over `2 × this + 64 KiB` are refused with `413` before parsing. |
| `--max-queue-depth <n>` | `16` | `429`, code `queue_full`, `Retry-After: 1`. Counts jobs queued *or running* in the engine. |
| `--request-timeout-secs <n>` | `300` | `504`, code `request_timeout` (or, mid-stream, one `data: {"error": ...}` event before `[DONE]`). |

The timeout only frees the *client*: the engine has no cancel operation, so a
timed-out job keeps running to completion (the sidecar drains its output so the next
job starts cleanly) and still counts toward `--max-queue-depth` until it finishes. A
job whose client gave up while it was still *queued* is skipped entirely.
`--max-tokens-cap` is the real protection; the timeout is a backstop.

At startup the adapter tries to load and render-test the GGUF's own
`tokenizer.chat_template` metadata once (or `--chat-template-file`'s contents, if
given) -- not per-request -- and logs exactly one line to stderr saying which source
it's using, or why it fell back to the generic flattening (no template present, the
template failed to compile, or it failed a render self-test). If the template loads
successfully at startup but a specific request still fails to render against it
(e.g. an unusual message shape a template's own Jinja logic doesn't handle), that one
request falls back to the flattening too, with its own stderr line -- a bad template
degrades gracefully, it never takes the sidecar down or silently produces a garbled
prompt.

Templates render the way Hugging Face's `apply_chat_template` renders them:
`trim_blocks` and `lstrip_blocks` on, `{% break %}`/`{% continue %}` available, and
Python's string, dict and list methods (`.startswith()`, `.get()`, ...) through
`minijinja-contrib`'s `pycompat`. A template that rejects a leading system message
(Mistral's only accepts alternating user/assistant turns) gets the system text folded
into the first user turn instead (`"{system}

{user}"`). The 12 chat models the
Runpod Hub worker offers render byte-identical to Python `jinja2` under those settings.

**Stop tokens.** At startup the adapter also reads the model's end-of-generation
tokens from the GGUF (`src/stop_tokens.rs`) and logs them: the EOS, EOT and EOM ids
plus any token whose text is a known end-of-turn marker (`<|im_end|>`,
`<|endoftext|>`, `<|eot_id|>`, `<end_of_turn>`, Gemma 4's `<turn|>`, ..., llama.cpp's
list). Every chat request sends them as the engine's `stop_token_ids`, so a model
whose turn ends on something other than its EOS stops there, and the stop token's text
never appears in `content` or in a streamed delta.

Once running, it logs `REFLEX_ADAPTER_READY addr=<host>:<port>` to stderr (the
managed `reflex` child's own stderr, including its `REFLEX_STDIO_READY` line, is
forwarded too, prefixed `[reflex]`).

### Example

```
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-0.6b",
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "max_tokens": 8
  }'
```

Or with the OpenAI Python SDK, pointed at this sidecar instead of api.openai.com:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="qwen3-0.6b",
    messages=[{"role": "user", "content": "The capital of France is"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

`api_key` is required by the SDK's client constructor but never checked or used —
this sidecar has no auth (see Known limitations).

## Optional signed audit records

Build with `--features attestation` and set `REFLEX_ATTESTATION_KEY` to a PKCS#8 v2 DER
Ed25519 key (`openssl genpkey -algorithm ed25519 | openssl pkcs8 -topk8 -nocrypt
-outform DER`). Each completed chat (streaming and non-streaming), classify, embeddings
and `/v1/systemone` request appends one signed JSON line to `REFLEX_AUDIT_LOG`; with no
log path set it goes to stderr. The record carries the request id, model label, prompt
SHA-256, generated token ids, output SHA-256, timestamp and key id, with the signature
covering a fixed canonical byte string. Off by default: neither `ring` nor any crypto
code is in the default sidecar build, and an unset key means no hashing/logging.

## Scope

Implements `POST /v1/chat/completions`, both non-streaming (JSON) and streaming
(`"stream": true`, Server-Sent Events, `chat.completion.chunk` objects terminated by
a `data: [DONE]` line) — see `src/main.rs::build_sse_stream`/`non_streaming_response`.
Also exposes `GET /healthz`, a three-state health check (see Known limitations
below): `200`/plain `"ok"` once the managed `reflex` child has finished loading the
model and is ready to serve a request; `204`/no body while it's alive but still
loading; `503`/JSON if the child is gone. The `204` "initializing" state matters for
callers that measure cold-start duration from this endpoint's transition to healthy
(e.g. a RunPod Serverless load-balancing endpoint, which treats `204` as
"initializing" and `200` as "healthy" by the same convention) -- without it, this
endpoint would report "ready" the moment its own HTTP port is bound, well before
`reflex stdio`'s model load actually finishes. Also exposes
`GET /v1/models` (standard OpenAI list-of-one-model shape, plus `context_length`,
`pricing`, and `datacenter_location` extension fields set via the `--owned-by`/
`--pricing-*`/`--region` flags above -- useful on their own, and specifically shaped
for a future OpenRouter provider-listing application, which requires a `/v1/models`
endpoint with this kind of metadata).

Request fields honored: `model`, `messages` (`role`/`content`, string content only),
`temperature`, `top_p`, `max_tokens`, `stream`, `seed`, `response_format` (below).
`top_k` is accepted too as a Reflex-specific extension (not part of the OpenAI schema)
since `IpcSamplingParams` supports it. `temperature` omitted or `<= 0` selects greedy
argmax, mirroring `IpcRequest::sampling_params`'s own rule. Other fields are ignored,
including the IPC-only `pin_prefix`, `use_pinned`, `import_kv` and `export_kv`: the
pinned slot and cache files belong to whoever drives `reflex stdio`/`uds` directly
(an orchestrator), not to HTTP callers, and the sidecar never forwards them.

### `response_format`: JSON Schema output

`response_format` constrains the reply to one JSON value that validates against a
schema, using the engine's constrained decoding (see
[docs/design/agent-relay.md](../../docs/design/agent-relay.md), "JSON Schema
constrained decoding (phase C)"):

```
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Invent a fictional person. Reply with their name, age and city as JSON."}],
    "max_tokens": 96,
    "response_format": {"type": "json_schema", "json_schema": {"name": "person", "strict": true,
      "schema": {"type": "object",
                 "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
                 "required": ["name", "age", "city"]}}}
  }'
```

Real response (Tesla T4, `Qwen3-0.6B-Q4_K_M`, greedy; the properties come out in
schema order, not alphabetically):

```json
{"id":"chatcmpl-reflex-0","object":"chat.completion","created":1792337380,"model":"Qwen3-0.6B-Q4_K_M",
 "choices":[{"index":0,"message":{"role":"assistant","content":"{\"name\": \"Lila\", \"age\": 25, \"city\": \"New York\"}"},"finish_reason":"stop"}],
 "usage":{"prompt_tokens":15,"completion_tokens":22,"total_tokens":37}}
```

Without the schema, the same request opens with Qwen3's `<think>` block. With
`"stream": true` the deltas join to the same text.

- `{"type": "json_schema", "json_schema": {"schema": {...}}}`: the schema goes to the
  engine as written, so properties come out in the order the schema lists them (the
  sidecar passes it through as raw JSON text; it only removes the whitespace between
  tokens, since an IPC request is one line). `name`, `description` and `strict` are
  accepted and not used: the schema is always enforced, as if `strict` were `true`.
  `schema` is required.
- `{"type": "json_object"}`: any JSON object (the schema `{"type": "object"}`). Unlike
  OpenAI, the prompt doesn't need to mention JSON.
- `{"type": "text"}`, or no `response_format`: unconstrained, as before.
- Any other `type` is a `400`.

The supported schema subset is the engine's: `type`, `properties`, `required`,
`additionalProperties` (`false` or omitted), `items`, `enum`, `const`, `anyOf`, and a
local `$ref` into the root's `$defs`, plus annotation keywords such as `description`.
Any other keyword (`pattern`, `minLength`, `format`, `oneOf`, ...) is rejected rather
than silently ignored: the response is `400` `invalid_request_error` with code
`invalid_input` and a message naming the keyword, in streaming mode too. When
`properties` is given, the object has no other properties. The output is compact JSON,
with at most one space after each `:` and `,`. See phase C in
[agent-relay.md](../../docs/design/agent-relay.md) for the full rules.

`max_tokens` has to cover the whole value. If it runs out first, the engine fails the
request rather than return JSON that doesn't parse: non-streaming, that's a `400`
`invalid_request_error` with code `grammar_dead_end`; streaming, the tokens already
sent are followed by an `{"error": {..., "code": "grammar_dead_end"}}` event and
`data: [DONE]`, with no `finish_reason` chunk. A completed value ends at EOS, so its
`finish_reason` is `"stop"`; the usual heuristic (below) applies, so a value whose EOS
lands exactly on the `max_tokens`-th token reports `"length"`.

### `POST /v1/classify`

Reflex's System1 candidate scoring over HTTP, for classification and routing
decisions. Not an OpenAI endpoint: OpenAI has no classification API, so the shape is
this sidecar's own (`src/classify.rs`). The engine runs the prompt through one prefill
and scores every label as a continuation of it; nothing is generated.

```
curl http://127.0.0.1:8000/v1/classify \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Review: The battery died after two days. Sentiment:",
    "labels": [" positive", " negative"]
  }'
```

Real response (Tesla T4, `Qwen3-0.6B-Q4_K_M`; ~10 ms per request once warm):

```json
{
  "id": "classify-reflex-0", "object": "classification", "created": 1791412558,
  "model": "Qwen3-0.6B-Q4_K_M",
  "label": " negative", "label_index": 1,
  "labels": [
    {"label": " positive", "probability": 0.08692727, "score": 15.241831, "tokens": 1},
    {"label": " negative", "probability": 0.9130727, "score": 17.593575, "tokens": 1}
  ],
  "entropy": 0.42612946
}
```

The probabilities are identical to `reflex system1` on the same prompt and labels.
Request fields:

- `prompt` (string, used exactly as given) **or** `messages` (chat messages, rendered
  like `/v1/chat/completions` renders them, with the assistant turn opened, so the
  labels are scored as the start of the reply). Exactly one.
- `labels`: 1 to 64 non-empty strings. Each is scored as the literal text that follows
  the prompt, so it usually wants a leading space (`" urgent"`, not `"urgent"`). A label
  that doesn't tokenize as a clean continuation of the prompt fails the request with
  `400` `invalid_input`.
- `temperature` (optional, positive, default `1.0`): softmax temperature over the label
  scores. It sharpens or flattens `probability` without changing the ranking.
- `model` (optional): echoed back, as on the chat endpoint.

`probability` is relative to this label set only (it sums to 1 over `labels`), not a
probability over the vocabulary. `score` is the engine's input to that softmax: the sum
of the label's raw token logits, not a log-probability. `label` is the most probable
label (the first one on a tie), and `entropy` is in bits (0 is certain,
`log2(labels.len())` is uniform). The same request limits apply: the prompt plus its
longest label counts against `--max-prompt-bytes`, and the queue-depth and timeout
limits work as for chat.

**Choosing labels and prompts:**

- **Use labels of equal token length, ideally one token each.** Because `score` sums raw
  logits, a longer label scores higher for its length alone. On the T4, `" urgent and
  critical"` (3 tokens) beat `" routine"` (1 token) with probability 1.0 for that reason.
  When the labels' token counts differ, the response carries a `warning` saying so;
  each label's `tokens` shows its count.
- **Prefer `prompt` with reasoning models.** With `messages`, labels are scored at the
  start of the assistant's reply. Models that open every reply with a thinking block
  (Qwen3 emits `<think>` there) don't expect a label at that position, so the scores
  mean little: Qwen3-0.6B rated "The battery died after two days." `positive` at 0.89
  through `messages`, and `" negative"` at 0.91 through a plain `prompt`. End a `prompt`
  where the label naturally follows (`... Sentiment:`).

### `POST /v1/systemone`

Typed answers from a **decision model**, in the shape of llama.cpp's `/v1/systemone`
(TypeSafe's System One API). A decision model reads a `state` and answers each question
in one forward pass, with no generation. Supported GGUFs: `lev` (ggml-org's `lev-GGUF`),
`openjev` (OpenJev, text only) and `nvidia-nemotron-decision`
(NVIDIA-Nemotron-3.5-Decision-8B, e.g. `netprojects/NVIDIA-Nemotron-3.5-Decision-8B-GGUF`),
told apart by their `{arch}.decision.type` metadata.
Start the sidecar on the GGUF as on any other.

```
curl http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "I was charged twice for my order last week and nobody has replied.",
    "questions": {
      "route":   {"type": "choice", "instructions": "Which team should handle this?",
                  "criteria": {"billing": "payments and refunds", "shipping": null, "technical": null}},
      "urgency": {"type": "score", "instructions": "How urgent is this?",
                  "criteria": ["can wait", "this week", "today", "right now"]},
      "angry":   {"type": "noul", "instructions": "Is the customer angry?"}
    }
  }'
```

Real response (Tesla T4, `lev-Q8_0` with `f16` weights; probabilities shortened):

```json
{
  "model": "lev-Q8_0",
  "answers": {
    "route": {"type": "choice", "choice": "billing",
              "probabilities": {"billing": 0.99087, "shipping": 0.00494, "technical": 0.00419},
              "confidence": 0.98631},
    "urgency": {"type": "score", "score": 1.32797,
                "legend": {"0": "can wait", "1": "this week", "2": "today", "3": "right now"},
                "probabilities": {"0": 0.04153, "1": 0.67583, "2": 0.19576, "3": 0.08687},
                "confidence": 0.58896},
    "angry": {"type": "noul", "noul": 0.88407}
  },
  "usage": {"input_tokens": 484, "output_tokens": 0}
}
```

llama.cpp `a4cb4c6` with f32 activations gave 0.99087, 1.32834 and 0.88428 on the same
request.

- `state`: any JSON value, not null. Strings are shown as-is; objects, arrays and
  numbers as JSON (`lev` sorts object keys first, as it was trained). Chat messages
  (`[{"role", "content"}]`, or `{"messages": [...]}`) are a state like any other.
- `questions`: a non-empty object, answered in request order. Each has `type` and
  `instructions` (any JSON value), and `criteria`:
  - `choice`: an object, option key to description (`null` for none). The answer is
    the most probable key, the probabilities, and
    `confidence = (p_max - 1/n) / (1 - 1/n)`.
  - `score`: an array of 2 to 10 level descriptions, lowest first. The answer is the
    expected level, the levels as `legend`, the probabilities and a confidence.
  - `noul`: absent, or `{"true": ..., "false": ...}` descriptions. The answer is the
    probability that the statement is true (`lev` reads it from a 9-step rating scale).
- At most 52 options per question on OpenJev, 255 on lev and 256 on Nemotron (labels
  `A`-`Z`, then the model's further codes).
- Nemotron follows llama.cpp's rules for it:
  - `state` may be `null`, and is written as Python `json.dumps` would write it;
  - a `score` question takes 2 up to the 256 levels;
  - a question takes only `type`, `instructions` and `criteria`;
  - the top level takes only `state`, `questions`, `model` and an empty `assets`.
- `usage.input_tokens` counts every evaluated prompt in full (lev shows a `choice`
  question twice, the second time with the options reversed).

Every question's prompts go to the engine as one IPC `label_prompts` request, so their
shared start (the system message and the state) is evaluated once. Each rendered prompt
counts against `--max-prompt-bytes`; the queue-depth and timeout limits work as for
chat. The probabilities are calibrated with the temperatures stored in the GGUF; like
llama.cpp, the sidecar doesn't promise they are calibrated for your data.

**Errors** are llama.cpp's, with the same messages: `400` `invalid_input` for a bad
request (`"state" must be provided`, `questions.<id>: "criteria" must be an array of 2
to 10 levels`, too many options, ...), and `501` `not_supported` for a model that isn't
a decision model, for `kev` and `laya` decision models, and for any image (`images`
data URLs or `image_url` parts in a chat state).

On Nemotron each question is one full bidirectional read of its own prompt, so nothing
is shared between questions.

**Speed (T4).** From process start to the first answer:
- lev `Q8_0`: 1.7 s, against 3.5 s for llama-server.
- Nemotron-3.5-Decision-8B `Q4_K_M`: 1.60 s, against 3.11 s.

Warm, llama-server is as fast or faster:
- lev: 330 ms against 300 ms;
- Nemotron: 186 ms against 162 ms per one-question request, and 602 ms against 451 ms
  for three questions (llama-server runs its matmuls on 8-bit activations). On a
  3,035-token state Reflex is faster: 2.78 s against 2.97 s (llama-server needs
  `-ub 3072` to read it at all).

See [docs/design/decision-models.md](../../docs/design/decision-models.md#results) and
[docs/design/nemotron-decision.md](../../docs/design/nemotron-decision.md#against-llamacpp).

### `"timings": true` on `/v1/classify` and `/v1/systemone`

Add `"timings": true` to either request and the response gains a `timings` object.
It splits the time a caller measured into what happened outside this process, in it,
and in the engine. That matters on a serverless endpoint, where a cold request's wait is
mostly the platform starting a container. Without the flag the response is unchanged.

```json
"timings": {
  "engine_ready_ms": 1180.4,
  "first_request": true,
  "adapter_ms": 1207.9,
  "engine": {"parse_ms": 0.02, "model_ms": 11.6, "pinned_seq_len": 0, "pinned_bytes": 0}
}
```

(Illustrative values, not a measurement.)

- `engine_ready_ms`: from this sidecar spawning `reflex stdio` to the engine's ready
  line. That is the engine's own cold start, process start plus model load, and it is the
  same on every request a process serves.
- `first_request`: `true` on the first engine job the process accepted, the one that
  waited for the model to load.
- `adapter_ms`: from the handler receiving the request to building the response,
  including any wait in the queue or for the model.
- `engine`: the engine's per-request timings as it reported them (the IPC `timings`
  object, [docs/reference.md](../../docs/reference.md)).

What you measured minus `adapter_ms` is time spent outside this process.

### `POST /v1/embeddings`

OpenAI's embeddings API, for an embedding GGUF (a model with bidirectional attention
and pooled output: NVIDIA's Nemotron-3.5-Embed-1B). Start the sidecar on that GGUF as
on any other; chat and classify requests then fail with `400` `invalid_input`, and
`/v1/embeddings` on a language model does the same.

```
curl http://127.0.0.1:8000/v1/embeddings   -H "Content-Type: application/json"   -d '{"input": "What is NVIDIA NeMo Framework?", "input_type": "query"}'
```

Real response (Tesla T4, `Nemotron-3.5-Embed-1B-Q8_0`; the vector shortened here):

```json
{
  "object": "list",
  "data": [{"object": "embedding", "index": 0,
            "embedding": [0.089690074, 0.0022579792, -0.043266263, 0.02312163, ...]}],
  "model": "Nemotron-3.5-Embed-1B-Q8_0",
  "usage": {"prompt_tokens": 11, "total_tokens": 11}
}
```

The vectors are unit length, so a dot product is the cosine similarity. With the model
card's two documents as `"input_type": "passage"`, this query scores 0.459 against the
NeMo one and 0.113 against the biology one. The vector equals `reflex embed` on
`"query: What is NVIDIA NeMo Framework?"`.

Request fields:

- `input`: a string, or an array of 1 to 256 strings. Each is embedded on its own, in
  order (the engine takes one request at a time). Token-id arrays are not supported.
- `input_type` (NVIDIA's field, optional): `"query"` (the default) for a search query,
  `"passage"` for a document. The input is rendered with the GGUF's own chat template
  as a system message holding `"query:"`/`"passage:"` and a user message holding the
  text, which for Nemotron gives `"query: <text>"` (plus the template's U+200C after
  each `[` and `<`, which the tokenizer removes again). A GGUF without a template gets
  `"<input_type>: <text>"`.
- `dimensions` (optional): keep the first n values and re-normalize them. Nemotron is
  trained for this (Matryoshka-style); n above the model's width is `400`.
- `encoding_format` (optional): `"float"` (the default) or `"base64"` (little-endian
  f32 bytes, as OpenAI returns them).
- `model`, `user`: echoed back and ignored, respectively.

`usage.prompt_tokens` is the engine's token count summed over the inputs. Each rendered
input counts against `--max-prompt-bytes`, and the request timeout covers the whole
list.

## Known limitations

- **Chat template support is real but narrow.** Reflex itself has no chat-template
  support — `Model::forward_prompt` takes a plain prompt string, not a structured
  message list — so this adapter reads and renders the GGUF's own
  `tokenizer.chat_template` metadata (a Jinja2 template string, the same mechanism
  HF's `AutoTokenizer.apply_chat_template` uses) via a minimal standalone GGUF
  metadata reader (`src/gguf_meta.rs`) and `minijinja` (`src/chat_template.rs`),
  instead of the old generic role-labeled flattening (`src/openai.rs::build_prompt`:
  `"System: ...\nUser: ...\nAssistant:"`), whenever one is present and renders
  successfully. Verified byte-exact against real Python `jinja2`/HF's own template
  settings on Qwen3-0.6B's real ChatML template (single- and multi-turn), later on
  all 12 Runpod Hub models' templates (three conversations each), and
  end-to-end against a real running model on a GPU instance (real Tesla T4):
  templated requests produce genuinely coherent output, including Qwen3's own
  `<think>...</think>` reasoning traces that explicitly reference the system
  prompt's persona, where the old flattening never engages the model's native
  chat behavior at all. That GPU round also surfaced and fixed a real
  prerequisite gap in the *core engine's* tokenizer (`src/tokenizer.rs`, not
  this crate): rendering a real chat template produces prompt text containing
  literal control-token substrings like `<|im_start|>`, and without special-
  token-aware tokenization, the core BPE encoder shredded them into meaningless
  byte fragments instead of their real reserved ids — silently corrupting every
  templated prompt before this fix landed alongside this feature. What's
  still out of scope:
  - **No tool-calling-style templates.** `messages[i].tool_calls`/a `tools` request
    field aren't modeled — a template branch that expects them (e.g. Qwen3's own
    template has one) either renders as if no tools were supplied, or fails to
    render and falls back to flattening, depending on the branch's exact logic.
  - **No multimodal template blocks** — consistent with this adapter's existing
    no-multimodal-content-parts limitation below; a template branch expecting an
    image/audio content part isn't exercised.
  - A template's `raise_exception(...)` calls (common in real HF templates for
    input validation, e.g. "system message must come first") are wired to a real
    minijinja error, so a template correctly rejecting a malformed message list
    surfaces as a render failure (logged, then falls back to flattening for that
    request) rather than being silently ignored.
  - `--no-chat-template` forces the old flattening even when a template is present
    (A/B comparison / escape hatch); `--chat-template-file <path>` supplies one for
    a GGUF that doesn't ship its own. See the Usage section above.
  - The stop token's text (`<|im_end|>`, `</s>`, ...) used to appear at the end of
    `message.content`; the adapter now strips it (see "Stop tokens" above). The
    engine itself still returns it over IPC, as `reflex generate` prints it.
- **Context is capped at 65,535 positions per request** (prompt tokens +
  `max_tokens`) by the core engine (11,264 if it runs with `REFLEX_ATTN_KERNEL=legacy`)
  — see the root docs/reference.md's "Context-length limit" section. A request over it gets `400` with an OpenAI-style body (`"type":
  "invalid_request_error"`, `"code": "context_length_exceeded"`), in both streaming and
  non-streaming mode: for `stream: true` the adapter waits for the engine's first event
  before sending SSE headers, so any error raised before the first token gets a real
  HTTP status instead of an empty `200` stream.
- **Other engine errors are mapped by the engine's `error_kind`** (see the root
  docs/reference.md's "Error categories"): `invalid_input` (a bad request parameter, such as a
  sampling value or an unsupported schema keyword) is `400` with code `invalid_input`;
  `grammar_dead_end` (`max_tokens` ran out inside a `response_format` value) is `400`
  with code `grammar_dead_end`; `out_of_memory` is `503` with type
  `server_error`; anything else is `500` with the category as `code`. With an older
  engine binary that sends no `error_kind`, only the context-length case is recognized
  (by its message prefix) and everything else is `500`. An error after a stream has
  started (headers already sent) arrives as one OpenAI-style `{"error": {...}}` data
  event with the same `type` and `code`, followed by `data: [DONE]`, and no
  `finish_reason` chunk.
- **No function/tool calling, no `logprobs`, no `n > 1`, no multimodal content
  parts.** A `messages[i].content` that isn't a plain string (e.g. an image/text
  content-parts array) is rejected with a `400`.
- **`usage.prompt_tokens` is an approximation** (whitespace word count over the
  flattened prompt, `src/openai.rs::estimate_prompt_tokens`) — this sidecar has no
  tokenizer of its own, and the IPC protocol doesn't report an exact prompt token
  count. `completion_tokens` (from `token_ids.len()` in the IPC response) is exact.
- **`finish_reason` is a heuristic**: `"length"` if the number of generated tokens
  reached the `max_tokens` actually requested, `"stop"` otherwise — the IPC protocol
  has no explicit stop-reason field to report an exact EOS-vs-length distinction.
- **No auth, no per-client rate-limiting, no TLS.** This is a local translation shim,
  not a production-hardened gateway — put a real reverse proxy in front of it if any
  of those is needed. It does bound each request and the shared queue (see "Request
  limits" above), but not per caller. Consistent with this being local sidecar tooling, not a serving platform
  (see the root README's Non-goals section).
- **One managed `reflex` process, not auto-restarted -- but the sidecar now fails
  fast and observably instead of degrading silently.** This crate deliberately does
  not respawn a dead `reflex` child itself (that's the outer process supervisor's
  job -- Docker's `--restart unless-stopped`, or an ALB/ASG health-check replacing an
  unhealthy instance in a fleet deployment -- re-implementing backoff/restart-storm
  protection here would be scope creep for what's meant to be a small translation
  shim). What it does do: `GET /healthz` reflects real process liveness
  (`ReflexClient::is_child_alive`, `503` once the child's stdio closes or errors, not
  a hardcoded `"ok"`), and a background watchdog in `main.rs` exits the sidecar
  process itself the moment the child is gone, rather than continuing to accept
  requests it can no longer serve. Verified via a real `docker run`: killing/crashing
  the child causes the container to exit within about a second, with a clear log
  line, instead of running forever while quietly failing every request.
