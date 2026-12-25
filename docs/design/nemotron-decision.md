# Nemotron-3.5-Decision on `/v1/systemone`

NVIDIA-Nemotron-3.5-Decision-8B (released 2026-12-15, OpenMDW-1.1) is a decision
model: it answers `choice`, `noul` and `score` questions about a supplied state, one
forward pass per question, with no generation. llama.cpp supports it from PR #33620
(commit `441c2309`, 2026-12-11) as decision type `nvidia-nemotron-decision`, served by
the same `POST /v1/systemone` endpoint as lev and OpenJev
([decision-models.md](decision-models.md)). Reflex serves it through the same sidecar
endpoint. The engine runs it on the bidirectional encoder path that was built for
Nemotron-3.5-Embed ([embeddings.md](embeddings.md)).

Everything below is read from llama.cpp `441c2309` (`tools/server/server-decision.cpp`,
`conversion/mistral3.py`) and from the real GGUF header of
`netprojects/NVIDIA-Nemotron-3.5-Decision-8B-GGUF` (Q4_K_M), fetched with HTTP range
requests.

## The model

| | |
|---|---|
| `general.architecture` | `mistral3`, `attention.causal = false` (bidirectional) |
| shape | 34 layers, hidden 4096, FFN 14336, 32 query / 8 KV heads, head dim 128 |
| RoPE | consecutive-pair, YaRN: base 5e6, factor 16, original context 16384, beta 32/1, log multiplier 1 |
| query temperature | `attention.temperature_scale = 0.1`, floor 16384 (Llama-4 scaling) |
| LM head | untied `output.weight`, kept BF16 in every quantization of the repo |
| tokenizer | Tekken (`gpt2`, `pre = pixtral`), 131,072 tokens, no BOS added; tokens 0-999 are `CONTROL` |
| tensors | 309 = 34 x 9 + 3: no classifier head, no pooling |

The decision metadata:

| Key | Value |
|---|---|
| `mistral3.decision.type` | `"nvidia-nemotron-decision"` |
| `mistral3.decision.labels` | 256 codes: `A`-`Z`, `a`-`z`, `0`-`9`, then two-letter codes that are one token, up to `KB` |
| `mistral3.decision.state_end_token_id` | 101 (`<SPECIAL_101>`) |
| `tokenizer.ggml.mask_token_id` | 100 (`<SPECIAL_100>`) |
| `mistral3.decision.temperature.{choice,score,noul}` | 1.0 |
| `tokenizer.chat_template.systemone` | the decision template (below) |

The converter maps the checkpoint's `encoder.*` tensors to `model.*` and
`diffusion_head.weight` to the LM head. The model was trained from
Nemotron-Labs-Diffusion-8B, but inference makes one bidirectional pass, with no
diffusion steps.

## The prompt

llama.cpp's `fill_task_nemotron` builds one prompt per question:

1. The content is one JSON object in Python `json.dumps(ensure_ascii=False)` form
   (separators `", "` and `": "`, keys in request order, Python float `repr`):
   `{"state": <state>, "question": <instructions>, "options": [{"code": <label>,
   "label": <option key>, "meaning": <description>}, ...]}`.
2. It is cut right after the state. The first piece is rendered with
   `decision_part = "state"`, then the state-end token 101 is added, and the rest is
   rendered with `decision_part = "question"`. (Without a state-end token the whole
   content is rendered once as `"full"`.)
3. The template adds a ChatML system and user header before the state part, and
   `<|im_end|>\n<|im_start|>assistant\n<think></think><SPECIAL_100>` after the
   question part. The prompt must end with exactly one mask token.
4. Template text is tokenized with special tokens parsed. In the *content*, any
   `CONTROL` token a spelling matches is replaced by that spelling encoded on its
   own as plain text. Request text therefore can't produce a control token (a fake
   mask, a fake state end, a fake `<|im_start|>`), and the text around it keeps its
   BPE boundaries. The private characters U+F0000/U+F0001 are dropped from the
   content first, as Transformers does.

Option `i` is labelled with code `labels[i]`. The score of option `i` is the raw logit
of that label's token at the mask, the last position. A `noul` has the options
`false` (code `A`) then `true` (code `B`), with default meanings "No, the condition
does not hold." and "Yes, the condition holds.". A `score` question's options are
its levels `0`..`n-1`. The answer math is the same as OpenJev's: softmax at the
question type's temperature, `noul` = P(true), `score` = expected level.

Request rules specific to this type, as in llama.cpp:
- `state` may be `null`.
- A question needs a non-empty name and `instructions` (which may be `null`), and
  takes no field other than `type`, `instructions` and `criteria`.
- A choice needs at least 2 non-empty option keys.
- A score takes 2 to 256 levels.
- `noul` criteria may only describe `false` and `true`.
- The body takes no top-level field other than `state`, `questions`, `model` and an
  empty `assets` object, so images get a `400`.

llama.cpp allows 512 questions per request; the sidecar keeps its own limit of 64.

## In Reflex

**Engine.** A `mistral3` encoder with `decision.type` set and no pooling type loads
as a decision encoder: `Pooling::DecisionReadout` in `parse_encoder_config`, and
`Model::is_decision_encoder`. The YaRN and query-temperature handling is the
embedding model's, unchanged. Such a model answers only `Model::label_logits`:
- Generation, System1 and `embed` return `invalid_input`.
- Each prompt is one full read: `prefill_dense_batched_ids`, whose attention is
  bidirectional on an encoder, then the final norm on the last row and a
  gather-GEMV of the label rows of the LM head (`gemv_gather_lm_head`).
- No prefix is shared between prompts (`shared_tokens = 0`): every position sees
  the question, so the state's hidden states depend on it.

**Prompt parts.** `LabelPrompt::parts` (IPC `label_prompts[].parts`) carries a prompt
as pieces, each encoded on its own:
- `{"text"}` is template text;
- `{"text", "input": true}` is request text, through `Tokenizer::encode_input`
  (rule 4 above);
- `{"token"}` is one id.

The sidecar sends Nemotron prompts as `[template, state content, token 101, question
content, template]`.

**Sidecar.** `DecisionType::Nemotron` in `systemone.rs`:
- the labels come from `{arch}.decision.labels`;
- `py_dumps`/`format_float_py` print the content;
- `template_pieces` renders the template around a placeholder, to split template
  text from content;
- the load is refused unless the last piece ends with the mask token's spelling.

## Verification

- **Host, real header** (`test-data/nemotron-3.5-decision-8b-header.gguf`):
  - the config parses with the hand-computed YaRN correction dims (18, 33);
  - all 256 labels are single tokens in Reflex's tokenizer, and `<SPECIAL_100>` and
    `<SPECIAL_101>` are tokens 100 and 101;
  - input text keeps control spellings as text;
  - the sidecar renders the GGUF card's request part by part;
  - the request validation matches llama.cpp's messages;
  - `py_dumps` matches CPython's `json.dumps` output.
- **GPU** (`#[ignore]`, `DECISION_NEMO_GGUF`, `decision_encoder_tests.rs`, nightly rule
  `*::nemotron_decision_real_model_*`):
  - the four cases of the repo's `release-smoke.json` route and flag urgency as
    llama.cpp does;
  - template-only parts read exactly what the same text as one prompt reads.
  - Passed on a T4 (AWS g4dn.xlarge, sm_75 cubin) with the Q4_K_M file (sha256
    `6b3b654a…21ebc0`), 2026-12-25. The full GPU nightly gave 151 passed, 1 failed,
    10 skipped. The one failure was
    `kolibri1_quant_resident_generate_matches_dequantized`, which fails on master too.

### Against llama.cpp

Setup:
- 21 `/v1/systemone` requests: the card's request, the four smoke cases with a
  choice, noul and score question each, a null state, a string state, and a state
  with Unicode, floats and control-token spellings. Also a 10-level score, a
  41-option choice, a 3035-token state, and 9 invalid requests.
- Reflex (sidecar plus `reflex stdio`, default weights) against `llama-server` at
  `441c2309`, built for sm_75.
- "Matched" means f32 activations: `LLAMA_NO_Q8=1` (the `ggml_cuda_mul_mat` cuBLAS
  switch from the decision-models comparison) with `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`,
  `-ctk f32 -ctv f32 -fa off`.

Results:
- **Prompts and validation agree.** Every answered request has the same input token
  count, the same choice and the same answer order. Every invalid request gets the
  same status. Only the JSON-syntax error message differs, because each side uses a
  different JSON parser.
- **Probabilities.** Against matched `-np 1`, the worst difference is 3.3e-3, on the
  rich-state request's near-tie sentiment score (0.4336/0.5631 vs 0.4303/0.5664).
  Every other request is within 2e-3. That one request is unstable in llama.cpp
  itself:
  - matched `-np 1` vs matched with the default 4 slots: 5.1e-3;
  - stock vs matched: 6.8e-3.

  Reflex with `--weights f32` moves only 4.5e-4 from its default and stays 3.8e-3
  away, so the gap is not Reflex's f16 activation rounding.
- **Long prompts.** llama.cpp needs the whole read in one physical batch. With its
  default `-ub 512` it refuses the 1026- and 3035-token requests ("increase the
  physical batch size"), while Reflex answers them. With `-b 3072 -ub 3072 -c 6144`
  it answers both, within 2e-3 of Reflex. `-ub 4096` runs out of memory on the T4
  with flash attention off.
- **Speed** (card request, warm disk, 5 alternating runs):

  |                     | cold, process start to first answer (median) | warm, per request (median) |
  |---------------------|------|------|
  | Reflex              | 1.62 s | 221 ms |
  | llama.cpp (stock)   | 3.05 s | 157 ms |

  Warm, Reflex is slower on this short prompt, a gap left for the throughput work
  below.

The request set, scripts, the `LLAMA_NO_Q8` patch script and the raw responses are in
`test-data/nemotron-decision-src.tar.gz`. Like the rest of `test-data`, it is local only.

## Not done

- **Throughput layout.** The model card describes a layout in which the state
  doesn't see the questions, so the state could be encoded once and shared.
  llama.cpp `441c2309` implements only the default layout (every read sees its own
  question), and so does Reflex. The shared layout would need a resumed
  bidirectional prefill: [cached state K/V + the question block, with no causal
  mask].
- Requests over the model's 131,072-token read limit fail in the engine's KV
  allocation rather than with llama.cpp's message.
