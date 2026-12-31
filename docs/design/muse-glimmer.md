# Design: Muse Glimmer 1.5 30B support

**Status (2026-12-30): phases 0-3 done.** unsloth's `UD-Q4_K_XL` of
`Muse-Glimmer-1.5-30B` gives the same greedy tokens as llama.cpp with f32 activations on
an A10G, including prompts past the 2048-token window, and reaches its first token 1.31x
faster than stock llama.cpp on an RTX A5000 (see [Results](#results)). Phase 4 is
optional and not started.
Every convention below was read from real GGUF headers (bartowski's `Q4_K_M` and
unsloth's `UD-Q4_K_XL` of `Muse-Glimmer-1.5-30B`) and from llama.cpp's own
implementation (`src/models/muse-glimmer.cpp` and `conversion/muse_glimmer.py`, added in
[PR #26841](https://github.com/ggml-org/llama.cpp/pull/26841), merged 2026-08-10).

Goal: run Meta's Muse Glimmer 1.5 30B text model on Reflex (`general.architecture =
muse-glimmer`). It is a dense 30B model and one of the most-downloaded new GGUFs this
month, and it is built mostly from pieces Reflex already has. Its attention layout is
Kolibri-1's: sliding-window layers with RoPE and full-attention layers with no positional
encoding (NoPE), with sandwich norms. Its FFN is the dense path's SwiGLU.

Out of scope: the vision projector (`mmproj`), the separate draft ("assistant") model,
and MTP. All three ship as separate files, so the text GGUF loads without them.

## The model, as llama.cpp computes it

From the real header:

| Key | Value |
|---|---|
| `block_count` | 52 |
| `embedding_length` | 6656 |
| `feed_forward_length` | 19968 (dense SwiGLU) |
| `attention.head_count` / `head_count_kv` | 32 / 2 (GQA group 16) |
| `attention.key_length` = `value_length` | 128 |
| `rope.freq_base` | 500000 (no `rope.freq_base_swa`, so sliding layers use it too) |
| `attention.layer_norm_rms_epsilon` | 1e-5 |
| `attention.sliding_window` | 2048 |
| `attention.sliding_window_pattern` | `[T, T, T, F] x 13`: layers 3, 7, ..., 51 are global |
| `final_logit_softcapping` | 20.0 |
| `logit_scale` | 0.19611613 (= 1/sqrt(26)) |
| `tokenizer.ggml.pre` | `llama4` (202,048-token GPT-2-style BPE, BOS 200000, EOT 200008) |
| `context_length` | 1,048,576 |

Per-layer tensors: `attn_norm`, `attn_q` [6656→4096], `attn_k`/`attn_v` [6656→256],
`attn_q_norm`/`attn_k_norm` [128], `attn_gate` [6656→4096], `attn_output` [4096→6656],
`post_attention_norm`, `ffn_norm`, `ffn_gate`/`ffn_up` [6656→19968], `ffn_down`,
`post_ffw_norm`. There is no `rope_freqs` tensor, so RoPE is unscaled.

The forward pass (`muse-glimmer.cpp`):

```text
x   = rmsnorm(token_embd[t])                       # weightless, eps 1e-5
for each layer:
  a    = rmsnorm(x) * attn_norm                    # eps 1e-5
  q,k,v = Wq a, Wk a, Wv a
  q    = rmsnorm_head(q) * attn_q_norm             # per head, eps 1e-5
  k    = rmsnorm_head(k) * attn_k_norm             # attn_k_norm is all ones
  if sliding layer: q,k = rope_norm(q,k, pos, base 500000)   # consecutive pairs
  o    = attn(q,k,v, scale 1/sqrt(128), window 2048 if sliding else causal)
  o    = o * sigmoid(Wgate a)                      # elementwise over 4096, gate from a
  h    = x + rmsnorm(Wo o) * post_attention_norm   # eps 1e-8, not 1e-5
  f    = rmsnorm(h) * ffn_norm                     # eps 1e-5
  x    = h + rmsnorm(Wdown(silu(Wgate_ffn f) * Wup f)) * post_ffw_norm   # eps 1e-8
logits = 20 * tanh((output . (rmsnorm(x) * output_norm)) * 0.19611613 / 20)
```

Conventions that are easy to get wrong, each one silent if missed:

- **RoPE type is Norm (consecutive pairs)**, not NEOX. `llama_model_rope_type` lists
  `LLM_ARCH_MUSE_GLIMMER` with the Norm group. The converter un-permutes HF's
  rotate-half Q/K layout into the interleaved one.
- **RoPE only on sliding layers.** `hparams.rope_pattern = is_swa_impl`, and
  `build_rope` returns its input unchanged when `has_rope(il)` is false.
- **Window rule** (`LLAMA_SWA_TYPE_STANDARD`): query `i` sees key `j` iff `i - j < 2048`.
  This is the same rule Kolibri-1 already implements.
- **Post-norm epsilon is 1e-8**, hardcoded in the graph, separate from the 1e-5 used
  everywhere else.
- **Embedding norm**: the embedding row is RMS-normalized, with no weight, before layer 0.
  There is no sqrt(hidden) scale (unlike Gemma).
- **Norm weights already include +1.** The converter adds 1 to the four per-layer norms
  (not to `output_norm`), so Reflex multiplies by the stored weight as usual.
- **QK scale is folded into `attn_q_norm`.** The converter fills `attn_q_norm` with
  `qk_scale_factor` and `attn_k_norm` with ones, so attention uses a plain
  1/sqrt(head_dim) and fits `attention_prefill`, which fixes that scale.
- **Gate input is the attention-norm output**, not the raw residual. The gate is a
  separate tensor, not folded into Q as in Qwen3.5's gated attention.
- **Logits**: scale by `logit_scale` first, then soft-cap. llama.cpp applies them as three
  ops (scale, scale by 1/cap, tanh, scale by cap); keep that order.

## What Reflex already has

| Needed | Already in Reflex |
|---|---|
| Per-layer sliding window + NoPE pattern, read from `sliding_window_pattern` | Kolibri-1 (`AttnMode { rope, window }`, `parse_kolibri_config`), in decode, online, tiled and tensor-core prefill attention |
| Sandwich norms (`post_norm` after O-proj) | Kolibri-1's `forward_attn_block(.., post_norm, ..)` |
| QK-norm, GQA, 1/sqrt(d) attention | dense path |
| Norm-type RoPE | `rope_norm_kernel` / `rope_norm_batch_kernel` (Llama, MLA) |
| Dense SwiGLU FFN | dense path |
| `sigmoid(gate) * x` | `sigmoid_gate_kernel` in `kernels_cuda/elementwise.cu` (Qwen3.5 gated attention) |
| Final soft-cap | `softcap_kernel` (Gemma 4) |
| Quantized-resident Q4_K / Q6_K weights and Q6_K LM head | QR, the default |
| Q5_K dequant | `dequant.rs` and `dequant.cu` (byte-exact) |

## New work

1. **`llama4` pre-tokenizer.** llama.cpp maps `llama4` to `LLAMA_VOCAB_PRE_TYPE_GPT4O`
   with `clean_spaces = false` and merges on. Its regex is the o200k one: Reflex's
   Tekken word matcher plus the optional `(?i:'s|'t|'re|'ve|'m|'ll|'d)` suffix, digits in
   runs of 1-3 (Tekken: 1), and the same punctuation and whitespace branches. Add
   `PreType::Gpt4o`, accept `llama4` (and `gpt-4o`, once a file needs it), and check
   against `llama-tokenize` goldens from a tokenizer-only GGUF
   (`scripts/gguf_tokenizer_only.py`; the header is ~25 MB).
2. **Config.** A `parse_muse_config` modelled on `parse_kolibri_config`: require the
   pattern array (llama.cpp falls back to a period-4 pattern when it's missing; refuse
   rather than guess), check `value_length == key_length`, read `logit_scale` and the
   soft-cap, and refuse `rope.scaling.type`, `rope_freqs.weight`, any bias tensors and
   `nextn` layers. Host tests run on the real header, saved as
   `test-data/muse-glimmer-1.5-30b-header.gguf`.
3. **Layer variant.** Add `LayerWeights::Muse` on the dense path, next to `Kolibri`: dense
   SwiGLU weights, `attn_gate`, both post norms and an `AttnMode`. `forward_attn_block`
   and its batched twin get two small additions:
   - an optional gate weight, so `o = o * sigmoid(Wgate a)` runs before O-proj
     (`gemv`/GEMM on `a` plus `sigmoid_gate_kernel`);
   - a post-norm epsilon in place of `cfg.rmsnorm_eps`, set to 1e-8 for Muse and kept
     at `rmsnorm_eps` for Kolibri-1, so Kolibri's outputs don't move.

   The FFN side is the dense path's `silu_and_mul` plus a post norm.
4. **Embedding norm.** Run `rmsnorm` with a device-resident vector of ones after the
   embedding gather (x * 1.0 is exact, so no new kernel is needed). Decode, batched
   prefill and resumed prefill all need it.
5. **LM head.** Scale by `logit_scale`, then `softcap_kernel`, wherever logits are
   produced: `generate`/`check`, System1's gather path and the decode workspace. Until
   each one applies it, refuse the mode rather than return unscaled logits. Hoist
   `softcap_kernel` out of the Gemma 4 module so both paths can load it.
6. **Weights.** In this `Q4_K_M` file, `attn_k` and `attn_output` are Q5_K, and QR keeps
   only Q4_K/Q6_K raw, so they would be expanded to f16. Estimated device memory from
   the header's tensor types, without `token_embd` (host-resident):

   | Mode | Weights on GPU |
   |---|---|
   | QR (default) | 18.5 GB (2.8 GB of it is `attn_output` as f16) |
   | QR + a Q5_K resident GEMV (optional step) | ~16.6 GB |
   | `--weights f16` | 53 GB |

   With an f32 KV cache (104 KB per token over all layers, so ~0.9 GB at 8K tokens), it
   fits a 24 GB card (A10G, L4, RTX 4090) in QR mode. It doesn't fit a 16 GB T4 even
   with a Q5_K kernel.
7. **Not needed at first:** a ring-buffer KV cache for sliding layers (sliding layers
   keep the full cache like every other layer; memory is fine to ~32K tokens), the
   decode workspace (Kolibri-1 doesn't use it either), and LoRA, KV export/import and
   f16 KV (refuse each until it's tested).

## Phases

| Phase | Work | Hardware | Done when |
|---|---|---|---|
| 0 | `llama4` / GPT-4o pre-tokenizer | none (host tests) | `llama-tokenize` goldens match on varied text: English, contractions, digits, code, CJK, whitespace runs |
| 1 | `parse_muse_config`, header fixture, rejection tests | none | host tests pass on the real header |
| 2 | Layer variant, embedding norm, logit scale + soft-cap; synthetic fixture | T4 | f32-weight greedy tokens and logits match llama.cpp on the fixture, on prompts both shorter and longer than the window |
| 3 | Real 30B `Q4_K_M` | A10G (`g5.xlarge`) | greedy tokens match llama.cpp with f32 activations on short prompts and on prompts past 2048 tokens; cold-start numbers vs llama.cpp |
| 4 (optional) | Q5_K resident GEMV, System1, sidecar chat template, Hub dropdown | A10G | each verified the same way |

**Synthetic fixture (phase 2).** Build a tiny random `MuseGlimmerForConditionalGeneration`
checkpoint (text config only, e.g. 8 layers with the `[T, T, T, F]` pattern, a small
window such as 16 so short prompts cross it, head_dim 64) and run it through llama.cpp's
own converter. The converter is from a newer llama.cpp than the pinned `79e2e74`, because
the older one predates this architecture. Check that it accepts a checkpoint with no
`vision_config`. Scale the weights so that dropping any one of these changes every
comparison prompt's greedy output in llama.cpp, as with the Granite and MLA fixtures:
the gate, either post norm, the embedding norm, the q-norm scale, NoPE on global layers,
the window, the logit scale and the soft-cap.

**Prompts past the window.** The sliding window only matters beyond 2048 tokens, so
phase 3 needs at least one prompt of ~3-5K tokens and generation that crosses the
boundary. Short prompts alone can't catch a wrong window.

**Reference settings.** Compare against llama.cpp with f32 activations, as for Gemma 4
and Kolibri-1: stock 8-bit activation quantization moves logits enough to flip near-ties.
The `LLAMA_NO_Q8` patch is ported to llama.cpp `2bbde6c`
(`llama-no-q8-2bbde6c.patch` in `test-data/tiny-muse-src.tar.gz`; see
[Results](#results) for the full environment).

## Decisions (2026-12-30)

- **Verification file: unsloth.** unsloth publishes no plain `Q4_K_M`. Its 4-bit file,
  `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.7 GB), stores every matrix as Q4_K
  (`token_embd` and `output` too) and every norm as F32. On the GPU in QR mode that's
  ~14.9 GB of weights, so it fits a 24 GB card with room for a long KV cache. It still
  doesn't fit a 16 GB T4. Record its SHA-256 when it's downloaded.
- **Tokenizer: `inkling2`, not `llama4`.** unsloth's conversion writes
  `tokenizer.ggml.pre = inkling2`. llama.cpp maps that to GPT4O with `ignore_merges`
  (matching Meta's `tokenizer.json`, which sets `ignore_merges: true`) and nulls the
  default BOS id, but the file's `bos_token_id` (200000) is read afterwards, so BOS is
  still prepended. Both pre values are supported.
- **llama.cpp on the box needs updating.** `22bdcc4` has `muse-glimmer` but not
  `inkling2` (added in `5c008e00`, `ignore_merges` in `d2bceda3`). Build a current
  llama.cpp for the phase 3 reference, and port the `LLAMA_NO_Q8` patch to it.
- **Box disk.** Old run directories were deleted (8.4 → 14 GB free). That's still short
  of the 15.7 GB model plus a llama.cpp build and Reflex builds. Almost all of the
  remaining space goes to ten Docker images from October's R07 energy-image run
  (24 GB in `/var/lib/containerd`), plus a 3.3 GB pip cache and 5 GB of duplicate
  models in `/home/ubuntu`.
- **Q5_K resident GEMV.** Asked for, but this file has no Q5_K tensors, so it would only
  help bartowski-style files. Paused until confirmed.

## Progress

- **Phase 0, tokenizer (host).** `PreType::Gpt4o` (`llama4`) and `PreType::Inkling2`
  (`inkling2`) in `src/tokenizer.rs`, both through `o200k_match`, which is Tekken's
  matcher with the contraction suffix and 3-digit runs switched on (Tekken itself is
  unchanged). Checks:
  - the split matches HF `tokenizers`' `Split` on the o200k regex for 25 strings;
  - full encodes of the 13 pre-type golden strings match HF's ids on Meta's
    `tokenizer.json` for both real tokenizer files (`test-data/muse-glimmer-llama4-tokenizer.gguf`,
    `test-data/muse-glimmer-inkling2-tokenizer.gguf`);
  - still to do: `llama-tokenize` goldens from a current llama.cpp (no C++ toolchain on the
    dev machine, so on the box).
- **Phase 1, config (host).** `parse_muse_config` and `MUSE_POST_NORM_EPS` in
  `src/model/config.rs`. The sliding-pattern reader is now shared with Kolibri-1
  (`sliding_window_pattern`, same behaviour). The generic dense parser refuses
  `muse-glimmer`: before this, the file would have loaded on the generic path and
  silently skipped the gate, post norms and sliding pattern. Tests in
  `src/model/muse_config_tests.rs`: the real header
  (`test-data/muse-glimmer-1.5-30b-ud-q4kxl-header.gguf`) parses to the published shape,
  and synthetic headers check each refusal. The preflight report (`reflex check`,
  `bench`, `doctor`) routes `muse-glimmer` to the same parser.
- **Phase 0 follow-up.** Reflex's ids equal `llama-tokenize`'s (llama.cpp `2bbde6c`)
  on both real tokenizer files (`test_muse_glimmer_encode_matches_llama_tokenize_if_fixture_present`).
- **Phase 2, forward pass (T4, 2026-12-30).** `LayerWeights::Muse` on the dense path
  (`forward_layer_muse`, `forward_layer_muse_batched`); `forward_attn_block` and its
  batched twin take `AttnExtras` (optional gate, post norm with its epsilon; Kolibri-1
  passes its old epsilon, so it's unchanged); `Model::muse` holds the embedding-norm
  ones vector and the logit scale and soft-cap (`Model::finish_logits`, applied to
  full-vocab logits and to System1's gathered rows). LoRA, KV cache files, pinned
  prefixes and the f16 KV cache are refused.
  - Fixture: a random 8-layer checkpoint with the real tensor names and tokenizer
    (hidden 256, 8/2 heads of 64, FFN 512, window 32, logit scale 0.5, soft-cap 2.0)
    through llama.cpp `2bbde6c`'s own `convert_hf_to_gguf.py` (f32, SHA-256
    `dd0a07cd...`), plus a `Q4_K_M` copy.
  - f32 weights vs llama.cpp in f32 (no flash attention, f32 KV): 40/40 greedy tokens
    on prompts of 5, 6, 100 and 534 tokens (the last two cross the 32-token window
    and the 64-row tiled-attention threshold), first-step top logit within 1e-6, and
    System1's 5-token candidate score equal to llama.cpp's logit sum to 4 decimals.
    The online attention kernel alone gives the same tokens. A fifth prompt that
    starts with a literal `<|begin_of_text|>` differs only because Reflex doesn't
    add a second BOS and llama.cpp does (the dense path's convention for every model).
  - Ablations on llama.cpp: each knocked-out feature changes its output (gate, sliding
    pattern, window on prompts past 32 tokens, q-scale, both post-norm weights). The
    logit scale and soft-cap never change greedy ids (both keep the ranking), but they
    change every candidate logit sum.
  - `Q4_K_M` copy vs stock llama.cpp differs: stock llama.cpp quantizes activations to
    8 bits, and the fixture's top logits are packed within ~0.01. With the ported
    `LLAMA_NO_Q8` patch (A10G), 2 of the 4 prompts match 40/40 and the other two split
    on near-ties (top-2 gap ~0.003); the candidate logit sums agree within ~0.005,
    against up to 0.5 apart before the patch. The committed tests use the f32 file.
  - Unchanged: Qwen3-0.6B, TinyLlama and Mistral 7B `check` output is byte-identical
    to before; Kolibri-1's forward and lazy-expert GPU tests pass.
    `kolibri1_quant_resident_generate_matches_dequantized` fails, as it already did on
    master in October.

- **Phase 2 close-out (A10G, 2026-12-30).** `src/model/muse_forward_tests.rs` holds
  three `#[ignore]`d GPU tests on `test-data/tiny-muse-f32.gguf`: greedy ids for the four
  prompts, System1 candidate scores against llama.cpp's logit sums (tolerance 3e-4), and
  the online attention kernel against the tiled one on the 534-token prompt. All three
  pass on an A10G. `scripts/gpu_nightly_tests.sh` has the fixture's `requirement()` rule.
  Run them one at a time (`--exact`, as the nightly does, or `--test-threads=1`): three
  loads in parallel threads fail at load.

## Results

### Phase 3: real 30B on an A10G (2026-12-30)

`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (SHA-256 `638bff03...`), AWS `g5.xlarge`, Reflex
QR with `--weights f32` (f32 dequant scratch for prefill) and an f32 KV cache. Reference: llama.cpp `2bbde6c` built with
`-DGGML_NATIVE=OFF`, flash attention off, plus the ported `LLAMA_NO_Q8` patch, run with

```text
LLAMA_NO_Q8=1 GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 GGML_CUDA_DISABLE_GRAPHS=1 REF_NO_FA=1 REF_KV_F32=1 REF_EOS_ONLY=1
```

- `GGML_CUDA_DISABLE_FUSION=1`: graph fusion launches fused quantized GEMVs outside the
  dispatcher the patch edits.
- `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`: on Ampere, llama.cpp's f32-weight matmuls aren't
  strict f32 without it. The fixture's 534-token prompt splits from the T4's ids at step 4
  otherwise.
- The 4,313-token prompt needs `REF_UBATCH=512` in `ref.cpp`: with the ubatch equal to the
  context, the reference ran out of memory and printed nothing.

| Prompt | Greedy tokens identical | System1 score, Reflex vs llama.cpp |
|---|---|---|
| "The capital of France is" | 40/40 | 86.8693 vs 86.8702 |
| a haiku request | 40/40 | 85.7513 vs 85.7513 |
| "Once upon a time" | 64/64 | 85.7149 vs 85.7206 |
| 1,832-token prompt, 300 generated (crosses the 2048 window) | 300/300 | 84.8883 vs 84.8847 |
| 4,313-token prompt | 64/64 | 82.5988 vs 82.5983 |

Reflex's default settings (QR with the f16 scratch) also match on the first four.
Stock llama.cpp (8-bit activations) leaves its own f32-activation output at token 22 on
the 1,832-token prompt, so a stock reference isn't enough here.

### Cold start: RTX A5000 (2026-12-30)

RunPod RTX A5000 (secure cloud), 50 GB of RAM, so the 15.7 GB file fits in page cache;
the disk reads it at 4.3 GB/s. Reflex sm_86 cubin, QR; stock llama.cpp `2bbde6c`
(flash attention on) `llama-simple -n 1`. Prompt "The capital of France is"; both answer
" Paris". Wall clock, process start to first token:

| | Reflex | llama.cpp | Ratio |
|---|---|---|---|
| File in page cache, n=5 | median **4.14 s** (3.76-4.16) | median 5.41 s (4.94-5.73) | 1.31x |
| File evicted before each run, n=3 | median **5.65 s** (5.62-5.79) | median 6.75 s (6.60-7.18) | 1.19x |

- Eviction is `posix_fadvise(DONTNEED)` on the file, checked with `fincore` (0 bytes
  cached) before each run. Dropping all caches isn't allowed in the container.
- Reflex's own report for the cached runs: CUDA init 0.32-0.43 s, model load 3.00-3.06 s,
  prompt 0.05 s, first token at 3.46-3.60 s. llama.cpp reports a 4.31-4.84 s load.
- At this size both engines are close to the disk and PCIe limits, so the lead is
  smaller than on small models.

Open leads:
- **Exit.** Reflex's wall clock is ~0.55 s longer than its own first-token time, likely
  unmapping the 15 GB file and freeing pinned buffers at exit.
- **System CPU.** Reflex uses 12-13 s of system time cached and 20-22 s evicted, against
  llama.cpp's 3-5 s: the parallel fill and prefetch threads. The wall clock doesn't
  suffer, but a busy host would.

An earlier run on the A10G box (16 GB of RAM, less than the model; EBS at ~125 MB/s) was
disk-bound and too noisy to report.

## Rough cost

Phases 0-1 were host-only. Phase 2 took ~1 hour on the T4 (~$0.53/h). Phase 3 took
~1.6 hours on a `g5.xlarge` (~$1.01/h), and the cold-start run ~20 minutes on the
A5000 ($0.27/h). About $2.25 in total.
