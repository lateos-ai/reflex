# Tensor-core bidirectional prefill attention

Status: built and verified on a T4, 2026-12-25 (see "Results"). The design below
is as built. Two parts of the original plan were measured and dropped: the split along
keys and the larger tiles.

## The problem

Nemotron-3.5-Decision-8B reads every prompt in one bidirectional pass
([nemotron-decision.md](nemotron-decision.md)). After the matmul work in the "Warm
latency" section there, attention is the largest remaining gap on long states. Numbers
below are from a Tesla T4 (sm_75 cubin), the Q4_K_M file, and llama.cpp `441c2309`:

| request | rows | Reflex attention | Reflex read | llama.cpp read |
|---|---:|---:|---:|---:|
| card request | 139 | 10.2 ms (34 launches of ~300 us) | 189 ms | 160 ms (its flash attention: 2.9 ms) |
| `many_options` | 1,026 | 362 ms | 1,276 ms | |
| `long_state` | 3,035 | 3.1 s (`attn_pct` 61%) | 5.1 s | 2.97 s (`-b 3072 -ub 3072 -c 6144`) |

The kernel doing this is `attention_tiled_bidir_d128_kernel`
([embeddings.md](embeddings.md), [tiled-prefill-attention.md](tiled-prefill-attention.md)):
f32 SIMT, with no tensor cores. At 3,035 rows it does
4 · rows² · d · heads · layers = 4 · 3035² · 128 · 32 · 34 = 5.13 TFLOP in 3.1 s, which
is 1.65 TFLOPS, about 20% of the T4's f32 peak. The same math on f16 tensor cores
(`mma.sync`, f32 accumulation) has about 8x the peak.

The attention shape: 32 query heads and 8 KV heads (GQA group 4), head dim 128, f32 KV
cache, scale 1/sqrt(128). YaRN and the query temperature are already applied to Q.
Nothing is masked except padding. Nemotron-3.5-Embed-1B has the same head dim with
group 3 (24 q / 8 kv).

## Proposal

A new kernel, `attention_mma_bidir<D, ...>`, in a new file
`kernels_cuda/attention_mma_bidir.cu` with a `// reflex-min-arch: 75` header. It is
flash-attention-2 style on `mma.sync`: Q, K, V and P are f16, and QKᵀ and PV accumulate
in f32. Softmax runs in f32 with the online max and sum. It is used only on the encoder
path, behind `Model::attention_prefill_bidir`. The existing tiled and online kernels
stay as the fallback and the A/B baseline. No shared kernel body changes, so every
causal cubin stays byte-identical.

### Numerics

**What gets rounded.**

- **Q.** Rounded from f32 to f16 when a block loads its query tile, with
  `__float2half_rn` and the same ±65504 saturation as `cast_act_f16_kernel` and
  `kv_to_f16`. That is after YaRN and the temperature scale, and before the 1/sqrt(d)
  scale, which stays an f32 multiply on the scores as in today's kernel. Folding the
  scale into Q would round a second time.
- **K and V.** Rounded to f16 once per layer by a small conversion kernel in the new
  module. It writes an f16 copy of the layer's K and V into a reused scratch buffer
  (3,035 rows: 12.4 MB). The f32 cache itself is unchanged, so `decision_read`'s 1-row
  last layer and the fallbacks still read f32. See "Why an f16 copy of K/V" below.
- **Scores.** QKᵀ accumulates in f32 (`mma ... .f32.f16.f16.f32`). Then, in f32 as
  today: multiply by `scale`, take the running max, compute `expf(s - m_new)`, and
  rescale O and l by `expf(m_old - m_new)`. `expf`, not `exp2f` with a log2(e)
  premultiply, keeps the softmax arithmetic identical to today's kernel. At ~1e10
  exponentials per 3,035-row read it costs a few ms.
- **P.** Rounded to f16 to become the A operand of PV. The running sum l adds the
  *rounded* P values, so the weights PV applies sum to l exactly in f32 arithmetic.
  This choice is cheap and avoids a systematic bias between numerator and denominator.
- **O.** Accumulates in f32 in registers, divided by l at the end, written as f32.

**Why this is the right class of error.** With the default `--weights f16`, the
attention output is cast to f16 right away anyway: it is the input of the O projection,
and every Reflex matmul rounds its activations to f16. Rounding V and P to f16 adds
error of the same size as that cast: 2⁻¹¹ relative per element, averaged over many
positions. Rounding Q and K moves each score by about 2⁻¹¹ · |q|·|k| / sqrt(d) in the
worst case, and much less on average. That is ~1e-3 absolute on logits of order 10,
which changes the softmax weights by ~1e-3 relative.

**`--weights f32` keeps today's f32 kernel.** That is the policy `gemm_q_mma` follows
(f16 tensor cores only when the activations already go through f16). It also keeps the
f32-weight checks exact: the embedding fixture's 1.0000000 cosine and
`--weights f32`'s 0.9999 bar on Nemotron-Embed BF16 against HF.

**Against the references.**

| | Q, K | V, P | QKᵀ / PV accumulation | softmax |
|---|---|---|---|---|
| Reflex today (tiled bidir) | f32 | f32 | f32 SIMT | f32, `expf` |
| **this kernel** | f16 (rn, saturating) | f16 | f32 (tensor cores) | f32, `expf` |
| llama.cpp matched (`-ctk/-ctv f32 -fa off`, cuBLAS f32 compute) | f32 | f32 | f32 cuBLAS | f32 `soft_max` |
| llama.cpp stock (f16 KV cache, flash attention) | f16 | f16 | f32 for KQ; PV to confirm | f32 |

llama.cpp's stock flash attention at this shape runs
`flash_attn_ext_f16<128, 128, 8, 4, ..., F16, F16>`: the `mma` kernel, with Q converted
to f16 and an f16 cache. Its KQ accumulators are f32. Whether its VKQ accumulators are
f32 or f16 on Turing has to be read from `fattn-mma-f16.cuh` at `441c2309` on the box
before the comparison is written up. The new kernel sits between matched llama.cpp
(all f32) and stock llama.cpp (f16 K/V plus 8-bit matmul activations).

**Expected tolerance on the 21 requests.**

- **Must hold, as before:** the same input token counts, choices, answer order and
  statuses on all 21 requests.
- **Probabilities against current Reflex.** Expected within ~2e-3. For scale: the f16
  vs f32 weights difference is 4.5e-4, and the tiled vs online kernel with f16 weights
  moved first-token logits by 3.6e-4 to 7.0e-4 relative L2.
- **Against matched llama.cpp.** Expected within 2e-3 on every request except the
  rich-state near-tie (3.35e-3 today), which may move by ~1e-3 either way.
- **Acceptance.** 5e-3 worst against matched llama.cpp. That request already differs by
  5.1e-3 between llama.cpp's own `-np 1` and `-np 4` runs, and by 6.8e-3 between stock
  and matched. If it lands above 3.35e-3, the write-up reports it with stock llama.cpp as
  the third reference.
- **Embeddings** (`EMBED_GGUF`/`EMBED_REF`, default f16 weights): the bar stays 0.999
  for BF16. Expected ≥ 0.99999 (0.9999998 today). f32 weights don't use the kernel.

### Kernel shape

**Block.** 4 warps (128 threads) serve one KV head and M = 64 query vectors. The
packing is today's tiled kernel's: `heads_per_block = min(g, 64)`, `rows_per_block =
64 / heads_per_block`, and unused slots are masked when g doesn't divide 64. Group 4
gives 16 rows × 4 heads, so each K/V element staged in shared memory serves all four
query heads that share it. Group 3 (Nemotron-Embed) leaves one slot unused. Warp w owns
query vectors 16w..16w+15: one m16 tile.

**Per block.**
1. Load the 64 query vectors (f32 from global), round them to f16 into shared memory,
   and `ldmatrix` them into registers. Each lane keeps its Q A-fragments for all
   D/16 k16 steps, 32 registers at D = 128, for the whole kernel (FA2's Q-stationary
   layout).
2. For each KV tile of BC positions:
   - stage K and V (f16, 16-byte loads) into shared memory with rows padded to
     D + 8 halves, so `ldmatrix` reads are conflict-free;
   - S = QKᵀ: B fragments from K rows by `ldmatrix` (K rows are already the "col"
     layout `mma` wants, as GGUF weight rows are in `gemm_q_mma`);
   - online softmax on the S accumulators in registers. Each row's values sit in the 4
     lanes of a quad, so the max and the sum take two `shfl_xor` each;
   - P to f16 straight from the accumulators: the C layout of two adjacent n8 tiles is
     the A layout of one k16 step, so P never touches shared memory;
   - O += PV: B fragments from V by `ldmatrix.trans`.
3. O / l, written for the slots in use.

**Instructions.** `m16n8k16` on sm_80+. On sm_75, two `m16n8k8`, as `qmma_mma2` does.
The mma and `ldmatrix` helpers are copied into the new file with their own prefix.
Moving them out of `gemm_q_mma.cu` into a shared header would put that cubin at risk
for no gain.

**The last tile.** The masking of positions ≥ kv_len is a separate instantiation
(`tile<MASK = true>`), called once after the loop over full tiles. A runtime branch
inside the unrolled MMA loop cost 20% in `gemm_q_mma`.

**Tile size and shared memory.** BC = 32 positions: K 32 × 136 halves (8.7 KB) plus V
(8.7 KB) = 17.4 KB, and the Q staging aliases the same space (64 × 136 halves =
17.4 KB). That fits three blocks (12 warps) in a T4 SM's 64 KB, well under the 48 KB
static limit. Registers: Q 32, S 16, O 64, P 8, plus softmax state and addresses.
ptxas uses 168 at d128 on sm_75 (114 at d64), with `__launch_bounds__(128, 3)`, and no
kernel spills on sm_75/80/86/89/90. BC and M are template parameters. Two alternatives
were built and measured on the T4:
- BC = 64 doubles the shared memory (34.8 KB, one block per SM) and S (32 registers)
  but halves the syncs per position. 7.6 ms vs 4.8 ms per call at 3,035 rows.
- M = 128 (8 warps, 34.8 KB): 6.5 ms vs 4.8 ms.

Both were slower at every length from 8 to 3,035 rows, so only BC 32 / M 64 is
instantiated. There is no software pipelining: on sm_75 three resident blocks overlap
one block's staging with another's MMAs. `cp.async` double-buffering on sm_80+ is a
later step, and only if Ampere can be measured.

**Why an f16 copy of K/V.** Every query tile's block reads its KV head's whole K and V.
At 3,035 rows that is 190 row tiles × 8 heads = 1,520 blocks per layer, each reading
3035 × 128 × 2 values. In f32 that is 4.7 GB per layer (160 GB per read), almost all of
it from L2. A KV head's K+V is 3.1 MB in f32 and 1.55 MB in f16, against the T4's 4 MB
L2. Blocks are launched row-tile-fastest (grid x = row tile), so the resident blocks
mostly share one KV head, which then stays in L2. Converting once per layer halves that
traffic, makes the head's working set fit L2 with room to spare, and makes staging a
plain 16-byte copy (`cp.async`-able later) instead of load-convert-store. The
conversion moves 37 MB per layer at 3,035 rows: ~0.15 ms, ~5 ms per read. At 139 rows
it is 34 extra tiny launches, ~2 us each.

**No split along keys.** At 139 rows a group-4 grid is 9 row tiles × 8 heads = 72
blocks, against 120 resident slots (40 SMs × 3). The plan was to split the positions
across blocks, with each split writing its unnormalized O, m and l to a workspace and a
combine kernel merging them in split order. It was built and measured:
- At 139 rows with group 4 it made no difference: 40 µs either way.
- With group 3 (56 blocks, so two splits) it was slower: 64 µs vs 35 µs. The combine
  launch and the workspace cost more than the extra blocks gain.
- At 8-64 rows the unsplit kernel already takes 9-16 µs.

So it was removed. Each block walks every KV tile.

### Where it runs and dispatch

`Model::attention_prefill_bidir` only: encoders (bidirectional, `start_pos` 0). Order:

1. `REFLEX_ATTN_TILED=0` → the online kernel, as today. It still forces every prefill
   to the online kernel, so old A/B scripts keep their meaning.
2. The tiled rule as today (`attn_tiled_preferred` && `attn_tiled_fits`). If it
   holds, the MMA kernel runs when all of these are true:
   - the model's weights are f16 (the default);
   - the compute capability is ≥ 7.5;
   - the head dim is 64 or 128;
   - the cache is f32 (always, for an encoder);
   - `REFLEX_ATTN_MMA` is not `0`/`off`.

   Otherwise the tiled kernel runs, as today.
3. Otherwise the online kernel.

`decision_read`'s last layer has one query row, so it falls through to the online
kernel, unchanged: 32 blocks of one (row, head) each. If that turns out to be more than
~1% of a long read, a 1-row variant is a follow-up, not part of this work.

The threshold stays at the tiled rule's 64 rows. The MMA kernel is faster than the
online kernel even at 8 rows (9 µs vs 14 µs per layer), but below 64 rows that saves
at most ~2 ms per read (at 32 rows: 11 µs vs 77 µs, times 34 layers). Lowering the
threshold would also make short embedding queries load the module. In a PTX build
without a warm driver cache, that is a ~200 ms JIT on the cold path of an 11-token
query ([embeddings.md](embeddings.md)).

**Module.** `attention_mma_bidir.cu` holds the d64 and d128 instantiations and the K/V
f16 conversion. It is loaded lazily on the first long-enough
encoder prefill, like `attention_tiled_bidir`: an `OnceLock` in `EncoderModel`.
Causal models, short prompts and cold start never load it. In a PTX build without a
warm driver cache, the first long prefill pays a one-time JIT of ~200 ms (as for each
tiled module). Cubin and fatbin builds pay ~0.1 ms.

## Expected gain

**Floor at 3,035 rows.**
- **MMA.** The T4's f16 tensor-core peak is 65 TFLOPS at boost clock, and it sustains
  less under its 70 W cap. `mma.sync` fed by `ldmatrix` from shared memory reaches ~40%
  of peak in practice, ~25 TFLOPS. 5.13 TFLOP / 25 TFLOPS = 205 ms (79 ms at peak).
- **Softmax.** ~1.0e10 scores per read × ~8 f32 instructions, at 3.8e12 lane-ops/s:
  ~20 ms, plus `expf`.
- **K/V conversion:** ~5 ms.

| rows | attention today | attention, floor | attention, expected | read today | read, expected |
|---:|---:|---:|---:|---:|---:|
| 139 | 10.2 ms | ~0.5 ms of math (launch- and latency-bound) | 1.5-3 ms (40-80 us per layer; llama.cpp 71 us) | 189 ms | ~181 ms |
| 1,026 | 362 ms | ~25 ms | 35-60 ms | 1,276 ms | ~0.95-0.98 s |
| 3,035 | 3.1 s | ~230 ms | 300-500 ms | 5.1 s | ~2.3-2.5 s (llama.cpp 2.97 s) |

The long state is where it matters: the read would go from 1.7x slower than llama.cpp
to ~20% faster. On the card request it saves ~8 ms of 189 (4%). Stock llama.cpp's warm
lead there comes from its 8-bit matmul activations, which this doesn't touch. Cold
start: unchanged, apart from the same ~8 ms. The module loads only on a ≥ 64-row encoder
prefill, and a cubin build loads it in ~0.1 ms.

## Results (T4, 2026-12-25)

Tesla T4 (AWS g4dn.xlarge, driver 595.91), `REFLEX_CUDA_ARCH=sm_75` cubin,
NVIDIA-Nemotron-3.5-Decision-8B Q4_K_M, llama.cpp `441c2309`. "Base" is master before
this change (the warm-latency work in [nemotron-decision.md](nemotron-decision.md)).

**Kernel times** (`attention_mma_crossover_timings`, one layer's attention, fresh
prefill, µs per call):

| rows | 32 q / 8 kv: online | tiled (f32) | tensor cores | 24 q / 8 kv: tiled | tensor cores |
|---:|---:|---:|---:|---:|---:|
| 8 | 14 | 32 | 9 | 36 | 10 |
| 32 | 77 | 34 | 11 | 38 | 12 |
| 64 | 281 | 38 | 14 | 43 | 16 |
| 139 | 1,319 | 210 | 39 | 227 | 36 |
| 512 | 16,053 | 1,998 | 231 | 1,396 | 186 |
| 1,026 | 63,688 | 7,576 | 706 | 5,891 | 575 |
| 2,048 | | 29,070 | 2,156 | 22,013 | 1,679 |
| 3,035 | | 62,464 | 4,826 | 47,860 | 3,594 |

These are short bursts at the full 1,590 MHz clock. Inside a long read the T4 runs
hotter and slower. In nsys on the 3,035-token request the kernel averages 8.2 ms per
layer: ~18 TFLOPS, against ~1.6 for the f32 tiled kernel in the same setting.

**Whole reads** (`REFLEX_PREFILL_PROFILE=1`, GPU time):

| request | rows | attention, base → new | read, base → new |
|---|---:|---:|---:|
| card request (`ticket`) | 139 | 11.7 → 1.7 ms | 190 → 184 ms |
| `many_options` | 1,026 | 355 → 33 ms | 1,248 → 990 ms |
| `long_state` | 3,035 | 3,064 → 308 ms | 4,990 → 2,690 ms |

On `long_state`, attention went from 61% of the read to 11%. The rest is the matmuls:
above the T4's row cap they run through the dequantize-to-scratch path and cuBLAS
([quantized-mma-prefill.md](quantized-mma-prefill.md)).

**Warm, per request** (`reflex stdio`, base and new resident side by side, n = 10,
alternating order each round, median):

| request | base | new | change |
|---|---:|---:|---:|
| `ticket` (139 tokens) | 188.8 ms | 182.3 ms | −3.4% |
| `smoke0` (3 questions, ~155 tokens each) | 607.9 ms | 596.5 ms | −1.9% |
| `rich_state` (3 questions, ~265 tokens) | 1,048 ms | 1,007 ms | −3.9% |
| `many_options` (1,026 tokens) | 1,259 ms | 999 ms | −21% |
| `long_state` (3,035 tokens) | 5,053 ms | **2,776 ms** | −45% |

llama.cpp's whole 3,035-token read takes 2.97 s (stock, `-b 3072 -ub 3072 -c 6144`), so
the long state went from 1.7x slower than llama.cpp to ~7% faster.

**Cold start** (`bench2.py`, sidecar plus engine, process start to the first answer of
the card request, n = 10, interleaved with stock llama.cpp):

| | cold, first answer (p50) | warm card request (p50) | warm 3-question request (p50) |
|---|---:|---:|---:|
| Reflex base | 1.596 s | 191.9 ms | 613 ms |
| Reflex new | 1.593 s | 186.4 ms | 602 ms |
| llama.cpp (stock) | 3.106 s | 161.5 ms | 451 ms |

Cold start doesn't move. The card request is 139 tokens, so the module loads on the
first answer, which in a cubin build costs ~0.1 ms, and that read saves ~10 ms of
attention.

**Agreement.**
- **21 requests against base Reflex:** all pass; the worst probability moved by
  4.9e-4 (rich-state sentiment score).
- **Against matched llama.cpp** (`-ub 3072`): the same token counts, choices, answer
  order and statuses. The worst difference is 3.85e-3, on the rich-state near-tie
  (base: 3.35e-3). That is inside the 5e-3 bar set above, and less than llama.cpp's own
  `-np 1` vs `-np 4` spread on the same request (5.1e-3).
- **Against stock llama.cpp** (f16 KV cache, flash attention, 8-bit activations) as a
  third reference: new 5.76e-3 worst and base 5.82e-3, both on the 10-level score. The
  new kernel is no further from llama.cpp's flash attention than the f32 kernel was.
- **Nemotron-Embed against HF** (27 inputs, default f16 weights): BF16 0.9999998
  (unchanged), Q8_0 0.99986, Q4_K_M 0.97536 (the file's quantization; 0.97545 with f32
  weights, which don't use this kernel). f32 weights: unchanged at 1.0000000 for BF16.
- **Host reference** (`encoder_mma_attention_matches_host_reference`): worst relative
  L2 1.6e-4 against f64 on the f16-rounded inputs, and 4.3e-4 against f64 on the raw
  f32 inputs. Shapes: d64 and d128; groups 1, 2, 3, 4 and 8; 2 to 1,000 rows; a cached
  prefix.
- **Fixture end to end** (`encoder_mma_attention_matches_tiled_end_to_end`, f16
  weights): tensor cores against the f32 tiled kernel, cosine ≥ 0.9999998 on the
  inputs of 64+ tokens. With f32 weights the module is never loaded, and a short prompt
  doesn't load it either.

**Invariants.**
- With `REFLEX_CUDA_ARCH=sm_75`, all 35 cubins the base build produces are
  byte-identical in the new build: every causal and bidirectional attention module,
  `encoder`, `gemm_q_mma` and the rest.
- `nvcc --resource-usage`: no spills on sm_75/80/86/89/90.
- GPU nightly (`scripts/gpu_nightly_tests.sh`, every fixture plus the dense, hybrid,
  SPM, Nemotron-Embed BF16 and Nemotron-Decision models): 155 passed, 1 failed, 10
  skipped. The failure is `kolibri1_quant_resident_generate_matches_dequantized`, which
  fails on master too.

**Not measured on the T4.** The sm_80+ path (one `m16n8k16` instead of two `m16n8k8`)
can't run on sm_75; it was measured on an A10G afterwards (next section).

## Results on Ampere (A10G, 2026-12-26)

The first run of the sm_80+ code path, on the same box and day as the causal kernel's
A10G run ([causal-mma-attention.md](causal-mma-attention.md)). NVIDIA A10G (AWS
g5.xlarge, sm_86, driver 595.91, CUDA 13.2), `REFLEX_CUDA_ARCH=sm_86` cubin, default f16
weights.

**Correctness: the k16 path is right.**
- **Host reference** (`encoder_mma_attention_matches_host_reference`): worst relative
  L2 1.62e-4 against f64 on the f16-rounded inputs and 4.25e-4 on the raw f32 inputs
  (T4: 1.6e-4 and 4.3e-4).
- **Fixture end to end** (`encoder_mma_attention_matches_tiled_end_to_end`): cosine
  0.99999976 worst against the f32 tiled kernel, 0.9999994 against HF.
- **Nemotron-Embed against HF** (`nemotron_embed_real_model_matches_hf_reference`, 27
  inputs up to 17,364 tokens, f16 weights): BF16 0.9999998, Q8_0 0.99986, Q4_K_M
  0.97537, the same as on the T4.
- **Nemotron-Decision-8B Q4_K_M**: `nemotron_decision_real_model_routes_smoke_cases`
  and `..._parts_and_input_text` pass.
- With `REFLEX_CUDA_ARCH=sm_86`, all 35 cubins of the build before the causal kernel
  are byte-identical in the build with it, `attention_mma_bidir` included.
- `nvcc --resource-usage`, sm_80/86/89/90: no spills. d128 uses 164-168 registers and
  d64 96.

**Kernel times** (`attention_mma_crossover_timings`, µs per call, fresh prefill):

| rows | 32 q / 8 kv: online | tiled (f32) | tensor cores | 24 q / 8 kv: tiled | tensor cores |
|---:|---:|---:|---:|---:|---:|
| 8 | 9 | 29 | 10 | 29 | 10 |
| 32 | 46 | 31 | 11 | 31 | 11 |
| 64 | 121 | 33 | 14 | 33 | 13 |
| 139 | 604 | 85 | 23 | 84 | 20 |
| 512 | 7,581 | 695 | 139 | 553 | 107 |
| 1,026 | 29,626 | 2,664 | 571 | 2,018 | 476 |
| 2,048 | | 8,775 | 1,417 | 6,760 | 1,153 |
| 3,035 | | 18,688 | 2,961 | 14,775 | 2,248 |

Tensor cores are 3.7-6.6x faster than the tiled kernel from 139 rows up (T4: 5.4-13.3x;
the A10G's f32 tiled kernel is itself 2.5-3.4x faster than the T4's). Whole decision
reads weren't re-measured on the A10G.

## Not in scope

- Causal prefill. The same kernel with a causal mask would serve dense models' long
  prompts (at 8K, tiled attention is still 87% of Qwen3-0.6B's prefill). It would need
  its own cubin-identity story, so it is a follow-up. Done since:
  [causal-mma-attention.md](causal-mma-attention.md).
- A resumed bidirectional prefill (the shared-state layout in
  [nemotron-decision.md](nemotron-decision.md)).
- An f16 K/V cache for encoders. The f16 copy is made per layer, as each layer's attention runs.
- 8-bit activations.
