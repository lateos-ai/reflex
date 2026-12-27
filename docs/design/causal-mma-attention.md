# Tensor-core causal prefill attention

Status: built and verified on a T4, 2026-12-26 (see "Results"). It extends the
bidirectional tensor-core kernel ([bidir-mma-attention.md](bidir-mma-attention.md)) to
the causal prefill path of dense, MoE and Kolibri-1 models. The design below is as
built, with two changes from the plan, both noted where they apply:
- in-kernel rounding of an f32 cache was measured and dropped;
- the -inf guards became a finite starting max.

## The problem

Attention is still most of a long prefill. These are Phase B numbers on a Tesla T4
([tiled-prefill-attention.md](tiled-prefill-attention.md)), with the f32 SIMT tiled
kernel and default f16 weights:

| model | attention shape | tokens | prefill | attention | share |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | 28 layers, 16 q / 8 kv, d 128 (group 2) | 514 | 62 ms | ~21 ms | 34% |
| | | 2,008 | 378 ms | ~227 ms | 60% |
| | | 8,164 | 4.12 s | ~3.58 s | 87% |
| TinyLlama 1.1B | 22 layers, 32 q / 4 kv, d 64 (group 8) | 511 | 93 ms | ~17 ms | 18% |
| | | 2,022 | 448 ms | ~228 ms | 51% |
| | | 8,144 | 4.19 s | ~3.39 s | 81% |
| Mistral 7B (quantized-resident) | 32 layers, 32 q / 8 kv, d 128 (group 4) | 509 | 598 ms | ~48 ms | 8% |
| | | 2,023 | 2.22 s | ~755 ms | 34% |

The tiled kernel runs at about 1.3-2.0 TFLOPS. Qwen3-0.6B at 2,008 tokens does
2 · rows² · d · q_heads = 16.5 GFLOP of causal attention per layer, in ~8.1 ms.

Resumed prefills have the same problem at a smaller scale. An agent-relay hop of 41 new
rows after ~1,490 cached positions spends ~21 ms of its ~38 ms first token in
attention. llama.cpp's whole first token on that hop takes ~12 ms. A 17-row
continuation still runs the online kernel (38 ms of attention at 1,489 cached).

On the same T4, the bidirectional tensor-core kernel was 8.6x the f32 tiled kernel at
512 rows and 13x at 3,035 rows. Inside a long read it reached ~18 TFLOPS against ~1.6.

## Proposal

A causal version of `attention_mma_bidir`, in new files. No existing kernel source
changes, so every existing cubin stays byte-identical, including
`attention_mma_bidir`:

- `kernels_cuda/attention_mma.cuh`: the kernel template `attention_mma_causal<D, BC,
  NW>`, plus copies of the `mma`/`ldmatrix`/pack helpers under their own `cmma_`
  prefix. Copying, not sharing, keeps `attention_mma_bidir.cu`'s cubin out of reach,
  as #78 did with `gemm_q_mma.cu`'s helpers.
- `kernels_cuda/attention_mma_d64.cu` and `attention_mma_d128.cu`: one module per head
  dim, each with a `// reflex-min-arch: 75` header. Each holds the attention kernel and
  the f32 → f16 K/V conversion kernel (`attention_mma_causal_d<D>_kernel`,
  `attn_mma_causal_d<D>_kv_to_f16_kernel`).

It is used only through `Model::attention_prefill`, with the existing tiled and online
kernels as the fallback and the A/B baseline.

### Numerics

They are #78's, unchanged:
- **Q** is rounded to f16 on load (`__float2half_rn`, saturating at ±65504). This
  happens after RoPE and QK-Norm. The 1/sqrt(d) scale stays an f32 multiply on the
  scores.
- **K and V** are f16.
- **QKᵀ and PV** accumulate in f32 (`mma.sync`).
- **Softmax** is f32, with `expf` and an online max and sum.
- **P** is rounded to f16, and the running sum adds the rounded values.
- **O** stays f32 and is divided by l at the end.

**When it runs.** Only with f16 weights, which are the default, including
quantized-resident with an f16 scratch. With f16 weights, the attention output is
rounded to f16 anyway as the O projection's input, so this adds error of the same
size. `--weights f32` keeps the f32 tiled kernel, which keeps every f32-weight check
exact.

**K/V cache types.**
- **f32 cache (the default).** The conversion kernel writes an f16 copy of positions
  `0..start_pos + rows` of the layer's K and V into a scratch buffer, once per layer.
  It rounds with `kv_to_f16`'s expression. Qwen3-0.6B at 2K moves ~25 MB per layer
  this way, ~0.1 ms.
- **f16 cache (`REFLEX_KV_CACHE=f16`).** The kernel reads the cache directly, with no
  conversion. The cache rows were written with the same rounding (`kv_store_f16`), so
  for the same Q, K and V **the two cache types give bit-identical attention output**.
  The tests assert that.
- **Resumed prefills on an f32 cache.** They reconvert the whole cached prefix on
  every layer: 1,530 positions × 8 heads × 128 × 2 values is ~0.06 ms per layer, ~1.7 ms
  per Qwen3-0.6B hop. The plan was to also build a staging mode that rounds f32 K/V
  tiles while loading them, with no copy. It was built and measured on the T4
  (`attention_mma_crossover_timings*`):
  - on resumed prefills, it was never faster than the copy (both ~175 µs per layer
    at 1,489 cached);
  - on fresh prefills from 1K rows up, it was 20-40% slower (887 vs 705 µs at 2K,
    12.9 vs 9.3 ms at 8K, 16 q / 8 kv), because every block rereads its KV head from L2
    in f32.

  So it was removed. The f16 cache stays the fastest option: 101-105 µs per layer
  on the same resumed shapes.

**Expected tolerances.**

| comparison | expected | gate |
|---|---|---|
| kernel vs f64 host reference, f16-rounded inputs | ~1e-4 relative L2 (#78: 1.6e-4) | < 5e-4 |
| kernel vs f64 host reference, raw f32 inputs | ~4e-4 (#78: 4.3e-4) | < 1e-3 |
| f32 cache vs f16 cache, same inputs | bit-identical | exact |
| whole prefill, mma vs f32 tiled, f16 weights: first-token logits | ~5e-4 to 1.5e-3 (tiled vs online: 3.6e-4 to 7.0e-4) | < 3e-3 |
| same, greedy 32 tokens | identical on the nightly models' prompts | report any flip with the top-2 logit gap at the flip |
| batched vs sequential prefill, f16 weights (`assert_prefill_hidden_close`) | well under the current 5e-3 | 5e-3, unchanged |
| `--weights f32`, anything | unchanged, the kernel doesn't run | exact |

**What `reflex check` can and can't gate.** `reflex check` defaults to `--weights f32`,
so this kernel never runs under it. Its existing references stay valid by
construction. The gate for the new kernel is in three parts:
1. **`reflex check --weights f16` on long prompts** (≥ 64 tokens, so that the kernel
   runs), against llama.cpp. Each nightly model gets one ~600-token and one
   ~2,000-token prompt. The token ids are compared with llama.cpp in two
   configurations: matched (f32 KV, flash attention off, `LLAMA_NO_Q8=1`) and stock
   (f16 KV cache with flash attention). Stock is the closest reference in kind, since
   llama.cpp's flash attention is also an f16 tensor-core kernel. Where f16 Reflex and
   llama.cpp disagree, the base build (tiled kernel) is compared at the same point.
   The gate is that the new kernel adds no disagreement the base build didn't already
   have, or, if it adds one, that it sits on a near-tie (top-2 gap < 0.05) and is
   reported in the results.
2. **Greedy 32-token generations, base vs new**, f16 weights, on Qwen3-0.6B, Mistral 7B
   and TinyLlama, with one short prompt (< 64 tokens, which must be unchanged byte for
   byte, since the kernel doesn't run) and one long prompt. Qwen3.5-0.8B goes in the
   same list as an "unchanged" check, because its d256 attention isn't covered (see
   "Head dims").
3. **The GPU tests below**, run on the same models.

### Causal masking and the tile loop

**Block.** As in #78: 4 warps (128 threads), M = 64 query vectors sharing one KV head,
packed `rows_per_block` rows × `heads_per_block` heads. Group 2 gives 32 rows, group 4
gives 16, group 8 gives 8, and Kolibri's group 12 gives 5 rows (60 of 64 slots in use).
Groups 3, 6 and 7 are padded with masked slots, exactly like the tiled kernel. BC = 32
positions per KV tile.

**Grid order.** Heaviest row tiles first: `r0 = (gridDim.x - 1 - blockIdx.x) *
rows_per_block`, as `attention_tiled.cuh` does. Grid x is the row tile and grid y is
the head chunk, so resident blocks still mostly share a KV head in L2.

**Key ranges.** A block's queries sit at positions `q_lo = start_pos + r0` through
`q_hi = start_pos + last_row`. With a window W (0 = none), key j is visible from
position i iff `j <= i` and (`W == 0` or `i - j < W`). The block's tiles fall into
three runs:

```
 tile_lo           w_end               d_start            tile_hi
   |-- masked: window --|-- unmasked ------|-- masked: diagonal --|
```

- `tile_lo = key_lo / BC`, where `key_lo = q_lo + 1 - W` when there is a window (and
  `q_lo + 1 > W`), else 0. Tiles fully below every row's window are never visited.
- `d_start = (q_lo + 1) / BC`: the first tile with any key after the earliest row's
  position. Tiles from it to `tile_hi = q_hi / BC + 1` are diagonal tiles. Tiles above
  the diagonal are never visited.
- `w_end`: the first tile whose first key is in every row's window, so `w_end · BC >=
  q_hi + 1 - W`. It is `tile_lo` when W = 0. It is clamped to `[tile_lo, d_start]`.

The unmasked run calls `cmma_tile<MASK = false>`, the same code as #78's main loop.
Both masked runs call `cmma_tile<MASK = true>`, which per element applies `pos <= qpos
&& (W == 0 || qpos - pos < W)`. A lane's two query rows (g and g + 8 of its warp's
m16 tile) have their positions computed once per block. Masked tiles are 1-2 per block
at the diagonal (rows_per_block + BC spans at most two 32-position tiles for group 2),
plus 1-2 at a window's lower edge. **No runtime mask branch inside the unrolled
loop**, which is PR #77's lesson. Staging keeps #78's `pos < kv_len` zero-fill, which
lives in the staging loop and not in the MMA loop.

**Rows with no visible key in a tile.** With a window, a later row of the block can
have nothing visible in the first tiles. With the running max starting at -inf, the
correction would then be `expf(-inf - -inf)` = NaN. The plan was the tiled kernel's
guards in the MASK instantiation. As built, the running max starts at a finite
`CMMA_M_INIT` (-1e30), far below any real score: |q·k| is at most ~65504² · D in f16.
- A row with nothing visible yet keeps m = -1e30, alpha = exp(0) = 1 and
  P = exp(-inf) = 0.
- Its first visible key gives alpha = exp(-1e30 - m) = 0, as -inf would.

So neither instantiation has guards. That, plus a 32-bit KV-head offset in place of two
64-bit head pointers, brought the d128 kernel back under sm_75's 168-register cap.
Before those two changes it spilled 80 bytes.

**Padding slots** (rows past `rows`, or the unused slots of a padded group) compute
garbage on zero Q and are never written, as in #78. Every cross-lane reduction is
within one query row's quad, so they can't contaminate a real row.

**start_pos > 0** (pinned prefix, imported cache) needs nothing extra: positions are
`start_pos + r`, `kv_len = start_pos + rows`, and the conversion and staging cover
`0..kv_len`.

### Sliding window

**In scope, in the kernel**, because it costs only the window test in the MASK
instantiation. In practice this means Kolibri-1's sliding layers. Kolibri is d128,
group 12, W = 513, and its full-attention layers have W = 0. Gemma 4 has its own
eager kernel copy and is out of scope (see "Dispatch").

**What can and can't be verified.** The kernel is checked against the host reference
with W ∈ {16, 64, 513} on fresh and resumed shapes, and the
`tiny-kolibri1*` fixtures run through the nightly. The real 47.5 GB Kolibri checkpoint
needs an 80 GB A100, so **real Kolibri is not measured or verified in this work**. The
write-up says so. If the fixtures' head dim isn't 64 or 128 (check on the box), they
don't exercise the kernel, and that gets said too. A fallback is one line: send W ≠ 0
to the tiled kernel.

### Head dims and groups

- **d64 and d128.** These cover Qwen3, Llama, Mistral, TinyLlama, Qwen2.5 (most),
  Qwen3-MoE and Kolibri. #78's d128 kernel uses 168 registers at
  `__launch_bounds__(128, 3)` with no spills. The causal additions (two query
  positions per lane, window bounds) are a few registers, and only in the MASK path.
- **d256 is out of scope.** Q-stationary fragments (64 regs) plus O (128) plus S and
  the softmax state exceed 255 registers, so it would need Q reloaded from shared
  memory. Q (64 × 264 halves, 33.8 KB) plus K/V (33.8 KB) is over the 48 KB static
  limit, so it would also need dynamic shared memory with an opt-in and one block per
  SM: a different kernel. The payoff is small. Qwen3.5's gated attention is 0.3% of a
  2K prefill and 1.5% of an 8K one, behind its Gated DeltaNet loop. Gemma 4 has its
  own path. d256 stays on the tiled kernel and is a follow-up.
- **d512** is Gemma 4 only, and out of scope.
- **Groups 1-8 and 12**, with 3, 6 and 7 padded. The shape check is
  `attn_tiled_fits` (group ≤ 64 or a multiple of 64).

### Dispatch

In `Model::attention_prefill` (the causal branch, `AttnImpl::Online`). This covers
dense, MoE, Kolibri-1's layers and Qwen3.5's gated attention. Qwen3.5 falls through
on its d256. Order:

1. `REFLEX_ATTN_TILED=0` sends every prefill to the online kernel, as today, so old
   A/B scripts keep their meaning.
2. If the tiled rule holds (`attn_tiled_preferred && attn_tiled_fits`), the MMA kernel
   runs when the weights are f16, the compute capability is ≥ 7.5, the head dim is 64
   or 128, the K/V layout is the contiguous `[pos, kv_head, d]` (always, on this
   path), and `REFLEX_ATTN_MMA` is not `0`/`off`. Either cache type qualifies.
   Otherwise the tiled kernel runs.
3. **Resumed prefills below the tiled rule (proposed, data-gated).** With
   `start_pos >= ATTN_TILED_MIN_START` (64) and 2 ≤ rows, the MMA kernel also runs
   when `rows * group < 64`. One MMA block per KV head walks the prefix at
   tensor-core speed, against the online kernel's one block per (row, head). The 17-row
   relay case was ~38 ms of online attention. The
   `attention_mma_crossover_timings_resumed` test covers 2 to 82 rows after 64 to 2,048
   cached positions. The tensor-core kernel beat both other kernels at every one of
   those points, including 2 rows after 64 cached (11.9 µs vs the online kernel's
   14.6 µs). So the rule is `ATTN_MMA_RESUMED_MIN_ROWS` = 2 (`attn_mma_preferred`).
   Only resumed prefills are affected: fresh prompts below 64 rows still never load a
   module.
4. Otherwise, the online kernel.

**Opt-out: reuse `REFLEX_ATTN_MMA`.** One switch then means "tensor-core attention on
or off" for both encoders and causal models. A/B runs need one variable, and it is
documented once. It is read once at load into a new `CausalMmaKernels` on `Model`
(the encoder's `MmaAttnKernels` keeps its own read), with the same accepted values
and the same `InvalidInput` error. `REFLEX_ATTN_TILED=0` stays the stronger switch.

**Not covered, unchanged.** Gemma 4 (`Gemma4Kernels`, its own eager tiled copy), Granite
4.0-H and MLA (they call `attention_online` directly), legacy attention
(`REFLEX_ATTN_KERNEL=legacy`), decode (`attention_decode`), and encoders (#78's
kernel). Gemma 4 and Granite are follow-ups that only need a dispatch point. MLA needs
mismatched Q/K vs V dims. (Granite got its dispatch point on 2026-12-26, through
`attention_prefill_causal`: docs/design/mamba2-hybrid.md, "Prefill attention".)

**Host side.** A `CausalMmaKernels { enabled, modules: [OnceLock<Vec<AotKernel>>; 2],
cc }` mirrors `MmaAttnKernels`, with one `OnceLock` per head-dim module, plus
`Model::attention_mma_causal`. That function picks the module, converts K/V for an f32
cache, and launches with `MmaCausalParams` (#78's fields plus `start_pos` and
`window`, and `#[repr(C)]` matching the .cu). The f16 K/V scratch is allocated per
call with `device.alloc` (no memset), like #78. A reused buffer is a possible later
step, if nsys shows the allocation.

### Lazy modules

`attention_mma_d64` and `attention_mma_d128` are each loaded on the first prefill that
dispatches to them. Cold start, short prompts (< 64 rows, fresh), decode, `system1`
and `--weights f32` never load one. The tests assert this with the tiled test's
`loaded()` pattern. A PTX build without a warm driver cache pays a one-time JIT of
~200 ms on the first long prefill, as each tiled module does. Cubin and fatbin builds
pay ~0.1 ms. A model whose long prefill now takes this kernel no longer loads its
tiled module at all.

### Arch gating

`mma.sync`/`ldmatrix` need sm_75. The bodies compile to nothing below it
(`// reflex-min-arch: 75`, `#if __CUDA_ARCH__ >= 750`), and the host checks the
compute capability. sm_80+ uses one `m16n8k16` instead of two `m16n8k8`, and drops
the `(128, 3)` launch bound, as in #78. **No Ampere or newer GPU is planned for this
work.** The sm_80/86/89/90 code is compiled and register-checked
(`nvcc --resource-usage`, no spills), but not run, and the results will say so.

## Expected gain (T4)

**Method.** The attention speedup is the bidir kernel's measured ratio to the f32
tiled kernel at the same row count: 8.6x at 512 rows, 10.7x at 1,026 and 13.5x at
2,048. It is discounted for the causal costs:
- the diagonal's masked tiles: ~6% of a 2K block's tiles, with more instructions;
- thermal throttling in long prefills, which in #78's nsys run was ~11x
  sustained against 13x in bursts;
- per-layer K/V conversion.

d64 does half the FLOPs per staged byte, so it is discounted more.

| model | tokens | attention now → expected (floor) | prefill now → expected (floor) |
|---|---:|---|---|
| Qwen3-0.6B | 514 | 21 → 3-4 ms (6 ms) | 62 → 44-45 ms (47 ms) |
| | 2,008 | 227 → 25-40 ms (55 ms) | 378 → 175-190 ms (205 ms), ~2.0x |
| | 8,164 | 3.58 s → 0.33-0.45 s (0.7 s) | 4.12 → 0.87-1.0 s (1.25 s), ~4x |
| TinyLlama | 511 | 17 → 3-4 ms (6 ms) | 93 → 79-80 ms (82 ms) |
| | 2,022 | 228 → 30-45 ms (60 ms) | 448 → 250-265 ms (280 ms), ~1.7x |
| | 8,144 | 3.39 s → 0.4-0.65 s (0.85 s) | 4.19 → 1.2-1.45 s (1.65 s), ~3x |
| Mistral 7B (QR) | 509 | 48 → 7-9 ms (12 ms) | 598 → ~558 ms (562 ms), −7% |
| | 2,023 | 755 → 70-100 ms (150 ms) | 2.22 → 1.54-1.57 s (1.62 s), ~1.4x |

**The floor** assumes 5x on attention, half of what #78 measured. Below that, the
work isn't worth shipping as is, and the write-up stops to look at why.

**Resumed relay hop** (Qwen3-0.6B, 41 rows after ~1,490 cached): attention ~21 ms →
~3-5 ms with the f16 copy. First token goes from ~38
to ~20-22 ms (floor 26 ms), against llama.cpp's 12 ms. The remaining gap is the 16
blocks on 40 SMs. A split along keys (rejected for fresh prompts in #78) could close
it, and it is a follow-up only if the measurement shows the kernel latency-bound.

**Unchanged:** cold start and short prompts (no module load, which `reflex generate`
n = 10 and `scripts/prove_it.sh` check), decode, `--weights f32`, encoders, Gemma 4,
Granite, MLA and Qwen3.5 (d256).

## Verification plan (step 2)

**GPU tests** (new file `src/model/attention_mma_causal_tests.rs`, `#[ignore]`d):
- **`causal_mma_attention_matches_host_reference`.** f64 host reference on random
  Q/K/V. It covers:
  - d64 and d128;
  - groups 1, 2, 3, 4, 6, 7, 8 and 12;
  - rows 2, 17, 31, 32, 33, 63, 64, 65, 127 and 1,000 (odd and tile edges, for both
    BC = 32 and rows_per_block);
  - `start_pos` 0, 5, 64 and 1,489;
  - windows 0, 16, 64 and 513;
  - both cache types, with the f32 vs f16 cache outputs asserted bit-identical.

  It uses synthetic tensors, so it needs no model and no `requirement()` rule.
- **`causal_mma_prefill_matches_tiled_end_to_end`.** It runs on `REFLEX_TEST_GGUF`
  with f16 weights: DENSE (Qwen3-0.6B) in the nightly. For the results it was also run
  by hand on Qwen3-1.7B/4B, TinyLlama and Mistral 7B. It compares mma against tiled on first-token logits (rel L2) and 8 greedy
  ids. It also asserts that a short prompt doesn't load the module and that
  `--weights f32` never does.
- **`attention_mma_crossover_timings`** (fresh) and
  **`attention_mma_crossover_timings_resumed`**: they print timings and assert only
  that the kernels ran.
- **Existing tests.** Batched-vs-sequential prefill, the pinned-prefix relay ids and
  `kv_cache_f16_tests` run unchanged, and now exercise this kernel wherever their
  prompts are ≥ 64 rows with f16 weights.
- **`scripts/gpu_nightly_tests.sh`.** Every new test needs only DENSE, so no new
  `requirement()` rule.

**Agreement:** see "What `reflex check` can and can't gate" above.

**Speed.** On the T4, base vs new, side by side:
- `REFLEX_PREFILL_PROFILE=1` whole prefills at ~512/2K/8K tokens, with Phase A's
  prompts and `profile.py`, on Qwen3-0.6B, TinyLlama and Mistral 7B (2K, plus 8K if it
  fits, which it should: QR weights plus ~2.1 GB of f32 KV). Base and new
  interleave per round.
- The resumed relay hop: pinned prefix, first token and round trip.
- Cold short-prompt `reflex generate`, n = 10, and `scripts/prove_it.sh`.
- Warm A/B with both binaries resident, alternating order (`ab.py`, as last round).
  Each script's binary paths get checked before every run.

**Invariants:**
- Every existing `*.cubin` is byte-identical to the base build (`REFLEX_CUDA_ARCH=sm_75`,
  diffing the out dirs).
- `nvcc --resource-usage` shows no spills on sm_75/80/86/89/90.
- The full GPU nightly passes, apart from
  `kolibri1_quant_resident_generate_matches_dequantized`, which already fails on
  master.

**Lint:** `cargo fmt --check` (root and sidecar),
`cargo clippy --locked --all-targets --features ipc,attestation -- -D warnings`
(`REFLEX_SKIP_CUDA=1`), the sidecar's fmt/clippy/test, and `cargo test --features ipc`.

## Results (T4, 2026-12-26)

Tesla T4 (AWS g4dn.xlarge, driver 595.91), `REFLEX_CUDA_ARCH=sm_75` cubin, default f16
weights (quantized-resident) and f32 KV cache unless noted. "Base" is master before this
change (#78), built from the same tree.

**Kernel times** (`attention_mma_crossover_timings`, one layer's attention, fresh
prefill, µs per call; tensor cores with an f32 cache include the per-layer f16 copy):

| shape | rows | online | tiled (f32) | tensor cores | tensor cores, f16 cache |
|---|---:|---:|---:|---:|---:|
| d128, 16 q / 8 kv | 64 | 90 | 35 | 13 | 11 |
| | 512 | 4,116 | 624 | 112 | 81 |
| | 2,048 | 61,944 | 7,183 | 705 | 664 |
| | 8,192 | | 105,444 | 9,300 | 8,936 |
| d128, 32 q / 8 kv | 512 | 8,207 | 1,078 | 155 | 126 |
| | 2,048 | 123,798 | 13,960 | 1,266 | 1,360 |
| | 8,192 | | 211,206 | 18,403 | 17,759 |
| d64, 32 q / 4 kv | 512 | 5,844 | 581 | 78 | 69 |
| | 2,048 | 88,534 | 8,408 | 602 | 648 |
| | 8,192 | | 122,346 | 9,661 | 9,672 |

From 512 rows up the tensor cores run 5.6-12.7x faster than the tiled kernel. At 8K rows
with 16 q heads that is 4 · 8192² · 128 · 16 / 2 = 275 GFLOP in 9.3 ms, ~30 TFLOPS in a
short burst. Below 64 fresh rows the online kernel stays (8 rows, group 2: 8.3 µs vs
9.8 µs), and the 64-row threshold also keeps short prompts from loading a module.

**Resumed prefills** (`attention_mma_crossover_timings_resumed`, µs per layer, 16 q /
8 kv, d128, 1,489 cached):

| rows | online | tiled | tensor cores | tensor cores, f16 cache |
|---:|---:|---:|---:|---:|
| 2 | 377 | 726 | 174 | 101 |
| 17 | 1,316 | 753 | 179 | 106 |
| 41 | 3,176 | 749 | 179 | 105 |
| 82 | 4,938 | 798 | 188 | 111 |

With so few rows, the grid is 8-24 blocks on 40 SMs, so each block walks the prefix
alone and the kernel is latency-bound. A split along keys could cut that further; it is
a follow-up.

**Whole prefill** (`REFLEX_PREFILL_PROFILE=1`, GPU time, the Phase A method:
prompts cut from this repository's docs to within 2% of each target. Base and new run 3
rounds each, alternating order, median):

| model | tokens | attention, base → new | prefill, base → new | speedup | attention share, new |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B (d128, group 2) | 507 | 19.2 → 3.4 ms | 67.5 → 51.2 ms | 1.32x | 7% |
| | 2,066 | 234 → 26.5 ms | 388 → 192 ms | 2.02x | 14% |
| | 8,112 | 3,423 → 360 ms | 3,929 → 984 ms | 3.99x | 37% |
| TinyLlama 1.1B (d64, group 8) | 517 | 15.7 → 2.3 ms | 113 → 106 ms | 1.07x | 2% |
| | 2,035 | 223 → 19.3 ms | 455 → 282 ms | 1.62x | 7% |
| | 8,070 | 3,267 → 309 ms | 4,036 → 1,301 ms | 3.10x | 24% |
| Mistral 7B (d128, group 4) | 518 | 49.3 → 6.3 ms | 616 → 578 ms | 1.07x | 1% |
| | 2,059 | 728 → 67 ms | 2,129 → 1,691 ms | 1.26x | 4% |
| | 8,031 | 8,009 → 998 ms | 13,631 → 7,024 ms | 1.94x | 14% |

Attention got 5.7-12.1x faster. That is above the design's floor of 5x everywhere, and
inside or above its expected range. Qwen3-0.6B and TinyLlama land in the expected
whole-prefill range. Mistral 7B lands below it (2K: 1.69 s against the expected
1.54-1.57 s), because the rest of its prefill is bigger than the Phase B numbers
implied: 1.62 s against ~1.47 s.

**Agent relay hop** (`scripts/agent_relay_bench.py stdio --pin-prefix`, Qwen3-0.6B, a
1,604-token pinned system prompt cut from the docs, 20 hops of 32 tokens, 3 rounds per
side alternating, p50):

| KV cache | first token, base → new | round trip, base → new |
|---|---:|---:|
| f32 | 38.7 → 20.1 ms | 240.5 → 222.5 ms |
| f16 | 36.1 → 15.3 ms | 218.9 → 198.7 ms |

llama-server's first token with its prompt cache was 12.3 ms on the earlier
~1,490-token relay. With the nightly relay bench's built-in short system prompt, the
hops stay below the tensor-core rule and don't change: 9.8 ms first token, 164.5 ms
round trip, both builds.

**Cold start** (unchanged, as designed):
- `reflex generate`, short prompt, n = 10 interleaved: p50 382.7 ms base, 383.1 ms
  new.
- `scripts/prove_it.sh`: total p50 350.1 ms base, 347.2 ms new.

**Agreement.**
- **Host reference** (`causal_mma_attention_matches_host_reference`, 31 shapes): worst
  relative L2 1.68e-4 against f64 on the f16-rounded inputs, and 4.41e-4 against f64
  on the raw f32 inputs. The shapes cover:
  - d64 and d128;
  - groups 1, 2, 3, 4, 6, 7, 8 and 12;
  - 2 to 1,000 rows, with the tile and block edges;
  - resumed prefills up to 1,500 cached positions;
  - windows 16, 64, 96, 513 and 5,000.

  The f32 and f16 caches gave bit-identical outputs on every shape.
- **Whole prefill, tensor cores vs the f32 tiled kernel** (f16 weights, first-token
  logits, 917-1,067 tokens): relative L2 between 4.1e-4 (Qwen3-1.7B) and 9.1e-4
  (Qwen3-0.6B), on Qwen3-0.6B/1.7B/4B, TinyLlama and Mistral 7B. The 8 greedy ids are
  identical on all five.
- **Greedy 32 tokens against llama.cpp `441c2309`** (`reflex check --weights f16`;
  llama-server matched = f32 KV, flash attention off, `LLAMA_NO_Q8=1`; stock =
  defaults):
  - The models were Qwen3-0.6B/1.7B/4B, TinyLlama, Mistral 7B and Qwen3.5-0.8B (d256,
    which doesn't take this kernel).
  - Each had a short prompt (35-48 tokens) and two long ones (763-890 and 1,755-2,898
    tokens).
  - **New Reflex gave the same ids as base Reflex on all 18 prompts.**
  - Against llama.cpp, the two builds differ in exactly the same places: 4 of 18
    against matched and 5 against stock, 9 of the 36 comparisons. Every one is a
    near-tie in llama.cpp's own top-2 (largest gap 0.053, Qwen3-1.7B at 2.5K tokens:
    0.406 vs 0.353).

**Invariants.**
- With `REFLEX_CUDA_ARCH=sm_75`, all 35 cubins the base build produces are
  byte-identical in the new build.
- `nvcc --resource-usage`, sm_75/80/86/89/90: no spills. d128 uses 165-168 registers
  and d64 uses 126-128.

**Not measured on the T4.** The sm_80+ path (one `m16n8k16` instead of two `m16n8k8`,
no `(128, 3)` launch bound) can't run on sm_75; it was measured on an A10G afterwards
(next section). Real Kolibri-1 (A100 80 GB only) wasn't run. Its window and group-12
shapes are covered by the host-reference test, and its d64 fixture by the nightly.

## Results on Ampere (A10G, 2026-12-26)

The first run of the sm_80+ code path. NVIDIA A10G (AWS g5.xlarge, sm_86, driver
595.91, CUDA 13.2), `REFLEX_CUDA_ARCH=sm_86` cubin, default f16 weights and f32 KV cache
unless noted. Base is the same master as on the T4 (#78), built from its own tree.

**Correctness: the k16 path is right.** Every check passed:
- **Host reference** (`causal_mma_attention_matches_host_reference`, the same 31
  shapes): worst relative L2 1.68e-4 against f64 on the f16-rounded inputs and 4.41e-4
  on the raw f32 inputs, the same figures as the T4's two-k8 path.
- **Whole prefill, tensor cores vs the f32 tiled kernel** (first-token logits):
  Qwen3-0.6B 1.02e-3 (917 tokens, d128; T4 9.1e-4), TinyLlama 6.0e-4 (1,067 tokens,
  d64), Mistral 7B 5.2e-4 (1,053 tokens, d128). All are inside the expected 5e-4 to
  1.5e-3 band and under the 3e-3 bar, and the 8 greedy ids are identical on all three.
- **Greedy 32 tokens, base vs new** (`reflex check --weights f16`, the T4 round's three
  prompts per model, 35 to ~2,900 tokens): identical on all 15 prompts across
  Qwen3-0.6B, 1.7B and 4B, TinyLlama and Mistral 7B. The llama.cpp comparison wasn't
  repeated: the llama-server binary on that box was built for a different host CPU.

**Invariants.**
- With `REFLEX_CUDA_ARCH=sm_86`, all 35 cubins the base build produces are
  byte-identical in the new build. The new build adds only `attention_mma_d64` and
  `attention_mma_d128`.
- `nvcc --resource-usage`, sm_80/86/89/90: no spills. d128 uses 165-166 registers and
  d64 126-127.

**Kernel times** (`attention_mma_crossover_timings`, µs per call, fresh prefill):

| shape | rows | online | tiled (f32) | tensor cores | tensor cores, f16 cache |
|---|---:|---:|---:|---:|---:|
| d128, 16 q / 8 kv | 64 | 50 | 33 | 14 | 11 |
| | 512 | 1,885 | 344 | 82 | 68 |
| | 2,048 | 28,417 | 2,591 | 480 | 426 |
| | 8,192 | | 33,727 | 5,170 | 4,916 |
| d128, 32 q / 8 kv | 512 | 3,706 | 462 | 110 | 96 |
| | 2,048 | 56,670 | 4,706 | 801 | 747 |
| | 8,192 | | 65,871 | 9,505 | 9,256 |
| d64, 32 q / 4 kv | 512 | 2,463 | 234 | 61 | 56 |
| | 2,048 | 39,583 | 2,514 | 426 | 411 |
| | 8,192 | | 36,500 | 5,046 | 4,994 |

From 512 rows up the tensor cores run 3.8-7.2x faster than the tiled kernel. That is
less than the T4's 5.6-12.7x because the A10G's f32 tiled kernel is itself 1.8-3.1x faster
than the T4's. The 8K, 16 q case is 275 GFLOP in 5.2 ms, ~53 TFLOPS. At 8 fresh rows the
online kernel is still faster (5.9 µs vs 10.6 µs), so the 64-row threshold holds.

**Resumed prefills** (`..._resumed`, µs per layer, 16 q / 8 kv, d128, 1,489 cached):

| rows | online | tiled | tensor cores | tensor cores, f16 cache |
|---:|---:|---:|---:|---:|
| 2 | 395 | 672 | 157 | 109 |
| 17 | 774 | 699 | 161 | 120 |
| 41 | 1,744 | 694 | 164 | 128 |
| 82 | 3,299 | 726 | 171 | 135 |

The resumed rule (tensor cores from 2 rows) holds on Ampere too. The narrowest case is
d64, 32 q / 4 kv at 2 rows: 122 µs against online's 147 µs.

**Whole prefill** (`REFLEX_PREFILL_PROFILE=1`, GPU time, the same prompts and method as
the T4 table):

| model | tokens | attention, base → new | prefill, base → new | speedup | attention share, new |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 507 | 10.1 → 2.3 ms | 34.4 → 26.5 ms | 1.30x | 9% |
| | 2,066 | 76.9 → 14.0 ms | 153.9 → 91.1 ms | 1.69x | 15% |
| | 8,112 | 927 → 139 ms | 1,184 → 395 ms | 3.00x | 35% |
| TinyLlama 1.1B | 517 | 6.2 → 1.5 ms | 43.9 → 39.2 ms | 1.12x | 4% |
| | 2,035 | 53.8 → 8.2 ms | 168.7 → 123.0 ms | 1.37x | 7% |
| | 8,070 | 779 → 106 ms | 1,194 → 521 ms | 2.29x | 20% |
| Mistral 7B | 518 | 16.2 → 3.1 ms | 194.9 → 181.7 ms | 1.07x | 2% |
| | 2,059 | 151 → 24.7 ms | 763 → 638 ms | 1.20x | 4% |
| | 8,031 | 2,051 → 296 ms | 4,303 → 2,562 ms | 1.68x | 12% |

Attention got 4.1-7.3x faster. The 5x floor set for the T4 isn't met at ~500 tokens
(4.1-5.2x), where attention is 2-9% of the prefill either way.

**Agent relay hop** (same setup as the T4: Qwen3-0.6B, 1,604-token pinned prefix, 20
hops of 32 tokens, 3 rounds per side alternating, p50):

| KV cache | first token, base → new | round trip, base → new |
|---|---:|---:|
| f32 | 29.1 → 13.2 ms | 163.7 → 148.4 ms |
| f16 | 28.0 → 10.8 ms | 152.3 → 135.2 ms |

**Cold start** (unchanged, as designed):
- `reflex generate`, short prompt, n = 10 interleaved: p50 393.8 ms base, 393.0 ms new.
- `scripts/prove_it.sh` (n = 5, `system1`): total p50 373.8 ms base, 372.5 ms new,
  against 451.4 ms in `bench/baseline-a10g.json`.

## Not in scope

- d256 and d512 (above), Gemma 4 and Granite dispatch, and MLA. (Granite was done
  later, on 2026-12-26.)
- A split along keys, unless the resumed measurement calls for it.
- `cp.async` double-buffering on sm_80+. Ampere can't be measured here.
- A persistent f16 shadow of an f32 cache. That would be a second KV cache: twice the
  memory, plus state to keep in sync.
- 8-bit activations, and decode attention.
