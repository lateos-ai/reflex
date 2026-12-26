# Design: tensor-core prefill straight from quantized weights

Status: 2026-10-23. Steps 1-5 are in and verified on an A10G and a T4 (see "Steps 3
and 4 results" and "Step 5"): Q4_K and Q6_K kernels (`gemm_q{4,6}k_mma_m{1..4}_kernel`,
plus the 128-row `gemm_q{4,6}k_mma_m8_kernel` from sm_80 up) with split-K, live for 2+
rows with QR and `--weights f16`. On the A10G, QR warm prefill now beats QR off at
every bucket, Mistral at 513 tokens included (186.6 vs 195.4 ms). On the T4 it wins up
to ~30 rows but loses from ~113 rows, and the 128-row tile didn't change that. So on
sm_75 a row cap (Q4_K above 384 rows, Q6_K above 256) still sends long prefills back
to the scratch path (see "Row cap"), and no T4 bucket is slower than before this work.
The numbers in "Where the gap comes from" are arithmetic on the published A10G
results, not a profile.

## The problem

With quantized-resident (QR) weights, now the default, warm prefill is slower than with
`REFLEX_QUANT_RESIDENT=0` at every bucket the bench reports (A10G, `--weights f16`, p50,
from [quantized-resident-weights.md](quantized-resident-weights.md#qr-as-the-default-2026-10-20)):

| model | QR on | QR off | gap |
|---|---|---|---|
| Qwen3-0.6B, 29 / 113 / 449 tokens | 11.3 / 14.4 / 32.9 ms | 7.4 / 9.9 / 28.2 ms | 3.9 / 4.5 / 4.7 ms |
| Qwen3-1.7B | 26.4 / 31.6 / 68.8 ms | 13.2 / 18.4 / 55.6 ms | 13.2 / 13.2 / 13.2 ms |
| TinyLlama-1.1B, 33 / 129 / 513 | 18.3 / 26.6 / 49.5 ms | 9.0 / 17.5 / 40.0 ms | 9.3 / 9.1 / 9.5 ms |
| Mistral-7B, 33 / 129 / 513 | 104.7 / 140.6 / 261.3 ms | 39.7 / 75.2 / 195.5 ms | 65.0 / 65.4 / 65.8 ms |

`system1`'s ~12-row scoring pass is slower too (Qwen3-0.6B 23.1 vs 19.3 ms), which is
why it is the one cold-start metric QR loses.

## Where the gap comes from

Two separate paths, with two separate causes.

**Above 16 rows (every bench bucket): the scratch round trip.** `Model::gemm` sends
anything above `quant_fused_max_rows()` (16) to `gemm_quant_scratch`: dequantize the
whole tensor to f16 in a scratch buffer, then `cublasGemmEx`. The GEMM is then the
same call the QR-off path makes, so the gap is the scratch traffic alone, and it should
be a constant per model, independent of row count. It is: 3.9-4.7 ms on Qwen3-0.6B,
13.2 ms on every 1.7B bucket, ~65 ms on every Mistral bucket. The size matches too: for
Mistral's ~7B matrix weights, the scratch writes ~14 GB of f16 and cuBLAS reads it back,
~28 GB more traffic than QR off, ~47 ms at the A10G's 600 GB/s before dequant-kernel
inefficiency. Qwen3-0.6B's ~0.44B matrix weights give ~1.8 GB, ~3 ms.

So the bench gap is not about GEMV versus tensor cores at all; the fix is to stop
materializing the f16 matrix.

**1-16 rows (`system1`, short prompts): CUDA-core FMAs.** `gemv_q4k_kernel` (and
`gemv_q8_0`) read the quantized bytes once per 8 rows but do every product as an f32
FMA, and lose to f16 cuBLAS above ~4 rows (the Q8_0 micro-benchmark in the QR doc:
137-175 vs 520-542 GB/s at 12 rows). Q6_K has no multi-row kernel and goes through the
scratch path from 2 rows up, so a Q4_K_M file's `attn_v`/`ffn_down` (Q6_K in half the
layers) pay the round trip even in `system1`.

## Proposal

One kernel family, `gemm_q_mma`: read raw GGUF blocks, dequantize in registers to f16,
multiply on tensor cores (`mma.sync`) against f16 activations, accumulate in f32, write
f32 `y`. It replaces both the scratch path and the fused GEMV for 2+ rows when
`--weights f16` (the default). Decode (1 row) keeps the `_r1` GEMVs, and `--weights
f32` keeps today's paths unchanged.

### Numerics: the same math as the scratch path

Every input to the MMA is a value today's scratch path already produces:

- **Weights.** Each element is dequantized with the expression the scratch kernels use
  (`d1 * (float)q - m1` in f32 for Q4_K, the same for Q6_K and Q8_0), then rounded with
  `__float2half_rn`. That is what `dequantize_q4k_coalesced_f16_kernel` writes, so the
  f16 weight values are bit-identical to the scratch buffer's. Marlin's `lop3`/`half2`
  dequant tricks round differently, so they're out: per-element f32 math is cheap next
  to the weight load.
- **Activations.** `x` is cast by the existing `cast_act_f16` kernel (round to nearest,
  saturate at ±65504, folds into `f16_act_stats`), as `gemm_ex_f16` does. One cast per
  input, shared by Q/K/V and by gate/up. Fusing it into the GEMM is a later
  optimization.
- **Accumulation.** f32 (`mma.sync ... .f32.f16.f16.f32`), like `CUBLAS_COMPUTE_32F`.

So above 16 rows the only change is summation order, the same class of difference
cuBLAS already has between GPUs. At 2-16 rows activations go from f32 to f16, which
does change numerics: those rows then match what the QR-off f16 path has always
computed. That is the "own numerics check" this needs (see Verification).

**Row independence.** A row's output should not depend on how many other rows are in the
batch, so the tile shape depends only on `(in_features, out_features)` and the GPU,
never on `rows`. The split-K factor was meant to follow the same rule; step 3 drops
that (see "Step 3: split-K"): it depends on the grid size, so row independence holds
between calls that get the same split count. Each output element then sums its products
in the same order whatever the batch, so a batched prefill gives the same bits as the
same rows run in smaller batches (decode still differs: it uses the f32-activation
GEMV).

**Determinism.** Split-K partial sums go to an f32 workspace `[splits, rows, out]` and
a fixed-order reduction kernel adds them; no float atomics, so repeated runs give the
same bits.

### Kernel shape

- **Operands.** A = activations (`[rows, K]` f16, row-major, so each 16-row m-tile is
  a ready `mma` A fragment through `ldmatrix`); B = weights, `[out, K]` row-major in the
  GGUF, which is exactly the column-major `K x n8` B fragment layout: each output row is
  contiguous along K.
- **Instruction.** `mma.sync.aligned.m16n8k16` on sm_80+; two `m16n8k8` on sm_75
  (Turing has no k16 shape). Same fragment register mapping otherwise.
- **Weight layout stays raw.** No repack at load: the decode GEMVs and the scratch
  kernels read the arena as GGUF bytes, and a second, repacked copy would undo QR's
  memory saving. A super-block is 256 elements of one output row, so a warp's
  `n8 x k256` tile is 8 super-blocks: each lane dequantizes the elements its B
  fragments need from a shared-memory copy. Q4_K's nibble order (`qs[32g + l]` holds
  elements `64g + l` and `64g + 32 + l`) puts a fragment's two consecutive K elements
  in adjacent bytes, so one 16-bit read gives a lane its pair.
- **Block tile.** `BN = 64` output rows x `BK = 256` (one super-block per row per
  stage), m-tiles 1-4 (16-64 rows) per block, 4 warps each owning 16 output rows (2
  `n8` tiles). Weight bytes come in through 16-byte loads, double-buffered in shared
  memory: `cp.async` on sm_80+, register staging on sm_75. Above 64 rows the grid adds
  a row dimension.
- **Grid fill.** Qwen3-0.6B's 1024-wide projections give only 16 `BN = 64` blocks for
  40 (T4) or 80 (A10G) SMs, so small `out_features` get split-K, chosen from
  `(K, N, SM count)` to reach ~2 blocks per SM.
- **Types.** One template over a per-type traits struct (`QmmaQ4K`, `QmmaQ6K`: block
  size, staging, scales, B fragment): Q4_K first, then Q6_K (needed for the bench gap
  to close on Q4_K_M files) and Q8_0 (Gemma 4). Each type's dequant expression is copied from its coalesced scratch
  kernel, which is the bit-exactness reference.

### Dispatch and fallbacks

In `Model::gemm`, for a `WeightData::Quant` weight with `weights_dtype == F16` and
`rows >= 2`: `gemm_q_mma` when the module loaded, else today's path. Today's paths stay
for `--weights f32`, for devices below sm_75, and behind `REFLEX_QUANT_MMA=0` for A/B
runs. An upper row limit sends long prefills back to the scratch path where cuBLAS
wins: on sm_75 only, per type (see "Row cap"). `REFLEX_QUANT_MMA_MAX_ROWS=<n>`
overrides it on any device, for tuning (0 or unset: the built-in rule). Above 64 rows
the host also picks the block tile, 64 or 128 rows (see "Step 5");
`REFLEX_QUANT_MMA_TILE=64|128` forces one.

### Build and module loading

- **PTX target.** The default portable-PTX build passes no `-arch`, and `mma.sync` /
  `ldmatrix` need PTX for `sm_75`+. `build.rs` gets a per-file minimum: a
  `// reflex-min-arch: 75` line in the `.cu` adds `-arch=compute_75` in PTX mode. In
  the fatbin and cubin modes, `#if __CUDA_ARCH__ >= 750` makes the sm_75-and-below
  images an empty stub that the Rust side never launches (it checks compute capability
  first).
- **Lazy or eager.** `system1`'s ~12-row pass would run this kernel on the cold path.
  A separate module loaded on the first 2+-row QR prefill keeps decode-only and
  1-row paths free of it, but in a PTX build without a warm driver cache, JIT
  compiling it costs ~200 ms (the tiled-attention modules' measurement), far more than
  the 4 ms it saves. Plan: separate lazy module (`gemm_q_mma.cu`); measure cold
  `system1` with a cubin build (where loading is ~ms) and a PTX build; in a PTX build
  without a JIT cache, keep using the fused GEMV for the first call if the
  measurement says so.

## Verification

Kernel-level (GPU tests, synthetic blocks, shapes from the decode table plus every
dense-model projection shape, rows {2, 5, 8, 12, 13, 16, 17, 29, 33, 64, 113, 449}):

1. **Weight bits.** A debug entry point writes the dequantized f16 tile instead of
   multiplying; it must be bit-identical to `dequantize_*_coalesced_f16_kernel`'s
   output for Q4_K, Q6_K and Q8_0.
2. **Against the scratch path.** Same f16 inputs through scratch + `cublasGemmEx`:
   relative L2 below 1e-5 (summation order only), max abs diff reported.
3. **Against f64.** A host f64 GEMM over the same f16-rounded inputs: the kernel's
   relative L2 error stays below `3e-9 * in_features` (at least 1e-6), with cuBLAS's
   printed beside it. Not "no worse than cuBLAS": at a few rows cuBLAS runs CUDA-core
   f32 FMAs, while `mma.sync` adds inside the tensor core at lower internal precision
   (A10G, 1024x136 at 2 rows: 1.5e-6 vs 1.8e-7), and the error grows about linearly
   with K. All of it is far below the f16 input rounding (~3e-4).
4. **Row independence.** Rows 0..r of a 113-row call are bit-identical to an r-row call
   on the same inputs.
5. **Determinism.** Two runs give identical bits, including split-K shapes.
6. **Saturation.** Activations beyond ±65504 give the same result as the scratch path
   (both saturate in the cast).

Model-level, both modes (QR default, `REFLEX_QUANT_MMA=0`), `--weights f16`:

7. **GPU suite** passes in both modes. Tests that pin today's 2-16-row fused-GEMV
   output (`quant_resident_tests`) will move: their reference for `--weights f16`
   becomes the scratch path, not the f32-activation GEMV.
8. **`reflex check`** against llama.cpp on every model in the QR-default run: 0
   token-id divergences, first-token checksum deltas reported against both today's QR
   and QR off. Expected: much closer to QR off than today (same weight and activation
   rounding, different order).
9. **`prefill_dense_batched_matches_sequential_prefill`** and the f16 tolerance
   (`F16_REL_L2_TOL`) tests hold.

Performance (T4 sm_75 and A10G sm_86, native cubin; PTX build for the cold-start
row): kernel micro-benchmark against scratch + cuBLAS and against f16 cuBLAS alone,
then `reflex bench` warm prefill on Qwen3-0.6B, 1.7B, TinyLlama and Mistral 7B, cold
`system1`/`generate` p50 n=10 in two interleaved rounds as before, and decode to show
it didn't move.

**Done means:** QR warm prefill at or below QR off at every bucket on both GPUs,
Qwen3-0.6B cold `system1` no slower than QR off, and 0 token-id divergences.

## Step 2 results (A10G, 2026-10-21)

g5.xlarge, driver 595.91, CUDA 13.2, `REFLEX_CUDA_ARCH=sm_86` cubin and the portable
PTX build (`-arch=compute_75` from the file's floor, so the two-k8 path, JIT'd for
sm_86). Not yet run on a T4.

**Tests 1, 2, 4, 5, 6 pass in both builds.** Test 3 failed as first written ("within
2x cuBLAS's error"); the bound was wrong, not the kernel (see item 3). Worst relative
L2 against the f64 product, kernel / cuBLAS: 5.4e-7 / 5.4e-7 at 256x40, 2.0e-6 /
1.7e-6 at 1024x1024, 5.5e-6 / 1.4e-6 at 3072x1024, 6.9e-6 / 3.5e-6 at 4096x4096.
Both builds give the same numbers. `quant_resident` tests pass (the Kolibri and
Qwen2.5 ones need fixtures that weren't on the box).

**Greedy tokens:** 32 generated tokens identical with MMA on, `REFLEX_QUANT_MMA=0`
and `REFLEX_QUANT_RESIDENT=0`, on Qwen3-0.6B and Mistral 7B.

**Kernel micro-benchmark** (`quant_mma_prefill_timings`, then Q4_K only, µs; mma / scratch +
cuBLAS / f16 cuBLAS alone). Go: the kernel beats today's QR path at every shape and
row count, and beats f16 cuBLAS at 12-64 rows on the wide shapes.

| shape | 12 rows | 29 rows | 113 rows | 449 rows |
|---|---|---|---|---|
| 1024x3072 | 12.5 / 56.3 / 23.8 | 16.1 / 54.4 / 25.2 | 37.0 / 65.9 / 33.1 | 84.0 / 142.7 / 104.9 |
| 3072x1024 | 23.5 / 55.1 / 26.9 | 33.2 / 56.8 / 27.5 | 54.4 / 66.1 / 33.0 | 127.0 / 139.6 / 104.6 |
| 4096x4096 | 32.3 / 289.5 / 85.1 | 44.6 / 254.1 / 86.3 | 121.1 / 268.8 / 102.3 | 412.0 / 544.8 / 381.2 |
| 4096x14336 | 90.2 / 763.1 / 264.9 | 104.3 / 836.7 / 267.2 | 326.4 / 883.2 / 313.8 | 1223.9 / 1619.7 / 1047.6 |
| 14336x4096 | 93.7 / 1029.5 / 264.7 | 137.9 / 843.5 / 267.6 | 401.0 / 878.6 / 309.2 | 1363.3 / 1753.3 / 1185.2 |

It loses to f16 cuBLAS on narrow outputs (`out_features` 1024: 16 blocks on 80 SMs)
from ~29 rows, and everywhere from ~113 rows: split-K and the larger-row tiles are
step 3.

**`reflex bench` warm prefill** (p50 ms, 5 warmup + 20 iters; MMA / today's QR /
QR off):

| model | short | medium | long |
|---|---|---|---|
| Qwen3-0.6B, 29 / 113 / 449 | **6.81** / 11.26 / 7.37 | 11.10 / 14.34 / **9.88** | **27.29** / 32.73 / 28.22 |
| Mistral 7B, 33 / 129 / 513 | **34.2** / 104.4 / 39.5 | 79.4 / 140.7 / **75.0** | 213.9 / 261.2 / **195.5** |

Mistral's 65 ms gap is gone at 33 tokens and down to 4-18 ms above it. What's left:
the Q6_K tensors (`attn_v`/`ffn_down` in half the layers of a Q4_K_M file) still take
the scratch path (step 4), and the larger-row tiles (step 3). Decode throughput
didn't move (Qwen3-0.6B 288 vs 291 tok/s, within run-to-run noise).

## Step 3: split-K (2026-10-22)

Done after step 4. Grid z splits each row's super-blocks into equal ranges (the last
one shorter, none empty); with more than one split, split z writes its partial sums
to a `[splits, rows, out]` f32 workspace and `gemm_q_mma_splitk_reduce_kernel` adds
them in split order. No atomics, so repeated runs give the same bits.

- **Split count from the grid, not from `(K, N)` alone.** A count fixed per shape, as
  first planned, would give Qwen3-0.6B's 1024-wide outputs ~10 splits on an A10G at
  every row count. At 449 rows that adds `splits * 8` bytes of workspace traffic per
  output element against `2K` flops, about as much time as the GEMM itself.
  `quant_mma_splits` instead looks at the whole grid (output blocks x row blocks):
  one split once it covers half the SMs, unless K is long (32+ super-blocks) and
  there are more than 16 rows; else `round(2 * SMs / blocks)`, at most `K / 512`
  (2+ super-blocks per split, so loads still overlap math). The first version split
  whenever the grid was under two blocks per SM; A10G timings showed a split costs
  ~1-4 µs (workspace round trip, reduce launch), which 64-block shapes with a short
  K (Mistral's q/o, 4096x4096) and anything at 16 rows or fewer don't earn back. So a row's bits match across batch sizes only while the split count
  matches. The cuBLAS paths (QR off and scratch) are no stricter: cuBLAS picks
  kernels by `m`.
- **Examples** (A10G, 80 SMs): Qwen3-0.6B `o_proj` (3072x1024) at 29 rows: 6 splits of
  2; Mistral `ffn_down` (14336x4096) at 29 rows: 3 splits of 19, at 12 rows: 1;
  4096x4096 at 29 rows: 1; any shape at 449 rows: 1. On a T4 (40 SMs) the 3072x1024
  case gets 4 splits of 3.
- **`REFLEX_QUANT_MMA_SPLITS=<n>`** forces the count (clamped to the super-block
  count), for tuning runs.
- **Tests.** `quant_mma_split_rule` (host only: examples, no empty split),
  `quant_mma_split_k_matches_unsplit` (forced 2, 3, 5 and one split per super-block
  against 1 split: relative L2 < 1e-5; tensor-core rounding gave 1.1e-6 at K = 1024), and `quant_mma_rows_independent_and_deterministic`
  now pins the count (1, 3, 5) for the row-independence part and checks repeat
  determinism with the picked count. `quant_mma_prefill_timings` prints the
  unsplit time and the split count next to the split one, to tune the rule.
- Larger row tiles (above 64 rows per block) are not done; see "What's left".

## Step 4: Q6_K (2026-10-22)

Done first, then step 3. In a Q4_K_M file `attn_v` and `ffn_down` are Q6_K in about half
the layers, and they still took the scratch path: at 33 rows on the A10G, a
14336x4096 Q4_K weight costs ~840 µs through scratch against ~270 µs for f16 cuBLAS,
and Mistral has 16 such `ffn_down`s. That is most likely the bulk of the 4-18 ms
Mistral still trails QR off by (an estimate, not a profile).

- **Same kernel.** `gemm_q_mma_impl<Q, MT>` is the step-2 kernel with the per-type
  parts moved into a traits struct; the Q4_K kernels do the same math in the same
  order as before.
- **Staging an unaligned row.** A Q6_K block is 210 bytes, so rows and blocks are only
  2-byte aligned (arena offsets are 256-aligned). Each weight row stages the 14 aligned
  16-byte chunks that cover its block and reads the block at the address's offset in
  the first one (0-14, even). 14 chunks always cover it, and each of them holds at
  least one of the block's bytes, so no load touches a 16-byte granule outside the
  tensor. Rows are staged 240 bytes apart (60 words) so the 8 rows a warp reads at
  once sit on 8 different banks. With 64 m rows, shared memory is exactly 48 KB
  (33 KB activations + 15 KB weights).
- **Dequant.** One scale per k16 step (`scales[8n + s%2 + 2r]`), `d * (float)sc`
  computed once per step and `* (float)q` per element, the coalesced kernel's
  expression and order, rounded with `__float2half_rn`. The fragment-to-element
  mapping was checked against the coalesced kernel's indexing for all 256 elements
  on the host.
- **Registers.** No spills; the 4-tile kernel uses 255 registers on sm_75 and sm_86
  (Q4_K: 247/251).
- **Tests.** `quant_mma_tests.rs` now runs tests 1-6 and the micro-benchmark for both
  types (`quant_mma_dequant_bit_exact`, `quant_mma_matches_f16_gemm`,
  `quant_mma_rows_independent_and_deterministic`, `quant_mma_saturates_like_scratch`,
  `quant_mma_prefill_timings`), on synthetic Q6_K blocks with signed scales and a `d`
  that is sometimes zero or negative.

## Steps 3 and 4 results (A10G and T4, 2026-10-22)

g5.xlarge (A10G, sm_86) and g4dn.xlarge (T4, sm_75), driver 595.91, CUDA 13.2; each
with its native cubin and the portable PTX build.

**Kernel tests 1-6 pass for Q4_K and Q6_K** in all four builds (the split-K test after
its bound was fixed, above). Worst relative L2 against the f64 product, kernel /
cuBLAS: A10G 2.2e-6 / 3.2e-6 at 4096x4096 (both types); T4 6.4e-6 / 3.3e-6 (Q4_K) and
6.0e-6 / 3.1e-6 (Q6_K) at 4096x4096, under the `3e-9 * K` bound. Model tests:
`quant_resident_*` and `prefill_dense_batched_matches_sequential_prefill` pass on
Qwen3-0.6B and Mistral 7B, except tests whose fixtures weren't on the box (Kolibri,
Qwen2.5) and Mistral's `quant_resident_generate_matches_f32`, whose f32 reference
load (~29 GB) doesn't fit either GPU.

**Greedy tokens:** 32 generated tokens identical with MMA (picked splits), forced 1
split, `REFLEX_QUANT_MMA=0` and `REFLEX_QUANT_RESIDENT=0`, on Qwen3-0.6B and Mistral
7B, on both GPUs.

**Kernel micro-benchmark** (`quant_mma_prefill_timings`, µs, tuned split rule; MMA /
QR before this work / f16 cuBLAS alone):

| GPU, shape | 12 rows | 29 rows | 113 rows | 449 rows |
|---|---|---|---|---|
| A10G Q4_K 3072x1024 (6/6/4/1 splits) | 14.9 / 55.2 / 27.1 | 19.1 / 56.2 / 27.3 | 34.8 / 67.1 / 33.0 | 129 / 141 / 105 |
| A10G Q6_K 14336x4096 (1/3/1/1) | 128 / 690 / 264 | 164 / 691 / 268 | 425 / 728 / 309 | 1438 / 1616 / 1194 |
| A10G Q4_K 4096x14336 | 90.5 / 763 / 265 | 105 / 837 / 267 | 332 / 883 / 314 | 1234 / 1616 / 1049 |
| T4 Q4_K 3072x1024 (4/4/1/1) | 31.6 / 269 / 38.8 | 28.8 / 138 / 40.3 | 62.4 / 172 / 73.0 | 252 / 266 / 162 |
| T4 Q4_K 4096x14336 | 208 / 3126 / 513 | 277 / 2673 / 609 | 1096 / 2734 / 672 | 4456 / 4114 / 2403 |
| T4 Q6_K 14336x4096 | 305 / 1982 / 551 | 430 / 2086 / 634 | 1424 / 2161 / 720 | 5341 / 3914 / 2883 |

Split-K alone (same build, forced 1 split vs picked): A10G 3072x1024 Q4_K at 29 rows
33.4 -> 19.1 µs, 4096x1024 42.5 -> 21.1 µs, Mistral `ffn_down` Q6_K at 33 rows
201.7 -> 182.5 µs.

**`reflex bench` warm prefill** (p50 ms, 5 warmup + 20 iters, MMA and QR off each run
twice, interleaved; MMA / QR before this work / QR off):

| GPU, model | short | medium | long |
|---|---|---|---|
| A10G Qwen3-0.6B, 29 / 113 / 449 | **5.65** / 11.25 / 7.41 | **9.92** / 14.42 / 9.93 | **27.3** / 32.9 / 28.5 |
| A10G Mistral 7B, 33 / 129 / 513 | **23.9** / 105.1 / 39.5 | **73.7** / 140.3 / 75.1 | 213.5 / 261.8 / **195.8** |
| T4 Qwen3-0.6B, 29 / 113 / 449 | **8.43** / 23.5 / 11.04 | **16.6** / 30.2 / 17.0 | 65.8 / 69.8 / **56.5** |
| T4 Mistral 7B, 33 / 129 / 513 | **64.7** / 301 / 85.8 | 215 / 361 / **152** | 711 / 646 / **433** |

(A10G numbers are from the rerun with the tuned split rule; the first run, with the
original rule, gave 5.80 / 9.87 / 27.2 and 24.1 / 72.7 / 213.4.) Decode didn't move
(Qwen3-0.6B A10G 290 vs 291 tok/s). Cold `system1` (Qwen3-0.6B, n=10 interleaved):
A10G prompt eval 6.3 ms with MMA vs 19.1 ms with QR off; T4 7.5 vs 7.8 ms, process
start to result p50 408 vs 411 ms.

**What's left.** The kernel is compute-bound at large row counts, worst on Turing,
which has no k16 MMA. Each weight is dequantized once per 64-row block, so a 449-row
prefill dequantizes every weight 8 times, and Q6_K costs more per weight than Q4_K
(two byte reads, shifts, a sign offset). On the T4 at 449 rows the Q6_K kernel is
slower than the old scratch path on every shape, and so is Q4_K on 4096x14336; that
is why T4 Mistral at 513 tokens went from 646 to 711 ms. Next, in order:

1. **Row cap on sm_75**: done, see "Row cap".
2. **Larger m tiles**: done for sm_80+, see "Step 5". It closed the A10G 513-token
   gap. On the T4 the 128-row tile ran no faster than the 64-row one, so the T4 gaps
   from 113 rows up and the row cap stay.
3. **Turing.** Still open. On a T4 at 113 rows the kernel takes ~1.6x f16 cuBLAS's time
   on Mistral's FFN shapes, and halving its dequantization didn't help, so dequant isn't
   what limits it there. Not profiled yet. Candidates: more warps per block (the kernel
   runs one 4-warp block per SM on sm_75), or dequantizing once per block into shared
   memory so the warps can share a B tile.
4. **Q8_0 (Gemma 4)** still takes the fused-GEMV / scratch path.

## Row cap (sm_75, 2026-10-22)

`quant_mma_max_rows(ty, compute capability, override)`: on sm_75, a GEMM of more than
384 rows on a Q4_K weight, or more than 256 on a Q6_K one, gets `None` from
`gemm_quant_mma`, and `Model::gemm` takes the scratch path as before this work. No cap
from sm_80 up. The compute capability is read once into `QuantMmaKernels`.
`REFLEX_QUANT_MMA_MAX_ROWS=<n>` sets the cap on any device (0 or unset: the rule).
Host test `quant_mma_row_cap_rule`; the kernel tests run with the cap off, so they
still cover every row count.

**Sweep** (T4, sm_75 cubin, `quant_mma_row_crossover`: kernel time / scratch-path
time, bold where the kernel loses):

| type, shape | 113 | 160 | 192 | 256 | 320 | 384 | 449 | 513 |
|---|---|---|---|---|---|---|---|---|
| Q4_K 1024x2048 | 0.37 | 0.48 | 0.50 | 0.61 | 0.63 | 0.61 | 0.84 | 0.89 |
| Q4_K 1024x1024 | 0.44 | 0.59 | 0.62 | 0.63 | 0.62 | 0.78 | 0.90 | 0.93 |
| Q4_K 1024x3072 | 0.39 | 0.48 | 0.50 | 0.53 | 0.65 | 0.75 | 0.74 | 0.86 |
| Q4_K 3072x1024 | 0.43 | 0.57 | 0.62 | 0.64 | 0.65 | 0.83 | 0.94 | **1.06** |
| Q4_K 4096x4096 | 0.36 | 0.40 | 0.47 | 0.52 | 0.63 | 0.80 | 0.80 | 0.92 |
| Q4_K 4096x1024 | 0.44 | 0.64 | 0.68 | 0.71 | 0.69 | 0.86 | 0.99 | **1.04** |
| Q4_K 4096x14336 | 0.26 | 0.43 | 0.48 | 0.67 | 0.74 | 0.88 | **1.06** | **1.05** |
| Q4_K 14336x4096 | 0.31 | 0.44 | 0.48 | 0.58 | 0.70 | 0.85 | 0.97 | **1.06** |
| Q6_K 1024x2048 | 0.68 | 0.82 | 0.86 | **1.11** | **1.01** | **1.02** | **1.28** | **1.39** |
| Q6_K 1024x1024 | 0.61 | 0.85 | 0.89 | 0.89 | 0.93 | **1.09** | **1.32** | **1.32** |
| Q6_K 1024x3072 | 0.65 | 0.77 | 0.81 | 0.85 | **1.02** | **1.29** | **1.14** | **1.33** |
| Q6_K 3072x1024 | 0.61 | 0.88 | 0.95 | 0.92 | 0.93 | **1.21** | **1.37** | **1.42** |
| Q6_K 4096x4096 | 0.59 | 0.63 | 0.73 | 0.81 | 0.99 | **1.20** | **1.24** | **1.39** |
| Q6_K 4096x1024 | 0.71 | 0.99 | 0.99 | 0.96 | 0.98 | **1.24** | **1.40** | **1.48** |
| Q6_K 4096x14336 | 0.44 | 0.74 | 0.78 | **1.02** | **1.06** | **1.24** | **1.48** | **1.45** |
| Q6_K 14336x4096 | 0.50 | 0.74 | 0.74 | 0.88 | **1.04** | **1.22** | **1.36** | **1.46** |

Q4_K wins on every shape through 384 rows and loses on Mistral's FFN from 449. Q6_K
wins on every shape through 192 rows and in total at 256 (6.8 vs 7.3 ms over the eight
shapes); it loses in total from 320. The small Qwen3-0.6B Q4_K shapes keep winning
at 449, but not cleanly at 513 (3072x1024 loses), so the rule is one constant per
type, not scaled by weight size. Step 5's 128-row tile didn't move these crossovers on
the T4 (see "Step 5"), so the caps are unchanged.

**Model level** (`reflex bench` warm prefill p50 ms, cap set through the env var, two
interleaved rounds, ranges over both): every cap from 256 to 384 gives the same
buckets, since they are all at or below 129 rows or at or above 449. A cap of 128 is
too low: Mistral at 129 tokens goes from 214 to 357 ms.

| T4 | Qwen3-0.6B 29 / 113 / 449 | Mistral 7B 33 / 129 / 513 |
|---|---|---|
| no cap | 8.34-8.44 / 16.4-16.7 / 64.9-65.9 | 63.2-64.2 / 213-215 / 706-708 |
| cap 256 or 384 | 8.37-8.47 / 16.6-16.7 / 68.8-69.3 | 64.1-64.5 / 214-216 / 638-644 |
| QR before (`REFLEX_QUANT_MMA=0`) | 23.3 / 30.0 / 69.2-69.3 | 298 / 357-358 / 640-644 |
| QR off | 11.0 / 16.9 / 55.9-56.1 | 85.4-85.6 / 151-152 / 431-432 |

The cap costs Qwen3-0.6B ~4 ms at 449 tokens (its Q4_K layers would still win there)
and gives Mistral back ~65 ms at 513. Larger m tiles are the fix for both.

**Verification with the final rule** (T4, sm_75 cubin): kernel tests 1-6 pass for both
types; `quant_resident_*` on Qwen3-0.6B, and `quant_resident_gemv_matches_f32` and
`prefill_dense_batched_matches_sequential_prefill` on Mistral, pass (the Kolibri and
Qwen2.5 tests fail for want of their fixtures, as before); host tests pass. 32 greedy
tokens are identical in all four modes (MMA, forced 1 split, `REFLEX_QUANT_MMA=0`,
`REFLEX_QUANT_RESIDENT=0`) on both models, for the short prompt and a ~420-token one
that crosses both caps. Bench, two interleaved rounds:

| T4 | Qwen3-0.6B 29 / 113 / 449 | Mistral 7B 33 / 129 / 513 |
|---|---|---|
| MMA, capped | **8.40** / **16.6** / 68.7, **8.45** / **16.7** / 68.9 | **64.1** / 214 / 636, **64.2** / 216 / 646 |
| QR off | 10.9 / 16.8 / **55.5**, 11.0 / 16.8 / **56.0** | 85.5 / **151** / **432**, 85.5 / **151** / **432** |
| QR before (`REFLEX_QUANT_MMA=0`, once) | 23.3 / 30.1 / 69.2 | 298 / 359 / 645 |

Every T4 bucket is now at or below its pre-MMA number; the long ones match it, since
they take the same path. Decode didn't move (Qwen3-0.6B 204 tok/s, Mistral 31.1).

**A10G check** (sm_86 cubin, same script): no cap there, as intended
(`quant_mma_row_crossover` takes the kernel at every row count). The same tests pass
(and the same fixture-less ones fail), greedy tokens are identical in all four modes on
both prompts, and the bench didn't move: MMA Qwen3-0.6B 5.63 / 9.89 / 27.1 ms and
Mistral 23.8 / 73.6 / 213-215 ms, against 5.65 / 9.92 / 27.3 and 23.9 / 73.7 / 213.5
in "Steps 3 and 4 results".

**Against llama.cpp** (T4, sm_75 cubin of github/master 9884f89; llama.cpp `22bdcc4` through a
small greedy-ids tool, EOS-only stopping): `reflex check --weights f16 --max-tokens 32` on
Qwen3-0.6B and Mistral 7B, for a short prompt (22 / 24 tokens) and a long one (528 / 573
tokens, past both caps), in four modes: MMA (capped), `REFLEX_QUANT_MMA_MAX_ROWS=100000`,
`REFLEX_QUANT_MMA=0` and `REFLEX_QUANT_RESIDENT=0`. All four modes give the same 32 tokens in
every case, and 12 of the 16 runs match stock llama.cpp exactly. The other four are Qwen3-0.6B's
long prompt, where all four modes fork from stock llama.cpp at token 2. The top-2 gap there is
0.022, and llama.cpp disagrees with itself: with flash attention off and an f32 KV cache it picks
Reflex's token, then matches all four modes 32/32. QR off forks at the same token, so the MMA
path isn't the cause. First-token top logits are within 0.12 of stock llama.cpp in every mode,
close to how much they move between llama.cpp's own two configurations (up to 0.16). At 528
and 573 rows the uncapped run gives the same bits as `REFLEX_QUANT_MMA=0`, but the MMA kernel
does run there: a traced build showed every GEMM taking it, and forcing 2 splits changes the
logits. With one split it apparently sums in the same order as the cuBLAS kernel the scratch
path picks at those sizes.


## Step 5: the 128-row tile (2026-10-23)

`gemm_q{4,6}k_mma_m8_kernel` carries 128 input rows per block (MT = 8) instead of 64,
with the same four warps, fragments, k-step order and per-element math as the 64-row
tile. Each lane's B fragment now feeds 8 m16 tiles instead of 4, so a 449-row prefill
dequantizes each weight 4 times instead of 8. Each output element still gets the same
products added in the same order, so for the same split count the two tiles give the
same bits (`quant_mma_wide_tile_matches_narrow` checks it at 65-513 rows, unsplit and
with 3 splits, for both types).

- **Layout.** A whole super-block of activations for 128 rows is 64 KB, which leaves no
  room for a second buffer. So activations come in 32-K slices (8 KB), double-buffered,
  rows unpadded and XOR-swizzled so `ldmatrix` reads are conflict-free. The next
  super-block's weight bytes arrive an eighth per slice, into a second weight buffer.
  sm_80+ copies with `cp.async`; sm_75 stages through registers during the slice's math.
  That's 34.8 KB (Q4_K) or 47.1 KB (Q6_K) of dynamic shared memory, under the 48 KB
  default, so no opt-in attribute.
- **What didn't work.**
  - 64-K slices (51-63 KB, with the opt-in attribute) fit one block per SM on an A10G
    and ran 20-30% slower than the 64-row tile.
  - A partly unrolled slice loop (fewer registers) was 15-40% slower than the full
    unroll, because byte offsets and nibble choice stop being constants.
  - `__launch_bounds__(128, 1)` made ptxas spill on sm_80+. The kernel uses it only on
    sm_75, where it avoids a spill.
- **Shared with the 64-row tile.** The f16 weights are the same bit for bit
  (`quant_mma_dequant_bit_exact`); four changes apply to both tiles:
  - Integer-to-float goes through the exponent trick instead of an I2F.
  - sm_80+ converts each weight pair with one `cvt.rn.f16x2.f32`.
  - Quant bytes are read as 16-bit words.
  - A fragments come in through `ldmatrix`.

  On sm_75 the two k8 halves of a step are now interleaved across the two n8 tiles; that
  made no measurable difference.
- **Registers** (CUDA 13.2, `-Xptxas -v`): no spills on sm_75, 80, 86, 89 or 90, or in
  the compute_75 PTX JIT'd for sm_75 and sm_86. The 128-row kernels use 245 / 252
  registers (Q4_K / Q6_K) on sm_75, 182 / 185 on sm_80, 182 / 184 on sm_86 and sm_89,
  and 178 / 179 on sm_90.
- **Dispatch** (`quant_mma_block_rows`). Above 64 rows, from sm_80 up, the 128-row tile
  runs when two conditions hold:
  1. Its grid covers half the SMs. Otherwise a 1024-wide output at 113 rows gets 16
     blocks on 80 SMs: 22.7 µs against 18.0 for the 64-row tile.
  2. Its last block isn't mostly padding: 2 ceil(rows / 128) = ceil(rows / 64), or at
     least eight 64-row blocks. At 129-192 or 257-320 rows the extra block costs a full
     dequantization for a few rows. Without this rule Mistral at 129 tokens went from
     73.6 ms to 78.0.

  Otherwise it's the 64-row tile, and always on sm_75. `REFLEX_QUANT_MMA_TILE=64|128`
  forces one tile on any device, for A/B runs.

**Kernel timings** (A10G, sm_86 cubin, `quant_mma_prefill_timings`, µs; picked tile /
64-row tile / f16 cuBLAS on pre-dequantized weights). At 513 rows the kernel beats f16
cuBLAS on all five shapes; at 449 it's within 7% of it:

| shape | 113 rows | 449 rows | 513 rows |
|---|---|---|---|
| Q4_K 4096x14336 | 278 / 322 / 314 | 1049 / 1211 / 1048 | 1229 / 1378 / 1298 |
| Q4_K 14336x4096 | 347 / 400 / 309 | 1269 / 1345 / 1184 | 1289 / 1528 / 1316 |
| Q6_K 4096x14336 | 288 / 346 / 317 | 1084 / 1313 / 1046 | 1287 / 1497 / 1317 |
| Q4_K 4096x4096 | 109 / 120 / 102 | 395 / 406 / 381 | 397 / 457 / 451 |
| Q4_K 1024x3072 | 34.1 / 35.8 / 33.3 | 101 / 102 / 105 | 105 / 114 / 131 |

**On the T4 it doesn't pay** (sm_75 cubin, `quant_mma_row_crossover`, µs; 128-row tile /
64-row tile / scratch path):

| shape | 113 rows | 256 rows | 449 rows | 513 rows |
|---|---|---|---|---|
| Q4_K 4096x14336 | 853 / 888 / 2816 | 2141 / 2129 / 3130 | 4201 / 4212 / 4087 | 4895 / 4777 / 4625 |
| Q4_K 1024x3072 | 99.4 / 68.4 / 168 | 152 / 111 / 208 | 266 / 220 / 293 | 317 / 243 / 289 |
| Q6_K 14336x4096 | 1057 / 1223 / 2200 | 2616 / 2450 / 3086 | 4490 / 4912 / 3921 | 5264 / 5573 / 4141 |

Within ±10% of the 64-row tile on Mistral's shapes, slower on Qwen3-0.6B's, and the
crossovers with the scratch path don't move. Both tiles run one 4-warp block per SM on
a T4. Since halving the dequantization didn't help, dequant isn't what limits the kernel
on Turing (not profiled). So sm_75 keeps the 64-row tile and the row cap.

**Correctness** (A10G and T4, native cubin; kernel tests also on the portable PTX
build). Kernel tests 1-6 pass for both types, plus the new tile test, with the same
worst-case errors as before. Also passing: the `quant_resident_*` tests,
`prefill_dense_batched_matches_sequential_prefill` on Qwen3-0.6B and Mistral 7B, and
the host tests. Greedy tokens (32) are identical in six modes on both models, for a
short prompt and a ~560-token one: picked tile, `REFLEX_QUANT_MMA_TILE=64`,
`REFLEX_QUANT_MMA_TILE=128`, forced 1 split, `REFLEX_QUANT_MMA=0` and
`REFLEX_QUANT_RESIDENT=0`. In the GPU nightly suite in QR-default mode (A10G: 133
passed, 4 skipped for missing models) the one failure,
`kolibri1_quant_resident_generate_matches_dequantized`, predates this step. It fails the
same way on the previous master: the 12th greedy token on the random tiny Kolibri
fixture differs between the MMA path and the dequantized path, and the test passes with
`REFLEX_QUANT_MMA=0`. Earlier runs skipped it because the fixture wasn't on the box.

**`reflex bench` warm prefill** (p50 ms, 5 warmup + 20 iterations, two interleaved
rounds, ranges over both):

| A10G | Qwen3-0.6B 29 / 113 / 449 | Mistral 7B 33 / 129 / 513 |
|---|---|---|
| step 5 | **5.54-5.56** / **9.63-9.66** / **25.8** | **23.0** / **71.5-71.6** / **186.5-186.6** |
| before (master) | 5.63-5.64 / 9.86-9.89 / 27.0-27.1 | 23.8 / 73.5-73.6 / 214.0-214.6 |
| QR off | 7.38 / 9.89 / 28.2 | 39.5 / 75.0 / 195.4 |

| T4 | Qwen3-0.6B 29 / 113 / 449 | Mistral 7B 33 / 129 / 513 |
|---|---|---|
| step 5 | **8.02-8.10** / **16.4-16.5** / 68.6-69.0 | **60.5** / 203.5-203.7 / 622.6-623.3 |
| before (master) | 8.43-8.45 / 16.7 / 68.7-69.0 | 63.2-63.5 / 209.8-210.2 / 622.9-623.0 |
| QR off | 11.0 / 16.8-16.9 / **55.7-55.8** | 84.8-84.9 / **148.1-148.6** / **414-416** |

The T4 still runs the 64-row tile; its 1-5% gains at the short and medium buckets come
from the shared dequant and `ldmatrix` changes. Its long buckets take the scratch path,
as before (row cap).

Decode didn't move (29/33-token bucket, tok/s, step 5 against master: A10G Qwen3-0.6B
289-291 vs 291-292, Mistral 66.0 vs 66.0; T4 Qwen3-0.6B 203-204 vs 203-204, Mistral
31.7-31.8 vs 31.8).

## Step 6: last-block tiles and two blocks per T4 SM (2026-12-26)

Found while profiling Nemotron-3.5-Decision-8B's warm reads on a T4
([nemotron-decision.md](nemotron-decision.md#warm-latency-2026-12-26)). Both changes
are bit-identical.
- **Last row block.** A GEMM whose rows aren't a multiple of the block's 16·MT ran
  MMAs on padding in its last row block: 139 rows are three 64-row blocks, and the
  third did four m16 tiles for 11 rows. `gemm_q_mma_entry` now runs each block with
  the instantiation that has just enough tiles (`live`, as the wide tile already
  computed), chosen once per block. A branch per tile inside the k loop instead was
  20% slower on the T4.
- **Half-stage activations below sm_80.** The 64-row narrow tile staged a whole
  super-block of activations (64 × 264 halves, 33.8 KB) next to the weight rows, 43 KB
  for Q4_K, so a T4 SM (64 KB of shared memory) ran one 4-warp block and its
  dequantization and MMAs barely overlapped. Below sm_80 the activations now come in
  two halves of 128 columns (26.6 KB a block, two per SM), in the same k order.
  sm_80+ keeps the whole-super-block stage (not re-measured there). Q6_K, at 32.8 KB,
  still runs one block per SM. A quarter stage, which would fit two Q6_K blocks or
  three Q4_K ones, was no faster.

T4, Nemotron-3.5-Decision-8B Q4_K_M, one warm read (`reflex stdio`, p50 of 10, two
interleaved rounds):

| rows | before | last-block tiles | + half stages |
|---|---|---|---|
| 139 | 222-229 ms | 207-210 ms | 185-190 ms (with readout pruning) |
| 150/155/160 (three reads) | 693-707 ms | 666-674 ms | 600-609 ms (with readout pruning) |

The sm_75 row caps (384 for Q4_K, 256 for Q6_K) were swept with the old kernel and not
re-swept.

## Order of work

1. `build.rs` per-file minimum arch; empty kernel module that loads lazily; dispatch
   behind `REFLEX_QUANT_MMA`. No behavior change yet.
2. Q4_K kernel, 16-64 rows, no split-K; tests 1-6. First T4/A10G micro-benchmark:
   this is the go/no-go point. If a straightforward kernel can't beat scratch + cuBLAS
   at 29 rows, stop and reassess before polishing.
3. Split-K and the >64-row grid; row cap tuned.
4. Q6_K, then Q8_0 (Gemma 4).
5. Model-level verification and benchmarks; update
   [quantized-resident-weights.md](quantized-resident-weights.md) and
   [decode-speed.md](decode-speed.md)'s "What's left".

Out of scope: MoE/Kolibri expert GEMMs (`gemv_expert`, grouped prefill), MLA per-head
GEMMs, `--weights f32`, and fusing the activation cast.
