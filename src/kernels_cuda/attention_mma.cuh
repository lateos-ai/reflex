// Causal prefill attention on tensor cores, for dense, MoE and Kolibri-1 models.
// It is the causal version of attention_mma_bidir.cu, with the same numerics:
//   - Q, K, V and P in f16 (round to nearest, saturating at +-65504);
//   - QK^T and PV accumulated in f32 by `mma.sync`;
//   - softmax in f32 (`expf`, online max and sum).
// Used instead of the f32 tiled kernel (attention_tiled.cuh) when the model's weights
// are f16 (the default): its activations are then rounded to f16 for every matmul
// anyway. Design, numerics and results: docs/design/causal-mma-attention.md.
//
// Each .cu file that includes this header instantiates one head dim, so a PTX build
// JIT-compiles only its model's module:
//   attention_mma_d64.cu   D 64 (Qwen2.5-0.5B, TinyLlama)
//   attention_mma_d128.cu  D 128 (Qwen3, Llama, Mistral, most Qwen2.5, MoE, Kolibri-1)
// The mma/ldmatrix helpers are copies of attention_mma_bidir.cu's under a `cmma_`
// prefix: sharing them would put that module's cubin at risk for no gain.
//
// Layout and masking are attention_tiled.cuh's:
//   - q is [rows, num_q_heads, D] f32;
//   - K/V position p of KV head h is at p * kv_stride + h * D, in f16 (an f16 cache,
//     or the copy attn_mma_causal_d<D>_kv_to_f16_kernel makes of an f32 one);
//   - dst is [rows, num_q_heads, D] f32.
// Query row r is at position start_pos + r and sees key j iff j <= start_pos + r and
// (window == 0 or start_pos + r - j < window). K/V must hold positions
// 0 .. start_pos + rows.
//
// Block: NW warps, M = 16 * NW query vectors that share one KV head, packed as in
// attention_tiled.cuh. Query vector mi is row r0 + mi / heads_per_block and head
// head0 + mi % heads_per_block; slots past `used` or past `rows` are padding. Warp w
// owns query vectors 16w..16w+15 (one m16 tile) and keeps their Q fragments in
// registers for the whole kernel. Heaviest (latest) row tiles go first.
//
// A block's KV tiles come in three runs:
//   [tile_lo, w_end)     masked: the lower edge of a sliding window
//   [w_end, d_start)     unmasked: every key visible to every row of the block
//   [d_start, tile_hi)   masked: the causal diagonal
// Tiles above the diagonal, or wholly below every row's window, are never visited.
// The masked tiles are a separate instantiation (MASK), not a branch inside the MMA
// loop.
//
// Grid: (ceil(rows / rows_per_block), num_kv_heads * group / heads_per_block), block
// 32 * NW threads, no dynamic shared memory.
//
// Fragments (PTX ISA, mma m16n8k16 .f16, g = lane / 4, t = lane % 4):
//   A: a0 = (g, 2t..2t+1), a1 = (g+8, 2t..), a2 = (g, 2t+8..), a3 = (g+8, 2t+8..)
//   B: b0 = (k 2t..2t+1, n g), b1 = (k 2t+8..2t+9, n g)
//   C: c0,c1 = (g, 2t..2t+1), c2,c3 = (g+8, 2t..2t+1)
// sm_75 has no k16 shape, so it runs two m16n8k8 (a0,a1,b0 then a2,a3,b1).

#pragma once
#include <cuda_fp16.h>
#include <cstring>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define CMMA_ENABLED 1
#else
#define CMMA_ENABLED 0
#endif

// Must match `MmaCausalParams` in src/model/attention_mma_causal.rs field for field.
struct MmaCausalParams {
    unsigned int rows;         // query rows
    unsigned int start_pos;    // cached positions before row 0
    unsigned int num_q_heads;
    unsigned int group_size;   // query heads per KV head
    unsigned int kv_stride;    // elements between positions in K/V (num_kv_heads * D)
    unsigned int window;       // 0 = no sliding window
    float scale;               // 1 / sqrt(D), applied to the f32 scores
};

// f32 -> f16 round to nearest even, saturating at +-65504 (kv_to_f16 and
// cast_act_f16_kernel's expression).
__device__ __forceinline__ __half cmma_h(float x) {
    return __float2half_rn(fabsf(x) > 65504.0f ? copysignf(65504.0f, x) : x);
}

__device__ __forceinline__ unsigned int cmma_pack(__half lo, __half hi) {
    unsigned short b0, b1;
    memcpy(&b0, &lo, sizeof(b0));
    memcpy(&b1, &hi, sizeof(b1));
    return (unsigned int)b0 | ((unsigned int)b1 << 16);
}

__device__ __forceinline__ void cmma_k16(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void cmma_k8(float* c, unsigned int a0, unsigned int a1, unsigned int b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
#endif
}

// One k16 step for two n8 tiles c0 (B fragment b0, b1) and c1 (b2, b3) sharing A.
__device__ __forceinline__ void cmma_mma2(float* c0, float* c1, const unsigned int* a, const unsigned int* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    cmma_k16(c0, a, b[0], b[1]);
    cmma_k16(c1, a, b[2], b[3]);
#else
    cmma_k8(c0, a[0], a[1], b[0]);
    cmma_k8(c1, a[0], a[1], b[2]);
    cmma_k8(c0, a[2], a[3], b[1]);
    cmma_k8(c1, a[2], a[3], b[3]);
#endif
}

__device__ __forceinline__ void cmma_ldsm(unsigned int* r, const __half* p) {
#if CMMA_ENABLED && defined(__CUDA_ARCH__)
    const unsigned int s = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
#endif
}

__device__ __forceinline__ void cmma_ldsm_t(unsigned int* r, const __half* p) {
#if CMMA_ENABLED && defined(__CUDA_ARCH__)
    const unsigned int s = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
#endif
}

// The running max before any visible key. Finite, far below any real score (|q.k| is
// at most ~65504^2 * D in f16), so the online softmax needs no -inf guards.
#define CMMA_M_INIT (-1.0e30f)

// Per-warp running state, in registers.
template <int D>
struct CmmaState {
    unsigned int qa[D / 16][4];  // Q A-fragments, one per k16 step over D
    float o[D / 8][4];           // O accumulators, one n8 tile per 8 dims
    float m[2];                  // running max of rows g and g+8
    float l[2];                  // this lane's part of the running sums (quad-summed at the end)
};

// One KV tile at position kbase, staged in ks/vs ([BC][D + 8] halves each). qp0 and
// qp1 are the positions of this lane's two query rows (g and g + 8); MASK applies
// the causal and window mask to them.
template <int D, int BC, bool MASK>
__device__ __forceinline__ void cmma_tile(
    CmmaState<D>& st,
    const __half* ks,
    const __half* vs,
    unsigned int kbase,
    unsigned int qp0,
    unsigned int qp1,
    unsigned int window,
    float scale,
    unsigned int lane
) {
    constexpr int LD = D + 8;
    const unsigned int t = lane & 3u;
    const unsigned int mi = lane >> 3;  // ldmatrix matrix this lane addresses
    const unsigned int mr = lane & 7u;  // row within it

    // S = Q K^T: BC / 8 n8 tiles.
    float s[BC / 8][4];
#pragma unroll
    for (int j = 0; j < BC / 8; j++) {
        s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
    }
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
#pragma unroll
        for (int np = 0; np < BC / 16; np++) {
            unsigned int b[4];
            cmma_ldsm(b, ks + (16 * np + mr + 8 * (mi >> 1)) * LD + 16 * kk + 8 * (mi & 1));
            cmma_mma2(s[2 * np], s[2 * np + 1], st.qa[kk], b);
        }
    }

    // Scale, mask, running max (rows g and g+8; a row's columns sit in one quad).
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < BC / 8; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float x = s[j][e] * scale;
            if (MASK) {
                const unsigned int pos = kbase + 8 * j + 2 * t + (e & 1);
                const unsigned int qp = e < 2 ? qp0 : qp1;
                const bool visible = pos <= qp && (window == 0 || qp - pos < window);
                x = visible ? x : -INFINITY;
            }
            s[j][e] = x;
        }
        mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
        mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
    }
    // The running max starts at CMMA_M_INIT, not -inf: a row that has seen no
    // visible key yet (a later row's window can start after this tile) then keeps
    // m = CMMA_M_INIT, alpha = exp(0) = 1 and P = exp(-inf) = 0, with no guards. Its
    // first visible key gives alpha = exp(CMMA_M_INIT - m_new) = 0, as -inf would.
    const float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
    const float al0 = expf(st.m[0] - mn0), al1 = expf(st.m[1] - mn1);
    st.m[0] = mn0;
    st.m[1] = mn1;

    // P = exp(S - m) rounded to f16, packed as A fragments of BC / 16 k16 steps.
    // The running sum adds the rounded values, the weights P V applies.
    unsigned int pa[BC / 16][4];
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < BC / 8; j++) {
        const __half p0 = __float2half_rn(expf(s[j][0] - mn0));
        const __half p1 = __float2half_rn(expf(s[j][1] - mn0));
        const __half p2 = __float2half_rn(expf(s[j][2] - mn1));
        const __half p3 = __float2half_rn(expf(s[j][3] - mn1));
        sum0 += __half2float(p0) + __half2float(p1);
        sum1 += __half2float(p2) + __half2float(p3);
        pa[j / 2][2 * (j & 1)] = cmma_pack(p0, p1);
        pa[j / 2][2 * (j & 1) + 1] = cmma_pack(p2, p3);
    }
    st.l[0] = st.l[0] * al0 + sum0;
    st.l[1] = st.l[1] * al1 + sum1;
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) {
        st.o[dn][0] *= al0;
        st.o[dn][1] *= al0;
        st.o[dn][2] *= al1;
        st.o[dn][3] *= al1;
    }

    // O += P V: B fragments (k = position, n = dim) through ldmatrix.trans.
#pragma unroll
    for (int kk = 0; kk < BC / 16; kk++) {
#pragma unroll
        for (int dp = 0; dp < D / 16; dp++) {
            unsigned int b[4];
            cmma_ldsm_t(b, vs + (16 * kk + 8 * (mi & 1) + mr) * LD + 16 * dp + 8 * (mi >> 1));
            cmma_mma2(st.o[2 * dp], st.o[2 * dp + 1], pa[kk], b);
        }
    }
}

// 8 consecutive f32 values of a query vector, rounded, as one 16-byte f16 chunk.
__device__ __forceinline__ uint4 cmma_load8(const float* p) {
    const float4 x0 = reinterpret_cast<const float4*>(p)[0];
    const float4 x1 = reinterpret_cast<const float4*>(p)[1];
    uint4 h;
    h.x = cmma_pack(cmma_h(x0.x), cmma_h(x0.y));
    h.y = cmma_pack(cmma_h(x0.z), cmma_h(x0.w));
    h.z = cmma_pack(cmma_h(x1.x), cmma_h(x1.y));
    h.w = cmma_pack(cmma_h(x1.z), cmma_h(x1.w));
    return h;
}

template <int D, int BC, int NW>
__device__ __forceinline__ void attention_mma_causal(
    const float* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    float* __restrict__ dst,
    const MmaCausalParams& p
) {
#if CMMA_ENABLED
    constexpr int M = 16 * NW;
    constexpr int THREADS = 32 * NW;
    constexpr int LD = D + 8;
    constexpr int CH = D / 8;  // 16-byte f16 chunks per row
    constexpr int Q_HALVES = M * LD;
    constexpr int KV_HALVES = 2 * BC * LD;
    constexpr int SMEM_HALVES = Q_HALVES > KV_HALVES ? Q_HALVES : KV_HALVES;
    static_assert(D % 16 == 0 && BC % 16 == 0, "tile shape");
    __shared__ __align__(16) __half smem[SMEM_HALVES];
    __half* ks = smem;
    __half* vs = smem + BC * LD;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = p.group_size;
    const unsigned int hpb = g < (unsigned int)M ? g : (unsigned int)M;
    const unsigned int rpb = M / hpb;
    const unsigned int used = rpb * hpb;
    const unsigned int chunks_per_group = g / hpb;
    const unsigned int kvh = blockIdx.y / chunks_per_group;
    const unsigned int head0 = kvh * g + (blockIdx.y % chunks_per_group) * hpb;
    // Heaviest (latest) row tiles first, so the causal imbalance doesn't leave a tail.
    const unsigned int r0 = (gridDim.x - 1 - blockIdx.x) * rpb;
    const unsigned int kv_len = p.start_pos + p.rows;
    const unsigned int W = p.window;

    // Q tile: f32 global -> f16 shared -> A fragments in registers.
    for (unsigned int e = tid; e < (unsigned int)(M * CH); e += THREADS) {
        const unsigned int qi = e / CH, c = e % CH;
        const unsigned int row = r0 + qi / hpb;
        const unsigned int qh = head0 + qi % hpb;
        uint4 h = make_uint4(0, 0, 0, 0);
        if (qi < used && row < p.rows) {
            h = cmma_load8(q + ((unsigned long long)row * p.num_q_heads + qh) * D + c * 8);
        }
        *reinterpret_cast<uint4*>(smem + qi * LD + c * 8) = h;
    }
    __syncthreads();

    CmmaState<D> st;
    {
        const __half* qrow = smem + (16 * warp + (lane & 7u) + 8 * ((lane >> 3) & 1u)) * LD + 8 * (lane >> 4);
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            cmma_ldsm(st.qa[kk], qrow + 16 * kk);
        }
    }
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) {
        st.o[dn][0] = st.o[dn][1] = st.o[dn][2] = st.o[dn][3] = 0.0f;
    }
    st.m[0] = st.m[1] = CMMA_M_INIT;
    st.l[0] = st.l[1] = 0.0f;

    // Positions of this lane's two query rows. Padding slots get a position too;
    // their results are never written.
    const unsigned int gq = lane >> 2;
    const unsigned int qp0 = p.start_pos + r0 + (16 * warp + gq) / hpb;
    const unsigned int qp1 = p.start_pos + r0 + (16 * warp + gq + 8) / hpb;

    // The block's key tiles (see the header comment).
    const unsigned int last_row = min(r0 + rpb, p.rows) - 1;
    const unsigned int q_lo = p.start_pos + r0;
    const unsigned int q_hi = p.start_pos + last_row;
    const unsigned int key_lo = (W != 0 && q_lo + 1 > W) ? q_lo + 1 - W : 0;
    const unsigned int tile_lo = key_lo / BC;
    const unsigned int tile_hi = q_hi / BC + 1;
    const unsigned int d_start = (q_lo + 1) / BC;
    unsigned int w_end = tile_lo;
    if (W != 0 && q_hi + 1 > W) {
        w_end = (q_hi + 1 - W + BC - 1) / BC;
    }
    w_end = max(w_end, tile_lo);
    w_end = min(w_end, d_start);

    // The KV head's offset, not two 64-bit head pointers: two registers fewer, which
    // keeps the d128 kernel under sm_75's 168-register cap without spilling.
    const unsigned int kv_off = kvh * D;
    auto stage = [&](unsigned int kbase) {
        __syncthreads();  // the Q tile, or the previous tile's K/V, is no longer read
        for (unsigned int e = tid; e < (unsigned int)(BC * CH); e += THREADS) {
            const unsigned int n = e / CH, c = e % CH;
            const unsigned int pos = kbase + n;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = make_uint4(0, 0, 0, 0);
            if (pos < kv_len) {
                const unsigned long long off = (unsigned long long)pos * p.kv_stride + c * 8;
                kx = *reinterpret_cast<const uint4*>(k + kv_off + off);
                vx = *reinterpret_cast<const uint4*>(v + kv_off + off);
            }
            *reinterpret_cast<uint4*>(ks + n * LD + c * 8) = kx;
            *reinterpret_cast<uint4*>(vs + n * LD + c * 8) = vx;
        }
        __syncthreads();
    };
    for (unsigned int tile = tile_lo; tile < w_end; tile++) {
        stage(tile * BC);
        cmma_tile<D, BC, true>(st, ks, vs, tile * BC, qp0, qp1, W, p.scale, lane);
    }
    for (unsigned int tile = w_end; tile < d_start; tile++) {
        stage(tile * BC);
        cmma_tile<D, BC, false>(st, ks, vs, tile * BC, qp0, qp1, W, p.scale, lane);
    }
    for (unsigned int tile = d_start; tile < tile_hi; tile++) {
        stage(tile * BC);
        cmma_tile<D, BC, true>(st, ks, vs, tile * BC, qp0, qp1, W, p.scale, lane);
    }

    float l0 = st.l[0], l1 = st.l[1];
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }

    const unsigned int t = lane & 3u;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        const unsigned int qi = 16 * warp + gq + 8 * half;
        const unsigned int row = r0 + qi / hpb;
        if (qi >= used || row >= p.rows) {
            continue;
        }
        const unsigned int qh = head0 + qi % hpb;
        const float inv = 1.0f / (half ? l1 : l0);
        float* out = dst + ((unsigned long long)row * p.num_q_heads + qh) * D;
#pragma unroll
        for (int dn = 0; dn < D / 8; dn++) {
            float2 v = make_float2(st.o[dn][2 * half] * inv, st.o[dn][2 * half + 1] * inv);
            *reinterpret_cast<float2*>(out + 8 * dn + 2 * t) = v;
        }
    }
#endif
}

// BC = 32 positions per tile and 4 warps (M = 64 query vectors): 17.4 KB of shared
// memory at D = 128, so three blocks share a T4 SM (attention_mma_bidir.cu's shape,
// measured fastest there).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define CMMA_BOUNDS __launch_bounds__(128, 3)
#else
#define CMMA_BOUNDS __launch_bounds__(128)
#endif

// One module's kernels for head dim D:
//   attention_mma_causal_d<D>_kernel      the attention, K/V in f16 (an f16 cache, or
//                                         the copy below)
//   attn_mma_causal_d<D>_kv_to_f16_kernel one layer's K and V of an f32 cache, f32 ->
//                                         f16 copies, n elements each (a multiple of 4,
//                                         16-byte aligned), any 1-D grid
// Rounding an f32 cache's tiles while staging them, instead of copying first, was built
// and measured on a T4: never faster on resumed prefills, and 20-40% slower on fresh
// ones from 1K rows up (each block rereads its KV head from L2 in f32). See the design
// doc.
#define CMMA_INSTANTIATE(D)                                                                   \
    extern "C" __global__ void CMMA_BOUNDS attention_mma_causal_d##D##_kernel(                \
        const float* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v, \
        float* __restrict__ dst, MmaCausalParams p) {                                         \
        attention_mma_causal<D, 32, 4>(q, k, v, dst, p);                                      \
    }                                                                                         \
    extern "C" __global__ void attn_mma_causal_d##D##_kv_to_f16_kernel(                       \
        const float* __restrict__ k, const float* __restrict__ v, __half* __restrict__ k16,    \
        __half* __restrict__ v16, unsigned long long n) {                                     \
        const unsigned long long n4 = n / 4;                                                  \
        for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; \
             i < n4; i += (unsigned long long)gridDim.x * blockDim.x) {                       \
            const float4 a = reinterpret_cast<const float4*>(k)[i];                           \
            const float4 b = reinterpret_cast<const float4*>(v)[i];                           \
            reinterpret_cast<uint2*>(k16)[i] = make_uint2(cmma_pack(cmma_h(a.x), cmma_h(a.y)), \
                                                          cmma_pack(cmma_h(a.z), cmma_h(a.w))); \
            reinterpret_cast<uint2*>(v16)[i] = make_uint2(cmma_pack(cmma_h(b.x), cmma_h(b.y)), \
                                                          cmma_pack(cmma_h(b.z), cmma_h(b.w))); \
        }                                                                                     \
    }
