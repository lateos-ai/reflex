// reflex-min-arch: 75
//
// Bidirectional prefill attention on tensor cores, for embedding and decision models
// (`<arch>.attention.causal = false`). Every query row sees all kv_len positions;
// only padding is masked. Flash-attention-2 style: Q, K, V and P in f16, QK^T and PV
// accumulated in f32 by `mma.sync`, softmax in f32 (`expf`, online max and sum).
// Used instead of attention_tiled_bidir.cu when the model's weights are f16 (the
// default): its activations are then rounded to f16 for every matmul anyway.
// Design and numerics: docs/design/bidir-mma-attention.md.
//
// `mma.sync`/`ldmatrix` need sm_75, hence the directive above. In cubin/fatbin images
// for older archs the bodies compile to nothing; the host checks the compute
// capability and never launches them there.
//
// Inputs:
//   q    [rows, num_q_heads, D] f32 (YaRN and query temperature already applied)
//   k16, v16  [kv_len, num_kv_heads, D] f16, written by attn_mma_kv_to_f16_kernel
//        from the f32 cache once per layer
//   dst  [rows, num_q_heads, D] f32
//
// Block: NW warps, M = 16 * NW query vectors that share one KV head: rows_per_block
// consecutive rows times heads_per_block query heads of the GQA group, packed as in
// attention_tiled.cuh (query vector mi is row r0 + mi / heads_per_block, head
// head0 + mi % heads_per_block; slots past `used` or past `rows` are padding). Warp w
// owns query vectors 16w..16w+15, one m16 tile, and keeps their Q fragments in
// registers for the whole kernel. Per tile of BC positions: K and V staged in shared
// memory (rows padded by 8 halves, so ldmatrix is conflict-free), S = Q K^T, online
// softmax on the accumulators, P rounded to f16 straight into A fragments (the C
// layout of two n8 tiles is the A layout of one k16 step), O += P V with V's B
// fragments through ldmatrix.trans. A partial last tile is a separate instantiation
// (MASK), not a branch inside the MMA loop.
//
// Grid: (ceil(rows / rows_per_block), num_kv_heads * group / heads_per_block), block
// 32 * NW threads, no dynamic shared memory. Each block walks every KV tile: splitting
// the positions across blocks for short prompts measured slower on a T4 (the merge
// costs more than the extra blocks gain), see the design doc.
//
// Fragments (PTX ISA, mma m16n8k16 .f16, g = lane / 4, t = lane % 4):
//   A: a0 = (g, 2t..2t+1), a1 = (g+8, 2t..), a2 = (g, 2t+8..), a3 = (g+8, 2t+8..)
//   B: b0 = (k 2t..2t+1, n g), b1 = (k 2t+8..2t+9, n g)
//   C: c0,c1 = (g, 2t..2t+1), c2,c3 = (g+8, 2t..2t+1)
// sm_75 has no k16 shape; it runs two m16n8k8 (a0,a1,b0 then a2,a3,b1).

#include <cuda_fp16.h>
#include <cstring>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define AMMA_ENABLED 1
#else
#define AMMA_ENABLED 0
#endif

// Must match `MmaAttnParams` in src/model/encoder.rs field for field.
struct MmaAttnParams {
    unsigned int rows;             // query rows
    unsigned int kv_len;           // positions every row sees
    unsigned int num_q_heads;
    unsigned int group_size;       // query heads per KV head
    unsigned int kv_stride;        // halves between positions in k16/v16 (num_kv_heads * D)
    float scale;                   // 1 / sqrt(D), applied to the f32 scores
};

// f32 -> f16 round to nearest even, saturating at +-65504 (kv_to_f16 and
// cast_act_f16_kernel's expression), two at a time into one f16x2 register.
__device__ __forceinline__ __half amma_h(float x) {
    return __float2half_rn(fabsf(x) > 65504.0f ? copysignf(65504.0f, x) : x);
}

__device__ __forceinline__ unsigned int amma_pack(__half lo, __half hi) {
    unsigned short b0, b1;
    memcpy(&b0, &lo, sizeof(b0));
    memcpy(&b1, &hi, sizeof(b1));
    return (unsigned int)b0 | ((unsigned int)b1 << 16);
}

__device__ __forceinline__ void amma_k16(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void amma_k8(float* c, unsigned int a0, unsigned int a1, unsigned int b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
#endif
}

// One k16 step for two n8 tiles c0 (B fragment b0, b1) and c1 (b2, b3) sharing A.
// On sm_75 both tiles' first halves are issued before either's second half.
__device__ __forceinline__ void amma_mma2(float* c0, float* c1, const unsigned int* a, const unsigned int* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    amma_k16(c0, a, b[0], b[1]);
    amma_k16(c1, a, b[2], b[3]);
#else
    amma_k8(c0, a[0], a[1], b[0]);
    amma_k8(c1, a[0], a[1], b[2]);
    amma_k8(c0, a[2], a[3], b[1]);
    amma_k8(c1, a[2], a[3], b[3]);
#endif
}

__device__ __forceinline__ void amma_ldsm(unsigned int* r, const __half* p) {
#if AMMA_ENABLED && defined(__CUDA_ARCH__)
    const unsigned int s = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
#endif
}

__device__ __forceinline__ void amma_ldsm_t(unsigned int* r, const __half* p) {
#if AMMA_ENABLED && defined(__CUDA_ARCH__)
    const unsigned int s = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
#endif
}

// Per-warp running state, in registers.
template <int D, int BC>
struct AmmaState {
    unsigned int qa[D / 16][4];  // Q A-fragments, one per k16 step over D
    float o[D / 8][4];           // O accumulators, one n8 tile per 8 dims
    float m[2];                  // running max of rows g and g+8
    float l[2];                  // this lane's part of the running sums (quad-summed at the end)
};

// One KV tile at position kbase, staged in ks/vs ([BC][D + 8] halves each).
template <int D, int BC, bool MASK>
__device__ __forceinline__ void amma_tile(
    AmmaState<D, BC>& st,
    const __half* ks,
    const __half* vs,
    unsigned int kbase,
    unsigned int kv_len,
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
            // Matrices: (keys 16np.., dims 16kk..), (16np.., 16kk+8..), (16np+8.., 16kk..),
            // (16np+8.., 16kk+8..) = b0, b1 of tile 2np, b0, b1 of tile 2np+1.
            unsigned int b[4];
            amma_ldsm(b, ks + (16 * np + mr + 8 * (mi >> 1)) * LD + 16 * kk + 8 * (mi & 1));
            amma_mma2(s[2 * np], s[2 * np + 1], st.qa[kk], b);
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
                x = pos < kv_len ? x : -INFINITY;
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
    // Every tile holds at least one visible position, so m_new is finite and
    // expf(-inf - m_new) = 0 handles the first tile.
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
        // Tile j is k 0-7 (j even: a0/a1) or 8-15 (j odd: a2/a3) of k16 step j / 2.
        pa[j / 2][2 * (j & 1)] = amma_pack(p0, p1);
        pa[j / 2][2 * (j & 1) + 1] = amma_pack(p2, p3);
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
            // Matrices: (pos 16kk.., dims 16dp..), (16kk+8.., 16dp..), (16kk.., 16dp+8..),
            // (16kk+8.., 16dp+8..) = b0, b1 of dim tile 2dp, b0, b1 of 2dp+1.
            unsigned int b[4];
            amma_ldsm_t(b, vs + (16 * kk + 8 * (mi & 1) + mr) * LD + 16 * dp + 8 * (mi >> 1));
            amma_mma2(st.o[2 * dp], st.o[2 * dp + 1], pa[kk], b);
        }
    }
}

template <int D, int BC, int NW>
__device__ __forceinline__ void attention_mma_bidir(
    const float* __restrict__ q,
    const __half* __restrict__ k16,
    const __half* __restrict__ v16,
    float* __restrict__ dst,
    const MmaAttnParams& p
) {
#if AMMA_ENABLED
    constexpr int M = 16 * NW;
    constexpr int THREADS = 32 * NW;
    constexpr int LD = D + 8;
    constexpr int CH = D / 8;  // 16-byte chunks per row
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
    const unsigned int r0 = blockIdx.x * rpb;

    // Q tile: f32 global -> f16 shared -> A fragments in registers.
    for (unsigned int e = tid; e < (unsigned int)(M * CH); e += THREADS) {
        const unsigned int qi = e / CH, c = e % CH;
        const unsigned int row = r0 + qi / hpb;
        const unsigned int qh = head0 + qi % hpb;
        uint4 h = make_uint4(0, 0, 0, 0);
        if (qi < used && row < p.rows) {
            const float4* src = reinterpret_cast<const float4*>(
                q + ((unsigned long long)row * p.num_q_heads + qh) * D + c * 8);
            const float4 x0 = src[0], x1 = src[1];
            h.x = amma_pack(amma_h(x0.x), amma_h(x0.y));
            h.y = amma_pack(amma_h(x0.z), amma_h(x0.w));
            h.z = amma_pack(amma_h(x1.x), amma_h(x1.y));
            h.w = amma_pack(amma_h(x1.z), amma_h(x1.w));
        }
        *reinterpret_cast<uint4*>(smem + qi * LD + c * 8) = h;
    }
    __syncthreads();

    AmmaState<D, BC> st;
    {
        // Lane l addresses row (l % 8) + 8 * ((l / 8) % 2) of the warp's m16 tile, at
        // k offset 8 * (l / 16): matrices a0, a1, a2, a3.
        const __half* qrow = smem + (16 * warp + (lane & 7u) + 8 * ((lane >> 3) & 1u)) * LD + 8 * (lane >> 4);
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            amma_ldsm(st.qa[kk], qrow + 16 * kk);
        }
    }
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) {
        st.o[dn][0] = st.o[dn][1] = st.o[dn][2] = st.o[dn][3] = 0.0f;
    }
    st.m[0] = st.m[1] = -INFINITY;
    st.l[0] = st.l[1] = 0.0f;

    // Tiles wholly inside kv_len run unmasked; only the last one can be partial.
    const unsigned int t_full = p.kv_len / BC;

    const __half* kh = k16 + (unsigned long long)kvh * D;
    const __half* vh = v16 + (unsigned long long)kvh * D;
    auto stage = [&](unsigned int kbase) {
        __syncthreads();  // the Q tile, or the previous tile's K/V, is no longer read
        for (unsigned int e = tid; e < (unsigned int)(BC * CH); e += THREADS) {
            const unsigned int n = e / CH, c = e % CH;
            const unsigned int pos = kbase + n;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = make_uint4(0, 0, 0, 0);
            if (pos < p.kv_len) {
                const unsigned long long off = (unsigned long long)pos * p.kv_stride + c * 8;
                kx = *reinterpret_cast<const uint4*>(kh + off);
                vx = *reinterpret_cast<const uint4*>(vh + off);
            }
            *reinterpret_cast<uint4*>(ks + n * LD + c * 8) = kx;
            *reinterpret_cast<uint4*>(vs + n * LD + c * 8) = vx;
        }
        __syncthreads();
    };
    for (unsigned int tile = 0; tile < t_full; tile++) {
        stage(tile * BC);
        amma_tile<D, BC, false>(st, ks, vs, tile * BC, p.kv_len, p.scale, lane);
    }
    if (t_full * BC < p.kv_len) {
        stage(t_full * BC);
        amma_tile<D, BC, true>(st, ks, vs, t_full * BC, p.kv_len, p.scale, lane);
    }

    float l0 = st.l[0], l1 = st.l[1];
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }

    const unsigned int t = lane & 3u, gq = lane >> 2;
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
// memory and at most 170 registers, so three blocks share a T4 SM. 64-position tiles
// and 8-warp blocks were measured slower at every length on the T4 (design doc).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define AMMA_BOUNDS __launch_bounds__(128, 3)
#else
#define AMMA_BOUNDS __launch_bounds__(128)
#endif

extern "C" __global__ void AMMA_BOUNDS attention_mma_bidir_d64_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k16,
    const __half* __restrict__ v16,
    float* __restrict__ dst,
    MmaAttnParams p
) {
    attention_mma_bidir<64, 32, 4>(q, k16, v16, dst, p);
}

extern "C" __global__ void AMMA_BOUNDS attention_mma_bidir_d128_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k16,
    const __half* __restrict__ v16,
    float* __restrict__ dst,
    MmaAttnParams p
) {
    attention_mma_bidir<128, 32, 4>(q, k16, v16, dst, p);
}

// K and V of one layer, f32 cache -> f16 copies, n elements each (a multiple of 4,
// 16-byte aligned), rounded and saturated like kv_to_f16.
// Launch: any 1-D grid, grid-stride loop over n / 4.
extern "C" __global__ void attn_mma_kv_to_f16_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k16,
    __half* __restrict__ v16,
    unsigned long long n
) {
    const unsigned long long n4 = n / 4;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float4 a = reinterpret_cast<const float4*>(k)[i];
        const float4 b = reinterpret_cast<const float4*>(v)[i];
        reinterpret_cast<uint2*>(k16)[i] =
            make_uint2(amma_pack(amma_h(a.x), amma_h(a.y)), amma_pack(amma_h(a.z), amma_h(a.w)));
        reinterpret_cast<uint2*>(v16)[i] =
            make_uint2(amma_pack(amma_h(b.x), amma_h(b.y)), amma_pack(amma_h(b.z), amma_h(b.w)));
    }
}
