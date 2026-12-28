// Self-contained header-free CUDA C++ kernels for NVIDIA Pascal sm_61+ (GTX 1050 Ti)
// Compiled on macOS via Homebrew LLVM:
//   clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_61 \
//         -Xclang -target-feature -Xclang +ptx64 -nocudalib -nocudainc -O3 -Wall -Werror -S
//
// Zero libdevice / <cmath> dependencies: every transcendental uses inline PTX.
// All FP16 kernels convert inputs to FP32 and accumulate in FP32 (sm_61 FP16 ALU is 1/64 rate).

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

struct __attribute__((aligned(8))) u16x4 { u16 v[4]; };
struct __attribute__((aligned(16))) u16x8 { u16 v[8]; };

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __forceinline__ __attribute__((always_inline)) inline

static __device__ __forceinline__ u32 tid_x() { return (u32)__nvvm_read_ptx_sreg_tid_x(); }
static __device__ __forceinline__ u32 tid_y() { return (u32)__nvvm_read_ptx_sreg_tid_y(); }
static __device__ __forceinline__ u32 bid_x() { return (u32)__nvvm_read_ptx_sreg_ctaid_x(); }
static __device__ __forceinline__ u32 bid_y() { return (u32)__nvvm_read_ptx_sreg_ctaid_y(); }
static __device__ __forceinline__ u32 bdim_x() { return (u32)__nvvm_read_ptx_sreg_ntid_x(); }
static __device__ __forceinline__ void ptx_bar0() { __syncthreads(); }

static __device__ __forceinline__ float ptx_f16_to_f32(u16 h) {
    __fp16 hv;
    __builtin_memcpy(&hv, &h, 2);
    return (float)hv;
}

static __device__ __forceinline__ u16 ptx_f32_to_f16(float f) {
    __fp16 hv = (__fp16)f;
    u16 h;
    __builtin_memcpy(&h, &hv, 2);
    return h;
}

static __device__ __forceinline__ float ptx_shfl_down_f32(float v, u32 delta) {
    return __nvvm_shfl_sync_down_f32(0xffffffffu, v, (int)delta, 0x1f);
}

static __device__ __forceinline__ float ptx_shfl_idx0_f32(float v) {
    return __nvvm_shfl_sync_idx_f32(0xffffffffu, v, 0, 0x1f);
}

static __device__ __forceinline__ float ptx_warp_sum_f32(float v) {
    v += ptx_shfl_down_f32(v, 16);
    v += ptx_shfl_down_f32(v, 8);
    v += ptx_shfl_down_f32(v, 4);
    v += ptx_shfl_down_f32(v, 2);
    v += ptx_shfl_down_f32(v, 1);
    return v;
}

static __device__ __forceinline__ float ptx_warp_max_f32(float v) {
    float t;
    t = ptx_shfl_down_f32(v, 16); v = t > v ? t : v;
    t = ptx_shfl_down_f32(v, 8);  v = t > v ? t : v;
    t = ptx_shfl_down_f32(v, 4);  v = t > v ? t : v;
    t = ptx_shfl_down_f32(v, 2);  v = t > v ? t : v;
    t = ptx_shfl_down_f32(v, 1);  v = t > v ? t : v;
    return v;
}

static __device__ __forceinline__ float ptx_expf(float x) {
    if (x <= -88.0f) return 0.0f;
    if (x >= 88.0f) x = 88.0f;
    return __nvvm_ex2_approx_f(x * 1.4426950408889634f);
}

static __device__ __forceinline__ float ptx_logf(float x) {
    return __nvvm_lg2_approx_f(x) * 0.6931471805599453f;
}

static __device__ __forceinline__ float ptx_rsqrtf(float x) {
    float r = __nvvm_rsqrt_approx_f(x);
    return r * (1.5f - 0.5f * x * r * r);
}

static __device__ __forceinline__ float ptx_rintf(float x) {
    float r;
    asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float ptx_sinf(float x) {
    // Range reduce to [-pi, pi] using Payne-Hanek-free Cody-Waite split for 2*pi
    float k = ptx_rintf(x * 0.15915494309189535f);
    x = (x - k * 6.283185005187988f) - k * 3.019916050887082e-7f;
    return __nvvm_sin_approx_f(x);
}

static __device__ __forceinline__ float ptx_cosf(float x) {
    float k = ptx_rintf(x * 0.15915494309189535f);
    x = (x - k * 6.283185005187988f) - k * 3.019916050887082e-7f;
    return __nvvm_cos_approx_f(x);
}

static __device__ __forceinline__ float ptx_tanhf(float x) {
    float ax = x < 0.0f ? -x : x;
    if (ax > 10.0f) return x >= 0.0f ? 1.0f : -1.0f;
    float e2 = ptx_expf(-2.0f * ax);
    float r = (1.0f - e2) / (1.0f + e2);
    return x >= 0.0f ? r : -r;
}

static __device__ __forceinline__ float ptx_silu(float v) {
    if (v < -88.0f) return 0.0f;
    return v / (1.0f + ptx_expf(-v));
}

static __device__ __forceinline__ float ptx_gelu(float v) {
    if (v >= 10.0f) return v;
    if (v <= -10.0f) return 0.0f;
    float t = 0.7978845608f * (v + 0.044715f * v * v * v);
    if (t > 20.0f) t = 20.0f;
    if (t < -20.0f) t = -20.0f;
    return 0.5f * v * (1.0f + ptx_tanhf(t));
}

static __device__ __forceinline__ u16 rd_u16_le_d(const u8 *p) {
    return (u16)((u16)p[0] | ((u16)p[1] << 8));
}

// Block-wide reduction helpers for blockDim.x = 256 (8 warps)
static __device__ __forceinline__ float block256_sum_f32(float v, float *smem8) {
    u32 tx = tid_x();
    u32 lane = tx & 31u;
    u32 warp = tx >> 5;
    v = ptx_warp_sum_f32(v);
    if (lane == 0u) smem8[warp] = v;
    ptx_bar0();
    float s = (tx < 8u) ? smem8[tx] : 0.0f;
    if (warp == 0u) {
        s = ptx_warp_sum_f32(s);
        if (lane == 0u) smem8[0] = s;
    }
    ptx_bar0();
    float res = smem8[0];
    ptx_bar0();
    return res;
}

static __device__ __forceinline__ float block256_max_f32(float v, float *smem8) {
    u32 tx = tid_x();
    u32 lane = tx & 31u;
    u32 warp = tx >> 5;
    v = ptx_warp_max_f32(v);
    if (lane == 0u) smem8[warp] = v;
    ptx_bar0();
    float m = (tx < 8u) ? smem8[tx] : -3.402823466e+38f;
    if (warp == 0u) {
        m = ptx_warp_max_f32(m);
        if (lane == 0u) smem8[0] = m;
    }
    ptx_bar0();
    float res = smem8[0];
    ptx_bar0();
    return res;
}

// ===========================================================================
// 1. GEMV (M <= 4) — 4 warps/block, 1 warp per output column
// ===========================================================================
extern "C" __global__ void xu_gemv_f16_nt(
    const u16 *A, const u16 *B, u16 *C, u32 M, u32 N, u32 K)
{
    u32 lane = tid_x();
    u32 n = bid_x() * 4u + tid_y();
    bool valid_n = (n < N);

    if (M == 1u) {
        float acc0 = 0.0f;
        if (valid_n) {
            const u16 *brow = B + (u64)n * (u64)K;
            if (((K & 7u) == 0u) && ((((u64)A | (u64)brow) & 15u) == 0u)) {
                u32 k8 = K >> 3;
                const u16x8 *a8 = (const u16x8 *)A;
                const u16x8 *b8 = (const u16x8 *)brow;
                for (u32 i = lane; i < k8; i += 32u) {
                    u16x8 bv = b8[i];
                    u16x8 av = a8[i];
                    acc0 += ptx_f16_to_f32(av.v[0]) * ptx_f16_to_f32(bv.v[0])
                          + ptx_f16_to_f32(av.v[1]) * ptx_f16_to_f32(bv.v[1])
                          + ptx_f16_to_f32(av.v[2]) * ptx_f16_to_f32(bv.v[2])
                          + ptx_f16_to_f32(av.v[3]) * ptx_f16_to_f32(bv.v[3])
                          + ptx_f16_to_f32(av.v[4]) * ptx_f16_to_f32(bv.v[4])
                          + ptx_f16_to_f32(av.v[5]) * ptx_f16_to_f32(bv.v[5])
                          + ptx_f16_to_f32(av.v[6]) * ptx_f16_to_f32(bv.v[6])
                          + ptx_f16_to_f32(av.v[7]) * ptx_f16_to_f32(bv.v[7]);
                }
            } else if (((K & 3u) == 0u) && ((((u64)A | (u64)brow) & 7u) == 0u)) {
                u32 k4 = K >> 2;
                const u16x4 *a4 = (const u16x4 *)A;
                const u16x4 *b4 = (const u16x4 *)brow;
                for (u32 i = lane; i < k4; i += 32u) {
                    u16x4 bv = b4[i];
                    u16x4 av = a4[i];
                    acc0 += ptx_f16_to_f32(av.v[0]) * ptx_f16_to_f32(bv.v[0])
                          + ptx_f16_to_f32(av.v[1]) * ptx_f16_to_f32(bv.v[1])
                          + ptx_f16_to_f32(av.v[2]) * ptx_f16_to_f32(bv.v[2])
                          + ptx_f16_to_f32(av.v[3]) * ptx_f16_to_f32(bv.v[3]);
                }
            } else {
                for (u32 k = lane; k < K; k += 32u) {
                    acc0 += ptx_f16_to_f32(A[k]) * ptx_f16_to_f32(brow[k]);
                }
            }
        }
        acc0 = ptx_warp_sum_f32(acc0);
        if (valid_n && lane == 0u) {
            C[n] = ptx_f32_to_f16(acc0);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_n) {
        const u16 *brow = B + (u64)n * (u64)K;
        if (((K & 7u) == 0u) && ((((u64)A | (u64)brow) & 15u) == 0u)) {
            u32 k8 = K >> 3;
            const u16x8 *b8 = (const u16x8 *)brow;
            const u16x8 *a0_8 = (const u16x8 *)A;
            const u16x8 *a1_8 = (M > 1u) ? (const u16x8 *)(A + (u64)K) : b8;
            const u16x8 *a2_8 = (M > 2u) ? (const u16x8 *)(A + (u64)2u * (u64)K) : b8;
            const u16x8 *a3_8 = (M > 3u) ? (const u16x8 *)(A + (u64)3u * (u64)K) : b8;
            for (u32 i = lane; i < k8; i += 32u) {
                u16x8 bv = b8[i];
                float b0 = ptx_f16_to_f32(bv.v[0]), b1 = ptx_f16_to_f32(bv.v[1]);
                float b2 = ptx_f16_to_f32(bv.v[2]), b3 = ptx_f16_to_f32(bv.v[3]);
                float b4 = ptx_f16_to_f32(bv.v[4]), b5 = ptx_f16_to_f32(bv.v[5]);
                float b6 = ptx_f16_to_f32(bv.v[6]), b7 = ptx_f16_to_f32(bv.v[7]);

                u16x8 av = a0_8[i];
                acc0 += ptx_f16_to_f32(av.v[0]) * b0 + ptx_f16_to_f32(av.v[1]) * b1
                      + ptx_f16_to_f32(av.v[2]) * b2 + ptx_f16_to_f32(av.v[3]) * b3
                      + ptx_f16_to_f32(av.v[4]) * b4 + ptx_f16_to_f32(av.v[5]) * b5
                      + ptx_f16_to_f32(av.v[6]) * b6 + ptx_f16_to_f32(av.v[7]) * b7;
                if (M > 1u) {
                    av = a1_8[i];
                    acc1 += ptx_f16_to_f32(av.v[0]) * b0 + ptx_f16_to_f32(av.v[1]) * b1
                          + ptx_f16_to_f32(av.v[2]) * b2 + ptx_f16_to_f32(av.v[3]) * b3
                          + ptx_f16_to_f32(av.v[4]) * b4 + ptx_f16_to_f32(av.v[5]) * b5
                          + ptx_f16_to_f32(av.v[6]) * b6 + ptx_f16_to_f32(av.v[7]) * b7;
                }
                if (M > 2u) {
                    av = a2_8[i];
                    acc2 += ptx_f16_to_f32(av.v[0]) * b0 + ptx_f16_to_f32(av.v[1]) * b1
                          + ptx_f16_to_f32(av.v[2]) * b2 + ptx_f16_to_f32(av.v[3]) * b3
                          + ptx_f16_to_f32(av.v[4]) * b4 + ptx_f16_to_f32(av.v[5]) * b5
                          + ptx_f16_to_f32(av.v[6]) * b6 + ptx_f16_to_f32(av.v[7]) * b7;
                }
                if (M > 3u) {
                    av = a3_8[i];
                    acc3 += ptx_f16_to_f32(av.v[0]) * b0 + ptx_f16_to_f32(av.v[1]) * b1
                          + ptx_f16_to_f32(av.v[2]) * b2 + ptx_f16_to_f32(av.v[3]) * b3
                          + ptx_f16_to_f32(av.v[4]) * b4 + ptx_f16_to_f32(av.v[5]) * b5
                          + ptx_f16_to_f32(av.v[6]) * b6 + ptx_f16_to_f32(av.v[7]) * b7;
                }
            }
        } else if (((K & 3u) == 0u) && ((((u64)A | (u64)brow) & 7u) == 0u)) {
            u32 k4 = K >> 2;
            const u16x4 *b4 = (const u16x4 *)brow;
            const u16x4 *a0_4 = (const u16x4 *)A;
            const u16x4 *a1_4 = (M > 1u) ? (const u16x4 *)(A + (u64)K) : b4;
            const u16x4 *a2_4 = (M > 2u) ? (const u16x4 *)(A + (u64)2u * (u64)K) : b4;
            const u16x4 *a3_4 = (M > 3u) ? (const u16x4 *)(A + (u64)3u * (u64)K) : b4;
            for (u32 i = lane; i < k4; i += 32u) {
                u16x4 bv = b4[i];
                float b0 = ptx_f16_to_f32(bv.v[0]);
                float b1 = ptx_f16_to_f32(bv.v[1]);
                float b2 = ptx_f16_to_f32(bv.v[2]);
                float b3 = ptx_f16_to_f32(bv.v[3]);

                u16x4 av = a0_4[i];
                acc0 += ptx_f16_to_f32(av.v[0]) * b0
                      + ptx_f16_to_f32(av.v[1]) * b1
                      + ptx_f16_to_f32(av.v[2]) * b2
                      + ptx_f16_to_f32(av.v[3]) * b3;
                if (M > 1u) {
                    av = a1_4[i];
                    acc1 += ptx_f16_to_f32(av.v[0]) * b0
                          + ptx_f16_to_f32(av.v[1]) * b1
                          + ptx_f16_to_f32(av.v[2]) * b2
                          + ptx_f16_to_f32(av.v[3]) * b3;
                }
                if (M > 2u) {
                    av = a2_4[i];
                    acc2 += ptx_f16_to_f32(av.v[0]) * b0
                          + ptx_f16_to_f32(av.v[1]) * b1
                          + ptx_f16_to_f32(av.v[2]) * b2
                          + ptx_f16_to_f32(av.v[3]) * b3;
                }
                if (M > 3u) {
                    av = a3_4[i];
                    acc3 += ptx_f16_to_f32(av.v[0]) * b0
                          + ptx_f16_to_f32(av.v[1]) * b1
                          + ptx_f16_to_f32(av.v[2]) * b2
                          + ptx_f16_to_f32(av.v[3]) * b3;
                }
            }
        } else {
            for (u32 k = lane; k < K; k += 32u) {
                float bv = ptx_f16_to_f32(brow[k]);
                acc0 += ptx_f16_to_f32(A[k]) * bv;
                if (M > 1u) acc1 += ptx_f16_to_f32(A[(u64)K + k]) * bv;
                if (M > 2u) acc2 += ptx_f16_to_f32(A[(u64)2u * K + k]) * bv;
                if (M > 3u) acc3 += ptx_f16_to_f32(A[(u64)3u * K + k]) * bv;
            }
        }
    }

    // All warp lanes execute shfl.sync uniformly (inactive warps just reduce 0).
    acc0 = ptx_warp_sum_f32(acc0);
    acc1 = ptx_warp_sum_f32(acc1);
    acc2 = ptx_warp_sum_f32(acc2);
    acc3 = ptx_warp_sum_f32(acc3);

    if (valid_n && lane == 0u) {
        if (M > 0u) C[n] = ptx_f32_to_f16(acc0);
        if (M > 1u) C[(u64)N + n] = ptx_f32_to_f16(acc1);
        if (M > 2u) C[(u64)2u * N + n] = ptx_f32_to_f16(acc2);
        if (M > 3u) C[(u64)3u * N + n] = ptx_f32_to_f16(acc3);
    }
}

extern "C" __global__ void xu_gemv_f32_nt(
    const float *A, const float *B, float *C, u32 M, u32 N, u32 K)
{
    u32 lane = tid_x();
    u32 n = bid_x() * 4u + tid_y();
    bool valid_n = (n < N);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_n) {
        const float *brow = B + (u64)n * (u64)K;
        for (u32 k = lane; k < K; k += 32u) {
            float bv = brow[k];
            acc0 += A[k] * bv;
            if (M > 1u) acc1 += A[(u64)K + k] * bv;
            if (M > 2u) acc2 += A[(u64)2u * K + k] * bv;
            if (M > 3u) acc3 += A[(u64)3u * K + k] * bv;
        }
    }

    acc0 = ptx_warp_sum_f32(acc0);
    acc1 = ptx_warp_sum_f32(acc1);
    acc2 = ptx_warp_sum_f32(acc2);
    acc3 = ptx_warp_sum_f32(acc3);

    if (valid_n && lane == 0u) {
        if (M > 0u) C[n] = acc0;
        if (M > 1u) C[(u64)N + n] = acc1;
        if (M > 2u) C[(u64)2u * N + n] = acc2;
        if (M > 3u) C[(u64)3u * N + n] = acc3;
    }
}

// ===========================================================================
// 2. Tiled Shared-Memory GEMM (BM=64, BN=64, BK=16, 16x16 threads, 4x4/thread)
// ===========================================================================
#define GEMM_BM 64u
#define GEMM_BN 64u
#define GEMM_BK 16u

extern "C" __global__ void xu_gemm_f16_nt(
    const u16 *A, const u16 *B, u16 *C, u32 M, u32 N, u32 K)
{
    __shared__ float As[GEMM_BM][GEMM_BK + 1u];
    __shared__ float Bs[GEMM_BN][GEMM_BK + 1u];

    u32 tx = tid_x(); // 0..15 -> N dim
    u32 ty = tid_y(); // 0..15 -> M dim
    u32 bm = bid_y() * GEMM_BM;
    u32 bn = bid_x() * GEMM_BN;

    float acc[4][4];
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 k0 = 0; k0 < K; k0 += GEMM_BK) {
        u32 gk = k0 + tx;
        for (u32 i = 0; i < 4; ++i) {
            u32 lm = ty + i * 16u;
            u32 gm = bm + lm;
            As[lm][tx] = (gm < M && gk < K) ? ptx_f16_to_f32(A[(u64)gm * K + gk]) : 0.0f;
            u32 ln = ty + i * 16u;
            u32 gn = bn + ln;
            Bs[ln][tx] = (gn < N && gk < K) ? ptx_f16_to_f32(B[(u64)gn * K + gk]) : 0.0f;
        }
        ptx_bar0();
        for (u32 k = 0; k < GEMM_BK; ++k) {
            float av[4], bv[4];
            for (u32 i = 0; i < 4; ++i) av[i] = As[ty * 4u + i][k];
            for (u32 j = 0; j < 4; ++j) bv[j] = Bs[tx * 4u + j][k];
            for (u32 i = 0; i < 4; ++i)
                for (u32 j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        ptx_bar0();
    }

    for (u32 i = 0; i < 4; ++i) {
        u32 gm = bm + ty * 4u + i;
        if (gm < M) {
            for (u32 j = 0; j < 4; ++j) {
                u32 gn = bn + tx * 4u + j;
                if (gn < N) C[(u64)gm * N + gn] = ptx_f32_to_f16(acc[i][j]);
            }
        }
    }
}

// Small-M tiled GEMM (BM=16, BN=32, BK=32, block=16x8, 2x2/thread) for LocEnc (M=5) & DiT (M=9)
extern "C" __global__ void xu_gemm_f16_nt_sm(
    const u16 *A, const u16 *B, u16 *C, u32 M, u32 N, u32 K)
{
    __shared__ float As[16][33];
    __shared__ float Bs[32][33];

    u32 tx = tid_x(); // 0..15 -> N dim
    u32 ty = tid_y(); // 0..7  -> M dim
    u32 tid = ty * 16u + tx; // 0..127
    u32 bm = bid_y() * 16u;
    u32 bn = bid_x() * 32u;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    u32 a_lm = tid >> 3;         // 0..15
    u32 a_lk = (tid & 7u) << 2;  // 0,4,..,28
    u32 a_gm = bm + a_lm;

    u32 b_ln = tid >> 2;         // 0..31
    u32 b_lk = (tid & 3u) << 3;  // 0,8,16,24
    u32 b_gn = bn + b_ln;

    for (u32 k0 = 0; k0 < K; k0 += 32u) {
        u32 agk = k0 + a_lk;
        if (a_gm < M && agk + 4u <= K) {
            const u16 *ap = A + (u64)a_gm * K + agk;
            if ((((u64)ap) & 7u) == 0u) {
                u16x4 av = *(const u16x4 *)ap;
                As[a_lm][a_lk + 0u] = ptx_f16_to_f32(av.v[0]);
                As[a_lm][a_lk + 1u] = ptx_f16_to_f32(av.v[1]);
                As[a_lm][a_lk + 2u] = ptx_f16_to_f32(av.v[2]);
                As[a_lm][a_lk + 3u] = ptx_f16_to_f32(av.v[3]);
            } else {
                for (u32 j = 0; j < 4u; ++j) As[a_lm][a_lk + j] = ptx_f16_to_f32(ap[j]);
            }
        } else {
            for (u32 j = 0; j < 4u; ++j) {
                u32 gk = agk + j;
                As[a_lm][a_lk + j] = (a_gm < M && gk < K) ? ptx_f16_to_f32(A[(u64)a_gm * K + gk]) : 0.0f;
            }
        }

        u32 bgk = k0 + b_lk;
        if (b_gn < N && bgk + 8u <= K) {
            const u16 *bp = B + (u64)b_gn * K + bgk;
            if ((((u64)bp) & 15u) == 0u) {
                u16x8 bv = *(const u16x8 *)bp;
                for (u32 j = 0; j < 8u; ++j) Bs[b_ln][b_lk + j] = ptx_f16_to_f32(bv.v[j]);
            } else {
                for (u32 j = 0; j < 8u; ++j) Bs[b_ln][b_lk + j] = ptx_f16_to_f32(bp[j]);
            }
        } else {
            for (u32 j = 0; j < 8u; ++j) {
                u32 gk = bgk + j;
                Bs[b_ln][b_lk + j] = (b_gn < N && gk < K) ? ptx_f16_to_f32(B[(u64)b_gn * K + gk]) : 0.0f;
            }
        }

        ptx_bar0();
        u32 rm = ty * 2u;
        u32 rn = tx * 2u;
        for (u32 k = 0; k < 32u; ++k) {
            float a0 = As[rm + 0u][k];
            float a1 = As[rm + 1u][k];
            float b0 = Bs[rn + 0u][k];
            float b1 = Bs[rn + 1u][k];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        ptx_bar0();
    }

    u32 gm0 = bm + ty * 2u;
    u32 gm1 = gm0 + 1u;
    u32 gn0 = bn + tx * 2u;
    u32 gn1 = gn0 + 1u;
    if (gm0 < M) {
        if (gn0 < N) C[(u64)gm0 * N + gn0] = ptx_f32_to_f16(acc00);
        if (gn1 < N) C[(u64)gm0 * N + gn1] = ptx_f32_to_f16(acc01);
    }
    if (gm1 < M) {
        if (gn0 < N) C[(u64)gm1 * N + gn0] = ptx_f32_to_f16(acc10);
        if (gn1 < N) C[(u64)gm1 * N + gn1] = ptx_f32_to_f16(acc11);
    }
}

extern "C" __global__ void xu_gemm_f16_nn(
    const u16 *A, const u16 *B, u16 *C, u32 M, u32 N, u32 K)
{
    __shared__ float As[GEMM_BM][GEMM_BK + 1u];
    __shared__ float Bs[GEMM_BN][GEMM_BK + 1u];

    u32 tx = tid_x();
    u32 ty = tid_y();
    u32 bm = bid_y() * GEMM_BM;
    u32 bn = bid_x() * GEMM_BN;

    float acc[4][4];
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 k0 = 0; k0 < K; k0 += GEMM_BK) {
        u32 gk = k0 + tx;
        u32 b_gk = k0 + ty;
        for (u32 i = 0; i < 4; ++i) {
            u32 lm = ty + i * 16u;
            u32 gm = bm + lm;
            As[lm][tx] = (gm < M && gk < K) ? ptx_f16_to_f32(A[(u64)gm * K + gk]) : 0.0f;
            u32 ln = tx + i * 16u;
            u32 gn = bn + ln;
            Bs[ln][ty] = (b_gk < K && gn < N) ? ptx_f16_to_f32(B[(u64)b_gk * N + gn]) : 0.0f;
        }
        ptx_bar0();
        for (u32 k = 0; k < GEMM_BK; ++k) {
            float av[4], bv[4];
            for (u32 i = 0; i < 4; ++i) av[i] = As[ty * 4u + i][k];
            for (u32 j = 0; j < 4; ++j) bv[j] = Bs[tx * 4u + j][k];
            for (u32 i = 0; i < 4; ++i)
                for (u32 j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        ptx_bar0();
    }

    for (u32 i = 0; i < 4; ++i) {
        u32 gm = bm + ty * 4u + i;
        if (gm < M) {
            for (u32 j = 0; j < 4; ++j) {
                u32 gn = bn + tx * 4u + j;
                if (gn < N) C[(u64)gm * N + gn] = ptx_f32_to_f16(acc[i][j]);
            }
        }
    }
}

extern "C" __global__ void xu_gemm_f32_nt(
    const float *A, const float *B, float *C, u32 M, u32 N, u32 K)
{
    __shared__ float As[GEMM_BM][GEMM_BK + 1u];
    __shared__ float Bs[GEMM_BN][GEMM_BK + 1u];

    u32 tx = tid_x();
    u32 ty = tid_y();
    u32 bm = bid_y() * GEMM_BM;
    u32 bn = bid_x() * GEMM_BN;

    float acc[4][4];
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 k0 = 0; k0 < K; k0 += GEMM_BK) {
        u32 gk = k0 + tx;
        for (u32 i = 0; i < 4; ++i) {
            u32 lm = ty + i * 16u;
            u32 gm = bm + lm;
            As[lm][tx] = (gm < M && gk < K) ? A[(u64)gm * K + gk] : 0.0f;
            u32 ln = ty + i * 16u;
            u32 gn = bn + ln;
            Bs[ln][tx] = (gn < N && gk < K) ? B[(u64)gn * K + gk] : 0.0f;
        }
        ptx_bar0();
        for (u32 k = 0; k < GEMM_BK; ++k) {
            float av[4], bv[4];
            for (u32 i = 0; i < 4; ++i) av[i] = As[ty * 4u + i][k];
            for (u32 j = 0; j < 4; ++j) bv[j] = Bs[tx * 4u + j][k];
            for (u32 i = 0; i < 4; ++i)
                for (u32 j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        ptx_bar0();
    }

    for (u32 i = 0; i < 4; ++i) {
        u32 gm = bm + ty * 4u + i;
        if (gm < M) {
            for (u32 j = 0; j < 4; ++j) {
                u32 gn = bn + tx * 4u + j;
                if (gn < N) C[(u64)gm * N + gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void xu_gemm_f32_nn(
    const float *A, const float *B, float *C, u32 M, u32 N, u32 K)
{
    __shared__ float As[GEMM_BM][GEMM_BK + 1u];
    __shared__ float Bs[GEMM_BN][GEMM_BK + 1u];

    u32 tx = tid_x();
    u32 ty = tid_y();
    u32 bm = bid_y() * GEMM_BM;
    u32 bn = bid_x() * GEMM_BN;

    float acc[4][4];
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 k0 = 0; k0 < K; k0 += GEMM_BK) {
        u32 gk = k0 + tx;
        u32 b_gk = k0 + ty;
        for (u32 i = 0; i < 4; ++i) {
            u32 lm = ty + i * 16u;
            u32 gm = bm + lm;
            As[lm][tx] = (gm < M && gk < K) ? A[(u64)gm * K + gk] : 0.0f;
            u32 ln = tx + i * 16u;
            u32 gn = bn + ln;
            Bs[ln][ty] = (b_gk < K && gn < N) ? B[(u64)b_gk * N + gn] : 0.0f;
        }
        ptx_bar0();
        for (u32 k = 0; k < GEMM_BK; ++k) {
            float av[4], bv[4];
            for (u32 i = 0; i < 4; ++i) av[i] = As[ty * 4u + i][k];
            for (u32 j = 0; j < 4; ++j) bv[j] = Bs[tx * 4u + j][k];
            for (u32 i = 0; i < 4; ++i)
                for (u32 j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        ptx_bar0();
    }

    for (u32 i = 0; i < 4; ++i) {
        u32 gm = bm + ty * 4u + i;
        if (gm < M) {
            for (u32 j = 0; j < 4; ++j) {
                u32 gn = bn + tx * 4u + j;
                if (gn < N) C[(u64)gm * N + gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void xu_gemm_f32_tn(
    const float *A, const float *B, float *C, u32 M, u32 N, u32 K)
{
    // A is [K, M], B is [K, N], C is [M, N]
    __shared__ float As[GEMM_BM][GEMM_BK + 1u];
    __shared__ float Bs[GEMM_BN][GEMM_BK + 1u];

    u32 tx = tid_x();
    u32 ty = tid_y();
    u32 bm = bid_y() * GEMM_BM;
    u32 bn = bid_x() * GEMM_BN;

    float acc[4][4];
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 k0 = 0; k0 < K; k0 += GEMM_BK) {
        u32 gk = k0 + ty;
        for (u32 i = 0; i < 4; ++i) {
            u32 lm = tx + i * 16u;
            u32 gm = bm + lm;
            As[lm][ty] = (gk < K && gm < M) ? A[(u64)gk * M + gm] : 0.0f;
            u32 ln = tx + i * 16u;
            u32 gn = bn + ln;
            Bs[ln][ty] = (gk < K && gn < N) ? B[(u64)gk * N + gn] : 0.0f;
        }
        ptx_bar0();
        for (u32 k = 0; k < GEMM_BK; ++k) {
            float av[4], bv[4];
            for (u32 i = 0; i < 4; ++i) av[i] = As[ty * 4u + i][k];
            for (u32 j = 0; j < 4; ++j) bv[j] = Bs[tx * 4u + j][k];
            for (u32 i = 0; i < 4; ++i)
                for (u32 j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        ptx_bar0();
    }

    for (u32 i = 0; i < 4; ++i) {
        u32 gm = bm + ty * 4u + i;
        if (gm < M) {
            for (u32 j = 0; j < 4; ++j) {
                u32 gn = bn + tx * 4u + j;
                if (gn < N) C[(u64)gm * N + gn] = acc[i][j];
            }
        }
    }
}

// ===========================================================================
// 3. Dtype Conversion & Elementwise
// ===========================================================================
extern "C" __global__ void xu_f16_to_f32(const u16 *src, float *dst, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) dst[i] = ptx_f16_to_f32(src[i]);
}

extern "C" __global__ void xu_f32_to_f16(const float *src, u16 *dst, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) dst[i] = ptx_f32_to_f16(src[i]);
}

extern "C" __global__ void xu_add_f32(
    const float *a, const float *b, float *c, u32 n, u32 cols, u32 b_row_bcast)
{
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) {
        u32 bi = b_row_bcast ? (i % cols) : i;
        c[i] = a[i] + b[bi];
    }
}

extern "C" __global__ void xu_add_row_bias_f32(
    float *c, const float *bias, u32 rows, u32 cols)
{
    u32 col = bid_x() * bdim_x() + tid_x();
    u32 r = bid_y();
    if (r < rows && col < cols) {
        c[(u64)r * cols + col] += bias[r];
    }
}

extern "C" __global__ void xu_mul_f32(const float *a, const float *b, float *c, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) c[i] = a[i] * b[i];
}

extern "C" __global__ void xu_swiglu_f32(const float *a, const float *b, float *c, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) c[i] = ptx_silu(a[i]) * b[i];
}

extern "C" __global__ void xu_geglu_f32(const float *a, const float *b, float *c, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) c[i] = ptx_gelu(a[i]) * b[i];
}

extern "C" __global__ void xu_gelu_f32(const float *x, float *c, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) c[i] = ptx_gelu(x[i]);
}

extern "C" __global__ void xu_silu_f32(const float *x, float *c, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) c[i] = ptx_silu(x[i]);
}

extern "C" __global__ void xu_scale_f32(const float *x, float *c, float scalar, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) c[i] = x[i] * scalar;
}

extern "C" __global__ void xu_leaky_relu_f32(const float *x, float *c, float slope, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) {
        float v = x[i];
        c[i] = v >= 0.0f ? v : v * slope;
    }
}

extern "C" __global__ void xu_tanh_f32(const float *x, float *c, u32 n) {
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) {
        float v = x[i];
        c[i] = v > 20.0f ? 1.0f : (v < -20.0f ? -1.0f : ptx_tanhf(v));
    }
}

// ===========================================================================
// 4. Norms, Softmax, AdaLN, Argmax (1 block of 256 threads per row / head)
// ===========================================================================
extern "C" __global__ void xu_rmsnorm_f32(
    const float *x, const float *w, float *dst, u32 rows, u32 cols, float eps)
{
    __shared__ float smem[8];
    u32 r = bid_x();
    if (r >= rows) return;
    u32 tx = tid_x();
    const float *xr = x + (u64)r * cols;
    float *dr = dst + (u64)r * cols;

    float acc = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) {
        float v = xr[j];
        acc += v * v;
    }
    float total = block256_sum_f32(acc, smem);
    float inv = ptx_rsqrtf(total / (float)cols + eps);
    for (u32 j = tx; j < cols; j += 256u) {
        dr[j] = xr[j] * inv * w[j];
    }
}

extern "C" __global__ void xu_add_rmsnorm_f32(
    const float *a, const float *b, const float *w,
    float *dn, float *ds, u32 rows, u32 cols, float eps)
{
    __shared__ float smem[8];
    u32 r = bid_x();
    if (r >= rows) return;
    u32 tx = tid_x();
    const float *ar = a + (u64)r * cols;
    const float *br = b + (u64)r * cols;
    float *sr = ds + (u64)r * cols;
    float *nr = dn + (u64)r * cols;

    float acc = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) {
        float v = ar[j] + br[j];
        sr[j] = v;
        acc += v * v;
    }
    float total = block256_sum_f32(acc, smem);
    float inv = ptx_rsqrtf(total / (float)cols + eps);
    for (u32 j = tx; j < cols; j += 256u) {
        nr[j] = sr[j] * inv * w[j];
    }
}

extern "C" __global__ void xu_layernorm_f32(
    const float *x, const float *w, const float *bi, float *dst,
    u32 rows, u32 cols, float eps)
{
    __shared__ float smem[8];
    u32 r = bid_x();
    if (r >= rows) return;
    u32 tx = tid_x();
    const float *xr = x + (u64)r * cols;
    float *dr = dst + (u64)r * cols;

    float s = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) s += xr[j];
    float mean = block256_sum_f32(s, smem) / (float)cols;

    float vsum = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) {
        float d = xr[j] - mean;
        vsum += d * d;
    }
    float var = block256_sum_f32(vsum, smem) / (float)cols;
    float inv = ptx_rsqrtf(var + eps);
    for (u32 j = tx; j < cols; j += 256u) {
        dr[j] = ((xr[j] - mean) * inv) * w[j] + bi[j];
    }
}

extern "C" __global__ void xu_qk_norm_f32(
    const float *x, const float *w, float *dst,
    u32 rows, u32 cols, u32 nh, u32 hd, float eps)
{
    __shared__ float smem[8];
    u32 h = bid_x();
    u32 r = bid_y();
    if (h >= nh || r >= rows) return;
    u32 tx = tid_x();
    u64 base = (u64)r * cols + (u64)h * hd;
    const float *xr = x + base;
    float *dr = dst + base;

    float acc = 0.0f;
    for (u32 j = tx; j < hd; j += 256u) {
        float v = xr[j];
        acc += v * v;
    }
    float total = block256_sum_f32(acc, smem);
    float inv = ptx_rsqrtf(total / (float)hd + eps);
    for (u32 j = tx; j < hd; j += 256u) {
        dr[j] = xr[j] * inv * w[j];
    }
}

extern "C" __global__ void xu_adaln_f32(
    const float *x, const float *sc, const float *sh, float *dst,
    u32 rows, u32 cols, u32 sc_bcast, u32 sh_bcast, float eps)
{
    __shared__ float smem[8];
    u32 r = bid_x();
    if (r >= rows) return;
    u32 tx = tid_x();
    const float *xr = x + (u64)r * cols;
    float *dr = dst + (u64)r * cols;
    const float *scr = sc + (sc_bcast ? 0ULL : (u64)r * cols);
    const float *shr = sh + (sh_bcast ? 0ULL : (u64)r * cols);

    float s = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) s += xr[j];
    float mean = block256_sum_f32(s, smem) / (float)cols;

    float vsum = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) {
        float d = xr[j] - mean;
        vsum += d * d;
    }
    float var = block256_sum_f32(vsum, smem) / (float)cols;
    if (var < 0.0f) var = 0.0f;
    float inv = ptx_rsqrtf(var + eps);
    for (u32 j = tx; j < cols; j += 256u) {
        dr[j] = ((xr[j] - mean) * inv) * (1.0f + scr[j]) + shr[j];
    }
}

extern "C" __global__ void xu_softmax_f32(
    const float *x, float *dst, u32 rows, u32 cols, u32 is_log)
{
    __shared__ float smem[8];
    u32 r = bid_x();
    if (r >= rows || cols == 0u) return;
    u32 tx = tid_x();
    const float *xr = x + (u64)r * cols;
    float *dr = dst + (u64)r * cols;

    float mx = -3.402823466e+38f;
    for (u32 j = tx; j < cols; j += 256u) {
        float v = xr[j];
        if (v > mx) mx = v;
    }
    mx = block256_max_f32(mx, smem);

    float s = 0.0f;
    for (u32 j = tx; j < cols; j += 256u) {
        float ev = ptx_expf(xr[j] - mx);
        if (!is_log) dr[j] = ev;
        s += ev;
    }
    float total = block256_sum_f32(s, smem);
    if (is_log) {
        float lz = mx + ptx_logf(total);
        for (u32 j = tx; j < cols; j += 256u) {
            dr[j] = xr[j] - lz;
        }
    } else {
        float inv = 1.0f / total;
        for (u32 j = tx; j < cols; j += 256u) {
            dr[j] *= inv;
        }
    }
}

extern "C" __global__ void xu_argmax_f32(
    const float *x, float *dst, u32 rows, u32 cols)
{
    __shared__ float smem_v[8];
    __shared__ u32 smem_i[8];
    u32 r = bid_x();
    if (r >= rows || cols == 0u) return;
    u32 tx = tid_x();
    u32 lane = tx & 31u;
    u32 warp = tx >> 5;
    const float *xr = x + (u64)r * cols;

    float bv = -3.402823466e+38f;
    u32 bi = 0xFFFFFFFFu;
    for (u32 j = tx; j < cols; j += 256u) {
        float v = xr[j];
        if (v > bv || (v == bv && j < bi)) { bv = v; bi = j; }
    }
    // Warp reduction with lowest-index tie break
    for (u32 delta = 16u; delta > 0u; delta >>= 1) {
        float ov = ptx_shfl_down_f32(bv, delta);
        u32 oi = (u32)__nvvm_shfl_sync_down_i32(0xffffffffu, (int)bi, (int)delta, 0x1f);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { smem_v[warp] = bv; smem_i[warp] = bi; }
    ptx_bar0();
    if (tx == 0u) {
        float fv = smem_v[0];
        u32 fi = smem_i[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (smem_v[w] > fv || (smem_v[w] == fv && smem_i[w] < fi)) {
                fv = smem_v[w];
                fi = smem_i[w];
            }
        }
        dst[r] = (float)(fi == 0xFFFFFFFFu ? 0u : fi);
    }
}

// ===========================================================================
// 5. RoPE
// ===========================================================================
extern "C" __global__ void xu_rope_f32(
    const float *x, float *dst, u32 seq, u32 cols, u32 nh, u32 hd,
    u32 pos_off, float log_theta, u32 interleaved)
{
    u32 half = hd >> 1;
    u64 total = (u64)seq * nh * half;
    u64 idx = (u64)bid_x() * bdim_x() + tid_x();
    if (idx >= total) return;

    u32 j = (u32)(idx % half);
    u64 tmp = idx / half;
    u32 h = (u32)(tmp % nh);
    u32 r = (u32)(tmp / nh);

    float freq = ptx_expf(-log_theta * ((float)(2u * j) / (float)hd));
    float ang = (float)(pos_off + r) * freq;
    float co = ptx_cosf(ang);
    float si = ptx_sinf(ang);

    u64 base = (u64)r * cols + (u64)h * hd;
    u32 i0 = interleaved ? (2u * j) : j;
    u32 i1 = interleaved ? (2u * j + 1u) : (half + j);
    float v0 = x[base + i0];
    float v1 = x[base + i1];
    dst[base + i0] = v0 * co - v1 * si;
    dst[base + i1] = v0 * si + v1 * co;
}

extern "C" __global__ void xu_rope_freqs_f32(
    const float *x, const float *fr, float *dst, u32 seq, u32 cols,
    u32 nh, u32 hd, u32 pos_off, float scale)
{
    u32 half = hd >> 1;
    u64 total = (u64)seq * nh * half;
    u64 idx = (u64)bid_x() * bdim_x() + tid_x();
    if (idx >= total) return;

    u32 j = (u32)(idx % half);
    u64 tmp = idx / half;
    u32 h = (u32)(tmp % nh);
    u32 r = (u32)(tmp / nh);

    float ang = (float)(pos_off + r) * fr[j];
    float co = ptx_cosf(ang) * scale;
    float si = ptx_sinf(ang) * scale;

    u64 base = (u64)r * cols + (u64)h * hd;
    float v0 = x[base + j];
    float v1 = x[base + half + j];
    dst[base + j] = v0 * co - v1 * si;
    dst[base + half + j] = v0 * si + v1 * co;
}

extern "C" __global__ void xu_rope_yarn_f32(
    const float *x, float *dst, u32 seq, u32 cols, u32 nh, u32 hd, u32 rdim,
    u32 pos_off, u32 il, float log_theta, float eff_scale,
    u32 use_ntk, float low, float high, float mscale)
{
    u32 half_hd = hd >> 1;
    u32 half_r = rdim >> 1;
    u64 total = (u64)seq * nh * half_hd;
    u64 idx = (u64)bid_x() * bdim_x() + tid_x();
    if (idx >= total) return;

    u32 j = (u32)(idx % half_hd);
    u64 tmp = idx / half_hd;
    u32 h = (u32)(tmp % nh);
    u32 r = (u32)(tmp / nh);

    u64 base = (u64)r * cols + (u64)h * hd;
    if (j >= half_r) {
        dst[base + 2u * j] = x[base + 2u * j];
        dst[base + 2u * j + 1u] = x[base + 2u * j + 1u];
        return;
    }

    float base_f = ptx_expf(-log_theta * ((float)(2u * j) / (float)rdim));
    float freq = base_f / eff_scale;
    if (use_ntk) {
        float ramp = ((float)j - low) / (high - low);
        if (ramp < 0.0f) ramp = 0.0f;
        if (ramp > 1.0f) ramp = 1.0f;
        float gamma = 1.0f - ramp;
        freq = (1.0f - gamma) * (base_f / eff_scale) + gamma * base_f;
    }
    float ang = (float)(pos_off + r) * freq;
    float co = ptx_cosf(ang) * mscale;
    float si = ptx_sinf(ang) * mscale;
    u32 i0 = il ? (2u * j) : j;
    u32 i1 = il ? (2u * j + 1u) : (half_r + j);
    float v0 = x[base + i0];
    float v1 = x[base + i1];
    dst[base + i0] = v0 * co - v1 * si;
    dst[base + i1] = v0 * si + v1 * co;
}

// ===========================================================================
// 6. KV Cache & Online-Softmax Attention (1 warp per (qr, head), hd <= 256)
// ===========================================================================
extern "C" __global__ void xu_kv_append_f16(
    const float *src, u16 *cache, u32 n, u32 dst_elem_off)
{
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) cache[(u64)dst_elem_off + i] = ptx_f32_to_f16(src[i]);
}

extern "C" __global__ void xu_kv_append_f32(
    const float *src, float *cache, u32 n, u32 dst_elem_off)
{
    u32 i = bid_x() * bdim_x() + tid_x();
    if (i < n) cache[(u64)dst_elem_off + i] = src[i];
}

extern "C" __global__ void xu_attention_f16(
    const float *Q, const u16 *K, const u16 *V, float *O,
    u32 seq_len, u32 kv_len, u32 n_heads, u32 n_kv_heads, u32 hd,
    float scale, u32 is_bidir)
{
    u32 lane = tid_x();
    u32 h = bid_x();
    u32 qr = bid_y();
    if (h >= n_heads || qr >= seq_len || kv_len == 0u) return;

    u32 kv_mul = n_heads / n_kv_heads;
    u32 kvh = h / kv_mul;
    u32 q_stride = n_heads * hd;
    u32 kv_stride = n_kv_heads * hd;
    u32 max_t = is_bidir ? (kv_len - 1u) : ((kv_len - seq_len) + qr);

    const float *qp = Q + (u64)qr * q_stride + (u64)h * hd;
    float *op = O + (u64)qr * q_stride + (u64)h * hd;

    float q_reg[8];
    float acc[8];
    for (u32 s = 0; s < 8u; ++s) {
        u32 d = lane + s * 32u;
        q_reg[s] = (d < hd) ? qp[d] : 0.0f;
        acc[s] = 0.0f;
    }

    float rmax = -3.402823466e+38f;
    float lsum = 0.0f;

    for (u32 t = 0; t <= max_t; ++t) {
        const u16 *kp = K + (u64)t * kv_stride + (u64)kvh * hd;
        const u16 *vp = V + (u64)t * kv_stride + (u64)kvh * hd;

        float dot = 0.0f;
        for (u32 s = 0; s < 8u; ++s) {
            u32 d = lane + s * 32u;
            if (d < hd) dot += q_reg[s] * ptx_f16_to_f32(kp[d]);
        }
        dot = ptx_warp_sum_f32(dot);
        float sc = ptx_shfl_idx0_f32(dot) * scale;

        float alpha = 0.0f;
        float p = 1.0f;
        if (t == 0u) {
            rmax = sc;
            lsum = 1.0f;
        } else {
            float nm = sc > rmax ? sc : rmax;
            alpha = ptx_expf(rmax - nm);
            p = ptx_expf(sc - nm);
            lsum = lsum * alpha + p;
            rmax = nm;
        }
        for (u32 s = 0; s < 8u; ++s) {
            u32 d = lane + s * 32u;
            if (d < hd) {
                float vv = ptx_f16_to_f32(vp[d]);
                acc[s] = (t == 0u ? 0.0f : acc[s] * alpha) + p * vv;
            }
        }
    }

    float inv = 1.0f / lsum;
    for (u32 s = 0; s < 8u; ++s) {
        u32 d = lane + s * 32u;
        if (d < hd) op[d] = acc[s] * inv;
    }
}

extern "C" __global__ void xu_attention_f32(
    const float *Q, const float *K, const float *V, float *O,
    u32 seq_len, u32 kv_len, u32 n_heads, u32 n_kv_heads, u32 hd,
    float scale, u32 is_bidir)
{
    u32 lane = tid_x();
    u32 h = bid_x();
    u32 qr = bid_y();
    if (h >= n_heads || qr >= seq_len || kv_len == 0u) return;

    u32 kv_mul = n_heads / n_kv_heads;
    u32 kvh = h / kv_mul;
    u32 q_stride = n_heads * hd;
    u32 kv_stride = n_kv_heads * hd;
    u32 max_t = is_bidir ? (kv_len - 1u) : ((kv_len - seq_len) + qr);

    const float *qp = Q + (u64)qr * q_stride + (u64)h * hd;
    float *op = O + (u64)qr * q_stride + (u64)h * hd;

    float q_reg[8];
    float acc[8];
    for (u32 s = 0; s < 8u; ++s) {
        u32 d = lane + s * 32u;
        q_reg[s] = (d < hd) ? qp[d] : 0.0f;
        acc[s] = 0.0f;
    }

    float rmax = -3.402823466e+38f;
    float lsum = 0.0f;

    for (u32 t = 0; t <= max_t; ++t) {
        const float *kp = K + (u64)t * kv_stride + (u64)kvh * hd;
        const float *vp = V + (u64)t * kv_stride + (u64)kvh * hd;

        float dot = 0.0f;
        for (u32 s = 0; s < 8u; ++s) {
            u32 d = lane + s * 32u;
            if (d < hd) dot += q_reg[s] * kp[d];
        }
        dot = ptx_warp_sum_f32(dot);
        float sc = ptx_shfl_idx0_f32(dot) * scale;

        float alpha = 0.0f;
        float p = 1.0f;
        if (t == 0u) {
            rmax = sc;
            lsum = 1.0f;
        } else {
            float nm = sc > rmax ? sc : rmax;
            alpha = ptx_expf(rmax - nm);
            p = ptx_expf(sc - nm);
            lsum = lsum * alpha + p;
            rmax = nm;
        }
        for (u32 s = 0; s < 8u; ++s) {
            u32 d = lane + s * 32u;
            if (d < hd) {
                acc[s] = (t == 0u ? 0.0f : acc[s] * alpha) + p * vp[d];
            }
        }
    }

    float inv = 1.0f / lsum;
    for (u32 s = 0; s < 8u; ++s) {
        u32 d = lane + s * 32u;
        if (d < hd) op[d] = acc[s] * inv;
    }
}

// ===========================================================================
// 7. AudioVAE Neural Vocoder Ops
// ===========================================================================
extern "C" __global__ void xu_conv1d_f32(
    const float *X, const float *W, const float *B, float *Y,
    u32 c_in, u32 l_in, u32 c_out, u32 l_out,
    u32 ks, u32 st, i32 pad, u32 dl, u32 groups, u32 has_bias)
{
    u32 lo = bid_x() * bdim_x() + tid_x();
    u32 co = bid_y();
    if (co >= c_out || lo >= l_out) return;

    u32 ic_pg = c_in / groups;
    u32 oc_pg = c_out / groups;
    u32 gr = co / oc_pg;
    u32 ic_base = gr * ic_pg;
    u64 w_stride = (u64)ic_pg * ks;

    float acc = has_bias ? B[co] : 0.0f;
    const float *wrow = W + (u64)co * w_stride;
    i64 base_ti = (i64)lo * (i64)st - (i64)pad;

    for (u32 ic = 0; ic < ic_pg; ++ic) {
        const float *xrow = X + (u64)(ic_base + ic) * l_in;
        const float *wk = wrow + (u64)ic * ks;
        for (u32 k = 0; k < ks; ++k) {
            i64 ti = base_ti + (i64)k * (i64)dl;
            if (ti >= 0 && ti < (i64)l_in) {
                acc += xrow[(u64)ti] * wk[k];
            }
        }
    }
    Y[(u64)co * l_out + lo] = acc;
}

extern "C" __global__ void xu_conv_transpose1d_f32(
    const float *X, const float *W, const float *B, float *Y,
    u32 c_in, u32 l_in, u32 c_out, u32 l_out,
    u32 ks, u32 st, i32 pad, u32 groups, u32 has_bias)
{
    // Gather-based inversion: zero atomics, zero temp U buffer.
    u32 lo = bid_x() * bdim_x() + tid_x();
    u32 co = bid_y();
    if (co >= c_out || lo >= l_out) return;

    u32 ic_pg = c_in / groups;
    u32 oc_pg = c_out / groups;
    u32 gr = co / oc_pg;
    u32 oc_loc = co - gr * oc_pg;
    u32 ic_base = gr * ic_pg;
    u64 w_stride = (u64)oc_pg * ks;

    float acc = has_bias ? B[co] : 0.0f;
    i32 num = (i32)lo + pad;
    if (num >= 0) {
        u32 k_start = (u32)(num % (i32)st);
        for (u32 k = k_start; k < ks; k += st) {
            if ((i32)k > num) break;
            u32 li = (u32)((num - (i32)k) / (i32)st);
            if (li >= l_in) continue;
            u64 w_off = (u64)oc_loc * ks + k;
            for (u32 ic = 0; ic < ic_pg; ++ic) {
                u32 ci = ic_base + ic;
                acc += X[(u64)ci * l_in + li] * W[(u64)ci * w_stride + w_off];
            }
        }
    }
    Y[(u64)co * l_out + lo] = acc;
}

extern "C" __global__ void xu_conv_transpose1d_fold_f32(
    const float *U, const float *B, float *Y,
    u32 c_out, u32 l_in, u32 l_out, u32 ks, u32 st, i32 pad, u32 has_bias)
{
    u32 lo = bid_x() * bdim_x() + tid_x();
    u32 co = bid_y();
    if (lo >= l_out || co >= c_out) return;
    float acc = has_bias ? B[co] : 0.0f;
    i32 num = (i32)lo + pad;
    if (num >= 0) {
        u32 k_start = (u32)(num % (i32)st);
        for (u32 k = k_start; k < ks; k += st) {
            if ((i32)k > num) break;
            u32 li = (u32)((num - (i32)k) / (i32)st);
            if (li < l_in) acc += U[((u64)co * ks + k) * l_in + li];
        }
    }
    Y[(u64)co * l_out + lo] = acc;
}

extern "C" __global__ void xu_snake_f32(
    const float *X, const float *A, const float *B, float *Y, u32 rows, u32 cols)
{
    u32 col = bid_x() * bdim_x() + tid_x();
    u32 r = bid_y();
    if (r >= rows || col >= cols) return;

    u64 idx = (u64)r * cols + col;
    float av = A[r];
    float inv_b = 1.0f / (B[r] + 1e-9f);
    float v = X[idx];
    float sn = ptx_sinf(av * v);
    Y[idx] = v + (sn * sn) * inv_b;
}

// ===========================================================================
// 8. Embedding & Quantized GEMV (GGUF LLM)
// ===========================================================================
extern "C" __global__ void xu_embedding_f32(
    const float *tbl, const i32 *ids, float *dst, u32 rows, u32 cols)
{
    u64 total = (u64)rows * cols;
    u64 idx = (u64)bid_x() * bdim_x() + tid_x();
    if (idx >= total) return;
    u32 r = (u32)(idx / cols);
    u32 col = (u32)(idx % cols);
    u32 src_r = (u32)ids[r];
    dst[idx] = tbl[(u64)src_r * cols + col];
}

extern "C" __global__ void xu_gemv_q4_0_f32(
    const float *X, const u8 *W, float *C, u32 M, u32 N, u32 K, u32 w_rb)
{
    u32 lane = tid_x();
    u32 n = bid_x() * 4u + tid_y();
    u32 m = bid_y();
    bool valid = (m < M && n < N);

    float acc = 0.0f;
    if (valid) {
        const float *xp = X + (u64)m * K;
        const u8 *rp = W + (u64)n * w_rb;
        u32 nb = K >> 5;
        for (u32 b = lane; b < nb; b += 32u) {
            const u8 *blk = rp + (u64)b * 18u;
            float d = ptx_f16_to_f32(rd_u16_le_d(blk));
            const float *xb = xp + ((u64)b << 5);
            float bs = 0.0f;
            for (u32 j = 0; j < 16u; ++j) {
                u8 bv = blk[2u + j];
                bs += (float)((i32)(bv & 15u) - 8) * xb[j]
                    + (float)((i32)(bv >> 4) - 8) * xb[16u + j];
            }
            acc += bs * d;
        }
    }
    acc = ptx_warp_sum_f32(acc);
    if (valid && lane == 0u) C[(u64)m * N + n] = acc;
}

extern "C" __global__ void xu_gemv_q8_0_f32(
    const float *X, const u8 *W, float *C, u32 M, u32 N, u32 K, u32 w_rb)
{
    u32 lane = tid_x();
    u32 n = bid_x() * 4u + tid_y();
    u32 m = bid_y();
    bool valid = (m < M && n < N);

    float acc = 0.0f;
    if (valid) {
        const float *xp = X + (u64)m * K;
        const u8 *rp = W + (u64)n * w_rb;
        u32 nb = K >> 5;
        for (u32 b = lane; b < nb; b += 32u) {
            const u8 *blk = rp + (u64)b * 34u;
            float d = ptx_f16_to_f32(rd_u16_le_d(blk));
            const float *xb = xp + ((u64)b << 5);
            float bs = 0.0f;
            for (u32 j = 0; j < 32u; ++j) {
                bs += (float)((i8)blk[2u + j]) * xb[j];
            }
            acc += bs * d;
        }
    }
    acc = ptx_warp_sum_f32(acc);
    if (valid && lane == 0u) C[(u64)m * N + n] = acc;
}

extern "C" __global__ void xu_gemv_q4_k_f32(
    const float *X, const u8 *W, float *C, u32 M, u32 N, u32 K, u32 w_rb)
{
    u32 lane = tid_x();
    u32 n = bid_x() * 4u + tid_y();
    u32 m = bid_y();
    bool valid = (m < M && n < N);

    float acc = 0.0f;
    if (valid) {
        const float *xp = X + (u64)m * K;
        const u8 *rp = W + (u64)n * w_rb;
        u32 nb = K >> 8;
        for (u32 b = lane; b < nb; b += 32u) {
            const u8 *blk = rp + (u64)b * 144u;
            float d = ptx_f16_to_f32(rd_u16_le_d(blk));
            float dmin = ptx_f16_to_f32(rd_u16_le_d(blk + 2u));
            const u8 *sc = blk + 4u;
            const u8 *qs = blk + 16u;
            const float *xb = xp + ((u64)b << 8);
            for (u32 c = 0; c < 4u; ++c) {
                u32 is0 = c << 1, is1 = is0 + 1u;
                u8 sc1, m1, sc2, m2;
                if (c < 2u) {
                    sc1 = sc[is0] & 63u; m1 = sc[is0 + 4u] & 63u;
                    sc2 = sc[is1] & 63u; m2 = sc[is1 + 4u] & 63u;
                } else {
                    sc1 = (u8)((sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6) << 4));
                    m1  = (u8)((sc[is0 + 4u] >> 4)  | ((sc[is0]      >> 6) << 4));
                    sc2 = (u8)((sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6) << 4));
                    m2  = (u8)((sc[is1 + 4u] >> 4)  | ((sc[is1]      >> 6) << 4));
                }
                float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                float d2 = d * (float)sc2, min2 = dmin * (float)m2;
                const float *xc = xb + (c << 6);
                for (u32 l = 0; l < 32u; ++l) {
                    u8 qv = qs[(c << 5) + l];
                    acc += (d1 * (float)(qv & 15u) - min1) * xc[l]
                         + (d2 * (float)(qv >> 4)  - min2) * xc[32u + l];
                }
            }
        }
    }
    acc = ptx_warp_sum_f32(acc);
    if (valid && lane == 0u) C[(u64)m * N + n] = acc;
}

extern "C" __global__ void xu_gemv_q6_k_f32(
    const float *X, const u8 *W, float *C, u32 M, u32 N, u32 K, u32 w_rb)
{
    u32 lane = tid_x();
    u32 n = bid_x() * 4u + tid_y();
    u32 m = bid_y();
    bool valid = (m < M && n < N);

    float acc = 0.0f;
    if (valid) {
        const float *xp = X + (u64)m * K;
        const u8 *rp = W + (u64)n * w_rb;
        u32 nb = K >> 8;
        for (u32 b = lane; b < nb; b += 32u) {
            const u8 *blk = rp + (u64)b * 210u;
            float d = ptx_f16_to_f32(rd_u16_le_d(blk + 208u));
            const u8 *ql = blk;
            const u8 *qh = blk + 128u;
            const i8 *sc = (const i8 *)(blk + 192u);
            const float *xb = xp + ((u64)b << 8);
            float bsum = 0.0f;
            for (u32 h = 0; h < 2u; ++h) {
                const u8 *qlp = ql + (h << 6);
                const u8 *qhp = qh + (h << 5);
                const i8 *scp = sc + (h << 3);
                const float *yp = xb + (h << 7);
                for (u32 l = 0; l < 32u; ++l) {
                    u32 is = l >> 4;
                    u8 ql0 = qlp[l], ql1 = qlp[32u + l], qhv = qhp[l];
                    i32 q1 = (i32)((ql0 & 15u) | ((qhv & 3u) << 4)) - 32;
                    i32 q2 = (i32)((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32;
                    i32 q3 = (i32)(((ql0 >> 4) & 15u) | (((qhv >> 4) & 3u) << 4)) - 32;
                    i32 q4 = (i32)(((ql1 >> 4) & 15u) | (((qhv >> 6) & 3u) << 4)) - 32;
                    bsum += (float)((i32)scp[is] * q1) * yp[l]
                          + (float)((i32)scp[is + 2u] * q2) * yp[l + 32u]
                          + (float)((i32)scp[is + 4u] * q3) * yp[l + 64u]
                          + (float)((i32)scp[is + 6u] * q4) * yp[l + 96u];
                }
            }
            acc += d * bsum;
        }
    }
    acc = ptx_warp_sum_f32(acc);
    if (valid && lane == 0u) C[(u64)m * N + n] = acc;
}
