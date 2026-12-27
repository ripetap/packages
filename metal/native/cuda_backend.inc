// Dynamic NVIDIA CUDA Driver API backend for Windows x64 xu_metal.dll
// Zero CUDA Toolkit / zero NVRTC / zero cuBLAS required — loads nvcuda.dll at runtime
// and JIT-loads precompiled PTX 6.4 (sm_61) embedded via cuda_kernels_ptx.inc.
//
// Included inside namespace { ... } in cpu_backend.cpp when XM_ENABLE_CUDA is defined.

#if defined(XM_ENABLE_CUDA) && defined(_WIN32)

#include <cstdio>
#include <string>

#include "cuda_kernels_ptx.inc"

#define XU_CU_API __stdcall

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = void *;
using CUmodule = void *;
using CUfunction = void *;
using CUstream = void *;
using CUjit_option = int;

static constexpr CUresult XU_CUDA_SUCCESS = 0;
static constexpr unsigned int XU_CU_STREAM_NON_BLOCKING = 1u;
static constexpr unsigned int XU_CU_CTX_SCHED_BLOCKING_SYNC = 0x04u;
static constexpr int XU_CU_DEVICE_ATTR_CC_MAJOR = 75;
static constexpr int XU_CU_DEVICE_ATTR_CC_MINOR = 76;
static constexpr CUjit_option XU_CU_JIT_ERROR_LOG_BUFFER = 5;
static constexpr CUjit_option XU_CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

using PFN_cuInit = CUresult(XU_CU_API *)(unsigned int);
using PFN_cuDeviceGetCount = CUresult(XU_CU_API *)(int *);
using PFN_cuDeviceGet = CUresult(XU_CU_API *)(CUdevice *, int);
using PFN_cuDeviceGetName = CUresult(XU_CU_API *)(char *, int, CUdevice);
using PFN_cuDeviceGetAttribute = CUresult(XU_CU_API *)(int *, int, CUdevice);
using PFN_cuDeviceTotalMem_v2 = CUresult(XU_CU_API *)(size_t *, CUdevice);
using PFN_cuCtxCreate_v2 = CUresult(XU_CU_API *)(CUcontext *, unsigned int, CUdevice);
using PFN_cuCtxDestroy_v2 = CUresult(XU_CU_API *)(CUcontext);
using PFN_cuCtxGetCurrent = CUresult(XU_CU_API *)(CUcontext *);
using PFN_cuCtxSetCurrent = CUresult(XU_CU_API *)(CUcontext);
using PFN_cuMemAlloc_v2 = CUresult(XU_CU_API *)(CUdeviceptr *, size_t);
using PFN_cuMemFree_v2 = CUresult(XU_CU_API *)(CUdeviceptr);
using PFN_cuMemGetInfo_v2 = CUresult(XU_CU_API *)(size_t *, size_t *);
using PFN_cuMemcpyHtoD_v2 = CUresult(XU_CU_API *)(CUdeviceptr, const void *, size_t);
using PFN_cuMemcpyDtoH_v2 = CUresult(XU_CU_API *)(void *, CUdeviceptr, size_t);
using PFN_cuMemsetD8_v2 = CUresult(XU_CU_API *)(CUdeviceptr, unsigned char, size_t);
using PFN_cuMemsetD8Async = CUresult(XU_CU_API *)(CUdeviceptr, unsigned char, size_t, CUstream);
using PFN_cuModuleLoadDataEx = CUresult(XU_CU_API *)(CUmodule *, const void *, unsigned int, CUjit_option *, void **);
using PFN_cuModuleUnload = CUresult(XU_CU_API *)(CUmodule);
using PFN_cuModuleGetFunction = CUresult(XU_CU_API *)(CUfunction *, CUmodule, const char *);
using PFN_cuLaunchKernel = CUresult(XU_CU_API *)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **);
using PFN_cuStreamCreate = CUresult(XU_CU_API *)(CUstream *, unsigned int);
using PFN_cuStreamDestroy_v2 = CUresult(XU_CU_API *)(CUstream);
using PFN_cuStreamSynchronize = CUresult(XU_CU_API *)(CUstream);

struct CudaKernels {
    CUfunction gemv_f16_nt = nullptr;
    CUfunction gemv_f32_nt = nullptr;
    CUfunction gemm_f16_nt = nullptr;
    CUfunction gemm_f16_nt_sm = nullptr;
    CUfunction gemm_f16_nn = nullptr;
    CUfunction gemm_f32_nt = nullptr;
    CUfunction gemm_f32_nn = nullptr;
    CUfunction gemm_f32_tn = nullptr;
    CUfunction f16_to_f32 = nullptr;
    CUfunction f32_to_f16 = nullptr;
    CUfunction add_f32 = nullptr;
    CUfunction add_row_bias_f32 = nullptr;
    CUfunction mul_f32 = nullptr;
    CUfunction swiglu_f32 = nullptr;
    CUfunction geglu_f32 = nullptr;
    CUfunction gelu_f32 = nullptr;
    CUfunction silu_f32 = nullptr;
    CUfunction scale_f32 = nullptr;
    CUfunction leaky_relu_f32 = nullptr;
    CUfunction tanh_f32 = nullptr;
    CUfunction rmsnorm_f32 = nullptr;
    CUfunction add_rmsnorm_f32 = nullptr;
    CUfunction layernorm_f32 = nullptr;
    CUfunction qk_norm_f32 = nullptr;
    CUfunction adaln_f32 = nullptr;
    CUfunction softmax_f32 = nullptr;
    CUfunction argmax_f32 = nullptr;
    CUfunction rope_f32 = nullptr;
    CUfunction rope_freqs_f32 = nullptr;
    CUfunction rope_yarn_f32 = nullptr;
    CUfunction kv_append_f16 = nullptr;
    CUfunction kv_append_f32 = nullptr;
    CUfunction attention_f16 = nullptr;
    CUfunction attention_f32 = nullptr;
    CUfunction conv1d_f32 = nullptr;
    CUfunction conv_transpose1d_f32 = nullptr;
    CUfunction conv_transpose1d_fold_f32 = nullptr;
    CUfunction snake_f32 = nullptr;
    CUfunction embedding_f32 = nullptr;
    CUfunction gemv_q4_0_f32 = nullptr;
    CUfunction gemv_q8_0_f32 = nullptr;
    CUfunction gemv_q4_k_f32 = nullptr;
    CUfunction gemv_q6_k_f32 = nullptr;
};

struct CudaPoolEntry {
    uint64_t ptr = 0;
    size_t cap = 0;
};

static constexpr size_t CUDA_POOL_MAX_ENTRY = 48ULL * 1024ULL * 1024ULL;
static constexpr size_t CUDA_POOL_MAX_BYTES = 160ULL * 1024ULL * 1024ULL;

struct CudaState {
    bool init_done = false;
    bool active = false;
    bool stream_dirty = false;
    bool oom_logged = false;
    bool pending_sync_err = false;
    CUresult last_sync_err = XU_CUDA_SUCCESS;
    HMODULE lib = nullptr;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUstream stream = nullptr;
    int cc_major = 0;
    int cc_minor = 0;
    size_t total_vram = 0;
    size_t reserve_bytes = 256ULL * 1024ULL * 1024ULL;
    CUdeviceptr scratch_ids = 0;
    size_t scratch_ids_cap = 0;
    std::vector<CudaPoolEntry> pool;
    size_t pool_bytes = 0;
    std::string device_name;
    CudaKernels k;

    PFN_cuInit cuInit = nullptr;
    PFN_cuDeviceGetCount cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet cuDeviceGet = nullptr;
    PFN_cuDeviceGetName cuDeviceGetName = nullptr;
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PFN_cuDeviceTotalMem_v2 cuDeviceTotalMem_v2 = nullptr;
    PFN_cuCtxCreate_v2 cuCtxCreate_v2 = nullptr;
    PFN_cuCtxDestroy_v2 cuCtxDestroy_v2 = nullptr;
    PFN_cuCtxGetCurrent cuCtxGetCurrent = nullptr;
    PFN_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
    PFN_cuMemAlloc_v2 cuMemAlloc_v2 = nullptr;
    PFN_cuMemFree_v2 cuMemFree_v2 = nullptr;
    PFN_cuMemGetInfo_v2 cuMemGetInfo_v2 = nullptr;
    PFN_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2 = nullptr;
    PFN_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2 = nullptr;
    PFN_cuMemsetD8_v2 cuMemsetD8_v2 = nullptr;
    PFN_cuMemsetD8Async cuMemsetD8Async = nullptr;
    PFN_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PFN_cuModuleUnload cuModuleUnload = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuLaunchKernel cuLaunchKernel = nullptr;
    PFN_cuStreamCreate cuStreamCreate = nullptr;
    PFN_cuStreamDestroy_v2 cuStreamDestroy_v2 = nullptr;
    PFN_cuStreamSynchronize cuStreamSynchronize = nullptr;
};

static CudaState g_cuda;

static inline bool cuda_active() {
    return g_cuda.active;
}

static void cuda_pool_trim_locked(size_t target_bytes);

static void cuda_teardown_locked() {
    if (g_cuda.ctx && g_cuda.cuCtxSetCurrent) {
        g_cuda.cuCtxSetCurrent(g_cuda.ctx);
    }
    cuda_pool_trim_locked(0);
    if (g_cuda.scratch_ids && g_cuda.cuMemFree_v2) {
        g_cuda.cuMemFree_v2(g_cuda.scratch_ids);
        g_cuda.scratch_ids = 0;
        g_cuda.scratch_ids_cap = 0;
    }
    if (g_cuda.stream && g_cuda.cuStreamDestroy_v2) {
        g_cuda.cuStreamDestroy_v2(g_cuda.stream);
        g_cuda.stream = nullptr;
    }
    if (g_cuda.mod && g_cuda.cuModuleUnload) {
        g_cuda.cuModuleUnload(g_cuda.mod);
        g_cuda.mod = nullptr;
    }
    if (g_cuda.ctx && g_cuda.cuCtxDestroy_v2) {
        g_cuda.cuCtxDestroy_v2(g_cuda.ctx);
        g_cuda.ctx = nullptr;
    }
    g_cuda.active = false;
    g_cuda.stream_dirty = false;
}

static void cuda_ensure_init_locked();

static inline void cuda_bind_ctx() {
    if (!g_cuda.active) return;
    CUcontext cur = nullptr;
    if (g_cuda.cuCtxGetCurrent(&cur) != XU_CUDA_SUCCESS || cur != g_cuda.ctx) {
        CUresult cr = g_cuda.cuCtxSetCurrent(g_cuda.ctx);
        if (cr != XU_CUDA_SUCCESS) {
            std::fprintf(stderr, "[xu_metal] cuCtxSetCurrent failed: %d\n", cr);
            std::fflush(stderr);
        }
    }
}

static inline bool cuda_sync_stream(bool consume_err = true) {
    if (!g_cuda.active) {
        if (consume_err && g_cuda.pending_sync_err) {
            g_cuda.pending_sync_err = false;
            return false;
        }
        return true;
    }
    if (!g_cuda.stream_dirty) return true;
    cuda_bind_ctx();
    CUresult r = g_cuda.cuStreamSynchronize(g_cuda.stream);
    g_cuda.stream_dirty = false;
    if (r != XU_CUDA_SUCCESS) {
        g_cuda.last_sync_err = r;
        if (!consume_err) g_cuda.pending_sync_err = true;
        g_cuda.active = false;
        std::fprintf(stderr, "[xu_metal] cuStreamSynchronize failed (%d); disabling CUDA context\n", r);
        std::fflush(stderr);
        return false;
    }
    return true;
}

static bool cuda_load_syms(HMODULE lib) {
#define LOAD_CU(name) do { \
    g_cuda.name = reinterpret_cast<PFN_##name>(GetProcAddress(lib, #name)); \
    if (!g_cuda.name) { std::fprintf(stderr, "[xu_metal] missing CUDA symbol: %s\n", #name); return false; } \
} while (0)
    LOAD_CU(cuInit);
    LOAD_CU(cuDeviceGetCount);
    LOAD_CU(cuDeviceGet);
    LOAD_CU(cuDeviceGetName);
    LOAD_CU(cuDeviceGetAttribute);
    g_cuda.cuDeviceTotalMem_v2 = reinterpret_cast<PFN_cuDeviceTotalMem_v2>(GetProcAddress(lib, "cuDeviceTotalMem_v2"));
    if (!g_cuda.cuDeviceTotalMem_v2)
        g_cuda.cuDeviceTotalMem_v2 = reinterpret_cast<PFN_cuDeviceTotalMem_v2>(GetProcAddress(lib, "cuDeviceTotalMem"));
    LOAD_CU(cuCtxCreate_v2);
    LOAD_CU(cuCtxDestroy_v2);
    LOAD_CU(cuCtxGetCurrent);
    LOAD_CU(cuCtxSetCurrent);
    LOAD_CU(cuMemAlloc_v2);
    LOAD_CU(cuMemFree_v2);
    g_cuda.cuMemGetInfo_v2 = reinterpret_cast<PFN_cuMemGetInfo_v2>(GetProcAddress(lib, "cuMemGetInfo_v2"));
    if (!g_cuda.cuMemGetInfo_v2)
        g_cuda.cuMemGetInfo_v2 = reinterpret_cast<PFN_cuMemGetInfo_v2>(GetProcAddress(lib, "cuMemGetInfo"));
    LOAD_CU(cuMemcpyHtoD_v2);
    LOAD_CU(cuMemcpyDtoH_v2);
    LOAD_CU(cuMemsetD8_v2);
    g_cuda.cuMemsetD8Async = reinterpret_cast<PFN_cuMemsetD8Async>(GetProcAddress(lib, "cuMemsetD8Async"));
    LOAD_CU(cuModuleLoadDataEx);
    LOAD_CU(cuModuleUnload);
    LOAD_CU(cuModuleGetFunction);
    LOAD_CU(cuLaunchKernel);
    LOAD_CU(cuStreamCreate);
    LOAD_CU(cuStreamDestroy_v2);
    LOAD_CU(cuStreamSynchronize);
#undef LOAD_CU
    return true;
}

static bool cuda_load_kernels() {
#define LOAD_K(field, name) do { \
    CUresult r = g_cuda.cuModuleGetFunction(&g_cuda.k.field, g_cuda.mod, name); \
    if (r != XU_CUDA_SUCCESS || !g_cuda.k.field) { \
        std::fprintf(stderr, "[xu_metal] cuModuleGetFunction(%s) failed: %d\n", name, r); \
        return false; \
    } \
} while (0)
    LOAD_K(gemv_f16_nt, "xu_gemv_f16_nt");
    LOAD_K(gemv_f32_nt, "xu_gemv_f32_nt");
    LOAD_K(gemm_f16_nt, "xu_gemm_f16_nt");
    LOAD_K(gemm_f16_nt_sm, "xu_gemm_f16_nt_sm");
    LOAD_K(gemm_f16_nn, "xu_gemm_f16_nn");
    LOAD_K(gemm_f32_nt, "xu_gemm_f32_nt");
    LOAD_K(gemm_f32_nn, "xu_gemm_f32_nn");
    LOAD_K(gemm_f32_tn, "xu_gemm_f32_tn");
    LOAD_K(f16_to_f32, "xu_f16_to_f32");
    LOAD_K(f32_to_f16, "xu_f32_to_f16");
    LOAD_K(add_f32, "xu_add_f32");
    LOAD_K(add_row_bias_f32, "xu_add_row_bias_f32");
    LOAD_K(mul_f32, "xu_mul_f32");
    LOAD_K(swiglu_f32, "xu_swiglu_f32");
    LOAD_K(geglu_f32, "xu_geglu_f32");
    LOAD_K(gelu_f32, "xu_gelu_f32");
    LOAD_K(silu_f32, "xu_silu_f32");
    LOAD_K(scale_f32, "xu_scale_f32");
    LOAD_K(leaky_relu_f32, "xu_leaky_relu_f32");
    LOAD_K(tanh_f32, "xu_tanh_f32");
    LOAD_K(rmsnorm_f32, "xu_rmsnorm_f32");
    LOAD_K(add_rmsnorm_f32, "xu_add_rmsnorm_f32");
    LOAD_K(layernorm_f32, "xu_layernorm_f32");
    LOAD_K(qk_norm_f32, "xu_qk_norm_f32");
    LOAD_K(adaln_f32, "xu_adaln_f32");
    LOAD_K(softmax_f32, "xu_softmax_f32");
    LOAD_K(argmax_f32, "xu_argmax_f32");
    LOAD_K(rope_f32, "xu_rope_f32");
    LOAD_K(rope_freqs_f32, "xu_rope_freqs_f32");
    LOAD_K(rope_yarn_f32, "xu_rope_yarn_f32");
    LOAD_K(kv_append_f16, "xu_kv_append_f16");
    LOAD_K(kv_append_f32, "xu_kv_append_f32");
    LOAD_K(attention_f16, "xu_attention_f16");
    LOAD_K(attention_f32, "xu_attention_f32");
    LOAD_K(conv1d_f32, "xu_conv1d_f32");
    LOAD_K(conv_transpose1d_f32, "xu_conv_transpose1d_f32");
    LOAD_K(conv_transpose1d_fold_f32, "xu_conv_transpose1d_fold_f32");
    LOAD_K(snake_f32, "xu_snake_f32");
    LOAD_K(embedding_f32, "xu_embedding_f32");
    LOAD_K(gemv_q4_0_f32, "xu_gemv_q4_0_f32");
    LOAD_K(gemv_q8_0_f32, "xu_gemv_q8_0_f32");
    LOAD_K(gemv_q4_k_f32, "xu_gemv_q4_k_f32");
    LOAD_K(gemv_q6_k_f32, "xu_gemv_q6_k_f32");
#undef LOAD_K
    return true;
}

static size_t cuda_pool_round(size_t bytes) {
    if (bytes <= 256u) return 256u;
    if (bytes <= 1024u) return 1024u;
    if (bytes <= 4096u) return 4096u;
    if (bytes <= 1024ULL * 1024ULL) {
        size_t p = 8192u;
        while (p < bytes) p <<= 1;
        return p;
    }
    if (bytes <= CUDA_POOL_MAX_ENTRY) {
        return (bytes + 0xFFFFFu) & ~size_t(0xFFFFFu);
    }
    return bytes;
}

static void cuda_pool_trim_locked(size_t target_bytes) {
    if (g_cuda.pool.empty() || g_cuda.pool_bytes <= target_bytes) return;
    cuda_sync_stream(false);
    if (g_cuda.ctx && g_cuda.cuCtxSetCurrent) g_cuda.cuCtxSetCurrent(g_cuda.ctx);
    while (!g_cuda.pool.empty() && g_cuda.pool_bytes > target_bytes) {
        CudaPoolEntry e = g_cuda.pool.front();
        g_cuda.pool.erase(g_cuda.pool.begin());
        if (g_cuda.pool_bytes >= e.cap) g_cuda.pool_bytes -= e.cap;
        else g_cuda.pool_bytes = 0;
        if (e.ptr && g_cuda.cuMemFree_v2) g_cuda.cuMemFree_v2((CUdeviceptr)e.ptr);
    }
}

static uint64_t cuda_alloc_raw(size_t bytes) {
    if (!g_cuda.active) return 0;
    cuda_bind_ctx();
    size_t alloc_sz = bytes < 64u ? 64u : bytes;
    size_t free_b = 0, tot_b = 0;
    if (g_cuda.cuMemGetInfo_v2 && g_cuda.cuMemGetInfo_v2(&free_b, &tot_b) == XU_CUDA_SUCCESS) {
        if (free_b <= g_cuda.reserve_bytes || alloc_sz > free_b - g_cuda.reserve_bytes) {
            if (g_cuda.pool_bytes > 0) {
                cuda_pool_trim_locked(0);
                g_cuda.cuMemGetInfo_v2(&free_b, &tot_b);
            }
            if (free_b <= g_cuda.reserve_bytes || alloc_sz > free_b - g_cuda.reserve_bytes) {
                if (!g_cuda.oom_logged) {
                    g_cuda.oom_logged = true;
                    std::fprintf(stderr, "[xu_metal] CUDA VRAM headroom low (free %llu MB, need %llu MB, reserve %llu MB, pool %llu MB); spilling to CPU\n",
                                 (unsigned long long)(free_b / (1024ULL * 1024ULL)),
                                 (unsigned long long)(alloc_sz / (1024ULL * 1024ULL)),
                                 (unsigned long long)(g_cuda.reserve_bytes / (1024ULL * 1024ULL)),
                                 (unsigned long long)(g_cuda.pool_bytes / (1024ULL * 1024ULL)));
                    std::fflush(stderr);
                }
                return 0;
            }
        }
    }
    CUdeviceptr ptr = 0;
    CUresult r = g_cuda.cuMemAlloc_v2(&ptr, alloc_sz);
    if ((r != XU_CUDA_SUCCESS || !ptr) && g_cuda.pool_bytes > 0) {
        cuda_pool_trim_locked(0);
        r = g_cuda.cuMemAlloc_v2(&ptr, alloc_sz);
    }
    if (r != XU_CUDA_SUCCESS || !ptr) return 0;
    return (uint64_t)ptr;
}

static void cuda_free_raw(uint64_t ptr) {
    if (!ptr || !g_cuda.active) return;
    cuda_sync_stream(false);
    cuda_bind_ctx();
    g_cuda.cuMemFree_v2((CUdeviceptr)ptr);
}

static uint64_t cuda_alloc_pooled(size_t bytes, size_t *out_cap) {
    if (out_cap) *out_cap = 0;
    if (!g_cuda.active) return 0;
    size_t cap = cuda_pool_round(bytes);
    if (cap <= CUDA_POOL_MAX_ENTRY) {
        for (size_t i = g_cuda.pool.size(); i > 0; --i) {
            CudaPoolEntry &e = g_cuda.pool[i - 1];
            if (e.cap == cap) {
                uint64_t ptr = e.ptr;
                if (g_cuda.pool_bytes >= e.cap) g_cuda.pool_bytes -= e.cap;
                else g_cuda.pool_bytes = 0;
                g_cuda.pool[i - 1] = g_cuda.pool.back();
                g_cuda.pool.pop_back();
                if (out_cap) *out_cap = cap;
                return ptr;
            }
        }
    }
    uint64_t ptr = cuda_alloc_raw(cap);
    if (ptr && out_cap) *out_cap = cap;
    return ptr;
}

static void cuda_free_pooled(uint64_t ptr, size_t cap) {
    if (!ptr || !g_cuda.active) return;
    if (cap > 0 && cap <= CUDA_POOL_MAX_ENTRY) {
        if (g_cuda.pool_bytes + cap > CUDA_POOL_MAX_BYTES) {
            cuda_pool_trim_locked(CUDA_POOL_MAX_BYTES / 2);
        }
        g_cuda.pool.push_back(CudaPoolEntry{ptr, cap});
        g_cuda.pool_bytes += cap;
        return;
    }
    cuda_free_raw(ptr);
}

static bool cuda_htod(uint64_t dst, const void *src, size_t bytes) {
    if (!g_cuda.active || !dst) return false;
    if (bytes == 0 || !src) return true;
    if (!cuda_sync_stream()) return false;
    cuda_bind_ctx();
    CUresult r = g_cuda.cuMemcpyHtoD_v2((CUdeviceptr)dst, src, bytes);
    if (r != XU_CUDA_SUCCESS) {
        std::fprintf(stderr, "[xu_metal] cuMemcpyHtoD_v2 failed: %d\n", r);
        std::fflush(stderr);
        return false;
    }
    return true;
}

static bool cuda_dtoh(void *dst, uint64_t src, size_t bytes) {
    if (!g_cuda.active || !src) return false;
    if (bytes == 0 || !dst) return true;
    if (!cuda_sync_stream()) return false;
    cuda_bind_ctx();
    CUresult r = g_cuda.cuMemcpyDtoH_v2(dst, (CUdeviceptr)src, bytes);
    if (r != XU_CUDA_SUCCESS) {
        std::fprintf(stderr, "[xu_metal] cuMemcpyDtoH_v2 failed: %d\n", r);
        std::fflush(stderr);
        return false;
    }
    return true;
}

static bool cuda_memset_zero(uint64_t dst, size_t bytes) {
    if (!g_cuda.active || !dst) return false;
    if (bytes == 0) return true;
    cuda_bind_ctx();
    if (g_cuda.cuMemsetD8Async) {
        CUresult r = g_cuda.cuMemsetD8Async((CUdeviceptr)dst, 0, bytes, g_cuda.stream);
        if (r == XU_CUDA_SUCCESS) { g_cuda.stream_dirty = true; return true; }
    }
    if (!cuda_sync_stream()) return false;
    CUresult r = g_cuda.cuMemsetD8_v2((CUdeviceptr)dst, 0, bytes);
    if (r != XU_CUDA_SUCCESS) {
        std::fprintf(stderr, "[xu_metal] cuMemsetD8_v2 failed: %d\n", r);
        std::fflush(stderr);
        return false;
    }
    return true;
}

static bool cuda_launch(CUfunction fn,
                        unsigned int gx, unsigned int gy, unsigned int gz,
                        unsigned int bx, unsigned int by, unsigned int bz,
                        void **args) {
    if (!g_cuda.active || !fn || gx == 0 || gy == 0 || gz == 0) return true;
    if (gy > 65535u || gz > 65535u) return false;
    cuda_bind_ctx();
    CUresult r = g_cuda.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0u, g_cuda.stream, args, nullptr);
    if (r != XU_CUDA_SUCCESS) {
        std::fprintf(stderr, "[xu_metal] cuLaunchKernel failed: %d (grid %u,%u,%u block %u,%u,%u)\n",
                     r, gx, gy, gz, bx, by, bz);
        std::fflush(stderr);
        return false;
    }
    g_cuda.stream_dirty = true;
    return true;
}

static inline unsigned int cu_div_up(unsigned int a, unsigned int b) {
    return (a + b - 1u) / b;
}

// ===========================================================================
// Kernel launch wrappers (parameter types MUST match cuda_kernels.cu exactly)
// ===========================================================================
static bool cu_gemm_f16(uint64_t c_p, uint64_t a_p, uint64_t b_p,
                        uint32_t M, uint32_t N, uint32_t K, bool tr_b) {
    if (M == 0 || N == 0) return true;
    if (K == 0) return cuda_memset_zero(c_p, (size_t)M * (size_t)N * 2);
    CUdeviceptr A = a_p, B = b_p, C = c_p;
    void *args[] = {&A, &B, &C, &M, &N, &K};
    if (tr_b && M <= 4u) {
        return cuda_launch(g_cuda.k.gemv_f16_nt, cu_div_up(N, 4u), 1u, 1u, 32u, 4u, 1u, args);
    }
    if (tr_b && M <= 16u) {
        return cuda_launch(g_cuda.k.gemm_f16_nt_sm, cu_div_up(N, 32u), cu_div_up(M, 16u), 1u, 16u, 8u, 1u, args);
    }
    CUfunction fn = tr_b ? g_cuda.k.gemm_f16_nt : g_cuda.k.gemm_f16_nn;
    return cuda_launch(fn, cu_div_up(N, 64u), cu_div_up(M, 64u), 1u, 16u, 16u, 1u, args);
}

static bool cu_gemm_f32(uint64_t c_p, uint64_t a_p, uint64_t b_p,
                        uint32_t M, uint32_t N, uint32_t K, int mode) {
    if (M == 0 || N == 0) return true;
    if (K == 0) return cuda_memset_zero(c_p, (size_t)M * (size_t)N * 4);
    CUdeviceptr A = a_p, B = b_p, C = c_p;
    void *args[] = {&A, &B, &C, &M, &N, &K};
    if (mode == 1 && M <= 4u) {
        return cuda_launch(g_cuda.k.gemv_f32_nt, cu_div_up(N, 4u), 1u, 1u, 32u, 4u, 1u, args);
    }
    CUfunction fn = (mode == 0) ? g_cuda.k.gemm_f32_nn : (mode == 1 ? g_cuda.k.gemm_f32_nt : g_cuda.k.gemm_f32_tn);
    return cuda_launch(fn, cu_div_up(N, 64u), cu_div_up(M, 64u), 1u, 16u, 16u, 1u, args);
}

static bool cu_f16_to_f32(uint64_t src_p, uint64_t dst_p, uint32_t n) {
    if (n == 0) return true;
    CUdeviceptr s = src_p, d = dst_p;
    void *args[] = {&s, &d, &n};
    return cuda_launch(g_cuda.k.f16_to_f32, cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_f32_to_f16(uint64_t src_p, uint64_t dst_p, uint32_t n) {
    if (n == 0) return true;
    CUdeviceptr s = src_p, d = dst_p;
    void *args[] = {&s, &d, &n};
    return cuda_launch(g_cuda.k.f32_to_f16, cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_add_f32(uint64_t a_p, uint64_t b_p, uint64_t c_p, uint32_t n, uint32_t cols, uint32_t bcast) {
    if (n == 0) return true;
    CUdeviceptr a = a_p, b = b_p, c = c_p;
    void *args[] = {&a, &b, &c, &n, &cols, &bcast};
    return cuda_launch(g_cuda.k.add_f32, cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_add_row_bias_f32(uint64_t c_p, uint64_t bias_p, uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr c = c_p, b = bias_p;
    void *args[] = {&c, &b, &rows, &cols};
    return cuda_launch(g_cuda.k.add_row_bias_f32, cu_div_up(cols, 256u), rows, 1u, 256u, 1u, 1u, args);
}

static bool cu_bin_ew_f32(CUfunction fn, uint64_t a_p, uint64_t b_p, uint64_t c_p, uint32_t n) {
    if (n == 0) return true;
    CUdeviceptr a = a_p, b = b_p, c = c_p;
    void *args[] = {&a, &b, &c, &n};
    return cuda_launch(fn, cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_un_ew_f32(CUfunction fn, uint64_t x_p, uint64_t c_p, uint32_t n) {
    if (n == 0) return true;
    CUdeviceptr x = x_p, c = c_p;
    void *args[] = {&x, &c, &n};
    return cuda_launch(fn, cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_un_ew_scalar_f32(CUfunction fn, uint64_t x_p, uint64_t c_p, float sc, uint32_t n) {
    if (n == 0) return true;
    CUdeviceptr x = x_p, c = c_p;
    void *args[] = {&x, &c, &sc, &n};
    return cuda_launch(fn, cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_rmsnorm_f32(uint64_t x_p, uint64_t w_p, uint64_t d_p, uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr x = x_p, w = w_p, d = d_p;
    void *args[] = {&x, &w, &d, &rows, &cols, &eps};
    return cuda_launch(g_cuda.k.rmsnorm_f32, rows, 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_add_rmsnorm_f32(uint64_t a_p, uint64_t b_p, uint64_t w_p, uint64_t dn_p, uint64_t ds_p,
                               uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr a = a_p, b = b_p, w = w_p, dn = dn_p, ds = ds_p;
    void *args[] = {&a, &b, &w, &dn, &ds, &rows, &cols, &eps};
    return cuda_launch(g_cuda.k.add_rmsnorm_f32, rows, 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_layernorm_f32(uint64_t x_p, uint64_t w_p, uint64_t bi_p, uint64_t d_p,
                             uint32_t rows, uint32_t cols, float eps) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr x = x_p, w = w_p, bi = bi_p, d = d_p;
    void *args[] = {&x, &w, &bi, &d, &rows, &cols, &eps};
    return cuda_launch(g_cuda.k.layernorm_f32, rows, 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_qk_norm_f32(uint64_t x_p, uint64_t w_p, uint64_t d_p,
                           uint32_t rows, uint32_t cols, uint32_t nh, uint32_t hd, float eps) {
    if (rows == 0 || nh == 0 || hd == 0) return true;
    CUdeviceptr x = x_p, w = w_p, d = d_p;
    void *args[] = {&x, &w, &d, &rows, &cols, &nh, &hd, &eps};
    return cuda_launch(g_cuda.k.qk_norm_f32, nh, rows, 1u, 256u, 1u, 1u, args);
}

static bool cu_adaln_f32(uint64_t x_p, uint64_t sc_p, uint64_t sh_p, uint64_t d_p,
                         uint32_t rows, uint32_t cols, uint32_t sc_b, uint32_t sh_b, float eps) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr x = x_p, sc = sc_p, sh = sh_p, d = d_p;
    void *args[] = {&x, &sc, &sh, &d, &rows, &cols, &sc_b, &sh_b, &eps};
    return cuda_launch(g_cuda.k.adaln_f32, rows, 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_softmax_f32(uint64_t x_p, uint64_t d_p, uint32_t rows, uint32_t cols, uint32_t is_log) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr x = x_p, d = d_p;
    void *args[] = {&x, &d, &rows, &cols, &is_log};
    return cuda_launch(g_cuda.k.softmax_f32, rows, 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_argmax_f32(uint64_t x_p, uint64_t d_p, uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr x = x_p, d = d_p;
    void *args[] = {&x, &d, &rows, &cols};
    return cuda_launch(g_cuda.k.argmax_f32, rows, 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_rope_f32(uint64_t x_p, uint64_t d_p, uint32_t seq, uint32_t cols,
                        uint32_t nh, uint32_t hd, uint32_t pos_off, float log_theta, uint32_t il) {
    uint64_t total = (uint64_t)seq * nh * (hd >> 1);
    if (total == 0) return true;
    CUdeviceptr x = x_p, d = d_p;
    void *args[] = {&x, &d, &seq, &cols, &nh, &hd, &pos_off, &log_theta, &il};
    return cuda_launch(g_cuda.k.rope_f32, cu_div_up((unsigned int)total, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_rope_freqs_f32(uint64_t x_p, uint64_t f_p, uint64_t d_p, uint32_t seq, uint32_t cols,
                              uint32_t nh, uint32_t hd, uint32_t pos_off, float scale) {
    uint64_t total = (uint64_t)seq * nh * (hd >> 1);
    if (total == 0) return true;
    CUdeviceptr x = x_p, f = f_p, d = d_p;
    void *args[] = {&x, &f, &d, &seq, &cols, &nh, &hd, &pos_off, &scale};
    return cuda_launch(g_cuda.k.rope_freqs_f32, cu_div_up((unsigned int)total, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_rope_yarn_f32(uint64_t x_p, uint64_t d_p, uint32_t seq, uint32_t cols,
                             uint32_t nh, uint32_t hd, uint32_t rdim, uint32_t pos_off, uint32_t il,
                             float log_theta, float eff_scale, uint32_t use_ntk,
                             float low, float high, float mscale) {
    uint64_t total = (uint64_t)seq * nh * (hd >> 1);
    if (total == 0) return true;
    CUdeviceptr x = x_p, d = d_p;
    void *args[] = {&x, &d, &seq, &cols, &nh, &hd, &rdim, &pos_off, &il,
                    &log_theta, &eff_scale, &use_ntk, &low, &high, &mscale};
    return cuda_launch(g_cuda.k.rope_yarn_f32, cu_div_up((unsigned int)total, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_kv_append(uint64_t src_p, uint64_t cache_p, uint32_t n, uint32_t off, bool f16) {
    if (n == 0) return true;
    CUdeviceptr s = src_p, c = cache_p;
    void *args[] = {&s, &c, &n, &off};
    return cuda_launch(f16 ? g_cuda.k.kv_append_f16 : g_cuda.k.kv_append_f32,
                       cu_div_up(n, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_attention(uint64_t q_p, uint64_t k_p, uint64_t v_p, uint64_t o_p,
                         uint32_t seq_len, uint32_t kv_len, uint32_t nh, uint32_t nkv,
                         uint32_t hd, float scale, uint32_t is_bidir, bool f16) {
    if (seq_len == 0 || nh == 0 || kv_len == 0) return true;
    CUdeviceptr q = q_p, k = k_p, v = v_p, o = o_p;
    void *args[] = {&q, &k, &v, &o, &seq_len, &kv_len, &nh, &nkv, &hd, &scale, &is_bidir};
    return cuda_launch(f16 ? g_cuda.k.attention_f16 : g_cuda.k.attention_f32,
                       nh, seq_len, 1u, 32u, 1u, 1u, args);
}

static bool cu_conv1d_f32(uint64_t x_p, uint64_t w_p, uint64_t b_p, uint64_t y_p,
                          uint32_t c_in, uint32_t l_in, uint32_t c_out, uint32_t l_out,
                          uint32_t ks, uint32_t st, int32_t pad, uint32_t dl, uint32_t groups, uint32_t has_b) {
    if (c_out == 0 || l_out == 0) return true;
    CUdeviceptr x = x_p, w = w_p, b = has_b ? b_p : 0ULL, y = y_p;
    void *args[] = {&x, &w, &b, &y, &c_in, &l_in, &c_out, &l_out, &ks, &st, &pad, &dl, &groups, &has_b};
    return cuda_launch(g_cuda.k.conv1d_f32, cu_div_up(l_out, 256u), c_out, 1u, 256u, 1u, 1u, args);
}

static bool cu_conv_transpose1d_f32(uint64_t x_p, uint64_t w_p, uint64_t b_p, uint64_t y_p,
                                    uint32_t c_in, uint32_t l_in, uint32_t c_out, uint32_t l_out,
                                    uint32_t ks, uint32_t st, int32_t pad, uint32_t groups, uint32_t has_b) {
    if (c_out == 0 || l_out == 0) return true;
    if (groups == 1u) {
        uint64_t u_rows = (uint64_t)c_out * (uint64_t)ks;
        uint64_t u_bytes = u_rows * (uint64_t)l_in * 4ULL;
        if (u_rows > 0 && u_rows <= 0xFFFFFFFFULL && u_bytes <= CUDA_POOL_MAX_ENTRY) {
            size_t u_cap = 0;
            uint64_t u_ptr = cuda_alloc_pooled((size_t)u_bytes, &u_cap);
            if (u_ptr) {
                bool ok = cu_gemm_f32(u_ptr, w_p, x_p, (uint32_t)u_rows, l_in, c_in, 2);
                if (ok) {
                    CUdeviceptr U = u_ptr, B = has_b ? b_p : 0ULL, Y = y_p;
                    void *fold_args[] = {&U, &B, &Y, &c_out, &l_in, &l_out, &ks, &st, &pad, &has_b};
                    ok = cuda_launch(g_cuda.k.conv_transpose1d_fold_f32, cu_div_up(l_out, 256u), c_out, 1u, 256u, 1u, 1u, fold_args);
                }
                cuda_free_pooled(u_ptr, u_cap);
                return ok;
            }
        }
    }
    CUdeviceptr x = x_p, w = w_p, b = has_b ? b_p : 0ULL, y = y_p;
    void *args[] = {&x, &w, &b, &y, &c_in, &l_in, &c_out, &l_out, &ks, &st, &pad, &groups, &has_b};
    return cuda_launch(g_cuda.k.conv_transpose1d_f32, cu_div_up(l_out, 256u), c_out, 1u, 256u, 1u, 1u, args);
}

static bool cu_snake_f32(uint64_t x_p, uint64_t a_p, uint64_t b_p, uint64_t y_p,
                         uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return true;
    CUdeviceptr x = x_p, a = a_p, b = b_p, y = y_p;
    void *args[] = {&x, &a, &b, &y, &rows, &cols};
    return cuda_launch(g_cuda.k.snake_f32, cu_div_up(cols, 256u), rows, 1u, 256u, 1u, 1u, args);
}

static bool cu_embedding_f32(uint64_t tbl_p, const int32_t *ids, uint64_t dst_p,
                             uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return true;
    size_t need = (size_t)rows * sizeof(int32_t);
    if (need > g_cuda.scratch_ids_cap) {
        size_t cap = std::max<size_t>(need, 4096u);
        uint64_t np = cuda_alloc_raw(cap);
        if (!np) return false;
        if (g_cuda.scratch_ids) cuda_free_raw(g_cuda.scratch_ids);
        g_cuda.scratch_ids = (CUdeviceptr)np;
        g_cuda.scratch_ids_cap = cap;
    }
    if (!cuda_htod(g_cuda.scratch_ids, ids, need)) return false;
    CUdeviceptr t = tbl_p, ip = g_cuda.scratch_ids, d = dst_p;
    uint64_t total = (uint64_t)rows * cols;
    void *args[] = {&t, &ip, &d, &rows, &cols};
    return cuda_launch(g_cuda.k.embedding_f32, cu_div_up((unsigned int)total, 256u), 1u, 1u, 256u, 1u, 1u, args);
}

static bool cu_gemv_quant_f32(int qkind, uint64_t x_p, uint64_t w_p, uint64_t c_p,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t w_rb) {
    if (M == 0 || N == 0) return true;
    CUfunction fn = nullptr;
    if (qkind == KIND_MATRIX_Q4_0) fn = g_cuda.k.gemv_q4_0_f32;
    else if (qkind == KIND_MATRIX_Q8_0) fn = g_cuda.k.gemv_q8_0_f32;
    else if (qkind == KIND_MATRIX_Q4_K) fn = g_cuda.k.gemv_q4_k_f32;
    else if (qkind == KIND_MATRIX_Q6_K) fn = g_cuda.k.gemv_q6_k_f32;
    else return false;
    CUdeviceptr x = x_p, w = w_p, c = c_p;
    void *args[] = {&x, &w, &c, &M, &N, &K, &w_rb};
    return cuda_launch(fn, cu_div_up(N, 4u), M, 1u, 32u, 4u, 1u, args);
}

// ===========================================================================
// Startup GPU correctness self-test (runs once before exposing CUDA active)
// ===========================================================================
static float st_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static uint16_t st_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp8 = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp8 == 0xFFu) {
        if (mant != 0) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t exp = (int32_t)exp8 - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm >= 0x0400u) {
            hm = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | hm);
}

static float st_rand_f32(uint32_t &s, float scale = 0.5f) {
    s = s * 1664525u + 1013904223u;
    int32_t v = (int32_t)((s >> 8) & 0xFFFFu) - 32768;
    return ((float)v / 32768.0f) * scale;
}

static bool st_fail_f32(const char *name, size_t idx, float exp, float got) {
    uint32_t bits = 0;
    std::memcpy(&bits, &got, 4);
    std::fprintf(stderr, "[xu_metal] CUDA self-test FAILED at %s idx=%llu exp=%.6g got=%.6g (0x%08x); falling back to CPU\n",
                 name, (unsigned long long)idx, (double)exp, (double)got, bits);
    std::fflush(stderr);
    return false;
}

static bool st_check_f32(const char *name, const std::vector<float> &exp, const std::vector<float> &got, float abs_tol, float rel_tol = 0.0f) {
    if (exp.size() != got.size()) return st_fail_f32(name, 0, (float)exp.size(), (float)got.size());
    for (size_t i = 0; i < exp.size(); ++i) {
        float e = exp[i], g = got[i];
        float tol = abs_tol + rel_tol * (1.0f + std::fabs(e));
        if (!std::isfinite(g) || std::fabs(g - e) > tol) return st_fail_f32(name, i, e, g);
    }
    return true;
}

struct ScopedDevBuf {
    uint64_t ptr = 0;
    explicit ScopedDevBuf(size_t bytes) : ptr(cuda_alloc_raw(bytes)) {}
    ~ScopedDevBuf() { if (ptr) cuda_free_raw(ptr); }
    ScopedDevBuf(const ScopedDevBuf &) = delete;
    ScopedDevBuf &operator=(const ScopedDevBuf &) = delete;
    bool ok() const { return ptr != 0; }
};

static bool cuda_self_test() {
    uint32_t rng = 0x12345678u;

    // 1. f32_to_f16 + f16_to_f32
    {
        const uint32_t n = 256;
        std::vector<float> x(n), back(n, 0.0f);
        std::vector<uint16_t> h(n, 0), hexp(n);
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = (i == 0) ? 0.0f : (i == 1) ? -0.0f : (i == 2) ? 6.71875f : (i == 3) ? -3.5f : st_rand_f32(rng, 4.0f);
            hexp[i] = st_f32_to_f16(x[i]);
        }
        ScopedDevBuf dx(n * 4), dh(n * 2), dy(n * 4);
        if (!dx.ok() || !dh.ok() || !dy.ok()) return st_fail_f32("f16_alloc", 0, 1.0f, 0.0f);
        if (!cuda_htod(dx.ptr, x.data(), n * 4) ||
            !cu_f32_to_f16(dx.ptr, dh.ptr, n) ||
            !cuda_dtoh(h.data(), dh.ptr, n * 2) ||
            !cu_f16_to_f32(dh.ptr, dy.ptr, n) ||
            !cuda_dtoh(back.data(), dy.ptr, n * 4)) {
            return st_fail_f32("f32_f16_io", 0, 1.0f, 0.0f);
        }
        for (uint32_t i = 0; i < n; ++i) {
            float e = st_f16_to_f32(hexp[i]), g = st_f16_to_f32(h[i]);
            if (!std::isfinite(g) || std::fabs(g - e) > 1e-3f) return st_fail_f32("f32_to_f16", i, e, g);
            if (!std::isfinite(back[i]) || std::fabs(back[i] - e) > 1e-3f) return st_fail_f32("f16_to_f32", i, e, back[i]);
        }
    }

    // 2. gemv_f16_nt (M=1,4,2; 128-bit u16x8, 64-bit u16x4, scalar fallback; stop_head 1x2x1024)
    {
        struct Shape { uint32_t M, N, K; const char *label; };
        Shape shapes[] = {
            {1, 64, 128, "gemv_f16_nt_1x64x128"},
            {4, 66, 64, "gemv_f16_nt_4x66x64"},
            {1, 2, 1024, "gemv_f16_nt_stop_head"},
            {2, 7, 68, "gemv_f16_nt_k_vec4"},
            {2, 7, 66, "gemv_f16_nt_k_unaligned"},
        };
        for (const auto &sh : shapes) {
            std::vector<uint16_t> A(sh.M * sh.K), B(sh.N * sh.K), Cg(sh.M * sh.N, 0x7E00);
            std::vector<float> Cexp(sh.M * sh.N), Cgot(sh.M * sh.N);
            for (auto &v : A) v = st_f32_to_f16(st_rand_f32(rng, 0.25f));
            for (auto &v : B) v = st_f32_to_f16(st_rand_f32(rng, 0.25f));
            for (uint32_t m = 0; m < sh.M; ++m)
                for (uint32_t n = 0; n < sh.N; ++n) {
                    float s = 0.0f;
                    for (uint32_t k = 0; k < sh.K; ++k) s += st_f16_to_f32(A[m * sh.K + k]) * st_f16_to_f32(B[n * sh.K + k]);
                    Cexp[m * sh.N + n] = st_f16_to_f32(st_f32_to_f16(s));
                }
            ScopedDevBuf da(A.size() * 2), db(B.size() * 2), dc(Cg.size() * 2);
            if (!da.ok() || !db.ok() || !dc.ok()) return st_fail_f32(sh.label, 0, 1.0f, 0.0f);
            if (!cuda_htod(da.ptr, A.data(), A.size() * 2) ||
                !cuda_htod(db.ptr, B.data(), B.size() * 2) ||
                !cu_gemm_f16(dc.ptr, da.ptr, db.ptr, sh.M, sh.N, sh.K, true) ||
                !cuda_dtoh(Cg.data(), dc.ptr, Cg.size() * 2)) {
                return st_fail_f32(sh.label, 0, 1.0f, 0.0f);
            }
            for (size_t i = 0; i < Cg.size(); ++i) Cgot[i] = st_f16_to_f32(Cg[i]);
            if (!st_check_f32(sh.label, Cexp, Cgot, 3e-2f, 1e-2f)) return false;
        }
    }

    // 3. gemm_f16_nt_sm (M=5,9,16) + gemm_f16_nt (70x70x70 unaligned multi-tile)
    {
        struct Shape { uint32_t M, N, K; const char *label; };
        Shape shapes[] = {
            {5, 128, 128, "gemm_f16_nt_sm_5x128x128"},
            {9, 128, 1024, "gemm_f16_nt_sm_9x128x1024"},
            {9, 66, 70, "gemm_f16_nt_sm_9x66x70"},
            {16, 64, 128, "gemm_f16_nt_sm_16x64x128"},
            {70, 70, 70, "gemm_f16_nt_70x70x70"},
        };
        for (const auto &sh : shapes) {
            std::vector<uint16_t> A(sh.M * sh.K), B(sh.N * sh.K), Cg(sh.M * sh.N, 0x7E00);
            std::vector<float> Cexp(sh.M * sh.N), Cgot(sh.M * sh.N);
            for (auto &v : A) v = st_f32_to_f16(st_rand_f32(rng, 0.25f));
            for (auto &v : B) v = st_f32_to_f16(st_rand_f32(rng, 0.25f));
            for (uint32_t m = 0; m < sh.M; ++m)
                for (uint32_t n = 0; n < sh.N; ++n) {
                    float s = 0.0f;
                    for (uint32_t k = 0; k < sh.K; ++k) s += st_f16_to_f32(A[m * sh.K + k]) * st_f16_to_f32(B[n * sh.K + k]);
                    Cexp[m * sh.N + n] = st_f16_to_f32(st_f32_to_f16(s));
                }
            ScopedDevBuf da(A.size() * 2), db(B.size() * 2), dc(Cg.size() * 2);
            if (!da.ok() || !db.ok() || !dc.ok()) return st_fail_f32(sh.label, 0, 1.0f, 0.0f);
            if (!cuda_htod(da.ptr, A.data(), A.size() * 2) ||
                !cuda_htod(db.ptr, B.data(), B.size() * 2) ||
                !cu_gemm_f16(dc.ptr, da.ptr, db.ptr, sh.M, sh.N, sh.K, true) ||
                !cuda_dtoh(Cg.data(), dc.ptr, Cg.size() * 2)) {
                return st_fail_f32(sh.label, 0, 1.0f, 0.0f);
            }
            for (size_t i = 0; i < Cg.size(); ++i) Cgot[i] = st_f16_to_f32(Cg[i]);
            if (!st_check_f32(sh.label, Cexp, Cgot, 3e-2f, 1e-2f)) return false;
        }
    }

    // 4. gemm_f32_nn (64x70x64) + add_row_bias_f32
    {
        const uint32_t M = 64, N = 70, K = 64;
        std::vector<float> A(M * K), B(K * N), bias(M), Cexp(M * N), Cgot(M * N, 0.0f);
        for (auto &v : A) v = st_rand_f32(rng, 0.4f);
        for (auto &v : B) v = st_rand_f32(rng, 0.4f);
        for (auto &v : bias) v = st_rand_f32(rng, 0.5f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                float s = 0.0f;
                for (uint32_t k = 0; k < K; ++k) s += A[m * K + k] * B[k * N + n];
                Cexp[m * N + n] = s + bias[m];
            }
        ScopedDevBuf da(A.size() * 4), db(B.size() * 4), dbi(bias.size() * 4), dc(Cgot.size() * 4);
        if (!da.ok() || !db.ok() || !dbi.ok() || !dc.ok()) return st_fail_f32("gemm_f32_nn_alloc", 0, 1.0f, 0.0f);
        if (!cuda_htod(da.ptr, A.data(), A.size() * 4) ||
            !cuda_htod(db.ptr, B.data(), B.size() * 4) ||
            !cuda_htod(dbi.ptr, bias.data(), bias.size() * 4) ||
            !cu_gemm_f32(dc.ptr, da.ptr, db.ptr, M, N, K, 0) ||
            !cu_add_row_bias_f32(dc.ptr, dbi.ptr, M, N) ||
            !cuda_dtoh(Cgot.data(), dc.ptr, Cgot.size() * 4)) {
            return st_fail_f32("gemm_f32_nn", 0, 1.0f, 0.0f);
        }
        if (!st_check_f32("gemm_f32_nn+add_row_bias_f32", Cexp, Cgot, 1e-3f, 1e-3f)) return false;
    }

    // 5. add_f32 (normal + row bcast), swiglu_f32, silu_f32, scale_f32, tanh_f32
    {
        const uint32_t rows = 4, cols = 64, n = rows * cols;
        std::vector<float> a(n), b(n), br(cols), got(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) { a[i] = st_rand_f32(rng, 2.0f); b[i] = st_rand_f32(rng, 2.0f); }
        a[0] = -100.0f; a[1] = -25.0f; a[2] = 0.0f; a[3] = 25.0f; a[4] = 100.0f;
        for (uint32_t j = 0; j < cols; ++j) br[j] = st_rand_f32(rng, 1.0f);
        ScopedDevBuf da(n * 4), db(n * 4), dbr(cols * 4), dc(n * 4);
        if (!da.ok() || !db.ok() || !dbr.ok() || !dc.ok()) return st_fail_f32("ew_alloc", 0, 1.0f, 0.0f);
        if (!cuda_htod(da.ptr, a.data(), n * 4) ||
            !cuda_htod(db.ptr, b.data(), n * 4) ||
            !cuda_htod(dbr.ptr, br.data(), cols * 4)) {
            return st_fail_f32("ew_htod", 0, 1.0f, 0.0f);
        }
        // add normal
        for (uint32_t i = 0; i < n; ++i) exp[i] = a[i] + b[i];
        if (!cu_add_f32(da.ptr, db.ptr, dc.ptr, n, cols, 0u) || !cuda_dtoh(got.data(), dc.ptr, n * 4))
            return st_fail_f32("add_f32", 0, 1.0f, 0.0f);
        if (!st_check_f32("add_f32", exp, got, 1e-4f)) return false;
        // add row bcast
        for (uint32_t i = 0; i < n; ++i) exp[i] = a[i] + br[i % cols];
        if (!cu_add_f32(da.ptr, dbr.ptr, dc.ptr, n, cols, 1u) || !cuda_dtoh(got.data(), dc.ptr, n * 4))
            return st_fail_f32("add_f32_bcast", 0, 1.0f, 0.0f);
        if (!st_check_f32("add_f32_bcast", exp, got, 1e-4f)) return false;
        // swiglu
        for (uint32_t i = 0; i < n; ++i) {
            float si = a[i] < -88.0f ? 0.0f : (a[i] / (1.0f + std::exp(-a[i])));
            exp[i] = si * b[i];
        }
        if (!cu_bin_ew_f32(g_cuda.k.swiglu_f32, da.ptr, db.ptr, dc.ptr, n) || !cuda_dtoh(got.data(), dc.ptr, n * 4))
            return st_fail_f32("swiglu_f32", 0, 1.0f, 0.0f);
        if (!st_check_f32("swiglu_f32", exp, got, 1e-3f, 1e-3f)) return false;
        // silu
        for (uint32_t i = 0; i < n; ++i) exp[i] = a[i] < -88.0f ? 0.0f : (a[i] / (1.0f + std::exp(-a[i])));
        if (!cu_un_ew_f32(g_cuda.k.silu_f32, da.ptr, dc.ptr, n) || !cuda_dtoh(got.data(), dc.ptr, n * 4))
            return st_fail_f32("silu_f32", 0, 1.0f, 0.0f);
        if (!st_check_f32("silu_f32", exp, got, 1e-3f, 1e-3f)) return false;
        // scale
        for (uint32_t i = 0; i < n; ++i) exp[i] = a[i] * 0.375f;
        if (!cu_un_ew_scalar_f32(g_cuda.k.scale_f32, da.ptr, dc.ptr, 0.375f, n) || !cuda_dtoh(got.data(), dc.ptr, n * 4))
            return st_fail_f32("scale_f32", 0, 1.0f, 0.0f);
        if (!st_check_f32("scale_f32", exp, got, 1e-4f)) return false;
        // tanh
        for (uint32_t i = 0; i < n; ++i) exp[i] = a[i] > 20.0f ? 1.0f : (a[i] < -20.0f ? -1.0f : std::tanh(a[i]));
        if (!cu_un_ew_f32(g_cuda.k.tanh_f32, da.ptr, dc.ptr, n) || !cuda_dtoh(got.data(), dc.ptr, n * 4))
            return st_fail_f32("tanh_f32", 0, 1.0f, 0.0f);
        if (!st_check_f32("tanh_f32", exp, got, 1e-3f)) return false;
    }

    // 6. rmsnorm_f32 (4x1024)
    {
        const uint32_t rows = 4, cols = 1024;
        const float eps = 1e-5f;
        std::vector<float> x(rows * cols), w(cols), exp(rows * cols), got(rows * cols);
        for (auto &v : x) v = st_rand_f32(rng, 1.5f);
        for (auto &v : w) v = 0.5f + st_rand_f32(rng, 0.5f);
        for (uint32_t r = 0; r < rows; ++r) {
            float ss = 0.0f;
            for (uint32_t j = 0; j < cols; ++j) ss += x[r * cols + j] * x[r * cols + j];
            float inv = 1.0f / std::sqrt(ss / (float)cols + eps);
            for (uint32_t j = 0; j < cols; ++j) exp[r * cols + j] = x[r * cols + j] * inv * w[j];
        }
        ScopedDevBuf dx(x.size() * 4), dw(w.size() * 4), dd(got.size() * 4);
        if (!dx.ok() || !dw.ok() || !dd.ok()) return st_fail_f32("rmsnorm_alloc", 0, 1.0f, 0.0f);
        if (!cuda_htod(dx.ptr, x.data(), x.size() * 4) ||
            !cuda_htod(dw.ptr, w.data(), w.size() * 4) ||
            !cu_rmsnorm_f32(dx.ptr, dw.ptr, dd.ptr, rows, cols, eps) ||
            !cuda_dtoh(got.data(), dd.ptr, got.size() * 4)) {
            return st_fail_f32("rmsnorm_f32", 0, 1.0f, 0.0f);
        }
        if (!st_check_f32("rmsnorm_f32", exp, got, 1e-3f)) return false;
    }

    // 7. rope_freqs_f32 (seq=9, cols=1024, nh=16, hd=64, pos_off=37)
    {
        const uint32_t seq = 9, nh = 16, hd = 64, cols = nh * hd, half = hd / 2, pos_off = 37;
        std::vector<float> x(seq * cols), fr(half), exp(seq * cols), got(seq * cols);
        for (auto &v : x) v = st_rand_f32(rng, 1.0f);
        for (uint32_t j = 0; j < half; ++j) fr[j] = std::exp(-std::log(10000.0f) * ((float)(2 * j) / (float)hd));
        for (uint32_t r = 0; r < seq; ++r)
            for (uint32_t h = 0; h < nh; ++h)
                for (uint32_t j = 0; j < half; ++j) {
                    float ang = (float)(pos_off + r) * fr[j];
                    float co = std::cos(ang), si = std::sin(ang);
                    size_t base = (size_t)r * cols + (size_t)h * hd;
                    float v0 = x[base + j], v1 = x[base + half + j];
                    exp[base + j] = v0 * co - v1 * si;
                    exp[base + half + j] = v0 * si + v1 * co;
                }
        ScopedDevBuf dx(x.size() * 4), df(fr.size() * 4), dd(got.size() * 4);
        if (!dx.ok() || !df.ok() || !dd.ok()) return st_fail_f32("rope_alloc", 0, 1.0f, 0.0f);
        if (!cuda_htod(dx.ptr, x.data(), x.size() * 4) ||
            !cuda_htod(df.ptr, fr.data(), fr.size() * 4) ||
            !cu_rope_freqs_f32(dx.ptr, df.ptr, dd.ptr, seq, cols, nh, hd, pos_off, 1.0f) ||
            !cuda_dtoh(got.data(), dd.ptr, got.size() * 4)) {
            return st_fail_f32("rope_freqs_f32", 0, 1.0f, 0.0f);
        }
        if (!st_check_f32("rope_freqs_f32", exp, got, 1e-3f)) return false;
    }

    // 8. kv_append_f16 + attention_f16 (causal prefill, decode, bidir)
    {
        const uint32_t nh = 16, nkv = 2, hd = 64, qd = nh * hd, kvd = nkv * hd;
        const float scale = 1.0f / std::sqrt((float)hd);
        const uint32_t kv_cap = 16;
        std::vector<float> q9(9 * qd), k9(9 * kvd), v9(9 * kvd), q1(qd), k1(kvd), v1(kvd);
        for (auto &v : q9) v = st_rand_f32(rng, 0.5f);
        for (auto &v : k9) v = st_rand_f32(rng, 0.5f);
        for (auto &v : v9) v = st_rand_f32(rng, 0.5f);
        for (auto &v : q1) v = st_rand_f32(rng, 0.5f);
        for (auto &v : k1) v = st_rand_f32(rng, 0.5f);
        for (auto &v : v1) v = st_rand_f32(rng, 0.5f);
        std::vector<uint16_t> kc_ref(kv_cap * kvd, 0), vc_ref(kv_cap * kvd, 0);
        for (size_t i = 0; i < k9.size(); ++i) { kc_ref[i] = st_f32_to_f16(k9[i]); vc_ref[i] = st_f32_to_f16(v9[i]); }
        for (size_t i = 0; i < k1.size(); ++i) { kc_ref[9 * kvd + i] = st_f32_to_f16(k1[i]); vc_ref[9 * kvd + i] = st_f32_to_f16(v1[i]); }

        auto cpu_attn = [&](const std::vector<float> &Q, uint32_t seq_len, uint32_t kv_len, bool bidir) {
            std::vector<float> O(seq_len * qd, 0.0f);
            uint32_t mul = nh / nkv;
            for (uint32_t qr = 0; qr < seq_len; ++qr)
                for (uint32_t h = 0; h < nh; ++h) {
                    uint32_t kvh = h / mul;
                    uint32_t max_t = bidir ? (kv_len - 1u) : ((kv_len - seq_len) + qr);
                    float rmax = -1e30f, lsum = 0.0f;
                    std::vector<float> acc(hd, 0.0f);
                    for (uint32_t t = 0; t <= max_t; ++t) {
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < hd; ++d) dot += Q[qr * qd + h * hd + d] * st_f16_to_f32(kc_ref[t * kvd + kvh * hd + d]);
                        float sc = dot * scale;
                        float alpha = 0.0f, p = 1.0f;
                        if (t == 0) { rmax = sc; lsum = 1.0f; }
                        else { float nm = sc > rmax ? sc : rmax; alpha = std::exp(rmax - nm); p = std::exp(sc - nm); lsum = lsum * alpha + p; rmax = nm; }
                        for (uint32_t d = 0; d < hd; ++d) acc[d] = (t == 0 ? 0.0f : acc[d] * alpha) + p * st_f16_to_f32(vc_ref[t * kvd + kvh * hd + d]);
                    }
                    for (uint32_t d = 0; d < hd; ++d) O[qr * qd + h * hd + d] = acc[d] / lsum;
                }
            return O;
        };

        ScopedDevBuf dq9(q9.size() * 4), dk9(k9.size() * 4), dv9(v9.size() * 4);
        ScopedDevBuf dq1(q1.size() * 4), dk1(k1.size() * 4), dv1(v1.size() * 4);
        ScopedDevBuf dkc(kv_cap * kvd * 2), dvc(kv_cap * kvd * 2), do9(9 * qd * 4), do1(qd * 4);
        if (!dq9.ok() || !dk9.ok() || !dv9.ok() || !dq1.ok() || !dk1.ok() || !dv1.ok() ||
            !dkc.ok() || !dvc.ok() || !do9.ok() || !do1.ok()) {
            return st_fail_f32("attn_alloc", 0, 1.0f, 0.0f);
        }
        if (!cuda_memset_zero(dkc.ptr, kv_cap * kvd * 2) ||
            !cuda_memset_zero(dvc.ptr, kv_cap * kvd * 2) ||
            !cuda_htod(dq9.ptr, q9.data(), q9.size() * 4) ||
            !cuda_htod(dk9.ptr, k9.data(), k9.size() * 4) ||
            !cuda_htod(dv9.ptr, v9.data(), v9.size() * 4) ||
            !cuda_htod(dq1.ptr, q1.data(), q1.size() * 4) ||
            !cuda_htod(dk1.ptr, k1.data(), k1.size() * 4) ||
            !cuda_htod(dv1.ptr, v1.data(), v1.size() * 4) ||
            !cu_kv_append(dk9.ptr, dkc.ptr, (uint32_t)k9.size(), 0u, true) ||
            !cu_kv_append(dv9.ptr, dvc.ptr, (uint32_t)v9.size(), 0u, true) ||
            !cu_kv_append(dk1.ptr, dkc.ptr, (uint32_t)k1.size(), 9u * kvd, true) ||
            !cu_kv_append(dv1.ptr, dvc.ptr, (uint32_t)v1.size(), 9u * kvd, true)) {
            return st_fail_f32("kv_append_f16", 0, 1.0f, 0.0f);
        }
        std::vector<uint16_t> kc_got(kv_cap * kvd);
        if (!cuda_dtoh(kc_got.data(), dkc.ptr, kc_got.size() * 2)) return st_fail_f32("kv_append_dtoh", 0, 1.0f, 0.0f);
        for (size_t i = 0; i < 10 * kvd; ++i) {
            float e = st_f16_to_f32(kc_ref[i]), g = st_f16_to_f32(kc_got[i]);
            if (!std::isfinite(g) || std::fabs(g - e) > 1e-3f) return st_fail_f32("kv_append_f16", i, e, g);
        }
        std::vector<float> o9_got(9 * qd), o1_got(qd);
        if (!cu_attention(dq9.ptr, dkc.ptr, dvc.ptr, do9.ptr, 9, 9, nh, nkv, hd, scale, 0u, true) ||
            !cuda_dtoh(o9_got.data(), do9.ptr, o9_got.size() * 4)) return st_fail_f32("attn_causal_f16", 0, 1.0f, 0.0f);
        if (!st_check_f32("attention_f16_causal", cpu_attn(q9, 9, 9, false), o9_got, 2e-2f)) return false;

        if (!cu_attention(dq9.ptr, dkc.ptr, dvc.ptr, do9.ptr, 9, 9, nh, nkv, hd, scale, 1u, true) ||
            !cuda_dtoh(o9_got.data(), do9.ptr, o9_got.size() * 4)) return st_fail_f32("attn_bidir_f16", 0, 1.0f, 0.0f);
        if (!st_check_f32("attention_f16_bidir", cpu_attn(q9, 9, 9, true), o9_got, 2e-2f)) return false;

        if (!cu_attention(dq1.ptr, dkc.ptr, dvc.ptr, do1.ptr, 1, 10, nh, nkv, hd, scale, 0u, true) ||
            !cuda_dtoh(o1_got.data(), do1.ptr, o1_got.size() * 4)) return st_fail_f32("attn_decode_f16", 0, 1.0f, 0.0f);
        if (!st_check_f32("attention_f16_decode", cpu_attn(q1, 1, 10, false), o1_got, 2e-2f)) return false;
    }

    // 9. conv1d_f32 (depthwise dilated + strided)
    {
        auto test_c1d = [&](const char *label, uint32_t ci, uint32_t li, uint32_t co, uint32_t ks, uint32_t st, int32_t pad, uint32_t dl, uint32_t gr) {
            uint32_t ic_pg = ci / gr, oc_pg = co / gr;
            uint32_t eff_k = dl * (ks - 1) + 1;
            uint32_t lo = (li + (uint32_t)pad - eff_k) / st + 1;
            std::vector<float> x(ci * li), w(co * ic_pg * ks), b(co), exp(co * lo), got(co * lo);
            for (auto &v : x) v = st_rand_f32(rng, 0.5f);
            for (auto &v : w) v = st_rand_f32(rng, 0.5f);
            for (auto &v : b) v = st_rand_f32(rng, 0.5f);
            for (uint32_t o = 0; o < co; ++o) {
                uint32_t g = o / oc_pg, ib = g * ic_pg;
                for (uint32_t t = 0; t < lo; ++t) {
                    float acc = b[o];
                    for (uint32_t ic = 0; ic < ic_pg; ++ic)
                        for (uint32_t k = 0; k < ks; ++k) {
                            int64_t ti = (int64_t)t * st + (int64_t)k * dl - (int64_t)pad;
                            if (ti >= 0 && (uint32_t)ti < li) acc += x[(ib + ic) * li + (uint32_t)ti] * w[(o * ic_pg + ic) * ks + k];
                        }
                    exp[o * lo + t] = acc;
                }
            }
            ScopedDevBuf dx(x.size() * 4), dw(w.size() * 4), db(b.size() * 4), dy(got.size() * 4);
            if (!dx.ok() || !dw.ok() || !db.ok() || !dy.ok()) return st_fail_f32(label, 0, 1.0f, 0.0f);
            if (!cuda_htod(dx.ptr, x.data(), x.size() * 4) ||
                !cuda_htod(dw.ptr, w.data(), w.size() * 4) ||
                !cuda_htod(db.ptr, b.data(), b.size() * 4) ||
                !cu_conv1d_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, ci, li, co, lo, ks, st, pad, dl, gr, 1u) ||
                !cuda_dtoh(got.data(), dy.ptr, got.size() * 4)) {
                return st_fail_f32(label, 0, 1.0f, 0.0f);
            }
            return st_check_f32(label, exp, got, 1e-3f, 1e-3f);
        };
        if (!test_c1d("conv1d_dw_dil", 64, 32, 64, 7, 1, 54, 9, 64)) return false;
        if (!test_c1d("conv1d_strided", 8, 70, 16, 14, 7, 8, 1, 1)) return false;
    }

    // 10. conv_transpose1d_f32: groups=1 (GEMM+fold path, pad=0 and pad=2) + groups=2 (direct fallback)
    {
        auto test_ct1d = [&](const char *label, uint32_t ci, uint32_t li, uint32_t co, uint32_t ks, uint32_t st, int32_t pad, uint32_t gr, uint32_t crop) {
            uint32_t ic_pg = ci / gr, oc_pg = co / gr;
            int64_t lo_s = (int64_t)(li - 1) * st - 2 * (int64_t)pad + ks - crop;
            if (lo_s <= 0) return st_fail_f32(label, 0, 1.0f, 0.0f);
            uint32_t lo = (uint32_t)lo_s;
            std::vector<float> x(ci * li), w(ci * oc_pg * ks), b(co), exp(co * lo), got(co * lo);
            for (auto &v : x) v = st_rand_f32(rng, 0.5f);
            for (auto &v : w) v = st_rand_f32(rng, 0.5f);
            for (auto &v : b) v = st_rand_f32(rng, 0.5f);
            for (uint32_t o = 0; o < co; ++o) {
                uint32_t g = o / oc_pg, oc_loc = o - g * oc_pg, ic_base = g * ic_pg;
                for (uint32_t t = 0; t < lo; ++t) exp[o * lo + t] = b[o];
                for (uint32_t ic = 0; ic < ic_pg; ++ic)
                    for (uint32_t k = 0; k < ks; ++k)
                        for (uint32_t ti = 0; ti < li; ++ti) {
                            int64_t to = (int64_t)(ti * st + k) - pad;
                            if (to >= 0 && (uint32_t)to < lo)
                                exp[o * lo + (uint32_t)to] += x[(ic_base + ic) * li + ti] * w[((ic_base + ic) * oc_pg + oc_loc) * ks + k];
                        }
            }
            ScopedDevBuf dx(x.size() * 4), dw(w.size() * 4), db(b.size() * 4), dy(got.size() * 4);
            if (!dx.ok() || !dw.ok() || !db.ok() || !dy.ok()) return st_fail_f32(label, 0, 1.0f, 0.0f);
            if (!cuda_htod(dx.ptr, x.data(), x.size() * 4) ||
                !cuda_htod(dw.ptr, w.data(), w.size() * 4) ||
                !cuda_htod(db.ptr, b.data(), b.size() * 4) ||
                !cu_conv_transpose1d_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, ci, li, co, lo, ks, st, pad, gr, 1u) ||
                !cuda_dtoh(got.data(), dy.ptr, got.size() * 4)) {
                return st_fail_f32(label, 0, 1.0f, 0.0f);
            }
            return st_check_f32(label, exp, got, 1e-3f, 1e-3f);
        };
        if (!test_ct1d("conv_t1d_g1_pad0", 8, 12, 4, 14, 7, 0, 1, 7)) return false;
        if (!test_ct1d("conv_t1d_g1_pad2", 8, 10, 4, 6, 3, 2, 1, 0)) return false;
        if (!test_ct1d("conv_t1d_g2_direct", 8, 10, 4, 6, 3, 1, 2, 0)) return false;
    }

    // 11. snake_f32 (real negative and positive AudioVAE alpha values)
    {
        const uint32_t rows = 4, cols = 64;
        std::vector<float> x(rows * cols), a = {-1.27005f, 0.35f, 1.8f, 4.72536f}, exp(rows * cols), got(rows * cols);
        for (auto &v : x) v = st_rand_f32(rng, 2.0f);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c) {
                float v = x[r * cols + c];
                float sn = std::sin(a[r] * v);
                exp[r * cols + c] = v + (sn * sn) / (a[r] + 1e-9f);
            }
        ScopedDevBuf dx(x.size() * 4), da(a.size() * 4), dy(got.size() * 4);
        if (!dx.ok() || !da.ok() || !dy.ok()) return st_fail_f32("snake_alloc", 0, 1.0f, 0.0f);
        if (!cuda_htod(dx.ptr, x.data(), x.size() * 4) ||
            !cuda_htod(da.ptr, a.data(), a.size() * 4) ||
            !cu_snake_f32(dx.ptr, da.ptr, da.ptr, dy.ptr, rows, cols) ||
            !cuda_dtoh(got.data(), dy.ptr, got.size() * 4)) {
            return st_fail_f32("snake_f32", 0, 1.0f, 0.0f);
        }
        if (!st_check_f32("snake_f32", exp, got, 1e-3f, 1e-3f)) return false;
    }

    // 12. Mini chained MiniCPM-style layer (rmsnorm -> f32_to_f16 -> gemv_f16_nt -> f16_to_f32 -> rope_freqs -> kv_append -> attention_f16 -> add -> swiglu)
    {
        const uint32_t dim = 128, nh = 2, nkv = 2, hd = 64, half = 32;
        const float eps = 1e-5f, scale = 1.0f / std::sqrt((float)hd);
        std::vector<float> x(dim), rw(dim), fr(half), res(dim), got(dim);
        std::vector<uint16_t> W(dim * dim);
        for (auto &v : x) v = st_rand_f32(rng, 1.0f);
        for (auto &v : rw) v = 0.8f + st_rand_f32(rng, 0.2f);
        for (auto &v : W) v = st_f32_to_f16(st_rand_f32(rng, 0.15f));
        for (uint32_t j = 0; j < half; ++j) fr[j] = std::exp(-std::log(10000.0f) * ((float)(2 * j) / (float)hd));
        for (auto &v : res) v = st_rand_f32(rng, 0.5f);

        // CPU reference
        float ss = 0.0f;
        for (uint32_t j = 0; j < dim; ++j) ss += x[j] * x[j];
        float inv = 1.0f / std::sqrt(ss / (float)dim + eps);
        std::vector<uint16_t> x16(dim), q16(dim);
        for (uint32_t j = 0; j < dim; ++j) x16[j] = st_f32_to_f16(x[j] * inv * rw[j]);
        for (uint32_t n = 0; n < dim; ++n) {
            float s = 0.0f;
            for (uint32_t k = 0; k < dim; ++k) s += st_f16_to_f32(x16[k]) * st_f16_to_f32(W[n * dim + k]);
            q16[n] = st_f32_to_f16(s);
        }
        std::vector<float> q32(dim), qrot(dim);
        for (uint32_t j = 0; j < dim; ++j) q32[j] = st_f16_to_f32(q16[j]);
        for (uint32_t h = 0; h < nh; ++h)
            for (uint32_t j = 0; j < half; ++j) {
                float ang = 3.0f * fr[j];
                float co = std::cos(ang), si = std::sin(ang);
                size_t b = (size_t)h * hd;
                qrot[b + j] = q32[b + j] * co - q32[b + half + j] * si;
                qrot[b + half + j] = q32[b + j] * si + q32[b + half + j] * co;
            }
        std::vector<uint16_t> k16(dim);
        for (uint32_t j = 0; j < dim; ++j) k16[j] = st_f32_to_f16(qrot[j]);
        std::vector<float> exp(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            float av = st_f16_to_f32(k16[j]) + res[j]; // single-token attn over itself == v == k16
            float si = av < -88.0f ? 0.0f : (av / (1.0f + std::exp(-av)));
            exp[j] = si * x[j];
        }

        ScopedDevBuf dx(dim * 4), drw(dim * 4), dn(dim * 4), dx16(dim * 2), dW(W.size() * 2);
        ScopedDevBuf dq16(dim * 2), dq32(dim * 4), dfr(half * 4), dqrot(dim * 4);
        ScopedDevBuf dkv(dim * 2), dattn(dim * 4), dres(dim * 4), dadd(dim * 4), dout(dim * 4);
        if (!dx.ok() || !drw.ok() || !dn.ok() || !dx16.ok() || !dW.ok() ||
            !dq16.ok() || !dq32.ok() || !dfr.ok() || !dqrot.ok() ||
            !dkv.ok() || !dattn.ok() || !dres.ok() || !dadd.ok() || !dout.ok()) {
            return st_fail_f32("chain_alloc", 0, 1.0f, 0.0f);
        }
        if (!cuda_htod(dx.ptr, x.data(), dim * 4) ||
            !cuda_htod(drw.ptr, rw.data(), dim * 4) ||
            !cuda_htod(dW.ptr, W.data(), W.size() * 2) ||
            !cuda_htod(dfr.ptr, fr.data(), half * 4) ||
            !cuda_htod(dres.ptr, res.data(), dim * 4) ||
            !cu_rmsnorm_f32(dx.ptr, drw.ptr, dn.ptr, 1, dim, eps) ||
            !cu_f32_to_f16(dn.ptr, dx16.ptr, dim) ||
            !cu_gemm_f16(dq16.ptr, dx16.ptr, dW.ptr, 1, dim, dim, true) ||
            !cu_f16_to_f32(dq16.ptr, dq32.ptr, dim) ||
            !cu_rope_freqs_f32(dq32.ptr, dfr.ptr, dqrot.ptr, 1, dim, nh, hd, 3, 1.0f) ||
            !cu_kv_append(dqrot.ptr, dkv.ptr, dim, 0u, true) ||
            !cu_attention(dqrot.ptr, dkv.ptr, dkv.ptr, dattn.ptr, 1, 1, nh, nkv, hd, scale, 0u, true) ||
            !cu_add_f32(dattn.ptr, dres.ptr, dadd.ptr, dim, dim, 0u) ||
            !cu_bin_ew_f32(g_cuda.k.swiglu_f32, dadd.ptr, dx.ptr, dout.ptr, dim) ||
            !cuda_dtoh(got.data(), dout.ptr, dim * 4)) {
            return st_fail_f32("layer_chain", 0, 1.0f, 0.0f);
        }
        if (!st_check_f32("layer_chain", exp, got, 3e-2f, 1e-2f)) return false;
    }

    cuda_pool_trim_locked(0);
    std::fprintf(stderr, "[xu_metal] CUDA self-test PASSED (20 kernels + layer chain verified)\n");
    std::fflush(stderr);
    return true;
}

static void cuda_ensure_init_locked() {
    if (g_cuda.init_done) return;
    g_cuda.init_done = true;

    if (const char *fc = std::getenv("XU_METAL_FORCE_CPU")) {
        if (fc[0] == '1' && fc[1] == '\0') {
            std::fprintf(stderr, "[xu_metal] XU_METAL_FORCE_CPU=1 set; using CPU backend\n");
            return;
        }
    }
    if (const char *rmb = std::getenv("XU_CUDA_RESERVE_MB")) {
        int mb = std::atoi(rmb);
        if (mb >= 64 && mb <= 2048) g_cuda.reserve_bytes = (size_t)mb * 1024ULL * 1024ULL;
    }

    HMODULE lib = LoadLibraryA("nvcuda.dll");
    if (!lib) {
        std::fprintf(stderr, "[xu_metal] nvcuda.dll not found; using CPU backend\n");
        return;
    }
    g_cuda.lib = lib;
    if (!cuda_load_syms(lib)) {
        std::fprintf(stderr, "[xu_metal] nvcuda.dll missing required Driver API symbols; using CPU backend\n");
        return;
    }
    CUresult r = g_cuda.cuInit(0);
    if (r != XU_CUDA_SUCCESS) {
        std::fprintf(stderr, "[xu_metal] cuInit failed (%d); using CPU backend\n", r);
        return;
    }
    int count = 0;
    r = g_cuda.cuDeviceGetCount(&count);
    if (r != XU_CUDA_SUCCESS || count <= 0) {
        std::fprintf(stderr, "[xu_metal] no CUDA devices found (r=%d, count=%d); using CPU backend\n", r, count);
        return;
    }
    int ordinal = 0;
    if (const char *env_dev = std::getenv("XU_CUDA_DEVICE")) {
        int req = std::atoi(env_dev);
        if (req >= 0 && req < count) ordinal = req;
    }
    CUdevice dev = 0;
    r = g_cuda.cuDeviceGet(&dev, ordinal);
    if (r != XU_CUDA_SUCCESS) {
        std::fprintf(stderr, "[xu_metal] cuDeviceGet(%d) failed (%d); using CPU backend\n", ordinal, r);
        return;
    }
    char raw_name[256] = {};
    if (g_cuda.cuDeviceGetName(raw_name, (int)sizeof(raw_name) - 1, dev) != XU_CUDA_SUCCESS) {
        std::strncpy(raw_name, "NVIDIA CUDA GPU", sizeof(raw_name) - 1);
    }
    int maj = 0, min = 0;
    g_cuda.cuDeviceGetAttribute(&maj, XU_CU_DEVICE_ATTR_CC_MAJOR, dev);
    g_cuda.cuDeviceGetAttribute(&min, XU_CU_DEVICE_ATTR_CC_MINOR, dev);
    if (maj < 6 || (maj == 6 && min < 1)) {
        std::fprintf(stderr, "[xu_metal] GPU %s is sm_%d%d (< sm_61 required); using CPU backend\n", raw_name, maj, min);
        return;
    }
    size_t total_mem = 0;
    if (g_cuda.cuDeviceTotalMem_v2) g_cuda.cuDeviceTotalMem_v2(&total_mem, dev);

    CUcontext ctx = nullptr;
    r = g_cuda.cuCtxCreate_v2(&ctx, XU_CU_CTX_SCHED_BLOCKING_SYNC, dev);
    if (r != XU_CUDA_SUCCESS || !ctx) {
        r = g_cuda.cuCtxCreate_v2(&ctx, 0u, dev);
    }
    if (r != XU_CUDA_SUCCESS || !ctx) {
        std::fprintf(stderr, "[xu_metal] cuCtxCreate_v2 failed (%d); using CPU backend\n", r);
        return;
    }
    g_cuda.dev = dev;
    g_cuda.ctx = ctx;
    g_cuda.cc_major = maj;
    g_cuda.cc_minor = min;
    g_cuda.total_vram = total_mem;

    // Blocking stream (flag 0u) so any legacy default-stream op stays strictly ordered.
    r = g_cuda.cuStreamCreate(&g_cuda.stream, 0u);
    if (r != XU_CUDA_SUCCESS || !g_cuda.stream) {
        std::fprintf(stderr, "[xu_metal] cuStreamCreate failed (%d); using CPU backend\n", r);
        cuda_teardown_locked();
        return;
    }

    char err_log[8192] = {};
    CUjit_option opts[2] = {XU_CU_JIT_ERROR_LOG_BUFFER, XU_CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void *vals[2] = {err_log, (void *)(uintptr_t)sizeof(err_log)};
    CUmodule mod = nullptr;
    r = g_cuda.cuModuleLoadDataEx(&mod, XU_CUDA_PTX, 2u, opts, vals);
    if (r != XU_CUDA_SUCCESS || !mod) {
        std::fprintf(stderr, "[xu_metal] cuModuleLoadDataEx failed (%d): %s\n", r, err_log);
        cuda_teardown_locked();
        return;
    }
    g_cuda.mod = mod;

    if (!cuda_load_kernels()) {
        cuda_teardown_locked();
        return;
    }

    g_cuda.active = true;
    if (!cuda_self_test()) {
        cuda_teardown_locked();
        return;
    }

    g_cuda.device_name = std::string(raw_name) + " (CUDA)";
    size_t free_b = 0, tot_b = 0;
    if (g_cuda.cuMemGetInfo_v2) g_cuda.cuMemGetInfo_v2(&free_b, &tot_b);
    std::fprintf(stderr, "[xu_metal] CUDA active: %s (sm_%d%d, free %llu/%llu MB, reserve %llu MB)\n",
                 raw_name, maj, min,
                 (unsigned long long)(free_b / (1024ULL * 1024ULL)),
                 (unsigned long long)(tot_b / (1024ULL * 1024ULL)),
                 (unsigned long long)(g_cuda.reserve_bytes / (1024ULL * 1024ULL)));
    std::fflush(stderr);
}

#else

// No-op stubs when building without XM_ENABLE_CUDA
static inline bool cuda_active() { return false; }
static inline void cuda_ensure_init_locked() {}
static inline bool cuda_sync_stream(bool = true) { return true; }
static inline uint64_t cuda_alloc_raw(size_t) { return 0; }
static inline void cuda_free_raw(uint64_t) {}
static inline uint64_t cuda_alloc_pooled(size_t, size_t *out_cap) { if (out_cap) *out_cap = 0; return 0; }
static inline void cuda_free_pooled(uint64_t, size_t) {}
static inline bool cuda_htod(uint64_t, const void *, size_t) { return false; }
static inline bool cuda_dtoh(void *, uint64_t, size_t) { return false; }
static inline bool cuda_memset_zero(uint64_t, size_t) { return false; }

#endif // XM_ENABLE_CUDA && _WIN32
