// Portable multi-threaded CPU compute backend implementing all 192 xu_metal_native_* symbols
// (ABI version 2) for Windows x64 (AVX2+FMA+F16C, zero external runtime DLLs) and POSIX hosts.
//
// IMPORTANT: metal_native resolves symbols via dlsym/GetProcAddress("xu_metal_native_<name>")
// WITHOUT a leading underscore. Do NOT wrap exports with XU_NATIVE_SYMBOL / XM_API!

#include "xu_native.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #define XM_CPU_EXPORT extern "C" __declspec(dllexport)
#else
  #include <pthread.h>
  #include <unistd.h>
  #define XM_CPU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
  #include <immintrin.h>
  #define XM_HAS_AVX2_F16C 1
#else
  #define XM_HAS_AVX2_F16C 0
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
  #include <arm_neon.h>
  #define XM_HAS_NEON 1
#else
  #define XM_HAS_NEON 0
#endif

namespace {

enum {
    XM_UNAVAILABLE = -1, XM_HANDLE = -2, XM_BOUNDS = -3,
    XM_BUSY = -4, XM_DEVICE = -5, XM_ALIAS = -6,
    XM_ALLOC = -7, XM_PIPELINE = -8, XM_COMMAND = -9,
    XM_DTYPE = -10, XM_LIMIT = -11, XM_NUMERICS = -12, XM_SHAPE = -13
};

enum {
    KIND_NONE = 0,
    KIND_DEVICE = 1,
    KIND_BUFFER = 2,
    KIND_FENCE = 3,
    KIND_SNAPSHOT = 4,
    KIND_MATRIX_F32 = 5,
    KIND_BATCH = 6,
    KIND_MATRIX_F16 = 7,
    KIND_MATRIX_Q4_0 = 8,
    KIND_MATRIX_Q8_0 = 9,
    KIND_MATRIX_Q4_K = 10,
    KIND_MATRIX_Q5_0 = 11,
    KIND_MATRIX_Q6_K = 12,
    KIND_MATRIX_Q5_K = 13
};

static constexpr uint64_t MAX_WORDS = 0xFFFFFF00ULL;
static constexpr xu_int MATRIX_MAX_DIM = 52920000;
static constexpr uint64_t MATRIX_MAX_CELLS = 536870912ULL;
static constexpr unsigned SLOT_BITS = 14;
static constexpr unsigned SLOT_COUNT = 1u << SLOT_BITS; // 16384 handles

#include "cuda_backend.inc"

// ===========================================================================
// Lightweight OS-native Mutex / CondVar / Worker ThreadPool (zero winpthread)
// ===========================================================================
#ifdef _WIN32
struct OsMutex {
    CRITICAL_SECTION cs;
    OsMutex() { InitializeCriticalSection(&cs); }
    ~OsMutex() { DeleteCriticalSection(&cs); }
    void lock() { EnterCriticalSection(&cs); }
    void unlock() { LeaveCriticalSection(&cs); }
};
struct OsCond {
    CONDITION_VARIABLE cv;
    OsCond() { InitializeConditionVariable(&cv); }
    void wait(OsMutex &m) { SleepConditionVariableCS(&cv, &m.cs, INFINITE); }
    void notify_all() { WakeAllConditionVariable(&cv); }
};
static int detect_cpu_count() {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    return n > 0 ? n : 1;
}
#else
struct OsMutex {
    pthread_mutex_t m;
    OsMutex() { pthread_mutex_init(&m, nullptr); }
    ~OsMutex() { pthread_mutex_destroy(&m); }
    void lock() { pthread_mutex_lock(&m); }
    void unlock() { pthread_mutex_unlock(&m); }
};
struct OsCond {
    pthread_cond_t c;
    OsCond() { pthread_cond_init(&c, nullptr); }
    ~OsCond() { pthread_cond_destroy(&c); }
    void wait(OsMutex &m) { pthread_cond_wait(&c, &m.m); }
    void notify_all() { pthread_cond_broadcast(&c); }
};
static int detect_cpu_count() {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}
#endif

struct LockGuard {
    OsMutex &m;
    explicit LockGuard(OsMutex &mx) : m(mx) { m.lock(); }
    ~LockGuard() { m.unlock(); }
};

using TaskFn = void (*)(void *ctx, size_t start, size_t end);

struct ThreadPool {
    OsMutex mtx;
    OsCond cv_work;
    OsCond cv_done;
    int num_workers = 0; // extra threads (main thread also participates)
    bool started = false;
    bool stopping = false;
    uint64_t job_gen = 0;
    size_t job_total = 0;
    size_t job_grain = 1;
    std::atomic<size_t> job_next{0};
    int job_remaining = 0;
    TaskFn job_fn = nullptr;
    void *job_ctx = nullptr;

    // Serialize parallel_for calls from multiple callers cleanly
    OsMutex call_mtx;

#ifdef _WIN32
    std::vector<HANDLE> threads;
    static DWORD WINAPI worker_entry(LPVOID arg) {
        static_cast<ThreadPool *>(arg)->worker_loop();
        return 0;
    }
#else
    std::vector<pthread_t> threads;
    static void *worker_entry(void *arg) {
        static_cast<ThreadPool *>(arg)->worker_loop();
        return nullptr;
    }
#endif

    void ensure_started() {
        LockGuard g(mtx);
        if (started) return;
        started = true;
        int cpus = detect_cpu_count();
        // Respect optional env override XU_CPU_THREADS
        if (const char *env = std::getenv("XU_CPU_THREADS")) {
            int req = std::atoi(env);
            if (req > 0 && req <= 128) cpus = req;
        }
        int cap = std::min(std::max(cpus, 1), 16);
        num_workers = cap - 1;
        threads.reserve((size_t)num_workers);
        for (int i = 0; i < num_workers; ++i) {
#ifdef _WIN32
            HANDLE th = CreateThread(nullptr, 0, worker_entry, this, 0, nullptr);
            if (th) threads.push_back(th);
#else
            pthread_t th;
            if (pthread_create(&th, nullptr, worker_entry, this) == 0) threads.push_back(th);
#endif
        }
        num_workers = (int)threads.size();
    }

    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            TaskFn fn = nullptr;
            void *ctx = nullptr;
            size_t total = 0, grain = 1;
            {
                LockGuard g(mtx);
                while (!stopping && job_gen == seen_gen) {
                    cv_work.wait(mtx);
                }
                if (stopping) return;
                seen_gen = job_gen;
                fn = job_fn;
                ctx = job_ctx;
                total = job_total;
                grain = job_grain;
            }
            if (fn && total > 0) {
                for (;;) {
                    size_t s = job_next.fetch_add(grain, std::memory_order_relaxed);
                    if (s >= total) break;
                    size_t e = std::min(s + grain, total);
                    fn(ctx, s, e);
                }
            }
            {
                LockGuard g(mtx);
                job_remaining--;
                if (job_remaining == 0) cv_done.notify_all();
            }
        }
    }

    void parallel_for(size_t total, size_t min_grain, TaskFn fn, void *ctx) {
        if (total == 0) return;
        if (total <= min_grain) {
            fn(ctx, 0, total);
            return;
        }
        ensure_started();
        if (num_workers <= 0) {
            fn(ctx, 0, total);
            return;
        }
        LockGuard cg(call_mtx);
        size_t chunk = std::max(min_grain, (total + (size_t)(num_workers + 1) * 2 - 1) / ((size_t)(num_workers + 1) * 2));
        {
            LockGuard g(mtx);
            job_fn = fn;
            job_ctx = ctx;
            job_total = total;
            job_grain = chunk;
            job_next.store(0, std::memory_order_relaxed);
            job_remaining = num_workers;
            job_gen++;
            cv_work.notify_all();
        }
        for (;;) {
            size_t s = job_next.fetch_add(chunk, std::memory_order_relaxed);
            if (s >= total) break;
            size_t e = std::min(s + chunk, total);
            fn(ctx, s, e);
        }
        {
            LockGuard g(mtx);
            while (job_remaining > 0) cv_done.wait(mtx);
            job_fn = nullptr;
            job_ctx = nullptr;
        }
    }
};

static ThreadPool &pool() {
    static ThreadPool p;
    return p;
}

template <typename Fn>
static void parallel_for(size_t total, size_t min_grain, const Fn &fn) {
    struct Wrapper {
        const Fn *fn;
        static void call(void *ctx, size_t s, size_t e) { (*static_cast<Wrapper *>(ctx)->fn)(s, e); }
    } w{&fn};
    pool().parallel_for(total, min_grain, &Wrapper::call, &w);
}

// ===========================================================================
// FP16 <-> FP32 conversion helpers (portable + F16C/NEON)
// ===========================================================================
static inline float f16_to_f32_scalar(uint16_t h) {
#if XM_HAS_AVX2_F16C
    return _cvtsh_ss(h);
#elif XM_HAS_NEON
    __fp16 f;
    std::memcpy(&f, &h, 2);
    return (float)f;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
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
#endif
}

static inline uint16_t f32_to_f16_scalar(float f) {
#if XM_HAS_AVX2_F16C
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#elif XM_HAS_NEON
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
#else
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
#endif
}

static inline float bits_to_f32(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

[[maybe_unused]] static inline uint32_t f32_to_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

static inline bool unpack_f32_bits(xu_int v, float *out) {
    if (v < 0 || (xu_uint)v > UINT32_MAX) return false;
    float f = bits_to_f32((uint32_t)v);
    if (!std::isfinite(f)) return false;
    *out = f;
    return true;
}

static inline bool host_range(xu_int length, const void *data, xu_int first, xu_int count, size_t elem_sz = 8) {
    if (length < 0 || first < 0 || count < 0 || first > length || count > length - first) return false;
    if ((xu_uint)length > SIZE_MAX / elem_sz) return false;
    if (count && !data) return false;
    return true;
}

static inline bool f32_is_finite_u32(uint32_t bits) {
    return (bits & 0x7F800000u) != 0x7F800000u;
}
static inline bool f16_is_finite_u16(uint16_t bits) {
    return (bits & 0x7C00u) != 0x7C00u;
}

// ===========================================================================
// Object Model & Generation-Tagged Handle Registry
// ===========================================================================
struct ObjBase {
    std::atomic<int> ref_count{1};
    int kind = KIND_NONE;
    explicit ObjBase(int k) : kind(k) {}
    virtual ~ObjBase() = default;
    void retain() { ref_count.fetch_add(1, std::memory_order_relaxed); }
    void release() {
        if (ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
    }
};

struct DeviceObj : ObjBase {
    xu_int children = 0;
    xu_int dispatches = 0;
    DeviceObj() : ObjBase(KIND_DEVICE) {}
};

struct BufferObj : ObjBase {
    DeviceObj *owner = nullptr;
    uint8_t *data = nullptr;
    uint64_t gpu_ptr = 0;
    size_t gpu_cap = 0;
    bool cpu_valid = false;
    bool gpu_valid = false;
    bool is_zero = true;
    size_t byte_len = 0;
    uint64_t words = 0;
    xu_int rows = 0;
    xu_int cols = 0;
    size_t row_bytes = 0;
    bool normal_ok = true;
    bool normal_known = true;
    BufferObj(int k, DeviceObj *d, size_t bytes, uint64_t w, xu_int r = 0, xu_int c = 0, size_t rb = 0)
        : ObjBase(k), owner(d), byte_len(bytes), words(w), rows(r), cols(c), row_bytes(rb) {
        if (owner) owner->retain();
        if (!cuda_active()) {
            ensure_host_alloc(true);
            cpu_valid = (data != nullptr);
            is_zero = false;
        }
    }
    ~BufferObj() override {
        if (gpu_ptr) {
            cuda_free_pooled(gpu_ptr, gpu_cap);
            gpu_ptr = 0;
            gpu_cap = 0;
        }
        free_host();
        if (owner) owner->release();
    }
    bool valid_storage() const {
        return cuda_active() || data != nullptr;
    }
    void free_host() {
        if (data) {
#ifdef _WIN32
            _aligned_free(data);
#else
            std::free(data);
#endif
            data = nullptr;
        }
    }
    bool ensure_host_alloc(bool zero_init) {
        if (data) return true;
        size_t alloc_sz = std::max<size_t>(byte_len, 64);
        alloc_sz = (alloc_sz + 31u) & ~size_t(31u);
#ifdef _WIN32
        data = static_cast<uint8_t *>(_aligned_malloc(alloc_sz, 32));
#else
        void *ptr = nullptr;
        if (posix_memalign(&ptr, 32, alloc_sz) == 0) data = static_cast<uint8_t *>(ptr);
#endif
        if (!data) return false;
        if (zero_init) std::memset(data, 0, alloc_sz);
        return true;
    }
    bool ensure_cpu_read() {
        if (cpu_valid && data) return true;
        if (!ensure_host_alloc(false)) return false;
        if (gpu_valid && gpu_ptr) {
            if (byte_len > 0 && !cuda_dtoh(data, gpu_ptr, byte_len)) return false;
        } else {
            size_t alloc_sz = (std::max<size_t>(byte_len, 64) + 31u) & ~size_t(31u);
            std::memset(data, 0, alloc_sz);
        }
        cpu_valid = true;
        is_zero = false;
        return true;
    }
    bool ensure_cpu_write(bool overwrite_all) {
        if (!overwrite_all) {
            if (!ensure_cpu_read()) return false;
        } else {
            if (!ensure_host_alloc(byte_len == 0)) return false;
        }
        cpu_valid = true;
        gpu_valid = false;
        is_zero = false;
        return true;
    }
    bool ensure_gpu_read() {
        if (!cuda_active()) return false;
        if (!gpu_ptr) {
            gpu_ptr = cuda_alloc_pooled(byte_len, &gpu_cap);
            if (!gpu_ptr) return false;
        }
        if (gpu_valid) return true;
        if (cpu_valid && data) {
            if (byte_len > 0 && !cuda_htod(gpu_ptr, data, byte_len)) return false;
        } else {
            if (byte_len > 0 && !cuda_memset_zero(gpu_ptr, byte_len)) return false;
        }
        gpu_valid = true;
        is_zero = false;
        return true;
    }
    bool ensure_gpu_write(bool overwrite_all) {
        if (!cuda_active()) return false;
        if (!gpu_ptr) {
            gpu_ptr = cuda_alloc_pooled(byte_len, &gpu_cap);
            if (!gpu_ptr) return false;
        }
        if (!overwrite_all && !gpu_valid) {
            if (cpu_valid && data) {
                if (byte_len > 0 && !cuda_htod(gpu_ptr, data, byte_len)) return false;
            } else {
                if (byte_len > 0 && !cuda_memset_zero(gpu_ptr, byte_len)) return false;
            }
        }
        gpu_valid = true;
        cpu_valid = false;
        is_zero = false;
        return true;
    }
    bool upload_bytes_direct(const void *src, size_t len) {
        if (cuda_active()) {
            if (!gpu_ptr) gpu_ptr = cuda_alloc_pooled(byte_len, &gpu_cap);
            if (gpu_ptr) {
                if (len == 0 || cuda_htod(gpu_ptr, src, len)) {
                    gpu_valid = true;
                    cpu_valid = false;
                    is_zero = false;
                    free_host();
                    return true;
                }
                cuda_free_pooled(gpu_ptr, gpu_cap);
                gpu_ptr = 0;
                gpu_cap = 0;
            }
        }
        if (!ensure_host_alloc(len == 0)) return false;
        if (len > 0 && src) std::memcpy(data, src, len);
        cpu_valid = true;
        gpu_valid = false;
        is_zero = false;
        return true;
    }
    float *f32() { return reinterpret_cast<float *>(data); }
    const float *f32() const { return reinterpret_cast<const float *>(data); }
    uint16_t *f16() { return reinterpret_cast<uint16_t *>(data); }
    const uint16_t *f16() const { return reinterpret_cast<const uint16_t *>(data); }
};

struct SnapshotObj : ObjBase {
    std::vector<uint8_t> bytes;
    SnapshotObj() : ObjBase(KIND_SNAPSHOT) {}
};

struct FenceObj : ObjBase {
    DeviceObj *owner = nullptr;
    xu_int status = 0;
    FenceObj(DeviceObj *d, xu_int st = 0) : ObjBase(KIND_FENCE), owner(d), status(st) {
        if (owner) owner->retain();
    }
    ~FenceObj() override { if (owner) owner->release(); }
};

struct BatchObj : ObjBase {
    DeviceObj *owner = nullptr;
    bool submitted = false;
    xu_int last_err = 0;
    explicit BatchObj(DeviceObj *d) : ObjBase(KIND_BATCH), owner(d) {
        if (owner) owner->retain();
    }
    ~BatchObj() override { if (owner) owner->release(); }
};

struct Slot {
    ObjBase *obj = nullptr;
    uint64_t gen = 0;
    int kind = KIND_NONE;
};

static OsMutex g_gate;
static Slot g_slots[SLOT_COUNT];
static unsigned g_cursor = 0;
static xu_int g_live = 0;

static ObjBase *lookup_locked(xu_int handle, int kind) {
    if (handle <= 0) return nullptr;
    Slot &s = g_slots[(xu_uint)handle & (SLOT_COUNT - 1)];
    if (s.kind == kind && s.gen == ((xu_uint)handle >> SLOT_BITS)) return s.obj;
    return nullptr;
}

static xu_int insert_locked(ObjBase *obj, int kind) {
    if (!obj) return XM_ALLOC;
    for (unsigned n = 0; n < SLOT_COUNT; ++n) {
        unsigned idx = g_cursor++ & (SLOT_COUNT - 1);
        Slot &s = g_slots[idx];
        if (s.obj || s.gen >= ((uint64_t)INT64_MAX >> SLOT_BITS)) continue;
        s.gen++;
        s.kind = kind;
        s.obj = obj;
        g_live++;
        return (xu_int)((s.gen << SLOT_BITS) | idx);
    }
    return XM_LIMIT;
}

static void remove_locked(xu_int handle) {
    Slot &s = g_slots[(xu_uint)handle & (SLOT_COUNT - 1)];
    ObjBase *old = s.obj;
    s.obj = nullptr;
    s.kind = KIND_NONE;
    g_live--;
    if (old) old->release();
}

static xu_int make_snapshot(const void *src, size_t len) {
    auto *sn = new (std::nothrow) SnapshotObj();
    if (!sn) return XM_ALLOC;
    if (len > 0 && src) {
        sn->bytes.resize(len);
        std::memcpy(sn->bytes.data(), src, len);
    }
    LockGuard g(g_gate);
    xu_int h = insert_locked(sn, KIND_SNAPSHOT);
    if (h < 0) delete sn;
    return h;
}

static xu_int make_fence_locked(DeviceObj *d, xu_int status = 0) {
    auto *f = new (std::nothrow) FenceObj(d, status);
    if (!f) return XM_ALLOC;
    xu_int h = insert_locked(f, KIND_FENCE);
    if (h < 0) { delete f; return h; }
    d->children++;
    if (status == 0) d->dispatches++;
    return h;
}

static xu_int finish_op_locked(BatchObj *batch, DeviceObj *d, xu_int status = 0) {
    if (batch) {
        if (status < 0 && batch->last_err == 0) batch->last_err = status;
        else if (status == 0) d->dispatches++;
        return status;
    }
    if (status < 0) return status;
    return make_fence_locked(d, 0);
}

static bool lookup_batch_locked(xu_int bh, DeviceObj *d, BatchObj **out, xu_int *err) {
    *out = nullptr;
    if (bh < 0) return true;
    auto *b = static_cast<BatchObj *>(lookup_locked(bh, KIND_BATCH));
    if (!b) { *err = XM_HANDLE; return false; }
    if (b->owner != d) { *err = XM_DEVICE; return false; }
    if (b->submitted) { *err = XM_BUSY; return false; }
    *out = b;
    return true;
}

static xu_int release_buf_kind(xu_int h, int kind, bool force) {
    LockGuard g(g_gate);
    auto *b = static_cast<BufferObj *>(lookup_locked(h, kind));
    if (!b) return XM_HANDLE;
    (void)force;
    b->owner->children--;
    remove_locked(h);
    return 0;
}

// ===========================================================================
// SIMD Dot-Product & GEMM Kernels
// ===========================================================================
static inline float dot_f32_f32(const float *a, const float *b, size_t n) {
#if XM_HAS_AVX2_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif XM_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    acc0 = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

static inline float dot_f16_f16(const uint16_t *a, const uint16_t *b, size_t n) {
#if XM_HAS_AVX2_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i + 8)));
        __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i + 8)));
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += f16_to_f32_scalar(a[i]) * f16_to_f32_scalar(b[i]);
    return sum;
#elif XM_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t av = vld1q_f16(reinterpret_cast<const __fp16 *>(a + i));
        float16x8_t bv = vld1q_f16(reinterpret_cast<const __fp16 *>(b + i));
        acc0 = vmlaq_f32(acc0, vcvt_f32_f16(vget_low_f16(av)), vcvt_f32_f16(vget_low_f16(bv)));
        acc1 = vmlaq_f32(acc1, vcvt_f32_f16(vget_high_f16(av)), vcvt_f32_f16(vget_high_f16(bv)));
    }
    acc0 = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc0);
    for (; i < n; ++i) sum += f16_to_f32_scalar(a[i]) * f16_to_f32_scalar(b[i]);
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += f16_to_f32_scalar(a[i]) * f16_to_f32_scalar(b[i]);
    return sum;
#endif
}

static inline float dot_f32_f16(const float *a, const uint16_t *b, size_t n) {
#if XM_HAS_AVX2_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), b0, acc0);
        __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i + 8)));
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), b1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), b0, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += a[i] * f16_to_f32_scalar(b[i]);
    return sum;
#elif XM_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t bv = vld1q_f16(reinterpret_cast<const __fp16 *>(b + i));
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(bv)));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vcvt_f32_f16(vget_high_f16(bv)));
    }
    acc0 = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc0);
    for (; i < n; ++i) sum += a[i] * f16_to_f32_scalar(b[i]);
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * f16_to_f32_scalar(b[i]);
    return sum;
#endif
}

#if XM_HAS_AVX2_F16C
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

static void gemm_f16_nt_run(const uint16_t *A, const uint16_t *B, float *C, size_t M, size_t N, size_t K) {
    if (M == 0 || N == 0) return;
    if (M == 1) {
        // Hot decode path: parallelize over N, 4 rows of B at a time to reuse A in L1
        size_t n_quad = (N + 3) / 4;
        parallel_for(n_quad, 16, [&](size_t s, size_t e) {
            for (size_t q = s; q < e; ++q) {
                size_t n = q * 4;
                if (n + 4 <= N) {
                    const uint16_t *b0 = B + (n + 0) * K;
                    const uint16_t *b1 = B + (n + 1) * K;
                    const uint16_t *b2 = B + (n + 2) * K;
                    const uint16_t *b3 = B + (n + 3) * K;
#if XM_HAS_AVX2_F16C
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 av = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(A + k)));
                        c0 = _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b0 + k))), c0);
                        c1 = _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b1 + k))), c1);
                        c2 = _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b2 + k))), c2);
                        c3 = _mm256_fmadd_ps(av, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b3 + k))), c3);
                    }
                    float s0 = hsum256(c0), s1 = hsum256(c1), s2 = hsum256(c2), s3 = hsum256(c3);
                    for (; k < K; ++k) {
                        float av = f16_to_f32_scalar(A[k]);
                        s0 += av * f16_to_f32_scalar(b0[k]);
                        s1 += av * f16_to_f32_scalar(b1[k]);
                        s2 += av * f16_to_f32_scalar(b2[k]);
                        s3 += av * f16_to_f32_scalar(b3[k]);
                    }
                    C[n + 0] = s0; C[n + 1] = s1; C[n + 2] = s2; C[n + 3] = s3;
#else
                    C[n + 0] = dot_f16_f16(A, b0, K);
                    C[n + 1] = dot_f16_f16(A, b1, K);
                    C[n + 2] = dot_f16_f16(A, b2, K);
                    C[n + 3] = dot_f16_f16(A, b3, K);
#endif
                } else {
                    for (size_t j = n; j < N; ++j) C[j] = dot_f16_f16(A, B + j * K, K);
                }
            }
        });
        return;
    }
    // Prefill / batch path: convert A rows on the fly per tile, process 4 cols of B at a time
    size_t n_tiles = (N + 3) / 4;
    if (M >= 4) {
        size_t total = M * n_tiles;
        parallel_for(total, 16, [&](size_t s, size_t e) {
            for (size_t t = s; t < e; ++t) {
                size_t m = t / n_tiles;
                size_t n = (t % n_tiles) * 4;
                const uint16_t *ar = A + m * K;
                float *cr = C + m * N;
                for (size_t j = n; j < std::min(n + 4, N); ++j) cr[j] = dot_f16_f16(ar, B + j * K, K);
            }
        });
    } else {
        parallel_for(n_tiles, 16, [&](size_t s, size_t e) {
            for (size_t q = s; q < e; ++q) {
                size_t n = q * 4;
                size_t n_end = std::min(n + 4, N);
                for (size_t j = n; j < n_end; ++j) {
                    const uint16_t *br = B + j * K;
                    for (size_t m = 0; m < M; ++m) C[m * N + j] = dot_f16_f16(A + m * K, br, K);
                }
            }
        });
    }
}

static void gemm_f32_nt_run(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    if (M == 0 || N == 0) return;
    if (M == 1) {
        parallel_for(N, 64, [&](size_t s, size_t e) {
            for (size_t j = s; j < e; ++j) C[j] = dot_f32_f32(A, B + j * K, K);
        });
        return;
    }
    parallel_for(M, 4, [&](size_t s, size_t e) {
        for (size_t m = s; m < e; ++m) {
            const float *ar = A + m * K;
            float *cr = C + m * N;
            for (size_t j = 0; j < N; ++j) cr[j] = dot_f32_f32(ar, B + j * K, K);
        }
    });
}

static void gemm_f32_nn_run(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    if (M == 0 || N == 0) return;
    parallel_for(M, 2, [&](size_t s, size_t e) {
        for (size_t m = s; m < e; ++m) {
            float *cr = C + m * N;
            std::memset(cr, 0, N * sizeof(float));
            const float *ar = A + m * K;
            for (size_t k = 0; k < K; ++k) {
                float av = ar[k];
                const float *br = B + k * N;
#if XM_HAS_AVX2_F16C
                __m256 va = _mm256_set1_ps(av);
                size_t j = 0;
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(cr + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(br + j), _mm256_loadu_ps(cr + j)));
                }
                for (; j < N; ++j) cr[j] += av * br[j];
#elif XM_HAS_NEON
                float32x4_t va = vdupq_n_f32(av);
                size_t j = 0;
                for (; j + 4 <= N; j += 4) {
                    vst1q_f32(cr + j, vmlaq_f32(vld1q_f32(cr + j), va, vld1q_f32(br + j)));
                }
                for (; j < N; ++j) cr[j] += av * br[j];
#else
                for (size_t j = 0; j < N; ++j) cr[j] += av * br[j];
#endif
            }
        }
    });
}

static void gemm_f32_tn_run(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    // A is [K, M], B is [K, N], C is [M, N]
    if (M == 0 || N == 0) return;
    parallel_for(M, 2, [&](size_t s, size_t e) {
        for (size_t m = s; m < e; ++m) {
            float *cr = C + m * N;
            std::memset(cr, 0, N * sizeof(float));
            for (size_t k = 0; k < K; ++k) {
                float av = A[k * M + m];
                const float *br = B + k * N;
                for (size_t j = 0; j < N; ++j) cr[j] += av * br[j];
            }
        }
    });
}

static void gemm_f16_nn_run(const uint16_t *A, const uint16_t *B, float *C, size_t M, size_t N, size_t K) {
    if (M == 0 || N == 0) return;
    std::vector<float> bf(K * N);
    for (size_t i = 0; i < K * N; ++i) bf[i] = f16_to_f32_scalar(B[i]);
    parallel_for(M, 2, [&](size_t s, size_t e) {
        for (size_t m = s; m < e; ++m) {
            float *cr = C + m * N;
            std::memset(cr, 0, N * sizeof(float));
            const uint16_t *ar = A + m * K;
            for (size_t k = 0; k < K; ++k) {
                float av = f16_to_f32_scalar(ar[k]);
                const float *br = bf.data() + k * N;
#if XM_HAS_AVX2_F16C
                __m256 va = _mm256_set1_ps(av);
                size_t j = 0;
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(cr + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(br + j), _mm256_loadu_ps(cr + j)));
                }
                for (; j < N; ++j) cr[j] += av * br[j];
#else
                for (size_t j = 0; j < N; ++j) cr[j] += av * br[j];
#endif
            }
        }
    });
}

// ===========================================================================
// Quantized GEMV dot-product helpers (matching GGUF / batch_and_quant.inc)
// ===========================================================================
static inline uint16_t rd_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float dot_q_row(const float *x, const uint8_t *row_ptr, size_t cols, int kind) {
    float acc = 0.0f;
    if (kind == KIND_MATRIX_Q4_0) {
        size_t nb = cols >> 5;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + b * 18;
            float d = f16_to_f32_scalar(rd_u16_le(blk));
            const float *xp = x + (b << 5);
            float bs = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t bv = blk[2 + j];
                bs += (float)((int)(bv & 15u) - 8) * xp[j] + (float)((int)(bv >> 4) - 8) * xp[16 + j];
            }
            acc += bs * d;
        }
    } else if (kind == KIND_MATRIX_Q8_0) {
        size_t nb = cols >> 5;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + b * 34;
            float d = f16_to_f32_scalar(rd_u16_le(blk));
            const float *xp = x + (b << 5);
            float bs = 0.0f;
            for (int j = 0; j < 32; ++j) bs += (float)((int8_t)blk[2 + j]) * xp[j];
            acc += bs * d;
        }
    } else if (kind == KIND_MATRIX_Q5_0) {
        size_t nb = cols >> 5;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + b * 22;
            float d = f16_to_f32_scalar(rd_u16_le(blk));
            uint32_t qh = rd_u32_le(blk + 2);
            const float *xp = x + (b << 5);
            float bs = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t bv = blk[6 + j];
                uint32_t xh0 = ((qh >> j) & 1u) << 4;
                uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
                bs += (float)((int)((bv & 15u) | xh0) - 16) * xp[j] +
                      (float)((int)((bv >> 4) | xh1) - 16) * xp[16 + j];
            }
            acc += bs * d;
        }
    } else if (kind == KIND_MATRIX_Q4_K) {
        size_t nb = cols >> 8;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + b * 144;
            float d = f16_to_f32_scalar(rd_u16_le(blk));
            float dmin = f16_to_f32_scalar(rd_u16_le(blk + 2));
            const uint8_t *sc = blk + 4;
            const uint8_t *qs = blk + 16;
            const float *xb = x + (b << 8);
            for (uint32_t c = 0; c < 4; ++c) {
                uint32_t is0 = c << 1, is1 = is0 + 1;
                uint8_t sc1, m1, sc2, m2;
                if (c < 2) {
                    sc1 = sc[is0] & 63u; m1 = sc[is0 + 4] & 63u;
                    sc2 = sc[is1] & 63u; m2 = sc[is1 + 4] & 63u;
                } else {
                    sc1 = (sc[is0 + 4] & 15u) | ((sc[is0 - 4] >> 6) << 4);
                    m1  = (sc[is0 + 4] >> 4)  | ((sc[is0]     >> 6) << 4);
                    sc2 = (sc[is1 + 4] & 15u) | ((sc[is1 - 4] >> 6) << 4);
                    m2  = (sc[is1 + 4] >> 4)  | ((sc[is1]     >> 6) << 4);
                }
                float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                float d2 = d * (float)sc2, min2 = dmin * (float)m2;
                const float *xp = xb + (c << 6);
                for (int l = 0; l < 32; ++l) {
                    uint8_t qv = qs[(c << 5) + l];
                    acc += (d1 * (float)(qv & 15u) - min1) * xp[l] +
                           (d2 * (float)(qv >> 4) - min2) * xp[32 + l];
                }
            }
        }
    } else if (kind == KIND_MATRIX_Q5_K) {
        size_t nb = cols >> 8;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + b * 176;
            float d = f16_to_f32_scalar(rd_u16_le(blk));
            float dmin = f16_to_f32_scalar(rd_u16_le(blk + 2));
            const uint8_t *sc = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            const float *xb = x + (b << 8);
            for (uint32_t c = 0; c < 4; ++c) {
                uint32_t is0 = c << 1, is1 = is0 + 1;
                uint8_t sc1, m1, sc2, m2;
                if (c < 2) {
                    sc1 = sc[is0] & 63u; m1 = sc[is0 + 4] & 63u;
                    sc2 = sc[is1] & 63u; m2 = sc[is1 + 4] & 63u;
                } else {
                    sc1 = (sc[is0 + 4] & 15u) | ((sc[is0 - 4] >> 6) << 4);
                    m1  = (sc[is0 + 4] >> 4)  | ((sc[is0]     >> 6) << 4);
                    sc2 = (sc[is1 + 4] & 15u) | ((sc[is1 - 4] >> 6) << 4);
                    m2  = (sc[is1 + 4] >> 4)  | ((sc[is1]     >> 6) << 4);
                }
                float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                float d2 = d * (float)sc2, min2 = dmin * (float)m2;
                uint32_t hm0 = 1u << is0, hm1 = 1u << is1;
                const float *xp = xb + (c << 6);
                for (int l = 0; l < 32; ++l) {
                    uint8_t qv = qs[(c << 5) + l];
                    uint8_t qhb = qh[l];
                    uint32_t q0 = (qv & 15u) | ((qhb & hm0) ? 16u : 0u);
                    uint32_t q1 = (qv >> 4)  | ((qhb & hm1) ? 16u : 0u);
                    acc += (d1 * (float)q0 - min1) * xp[l] + (d2 * (float)q1 - min2) * xp[32 + l];
                }
            }
        }
    } else if (kind == KIND_MATRIX_Q6_K) {
        size_t nb = cols >> 8;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + b * 210;
            float d = f16_to_f32_scalar(rd_u16_le(blk + 208));
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
            const float *xb = x + (b << 8);
            float bsum = 0.0f;
            for (int h = 0; h < 2; ++h) {
                const uint8_t *qlp = ql + (h << 6);
                const uint8_t *qhp = qh + (h << 5);
                const int8_t *scp = sc + (h << 3);
                const float *yp = xb + (h << 7);
                for (int l = 0; l < 32; ++l) {
                    int is = l >> 4;
                    uint8_t ql0 = qlp[l], ql1 = qlp[32 + l], qhv = qhp[l];
                    int q1 = (int)((ql0 & 15u) | ((qhv & 3u) << 4)) - 32;
                    int q2 = (int)((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)(((ql0 >> 4) & 15u) | (((qhv >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)(((ql1 >> 4) & 15u) | (((qhv >> 6) & 3u) << 4)) - 32;
                    bsum += (float)((int)scp[is] * q1) * yp[l] +
                            (float)((int)scp[is + 2] * q2) * yp[l + 32] +
                            (float)((int)scp[is + 4] * q3) * yp[l + 64] +
                            (float)((int)scp[is + 6] * q4) * yp[l + 96];
                }
            }
            acc += d * bsum;
        }
    }
    return acc;
}

static inline float silu_scalar(float v) {
    return v < -88.0f ? 0.0f : (v / (1.0f + std::exp(-v)));
}

static inline float gelu_scalar(float v) {
    if (v >= 10.0f) return v;
    if (v <= -10.0f) return 0.0f;
    float t = 0.7978845608f * (v + 0.044715f * v * v * v);
    if (t > 20.0f) t = 20.0f;
    if (t < -20.0f) t = -20.0f;
    return 0.5f * v * (1.0f + std::tanh(t));
}

} // namespace

// ===========================================================================
// Device / Buffer / Snapshot / Fence / Batch API
// ===========================================================================
XM_CPU_EXPORT xu_int xu_metal_native_available(void) { return 1; }
XM_CPU_EXPORT xu_int xu_metal_native_abi_version(void) { return 2; }
XM_CPU_EXPORT xu_int xu_metal_native_live_handles(void) { LockGuard g(g_gate); return g_live; }

XM_CPU_EXPORT xu_int xu_metal_native_device_new(void) {
    auto *d = new (std::nothrow) DeviceObj();
    if (!d) return XM_ALLOC;
    pool().ensure_started();
    LockGuard g(g_gate);
    cuda_ensure_init_locked();
    xu_int h = insert_locked(d, KIND_DEVICE);
    if (h < 0) delete d;
    return h;
}

XM_CPU_EXPORT xu_int xu_metal_native_device_close(xu_int h) {
    LockGuard g(g_gate);
    auto *d = static_cast<DeviceObj *>(lookup_locked(h, KIND_DEVICE));
    if (!d) return XM_HANDLE;
    if (d->children) return XM_BUSY;
    remove_locked(h);
    return 0;
}

XM_CPU_EXPORT xu_int xu_metal_native_device_release(xu_int h) {
    LockGuard g(g_gate);
    auto *d = static_cast<DeviceObj *>(lookup_locked(h, KIND_DEVICE));
    if (!d) return XM_HANDLE;
    remove_locked(h);
    return 0;
}

XM_CPU_EXPORT xu_int xu_metal_native_device_info(xu_int h, xu_int key) {
    LockGuard g(g_gate);
    auto *d = static_cast<DeviceObj *>(lookup_locked(h, KIND_DEVICE));
    if (!d) return XM_HANDLE;
    if (key == 1) return cuda_active() ? 0 : 1; // 0 = discrete VRAM, 1 = unified host memory
    if (key == 2) return d->dispatches;
    if (key == 3) return 1;
    if (key == 4) return (xu_int)MAX_WORDS;
    if (key == 5) return 0;
    if (key == 6) return 0;
    if (key == 7) return 1;
    return XM_BOUNDS;
}

XM_CPU_EXPORT xu_int xu_metal_native_device_name(xu_int h) {
    std::string cuda_nm;
    bool use_cuda = false;
    {
        LockGuard g(g_gate);
        if (!lookup_locked(h, KIND_DEVICE)) return XM_HANDLE;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (cuda_active()) { cuda_nm = g_cuda.device_name; use_cuda = true; }
#endif
    }
    if (use_cuda) return make_snapshot(cuda_nm.data(), cuda_nm.size());
#if XM_HAS_AVX2_F16C
    const char *nm = "Xu CPU Compute (AVX2+FMA+F16C)";
#elif XM_HAS_NEON
    const char *nm = "Xu CPU Compute (ARM64 NEON)";
#else
    const char *nm = "Xu CPU Compute (Portable)";
#endif
    return make_snapshot(nm, std::strlen(nm));
}

XM_CPU_EXPORT xu_int xu_metal_native_buffer_new(xu_int h, xu_int words, xu_int dtype) {
    if (dtype != 1) return XM_DTYPE;
    if (words < 0 || (xu_uint)words > MAX_WORDS) return XM_BOUNDS;
    DeviceObj *d = nullptr;
    {
        LockGuard g(g_gate);
        d = static_cast<DeviceObj *>(lookup_locked(h, KIND_DEVICE));
        if (!d) return XM_HANDLE;
        d->children++;
    }
    auto *b = new (std::nothrow) BufferObj(KIND_BUFFER, d, (size_t)words * 8, (uint64_t)words);
    if (!b || !b->valid_storage()) {
        delete b;
        LockGuard g(g_gate);
        d->children--;
        return XM_ALLOC;
    }
    LockGuard g(g_gate);
    xu_int res = insert_locked(b, KIND_BUFFER);
    if (res < 0) { delete b; d->children--; }
    return res;
}

XM_CPU_EXPORT xu_int xu_metal_native_buffer_put(xu_int h, xu_int index, xu_int value) {
    LockGuard g(g_gate);
    auto *b = static_cast<BufferObj *>(lookup_locked(h, KIND_BUFFER));
    if (!b) return XM_HANDLE;
    if (index < 0 || (xu_uint)index >= b->words) return XM_BOUNDS;
    if (!b->ensure_cpu_write(false)) return XM_ALLOC;
    uint64_t bits = (xu_uint)value;
    std::memcpy(b->data + (size_t)index * 8, &bits, 8);
    return 0;
}

XM_CPU_EXPORT xu_int xu_metal_native_buffer_write(xu_int h, xu_int offset, const xu_i64_span *src, xu_int first, xu_int count) {
    if (!src || !host_range(src->len, src->data, first, count, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *b = static_cast<BufferObj *>(lookup_locked(h, KIND_BUFFER));
    if (!b) return XM_HANDLE;
    if (offset < 0 || (xu_uint)offset > b->words || (xu_uint)count > b->words - (xu_uint)offset) return XM_BOUNDS;
    if (!b->ensure_cpu_write(offset == 0 && (uint64_t)count == b->words)) return XM_ALLOC;
    if (count) std::memmove(b->data + (size_t)offset * 8, src->data + first, (size_t)count * 8);
    return 0;
}

XM_CPU_EXPORT xu_int xu_metal_native_buffer_snapshot(xu_int h) {
    std::vector<uint8_t> copy;
    {
        LockGuard g(g_gate);
        auto *b = static_cast<BufferObj *>(lookup_locked(h, KIND_BUFFER));
        if (!b) return XM_HANDLE;
        if (!b->ensure_cpu_read()) return XM_ALLOC;
        size_t n = (size_t)b->words * 8;
        if (n > 0) { copy.resize(n); std::memcpy(copy.data(), b->data, n); }
    }
    return make_snapshot(copy.data(), copy.size());
}

XM_CPU_EXPORT xu_int xu_metal_native_buffer_close(xu_int h) { return release_buf_kind(h, KIND_BUFFER, false); }
XM_CPU_EXPORT xu_int xu_metal_native_buffer_release(xu_int h) { return release_buf_kind(h, KIND_BUFFER, true); }

XM_CPU_EXPORT xu_int xu_metal_native_snapshot_len(xu_int h) {
    LockGuard g(g_gate);
    auto *s = static_cast<SnapshotObj *>(lookup_locked(h, KIND_SNAPSHOT));
    return s ? (xu_int)s->bytes.size() : XM_HANDLE;
}
XM_CPU_EXPORT xu_int xu_metal_native_snapshot_byte(xu_int h, xu_int idx) {
    LockGuard g(g_gate);
    auto *s = static_cast<SnapshotObj *>(lookup_locked(h, KIND_SNAPSHOT));
    if (!s) return XM_HANDLE;
    if (idx < 0 || (size_t)idx >= s->bytes.size()) return XM_BOUNDS;
    return s->bytes[(size_t)idx];
}
static xu_int snap_word(xu_int h, xu_int idx, bool high) {
    LockGuard g(g_gate);
    auto *s = static_cast<SnapshotObj *>(lookup_locked(h, KIND_SNAPSHOT));
    if (!s) return XM_HANDLE;
    if (idx < 0 || (size_t)idx >= s->bytes.size() / 8) return XM_BOUNDS;
    uint64_t bits = 0;
    std::memcpy(&bits, s->bytes.data() + (size_t)idx * 8, 8);
    return (xu_int)(high ? (bits >> 32) : (bits & 0xFFFFFFFFULL));
}
XM_CPU_EXPORT xu_int xu_metal_native_snapshot_low(xu_int h, xu_int idx) { return snap_word(h, idx, false); }
XM_CPU_EXPORT xu_int xu_metal_native_snapshot_high(xu_int h, xu_int idx) { return snap_word(h, idx, true); }
XM_CPU_EXPORT xu_int xu_metal_native_snapshot_copy(xu_int h, xu_int first, const xu_i64_span_mut *dst, xu_int offset, xu_int count) {
    if (!dst || !host_range(dst->len, dst->data, offset, count, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *s = static_cast<SnapshotObj *>(lookup_locked(h, KIND_SNAPSHOT));
    if (!s) return XM_HANDLE;
    if ((s->bytes.size() & 7) || first < 0 || (size_t)first > s->bytes.size() / 8 ||
        (size_t)count > s->bytes.size() / 8 - (size_t)first) return XM_BOUNDS;
    if (count) std::memmove(dst->data + offset, s->bytes.data() + (size_t)first * 8, (size_t)count * 8);
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_snapshot_close(xu_int h) {
    LockGuard g(g_gate);
    if (!lookup_locked(h, KIND_SNAPSHOT)) return XM_HANDLE;
    remove_locked(h);
    return 0;
}

XM_CPU_EXPORT xu_int xu_metal_native_madd_i64(xu_int dst, xu_int ah, xu_int bh, xu_int factor, xu_int words) {
    if (words < 0 || (xu_uint)words > MAX_WORDS) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_BUFFER));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_BUFFER));
    auto *b = static_cast<BufferObj *>(lookup_locked(bh, KIND_BUFFER));
    if (!c || !a || !b) return XM_HANDLE;
    if (a->owner != c->owner || b->owner != c->owner) return XM_DEVICE;
    if ((xu_uint)words > c->words || (xu_uint)words > a->words || (xu_uint)words > b->words) return XM_BOUNDS;
    if (c == a || c == b) return XM_ALIAS;
    if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const uint64_t *pa = reinterpret_cast<const uint64_t *>(a->data);
    const uint64_t *pb = reinterpret_cast<const uint64_t *>(b->data);
    uint64_t *pc = reinterpret_cast<uint64_t *>(c->data);
    uint64_t f = (xu_uint)factor;
    for (xu_int i = 0; i < words; ++i) pc[i] = pa[i] * f + pb[i];
    return make_fence_locked(c->owner, 0);
}

XM_CPU_EXPORT xu_int xu_metal_native_fence_wait(xu_int h) {
    LockGuard g(g_gate);
    auto *f = static_cast<FenceObj *>(lookup_locked(h, KIND_FENCE));
    if (!f) return XM_HANDLE;
    if (!cuda_sync_stream() && f->status == 0) f->status = XM_COMMAND;
    return f->status;
}
XM_CPU_EXPORT xu_int xu_metal_native_fence_close(xu_int h) {
    LockGuard g(g_gate);
    auto *f = static_cast<FenceObj *>(lookup_locked(h, KIND_FENCE));
    if (!f) return XM_HANDLE;
    f->owner->children--;
    remove_locked(h);
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_fence_dispose(xu_int h) {
    LockGuard g(g_gate);
    auto *f = static_cast<FenceObj *>(lookup_locked(h, KIND_FENCE));
    if (!f) return XM_HANDLE;
    if (!cuda_sync_stream() && f->status == 0) f->status = XM_COMMAND;
    xu_int st = f->status;
    f->owner->children--;
    remove_locked(h);
    return st;
}

XM_CPU_EXPORT xu_int xu_metal_native_batch_new(xu_int dh) {
    LockGuard g(g_gate);
    auto *d = static_cast<DeviceObj *>(lookup_locked(dh, KIND_DEVICE));
    if (!d) return XM_HANDLE;
    auto *b = new (std::nothrow) BatchObj(d);
    if (!b) return XM_ALLOC;
    xu_int h = insert_locked(b, KIND_BATCH);
    if (h < 0) { delete b; return h; }
    d->children++;
    return h;
}
XM_CPU_EXPORT xu_int xu_metal_native_batch_commit(xu_int bh) {
    LockGuard g(g_gate);
    auto *b = static_cast<BatchObj *>(lookup_locked(bh, KIND_BATCH));
    if (!b) return XM_HANDLE;
    if (b->submitted) return XM_BUSY;
    b->submitted = true;
    return make_fence_locked(b->owner, b->last_err);
}
XM_CPU_EXPORT xu_int xu_metal_native_batch_close(xu_int bh) {
    LockGuard g(g_gate);
    auto *b = static_cast<BatchObj *>(lookup_locked(bh, KIND_BATCH));
    if (!b) return XM_HANDLE;
    b->owner->children--;
    remove_locked(bh);
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_batch_release(xu_int bh) {
    return xu_metal_native_batch_close(bh);
}

// ===========================================================================
// Matrix F32 / F16 Creation, Info, Read/Write, Close
// ===========================================================================
static xu_int matrix_typed_new(xu_int dh, xu_int rows, xu_int cols, int kind, size_t elem_sz) {
    if (rows < 0 || cols < 0 || rows > MATRIX_MAX_DIM || cols > MATRIX_MAX_DIM) return XM_BOUNDS;
    uint64_t cells = (uint64_t)rows * (uint64_t)cols;
    if (cells > MATRIX_MAX_CELLS) return XM_BOUNDS;
    size_t rb = (size_t)cols * elem_sz;
    size_t bytes = (size_t)cells * elem_sz;
    DeviceObj *d = nullptr;
    {
        LockGuard g(g_gate);
        d = static_cast<DeviceObj *>(lookup_locked(dh, KIND_DEVICE));
        if (!d) return XM_HANDLE;
        d->children++;
    }
    auto *m = new (std::nothrow) BufferObj(kind, d, bytes, cells, rows, cols, rb);
    if (!m || !m->valid_storage()) {
        delete m;
        LockGuard g(g_gate);
        d->children--;
        return XM_ALLOC;
    }
    LockGuard g(g_gate);
    xu_int h = insert_locked(m, kind);
    if (h < 0) { delete m; d->children--; }
    return h;
}

static xu_int matrix_typed_info(xu_int h, xu_int key, int kind) {
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, kind));
    if (!m) return XM_HANDLE;
    if (key == 1) return m->rows;
    if (key == 2) return m->cols;
    if (key == 3) return (xu_int)m->row_bytes;
    if (key == 4) return (xu_int)m->words;
    return XM_BOUNDS;
}

XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_new(xu_int d, xu_int r, xu_int c) { return matrix_typed_new(d, r, c, KIND_MATRIX_F32, 4); }
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_info(xu_int h, xu_int k) { return matrix_typed_info(h, k, KIND_MATRIX_F32); }
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_write(xu_int h, const xu_i64_span *src) {
    if (!src || !host_range(src->len, src->data, 0, src->len, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F32));
    if (!m) return XM_HANDLE;
    if ((uint64_t)src->len != m->words) return XM_BOUNDS;
    bool ok = true;
    for (xu_int i = 0; i < src->len; ++i) {
        if (src->data[i] < 0 || (xu_uint)src->data[i] > UINT32_MAX) return XM_BOUNDS;
        if (!f32_is_finite_u32((uint32_t)src->data[i])) ok = false;
    }
    std::vector<uint32_t> tmp((size_t)src->len);
    for (xu_int i = 0; i < src->len; ++i) tmp[(size_t)i] = (uint32_t)src->data[i];
    if (!m->upload_bytes_direct(tmp.data(), tmp.size() * 4u)) return XM_ALLOC;
    m->normal_ok = ok;
    m->normal_known = true;
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_write_bytes(xu_int h, const xu_u8_span *bytes) {
    if (!bytes || !host_range(bytes->len, bytes->data, 0, bytes->len, 1)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F32));
    if (!m) return XM_HANDLE;
    if ((uint64_t)bytes->len != m->words * 4ULL) return XM_BOUNDS;
    if (!m->upload_bytes_direct(bytes->data, (size_t)bytes->len)) return XM_ALLOC;
    m->normal_known = false;
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_snapshot(xu_int h) {
    std::vector<uint8_t> copy;
    {
        LockGuard g(g_gate);
        auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F32));
        if (!m) return XM_HANDLE;
        size_t n = (size_t)m->words * 4;
        if (n > 0) {
            copy.resize(n);
            if (m->gpu_valid && !m->cpu_valid && m->gpu_ptr) {
                if (!cuda_dtoh(copy.data(), m->gpu_ptr, n)) return XM_COMMAND;
            } else {
                if (!m->ensure_cpu_read()) return XM_ALLOC;
                std::memcpy(copy.data(), m->data, n);
            }
        }
    }
    return make_snapshot(copy.data(), copy.size());
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_copy(xu_int h, const xu_i64_span_mut *dst) {
    if (!dst || !host_range(dst->len, dst->data, 0, dst->len, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F32));
    if (!m) return XM_HANDLE;
    if ((uint64_t)dst->len < m->words) return XM_BOUNDS;
    if (m->words > 0) {
        if (m->gpu_valid && !m->cpu_valid && m->gpu_ptr) {
            std::vector<uint32_t> tmp((size_t)m->words);
            if (!cuda_dtoh(tmp.data(), m->gpu_ptr, tmp.size() * 4u)) return XM_COMMAND;
            for (uint64_t i = 0; i < m->words; ++i) dst->data[i] = (xu_int)tmp[(size_t)i];
        } else {
            if (!m->ensure_cpu_read()) return XM_ALLOC;
            const uint32_t *src = reinterpret_cast<const uint32_t *>(m->data);
            for (uint64_t i = 0; i < m->words; ++i) dst->data[i] = (xu_int)src[i];
        }
    }
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_snapshot_f32_copy(xu_int h, const xu_i64_span_mut *dst) {
    if (!dst || !host_range(dst->len, dst->data, 0, dst->len, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *s = static_cast<SnapshotObj *>(lookup_locked(h, KIND_SNAPSHOT));
    if (!s) return XM_HANDLE;
    if ((s->bytes.size() & 3) || (uint64_t)dst->len < s->bytes.size() / 4) return XM_BOUNDS;
    size_t n = s->bytes.size() / 4;
    for (size_t i = 0; i < n; ++i) {
        uint32_t b;
        std::memcpy(&b, s->bytes.data() + i * 4, 4);
        dst->data[i] = (xu_int)b;
    }
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_close(xu_int h) { return release_buf_kind(h, KIND_MATRIX_F32, false); }
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f32_release(xu_int h) { return release_buf_kind(h, KIND_MATRIX_F32, true); }

XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_new(xu_int d, xu_int r, xu_int c) { return matrix_typed_new(d, r, c, KIND_MATRIX_F16, 2); }
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_info(xu_int h, xu_int k) { return matrix_typed_info(h, k, KIND_MATRIX_F16); }
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_write(xu_int h, const xu_i64_span *src) {
    if (!src || !host_range(src->len, src->data, 0, src->len, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F16));
    if (!m) return XM_HANDLE;
    if ((uint64_t)src->len != m->words) return XM_BOUNDS;
    bool ok = true;
    for (xu_int i = 0; i < src->len; ++i) {
        if (src->data[i] < 0 || (xu_uint)src->data[i] > UINT16_MAX) return XM_BOUNDS;
        if (!f16_is_finite_u16((uint16_t)src->data[i])) ok = false;
    }
    std::vector<uint16_t> tmp((size_t)src->len);
    for (xu_int i = 0; i < src->len; ++i) tmp[(size_t)i] = (uint16_t)src->data[i];
    if (!m->upload_bytes_direct(tmp.data(), tmp.size() * 2u)) return XM_ALLOC;
    m->normal_ok = ok;
    m->normal_known = true;
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_write_bytes(xu_int h, const xu_u8_span *bytes) {
    if (!bytes || !host_range(bytes->len, bytes->data, 0, bytes->len, 1)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F16));
    if (!m) return XM_HANDLE;
    if ((uint64_t)bytes->len != m->words * 2ULL) return XM_BOUNDS;
    if (!m->upload_bytes_direct(bytes->data, (size_t)bytes->len)) return XM_ALLOC;
    m->normal_known = false;
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_copy(xu_int h, const xu_i64_span_mut *dst) {
    if (!dst || !host_range(dst->len, dst->data, 0, dst->len, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, KIND_MATRIX_F16));
    if (!m) return XM_HANDLE;
    if ((uint64_t)dst->len < m->words) return XM_BOUNDS;
    if (m->words > 0) {
        if (m->gpu_valid && !m->cpu_valid && m->gpu_ptr) {
            std::vector<uint16_t> tmp((size_t)m->words);
            if (!cuda_dtoh(tmp.data(), m->gpu_ptr, tmp.size() * 2u)) return XM_COMMAND;
            for (uint64_t i = 0; i < m->words; ++i) dst->data[i] = (xu_int)tmp[(size_t)i];
        } else {
            if (!m->ensure_cpu_read()) return XM_ALLOC;
            const uint16_t *src = m->f16();
            for (uint64_t i = 0; i < m->words; ++i) dst->data[i] = (xu_int)src[i];
        }
    }
    return 0;
}
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_close(xu_int h) { return release_buf_kind(h, KIND_MATRIX_F16, false); }
XM_CPU_EXPORT xu_int xu_metal_native_matrix_f16_release(xu_int h) { return release_buf_kind(h, KIND_MATRIX_F16, true); }

// Quantized matrix creation/info/write/close
static xu_int qmat_new(xu_int dh, xu_int rows, xu_int cols, xu_int block_elems, xu_int block_bytes, int kind) {
    if (rows < 0 || cols < 0 || rows > MATRIX_MAX_DIM || cols > MATRIX_MAX_DIM) return XM_BOUNDS;
    if (cols % block_elems != 0) return XM_SHAPE;
    uint64_t nb = (uint64_t)cols / (uint64_t)block_elems;
    size_t rb = (size_t)(nb * (uint64_t)block_bytes);
    size_t bytes = (size_t)rows * rb;
    DeviceObj *d = nullptr;
    {
        LockGuard g(g_gate);
        d = static_cast<DeviceObj *>(lookup_locked(dh, KIND_DEVICE));
        if (!d) return XM_HANDLE;
        d->children++;
    }
    auto *m = new (std::nothrow) BufferObj(kind, d, bytes, (uint64_t)rows * (uint64_t)cols, rows, cols, rb);
    if (!m || !m->valid_storage()) {
        delete m;
        LockGuard g(g_gate);
        d->children--;
        return XM_ALLOC;
    }
    m->byte_len = bytes;
    LockGuard g(g_gate);
    xu_int h = insert_locked(m, kind);
    if (h < 0) { delete m; d->children--; }
    return h;
}
static xu_int qmat_info(xu_int h, xu_int key, int kind) {
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, kind));
    if (!m) return XM_HANDLE;
    if (key == 1) return m->rows;
    if (key == 2) return m->cols;
    if (key == 3) return (xu_int)m->byte_len;
    if (key == 4) return (xu_int)m->words;
    return XM_BOUNDS;
}
static xu_int qmat_write(xu_int h, const xu_u8_span *bytes, int kind) {
    if (!bytes || !host_range(bytes->len, bytes->data, 0, bytes->len, 1)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *m = static_cast<BufferObj *>(lookup_locked(h, kind));
    if (!m) return XM_HANDLE;
    if ((size_t)bytes->len != m->byte_len) return XM_BOUNDS;
    if (!m->upload_bytes_direct(bytes->data, (size_t)bytes->len)) return XM_ALLOC;
    return 0;
}

#define DEF_QMAT(tag, kind, be, bb) \
    XM_CPU_EXPORT xu_int xu_metal_native_matrix_##tag##_new(xu_int d, xu_int r, xu_int c) { return qmat_new(d, r, c, be, bb, kind); } \
    XM_CPU_EXPORT xu_int xu_metal_native_matrix_##tag##_info(xu_int h, xu_int k) { return qmat_info(h, k, kind); } \
    XM_CPU_EXPORT xu_int xu_metal_native_matrix_##tag##_write(xu_int h, const xu_u8_span *b) { return qmat_write(h, b, kind); } \
    XM_CPU_EXPORT xu_int xu_metal_native_matrix_##tag##_close(xu_int h) { return release_buf_kind(h, kind, false); } \
    XM_CPU_EXPORT xu_int xu_metal_native_matrix_##tag##_release(xu_int h) { return release_buf_kind(h, kind, true); }

DEF_QMAT(q4_0, KIND_MATRIX_Q4_0, 32, 18)
DEF_QMAT(q8_0, KIND_MATRIX_Q8_0, 32, 34)
DEF_QMAT(q4_k, KIND_MATRIX_Q4_K, 256, 144)
DEF_QMAT(q5_0, KIND_MATRIX_Q5_0, 32, 22)
DEF_QMAT(q6_k, KIND_MATRIX_Q6_K, 256, 210)
DEF_QMAT(q5_k, KIND_MATRIX_Q5_K, 256, 176)
#undef DEF_QMAT

// ===========================================================================
// Dense GEMM & F16 Conversion
// ===========================================================================
static xu_int gemm_f32_impl(xu_int bh, xu_int dst, xu_int ah, xu_int bh2, int mode) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_MATRIX_F32));
    auto *b = static_cast<BufferObj *>(lookup_locked(bh2, KIND_MATRIX_F32));
    if (!c || !a || !b) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (a->owner != c->owner || b->owner != c->owner) return XM_DEVICE;
    if (c == a || c == b) return XM_ALIAS;
    if (mode == 0) { // NN
        if (a->rows != c->rows || b->cols != c->cols || a->cols != b->rows) return XM_SHAPE;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (cuda_active() && a->ensure_gpu_read() && b->ensure_gpu_read() && c->ensure_gpu_write(true) &&
            cu_gemm_f32(c->gpu_ptr, a->gpu_ptr, b->gpu_ptr, (uint32_t)c->rows, (uint32_t)c->cols, (uint32_t)a->cols, 0)) {
            return finish_op_locked(bat, c->owner, 0);
        }
#endif
        if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
        gemm_f32_nn_run(a->f32(), b->f32(), c->f32(), (size_t)c->rows, (size_t)c->cols, (size_t)a->cols);
    } else if (mode == 1) { // NT
        if (a->rows != c->rows || b->rows != c->cols || a->cols != b->cols) return XM_SHAPE;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (cuda_active() && a->ensure_gpu_read() && b->ensure_gpu_read() && c->ensure_gpu_write(true) &&
            cu_gemm_f32(c->gpu_ptr, a->gpu_ptr, b->gpu_ptr, (uint32_t)c->rows, (uint32_t)c->cols, (uint32_t)a->cols, 1)) {
            return finish_op_locked(bat, c->owner, 0);
        }
#endif
        if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
        gemm_f32_nt_run(a->f32(), b->f32(), c->f32(), (size_t)c->rows, (size_t)c->cols, (size_t)a->cols);
    } else { // TN
        if (a->cols != c->rows || b->cols != c->cols || a->rows != b->rows) return XM_SHAPE;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (cuda_active() && a->ensure_gpu_read() && b->ensure_gpu_read() && c->ensure_gpu_write(true) &&
            cu_gemm_f32(c->gpu_ptr, a->gpu_ptr, b->gpu_ptr, (uint32_t)c->rows, (uint32_t)c->cols, (uint32_t)a->rows, 2)) {
            return finish_op_locked(bat, c->owner, 0);
        }
#endif
        if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
        gemm_f32_tn_run(a->f32(), b->f32(), c->f32(), (size_t)c->rows, (size_t)c->cols, (size_t)a->rows);
    }
    return finish_op_locked(bat, c->owner, 0);
}

XM_CPU_EXPORT xu_int xu_metal_native_gemm_f32(xu_int c, xu_int a, xu_int b) { return gemm_f32_impl(-1, c, a, b, 0); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_gemm_f32(xu_int bat, xu_int c, xu_int a, xu_int b) { return gemm_f32_impl(bat < 0 ? 0 : bat, c, a, b, 0); }
XM_CPU_EXPORT xu_int xu_metal_native_gemm_f32_nt(xu_int c, xu_int a, xu_int b) { return gemm_f32_impl(-1, c, a, b, 1); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_gemm_f32_nt(xu_int bat, xu_int c, xu_int a, xu_int b) { return gemm_f32_impl(bat < 0 ? 0 : bat, c, a, b, 1); }
XM_CPU_EXPORT xu_int xu_metal_native_gemm_f32_tn(xu_int c, xu_int a, xu_int b) { return gemm_f32_impl(-1, c, a, b, 2); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_gemm_f32_tn(xu_int bat, xu_int c, xu_int a, xu_int b) { return gemm_f32_impl(bat < 0 ? 0 : bat, c, a, b, 2); }

static xu_int gemm_f16_impl(xu_int bh, xu_int dst, xu_int ah, xu_int bh2, bool tr_b) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F16));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_MATRIX_F16));
    auto *b = static_cast<BufferObj *>(lookup_locked(bh2, KIND_MATRIX_F16));
    if (!c || !a || !b) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (a->owner != c->owner || b->owner != c->owner) return XM_DEVICE;
    if (c == a || c == b) return XM_ALIAS;
    size_t M = (size_t)c->rows, N = (size_t)c->cols, K = (size_t)a->cols;
    if (!tr_b) {
        if (a->rows != c->rows || b->cols != c->cols || a->cols != b->rows) return XM_SHAPE;
    } else {
        if (a->rows != c->rows || b->rows != c->cols || a->cols != b->cols) return XM_SHAPE;
    }
    if (M > 0 && N > 0) {
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (cuda_active() && a->ensure_gpu_read() && b->ensure_gpu_read() && c->ensure_gpu_write(true) &&
            cu_gemm_f16(c->gpu_ptr, a->gpu_ptr, b->gpu_ptr, (uint32_t)M, (uint32_t)N, (uint32_t)K, tr_b)) {
            return finish_op_locked(bat, c->owner, 0);
        }
#endif
        if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
        std::vector<float> tmp(M * N);
        if (tr_b) gemm_f16_nt_run(a->f16(), b->f16(), tmp.data(), M, N, K);
        else gemm_f16_nn_run(a->f16(), b->f16(), tmp.data(), M, N, K);
        uint16_t *cp = c->f16();
        for (size_t i = 0; i < M * N; ++i) cp[i] = f32_to_f16_scalar(tmp[i]);
    }
    return finish_op_locked(bat, c->owner, 0);
}

XM_CPU_EXPORT xu_int xu_metal_native_gemm_f16(xu_int c, xu_int a, xu_int b) { return gemm_f16_impl(-1, c, a, b, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_gemm_f16(xu_int bat, xu_int c, xu_int a, xu_int b) { return gemm_f16_impl(bat < 0 ? 0 : bat, c, a, b, false); }
XM_CPU_EXPORT xu_int xu_metal_native_gemm_f16_nt(xu_int c, xu_int a, xu_int b) { return gemm_f16_impl(-1, c, a, b, true); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_gemm_f16_nt(xu_int bat, xu_int c, xu_int a, xu_int b) { return gemm_f16_impl(bat < 0 ? 0 : bat, c, a, b, true); }

static xu_int f16_to_f32_impl(xu_int bh, xu_int dst, xu_int src) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(src, KIND_MATRIX_F16));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols) return XM_SHAPE;
    size_t n = (size_t)c->words;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_f16_to_f32(x->gpu_ptr, c->gpu_ptr, (uint32_t)n)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const uint16_t *sp = x->f16();
    float *dp = c->f32();
#if XM_HAS_AVX2_F16C
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dp + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sp + i))));
    }
    for (; i < n; ++i) dp[i] = f16_to_f32_scalar(sp[i]);
#else
    for (size_t i = 0; i < n; ++i) dp[i] = f16_to_f32_scalar(sp[i]);
#endif
    return finish_op_locked(bat, c->owner, 0);
}
static xu_int f32_to_f16_impl(xu_int bh, xu_int dst, xu_int src) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F16));
    auto *x = static_cast<BufferObj *>(lookup_locked(src, KIND_MATRIX_F32));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols) return XM_SHAPE;
    size_t n = (size_t)c->words;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_f32_to_f16(x->gpu_ptr, c->gpu_ptr, (uint32_t)n)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *sp = x->f32();
    uint16_t *dp = c->f16();
#if XM_HAS_AVX2_F16C
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dp + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(sp + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    for (; i < n; ++i) dp[i] = f32_to_f16_scalar(sp[i]);
#else
    for (size_t i = 0; i < n; ++i) dp[i] = f32_to_f16_scalar(sp[i]);
#endif
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_f16_to_f32(xu_int d, xu_int s) { return f16_to_f32_impl(-1, d, s); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_f16_to_f32(xu_int bat, xu_int d, xu_int s) { return f16_to_f32_impl(bat < 0 ? 0 : bat, d, s); }
XM_CPU_EXPORT xu_int xu_metal_native_f32_to_f16(xu_int d, xu_int s) { return f32_to_f16_impl(-1, d, s); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_f32_to_f16(xu_int bat, xu_int d, xu_int s) { return f32_to_f16_impl(bat < 0 ? 0 : bat, d, s); }

// ===========================================================================
// Elementwise, Norm, Activation, RoPE, Softmax
// ===========================================================================
static xu_int rmsnorm_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int eps_bits) {
    float eps = 0.0f;
    if (!unpack_f32_bits(eps_bits, &eps) || eps <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    if (!c || !x || !w) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || w->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols || x->cols == 0 || w->rows != 1 || w->cols != x->cols) return XM_SHAPE;
    if (c == x || c == w) return XM_ALIAS;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && w->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_rmsnorm_f32(x->gpu_ptr, w->gpu_ptr, c->gpu_ptr, (uint32_t)rows, (uint32_t)cols, eps)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *xp = x->f32(), *wp = w->f32(); float *dp = c->f32();
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = xp + r * cols; float *dr = dp + r * cols;
        float acc = dot_f32_f32(xr, xr, cols);
        float inv = 1.0f / std::sqrt(acc / (float)cols + eps);
        for (size_t j = 0; j < cols; ++j) dr[j] = xr[j] * inv * wp[j];
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_rmsnorm_f32(xu_int d, xu_int x, xu_int w, xu_int e) { return rmsnorm_impl(-1, d, x, w, e); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_rmsnorm_f32(xu_int b, xu_int d, xu_int x, xu_int w, xu_int e) { return rmsnorm_impl(b < 0 ? 0 : b, d, x, w, e); }

static xu_int add_rmsnorm_impl(xu_int bh, xu_int dnh, xu_int dsh, xu_int ah, xu_int bh2, xu_int wh, xu_int eps_bits) {
    float eps = 0.0f;
    if (!unpack_f32_bits(eps_bits, &eps) || eps <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *dn = static_cast<BufferObj *>(lookup_locked(dnh, KIND_MATRIX_F32));
    auto *ds = static_cast<BufferObj *>(lookup_locked(dsh, KIND_MATRIX_F32));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_MATRIX_F32));
    auto *b = static_cast<BufferObj *>(lookup_locked(bh2, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    if (!dn || !ds || !a || !b || !w) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, dn->owner, &bat, &berr)) return berr;
    if (ds->owner != dn->owner || a->owner != dn->owner || b->owner != dn->owner || w->owner != dn->owner) return XM_DEVICE;
    if (a->cols == 0 || dn->rows != a->rows || dn->cols != a->cols || ds->rows != a->rows || ds->cols != a->cols ||
        b->rows != a->rows || b->cols != a->cols || w->rows != 1 || w->cols != a->cols) return XM_SHAPE;
    size_t rows = (size_t)a->rows, cols = (size_t)a->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && a->ensure_gpu_read() && b->ensure_gpu_read() && w->ensure_gpu_read() &&
        dn->ensure_gpu_write(true) && ds->ensure_gpu_write(true) &&
        cu_add_rmsnorm_f32(a->gpu_ptr, b->gpu_ptr, w->gpu_ptr, dn->gpu_ptr, ds->gpu_ptr,
                           (uint32_t)rows, (uint32_t)cols, eps)) {
        return finish_op_locked(bat, dn->owner, 0);
    }
#endif
    if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !w->ensure_cpu_read() ||
        !dn->ensure_cpu_write(true) || !ds->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        const float *ar = a->f32() + r * cols, *br = b->f32() + r * cols;
        float *sr = ds->f32() + r * cols, *nr = dn->f32() + r * cols;
        float acc = 0.0f;
        for (size_t j = 0; j < cols; ++j) { float v = ar[j] + br[j]; sr[j] = v; acc += v * v; }
        float inv = 1.0f / std::sqrt(acc / (float)cols + eps);
        const float *wp = w->f32();
        for (size_t j = 0; j < cols; ++j) nr[j] = sr[j] * inv * wp[j];
    }
    return finish_op_locked(bat, dn->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_add_rmsnorm_f32(xu_int dn, xu_int ds, xu_int a, xu_int b, xu_int w, xu_int e) { return add_rmsnorm_impl(-1, dn, ds, a, b, w, e); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_add_rmsnorm_f32(xu_int bat, xu_int dn, xu_int ds, xu_int a, xu_int b, xu_int w, xu_int e) { return add_rmsnorm_impl(bat < 0 ? 0 : bat, dn, ds, a, b, w, e); }

static xu_int layernorm_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int bih, xu_int eps_bits) {
    float eps = 0.0f;
    if (!unpack_f32_bits(eps_bits, &eps) || eps <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    auto *bi = static_cast<BufferObj *>(lookup_locked(bih, KIND_MATRIX_F32));
    if (!c || !x || !w || !bi) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || w->owner != c->owner || bi->owner != c->owner) return XM_DEVICE;
    if (x->cols == 0 || c->rows != x->rows || c->cols != x->cols || w->rows != 1 || w->cols != x->cols ||
        bi->rows != 1 || bi->cols != x->cols) return XM_SHAPE;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && w->ensure_gpu_read() && bi->ensure_gpu_read() &&
        c->ensure_gpu_write(true) &&
        cu_layernorm_f32(x->gpu_ptr, w->gpu_ptr, bi->gpu_ptr, c->gpu_ptr, (uint32_t)rows, (uint32_t)cols, eps)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || !bi->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x->f32() + r * cols; float *dr = c->f32() + r * cols;
        float sum = 0.0f; for (size_t j = 0; j < cols; ++j) sum += xr[j];
        float mean = sum / (float)cols;
        float var = 0.0f; for (size_t j = 0; j < cols; ++j) { float d = xr[j] - mean; var += d * d; }
        float inv = 1.0f / std::sqrt(var / (float)cols + eps);
        const float *wp = w->f32(), *bp = bi->f32();
        for (size_t j = 0; j < cols; ++j) dr[j] = ((xr[j] - mean) * inv) * wp[j] + bp[j];
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_layernorm_f32(xu_int d, xu_int x, xu_int w, xu_int b, xu_int e) { return layernorm_impl(-1, d, x, w, b, e); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_layernorm_f32(xu_int bat, xu_int d, xu_int x, xu_int w, xu_int b, xu_int e) { return layernorm_impl(bat < 0 ? 0 : bat, d, x, w, b, e); }

static xu_int softmax_impl(xu_int bh, xu_int dst, xu_int xh, bool is_log) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols) return XM_SHAPE;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
    if (cols > 0) {
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true) &&
            cu_softmax_f32(x->gpu_ptr, c->gpu_ptr, (uint32_t)rows, (uint32_t)cols, is_log ? 1u : 0u)) {
            return finish_op_locked(bat, c->owner, 0);
        }
#endif
        if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
        for (size_t r = 0; r < rows; ++r) {
            const float *xr = x->f32() + r * cols; float *dr = c->f32() + r * cols;
            float mx = xr[0]; for (size_t j = 1; j < cols; ++j) if (xr[j] > mx) mx = xr[j];
            float sum = 0.0f;
            for (size_t j = 0; j < cols; ++j) { float ev = std::exp(xr[j] - mx); dr[j] = ev; sum += ev; }
            if (is_log) {
                float lz = mx + std::log(sum);
                for (size_t j = 0; j < cols; ++j) dr[j] = xr[j] - lz;
            } else {
                float inv = 1.0f / sum;
                for (size_t j = 0; j < cols; ++j) dr[j] *= inv;
            }
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_softmax_f32(xu_int d, xu_int x) { return softmax_impl(-1, d, x, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_softmax_f32(xu_int bat, xu_int d, xu_int x) { return softmax_impl(bat < 0 ? 0 : bat, d, x, false); }
XM_CPU_EXPORT xu_int xu_metal_native_log_softmax_f32(xu_int d, xu_int x) { return softmax_impl(-1, d, x, true); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_log_softmax_f32(xu_int bat, xu_int d, xu_int x) { return softmax_impl(bat < 0 ? 0 : bat, d, x, true); }

static xu_int bin_ew_impl(xu_int bh, xu_int dst, xu_int ah, xu_int bh2, int op) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_MATRIX_F32));
    auto *b = static_cast<BufferObj *>(lookup_locked(bh2, KIND_MATRIX_F32));
    if (!c || !a || !b) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (a->owner != c->owner || b->owner != c->owner) return XM_DEVICE;
    bool b_row_bcast = (op == 0 && b->rows == 1 && b->cols == a->cols && a->rows > 1);
    if (c->rows != a->rows || c->cols != a->cols || (!b_row_bcast && (b->rows != a->rows || b->cols != a->cols))) return XM_SHAPE;
    size_t n = (size_t)c->words;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && a->ensure_gpu_read() && b->ensure_gpu_read() && c->ensure_gpu_write(true)) {
        bool ok = false;
        if (op == 0) ok = cu_add_f32(a->gpu_ptr, b->gpu_ptr, c->gpu_ptr, (uint32_t)n, (uint32_t)a->cols, b_row_bcast ? 1u : 0u);
        else if (op == 1) ok = cu_bin_ew_f32(g_cuda.k.mul_f32, a->gpu_ptr, b->gpu_ptr, c->gpu_ptr, (uint32_t)n);
        else if (op == 2) ok = cu_bin_ew_f32(g_cuda.k.swiglu_f32, a->gpu_ptr, b->gpu_ptr, c->gpu_ptr, (uint32_t)n);
        else ok = cu_bin_ew_f32(g_cuda.k.geglu_f32, a->gpu_ptr, b->gpu_ptr, c->gpu_ptr, (uint32_t)n);
        if (ok) return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *ap = a->f32(), *bp = b->f32(); float *dp = c->f32();
    if (op == 0) { // add
        if (b_row_bcast) {
            size_t rows = (size_t)a->rows, cols = (size_t)a->cols;
            for (size_t r = 0; r < rows; ++r) {
                const float *ar = ap + r * cols;
                float *dr = dp + r * cols;
                for (size_t col = 0; col < cols; ++col) dr[col] = ar[col] + bp[col];
            }
        } else {
            for (size_t i = 0; i < n; ++i) dp[i] = ap[i] + bp[i];
        }
    } else if (op == 1) { // mul
        for (size_t i = 0; i < n; ++i) dp[i] = ap[i] * bp[i];
    } else if (op == 2) { // swiglu
        for (size_t i = 0; i < n; ++i) dp[i] = silu_scalar(ap[i]) * bp[i];
    } else { // geglu
        for (size_t i = 0; i < n; ++i) dp[i] = gelu_scalar(ap[i]) * bp[i];
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_add_f32(xu_int d, xu_int a, xu_int b) { return bin_ew_impl(-1, d, a, b, 0); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_add_f32(xu_int bat, xu_int d, xu_int a, xu_int b) { return bin_ew_impl(bat < 0 ? 0 : bat, d, a, b, 0); }
XM_CPU_EXPORT xu_int xu_metal_native_mul_f32(xu_int d, xu_int a, xu_int b) { return bin_ew_impl(-1, d, a, b, 1); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_mul_f32(xu_int bat, xu_int d, xu_int a, xu_int b) { return bin_ew_impl(bat < 0 ? 0 : bat, d, a, b, 1); }
XM_CPU_EXPORT xu_int xu_metal_native_swiglu_f32(xu_int d, xu_int g, xu_int u) { return bin_ew_impl(-1, d, g, u, 2); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_swiglu_f32(xu_int bat, xu_int d, xu_int g, xu_int u) { return bin_ew_impl(bat < 0 ? 0 : bat, d, g, u, 2); }
XM_CPU_EXPORT xu_int xu_metal_native_geglu_f32(xu_int d, xu_int g, xu_int u) { return bin_ew_impl(-1, d, g, u, 3); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_geglu_f32(xu_int bat, xu_int d, xu_int g, xu_int u) { return bin_ew_impl(bat < 0 ? 0 : bat, d, g, u, 3); }

static xu_int un_ew_impl(xu_int bh, xu_int dst, xu_int xh, int op, float scalar = 0.0f) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols) return XM_SHAPE;
    size_t n = (size_t)c->words;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true)) {
        bool ok = false;
        if (op == 0) ok = cu_un_ew_f32(g_cuda.k.gelu_f32, x->gpu_ptr, c->gpu_ptr, (uint32_t)n);
        else if (op == 1) ok = cu_un_ew_f32(g_cuda.k.silu_f32, x->gpu_ptr, c->gpu_ptr, (uint32_t)n);
        else if (op == 2) ok = cu_un_ew_scalar_f32(g_cuda.k.scale_f32, x->gpu_ptr, c->gpu_ptr, scalar, (uint32_t)n);
        else if (op == 3) ok = cu_un_ew_scalar_f32(g_cuda.k.leaky_relu_f32, x->gpu_ptr, c->gpu_ptr, scalar, (uint32_t)n);
        else ok = cu_un_ew_f32(g_cuda.k.tanh_f32, x->gpu_ptr, c->gpu_ptr, (uint32_t)n);
        if (ok) return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *xp = x->f32(); float *dp = c->f32();
    if (op == 0) { // gelu
        for (size_t i = 0; i < n; ++i) dp[i] = gelu_scalar(xp[i]);
    } else if (op == 1) { // silu
        for (size_t i = 0; i < n; ++i) dp[i] = silu_scalar(xp[i]);
    } else if (op == 2) { // scale
        for (size_t i = 0; i < n; ++i) dp[i] = xp[i] * scalar;
    } else if (op == 3) { // leaky_relu
        for (size_t i = 0; i < n; ++i) { float v = xp[i]; dp[i] = v >= 0.0f ? v : v * scalar; }
    } else { // tanh
        for (size_t i = 0; i < n; ++i) {
            float v = xp[i];
            dp[i] = v > 20.0f ? 1.0f : (v < -20.0f ? -1.0f : std::tanh(v));
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_gelu_f32(xu_int d, xu_int x) { return un_ew_impl(-1, d, x, 0); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_gelu_f32(xu_int b, xu_int d, xu_int x) { return un_ew_impl(b < 0 ? 0 : b, d, x, 0); }
XM_CPU_EXPORT xu_int xu_metal_native_silu_f32(xu_int d, xu_int x) { return un_ew_impl(-1, d, x, 1); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_silu_f32(xu_int b, xu_int d, xu_int x) { return un_ew_impl(b < 0 ? 0 : b, d, x, 1); }
XM_CPU_EXPORT xu_int xu_metal_native_scale_f32(xu_int d, xu_int x, xu_int ab) {
    float a = 0.0f; if (!unpack_f32_bits(ab, &a)) return XM_NUMERICS;
    return un_ew_impl(-1, d, x, 2, a);
}
XM_CPU_EXPORT xu_int xu_metal_native_batch_scale_f32(xu_int b, xu_int d, xu_int x, xu_int ab) {
    float a = 0.0f; if (!unpack_f32_bits(ab, &a)) return XM_NUMERICS;
    return un_ew_impl(b < 0 ? 0 : b, d, x, 2, a);
}
XM_CPU_EXPORT xu_int xu_metal_native_leaky_relu_f32(xu_int d, xu_int x, xu_int sb) {
    float s = 0.0f; if (!unpack_f32_bits(sb, &s)) return XM_NUMERICS;
    return un_ew_impl(-1, d, x, 3, s);
}
XM_CPU_EXPORT xu_int xu_metal_native_batch_leaky_relu_f32(xu_int b, xu_int d, xu_int x, xu_int sb) {
    float s = 0.0f; if (!unpack_f32_bits(sb, &s)) return XM_NUMERICS;
    return un_ew_impl(b < 0 ? 0 : b, d, x, 3, s);
}
XM_CPU_EXPORT xu_int xu_metal_native_tanh_f32(xu_int d, xu_int x) { return un_ew_impl(-1, d, x, 4); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_tanh_f32(xu_int b, xu_int d, xu_int x) { return un_ew_impl(b < 0 ? 0 : b, d, x, 4); }

static xu_int rope_impl(xu_int bh, xu_int dst, xu_int xh, xu_int pos_off, xu_int hd, xu_int theta_bits, bool interleaved) {
    if (pos_off < 0 || pos_off > UINT32_MAX || hd <= 0 || (hd & 1) || hd > MATRIX_MAX_DIM) return XM_BOUNDS;
    float theta = 0.0f; if (!unpack_f32_bits(theta_bits, &theta) || theta <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols || (x->cols % hd) != 0) return XM_SHAPE;
    if (c == x) return XM_ALIAS;
    float log_theta = std::log(theta);
    size_t seq = (size_t)c->rows, cols = (size_t)c->cols, nh = cols / (size_t)hd, half = (size_t)(hd >> 1);
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_rope_f32(x->gpu_ptr, c->gpu_ptr, (uint32_t)seq, (uint32_t)cols, (uint32_t)nh, (uint32_t)hd,
                    (uint32_t)pos_off, log_theta, interleaved ? 1u : 0u)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < seq; ++r) {
        for (size_t h = 0; h < nh; ++h) {
            const float *xp = x->f32() + r * cols + h * (size_t)hd;
            float *dp = c->f32() + r * cols + h * (size_t)hd;
            for (size_t j = 0; j < half; ++j) {
                float freq = std::exp(-log_theta * ((float)(2 * j) / (float)hd));
                float ang = (float)(pos_off + (xu_int)r) * freq;
                float co = std::cos(ang), si = std::sin(ang);
                size_t i0 = interleaved ? (2 * j) : j;
                size_t i1 = interleaved ? (2 * j + 1) : (half + j);
                float v0 = xp[i0], v1 = xp[i1];
                dp[i0] = v0 * co - v1 * si;
                dp[i1] = v0 * si + v1 * co;
            }
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_rope_f32(xu_int d, xu_int x, xu_int p, xu_int hd, xu_int th) { return rope_impl(-1, d, x, p, hd, th, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_rope_f32(xu_int b, xu_int d, xu_int x, xu_int p, xu_int hd, xu_int th) { return rope_impl(b < 0 ? 0 : b, d, x, p, hd, th, false); }
XM_CPU_EXPORT xu_int xu_metal_native_rope_interleaved_f32(xu_int d, xu_int x, xu_int p, xu_int hd, xu_int th) { return rope_impl(-1, d, x, p, hd, th, true); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_rope_interleaved_f32(xu_int b, xu_int d, xu_int x, xu_int p, xu_int hd, xu_int th) { return rope_impl(b < 0 ? 0 : b, d, x, p, hd, th, true); }

static xu_int rope_yarn_impl(xu_int bh, xu_int dst, xu_int xh, const xu_i64_span *params) {
    if (!params || params->len != 10 || !params->data) return XM_SHAPE;
    const xu_int *pv = params->data;
    xu_int pos_off = pv[0], hd = pv[1], rdim_in = pv[2], il = pv[3], orig_ctx = pv[4];
    if (pos_off < 0 || pos_off > UINT32_MAX || hd <= 0 || (hd & 1) || hd > MATRIX_MAX_DIM) return XM_BOUNDS;
    xu_int rdim = (rdim_in <= 0 || rdim_in > hd) ? hd : rdim_in;
    if (rdim <= 0 || (rdim & 1)) return XM_SHAPE;
    float theta = 0, scale = 0, beta_fast = 0, beta_slow = 0, attn_factor = 0;
    if (!unpack_f32_bits(pv[5], &theta) || theta <= 0.0f ||
        !unpack_f32_bits(pv[6], &scale) || !unpack_f32_bits(pv[7], &beta_fast) ||
        !unpack_f32_bits(pv[8], &beta_slow) || !unpack_f32_bits(pv[9], &attn_factor)) return XM_NUMERICS;
    float eff_scale = scale <= 0.0f ? 1.0f : scale;
    float log_theta = std::log(theta);
    float two_pi = 6.283185307179586f;
    bool use_ntk = (eff_scale > 1.0f && orig_ctx > 0 && beta_fast > 0.0f && beta_slow > 0.0f);
    size_t half_r = (size_t)(rdim >> 1), half_hd = (size_t)(hd >> 1);
    float low = 0.0f, high = (float)(half_r > 0 ? half_r - 1 : 0);
    if (use_ntk) {
        low = ((float)rdim * std::log((float)orig_ctx / (beta_fast * two_pi))) / (2.0f * log_theta);
        high = ((float)rdim * std::log((float)orig_ctx / (beta_slow * two_pi))) / (2.0f * log_theta);
        if (low < 0.0f) low = 0.0f;
        if (high > (float)(half_r - 1)) high = (float)(half_r - 1);
        if (high <= low) high = low + 0.001f;
    }
    float mscale = attn_factor > 0.0f ? attn_factor : (eff_scale > 1.0f ? (0.1f * std::log(eff_scale) + 1.0f) : 1.0f);
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols || (x->cols % hd) != 0) return XM_SHAPE;
    if (c == x) return XM_ALIAS;
    size_t seq = (size_t)c->rows, cols = (size_t)c->cols, nh = cols / (size_t)hd;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_rope_yarn_f32(x->gpu_ptr, c->gpu_ptr, (uint32_t)seq, (uint32_t)cols, (uint32_t)nh,
                         (uint32_t)hd, (uint32_t)rdim, (uint32_t)pos_off, il ? 1u : 0u,
                         log_theta, eff_scale, use_ntk ? 1u : 0u, low, high, mscale)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < seq; ++r) {
        for (size_t h = 0; h < nh; ++h) {
            const float *xp = x->f32() + r * cols + h * (size_t)hd;
            float *dp = c->f32() + r * cols + h * (size_t)hd;
            for (size_t j = 0; j < half_hd; ++j) {
                if (j >= half_r) {
                    dp[2 * j] = xp[2 * j];
                    dp[2 * j + 1] = xp[2 * j + 1];
                    continue;
                }
                float base_f = std::exp(-log_theta * ((float)(2 * j) / (float)rdim));
                float freq = base_f / eff_scale;
                if (use_ntk) {
                    float ramp = std::max(0.0f, std::min(1.0f, ((float)j - low) / (high - low)));
                    float gamma = 1.0f - ramp;
                    freq = (1.0f - gamma) * (base_f / eff_scale) + gamma * base_f;
                }
                float ang = (float)(pos_off + (xu_int)r) * freq;
                float co = std::cos(ang) * mscale, si = std::sin(ang) * mscale;
                size_t i0 = il ? (2 * j) : j;
                size_t i1 = il ? (2 * j + 1) : (half_r + j);
                float v0 = xp[i0], v1 = xp[i1];
                dp[i0] = v0 * co - v1 * si;
                dp[i1] = v0 * si + v1 * co;
            }
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_rope_yarn_f32(xu_int d, xu_int x, const xu_i64_span *p) { return rope_yarn_impl(-1, d, x, p); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_rope_yarn_f32(xu_int b, xu_int d, xu_int x, const xu_i64_span *p) { return rope_yarn_impl(b < 0 ? 0 : b, d, x, p); }

static xu_int rope_freqs_impl(xu_int bh, xu_int dst, xu_int xh, xu_int fh, xu_int pos_off, xu_int hd, xu_int scale_bits) {
    if (pos_off < 0 || pos_off > UINT32_MAX || hd <= 0 || (hd & 1) || hd > MATRIX_MAX_DIM) return XM_BOUNDS;
    float scale = 1.0f; if (!unpack_f32_bits(scale_bits, &scale)) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *fr = static_cast<BufferObj *>(lookup_locked(fh, KIND_MATRIX_F32));
    if (!c || !x || !fr) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || fr->owner != c->owner) return XM_DEVICE;
    size_t half = (size_t)(hd >> 1);
    if (c->rows != x->rows || c->cols != x->cols || (x->cols % hd) != 0 || fr->rows != 1 || (size_t)fr->cols != half) return XM_SHAPE;
    if (c == x || c == fr) return XM_ALIAS;
    size_t seq = (size_t)c->rows, cols = (size_t)c->cols, nh = cols / (size_t)hd;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && fr->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_rope_freqs_f32(x->gpu_ptr, fr->gpu_ptr, c->gpu_ptr, (uint32_t)seq, (uint32_t)cols,
                          (uint32_t)nh, (uint32_t)hd, (uint32_t)pos_off, scale)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !fr->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *fp = fr->f32();
    for (size_t r = 0; r < seq; ++r) {
        for (size_t h = 0; h < nh; ++h) {
            const float *xp = x->f32() + r * cols + h * (size_t)hd;
            float *dp = c->f32() + r * cols + h * (size_t)hd;
            for (size_t j = 0; j < half; ++j) {
                float ang = (float)(pos_off + (xu_int)r) * fp[j];
                float co = std::cos(ang) * scale, si = std::sin(ang) * scale;
                float v0 = xp[j], v1 = xp[half + j];
                dp[j] = v0 * co - v1 * si;
                dp[half + j] = v0 * si + v1 * co;
            }
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_rope_freqs_f32(xu_int d, xu_int x, xu_int fr, xu_int p, xu_int hd, xu_int sc) { return rope_freqs_impl(-1, d, x, fr, p, hd, sc); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_rope_freqs_f32(xu_int b, xu_int d, xu_int x, xu_int fr, xu_int p, xu_int hd, xu_int sc) { return rope_freqs_impl(b < 0 ? 0 : b, d, x, fr, p, hd, sc); }

// ===========================================================================
// Attention & KV Cache
// ===========================================================================
static xu_int qk_norm_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int nh, xu_int eps_bits) {
    float eps = 0.0f; if (!unpack_f32_bits(eps_bits, &eps) || eps <= 0.0f) return XM_NUMERICS;
    if (nh <= 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    if (!c || !x || !w) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || w->owner != c->owner) return XM_DEVICE;
    if (x->cols == 0 || (x->cols % nh) != 0 || c->rows != x->rows || c->cols != x->cols) return XM_SHAPE;
    size_t hd = (size_t)(x->cols / nh);
    if (w->rows != 1 || (size_t)w->cols != hd) return XM_SHAPE;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && w->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_qk_norm_f32(x->gpu_ptr, w->gpu_ptr, c->gpu_ptr, (uint32_t)rows, (uint32_t)cols, (uint32_t)nh, (uint32_t)hd, eps)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t h = 0; h < (size_t)nh; ++h) {
            const float *xr = x->f32() + r * cols + h * hd;
            float *dr = c->f32() + r * cols + h * hd;
            float acc = dot_f32_f32(xr, xr, hd);
            float inv = 1.0f / std::sqrt(acc / (float)hd + eps);
            for (size_t j = 0; j < hd; ++j) dr[j] = xr[j] * inv * w->f32()[j];
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_qk_norm_f32(xu_int d, xu_int x, xu_int w, xu_int nh, xu_int e) { return qk_norm_impl(-1, d, x, w, nh, e); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_qk_norm_f32(xu_int b, xu_int d, xu_int x, xu_int w, xu_int nh, xu_int e) { return qk_norm_impl(b < 0 ? 0 : b, d, x, w, nh, e); }

static xu_int kv_append_impl(xu_int bh, xu_int ch, xu_int sh, xu_int pos_off, bool cache_f16) {
    if (pos_off < 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *cache = static_cast<BufferObj *>(lookup_locked(ch, cache_f16 ? KIND_MATRIX_F16 : KIND_MATRIX_F32));
    auto *src = static_cast<BufferObj *>(lookup_locked(sh, KIND_MATRIX_F32));
    if (!cache || !src) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, cache->owner, &bat, &berr)) return berr;
    if (src->owner != cache->owner) return XM_DEVICE;
    if (src->cols != cache->cols || (xu_uint)pos_off > (xu_uint)cache->rows || (xu_uint)src->rows > (xu_uint)(cache->rows - pos_off)) return XM_SHAPE;
    size_t rows = (size_t)src->rows, cols = (size_t)src->cols;
    size_t n = rows * cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && src->ensure_gpu_read() && cache->ensure_gpu_write(n == (size_t)cache->words && pos_off == 0) &&
        cu_kv_append(src->gpu_ptr, cache->gpu_ptr, (uint32_t)n, (uint32_t)((size_t)pos_off * cols), cache_f16)) {
        return finish_op_locked(bat, cache->owner, 0);
    }
#endif
    if (!src->ensure_cpu_read() || !cache->ensure_cpu_write(n == (size_t)cache->words && pos_off == 0)) return XM_ALLOC;
    if (cache_f16) {
        const float *sp = src->f32();
        uint16_t *dp = cache->f16() + (size_t)pos_off * cols;
        for (size_t i = 0; i < n; ++i) dp[i] = f32_to_f16_scalar(sp[i]);
    } else {
        std::memcpy(cache->f32() + (size_t)pos_off * cols, src->f32(), rows * cols * sizeof(float));
    }
    return finish_op_locked(bat, cache->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_kv_cache_append_f32(xu_int c, xu_int s, xu_int p) { return kv_append_impl(-1, c, s, p, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_kv_cache_append_f32(xu_int b, xu_int c, xu_int s, xu_int p) { return kv_append_impl(b < 0 ? 0 : b, c, s, p, false); }
XM_CPU_EXPORT xu_int xu_metal_native_kv_cache_append_f16(xu_int c, xu_int s, xu_int p) { return kv_append_impl(-1, c, s, p, true); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_kv_cache_append_f16(xu_int b, xu_int c, xu_int s, xu_int p) { return kv_append_impl(b < 0 ? 0 : b, c, s, p, true); }

template <bool K_F16, bool CAUSAL, bool BIDIR>
static void attn_run(const float *Q, const void *K, const void *V, float *O,
                     size_t seq_len, size_t kv_len, size_t n_heads, size_t n_kv_heads, size_t hd, float scale) {
    size_t kv_mul = n_heads / n_kv_heads;
    size_t q_stride = n_heads * hd;
    size_t kv_stride = n_kv_heads * hd;
    size_t total_jobs = seq_len * n_heads;
    parallel_for(total_jobs, 2, [&](size_t s, size_t e) {
        std::vector<float> acc(hd);
        for (size_t job = s; job < e; ++job) {
            size_t qr = job / n_heads;
            size_t h = job % n_heads;
            size_t kvh = h / kv_mul;
            size_t max_t = BIDIR ? (kv_len - 1) : (CAUSAL ? ((kv_len - seq_len) + qr) : (kv_len - 1));
            const float *qp = Q + qr * q_stride + h * hd;
            float *op = O + qr * q_stride + h * hd;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float rmax = -std::numeric_limits<float>::infinity();
            float lsum = 0.0f;
            for (size_t t = 0; t <= max_t; ++t) {
                float sc;
                if constexpr (K_F16) {
                    const uint16_t *kp = static_cast<const uint16_t *>(K) + t * kv_stride + kvh * hd;
                    sc = dot_f32_f16(qp, kp, hd) * scale;
                } else {
                    const float *kp = static_cast<const float *>(K) + t * kv_stride + kvh * hd;
                    sc = dot_f32_f32(qp, kp, hd) * scale;
                }
                float alpha = 0.0f, p = 1.0f;
                if (t == 0) { rmax = sc; lsum = 1.0f; }
                else {
                    float nm = std::max(rmax, sc);
                    alpha = std::exp(rmax - nm);
                    p = std::exp(sc - nm);
                    lsum = lsum * alpha + p;
                    rmax = nm;
                }
                if constexpr (K_F16) {
                    const uint16_t *vp = static_cast<const uint16_t *>(V) + t * kv_stride + kvh * hd;
                    for (size_t d = 0; d < hd; ++d) acc[d] = (t == 0 ? 0.0f : acc[d] * alpha) + p * f16_to_f32_scalar(vp[d]);
                } else {
                    const float *vp = static_cast<const float *>(V) + t * kv_stride + kvh * hd;
                    for (size_t d = 0; d < hd; ++d) acc[d] = (t == 0 ? 0.0f : acc[d] * alpha) + p * vp[d];
                }
            }
            float inv = 1.0f / lsum;
            for (size_t d = 0; d < hd; ++d) op[d] = acc[d] * inv;
        }
    });
}

static xu_int attn_impl(xu_int bh, xu_int dst, xu_int qh, xu_int kh, xu_int vh,
                        xu_int kv_len_in, xu_int n_heads, xu_int n_kv_heads, xu_int scale_bits,
                        bool kv_f16, bool decode_only, bool bidir) {
    if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) return XM_SHAPE;
    float scale = 0.0f; if (!unpack_f32_bits(scale_bits, &scale) || scale <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    int kkind = kv_f16 ? KIND_MATRIX_F16 : KIND_MATRIX_F32;
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *q = static_cast<BufferObj *>(lookup_locked(qh, KIND_MATRIX_F32));
    auto *k = static_cast<BufferObj *>(lookup_locked(kh, kkind));
    auto *v = static_cast<BufferObj *>(lookup_locked(vh, kkind));
    if (!c || !q || !k || !v) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (q->owner != c->owner || k->owner != c->owner || v->owner != c->owner) return XM_DEVICE;
    if (q->cols == 0 || (q->cols % n_heads) != 0) return XM_SHAPE;
    size_t hd = (size_t)(q->cols / n_heads);
    xu_int kv_len = kv_len_in < 0 ? k->rows : kv_len_in;
    if (decode_only && (q->rows != 1 || c->rows != 1)) return XM_SHAPE;
    if (kv_len <= 0 || c->rows != q->rows || c->cols != q->cols ||
        k->cols != n_kv_heads * (xu_int)hd || v->cols != k->cols ||
        kv_len > k->rows || kv_len > v->rows) return XM_SHAPE;
    if (!bidir && !decode_only && kv_len < q->rows) return XM_SHAPE;
    if (c == q) return XM_ALIAS;
    if (c->words > 0) {
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
        if (hd <= 256u && cuda_active() && q->ensure_gpu_read() && k->ensure_gpu_read() && v->ensure_gpu_read() &&
            c->ensure_gpu_write(true) &&
            cu_attention(q->gpu_ptr, k->gpu_ptr, v->gpu_ptr, c->gpu_ptr,
                         (uint32_t)q->rows, (uint32_t)kv_len, (uint32_t)n_heads, (uint32_t)n_kv_heads,
                         (uint32_t)hd, scale, bidir ? 1u : 0u, kv_f16)) {
            return finish_op_locked(bat, c->owner, 0);
        }
#endif
        if (!q->ensure_cpu_read() || !k->ensure_cpu_read() || !v->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
        if (kv_f16) {
            if (bidir) attn_run<true, false, true>(q->f32(), k->data, v->data, c->f32(), (size_t)q->rows, (size_t)kv_len, (size_t)n_heads, (size_t)n_kv_heads, hd, scale);
            else attn_run<true, true, false>(q->f32(), k->data, v->data, c->f32(), (size_t)q->rows, (size_t)kv_len, (size_t)n_heads, (size_t)n_kv_heads, hd, scale);
        } else {
            attn_run<false, true, false>(q->f32(), k->data, v->data, c->f32(), (size_t)q->rows, (size_t)kv_len, (size_t)n_heads, (size_t)n_kv_heads, hd, scale);
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_causal_attention_f32(xu_int d, xu_int q, xu_int k, xu_int v, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(-1, d, q, k, v, -1, nh, nkv, sc, false, false, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_causal_attention_f32(xu_int b, xu_int d, xu_int q, xu_int k, xu_int v, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(b < 0 ? 0 : b, d, q, k, v, -1, nh, nkv, sc, false, false, false); }
XM_CPU_EXPORT xu_int xu_metal_native_causal_attention_f16(xu_int d, xu_int q, xu_int k, xu_int v, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(-1, d, q, k, v, -1, nh, nkv, sc, true, false, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_causal_attention_f16(xu_int b, xu_int d, xu_int q, xu_int k, xu_int v, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(b < 0 ? 0 : b, d, q, k, v, -1, nh, nkv, sc, true, false, false); }
XM_CPU_EXPORT xu_int xu_metal_native_bidirectional_attention_f16(xu_int d, xu_int q, xu_int k, xu_int v, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(-1, d, q, k, v, -1, nh, nkv, sc, true, false, true); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_bidirectional_attention_f16(xu_int b, xu_int d, xu_int q, xu_int k, xu_int v, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(b < 0 ? 0 : b, d, q, k, v, -1, nh, nkv, sc, true, false, true); }
XM_CPU_EXPORT xu_int xu_metal_native_attention_decode_f32(xu_int d, xu_int q, xu_int k, xu_int v, xu_int kl, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(-1, d, q, k, v, kl, nh, nkv, sc, false, true, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_attention_decode_f32(xu_int b, xu_int d, xu_int q, xu_int k, xu_int v, xu_int kl, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(b < 0 ? 0 : b, d, q, k, v, kl, nh, nkv, sc, false, true, false); }
XM_CPU_EXPORT xu_int xu_metal_native_attention_decode_f16(xu_int d, xu_int q, xu_int k, xu_int v, xu_int kl, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(-1, d, q, k, v, kl, nh, nkv, sc, true, true, false); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_attention_decode_f16(xu_int b, xu_int d, xu_int q, xu_int k, xu_int v, xu_int kl, xu_int nh, xu_int nkv, xu_int sc) { return attn_impl(b < 0 ? 0 : b, d, q, k, v, kl, nh, nkv, sc, true, true, false); }

static xu_int paged_kv_append_f16_impl(xu_int bh, xu_int pagesh, xu_int srch, xu_int bth, const xu_i64_span *params) {
    if (!params || !host_range(params->len, params->data, 0, params->len, 8) || params->len < 2) return XM_BOUNDS;
    xu_int pos_off = params->data[0], bsz = params->data[1];
    if (pos_off < 0 || bsz <= 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *pages = static_cast<BufferObj *>(lookup_locked(pagesh, KIND_MATRIX_F16));
    auto *src = static_cast<BufferObj *>(lookup_locked(srch, KIND_MATRIX_F32));
    auto *bt = static_cast<BufferObj *>(lookup_locked(bth, KIND_MATRIX_F32));
    if (!pages || !src || !bt) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, pages->owner, &bat, &berr)) return berr;
    if (src->owner != pages->owner || bt->owner != pages->owner) return XM_DEVICE;
    if (bt->rows == 0 || pages->rows == 0 || (pages->rows % bsz) != 0 || src->cols != pages->cols || (src->rows > 0 && (src->rows % bt->rows) != 0)) return XM_SHAPE;
    size_t n_seqs = (size_t)bt->rows, seq_len = (size_t)src->rows / n_seqs, cols = (size_t)pages->cols;
    if (!src->ensure_cpu_read() || !bt->ensure_cpu_read() || !pages->ensure_cpu_write(false)) return XM_ALLOC;
    for (size_t sq = 0; sq < n_seqs; ++sq) {
        for (size_t t = 0; t < seq_len; ++t) {
            size_t lp = (size_t)pos_off + t;
            size_t lb = lp / (size_t)bsz, off = lp % (size_t)bsz;
            size_t pb = (size_t)std::max(0.0f, bt->f32()[sq * (size_t)bt->cols + lb]);
            size_t pr = pb * (size_t)bsz + off;
            if (pr >= (size_t)pages->rows) return XM_BOUNDS;
            const float *sp = src->f32() + (sq * seq_len + t) * cols;
            uint16_t *dp = pages->f16() + pr * cols;
            for (size_t c = 0; c < cols; ++c) dp[c] = f32_to_f16_scalar(sp[c]);
        }
    }
    return finish_op_locked(bat, pages->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_paged_kv_cache_append_f16(xu_int p, xu_int s, xu_int bt, const xu_i64_span *pa) { return paged_kv_append_f16_impl(-1, p, s, bt, pa); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_paged_kv_cache_append_f16(xu_int b, xu_int p, xu_int s, xu_int bt, const xu_i64_span *pa) { return paged_kv_append_f16_impl(b < 0 ? 0 : b, p, s, bt, pa); }

static xu_int paged_attn_decode_f16_impl(xu_int bh, xu_int dst, xu_int qh, xu_int kh, xu_int vh, xu_int bth, const xu_i64_span *params) {
    if (!params || !host_range(params->len, params->data, 0, params->len, 8) || params->len < 5) return XM_BOUNDS;
    xu_int kv_len = params->data[0], bsz = params->data[1], n_heads = params->data[2], n_kv = params->data[3];
    float scale = 0.0f;
    if (kv_len <= 0 || bsz <= 0 || n_heads <= 0 || n_kv <= 0 || (n_heads % n_kv) != 0) return XM_SHAPE;
    if (!unpack_f32_bits(params->data[4], &scale) || scale <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *q = static_cast<BufferObj *>(lookup_locked(qh, KIND_MATRIX_F32));
    auto *k = static_cast<BufferObj *>(lookup_locked(kh, KIND_MATRIX_F16));
    auto *v = static_cast<BufferObj *>(lookup_locked(vh, KIND_MATRIX_F16));
    auto *bt = static_cast<BufferObj *>(lookup_locked(bth, KIND_MATRIX_F32));
    if (!c || !q || !k || !v || !bt) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    size_t hd = (size_t)(q->cols / n_heads), kv_mul = (size_t)(n_heads / n_kv);
    size_t n_seqs = (size_t)q->rows, kv_stride = (size_t)k->cols, q_stride = (size_t)q->cols;
    if (!q->ensure_cpu_read() || !k->ensure_cpu_read() || !v->ensure_cpu_read() || !bt->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    std::vector<float> acc(hd);
    for (size_t sq = 0; sq < n_seqs; ++sq) {
        for (size_t h = 0; h < (size_t)n_heads; ++h) {
            size_t kvh = h / kv_mul;
            const float *qp = q->f32() + sq * q_stride + h * hd;
            float *op = c->f32() + sq * q_stride + h * hd;
            std::fill(acc.begin(), acc.end(), 0.0f);
            float rmax = -std::numeric_limits<float>::infinity(), lsum = 0.0f;
            for (size_t t = 0; t < (size_t)kv_len; ++t) {
                size_t lb = t / (size_t)bsz, off = t % (size_t)bsz;
                size_t pb = (size_t)std::max(0.0f, bt->f32()[sq * (size_t)bt->cols + lb]);
                size_t pr = pb * (size_t)bsz + off;
                const uint16_t *kp = k->f16() + pr * kv_stride + kvh * hd;
                const uint16_t *vp = v->f16() + pr * kv_stride + kvh * hd;
                float sc = dot_f32_f16(qp, kp, hd) * scale;
                float alpha = 0.0f, p = 1.0f;
                if (t == 0) { rmax = sc; lsum = 1.0f; }
                else {
                    float nm = std::max(rmax, sc);
                    alpha = std::exp(rmax - nm); p = std::exp(sc - nm);
                    lsum = lsum * alpha + p; rmax = nm;
                }
                for (size_t d = 0; d < hd; ++d) acc[d] = (t == 0 ? 0.0f : acc[d] * alpha) + p * f16_to_f32_scalar(vp[d]);
            }
            float inv = 1.0f / lsum;
            for (size_t d = 0; d < hd; ++d) op[d] = acc[d] * inv;
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_paged_attention_decode_f16(xu_int d, xu_int q, xu_int k, xu_int v, xu_int bt, const xu_i64_span *pa) { return paged_attn_decode_f16_impl(-1, d, q, k, v, bt, pa); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_paged_attention_decode_f16(xu_int b, xu_int d, xu_int q, xu_int k, xu_int v, xu_int bt, const xu_i64_span *pa) { return paged_attn_decode_f16_impl(b < 0 ? 0 : b, d, q, k, v, bt, pa); }

// ===========================================================================
// Embedding, Argmax, Quantized GEMV & MoE
// ===========================================================================
static xu_int embedding_impl(xu_int bh, xu_int dst, xu_int th, const xu_i64_span *ids) {
    if (!ids || !host_range(ids->len, ids->data, 0, ids->len, 8)) return XM_BOUNDS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *t = static_cast<BufferObj *>(lookup_locked(th, KIND_MATRIX_F32));
    if (!c || !t) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (t->owner != c->owner) return XM_DEVICE;
    if (ids->len != c->rows || c->cols != t->cols) return XM_SHAPE;
    size_t cols = (size_t)c->cols;
    for (xu_int r = 0; r < ids->len; ++r) {
        xu_int idx = ids->data[r];
        if (idx < 0 || idx >= t->rows) return XM_BOUNDS;
    }
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && t->ensure_gpu_read() && c->ensure_gpu_write(true)) {
        std::vector<int32_t> ids32((size_t)ids->len);
        for (xu_int r = 0; r < ids->len; ++r) ids32[(size_t)r] = (int32_t)ids->data[r];
        if (cu_embedding_f32(t->gpu_ptr, ids32.data(), c->gpu_ptr, (uint32_t)c->rows, (uint32_t)cols)) {
            return finish_op_locked(bat, c->owner, 0);
        }
    }
#endif
    if (!t->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (xu_int r = 0; r < ids->len; ++r) {
        xu_int idx = ids->data[r];
        std::memcpy(c->f32() + (size_t)r * cols, t->f32() + (size_t)idx * cols, cols * sizeof(float));
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_embedding_f32(xu_int d, xu_int t, const xu_i64_span *ids) { return embedding_impl(-1, d, t, ids); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_embedding_f32(xu_int b, xu_int d, xu_int t, const xu_i64_span *ids) { return embedding_impl(b < 0 ? 0 : b, d, t, ids); }

static xu_int argmax_impl(xu_int bh, xu_int dst, xu_int xh) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    if (!c || !x) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (c->rows != x->rows || c->cols != 1 || x->cols == 0) return XM_SHAPE;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_argmax_f32(x->gpu_ptr, c->gpu_ptr, (uint32_t)rows, (uint32_t)cols)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x->f32() + r * cols;
        size_t best_i = 0; float best_v = xr[0];
        for (size_t j = 1; j < cols; ++j) if (xr[j] > best_v) { best_v = xr[j]; best_i = j; }
        c->f32()[r] = (float)best_i;
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_argmax_f32(xu_int d, xu_int x) { return argmax_impl(-1, d, x); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_argmax_f32(xu_int b, xu_int d, xu_int x) { return argmax_impl(b < 0 ? 0 : b, d, x); }

static xu_int gemv_quant_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, int qkind) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, qkind));
    if (!c || !x || !w) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || w->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != w->rows || x->cols != w->cols) return XM_SHAPE;
    size_t M = (size_t)x->rows, N = (size_t)w->rows, K = (size_t)w->cols, w_rb = w->row_bytes;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() &&
        (qkind == KIND_MATRIX_Q4_0 || qkind == KIND_MATRIX_Q8_0 || qkind == KIND_MATRIX_Q4_K || qkind == KIND_MATRIX_Q6_K) &&
        x->ensure_gpu_read() && w->ensure_gpu_read() && c->ensure_gpu_write(true) &&
        cu_gemv_quant_f32(qkind, x->gpu_ptr, w->gpu_ptr, c->gpu_ptr, (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)w_rb)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t m = 0; m < M; ++m) {
        const float *xp = x->f32() + m * K;
        float *cp = c->f32() + m * N;
        parallel_for(N, 16, [&](size_t s, size_t e) {
            for (size_t n = s; n < e; ++n) cp[n] = dot_q_row(xp, w->data + n * w_rb, K, qkind);
        });
    }
    return finish_op_locked(bat, c->owner, 0);
}

#define DEF_GEMV(tag, qkind) \
    XM_CPU_EXPORT xu_int xu_metal_native_gemv_##tag##_f32(xu_int d, xu_int x, xu_int w) { return gemv_quant_impl(-1, d, x, w, qkind); } \
    XM_CPU_EXPORT xu_int xu_metal_native_batch_gemv_##tag##_f32(xu_int b, xu_int d, xu_int x, xu_int w) { return gemv_quant_impl(b < 0 ? 0 : b, d, x, w, qkind); }

DEF_GEMV(q4_0, KIND_MATRIX_Q4_0)
DEF_GEMV(q8_0, KIND_MATRIX_Q8_0)
DEF_GEMV(q4_k, KIND_MATRIX_Q4_K)
DEF_GEMV(q5_0, KIND_MATRIX_Q5_0)
DEF_GEMV(q6_k, KIND_MATRIX_Q6_K)
DEF_GEMV(q5_k, KIND_MATRIX_Q5_K)
#undef DEF_GEMV

static xu_int moe_gemv_quant_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int eidh, xu_int ewth, xu_int n_exp, int qkind) {
    if (n_exp <= 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, qkind));
    auto *eids = static_cast<BufferObj *>(lookup_locked(eidh, KIND_MATRIX_F32));
    auto *ewts = static_cast<BufferObj *>(lookup_locked(ewth, KIND_MATRIX_F32));
    if (!c || !x || !w || !eids || !ewts) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (w->rows % n_exp != 0) return XM_SHAPE;
    size_t M = (size_t)x->rows, out_dim = (size_t)(w->rows / n_exp), K = (size_t)w->cols;
    size_t top_k = (size_t)eids->cols, w_rb = w->row_bytes;
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || !eids->ensure_cpu_read() || !ewts->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t m = 0; m < M; ++m) {
        const float *xp = x->f32() + m * K;
        float *cp = c->f32() + m * out_dim;
        std::memset(cp, 0, out_dim * sizeof(float));
        for (size_t k = 0; k < top_k; ++k) {
            xu_int eid = (xu_int)eids->f32()[m * top_k + k];
            float wt = ewts->f32()[m * top_k + k];
            if (eid < 0 || eid >= n_exp) continue;
            const uint8_t *ebase = w->data + (size_t)eid * out_dim * w_rb;
            parallel_for(out_dim, 16, [&](size_t s, size_t e) {
                for (size_t n = s; n < e; ++n) cp[n] += wt * dot_q_row(xp, ebase + n * w_rb, K, qkind);
            });
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}

#define DEF_MOE_GEMV(tag, qkind) \
    XM_CPU_EXPORT xu_int xu_metal_native_moe_gemv_##tag##_f32(xu_int d, xu_int x, xu_int w, xu_int ei, xu_int ew, xu_int ne) { return moe_gemv_quant_impl(-1, d, x, w, ei, ew, ne, qkind); } \
    XM_CPU_EXPORT xu_int xu_metal_native_batch_moe_gemv_##tag##_f32(xu_int b, xu_int d, xu_int x, xu_int w, xu_int ei, xu_int ew, xu_int ne) { return moe_gemv_quant_impl(b < 0 ? 0 : b, d, x, w, ei, ew, ne, qkind); }

DEF_MOE_GEMV(q4_0, KIND_MATRIX_Q4_0)
DEF_MOE_GEMV(q8_0, KIND_MATRIX_Q8_0)
DEF_MOE_GEMV(q4_k, KIND_MATRIX_Q4_K)
DEF_MOE_GEMV(q6_k, KIND_MATRIX_Q6_K)
DEF_MOE_GEMV(q5_k, KIND_MATRIX_Q5_K)
#undef DEF_MOE_GEMV

static xu_int moe_topk_impl(xu_int bh, xu_int oih, xu_int owh, xu_int lh, xu_int k_in, xu_int use_sig, xu_int norm_tk, xu_int ws_bits) {
    float ws = 1.0f; if (!unpack_f32_bits(ws_bits, &ws)) return XM_NUMERICS;
    if (k_in <= 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *oi = static_cast<BufferObj *>(lookup_locked(oih, KIND_MATRIX_F32));
    auto *ow = static_cast<BufferObj *>(lookup_locked(owh, KIND_MATRIX_F32));
    auto *lg = static_cast<BufferObj *>(lookup_locked(lh, KIND_MATRIX_F32));
    if (!oi || !ow || !lg) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, oi->owner, &bat, &berr)) return berr;
    size_t rows = (size_t)lg->rows, ne = (size_t)lg->cols, k = (size_t)k_in;
    if (!lg->ensure_cpu_read() || !oi->ensure_cpu_write(true) || !ow->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        const float *lr = lg->f32() + r * ne;
        float rmax = lr[0]; for (size_t e = 1; e < ne; ++e) if (lr[e] > rmax) rmax = lr[e];
        float esum = 0.0f;
        if (!use_sig) for (size_t e = 0; e < ne; ++e) esum += std::exp(lr[e] - rmax);
        float wsum = 0.0f;
        for (size_t j = 0; j < k; ++j) {
            size_t be = 0; float bs = -std::numeric_limits<float>::infinity();
            for (size_t e = 0; e < ne; ++e) {
                bool seen = false;
                for (size_t p = 0; p < j; ++p) if ((size_t)oi->f32()[r * k + p] == e) { seen = true; break; }
                if (seen) continue;
                float sc = use_sig ? (1.0f / (1.0f + std::exp(-lr[e]))) : (std::exp(lr[e] - rmax) / esum);
                if (sc > bs) { bs = sc; be = e; }
            }
            oi->f32()[r * k + j] = (float)be;
            ow->f32()[r * k + j] = bs;
            wsum += bs;
        }
        if (norm_tk && wsum > 0.0f) for (size_t j = 0; j < k; ++j) ow->f32()[r * k + j] /= wsum;
        if (ws != 1.0f) for (size_t j = 0; j < k; ++j) ow->f32()[r * k + j] *= ws;
    }
    return finish_op_locked(bat, oi->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_moe_topk_f32(xu_int oi, xu_int ow, xu_int l, xu_int k, xu_int us, xu_int nt, xu_int ws) { return moe_topk_impl(-1, oi, ow, l, k, us, nt, ws); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_moe_topk_f32(xu_int b, xu_int oi, xu_int ow, xu_int l, xu_int k, xu_int us, xu_int nt, xu_int ws) { return moe_topk_impl(b < 0 ? 0 : b, oi, ow, l, k, us, nt, ws); }

static xu_int moe_wadd_impl(xu_int bh, xu_int dst, xu_int eh, xu_int wh) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *eo = static_cast<BufferObj *>(lookup_locked(eh, KIND_MATRIX_F32));
    auto *wt = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    if (!c || !eo || !wt) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    size_t rows = (size_t)c->rows, cols = (size_t)c->cols, k = (size_t)wt->cols;
    if (!eo->ensure_cpu_read() || !wt->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t col = 0; col < cols; ++col) {
            float acc = 0.0f;
            for (size_t j = 0; j < k; ++j) acc += wt->f32()[r * k + j] * eo->f32()[(r * k + j) * cols + col];
            c->f32()[r * cols + col] = acc;
        }
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_moe_weighted_add_f32(xu_int d, xu_int e, xu_int w) { return moe_wadd_impl(-1, d, e, w); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_moe_weighted_add_f32(xu_int b, xu_int d, xu_int e, xu_int w) { return moe_wadd_impl(b < 0 ? 0 : b, d, e, w); }

// ===========================================================================
// Training / LoRA / Backward Ops
// ===========================================================================
static xu_int lora_add_impl(xu_int bh, xu_int dst, xu_int xh, xu_int ah, xu_int bh2, xu_int scale_bits) {
    float scale = 1.0f; if (!unpack_f32_bits(scale_bits, &scale)) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_MATRIX_F32));
    auto *b = static_cast<BufferObj *>(lookup_locked(bh2, KIND_MATRIX_F32));
    if (!c || !x || !a || !b) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    size_t M = (size_t)x->rows, in_d = (size_t)x->cols, out_d = (size_t)c->cols, rk = (size_t)a->rows;
    if (!x->ensure_cpu_read() || !a->ensure_cpu_read() || !b->ensure_cpu_read() || !c->ensure_cpu_write(false)) return XM_ALLOC;
    std::vector<float> h(rk);
    for (size_t m = 0; m < M; ++m) {
        const float *xp = x->f32() + m * in_d;
        for (size_t r = 0; r < rk; ++r) h[r] = dot_f32_f32(a->f32() + r * in_d, xp, in_d) * scale;
        float *cp = c->f32() + m * out_d;
        for (size_t o = 0; o < out_d; ++o) cp[o] += dot_f32_f32(b->f32() + o * rk, h.data(), rk);
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_lora_add_f32(xu_int d, xu_int x, xu_int a, xu_int b, xu_int sc) { return lora_add_impl(-1, d, x, a, b, sc); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_lora_add_f32(xu_int bat, xu_int d, xu_int x, xu_int a, xu_int b, xu_int sc) { return lora_add_impl(bat < 0 ? 0 : bat, d, x, a, b, sc); }

static xu_int adamw_impl(xu_int bh, xu_int ph, xu_int gh, xu_int mh, xu_int vh, const xu_i64_span *params) {
    if (!params || !host_range(params->len, params->data, 0, params->len, 8) || params->len < 6) return XM_BOUNDS;
    float f[5];
    for (int i = 0; i < 5; ++i) if (!unpack_f32_bits(params->data[i], &f[i])) return XM_NUMERICS;
    xu_int step = params->data[5];
    if (step <= 0) return XM_SHAPE;
    float lr = f[0], b1 = f[1], b2 = f[2], eps = f[3], wd = f[4];
    double bc1 = 1.0 - std::pow((double)b1, (double)step);
    double bc2 = 1.0 - std::pow((double)b2, (double)step);
    if (!(bc1 > 0.0) || !(bc2 > 0.0) || eps <= 0.0f) return XM_NUMERICS;
    float inv_bc1 = (float)(1.0 / bc1), inv_bc2 = (float)(1.0 / bc2);
    LockGuard g(g_gate);
    auto *p = static_cast<BufferObj *>(lookup_locked(ph, KIND_MATRIX_F32));
    auto *gr = static_cast<BufferObj *>(lookup_locked(gh, KIND_MATRIX_F32));
    auto *m = static_cast<BufferObj *>(lookup_locked(mh, KIND_MATRIX_F32));
    auto *v = static_cast<BufferObj *>(lookup_locked(vh, KIND_MATRIX_F32));
    if (!p || !gr || !m || !v) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, p->owner, &bat, &berr)) return berr;
    size_t n = (size_t)p->words;
    if (!gr->ensure_cpu_read() || !m->ensure_cpu_write(false) || !v->ensure_cpu_write(false) || !p->ensure_cpu_write(false)) return XM_ALLOC;
    for (size_t i = 0; i < n; ++i) {
        float gv = gr->f32()[i];
        float mi = b1 * m->f32()[i] + (1.0f - b1) * gv;
        float vi = b2 * v->f32()[i] + (1.0f - b2) * gv * gv;
        m->f32()[i] = mi; v->f32()[i] = vi;
        p->f32()[i] = p->f32()[i] * (1.0f - lr * wd) - lr * (mi * inv_bc1) / (std::sqrt(vi * inv_bc2) + eps);
    }
    return finish_op_locked(bat, p->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_adamw_step_f32(xu_int p, xu_int gr, xu_int m, xu_int v, const xu_i64_span *pa) { return adamw_impl(-1, p, gr, m, v, pa); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_adamw_step_f32(xu_int b, xu_int p, xu_int gr, xu_int m, xu_int v, const xu_i64_span *pa) { return adamw_impl(b < 0 ? 0 : b, p, gr, m, v, pa); }

static xu_int ce_grad_impl(xu_int bh, xu_int dlh, xu_int lsh, xu_int lh, xu_int th) {
    LockGuard g(g_gate);
    auto *dl = static_cast<BufferObj *>(lookup_locked(dlh, KIND_MATRIX_F32));
    auto *ls = static_cast<BufferObj *>(lookup_locked(lsh, KIND_MATRIX_F32));
    auto *lg = static_cast<BufferObj *>(lookup_locked(lh, KIND_MATRIX_F32));
    auto *tg = static_cast<BufferObj *>(lookup_locked(th, KIND_MATRIX_F32));
    if (!dl || !ls || !lg || !tg) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, dl->owner, &bat, &berr)) return berr;
    size_t rows = (size_t)lg->rows, cols = (size_t)lg->cols;
    if (!lg->ensure_cpu_read() || !tg->ensure_cpu_read() || !dl->ensure_cpu_write(true) || !ls->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        const float *lr = lg->f32() + r * cols; float *dr = dl->f32() + r * cols;
        float mx = lr[0]; for (size_t j = 1; j < cols; ++j) if (lr[j] > mx) mx = lr[j];
        float sum = 0.0f; for (size_t j = 0; j < cols; ++j) sum += std::exp(lr[j] - mx);
        float lz = mx + std::log(sum);
        int tid = (int)tg->f32()[r];
        if (tid < 0 || (size_t)tid >= cols) {
            std::memset(dr, 0, cols * sizeof(float));
            ls->f32()[r] = 0.0f;
            continue;
        }
        ls->f32()[r] = lz - lr[tid];
        float inv_r = 1.0f / (float)rows;
        for (size_t j = 0; j < cols; ++j) {
            float pr = std::exp(lr[j] - lz);
            dr[j] = (pr - ((int)j == tid ? 1.0f : 0.0f)) * inv_r;
        }
    }
    return finish_op_locked(bat, dl->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_cross_entropy_grad_f32(xu_int dl, xu_int ls, xu_int l, xu_int t) { return ce_grad_impl(-1, dl, ls, l, t); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_cross_entropy_grad_f32(xu_int b, xu_int dl, xu_int ls, xu_int l, xu_int t) { return ce_grad_impl(b < 0 ? 0 : b, dl, ls, l, t); }

static xu_int rmsnorm_bwd_impl(xu_int bh, xu_int dxh, xu_int dwh, xu_int dyh, xu_int xh, xu_int wh, xu_int eps_bits) {
    float eps = 0.0f; if (!unpack_f32_bits(eps_bits, &eps) || eps <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *dx = static_cast<BufferObj *>(lookup_locked(dxh, KIND_MATRIX_F32));
    auto *dw = static_cast<BufferObj *>(lookup_locked(dwh, KIND_MATRIX_F32));
    auto *dy = static_cast<BufferObj *>(lookup_locked(dyh, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    if (!dx || !dw || !dy || !x || !w) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, dx->owner, &bat, &berr)) return berr;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
    if (!dy->ensure_cpu_read() || !x->ensure_cpu_read() || !w->ensure_cpu_read() || !dx->ensure_cpu_write(true) || !dw->ensure_cpu_write(true)) return XM_ALLOC;
    std::memset(dw->f32(), 0, cols * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x->f32() + r * cols, *dyr = dy->f32() + r * cols;
        float *dxr = dx->f32() + r * cols;
        float ss = dot_f32_f32(xr, xr, cols) / (float)cols + eps;
        float inv = 1.0f / std::sqrt(ss);
        float c_dot = 0.0f;
        for (size_t j = 0; j < cols; ++j) {
            float xn = xr[j] * inv;
            dw->f32()[j] += dyr[j] * xn;
            c_dot += dyr[j] * w->f32()[j] * xn;
        }
        c_dot /= (float)cols;
        for (size_t j = 0; j < cols; ++j) {
            float xn = xr[j] * inv;
            dxr[j] = (dyr[j] * w->f32()[j] - xn * c_dot) * inv;
        }
    }
    return finish_op_locked(bat, dx->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_rmsnorm_backward_f32(xu_int dx, xu_int dw, xu_int dy, xu_int x, xu_int w, xu_int e) { return rmsnorm_bwd_impl(-1, dx, dw, dy, x, w, e); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_rmsnorm_backward_f32(xu_int b, xu_int dx, xu_int dw, xu_int dy, xu_int x, xu_int w, xu_int e) { return rmsnorm_bwd_impl(b < 0 ? 0 : b, dx, dw, dy, x, w, e); }

static xu_int swiglu_bwd_impl(xu_int bh, xu_int dgh, xu_int duh, xu_int dyh, xu_int gh, xu_int uh) {
    LockGuard g(g_gate);
    auto *dg = static_cast<BufferObj *>(lookup_locked(dgh, KIND_MATRIX_F32));
    auto *du = static_cast<BufferObj *>(lookup_locked(duh, KIND_MATRIX_F32));
    auto *dy = static_cast<BufferObj *>(lookup_locked(dyh, KIND_MATRIX_F32));
    auto *ga = static_cast<BufferObj *>(lookup_locked(gh, KIND_MATRIX_F32));
    auto *up = static_cast<BufferObj *>(lookup_locked(uh, KIND_MATRIX_F32));
    if (!dg || !du || !dy || !ga || !up) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, dg->owner, &bat, &berr)) return berr;
    size_t n = (size_t)dy->words;
    if (!dy->ensure_cpu_read() || !ga->ensure_cpu_read() || !up->ensure_cpu_read() || !dg->ensure_cpu_write(true) || !du->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t i = 0; i < n; ++i) {
        float gv = ga->f32()[i], uv = up->f32()[i], dyv = dy->f32()[i];
        float sig = gv < -88.0f ? 0.0f : (1.0f / (1.0f + std::exp(-gv)));
        float si = gv * sig;
        float dsi = sig * (1.0f + gv * (1.0f - sig));
        du->f32()[i] = dyv * si;
        dg->f32()[i] = dyv * uv * dsi;
    }
    return finish_op_locked(bat, dg->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_swiglu_backward_f32(xu_int dg, xu_int du, xu_int dy, xu_int ga, xu_int up) { return swiglu_bwd_impl(-1, dg, du, dy, ga, up); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_swiglu_backward_f32(xu_int b, xu_int dg, xu_int du, xu_int dy, xu_int ga, xu_int up) { return swiglu_bwd_impl(b < 0 ? 0 : b, dg, du, dy, ga, up); }

// ===========================================================================
// Audio DSP / Neural Vocoder Ops (AudioVAE hot path!)
// ===========================================================================
static xu_int conv1d_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int bih, const xu_i64_span *params) {
    if (!params || !host_range(params->len, params->data, 0, params->len, 8) || params->len < 5) return XM_BOUNDS;
    const xu_int *pv = params->data;
    xu_int ksize = pv[0], stride = pv[1], pad = pv[2], dil = pv[3], groups = pv[4];
    xu_int pad_right = (params->len >= 6) ? pv[5] : pad;
    if (ksize <= 0 || stride <= 0 || pad < 0 || pad_right < 0 || dil <= 0 || groups <= 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    auto *b = (bih > 0) ? static_cast<BufferObj *>(lookup_locked(bih, KIND_MATRIX_F32)) : nullptr;
    if (!c || !x || !w || (bih > 0 && !b)) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || w->owner != c->owner || (b && b->owner != c->owner)) return XM_DEVICE;
    size_t c_in = (size_t)x->rows, l_in = (size_t)x->cols, c_out = (size_t)c->rows;
    if (c_in == 0 || l_in == 0 || c_out == 0 || (c_in % (size_t)groups) != 0 || (c_out % (size_t)groups) != 0) return XM_SHAPE;
    xu_int eff_k = dil * (ksize - 1) + 1;
    xu_int num = (xu_int)l_in + pad + pad_right - eff_k;
    if (num < 0) return XM_SHAPE;
    size_t l_out = (size_t)(num / stride + 1);
    size_t ic_pg = c_in / (size_t)groups, oc_pg = c_out / (size_t)groups;
    size_t ks = (size_t)ksize, st = (size_t)stride, dl = (size_t)dil;
    if ((size_t)c->cols != l_out || (size_t)w->rows != c_out || (size_t)w->cols != ic_pg * ks) return XM_SHAPE;
    if (b && (b->rows != 1 || (size_t)b->cols != c_out)) return XM_SHAPE;
    if (c == x || c == w || (b && c == b)) return XM_ALIAS;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && w->ensure_gpu_read() && (!b || b->ensure_gpu_read()) &&
        c->ensure_gpu_write(true)) {
        if (ks == 1 && st == 1 && pad == 0 && pad_right == 0 && groups == 1) {
            bool ok = cu_gemm_f32(c->gpu_ptr, w->gpu_ptr, x->gpu_ptr, (uint32_t)c_out, (uint32_t)l_out, (uint32_t)c_in, 0);
            if (ok && b) ok = cu_add_row_bias_f32(c->gpu_ptr, b->gpu_ptr, (uint32_t)c_out, (uint32_t)l_out);
            if (ok) return finish_op_locked(bat, c->owner, 0);
        } else {
            if (cu_conv1d_f32(x->gpu_ptr, w->gpu_ptr, b ? b->gpu_ptr : 0ULL, c->gpu_ptr,
                              (uint32_t)c_in, (uint32_t)l_in, (uint32_t)c_out, (uint32_t)l_out,
                              (uint32_t)ks, (uint32_t)st, (int32_t)pad, (uint32_t)dl,
                              (uint32_t)groups, b ? 1u : 0u)) {
                return finish_op_locked(bat, c->owner, 0);
            }
        }
    }
#endif
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || (b && !b->ensure_cpu_read()) || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *xp = x->f32(), *wp = w->f32(), *bp = b ? b->f32() : nullptr;
    float *dp = c->f32();
    if (ks == 1 && st == 1 && pad == 0 && pad_right == 0 && groups == 1) {
        gemm_f32_nn_run(wp, xp, dp, c_out, l_out, c_in);
        if (bp) {
            parallel_for(c_out, 8, [&](size_t s, size_t e) {
                for (size_t co = s; co < e; ++co) {
                    float bv = bp[co];
                    float *dr = dp + co * l_out;
                    for (size_t lo = 0; lo < l_out; ++lo) dr[lo] += bv;
                }
            });
        }
        return finish_op_locked(bat, c->owner, 0);
    }
    size_t w_stride = ic_pg * ks;
    parallel_for(c_out, 4, [&](size_t s, size_t e) {
        for (size_t co = s; co < e; ++co) {
            size_t gr = co / oc_pg;
            size_t ic_base = gr * ic_pg;
            float bv = bp ? bp[co] : 0.0f;
            const float *wrow = wp + co * w_stride;
            float *drow = dp + co * l_out;
            for (size_t lo = 0; lo < l_out; ++lo) drow[lo] = bv;
            for (size_t ic = 0; ic < ic_pg; ++ic) {
                const float *xrow = xp + (ic_base + ic) * l_in;
                const float *wk = wrow + ic * ks;
                for (size_t k = 0; k < ks; ++k) {
                    float wv = wk[k];
                    int64_t off = (int64_t)(k * dl) - (int64_t)pad;
                    for (size_t lo = 0; lo < l_out; ++lo) {
                        int64_t ti = (int64_t)(lo * st) + off;
                        if (ti >= 0 && (size_t)ti < l_in) drow[lo] += xrow[(size_t)ti] * wv;
                    }
                }
            }
        }
    });
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_conv1d_f32(xu_int d, xu_int x, xu_int w, xu_int b, const xu_i64_span *pa) { return conv1d_impl(-1, d, x, w, b, pa); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_conv1d_f32(xu_int bat, xu_int d, xu_int x, xu_int w, xu_int b, const xu_i64_span *pa) { return conv1d_impl(bat < 0 ? 0 : bat, d, x, w, b, pa); }

static xu_int conv_transpose1d_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int bih, const xu_i64_span *params) {
    if (!params || !host_range(params->len, params->data, 0, params->len, 8) || params->len < 5) return XM_BOUNDS;
    const xu_int *pv = params->data;
    xu_int ksize = pv[0], stride = pv[1], pad = pv[2], out_pad = pv[3], groups = pv[4];
    xu_int crop_right = (params->len >= 6) ? pv[5] : 0;
    if (ksize <= 0 || stride <= 0 || pad < 0 || out_pad < 0 || out_pad >= stride || groups <= 0 || crop_right < 0) return XM_SHAPE;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *w = static_cast<BufferObj *>(lookup_locked(wh, KIND_MATRIX_F32));
    auto *b = (bih > 0) ? static_cast<BufferObj *>(lookup_locked(bih, KIND_MATRIX_F32)) : nullptr;
    if (!c || !x || !w || (bih > 0 && !b)) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || w->owner != c->owner || (b && b->owner != c->owner)) return XM_DEVICE;
    size_t c_in = (size_t)x->rows, l_in = (size_t)x->cols, c_out = (size_t)c->rows;
    if (c_in == 0 || l_in == 0 || c_out == 0 || (c_in % (size_t)groups) != 0 || (c_out % (size_t)groups) != 0) return XM_SHAPE;
    xu_int l_out_s = ((xu_int)l_in - 1) * stride - 2 * pad + ksize + out_pad - crop_right;
    if (l_out_s <= 0) return XM_SHAPE;
    size_t l_out = (size_t)l_out_s;
    size_t ic_pg = c_in / (size_t)groups, oc_pg = c_out / (size_t)groups;
    size_t ks = (size_t)ksize, st = (size_t)stride;
    if ((size_t)c->cols != l_out || (size_t)w->rows != c_in || (size_t)w->cols != oc_pg * ks) return XM_SHAPE;
    if (b && (b->rows != 1 || (size_t)b->cols != c_out)) return XM_SHAPE;
    if (c == x || c == w || (b && c == b)) return XM_ALIAS;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && w->ensure_gpu_read() && (!b || b->ensure_gpu_read()) &&
        c->ensure_gpu_write(true) &&
        cu_conv_transpose1d_f32(x->gpu_ptr, w->gpu_ptr, b ? b->gpu_ptr : 0ULL, c->gpu_ptr,
                                (uint32_t)c_in, (uint32_t)l_in, (uint32_t)c_out, (uint32_t)l_out,
                                (uint32_t)ks, (uint32_t)st, (int32_t)pad, (uint32_t)groups, b ? 1u : 0u)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !w->ensure_cpu_read() || (b && !b->ensure_cpu_read()) || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *xp = x->f32(), *wp = w->f32(), *bp = b ? b->f32() : nullptr;
    float *dp = c->f32();
    size_t w_stride = oc_pg * ks;
    if (groups == 1 && (c_out * ks * l_in) <= (256ULL * 1024 * 1024 / 4)) {
        // Fast path: U = W^T * X  ([c_out * ks, l_in]) then overlap-add fold
        size_t u_rows = c_out * ks;
        std::vector<float> U(u_rows * l_in);
        gemm_f32_tn_run(wp, xp, U.data(), u_rows, l_in, c_in);
        parallel_for(c_out, 4, [&](size_t s, size_t e) {
            for (size_t co = s; co < e; ++co) {
                float bv = bp ? bp[co] : 0.0f;
                float *dr = dp + co * l_out;
                for (size_t lo = 0; lo < l_out; ++lo) dr[lo] = bv;
                for (size_t k = 0; k < ks; ++k) {
                    const float *ur = U.data() + (co * ks + k) * l_in;
                    for (size_t li = 0; li < l_in; ++li) {
                        int64_t lo = (int64_t)(li * st + k) - (int64_t)pad;
                        if (lo >= 0 && (size_t)lo < l_out) dr[(size_t)lo] += ur[li];
                    }
                }
            }
        });
    } else {
        parallel_for(c_out, 4, [&](size_t s, size_t e) {
            for (size_t co = s; co < e; ++co) {
                size_t gr = co / oc_pg, oc_loc = co - gr * oc_pg, ic_base = gr * ic_pg;
                float bv = bp ? bp[co] : 0.0f;
                float *dr = dp + co * l_out;
                for (size_t lo = 0; lo < l_out; ++lo) dr[lo] = bv;
                for (size_t ic = 0; ic < ic_pg; ++ic) {
                    const float *xr = xp + (ic_base + ic) * l_in;
                    const float *wk = wp + (ic_base + ic) * w_stride + oc_loc * ks;
                    for (size_t k = 0; k < ks; ++k) {
                        float wv = wk[k];
                        for (size_t li = 0; li < l_in; ++li) {
                            int64_t lo = (int64_t)(li * st + k) - (int64_t)pad;
                            if (lo >= 0 && (size_t)lo < l_out) dr[(size_t)lo] += xr[li] * wv;
                        }
                    }
                }
            }
        });
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_conv_transpose1d_f32(xu_int d, xu_int x, xu_int w, xu_int b, const xu_i64_span *pa) { return conv_transpose1d_impl(-1, d, x, w, b, pa); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_conv_transpose1d_f32(xu_int bat, xu_int d, xu_int x, xu_int w, xu_int b, const xu_i64_span *pa) { return conv_transpose1d_impl(bat < 0 ? 0 : bat, d, x, w, b, pa); }

static xu_int snake_impl(xu_int bh, xu_int dst, xu_int xh, xu_int ah, xu_int bth) {
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *a = static_cast<BufferObj *>(lookup_locked(ah, KIND_MATRIX_F32));
    auto *bt = (bth > 0) ? static_cast<BufferObj *>(lookup_locked(bth, KIND_MATRIX_F32)) : nullptr;
    if (!c || !x || !a || (bth > 0 && !bt)) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || a->owner != c->owner || (bt && bt->owner != c->owner)) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols || a->rows != 1 || a->cols != c->rows ||
        (bt && (bt->rows != 1 || bt->cols != c->rows))) return XM_SHAPE;
    size_t rows = (size_t)c->rows, cols = (size_t)c->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && a->ensure_gpu_read() && (!bt || bt->ensure_gpu_read()) &&
        c->ensure_gpu_write(true) &&
        cu_snake_f32(x->gpu_ptr, a->gpu_ptr, bt ? bt->gpu_ptr : a->gpu_ptr, c->gpu_ptr,
                     (uint32_t)rows, (uint32_t)cols)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !a->ensure_cpu_read() || (bt && !bt->ensure_cpu_read()) || !c->ensure_cpu_write(true)) return XM_ALLOC;
    const float *xp = x->f32(), *ap = a->f32(), *bp = bt ? bt->f32() : ap;
    float *dp = c->f32();
    parallel_for(rows, 16, [&](size_t s, size_t e) {
        for (size_t r = s; r < e; ++r) {
            float av = ap[r], inv_b = 1.0f / (bp[r] + 1e-9f);
            const float *xr = xp + r * cols; float *dr = dp + r * cols;
            for (size_t col = 0; col < cols; ++col) {
                float v = xr[col];
                float sn = std::sin(av * v);
                dr[col] = v + (sn * sn) * inv_b;
            }
        }
    });
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_snake_f32(xu_int d, xu_int x, xu_int a, xu_int bt) { return snake_impl(-1, d, x, a, bt); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_snake_f32(xu_int bat, xu_int d, xu_int x, xu_int a, xu_int bt) { return snake_impl(bat < 0 ? 0 : bat, d, x, a, bt); }

static xu_int adaln_impl(xu_int bh, xu_int dst, xu_int xh, xu_int sch, xu_int shh, xu_int eps_bits) {
    float eps = 0.0f; if (!unpack_f32_bits(eps_bits, &eps) || eps <= 0.0f) return XM_NUMERICS;
    LockGuard g(g_gate);
    auto *c = static_cast<BufferObj *>(lookup_locked(dst, KIND_MATRIX_F32));
    auto *x = static_cast<BufferObj *>(lookup_locked(xh, KIND_MATRIX_F32));
    auto *sc = static_cast<BufferObj *>(lookup_locked(sch, KIND_MATRIX_F32));
    auto *sh = static_cast<BufferObj *>(lookup_locked(shh, KIND_MATRIX_F32));
    if (!c || !x || !sc || !sh) return XM_HANDLE;
    BatchObj *bat = nullptr; xu_int berr = 0;
    if (!lookup_batch_locked(bh, c->owner, &bat, &berr)) return berr;
    if (x->owner != c->owner || sc->owner != c->owner || sh->owner != c->owner) return XM_DEVICE;
    if (c->rows != x->rows || c->cols != x->cols || x->cols == 0 ||
        (sc->rows != 1 && sc->rows != x->rows) || sc->cols != x->cols ||
        (sh->rows != 1 && sh->rows != x->rows) || sh->cols != x->cols) return XM_SHAPE;
    size_t rows = (size_t)x->rows, cols = (size_t)x->cols;
#if defined(XM_ENABLE_CUDA) && defined(_WIN32)
    if (cuda_active() && x->ensure_gpu_read() && sc->ensure_gpu_read() && sh->ensure_gpu_read() &&
        c->ensure_gpu_write(true) &&
        cu_adaln_f32(x->gpu_ptr, sc->gpu_ptr, sh->gpu_ptr, c->gpu_ptr,
                     (uint32_t)rows, (uint32_t)cols, sc->rows == 1 ? 1u : 0u, sh->rows == 1 ? 1u : 0u, eps)) {
        return finish_op_locked(bat, c->owner, 0);
    }
#endif
    if (!x->ensure_cpu_read() || !sc->ensure_cpu_read() || !sh->ensure_cpu_read() || !c->ensure_cpu_write(true)) return XM_ALLOC;
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x->f32() + r * cols; float *dr = c->f32() + r * cols;
        const float *scr = sc->f32() + (sc->rows == 1 ? 0 : r * cols);
        const float *shr = sh->f32() + (sh->rows == 1 ? 0 : r * cols);
        float sum = 0.0f, sq = 0.0f;
        for (size_t j = 0; j < cols; ++j) { float v = xr[j]; sum += v; sq += v * v; }
        float mean = sum / (float)cols;
        float var = std::max(0.0f, sq / (float)cols - mean * mean);
        float inv = 1.0f / std::sqrt(var + eps);
        for (size_t j = 0; j < cols; ++j) dr[j] = ((xr[j] - mean) * inv) * (1.0f + scr[j]) + shr[j];
    }
    return finish_op_locked(bat, c->owner, 0);
}
XM_CPU_EXPORT xu_int xu_metal_native_adaln_f32(xu_int d, xu_int x, xu_int sc, xu_int sh, xu_int e) { return adaln_impl(-1, d, x, sc, sh, e); }
XM_CPU_EXPORT xu_int xu_metal_native_batch_adaln_f32(xu_int b, xu_int d, xu_int x, xu_int sc, xu_int sh, xu_int e) { return adaln_impl(b < 0 ? 0 : b, d, x, sc, sh, e); }
