#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        hipError_t e_ = (x);                                                                               \
        if (e_ != hipSuccess) {                                                                            \
            std::fprintf(stderr, "%s:%d: %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));      \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

constexpr int kR = 2560;
constexpr int kWavesPerBlock = 8;

#ifndef POLL_SLEEP
#define POLL_SLEEP 1
#endif
__device__ __forceinline__ unsigned ld_rlx(const unsigned* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ void arrive(unsigned* p) {
#if defined(FENCE_OLD)
    __threadfence();
#else
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void wait_for(const unsigned* p, unsigned target) {
    if (threadIdx.x == 0) {
        while (ld_rlx(p) < target) __builtin_amdgcn_s_sleep(POLL_SLEEP);
    }
    __syncthreads();
#if defined(FENCE_OLD)
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#else
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

template <int CH>
struct Wv {
    uint4 w[2][CH];
};

template <int CH>
__device__ __forceinline__ void load_w(Wv<CH>& wv, const uint8_t* W, int row0, int C, int lane) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < CH; ++j) wv.w[r][j] = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0 + r) * C + (lane + 32 * j) * 16);
}

template <int CH>
__device__ __forceinline__ void compute(const Wv<CH>& wv, const float* __restrict__ x, float* __restrict__ y, int row0, int lane) {
    float acc[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < CH; ++j) {
        const float4* xp = reinterpret_cast<const float4*>(x + (lane + 32 * j) * 16);
        float4 xv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) xv[q] = xp[q];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t u[4] = {wv.w[r][j].x, wv.w[r][j].y, wv.w[r][j].z, wv.w[r][j].w};
            float a = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                a = fmaf(static_cast<float>(static_cast<int8_t>(u[q] & 0xff)), xv[q].x, a);
                a = fmaf(static_cast<float>(static_cast<int8_t>((u[q] >> 8) & 0xff)), xv[q].y, a);
                a = fmaf(static_cast<float>(static_cast<int8_t>((u[q] >> 16) & 0xff)), xv[q].z, a);
                a = fmaf(static_cast<float>(static_cast<int8_t>((u[q] >> 24) & 0xff)), xv[q].w, a);
            }
            acc[r] += a;
        }
    }
    for (int r = 0; r < 2; ++r) {
        const float s = wsum(acc[r]);
        if (lane == 0) y[row0 + r] = fmaf(1e-5f, s, 0.5f * x[row0 + r]);
    }
}

template <int CH, int MODE>
__global__ void __launch_bounds__(kWavesPerBlock * 32) k_phase(const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int C, unsigned* ctr_prev, unsigned target_prev, unsigned* ctr_self) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * kWavesPerBlock + wave) * 2;
    Wv<CH> wv;
    if (MODE == 1) {
        load_w<CH>(wv, W, row0, C, lane);
        wait_for(ctr_prev, target_prev);
    } else if (MODE == 2) {
        wait_for(ctr_prev, target_prev);
        load_w<CH>(wv, W, row0, C, lane);
    } else {
        load_w<CH>(wv, W, row0, C, lane);
    }
    compute<CH>(wv, x, y, row0, lane);
    if (MODE != 0) arrive(ctr_self);
}

template <int CH, bool PREFETCH>
__global__ void __launch_bounds__(kWavesPerBlock * 32) k_persist(const uint8_t* __restrict__ W, float* __restrict__ xa, float* __restrict__ xb, int C, int N, unsigned* ctr, unsigned base) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * kWavesPerBlock + wave) * 2;
    const unsigned G = gridDim.x;
    const size_t phase_bytes = static_cast<size_t>(kR) * C;
    for (int p = 0; p < N; ++p) {
        Wv<CH> wv;
        const uint8_t* Wp = W + phase_bytes * p;
        if (PREFETCH) load_w<CH>(wv, Wp, row0, C, lane);
        if (p > 0) wait_for(ctr, base + G * static_cast<unsigned>(p));
        if (!PREFETCH) load_w<CH>(wv, Wp, row0, C, lane);
        const float* x = (p & 1) ? xb : xa;
        float* y = (p & 1) ? xa : xb;
        compute<CH>(wv, x, y, row0, lane);
        arrive(ctr);
    }
}

template <class F>
static double time_us(hipStream_t st, int reps, F&& body) {
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    std::vector<float> t;
    for (int r = 0; r < reps + 3; ++r) {
        CK(hipEventRecord(a, st));
        body(r);
        CK(hipEventRecord(b, st));
        CK(hipEventSynchronize(b));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, a, b));
        if (r >= 3) t.push_back(ms * 1000.f);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static double checksum(const float* d_x) {
    std::vector<float> h(kR);
    CK(hipMemcpy(h.data(), d_x, kR * 4, hipMemcpyDeviceToHost));
    double s = 0;
    for (int i = 0; i < kR; ++i) s += h[i] * (1.0 + (i % 7));
    return s;
}

template <int CH>
static void run(int N, int reps) {
    const int C = CH * 32 * 16;
    const int G = kR / 2 / kWavesPerBlock;
    const size_t phase_bytes = static_cast<size_t>(kR) * C;
    hipStream_t st;
    CK(hipStreamCreate(&st));
    uint8_t* W;
    CK(hipMalloc(&W, phase_bytes * N));
    {
        std::vector<uint8_t> h(phase_bytes * N);
        uint32_t s = 12345;
        for (auto& v : h) {
            s = s * 1664525u + 1013904223u;
            v = static_cast<uint8_t>((s >> 24) & 0x1f);
        }
        CK(hipMemcpy(W, h.data(), h.size(), hipMemcpyHostToDevice));
    }
    float *xa, *xb;
    CK(hipMalloc(&xa, kR * 4));
    CK(hipMalloc(&xb, kR * 4));
    if (C > kR) {
        std::fprintf(stderr, "C=%d > R=%d not supported (x is R long)\n", C, kR);
        std::exit(1);
    }
    std::vector<float> hx(kR);
    for (int i = 0; i < kR; ++i) hx[i] = 1.0f + 0.001f * (i % 17);
    unsigned* ctrs;
    CK(hipMalloc(&ctrs, (N + 8) * 4));
    CK(hipMemset(ctrs, 0, (N + 8) * 4));
    auto reset_x = [&] {
        CK(hipMemcpyAsync(xa, hx.data(), kR * 4, hipMemcpyHostToDevice, st));
        CK(hipMemsetAsync(xb, 0, kR * 4, st));
    };
    const size_t MB = phase_bytes;
    std::printf("\n=== N=%d phases, %d blocks x %d threads, rows %d, cols %d (%.2f MB of weights per phase, %.0f MB total) ===\n", N, G, kWavesPerBlock * 32, kR, C, MB / 1e6, MB * N / 1e6);
    for (int i = 0; i < 300; ++i) k_phase<CH, 0><<<G, kWavesPerBlock * 32, 0, st>>>(W, xa, xb, C, nullptr, 0, nullptr);
    CK(hipStreamSynchronize(st));

    reset_x();
    auto launchA = [&] {
        for (int i = 0; i < N; ++i) k_phase<CH, 0><<<G, kWavesPerBlock * 32, 0, st>>>(W + phase_bytes * i, (i & 1) ? xb : xa, (i & 1) ? xa : xb, C, nullptr, 0, nullptr);
    };
    const double tA = time_us(st, reps, [&](int) { reset_x(); launchA(); });
    reset_x();
    launchA();
    CK(hipStreamSynchronize(st));
    const double csA = checksum((N & 1) ? xb : xa);
    std::printf("A  normal launches            : %8.1f us  %6.2f us/phase   checksum %.6f\n", tA, tA / N, csA);

    for (int mode = 1; mode <= 2; ++mode) {
        unsigned epoch = 0;
        CK(hipMemset(ctrs, 0, (N + 8) * 4));
        auto launchB = [&] {
            ++epoch;
            for (int i = 0; i < N; ++i) {
                const uint8_t* Wi = W + phase_bytes * i;
                const float* xi = (i & 1) ? xb : xa;
                float* yi = (i & 1) ? xa : xb;
                unsigned* prev = i == 0 ? ctrs + N + 1 : ctrs + (i - 1);
                const unsigned tprev = i == 0 ? 0u : G * epoch;
                unsigned* self = ctrs + i;
                const unsigned fl = i == 0 ? 0u : hipExtAnyOrderLaunch;
                if (mode == 1) hipExtLaunchKernelGGL((k_phase<CH, 1>), dim3(G), dim3(kWavesPerBlock * 32), 0, st, nullptr, nullptr, fl, Wi, xi, yi, C, prev, tprev, self);
                else hipExtLaunchKernelGGL((k_phase<CH, 2>), dim3(G), dim3(kWavesPerBlock * 32), 0, st, nullptr, nullptr, fl, Wi, xi, yi, C, prev, tprev, self);
            }
        };
        const double tB = time_us(st, reps, [&](int) { reset_x(); launchB(); });
        reset_x();
        launchB();
        CK(hipStreamSynchronize(st));
        const double csB = checksum((N & 1) ? xb : xa);
        std::printf("%s %-28s: %8.1f us  %6.2f us/phase   checksum %.6f %s\n", mode == 1 ? "B " : "B0", mode == 1 ? "any-order + prefetch + flag" : "any-order + flag, wait first", tB, tB / N, csB, csB == csA ? "(= A)" : "(MISMATCH)");
    }

    {
        hipGraph_t g;
        hipGraphExec_t ge;
        CK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
        launchA();
        CK(hipStreamEndCapture(st, &g));
        CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        const double tC = time_us(st, reps, [&](int) { reset_x(); CK(hipGraphLaunch(ge, st)); });
        reset_x();
        CK(hipGraphLaunch(ge, st));
        CK(hipStreamSynchronize(st));
        const double csC = checksum((N & 1) ? xb : xa);
        std::printf("C  hipGraph of A              : %8.1f us  %6.2f us/phase   checksum %.6f %s\n", tC, tC / N, csC, csC == csA ? "(= A)" : "(MISMATCH)");
    }

    for (int pre = 1; pre >= 0 && CH <= 2; --pre) {
        unsigned base = 0;
        CK(hipMemset(ctrs, 0, (N + 8) * 4));
        auto launchD = [&] {
            if (pre) k_persist<CH, true><<<G, kWavesPerBlock * 32, 0, st>>>(W, xa, xb, C, N, ctrs, base);
            else k_persist<CH, false><<<G, kWavesPerBlock * 32, 0, st>>>(W, xa, xb, C, N, ctrs, base);
            base += G * N;
        };
        const double tD = time_us(st, reps, [&](int) { reset_x(); launchD(); });
        reset_x();
        launchD();
        CK(hipStreamSynchronize(st));
        const double csD = checksum((N & 1) ? xb : xa);
        std::printf("%s persistent kernel, barrier %s: %8.1f us  %6.2f us/phase   checksum %.6f %s\n", pre ? "D " : "D0", pre ? "+ prefetch " : "(load after)", tD, tD / N, csD, csD == csA ? "(= A)" : "(MISMATCH)");
    }
    CK(hipFree(W));
    CK(hipFree(xa));
    CK(hipFree(xb));
    CK(hipFree(ctrs));
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 48;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 100;
    const int ch = argc > 3 ? std::atoi(argv[3]) : 0;
    hipDeviceProp_t p;
    CK(hipGetDeviceProperties(&p, 0));
    std::printf("device %s, %d CUs, clock %d MHz\n", p.gcnArchName, p.multiProcessorCount, p.clockRate / 1000);
    if (ch == 0 || ch == 5) run<5>(N, reps);
    if (ch == 0 || ch == 2) run<2>(N, reps);
    if (ch == 0 || ch == 1) run<1>(N, reps);
    return 0;
}
