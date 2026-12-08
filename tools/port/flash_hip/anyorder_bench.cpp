#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <algorithm>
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

__global__ void k_small(float* __restrict__ y, const float* __restrict__ x, int n, int reps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int r = 0; r < reps; ++r) v = fmaf(v, 1.0001f, 0.5f);
    y[i] = v;
}

__global__ void k_stream(const uint4* __restrict__ w, float* __restrict__ out, size_t n16) {
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = w[i];
        acc += __uint_as_float((v.x ^ v.y) & 0x3fffffff) + __uint_as_float((v.z ^ v.w) & 0x3fffffff);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor(acc, o, 32);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc * 1e-30f);
}

template <class F>
static double time_us(hipStream_t st, int reps, F&& body) {
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    std::vector<float> t;
    for (int r = 0; r < reps + 3; ++r) {
        CK(hipEventRecord(a, st));
        body();
        CK(hipEventRecord(b, st));
        CK(hipEventSynchronize(b));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, a, b));
        if (r >= 3) t.push_back(ms * 1000.f);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 64;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 200;
    hipStream_t st;
    CK(hipStreamCreate(&st));
    const int n = 16384;
    float *x, *y;
    CK(hipMalloc(&x, n * 4));
    CK(hipMalloc(&y, n * 4));
    CK(hipMemset(x, 0, n * 4));
    CK(hipMemset(y, 0, n * 4));
    for (int i = 0; i < 2000; ++i) hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, 64);
    CK(hipStreamSynchronize(st));

    std::printf("A/B: chains of %d independent tiny kernels (64 x 256 threads)\n", N);
    for (int work : {0, 64, 512}) {
        const double a = time_us(st, reps, [&] {
            for (int i = 0; i < N; ++i) hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, work);
        });
        const double b = time_us(st, reps, [&] {
            for (int i = 0; i < N; ++i) {
                if (i % 8 == 7) hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, work);
                else hipExtLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, nullptr, nullptr, hipExtAnyOrderLaunch, y, x, n, work);
            }
        });
        std::printf("  work %4d fma/thread: normal %8.1f us (%.2f us/kernel)   any-order %8.1f us (%.2f us/kernel)\n", work, a, a / N, b, b / N);
    }

    const size_t bytes = size_t(16) << 20, n16 = bytes / 16;
    uint4 *w0, *w1, *w2;
    float* o;
    CK(hipMalloc(&w0, bytes));
    CK(hipMalloc(&w1, bytes));
    CK(hipMalloc(&w2, bytes));
    CK(hipMalloc(&o, 4));
    CK(hipMemset(w0, 1, bytes));
    CK(hipMemset(w1, 2, bytes));
    CK(hipMemset(w2, 3, bytes));
    CK(hipMemset(o, 0, 4));
    const int grid = 512, blk = 256;
    auto group = [&](bool anyorder, int groups) {
        for (int g = 0; g < groups; ++g) {
            hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, 8);
            if (anyorder) {
                hipLaunchKernelGGL(k_stream, dim3(grid), dim3(blk), 0, st, w0, o, n16);
                hipExtLaunchKernelGGL(k_stream, dim3(grid), dim3(blk), 0, st, nullptr, nullptr, hipExtAnyOrderLaunch, w1, o, n16);
                hipExtLaunchKernelGGL(k_stream, dim3(grid), dim3(blk), 0, st, nullptr, nullptr, hipExtAnyOrderLaunch, w2, o, n16);
            } else {
                hipLaunchKernelGGL(k_stream, dim3(grid), dim3(blk), 0, st, w0, o, n16);
                hipLaunchKernelGGL(k_stream, dim3(grid), dim3(blk), 0, st, w1, o, n16);
                hipLaunchKernelGGL(k_stream, dim3(grid), dim3(blk), 0, st, w2, o, n16);
            }
            hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, 8);
        }
    };
    const int groups = 16;
    const double c0 = time_us(st, reps / 4, [&] { group(false, groups); });
    const double c1 = time_us(st, reps / 4, [&] { group(true, groups); });
    std::printf("C: %d groups of [producer, 3 x 16 MB stream, consumer]: normal %.1f us (%.1f us/group)   any-order %.1f us (%.1f us/group)\n", groups, c0, c0 / groups, c1, c1 / groups);

    std::printf("D: %d pairs of dependent tiny kernels with a hipEventRecord between them\n", N);
    struct Variant {
        const char* name;
        unsigned flags;
        bool record;
    };
    const Variant vs[] = {{"no event", 0, false},
                          {"event DisableTiming", hipEventDisableTiming, true},
                          {"event DisableTiming|ReleaseToDevice", hipEventDisableTiming | hipEventReleaseToDevice, true},
                          {"event DisableTiming|ReleaseToSystem", hipEventDisableTiming | hipEventReleaseToSystem, true},
                          {"event default (timing)", 0, true}};
    for (const Variant& v : vs) {
        hipEvent_t ev;
        CK(hipEventCreateWithFlags(&ev, v.flags));
        const double t = time_us(st, reps, [&] {
            for (int i = 0; i < N; ++i) {
                hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, 8);
                if (v.record) CK(hipEventRecord(ev, st));
                hipLaunchKernelGGL(k_small, dim3(64), dim3(256), 0, st, y, x, n, 8);
            }
        });
        std::printf("  %-40s %8.1f us per %d pairs  (%.2f us per pair)\n", v.name, t, N, t / N);
        CK(hipEventDestroy(ev));
    }
    return 0;
}
