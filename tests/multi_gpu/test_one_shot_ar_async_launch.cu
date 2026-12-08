#include "core/device.h"
#include "core/multi_gpu/one_shot_allreduce.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using namespace starlight::multi_gpu;

namespace {

constexpr std::size_t kElems  = 40960;
constexpr int kIters          = 16;
constexpr double kSpinMs      = 8.0;

__global__ void spin_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

struct RankState {
    void* dev        = nullptr;
    cudaStream_t s   = nullptr;
    __nv_bfloat16* h_in[kIters]  = {};
    __nv_bfloat16* h_out[kIters] = {};
    double call_us[kIters]       = {};
    long long spin_cycles        = 0;
};

float input_value(int rank, int iter, std::size_t i) {
    const float base = static_cast<float>(rank == 0 ? (iter + 1) : (iter + 1) * 2);
    return base + static_cast<float>(i % 7);
}

}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("SKIP: needs 2 CUDA devices (found %d)\n", n_dev);
        return 77;
    }

    OneShotAllReduce ar;
    RankState st[2];
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaMalloc(&st[r].dev, kElems * sizeof(__nv_bfloat16));
        cudaStreamCreate(&st[r].s);
        int khz = 0;
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, r);
        st[r].spin_cycles = static_cast<long long>(khz) * static_cast<long long>(kSpinMs);
        for (int it = 0; it < kIters; ++it) {
            cudaMallocHost(&st[r].h_in[it], kElems * sizeof(__nv_bfloat16));
            cudaMallocHost(&st[r].h_out[it], kElems * sizeof(__nv_bfloat16));
            for (std::size_t i = 0; i < kElems; ++i) {
                st[r].h_in[it][i] = __float2bfloat16(input_value(r, it, i));
            }
        }
    }

    std::atomic<int> arrived{0};
    auto worker = [&](int rank) {
        cudaSetDevice(rank);
        RankState& me = st[rank];
        for (int it = 0; it < kIters; ++it) {
            arrived.fetch_add(1);
            while (arrived.load() < 2 * (it + 1)) {}
            cudaMemcpyAsync(me.dev, me.h_in[it], kElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, me.s);
            spin_kernel<<<1, 32, 0, me.s>>>(me.spin_cycles);
            const auto t0 = std::chrono::steady_clock::now();
            ar.allreduce_bf16(rank, me.dev, kElems, me.s);
            const auto t1 = std::chrono::steady_clock::now();
            me.call_us[it] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            cudaMemcpyAsync(me.h_out[it], me.dev, kElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, me.s);
        }
        cudaStreamSynchronize(me.s);
    };
    std::thread t0(worker, 0), t1(worker, 1);
    t0.join();
    t1.join();

    int failures = 0;

    long long bad = 0;
    for (int r = 0; r < 2; ++r) {
        for (int it = 0; it < kIters; ++it) {
            for (std::size_t i = 0; i < kElems; ++i) {
                const __nv_bfloat16 a = __float2bfloat16(input_value(0, it, i));
                const __nv_bfloat16 b = __float2bfloat16(input_value(1, it, i));
                const float want = __bfloat162float(__hadd(a, b));
                const float got  = __bfloat162float(st[r].h_out[it][i]);
                if (std::fabs(got - want) > 1e-4f) { ++bad; }
            }
        }
    }
    std::printf("%s  AR results over %d iterations x 2 ranks x %zu elements: mismatches %lld\n",
                bad == 0 ? "PASS" : "FAIL", kIters, kElems, bad);
    if (bad != 0) { ++failures; }

    for (int r = 0; r < 2; ++r) {
        std::vector<double> v(st[r].call_us + 1, st[r].call_us + kIters);
        std::sort(v.begin(), v.end());
        const double med = v[v.size() / 2];
        const double lim = kSpinMs * 1000.0 / 4.0;
        std::printf("%s  rank %d allreduce_bf16 host call: median %.1f us, max %.1f us (spin window %.0f us, limit %.0f us)\n",
                    med < lim ? "PASS" : "FAIL", r, med, v.back(), kSpinMs * 1000.0, lim);
        if (!(med < lim)) { ++failures; }
    }

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        for (int it = 0; it < kIters; ++it) {
            cudaFreeHost(st[r].h_in[it]);
            cudaFreeHost(st[r].h_out[it]);
        }
        cudaFree(st[r].dev);
        cudaStreamDestroy(st[r].s);
    }
    if (failures == 0) { std::printf("ALL PASS (0 failing checks)\n"); }
    return failures == 0 ? 0 : 1;
}
