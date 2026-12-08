#include "core/device.h"
#include "core/multi_gpu/one_shot_allreduce.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using namespace starlight::multi_gpu;

namespace {

constexpr std::size_t kMaxElems = OneShotAllReduce::kMaxElements;
constexpr std::size_t kHidden           = 5120;
constexpr std::size_t kMaxVerifyColumns = 24;
static_assert(OneShotAllReduce::kMaxElements >= kMaxVerifyColumns * kHidden,
              "the one-shot AllReduce cap must cover the widest verify payload (T=24 x 5120 hidden)");

float value_of(int rank, int iter, std::size_t i, int salt) {
    const float base = static_cast<float>(rank == 0 ? (iter + 1 + salt) : (iter + 1 + salt) * 2);
    return base + static_cast<float>(i % 7);
}

struct Rank {
    void* dev      = nullptr;
    void* res      = nullptr;
    cudaStream_t s = nullptr;
};

}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("SKIP: needs 2 CUDA devices (found %d)\n", n_dev);
        return 77;
    }

    OneShotAllReduce ar;
    Rank rk[2];
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaMalloc(&rk[r].dev, kMaxElems * sizeof(__nv_bfloat16));
        cudaMalloc(&rk[r].res, kMaxElems * sizeof(__nv_bfloat16));
        cudaStreamCreate(&rk[r].s);
    }

    struct Case { std::size_t n; bool residual; const char* what; };
    const Case cases[] = {
        {8,      false, "one vector"},
        {4096,   false, "512 vectors, one partial trip"},
        {24576,  false, "3 full trips"},
        {40960,  false, "5 full trips (T=8 verify)"},
        {65536,  false, "8 full trips (pre-WP12 cap, T=12 is 61440)"},
        {61440,  false, "T=12 payload (n=3 verify)"},
        {81920,  false, "10 full trips (T=16 verify, the WP12 cap)"},
        {81913,  false, "T=16 payload minus a 7-element tail"},
        {122880, false, "15 full trips (T=24 verify = kMaxElements)"},
        {122873, false, "T=24 payload minus a 7-element tail"},
        {20483,  false, "T=4 payload + 3-element tail"},
        {4096,   true,  "512 vectors + residual"},
        {20480,  true,  "T=4 payload + residual"},
        {40960,  true,  "T=8 payload + residual"},
        {65536,  true,  "8 full trips + residual"},
        {61440,  true,  "T=12 payload + residual"},
        {81920,  true,  "T=16 payload + residual (the WP12 cap)"},
        {81913,  true,  "T=16 payload minus a 7-element tail + residual"},
        {122880, true,  "T=24 payload + residual (kMaxElements)"},
        {122873, true,  "T=24 payload minus a 7-element tail + residual"},
        {20483,  true,  "T=4 payload + 3-element tail + residual"},
    };

    int failures = 0;
    {
        const std::size_t cap = OneShotAllReduce::dispatch_cap();
        const bool ok         = cap >= kMaxVerifyColumns * kHidden && cap <= OneShotAllReduce::kMaxElements;
        std::printf("%s  AR dispatch cap %zu (need >= %zu = T=24 x %zu hidden, <= kMaxElements %zu)\n", ok ? "PASS" : "FAIL", cap,
                    kMaxVerifyColumns * kHidden, kHidden, OneShotAllReduce::kMaxElements);
        if (!ok) { ++failures; }
    }
    int salt = 0;
    for (const Case& c : cases) {
        ++salt;
        std::vector<std::vector<__nv_bfloat16>> in(2, std::vector<__nv_bfloat16>(c.n));
        std::vector<std::vector<__nv_bfloat16>> rin(2, std::vector<__nv_bfloat16>(c.n));
        for (int r = 0; r < 2; ++r) {
            for (std::size_t i = 0; i < c.n; ++i) {
                in[r][i]  = __float2bfloat16(value_of(r, 3, i, salt));
                rin[r][i] = __float2bfloat16(0.5f * static_cast<float>((i + r) % 13));
            }
        }
        std::vector<std::vector<__nv_bfloat16>> out(2, std::vector<__nv_bfloat16>(c.n));
        std::vector<std::vector<__nv_bfloat16>> rout(2, std::vector<__nv_bfloat16>(c.n));
        auto worker = [&](int rank) {
            cudaSetDevice(rank);
            cudaMemcpyAsync(rk[rank].dev, in[rank].data(), c.n * 2, cudaMemcpyHostToDevice, rk[rank].s);
            cudaMemcpyAsync(rk[rank].res, rin[rank].data(), c.n * 2, cudaMemcpyHostToDevice, rk[rank].s);
            ar.allreduce_bf16(rank, rk[rank].dev, c.n, rk[rank].s, c.residual ? rk[rank].res : nullptr);
            cudaMemcpyAsync(out[rank].data(), rk[rank].dev, c.n * 2, cudaMemcpyDeviceToHost, rk[rank].s);
            cudaMemcpyAsync(rout[rank].data(), rk[rank].res, c.n * 2, cudaMemcpyDeviceToHost, rk[rank].s);
            cudaStreamSynchronize(rk[rank].s);
        };
        std::thread t0(worker, 0), t1(worker, 1);
        t0.join();
        t1.join();
        long long bad = 0;
        for (int r = 0; r < 2; ++r) {
            for (std::size_t i = 0; i < c.n; ++i) {
                const float sum  = __bfloat162float(in[0][i]) + __bfloat162float(in[1][i]);
                const float want = __bfloat162float(__float2bfloat16(sum));
                if (std::fabs(__bfloat162float(out[r][i]) - want) > 0.0f) { ++bad; continue; }
                if (c.residual) {
                    const float wres = __bfloat162float(__float2bfloat16(__bfloat162float(rin[r][i]) + want));
                    if (std::fabs(__bfloat162float(rout[r][i]) - wres) > 0.0f) { ++bad; }
                }
            }
        }
        std::printf("%s  AR numerics n=%zu %-42s mismatches %lld\n", bad == 0 ? "PASS" : "FAIL", c.n, c.what, bad);
        if (bad != 0) { ++failures; }
    }

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaFree(rk[r].dev);
        cudaFree(rk[r].res);
        cudaStreamDestroy(rk[r].s);
    }
    if (failures == 0) { std::printf("ALL PASS (0 failing checks)\n"); }
    return failures == 0 ? 0 : 1;
}
