#include "ops/linear/q4/q4_small_t_mma.cuh"
#include "q4_gateup_sched_variants.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;
using ServeGeometry = detail::Q4SmallTMmaServeGeometry<5120>;

constexpr int kRows = 17408, kK = 5120, kT = 4;
constexpr int kGroupK = 64, kCodeBytes = 32, kScaleBytes = 2;
constexpr int kNBuf = 100, kReps = 6;

std::size_t plane_bytes() {
    return static_cast<std::size_t>(kRows) * (kK / kGroupK) * (kCodeBytes + kScaleBytes);
}

void fill_weights(std::vector<std::uint8_t>& codes, std::vector<std::uint16_t>& scales,
                  std::mt19937& rng) {
    for (auto& b : codes) { b = static_cast<std::uint8_t>(rng()); }
    for (auto& s : scales) {
        const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
        s = __half_as_ushort(__float2half_rn(f));
    }
}

double oracle_max_rel_err(const std::vector<std::uint8_t>& codes,
                          const std::vector<std::uint16_t>& scales,
                          const std::vector<__nv_bfloat16>& xh,
                          const std::vector<__nv_bfloat16>& out, std::size_t& argmax) {
    const std::size_t gpr = static_cast<std::size_t>(kK) / kGroupK;
    double worst = 0.0;
    argmax = 0;
    for (int c = 0; c < kT; ++c) {
        for (int r = 0; r < kRows; ++r) {
            double acc = 0.0;
            const std::uint8_t* rc = codes.data() + static_cast<std::size_t>(r) * gpr * kCodeBytes;
            const std::uint16_t* rs = scales.data() + static_cast<std::size_t>(r) * gpr;
            for (std::size_t g = 0; g < gpr; ++g) {
                const float scale = __half2float(__ushort_as_half(rs[g]));
                const std::uint8_t* gc = rc + g * kCodeBytes;
                const std::size_t xb = static_cast<std::size_t>(c) * kK + g * kGroupK;
                for (int i = 0; i < kGroupK; ++i) {
                    const std::uint8_t packed = gc[i / 2];
                    const int q = (i % 2 == 0) ? (packed & 0x0fu) : (packed >> 4);
                    acc += static_cast<double>((q ^ 0x08) - 0x08) *
                           static_cast<double>(scale) *
                           static_cast<double>(__bfloat162float(xh[xb + i]));
                }
            }
            const double got = static_cast<double>(__bfloat162float(out[static_cast<std::size_t>(c) * kRows + r]));
            const double e = std::fabs(got - acc) / std::max(1.0, std::fabs(acc));
            if (e > worst) { worst = e; argmax = static_cast<std::size_t>(c) * kRows + r; }
        }
    }
    return worst;
}

template <class Call>
float steady_ms(const Call& call, int iters) {
    for (int i = 0; i < 2; ++i) { call(); }
    cudaDeviceSynchronize();
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    cudaEventRecord(beg);
    for (int i = 0; i < iters; ++i) { call(); }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, beg, end);
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    return ms;
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d | A/B served small_t(16r) vs ROWS32(32r) at %dx%d T=%d "
                "NBUF=%d reps=%d\n",
                prop.name, prop.multiProcessorCount, kRows, kK, kT, kNBuf, kReps);

    std::mt19937 rng(271828u);
    const std::size_t groups = static_cast<std::size_t>(kRows) * (kK / kGroupK);
    const std::size_t wsize = groups * kCodeBytes + groups * kScaleBytes + 256;

    {
        std::vector<std::uint8_t> codes(groups * kCodeBytes);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(kK) * kT);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        void* w = nullptr; void* x = nullptr; void* oa = nullptr; void* ob = nullptr;
        cudaMalloc(&w, wsize);
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&oa, static_cast<std::size_t>(kRows) * kT * 2);
        cudaMalloc(&ob, static_cast<std::size_t>(kRows) * kT * 2);
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(oa, 0xEE, static_cast<std::size_t>(kRows) * kT * 2);
        cudaMemset(ob, 0xDD, static_cast<std::size_t>(kRows) * kT * 2);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = static_cast<const std::uint8_t*>(w) + codes.size();
        {
            const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{
                static_cast<__nv_bfloat16*>(oa), static_cast<std::int64_t>(kRows)};
            detail::q4_small_t_mma_kernel<ServeGeometry, 8, 4>
                <<<kRows / 16, 256>>>(xp, cp, sp, static_cast<__nv_bfloat16*>(oa), ep);
        }
        {
            const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{
                static_cast<__nv_bfloat16*>(ob), static_cast<std::int64_t>(kRows)};
            detail::q4_gateup_rows32_kernel<ServeGeometry, 8, 4,
                                            detail::Q4SmallTMmaRuntimeRowsEpilogue>
                <<<kRows / 32, 256>>>(xp, cp, sp, ep);
        }
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED numerics launch: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<__nv_bfloat16> o0(static_cast<std::size_t>(kRows) * kT);
        std::vector<__nv_bfloat16> o1(o0.size());
        cudaMemcpy(o0.data(), oa, o0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), ob, o1.size() * 2, cudaMemcpyDeviceToHost);
        const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
        std::size_t zeros = 0;
        for (const auto& v : o0) { if (std::memcmp(&v, &zero_bf16, 2) == 0) ++zeros; }
        std::size_t arg0 = 0, arg1 = 0;
        const double e0 = oracle_max_rel_err(codes, scales, xh, o0, arg0);
        const double e1 = oracle_max_rel_err(codes, scales, xh, o1, arg1);
        long long cross = 0;
        for (std::size_t i = 0; i < o0.size(); ++i) {
            if (std::memcmp(&o0[i], &o1[i], 2) != 0) ++cross;
        }
        const bool ok = e0 < 0.02 && e1 < 0.02 && zeros == 0;
        std::printf("NUMERICS: witness zeros=%zu/%zu | oracle served=%.5f rows32=%.5f "
                    "(bf16 class gate 2%%) | served-vs-ROWS32 bitdiffs=%lld/%zu %s\n",
                    zeros, o0.size(), e0, e1, cross, o0.size(), ok ? "GREEN" : "RED");
        cudaFree(w); cudaFree(x); cudaFree(oa); cudaFree(ob);
        if (!ok) { std::printf("NUMERICS RED — rates suppressed\n"); return 1; }
        std::fflush(stdout);
    }

    void* x = nullptr; void* o = nullptr;
    cudaMalloc(&x, static_cast<std::size_t>(kK) * kT * 2);
    cudaMalloc(&o, static_cast<std::size_t>(kRows) * kT * 2);
    std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(kK) * kT);
    for (auto& v : xh) {
        v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
    }
    cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
    const auto* xp = static_cast<const __nv_bfloat16*>(x);
    auto* op = static_cast<__nv_bfloat16*>(o);
    std::vector<void*> wbufs(kNBuf, nullptr);
    std::vector<std::uint8_t> codes(groups * kCodeBytes);
    std::vector<std::uint16_t> scales(groups);
    for (int b = 0; b < kNBuf; ++b) {
        if (cudaMalloc(&wbufs[b], wsize) != cudaSuccess) {
            std::printf("OOM weight buffer %d (allocator is the gate)\n", b);
            return 1;
        }
        fill_weights(codes, scales, rng);
        cudaMemcpy(wbufs[b], codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(wbufs[b]) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
    }
    const double ws_gb = kNBuf * static_cast<double>(plane_bytes()) / 1e9;
    std::printf("RATECFG: %d matrices x %.1f MB = %.2f GB (%.0fx L2)\n", kNBuf,
                plane_bytes() / 1e6, ws_gb,
                kNBuf * static_cast<double>(plane_bytes()) /
                    static_cast<double>(prop.l2CacheSize));

    auto launch_served = [&](void* w) {
        const auto* c = static_cast<const std::uint8_t*>(w);
        const auto* s = c + groups * kCodeBytes;
        const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{op, static_cast<std::int64_t>(kRows)};
        detail::q4_small_t_mma_kernel<ServeGeometry, 8, 4><<<kRows / 16, 256>>>(xp, c, s, op, ep);
    };
    auto launch_rows32 = [&](void* w) {
        const auto* c = static_cast<const std::uint8_t*>(w);
        const auto* s = c + groups * kCodeBytes;
        const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{op, static_cast<std::int64_t>(kRows)};
        detail::q4_gateup_rows32_kernel<ServeGeometry, 8, 4,
                                        detail::Q4SmallTMmaRuntimeRowsEpilogue>
            <<<kRows / 32, 256>>>(xp, c, s, ep);
    };
    auto cycle = [&](auto& launch) { return steady_ms([&] {
        for (int b = 0; b < kNBuf; ++b) { launch(wbufs[b]); }
    }, 1) / 1e3; };
    auto bench = [&](auto& launch) {
        std::vector<double> gbs(kReps);
        for (int rep = 0; rep < kReps; ++rep) { gbs[rep] = ws_gb / cycle(launch); }
        return gbs;
    };
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto print = [&](const char* name, const std::vector<double>& gbs) {
        std::printf("REPS %s GB/s =", name);
        for (double v : gbs) { std::printf(" %.1f", v); }
        std::printf(" | median=%.1f\n", med(gbs));
        return med(gbs);
    };
    const double m0 = print("SERVED", bench(launch_served));
    const double m1 = print("ROWS32", bench(launch_rows32));
    std::printf("RESULT n=%d k=%d T=%d nbuf=%d reps=%d: SERVED=%.1f | ROWS32=%.1f "
                "(ratio %.4f) (GO>=1.08)\n", kRows, kK, kT, kNBuf, kReps, m0, m1, m1 / m0);
    for (void* w : wbufs) { cudaFree(w); }
    cudaFree(x); cudaFree(o);
    std::printf("DONE bench_q4_gateup_rows32_ab (anchor next: hbm_bandwidth_probe "
                "--peak-gbps 448, same GPU window)\n");
    return 0;
}
