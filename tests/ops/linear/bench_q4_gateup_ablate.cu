#include "ops/linear/q4/q4_rowsplit_gemm_simt.cuh"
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
using SimtSchedule  = detail::Q4RowSplitSimtGemmSchedule<8, 4, 16, 3, starlight::ops::Cache::ca, 1>;

constexpr int kGroupK     = 64;
constexpr int kCodeBytes  = 32;
constexpr int kScaleBytes = 2;

std::size_t plane_bytes(int rows, int k) {
    const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
    return groups * (kCodeBytes + kScaleBytes);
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
                          const std::vector<__nv_bfloat16>& out, int rows, int k, int t,
                          std::size_t& argmax) {
    const std::size_t gpr = static_cast<std::size_t>(k) / kGroupK;
    double worst = 0.0;
    argmax = 0;
    for (int c = 0; c < t; ++c) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            const std::uint8_t* row_codes = codes.data() + static_cast<std::size_t>(r) * gpr * kCodeBytes;
            const std::uint16_t* row_scales = scales.data() + static_cast<std::size_t>(r) * gpr;
            for (std::size_t g = 0; g < gpr; ++g) {
                const float scale = __half2float(__ushort_as_half(row_scales[g]));
                const std::uint8_t* gcodes = row_codes + g * kCodeBytes;
                const std::size_t xbase = static_cast<std::size_t>(c) * k + g * kGroupK;
                for (int i = 0; i < kGroupK; ++i) {
                    const std::uint8_t packed = gcodes[i / 2];
                    const int q = (i % 2 == 0) ? (packed & 0x0fu) : (packed >> 4);
                    const int qs = (q ^ 0x08) - 0x08;
                    acc += static_cast<double>(qs) * static_cast<double>(scale) *
                           static_cast<double>(__bfloat162float(xh[xbase + i]));
                }
            }
            const double got = static_cast<double>(__bfloat162float(out[static_cast<std::size_t>(c) * rows + r]));
            const double e = std::fabs(got - acc) / std::max(1.0, std::fabs(acc));
            if (e > worst) { worst = e; argmax = static_cast<std::size_t>(c) * rows + r; }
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

int g_red = 0;

}

int main(int argc, char** argv) {
    const int device = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (cudaSetDevice(device) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);

    int occ_served = 0, occ_rows32 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ_served,
        reinterpret_cast<const void*>(&detail::q4_small_t_mma_kernel<
                                       ServeGeometry, 8, 4,
                                       detail::Q4SmallTMmaRuntimeRowsEpilogue>),
        256, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ_rows32,
        reinterpret_cast<const void*>(&detail::q4_gateup_rows32_kernel<
                                       ServeGeometry, 8, 4,
                                       detail::Q4SmallTMmaRuntimeRowsEpilogue>),
        256, 0);
    const int n_served = 17408 / 16, n_rows32 = 17408 / 32;
    const int res_served = occ_served * prop.multiProcessorCount;
    const int res_rows32 = occ_rows32 * prop.multiProcessorCount;
    std::printf("DEV %d %s SMs=%d L2=%.1f MiB\n", device, prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20));
    std::printf("ABL0 OCC served: %d blocks/SM x %d SMs = %d resident; grid %d CTAs = "
                "%.2f waves\n",
                occ_served, prop.multiProcessorCount, res_served, n_served,
                static_cast<double>(n_served) / res_served);
    std::printf("ABL0 OCC rows32: %d blocks/SM = %d resident; grid %d CTAs = %.2f waves\n",
                occ_rows32, res_rows32, n_rows32,
                static_cast<double>(n_rows32) / res_rows32);
    std::fflush(stdout);

    std::mt19937 rng(271828u);
    constexpr int rows = 17408, t = 4;
    constexpr int kTs[] = {2560, 5120, 10240};

    for (int k : {5120}) {
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
        std::vector<std::uint8_t> codes(groups * kCodeBytes);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        void* w = nullptr; void* x = nullptr;
        void* o[2] = {};
        cudaMalloc(&w, plane_bytes(rows, k) + 256);
        cudaMalloc(&x, xh.size() * 2);
        for (auto& p : o) {
            cudaMalloc(&p, static_cast<std::size_t>(rows) * t * 2);
            cudaMemset(p, 0xEE, static_cast<std::size_t>(rows) * t * 2);
        }
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = static_cast<const std::uint8_t*>(w) + codes.size();

        {
            const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{
                static_cast<__nv_bfloat16*>(o[0]), static_cast<std::int64_t>(rows)};
            detail::q4_small_t_mma_kernel<ServeGeometry, 8, 4>
                <<<rows / 16, 256>>>(xp, cp, sp, static_cast<__nv_bfloat16*>(o[0]), ep);
        }
        {
            const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{
                static_cast<__nv_bfloat16*>(o[1]), static_cast<std::int64_t>(rows)};
            detail::q4_gateup_rows32_kernel<ServeGeometry, 8, 4,
                                            detail::Q4SmallTMmaRuntimeRowsEpilogue>
                <<<rows / 32, 256>>>(xp, cp, sp, ep);
        }
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED numerics launch error: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("LAUNCH numerics: served-MMA + ROWS32 ran clean at %dx%d T=%d\n", rows, k, t);

        std::vector<__nv_bfloat16> out[2];
        for (int a = 0; a < 2; ++a) {
            out[a].resize(static_cast<std::size_t>(rows) * t);
            cudaMemcpy(out[a].data(), o[a], out[a].size() * 2, cudaMemcpyDeviceToHost);
        }
        {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
            std::size_t zeros = 0;
            for (const auto& v : out[0]) { if (std::memcmp(&v, &zero_bf16, 2) == 0) ++zeros; }
            const double zf = static_cast<double>(zeros) / out[0].size();
            std::printf("WITNESS k=%d: zero-outputs=%zu/%zu (%.4f)\n", k, zeros, out[0].size(), zf);
            if (zf > 0.05) { std::printf("RED witness blind\n"); ++g_red; }
        }
        {
            std::size_t a0 = 0, a1 = 0;
            const double e0 = oracle_max_rel_err(codes, scales, xh, out[0], rows, k, t, a0);
            const double e1 = oracle_max_rel_err(codes, scales, xh, out[1], rows, k, t, a1);
            const bool ok = e0 < 0.02 && e1 < 0.02;
            std::printf("ORACLE k=%d: served-MMA worst %.5f | ROWS32 worst %.5f %s\n", k, e0, e1,
                        ok ? "GREEN (bf16 class)" : "RED");
            if (!ok) { ++g_red; }
            long long cross = 0;
            for (std::size_t i = 0; i < out[0].size(); ++i) {
                if (std::memcmp(&out[0][i], &out[1][i], 2) != 0) { ++cross; }
            }
            std::printf("DIFF k=%d: served-vs-ROWS32 bitdiffs=%lld/%zu (EXPECTED>0: fp32 add "
                        "association across 16-row halves; oracle governs)\n",
                        k, cross, out[0].size());
            long long d_lo = 0, d_hi = 0;
            std::size_t first_lo = 0, first_hi = 0; bool flo = true, fhi = true;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < t; ++c) {
                    const std::size_t i = static_cast<std::size_t>(c) * rows + r;
                    if (std::memcmp(&out[0][i], &out[1][i], 2) != 0) {
                        if (r % 32 < 16) { ++d_lo; if (flo) { first_lo = i; flo = false; } }
                        else { ++d_hi; if (fhi) { first_hi = i; fhi = false; } }
                    }
                }
            }
            std::printf("ISOLATE k=%d: 16row-half-0 diffs=%lld first=(c=%d,r=%d) "
                        "half-1 diffs=%lld first=(c=%d,r=%d)\n",
                        k, d_lo, static_cast<int>(first_lo / rows),
                        static_cast<int>(first_lo % rows), d_hi,
                        static_cast<int>(first_hi / rows), static_cast<int>(first_hi % rows));
            for (int n = 0; n < 3; ++n) {
                const std::size_t i = (n == 0) ? first_lo : (n == 1) ? first_hi : first_hi + 1;
                if (i < out[0].size()) {
                    std::printf("CELL i=%zu (c=%d r=%d): served=%.6f rows32=%.6f\n", i,
                                static_cast<int>(i / rows), static_cast<int>(i % rows),
                                __bfloat162float(out[0][i]), __bfloat162float(out[1][i]));
                }
            }
        }
        cudaFree(w); cudaFree(x);
        for (void* p : o) { cudaFree(p); }
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — ablations suppressed\n");
        return 1;
    }

    for (int k : kTs) {
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
        const std::size_t wsize = groups * kCodeBytes + groups * kScaleBytes + 256;
        constexpr int kNBuf = 100;
        void* x = nullptr; void* o = nullptr;
        cudaMalloc(&x, static_cast<std::size_t>(k) * t * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * t * 2);
        cudaMemset(o, 0xEE, static_cast<std::size_t>(rows) * t * 2);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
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
        const double ws_gb = kNBuf * static_cast<double>(plane_bytes(rows, k)) / 1e9;

        auto check = [&](const char* what) {
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::printf("RED %s k=%d: %s\n", what, k, cudaGetErrorString(e));
                std::exit(1);
            }
        };
        auto bench_served = [&]() {
            auto L = [&](void* w) {
                const auto* c = static_cast<const std::uint8_t*>(w);
                const auto* s = c + groups * kCodeBytes;
                const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{op, static_cast<std::int64_t>(rows)};
                switch (k) {
                case 2560: detail::q4_small_t_mma_kernel<detail::Q4SmallTMmaServeGeometry<2560>, 8, 4>
                    <<<rows / 16, 256>>>(xp, c, s, op, ep); break;
                case 5120: detail::q4_small_t_mma_kernel<detail::Q4SmallTMmaServeGeometry<5120>, 8, 4>
                    <<<rows / 16, 256>>>(xp, c, s, op, ep); break;
                case 10240: detail::q4_small_t_mma_kernel<detail::Q4SmallTMmaServeGeometry<10240>, 8, 4>
                    <<<rows / 16, 256>>>(xp, c, s, op, ep); break;
                }
            };
            return ws_gb / (steady_ms([&] {
                for (int b = 0; b < kNBuf; ++b) { L(wbufs[b]); }
            }, 1) / 1e3);
        };
        auto bench_consume = [&]() {
            auto L = [&](void* w) {
                const auto* c = static_cast<const std::uint8_t*>(w);
                const auto* s = c + groups * kCodeBytes;
                switch (k) {
                case 2560: detail::q4_gateup_consume_kernel<detail::Q4SmallTMmaServeGeometry<2560>, 8, 4>
                    <<<rows / 16, 256>>>(xp, c, s, op); break;
                case 5120: detail::q4_gateup_consume_kernel<detail::Q4SmallTMmaServeGeometry<5120>, 8, 4>
                    <<<rows / 16, 256>>>(xp, c, s, op); break;
                case 10240: detail::q4_gateup_consume_kernel<detail::Q4SmallTMmaServeGeometry<10240>, 8, 4>
                    <<<rows / 16, 256>>>(xp, c, s, op); break;
                }
            };
            return ws_gb / (steady_ms([&] {
                for (int b = 0; b < kNBuf; ++b) { L(wbufs[b]); }
            }, 1) / 1e3);
        };
        auto bench_rows32 = [&]() {
            auto L = [&](void* w) {
                const auto* c = static_cast<const std::uint8_t*>(w);
                const auto* s = c + groups * kCodeBytes;
                const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{op, static_cast<std::int64_t>(rows)};
                switch (k) {
                case 2560: detail::q4_gateup_rows32_kernel<detail::Q4SmallTMmaServeGeometry<2560>, 8, 4,
                                                           detail::Q4SmallTMmaRuntimeRowsEpilogue>
                    <<<rows / 32, 256>>>(xp, c, s, ep); break;
                case 5120: detail::q4_gateup_rows32_kernel<detail::Q4SmallTMmaServeGeometry<5120>, 8, 4,
                                                           detail::Q4SmallTMmaRuntimeRowsEpilogue>
                    <<<rows / 32, 256>>>(xp, c, s, ep); break;
                case 10240: detail::q4_gateup_rows32_kernel<detail::Q4SmallTMmaServeGeometry<10240>, 8, 4,
                                                            detail::Q4SmallTMmaRuntimeRowsEpilogue>
                    <<<rows / 32, 256>>>(xp, c, s, ep); break;
                }
            };
            return ws_gb / (steady_ms([&] {
                for (int b = 0; b < kNBuf; ++b) { L(wbufs[b]); }
            }, 1) / 1e3);
        };
        const double m_served = bench_served();
        check("served leg");
        std::printf("ABL k=%d n=%d: SERVED %.1f GB/s", k, rows, m_served);
        std::fflush(stdout);
        if (k == 5120) {
            const double m_consume = bench_consume();
            check("consume leg");
            const double m_rows32 = bench_rows32();
            check("rows32 leg");
            std::printf(" | CONSUME %.1f (served/consume %.3f = the gap compute/latency "
                        "could close) | ROWS32 %.1f (%.4f)",
                        m_consume, m_served / m_consume, m_rows32, m_rows32 / m_served);
        }
        std::printf("\n");
        std::fflush(stdout);
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o);
    }
    std::printf("DONE bench_q4_gateup_ablate (chain scan: GB/s flat across k => chain not "
                "binding => split-K dead by the wide ablation's logic)\n");
    return 0;
}
