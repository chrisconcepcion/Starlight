#include "q3_tma_codes_stage.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;

using WideCGPRMT = detail::Q3MmaR64C32S2W4CGPRMT;

struct Shape { int rows; int k; const char* tag; };
constexpr Shape kShapes[] = {
    {5120, 17408, "GATE mlp/down"},
    {5120, 8704, "mlp/gate_up-class"},
    {5120, 3072, "gdn/value_z-class"},
};
constexpr int kT = 4;
constexpr int kNBuf = 100;
constexpr int kRateReps = 6;

std::size_t weight_bytes(int rows, int k) {
    return static_cast<std::size_t>(rows) * (k / 64) * 26;
}

void fill_weights(std::vector<std::uint8_t>& codes, std::vector<std::uint16_t>& scales,
                  std::mt19937& rng) {
    for (auto& b : codes) { b = static_cast<std::uint8_t>(rng()); }
    for (auto& s : scales) {
        const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
        s = __half_as_ushort(__float2half_rn(f));
    }
}

int g_red = 0;

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    CUresult ci = cuInit(0);
    if (ci != CUDA_SUCCESS) { std::printf("SKIP cuInit failed\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d L2=%.1f MiB\n", prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20));
    std::printf("ARMS KSC4-CPASYNC / KSC4-TMA (codes plane on cp.async.bulk.tensor 48x64 "
                "box, SWIZZLE_NONE) / TMA-CONSUME | T=%d NBUF=%d reps=%d | gate: "
                "TMA>=KSC4*1.08 GO, <=1.03 DEAD @17408\n",
                kT, kNBuf, kRateReps);
    std::fflush(stdout);

    std::mt19937 rng(271828u);

    try {
    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k, cols = kT;
        if (k % 512 != 0) {
            std::printf("RED k=%d violates the split admission law (k %% 512)\n", k);
            return 1;
        }
        const int groups_per_row = k / 64;
        const std::uint64_t row_bytes = static_cast<std::uint64_t>(groups_per_row) * 24;
        const bool ksc8_ok = (k % 1024 == 0);
        if (!ksc8_ok) {
            std::printf("ADMISSION rows=%d k=%d: KS=8 INADMISSIBLE (k %% 1024 = %d != 0) "
                        "— composition rows skipped, banked by construction\n",
                        rows, k, k % 1024);
        }
        std::printf("TAGEOM rows=%d k=%d: codes row=%llu B (%%16=%llu), box={48,64}, "
                    "map dims={%llu,%d} %s\n",
                    rows, k, static_cast<unsigned long long>(row_bytes),
                    static_cast<unsigned long long>(row_bytes % 16),
                    static_cast<unsigned long long>(row_bytes), rows,
                    (row_bytes % 16 == 0) ? "FEASIBLE" : "INFEASIBLE");
        if (row_bytes % 16 != 0) { std::printf("RED tma geometry\n"); ++g_red; continue; }

        const std::size_t groups = static_cast<std::size_t>(rows) * groups_per_row;
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        void* w = nullptr; void* x = nullptr;
        void* o[4] = {}; void* partial = nullptr; void* sink = nullptr;
        if (cudaMalloc(&w, wsize) != cudaSuccess) { std::printf("OOM w\n"); return 1; }
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&x, xh.size() * 2);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        for (auto& p : o) {
            cudaMalloc(&p, static_cast<std::size_t>(rows) * cols * 2);
            cudaMemset(p, 0xEE, static_cast<std::size_t>(rows) * cols * 2);
        }
        cudaMalloc(&partial, 8ULL * rows * cols * sizeof(float));
        cudaMalloc(&sink, static_cast<std::size_t>(8) * rows);

        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(w) + codes.size());
        CUtensorMap codes_map = detail::q3_wide_make_codes_tma_map(
            cp, rows, groups_per_row, "encode codes TMA (numerics)");

        auto launch_cpa = [&](void* out) {
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 4>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp, cp, sp, static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<4>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), static_cast<__nv_bfloat16*>(out),
                    rows, cols);
        };
        auto launch_tma = [&](void* out) {
            detail::q3_wide_ctasksplit_tma_kernel<WideCGPRMT, 4, false>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp, sp, static_cast<float*>(partial), static_cast<std::uint8_t*>(sink),
                    codes_map, rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<4>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), static_cast<__nv_bfloat16*>(out),
                    rows, cols);
        };
        auto launch_cpa8 = [&](void* out) {
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 8>
                <<<dim3(rows / 64, 8), WideCGPRMT::kThreads>>>(
                    xp, cp, sp, static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<8>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), static_cast<__nv_bfloat16*>(out),
                    rows, cols);
        };
        auto launch_tma8 = [&](void* out) {
            detail::q3_wide_ctasksplit_tma_kernel<WideCGPRMT, 8, false>
                <<<dim3(rows / 64, 8), WideCGPRMT::kThreads>>>(
                    xp, sp, static_cast<float*>(partial), static_cast<std::uint8_t*>(sink),
                    codes_map, rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<8>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), static_cast<__nv_bfloat16*>(out),
                    rows, cols);
        };

        launch_cpa(o[0]);
        launch_tma(o[1]);
        if (ksc8_ok) { launch_cpa8(o[2]); launch_tma8(o[3]); }
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: launch/run error: %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("LAUNCH rows=%d k=%d: KSC4-CPASYNC + KSC4-TMA%s ran clean (no "
                    "misalign, admission k%%512==0%s)\n", rows, k,
                    ksc8_ok ? " + KSC8-CPASYNC + KSC8-TMA" : "",
                    ksc8_ok ? ", k%1024==0" : "");

        const int n_arms = ksc8_ok ? 4 : 2;
        const char* arm_names[4] = {"KSC4-CPASYNC", "KSC4-TMA", "KSC8-CPASYNC",
                                    "KSC8-TMA"};
        std::vector<__nv_bfloat16> out[4];
        for (int a = 0; a < n_arms; ++a) {
            out[a].resize(static_cast<std::size_t>(rows) * cols);
            cudaMemcpy(out[a].data(), o[a], out[a].size() * 2, cudaMemcpyDeviceToHost);
        }

        {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
            std::size_t zeros = 0;
            for (const auto& v : out[0]) { if (std::memcmp(&v, &zero_bf16, 2) == 0) ++zeros; }
            const double zf = static_cast<double>(zeros) / out[0].size();
            std::printf("WITNESS rows=%d k=%d: zero-outputs=%zu/%zu (%.4f)\n", rows, k,
                        zeros, out[0].size(), zf);
            if (zf > 0.05) { std::printf("RED witness blind\n"); ++g_red; }
        }

        {
            for (int pair0 = 0; pair0 < n_arms; pair0 += 2) {
                long long diffs = 0;
                double max_abs = 0.0;
                for (std::size_t i = 0; i < out[pair0].size(); ++i) {
                    if (std::memcmp(&out[pair0][i], &out[pair0 + 1][i], 2) != 0) {
                        ++diffs;
                        max_abs = std::max(max_abs, static_cast<double>(
                            std::fabs(__bfloat162float(out[pair0][i]) -
                                      __bfloat162float(out[pair0 + 1][i]))));
                    }
                }
                const bool ok = (diffs == 0);
                std::printf("%s rows=%d k=%d: %s-vs-%s bitdiffs=%lld/%zu max_abs=%.6f %s\n",
                            ok ? "BITEXACT" : "RED", rows, k, arm_names[pair0],
                            arm_names[pair0 + 1], diffs, out[pair0].size(), max_abs,
                            ok ? "GREEN" : "RED");
                if (!ok) { ++g_red; }
            }
        }

        {
            const std::size_t gpr = static_cast<std::size_t>(k) / 64;
            double worst = -1.0; int worst_arm = 0;
            for (int s = 0; s < 12; ++s) {
                const int r = static_cast<int>(rng() % static_cast<unsigned>(rows));
                for (int c = 0; c < cols; ++c) {
                    double acc = 0.0;
                    for (std::size_t g = 0; g < gpr; ++g) {
                        const float scale = __half2float(__ushort_as_half(
                            scales[static_cast<std::size_t>(r) * gpr + g]));
                        const std::uint8_t* cg =
                            codes.data() + (static_cast<std::size_t>(r) * gpr + g) * 24;
                        for (int i = 0; i < 64; ++i) {
                            acc += static_cast<double>(detail::q3_decode_one(cg, i, scale)) *
                                   static_cast<double>(xh[static_cast<std::size_t>(c) * k +
                                                                           g * 64 + i]);
                        }
                    }
                    const double denom = std::max(1.0, std::fabs(acc));
                    for (int a = 0; a < n_arms; ++a) {
                        const double e = std::fabs(static_cast<double>(__bfloat162float(
                            out[a][static_cast<std::size_t>(c) * rows + r])) - acc) / denom;
                        if (e > worst) { worst = e; worst_arm = a; }
                    }
                }
            }
            const bool ok = worst < 0.05;
            std::printf("ORACLE rows=%d k=%d: worst sampled fp64 rel err %.5f (arm %s) %s\n",
                        rows, k, worst, arm_names[worst_arm], ok ? "GREEN" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(w); cudaFree(x); cudaFree(partial); cudaFree(sink);
        for (void* p : o) { cudaFree(p); }
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — rates suppressed (numerics are the first verdict)\n");
        return 1;
    }

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k, cols = kT;
        const int groups_per_row = k / 64;
        const std::size_t groups = static_cast<std::size_t>(rows) * groups_per_row;
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        const double matrix_mb = weight_bytes(rows, k) / 1e6;
        void* x = nullptr; void* o = nullptr; void* partial = nullptr; void* sink = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
        cudaMalloc(&partial, 8ULL * rows * cols * sizeof(float));
        cudaMalloc(&sink, static_cast<std::size_t>(8) * rows);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* op = static_cast<__nv_bfloat16*>(o);

        std::vector<void*> wbufs(kNBuf, nullptr);
        std::vector<CUtensorMap> maps(kNBuf);
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        for (int b = 0; b < kNBuf; ++b) {
            if (cudaMalloc(&wbufs[b], wsize) != cudaSuccess) {
                std::printf("OOM weight buffer %d/%d (allocator is the gate)\n", b, kNBuf);
                return 1;
            }
            fill_weights(codes, scales, rng);
            cudaMemcpy(wbufs[b], codes.data(), codes.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(static_cast<std::uint8_t*>(wbufs[b]) + codes.size(), scales.data(),
                       scales.size() * 2, cudaMemcpyHostToDevice);
            maps[b] = detail::q3_wide_make_codes_tma_map(
                static_cast<const std::uint8_t*>(wbufs[b]), rows, groups_per_row,
                "encode codes TMA (rates)");
        }
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        std::printf("RATECFG rows=%d k=%d T=%d (%s): %d matrices x %.1f MB = %.2f GB "
                    "(%.0fx L2)\n",
                    rows, k, kT, sh.tag, kNBuf, matrix_mb, ws_gb,
                    kNBuf * weight_bytes(rows, k) / static_cast<double>(prop.l2CacheSize));

        auto launch_cpa = [&](int b) {
            const auto* w = static_cast<const std::uint8_t*>(wbufs[b]);
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 4>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp, w,
                    reinterpret_cast<const std::uint16_t*>(w + groups * 24),
                    static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<4>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), op, rows, cols);
        };
        auto launch_tma = [&](int b) {
            const auto* w = static_cast<const std::uint8_t*>(wbufs[b]);
            detail::q3_wide_ctasksplit_tma_kernel<WideCGPRMT, 4, false>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp,
                    reinterpret_cast<const std::uint16_t*>(w + groups * 24),
                    static_cast<float*>(partial), static_cast<std::uint8_t*>(sink),
                    maps[b], rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<4>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), op, rows, cols);
        };
        auto launch_tma_consume = [&](int b) {
            const auto* w = static_cast<const std::uint8_t*>(wbufs[b]);
            detail::q3_wide_ctasksplit_tma_kernel<WideCGPRMT, 4, true>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp, reinterpret_cast<const std::uint16_t*>(w + groups * 24),
                    static_cast<float*>(partial),
                    static_cast<std::uint8_t*>(sink), maps[b], rows, k, cols, k);
        };
        auto launch_cpa8 = [&](int b) {
            const auto* w = static_cast<const std::uint8_t*>(wbufs[b]);
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 8>
                <<<dim3(rows / 64, 8), WideCGPRMT::kThreads>>>(
                    xp, w, reinterpret_cast<const std::uint16_t*>(w + groups * 24),
                    static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<8>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), op, rows, cols);
        };
        auto launch_tma8 = [&](int b) {
            const auto* w = static_cast<const std::uint8_t*>(wbufs[b]);
            detail::q3_wide_ctasksplit_tma_kernel<WideCGPRMT, 8, false>
                <<<dim3(rows / 64, 8), WideCGPRMT::kThreads>>>(
                    xp, reinterpret_cast<const std::uint16_t*>(w + groups * 24),
                    static_cast<float*>(partial), static_cast<std::uint8_t*>(sink),
                    maps[b], rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<8>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), op, rows, cols);
        };

        auto cycle = [&](auto& launch) {
            for (int i = 0; i < 2; ++i) {
                for (int b = 0; b < kNBuf; ++b) { launch(b); }
            }
            cudaDeviceSynchronize();
            if (cudaGetLastError() != cudaSuccess) {
                std::printf("RED rate-leg launch error %s\n",
                            cudaGetErrorString(cudaGetLastError()));
                std::exit(1);
            }
            cudaEvent_t beg, end;
            cudaEventCreate(&beg);
            cudaEventCreate(&end);
            cudaEventRecord(beg);
            for (int b = 0; b < kNBuf; ++b) { launch(b); }
            cudaEventRecord(end);
            cudaEventSynchronize(end);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, beg, end);
            cudaEventDestroy(beg);
            cudaEventDestroy(end);
            return ms;
        };
        auto bench_arm = [&](auto& launch) {
            std::vector<double> gbs(kRateReps);
            for (int rep = 0; rep < kRateReps; ++rep) {
                gbs[rep] = ws_gb / (cycle(launch) / 1e3);
            }
            return gbs;
        };
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        auto best = [](const std::vector<double>& v) {
            return *std::max_element(v.begin(), v.end());
        };
        auto print_arm = [&](const char* name, const std::vector<double>& gbs) {
            std::printf("REPS rows=%d k=%d %s GB/s =", rows, k, name);
            for (double v : gbs) { std::printf(" %.1f", v); }
            std::printf(" | median=%.1f best=%.1f\n", med(gbs), best(gbs));
            return med(gbs);
        };

        const double m_cpa = print_arm("CPA  ", bench_arm(launch_cpa));
        const double m_tma = print_arm("TMA  ", bench_arm(launch_tma));
        const double m_con = print_arm("TMACO", bench_arm(launch_tma_consume));
        const double ratio = m_tma / m_cpa;
        const bool is_gate = (rows == 5120 && k == 17408);
        const char* verdict = !is_gate ? "secondary"
                              : (ratio >= 1.08 ? "GO" : (ratio <= 1.03 ? "DEAD" : "BAND"));
        if (k % 1024 == 0) {
            const double m_cpa8 = print_arm("CPA8 ", bench_arm(launch_cpa8));
            const double m_tma8 = print_arm("TMA8 ", bench_arm(launch_tma8));
            const double ratio8 = m_tma8 / m_cpa8;
            std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=%d: CPASYNC4=%.1f | "
                        "TMA4=%.1f (ratio %.4f %s) | TMA-CONSUME=%.1f | CPASYNC8=%.1f | "
                        "TMA8=%.1f (vs CPA8 %.4f; vs CPA4 %.4f)\n",
                        rows, k, kT, sh.tag, kNBuf, kRateReps, m_cpa, m_tma, ratio,
                        verdict, m_con, m_cpa8, m_tma8, ratio8, m_tma8 / m_cpa);
            std::printf("RESULT8 rows=%d k=%d: KSC-best(composition TMA8/KSC8)=%.4f "
                        "(GO>=1.08 vs same-KS, DEAD<=1.03) | TMA8-vs-KSC4=%.4f\n",
                        rows, k, ratio8, m_tma8 / m_cpa);
        } else {
            std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=%d: CPASYNC=%.1f | "
                        "TMA=%.1f (ratio %.4f %s) | TMA-CONSUME=%.1f (cpasync-arm ref) | "
                        "KS8 arms INADMISSIBLE (k%%1024!=0)\n",
                        rows, k, kT, sh.tag, kNBuf, kRateReps, m_cpa, m_tma, ratio,
                        verdict, m_con);
        }
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o); cudaFree(partial); cudaFree(sink);
        std::fflush(stdout);
    }

    std::printf("DONE bench_q3cg_wide_tma (anchor next: hbm_bandwidth_probe "
                "--peak-gbps 448, same GPU window)\n");
    return 0;
    } catch (const std::exception& e) {
        std::printf("DEAD-BY-CONSTRUCTION: TMA map/launch failed: %s\n", e.what());
        return 2;
    }
}
