#include "ops/linear/q3/q3_wide_ksplit.cuh"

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
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d L2=%.1f MiB\n", prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20));
    std::printf("ARMS BASE=Q3MmaR64C32S2W4CGPRMT(smem %d, %d thr) KSC4/KSC8=<CGPRMT,KS> "
                "+ reduce<KS> | T=%d NBUF=%d reps=%d | gate: KSC8>=KSC4*1.05 @17408\n",
                WideCGPRMT::kSharedBytes, WideCGPRMT::kThreads, kT, kNBuf, kRateReps);
    std::fflush(stdout);

    std::mt19937 rng(314159u);

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k, cols = kT;
        if (k % 512 != 0) {
            std::printf("RED k=%d violates the split admission law (k %% 512)\n", k);
            return 1;
        }
        const bool ksc8_ok = (k % 1024 == 0);
        if (!ksc8_ok) {
            std::printf("ADMISSION rows=%d k=%d: KSC8 INADMISSIBLE (k %% 1024 = %d != 0, "
                        "tiles_per_split=%d odd breaks pair-aligned splits) — row banked "
                        "by construction, KSC8 skipped\n",
                        rows, k, k % 1024, k / 64 / 8);
        }
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        void* w = nullptr; void* x = nullptr;
        void* o[3] = {}; void* partial = nullptr;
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
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(w) + codes.size());

        auto launch_base = [&](void* out) {
            detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                detail::Q3MmaEpilogue::Store>
                <<<dim3(rows / 64), WideCGPRMT::kThreads>>>(
                    xp, cp, sp, nullptr, static_cast<__nv_bfloat16*>(out), rows, k, cols, k);
        };
        auto launch_ksc4 = [&](void* out) {
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 4>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp, cp, sp, static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<4>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), static_cast<__nv_bfloat16*>(out),
                    rows, cols);
        };
        auto launch_ksc8 = [&](void* out) {
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 8>
                <<<dim3(rows / 64, 8), WideCGPRMT::kThreads>>>(
                    xp, cp, sp, static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<8>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), static_cast<__nv_bfloat16*>(out),
                    rows, cols);
        };

        launch_base(o[0]);
        launch_ksc4(o[1]);
        if (ksc8_ok) { launch_ksc8(o[2]); }
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: launch/run error: %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("LAUNCH rows=%d k=%d: arms ran clean (BASE+KSC4%s; admission "
                    "k%%512==0%s)\n",
                    rows, k, ksc8_ok ? "+KSC8" : " (KSC8 inadmissible)",
                    ksc8_ok ? ", k%1024==0" : "");

        const int n_arms = ksc8_ok ? 3 : 2;
        std::vector<__nv_bfloat16> out[3];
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

        const char* names[3] = {"BASE", "KSC4", "KSC8"};
        for (int a = 1; a < n_arms; ++a) {
            long long diffs = 0;
            double max_abs = 0.0;
            for (std::size_t i = 0; i < out[0].size(); ++i) {
                if (std::memcmp(&out[0][i], &out[a][i], 2) != 0) {
                    ++diffs;
                    max_abs = std::max(max_abs, static_cast<double>(
                        std::fabs(__bfloat162float(out[0][i]) - __bfloat162float(out[a][i]))));
                }
            }
            std::printf("%s rows=%d k=%d: BASE-vs-%s bitdiffs=%lld/%zu (%.2f%% of outputs, "
                        "EXPECTED>0: fp32 add association) max_abs=%.4f\n",
                        diffs == 0 ? "NOTE" : "DIFF", rows, k, names[a], diffs, out[0].size(),
                        100.0 * static_cast<double>(diffs) / out[0].size(), max_abs);
        }
        if (ksc8_ok) {
            long long diffs = 0;
            for (std::size_t i = 0; i < out[0].size(); ++i) {
                if (std::memcmp(&out[1][i], &out[2][i], 2) != 0) { ++diffs; }
            }
            std::printf("DIFF rows=%d k=%d: KSC4-vs-KSC8 bitdiffs=%lld/%zu (%.2f%%, "
                        "association class, EXPECTED>0)\n",
                        rows, k, diffs, out[0].size(),
                        100.0 * static_cast<double>(diffs) / out[0].size());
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
                        rows, k, worst, names[worst_arm], ok ? "GREEN" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(w); cudaFree(x); cudaFree(partial);
        for (void* p : o) { cudaFree(p); }
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — rates suppressed (numerics are the first verdict)\n");
        return 1;
    }

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k, cols = kT;
        const bool ksc8_ok = (k % 1024 == 0);
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        const double matrix_mb = weight_bytes(rows, k) / 1e6;
        void* x = nullptr; void* o = nullptr; void* partial = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
        cudaMalloc(&partial, 8ULL * rows * cols * sizeof(float));
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* op = static_cast<__nv_bfloat16*>(o);

        std::vector<void*> wbufs(kNBuf, nullptr);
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
        }
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        std::printf("RATECFG rows=%d k=%d T=%d (%s): %d matrices x %.1f MB = %.2f GB "
                    "(%.0fx L2)\n",
                    rows, k, kT, sh.tag, kNBuf, matrix_mb, ws_gb,
                    kNBuf * weight_bytes(rows, k) / static_cast<double>(prop.l2CacheSize));

        auto launch_base = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                detail::Q3MmaEpilogue::Store>
                <<<dim3(rows / 64), WideCGPRMT::kThreads>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + groups * 24),
                    nullptr, op, rows, k, cols, k);
        };
        auto launch_ksc4 = [&](void* w) {
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 4>
                <<<dim3(rows / 64, 4), WideCGPRMT::kThreads>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + groups * 24),
                    static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<4>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), op, rows, cols);
        };
        auto launch_ksc8 = [&](void* w) {
            detail::q3_wide_ctasksplit_kernel<WideCGPRMT, 8>
                <<<dim3(rows / 64, 8), WideCGPRMT::kThreads>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + groups * 24),
                    static_cast<float*>(partial), rows, k, cols, k);
            detail::q3_wide_ctasksplit_reduce<8>
                <<<dim3((rows * cols + 255) / 256), 256>>>(
                    static_cast<const float*>(partial), op, rows, cols);
        };

        auto cycle = [&](auto& launch) {
            for (int i = 0; i < 2; ++i) {
                for (int b = 0; b < kNBuf; ++b) { launch(wbufs[b]); }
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
            for (int b = 0; b < kNBuf; ++b) { launch(wbufs[b]); }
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

        const double m_base = print_arm("BASE ", bench_arm(launch_base));
        const double m_ksc4 = print_arm("KSC4 ", bench_arm(launch_ksc4));
        double m_ksc8 = -1.0;
        if (ksc8_ok) { m_ksc8 = print_arm("KSC8 ", bench_arm(launch_ksc8)); }
        if (ksc8_ok) {
            const double ratio84 = m_ksc8 / m_ksc4;
            const bool is_gate = (rows == 5120 && k == 17408);
            const char* verdict = is_gate ? (ratio84 >= 1.05 ? "GO" : "PLATEAU")
                                          : "secondary";
            std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=%d: BASE=%.1f | "
                        "KSC4=%.1f (vs BASE %.4f) | KSC8=%.1f (vs KSC4 %.4f) %s\n",
                        rows, k, kT, sh.tag, kNBuf, kRateReps, m_base, m_ksc4,
                        m_ksc4 / m_base, m_ksc8, ratio84, verdict);
        } else {
            std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=%d: BASE=%.1f | "
                        "KSC4=%.1f (vs BASE %.4f) | KSC8=INADMISSIBLE (k%%1024!=0)\n",
                        rows, k, kT, sh.tag, kNBuf, kRateReps, m_base, m_ksc4,
                        m_ksc4 / m_base);
        }
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o); cudaFree(partial);
        std::fflush(stdout);
    }

    std::printf("DONE bench_q3cg_wide_ksc8 (anchor next: hbm_bandwidth_probe "
                "--peak-gbps 448, same GPU window)\n");
    return 0;
}
