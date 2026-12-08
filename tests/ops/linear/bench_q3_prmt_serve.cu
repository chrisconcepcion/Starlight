#include "ops/linear/q3/q3_prmt_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_pair_ksplit.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

using WideFIX    = detail::Q3MmaR64C32S2W4;
using WideCG     = detail::Q3MmaR64C32S2W4CG;
using WideCGPRMT = detail::Q3MmaR64C32S2W4CGPRMT;
using KFix       = detail::Q3PairKSplitSchedule;
using KCG        = detail::Q3PairKSplitScheduleCG;
using KCGPRMT    = detail::Q3PairKSplitScheduleCGPRMT;

static_assert(!WideFIX::kPairCodesStage && WideCGPRMT::kPairCodesStage,
              "fixture stays the ca arm; the composed arm carries the cg seam");
static_assert(KCGPRMT::kPairCodesStage && KCGPRMT::kSharedBytes == KCG::kSharedBytes,
              "the composed ksplit arm must not move the staging budget");
static_assert(WideCGPRMT::kSharedBytes == WideCG::kSharedBytes,
              "the atom swap must not move the cg arm's staging budget (occupancy isolated)");

struct Shape { int rows; int k; int nbuf; const char* tag; };
constexpr Shape kShapes[] = {
    {5120, 17408, 100, "wide gate mlp/down"},
    {2048, 5120, 300, "ksplit served n=2048"},
    {3072, 5120, 300, "ksplit served n=3072"},
};
constexpr int kT = 4;
constexpr int kRateReps = 4;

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

void fill_x(std::vector<__nv_bfloat16>& xh, std::mt19937& rng) {
    for (auto& v : xh) {
        v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
    }
}

template <class Call>
float steady_ms(const Call& call, int iters) {
    for (int i = 0; i < 3; ++i) { call(); }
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

long long bitdiff(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                  std::size_t& first) {
    long long diffs = 0;
    first = a.size();
    for (std::size_t i = 0; i < a.size() && diffs < 200; ++i) {
        if (std::memcmp(&a[i], &b[i], 2) != 0) {
            if (diffs == 0) { first = i; }
            ++diffs;
        }
    }
    return diffs;
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d L2=%.1f MiB\n", prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20));
    std::printf("ARMS wide: FIX=%s(smem=%d) CG=%s(smem=%d) CGPRMT=%s(smem=%d) | ksplit: "
                "KFIX(smem=%d) KCG(smem=%d) KCGPRMT(smem=%d) | T=%d reps=%d\n",
                "Q3MmaR64C32S2W4", WideFIX::kSharedBytes, "Q3MmaR64C32S2W4CG",
                WideCG::kSharedBytes, "Q3MmaR64C32S2W4CGPRMT", WideCGPRMT::kSharedBytes,
                KFix::kSharedBytes, KCG::kSharedBytes, KCGPRMT::kSharedBytes, kT, kRateReps);
    std::fflush(stdout);

    std::mt19937 rng(271828u);

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k;
        if (rows % 64 != 0 || k % 256 != 0) {
            std::printf("RED shape rows=%d k=%d violates the plane laws (64|rows, 256|k)\n",
                        rows, k);
            return 1;
        }
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
        fill_x(xh, rng);

        void* w = nullptr; void* x = nullptr;
        void* oa = nullptr; void* ob = nullptr; void* oc = nullptr;
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        if (cudaMalloc(&w, wsize) != cudaSuccess) { std::printf("OOM w\n"); return 1; }
        if (cudaMalloc(&x, xh.size() * 2) != cudaSuccess) { std::printf("OOM x\n"); return 1; }
        if (cudaMalloc(&oa, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess ||
            cudaMalloc(&ob, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess ||
            cudaMalloc(&oc, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) {
            std::printf("OOM o\n"); return 1;
        }
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(oa, 0xEE, static_cast<std::size_t>(rows) * kT * 2);
        cudaMemset(ob, 0xDD, static_cast<std::size_t>(rows) * kT * 2);
        cudaMemset(oc, 0xCC, static_cast<std::size_t>(rows) * kT * 2);

        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(w) + codes.size());
        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);
        auto* oa_p = static_cast<__nv_bfloat16*>(oa);
        auto* ob_p = static_cast<__nv_bfloat16*>(ob);
        auto* oc_p = static_cast<__nv_bfloat16*>(oc);

        const bool wide = (k == 17408);
        auto run = [&](int arm, __nv_bfloat16* out) {
            if (wide) {
                if (arm == 0) {
                    detail::q3_rowsplit_gemm_mma_kernel<WideFIX, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideFIX::kThreads, 0, 0>>>(xp, cp, sp, nullptr, out, rows, k,
                                                            kT, k);
                } else if (arm == 1) {
                    detail::q3_rowsplit_gemm_mma_kernel<WideCG, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideCG::kThreads, 0, 0>>>(xp, cp, sp, nullptr, out, rows, k,
                                                           kT, k);
                } else {
                    detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideCGPRMT::kThreads, 0, 0>>>(xp, cp, sp, nullptr, out, rows,
                                                               k, kT, k);
                }
            } else {
                if (arm == 0) {
                    detail::q3_rowsplit_gemm_pair_ksplit_kernel<KFix>
                        <<<grid, KFix::kThreads, 0, 0>>>(xp, cp, sp, out, rows, k, kT, k);
                } else if (arm == 1) {
                    detail::q3_rowsplit_gemm_pair_ksplit_kernel<KCG>
                        <<<grid, KCG::kThreads, 0, 0>>>(xp, cp, sp, out, rows, k, kT, k);
                } else {
                    detail::q3_rowsplit_gemm_pair_ksplit_kernel<KCGPRMT>
                        <<<grid, KCGPRMT::kThreads, 0, 0>>>(xp, cp, sp, out, rows, k, kT, k);
                }
            }
        };

        for (int arm = 0; arm < 3; ++arm) {
            __nv_bfloat16* bufs[3] = {oa_p, ob_p, oc_p};
            run(arm, bufs[arm]);
            if (cudaDeviceSynchronize() != cudaSuccess ||
                cudaGetLastError() != cudaSuccess) {
                std::printf("RED rows=%d k=%d: arm %d launch/run error (misalign?): %s\n", rows,
                            k, arm, cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
        }
        std::printf("LAUNCH rows=%d k=%d: all 3 arms ran clean (no cudaErrorMisalignedAddress)\n",
                    rows, k);

        std::vector<__nv_bfloat16> o0(static_cast<std::size_t>(rows) * kT);
        std::vector<__nv_bfloat16> o1(o0.size());
        std::vector<__nv_bfloat16> o2(o0.size());
        cudaMemcpy(o0.data(), oa, o0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), ob, o1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), oc, o2.size() * 2, cudaMemcpyDeviceToHost);

        const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
        std::size_t zeros = 0;
        for (const auto& v : o0) { if (std::memcmp(&v, &zero_bf16, 2) == 0) { ++zeros; } }
        std::size_t zero_codes = 0;
        for (std::uint8_t b : codes) { zero_codes += (b == 0) ? 1 : 0; }
        const double zf = static_cast<double>(zeros) / o0.size();
        std::printf("WITNESS rows=%d k=%d: zero-outputs=%zu/%zu (%.4f) zero-code-bytes=%.4f\n",
                    rows, k, zeros, o0.size(), zf,
                    static_cast<double>(zero_codes) / codes.size());
        if (zf > 0.05 || zero_codes == codes.size()) {
            std::printf("RED rows=%d k=%d: nonzero-witness FAILED — blind cell\n", rows, k);
            ++g_red;
        }

        std::size_t first = 0;
        const long long d_fix = bitdiff(o0, o2, first);
        if (d_fix > 0) {
            std::printf("RED rows=%d k=%d: FIX-vs-CGPRMT bit-diffs=%lld first at r=%d c=%d\n",
                        rows, k, d_fix, static_cast<int>(first % o0.size() % static_cast<std::size_t>(rows)),
                        static_cast<int>(first / static_cast<std::size_t>(rows)));
            ++g_red;
        } else {
            std::printf("GOLDEN rows=%d k=%d T=%d: FIX-vs-CGPRMT outputs BIT-EXACT (%zu outputs)"
                        " [composed cg+prmt == fixture]\n",
                        rows, k, kT, o0.size());
        }
        const long long d_cg = bitdiff(o1, o2, first);
        if (d_cg > 0) {
            std::printf("RED rows=%d k=%d: CG-vs-CGPRMT bit-diffs=%lld\n", rows, k, d_cg);
            ++g_red;
        } else {
            std::printf("GOLDEN rows=%d k=%d T=%d: CG-vs-CGPRMT outputs BIT-EXACT (%zu outputs)"
                        " [atom isolated at cg]\n",
                        rows, k, kT, o1.size());
        }

        {
            double worst = 0.0;
            const std::size_t gpr = static_cast<std::size_t>(k) / 64;
            for (int s = 0; s < 8; ++s) {
                const int r = static_cast<int>(rng() % static_cast<unsigned>(rows));
                for (int c = 0; c < kT; ++c) {
                    double acc = 0.0;
                    for (std::size_t g = 0; g < gpr; ++g) {
                        const float scale = __half2float(__ushort_as_half(
                            scales[r * gpr + g]));
                        const std::uint8_t* cg =
                            codes.data() + (static_cast<std::size_t>(r) * gpr + g) * 24;
                        for (int i = 0; i < 64; ++i) {
                            acc += static_cast<double>(detail::q3_decode_one(cg, i, scale)) *
                                   static_cast<double>(xh[static_cast<std::size_t>(c) * k + g * 64 + i]);
                        }
                    }
                    const double denom = std::max(1.0, std::fabs(acc));
                    const double e = std::fabs(static_cast<double>(
                        __bfloat162float(o2[static_cast<std::size_t>(c) * rows + r])) - acc) / denom;
                    worst = std::max(worst, e);
                }
            }
            const bool ok = worst < 0.05;
            std::printf("ORACLE rows=%d k=%d: worst sampled fp64 rel err %.5f (vs CGPRMT) %s\n",
                        rows, k, worst, ok ? "GREEN" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(w); cudaFree(x); cudaFree(oa); cudaFree(ob); cudaFree(oc);
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — rates suppressed (numerics are the first verdict)\n");
        return 1;
    }

    for (Shape sh : {Shape{5120, 17408, 100, "wide gate"}, Shape{2048, 5120, 300, "ksplit 2048"}}) {
        const int rows = sh.rows, k = sh.k;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        const int nbuf = sh.nbuf;
        void* x = nullptr; void* o = nullptr;
        if (cudaMalloc(&x, static_cast<std::size_t>(k) * kT * 2) != cudaSuccess) { return 1; }
        if (cudaMalloc(&o, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) { return 1; }
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
        fill_x(xh, rng);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* op = static_cast<__nv_bfloat16*>(o);

        std::vector<void*> wbufs(nbuf, nullptr);
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        for (int b = 0; b < nbuf; ++b) {
            if (cudaMalloc(&wbufs[b], wsize) != cudaSuccess) {
                std::printf("OOM weight buffer %d/%d (allocator is the gate)\n", b, nbuf);
                return 1;
            }
            fill_weights(codes, scales, rng);
            cudaMemcpy(wbufs[b], codes.data(), codes.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(static_cast<std::uint8_t*>(wbufs[b]) + codes.size(), scales.data(),
                       scales.size() * 2, cudaMemcpyHostToDevice);
        }
        const double ws_gb = nbuf * weight_bytes(rows, k) / 1e9;
        std::printf("RATECFG rows=%d k=%d T=%d (%s): %d matrices = %.2f GB working set\n",
                    rows, k, kT, sh.tag, nbuf, ws_gb);
        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);
        const bool wide = (k == 17408);
        auto launch = [&](int arm, void* w) {
            const auto* c = static_cast<const std::uint8_t*>(w);
            const auto* s = reinterpret_cast<const std::uint16_t*>(c + codes.size());
            if (wide) {
                if (arm == 0) {
                    detail::q3_rowsplit_gemm_mma_kernel<WideFIX, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideFIX::kThreads, 0, 0>>>(xp, c, s, nullptr, op, rows, k, kT, k);
                } else if (arm == 1) {
                    detail::q3_rowsplit_gemm_mma_kernel<WideCG, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideCG::kThreads, 0, 0>>>(xp, c, s, nullptr, op, rows, k, kT, k);
                } else {
                    detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideCGPRMT::kThreads, 0, 0>>>(xp, c, s, nullptr, op, rows, k, kT, k);
                }
            } else {
                if (arm == 0) {
                    detail::q3_rowsplit_gemm_pair_ksplit_kernel<KFix>
                        <<<grid, KFix::kThreads, 0, 0>>>(xp, c, s, op, rows, k, kT, k);
                } else if (arm == 1) {
                    detail::q3_rowsplit_gemm_pair_ksplit_kernel<KCG>
                        <<<grid, KCG::kThreads, 0, 0>>>(xp, c, s, op, rows, k, kT, k);
                } else {
                    detail::q3_rowsplit_gemm_pair_ksplit_kernel<KCGPRMT>
                        <<<grid, KCGPRMT::kThreads, 0, 0>>>(xp, c, s, op, rows, k, kT, k);
                }
            }
        };
        auto cycle = [&](int arm) {
            return steady_ms([&] {
                for (int b = 0; b < nbuf; ++b) { launch(arm, wbufs[b]); }
            }, 1);
        };
        cycle(0); cycle(1); cycle(2);
        cudaDeviceSynchronize();
        std::vector<double> gbs[3];
        for (int rep = 0; rep < kRateReps; ++rep) {
            for (int arm = 0; arm < 3; ++arm) {
                gbs[arm].push_back(ws_gb / (cycle(arm) / 1e3));
            }
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double m0 = med(gbs[0]), m1 = med(gbs[1]), m2 = med(gbs[2]);
        std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=%d: FIX median=%.1f | CG "
                    "median=%.1f | CGPRMT median=%.1f GB/s | CGPRMT/CG=%.4f CGPRMT/FIX=%.4f\n",
                    rows, k, kT, sh.tag, nbuf, kRateReps, m0, m1, m2, m2 / m1, m2 / m0);
        std::fflush(stdout);
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o);
    }

    std::printf("DONE bench_q3_prmt_serve (composed cg+prmt cell; serve cell is the decider)\n");
    return g_red != 0 ? 1 : 0;
}
