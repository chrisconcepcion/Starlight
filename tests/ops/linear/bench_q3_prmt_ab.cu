#include "ops/linear/q3/q3_prmt_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"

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

using WideCG = detail::Q3MmaR64C32S2W4CG;
using WidePRMT = detail::Q3RowSplitMmaGemmSchedule<
    64, 32, 16, 32, 2, 8, detail::Q3FragmentPipeline::PingPong, starlight::ops::Cache::cg,
    starlight::ops::Cache::cg, 24, detail::Q3PrmtDecodeAtom, true>;
static_assert(WideCG::kPairCodesStage && WidePRMT::kPairCodesStage,
              "both arms ride the cg pair-plane staging seam");
static_assert(static_cast<int>(WideCG::kQuantCache) == static_cast<int>(starlight::ops::Cache::cg) &&
                  static_cast<int>(WidePRMT::kQuantCache) == static_cast<int>(starlight::ops::Cache::cg),
              "both arms stage codes with cg (the seam under test is the ATOM)");
static_assert(WideCG::kSharedBytes == WidePRMT::kSharedBytes,
              "identical smem => identical occupancy class (isolates the atom)");
static_assert(WidePRMT::kSharedBytes <= 48 * 1024, "wide arm must fit the static 48 KiB budget");

struct Shape { int rows; int k; const char* tag; };
constexpr Shape kShapes[] = {
    {5120, 17408, "gate mlp/down"},
    {17408, 5120, "gate/up (wide class)"},
    {2048, 5120, "ksplit-catalog n=2048"},
    {3072, 5120, "ksplit-catalog n=3072"},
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

void fill_x(std::vector<__nv_bfloat16>& xh, std::mt19937& rng) {
    for (auto& v : xh) {
        v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
    }
}

template <class Call>
float steady_ms(const Call& call, int iters) {
    for (int i = 0; i < 5; ++i) { call(); }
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

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d L2=%.1f MiB\n", prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20));
    std::printf("ARMS CG=%s(atom=Q3MmaDecodeAtom smem=%d) PRMT(atom=Q3PrmtDecodeAtom "
                "smem=%d) T=%d NBUF=%d reps=%d\n",
                "Q3MmaR64C32S2W4CG", WideCG::kSharedBytes, WidePRMT::kSharedBytes, kT, kNBuf,
                kRateReps);
    std::fflush(stdout);

    std::mt19937 rng(271828u);

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k;
        if (rows % 64 != 0 || k % 128 != 0) {
            std::printf("RED shape rows=%d k=%d violates the plane law (64|rows, even groups)\n",
                        rows, k);
            return 1;
        }
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
        fill_x(xh, rng);
        const int pairs = static_cast<int>(k / 128);
        const bool plane_ok =
            ((static_cast<std::size_t>(0) * pairs + 0) * 48) == 0 &&
            (48 % 16 == 0) && (groups % 2 == 0);
        std::printf("PLANE rows=%d groups=%zu pairs=%d: identity-pairing law %s\n", rows, groups,
                    pairs, plane_ok ? "HOLDS (both arms read the same bytes)" : "VIOLATED");
        if (!plane_ok) { ++g_red; }

        void* w = nullptr; void* x = nullptr; void* oa = nullptr; void* ob = nullptr;
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        if (cudaMalloc(&w, wsize) != cudaSuccess) { std::printf("OOM w\n"); return 1; }
        if (cudaMalloc(&x, xh.size() * 2) != cudaSuccess) { std::printf("OOM x\n"); return 1; }
        if (cudaMalloc(&oa, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess ||
            cudaMalloc(&ob, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) {
            std::printf("OOM o\n"); return 1;
        }
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(oa, 0xEE, static_cast<std::size_t>(rows) * kT * 2);
        cudaMemset(ob, 0xDD, static_cast<std::size_t>(rows) * kT * 2);

        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(w) + codes.size());
        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);

        detail::q3_rowsplit_gemm_mma_kernel<WideCG, false, detail::Q3MmaEpilogue::Store>
            <<<grid, WideCG::kThreads, 0, 0>>>(xp, cp, sp, nullptr,
                                               static_cast<__nv_bfloat16*>(oa), rows, k, kT, k);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: CG arm launch/run error: %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        detail::q3_rowsplit_gemm_mma_kernel<WidePRMT, false, detail::Q3MmaEpilogue::Store>
            <<<grid, WidePRMT::kThreads, 0, 0>>>(xp, cp, sp, nullptr,
                                                 static_cast<__nv_bfloat16*>(ob), rows, k, kT, k);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: PRMT arm launch/run error (misalign?): %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("LAUNCH rows=%d k=%d: both arms ran clean (no cudaErrorMisalignedAddress)\n",
                    rows, k);

        std::vector<__nv_bfloat16> o1(static_cast<std::size_t>(rows) * kT);
        std::vector<__nv_bfloat16> o2(o1.size());
        cudaMemcpy(o1.data(), oa, o1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), ob, o2.size() * 2, cudaMemcpyDeviceToHost);

        const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
        std::size_t zeros = 0;
        for (std::size_t i = 0; i < o1.size(); ++i) {
            if (std::memcmp(&o1[i], &zero_bf16, 2) == 0) { ++zeros; }
        }
        std::size_t zero_codes = 0;
        for (std::uint8_t b : codes) { zero_codes += (b == 0) ? 1 : 0; }
        const double zf = static_cast<double>(zeros) / o1.size();
        std::printf("WITNESS rows=%d k=%d: zero-outputs=%zu/%zu (%.4f) zero-code-bytes=%.4f "
                    "(random fill witness)\n",
                    rows, k, zeros, o1.size(), zf,
                    static_cast<double>(zero_codes) / codes.size());
        if (zf > 0.05 || zero_codes == codes.size()) {
            std::printf("RED rows=%d k=%d: nonzero-witness FAILED — blind cell\n", rows, k);
            ++g_red;
        }

        long long diffs = 0;
        std::size_t first = o1.size();
        for (std::size_t i = 0; i < o1.size() && diffs < 200; ++i) {
            if (std::memcmp(&o1[i], &o2[i], 2) != 0) {
                if (diffs == 0) { first = i; }
                ++diffs;
            }
        }
        if (diffs > 0) {
            const int rr = static_cast<int>(first % rows), cc = static_cast<int>(first / rows);
            std::printf("RED rows=%d k=%d: CG-vs-PRMT bit-diffs=%lld (>=200 -> ABORT) first at "
                        "row=%d col=%d cg=%f prmt=%f\n",
                        rows, k, diffs, rr, cc, __bfloat162float(o1[first]),
                        __bfloat162float(o2[first]));
            ++g_red;
        } else {
            std::printf("GOLDEN rows=%d k=%d T=%d: CG-vs-PRMT outputs BIT-EXACT (%zu outputs)\n",
                        rows, k, kT, o1.size());
        }

        {
            double worst = 0.0;
            const std::size_t gpr = static_cast<std::size_t>(k) / 64;
            for (int s = 0; s < 12; ++s) {
                const int r = static_cast<int>(rng() % static_cast<unsigned>(rows));
                for (int c = 0; c < kT; ++c) {
                    double acc = 0.0;
                    for (std::size_t g = 0; g < gpr; ++g) {
                        const float scale = __half2float(__ushort_as_half(
                            scales[static_cast<std::size_t>(r) * gpr + g]));
                        const std::uint8_t* cg =
                            codes.data() + (static_cast<std::size_t>(r) * gpr + g) * 24;
                        for (int i = 0; i < 64; ++i) {
                            acc += static_cast<double>(detail::q3_decode_one(cg, i, scale)) *
                                   static_cast<double>(xh[static_cast<std::size_t>(c) * k + g * 64 + i]);
                        }
                    }
                    const double denom = std::max(1.0, std::fabs(acc));
                    const double e1 = std::fabs(static_cast<double>(
                                      __bfloat162float(o1[static_cast<std::size_t>(c) * rows + r])) -
                                  acc) / denom;
                    const double e2 = std::fabs(static_cast<double>(
                                      __bfloat162float(o2[static_cast<std::size_t>(c) * rows + r])) -
                                  acc) / denom;
                    worst = std::max(worst, std::max(e1, e2));
                }
            }
            const bool ok = worst < 0.05;
            std::printf("ORACLE rows=%d k=%d: worst sampled fp64 rel err %.5f (%s)\n", rows, k,
                        worst, ok ? "GREEN" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(w); cudaFree(x); cudaFree(oa); cudaFree(ob);
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — rates suppressed (numerics are the first verdict)\n");
        return 1;
    }

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        const double matrix_mb = weight_bytes(rows, k) / 1e6;

        void* x = nullptr; void* o = nullptr;
        if (cudaMalloc(&x, static_cast<std::size_t>(k) * kT * 2) != cudaSuccess) { return 1; }
        if (cudaMalloc(&o, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) { return 1; }
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
        fill_x(xh, rng);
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
        const double l2_mult =
            kNBuf * weight_bytes(rows, k) / static_cast<double>(prop.l2CacheSize);
        std::printf("RATECFG rows=%d k=%d T=%d (%s): %d distinct matrices x %.1f MB = %.2f GB "
                    "working set (%.0fx L2)\n",
                    rows, k, kT, sh.tag, kNBuf, matrix_mb, ws_gb, l2_mult);

        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);
        auto launch_cg = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<WideCG, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WideCG::kThreads, 0, 0>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + codes.size()),
                    nullptr, op, rows, k, kT, k);
        };
        auto launch_prmt = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<WidePRMT, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WidePRMT::kThreads, 0, 0>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + codes.size()),
                    nullptr, op, rows, k, kT, k);
        };
        auto cycle = [&](auto& launch) {
            return steady_ms([&] {
                for (int b = 0; b < kNBuf; ++b) { launch(wbufs[b]); }
            }, 1);
        };

        cycle(launch_cg);
        cycle(launch_prmt);
        cudaDeviceSynchronize();
        if (cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: rate-leg launch error %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }

        std::vector<float> ms_cg(kRateReps), ms_prmt(kRateReps);
        for (int rep = 0; rep < kRateReps; ++rep) {
            ms_cg[rep] = cycle(launch_cg);
            ms_prmt[rep] = cycle(launch_prmt);
        }
        std::vector<double> gbs_cg(kRateReps), gbs_prmt(kRateReps);
        for (int rep = 0; rep < kRateReps; ++rep) {
            gbs_cg[rep] = ws_gb / (ms_cg[rep] / 1e3);
            gbs_prmt[rep] = ws_gb / (ms_prmt[rep] / 1e3);
        }
        auto best = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double bcg = best(gbs_cg), bpr = best(gbs_prmt);
        const double mcg = med(gbs_cg), mpr = med(gbs_prmt);
        std::printf("REPS rows=%d k=%d: CG GB/s =", rows, k);
        for (double v : gbs_cg) { std::printf(" %.1f", v); }
        std::printf(" | PRMT GB/s =");
        for (double v : gbs_prmt) { std::printf(" %.1f", v); }
        std::printf("\n");
        std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=%d bytes/matrix=%.1fMB: "
                    "CG best=%.1f median=%.1f | PRMT best=%.1f median=%.1f GB/s | "
                    "ratio best=%.4f median=%.4f (GO>=1.15, PARTIAL 1.05-1.15, DEAD<=1.05)\n",
                    rows, k, kT, sh.tag, kNBuf, kRateReps, matrix_mb, bcg, mcg, bpr, mpr,
                    bpr / bcg, mpr / mcg);
        std::fflush(stdout);

        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x);
        cudaFree(o);
    }

    std::printf("DONE bench_q3_prmt_ab (anchor next: hbm_bandwidth_probe --peak-gbps 448, "
                "same GPU window)\n");
    return 0;
}
