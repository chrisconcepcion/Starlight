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

using PairC16CA = detail::Q3MmaR64C16S2W4;
using PairC16CG = detail::Q3RowSplitMmaGemmSchedule<
    64, 16, 16, 16, 2, 12, detail::Q3FragmentPipeline::PingPong, starlight::ops::Cache::cg,
    starlight::ops::Cache::cg, 24, detail::Q3MmaDecodeAtom, true>;
static_assert(!PairC16CA::kPairCodesStage, "OFF arm is the historical fixture (default OFF)");
static_assert(static_cast<int>(PairC16CG::kQuantCache) == static_cast<int>(starlight::ops::Cache::cg),
              "CG arm codes policy is cg (the hypothesis under test)");
static_assert(PairC16CG::kQuantCache != PairC16CA::kQuantCache,
              "the arms must differ in the codes cache policy (else nothing is measured)");
static_assert(PairC16CG::kSharedBytes <= 48 * 1024, "CG arm must fit the static 48 KiB budget");

struct Shape { int rows; int k; };
constexpr Shape kShapes[] = {{5120, 17408}, {17408, 5120}};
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

bool build_pair_plane_and_check(const std::vector<std::uint8_t>& codes,
                                const std::vector<std::uint16_t>& scales, int rows, int groups) {
    const int pairs = groups / 2;
    std::vector<std::uint8_t> codes48(codes.size());
    std::vector<std::uint16_t> scales4(scales.size());
    long long bad = 0;
    for (int r = 0; r < rows && bad < 200; ++r) {
        for (int p = 0; p < pairs && bad < 200; ++p) {
            const std::size_t dst = (static_cast<std::size_t>(r) * groups + p * 2) * 24;
            const std::size_t src = (static_cast<std::size_t>(r) * groups + p * 2) * 24;
            if (((static_cast<std::size_t>(r) * pairs + p) * 48) != dst) { ++bad; continue; }
            std::memcpy(&codes48[dst], &codes[src], 48);
            scales4[(static_cast<std::size_t>(r) * pairs + p) * 2 + 0] =
                scales[static_cast<std::size_t>(r) * groups + p * 2];
            scales4[(static_cast<std::size_t>(r) * pairs + p) * 2 + 1] =
                scales[static_cast<std::size_t>(r) * groups + p * 2 + 1];
        }
    }
    if (bad == 0) { bad = (std::memcmp(codes48.data(), codes.data(), codes.size()) != 0) ? 1 : 0; }
    if (bad == 0) {
        bad = (std::memcmp(scales4.data(), scales.data(),
                           scales.size() * sizeof(std::uint16_t)) != 0)
                  ? 1
                  : 0;
    }
    std::printf("PLANE rows=%d groups=%d: pair-plane bytes %s the 24 B/group plane "
                "(identity permutation witness)\n",
                rows, groups, bad == 0 ? "==" : "!=");
    return bad == 0;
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
    std::printf("DEV %s SMs=%d L2=%.1f MiB smem/block(static max)=%zu\n", prop.name,
                prop.multiProcessorCount, static_cast<double>(prop.l2CacheSize) / (1 << 20),
                prop.sharedMemPerBlockOptin);
    std::printf("ARMS CA=%s(qa=%d smem=%d) CG(pair,cg,smem=%d) shapes={5120x17408,17408x5120} "
                "T=%d NBUF=%d reps=%d\n",
                "Q3MmaR64C16S2W4", static_cast<int>(PairC16CA::kQuantCache),
                PairC16CA::kSharedBytes, PairC16CG::kSharedBytes, kT, kNBuf, kRateReps);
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

        if (!build_pair_plane_and_check(codes, scales, rows, k / 64)) { ++g_red; }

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

        detail::q3_rowsplit_gemm_mma_kernel<PairC16CA, false, detail::Q3MmaEpilogue::Store>
            <<<grid, PairC16CA::kThreads, 0, 0>>>(xp, cp, sp, nullptr,
                                                  static_cast<__nv_bfloat16*>(oa), rows, k, kT, k);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: CA arm launch/run error: %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        detail::q3_rowsplit_gemm_mma_kernel<PairC16CG, false, detail::Q3MmaEpilogue::Store>
            <<<grid, PairC16CG::kThreads, 0, 0>>>(xp, cp, sp, nullptr,
                                                  static_cast<__nv_bfloat16*>(ob), rows, k, kT, k);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: CG arm launch/run error (misalign?): %s\n", rows, k,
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
            std::printf("RED rows=%d k=%d: CA-vs-CG bit-diffs=%lld (>=200 -> ABORT) first at "
                        "row=%d col=%d ca=%f cg=%f\n",
                        rows, k, diffs, rr, cc, __bfloat162float(o1[first]),
                        __bfloat162float(o2[first]));
            ++g_red;
        } else {
            std::printf("GOLDEN rows=%d k=%d T=%d: CA-vs-CG outputs BIT-EXACT (%zu outputs)\n",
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
        const double l2_mult = kNBuf * weight_bytes(rows, k) /
                               static_cast<double>(prop.l2CacheSize);
        std::printf("RATECFG rows=%d k=%d T=%d: %d distinct matrices x %.1f MB = %.2f GB "
                    "working set (%.0fx L2)\n",
                    rows, k, kT, kNBuf, matrix_mb, ws_gb, l2_mult);

        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);
        auto launch_ca = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<PairC16CA, false, detail::Q3MmaEpilogue::Store>
                <<<grid, PairC16CA::kThreads, 0, 0>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + codes.size()),
                    nullptr, op, rows, k, kT, k);
        };
        auto launch_cg = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<PairC16CG, false, detail::Q3MmaEpilogue::Store>
                <<<grid, PairC16CG::kThreads, 0, 0>>>(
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

        cycle(launch_ca);
        cycle(launch_cg);
        cudaDeviceSynchronize();
        if (cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: rate-leg launch error %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }

        std::vector<float> ms_ca(kRateReps), ms_cg(kRateReps);
        for (int rep = 0; rep < kRateReps; ++rep) {
            ms_ca[rep] = cycle(launch_ca);
            ms_cg[rep] = cycle(launch_cg);
        }
        std::vector<double> gbs_ca(kRateReps), gbs_cg(kRateReps);
        for (int rep = 0; rep < kRateReps; ++rep) {
            gbs_ca[rep] = ws_gb / (ms_ca[rep] / 1e3);
            gbs_cg[rep] = ws_gb / (ms_cg[rep] / 1e3);
        }
        auto best = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double bca = best(gbs_ca), bcg = best(gbs_cg);
        const double mca = med(gbs_ca), mcg = med(gbs_cg);
        std::printf("REPS rows=%d k=%d: CA GB/s =", rows, k);
        for (double v : gbs_ca) { std::printf(" %.1f", v); }
        std::printf(" | CG GB/s =");
        for (double v : gbs_cg) { std::printf(" %.1f", v); }
        std::printf("\n");
        std::printf("RESULT rows=%d k=%d T=%d nbuf=%d reps=%d bytes/matrix=%.0fMB: "
                    "CA best=%.1f median=%.1f | CG best=%.1f median=%.1f GB/s | "
                    "ratio best=%.4f median=%.4f (GO>=1.08, KILL<=1.0)\n",
                    rows, k, kT, kNBuf, kRateReps, matrix_mb, bca, mca, bcg, mcg, bcg / bca,
                    mcg / mca);
        std::fflush(stdout);

        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x);
        cudaFree(o);
    }

    std::printf("DONE bench_q3_cg_fullkernel_ab (anchor next: hbm_bandwidth_probe "
                "--peak-gbps 448, same GPU window)\n");
    return 0;
}
