#include "ops/linear/q4/q4_rowsplit_gemm_simt.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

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
namespace opsns  = starlight::ops;

using SimtSchedule = detail::Q4RowSplitSimtGemmSchedule<8, 4, 16, 3, opsns::Cache::ca, 1>;
using ServeGeometry = detail::Q4SmallTMmaServeGeometry<5120>;

constexpr int kGroupK     = 64;
constexpr int kCodeBytes  = 32;
constexpr int kScaleBytes = 2;

struct Shape { int rows; int k; int t; int nbuf; const char* tag; };
constexpr Shape kNumShapes[] = {
    {17408, 5120, 4, 100, "served gate_up TP2"},
    {2048, 5120, 4, 100, "served attn qk TP2"},
    {2048, 5120, 2, 0, "band edge T=2"},
    {2048, 5120, 3, 0, "band edge T=3 (predicated)"},
};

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
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 2) != 0) {
            if (diffs == 0) { first = i; }
            ++diffs;
        }
    }
    return diffs;
}

double max_rel_delta(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                     std::size_t& argmax) {
    double worst = 0.0;
    argmax = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = __bfloat162float(a[i]);
        const double vb = __bfloat162float(b[i]);
        const double e  = std::fabs(va - vb) / std::max(1.0, std::fabs(vb));
        if (e > worst) { worst = e; argmax = i; }
    }
    return worst;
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

}

int main(int argc, char** argv) {
    const int device = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (cudaSetDevice(device) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    std::printf("DEV %d %s SMs=%d L2=%.1f MiB\n", device, prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20));
    std::printf("ARMS SIMT=Q4RowSplitSimtGemmSchedule<8,4,16,3,ca,1> (served r8_c4) | "
                "MMA=q4_small_t_mma_kernel<ServeGeometry<5120>,8,T> (serve swap)\n");
    std::fflush(stdout);

    std::mt19937 rng(271828u);

    for (Shape sh : kNumShapes) {
        const int rows = sh.rows, k = sh.k, t = sh.t;
        if (rows % 16 != 0 || k % 512 != 0) {
            std::printf("RED shape rows=%d k=%d violates the small-t laws (16|rows, 512|k)\n",
                        rows, k);
            return 1;
        }
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
        std::vector<std::uint8_t> codes(groups * kCodeBytes);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
        fill_x(xh, rng);

        void* w = nullptr; void* x = nullptr;
        void* oa = nullptr; void* ob = nullptr;
        if (cudaMalloc(&w, plane_bytes(rows, k) + 256) != cudaSuccess) { std::printf("OOM w\n"); return 1; }
        if (cudaMalloc(&x, xh.size() * 2) != cudaSuccess) { std::printf("OOM x\n"); return 1; }
        if (cudaMalloc(&oa, static_cast<std::size_t>(rows) * t * 2) != cudaSuccess ||
            cudaMalloc(&ob, static_cast<std::size_t>(rows) * t * 2) != cudaSuccess) {
            std::printf("OOM o\n"); return 1;
        }
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(oa, 0xEE, static_cast<std::size_t>(rows) * t * 2);
        cudaMemset(ob, 0xDD, static_cast<std::size_t>(rows) * t * 2);

        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = static_cast<const std::uint8_t*>(w) + codes.size();
        auto* oa_p = static_cast<__nv_bfloat16*>(oa);
        auto* ob_p = static_cast<__nv_bfloat16*>(ob);

        {
            const bool full = (rows % SimtSchedule::kRowsPerCta) == 0 &&
                              ((k / kGroupK) % SimtSchedule::kGroupsPerStage) == 0 &&
                              (t % SimtSchedule::kColsPerTile) == 0;
            const dim3 grid(static_cast<unsigned>((rows + SimtSchedule::kRowsPerCta - 1) /
                                                  SimtSchedule::kRowsPerCta),
                            static_cast<unsigned>((t + SimtSchedule::kColsPerTile - 1) /
                                                  SimtSchedule::kColsPerTile), 1u);
            if (full) {
                detail::q4_rowsplit_gemm_simt_kernel<SimtSchedule, true>
                    <<<grid, SimtSchedule::kThreads, 0, 0>>>(xp, cp, sp, oa_p, nullptr, rows, 0,
                                                             rows, k, t, k);
            } else {
                detail::q4_rowsplit_gemm_simt_kernel<SimtSchedule, false>
                    <<<grid, SimtSchedule::kThreads, 0, 0>>>(xp, cp, sp, oa_p, nullptr, rows, 0,
                                                             rows, k, t, k);
            }
        }
        {
            const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{ob_p, static_cast<std::int64_t>(rows)};
            const int blocks = rows / detail::Q4DraftSmallTSchedule::kRowsPerCta;
            switch (t) {
            case 2: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 2>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            case 3: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 3>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            case 4: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 4>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            case 5: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 5>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            case 6: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 6>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            case 7: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 7>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            case 8: detail::q4_small_t_mma_kernel<ServeGeometry, 8, 8>
                        <<<blocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
                        xp, cp, sp, ob_p, ep); break;
            default: std::printf("RED T=%d outside the band\n", t); return 1;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d T=%d: launch/run error (misalign?): %s\n", rows, k, t,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("LAUNCH rows=%d k=%d T=%d: both arms ran clean (no cudaErrorMisalignedAddress)\n",
                    rows, k, t);

        std::vector<__nv_bfloat16> o0(static_cast<std::size_t>(rows) * t);
        std::vector<__nv_bfloat16> o1(o0.size());
        cudaMemcpy(o0.data(), oa, o0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), ob, o1.size() * 2, cudaMemcpyDeviceToHost);

        const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
        std::size_t zeros = 0;
        for (const auto& v : o0) { if (std::memcmp(&v, &zero_bf16, 2) == 0) { ++zeros; } }
        std::size_t zero_codes = 0;
        for (std::uint8_t b : codes) { zero_codes += (b == 0) ? 1 : 0; }
        const double zf = static_cast<double>(zeros) / o0.size();
        std::printf("WITNESS rows=%d k=%d T=%d: zero-outputs=%zu/%zu (%.4f) zero-code-bytes=%.4f\n",
                    rows, k, t, zeros, o0.size(), zf,
                    static_cast<double>(zero_codes) / codes.size());
        if (zf > 0.05 || zero_codes == codes.size()) {
            std::printf("RED rows=%d k=%d T=%d: nonzero-witness FAILED — blind cell\n", rows, k, t);
            ++g_red;
        }

        std::size_t first = 0;
        const long long d_cross = bitdiff(o0, o1, first);
        std::size_t argdelta = 0;
        const double maxdelta = max_rel_delta(o0, o1, argdelta);
        std::printf("DIVERGE rows=%d k=%d T=%d: simt-vs-mma bit-diffs=%lld/%zu (%.3f%%) "
                    "max-rel-delta=%.5f at c=%d r=%d — ORACLE-CLASS SWAP, not bit-exact\n",
                    rows, k, t, d_cross, o0.size(),
                    100.0 * static_cast<double>(d_cross) / static_cast<double>(o0.size()),
                    maxdelta, static_cast<int>(argdelta / static_cast<std::size_t>(rows)),
                    static_cast<int>(argdelta % static_cast<std::size_t>(rows)));

        {
            std::size_t arg0 = 0, arg1 = 0;
            const double e0 = oracle_max_rel_err(codes, scales, xh, o0, rows, k, t, arg0);
            const double e1 = oracle_max_rel_err(codes, scales, xh, o1, rows, k, t, arg1);
            const bool ok = (e0 < 0.02) && (e1 < 0.02);
            std::printf("ORACLE rows=%d k=%d T=%d: worst fp64 rel err SIMT=%.5f MMA=%.5f %s\n",
                        rows, k, t, e0, e1, ok ? "GREEN (bf16 class)" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(w); cudaFree(x); cudaFree(oa); cudaFree(ob);
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — rates suppressed (numerics are the first verdict)\n");
        return 1;
    }

    for (const Shape sh : {Shape{17408, 5120, 4, 100, "served gate_up TP2"},
                           Shape{2048, 5120, 4, 100, "served attn qk TP2"}}) {
        const int rows = sh.rows, k = sh.k, t = sh.t;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
        const std::size_t wsize = groups * kCodeBytes + groups * kScaleBytes + 256;
        const int nbuf = sh.nbuf;
        void* x = nullptr; void* o = nullptr;
        if (cudaMalloc(&x, static_cast<std::size_t>(k) * t * 2) != cudaSuccess) { return 1; }
        if (cudaMalloc(&o, static_cast<std::size_t>(rows) * t * 2) != cudaSuccess) { return 1; }
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
        fill_x(xh, rng);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* op = static_cast<__nv_bfloat16*>(o);

        std::vector<void*> wbufs(nbuf, nullptr);
        std::vector<std::uint8_t> codes(groups * kCodeBytes);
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
        const double ws_gb = nbuf * static_cast<double>(plane_bytes(rows, k)) / 1e9;
        std::printf("RATECFG rows=%d k=%d T=%d (%s): %d matrices = %.2f GB working set\n",
                    rows, k, t, sh.tag, nbuf, ws_gb);
        const dim3 grid(static_cast<unsigned>(rows / SimtSchedule::kRowsPerCta),
                        static_cast<unsigned>(t / SimtSchedule::kColsPerTile), 1u);
        const int mblocks = rows / detail::Q4DraftSmallTSchedule::kRowsPerCta;
        auto launch = [&](int arm, void* w) {
            const auto* c = static_cast<const std::uint8_t*>(w);
            const auto* s = c + groups * kCodeBytes;
            if (arm == 0) {
                detail::q4_rowsplit_gemm_simt_kernel<SimtSchedule, true>
                    <<<grid, SimtSchedule::kThreads, 0, 0>>>(xp, c, s, op, nullptr, rows, 0,
                                                             rows, k, t, k);
            } else {
                const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{op, static_cast<std::int64_t>(rows)};
                detail::q4_small_t_mma_kernel<ServeGeometry, 8, 4>
                    <<<mblocks, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(xp, c, s, op, ep);
            }
        };
        auto cycle = [&](int arm) {
            return steady_ms([&] {
                for (int b = 0; b < nbuf; ++b) { launch(arm, wbufs[b]); }
            }, 1);
        };
        cycle(0); cycle(1);
        cudaDeviceSynchronize();
        std::vector<double> gbs[2];
        for (int rep = 0; rep < 6; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                gbs[arm].push_back(ws_gb / (cycle(arm) / 1e3));
            }
        }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double m0 = med(gbs[0]), m1 = med(gbs[1]);
        std::printf("RESULT rows=%d k=%d T=%d (%s) nbuf=%d reps=6: SIMT median=%.1f | MMA "
                    "median=%.1f GB/s | MMA/SIMT=%.4f\n",
                    rows, k, t, sh.tag, nbuf, m0, m1, m1 / m0);
        std::fflush(stdout);
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o);
    }

    std::printf("DONE bench_q4_smallt_swap (oracle-class swap; serve cell is the decider)\n");
    return g_red != 0 ? 1 : 0;
}
