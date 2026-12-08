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
#include <thread>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;

using WideCG = detail::Q3MmaR64C32S2W4CG;
using WideCGV2 = detail::Q3MmaR64C32S2W4CGV2;
static_assert(WideCG::kPairCodesStage && WideCGV2::kPairCodesStage,
              "both arms ride the served cg pair-staging grammar");
static_assert(WideCGV2::kSharedBytes == WideCG::kSharedBytes,
              "the A/B must not move the shared-memory budget");
static_assert(!WideCG::kPairCodesStage || WideCG::kPipelineStages == 2,
              "stage-3 widens S; stage 2 stays at the served S=2");

struct Shape { int rows; int k; };
constexpr Shape kShapes[] = {{5120, 17408}, {5120, 3072}, {5120, 8704}};
constexpr int kT = 4;
constexpr int kNBuf = 100;
constexpr int kRateReps = 6;

std::size_t groups_per_row(std::size_t k) { return k / 64; }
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

void convert_rows(const std::uint8_t* src, std::uint8_t* dst, int rows, int k, int row0,
                  int row1) {
    for (int r = row0; r < row1; ++r) {
        const std::size_t gpr = groups_per_row(static_cast<std::size_t>(k));
        for (std::size_t g = 0; g < gpr; ++g) {
            detail::q3_layout2_convert_group(src + (static_cast<std::size_t>(r) * gpr + g) * 24,
                                             dst + (static_cast<std::size_t>(r) * gpr + g) * 24);
        }
    }
}

void convert_weights_threaded(const std::uint8_t* src, std::uint8_t* dst, int rows, int k) {
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    const int chunks = static_cast<int>(std::min(hw, 16u));
    std::vector<std::thread> pool;
    for (int c = 0; c < chunks; ++c) {
        const int r0 = static_cast<int>(static_cast<std::int64_t>(rows) * c / chunks);
        const int r1 = static_cast<int>(static_cast<std::int64_t>(rows) * (c + 1) / chunks);
        pool.emplace_back(convert_rows, src, dst, rows, k, r0, r1);
    }
    for (auto& t : pool) { t.join(); }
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
    std::printf("STAGE2 ARMS BASE=Q3MmaR64C32S2W4CG(V1 atom,V1 payload qa=cg pair S=%d "
                "smem=%d) V2=Q3MmaR64C32S2W4CGV2(V2 atom,V2 payload smem=%d) T=%d NBUF=%d "
                "reps=%d GATE: V2>=BASE*1.10 @5120x17408\n",
                WideCG::kPipelineStages, WideCG::kSharedBytes, WideCGV2::kSharedBytes, kT,
                kNBuf, kRateReps);
    std::fflush(stdout);

    std::mt19937 rng(314159u);

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k;
        if (rows % 64 != 0 || k % 128 != 0) {
            std::printf("RED shape rows=%d k=%d violates the plane law (64|rows, even groups)\n",
                        rows, k);
            return 1;
        }
        const std::size_t gpr = groups_per_row(static_cast<std::size_t>(k));
        const std::size_t groups = static_cast<std::size_t>(rows) * gpr;
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);

        {
            std::vector<std::uint8_t> codes_v2(groups * 24);
            std::vector<std::uint8_t> codes_rt(groups * 24);
            convert_weights_threaded(codes.data(), codes_v2.data(), rows, k);
            for (std::size_t g = 0; g < groups; ++g) {
                detail::q3_layout2_unconvert_group(codes_v2.data() + g * 24,
                                                   codes_rt.data() + g * 24);
            }
            const bool rt_ok =
                std::memcmp(codes.data(), codes_rt.data(), groups * 24) == 0;
            std::size_t changed = 0;
            for (std::size_t i = 0; i < groups * 24; ++i) { changed += (codes_v2[i] != codes[i]); }
            std::printf("CONVERTER rows=%d k=%d: roundtrip %s, %zu/%zu payload bytes re-placed "
                        "(nonzero-witness for the conversion itself)\n",
                        rows, k, rt_ok ? "BYTE-EXACT" : "RED", changed, groups * 24);
            if (!rt_ok) { ++g_red; }
            if (changed == 0) {
                std::printf("RED rows=%d k=%d: conversion re-placed ZERO bytes — blind cell\n",
                            rows, k);
                ++g_red;
            }
        }

        std::vector<std::uint8_t> codes_v2(groups * 24);
        convert_weights_threaded(codes.data(), codes_v2.data(), rows, k);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
        fill_x(xh, rng);

        void* w1 = nullptr; void* w2 = nullptr; void* x = nullptr;
        void* oa = nullptr; void* ob = nullptr;
        const std::size_t wsize = groups * 24 + groups * 2;
        if (cudaMalloc(&w1, wsize) != cudaSuccess || cudaMalloc(&w2, wsize) != cudaSuccess) {
            std::printf("OOM w\n"); return 1;
        }
        if (cudaMalloc(&x, xh.size() * 2) != cudaSuccess) { std::printf("OOM x\n"); return 1; }
        if (cudaMalloc(&oa, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess ||
            cudaMalloc(&ob, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) {
            std::printf("OOM o\n"); return 1;
        }
        cudaMemcpy(w1, codes.data(), groups * 24, cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w1) + groups * 24, scales.data(),
                   groups * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(w2, codes_v2.data(), groups * 24, cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w2) + groups * 24, scales.data(),
                   groups * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(oa, 0xEE, static_cast<std::size_t>(rows) * kT * 2);
        cudaMemset(ob, 0xDD, static_cast<std::size_t>(rows) * kT * 2);

        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* oap = static_cast<__nv_bfloat16*>(oa);
        auto* obp = static_cast<__nv_bfloat16*>(ob);
        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);

        detail::q3_rowsplit_gemm_mma_kernel<WideCG, false, detail::Q3MmaEpilogue::Store>
            <<<grid, WideCG::kThreads, 0, 0>>>(
                xp, static_cast<const std::uint8_t*>(w1),
                reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(w1) +
                                                       groups * 24),
                nullptr, oap, rows, k, kT, k);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: BASE arm launch/run error: %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        detail::q3_rowsplit_gemm_mma_kernel<WideCGV2, false, detail::Q3MmaEpilogue::Store>
            <<<grid, WideCGV2::kThreads, 0, 0>>>(
                xp, static_cast<const std::uint8_t*>(w2),
                reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(w2) +
                                                       groups * 24),
                nullptr, obp, rows, k, kT, k);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: V2 arm launch/run error: %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("LAUNCH rows=%d k=%d: both arms ran clean (no misalign/runtime error)\n",
                    rows, k);

        std::vector<__nv_bfloat16> o1(static_cast<std::size_t>(rows) * kT);
        std::vector<__nv_bfloat16> o2(o1.size());
        cudaMemcpy(o1.data(), oa, o1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), ob, o2.size() * 2, cudaMemcpyDeviceToHost);

        const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
        for (int arm = 0; arm < 2; ++arm) {
            const auto& o = arm == 0 ? o1 : o2;
            std::size_t zeros = 0;
            for (const auto& v : o) {
                if (std::memcmp(&v, &zero_bf16, 2) == 0) { ++zeros; }
            }
            const double zf = static_cast<double>(zeros) / o.size();
            std::printf("WITNESS rows=%d k=%d arm=%s: zero-outputs=%zu/%zu (%.4f)\n", rows, k,
                        arm == 0 ? "BASE" : "V2", zeros, o.size(), zf);
            if (zf > 0.05) {
                std::printf("RED rows=%d k=%d: nonzero-witness FAILED (arm %s) — blind cell\n",
                            rows, k, arm == 0 ? "BASE" : "V2");
                ++g_red;
            }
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
            std::printf("RED rows=%d k=%d: BASE-vs-V2 bit-diffs=%lld (>=200 -> ABORT) first at "
                        "row=%d col=%d base=%f v2=%f\n",
                        rows, k, diffs, rr, cc, __bfloat162float(o1[first]),
                        __bfloat162float(o2[first]));
            ++g_red;
        } else {
            std::printf("GOLDEN rows=%d k=%d T=%d: BASE-vs-V2 outputs BIT-EXACT (%zu outputs, "
                        "V1 payload vs converted V2 payload)\n",
                        rows, k, kT, o1.size());
        }

        {
            double worst = 0.0;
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
                                   static_cast<double>(xh[static_cast<std::size_t>(c) * k +
                                                          g * 64 + i]);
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
            std::printf("ORACLE rows=%d k=%d: worst sampled fp64 rel err %.5f (%s, bf16 class "
                        "<0.05)\n", rows, k, worst, ok ? "GREEN" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(w1); cudaFree(w2); cudaFree(x); cudaFree(oa); cudaFree(ob);
        std::fflush(stdout);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED — rates suppressed (numerics are the first verdict)\n");
        return 1;
    }

    for (Shape sh : kShapes) {
        const int rows = sh.rows, k = sh.k;
        const std::size_t gpr = groups_per_row(static_cast<std::size_t>(k));
        const std::size_t groups = static_cast<std::size_t>(rows) * gpr;
        const std::size_t wsize = groups * 24 + groups * 2;
        const double matrix_mb = weight_bytes(rows, k) / 1e6;

        void* x = nullptr; void* o = nullptr;
        if (cudaMalloc(&x, static_cast<std::size_t>(k) * kT * 2) != cudaSuccess) { return 1; }
        if (cudaMalloc(&o, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) { return 1; }
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
        fill_x(xh, rng);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* op = static_cast<__nv_bfloat16*>(o);

        std::vector<void*> wbuf1(kNBuf, nullptr), wbuf2(kNBuf, nullptr);
        std::vector<std::uint8_t> codes(groups * 24), codes_v2(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        for (int b = 0; b < kNBuf; ++b) {
            if (cudaMalloc(&wbuf1[b], wsize) != cudaSuccess ||
                cudaMalloc(&wbuf2[b], wsize) != cudaSuccess) {
                std::printf("OOM weight buffer %d/%d (allocator is the gate)\n", b, kNBuf);
                return 1;
            }
            fill_weights(codes, scales, rng);
            convert_weights_threaded(codes.data(), codes_v2.data(), rows, k);
            cudaMemcpy(wbuf1[b], codes.data(), groups * 24, cudaMemcpyHostToDevice);
            cudaMemcpy(wbuf2[b], codes_v2.data(), groups * 24, cudaMemcpyHostToDevice);
            cudaMemcpy(static_cast<std::uint8_t*>(wbuf1[b]) + groups * 24, scales.data(),
                       groups * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(static_cast<std::uint8_t*>(wbuf2[b]) + groups * 24, scales.data(),
                       groups * 2, cudaMemcpyHostToDevice);
        }
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        const double l2_mult =
            kNBuf * weight_bytes(rows, k) / static_cast<double>(prop.l2CacheSize);
        std::printf("RATECFG rows=%d k=%d T=%d: %d distinct matrices x %.1f MB = %.2f GB per "
                    "arm working set (%.0fx L2), both arms same weights\n",
                    rows, k, kT, kNBuf, matrix_mb, ws_gb, l2_mult);

        const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);
        auto launch_base = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<WideCG, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WideCG::kThreads, 0, 0>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(w) +
                                                           groups * 24),
                    nullptr, op, rows, k, kT, k);
        };
        auto launch_v2 = [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<WideCGV2, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WideCGV2::kThreads, 0, 0>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(w) +
                                                           groups * 24),
                    nullptr, op, rows, k, kT, k);
        };
        auto cycle_base = [&] {
            return steady_ms([&] {
                for (int b = 0; b < kNBuf; ++b) { launch_base(wbuf1[b]); }
            }, 1);
        };
        auto cycle_v2 = [&] {
            return steady_ms([&] {
                for (int b = 0; b < kNBuf; ++b) { launch_v2(wbuf2[b]); }
            }, 1);
        };

        cycle_base();
        cycle_v2();
        cudaDeviceSynchronize();
        if (cudaGetLastError() != cudaSuccess) {
            std::printf("RED rows=%d k=%d: rate-leg launch error %s\n", rows, k,
                        cudaGetErrorString(cudaGetLastError()));
            return 1;
        }

        std::vector<float> ms_base(kRateReps), ms_v2(kRateReps);
        for (int rep = 0; rep < kRateReps; ++rep) {
            ms_base[rep] = cycle_base();
            ms_v2[rep] = cycle_v2();
        }
        std::vector<double> gbs_base(kRateReps), gbs_v2(kRateReps);
        for (int rep = 0; rep < kRateReps; ++rep) {
            gbs_base[rep] = ws_gb / (ms_base[rep] / 1e3);
            gbs_v2[rep] = ws_gb / (ms_v2[rep] / 1e3);
        }
        auto best = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double bb = best(gbs_base), bv = best(gbs_v2);
        const double mb = med(gbs_base), mv = med(gbs_v2);
        std::printf("REPS rows=%d k=%d: BASE GB/s =", rows, k);
        for (double v : gbs_base) { std::printf(" %.1f", v); }
        std::printf(" | V2 GB/s =");
        for (double v : gbs_v2) { std::printf(" %.1f", v); }
        std::printf("\n");
        std::printf("RESULT rows=%d k=%d T=%d nbuf=%d reps=%d bytes/matrix=%.0fMB: "
                    "BASE best=%.1f median=%.1f | V2 best=%.1f median=%.1f GB/s | "
                    "ratio best=%.4f median=%.4f (STAGE2 GO>=1.10 @5120x17408, else NO-GO; "
                    "serve anchor 102.6 GB/s class)\n",
                    rows, k, kT, kNBuf, kRateReps, matrix_mb, bb, mb, bv, mv, bv / bb, mv / mb);
        std::fflush(stdout);

        for (void* w : wbuf1) { cudaFree(w); }
        for (void* w : wbuf2) { cudaFree(w); }
        cudaFree(x);
        cudaFree(o);
    }

    std::printf("STAGE2 done — proceeding to STAGE 3 legs (deeper pipeline, same cell "
                "laws)\n");
    std::fflush(stdout);

    {
        using WideS3 = detail::Q3MmaR64C32S3W4CG;
        using WideS4 = detail::Q3MmaR64C32S4W4CG;
        static_assert(WideS3::kSharedBytes == 30464 && WideS4::kSharedBytes == 37888,
                      "stage-3 smem budget drift (S*BM*(48+4) + As + S*Bs re-derive)");
        std::printf("STAGE3 ARMS S2=Q3MmaR64C32S2W4CG(smem=%d) S3(smem=%d) S4(smem=%d) "
                    "GATE: S3orS4>=S2*1.05 @5120x17408\n",
                    WideCG::kSharedBytes, WideS3::kSharedBytes, WideS4::kSharedBytes);
        std::fflush(stdout);
        std::mt19937 rng3(271828u);
        for (Shape sh : kShapes) {
            const int rows = sh.rows, k = sh.k;
            const std::size_t gpr = groups_per_row(static_cast<std::size_t>(k));
            const std::size_t groups = static_cast<std::size_t>(rows) * gpr;
            std::vector<std::uint8_t> codes(groups * 24);
            std::vector<std::uint16_t> scales(groups);
            fill_weights(codes, scales, rng3);
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * kT);
            fill_x(xh, rng3);

            void* w = nullptr; void* x = nullptr;
            void* oa = nullptr; void* ob = nullptr; void* oc = nullptr;
            const std::size_t wsize = groups * 24 + groups * 2;
            if (cudaMalloc(&w, wsize) != cudaSuccess || cudaMalloc(&x, xh.size() * 2)) {
                std::printf("OOM w/x\n"); return 1;
            }
            if (cudaMalloc(&oa, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess ||
                cudaMalloc(&ob, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess ||
                cudaMalloc(&oc, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) {
                std::printf("OOM o\n"); return 1;
            }
            cudaMemcpy(w, codes.data(), groups * 24, cudaMemcpyHostToDevice);
            cudaMemcpy(static_cast<std::uint8_t*>(w) + groups * 24, scales.data(), groups * 2,
                       cudaMemcpyHostToDevice);
            cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
            const auto* xp = static_cast<const __nv_bfloat16*>(x);
            const auto* cp = static_cast<const std::uint8_t*>(w);
            const auto* sp = reinterpret_cast<const std::uint16_t*>(
                static_cast<const std::uint8_t*>(w) + groups * 24);
            const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);

            detail::q3_rowsplit_gemm_mma_kernel<WideCG, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WideCG::kThreads, 0, 0>>>(
                    xp, cp, sp, nullptr, static_cast<__nv_bfloat16*>(oa), rows, k, kT, k);
            cudaError_t e1 = cudaDeviceSynchronize();
            detail::q3_rowsplit_gemm_mma_kernel<WideS3, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WideS3::kThreads, 0, 0>>>(
                    xp, cp, sp, nullptr, static_cast<__nv_bfloat16*>(ob), rows, k, kT, k);
            cudaError_t e2 = cudaDeviceSynchronize();
            detail::q3_rowsplit_gemm_mma_kernel<WideS4, false, detail::Q3MmaEpilogue::Store>
                <<<grid, WideS4::kThreads, 0, 0>>>(
                    xp, cp, sp, nullptr, static_cast<__nv_bfloat16*>(oc), rows, k, kT, k);
            cudaError_t e3 = cudaDeviceSynchronize();
            if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess ||
                cudaGetLastError() != cudaSuccess) {
                std::printf("RED rows=%d k=%d: stage-3 arm launch/run error: %s\n", rows, k,
                            cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            std::printf("LAUNCH rows=%d k=%d: S2/S3/S4 ran clean (no misalign/runtime error)\n",
                        rows, k);

            std::vector<__nv_bfloat16> o2(oa ? static_cast<std::size_t>(rows) * kT : 0);
            std::vector<__nv_bfloat16> o3(o2.size()), o4(o2.size());
            cudaMemcpy(o2.data(), oa, o2.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(o3.data(), ob, o3.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(o4.data(), oc, o4.size() * 2, cudaMemcpyDeviceToHost);

            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
            for (int arm = 0; arm < 3; ++arm) {
                const auto& o = arm == 0 ? o2 : (arm == 1 ? o3 : o4);
                std::size_t zeros = 0;
                for (const auto& v : o) {
                    if (std::memcmp(&v, &zero_bf16, 2) == 0) { ++zeros; }
                }
                const double zf = static_cast<double>(zeros) / o.size();
                std::printf("WITNESS rows=%d k=%d arm=S%d: zero-outputs=%zu/%zu (%.4f)\n",
                            rows, k, arm + 2, zeros, o.size(), zf);
                if (zf > 0.05) {
                    std::printf("RED rows=%d k=%d: nonzero-witness FAILED (arm S%d)\n", rows, k,
                                arm + 2);
                    ++g_red;
                }
            }
            for (int pair = 0; pair < 2; ++pair) {
                const auto& oA = o2;
                const auto& oB = pair == 0 ? o3 : o4;
                long long diffs = 0;
                std::size_t first = oA.size();
                for (std::size_t i = 0; i < oA.size() && diffs < 200; ++i) {
                    if (std::memcmp(&oA[i], &oB[i], 2) != 0) {
                        if (diffs == 0) { first = i; }
                        ++diffs;
                    }
                }
                if (diffs > 0) {
                    std::printf("RED rows=%d k=%d: S2-vs-S%d bit-diffs=%lld first at %zu\n",
                                rows, k, pair + 3, diffs, first);
                    ++g_red;
                } else {
                    std::printf("GOLDEN rows=%d k=%d T=%d: S2-vs-S%d outputs BIT-EXACT (%zu "
                                "outputs)\n", rows, k, kT, pair + 3, oA.size());
                }
            }
            {
                double worst = 0.0;
                for (int s = 0; s < 12; ++s) {
                    const int r = static_cast<int>(rng3() % static_cast<unsigned>(rows));
                    for (int c = 0; c < kT; ++c) {
                        double acc = 0.0;
                        for (std::size_t g = 0; g < gpr; ++g) {
                            const float scale = __half2float(__ushort_as_half(
                                scales[static_cast<std::size_t>(r) * gpr + g]));
                            const std::uint8_t* cg =
                                codes.data() + (static_cast<std::size_t>(r) * gpr + g) * 24;
                            for (int i = 0; i < 64; ++i) {
                                acc +=
                                    static_cast<double>(detail::q3_decode_one(cg, i, scale)) *
                                    static_cast<double>(
                                        xh[static_cast<std::size_t>(c) * k + g * 64 + i]);
                            }
                        }
                        const double denom = std::max(1.0, std::fabs(acc));
                        worst = std::max(worst,
                                         std::fabs(static_cast<double>(__bfloat162float(
                                             o2[static_cast<std::size_t>(c) * rows + r])) -
                                                  acc) / denom);
                    }
                }
                const bool ok = worst < 0.05;
                std::printf("ORACLE rows=%d k=%d: worst sampled fp64 rel err %.5f (%s)\n", rows,
                            k, worst, ok ? "GREEN" : "RED");
                if (!ok) { ++g_red; }
            }
            cudaFree(w); cudaFree(x); cudaFree(oa); cudaFree(ob); cudaFree(oc);
            std::fflush(stdout);
        }
        if (g_red != 0) {
            std::printf("STAGE3 NUMERICS RED — stage-3 rates suppressed\n");
            return 1;
        }
    }

    {
        using WideS3 = detail::Q3MmaR64C32S3W4CG;
        using WideS4 = detail::Q3MmaR64C32S4W4CG;
        for (Shape sh : kShapes) {
            const int rows = sh.rows, k = sh.k;
            const std::size_t gpr = groups_per_row(static_cast<std::size_t>(k));
            const std::size_t groups = static_cast<std::size_t>(rows) * gpr;
            const std::size_t wsize = groups * 24 + groups * 2;
            const double matrix_mb = weight_bytes(rows, k) / 1e6;

            void* x = nullptr; void* o = nullptr;
            if (cudaMalloc(&x, static_cast<std::size_t>(k) * kT * 2) != cudaSuccess) { return 1; }
            if (cudaMalloc(&o, static_cast<std::size_t>(rows) * kT * 2) != cudaSuccess) {
                return 1;
            }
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
                cudaMemcpy(wbufs[b], codes.data(), groups * 24, cudaMemcpyHostToDevice);
                cudaMemcpy(static_cast<std::uint8_t*>(wbufs[b]) + groups * 24, scales.data(),
                           groups * 2, cudaMemcpyHostToDevice);
            }
            const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
            std::printf("RATECFG3 rows=%d k=%d T=%d: %d distinct matrices x %.1f MB = %.2f GB "
                        "working set, shared by S2/S3/S4\n", rows, k, kT, kNBuf, matrix_mb,
                        ws_gb);

            const dim3 grid(static_cast<unsigned>(rows / 64), 1u, 1u);
            auto mk_cycle = [&](auto arm) {
                using S = std::decay_t<decltype(arm)>;
                return [=, &op, &xp]() {
                    return steady_ms(
                        [&] {
                            for (int b = 0; b < kNBuf; ++b) {
                                detail::q3_rowsplit_gemm_mma_kernel<S, false,
                                                                    detail::Q3MmaEpilogue::Store>
                                    <<<grid, S::kThreads, 0, 0>>>(
                                        xp, static_cast<const std::uint8_t*>(wbufs[b]),
                                        reinterpret_cast<const std::uint16_t*>(
                                            static_cast<const std::uint8_t*>(wbufs[b]) +
                                            groups * 24),
                                        nullptr, op, rows, k, kT, k);
                            }
                        },
                        1);
                };
            };
            auto cyc2 = mk_cycle(WideCG{});
            auto cyc3 = mk_cycle(WideS3{});
            auto cyc4 = mk_cycle(WideS4{});

            cyc2(); cyc3(); cyc4();
            cudaDeviceSynchronize();
            if (cudaGetLastError() != cudaSuccess) {
                std::printf("RED rows=%d k=%d: stage-3 rate-leg launch error %s\n", rows, k,
                            cudaGetErrorString(cudaGetLastError()));
                return 1;
            }

            std::vector<float> ms2(kRateReps), ms3(kRateReps), ms4(kRateReps);
            for (int rep = 0; rep < kRateReps; ++rep) {
                ms2[rep] = cyc2();
                ms3[rep] = cyc3();
                ms4[rep] = cyc4();
            }
            auto to_gbs = [&](const std::vector<float>& ms) {
                std::vector<double> g(kRateReps);
                for (int rep = 0; rep < kRateReps; ++rep) { g[rep] = ws_gb / (ms[rep] / 1e3); }
                return g;
            };
            const auto g2 = to_gbs(ms2), g3 = to_gbs(ms3), g4 = to_gbs(ms4);
            auto best = [](const std::vector<double>& v) {
                return *std::max_element(v.begin(), v.end());
            };
            auto med = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double b2 = best(g2), b3 = best(g3), b4 = best(g4);
            const double m2 = med(g2), m3 = med(g3), m4 = med(g4);
            std::printf("REPS3 rows=%d k=%d: S2 GB/s =", rows, k);
            for (double v : g2) { std::printf(" %.1f", v); }
            std::printf(" | S3 =");
            for (double v : g3) { std::printf(" %.1f", v); }
            std::printf(" | S4 =");
            for (double v : g4) { std::printf(" %.1f", v); }
            std::printf("\n");
            std::printf("RESULT3 rows=%d k=%d T=%d nbuf=%d reps=%d bytes/matrix=%.0fMB: "
                        "S2 best=%.1f median=%.1f | S3 best=%.1f median=%.1f (r=%.4f/%.4f) | "
                        "S4 best=%.1f median=%.1f (r=%.4f/%.4f) vs S2 (STAGE3 GO>=1.05 "
                        "@5120x17408, else NO-GO)\n",
                        rows, k, kT, kNBuf, kRateReps, matrix_mb, b2, m2, b3, m3, b3 / b2,
                        m3 / m2, b4, m4, b4 / b2, m4 / m2);
            std::fflush(stdout);

            for (void* w : wbufs) { cudaFree(w); }
            cudaFree(x);
            cudaFree(o);
        }
    }

    std::printf("DONE bench_q3cg_wide_v2_stages STAGES 2+3 (anchor next: "
                "hbm_bandwidth_probe --peak-gbps 448, same GPU window)\n");
    return 0;
}
