#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;

using C128Fixture = detail::Q3MmaC128VerifyW64N16;
using C128Wave = detail::Q3C128VerifyW64N16CGPRMT;

constexpr int kNBuf = 100;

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

std::vector<void*> make_weight_buffers(std::size_t wsize, std::size_t codes_size,
                                       std::mt19937& rng, int nbuf = kNBuf) {
    std::vector<void*> bufs(nbuf, nullptr);
    std::vector<std::uint8_t> codes(codes_size);
    std::vector<std::uint16_t> scales(codes_size / 24);
    for (int b = 0; b < nbuf; ++b) {
        if (cudaMalloc(&bufs[b], wsize) != cudaSuccess) {
            std::printf("OOM weight buffer %d/%d (allocator is the gate)\n", b, nbuf);
            std::exit(1);
        }
        fill_weights(codes, scales, rng);
        cudaMemcpy(bufs[b], codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(bufs[b]) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
    }
    return bufs;
}

template <class Launch>
float cycle_ms(const std::vector<void*>& bufs, const Launch& launch_one) {
    for (int i = 0; i < 2; ++i) {
        for (void* w : bufs) { launch_one(w); }
    }
    cudaDeviceSynchronize();
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    cudaEventRecord(beg);
    for (void* w : bufs) { launch_one(w); }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, beg, end);
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    return ms;
}

template <class Schedule, bool Full>
void launch_arm(const __nv_bfloat16* xp, const void* wbuf, std::size_t codes_size,
                __nv_bfloat16* o, int rows, int k, int cols) {
    const dim3 grid(rows / Schedule::kBlockRows,
                    static_cast<unsigned>((cols + Schedule::kBlockCols - 1) /
                                          Schedule::kBlockCols));
    detail::q3_rowsplit_gemm_mma_kernel<Schedule, Full, detail::Q3MmaEpilogue::Store>
        <<<grid, Schedule::kThreads>>>(
            xp, static_cast<const std::uint8_t*>(wbuf),
            reinterpret_cast<const std::uint16_t*>(static_cast<const std::uint8_t*>(wbuf) +
                                                   codes_size),
            nullptr, o, rows, k, cols, k);
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d wave=%d CTAs | FIXTURE smem=%d | WAVE(cg+prmt) smem=%d "
                "(2 blk/SM cap %zu) — occupancy isolated\n",
                prop.name, prop.multiProcessorCount, 2 * prop.multiProcessorCount,
                C128Fixture::kSharedBytes, C128Wave::kSharedBytes,
                prop.sharedMemPerMultiprocessor / 2);
    std::fflush(stdout);
    std::mt19937 rng(314159u);
    int g_red = 0;

    struct Spec { int rows, k, cols; const char* tag; };
    const Spec specs[] = {
        {5120, 17408, 280, "GATE"},
        {5120, 17408, 512, "GATE"},
        {5120, 3072, 280, "GATE-secondary"},
        {2048, 5120, 280, "served-c128"},
        {2048, 5120, 512, "served-c128"},
        {6144, 5120, 280, "served-c128"},
        {6144, 5120, 512, "served-c128"},
    };

    for (const Spec& sp : specs) {
        const std::size_t groups = static_cast<std::size_t>(sp.rows) * (sp.k / 64);
        const std::size_t wsize = groups * 26 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        void* x = nullptr;
        void* o_fix = nullptr;
        void* o_wave = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(sp.k) * sp.cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f +
                                    2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&o_fix, static_cast<std::size_t>(sp.rows) * sp.cols * 2);
        cudaMalloc(&o_wave, static_cast<std::size_t>(sp.rows) * sp.cols * 2);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const bool full = (sp.cols % C128Fixture::kBlockCols == 0);
        const std::size_t codes_size = groups * 24;
        const double ws_gb = kNBuf * weight_bytes(sp.rows, sp.k) / 1e9;

        std::vector<float> ms_fix(6), ms_wave(6);
        for (int rep = 0; rep < 6; ++rep) {
            if (full) {
                ms_fix[rep] = cycle_ms(wbufs, [&](void* w) {
                    launch_arm<C128Fixture, true>(xp, w, codes_size,
                                                  static_cast<__nv_bfloat16*>(o_fix),
                                                  sp.rows, sp.k, sp.cols);
                });
                ms_wave[rep] = cycle_ms(wbufs, [&](void* w) {
                    launch_arm<C128Wave, true>(xp, w, codes_size,
                                               static_cast<__nv_bfloat16*>(o_wave),
                                               sp.rows, sp.k, sp.cols);
                });
            } else {
                ms_fix[rep] = cycle_ms(wbufs, [&](void* w) {
                    launch_arm<C128Fixture, false>(xp, w, codes_size,
                                                   static_cast<__nv_bfloat16*>(o_fix),
                                                   sp.rows, sp.k, sp.cols);
                });
                ms_wave[rep] = cycle_ms(wbufs, [&](void* w) {
                    launch_arm<C128Wave, false>(xp, w, codes_size,
                                                static_cast<__nv_bfloat16*>(o_wave),
                                                sp.rows, sp.k, sp.cols);
                });
            }
        }
        auto med = [](std::vector<float> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const float m_fix = med(ms_fix);
        const float m_wave = med(ms_wave);
        std::vector<__nv_bfloat16> got(static_cast<std::size_t>(sp.rows) * sp.cols);
        std::vector<__nv_bfloat16> ref(got.size());
        cudaMemcpy(got.data(), o_wave, got.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), o_fix, ref.size() * 2, cudaMemcpyDeviceToHost);
        long long diffs = 0;
        for (std::size_t i = 0; i < ref.size() && diffs < 200; ++i) {
            if (std::memcmp(&got[i], &ref[i], 2) != 0) { ++diffs; }
        }
        if (diffs > 0) { ++g_red; }
        std::printf(
            "AB rows=%d k=%d T=%d [%s] full=%d nbuf=%d reps=6: FIXTURE %.1f GB/s(w) "
            "%.3f ms | WAVE %.1f GB/s(w) %.3f ms | wave/fix=%.4f bitdiff=%lld %s\n",
            sp.rows, sp.k, sp.cols, sp.tag, full ? 1 : 0, kNBuf, ws_gb / (m_fix / 1e3),
            m_fix, ws_gb / (m_wave / 1e3), m_wave, m_fix / m_wave, diffs,
            diffs == 0 ? "BIT-EXACT" : "RED");
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x);
        cudaFree(o_fix);
        cudaFree(o_wave);
        std::fflush(stdout);
    }

    if (g_red != 0) {
        std::printf("A/B RED (bit law failed on the wave arm) — do not bank rates\n");
        return 1;
    }
    std::printf("DONE bench_q3cg_prefill_wave (anchor next: hbm_bandwidth_probe "
                "--peak-gbps 448, same GPU window)\n");
    return 0;
}
