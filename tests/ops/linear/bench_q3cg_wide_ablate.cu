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
using starlight::ops::cp_async;
using starlight::ops::cp_commit;
using starlight::ops::cp_wait;
using starlight::ops::store_vec;

using WideCGPRMT = detail::Q3MmaR64C32S2W4CGPRMT;
using WideCGPRMTBM32 = detail::Q3RowSplitMmaGemmSchedule<
    32, 32, 16, 32, 2, 8, detail::Q3FragmentPipeline::PingPong, starlight::ops::Cache::cg,
    starlight::ops::Cache::cg, 24, detail::Q3PrmtDecodeAtom, true>;
using WideCGPRMTBM16 = detail::Q3RowSplitMmaGemmSchedule<
    16, 32, 16, 32, 2, 8, detail::Q3FragmentPipeline::PingPong, starlight::ops::Cache::cg,
    starlight::ops::Cache::cg, 24, detail::Q3PrmtDecodeAtom, true>;

constexpr int kN = 5120;
constexpr int kK0 = 17408;
constexpr int kNBuf = 100;

template <class Schedule_>
__global__ __launch_bounds__(Schedule_::kThreads, Schedule_::kLaunchBoundsMinBlocks) void
q3_wide_consume_kernel(const __nv_bfloat16* __restrict__ x,
                       const std::uint8_t* __restrict__ codes,
                       const std::uint16_t* __restrict__ scales,
                       std::uint8_t* __restrict__ sink, std::int32_t rows,
                       std::int32_t k, std::int32_t cols, std::int32_t padded_k) {
    using Schedule = Schedule_;
    static_assert(Schedule::kPairCodesStage,
                  "the consume instrument rides the served cg pair-staging grammar");
    constexpr int BM = Schedule::kBlockRows;
    constexpr int BN = Schedule::kBlockCols;
    constexpr int BK = Schedule::kBlockK;
    constexpr int S  = Schedule::kPipelineStages;

    __shared__ __align__(16) __nv_bfloat16 Bs[S][BN * BK];
    constexpr int kCpSlotBytes = BM * Schedule::kPairCodesBytes;
    constexpr int kSpSlotBytes = BM * Schedule::kPairScaleBytes;
    constexpr int kQuantSmemBytes = S * (kCpSlotBytes + kSpSlotBytes);
    __shared__ __align__(16) std::uint8_t QuantSmem[kQuantSmemBytes];

    const int groups_per_row = padded_k / Schedule::kGroupK;
    const int tid  = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.x) * BM;
    const int col0 = static_cast<int>(blockIdx.y) * BN;
    const int k_tiles = padded_k / BK;

    auto stage_activation = [&](int stage, int k_tile) {
        const int k0 = k_tile * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Schedule::kThreads) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = k0 + k8 * 8;
            const int col       = col0 + local_col;
            auto* dst = &Bs[stage][local_col * BK +
                                        detail::q3_mma_swizzle_k64(local_col, k8 * 8)];
            if (col < cols && kk + 8 <= k) {
                cp_async<16, Schedule::kActivationCache>(
                    dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
    };
    auto stage_quant = [&](int stage, int k_tile) {
        if (k_tile % 2 == 0) {
            const int pair = k_tile / 2;
            const int slot = pair % S;
            const int pairs_per_row = groups_per_row / 2;
#pragma unroll 1
            for (int item = tid; item < BM * Schedule::kPairChunks; item += Schedule::kThreads) {
                const int row_chunk = item / Schedule::kPairChunks;
                const int chunk     = item - row_chunk * Schedule::kPairChunks;
                const int row       = row0 + row_chunk;
                const std::int64_t pidx =
                    (static_cast<std::int64_t>(row) * pairs_per_row + pair) *
                    Schedule::kPairCodesBytes;
                std::uint8_t* dst = &QuantSmem[slot * kCpSlotBytes +
                                               row_chunk * Schedule::kPairCodesBytes +
                                               chunk * 16];
                if (row < rows) {
                    cp_async<16, Schedule::kQuantCache>(dst, &codes[pidx + chunk * 16]);
                } else {
                    store_vec(dst, make_uint4(0, 0, 0, 0));
                }
            }
#pragma unroll 1
            for (int local_row = tid; local_row < BM; local_row += Schedule::kThreads) {
                const int row = row0 + local_row;
                const std::uint16_t* src =
                    &scales[(static_cast<std::int64_t>(row) * pairs_per_row + pair) * 2];
                auto* dst = reinterpret_cast<std::uint16_t*>(
                    &QuantSmem[S * kCpSlotBytes + slot * kSpSlotBytes +
                               local_row * Schedule::kPairScaleBytes]);
                dst[0] = (row < rows) ? src[0] : std::uint16_t(0);
                dst[1] = (row < rows) ? src[1] : std::uint16_t(0);
            }
        }
        (void)stage;
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        if (stage < k_tiles) {
            stage_activation(stage, stage);
            stage_quant(stage, stage);
        }
        cp_commit();
    }

    std::uint32_t acc = 0x9e3779b9u;
#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int stage = k_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        {
            const uint4* q4 = reinterpret_cast<const uint4*>(&QuantSmem[stage * kCpSlotBytes]);
            const uint4* s4 = reinterpret_cast<const uint4*>(
                &QuantSmem[S * kCpSlotBytes + stage * kSpSlotBytes]);
            const uint4* b4 = reinterpret_cast<const uint4*>(&Bs[stage][0]);
            constexpr int kQ4 = kCpSlotBytes / 16;
            constexpr int kS4 = kSpSlotBytes / 16;
            constexpr int kB4 = BN * BK * static_cast<int>(sizeof(__nv_bfloat16)) / 16;
            uint4 v = q4[tid % kQ4];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
            v = s4[tid % kS4];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
            v = b4[tid % kB4];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
        __syncthreads();
        const int prefetch_tile = k_tile + S;
        if (prefetch_tile < k_tiles) {
            stage_activation(stage, prefetch_tile);
            stage_quant(stage, prefetch_tile);
        }
        cp_commit();
    }
    if (tid < BM) { sink[blockIdx.x * BM + tid] = static_cast<std::uint8_t>(acc >> 24); }
}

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

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d L2=%.1f MiB smem/SM=%zu warp-slots/SM=%d\n", prop.name,
                prop.multiProcessorCount, static_cast<double>(prop.l2CacheSize) / (1 << 20),
                prop.sharedMemPerMultiprocessor, prop.maxThreadsPerMultiProcessor / 32);
    std::printf("BASE smem=%d REG-class=%s | consume smem=%d | BM32 smem=%d BM16 smem=%d\n",
                WideCGPRMT::kSharedBytes, "52/56", WideCGPRMT::kSharedBytes,
                WideCGPRMTBM32::kSharedBytes, WideCGPRMTBM16::kSharedBytes);
    std::fflush(stdout);
    std::mt19937 rng(271828u);
    int g_red = 0;

    {
        constexpr int rows = kN, k = kK0, cols = 4;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        void* x = nullptr;
        void* o = nullptr;
        void* sink = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
        cudaMalloc(&sink, static_cast<std::size_t>(rows));
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;

        std::vector<float> ms_base(6), ms_cons(6);
        for (int rep = 0; rep < 6; ++rep) {
            ms_base[rep] = cycle_ms(wbufs, [&](void* w) {
                detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                    detail::Q3MmaEpilogue::Store>
                    <<<dim3(rows / 64), WideCGPRMT::kThreads>>>(
                        xp, static_cast<const std::uint8_t*>(w),
                        reinterpret_cast<const std::uint16_t*>(
                            static_cast<const std::uint8_t*>(w) + groups * 24),
                        nullptr, static_cast<__nv_bfloat16*>(o), rows, k, cols, k);
            });
            ms_cons[rep] = cycle_ms(wbufs, [&](void* w) {
                q3_wide_consume_kernel<WideCGPRMT>
                    <<<dim3(rows / 64), WideCGPRMT::kThreads>>>(
                        xp, static_cast<const std::uint8_t*>(w),
                        reinterpret_cast<const std::uint16_t*>(
                            static_cast<const std::uint8_t*>(w) + groups * 24),
                        static_cast<std::uint8_t*>(sink), rows, k, cols, k);
            });
        }
        auto med = [](const auto& v) {
            auto c(v);
            std::sort(c.begin(), c.end());
            return c[c.size() / 2];
        };
        std::vector<double> gb_base(6), gb_cons(6);
        for (int i = 0; i < 6; ++i) {
            gb_base[i] = ws_gb / (ms_base[i] / 1e3);
            gb_cons[i] = ws_gb / (ms_cons[i] / 1e3);
        }
        std::printf("ABLATE1 consume rows=%d k=%d T=4 nbuf=%d reps=6: BASE median=%.1f GB/s "
                    "(%.3f ms/cyc) | CONSUME median=%.1f GB/s (%.3f ms/cyc) | "
                    "consume/base=%.3f  [>~3x => stream healthy, deficit=decode/MMA; "
                    "~1x => access-pattern wall]\n",
                    rows, k, kNBuf, med(gb_base), med(ms_base), med(gb_cons), med(ms_cons),
                    med(gb_cons) / med(gb_base));
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o); cudaFree(sink);
        std::fflush(stdout);
    }

    for (int k : {1024, 2048, 4096, 17408}) {
        constexpr int rows = kN, cols = 4;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        void* x = nullptr;
        void* o = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        std::vector<double> gb(6);
        std::vector<float> ms(6);
        for (int rep = 0; rep < 6; ++rep) {
            ms[rep] = cycle_ms(wbufs, [&](void* w) {
                detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                    detail::Q3MmaEpilogue::Store>
                    <<<dim3(rows / 64), WideCGPRMT::kThreads>>>(
                        xp, static_cast<const std::uint8_t*>(w),
                        reinterpret_cast<const std::uint16_t*>(
                            static_cast<const std::uint8_t*>(w) + groups * 24),
                        nullptr, static_cast<__nv_bfloat16*>(o), rows, k, cols, k);
            });
            gb[rep] = ws_gb / (ms[rep] / 1e3);
        }
        std::sort(gb.begin(), gb.end());
        std::sort(ms.begin(), ms.end());
        const double per_tile_us = ms[3] * 1000.0 / (k / 64);
        std::printf("ABLATE2 kchain k=%d tiles/CTA=%d nbuf=%d reps=6: median GB/s=%.1f "
                    "ms/cyc=%.3f per-tile=%.3f us (chain floor probe; DRAM floor at %.1f "
                    "GB/s class = %.3f ms)\n",
                    k, k / 64, kNBuf, gb[3], ms[3], per_tile_us, 427.0,
                    weight_bytes(rows, k) * kNBuf / 1e9 / 427.0 * 1e3);
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(o);
        std::fflush(stdout);
    }

    {
        constexpr int rows = kN, k = kK0;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        std::vector<__nv_bfloat16> golden;
        int g_red_t = 0;
        for (int cols : {4, 8, 16, 64}) {
            void* x = nullptr;
            void* o = nullptr;
            std::mt19937 xr(777u);
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
            for (auto& v : xh) {
                v = __float2bfloat16_rn(-1.f +
                                        2.f * (static_cast<float>(xr() % 20001) / 10000.f));
            }
            cudaMalloc(&x, xh.size() * 2);
            cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
            cudaMemset(o, 0xEE, static_cast<std::size_t>(rows) * cols * 2);
            cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
            const auto* xp = static_cast<const __nv_bfloat16*>(x);
            const dim3 grid(rows / 64, static_cast<unsigned>((cols + 31) / 32));
            std::vector<double> gb(6);
            std::vector<float> ms(6);
            for (int rep = 0; rep < 6; ++rep) {
                ms[rep] = cycle_ms(wbufs, [&](void* w) {
                    detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<grid, WideCGPRMT::kThreads>>>(
                            xp, static_cast<const std::uint8_t*>(w),
                            reinterpret_cast<const std::uint16_t*>(
                                static_cast<const std::uint8_t*>(w) + groups * 24),
                            nullptr, static_cast<__nv_bfloat16*>(o), rows, k, cols, k);
                });
                gb[rep] = ws_gb / (ms[rep] / 1e3);
            }
            std::sort(gb.begin(), gb.end());
            std::vector<__nv_bfloat16> got(static_cast<std::size_t>(rows) * cols);
            cudaMemcpy(got.data(), o, got.size() * 2, cudaMemcpyDeviceToHost);
            const bool is_golden = golden.empty();
            long long diffs = 0;
            if (!is_golden) {
                const std::size_t shared = static_cast<std::size_t>(rows) * 4;
                for (std::size_t i = 0; i < shared && diffs < 200; ++i) {
                    if (std::memcmp(&got[i], &golden[i], 2) != 0) { ++diffs; }
                }
                if (diffs > 0) { ++g_red_t; }
            } else {
                golden = got;
            }
            std::printf("ABLATE3 Tscale T=%d grid=%ux%u reps=6: median GB/s=%.1f ms/cyc=%.3f "
                        "(mm/cycle x%.1f vs T=4) shared-col bitdiff=%lld %s\n",
                        cols, grid.x, grid.y, gb[3], ms[3],
                        static_cast<double>(cols) / 4.0, diffs,
                        is_golden ? "(golden)" : (diffs == 0 ? "BIT-EXACT" : "RED"));
            cudaFree(x); cudaFree(o);
            std::fflush(stdout);
        }
        if (g_red_t != 0) { ++g_red; }
        for (void* w : wbufs) { cudaFree(w); }
    }

    {
        constexpr int rows = kN, k = kK0, cols = 4;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        void* x = nullptr;
        void* oref = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&oref, static_cast<std::size_t>(rows) * cols * 2);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;

        cycle_ms(wbufs, [&](void* w) {
            detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false, detail::Q3MmaEpilogue::Store>
                <<<dim3(rows / 64), WideCGPRMT::kThreads>>>(
                    xp, static_cast<const std::uint8_t*>(w),
                    reinterpret_cast<const std::uint16_t*>(
                        static_cast<const std::uint8_t*>(w) + groups * 24),
                    nullptr, static_cast<__nv_bfloat16*>(oref), rows, k, cols, k);
        });
        std::vector<__nv_bfloat16> ref(static_cast<std::size_t>(rows) * cols);
        cudaMemcpy(ref.data(), oref, ref.size() * 2, cudaMemcpyDeviceToHost);

        const auto run_tiling = [&](auto schedule_tag, int bm, const char* tag) {
            using Sch = decltype(schedule_tag);
            void* o = nullptr;
            cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
            cudaMemset(o, 0xEE, static_cast<std::size_t>(rows) * cols * 2);
            std::vector<double> gb(6);
            std::vector<float> ms(6);
            for (int rep = 0; rep < 6; ++rep) {
                ms[rep] = cycle_ms(wbufs, [&](void* w) {
                    detail::q3_rowsplit_gemm_mma_kernel<Sch, false,
                                                        detail::Q3MmaEpilogue::Store>
                        <<<dim3(rows / bm), Sch::kThreads>>>(
                            xp, static_cast<const std::uint8_t*>(w),
                            reinterpret_cast<const std::uint16_t*>(
                                static_cast<const std::uint8_t*>(w) + groups * 24),
                            nullptr, static_cast<__nv_bfloat16*>(o), rows, k, cols, k);
                });
                gb[rep] = ws_gb / (ms[rep] / 1e3);
            }
            std::sort(gb.begin(), gb.end());
            std::vector<__nv_bfloat16> got(ref.size());
            cudaMemcpy(got.data(), o, got.size() * 2, cudaMemcpyDeviceToHost);
            long long diffs = 0;
            for (std::size_t i = 0; i < ref.size() && diffs < 200; ++i) {
                if (std::memcmp(&got[i], &ref[i], 2) != 0) { ++diffs; }
            }
            if (diffs > 0) { ++g_red; }
            std::printf("ABLATE4 ctascale BM=%d CTAs=%d thr=%d (%s) reps=6: median GB/s=%.1f "
                        "ms/cyc=%.3f bitdiff-vs-BM64=%lld %s\n",
                        bm, rows / bm, Sch::kThreads, tag, gb[3], ms[3], diffs,
                        diffs == 0 ? "BIT-EXACT" : "RED");
            cudaFree(o);
            std::fflush(stdout);
        };
        run_tiling(WideCGPRMT{}, 64, "served");
        run_tiling(WideCGPRMTBM32{}, 32, "row-tiled");
        run_tiling(WideCGPRMTBM16{}, 16, "row-tiled");
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x); cudaFree(oref);
    }

    if (g_red != 0) {
        std::printf("ABLATIONS RED (bit law failed on a tiling arm) — do not bank rates\n");
        return 1;
    }
    std::printf("DONE bench_q3cg_wide_ablate (anchor next: hbm_bandwidth_probe --peak-gbps "
                "448, same GPU window)\n");
    return 0;
}
