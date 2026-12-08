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

using C128 = detail::Q3MmaC128VerifyW64N16;
using C128PRMT   = detail::Q3RowSplitMmaGemmSchedule<
    64, 128, 64, 16, 2, 2, detail::Q3FragmentPipeline::Serial, starlight::ops::Cache::ca,
    starlight::ops::Cache::cg, 24, detail::Q3PrmtDecodeAtom, false>;
using C128CG     = detail::Q3RowSplitMmaGemmSchedule<
    64, 128, 64, 16, 2, 2, detail::Q3FragmentPipeline::Serial, starlight::ops::Cache::cg,
    starlight::ops::Cache::cg, 24, detail::Q3MmaDecodeAtom, true>;
using C128CGPRMT = detail::Q3RowSplitMmaGemmSchedule<
    64, 128, 64, 16, 2, 2, detail::Q3FragmentPipeline::Serial, starlight::ops::Cache::cg,
    starlight::ops::Cache::cg, 24, detail::Q3PrmtDecodeAtom, true>;
using C128BM32   = detail::Q3RowSplitMmaGemmSchedule<
    32, 128, 32, 16, 2, 2, detail::Q3FragmentPipeline::Serial, starlight::ops::Cache::ca,
    starlight::ops::Cache::cg, 24, detail::Q3MmaDecodeAtom, false>;

constexpr int kNBuf = 100;

template <class Schedule_, bool Full>
__global__ __launch_bounds__(Schedule_::kThreads,
                             Schedule_::kLaunchBoundsMinBlocks) void
q3_c128_consume_kernel(const __nv_bfloat16* __restrict__ x,
                       const std::uint8_t* __restrict__ codes,
                       const std::uint16_t* __restrict__ scales,
                       std::uint8_t* __restrict__ sink, std::int32_t rows,
                       std::int32_t k, std::int32_t cols, std::int32_t padded_k) {
    using Schedule = Schedule_;
    constexpr int BM = Schedule::kBlockRows;
    constexpr int BN = Schedule::kBlockCols;
    constexpr int BK = Schedule::kBlockK;
    constexpr int S  = Schedule::kPipelineStages;
    constexpr int GPB = Schedule::kGroupsPerK;
    constexpr int SB  = Schedule::kScaleBytes;

    __shared__ __align__(16) __nv_bfloat16 As[BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Bs[S][BN * BK];
    constexpr int kCrStageBytes = BM * GPB * Schedule::kCodeBytesPerGroup;
    constexpr int kSrStageBytes = BM * GPB * SB;
    constexpr int kCpSlotBytes  = BM * Schedule::kPairCodesBytes;
    constexpr int kSpSlotBytes  = BM * Schedule::kPairScaleBytes;
    constexpr int kQuantSmemBytes =
        Schedule::kPairCodesStage
            ? S * (kCpSlotBytes + kSpSlotBytes)
            : S * (kCrStageBytes + kSrStageBytes);
    __shared__ __align__(16) std::uint8_t QuantSmem[kQuantSmemBytes];
    constexpr int kSrOffset = Schedule::kPairCodesStage ? 0 : S * kCrStageBytes;
    constexpr int kSpOffset = Schedule::kPairCodesStage ? S * kCpSlotBytes : 0;
    [[maybe_unused]] std::uint8_t* const Cr = QuantSmem;
    [[maybe_unused]] std::uint8_t* const Sr = QuantSmem + kSrOffset;
    [[maybe_unused]] std::uint8_t* const Cp = QuantSmem;
    [[maybe_unused]] std::uint8_t* const Sp = QuantSmem + kSpOffset;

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
            if constexpr (Full) {
                cp_async<16, Schedule::kActivationCache>(
                    dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                if (col < cols && kk + 8 <= k) {
                    cp_async<16, Schedule::kActivationCache>(
                        dst, &x[static_cast<std::int64_t>(col) * k + kk]);
                } else {
                    store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }
    };
    auto stage_quant = [&](int stage, int k_tile) {
        const int group0 = (k_tile * BK) / Schedule::kGroupK;
        if constexpr (!Schedule::kPairCodesStage) {
#pragma unroll 1
        for (int item = tid; item < BM * GPB * Schedule::kStageChunks;
             item += Schedule::kThreads) {
            const int row_group = item / Schedule::kStageChunks;
            const int chunk     = item - row_group * Schedule::kStageChunks;
            const int local_row = row_group / GPB;
            const int group     = row_group - local_row * GPB;
            const int row       = row0 + local_row;
            const std::int64_t gidx =
                static_cast<std::int64_t>(row) * groups_per_row + group0 + group;
            const std::uint8_t* src =
                &codes[gidx * Schedule::kCodeBytesPerGroup + chunk * 8];
            std::uint8_t* dst =
                &Cr[stage * kCrStageBytes +
                    static_cast<std::size_t>(row_group) * Schedule::kCodeBytesPerGroup +
                    chunk * 8];
            if constexpr (Full) {
                cp_async<8, Schedule::kQuantCache>(dst, src);
            } else {
                if (row < rows) {
                    cp_async<8, Schedule::kQuantCache>(dst, src);
                } else {
                    store_vec(dst, static_cast<std::uint64_t>(0));
                }
            }
        }
#pragma unroll 1
        for (int row_group = tid; row_group < BM * GPB; row_group += Schedule::kThreads) {
            const int local_row = row_group / GPB;
            const int group     = row_group - local_row * GPB;
            const int row       = row0 + local_row;
            const int scale_group = group0 + group;
            auto* dst = reinterpret_cast<std::uint16_t*>(
                &Sr[stage * kSrStageBytes + row_group * SB]);
            if constexpr (Full) {
                *dst = scales[static_cast<std::int64_t>(row) * groups_per_row + scale_group];
            } else {
                *dst = (row < rows && scale_group < groups_per_row)
                           ? scales[static_cast<std::int64_t>(row) * groups_per_row +
                                    scale_group]
                           : std::uint16_t(0);
            }
        }
        } else {
            if (k_tile % 2 == 0) {
                const int pair = k_tile / 2;
                const int slot = pair % S;
                const int pairs_per_row = groups_per_row / 2;
#pragma unroll 1
                for (int item = tid; item < BM * Schedule::kPairChunks;
                     item += Schedule::kThreads) {
                    const int row_chunk = item / Schedule::kPairChunks;
                    const int chunk     = item - row_chunk * Schedule::kPairChunks;
                    const int row       = row0 + row_chunk;
                    const std::int64_t pidx =
                        (static_cast<std::int64_t>(row) * pairs_per_row + pair) *
                        Schedule::kPairCodesBytes;
                    std::uint8_t* dst =
                        &Cp[slot * kCpSlotBytes + row_chunk * Schedule::kPairCodesBytes +
                            chunk * 16];
                    if constexpr (Full) {
                        cp_async<16, Schedule::kQuantCache>(dst, &codes[pidx + chunk * 16]);
                    } else {
                        if (row < rows) {
                            cp_async<16, Schedule::kQuantCache>(dst,
                                                                &codes[pidx + chunk * 16]);
                        } else {
                            store_vec(dst, make_uint4(0, 0, 0, 0));
                        }
                    }
                }
#pragma unroll 1
                for (int local_row = tid; local_row < BM; local_row += Schedule::kThreads) {
                    const int row = row0 + local_row;
                    const std::uint16_t* src =
                        &scales[(static_cast<std::int64_t>(row) * pairs_per_row + pair) * 2];
                    auto* dst = reinterpret_cast<std::uint16_t*>(
                        &Sp[slot * kSpSlotBytes + local_row * Schedule::kPairScaleBytes]);
                    if constexpr (Full) {
                        dst[0] = src[0];
                        dst[1] = src[1];
                    } else {
                        dst[0] = (row < rows) ? src[0] : std::uint16_t(0);
                        dst[1] = (row < rows) ? src[1] : std::uint16_t(0);
                    }
                }
            }
            (void)stage;
            (void)group0;
        }
    };
    auto stage_inputs = [&](int stage, int k_tile) {
        stage_activation(stage, k_tile);
        stage_quant(stage, k_tile);
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        if (stage < k_tiles) { stage_inputs(stage, stage); }
        cp_commit();
    }

    std::uint32_t acc = 0x9e3779b9u;
#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int stage = k_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        {
            const uint4* q4 = reinterpret_cast<const uint4*>(QuantSmem);
            const uint4* a4 = reinterpret_cast<const uint4*>(As);
            const uint4* b4 = reinterpret_cast<const uint4*>(&Bs[stage][0]);
            constexpr int kQ4 = kQuantSmemBytes / 16;
            constexpr int kA4 = BM * BK * static_cast<int>(sizeof(__nv_bfloat16)) / 16;
            constexpr int kB4 = BN * BK * static_cast<int>(sizeof(__nv_bfloat16)) / 16;
            uint4 v = q4[tid % kQ4];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
            v = a4[tid % kA4];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
            v = b4[tid % kB4];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
        __syncthreads();
        const int prefetch_tile = k_tile + S;
        if (prefetch_tile < k_tiles) { stage_inputs(stage, prefetch_tile); }
        cp_commit();
    }
    (void)As;
    if (tid < BM) { sink[static_cast<int>(blockIdx.y) * gridDim.x * BM +
                         blockIdx.x * BM + tid] = static_cast<std::uint8_t>(acc >> 24); }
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

template <class Schedule, bool Full>
void launch_c128(const __nv_bfloat16* xp, const void* wbuf, std::size_t codes_size,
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

struct ShapeResult {
    double gb_w_med = 0;
    double ms_med = 0;
    double gb_all_med = 0;
    long long bitdiff = 0;
};

template <class Schedule, bool Full, class LaunchExtra>
ShapeResult run_arm(const std::vector<void*>& wbufs, const __nv_bfloat16* xp, void* o,
                    int rows, int k, int cols, const __nv_bfloat16* o_ref,
                    int* red_count, LaunchExtra&& ) {
    const std::size_t codes_size = static_cast<std::size_t>(rows) * (k / 64) * 24;
    const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
    const double act_gb =
        static_cast<double>(kNBuf) * (rows / Schedule::kBlockRows) *
        ((cols + Schedule::kBlockCols - 1) / Schedule::kBlockCols) *
        static_cast<std::size_t>(Schedule::kBlockCols) * k * 2 / 1e9;
    const double out_gb = static_cast<double>(kNBuf) * rows * cols * 2 / 1e9;
    std::vector<float> ms(6);
    for (int rep = 0; rep < 6; ++rep) {
        ms[rep] = cycle_ms(wbufs, [&](void* w) {
            launch_c128<Schedule, Full>(xp, w, codes_size,
                                        static_cast<__nv_bfloat16*>(o), rows, k, cols);
        });
    }
    std::sort(ms.begin(), ms.end());
    ShapeResult r;
    r.ms_med = ms[3];
    r.gb_w_med = ws_gb / (ms[3] / 1e3);
    r.gb_all_med = (ws_gb + act_gb + out_gb) / (ms[3] / 1e3);
    if (o_ref != nullptr) {
        std::vector<__nv_bfloat16> got(static_cast<std::size_t>(rows) * cols);
        cudaMemcpy(got.data(), o, got.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<__nv_bfloat16> ref(got.size());
        cudaMemcpy(ref.data(), o_ref, ref.size() * 2, cudaMemcpyDeviceToHost);
        for (std::size_t i = 0; i < ref.size() && r.bitdiff < 200; ++i) {
            if (std::memcmp(&got[i], &ref[i], 2) != 0) { ++r.bitdiff; }
        }
        if (r.bitdiff > 0 && red_count != nullptr) { ++*red_count; }
    }
    return r;
}

void print_row(const char* tag, const char* arm, int rows, int k, int cols,
               const ShapeResult& r) {
    std::printf("%s arm=%s rows=%d k=%d T=%d nbuf=%d: median %.1f GB/s(w) %.1f GB/s(all) "
                "%.3f ms/cyc bitdiff=%lld\n",
                tag, arm, rows, k, cols, kNBuf, r.gb_w_med, r.gb_all_med, r.ms_med,
                r.bitdiff);
    std::fflush(stdout);
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const int sms = prop.multiProcessorCount;
    std::printf("DEV %s SMs=%d L2=%.1f MiB smem/SM=%zu\n", prop.name, sms,
                static_cast<double>(prop.l2CacheSize) / (1 << 20),
                prop.sharedMemPerMultiprocessor);
    std::printf(
        "ABLATE0 audit served=Q3MmaC128VerifyW64N16: threads=%d warps=%d BM=%d BN=%d "
        "MT=%d NT=%d S=%d QuantCache=%s ActivationCache=%s pair_stage=%d stage_chunks=%d "
        "smem=%d | CGPRMT-twin smem=%d (delta %d) | BM32 smem=%d threads=%d\n",
        C128::kThreads, C128::kWarps, C128::kBlockRows, C128::kBlockCols, C128::kMmaRows,
        C128::kMmaCols, C128::kPipelineStages,
        static_cast<int>(C128::kQuantCache) == static_cast<int>(starlight::ops::Cache::ca)
            ? "ca"
            : "cg",
        static_cast<int>(C128::kActivationCache) == static_cast<int>(starlight::ops::Cache::ca)
            ? "ca"
            : "cg",
        C128::kPairCodesStage ? 1 : 0, C128::kStageChunks, C128::kSharedBytes,
        C128CGPRMT::kSharedBytes, C128CGPRMT::kSharedBytes - C128::kSharedBytes,
        C128BM32::kSharedBytes, C128BM32::kThreads);
    std::printf("ABLATE0 audit occupancy: served wave = 2 blk/SM x %d SMs = %d CTAs; "
                "CGPRMT twin 2 blk/SM needs smem<= %d/blk (has %d)\n",
                sms, 2 * sms,
                static_cast<int>(prop.sharedMemPerMultiprocessor / 2),
                C128CGPRMT::kSharedBytes);
    std::fflush(stdout);
    std::mt19937 rng(271828u);
    int g_red = 0;

    {
        struct Spec { int rows, k, cols; };
        const Spec specs[] = {{2048, 5120, 280}, {2048, 5120, 512},
                              {6144, 5120, 280}, {6144, 5120, 512},
                              {5120, 17408, 280}, {5120, 17408, 512},
                              {5120, 3072, 280}};
        for (const Spec& sp : specs) {
            const std::size_t groups =
                static_cast<std::size_t>(sp.rows) * (sp.k / 64);
            const std::size_t wsize = groups * 26 + 256;
            auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
            void* x = nullptr;
            void* o = nullptr;
            void* sink = nullptr;
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(sp.k) * sp.cols);
            for (auto& v : xh) {
                v = __float2bfloat16_rn(-1.f +
                                        2.f * (static_cast<float>(rng() % 20001) / 10000.f));
            }
            cudaMalloc(&x, xh.size() * 2);
            cudaMalloc(&o, static_cast<std::size_t>(sp.rows) * sp.cols * 2);
            cudaMalloc(&sink, static_cast<std::size_t>(sp.rows) * sp.cols);
            cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
            const auto* xp = static_cast<const __nv_bfloat16*>(x);
            const bool full1 = (sp.cols % C128::kBlockCols == 0);
            std::vector<float> ms_base(6), ms_cons(6);
            const dim3 grid(sp.rows / C128::kBlockRows,
                            (sp.cols + C128::kBlockCols - 1) / C128::kBlockCols);
            for (int rep = 0; rep < 6; ++rep) {
                if (full1) {
                    ms_base[rep] = cycle_ms(wbufs, [&](void* w) {
                        detail::q3_rowsplit_gemm_mma_kernel<C128, true,
                                                            detail::Q3MmaEpilogue::Store>
                            <<<grid, C128::kThreads>>>(
                                xp, static_cast<const std::uint8_t*>(w),
                                reinterpret_cast<const std::uint16_t*>(
                                    static_cast<const std::uint8_t*>(w) + groups * 24),
                                nullptr, static_cast<__nv_bfloat16*>(o), sp.rows, sp.k,
                                sp.cols, sp.k);
                    });
                    ms_cons[rep] = cycle_ms(wbufs, [&](void* w) {
                        q3_c128_consume_kernel<C128, true>
                            <<<grid, C128::kThreads>>>(
                                xp, static_cast<const std::uint8_t*>(w),
                                reinterpret_cast<const std::uint16_t*>(
                                    static_cast<const std::uint8_t*>(w) + groups * 24),
                                static_cast<std::uint8_t*>(sink), sp.rows, sp.k, sp.cols,
                                sp.k);
                    });
                } else {
                    ms_base[rep] = cycle_ms(wbufs, [&](void* w) {
                        detail::q3_rowsplit_gemm_mma_kernel<C128, false,
                                                            detail::Q3MmaEpilogue::Store>
                            <<<grid, C128::kThreads>>>(
                                xp, static_cast<const std::uint8_t*>(w),
                                reinterpret_cast<const std::uint16_t*>(
                                    static_cast<const std::uint8_t*>(w) + groups * 24),
                                nullptr, static_cast<__nv_bfloat16*>(o), sp.rows, sp.k,
                                sp.cols, sp.k);
                    });
                    ms_cons[rep] = cycle_ms(wbufs, [&](void* w) {
                        q3_c128_consume_kernel<C128, false>
                            <<<grid, C128::kThreads>>>(
                                xp, static_cast<const std::uint8_t*>(w),
                                reinterpret_cast<const std::uint16_t*>(
                                    static_cast<const std::uint8_t*>(w) + groups * 24),
                                static_cast<std::uint8_t*>(sink), sp.rows, sp.k, sp.cols,
                                sp.k);
                    });
                }
            }
            auto med = [](std::vector<float> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double ws_gb = kNBuf * weight_bytes(sp.rows, sp.k) / 1e9;
            const double gb_base = ws_gb / (med(ms_base) / 1e3);
            const double gb_cons = ws_gb / (med(ms_cons) / 1e3);
            std::printf(
                "ABLATE1 consume rows=%d k=%d T=%d CTAs=%dx%d nbuf=%d: BASE %.1f GB/s "
                "(%.3f ms) | CONSUME %.1f GB/s (%.3f ms) | cons/base=%.3f "
                "[high=>stream healthy, deficit=decode/MMA; ~1x=>access wall]\n",
                sp.rows, sp.k, sp.cols, grid.x, grid.y, kNBuf, gb_base, med(ms_base),
                gb_cons, med(ms_cons), gb_cons / gb_base);
            for (void* w : wbufs) { cudaFree(w); }
            cudaFree(x);
            cudaFree(o);
            cudaFree(sink);
            std::fflush(stdout);
        }
    }

    {
        constexpr int rows = 2048, k = 5120;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 26 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        std::vector<__nv_bfloat16> golden;
        int g_red_t = 0;
        for (int cols : {4, 64, 128, 280, 512}) {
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
            std::vector<float> ms(6);
            for (int rep = 0; rep < 6; ++rep) {
                if (cols % 128 == 0) {
                    ms[rep] = cycle_ms(wbufs, [&](void* w) {
                        launch_c128<C128, true>(xp, w, groups * 24,
                                                static_cast<__nv_bfloat16*>(o), rows, k,
                                                cols);
                    });
                } else {
                    ms[rep] = cycle_ms(wbufs, [&](void* w) {
                        launch_c128<C128, false>(xp, w, groups * 24,
                                                 static_cast<__nv_bfloat16*>(o), rows, k,
                                                 cols);
                    });
                }
            }
            std::sort(ms.begin(), ms.end());
            const double gb = ws_gb / (ms[3] / 1e3);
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
            std::printf("ABLATE2 Tscale rows=%d k=%d T=%d CTAs=%dx%d: %.1f GB/s(w) "
                        "%.3f ms shared-col bitdiff=%lld %s\n",
                        rows, k, cols, rows / 64, (cols + 127) / 128, gb, ms[3], diffs,
                        is_golden ? "(golden)" : (diffs == 0 ? "BIT-EXACT" : "RED"));
            cudaFree(x);
            cudaFree(o);
            std::fflush(stdout);
        }
        if (g_red_t != 0) { ++g_red; }
        for (void* w : wbufs) { cudaFree(w); }
    }

    for (int k : {1024, 2048, 5120}) {
        constexpr int rows = 2048, cols = 280;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        const std::size_t wsize = groups * 26 + 256;
        auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
        void* x = nullptr;
        void* o = nullptr;
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f +
                                    2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }
        cudaMalloc(&x, xh.size() * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * cols * 2);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const double ws_gb = kNBuf * weight_bytes(rows, k) / 1e9;
        std::vector<float> ms(6);
        for (int rep = 0; rep < 6; ++rep) {
            ms[rep] = cycle_ms(wbufs, [&](void* w) {
                launch_c128<C128, false>(xp, w, groups * 24,
                                         static_cast<__nv_bfloat16*>(o), rows, k, cols);
            });
        }
        std::sort(ms.begin(), ms.end());
        const double per_tile_us = ms[3] * 1000.0 / (k / 64);
        std::printf("ABLATE3 kchain rows=%d k=%d tiles/CTA=%d T=%d: %.1f GB/s(w) "
                    "%.3f ms/cyc per-tile=%.3f us (DRAM floor at 427 GB/s class = %.3f ms)\n",
                    rows, k, k / 64, cols, ws_gb / (ms[3] / 1e3), ms[3], per_tile_us,
                    weight_bytes(rows, k) * kNBuf / 1e9 / 427.0 * 1e3);
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x);
        cudaFree(o);
        std::fflush(stdout);
    }

    {
        struct Spec { int rows, k, cols; };
        const Spec specs[] = {{2048, 5120, 280}, {2048, 5120, 512},
                              {6144, 5120, 280}, {6144, 5120, 512},
                              {5120, 17408, 280}, {5120, 17408, 512},
                              {5120, 3072, 280}};
        for (const Spec& sp : specs) {
            const std::size_t groups =
                static_cast<std::size_t>(sp.rows) * (sp.k / 64);
            const std::size_t wsize = groups * 26 + 256;
            auto wbufs = make_weight_buffers(wsize, groups * 24, rng);
            void* x = nullptr;
            void* o = nullptr;
            void* o_ref = nullptr;
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(sp.k) * sp.cols);
            for (auto& v : xh) {
                v = __float2bfloat16_rn(-1.f +
                                        2.f * (static_cast<float>(rng() % 20001) / 10000.f));
            }
            cudaMalloc(&x, xh.size() * 2);
            cudaMalloc(&o, static_cast<std::size_t>(sp.rows) * sp.cols * 2);
            cudaMalloc(&o_ref, static_cast<std::size_t>(sp.rows) * sp.cols * 2);
            cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
            const auto* xp = static_cast<const __nv_bfloat16*>(x);
            const bool full = (sp.cols % C128::kBlockCols == 0);

            const ShapeResult base =
                full ? run_arm<C128, true>(wbufs, xp, o_ref, sp.rows, sp.k, sp.cols,
                                           nullptr, &g_red, "fixture")
                     : run_arm<C128, false>(wbufs, xp, o_ref, sp.rows, sp.k, sp.cols,
                                            nullptr, &g_red, "fixture");
            print_row("ABLATE4", "BASE-ca-V1", sp.rows, sp.k, sp.cols, base);

            const ShapeResult prmt =
                full ? run_arm<C128PRMT, true>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                               static_cast<const __nv_bfloat16*>(o_ref),
                                               &g_red, "prmt")
                     : run_arm<C128PRMT, false>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                                static_cast<const __nv_bfloat16*>(o_ref),
                                                &g_red, "prmt");
            print_row("ABLATE4", "PRMT", sp.rows, sp.k, sp.cols, prmt);
            std::printf("ABLATE4 verdict rows=%d T=%d: PRMT/BASE=%.4f (bitdiff=%lld %s) "
                        "-> decode share ~%.1f%%\n",
                        sp.rows, sp.cols, prmt.ms_med / base.ms_med, prmt.bitdiff,
                        prmt.bitdiff == 0 ? "BIT-EXACT" : "RED",
                        100.0 * (1.0 - prmt.ms_med / base.ms_med));

            const ShapeResult cg =
                full ? run_arm<C128CG, true>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                             static_cast<const __nv_bfloat16*>(o_ref),
                                             &g_red, "cg")
                     : run_arm<C128CG, false>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                              static_cast<const __nv_bfloat16*>(o_ref),
                                              &g_red, "cg");
            print_row("ABLATE5", "CG-pair", sp.rows, sp.k, sp.cols, cg);
            std::printf("ABLATE5 verdict rows=%d T=%d: CG/BASE=%.4f (bitdiff=%lld %s)\n",
                        sp.rows, sp.cols, cg.ms_med / base.ms_med, cg.bitdiff,
                        cg.bitdiff == 0 ? "BIT-EXACT" : "RED");

            const ShapeResult cgprmt =
                full ? run_arm<C128CGPRMT, true>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                                 static_cast<const __nv_bfloat16*>(o_ref),
                                                 &g_red, "cgprmt")
                     : run_arm<C128CGPRMT, false>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                                  static_cast<const __nv_bfloat16*>(o_ref),
                                                  &g_red, "cgprmt");
            print_row("ABLATE5", "CG+PRMT", sp.rows, sp.k, sp.cols, cgprmt);
            std::printf("ABLATE5 verdict rows=%d T=%d: CGPRMT/BASE=%.4f (bitdiff=%lld %s)\n",
                        sp.rows, sp.cols, cgprmt.ms_med / base.ms_med, cgprmt.bitdiff,
                        cgprmt.bitdiff == 0 ? "BIT-EXACT" : "RED");

            if (sp.rows == 2048 || sp.rows == 6144) {
                const ShapeResult bm32 =
                    full ? run_arm<C128BM32, true>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                                   static_cast<const __nv_bfloat16*>(o_ref),
                                                   &g_red, "bm32")
                         : run_arm<C128BM32, false>(wbufs, xp, o, sp.rows, sp.k, sp.cols,
                                                    static_cast<const __nv_bfloat16*>(o_ref),
                                                    &g_red, "bm32");
                print_row("ABLATE6", "BM32-rowtiled", sp.rows, sp.k, sp.cols, bm32);
                std::printf("ABLATE6 verdict rows=%d T=%d: BM32/BASE=%.4f CTAs=%d vs %d "
                            "(bitdiff=%lld %s)\n",
                            sp.rows, sp.cols, bm32.ms_med / base.ms_med, sp.rows / 32,
                            sp.rows / 64, bm32.bitdiff,
                            bm32.bitdiff == 0 ? "BIT-EXACT" : "RED");
            }
            for (void* w : wbufs) { cudaFree(w); }
            cudaFree(x);
            cudaFree(o);
            cudaFree(o_ref);
            std::fflush(stdout);
        }
    }

    if (g_red != 0) {
        std::printf("ABLATIONS RED (bit law failed on a twin arm) — do not bank rates\n");
        return 1;
    }
    std::printf("DONE bench_q3cg_prefill_ablate (anchor next: hbm_bandwidth_probe "
                "--peak-gbps 448, same GPU window)\n");
    return 0;
}
