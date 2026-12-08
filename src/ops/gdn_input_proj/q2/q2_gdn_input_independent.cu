#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"

#include "core/device.h"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr std::int32_t kQkRows     = 4096;
constexpr std::int32_t kValueRows  = 6144;
constexpr std::int32_t kValueZRows = kValueRows + kValueRows;
constexpr std::int32_t kHidden     = 5120;

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads  = kWarpsPerBlock * 32;

template <int kK, bool kSplitOutput, bool kCodebook = false, bool kPipeline = false,
          bool kQuad = false>
__global__ __launch_bounds__(kBlockThreads) void q2_gdn_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ a,
    __nv_bfloat16* __restrict__ b, std::int32_t n, std::int32_t n_split, std::int32_t a_row0,
    std::int32_t b_row0) {
    constexpr int kGroupK    = Q2RowSplitStorage::kGroupK;
    constexpr int kGroups    = kK / kGroupK;
    constexpr int kCodeBytes = Q2RowSplitStorage::kCodeBytesPerGroup;
    constexpr int kStages    = 3;
    constexpr int kPrefetch  = kStages - 1;
    constexpr int kTiles     = kGroups / 16;
    static_assert(!kPipeline || !kCodebook, "pipeline port is lattice-only");
    static_assert(!kPipeline || kGroups % 16 == 0, "K must be a multiple of 1024");
    static_assert(!(kCodebook && kQuad), "pair and quad arms are exclusive");

    __shared__ float s_cbook[16][2];
    __shared__ float s_qbook[256][4];
    __shared__ __align__(16) uint4 s_pcode[kWarpsPerBlock][kStages][16];
    __shared__ __align__(16) uint4 s_psc[kWarpsPerBlock][kStages][2];
    if constexpr (kCodebook) {
        q2_cbook_stage_table(s_cbook);
        __syncthreads();
    } else if constexpr (kQuad) {
        q2_quad_stage_table(s_qbook);
        __syncthreads();
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= n) { return; }

    const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(row) * kGroups * kCodeBytes;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * kGroups;

    float acc_arr[1] = {0.0f};
    if constexpr (kPipeline) {
#pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            if (p < kTiles) {
                q2_pipe_issue_tile(s_pcode[warp][p], s_psc[warp][p],
                                   reinterpret_cast<const std::uint8_t*>(row_codes),
                                   reinterpret_cast<const std::uint8_t*>(row_scales), p, lane);
            } else {
                pipe_commit();
            }
        }
#pragma unroll 1
        for (int tile = 0; tile < kTiles; ++tile) {
            const int fetch = tile + kPrefetch;
            if (fetch < kTiles) {
                const int buf = fetch % kStages;
                q2_pipe_issue_tile(s_pcode[warp][buf], s_psc[warp][buf],
                                   reinterpret_cast<const std::uint8_t*>(row_codes),
                                   reinterpret_cast<const std::uint8_t*>(row_scales), fetch,
                                   lane);
            } else {
                pipe_commit();
            }
            pipe_wait<kPrefetch>();
            __syncwarp();
            const int buf = tile % kStages;
            q2_pipe_consume_tile<kK, 1>(x, s_pcode[warp][buf], s_psc[warp][buf], tile, lane, 0,
                                        1, acc_arr);
            __syncwarp();
        }
    } else {
#pragma unroll 1
        for (int g = 0; g < kGroups; ++g) {
            const float scale = __half2float(__ushort_as_half(row_scales[g]));
            const std::size_t xg   = static_cast<std::size_t>(g) * kGroupK;
            if constexpr (kQuad) {
                const int e_lo = row_codes[static_cast<std::size_t>(g) * kCodeBytes + (lane >> 2)];
                const int e_hi = row_codes[static_cast<std::size_t>(g) * kCodeBytes + 8 + (lane >> 2)];
                acc_arr[0] = fmaf(s_qbook[e_lo][lane & 3] * scale,
                                  __bfloat162float(x[xg + lane]),
                                  fmaf(s_qbook[e_hi][lane & 3] * scale,
                                       __bfloat162float(x[xg + lane + 32]), acc_arr[0]));
            } else if constexpr (kCodebook) {
                const std::uint8_t cb = row_codes[static_cast<std::size_t>(g) * kCodeBytes + (lane >> 1)];
                const int entry       = (lane & 1) ? ((cb >> 4) & 0xF) : (cb & 0xF);
                const float2 e        = *reinterpret_cast<const float2*>(&s_cbook[entry][0]);
                acc_arr[0] = fmaf(e.x * scale, __bfloat162float(x[xg + 2 * lane]),
                                  fmaf(e.y * scale, __bfloat162float(x[xg + 2 * lane + 1]), acc_arr[0]));
            } else {
                const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * kCodeBytes;
                const float w0         = q2_decode_one(cg, lane, scale);
                const float w1         = q2_decode_one(cg, lane + 32, scale);
                acc_arr[0]             = fmaf(w0, __bfloat162float(x[xg + lane]), acc_arr[0]);
                acc_arr[0]             = fmaf(w1, __bfloat162float(x[xg + lane + 32]), acc_arr[0]);
            }
        }
    }
    float acc = acc_arr[0];

    acc = starlight::ops::warp_reduce_sum(acc);
    if (lane != 0) { return; }
    if constexpr (kSplitOutput) {
        if (row < n_split) {
            a[row - a_row0] = __float2bfloat16_rn(acc);
        } else {
            b[row - b_row0] = __float2bfloat16_rn(acc);
        }
    } else {
        a[row - a_row0] = __float2bfloat16_rn(acc);
    }
}

inline std::int32_t ld_of(const Tensor& t) {
    return static_cast<std::int32_t>(t.nb[1] / sizeof(__nv_bfloat16));
}

}

void q2_gdn_input_independent_launch(const Tensor& x, const Weight& qk_weight,
                                     const Weight& value_z_weight, Tensor& qk, Tensor& value,
                                     Tensor& z, cudaStream_t stream) {
    const std::int32_t T    = x.ne[1];
    auto* qk_out            = static_cast<__nv_bfloat16*>(qk.data);
    auto* value_out         = static_cast<__nv_bfloat16*>(value.data);
    auto* z_out             = static_cast<__nv_bfloat16*>(z.data);
    if (qk.ne[0] != kQkRows || value.ne[0] != kValueRows || z.ne[0] != kValueRows || T < 1) {
        throw std::invalid_argument("Q2 GDN independent launch: unregistered geometry");
    }

    if (T == 1) {
        const bool cbook = q2_pair_codebook_env_on();
        const bool pipe = !cbook && q2_simt_pipeline_env_on();
        if (pipe) {
            q2_gdn_gemv_kernel<kHidden, false, false, true>
                <<<kQkRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(qk_weight.qdata),
                    static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr,
                    kQkRows, 0, 0, 0);
            CUDA_CHECK(cudaGetLastError());
            q2_gdn_gemv_kernel<kHidden, true, false, true>
                <<<kValueZRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(value_z_weight.qdata),
                    static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out,
                    kValueZRows, kValueRows, 0, 0);
        } else if (q2_quad_codebook_env_on()) {
            q2_gdn_gemv_kernel<kHidden, false, false, false, true>
                <<<kQkRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(qk_weight.qdata),
                    static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr,
                    kQkRows, 0, 0, 0);
            CUDA_CHECK(cudaGetLastError());
            q2_gdn_gemv_kernel<kHidden, true, false, false, true>
                <<<kValueZRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(value_z_weight.qdata),
                    static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out,
                    kValueZRows, kValueRows, 0, 0);
        } else if (cbook) {
            q2_gdn_gemv_kernel<kHidden, false, true>
                <<<kQkRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(qk_weight.qdata),
                    static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr,
                    kQkRows, 0, 0, 0);
            CUDA_CHECK(cudaGetLastError());
            q2_gdn_gemv_kernel<kHidden, true, true>
                <<<kValueZRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(value_z_weight.qdata),
                    static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out,
                    kValueZRows, kValueRows, 0, 0);
        } else {
            q2_gdn_gemv_kernel<kHidden, false>
                <<<kQkRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(qk_weight.qdata),
                    static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr,
                    kQkRows, 0, 0, 0);
            CUDA_CHECK(cudaGetLastError());
            q2_gdn_gemv_kernel<kHidden, true><<<kValueZRows / kWarpsPerBlock, kBlockThreads, 0,
                                                stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(value_z_weight.qdata),
                static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out,
                kValueZRows, kValueRows, 0, 0);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    q2_rowsplit_gemm_simt_launch_kernel<kHidden, false>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(qk_weight.qdata),
        static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr, kQkRows, 0, 0,
        ld_of(qk), 0, 0, T, stream);
    q2_rowsplit_gemm_simt_launch_kernel<kHidden, true>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(value_z_weight.qdata),
        static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out, kValueZRows,
        kValueRows, 0, ld_of(value), 0, ld_of(z), T, stream);
}

void q2_gdn_input_simt_launch(const Tensor& x, const Weight& qk_weight,
                              const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                              cudaStream_t stream) {
    const std::int32_t T        = x.ne[1];
    const std::int32_t qkv_rows = qkv.ne[0];
    if (qkv_rows != kQkRows + kValueRows || z.ne[0] != kValueRows || T < 1) {
        throw std::invalid_argument("Q2 GDN SIMT launch: unregistered geometry");
    }
    Tensor qk    = qkv.slice(0, 0, kQkRows);
    Tensor value = qkv.slice(0, kQkRows, kValueRows);
    q2_gdn_input_independent_launch(x, qk_weight, value_z_weight, qk, value, z, stream);
}

}
