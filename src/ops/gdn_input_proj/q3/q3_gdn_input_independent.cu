#include "ops/gdn_input_proj/q3/q3_gdn_input_kernels.h"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q3/q3_rowsplit_gemv_pipe.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_verify_f8mma_config.h"
#include "ops/linear/q4/q4_xf8s_planes.h"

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

template <int kK, bool kSplitOutput>
__global__ __launch_bounds__(kBlockThreads) void q3_gdn_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ a,
    __nv_bfloat16* __restrict__ b, std::int32_t n, std::int32_t n_split, std::int32_t a_row0,
    std::int32_t b_row0) {
    constexpr int kGroupK = Q3RowSplitStorage::kGroupK;
    constexpr int kGroups = kK / kGroupK;
    constexpr int kCodeBytes = Q3RowSplitStorage::kCodeBytesPerGroup;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= n) { return; }

    const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(row) * kGroups * kCodeBytes;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * kGroups;

    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        const float scale = __half2float(__ushort_as_half(row_scales[g]));
        const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * kCodeBytes;
        const float w0         = q3_decode_one(cg, lane, scale);
        const float w1         = q3_decode_one(cg, lane + 32, scale);
        const std::size_t xg   = static_cast<std::size_t>(g) * kGroupK;
        acc                    = fmaf(w0, __bfloat162float(x[xg + lane]), acc);
        acc                    = fmaf(w1, __bfloat162float(x[xg + lane + 32]), acc);
    }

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

Weight q3_row_view_weight(const Weight& block, std::int32_t row_begin, std::int32_t row_count) {
    if (block.layout != QuantLayout::RowSplit || block.qtype != QType::Q3G64_F16S ||
        row_begin < 0 || row_count <= 0 || row_begin + row_count > block.n ||
        block.qdata == nullptr || block.scales == nullptr) {
        throw std::logic_error("q3 gdn seam P1: invalid row view");
    }
    const std::int64_t groups =
        static_cast<std::int64_t>(block.padded_shape[1]) / Q3RowSplitStorage::kGroupK;
    const std::int64_t code_pitch =
        groups * static_cast<std::int64_t>(qtype_rowsplit_plane_geometry(block.qtype)
                                               .code_bytes_per_group);
    const std::int64_t scale_pitch = groups * Q3RowSplitStorage::kScaleBytesPerGroup;
    Weight v                       = block;
    v.qdata   = static_cast<const std::uint8_t*>(block.qdata) + row_begin * code_pitch;
    v.scales  = static_cast<const std::uint8_t*>(block.scales) + row_begin * scale_pitch;
    v.n       = row_count;
    v.shape[0]          = row_count;
    v.padded_shape[0]   = row_count;
    return v;
}

}

void q3_gdn_input_independent_launch(const Tensor& x, const Weight& qk_weight,
                                     const Weight& value_z_weight, Tensor& qk, Tensor& value,
                                     Tensor& z, cudaStream_t stream, WorkspaceArena* workspace) {
    const std::int32_t T    = x.ne[1];
    auto* qk_out            = static_cast<__nv_bfloat16*>(qk.data);
    auto* value_out         = static_cast<__nv_bfloat16*>(value.data);
    auto* z_out             = static_cast<__nv_bfloat16*>(z.data);
    if (qk.ne[0] != kQkRows || value.ne[0] != kValueRows || z.ne[0] != kValueRows || T < 1) {
        throw std::invalid_argument("Q3 GDN independent launch: unregistered geometry");
    }

    if (T == 1) {
        if (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)) {
            const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
            const Weight v_view = q3_row_view_weight(value_z_weight, 0, kValueRows);
            const Weight z_view = q3_row_view_weight(value_z_weight, kValueRows, kValueRows);
            q3_rowsplit_gemv_pipe_launch<kQkRows, kHidden, false>(
                xp, static_cast<const std::uint8_t*>(qk_weight.qdata),
                static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, stream);
            q3_rowsplit_gemv_pipe_launch<kValueRows, kHidden, false>(
                xp, static_cast<const std::uint8_t*>(v_view.qdata),
                static_cast<const std::uint16_t*>(v_view.scales), value_out, stream);
            q3_rowsplit_gemv_pipe_launch<kValueRows, kHidden, false>(
                xp, static_cast<const std::uint8_t*>(z_view.qdata),
                static_cast<const std::uint16_t*>(z_view.scales), z_out, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        q3_gdn_gemv_kernel<kHidden, false><<<kQkRows / kWarpsPerBlock, kBlockThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(qk_weight.qdata),
            static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr, kQkRows, 0, 0,
            0);
        CUDA_CHECK(cudaGetLastError());
        q3_gdn_gemv_kernel<kHidden, true><<<kValueZRows / kWarpsPerBlock, kBlockThreads, 0,
                                            stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(value_z_weight.qdata),
            static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out,
            kValueZRows, kValueRows, 0,
            kValueRows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const std::int32_t k = x.ne[0];
    if (workspace != nullptr &&
        starlight::env_flag("STARLIGHT_Q3_VERIFY_F8MMA", q3_verify_f8mma_default_on()) &&
        q3_verify_f8mma_admits_t(T) && q4_verify_f8mma_admits_shape(k)) {
        starlight::route_print_once(
            "gdn_input_proj: ACCEPT route=q3_verify_f8mma_r8 format=Q3G64_F16S "
            "door=gdn_input_proj/q3-seam t=%d k=%d qk=%d vz=%d",
            T, k, qk.ne[0], value_z_weight.n);
        auto       scope = workspace->scope();
        Xf8sPlanes rpl;
        launch_q3_verify_f8mma(x, qk_weight, qk, stream, workspace, &rpl);
        launch_q3_verify_f8mma(x, q3_row_view_weight(value_z_weight, 0, kValueRows), value,
                               stream, workspace, &rpl);
        launch_q3_verify_f8mma(x, q3_row_view_weight(value_z_weight, kValueRows, kValueRows), z,
                               stream, workspace, &rpl);
        return;
    }

    q2_rowsplit_gemm_simt_launch_kernel<kHidden, false, false, Q3RowsplitSimtCodec>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(qk_weight.qdata),
        static_cast<const std::uint16_t*>(qk_weight.scales), qk_out, nullptr, kQkRows, 0, 0,
        ld_of(qk), 0, 0, T, stream);
    q2_rowsplit_gemm_simt_launch_kernel<kHidden, true, false, Q3RowsplitSimtCodec>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(value_z_weight.qdata),
        static_cast<const std::uint16_t*>(value_z_weight.scales), value_out, z_out, kValueZRows,
        kValueRows, 0, ld_of(value), kValueRows, ld_of(z), T, stream);
}

void q3_gdn_input_simt_launch(const Tensor& x, const Weight& qk_weight,
                              const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                              cudaStream_t stream, WorkspaceArena* workspace) {
    const std::int32_t T        = x.ne[1];
    const std::int32_t qkv_rows = qkv.ne[0];
    if (qkv_rows != kQkRows + kValueRows || z.ne[0] != kValueRows || T < 1) {
        throw std::invalid_argument("Q3 GDN SIMT launch: unregistered geometry");
    }
    Tensor qk    = qkv.slice(0, 0, kQkRows);
    Tensor value = qkv.slice(0, kQkRows, kValueRows);
    q3_gdn_input_independent_launch(x, qk_weight, value_z_weight, qk, value, z, stream,
                                    workspace);
}

}
