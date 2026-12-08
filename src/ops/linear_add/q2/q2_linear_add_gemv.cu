#include "ops/linear_add/q2/q2_linear_add_kernels.h"

#include "starlight/ops/linear.h"
#include "core/device.h"
#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"
#include "ops/linear/q2/q2_mma_launch.h"
#include "core/route_print.h"
#include "ops/linear/q2/q2_rowsplit_gemv.cuh"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q2/q2_mma_store_geometry.h"
#include "core/multi_gpu/tp_env.h"
#include "ops/linear_add/q2/q2_linear_add_plan.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace starlight::ops::detail {

void q2_linear_add_gemv_residual_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                        cudaStream_t stream) {
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* out          = static_cast<__nv_bfloat16*>(residual_out.data);

    if (w.n == 5120 && w.k == 6144 && w.padded_shape[1] == 6144) {
        q2_rowsplit_gemv_launch_kernel<5120, 6144, true>(xp, codes, scales, out, stream);
    } else if (w.n == 5120 && w.k == 17408 && w.padded_shape[1] == 17408) {
        q2_rowsplit_gemv_launch_kernel<5120, 17408, true>(xp, codes, scales, out, stream);
    } else if (w.n == 5120 && w.k == 3072 && w.padded_shape[1] == 3072) {
        q2_rowsplit_gemv_launch_kernel<5120, 3072, true>(xp, codes, scales, out, stream);
    } else if (w.n == 5120 && w.k == 8704 && w.padded_shape[1] == 8704) {
        q2_rowsplit_gemv_launch_kernel<5120, 8704, true>(xp, codes, scales, out, stream);
    } else {
        throw std::invalid_argument("q2 linear_add GEMV: unsupported exact shape");
    }
    CUDA_CHECK(cudaGetLastError());
}

void q2_linear_add_gemm_simt_residual_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                            cudaStream_t stream) {
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* out          = static_cast<__nv_bfloat16*>(residual_out.data);
    const std::int32_t T = x.ne[1];
    if (w.n == 5120 && w.k == 6144 && w.padded_shape[1] == 6144) {
        q2_rowsplit_gemm_simt_launch_kernel<6144, false, true>(xp, codes, scales, out, nullptr, w.n,
                                                               w.n, 0, w.n, 0, 0, T, stream);
    } else if (w.n == 5120 && w.k == 17408 && w.padded_shape[1] == 17408) {
        q2_rowsplit_gemm_simt_launch_kernel<17408, false, true>(xp, codes, scales, out, nullptr, w.n,
                                                                w.n, 0, w.n, 0, 0, T, stream);
    } else if (w.n == 5120 && w.k == 3072 && w.padded_shape[1] == 3072) {
        q2_rowsplit_gemm_simt_launch_kernel<3072, false, true>(xp, codes, scales, out, nullptr, w.n,
                                                               w.n, 0, w.n, 0, 0, T, stream);
    } else if (w.n == 5120 && w.k == 8704 && w.padded_shape[1] == 8704) {
        q2_rowsplit_gemm_simt_launch_kernel<8704, false, true>(xp, codes, scales, out, nullptr, w.n,
                                                               w.n, 0, w.n, 0, 0, T, stream);
    } else {
        throw std::invalid_argument("q2 linear_add GEMM: unsupported exact shape");
    }
    CUDA_CHECK(cudaGetLastError());
}

void q2_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                cudaStream_t stream) {
    if (policy != LinearPolicy::A16Only) {
        throw std::invalid_argument("Q2 linear admits only A16");
    }
    if (w.qtype != QType::Q2G64_F16S || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear: weight must be Q2G64_F16S row-split");
    }
    const bool aligned = (reinterpret_cast<std::uintptr_t>(x.data) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(out.data) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w.qdata) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w.scales) & 15) == 0;
    if (!aligned) {
        throw std::invalid_argument("linear: Q2 requires 16-byte x/out/code/scale alignment");
    }
    const bool gdn_pair_shape =
        q2_gdn_pair_family_nk(w.n, w.k) && w.padded_shape[1] == w.k;
    if (x.ne[1] > 1) {
        const Q2PrefillRoute route =
            q2_prefill_route(w.n, w.k, w.padded_shape[1], x.ne[1]);
        if (route == Q2PrefillRoute::MmaPrefill) {
            const bool c128_arm =
                q2_mma_c128_verify_switch_on() &&
                q2_mma_c128_verify_admits_t(w.n, w.k, x.ne[1]);
            const bool c16pair_arm = !c128_arm && q2_mma_c16pair_switch_on() &&
                                     q2_mma_c16pair_admits_t(w.n, w.k, x.ne[1]);
            if (c128_arm) {
                starlight::route_print_once(
                    "q2_gdn_pair: ACCEPT route=%s format=Q2G64_F16S door=linear_add/q2 n=%d k=%d T=%d arm=%s",
                    kQ2MmaC128VerifyScheduleName, w.n, w.k, x.ne[1],
                    std::getenv("STARLIGHT_Q2_MMA_C128_VERIFY") ? "served-explicit-on" : "served-default-on");
                launch_q2_mma_prefill_c128verify(x, w, out, stream);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (c16pair_arm) {
                starlight::route_print_once(
                    "q2_gdn_pair: ACCEPT route=%s format=Q2G64_F16S door=linear_add/q2 n=%d k=%d T=%d arm=draft-explicit-on",
                    kQ2MmaC16PairScheduleName, w.n, w.k, x.ne[1]);
                launch_q2_mma_prefill_r64c16_store(x, w, out, stream);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            launch_q2_mma_prefill_r64c16_store(x, w, out, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (route == Q2PrefillRoute::Sealed) {
            throw std::invalid_argument(
                "linear: Q2 GEMV is T=1 only (no Q2 prefill route built)");
        }
        const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
        const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
        const auto* scales = static_cast<const std::uint16_t*>(w.scales);
        auto* outp         = static_cast<__nv_bfloat16*>(out.data);
        const std::int32_t out_ld =
            static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
        const std::int32_t T      = x.ne[1];
        if (gdn_pair_shape) {
            starlight::route_print_once(
                "q2_gdn_pair: SIMT-INTERIM route=q2_rowsplit_gemm_simt<5120> format=Q2G64_F16S door=linear_add/q2 n=%d k=%d T=%d why=%s",
                w.n, w.k, T,
                starlight::env_flag(kQ2MmaPairDoorSwitch, true)
                    ? "shape-not-in-pair-door" : "fixture-off(k5120-door)");
            q2_rowsplit_gemm_simt_launch_kernel<5120, false>(
                xp, codes, scales, outp, nullptr, w.n, 0, 0, out_ld, 0, 0, T, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        switch (w.k) {
        case 6144:
            q2_rowsplit_gemm_simt_launch_kernel<6144, false>(
                xp, codes, scales, outp, nullptr, w.n, w.n, 0, out_ld, 0, 0, T, stream);
            break;
        case 17408:
            q2_rowsplit_gemm_simt_launch_kernel<17408, false>(
                xp, codes, scales, outp, nullptr, w.n, w.n, 0, out_ld, 0, 0, T, stream);
            break;
        case 3072:
            q2_rowsplit_gemm_simt_launch_kernel<3072, false>(
                xp, codes, scales, outp, nullptr, w.n, w.n, 0, out_ld, 0, 0, T, stream);
            break;
        default:
            q2_rowsplit_gemm_simt_launch_kernel<8704, false>(
                xp, codes, scales, outp, nullptr, w.n, w.n, 0, out_ld, 0, 0, T, stream);
            break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool supported_shape =
        w.n == 5120 && (w.k == 17408 || w.k == 6144 || w.k == 8704 || w.k == 3072) &&
        w.padded_shape[1] == w.k;
    if (!supported_shape && !gdn_pair_shape) {
        throw std::invalid_argument("linear: unsupported Q2 shape");
    }
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* outp         = static_cast<__nv_bfloat16*>(out.data);
    if (gdn_pair_shape) {
        q2_rowsplit_gemv_launch_rows<12288, 5120>(xp, codes, scales, outp, w.n, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (w.n == 5120 && w.k == 6144 && w.padded_shape[1] == 6144) {
        q2_rowsplit_gemv_launch_kernel<5120, 6144, false>(xp, codes, scales, outp, stream);
    } else if (w.n == 5120 && w.k == 17408 && w.padded_shape[1] == 17408) {
        q2_rowsplit_gemv_launch_kernel<5120, 17408, false>(xp, codes, scales, outp, stream);
    } else if (w.n == 5120 && w.k == 3072 && w.padded_shape[1] == 3072) {
        q2_rowsplit_gemv_launch_kernel<5120, 3072, false>(xp, codes, scales, outp, stream);
    } else if (w.n == 5120 && w.k == 8704 && w.padded_shape[1] == 8704) {
        q2_rowsplit_gemv_launch_kernel<5120, 8704, false>(xp, codes, scales, outp, stream);
    } else {
        throw std::invalid_argument("linear: Q2 GEMV admitted by gate but no arm — parity broken");
    }
    CUDA_CHECK(cudaGetLastError());
}

}
