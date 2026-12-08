#include "ops/linear_add/q3/q3_linear_add_kernels.h"

#include "ops/gdn_input_proj/q3/q3_gdn_input_kernels.h"

#include "starlight/ops/linear.h"
#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q3/q3_linear_small_t_mma.h"
#include "ops/linear/q3/q3_mma_launch.h"
#include "ops/linear/q3/q3_rowsplit_gemv.cuh"
#include "ops/linear/q3/q3_rowsplit_gemv_pipe.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_simt.cuh"
#include "ops/shape/tier_shape_table.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace starlight::ops::detail {

void q3_linear_add_gemv_residual_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                        cudaStream_t stream) {
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* out          = static_cast<__nv_bfloat16*>(residual_out.data);
    using namespace shape_table;
    if (!q3_linear_add_admits_shape(w.n, w.k, w.padded_shape[1])) {
        throw std::invalid_argument("q3 linear_add GEMV: unsupported exact shape");
    }
    if (w.k == kQ3AttnGdnK_W1) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3AttnGdnK_W1, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3AttnGdnK_W1, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3AttnGdnK_W2) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3AttnGdnK_W2, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3AttnGdnK_W2, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3AttnGdnK_W4) {
        q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3AttnGdnK_W4, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3DownK_W1) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3DownK_W1, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3DownK_W1, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3DownK_W2) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3DownK_W2, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3DownK_W2, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3DownK_W4) {
        q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3DownK_W4, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsAttnQkW1) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsAttnQkW1, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsAttnQkW2) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsAttnQkW2, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsAttnQkW4) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsAttnQkW4, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsQkW1) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsQkW1, kQ3VerifyK, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsQkW1, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsQkW2) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsQkW2, kQ3VerifyK, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsQkW2, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsQkW4) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsQkW4, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsVzW1) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsVzW1, kQ3VerifyK, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsVzW1, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsVzW2) {
        starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
            ? q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsVzW2, kQ3VerifyK, true>(xp, codes, scales, out, stream)
            : q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsVzW2, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsVzW4) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsVzW4, kQ3VerifyK, true>(xp, codes, scales, out, stream);
    } else {
        throw std::invalid_argument("q3 linear_add GEMV: admitted by table but no arm — parity broken");
    }
    CUDA_CHECK(cudaGetLastError());
}

void q3_linear_add_gemm_simt_residual_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                            cudaStream_t stream) {
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* out          = static_cast<__nv_bfloat16*>(residual_out.data);
    const std::int32_t T = x.ne[1];
    using namespace shape_table;
    if (!q3_linear_add_admits_shape(w.n, w.k, w.padded_shape[1])) {
        throw std::invalid_argument("q3 linear_add GEMM: unsupported exact shape");
    }
    if (w.k == kQ3AttnGdnK_W1) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3AttnGdnK_W1, true>(xp, codes, scales, out, w.n, T, stream);
    } else if (w.k == kQ3AttnGdnK_W2) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3AttnGdnK_W2, true>(xp, codes, scales, out, w.n, T, stream);
    } else if (w.k == kQ3AttnGdnK_W4) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3AttnGdnK_W4, true>(xp, codes, scales, out, w.n, T, stream);
    } else if (w.k == kQ3DownK_W1) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3DownK_W1, true>(xp, codes, scales, out, w.n, T, stream);
    } else if (w.k == kQ3DownK_W2) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3DownK_W2, true>(xp, codes, scales, out, w.n, T, stream);
    } else if (w.k == kQ3DownK_W4) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3DownK_W4, true>(xp, codes, scales, out, w.n, T, stream);
    } else if (w.k == kQ3VerifyK) {
        q3_rowsplit_gemm_simt_launch_kernel<kQ3VerifyK, true>(xp, codes, scales, out, w.n, T, stream);
    } else {
        throw std::invalid_argument("q3 linear_add GEMM: admitted by table but no arm — parity broken");
    }
    CUDA_CHECK(cudaGetLastError());
}

void q3_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                cudaStream_t stream) {
    if (policy != LinearPolicy::A16Only) {
        throw std::invalid_argument("Q3 linear admits only A16");
    }
    if (w.qtype != QType::Q3G64_F16S || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear: weight must be Q3G64_F16S row-split");
    }
    const bool aligned = (reinterpret_cast<std::uintptr_t>(x.data) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(out.data) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w.qdata) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w.scales) & 15) == 0;
    if (!aligned) {
        throw std::invalid_argument("linear: Q3 requires 16-byte x/out/code/scale alignment");
    }
    const bool supported_shape = shape_table::q3_linear_add_admits_shape(w.n, w.k,
                                                                         w.padded_shape[1]);
    if (!supported_shape) {
        throw std::invalid_argument("linear: unsupported Q3 shape (n=" +
                                    std::to_string(w.n) + " k=" + std::to_string(w.k) +
                                    " padded=" + std::to_string(w.padded_shape[1]) + ")");
    }
    const std::int32_t T = x.ne[1];
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* outp         = static_cast<__nv_bfloat16*>(out.data);
    using namespace shape_table;
    if (T <= 1) {
        if (w.k == kQ3AttnGdnK_W1) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3AttnGdnK_W1, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3AttnGdnK_W1, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3AttnGdnK_W2) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3AttnGdnK_W2, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3AttnGdnK_W2, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3AttnGdnK_W4) {
            q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3AttnGdnK_W4, false>(xp, codes, scales, outp, stream);
        } else if (w.k == kQ3DownK_W1) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3DownK_W1, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3DownK_W1, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3DownK_W2) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3Rows, kQ3DownK_W2, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3DownK_W2, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3DownK_W4) {
            q3_rowsplit_gemv_launch_kernel<kQ3Rows, kQ3DownK_W4, false>(xp, codes, scales, outp, stream);
        } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsAttnQkW1) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsAttnQkW1, kQ3VerifyK, false>(xp, codes, scales, outp, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsAttnQkW2) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsAttnQkW2, kQ3VerifyK, false>(xp, codes, scales, outp, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsAttnQkW4) {
        q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsAttnQkW4, kQ3VerifyK, false>(xp, codes, scales, outp, stream);
    } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsQkW1) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsQkW1, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsQkW1, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsQkW2) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsQkW2, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsQkW2, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsQkW4) {
            q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsQkW4, kQ3VerifyK, false>(xp, codes, scales, outp, stream);
        } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsVzW1) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsVzW1, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsVzW1, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsVzW2) {
            (starlight::env_flag("STARLIGHT_Q3_GEMV_PIPE", true)
                 ? (q3_rowsplit_gemv_pipe_launch<kQ3VerifyRowsVzW2, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0)
                 : (q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsVzW2, kQ3VerifyK, false>(xp, codes, scales, outp, stream), 0));
        } else if (w.k == kQ3VerifyK && w.n == kQ3VerifyRowsVzW4) {
            q3_rowsplit_gemv_launch_kernel<kQ3VerifyRowsVzW4, kQ3VerifyK, false>(xp, codes, scales, outp, stream);
        } else {
            throw std::invalid_argument("linear: Q3 GEMV admitted by table but no arm — parity broken");
        }
    } else {
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true)
            && q3_mma_prefill_admits(w.n, w.k)
            && q3_linear_small_t_over_prefill_switch_on()
            && try_q3_linear_small_t_mma(x, w, out, stream, false)) {
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true)
            && q3_mma_c128_verify_switch_on()
            && q3_mma_c128_verify_admits_t(w.n, w.k, T)) {
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=%s format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d arm=%s prefill_wave=%s",
                kQ3MmaC128VerifyScheduleName, w.n, w.k, T,
                std::getenv("STARLIGHT_Q3_MMA_C128_VERIFY") != nullptr ? "served-explicit-on"
                                                                    : "served-default-on",
                q3_prefill_wave_arm_active(w) ? "on" : "off");
            launch_q3_mma_prefill_c128verify(x, w, out, stream);
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true)
            && q3_mma_pair_ksplit_switch_on()
            && q3_mma_pair_ksplit_admits_t(w.n, w.k, T, w.padded_shape[1])) {
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=%s format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d arm=%s cg_stage=%s prmt=%s cross=%d",
                kQ3MmaPairKSplitScheduleName, w.n, w.k, T,
                std::getenv("STARLIGHT_Q3_MMA_PAIR_KSPLIT") != nullptr ? "ksplit-explicit-on"
                                                                    : "ksplit-impossible-default-off",
                q3_mma_cg_stage_switch_on() ? "cg" : "ca",
                q3_mma_prmt_stage_switch_on() ? "on" : "off",
                q3_pair_cross_split_factor(w, T));
            launch_q3_mma_pair_ksplit(x, w, out, stream);
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true)
            && q3_mma_pair_narrow_switch_on()
            && q3_mma_pair_narrow_admits_t(w.n, w.k, T)) {
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=%s format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d arm=%s",
                kQ3MmaPairNarrowScheduleName, w.n, w.k, T,
                std::getenv("STARLIGHT_Q3_MMA_PAIR_NARROW") != nullptr ? "narrow-explicit-on"
                                                                    : "narrow-impossible-default-off");
            launch_q3_mma_pair_narrow(x, w, out, stream);
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true)
            && q3_mma_c16pair_switch_on()
            && q3_mma_c16pair_admits_t(w.n, w.k, T)) {
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=%s format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d arm=%s cg_stage=%s prmt=%s",
                kQ3MmaC16PairScheduleName, w.n, w.k, T,
                std::getenv("STARLIGHT_Q3_MMA_C16_PAIR") != nullptr ? "draft-explicit-on"
                                                                 : "draft-impossible-default-off",
                q3_mma_cg_stage_switch_on() ? "cg" : "ca",
                q3_mma_prmt_stage_switch_on() ? "on" : "off");
            launch_q3_mma_pair_c16(x, w, out, stream);
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true)
            && q3_mma_prefill_wide_switch_on()
            && q3_mma_prefill_admits(w.n, w.k)) {
            const bool ksc8_wanted = q3_wide_ksc8_switch_on();
            const int wide_ks = q3_wide_ksplit_factor(w);
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=%s format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d arm=%s cg_stage=%s prmt=%s ksplit4=%s ksc8=%s tma=%s",
                kQ3MmaPrefillWideScheduleName, w.n, w.k, T,
                std::getenv("STARLIGHT_Q3_MMA_PREFILL_WIDE") != nullptr
                    ? "wide-explicit-on"
                    : "wide-impossible-default-off",
                q3_mma_cg_stage_switch_on() ? "cg" : "ca",
                q3_mma_prmt_stage_switch_on() ? "on" : "off",
                q3_wide_ksplit_route_active(w, T) ? "on" : "off",
                !ksc8_wanted ? "off" : (wide_ks == 8 ? "on" : "fallback"),
                q3_wide_tma_switch_on() ? "on" : "off");
            launch_q3_mma_prefill_wide(x, w, out, stream);
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true) && q3_mma_prefill_admits(w.n, w.k)) {
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=q3_mma_prefill_r64c16 format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d cg_stage=%s prmt=%s",
                w.n, w.k, T, q3_mma_cg_stage_switch_on() ? "cg" : "ca",
                q3_mma_prmt_stage_switch_on() ? "on" : "off");
            launch_q3_mma_prefill_r64c16(x, w, out, stream);
            return;
        }
        if (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true) && try_q3_linear_small_t_mma(x, w, out, stream)) {
            return;
        }
        starlight::route_print_once(
            "q3_linear_add: SIMT-INTERIM route=q3_rowsplit_gemm_simt format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d mma_switch=%d c128_switch=%d c16pair_switch=%d wide_switch=%d ksplit_switch=%d cg_stage_switch=%d prmt_switch=%d prefill_admits=%d",
            w.n, w.k, T, starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true) ? 1 : 0,
            q3_mma_c128_verify_switch_on() ? 1 : 0, q3_mma_c16pair_switch_on() ? 1 : 0,
            q3_mma_prefill_wide_switch_on() ? 1 : 0,
            q3_mma_pair_ksplit_switch_on() ? 1 : 0,
            q3_mma_cg_stage_switch_on() ? 1 : 0,
            q3_mma_prmt_stage_switch_on() ? 1 : 0,
            q3_mma_prefill_admits(w.n, w.k) ? 1 : 0);
        if (w.k == kQ3AttnGdnK_W1) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3AttnGdnK_W1, false>(xp, codes, scales, outp, w.n, T, stream);
        } else if (w.k == kQ3AttnGdnK_W2) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3AttnGdnK_W2, false>(xp, codes, scales, outp, w.n, T, stream);
        } else if (w.k == kQ3AttnGdnK_W4) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3AttnGdnK_W4, false>(xp, codes, scales, outp, w.n, T, stream);
        } else if (w.k == kQ3DownK_W1) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3DownK_W1, false>(xp, codes, scales, outp, w.n, T, stream);
        } else if (w.k == kQ3DownK_W2) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3DownK_W2, false>(xp, codes, scales, outp, w.n, T, stream);
        } else if (w.k == kQ3DownK_W4) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3DownK_W4, false>(xp, codes, scales, outp, w.n, T, stream);
        } else if (w.k == kQ3VerifyK) {
            q3_rowsplit_gemm_simt_launch_kernel<kQ3VerifyK, false>(xp, codes, scales, outp, w.n, T, stream);
        } else {
            throw std::invalid_argument("linear: Q3 GEMM admitted by table but no arm — parity broken");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

}
