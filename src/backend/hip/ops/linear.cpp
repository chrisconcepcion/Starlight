#include "backend/hip/ops/linear.h"
#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/qgemm_wmma.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"
#include "starlight/ops/linear_scope.h"
#include "backend/hip/ops/qlow_g64_gemv.h"
#include "backend/hip/ops/q4_dot4_gemv.h"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_shadow.h"
#include "ops/linear/iq/iq_format.h"
#include "ops/linear/w8/w8_dispatch.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace starlight::ops {
namespace {

bool prefill_a8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_HIP_PREFILL_A8");
        return e == nullptr || std::string_view(e) != "0";
    }();
    return on;
}

bool aligned16(const void* p) {
    return p != nullptr &&
        (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

bool qgemm_route_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_HIP_QGEMM_WMMA");
        return e == nullptr || std::string_view(e) != "0";
    }();
    return on;
}

template <int K, bool Q5>
__launch_bounds__(detail::q45_gemv::kBlock, 2) __global__
void q45_gemv_t1_kernel(const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
                        const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
                        std::uint16_t* __restrict__ out, int n) {
    constexpr int kGroups = K / detail::q45_gemv::kGroup;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_high   = Q5 ? high + static_cast<std::int64_t>(row) * kGroups * 8 : nullptr;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;

    __shared__ float warp_partial[detail::q45_gemv::kNwarps];
    float acc = detail::q45_gemv::accumulate<K, Q5>(x, row_codes, row_high, row_scales);
    acc       = detail::q45_gemv::reduce(acc, warp_partial);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp == 0 && lane == 0) {
        out[row] = detail::q45_gemv::float_to_bf16_rne(acc);
    }
}

bool launch_q5_gemv_t1(const Tensor& x, const Weight& w, Tensor& out, hipStream_t stream) {
    if (x.ne[1] != 1 || w.qdata == nullptr || w.qhigh == nullptr || w.scales == nullptr) {
        return false;
    }
    const auto* xp = static_cast<const std::uint16_t*>(x.data);
    const auto* codes = static_cast<const std::uint8_t*>(w.qdata);
    const auto* high = static_cast<const std::uint8_t*>(w.qhigh);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    auto* outp = static_cast<std::uint16_t*>(out.data);
    const int n = w.n;

    switch (w.k) {
    case 4096:
        hipLaunchKernelGGL((q45_gemv_t1_kernel<4096, true>), dim3(n),
                           dim3(detail::q45_gemv::kBlock), 0, stream,
                           xp, codes, high, scales, outp, n);
        return true;
    case 5120:
        hipLaunchKernelGGL((q45_gemv_t1_kernel<5120, true>), dim3(n),
                           dim3(detail::q45_gemv::kBlock), 0, stream,
                           xp, codes, high, scales, outp, n);
        return true;
    case 6144:
        hipLaunchKernelGGL((q45_gemv_t1_kernel<6144, true>), dim3(n),
                           dim3(detail::q45_gemv::kBlock), 0, stream,
                           xp, codes, high, scales, outp, n);
        return true;
    case 17408:
        hipLaunchKernelGGL((q45_gemv_t1_kernel<17408, true>), dim3(n),
                           dim3(detail::q45_gemv::kBlock), 0, stream,
                           xp, codes, high, scales, outp, n);
        return true;
    default:
        return false;
    }
}

bool qgemm_route(const Weight& w, std::int64_t tokens) {
    if (!qgemm_route_enabled()) { return false; }
    switch (w.qtype) {
    case QType::Q5G64_F16S:
        return tokens > 1 || (w.k != 4096 && w.k != 5120 && w.k != 6144 && w.k != 17408);
    case QType::Q6G64_F16S:
        return true;
    case QType::Q4G64_F16S:
    case QType::W8G32_F16S:
        return linear_throughput_scope_active() && tokens > 16;
    default:
        return false;
    }
}

void validate_qgemm(const Tensor& x, const Weight& w, const Tensor& out) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned16(x.data) || !aligned16(out.data)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    if (x.ne[2] != 1 || x.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: expected rank-2 [K,T] and [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) { throw std::invalid_argument("linear: invalid weight geometry"); }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1] || x.ne[1] < 1) {
        throw std::invalid_argument(
            "linear: expected [K,T] x [N,K] -> [N,T], got x=[" + std::to_string(x.ne[0]) + "," +
            std::to_string(x.ne[1]) + "] w=[" + std::to_string(w.n) + "," + std::to_string(w.k) +
            "] out=[" + std::to_string(out.ne[0]) + "," + std::to_string(out.ne[1]) + "]");
    }
}

void validate(
    const Tensor& x,
    const Weight& w,
    const Tensor& out) {

    if (x.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "linear: x/out must be BF16");
    }

    if (!x.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument(
            "linear: x/out must be contiguous");
    }

    if (!aligned16(x.data) ||
        !aligned16(out.data)) {
        throw std::invalid_argument(
            "linear: x/out must be non-null and 16-byte aligned");
    }

    if (x.ne[2] != 1 ||
        x.ne[3] != 1 ||
        out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument(
            "linear: expected rank-2 [K,T] and [N,T]");
    }

    if (w.n <= 0 ||
        w.k <= 0) {
        throw std::invalid_argument(
            "linear: invalid weight geometry");
    }

    if (x.ne[0] != w.k ||
        out.ne[0] != w.n ||
        out.ne[1] != x.ne[1]) {
        throw std::invalid_argument(
            "linear: expected [K,T] x [N,K] -> [N,T], got x=[" +
            std::to_string(x.ne[0]) + "," + std::to_string(x.ne[1]) + "] w=[" +
            std::to_string(w.n) + "," + std::to_string(w.k) + "] out=[" +
            std::to_string(out.ne[0]) + "," + std::to_string(out.ne[1]) + "]");
    }

    if (x.ne[1] < 1) {
        throw std::invalid_argument(
            "linear HIP bring-up currently requires T>=1");
    }
    if (w.qtype == QType::W8G32_F16S || w.qtype == QType::NVFP4) {
        if (x.ne[1] > 65535) {
            throw std::invalid_argument(
                "linear HIP bring-up currently supports T=1..65535 for W8/NVFP4");
        }
    } else if (w.qtype == QType::Q4G64_F16S) {
        if (x.ne[1] < 1 || x.ne[1] > 16) {
            throw std::invalid_argument(
                "linear HIP bring-up currently supports T=1..16 for Q4G64 (callers slice longer runs)");
        }
    } else if (w.qtype == QType::Q3G64_F16S || w.qtype == QType::Q2G64_F16S) {
        if (x.ne[1] < 1 || x.ne[1] > hip_backend::ops::kQlowG64MaxTokens) {
            throw std::invalid_argument(
                "linear HIP bring-up currently supports T=1..16 for Q3G64/Q2G64 (callers slice longer runs)");
        }
    } else if (x.ne[1] != 1) {
        throw std::invalid_argument(
            "linear HIP bring-up currently supports T=1, or T>=1 for W8/NVFP4");
    }

    if (w.qtype == QType::W8G32_F16S) {
        if (w.layout != QuantLayout::RowSplit || w.group_size != 32 ||
            w.scale_dtype != DType::FP16 || w.qdata == nullptr || w.scales == nullptr ||
            (w.k % 32) != 0) {
            throw std::invalid_argument(
                "linear: W8G32 requires RowSplit layout, group size 32 and FP16 scales");
        }
        return;
    }

    if (w.qtype == QType::NVFP4) {
        if (w.layout != QuantLayout::BlockScaleK16M128x4 || w.qdata == nullptr ||
            w.scales == nullptr || (w.k % 64) != 0) {
            throw std::invalid_argument(
                "linear: NVFP4 requires BlockScaleK16M128x4 layout and K divisible by 64");
        }
        return;
    }

    if (w.qtype == QType::Q3G64_F16S || w.qtype == QType::Q2G64_F16S) {
        const char* name = w.qtype == QType::Q3G64_F16S ? "Q3G64" : "Q2G64";
        const int bits = w.qtype == QType::Q3G64_F16S ? 3 : 2;
        if (w.layout != QuantLayout::RowSplit) {
            throw std::invalid_argument(std::string("linear: ") + name + " weight must use RowSplit layout");
        }
        if (w.group != 64 && w.group_size != 64) {
            throw std::invalid_argument(std::string("linear: ") + name + " requires group size 64");
        }
        if (w.scale_dtype != DType::FP16) {
            throw std::invalid_argument(std::string("linear: ") + name + " scales must be FP16");
        }
        if (w.qdata == nullptr || w.scales == nullptr) {
            throw std::invalid_argument(std::string("linear: ") + name + " weight planes must be non-null");
        }
        if ((w.k % 64) != 0) {
            throw std::invalid_argument(std::string("linear: ") + name + " K must be divisible by 64");
        }
        if (w.padded_shape[1] > 1 && w.padded_shape[1] != w.k) {
            throw std::invalid_argument("linear HIP bring-up currently requires padded K == logical K");
        }
        if (!hip_backend::ops::qlow_g64_eligible(bits, w.qdata, w.scales, x.data, w.n, w.k)) {
            throw std::invalid_argument(std::string("linear: ") + name +
                                        " needs N % 16 == 0, a 4-byte aligned code plane and a 2-byte aligned scale plane");
        }
        return;
    }

    if (w.qtype != QType::Q4G64_F16S) {
        throw std::invalid_argument(
            "linear HIP bring-up currently supports Q4G64_F16S only");
    }

    if (w.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument(
            "linear: Q4 weight must use RowSplit layout");
    }

    if (w.group != 64 &&
        w.group_size != 64) {
        throw std::invalid_argument(
            "linear: Q4G64 requires group size 64");
    }

    if (w.scale_dtype != DType::FP16) {
        throw std::invalid_argument(
            "linear: Q4G64 scales must be FP16");
    }

    if (w.qdata == nullptr ||
        w.scales == nullptr) {
        throw std::invalid_argument(
            "linear: Q4 weight planes must be non-null");
    }

    if ((w.k % 64) != 0) {
        throw std::invalid_argument(
            "linear: Q4G64 K must be divisible by 64");
    }

    if (w.padded_shape[1] > 1 &&
        w.padded_shape[1] != w.k) {
        throw std::invalid_argument(
            "linear HIP bring-up currently requires padded K == logical K");
    }
}

}

void linear(
    const Tensor& x,
    const Weight& w,
    Tensor& out,
    hipStream_t stream) {

    if (detail::is_iq_qtype(w.qtype)) {
        detail::validate_iq_weight(w, "linear");
        detail::iq_linear_dispatch(x, w, out, stream);
        return;
    }

    if (qgemm_route(w, x.ne[1])) {
        validate_qgemm(x, w, out);
        const void* x_ptr = x.data;
        if (w.qtype == QType::Q4G64_F16S && hip_backend::ops::q4_dot4_mode(w.qdata) != 0 &&
            std::getenv("DOT4_NO_QGEMM") == nullptr) {
            const auto tokens = static_cast<int>(x.ne[1]);
            auto* scratch = hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(tokens) * w.k * 2, stream);
            STARLIGHT_HIP_CHECK(scratch != nullptr ? hipSuccess : hipErrorOutOfMemory);
            hip_backend::ops::hadamard_rotate_bf16_engine(x.data, scratch, w.k, tokens, stream);
            x_ptr = scratch;
        }
        hip_backend::ops::qgemm_wmma(w, x_ptr, out.data, static_cast<int>(x.ne[1]), stream);
        return;
    }

    if (w.qtype == QType::Q5G64_F16S && x.ne[1] == 1) {
        if (launch_q5_gemv_t1(x, w, out, stream)) {
            return;
        }
    }

    if ((w.qtype == QType::Q3G64_F16S || w.qtype == QType::Q2G64_F16S) &&
        x.ne[1] > hip_backend::ops::kQlowG64MaxTokens) {
        const int total_T = static_cast<int>(x.ne[1]);
        const int slice = hip_backend::ops::kQlowG64MaxTokens;
        for (int t = 0; t < total_T; t += slice) {
            const int cur_T = std::min(slice, total_T - t);
            Tensor x_slice = x.slice(1, t, cur_T);
            Tensor out_slice = out.slice(1, t, cur_T);
            linear(x_slice, w, out_slice, stream);
        }
        return;
    }

    if (w.qtype == QType::Q4G64_F16S && x.ne[1] > 8) {
        const int total_T = static_cast<int>(x.ne[1]);
        const int slice = hip_backend::ops::q4g64_gemv_batch_max_tokens(
            static_cast<const std::uint8_t*>(w.qdata), x.data, w.n, w.k);
        if (total_T > slice) {
            for (int t = 0; t < total_T; t += slice) {
                const int cur_T = std::min(slice, total_T - t);
                Tensor x_slice = x.slice(1, t, cur_T);
                Tensor out_slice = out.slice(1, t, cur_T);
                linear(x_slice, w, out_slice, stream);
            }
            return;
        }
    }

    validate(x, w, out);

    if (w.qtype == QType::W8G32_F16S) {
        detail::w8_dispatch(x, w, out, LinearPolicy::A16Only, stream);
        return;
    }

    if (w.qtype == QType::NVFP4) {
        const float inv_divisor = w.weight_scale_divisor != 0.0f
                                      ? (1.0f / w.weight_scale_divisor)
                                      : 1.0f;
        const int T = static_cast<int>(x.ne[1]);
        if (T <= 32) {
            if (const detail::Mxfp4Shadow* sh = detail::mxfp4_shadow_get(w.qdata)) {
                const detail::Mxfp4StoreEpilogue dec_ep{
                    static_cast<std::uint16_t*>(out.data), w.n};
                if (detail::launch_mxfp4_mxfp4_decode(
                        static_cast<const std::uint8_t*>(w.qdata), sh->ws_from_plane ? nullptr : sh->ws,
                                              sh->wref,
                                              sh->ws_from_plane ? static_cast<const std::uint8_t*>(w.scales) : nullptr,
                        static_cast<const std::uint16_t*>(x.data), w.n, w.k, T, dec_ep,
                        stream, sh->ws_from_plane && sh->ws_per32)) {
                    return;
                }
            }
        }
        const detail::Mxfp4StoreEpilogue epilogue{
            static_cast<std::uint16_t*>(out.data),
            w.n,
        };
        detail::launch_mxfp4_gemv(
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<const std::uint16_t*>(x.data),
            inv_divisor,
            w.n, w.k, T,
            epilogue, stream,
            detail::mxfp4_shadow_per32(detail::mxfp4_shadow_get(w.qdata)));
        return;
    }

    if (w.qtype == QType::Q3G64_F16S) {
        hip_backend::ops::q3g64_gemv_batch(
            static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint16_t*>(w.scales), x.data, out.data, w.n, w.k,
            static_cast<int>(x.ne[1]), stream);
        return;
    }
    if (w.qtype == QType::Q2G64_F16S) {
        hip_backend::ops::q2g64_gemv_batch(
            static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint16_t*>(w.scales), x.data, out.data, w.n, w.k,
            static_cast<int>(x.ne[1]), stream);
        return;
    }

    hip_backend::ops::q4g64_gemv_batch(
        static_cast<const std::uint8_t*>(
            w.qdata),
        static_cast<const std::uint16_t*>(
            w.scales),
        x.data,
        out.data,
        w.n,
        w.k,
        static_cast<int>(x.ne[1]),
        stream);
}

void linear_prefill_a8(
    const Tensor& x,
    const Weight& w,
    Tensor& out,
    hipStream_t stream) {

    if (w.qtype == QType::NVFP4 && prefill_a8_enabled() &&
        x.ne[1] >= detail::mxfp4_w4a8_min_tokens()) {
        validate(x, w, out);
        const float inv_divisor = w.weight_scale_divisor != 0.0f
                                      ? (1.0f / w.weight_scale_divisor)
                                      : 1.0f;
        if (detail::launch_mxfp4_fp8_wmma_store(
                static_cast<const std::uint8_t*>(w.qdata),
                static_cast<const std::uint8_t*>(w.scales),
                static_cast<const std::uint16_t*>(x.data),
                inv_divisor,
                w.n, w.k, static_cast<int>(x.ne[1]),
                static_cast<std::uint16_t*>(out.data),
                stream,
                detail::mxfp4_shadow_per32(detail::mxfp4_shadow_get(w.qdata)))) {
            return;
        }
    }
    linear(x, w, out, stream);
}

}
