#include "ops/linear/q3/q3_linear_small_t_mma.h"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear_swiglu/q3/q3_swiglu_small_t_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

struct Q3PlainMmaEpilogue {
    __nv_bfloat16* out;
    int n;
    int half;

    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 projected) const {
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * n + row]        = __float2bfloat16_rn(projected.x);
            out[static_cast<std::int64_t>(col0) * n + half + row] = __float2bfloat16_rn(projected.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * n + row]        = __float2bfloat16_rn(projected.y);
            out[static_cast<std::int64_t>(col0 + 1) * n + half + row] = __float2bfloat16_rn(projected.w);
        }
    }
};

template <class Sched, int ActiveCols>
void launch_exact(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int n    = static_cast<int>(w.n);
    const int half = n / 2;
    if ((half % Sched::kOutputRows) != 0) {
        throw std::invalid_argument("q3 linear small-t mma: n/2 is not a multiple of the schedule's rows per CTA");
    }
    const int blocks = half / Sched::kOutputRows;
    const Q3PlainMmaEpilogue epilogue{static_cast<__nv_bfloat16*>(out.data), n, half};
    q3_swiglu_small_t_mma_kernel<Sched, ActiveCols, Q3PlainMmaEpilogue><<<blocks, Sched::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), static_cast<int>(w.k), half, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <class Sched>
void launch_by_cols(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 2: launch_exact<Sched, 2>(x, w, out, stream); break;
    case 3: launch_exact<Sched, 3>(x, w, out, stream); break;
    case 4: launch_exact<Sched, 4>(x, w, out, stream); break;
    case 5: launch_exact<Sched, 5>(x, w, out, stream); break;
    case 6: launch_exact<Sched, 6>(x, w, out, stream); break;
    case 7: launch_exact<Sched, 7>(x, w, out, stream); break;
    case 8: launch_exact<Sched, 8>(x, w, out, stream); break;
    case 9: launch_exact<Sched, 9>(x, w, out, stream); break;
    case 10: launch_exact<Sched, 10>(x, w, out, stream); break;
    case 11: launch_exact<Sched, 11>(x, w, out, stream); break;
    case 12: launch_exact<Sched, 12>(x, w, out, stream); break;
    case 13: launch_exact<Sched, 13>(x, w, out, stream); break;
    case 14: launch_exact<Sched, 14>(x, w, out, stream); break;
    case 15: launch_exact<Sched, 15>(x, w, out, stream); break;
    case 16: launch_exact<Sched, 16>(x, w, out, stream); break;
    default: throw std::invalid_argument("q3 linear small-t mma: T outside the [2,16] band");
    }
}

using R16S1 = Q3SwiGluMmaSchedule<1, 1, 4>;
using R16S2 = Q3SwiGluMmaSchedule<1, 2, 3>;
using R32S1 = Q3SwiGluMmaSchedule<2, 1, 3>;
using R32S2 = Q3SwiGluMmaSchedule<2, 2, 2>;

}

bool q3_linear_small_t_mma_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q3_LINEAR_SMALL_T_MMA", true);
    return on;
}

bool q3_linear_small_t_over_prefill_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q3_LINEAR_SMALL_T_OVER_PREFILL", true);
    return on;
}

Q3LinearSmallTAdmission q3_linear_small_t_mma_admits(const Tensor& x, const Weight& w, const Tensor& out) noexcept {
    const std::int32_t t = static_cast<std::int32_t>(x.ne[1]);
    if (w.qtype != QType::Q3G64_F16S || w.layout != QuantLayout::RowSplit || w.scale_dtype != DType::FP16 ||
        w.group_size != 64 || w.group != 64 || w.qhigh != nullptr || w.qdata == nullptr || w.scales == nullptr) {
        return {false, "weight_format"};
    }
    if (w.padded_shape[0] != w.n || w.padded_shape[1] != w.k) { return {false, "padded_shape"}; }
    if (w.n <= 0 || (w.n % 32) != 0 || w.k <= 0 || (w.k % 512) != 0) { return {false, "geometry"}; }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != t) { return {false, "shape_mismatch"}; }
    const std::int32_t cap = starlight::ops::small_t_mma_max_t();
    bool sliced = false;
    if (t < 2) { return {false, "t_out_of_band"}; }
    if (t > cap) {
        if (t > kQ3LinearSmallTSlicedMaxT) { return {false, "t_out_of_band"}; }
        if (static_cast<long long>(w.n) * static_cast<long long>(w.k) > kQ3LinearSmallTSlicedMaxWeightElems) {
            return {false, "t_out_of_band"};
        }
        sliced = true;
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return {false, "dtype"}; }
    if (!x.is_contiguous() || !out.is_contiguous()) { return {false, "non_contiguous"}; }
    const auto aligned = [](const void* p) {
        return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
    };
    if (!aligned(x.data) || !aligned(w.qdata) || !aligned(w.scales)) { return {false, "plane_alignment"}; }
    return {true, nullptr, sliced};
}

Q3LinearSmallTVariant q3_linear_small_t_mma_serve_variant(int n, int k, int t) noexcept {
    (void)k;
    if (n <= 1024) { return Q3LinearSmallTVariant{16, 2}; }
    return t > 8 ? Q3LinearSmallTVariant{32, 1} : Q3LinearSmallTVariant{32, 2};
}

void launch_q3_linear_small_t_mma_variant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                          int rows_per_cta, int stages) {
    if (rows_per_cta == 16 && stages == 1) {
        launch_by_cols<R16S1>(x, w, out, stream);
    } else if (rows_per_cta == 16 && stages == 2) {
        launch_by_cols<R16S2>(x, w, out, stream);
    } else if (rows_per_cta == 32 && stages == 1) {
        launch_by_cols<R32S1>(x, w, out, stream);
    } else if (rows_per_cta == 32 && stages == 2) {
        launch_by_cols<R32S2>(x, w, out, stream);
    } else {
        throw std::invalid_argument("q3 linear small-t mma variant: unsupported (rows_per_cta, stages)");
    }
}

void launch_q3_linear_small_t_mma_sliced(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                         int rows_per_cta, int stages) {
    const int t = static_cast<int>(x.ne[1]);
    const int cap = starlight::ops::small_t_mma_max_t();
    const int slices = (t + cap - 1) / cap;
    if (t < 2) { throw std::invalid_argument("q3 linear small-t mma sliced: T < 2"); }
    const int base = t / slices;
    const int extra = t % slices;
    const int k = static_cast<int>(w.k);
    const int n = static_cast<int>(w.n);
    auto* xb = static_cast<__nv_bfloat16*>(x.data);
    auto* ob = static_cast<__nv_bfloat16*>(out.data);
    std::int64_t c0 = 0;
    for (int s = 0; s < slices; ++s) {
        const int cols = base + (s < extra ? 1 : 0);
        const Tensor xs(xb + c0 * k, DType::BF16, {k, cols});
        Tensor os(ob + c0 * n, DType::BF16, {n, cols});
        launch_q3_linear_small_t_mma_variant(xs, w, os, stream, rows_per_cta, stages);
        c0 += cols;
    }
}

bool try_q3_linear_small_t_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream, bool allow_sliced) {
    if (!q3_linear_small_t_mma_switch_on()) { return false; }
    const Q3LinearSmallTAdmission admit = q3_linear_small_t_mma_admits(x, w, out);
    if (admit.ok && admit.sliced && !allow_sliced) { return false; }
    if (!admit.ok) {
        const std::int32_t t = static_cast<std::int32_t>(x.ne[1]);
        if (t >= 2 && t <= starlight::ops::small_t_mma_max_t()) {
            starlight::route_print_once(
                "q3_linear_add: DECLINE route=q3_linear_small_t_mma format=Q3G64_F16S door=linear/q3 n=%d k=%d T=%d why=%s",
                static_cast<int>(w.n), static_cast<int>(w.k), t, admit.why);
        }
        return false;
    }
    const int t = static_cast<int>(x.ne[1]);
    const Q3LinearSmallTVariant v = q3_linear_small_t_mma_serve_variant(static_cast<int>(w.n), static_cast<int>(w.k),
                                                                        admit.sliced ? starlight::ops::small_t_mma_max_t() : t);
    if (admit.sliced) {
        starlight::route_print_once(
            "q3_linear_add: ACCEPT route=q3_linear_small_t_mma format=Q3G64_F16S door=linear/q3 n=%d k=%d T>%d "
            "arm=plain_small_t_mma_sliced rows=%d stages=%d",
            static_cast<int>(w.n), static_cast<int>(w.k), starlight::ops::small_t_mma_max_t(), v.rows, v.stages);
        launch_q3_linear_small_t_mma_sliced(x, w, out, stream, v.rows, v.stages);
        return true;
    }
    starlight::route_print_once(
        "q3_linear_add: ACCEPT route=q3_linear_small_t_mma format=Q3G64_F16S door=linear/q3 n=%d k=%d T=%d "
        "arm=plain_small_t_mma rows=%d stages=%d",
        static_cast<int>(w.n), static_cast<int>(w.k), t, v.rows, v.stages);
    launch_q3_linear_small_t_mma_variant(x, w, out, stream, v.rows, v.stages);
    return true;
}

}
