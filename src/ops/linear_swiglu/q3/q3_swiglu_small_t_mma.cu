#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/math.cuh"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear_swiglu/q3/q3_swiglu_small_t_mma.cuh"

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

struct Q3SwiGluMmaEpilogue {
    __nv_bfloat16* out;
    int intermediate;

    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 projected) const {
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * intermediate + row] =
                __float2bfloat16_rn(silu(projected.x) * projected.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * intermediate + row] =
                __float2bfloat16_rn(silu(projected.y) * projected.w);
        }
    }
};

template <class Sched, int ActiveCols>
void launch_exact(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int intermediate = static_cast<int>(w.n) / 2;
    const int blocks       = intermediate / Sched::kOutputRows;
    const Q3SwiGluMmaEpilogue epilogue{static_cast<__nv_bfloat16*>(out.data), intermediate};
    q3_swiglu_small_t_mma_kernel<Sched, ActiveCols, Q3SwiGluMmaEpilogue>
        <<<blocks, Sched::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), static_cast<int>(w.k), intermediate, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <class Sched, int ActiveCols>
void launch_wide_exact(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if constexpr (Sched::kStages == 1) {
        launch_exact<Sched, ActiveCols>(x, w, out, stream);
    } else {
        (void)x;
        (void)w;
        (void)out;
        (void)stream;
        throw std::invalid_argument("q3 swiglu small-t mma: T in [17,24] needs a one-stage schedule");
    }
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
    case 17: launch_wide_exact<Sched, 17>(x, w, out, stream); break;
    case 18: launch_wide_exact<Sched, 18>(x, w, out, stream); break;
    case 19: launch_wide_exact<Sched, 19>(x, w, out, stream); break;
    case 20: launch_wide_exact<Sched, 20>(x, w, out, stream); break;
    case 21: launch_wide_exact<Sched, 21>(x, w, out, stream); break;
    case 22: launch_wide_exact<Sched, 22>(x, w, out, stream); break;
    case 23: launch_wide_exact<Sched, 23>(x, w, out, stream); break;
    case 24: launch_wide_exact<Sched, 24>(x, w, out, stream); break;
    default: throw std::invalid_argument("q3 swiglu small-t mma: T outside the [2,24] band");
    }
}

using R16S1 = Q3SwiGluMmaSchedule<1, 1, 4>;
using R16S2 = Q3SwiGluMmaSchedule<1, 2, 3>;
using R32S1 = Q3SwiGluMmaSchedule<2, 1, 3>;
using R32S2 = Q3SwiGluMmaSchedule<2, 2, 2>;

struct Q3MmaAdmission {
    bool ok;
    const char* why;
};

Q3MmaAdmission admits(const Tensor& x, const Weight& w, const Tensor& out) {
    constexpr int kN = 34816;
    constexpr int kK = 5120;
    const std::int32_t t = x.ne[1];
    if ((w.n != kN && w.n != kN / 2) || w.k != kK || w.padded_shape[1] != kK || w.group_size != 64 ||
        w.group != 64) {
        return {false, "shape_not_in_closed_set"};
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n / 2 || out.ne[1] != t) { return {false, "shape_mismatch"}; }
    if (t < 2 || t > starlight::ops::q3_swiglu_small_t_mma_max_t()) { return {false, "t_out_of_band"}; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return {false, "dtype"}; }
    if (!x.is_contiguous() || !out.is_contiguous()) { return {false, "non_contiguous"}; }
    const auto aligned = [](const void* p) {
        return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
    };
    if (!aligned(x.data) || !aligned(w.qdata) || !aligned(w.scales)) { return {false, "plane_alignment"}; }
    return {true, nullptr};
}

}

bool q3_swiglu_small_t_mma_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q3_SWIGLU_SMALL_T_MMA", true);
    return on;
}

Q3SwiGluMmaVariant q3_swiglu_small_t_mma_serve_variant(int intermediate, int t) noexcept {
    (void)intermediate;
    return t > 8 ? Q3SwiGluMmaVariant{32, 1} : Q3SwiGluMmaVariant{32, 2};
}

void launch_q3_swiglu_small_t_mma_variant(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream, int rows_per_cta, int stages) {
    if (rows_per_cta == 16 && stages == 1) {
        launch_by_cols<R16S1>(x, w, out, stream);
    } else if (rows_per_cta == 16 && stages == 2) {
        launch_by_cols<R16S2>(x, w, out, stream);
    } else if (rows_per_cta == 32 && stages == 1) {
        launch_by_cols<R32S1>(x, w, out, stream);
    } else if (rows_per_cta == 32 && stages == 2) {
        launch_by_cols<R32S2>(x, w, out, stream);
    } else {
        throw std::invalid_argument("q3 swiglu small-t mma variant: unsupported (rows_per_cta, stages)");
    }
}

bool try_q3_swiglu_small_t_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!q3_swiglu_small_t_mma_switch_on()) {
        starlight::route_print_once(
            "q3: ACCEPT route=q3_swiglu_small_t format=Q3 door=linear_swiglu/q3 n=%d k=%d T=%d "
            "arm=q3_small_t_mma mma_swap=off",
            w.n, w.k, x.ne[1]);
        return false;
    }
    const Q3MmaAdmission admit = admits(x, w, out);
    if (!admit.ok) {
        starlight::route_print_once(
            "q3: ACCEPT route=q3_swiglu_small_t format=Q3 door=linear_swiglu/q3 n=%d k=%d T=%d "
            "arm=q3_small_t_mma mma_swap=on why=%s",
            w.n, w.k, x.ne[1], admit.why);
        return false;
    }
    const Q3SwiGluMmaVariant v = q3_swiglu_small_t_mma_serve_variant(static_cast<int>(w.n) / 2, static_cast<int>(x.ne[1]));
    starlight::route_print_once(
        "q3: ACCEPT route=q3_swiglu_small_t_mma format=Q3 door=linear_swiglu/q3 n=%d k=%d T=%d "
        "arm=swiglu_small_t_mma rows=%d stages=%d mma_swap=on",
        w.n, w.k, x.ne[1], v.rows, v.stages);
    launch_q3_swiglu_small_t_mma_variant(x, w, out, stream, v.rows, v.stages);
    return true;
}

}
