#include "ops/linear/nvfp4/nvfp4_launch.h"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear/nvfp4/nvfp4_small_t_mma.cuh"

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

template <class Sched, int ActiveCols, class Output>
void launch_exact(const Tensor& x, const Weight& w, const Output& output, cudaStream_t stream) {
    const int blocks                   = w.n / Sched::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / w.weight_scale_divisor;
    nvfp4_small_t_mma_kernel<Sched, ActiveCols, Output><<<blocks, Sched::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), inverse_weight_divisor, output, w.k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Sched, int ActiveCols, class Output>
void launch_wide_exact(const Tensor& x, const Weight& w, const Output& output, cudaStream_t stream) {
    if constexpr (Sched::kStages == 1) {
        launch_exact<Sched, ActiveCols>(x, w, output, stream);
    } else {
        (void)x;
        (void)w;
        (void)output;
        (void)stream;
        throw std::invalid_argument("nvfp4 small-t mma: T in [17,24] needs a one-stage schedule");
    }
}

template <class Sched>
void launch_by_cols(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), w.n};
    switch (x.ne[1]) {
    case 2: launch_exact<Sched, 2>(x, w, output, stream); break;
    case 3: launch_exact<Sched, 3>(x, w, output, stream); break;
    case 4: launch_exact<Sched, 4>(x, w, output, stream); break;
    case 5: launch_exact<Sched, 5>(x, w, output, stream); break;
    case 6: launch_exact<Sched, 6>(x, w, output, stream); break;
    case 7: launch_exact<Sched, 7>(x, w, output, stream); break;
    case 8: launch_exact<Sched, 8>(x, w, output, stream); break;
    case 9: launch_exact<Sched, 9>(x, w, output, stream); break;
    case 10: launch_exact<Sched, 10>(x, w, output, stream); break;
    case 11: launch_exact<Sched, 11>(x, w, output, stream); break;
    case 12: launch_exact<Sched, 12>(x, w, output, stream); break;
    case 13: launch_exact<Sched, 13>(x, w, output, stream); break;
    case 14: launch_exact<Sched, 14>(x, w, output, stream); break;
    case 15: launch_exact<Sched, 15>(x, w, output, stream); break;
    case 16: launch_exact<Sched, 16>(x, w, output, stream); break;
    case 17: launch_wide_exact<Sched, 17>(x, w, output, stream); break;
    case 18: launch_wide_exact<Sched, 18>(x, w, output, stream); break;
    case 19: launch_wide_exact<Sched, 19>(x, w, output, stream); break;
    case 20: launch_wide_exact<Sched, 20>(x, w, output, stream); break;
    case 21: launch_wide_exact<Sched, 21>(x, w, output, stream); break;
    case 22: launch_wide_exact<Sched, 22>(x, w, output, stream); break;
    case 23: launch_wide_exact<Sched, 23>(x, w, output, stream); break;
    case 24: launch_wide_exact<Sched, 24>(x, w, output, stream); break;
    default: throw std::invalid_argument("nvfp4 small-t mma: T outside the [2,24] band");
    }
}

template <class Sched, int ActiveCols>
void launch_split_exact(const Tensor& x, const Weight& w, Tensor& out_hi, Tensor& out_lo,
                        cudaStream_t stream) {
    const Nvfp4SplitOutputBf16<ActiveCols> output{static_cast<__nv_bfloat16*>(out_hi.data),
                                                  static_cast<__nv_bfloat16*>(out_lo.data), w.n};
    launch_exact<Sched, ActiveCols>(x, w, output, stream);
}

template <class Sched>
void launch_split_by_cols(const Tensor& x, const Weight& w, Tensor& out_hi, Tensor& out_lo,
                          cudaStream_t stream) {
    switch (x.ne[1]) {
    case 2: launch_split_exact<Sched, 2>(x, w, out_hi, out_lo, stream); break;
    case 3: launch_split_exact<Sched, 3>(x, w, out_hi, out_lo, stream); break;
    case 4: launch_split_exact<Sched, 4>(x, w, out_hi, out_lo, stream); break;
    case 5: launch_split_exact<Sched, 5>(x, w, out_hi, out_lo, stream); break;
    case 6: launch_split_exact<Sched, 6>(x, w, out_hi, out_lo, stream); break;
    case 7: launch_split_exact<Sched, 7>(x, w, out_hi, out_lo, stream); break;
    case 8: launch_split_exact<Sched, 8>(x, w, out_hi, out_lo, stream); break;
    case 9: launch_split_exact<Sched, 9>(x, w, out_hi, out_lo, stream); break;
    case 10: launch_split_exact<Sched, 10>(x, w, out_hi, out_lo, stream); break;
    case 11: launch_split_exact<Sched, 11>(x, w, out_hi, out_lo, stream); break;
    case 12: launch_split_exact<Sched, 12>(x, w, out_hi, out_lo, stream); break;
    case 13: launch_split_exact<Sched, 13>(x, w, out_hi, out_lo, stream); break;
    case 14: launch_split_exact<Sched, 14>(x, w, out_hi, out_lo, stream); break;
    case 15: launch_split_exact<Sched, 15>(x, w, out_hi, out_lo, stream); break;
    case 16: launch_split_exact<Sched, 16>(x, w, out_hi, out_lo, stream); break;
    default: throw std::invalid_argument("nvfp4 small-t mma split: T outside the [2,16] band");
    }
}

using R16S1 = Nvfp4SmallTMmaSchedule<16, 1, 4>;
using R16S2 = Nvfp4SmallTMmaSchedule<16, 2, 3>;
using R32S1 = Nvfp4SmallTMmaSchedule<32, 1, 3>;
using R32S2 = Nvfp4SmallTMmaSchedule<32, 2, 2>;

int device_sm_count() noexcept {
    static const int sms = [] {
        int v = 36;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
            cudaGetLastError();
            v = 36;
        }
        return v > 0 ? v : 36;
    }();
    return sms;
}

struct Nvfp4MmaAdmission {
    bool ok;
    const char* why;
};

Nvfp4MmaAdmission admits(const Tensor& x, const Weight& w, const Tensor& out) {
    const std::int32_t t = x.ne[1];
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != t) { return {false, "shape_mismatch"}; }
    if (t < 2 || t > starlight::ops::nvfp4_small_t_mma_max_t()) { return {false, "t_out_of_band"}; }
    if (w.k < 512 || (w.k % 512) != 0) { return {false, "k_not_multiple_of_512"}; }
    if (w.n <= 0 || (w.n % 128) != 0) { return {false, "n_not_multiple_of_128"}; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return {false, "dtype"}; }
    if (!x.is_contiguous() || !out.is_contiguous()) { return {false, "non_contiguous"}; }
    const auto aligned = [](const void* p) {
        return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
    };
    if (!aligned(x.data) || !aligned(w.qdata) || !aligned(w.scales)) { return {false, "plane_alignment"}; }
    return {true, nullptr};
}

}

bool nvfp4_small_t_mma_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_NVFP4_SMALL_T_MMA", true);
    return on;
}

Nvfp4SmallTMmaVariant nvfp4_small_t_mma_serve_variant(int n, int t) noexcept {
    if (t > 16) { return Nvfp4SmallTMmaVariant{32, 1}; }
    if (t > 8) { return n == 7168 ? Nvfp4SmallTMmaVariant{16, 1} : Nvfp4SmallTMmaVariant{32, 1}; }
    struct Cand {
        int rows, stages, resident;
    };
    static constexpr Cand kCands[] = {{16, 2, 3}, {16, 1, 4}, {32, 1, 3}, {32, 2, 2}};
    const int sms = device_sm_count();
    Nvfp4SmallTMmaVariant best{16, 2};
    long long best_cost = -1;
    for (const Cand& c : kCands) {
        if ((n % c.rows) != 0) { continue; }
        const long long ctas  = n / c.rows;
        const long long cap   = static_cast<long long>(sms) * c.resident;
        const long long waves = (ctas + cap - 1) / cap;
        const long long cost  = waves * c.rows;
        if (best_cost < 0 || cost < best_cost) {
            best_cost = cost;
            best      = {c.rows, c.stages};
        }
    }
    return best;
}

bool nvfp4_small_t_mma_would_admit(const Tensor& x, const Weight& w, const Tensor& out) noexcept {
    return nvfp4_small_t_mma_switch_on() && admits(x, w, out).ok;
}

void launch_nvfp4_small_t_mma_variant(const Tensor& x, const Weight& w, Tensor& out,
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
        throw std::invalid_argument("nvfp4 small-t mma variant: unsupported (rows_per_cta, stages)");
    }
}

void launch_nvfp4_small_t_mma_split_variant(const Tensor& x, const Weight& w, Tensor& out_hi,
                                            Tensor& out_lo, cudaStream_t stream, int rows_per_cta,
                                            int stages) {
    if (rows_per_cta == 16 && stages == 1) {
        launch_split_by_cols<R16S1>(x, w, out_hi, out_lo, stream);
    } else if (rows_per_cta == 16 && stages == 2) {
        launch_split_by_cols<R16S2>(x, w, out_hi, out_lo, stream);
    } else if (rows_per_cta == 32 && stages == 1) {
        launch_split_by_cols<R32S1>(x, w, out_hi, out_lo, stream);
    } else if (rows_per_cta == 32 && stages == 2) {
        launch_split_by_cols<R32S2>(x, w, out_hi, out_lo, stream);
    } else {
        throw std::invalid_argument(
            "nvfp4 small-t mma split variant: unsupported (rows_per_cta, stages)");
    }
}

bool try_nvfp4_small_t_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (!nvfp4_small_t_mma_switch_on()) {
        starlight::route_print_once(
            "nvfp4: ACCEPT route=nvfp4_small_t format=NVFP4 door=linear/nvfp4+tp_gemv/NVFP4 "
            "n=%d k=%d T=%d arm=simt mma_swap=off",
            w.n, w.k, x.ne[1]);
        return false;
    }
    const Nvfp4MmaAdmission admit = admits(x, w, out);
    if (!admit.ok) {
        starlight::route_print_once(
            "nvfp4: ACCEPT route=nvfp4_small_t format=NVFP4 door=linear/nvfp4+tp_gemv/NVFP4 "
            "n=%d k=%d T=%d arm=simt mma_swap=on why=%s",
            w.n, w.k, x.ne[1], admit.why);
        return false;
    }
    const Nvfp4SmallTMmaVariant v = nvfp4_small_t_mma_serve_variant(w.n, x.ne[1]);
    starlight::route_print_once(
        "nvfp4: ACCEPT route=nvfp4_small_t_mma format=NVFP4 door=linear/nvfp4+tp_gemv/NVFP4 "
        "n=%d k=%d T=%d arm=small_t_mma rows=%d stages=%d mma_swap=on",
        w.n, w.k, x.ne[1], v.rows, v.stages);
    launch_nvfp4_small_t_mma_variant(x, w, out, stream, v.rows, v.stages);
    return true;
}

bool try_nvfp4_small_t_mma_split(const Tensor& x, const Weight& w, Tensor& out_hi, Tensor& out_lo,
                                 cudaStream_t stream) {
    if (!nvfp4_small_t_mma_switch_on()) {
        starlight::route_print_once(
            "nvfp4: ACCEPT route=nvfp4_small_t_split format=NVFP4 door=post_mixer_tp/fp32ar "
            "n=%d k=%d T=%d arm=simt mma_swap=off",
            w.n, w.k, x.ne[1]);
        return false;
    }
    Nvfp4MmaAdmission admit = admits(x, w, out_hi);
    if (admit.ok && x.ne[1] > starlight::ops::kSmallTMmaWideMaxT) { admit = {false, "split_t_beyond_wide_band"}; }
    if (admit.ok && (out_lo.dtype != DType::BF16 || !out_lo.is_contiguous() ||
                     out_lo.ne[0] != w.n || out_lo.ne[1] != x.ne[1])) {
        admit = {false, "lo_buffer"};
    }
    if (!admit.ok) {
        starlight::route_print_once(
            "nvfp4: ACCEPT route=nvfp4_small_t_split format=NVFP4 door=post_mixer_tp/fp32ar "
            "n=%d k=%d T=%d arm=simt mma_swap=on why=%s",
            w.n, w.k, x.ne[1], admit.why);
        return false;
    }
    const Nvfp4SmallTMmaVariant v = nvfp4_small_t_mma_serve_variant(w.n, x.ne[1]);
    starlight::route_print_once(
        "nvfp4: ACCEPT route=nvfp4_small_t_mma_split format=NVFP4 door=post_mixer_tp/fp32ar "
        "n=%d k=%d T=%d arm=small_t_mma rows=%d stages=%d mma_swap=on",
        w.n, w.k, x.ne[1], v.rows, v.stages);
    launch_nvfp4_small_t_mma_split_variant(x, w, out_hi, out_lo, stream, v.rows, v.stages);
    return true;
}

}
