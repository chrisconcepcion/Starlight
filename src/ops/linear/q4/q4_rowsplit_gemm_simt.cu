#include "ops/linear/q4/q4_rowsplit_gemm_simt.cuh"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/common/token_slices.h"
#include "ops/common/math.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <cstdint>

namespace starlight::ops::detail {

bool q4_decode_mma_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q4_DECODE_MMA", true);
}

bool q4_gateup_rows32_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q4_GATEUP_ROWS32", true);
}

bool q4_serve_mma_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q4_SERVE_MMA", true);
    return on;
}

bool q4_swap_v2_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q4_SWAP_V2", true);
}

namespace {

using Q4SimtR8C4Schedule = Q4RowSplitSimtGemmSchedule<8, 4, 16, 3, Cache::ca, 1>;
using Q4SimtR8C5Schedule = Q4RowSplitSimtGemmSchedule<8, 5, 16, 3, Cache::ca, 1>;
using Q4SimtR8C8Schedule = Q4RowSplitSimtGemmSchedule<8, 8, 16, 3, Cache::ca, 1>;

struct Q4SmallTServeAdmission {
    bool ok;
    const char* why;
};

Q4SmallTServeAdmission q4_small_t_serve_admits(const Tensor& x, const Weight& w,
                                               const Tensor& out) {
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    const std::int32_t n = out.ne[0];
    if (w.k != k || w.n != n) { return {false, "shape_mismatch"}; }
    if (!q4_small_t_serve_supports_k(k) || (k != 5120 && !q4_swap_v2_switch_on())) {
        return {false, "k_not_in_catalog"};
    }
    if (w.padded_shape[1] != k) { return {false, "padded_k_unsupported"}; }
    if (t < 2 || t > small_t_mma_max_t()) { return {false, "t_out_of_band"}; }
    if ((n % Q4DraftSmallTSchedule::kRowsPerCta) != 0) { return {false, "n_not_row_aligned"}; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return {false, "dtype"}; }
    if (!x.is_contiguous() || !out.is_contiguous()) { return {false, "non_contiguous"}; }
    constexpr std::uintptr_t kAlign = 16;
    const auto aligned = [kAlign](const void* p) {
        return p != nullptr &&
               (reinterpret_cast<std::uintptr_t>(p) & (kAlign - 1)) == 0;
    };
    if (!aligned(x.data) || !aligned(out.data) || !aligned(w.qdata) || !aligned(w.scales)) {
        return {false, "plane_alignment"};
    }
    return {true, nullptr};
}

template <class Schedule, bool Full>
void launch_schedule(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t rows     = out.ne[0];
    const std::int32_t k        = x.ne[0];
    const std::int32_t cols     = x.ne[1];
    const std::int32_t out_ld   = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    const std::int32_t padded_k = w.padded_shape[1];

    const dim3 grid(static_cast<unsigned>(div_up(rows, Schedule::kRowsPerCta)),
                    static_cast<unsigned>(div_up(cols, Schedule::kColsPerTile)), 1u);

    q4_rowsplit_gemm_simt_kernel<Schedule, Full><<<grid, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data), nullptr,
        out_ld, 0, rows, k, cols, padded_k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule>
void launch_route(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const bool full = (out.ne[0] % Schedule::kRowsPerCta) == 0 &&
                      ((x.ne[0] / Q4RowSplitStorage::kGroupK) % Schedule::kGroupsPerStage) == 0 &&
                      (x.ne[1] % Schedule::kColsPerTile) == 0;
    for_each_token_slice(x.ne[1], Schedule::kColsPerTile,
                         [&](std::int32_t offset, std::int32_t count) {
                             const Tensor x_slice = x.slice(1, offset, count);
                             Tensor out_slice     = out.slice(1, offset, count);
                             if (full) {
                                 launch_schedule<Schedule, true>(x_slice, w, out_slice, stream);
                             } else {
                                 launch_schedule<Schedule, false>(x_slice, w, out_slice, stream);
                             }
                         });
}

}

bool q4_mma_t5_8_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q4_MMA_T5_8", true);
    return on;
}

namespace {

bool try_q4_small_t_swap(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                         const char* simt_arm) {
    if (!q4_decode_mma_switch_on()) {
        starlight::route_print_once(
            "q4: ACCEPT route=q4_rowsplit_gemm_simt format=Q4G64_F16S door=linear/q4+tp_gemv/Q4 "
            "n=%d k=%d T=%d arm=%s mma_swap=off rows32=off",
            w.n, w.k, x.ne[1], simt_arm);
        return false;
    }
    const Q4SmallTServeAdmission admit = q4_small_t_serve_admits(x, w, out);
    if (!admit.ok) {
        starlight::route_print_once(
            "q4: ACCEPT route=q4_rowsplit_gemm_simt format=Q4G64_F16S door=linear/q4+tp_gemv/Q4 "
            "n=%d k=%d T=%d arm=%s mma_swap=on rows32=off why=%s",
            w.n, w.k, x.ne[1], simt_arm, admit.why);
        return false;
    }
    if (q4_serve_mma_switch_on() && x.ne[0] == 5120) {
        Q4ServeMmaVariant v = q4_serve_mma_variant(w.n, x.ne[1]);
        if (v.rows == 32 && q4_swap_v2_switch_on() && !q4_rows32_fills_machine(w.n)) {
            v = Q4ServeMmaVariant{16, 1};
        }
        starlight::route_print_once(
            "q4: ACCEPT route=q4_small_t_mma format=Q4G64_F16S door=linear/q4+tp_gemv/Q4 "
            "n=%d k=%d T=%d arm=serve_mma rows=%d stages=%d mma_swap=on",
            w.n, w.k, x.ne[1], v.rows, v.stages);
        launch_q4_serve_mma_variant(x, w, out, stream, v.rows, v.stages);
        return true;
    }
    if (q4_gateup_rows32_switch_on() && (w.n % 32) == 0 &&
        (!q4_swap_v2_switch_on() || q4_rows32_fills_machine(w.n))) {
        starlight::route_print_once(
            "q4: ACCEPT route=q4_small_t_mma format=Q4G64_F16S door=linear/q4+tp_gemv/Q4 "
            "n=%d k=%d T=%d arm=gateup_rows32 mma_swap=on rows32=on",
            w.n, w.k, x.ne[1]);
        launch_q4_gateup_rows32_serve(x, w, out, stream);
        return true;
    }
    starlight::route_print_once(
        "q4: ACCEPT route=q4_small_t_mma format=Q4G64_F16S door=linear/q4+tp_gemv/Q4 "
        "n=%d k=%d T=%d arm=small_t_mma mma_swap=on rows32=off",
        w.n, w.k, x.ne[1]);
    launch_q4_small_t_serve(x, w, out, stream);
    return true;
}

}

void launch_q4_simt_r8_c4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (try_q4_small_t_swap(x, w, out, stream, "simt")) { return; }
    launch_route<Q4SimtR8C4Schedule>(x, w, out, stream);
}

void launch_q4_simt_r8_c8_swap(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (q4_swap_v2_switch_on() && q4_mma_t5_8_switch_on() &&
        try_q4_small_t_swap(x, w, out, stream, "simt_c8")) {
        return;
    }
    launch_route<Q4SimtR8C8Schedule>(x, w, out, stream);
}

void launch_q4_simt_r8_c5(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (q4_mma_t5_8_switch_on() && try_q4_small_t_swap(x, w, out, stream, "simt_c5")) { return; }
    launch_route<Q4SimtR8C5Schedule>(x, w, out, stream);
}

void launch_q4_simt_r8_c8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (q4_mma_t5_8_switch_on() && try_q4_small_t_swap(x, w, out, stream, "simt_c8")) { return; }
    launch_route<Q4SimtR8C8Schedule>(x, w, out, stream);
}


namespace {
bool drafter_band_tensors_ok(const Tensor& x, const Weight& w, const Tensor& out) {
    if (w.k != x.ne[0] || w.n != out.ne[0]) { return false; }
    if (w.padded_shape[1] != x.ne[0]) { return false; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return false; }
    if (!x.is_contiguous() || !out.is_contiguous()) { return false; }
    constexpr std::uintptr_t kAlign = 16;
    const auto aligned              = [](const void* p) {
        return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (kAlign - 1)) == 0;
    };
    return aligned(x.data) && aligned(out.data) && aligned(w.qdata) && aligned(w.scales);
}
}

bool q4_drafter_band_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q4_DRAFTER_BAND", true);
    return on;
}

bool q4_drafter_band_scope_active() noexcept { return starlight::ops::small_t_band_scope_open(); }

bool q4_drafter_band_admits(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    return q4_drafter_band_switch_on() && q4_serve_mma_switch_on() && q4_small_t_serve_supports_k(k) &&
           (n % 16) == 0 && t >= kQ4DrafterBandMinT && t <= kQ4DrafterBandMaxT &&
           t > starlight::ops::small_t_mma_max_t();
}

void launch_q4_drafter_band(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (q4_drafter_band_scope_active() && q4_drafter_band_admits(out.ne[0], x.ne[0], x.ne[1]) &&
        drafter_band_tensors_ok(x, w, out)) {
        starlight::route_print_once(
            "q4: ACCEPT route=q4_small_t_mma format=Q4G64_F16S door=linear/q4 n=%d k=%d T=%d "
            "arm=serve_mma_wide rows=16 stages=1 drafter_band=on",
            static_cast<int>(out.ne[0]), static_cast<int>(x.ne[0]), static_cast<int>(x.ne[1]));
        launch_q4_serve_mma_wide(x, w, out, stream);
        return;
    }
    launch_q4_mma_r64_c128(x, w, out, stream);
}


}
