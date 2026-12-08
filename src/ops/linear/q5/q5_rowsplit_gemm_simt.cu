#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/math.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q5/q5_launch.h"
#include "ops/linear/q5/q5_rowsplit_gemm_simt.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {

bool q5_decode_mma_switch_on() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_Q5_DECODE_MMA", true);
    return on;
}

namespace {

constexpr int kRowsPerBlock = 8;
constexpr int kStages       = 2;

struct Q5SmallTServeAdmission {
    bool ok;
    const char* why;
};

Q5SmallTServeAdmission q5_small_t_serve_admits(const Tensor& x, const Weight& w, const Tensor& out) {
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    const std::int32_t n = out.ne[0];
    if (w.k != k || w.n != n) { return {false, "shape_mismatch"}; }
    if (k < 512 || (k % 512) != 0) { return {false, "k_not_multiple_of_512"}; }
    if (w.padded_shape[1] != k) { return {false, "padded_k_unsupported"}; }
    if (t < 2 || t > small_t_mma_max_t()) { return {false, "t_out_of_band"}; }
    if ((n % 16) != 0) { return {false, "n_not_row_aligned"}; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return {false, "dtype"}; }
    if (!x.is_contiguous() || !out.is_contiguous()) { return {false, "non_contiguous"}; }
    constexpr std::uintptr_t kAlign = 16;
    const auto aligned = [kAlign](const void* p) {
        return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (kAlign - 1)) == 0;
    };
    if (!aligned(x.data) || !aligned(out.data) || !aligned(w.qdata) || !aligned(w.qhigh) ||
        !aligned(w.scales)) {
        return {false, "plane_alignment"};
    }
    return {true, nullptr};
}

bool try_q5_small_t_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
#if !defined(__HIP__)
    if (!q5_decode_mma_switch_on()) {
        starlight::route_print_once(
            "q5: ACCEPT route=q5_rowsplit_gemm_simt format=Q5G64_F16S door=linear/q5+tp_gemv/Q5 "
            "n=%d k=%d T=%d arm=simt mma_swap=off",
            w.n, w.k, x.ne[1]);
        return false;
    }
    const Q5SmallTServeAdmission admit = q5_small_t_serve_admits(x, w, out);
    if (!admit.ok) {
        starlight::route_print_once(
            "q5: ACCEPT route=q5_rowsplit_gemm_simt format=Q5G64_F16S door=linear/q5+tp_gemv/Q5 "
            "n=%d k=%d T=%d arm=simt mma_swap=on why=%s",
            w.n, w.k, x.ne[1], admit.why);
        return false;
    }
    const Q5SmallTVariant variant = q5_small_t_serve_variant(out.ne[0]);
    starlight::route_print_once(
        "q5: ACCEPT route=q5_small_t_mma format=Q5G64_F16S door=linear/q5+tp_gemv/Q5 "
        "n=%d k=%d T=%d arm=small_t_mma rows=%d stages=%d mma_swap=on",
        w.n, w.k, x.ne[1], variant.rows, variant.stages);
    launch_q5_small_t_serve(x, w, out, stream);
    return true;
#else
    (void)x; (void)w; (void)out; (void)stream;
    return false;
#endif
}

template <int ColsPerTile>
void launch_simt(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t rows     = out.ne[0];
    const std::int32_t k        = x.ne[0];
    const std::int32_t cols     = x.ne[1];
    const std::int32_t out_ld   = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    const std::int32_t padded_k = w.padded_shape[1];
    const auto* xp              = static_cast<const __nv_bfloat16*>(x.data);
    const bool aligned_x = (k % 8) == 0 && (reinterpret_cast<std::uintptr_t>(xp) & 0xfu) == 0;
    const std::int32_t full_slabs = aligned_x ? k / 1024 : 0;
    constexpr int kThreads        = kRowsPerBlock * 32;
    const dim3 grid(static_cast<unsigned>(div_up(rows, kRowsPerBlock)),
                    static_cast<unsigned>(div_up(cols, ColsPerTile)), 1u);
    q5_rowsplit_gemm_simt_kernel<Q5RowSplitSimtSchedule, ColsPerTile, kRowsPerBlock, kStages>
        <<<grid, kThreads, 0, stream>>>(xp, static_cast<const std::uint8_t*>(w.qdata),
                                        static_cast<const std::uint8_t*>(w.qhigh),
                                        static_cast<const std::uint8_t*>(w.scales),
                                        static_cast<__nv_bfloat16*>(out.data), nullptr, rows,
                                        out_ld, k, cols, padded_k, full_slabs);
    CUDA_CHECK(cudaGetLastError());
}

template <int ColsPerTile>
void launch_simt_route(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    for_each_token_slice(x.ne[1], ColsPerTile, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor out_slice     = out.slice(1, offset, count);
        launch_simt<ColsPerTile>(x_slice, w, out_slice, stream);
    });
}

template <int Cols, int FullSlabs, int Stride>
void launch_split2(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    constexpr int kThreads = 2 * 32;
    const dim3 grid(static_cast<unsigned>(out.ne[0]), 1u, 1u);
    q5_rowsplit_gemm_simt_split2_kernel<Q5RowSplitSimtSchedule, Cols, FullSlabs, Stride>
        <<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.qhigh), static_cast<const std::uint8_t*>(w.scales),
            static_cast<__nv_bfloat16*>(out.data), out.ne[0], x.ne[0], x.ne[1], w.padded_shape[1],
            FullSlabs);
}

template <int Cols>
void dispatch_split2_cols(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (w.k == 6144) {
        launch_split2<Cols, 6, 6144>(x, w, out, stream);
    } else if (w.k == 17408) {
        launch_split2<Cols, 17, 17408>(x, w, out, stream);
    } else {
        throw std::invalid_argument("q5 split2 SIMT: unsupported exact K");
    }
}

template <int Cols>
void launch_split4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    constexpr int kThreads = 4 * 32;
    const dim3 grid(static_cast<unsigned>(out.ne[0]), 1u, 1u);
    const std::int32_t out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    q5_rowsplit_gemm_simt_split4_kernel<Q5RowSplitSimtSchedule, Cols, 5, 5120>
        <<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.qhigh), static_cast<const std::uint8_t*>(w.scales),
            static_cast<__nv_bfloat16*>(out.data), nullptr, out.ne[0], out_ld, x.ne[0], x.ne[1],
            w.padded_shape[1], 5);
}

template <class Launch>
void dispatch_exact_cols(std::int32_t cols, Launch&& launch) {
    switch (cols) {
    case 2:
        launch.template operator()<2>();
        return;
    case 3:
        launch.template operator()<3>();
        return;
    case 4:
        launch.template operator()<4>();
        return;
    case 5:
        launch.template operator()<5>();
        return;
    case 6:
        launch.template operator()<6>();
        return;
    default:
        throw std::invalid_argument("q5 exact SIMT: column count must be in [2,6]");
    }
}

}

void launch_q5_simt_r8_c4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (try_q5_small_t_mma(x, w, out, stream)) { return; }
    launch_simt_route<4>(x, w, out, stream);
}

void launch_q5_simt_r8_c5(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (try_q5_small_t_mma(x, w, out, stream)) { return; }
    launch_simt_route<5>(x, w, out, stream);
}

void launch_q5_simt_r8_c8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (try_q5_small_t_mma(x, w, out, stream)) { return; }
    launch_simt_route<8>(x, w, out, stream);
}

void launch_q5_simt_split2_exact(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream) {
    dispatch_exact_cols(x.ne[1],
                        [&]<int Cols>() { dispatch_split2_cols<Cols>(x, w, out, stream); });
    CUDA_CHECK(cudaGetLastError());
}

void launch_q5_simt_split4_exact(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream) {
    dispatch_exact_cols(x.ne[1], [&]<int Cols>() { launch_split4<Cols>(x, w, out, stream); });
    CUDA_CHECK(cudaGetLastError());
}

}
