#pragma once

#include "core/tensor.h"
#include "core/arena.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear/q4/q4_xf8s_planes.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {

using Q4Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

void launch_q4_gemv_r4_w1_direct(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream);
void launch_q4_gemv_r1_w8_direct(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream);
void launch_q4_simt_r8_c4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_simt_r8_c5(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_simt_r8_c8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_simt_r8_c8_swap(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_draft_head_small_t(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream);
void launch_q4_small_t_serve(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
bool q4_small_t_serve_supports_k(std::int32_t k) noexcept;
bool q4_rows32_fills_machine(std::int32_t n);
bool q4_decode_mma_switch_on() noexcept;
bool q4_mma_t5_8_switch_on() noexcept;
bool q4_swap_v2_switch_on() noexcept;
bool q4_gateup_rows32_switch_on() noexcept;
void launch_q4_gateup_rows32_serve(const Tensor& x, const Weight& w, Tensor& out,
                                   cudaStream_t stream);
bool q4_serve_mma_switch_on() noexcept;
void launch_q4_serve_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_serve_mma_variant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                 int rows_per_cta, int stages);
struct Q4ServeMmaVariant {
    int rows;
    int stages;
};
Q4ServeMmaVariant q4_serve_mma_variant(int n, int t) noexcept;

inline constexpr std::int32_t kQ4DrafterBandMinT = 17;
inline constexpr std::int32_t kQ4DrafterBandMaxT = 24;
bool q4_drafter_band_switch_on() noexcept;
using Q4DrafterBandScope = ::starlight::ops::SmallTBandScope;
bool q4_drafter_band_scope_active() noexcept;
bool q4_drafter_band_admits(std::int32_t n, std::int32_t k, std::int32_t t) noexcept;
void launch_q4_serve_mma_wide(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_drafter_band(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c48(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c56(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c64(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c64_endpoint(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream);
void launch_q4_mma_r64_c72(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c80(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c96(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c104_bounded(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream);
void launch_q4_mma_r64_c112_partial(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream);
void launch_q4_mma_r64_c112(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c120_partial(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream);
void launch_q4_mma_r64_c120(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q4_mma_r64_c128(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

void launch_q4_verify_f8mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                            WorkspaceArena* workspace, Xf8sPlanes* round_planes = nullptr);
namespace { struct q3_fwd; }
void launch_q3_verify_f8mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                            WorkspaceArena* workspace, Xf8sPlanes* round_planes = nullptr);

}
