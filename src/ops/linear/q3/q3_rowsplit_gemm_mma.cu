#include "core/arena.h"
#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q3/q3_mma_launch.h"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_pair_ksplit.cuh"
#include "ops/linear/q3/q3_wide_ksplit.cuh"
#include "ops/linear/q3/q3_wide_tma_stage.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

using Q3MmaPrefillSchedule = Q3MmaR64C16S2W4;

static_assert(q3_mma_prefill_catalog_is_closed(), "Q3 MMA prefill catalog must stay closed+exact");
static_assert(q3_mma_c128_verify_catalog_is_closed(),
              "Q3 MMA C128 verify catalog must stay closed+exact+leak-free");
static_assert(q3_mma_c16pair_catalog_is_closed(),
              "Q3 MMA pair-C16 draft catalog must stay closed+exact+band-disjoint");
static_assert(!name_starts_with(kQ3MmaC16PairScheduleName, kQ3MmaPrefillScheduleName),
              "pair-C16 route name must not collide with the served prefill-C16 name");
static_assert(!name_starts_with(kQ3MmaPrefillWideScheduleName, kQ3MmaPrefillScheduleName),
              "wide-BTile route name collides with the served prefill-C16 name");
static_assert(!name_starts_with(kQ3MmaPrefillScheduleName, kQ3MmaPrefillWideScheduleName),
              "served prefill-C16 name collides with the wide-BTile name (other dir)");
static_assert(!name_starts_with(kQ3MmaC128VerifyScheduleName, kQ3MmaPrefillWideScheduleName) &&
                  !name_starts_with(kQ3MmaPrefillWideScheduleName, kQ3MmaC128VerifyScheduleName),
              "wide-BTile name must stay prefix-distinct from the C128 route name");
static_assert(!name_starts_with(kQ3MmaPairNarrowScheduleName, kQ3MmaC16PairScheduleName) &&
                  !name_starts_with(kQ3MmaC16PairScheduleName, kQ3MmaPairNarrowScheduleName),
              "pair-narrow route name collides with the C16 pair draft name");
static_assert(!name_starts_with(kQ3MmaPairNarrowScheduleName, kQ3MmaPrefillScheduleName) &&
                  !name_starts_with(kQ3MmaPrefillScheduleName, kQ3MmaPairNarrowScheduleName),
              "pair-narrow route name collides with the served prefill-C16 name");
static_assert(!name_starts_with(kQ3MmaPairKSplitScheduleName, kQ3MmaC16PairScheduleName) &&
                  !name_starts_with(kQ3MmaC16PairScheduleName, kQ3MmaPairKSplitScheduleName),
              "pair-ksplit route name collides with the C16 pair draft name");
static_assert(!name_starts_with(kQ3MmaPairKSplitScheduleName, kQ3MmaPairNarrowScheduleName) &&
                  !name_starts_with(kQ3MmaPairNarrowScheduleName, kQ3MmaPairKSplitScheduleName),
              "pair-ksplit route name collides with the pair-narrow name");
static_assert(!name_starts_with(kQ3MmaPairKSplitScheduleName, kQ3MmaPrefillScheduleName) &&
                  !name_starts_with(kQ3MmaPrefillScheduleName, kQ3MmaPairKSplitScheduleName),
              "pair-ksplit route name collides with the served prefill-C16 name");
static_assert(q3_mma_pair_ksplit_catalog_is_closed(),
              "Q3 MMA pair-KSPLIT catalog must stay closed + parent-band members only");

static_assert(Q3MmaR64C16S2W4CG::kPairCodesStage && Q3MmaR64C32S2W4CG::kPairCodesStage,
              "201 CG twins must carry PairCodesStage=true");
static_assert(static_cast<int>(Q3MmaR64C16S2W4CG::kQuantCache) ==
                      static_cast<int>(starlight::ops::Cache::cg) &&
                  static_cast<int>(Q3MmaR64C32S2W4CG::kQuantCache) ==
                      static_cast<int>(starlight::ops::Cache::cg),
              "201 CG twins must stage codes at cg (the policy under test)");
static_assert(Q3PairKSplitScheduleCG::kPairCodesStage &&
                  static_cast<int>(Q3PairKSplitScheduleCG::kQuantCache) ==
                      static_cast<int>(starlight::ops::Cache::cg),
              "ksplit CG twin must carry the seam at cg");

template <class Schedule, bool Full>
void launch_mma_kernel(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    const __nv_bfloat16* residual = nullptr;
    auto* outp = static_cast<__nv_bfloat16*>(out.data);

    const std::int32_t rows     = out.ne[0];
    const std::int32_t k        = x.ne[0];
    const std::int32_t cols     = x.ne[1];
    const std::int32_t padded_k = w.padded_shape[1];
    const dim3 grid(static_cast<unsigned>(div_up(rows, Schedule::kBlockRows)),
                    static_cast<unsigned>(div_up(cols, Schedule::kBlockCols)), 1u);

    q3_rowsplit_gemm_mma_kernel<Schedule, Full, Q3MmaEpilogue::Store>
        <<<grid, Schedule::kThreads, 0, stream>>>(xp, codes, scales, residual, outp, rows, k,
                                                  cols, padded_k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, bool Full>
void launch_mma_kernel_addresidual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                   cudaStream_t stream) {
    const auto* xp       = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes    = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales   = static_cast<const std::uint16_t*>(w.scales);
    auto* outp           = static_cast<__nv_bfloat16*>(residual_out.data);
    const __nv_bfloat16* residual = outp;

    const std::int32_t rows     = residual_out.ne[0];
    const std::int32_t k        = x.ne[0];
    const std::int32_t cols     = x.ne[1];
    const std::int32_t padded_k = w.padded_shape[1];
    const dim3 grid(static_cast<unsigned>(div_up(rows, Schedule::kBlockRows)),
                    static_cast<unsigned>(div_up(cols, Schedule::kBlockCols)), 1u);

    q3_rowsplit_gemm_mma_kernel<Schedule, Full, Q3MmaEpilogue::AddResidual>
        <<<grid, Schedule::kThreads, 0, stream>>>(xp, codes, scales, residual, outp, rows, k,
                                                  cols, padded_k);
    CUDA_CHECK(cudaGetLastError());
}

}

const char* q3_mma_prefill_schedule_name() noexcept {
    return kQ3MmaPrefillScheduleName;
}

bool q3_mma_c16pair_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_MMA_C16_PAIR", q3_mma_c16pair_default_on());
}

bool q3_mma_pair_narrow_switch_on() noexcept {
    return q3_mma_c16pair_switch_on() &&
           starlight::env_flag("STARLIGHT_Q3_MMA_PAIR_NARROW", false);
}

void launch_q3_mma_pair_narrow(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t s) {
    if (!q3_mma_pair_narrow_admits_t(w.n, w.k, x.ne[1])) {
        throw std::invalid_argument("q3 MMA PAIR-NARROW: geometry is not in the narrow band");
    }
    using Schedule = Q3MmaR64C8S2W4;
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (x.ne[1] % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        x.ne[1], Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor out_slice     = out.slice(1, offset, count);
            if (full) {
                launch_mma_kernel<Schedule, true>(x_slice, w, out_slice, s);
            } else {
                launch_mma_kernel<Schedule, false>(x_slice, w, out_slice, s);
            }
        });
}

bool q3_mma_pair_ksplit_switch_on() noexcept {
    return q3_mma_c16pair_switch_on() &&
           starlight::env_flag("STARLIGHT_Q3_MMA_PAIR_KSPLIT", true);
}

bool q3_mma_cg_stage_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_MMA_CG_STAGE", true);
}

bool q3_mma_prmt_stage_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_MMA_PRMT_STAGE", true);
}

namespace {
bool q3_cg_stage_pair_k128_ok(const Weight& w) noexcept {
    return w.padded_shape[1] % 128 == 0 && w.padded_shape[1] == w.k;
}
bool q3_cg_stage_pair_k256_ok(const Weight& w) noexcept {
    return w.padded_shape[1] % 256 == 0 && w.padded_shape[1] == w.k;
}

template <class Schedule>
void launch_mma_picked_store(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t s,
                             bool full) {
    if (full) { launch_mma_kernel<Schedule, true>(x, w, out, s); }
    else { launch_mma_kernel<Schedule, false>(x, w, out, s); }
}
template <class Schedule>
void launch_mma_picked_addresidual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                   cudaStream_t s, bool full) {
    if (full) { launch_mma_kernel_addresidual<Schedule, true>(x, w, residual_out, s); }
    else { launch_mma_kernel_addresidual<Schedule, false>(x, w, residual_out, s); }
}
template <class Fixture, class CG, class FixturePRMT, class CGPRMT>
void launch_mma_composed(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t s,
                         bool full, bool cg, bool prmt) {
    if (cg) {
        if (prmt) { launch_mma_picked_store<CGPRMT>(x, w, out, s, full); }
        else { launch_mma_picked_store<CG>(x, w, out, s, full); }
    } else {
        if (prmt) { launch_mma_picked_store<FixturePRMT>(x, w, out, s, full); }
        else { launch_mma_picked_store<Fixture>(x, w, out, s, full); }
    }
}
template <class Fixture, class CG, class FixturePRMT, class CGPRMT>
void launch_mma_composed_addresidual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                     cudaStream_t s, bool full, bool cg, bool prmt) {
    if (cg) {
        if (prmt) { launch_mma_picked_addresidual<CGPRMT>(x, w, residual_out, s, full); }
        else { launch_mma_picked_addresidual<CG>(x, w, residual_out, s, full); }
    } else {
        if (prmt) { launch_mma_picked_addresidual<FixturePRMT>(x, w, residual_out, s, full); }
        else { launch_mma_picked_addresidual<Fixture>(x, w, residual_out, s, full); }
    }
}
}

bool q3_wide_ksplit_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_WIDE_KSPLIT", true);
}

bool q3_wide_ksplit_route_active(const Weight& w, std::int32_t tokens) noexcept {
    return q3_wide_ksplit_switch_on() && q3_mma_cg_stage_switch_on() &&
           q3_mma_prmt_stage_switch_on() && q3_cg_stage_pair_k128_ok(w) &&
           w.padded_shape[1] % 512 == 0 && tokens <= Q3MmaR64C32S2W4CGPRMT::kBlockCols;
}

int q3_pair_cross_split_factor(const Weight& w, std::int32_t tokens) noexcept {
    if (!q3_mma_cg_stage_switch_on() || !q3_mma_prmt_stage_switch_on()) { return 0; }
    if (!q3_cg_stage_pair_k256_ok(w)) { return 0; }
    int v = 4;
    if (const char* s = std::getenv("STARLIGHT_Q3_PAIR_CROSS")) { v = std::atoi(s); }
    if (v != 2 && v != 4) { return 0; }
    if (w.padded_shape[1] % (256 * v) != 0) { return 0; }
    if (tokens > Q3PairKSplitScheduleCGPRMT::kBlockCols) { return 0; }
    return v;
}

bool q3_wide_ksc8_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_WIDE_KSC8", true);
}

bool q3_wide_tma_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_WIDE_TMA", true);
}

bool q3_prefill_wave_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_PREFILL_WAVE", false);
}

bool q3_prefill_wave_arm_active(const Weight& w) noexcept {
    return q3_prefill_wave_switch_on() && w.padded_shape[1] % 128 == 0 &&
           w.padded_shape[1] == w.k;
}

int q3_wide_ksplit_factor(const Weight& w) noexcept {
    if (q3_wide_ksc8_switch_on() && w.padded_shape[1] % 1024 == 0) { return 8; }
    return 4;
}

namespace {

starlight::DeviceBuffer& q3_wide_ksplit_partials(std::size_t bytes) {
    static std::mutex mu;
    static starlight::DeviceBuffer slots[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { dev = 0; }
    std::lock_guard<std::mutex> lock(mu);
    if (slots[dev].bytes < bytes) { slots[dev] = starlight::DeviceBuffer(bytes); }
    return slots[dev];
}

void launch_wide_ksplit_cgprmt(const Tensor& x, const Weight& w, Tensor& out,
                               cudaStream_t stream) {
    using Schedule = Q3MmaR64C32S2W4CGPRMT;
    const int kKS = q3_wide_ksplit_factor(w);
    const bool tma = q3_wide_tma_switch_on();
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* outp         = static_cast<__nv_bfloat16*>(out.data);
    const std::int32_t rows     = out.ne[0];
    const std::int32_t k        = x.ne[0];
    const std::int32_t cols     = x.ne[1];
    const std::int32_t padded_k = w.padded_shape[1];
    const dim3 grid(static_cast<unsigned>(div_up(rows, Schedule::kBlockRows)),
                    static_cast<unsigned>(kKS), 1u);
    auto* partial = static_cast<float*>(
        q3_wide_ksplit_partials(static_cast<std::size_t>(kKS) * cols * rows *
                                sizeof(float)).p);
    if (tma) {
        const CUtensorMap codes_map = q3_wide_make_codes_tma_map(
            codes, rows, padded_k / Schedule::kGroupK, "q3 wide TMA codes map");
        if (kKS == 8) {
            q3_wide_ctasksplit_tma_kernel<Schedule, 8>
                <<<grid, Schedule::kThreads, 0, stream>>>(xp, scales, partial, nullptr,
                                                          codes_map, rows, k, cols, padded_k);
        } else {
            q3_wide_ctasksplit_tma_kernel<Schedule, 4>
                <<<grid, Schedule::kThreads, 0, stream>>>(xp, scales, partial, nullptr,
                                                          codes_map, rows, k, cols, padded_k);
        }
    } else if (kKS == 8) {
        q3_wide_ctasksplit_kernel<Schedule, 8>
            <<<grid, Schedule::kThreads, 0, stream>>>(xp, codes, scales, partial, rows, k,
                                                      cols, padded_k);
    } else {
        q3_wide_ctasksplit_kernel<Schedule, 4>
            <<<grid, Schedule::kThreads, 0, stream>>>(xp, codes, scales, partial, rows, k,
                                                      cols, padded_k);
    }
    if (kKS == 8) {
        q3_wide_ctasksplit_reduce<8>
            <<<static_cast<unsigned>((static_cast<std::int64_t>(rows) * cols + 255) / 256), 256,
               0, stream>>>(partial, outp, rows, cols);
    } else {
        q3_wide_ctasksplit_reduce<4>
            <<<static_cast<unsigned>((static_cast<std::int64_t>(rows) * cols + 255) / 256), 256,
               0, stream>>>(partial, outp, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_pair_cross_cgprmt(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t s,
                              int cross) {
    using Schedule = Q3PairKSplitScheduleCGPRMT;
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* outp         = static_cast<__nv_bfloat16*>(out.data);
    const std::int32_t rows     = static_cast<std::int32_t>(w.n);
    const std::int32_t k        = static_cast<std::int32_t>(w.k);
    const std::int32_t cols     = static_cast<std::int32_t>(x.ne[1]);
    const std::int32_t padded_k = static_cast<std::int32_t>(w.padded_shape[1]);
    const dim3 grid(static_cast<unsigned>(rows / Schedule::kBlockRows),
                    static_cast<unsigned>(cross), 1u);
    auto* partial = static_cast<float*>(
        q3_wide_ksplit_partials(static_cast<std::size_t>(cross) * cols * rows *
                                sizeof(float)).p);
    if (cross == 4) {
        q3_rowsplit_gemm_pair_ctasksplit_kernel<Schedule, 4>
            <<<grid, Schedule::kThreads, 0, s>>>(xp, codes, scales, partial, rows, k, cols,
                                                  padded_k);
        q3_pair_ctasksplit_reduce<4>
            <<<static_cast<unsigned>((static_cast<std::int64_t>(rows) * cols + 255) / 256), 256,
               0, s>>>(partial, outp, rows, cols);
    } else {
        q3_rowsplit_gemm_pair_ctasksplit_kernel<Schedule, 2>
            <<<grid, Schedule::kThreads, 0, s>>>(xp, codes, scales, partial, rows, k, cols,
                                                  padded_k);
        q3_pair_ctasksplit_reduce<2>
            <<<static_cast<unsigned>((static_cast<std::int64_t>(rows) * cols + 255) / 256), 256,
               0, s>>>(partial, outp, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

}

void launch_q3_mma_pair_ksplit(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t s) {
    if (!q3_mma_pair_ksplit_admits_t(w.n, w.k, x.ne[1], w.padded_shape[1])) {
        throw std::invalid_argument("q3 MMA PAIR-KSPLIT: geometry is not in the k-split band");
    }
    if (const int cross = q3_pair_cross_split_factor(w, static_cast<std::int32_t>(x.ne[1]));
        cross > 0) {
        launch_pair_cross_cgprmt(x, w, out, s, cross);
        return;
    }
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* outp         = static_cast<__nv_bfloat16*>(out.data);
    const bool cg   = q3_mma_cg_stage_switch_on() && q3_cg_stage_pair_k256_ok(w);
    const bool prmt = q3_mma_prmt_stage_switch_on();
    auto launch = [&](auto Schedule_) {
        using Schedule = decltype(Schedule_);
        const dim3 grid(static_cast<unsigned>(w.n / Schedule::kBlockRows), 1u, 1u);
        q3_rowsplit_gemm_pair_ksplit_kernel<Schedule>
            <<<grid, Schedule::kThreads, 0, s>>>(xp, codes, scales, outp,
                                                 static_cast<std::int32_t>(w.n),
                                                 static_cast<std::int32_t>(w.k),
                                                 static_cast<std::int32_t>(x.ne[1]),
                                                 static_cast<std::int32_t>(w.padded_shape[1]));
    };
    if (cg) {
        if (prmt) { launch(Q3PairKSplitScheduleCGPRMT{}); }
        else { launch(Q3PairKSplitScheduleCG{}); }
    } else {
        if (prmt) { launch(Q3PairKSplitScheduleCAPRMT{}); }
        else { launch(Q3PairKSplitSchedule{}); }
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_q3_mma_pair_c16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t s) {
    if (!q3_mma_c16pair_admits(w.n, w.k)) {
        throw std::invalid_argument("q3 MMA PAIR-C16: geometry is not in the draft catalog");
    }
    using Schedule = Q3MmaPrefillSchedule;
    const bool cg = q3_mma_cg_stage_switch_on() && q3_cg_stage_pair_k128_ok(w);
    const bool prmt = q3_mma_prmt_stage_switch_on();
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (x.ne[1] % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        x.ne[1], Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor out_slice     = out.slice(1, offset, count);
            launch_mma_composed<Q3MmaPrefillSchedule, Q3MmaR64C16S2W4CG,
                                Q3MmaR64C16S2W4CAPRMT, Q3MmaR64C16S2W4CGPRMT>(
                x_slice, w, out_slice, s, full, cg, prmt);
        });
}

void launch_q3_mma_pair_c16_addresidual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                        cudaStream_t s) {
    if (!q3_mma_c16pair_admits(w.n, w.k)) {
        throw std::invalid_argument("q3 MMA PAIR-C16 residual: geometry is not in the draft catalog");
    }
    using Schedule = Q3MmaPrefillSchedule;
    const bool cg = q3_mma_cg_stage_switch_on() && q3_cg_stage_pair_k128_ok(w);
    const bool prmt = q3_mma_prmt_stage_switch_on();
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (x.ne[1] % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        x.ne[1], Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice       = x.slice(1, offset, count);
            Tensor residual_slice      = residual_out.slice(1, offset, count);
            launch_mma_composed_addresidual<Q3MmaPrefillSchedule, Q3MmaR64C16S2W4CG,
                                            Q3MmaR64C16S2W4CAPRMT, Q3MmaR64C16S2W4CGPRMT>(
                x_slice, w, residual_slice, s, full, cg, prmt);
        });
}

bool q3_mma_c128_verify_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_MMA_C128_VERIFY", true);
}

void launch_q3_mma_prefill_c128verify(const Tensor& x, const Weight& w, Tensor& out,
                                      cudaStream_t stream) {
    using Schedule = Q3MmaC128VerifyW64N16;
    if (!q3_mma_c128_verify_admits(w.n, w.k)) {
        throw std::invalid_argument("q3 MMA C128 VERIFY: geometry is not in the verify catalog");
    }
    const bool wave = q3_prefill_wave_arm_active(w);
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (x.ne[1] % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        x.ne[1], Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor out_slice     = out.slice(1, offset, count);
            if (wave) {
                if (full) {
                    launch_mma_kernel<Q3C128VerifyW64N16CGPRMT, true>(x_slice, w, out_slice, stream);
                } else {
                    launch_mma_kernel<Q3C128VerifyW64N16CGPRMT, false>(x_slice, w, out_slice, stream);
                }
            } else if (full) {
                launch_mma_kernel<Schedule, true>(x_slice, w, out_slice, stream);
            } else {
                launch_mma_kernel<Schedule, false>(x_slice, w, out_slice, stream);
            }
        });
}

void launch_q3_mma_prefill_r64c16(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    if (!q3_mma_prefill_admits(w.n, w.k)) {
        throw std::invalid_argument("q3 MMA prefill: geometry is not in the closed catalog");
    }
    const bool full = (w.n % Q3MmaPrefillSchedule::kBlockRows == 0) &&
                      (x.ne[1] % Q3MmaPrefillSchedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    const bool cg = q3_mma_cg_stage_switch_on() && q3_cg_stage_pair_k128_ok(w);
    const bool prmt = q3_mma_prmt_stage_switch_on();
    for_each_token_slice(
        x.ne[1], Q3MmaPrefillSchedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor out_slice     = out.slice(1, offset, count);
            launch_mma_composed<Q3MmaPrefillSchedule, Q3MmaR64C16S2W4CG,
                                Q3MmaR64C16S2W4CAPRMT, Q3MmaR64C16S2W4CGPRMT>(
                x_slice, w, out_slice, stream, full, cg, prmt);
        });
}

bool q3_mma_prefill_wide_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL_WIDE", true);
}

void launch_q3_mma_prefill_wide(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    using Schedule = Q3MmaR64C32S2W4;
    if (!q3_mma_prefill_admits(w.n, w.k)) {
        throw std::invalid_argument("q3 MMA prefill WIDE: geometry is not in the closed catalog");
    }
    const bool cg = q3_mma_cg_stage_switch_on() && q3_cg_stage_pair_k128_ok(w);
    const bool prmt = q3_mma_prmt_stage_switch_on();
    const bool ksplit4 = q3_wide_ksplit_route_active(w, x.ne[1]);
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (x.ne[1] % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q3RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        x.ne[1], Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor out_slice     = out.slice(1, offset, count);
            if (ksplit4) { launch_wide_ksplit_cgprmt(x_slice, w, out_slice, stream); }
            else {
                launch_mma_composed<Q3MmaR64C32S2W4, Q3MmaR64C32S2W4CG,
                                    Q3MmaR64C32S2W4CAPRMT, Q3MmaR64C32S2W4CGPRMT>(
                    x_slice, w, out_slice, stream, full, cg, prmt);
            }
        });
}

}
