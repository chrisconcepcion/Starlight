#include "ops/linear/q2/q2_mma_launch.h"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q2/q2_mma_store_geometry.h"
#include "ops/linear/q2/q2_mma_catalog.h"
#include "ops/linear/q2/q2_rowsplit_gemm_mma.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cuda_bf16.h>

#include <stdexcept>

namespace starlight::ops::detail {

const char* q2_mma_prefill_schedule_name() noexcept {
    return "linear_add.q2.mma_r64c16_s2.pingpong.add_residual.perf_candidate";
}

namespace {
template <Q3MmaEpilogue Epilogue, class Sched>
void launch_q2_mma_prefill_r64c16_sched(const Tensor& x, const Weight& w, Tensor& dst,
                                        cudaStream_t stream) {
    static_assert(Sched::kCodeBytesPerGroup ==
                      Q2RowSplitStorage::kCodeBytesPerGroup,
                  "q2 MMA staging must read the storage constant, not a re-typed numeral");
    static_assert(Sched::kStageChunks == 2, "16 B/group = two 8-B chunks");
    if (!q2_mma_store_admits(w.n, w.k, w.padded_shape[1])) {
        throw std::invalid_argument(
            "q2 MMA prefill: geometry outside the twin's admitted doors "
            "(plan k in {6144,17408} n=5120 | pair k=5120 family)");
    }
    if (w.k == 5120) {
        if (w.n % Sched::kBlockRows != 0) {
            throw std::invalid_argument("q2 MMA prefill: pair-door row count not block-exact");
        }
    }
    const auto* xp    = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    const std::int32_t rows = dst.ne[0];
    const std::int32_t k    = x.ne[0];
    const std::int32_t cols = x.ne[1];
    const bool full = (rows % Sched::kBlockRows == 0) && (cols % Sched::kBlockCols == 0) &&
                      (k == w.padded_shape[1]) && (k % Q2RowSplitStorage::kGroupK == 0);

    for_each_token_slice(
        cols, Sched::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor res_slice     = dst.slice(1, offset, count);
            const dim3 grid(static_cast<unsigned>(div_up(rows, Sched::kBlockRows)),
                            static_cast<unsigned>(div_up(res_slice.ne[1], Sched::kBlockCols)), 1u);
            const auto* xs = static_cast<const __nv_bfloat16*>(x_slice.data);
            const __nv_bfloat16* rs =
                Epilogue == Q3MmaEpilogue::AddResidual
                    ? static_cast<const __nv_bfloat16*>(res_slice.data)
                    : nullptr;
            auto* os       = static_cast<__nv_bfloat16*>(res_slice.data);
            if (full) {
                q3_rowsplit_gemm_mma_kernel<Sched, true, Epilogue>
                    <<<grid, Sched::kThreads, 0, stream>>>(xs, codes, scales, rs, os, rows, k,
                                                          res_slice.ne[1], w.padded_shape[1]);
            } else {
                q3_rowsplit_gemm_mma_kernel<Sched, false, Epilogue>
                    <<<grid, Sched::kThreads, 0, stream>>>(xs, codes, scales, rs, os, rows, k,
                                                          res_slice.ne[1], w.padded_shape[1]);
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

template <Q3MmaEpilogue Epilogue>
void launch_q2_mma_prefill_r64c16_impl(const Tensor& x, const Weight& w, Tensor& dst,
                                        cudaStream_t stream) {
    const bool cg   = q2_cg_chunk_switch_on();
    const bool prmt = q2_prmt_switch_on();
    const char* arm = cg ? (prmt ? "cg+prmt" : "cg+V1") : (prmt ? "ca+prmt" : "ca+V1");
    if (cg) {
        if (prmt) {
            launch_q2_mma_prefill_r64c16_sched<Epilogue, Q2MmaR64C16S2W4CGPRMT>(x, w, dst, stream);
        } else {
            launch_q2_mma_prefill_r64c16_sched<Epilogue, Q2MmaR64C16S2W4CG>(x, w, dst, stream);
        }
    } else {
        if (prmt) {
            launch_q2_mma_prefill_r64c16_sched<Epilogue, Q2MmaR64C16S2W4CAPRMT>(x, w, dst, stream);
        } else {
            launch_q2_mma_prefill_r64c16_sched<Epilogue, Q2MmaR64C16S2W4>(x, w, dst, stream);
        }
    }
    starlight::route_print_once(
        "q2_mma_r64c16: SCHED arm=%s cg_chunk=%d prmt=%d CodeBytes=16 PairStage=%d", arm,
        cg ? 1 : 0, prmt ? 1 : 0, cg ? 1 : 0);
}
}

bool q2_cg_chunk_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q2_CG_CHUNK", true);
}
bool q2_prmt_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q2_PRMT", false);
}

static_assert(Q2MmaR64C16S2W4CAPRMT::kSharedBytes == Q2MmaR64C16S2W4::kSharedBytes,
              "q2 ca+PRMT twin must be smem-identical to the fixture");
static_assert(Q2MmaR64C16S2W4CGPRMT::kSharedBytes == Q2MmaR64C16S2W4CG::kSharedBytes,
              "q2 cg+PRMT twin must be smem-identical to the cg twin");
static_assert(2 * Q2MmaR64C16S2W4CG::kCodeBytesPerGroup % 16 == 0,
              "q2 pair codes plane must be 16B-exact (cg contract)");

void launch_q2_mma_prefill_r64c16_residual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                           cudaStream_t stream) {
    launch_q2_mma_prefill_r64c16_impl<Q3MmaEpilogue::AddResidual>(x, w, residual_out, stream);
}

void launch_q2_mma_prefill_r64c16_store(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream) {
    launch_q2_mma_prefill_r64c16_impl<Q3MmaEpilogue::Store>(x, w, out, stream);
}

bool q2_mma_c128_verify_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q2_MMA_C128_VERIFY", true);
}

bool q2_mma_c16pair_switch_on() noexcept {
    return starlight::env_flag("STARLIGHT_Q2_MMA_C16_PAIR", false);
}

static_assert(q2_mma_c16pair_catalog_is_closed(),
              "q2 pair-C16 draft catalog closure/band-disjointness drifted");
static_assert(!name_starts_with(kQ2MmaC16PairScheduleName, kQ2MmaPrefillC16NamePrefix),
              "q2 draft name collides with served prefill-C16 prefix");
static_assert(!name_starts_with(kQ2MmaC128VerifyScheduleName, kQ2MmaC16PairScheduleName),
              "q2 VERIFY name must not be a prefix-extension of the draft name");

void launch_q2_mma_prefill_c128verify(const Tensor& x, const Weight& w, Tensor& out,
                                      cudaStream_t stream) {
    using Schedule = Q2MmaC128VerifyW64N16;
    static_assert(Schedule::kCodeBytesPerGroup == Q2RowSplitStorage::kCodeBytesPerGroup,
                  "verify staging must read the storage constant (transcribed law)");
    static_assert(Schedule::kStageChunks == 2, "16 B/group = two 8-B chunks");
    if (!q2_mma_c128_verify_admits_t(w.n, w.k, x.ne[1])) {
        throw std::invalid_argument(
            "q2 MMA C128 VERIFY: geometry/T not admitted by the verify band (shape outside "
            "the closed catalog OR T < the 128 floor -- q3's floor law, q2 form, ACT-244)");
    }
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    const bool full = (w.n % Schedule::kBlockRows == 0) &&
                      (x.ne[1] % Schedule::kBlockCols == 0) &&
                      w.k == w.padded_shape[1] &&
                      w.k % Q2RowSplitStorage::kGroupK == 0;
    for_each_token_slice(
        x.ne[1], Schedule::kBlockCols, [&](std::int32_t offset, std::int32_t count) {
            const Tensor x_slice = x.slice(1, offset, count);
            Tensor out_slice     = out.slice(1, offset, count);
            const dim3 grid(static_cast<unsigned>(div_up(w.n, Schedule::kBlockRows)),
                            static_cast<unsigned>(div_up(out_slice.ne[1], Schedule::kBlockCols)),
                            1u);
            const auto* xs = static_cast<const __nv_bfloat16*>(x_slice.data);
            auto* os       = static_cast<__nv_bfloat16*>(out_slice.data);
            if (full) {
                q3_rowsplit_gemm_mma_kernel<Schedule, true, Q3MmaEpilogue::Store>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        xs, codes, scales, nullptr, os, w.n, w.k, out_slice.ne[1],
                        w.padded_shape[1]);
            } else {
                q3_rowsplit_gemm_mma_kernel<Schedule, false, Q3MmaEpilogue::Store>
                    <<<grid, Schedule::kThreads, 0, stream>>>(
                        xs, codes, scales, nullptr, os, w.n, w.k, out_slice.ne[1],
                        w.padded_shape[1]);
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

void q2_linear_add_gemm_mma_residual_launch(const Tensor& x, const Weight& w,
                                            Tensor& residual_out, cudaStream_t stream) {
    launch_q2_mma_prefill_r64c16_residual(x, w, residual_out, stream);
}
}
