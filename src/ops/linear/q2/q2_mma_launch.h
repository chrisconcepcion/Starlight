#pragma once

#include "core/tensor.h"
#include "ops/linear/q2/q2_rowsplit_gemm_mma.cuh"
#include "ops/linear/q2/q2_prmt_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"

#include <cstdint>

namespace starlight::ops::detail {

using Q2MmaR64C16S2W4 = Q3RowSplitMmaGemmSchedule<64, 16, 16, 16, 2, 12,
                                                  Q3FragmentPipeline::PingPong,
                                                  Cache::ca, Cache::ca,
                                                  16 ,
                                                  Q2MmaDecodeAtom>;

using Q2MmaR64C16S2W4CG = Q3RowSplitMmaGemmSchedule<64, 16, 16, 16, 2, 12,
                                                    Q3FragmentPipeline::PingPong,
                                                    Cache::cg, Cache::cg,
                                                    16 ,
                                                    Q2MmaDecodeAtom,
                                                    true>;
using Q2MmaR64C16S2W4CAPRMT = Q3RowSplitMmaGemmSchedule<64, 16, 16, 16, 2, 12,
                                                        Q3FragmentPipeline::PingPong,
                                                        Cache::ca, Cache::ca,
                                                        16 ,
                                                        Q2PrmtDecodeAtom,
                                                        false>;
using Q2MmaR64C16S2W4CGPRMT = Q3RowSplitMmaGemmSchedule<64, 16, 16, 16, 2, 12,
                                                        Q3FragmentPipeline::PingPong,
                                                        Cache::cg, Cache::cg,
                                                        16 ,
                                                        Q2PrmtDecodeAtom,
                                                        true>;

using Q2MmaC128VerifyW64N16 = Q3RowSplitMmaGemmSchedule<64, 128, 64, 16, 2, 2,
                                                        Q3FragmentPipeline::Serial,
                                                        Cache::ca, Cache::ca,
                                                        16 ,
                                                        Q2MmaDecodeAtom>;

const char* q2_mma_prefill_schedule_name() noexcept;

void launch_q2_mma_prefill_r64c16_residual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                           cudaStream_t stream);

void launch_q2_mma_prefill_r64c16_store(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream);

bool q2_mma_c128_verify_switch_on() noexcept;
bool q2_mma_c16pair_switch_on() noexcept;
bool q2_cg_chunk_switch_on() noexcept;
bool q2_prmt_switch_on() noexcept;
void launch_q2_mma_prefill_c128verify(const Tensor& x, const Weight& w, Tensor& out,
                                      cudaStream_t stream);

}
