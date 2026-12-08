#include "ops/linear/q2/q2_mma_launch.h"

#include <cuda_runtime.h>

namespace a215 {
using namespace starlight::ops::detail;
using Cand = Q2MmaC128VerifyW64N16;
using Ship = Q2MmaR64C16S2W4;

extern "C" int cand_threads() { return Cand::kThreads; }
extern "C" int cand_block_rows() { return Cand::kBlockRows; }
extern "C" int cand_block_cols() { return Cand::kBlockCols; }

extern "C" void launch_candidate_arm(const unsigned short* x, const unsigned char* codes,
                                     const unsigned short* scales, unsigned short* out, int rows,
                                     int k, int cols, int padded_k, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((rows + Cand::kBlockRows - 1) / Cand::kBlockRows),
                    static_cast<unsigned>((cols + Cand::kBlockCols - 1) / Cand::kBlockCols));
    q3_rowsplit_gemm_mma_kernel<Cand, true, Q3MmaEpilogue::Store>
        <<<grid, Cand::kThreads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes,
                                              reinterpret_cast<const std::uint16_t*>(scales),
                                              nullptr, reinterpret_cast<__nv_bfloat16*>(out),
                                              rows, k, cols, padded_k);
}
extern "C" int ship_threads() { return Ship::kThreads; }
extern "C" int ship_block_rows() { return Ship::kBlockRows; }
extern "C" int ship_block_cols() { return Ship::kBlockCols; }

extern "C" void launch_q2_c16_arm(const unsigned short* x, const unsigned char* codes,
                                   const unsigned short* scales, unsigned short* out, int rows,
                                   int k, int cols, int padded_k, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((rows + Ship::kBlockRows - 1) / Ship::kBlockRows),
                    static_cast<unsigned>((cols + Ship::kBlockCols - 1) / Ship::kBlockCols));
    q3_rowsplit_gemm_mma_kernel<Ship, true, Q3MmaEpilogue::Store>
        <<<grid, Ship::kThreads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes,
                                              reinterpret_cast<const std::uint16_t*>(scales),
                                              nullptr, reinterpret_cast<__nv_bfloat16*>(out),
                                              rows, k, cols, padded_k);
}
}
