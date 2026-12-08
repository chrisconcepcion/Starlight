#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops::dflash2 {

inline constexpr int kDFlash2Window    = 2048;
inline constexpr int kDFlash2HeadDim   = 128;
inline constexpr int kDFlash2HeadsQ    = 32;
inline constexpr int kDFlash2HeadsKV   = 8;
inline constexpr int kDFlash2Group     = kDFlash2HeadsQ / kDFlash2HeadsKV;
inline constexpr int kDFlash2MaxBlock  = 8;
inline constexpr int kDFlash2MaxLanes  = 3;

int block_attention_warps_per_cta(int T, int lanes, int sm_count) noexcept;

void launch_block_attention(const __nv_bfloat16* q,
                            const __nv_bfloat16* k_blk,
                            const __nv_bfloat16* v_blk,
                            const __nv_bfloat16* hist_k,
                            const __nv_bfloat16* hist_v,
                            const std::int32_t* positions,
                            const std::int32_t* hist_lo,
                            const std::int32_t* hist_hi,
                            float scale,
                            __nv_bfloat16* out,
                            int T, int lanes, cudaStream_t stream,
                            std::int32_t* admit_diag = nullptr);

[[nodiscard]] std::size_t block_attention_workspace_capacity_bytes(int T, int lanes);

}
