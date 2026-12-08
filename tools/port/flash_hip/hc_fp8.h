#pragma once
#if defined(STARLIGHT_FN_CUDA_HCFP8)
#include <cuda_runtime.h>
using hipStream_t = cudaStream_t;
#else
#include <hip/hip_runtime.h>
#endif

#include <cstdint>

#include "kernels.h"

namespace starlight::flash_next::k {

bool hc_pre_fused_fp8(const std::uint8_t* Wdq, const std::uint8_t* Wds, const std::uint8_t* Wuq, const std::uint8_t* Wus, const std::uint16_t* Wi, const float* scale, const float* x,
                      float* mixed, float* inj, float* a_scratch, float* inv_scratch, int T, int D, int R, float eps, float alpha_d, float alpha_i, hipStream_t s, void* q8 = nullptr, int part = 3);

void gemv_fp8blk(const std::uint8_t* Wq, const std::uint8_t* Wsc, const float* x, float* y, int n_in, int n_out, int T, float alpha, Act act, hipStream_t s);

void dequant_fp8blk_to_bf16(const std::uint8_t* Wq, const std::uint8_t* Wsc, std::uint16_t* out, int n_out, int n_in, hipStream_t s);

void hc_fp8_set_par(int mode);
void hc_fp8_set_upv2(int mode);
void hc_fp8_set_rows(int rows);
#if defined(STARLIGHT_FN_CUDA_HCFP8)
void hc_fp8_set_down2(int mode);
void hc_fp8_set_uptm(int mode);
#endif
#if defined(STARLIGHT_FN_CUDA_HCFP8)
void hc_fp8_set_pdl(int mode);
void hc_fp8_set_tf(int mode);
unsigned long long hc_fp8_tf_launches(int which);
#endif

void fp8_decode_table(float* out_dev, hipStream_t s);
}
