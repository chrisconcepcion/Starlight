#pragma once
#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

typedef __hip_bfloat16  __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

#define __float2bfloat16_rn __float2bfloat16
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(const float2 a) {
  return __float22bfloat162_rn(a);
}
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
  float2 t; t.x = lo; t.y = hi;
  return __float22bfloat162_rn(t);
}
#define __bfloat162float_rn(x) __bfloat162float(x)

#if !defined(HIP_VERSION_MAJOR) || (HIP_VERSION_MAJOR < 7)
__host__ __device__ inline __hip_bfloat162 __hsub2_rn(const __hip_bfloat162 a,
                                                      const __hip_bfloat162 b) {
  return __hsub2(a, b);
}
#endif
