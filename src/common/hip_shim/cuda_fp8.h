#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

typedef unsigned char __nv_fp8_storage_t;

namespace starlight_hip_shim_fp8 {
__device__ __host__ __forceinline__ float e4m3fn_to_f32(std::uint8_t b) {
  const unsigned sign = b >> 7;
  const unsigned exp  = (b >> 3) & 0x0Fu;
  const unsigned man  = b & 0x07u;
  if ((exp == 15u) && (man == 7u)) { return 0.0f / 0.0f; }
  if (exp == 0u) {
    const float v = static_cast<float>(man) * 0.001953125f;
    return sign ? -v : v;
  }
  const std::uint32_t bits =
      (static_cast<std::uint32_t>(sign) << 31) |
      ((exp + 120u) << 23) | (man << 20);
  float v;
  static_cast<void>(v);
  {
    unsigned char* d = reinterpret_cast<unsigned char*>(&v);
    const unsigned char* s = reinterpret_cast<const unsigned char*>(&bits);
    for (int i = 0; i < 4; ++i) d[i] = s[i];
  }
  return v;
}
}

struct __nv_fp8x2_e4m3 {
  unsigned short __x = 0;
  __device__ __host__ operator float2() const {
    float2 r;
    r.x = starlight_hip_shim_fp8::e4m3fn_to_f32(static_cast<std::uint8_t>(__x & 0xFF));
    r.y = starlight_hip_shim_fp8::e4m3fn_to_f32(static_cast<std::uint8_t>(__x >> 8));
    return r;
  }
};

struct __nv_fp8_e4m3 {
  unsigned char __x = 0;
  __device__ __host__ operator float() const {
    return starlight_hip_shim_fp8::e4m3fn_to_f32(__x);
  }
};
