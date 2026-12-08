#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define STARLIGHT_G11_HD __host__ __device__ __forceinline__
#else
#define STARLIGHT_G11_HD inline
#endif

namespace starlight::gfx11 {

STARLIGHT_G11_HD std::uint32_t f32_to_e4m3fn_rne(float x) {
    union { float f; std::uint32_t u; } v;
    v.f = x;
    const std::uint32_t sign = (v.u >> 24) & 0x80u;
    const std::uint32_t a = v.u & 0x7fffffffu;
    std::uint32_t mag;
    if (a > 0x7f800000u) {
        return 0x7fu;
    } else if (a == 0x7f800000u) {
        mag = 0x7fu;
    } else if (a < 0x3c800000u) {
        union { float f; std::uint32_t u; } m;
        m.u = a;
        const float t = m.f * 512.0f;
        mag = static_cast<std::uint32_t>(__builtin_rintf(t));
    } else {
        const std::uint32_t r = ((a + 0x7ffffu + ((a >> 20) & 1u)) >> 20) - 0x3c0u;
        mag = r > 0x7eu ? 0x7fu : r;
    }
    return sign | mag;
}

STARLIGHT_G11_HD int cvt_pk_fp8_f32_emu(float a, float b, int old, bool word_sel) {
    const std::uint32_t pair = f32_to_e4m3fn_rne(a) | (f32_to_e4m3fn_rne(b) << 8);
    const std::uint32_t o = static_cast<std::uint32_t>(old);
    const std::uint32_t r = word_sel ? ((o & 0x0000ffffu) | (pair << 16)) : ((o & 0xffff0000u) | pair);
    return static_cast<int>(r);
}

}
