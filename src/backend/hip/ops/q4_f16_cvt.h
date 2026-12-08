#pragma once

#include <cstdio>
#include <cstdlib>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace starlight::hip_backend::ops {

__global__ inline void q4_cvt_bf16_f16_kernel(const std::uint16_t* __restrict__ x,
                                              std::uint16_t* __restrict__ y,
                                              std::int64_t n) {
    const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                            static_cast<std::int64_t>(threadIdx.x)) * 8;
    if (i + 8 <= n) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + i);
        const unsigned* w = reinterpret_cast<const unsigned*>(&v);
        unsigned out[4];
#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const unsigned b = w[pr];
            const float lo = __uint_as_float(b << 16);
            const float hi = __uint_as_float(b & 0xffff0000U);
            out[pr] = static_cast<unsigned>(__half_as_ushort(__float2half_rn(lo))) |
                      (static_cast<unsigned>(__half_as_ushort(__float2half_rn(hi))) << 16);
        }
        *reinterpret_cast<uint4*>(y + i) = *reinterpret_cast<uint4*>(out);
    } else {
        for (std::int64_t j = i; j < n; ++j) {
            const float f = __uint_as_float(static_cast<unsigned>(x[j]) << 16);
            y[j] = __half_as_ushort(__float2half_rn(f));
        }
    }
}

inline std::uint16_t* q4_f16_scratch(std::int64_t bytes_needed, hipStream_t stream) {
    static std::uint16_t* scratch = nullptr;
    static std::int64_t capacity = 0;
    if (bytes_needed > capacity) {
        if (scratch != nullptr) { hipFree(scratch); scratch = nullptr; }
        capacity = bytes_needed * 2 + (1 << 20);
        if (hipMalloc(&scratch, capacity) != hipSuccess) {
            capacity = 0;
            return nullptr;
        }
    }
    (void)stream;
    return scratch;
}

}
