#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_prmt_decode_atom.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace detail = starlight::ops::detail;

__global__ void decode_loop_served(const std::uint8_t* codes, const std::uint16_t* scales,
                                   std::uint16_t* out, int iters) {
    using detail::Q3MmaDecodeAtom;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    std::uint32_t acc = 0;
    for (int it = 0; it < iters; ++it) {
        for (int local_row = warp; local_row < 64; local_row += 4) {
            const std::uint8_t* cb = codes + local_row * 24;
            const std::uint8_t* sp =
                reinterpret_cast<const std::uint8_t*>(scales + local_row);
            const auto w = Q3MmaDecodeAtom::decode_pair(cb, sp, 0, lane);
            acc += __bfloat16_as_ushort(w.x) + __bfloat16_as_ushort(w.y);
        }
    }
    out[threadIdx.x] = static_cast<std::uint16_t>(acc);
}

__global__ void decode_loop_prmt(const std::uint8_t* codes, const std::uint16_t* scales,
                                 std::uint16_t* out, int iters) {
    using detail::Q3PrmtDecodeAtom;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    std::uint32_t acc = 0;
    for (int it = 0; it < iters; ++it) {
        for (int local_row = warp; local_row < 64; local_row += 4) {
            const std::uint8_t* cb = codes + local_row * 24;
            const std::uint8_t* sp =
                reinterpret_cast<const std::uint8_t*>(scales + local_row);
            const auto w = Q3PrmtDecodeAtom::decode_pair(cb, sp, 0, lane);
            acc += __bfloat16_as_ushort(w.x) + __bfloat16_as_ushort(w.y);
        }
    }
    out[threadIdx.x] = static_cast<std::uint16_t>(acc);
}
