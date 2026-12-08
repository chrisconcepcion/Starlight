#include "ops/linear_swiglu/q3/q3_swiglu_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace dt = starlight::ops::detail;

namespace {

struct SwappedHalvesEpilogue {
    __nv_bfloat16* out;
    int n;
    int half;
    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 p) const {
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * n + half + row] = __float2bfloat16_rn(p.x);
            out[static_cast<std::int64_t>(col0) * n + row]        = __float2bfloat16_rn(p.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * n + half + row] = __float2bfloat16_rn(p.y);
            out[static_cast<std::int64_t>(col0 + 1) * n + row]        = __float2bfloat16_rn(p.w);
        }
    }
};

struct HalfStrideEpilogue {
    __nv_bfloat16* out;
    int n;
    int half;
    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 p) const {
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * half + row]        = __float2bfloat16_rn(p.x);
            out[static_cast<std::int64_t>(col0) * half + half + row] = __float2bfloat16_rn(p.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * half + row]        = __float2bfloat16_rn(p.y);
            out[static_cast<std::int64_t>(col0 + 1) * half + half + row] = __float2bfloat16_rn(p.w);
        }
    }
};

using R32S2 = dt::Q3SwiGluMmaSchedule<2, 2, 2>;

template <class Epi>
void launch(const void* x, const void* codes, const void* scales, void* out, int n, int k) {
    const int half = n / 2;
    const Epi epi{static_cast<__nv_bfloat16*>(out), n, half};
    dt::q3_swiglu_small_t_mma_kernel<R32S2, 8, Epi><<<half / R32S2::kOutputRows, R32S2::kThreads>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const std::uint8_t*>(codes),
        static_cast<const std::uint8_t*>(scales), k, half, epi);
    if (cudaGetLastError() != cudaSuccess) { throw std::runtime_error("q3lin falsifier launch failed"); }
}

}

void q3lin_launch_wrong_epilogue(int which, const void* x, const void* codes, const void* scales, void* out, int n,
                                 int k) {
    if (which == 0) {
        launch<SwappedHalvesEpilogue>(x, codes, scales, out, n, k);
    } else if (which == 1) {
        launch<HalfStrideEpilogue>(x, codes, scales, out, n, k);
    } else {
        throw std::invalid_argument("q3lin_launch_wrong_epilogue: which");
    }
}
