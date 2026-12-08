#include "cpu_rows.h"

#include <cstddef>

namespace starlight::flash_next::k {

__device__ __forceinline__ float4 ld_cv_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

__global__ void __launch_bounds__(256) cpu_rows_wait_scatter_k(float* __restrict__ rows, const float* src, CpuRowDst dst, int D, const unsigned* flag, unsigned want, unsigned* err) {
    if (flag != nullptr) {
        if (threadIdx.x == 0) {
            const volatile unsigned* f = flag;
            unsigned long long t0 = 0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            while (static_cast<int>(*f - want) < 0) {
                __nanosleep(100);
                unsigned long long t = 0;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                if (t - t0 > 2000000000ull) {
                    *reinterpret_cast<volatile unsigned*>(err) = 1u;
                    break;
                }
            }
        }
        __syncthreads();
        __threadfence_system();
    }
    const float4* sp = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(D));
    float4* dp = reinterpret_cast<float4*>(rows + static_cast<std::size_t>(dst.row[blockIdx.x]) * static_cast<std::size_t>(D));
    const int n4 = D >> 2;
    float4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < n4) v[j] = ld_cv_f4(sp + i);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < n4) dp[i] = v[j];
    }
}

cudaError_t cpu_rows_wait_scatter(float* rows, const float* src, const CpuRowDst& dst, int n_rows, int D, const unsigned* flag, unsigned want, unsigned* err, cudaStream_t s) {
    cpu_rows_wait_scatter_k<<<n_rows, 256, 0, s>>>(rows, src, dst, D, flag, want, err);
    return cudaGetLastError();
}

}
