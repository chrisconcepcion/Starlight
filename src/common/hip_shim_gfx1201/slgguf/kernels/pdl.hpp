#pragma once
#include <hip/hip_runtime.h>
#include "ggml_hip_compat.h"
#include_next <slgguf/kernels/pdl.hpp>

namespace slgguf::kernels {

__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_launch_dependents() {}
inline bool pdl_launch_wanted() { return false; }

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, hipStream_t stream, Args... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}

}
