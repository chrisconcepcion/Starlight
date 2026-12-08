#pragma once
#include <hip/hip_runtime.h>
inline hipError_t cudaProfilerStart() { return hipSuccess; }
inline hipError_t cudaProfilerStop() { return hipSuccess; }
