#pragma once
#include <cuda_runtime.h>

namespace starlight {
void cuda_check(cudaError_t err, const char* expr, const char* file, int line);
}

#define CUDA_CHECK(expr) ::starlight::cuda_check((expr), #expr, __FILE__, __LINE__)
