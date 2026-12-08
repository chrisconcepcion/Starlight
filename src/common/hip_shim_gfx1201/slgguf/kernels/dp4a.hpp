#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>
#include "ggml_hip_compat.h"

#define DP4A(a, b, c) __dp4a((a), (b), (c))

__device__ __forceinline__ void spin_pause() { __nanosleep(100); }
