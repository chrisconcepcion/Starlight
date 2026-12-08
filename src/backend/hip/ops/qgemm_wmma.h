#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime.h>

namespace starlight::hip_backend::ops {

void qgemm_wmma(const Weight& w, const void* x_bf16, void* out_bf16, int tokens, hipStream_t stream);

bool qgemm_wmma_supports(QType qtype);

void qgemm_wmma_t16_attributes(int min_blocks, int* regs, int* local_bytes, int* shared_bytes);

}
