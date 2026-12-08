#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include "core/weight.h"

namespace starlight::ops::detail {

void q4_g64_gemv_donor_t1_launch(const Tensor& x, const Weight& q4_weight, Tensor& out,
                                 GpuStream stream);

void q4_gdn_qk_t1_current_launch(const Tensor& x, const Weight& qk_weight, Tensor& qkv,
                                 GpuStream stream);

struct GemvKernelAttrs {
    int registers                 = 0;
    int local_memory_bytes        = 0;
    int shared_bytes              = 0;
    int max_threads_per_block     = 0;
    int occupancy_blocks_per_cu   = 0;
};

GemvKernelAttrs q4_g64_gemv_donor_t1_attrs();
GemvKernelAttrs q4_gdn_qk_t1_current_attrs();

}
