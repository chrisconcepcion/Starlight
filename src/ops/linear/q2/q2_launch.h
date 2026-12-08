#pragma once
#include "core/tensor.h"
#include "core/arena.h"
#include "ops/linear/q4/q4_xf8s_planes.h"
#include "ops/linear/q2/q2_codebook_e4m3_lut.cuh"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

void launch_q2_verify_f8mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                            WorkspaceArena* workspace, Xf8sPlanes* round_planes);

}
