#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace starlight::flash_next::k {

constexpr int kCpuRowMax = 96;
struct CpuRowDst { std::int32_t row[kCpuRowMax]; };
cudaError_t cpu_rows_wait_scatter(float* rows, const float* src, const CpuRowDst& dst, int n_rows, int D, const unsigned* flag, unsigned want, unsigned* err, cudaStream_t s);

}
