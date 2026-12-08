#include "ops/launcher/scalar.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

namespace starlight::ops::detail {
namespace {

__global__ void set_i32_scalar_kernel(std::int32_t* destination, std::int32_t value) {
    *destination = value;
}

__global__ void add_i32_scalars_kernel(const std::int32_t* lhs, const std::int32_t* rhs,
                                       std::int32_t* destination) {
    *destination = *lhs + *rhs;
}

__global__ void increment_i32_scalar_kernel(std::int32_t* scalar) {
    ++(*scalar);
}

__global__ void increment_i64_scalar_kernel(std::int64_t* scalar) {
    ++(*scalar);
}

}

void set_i32_scalar_launch(Tensor& destination, std::int32_t value, GpuStream stream) {
    hipLaunchKernelGGL(set_i32_scalar_kernel, dim3(1), dim3(1), 0, stream,
                       static_cast<std::int32_t*>(destination.data), value);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void assign_i32_scalar_launch(const Tensor& source, Tensor& destination, GpuStream stream) {
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(destination.data, source.data, sizeof(std::int32_t),
                                   hipMemcpyDeviceToDevice, stream));
}

void add_i32_scalars_launch(const Tensor& lhs, const Tensor& rhs, Tensor& destination,
                            GpuStream stream) {
    hipLaunchKernelGGL(add_i32_scalars_kernel, dim3(1), dim3(1), 0, stream,
                       static_cast<const std::int32_t*>(lhs.data),
                       static_cast<const std::int32_t*>(rhs.data),
                       static_cast<std::int32_t*>(destination.data));
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void increment_i32_scalar_launch(Tensor& scalar, GpuStream stream) {
    hipLaunchKernelGGL(increment_i32_scalar_kernel, dim3(1), dim3(1), 0, stream,
                       static_cast<std::int32_t*>(scalar.data));
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void increment_i64_scalar_launch(Tensor& scalar, GpuStream stream) {
    hipLaunchKernelGGL(increment_i64_scalar_kernel, dim3(1), dim3(1), 0, stream,
                       static_cast<std::int64_t*>(scalar.data));
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
