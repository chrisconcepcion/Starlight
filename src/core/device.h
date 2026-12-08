#pragma once

#include "core/gpu_runtime.h"

#include <cstddef>

#if defined(STARLIGHT_USE_HIP)

#include "backend/hip/device.h"

namespace starlight {

struct DeviceContext : hip_backend::DeviceContext {
    using hip_backend::DeviceContext::DeviceContext;

    DeviceContext(DeviceContext&&) noexcept = default;
    DeviceContext& operator=(DeviceContext&&) noexcept = default;

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
};

using GpuEventTimer = hip_backend::EventTimer;

}

#else

#include <cuda_runtime.h>

namespace starlight {

void cuda_check(
    cudaError_t err,
    const char* expr,
    const char* file,
    int line);

#define CUDA_CHECK(expr) \
    ::starlight::cuda_check((expr), #expr, __FILE__, __LINE__)

struct DeviceContext {
    int device               = 0;
    cudaStream_t stream      = nullptr;
    cudaStream_t load_stream = nullptr;
    cudaDeviceProp props{};

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    int sm() const noexcept;
    std::size_t total_vram() const noexcept;
    void synchronize() const;
};

int effective_sm_count(int device);

class CudaEventTimer {
public:
    explicit CudaEventTimer(
        const DeviceContext& ctx);

    ~CudaEventTimer();

    CudaEventTimer(
        const CudaEventTimer&) = delete;

    CudaEventTimer& operator=(
        const CudaEventTimer&) = delete;

    CudaEventTimer(
        CudaEventTimer&& other) noexcept;

    CudaEventTimer& operator=(
        CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();

    [[nodiscard]]
    float elapsed_ms() const;

    float stop_ms();

private:
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
};

using GpuEventTimer = CudaEventTimer;

}

#endif
