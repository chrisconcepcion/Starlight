#pragma once

#include <hip/hip_runtime.h>
#include "gpu/device.h"
#include <cstddef>

namespace starlight::hip_backend {

void hip_check(hipError_t err, const char* expr, const char* file, int line);

#define STARLIGHT_HIP_CHECK(expr) \
    ::starlight::hip_backend::hip_check((expr), #expr, __FILE__, __LINE__)

struct DeviceContext {
    int device              = 0;
    hipStream_t stream      = nullptr;
    hipStream_t load_stream = nullptr;
    hipDeviceProp_t props{};

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;

    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    const char* arch_name() const noexcept;
    int warp_size() const noexcept;
    std::size_t total_vram() const noexcept;
    void synchronize() const;
    [[nodiscard]] gpu::DeviceInfo info() const noexcept;
};

class EventTimer {
public:
    explicit EventTimer(const DeviceContext& ctx);
    ~EventTimer();

    EventTimer(const EventTimer&) = delete;
    EventTimer& operator=(const EventTimer&) = delete;

    EventTimer(EventTimer&& other) noexcept;
    EventTimer& operator=(EventTimer&& other) noexcept;

    void start();
    void record_stop();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
    hipStream_t stream_ = nullptr;
    hipEvent_t start_   = nullptr;
    hipEvent_t stop_    = nullptr;
};

}
