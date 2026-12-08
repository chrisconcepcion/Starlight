#include "backend/hip/device.h"

#include <cstdio>
#include <string_view>

int main() {
    using starlight::hip_backend::DeviceContext;
    using starlight::hip_backend::EventTimer;

    int device_count = 0;
    STARLIGHT_HIP_CHECK(hipGetDeviceCount(&device_count));
    std::printf("HIP device count: %d\n", device_count);
    if (device_count <= 0) {
        std::fprintf(stderr, "no HIP devices found\n");
        return 1;
    }

    DeviceContext gpu0(0);
    std::printf(
        "gpu0: arch=%s warp=%d vram=%.2f GiB\n",
        gpu0.arch_name(),
        gpu0.warp_size(),
        gpu0.total_vram() / 1073741824.0);

    if (std::string_view(gpu0.arch_name()).find("gfx1201") != 0) {
        std::fprintf(stderr, "expected gfx1201 device\n");
        return 2;
    }

    STARLIGHT_HIP_CHECK(hipSetDevice(0));

    constexpr std::size_t bytes = 256ULL * 1024 * 1024;

    void* p = nullptr;
    STARLIGHT_HIP_CHECK(hipMalloc(&p, bytes));

    EventTimer timer(gpu0);
    timer.start();

    STARLIGHT_HIP_CHECK(
        hipMemsetAsync(p, 0, bytes, gpu0.stream));

    float ms = timer.stop_ms();

    std::printf("gpu0 memset 256 MiB: %.3f ms\n", ms);

    STARLIGHT_HIP_CHECK(hipFree(p));

    auto a = gpu0.info();
    std::printf(
        "common gpu0: id=%d arch=%s warp=%d vram=%.2f GiB\n",
        a.id,
        a.arch,
        a.warp_size,
        a.total_vram / 1073741824.0);

    if (device_count > 1) {
        DeviceContext gpu1(1);
        auto b = gpu1.info();
        std::printf(
            "common gpu1: id=%d arch=%s warp=%d vram=%.2f GiB\n",
            b.id,
            b.arch,
            b.warp_size,
            b.total_vram / 1073741824.0);
    }

    std::puts("PASS");
    return 0;
}
