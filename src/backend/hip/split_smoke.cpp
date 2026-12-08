#include "backend/hip/arena.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    using namespace starlight::hip_backend;

    constexpr std::size_t bytes = 12 * 1024;

    DeviceBuffer gpu0(0, bytes);
    DeviceBuffer gpu1(1, bytes);

    std::vector<std::uint8_t> input(bytes);
    std::vector<std::uint8_t> output(bytes);

    for (std::size_t i = 0; i < bytes; ++i)
        input[i] = static_cast<std::uint8_t>(
            (i * 37 + 11) & 0xff);

    gpu0.copy_from_host(
        input.data(),
        input.size());

    StagedDeviceCopy bridge(bytes);

    bridge.copy(
        0,
        gpu0.p,
        1,
        gpu1.p,
        bytes);

    gpu1.copy_to_host(
        output.data(),
        output.size());

    if (input != output) {
        std::fprintf(stderr, "cross-GPU copy mismatch\n");
        return 1;
    }

    std::printf(
        "split boundary: %zu bytes GPU0 -> host pinned -> GPU1\n",
        bytes);

    std::puts("PASS");
    return 0;
}
