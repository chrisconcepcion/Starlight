#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/residual_add.h"

#include "core/tensor.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using namespace starlight;
    using namespace starlight::hip_backend;

    constexpr int d = 6144;
    constexpr int rows = 8;

    constexpr int warmup = 100;
    constexpr int iterations = 2000;

    const std::size_t n =
        static_cast<std::size_t>(d) *
        rows;

    const std::size_t bytes =
        n * sizeof(hip_bfloat16);

    std::vector<hip_bfloat16> hx(n);
    std::vector<hip_bfloat16> hy(n);
    std::vector<hip_bfloat16> hout(n);

    for (std::size_t i = 0; i < n; ++i) {
        hx[i] = hip_bfloat16(
            std::sin(
                static_cast<float>(i) *
                0.011f));

        hy[i] = hip_bfloat16(
            std::cos(
                static_cast<float>(i) *
                0.007f) *
            0.5f);
    }

    DeviceContext gpu(0);

    DeviceBuffer dx(0, bytes);
    DeviceBuffer dy(0, bytes);

    dx.copy_from_host(
        hx.data(),
        bytes);

    dy.copy_from_host(
        hy.data(),
        bytes);

    Tensor tx(
        dx.p,
        DType::BF16,
        {d, rows});

    Tensor ty(
        dy.p,
        DType::BF16,
        {d, rows});

    starlight::ops::residual_add(
        ty,
        tx,
        gpu.stream);

    gpu.synchronize();

    dx.copy_to_host(
        hout.data(),
        bytes);

    float max_abs_error = 0.0f;

    for (std::size_t i = 0; i < n; ++i) {
        const hip_bfloat16 expected_bf16(
            static_cast<float>(hx[i]) +
            static_cast<float>(hy[i]));

        const float expected =
            static_cast<float>(
                expected_bf16);

        const float actual =
            static_cast<float>(
                hout[i]);

        max_abs_error =
            std::max(
                max_abs_error,
                std::fabs(
                    actual - expected));
    }

    if (max_abs_error != 0.0f) {
        std::fprintf(
            stderr,
            "residual_add correctness FAIL: %.8f\n",
            max_abs_error);

        return 1;
    }

    dx.copy_from_host(
        hx.data(),
        bytes);

    for (int i = 0; i < warmup; ++i) {
        starlight::ops::residual_add(
            ty,
            tx,
            gpu.stream);
    }

    gpu.synchronize();

    dx.copy_from_host(
        hx.data(),
        bytes);

    hipEvent_t start{};
    hipEvent_t stop{};

    STARLIGHT_HIP_CHECK(
        hipEventCreate(&start));

    STARLIGHT_HIP_CHECK(
        hipEventCreate(&stop));

    STARLIGHT_HIP_CHECK(
        hipEventRecord(
            start,
            gpu.stream));

    for (int i = 0; i < iterations; ++i) {
        starlight::ops::residual_add(
            ty,
            tx,
            gpu.stream);
    }

    STARLIGHT_HIP_CHECK(
        hipEventRecord(
            stop,
            gpu.stream));

    STARLIGHT_HIP_CHECK(
        hipEventSynchronize(stop));

    float ms = 0.0f;

    STARLIGHT_HIP_CHECK(
        hipEventElapsedTime(
            &ms,
            start,
            stop));

    const float us =
        (ms * 1000.0f) /
        iterations;

    const double transferred =
        static_cast<double>(bytes) *
        3.0;

    const double gbps =
        transferred /
        (static_cast<double>(us) *
         1.0e-6) /
        1.0e9;

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(start));

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(stop));

    std::printf(
        "Starlight HIP residual_add gfx1201\n"
        "elements=%zu bytes=%zu\n"
        "max_abs_error=%.8f\n"
        "latency=%.3f us\n"
        "effective_bandwidth=%.2f GB/s\n"
        "PASS\n",
        n,
        bytes,
        max_abs_error,
        us,
        gbps);

    return 0;
}
