#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/rmsnorm.h"

#include "core/tensor.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

float bench(
    const hip_bfloat16* x,
    const hip_bfloat16* w,
    hip_bfloat16* y,
    int d,
    int rows,
    int block,
    hipStream_t stream) {

    constexpr int warmup = 50;
    constexpr int iterations = 1000;
    constexpr float eps = 1.0e-6f;

    for (int i = 0; i < warmup; ++i) {
        starlight::hip_backend::ops::rmsnorm_offset_bf16_config(
            x, w, y,
            d, rows, eps,
            stream, block);
    }

    hipEvent_t start{};
    hipEvent_t stop{};

    STARLIGHT_HIP_CHECK(hipEventCreate(&start));
    STARLIGHT_HIP_CHECK(hipEventCreate(&stop));

    STARLIGHT_HIP_CHECK(
        hipEventRecord(start, stream));

    for (int i = 0; i < iterations; ++i) {
        starlight::hip_backend::ops::rmsnorm_offset_bf16_config(
            x, w, y,
            d, rows, eps,
            stream, block);
    }

    STARLIGHT_HIP_CHECK(
        hipEventRecord(stop, stream));

    STARLIGHT_HIP_CHECK(
        hipEventSynchronize(stop));

    float ms = 0.0f;

    STARLIGHT_HIP_CHECK(
        hipEventElapsedTime(
            &ms,
            start,
            stop));

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(start));

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(stop));

    return (ms * 1000.0f) / iterations;
}

}

int main() {
    using namespace starlight;
    using namespace starlight::hip_backend;

    constexpr int d = 5120;
    constexpr int rows = 8;
    constexpr float eps = 1.0e-6f;

    const std::size_t elements =
        static_cast<std::size_t>(d) * rows;

    std::vector<hip_bfloat16> hx(elements);
    std::vector<hip_bfloat16> hw(d);
    std::vector<hip_bfloat16> hy(elements);

    for (std::size_t i = 0; i < elements; ++i) {
        hx[i] = hip_bfloat16(
            std::sin(
                static_cast<float>(i) * 0.013f) *
            1.7f);
    }

    for (int i = 0; i < d; ++i) {
        hw[i] = hip_bfloat16(
            std::cos(
                static_cast<float>(i) * 0.017f) *
            0.2f);
    }

    DeviceContext gpu(0);

    DeviceBuffer dx(
        0,
        elements * sizeof(hip_bfloat16));

    DeviceBuffer dw(
        0,
        d * sizeof(hip_bfloat16));

    DeviceBuffer dy(
        0,
        elements * sizeof(hip_bfloat16));

    dx.copy_from_host(
        hx.data(),
        elements * sizeof(hip_bfloat16));

    dw.copy_from_host(
        hw.data(),
        d * sizeof(hip_bfloat16));

    Tensor tx(
        dx.p,
        DType::BF16,
        {d, rows});

    Tensor tw(
        dw.p,
        DType::BF16,
        {d});

    Tensor ty(
        dy.p,
        DType::BF16,
        {d, rows});

    starlight::ops::rmsnorm(
        tx,
        tw,
        eps,
        true,
        ty,
        gpu.stream);

    gpu.synchronize();

    dy.copy_to_host(
        hy.data(),
        elements * sizeof(hip_bfloat16));

    float max_abs_error = 0.0f;

    for (int row = 0; row < rows; ++row) {
        const std::size_t base =
            static_cast<std::size_t>(row) * d;

        double sum = 0.0;

        for (int i = 0; i < d; ++i) {
            const float v =
                static_cast<float>(
                    hx[base + i]);

            sum +=
                static_cast<double>(v) *
                static_cast<double>(v);
        }

        const float inv =
            1.0f /
            std::sqrt(
                static_cast<float>(sum / d) +
                eps);

        for (int i = 0; i < d; ++i) {
            const float xv =
                static_cast<float>(
                    hx[base + i]);

            const float gain =
                1.0f +
                static_cast<float>(hw[i]);

            const hip_bfloat16 ref_bf16(
                xv * inv * gain);

            const float ref =
                static_cast<float>(
                    ref_bf16);

            const float got =
                static_cast<float>(
                    hy[base + i]);

            max_abs_error =
                std::max(
                    max_abs_error,
                    std::fabs(ref - got));
        }
    }

    const float us128 =
        bench(
            static_cast<const hip_bfloat16*>(dx.p),
            static_cast<const hip_bfloat16*>(dw.p),
            static_cast<hip_bfloat16*>(dy.p),
            d,
            rows,
            128,
            gpu.stream);

    const float us256 =
        bench(
            static_cast<const hip_bfloat16*>(dx.p),
            static_cast<const hip_bfloat16*>(dw.p),
            static_cast<hip_bfloat16*>(dy.p),
            d,
            rows,
            256,
            gpu.stream);

    const float us512 =
        bench(
            static_cast<const hip_bfloat16*>(dx.p),
            static_cast<const hip_bfloat16*>(dw.p),
            static_cast<hip_bfloat16*>(dy.p),
            d,
            rows,
            512,
            gpu.stream);

    std::printf(
        "Starlight HIP RMSNorm\n"
        "d=%d rows=%d\n"
        "max_abs_error=%.8f\n"
        "vec128=%.3f us\n"
        "block256=%.3f us\n"
        "block512=%.3f us\n"
        "winner=%s\n",
        d,
        rows,
        max_abs_error,
        us128,
        us256,
        us512,
        us128 <= us512 ? "vec128" : "block512");

    if (max_abs_error > 0.02f) {
        std::fprintf(stderr, "FAIL\n");
        return 1;
    }

    std::puts("PASS");
    return 0;
}
