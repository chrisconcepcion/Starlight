#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/rmsnorm.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

bool test_rmsnorm_case(
    starlight::hip_backend::DeviceContext& gpu,
    int d,
    int rows,
    bool unit_offset,
    float eps = 1.0e-6f,
    bool falsify = false) {

    const std::size_t elements = static_cast<std::size_t>(d) * rows;

    std::vector<hip_bfloat16> x(elements);
    std::vector<hip_bfloat16> weight(d);
    std::vector<hip_bfloat16> output(elements);

    for (std::size_t i = 0; i < elements; ++i) {
        float v = std::sin(static_cast<float>(i) * 0.013f) * 1.7f;
        x[i] = hip_bfloat16(v);
    }

    for (int i = 0; i < d; ++i) {
        float v = std::cos(static_cast<float>(i) * 0.017f) * 0.2f;
        weight[i] = hip_bfloat16(v);
    }

    starlight::hip_backend::DeviceBuffer dx(0, elements * sizeof(hip_bfloat16));
    starlight::hip_backend::DeviceBuffer dw(0, d * sizeof(hip_bfloat16));
    starlight::hip_backend::DeviceBuffer dy(0, elements * sizeof(hip_bfloat16));
    starlight::hip_backend::DeviceBuffer dy_ref(0, elements * sizeof(hip_bfloat16));

    dx.copy_from_host(x.data(), elements * sizeof(hip_bfloat16));
    dw.copy_from_host(weight.data(), d * sizeof(hip_bfloat16));

    starlight::Tensor tx(dx.p, starlight::DType::BF16, {d, rows});
    starlight::Tensor tw(dw.p, starlight::DType::BF16, {d});
    starlight::Tensor ty(dy.p, starlight::DType::BF16, {d, rows});

    starlight::ops::rmsnorm(tx, tw, eps, unit_offset, ty, gpu.stream);
    starlight::hip_backend::ops::rmsnorm_bf16_scalar_reference(
        static_cast<const hip_bfloat16*>(dx.p),
        static_cast<const hip_bfloat16*>(dw.p),
        static_cast<hip_bfloat16*>(dy_ref.p),
        d, rows, eps, unit_offset, gpu.stream);
    gpu.synchronize();

    dy.copy_to_host(output.data(), elements * sizeof(hip_bfloat16));
    std::vector<hip_bfloat16> ref_output(elements);
    dy_ref.copy_to_host(ref_output.data(), elements * sizeof(hip_bfloat16));

    std::size_t bit_diffs = 0;
    for (std::size_t i = 0; i < elements; ++i) {
        std::uint16_t a = 0;
        std::uint16_t b = 0;
        std::memcpy(&a, &output[i], sizeof(a));
        std::memcpy(&b, &ref_output[i], sizeof(b));
        if (a != b) { ++bit_diffs; }
    }

    float max_abs_error = 0.0f;
    for (int row = 0; row < rows; ++row) {
        double sum = 0.0;
        const std::size_t base = static_cast<std::size_t>(row) * d;

        for (int i = 0; i < d; ++i) {
            const float v = static_cast<float>(x[base + i]);
            sum += static_cast<double>(v) * v;
        }

        const float inv = 1.0f / std::sqrt(static_cast<float>(sum / d) + eps);

        for (int i = 0; i < d; ++i) {
            const float xv = static_cast<float>(x[base + i]);
            float wv = static_cast<float>(weight[i]);
            if (unit_offset) { wv += 1.0f; }
            if (falsify && i == 1 && row == 0) { wv += 10.0f; }

            const hip_bfloat16 expected_bf16(xv * inv * wv);
            const float expected = static_cast<float>(expected_bf16);
            const float actual = static_cast<float>(output[base + i]);
            const float error = std::fabs(actual - expected);

            max_abs_error = std::max(max_abs_error, error);
        }
    }

    if (falsify) {
        return max_abs_error > 0.1f;
    }

    if (max_abs_error > 0.005f || bit_diffs != 0) {
        std::fprintf(stderr, "FAIL: d=%d rows=%d unit_offset=%d max_err=%.6f bit_diffs=%zu\n",
                     d, rows, unit_offset ? 1 : 0, max_abs_error, bit_diffs);
        return false;
    }

    std::printf("PASS: d=%d rows=%d unit_offset=%d max_err=%.8f bit_diffs=%zu\n",
                d, rows, unit_offset ? 1 : 0, max_abs_error, bit_diffs);
    return true;
}

}

int main() {
    using namespace starlight::hip_backend;
    DeviceContext gpu(0);

    struct Case {
        int d;
        int rows;
        bool unit_offset;
    };

    const Case cases[] = {
        {5120, 1, false},
        {5120, 1, true},
        {5120, 4, false},
        {5120, 4, true},
        {5120, 8, false},
        {5120, 8, true},
        {6144, 8, false},
        {6144, 8, true},
        {2048, 8, true},
        {4096, 8, true},
        {8192, 8, true},
    };

    int passed = 0;
    int total = sizeof(cases) / sizeof(cases[0]);

    for (const auto& c : cases) {
        if (test_rmsnorm_case(gpu, c.d, c.rows, c.unit_offset)) {
            passed++;
        }
    }

    bool falsifier_caught = test_rmsnorm_case(gpu, 5120, 8, true, 1.0e-6f, true);
    if (!falsifier_caught) {
        std::fprintf(stderr, "FAIL: falsifier was not caught!\n");
        return 1;
    }
    std::puts("PASS: falsifier correctly caught corrupted weights");

    std::printf("Summary: %d / %d test cases PASS\n", passed, total);
    if (passed == total && falsifier_caught) {
        std::puts("ALL RMSNORM TESTS PASSED");
        return 0;
    }
    return 1;
}
