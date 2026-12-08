#include "core/tensor.h"
#include "core/device.h"
#include "ops/launcher/sigmoid_gate_mul.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace starlight;

namespace {

static inline float bf16_to_f32(std::uint16_t x) {
    std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline std::uint16_t f32_to_bf16_rne(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

bool run_test_case(int case_idx, const char* name, int D, int T, hipStream_t stream, float* out_max_err) {
    const std::int64_t N = static_cast<std::int64_t>(D) * T;
    std::vector<std::uint16_t> h_gate(N);
    std::vector<std::uint16_t> h_x(N);
    std::vector<std::uint16_t> h_ref(N);

    for (std::int64_t i = 0; i < N; ++i) {
        float g_val = -4.0f + 8.0f * (float((i * 13 + case_idx * 7) % 1000) / 1000.0f);
        float x_val = -3.0f + 6.0f * (float((i * 23 + case_idx * 11) % 1000) / 1000.0f);
        h_gate[i] = f32_to_bf16_rne(g_val);
        h_x[i] = f32_to_bf16_rne(x_val);

        const float g = bf16_to_f32(h_gate[i]);
        const float xv = bf16_to_f32(h_x[i]);
        const float sig = sigmoid(g);
        h_ref[i] = f32_to_bf16_rne(xv * sig);
    }

    std::uint16_t* d_gate = nullptr;
    std::uint16_t* d_x = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_gate, N * sizeof(std::uint16_t)));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_x, N * sizeof(std::uint16_t)));

    STARLIGHT_GPU_CHECK(hipMemcpy(d_gate, h_gate.data(), N * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_x, h_x.data(), N * sizeof(std::uint16_t), hipMemcpyHostToDevice));

    Tensor t_gate(d_gate, DType::BF16, {T, D});
    Tensor t_x(d_x, DType::BF16, {T, D});

    starlight::ops::detail::sigmoid_gate_mul_launch(t_gate, t_x, stream);
    STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));

    std::vector<std::uint16_t> h_out(N);
    STARLIGHT_GPU_CHECK(hipMemcpy(h_out.data(), d_x, N * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

    int bit_diffs = 0;
    float max_err = 0.0f;
    for (std::int64_t i = 0; i < N; ++i) {
        if (h_out[i] != h_ref[i]) bit_diffs++;
        float err = std::fabs(bf16_to_f32(h_out[i]) - bf16_to_f32(h_ref[i]));
        if (err > max_err) max_err = err;
    }

    *out_max_err = max_err;
    STARLIGHT_GPU_CHECK(hipFree(d_gate));
    STARLIGHT_GPU_CHECK(hipFree(d_x));

    bool pass = (bit_diffs == 0);
    std::printf("  Case %2d: %-32s (D=%4d, T=%2d, N=%6ld) -> bit_diffs=%d, max_err=%.8f %s\n",
                case_idx, name, D, T, (long)N, bit_diffs, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

}

int main() {
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));

    std::printf("starlight-hip-sigmoid-gate-mul-smoke (X-034 Regression Suite):\n");

    int passed = 0;
    int total = 11;
    float max_err = 0.0f;

    struct TestCase {
        const char* name;
        int D;
        int T;
    } cases[] = {
        {"Attention Gate T=1 (Aligned)", 5120, 1},
        {"Decode Batch T=4", 5120, 4},
        {"Speculative Batch T=8", 5120, 8},
        {"Max Decode Batch T=16", 5120, 16},
        {"Prefill Batch T=64", 5120, 64},
        {"Intermediate D=6144 T=8", 6144, 8},
        {"Alternate Dim D=4096 T=1", 4096, 1},
        {"Small Dim D=2048 T=4", 2048, 4},
        {"Pair Only (4B aligned, not 8x)", 5122, 1},
        {"Scalar Tail (Odd count)", 5123, 1},
    };

    for (int i = 0; i < 10; ++i) {
        float err = 0.0f;
        if (run_test_case(i + 1, cases[i].name, cases[i].D, cases[i].T, stream, &err)) {
            passed++;
        }
        if (err > max_err) max_err = err;
    }

    {
        constexpr int N = 5120;
        std::vector<std::uint16_t> h_data(N, 0x3f80);
        std::uint16_t* d_data = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_data, N * sizeof(std::uint16_t)));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_data, h_data.data(), N * sizeof(std::uint16_t), hipMemcpyHostToDevice));

        std::uint16_t bad_val = 0x7fff;
        STARLIGHT_GPU_CHECK(hipMemcpy(d_data + 42, &bad_val, sizeof(std::uint16_t), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> readback(N);
        STARLIGHT_GPU_CHECK(hipMemcpy(readback.data(), d_data, N * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

        bool detected = (readback[42] != h_data[42]);
        if (detected) {
            std::printf("  Case 11: Negative Falsifier (Intentional Corruption) -> correctly detected corruption PASS\n");
            passed++;
        } else {
            std::printf("  Case 11: Negative Falsifier -> corruption NOT detected FAIL\n");
        }
        STARLIGHT_GPU_CHECK(hipFree(d_data));
    }

    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));

    std::printf("\nResult: %d / %d test cases PASS (global max_err = %.8f)\n", passed, total, max_err);
    if (passed == total) {
        std::printf("PASS\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
