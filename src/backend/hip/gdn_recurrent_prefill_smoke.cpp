#include "core/tensor.h"
#include "starlight/ops/gated_delta_net.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;

namespace {

constexpr int kDim = 128;
constexpr int kQkHeads = 16;
constexpr int kValueHeads = 48;
constexpr int kMaxTokens = 512;

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_to_f32(std::uint16_t value) {
    std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

}

int main() {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    std::vector<std::uint16_t> q(
        static_cast<std::size_t>(kMaxTokens) * kQkHeads * kDim);
    std::vector<std::uint16_t> k(q.size());
    std::vector<std::uint16_t> v(
        static_cast<std::size_t>(kMaxTokens) * kValueHeads * kDim);
    std::vector<float> g(static_cast<std::size_t>(kMaxTokens) * kValueHeads);
    std::vector<float> beta(g.size());
    std::vector<float> initial_state(
        static_cast<std::size_t>(kValueHeads) * kDim * kDim);
    for (int token = 0; token < kMaxTokens; ++token) {
        for (int head = 0; head < kQkHeads; ++head) {
            for (int d = 0; d < kDim; ++d) {
                const std::size_t offset =
                    (static_cast<std::size_t>(token) * kQkHeads + head) * kDim + d;
                q[offset] = f32_to_bf16(static_cast<float>(
                    (token * 5 + head * 7 + d * 3) % 31 - 15) * 0.012f);
                k[offset] = f32_to_bf16(static_cast<float>(
                    (token * 11 + head * 3 + d * 5) % 37 - 18) * 0.010f);
            }
        }
        for (int head = 0; head < kValueHeads; ++head) {
            g[static_cast<std::size_t>(token) * kValueHeads + head] =
                -0.06f - 0.0004f * static_cast<float>((token + head) % 17);
            beta[static_cast<std::size_t>(token) * kValueHeads + head] =
                0.20f + 0.01f * static_cast<float>((token * 3 + head) % 31);
            for (int d = 0; d < kDim; ++d) {
                v[(static_cast<std::size_t>(token) * kValueHeads + head) * kDim + d] =
                    f32_to_bf16(static_cast<float>(
                        (token * 13 + head * 5 + d * 7) % 41 - 20) * 0.008f);
            }
        }
    }
    for (int head = 0; head < kValueHeads; ++head) {
        for (int row = 0; row < kDim; ++row) {
            for (int column = 0; column < kDim; ++column) {
                initial_state[(static_cast<std::size_t>(head) * kDim + row) * kDim + column] =
                    static_cast<float>((head * 3 + row * 5 + column * 7) % 29 - 14) * 0.0002f;
            }
        }
    }

    std::uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_output = nullptr;
    float *d_g = nullptr, *d_beta = nullptr, *d_state = nullptr;
    void* d_workspace = nullptr;
    hip_check(hipMalloc(&d_q, q.size() * 2), "allocate q");
    hip_check(hipMalloc(&d_k, k.size() * 2), "allocate k");
    hip_check(hipMalloc(&d_v, v.size() * 2), "allocate v");
    hip_check(hipMalloc(&d_g, g.size() * 4), "allocate g");
    hip_check(hipMalloc(&d_beta, beta.size() * 4), "allocate beta");
    hip_check(hipMalloc(&d_state, initial_state.size() * 4), "allocate state");
    hip_check(hipMalloc(&d_output, v.size() * 2), "allocate output");
    const std::size_t workspace_bytes =
        starlight::ops::gated_delta_net_workspace_capacity_bytes(
            kQkHeads, kValueHeads, true, 1, kMaxTokens);
    hip_check(hipMalloc(&d_workspace, workspace_bytes), "allocate workspace");
    WorkspaceArena workspace{DeviceSpan{d_workspace, workspace_bytes}};
    hip_check(hipMemcpy(d_q, q.data(), q.size() * 2, hipMemcpyHostToDevice), "copy q");
    hip_check(hipMemcpy(d_k, k.data(), k.size() * 2, hipMemcpyHostToDevice), "copy k");
    hip_check(hipMemcpy(d_v, v.data(), v.size() * 2, hipMemcpyHostToDevice), "copy v");
    hip_check(hipMemcpy(d_g, g.data(), g.size() * 4, hipMemcpyHostToDevice), "copy g");
    hip_check(hipMemcpy(d_beta, beta.data(), beta.size() * 4, hipMemcpyHostToDevice), "copy beta");

    constexpr std::array<std::array<int, 2>, 6> samples{{
        {{0, 0}}, {{2, 17}}, {{15, 63}}, {{16, 64}}, {{31, 95}}, {{47, 127}},
    }};
    std::size_t total_bad = 0;
    const auto run_case = [&](int tokens) {
        hip_check(hipMemcpy(d_state, initial_state.data(), initial_state.size() * 4,
                            hipMemcpyHostToDevice), "reset state");
        hip_check(hipMemset(d_output, 0xff,
                            static_cast<std::size_t>(tokens) * kValueHeads * kDim * 2),
                  "clear output");
        Tensor q_tensor(d_q, DType::BF16, {kDim, kQkHeads, tokens, 1});
        Tensor k_tensor(d_k, DType::BF16, {kDim, kQkHeads, tokens, 1});
        Tensor v_tensor(d_v, DType::BF16, {kDim, kValueHeads, tokens, 1});
        Tensor g_tensor(d_g, DType::FP32, {kValueHeads, tokens});
        Tensor beta_tensor(d_beta, DType::FP32, {kValueHeads, tokens});
        Tensor state_tensor(d_state, DType::FP32, {kDim, kDim, kValueHeads});
        Tensor output_tensor(d_output, DType::BF16, {kDim, kValueHeads, tokens, 1});
        starlight::ops::gated_delta_net(
            q_tensor, k_tensor, v_tensor, g_tensor, beta_tensor, scale, true,
            workspace, state_tensor, output_tensor, nullptr);
        hip_check(hipDeviceSynchronize(), "synchronize recurrent prefill");

        std::vector<std::uint16_t> output(
            static_cast<std::size_t>(tokens) * kValueHeads * kDim);
        std::vector<float> final_state(initial_state.size());
        hip_check(hipMemcpy(output.data(), d_output, output.size() * 2,
                            hipMemcpyDeviceToHost), "read output");
        hip_check(hipMemcpy(final_state.data(), d_state, final_state.size() * 4,
                            hipMemcpyDeviceToHost), "read state");
        std::size_t case_bad = 0;
        float max_output_abs = 0.0f;
        float max_state_abs = 0.0f;
        for (const auto& sample : samples) {
            const int value_head = sample[0];
            const int row = sample[1];
            const int qk_head = value_head / 3;
            std::array<float, kDim> state_row{};
            for (int column = 0; column < kDim; ++column) {
                state_row[column] = initial_state[
                    (static_cast<std::size_t>(value_head) * kDim + row) * kDim + column];
            }
            for (int token = 0; token < tokens; ++token) {
                const auto* q_row = &q[
                    (static_cast<std::size_t>(token) * kQkHeads + qk_head) * kDim];
                const auto* k_row = &k[
                    (static_cast<std::size_t>(token) * kQkHeads + qk_head) * kDim];
                float q_norm2 = 0.0f;
                float k_norm2 = 0.0f;
                for (int column = 0; column < kDim; ++column) {
                    const float q_value = bf16_to_f32(q_row[column]);
                    const float k_value = bf16_to_f32(k_row[column]);
                    q_norm2 = std::fma(q_value, q_value, q_norm2);
                    k_norm2 = std::fma(k_value, k_value, k_norm2);
                }
                const float q_inv = 1.0f / std::sqrt(q_norm2 + 1.0e-6f);
                const float k_inv = 1.0f / std::sqrt(k_norm2 + 1.0e-6f);
                float prediction = 0.0f;
                for (int column = 0; column < kDim; ++column) {
                    prediction = std::fma(
                        state_row[column], bf16_to_f32(k_row[column]) * k_inv, prediction);
                }
                const std::size_t th =
                    static_cast<std::size_t>(token) * kValueHeads + value_head;
                const float alpha = std::exp(g[th]);
                const float value_element = bf16_to_f32(v[th * kDim + row]);
                const float delta = beta[th] * (value_element - alpha * prediction);
                float result = 0.0f;
                for (int column = 0; column < kDim; ++column) {
                    const float next = std::fma(
                        alpha, state_row[column],
                        delta * bf16_to_f32(k_row[column]) * k_inv);
                    state_row[column] = next;
                    result = std::fma(next, bf16_to_f32(q_row[column]) * q_inv, result);
                }
                const float reference = result * scale;
                const float actual = bf16_to_f32(output[
                    (static_cast<std::size_t>(token) * kValueHeads + value_head) * kDim + row]);
                const float error = std::abs(actual - reference);
                max_output_abs = std::max(max_output_abs, error);
                if (!std::isfinite(actual) || error > 0.0015f) ++case_bad;
            }
            for (int column = 0; column < kDim; ++column) {
                const float actual = final_state[
                    (static_cast<std::size_t>(value_head) * kDim + row) * kDim + column];
                const float error = std::abs(actual - state_row[column]);
                max_state_abs = std::max(max_state_abs, error);
                if (!std::isfinite(actual) || error > 1.0e-4f) ++case_bad;
            }
        }
        std::cout << (case_bad == 0 ? "PASS" : "FAIL")
                  << " GDN recurrent prefill T=" << tokens
                  << " samples=" << samples.size() << " bad=" << case_bad
                  << " max_output_abs=" << max_output_abs
                  << " max_state_abs=" << max_state_abs << "\n";
        total_bad += case_bad;
    };

    run_case(4);
    run_case(25);
    run_case(32);
    run_case(64);
    run_case(128);
    run_case(512);

    hip_check(hipFree(d_q), "free q");
    hip_check(hipFree(d_k), "free k");
    hip_check(hipFree(d_v), "free v");
    hip_check(hipFree(d_g), "free g");
    hip_check(hipFree(d_beta), "free beta");
    hip_check(hipFree(d_state), "free state");
    hip_check(hipFree(d_output), "free output");
    hip_check(hipFree(d_workspace), "free workspace");
    return total_bad == 0 ? 0 : 1;
}
