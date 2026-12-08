#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cassert>

constexpr int GROUP = 128;
constexpr int BITS = 2;

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((u >> 16) | 0x40U);
    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t val) {
    uint32_t u = static_cast<uint32_t>(val) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main() {
    constexpr int N = 1;
    constexpr int K = 5120;
    constexpr int Q = K / 4;
    constexpr int NG = Q / GROUP;

    std::vector<float> w(K);
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) {
        w[i] = std::sin(static_cast<float>(i) * 0.1f);
        x[i] = std::cos(static_cast<float>(i) * 0.2f);
    }

    float exact_dot = 0.0f;
    for (int i = 0; i < K; ++i) {
        exact_dot += w[i] * x[i];
    }

    const int lv = (1 << BITS) - 1;
    std::vector<uint8_t> q(K);
    std::vector<float> scale(K / GROUP);
    std::vector<float> zp(K / GROUP);
    std::vector<uint16_t> scale_bf16(K / GROUP);
    std::vector<uint16_t> zs_bf16(K / GROUP);

    for (int g = 0; g < K / GROUP; ++g) {
        float lo = 1e9f, hi = -1e9f;
        for (int i = 0; i < GROUP; ++i) {
            float v = w[g * GROUP + i];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        float sc = std::max((hi - lo) / static_cast<float>(lv), 1e-8f);
        float z = std::clamp(std::round(-lo / sc), 0.0f, static_cast<float>(lv));
        scale[g] = sc;
        zp[g] = z;

        for (int i = 0; i < GROUP; ++i) {
            float v = w[g * GROUP + i];
            q[g * GROUP + i] = static_cast<uint8_t>(std::clamp(std::round(v / sc + z), 0.0f, static_cast<float>(lv)));
        }

        constexpr float bias = 4.0f;
        scale_bf16[g] = f32_to_bf16(bias * sc);
        zs_bf16[g] = f32_to_bf16(bias * sc + z * sc);
    }

    std::vector<uint8_t> packed(K / 4);
    for (int j = 0; j < Q; ++j) {
        uint8_t q0 = q[j];
        uint8_t q1 = q[Q + j];
        uint8_t q2 = q[2 * Q + j];
        uint8_t q3 = q[3 * Q + j];
        packed[j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
    }

    float kernel_acc = 0.0f;
    for (int g = 0; g < NG; ++g) {
        for (int q_step = 0; q_step < 4; ++q_step) {
            int gi = q_step * NG + g;
            float sc_val = bf16_to_f32(scale_bf16[gi]);
            float zs_val = bf16_to_f32(zs_bf16[gi]);

            float dot_val = 0.0f;
            float sum_x = 0.0f;

            for (int k_idx = 0; k_idx < GROUP; ++k_idx) {
                int j = g * GROUP + k_idx;
                uint8_t b = packed[j];
                uint16_t b16 = b;
                uint16_t wv_bits;
                if (q_step < 3) {
                    wv_bits = ((b16 << (5 - 2 * q_step)) & 0x60) | 0x3F80;
                } else {
                    wv_bits = ((b16 >> 1) & 0x60) | 0x3F80;
                }
                float wv = bf16_to_f32(wv_bits);

                int x_idx = q_step * Q + g * GROUP + k_idx;
                float xv = bf16_to_f32(f32_to_bf16(x[x_idx]));

                dot_val += xv * wv;
                sum_x += xv;
            }

            kernel_acc += dot_val * sc_val - sum_x * zs_val;
        }
    }

    float deq_dot = 0.0f;
    for (int g = 0; g < K / GROUP; ++g) {
        for (int i = 0; i < GROUP; ++i) {
            float deq_w = (static_cast<float>(q[g * GROUP + i]) - zp[g]) * scale[g];
            deq_dot += deq_w * x[g * GROUP + i];
        }
    }

    std::cout << "Exact dot:       " << exact_dot << "\n";
    std::cout << "Dequant dot:     " << deq_dot << "\n";
    std::cout << "Kernel acc dot:  " << kernel_acc << "\n";
    std::cout << "Diff kernel vs deq: " << std::abs(kernel_acc - deq_dot) << "\n";

    assert(std::abs(kernel_acc - deq_dot) < 0.5f);
    std::cout << "PASS!\n";
    return 0;
}
