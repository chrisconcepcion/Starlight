#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/device.h"
#include "core/dtype.h"
#include "ops/launcher/causal_conv1d.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

using namespace starlight;
using namespace starlight::ops;

namespace {

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float cpu_conv1d_step(float x0, float x1, float x2, float x3,
                      float w0, float w1, float w2, float w3) {
    float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    return silu(acc);
}

int test_conv_valid_masking() {
    int fails = 0;
    constexpr int C = 2048;
    constexpr int T = 4;
    constexpr int B = 2;

    std::vector<__nv_bfloat16> h_x(C * T * B);
    std::vector<__nv_bfloat16> h_w(4 * C);
    std::vector<__nv_bfloat16> h_states(3 * C * 16);

    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(0.5f);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = __float2bfloat16(0.25f);
    for (size_t i = 0; i < h_states.size(); ++i) h_states[i] = __float2bfloat16(0.1f);

    DeviceBuffer d_x(h_x.size() * 2);
    DeviceBuffer d_w(h_w.size() * 2);
    DeviceBuffer d_states(h_states.size() * 2);
    DeviceBuffer d_out(C * T * B * 2);
    DeviceBuffer d_vc(B * 4);
    DeviceBuffer d_init_slots(B * 4);
    DeviceBuffer d_snap_bases(B * 4);

    d_x.copy_from_host(h_x.data(), h_x.size() * 2);
    d_w.copy_from_host(h_w.data(), h_w.size() * 2);

    for (int valid_lane0 = 0; valid_lane0 <= T; ++valid_lane0) {
        for (int valid_lane1 = 0; valid_lane1 <= T; ++valid_lane1) {
            d_states.copy_from_host(h_states.data(), h_states.size() * 2);
            d_out.fill(0x5A);

            std::vector<int> h_vc = {valid_lane0, valid_lane1};
            std::vector<int> h_init_slots = {0, 1};
            std::vector<int> h_snap_bases = {4, 8};

            d_vc.copy_from_host(h_vc.data(), B * 4);
            d_init_slots.copy_from_host(h_init_slots.data(), B * 4);
            d_snap_bases.copy_from_host(h_snap_bases.data(), B * 4);

            Tensor t_x(d_x.p, DType::BF16, {C, T, B});
            Tensor t_w(d_w.p, DType::BF16, {C, 4});
            Tensor t_states(d_states.p, DType::BF16, {C, 3, 16});
            Tensor t_out(d_out.p, DType::BF16, {C, T, B});
            Tensor t_vc(d_vc.p, DType::I32, {B});
            Tensor t_init_slots(d_init_slots.p, DType::I32, {B});
            Tensor t_snap_bases(d_snap_bases.p, DType::I32, {B});

            cudaStream_t s = 0;
            detail::causal_conv1d_snapshot_launch(
                t_x, t_w, t_states, t_vc, t_init_slots, t_snap_bases, t_out, s);
            CUDA_CHECK(cudaStreamSynchronize(s));

            std::vector<__nv_bfloat16> out(C * T * B);
            CUDA_CHECK(cudaMemcpy(out.data(), d_out.p, out.size() * 2, cudaMemcpyDeviceToHost));

            for (int b = 0; b < B; ++b) {
                const int valid = h_vc[b];
                for (int t = 0; t < T; ++t) {
                    for (int c = 0; c < C; c += 64) {
                        const float val = __bfloat162float(out[(b * T + t) * C + c]);
                        if (t >= valid) {
                            if (val != 0.0f) {
                                std::fprintf(stderr,
                                    "TEST=T0.3 INV=INV-5 round=0 layer=0 lane=%d expected=0.0 actual=%f [masked conv column t=%d valid=%d]\n",
                                    b, val, t, valid);
                                ++fails;
                                break;
                            }
                        } else {
                            if (val == 0.0f) {
                                std::fprintf(stderr,
                                    "TEST=T0.3 INV=INV-5 round=0 layer=0 lane=%d expected!=0.0 actual=0.0 [valid conv column t=%d valid=%d]\n",
                                    b, t, valid);
                                ++fails;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    return fails;
}

int test_recurrent_valid_masking() {
    int fails = 0;
    constexpr int H_qk = 1, H_v = 1, D = 128;
    constexpr int T = 4;
    constexpr int B = 2;
    constexpr int n_slots = 16;

    std::vector<__nv_bfloat16> h_q(H_qk * D * T * B, __float2bfloat16(0.1f));
    std::vector<__nv_bfloat16> h_k(H_qk * D * T * B, __float2bfloat16(0.1f));
    std::vector<__nv_bfloat16> h_v(H_v * D * T * B, __float2bfloat16(0.1f));
    std::vector<__nv_bfloat16> h_g(H_v * D * T * B, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_beta(H_v * D * T * B, __float2bfloat16(1.0f));
    std::vector<__half> h_states(H_v * D * D * n_slots, __float2half(0.0f));

    DeviceBuffer d_q(h_q.size() * 2), d_k(h_k.size() * 2), d_v(h_v.size() * 2);
    DeviceBuffer d_g(h_g.size() * 2), d_beta(h_beta.size() * 2);
    DeviceBuffer d_states(h_states.size() * 2);
    DeviceBuffer d_out(H_v * D * T * B * 2);
    DeviceBuffer d_vc(B * 4), d_init_slots(B * 4), d_snap_bases(B * 4);

    d_q.copy_from_host(h_q.data(), h_q.size() * 2);
    d_k.copy_from_host(h_k.data(), h_k.size() * 2);
    d_v.copy_from_host(h_v.data(), h_v.size() * 2);
    d_g.copy_from_host(h_g.data(), h_g.size() * 2);
    d_beta.copy_from_host(h_beta.data(), h_beta.size() * 2);

    for (int valid_lane0 = 0; valid_lane0 <= T; ++valid_lane0) {
        for (int valid_lane1 = 0; valid_lane1 <= T; ++valid_lane1) {
            d_states.copy_from_host(h_states.data(), h_states.size() * 2);
            d_out.fill(0x5A);

            std::vector<int> h_vc = {valid_lane0, valid_lane1};
            std::vector<int> h_init_slots = {0, 1};
            std::vector<int> h_snap_bases = {4, 8};

            d_vc.copy_from_host(h_vc.data(), B * 4);
            d_init_slots.copy_from_host(h_init_slots.data(), B * 4);
            d_snap_bases.copy_from_host(h_snap_bases.data(), B * 4);

            Tensor t_q(d_q.p, DType::BF16, {D, H_qk, T, B});
            Tensor t_k(d_k.p, DType::BF16, {D, H_qk, T, B});
            Tensor t_v(d_v.p, DType::BF16, {D, H_v, T, B});
            Tensor t_g(d_g.p, DType::BF16, {D, H_v, T, B});
            Tensor t_beta(d_beta.p, DType::BF16, {D, H_v, T, B});
            Tensor t_states(d_states.p, DType::FP16, {D, D, H_v, n_slots});
            Tensor t_out(d_out.p, DType::BF16, {D, H_v, T, B});
            Tensor t_vc(d_vc.p, DType::I32, {B});
            Tensor t_init_slots(d_init_slots.p, DType::I32, {B});
            Tensor t_snap_bases(d_snap_bases.p, DType::I32, {B});

            cudaStream_t s = 0;
            detail::gated_delta_net::launch_recurrent_snapshot(
                t_q, t_k, t_v, t_g, t_beta, 1.0f, true,
                t_states, t_vc, t_init_slots, t_snap_bases, t_out, s);
            CUDA_CHECK(cudaStreamSynchronize(s));

            std::vector<__nv_bfloat16> out(H_v * D * T * B);
            CUDA_CHECK(cudaMemcpy(out.data(), d_out.p, out.size() * 2, cudaMemcpyDeviceToHost));

            for (int b = 0; b < B; ++b) {
                const int valid = h_vc[b];
                for (int t = 0; t < T; ++t) {
                    for (int d = 0; d < D; d += 32) {
                        const float val = __bfloat162float(out[(b * T + t) * (H_v * D) + d]);
                        if (t >= valid) {
                            if (val != 0.0f) {
                                std::fprintf(stderr,
                                    "TEST=T0.3 INV=INV-5 round=0 layer=0 lane=%d expected=0.0 actual=%f [masked recurrent output t=%d valid=%d]\n",
                                    b, val, t, valid);
                                ++fails;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    return fails;
}

}

int main() {
    cudaSetDevice(0);
    int fails = 0;
    fails += test_conv_valid_masking();
    fails += test_recurrent_valid_masking();

    if (fails == 0) {
        std::printf("PASS: T0.3 GDN verify battery clean\n");
        return 0;
    }
    std::printf("FAIL: T0.3 GDN verify battery failed (%d violations)\n", fails);
    return 1;
}
