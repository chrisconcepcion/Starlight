#include "core/tensor.h"
#include "ops/launcher/causal_conv1d.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static uint16_t reference(
    uint16_t x,
    uint16_t s0,
    uint16_t s1,
    uint16_t s2,
    uint16_t w0,
    uint16_t w1,
    uint16_t w2,
    uint16_t w3)
{
    float acc = 0.0f;

    acc += bf16_to_f32(w0) * bf16_to_f32(s0);
    acc += bf16_to_f32(w1) * bf16_to_f32(s1);
    acc += bf16_to_f32(w2) * bf16_to_f32(s2);
    acc += bf16_to_f32(w3) * bf16_to_f32(x);

    return f32_to_bf16(silu(acc));
}

int main() {
    constexpr int C = 10240;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> hstate(size_t(C) * 3);
    std::vector<uint16_t> hweight(size_t(C) * 4);
    std::vector<uint16_t> hx1(C);
    std::vector<uint16_t> hx2(C);
    std::vector<uint16_t> hsequence(size_t(C) * MAX_T);

    for (int c = 0; c < C; ++c) {
        hx1[c] = f32_to_bf16(
            float((c * 7 + 3) % 31 - 15) * 0.021f);

        hx2[c] = f32_to_bf16(
            float((c * 11 + 5) % 29 - 14) * 0.018f);

        for (int token = 0; token < MAX_T; ++token) {
            hsequence[size_t(token) * C + c] = f32_to_bf16(
                float((c * 7 + token * 11 + 3) % 31 - 15) * 0.021f);
        }

        for (int s = 0; s < 3; ++s) {
            hstate[size_t(s) * C + c] =
                f32_to_bf16(
                    float((c * 5 + s * 13) % 27 - 13) *
                    0.016f);
        }

        for (int r = 0; r < 4; ++r) {
            hweight[size_t(r) * C + c] =
                f32_to_bf16(
                    float((c * 3 + r * 7) % 23 - 11) *
                    0.011f);
        }
    }

    const std::vector<uint16_t> initial = hstate;

    uint16_t *dx = nullptr;
    uint16_t *dw = nullptr;
    uint16_t *ds = nullptr;
    uint16_t *dout = nullptr;

    hipMalloc(&dx, size_t(C) * MAX_T * 2);
    hipMalloc(&dw, size_t(C) * 4 * 2);
    hipMalloc(&ds, size_t(C) * 3 * 2);
    hipMalloc(&dout, size_t(C) * MAX_T * 2);

    hipMemcpy(
        dw,
        hweight.data(),
        hweight.size() * 2,
        hipMemcpyHostToDevice);

    hipMemcpy(
        ds,
        hstate.data(),
        hstate.size() * 2,
        hipMemcpyHostToDevice);

    Tensor x(dx, DType::BF16, {C,1});
    Tensor weight(dw, DType::BF16, {C,4});
    Tensor state(ds, DType::BF16, {C,3});
    Tensor out(dout, DType::BF16, {C,1});

    hipMemcpy(
        dx,
        hx1.data(),
        hx1.size() * 2,
        hipMemcpyHostToDevice);

    starlight::ops::detail::causal_conv1d_decode_launch(
        x, weight, state, state, out, nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got1(C);
    hipMemcpy(
        got1.data(),
        dout,
        got1.size() * 2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        dx,
        hx2.data(),
        hx2.size() * 2,
        hipMemcpyHostToDevice);

    starlight::ops::detail::causal_conv1d_decode_launch(
        x, weight, state, state, out, nullptr);

    hipDeviceSynchronize();

    std::vector<uint16_t> got2(C);
    std::vector<uint16_t> final_state(size_t(C) * 3);

    hipMemcpy(
        got2.data(),
        dout,
        got2.size() * 2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        final_state.data(),
        ds,
        final_state.size() * 2,
        hipMemcpyDeviceToHost);

    size_t output_bad = 0;
    size_t state_bad = 0;

    for (int c = 0; c < C; ++c) {
        const uint16_t s0 = initial[c];
        const uint16_t s1 = initial[C + c];
        const uint16_t s2 = initial[2*C + c];

        const uint16_t ref1 =
            reference(
                hx1[c],
                s0, s1, s2,
                hweight[c],
                hweight[C+c],
                hweight[2*C+c],
                hweight[3*C+c]);

        const uint16_t ref2 =
            reference(
                hx2[c],
                s1, s2, hx1[c],
                hweight[c],
                hweight[C+c],
                hweight[2*C+c],
                hweight[3*C+c]);

        if (got1[c] != ref1) {
            if (output_bad < 6)
                std::cerr
                    << "token1 mismatch c=" << c
                    << " got=0x" << std::hex << got1[c]
                    << " ref=0x" << ref1
                    << std::dec << "\n";
            ++output_bad;
        }

        if (got2[c] != ref2) {
            if (output_bad < 6)
                std::cerr
                    << "token2 mismatch c=" << c
                    << " got=0x" << std::hex << got2[c]
                    << " ref=0x" << ref2
                    << std::dec << "\n";
            ++output_bad;
        }

        if (final_state[c] != s2)
            ++state_bad;

        if (final_state[C+c] != hx1[c])
            ++state_bad;

        if (final_state[2*C+c] != hx2[c])
            ++state_bad;
    }

    std::cout
        << ((output_bad == 0 && state_bad == 0)
                ? "PASS"
                : "FAIL")
        << " causal_conv1d decode T=1 x2"
        << " C=" << C
        << " output_bad=" << output_bad
        << " state_bad=" << state_bad
        << "\n";

    auto run_prefill_case = [&](int tokens) {
        hipMemcpy(ds, initial.data(), initial.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(dx, hsequence.data(), size_t(C) * tokens * 2, hipMemcpyHostToDevice);
        Tensor sequence_x(dx, DType::BF16, {C,tokens});
        Tensor sequence_out(dout, DType::BF16, {C,tokens});
        starlight::ops::detail::causal_conv1d_sequence_launch(
            sequence_x, weight, state, state, sequence_out, nullptr);
        hipDeviceSynchronize();

        std::vector<uint16_t> got(size_t(C) * tokens);
        std::vector<uint16_t> got_state(size_t(C) * 3);
        hipMemcpy(got.data(), dout, got.size() * 2, hipMemcpyDeviceToHost);
        hipMemcpy(got_state.data(), ds, got_state.size() * 2, hipMemcpyDeviceToHost);
        size_t case_output_bad = 0;
        size_t case_state_bad = 0;
        for (int c = 0; c < C; ++c) {
            uint16_t history[3]{initial[c], initial[C+c], initial[2*C+c]};
            for (int token = 0; token < tokens; ++token) {
                const uint16_t input = hsequence[size_t(token) * C + c];
                const uint16_t expected = reference(
                    input, history[0], history[1], history[2],
                    hweight[c], hweight[C+c], hweight[2*C+c], hweight[3*C+c]);
                if (got[size_t(token) * C + c] != expected) ++case_output_bad;
                history[0] = history[1];
                history[1] = history[2];
                history[2] = input;
            }
            for (int slot = 0; slot < 3; ++slot) {
                if (got_state[size_t(slot) * C + c] != history[slot]) ++case_state_bad;
            }
        }
        std::cout << ((case_output_bad == 0 && case_state_bad == 0) ? "PASS" : "FAIL")
                  << " causal_conv1d prefill T=" << tokens << " C=" << C
                  << " output_bad=" << case_output_bad
                  << " state_bad=" << case_state_bad << "\n";
        output_bad += case_output_bad;
        state_bad += case_state_bad;
    };

    run_prefill_case(4);
    run_prefill_case(25);
    run_prefill_case(32);
    run_prefill_case(128);
    run_prefill_case(512);

    hipFree(dx);
    hipFree(dw);
    hipFree(ds);
    hipFree(dout);

    return (output_bad || state_bad) ? 1 : 0;
}
