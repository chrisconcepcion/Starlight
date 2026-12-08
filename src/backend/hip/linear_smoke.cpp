#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/linear.h"

#include "core/tensor.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

std::uint16_t fp16_bits(float value) {
    _Float16 h =
        static_cast<_Float16>(value);

    std::uint16_t bits = 0;

    std::memcpy(
        &bits,
        &h,
        sizeof(bits));

    return bits;
}

float fp16_value(std::uint16_t bits) {
    _Float16 h{};

    std::memcpy(
        &h,
        &bits,
        sizeof(bits));

    return static_cast<float>(h);
}

std::uint8_t encode_q4(int q) {
    return static_cast<std::uint8_t>(
        q & 0x0f);
}

}

int main() {
    using namespace starlight;
    using namespace starlight::hip_backend;

    constexpr int N = 4096;
    constexpr int K = 5120;
    constexpr int G = 64;

    constexpr int groups = K / G;
    constexpr int bytes_per_group = G / 2;
    constexpr int bytes_per_row =
        groups * bytes_per_group;

    const std::size_t qbytes =
        static_cast<std::size_t>(N) *
        bytes_per_row;

    const std::size_t scale_count =
        static_cast<std::size_t>(N) *
        groups;

    std::vector<std::uint8_t>
        qdata(qbytes, 0);

    std::vector<std::uint16_t>
        scales(scale_count);

    std::vector<hip_bfloat16>
        hx(K);

    std::vector<hip_bfloat16>
        hout(N);

    std::vector<float>
        reference(N);

    for (int k = 0; k < K; ++k) {
        hx[k] =
            hip_bfloat16(
                std::sin(
                    static_cast<float>(k) *
                    0.0027f) *
                0.8f);
    }

    for (int row = 0; row < N; ++row) {
        double acc = 0.0;

        for (int g = 0; g < groups; ++g) {
            const float src_scale =
                0.0015f +
                0.00013f *
                static_cast<float>(
                    (row * 3 + g) % 17);

            const std::uint16_t sbits =
                fp16_bits(src_scale);

            scales[
                static_cast<std::size_t>(row) *
                    groups +
                g] = sbits;

            const float scale =
                fp16_value(sbits);

            for (int i = 0; i < G; ++i) {
                const int q =
                    ((row * 5 +
                      g * 9 +
                      i * 7) & 15) -
                    8;

                const int col =
                    g * G + i;

                acc +=
                    static_cast<double>(q) *
                    static_cast<double>(scale) *
                    static_cast<double>(
                        static_cast<float>(
                            hx[col]));

                const std::size_t byte_index =
                    static_cast<std::size_t>(row) *
                        bytes_per_row +
                    static_cast<std::size_t>(g) *
                        bytes_per_group +
                    (i >> 1);

                const std::uint8_t nib =
                    encode_q4(q);

                if ((i & 1) == 0)
                    qdata[byte_index] |= nib;
                else
                    qdata[byte_index] |=
                        static_cast<std::uint8_t>(
                            nib << 4);
            }
        }

        reference[row] =
            static_cast<float>(acc);
    }

    DeviceContext gpu(0);

    DeviceBuffer dq(
        0,
        qdata.size());

    DeviceBuffer ds(
        0,
        scales.size() *
            sizeof(std::uint16_t));

    DeviceBuffer dx(
        0,
        hx.size() *
            sizeof(hip_bfloat16));

    DeviceBuffer dy(
        0,
        hout.size() *
            sizeof(hip_bfloat16));

    dq.copy_from_host(
        qdata.data(),
        qdata.size());

    ds.copy_from_host(
        scales.data(),
        scales.size() *
            sizeof(std::uint16_t));

    dx.copy_from_host(
        hx.data(),
        hx.size() *
            sizeof(hip_bfloat16));

    Tensor x(
        dx.p,
        DType::BF16,
        {K, 1});

    Tensor out(
        dy.p,
        DType::BF16,
        {N, 1});

    Weight w{};

    w.qtype = QType::Q4G64_F16S;

    w.layout =
        QuantLayout::RowSplit;

    w.n = N;
    w.k = K;

    w.group = G;
    w.group_size = G;

    w.ndim = 2;

    w.shape[0] = N;
    w.shape[1] = K;

    w.padded_shape[0] = N;
    w.padded_shape[1] = K;

    w.qdata = dq.p;
    w.scales = ds.p;

    w.scale_dtype =
        DType::FP16;

    w.scale_ne[0] =
        groups;

    w.scale_ne[1] =
        N;

    starlight::ops::linear(
        x,
        w,
        out,
        gpu.stream);

    gpu.synchronize();

    dy.copy_to_host(
        hout.data(),
        hout.size() *
            sizeof(hip_bfloat16));

    float max_abs_error = 0.0f;
    float max_rel_error = 0.0f;

    for (int row = 0; row < N; ++row) {
        const hip_bfloat16 ref_bf16(
            reference[row]);

        const float ref =
            static_cast<float>(
                ref_bf16);

        const float got =
            static_cast<float>(
                hout[row]);

        const float abs_error =
            std::fabs(
                got - ref);

        const float rel_error =
            abs_error /
            std::max(
                1.0e-6f,
                std::fabs(ref));

        max_abs_error =
            std::max(
                max_abs_error,
                abs_error);

        max_rel_error =
            std::max(
                max_rel_error,
                rel_error);
    }

    constexpr int warmup = 50;
    constexpr int iterations = 500;

    for (int i = 0; i < warmup; ++i) {
        starlight::ops::linear(
            x,
            w,
            out,
            gpu.stream);
    }

    gpu.synchronize();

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

    for (int i = 0;
         i < iterations;
         ++i) {

        starlight::ops::linear(
            x,
            w,
            out,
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
        ms * 1000.0f /
        iterations;

    const double weight_bytes =
        static_cast<double>(N) *
        K *
        (0.5 + 2.0 / 64.0);

    const double gbps =
        weight_bytes /
        (static_cast<double>(us) *
         1.0e-6) /
        1.0e9;

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(start));

    STARLIGHT_HIP_CHECK(
        hipEventDestroy(stop));

    std::printf(
        "Starlight HIP linear(Q4,T=1) gfx1201\n"
        "N=%d K=%d T=1\n"
        "max_abs_error=%.6f\n"
        "max_rel_error=%.6f\n"
        "latency=%.3f us\n"
        "weight_bandwidth=%.2f GB/s\n",
        N,
        K,
        max_abs_error,
        max_rel_error,
        us,
        gbps);

    if (max_rel_error > 0.02f &&
        max_abs_error > 0.05f) {

        std::puts("FAIL");
        return 1;
    }

    std::puts("PASS");
    return 0;
}
