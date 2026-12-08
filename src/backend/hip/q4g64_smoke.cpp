#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "backend/hip/ops/q4g64.h"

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

    static_assert(
        sizeof(h) == sizeof(bits));

    std::memcpy(
        &bits,
        &h,
        sizeof(bits));

    return bits;
}

float fp16_value(
    std::uint16_t bits) {

    _Float16 h{};

    std::memcpy(
        &h,
        &bits,
        sizeof(bits));

    return static_cast<float>(h);
}

std::uint8_t encode_q4(int value) {
    return static_cast<std::uint8_t>(
        value & 0x0f);
}

int decode_q4(std::uint8_t nibble) {
    nibble &= 0x0f;

    return (nibble & 0x08)
        ? static_cast<int>(nibble) - 16
        : static_cast<int>(nibble);
}

}

int main() {
    using namespace starlight::hip_backend;

    constexpr int n = 4;
    constexpr int k = 512;
    constexpr int group = 64;

    constexpr int groups_per_row =
        k / group;

    constexpr int bytes_per_group =
        group / 2;

    constexpr int bytes_per_row =
        groups_per_row *
        bytes_per_group;

    const std::size_t qbytes =
        static_cast<std::size_t>(n) *
        bytes_per_row;

    const std::size_t scale_count =
        static_cast<std::size_t>(n) *
        groups_per_row;

    const std::size_t elements =
        static_cast<std::size_t>(n) *
        k;

    std::vector<std::uint8_t>
        qdata(qbytes, 0);

    std::vector<std::uint16_t>
        scales(scale_count);

    std::vector<float>
        expected(elements);

    std::vector<float>
        output(elements);

    for (int row = 0; row < n; ++row) {
        for (int g = 0;
             g < groups_per_row;
             ++g) {

            const float scale =
                0.015625f *
                static_cast<float>(g + 1) *
                static_cast<float>(row + 1);

            const std::uint16_t scale_bits =
                fp16_bits(scale);

            scales[
                static_cast<std::size_t>(row) *
                    groups_per_row +
                g] =
                scale_bits;

            const float represented_scale =
                fp16_value(scale_bits);

            for (int i = 0;
                 i < group;
                 ++i) {

                const int q =
                    ((row * 17 +
                      g * 11 +
                      i * 5) & 15) -
                    8;

                const int col =
                    g * group +
                    i;

                const std::size_t out_index =
                    static_cast<std::size_t>(row) *
                        k +
                    col;

                expected[out_index] =
                    static_cast<float>(q) *
                    represented_scale;

                const std::size_t byte_index =
                    static_cast<std::size_t>(row) *
                        bytes_per_row +
                    static_cast<std::size_t>(g) *
                        bytes_per_group +
                    (i >> 1);

                const std::uint8_t nib =
                    encode_q4(q);

                if ((i & 1) == 0) {
                    qdata[byte_index] |=
                        nib;
                } else {
                    qdata[byte_index] |=
                        static_cast<std::uint8_t>(
                            nib << 4);
                }
            }
        }
    }

    for (int row = 0; row < n; ++row) {
        for (int col = 0;
             col < k;
             ++col) {

            const int g =
                col / group;

            const int within =
                col % group;

            const std::size_t byte_index =
                static_cast<std::size_t>(row) *
                    bytes_per_row +
                static_cast<std::size_t>(g) *
                    bytes_per_group +
                (within >> 1);

            const std::uint8_t packed =
                qdata[byte_index];

            const std::uint8_t nibble =
                (within & 1)
                    ? (packed >> 4)
                    : (packed & 0x0f);

            const int q =
                decode_q4(nibble);

            const float scale =
                fp16_value(
                    scales[
                        static_cast<std::size_t>(row) *
                            groups_per_row +
                        g]);

            const float got =
                static_cast<float>(q) *
                scale;

            const float ref =
                expected[
                    static_cast<std::size_t>(row) *
                        k +
                    col];

            if (got != ref) {
                std::fprintf(
                    stderr,
                    "host codec mismatch\n");
                return 2;
            }
        }
    }

    DeviceContext gpu(0);

    DeviceBuffer dq(
        0,
        qdata.size());

    DeviceBuffer ds(
        0,
        scales.size() *
            sizeof(std::uint16_t));

    DeviceBuffer dout(
        0,
        output.size() *
            sizeof(float));

    dq.copy_from_host(
        qdata.data(),
        qdata.size());

    ds.copy_from_host(
        scales.data(),
        scales.size() *
            sizeof(std::uint16_t));

    ops::q4g64_dequant_fp32(
        static_cast<const std::uint8_t*>(
            dq.p),
        static_cast<const std::uint16_t*>(
            ds.p),
        static_cast<float*>(
            dout.p),
        n,
        k,
        gpu.stream);

    gpu.synchronize();

    dout.copy_to_host(
        output.data(),
        output.size() *
            sizeof(float));

    float max_abs_error = 0.0f;

    std::size_t mismatches = 0;

    for (std::size_t i = 0;
         i < elements;
         ++i) {

        const float error =
            std::fabs(
                output[i] -
                expected[i]);

        max_abs_error =
            std::max(
                max_abs_error,
                error);

        if (error > 1.0e-7f)
            ++mismatches;
    }

    std::printf(
        "Starlight HIP Q4G64_F16S gfx1201\n"
        "N=%d K=%d groups/row=%d\n"
        "code_bytes=%zu scales=%zu\n"
        "max_abs_error=%.9f\n"
        "mismatches=%zu\n",
        n,
        k,
        groups_per_row,
        qdata.size(),
        scales.size(),
        max_abs_error,
        mismatches);

    if (mismatches != 0) {
        std::puts("FAIL");
        return 1;
    }

    std::puts("PASS");
    return 0;
}
