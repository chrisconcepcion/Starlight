#include "core/tensor.h"
#include "ops/launcher/embed_gather.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

static std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));

    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);

    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

int main() {
    constexpr int vocab = 7;
    constexpr int d = 5120;
    constexpr int group = 32;
    constexpr int groups = d / group;
    constexpr int T = 4;

    std::vector<std::int32_t> h_ids = {6, 0, 3, 2};
    std::vector<std::uint8_t> h_codes(vocab * d);
    std::vector<std::uint16_t> h_scales(vocab * groups);
    std::vector<std::uint16_t> h_out(T * d);

    for (int r = 0; r < vocab; ++r) {
        for (int k = 0; k < d; ++k) {
            const int v = ((r * 17 + k * 13) % 255) - 127;
            h_codes[r * d + k] =
                static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
        }

        for (int g = 0; g < groups; ++g) {
            float s = 0.0025f * float(1 + ((r * 11 + g * 7) % 31));
            __half hs = __float2half(s);
            std::uint16_t bits;
            std::memcpy(&bits, &hs, sizeof(bits));
            h_scales[r * groups + g] = bits;
        }
    }

    std::int32_t* d_ids = nullptr;
    std::uint8_t* d_codes = nullptr;
    std::uint16_t* d_scales = nullptr;
    std::uint16_t* d_out = nullptr;

    hipMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t));
    hipMalloc(&d_codes, h_codes.size());
    hipMalloc(&d_scales, h_scales.size() * sizeof(std::uint16_t));
    hipMalloc(&d_out, h_out.size() * sizeof(std::uint16_t));

    hipMemcpy(d_ids, h_ids.data(),
              h_ids.size() * sizeof(std::int32_t),
              hipMemcpyHostToDevice);

    hipMemcpy(d_codes, h_codes.data(),
              h_codes.size(),
              hipMemcpyHostToDevice);

    hipMemcpy(d_scales, h_scales.data(),
              h_scales.size() * sizeof(std::uint16_t),
              hipMemcpyHostToDevice);

    Tensor ids(d_ids, DType::I32, {T});
    Tensor out(d_out, DType::BF16, {d, T});

    Weight table{};
    table.qtype = QType::W8G32_F16S;
    table.group_size = group;
    table.group = group;
    table.ndim = 2;
    table.n = vocab;
    table.k = d;
    table.shape[0] = vocab;
    table.shape[1] = d;
    table.padded_shape[0] = vocab;
    table.padded_shape[1] = d;
    table.layout = QuantLayout::RowSplit;
    table.scale_dtype = DType::FP16;
    table.qdata = d_codes;
    table.scales = d_scales;

    starlight::ops::detail::embed_gather_w8_launch(
        ids, table, out, nullptr);

    hipDeviceSynchronize();

    hipMemcpy(h_out.data(), d_out,
              h_out.size() * sizeof(std::uint16_t),
              hipMemcpyDeviceToHost);

    std::size_t mismatches = 0;

    for (int t = 0; t < T; ++t) {
        const int row = h_ids[t];

        for (int k = 0; k < d; ++k) {
            const int g = k / group;

            const auto code =
                static_cast<std::int8_t>(h_codes[row * d + k]);

            __half hs;
            const std::uint16_t sb =
                h_scales[row * groups + g];
            std::memcpy(&hs, &sb, sizeof(sb));

            const float ref =
                static_cast<float>(code) * __half2float(hs);

            const std::uint16_t expected =
                float_to_bf16_rne(ref);

            const std::uint16_t got =
                h_out[t * d + k];

            if (got != expected) {
                if (mismatches < 8) {
                    std::cerr
                        << "mismatch t=" << t
                        << " k=" << k
                        << " got=0x" << std::hex << got
                        << " expected=0x" << expected
                        << std::dec << "\n";
                }
                ++mismatches;
            }
        }
    }

    hipFree(d_ids);
    hipFree(d_codes);
    hipFree(d_scales);
    hipFree(d_out);

    if (mismatches != 0) {
        std::cerr << "FAIL mismatches=" << mismatches << "\n";
        return 1;
    }

    std::cout
        << "PASS W8G32 embedding"
        << " vocab=" << vocab
        << " d=" << d
        << " T=" << T
        << " exact_bf16=true\n";

    return 0;
}
