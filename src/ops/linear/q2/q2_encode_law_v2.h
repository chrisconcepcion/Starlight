#pragma once

#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace starlight::ops::detail {

constexpr const char* kQ2EncodeLawV2Id = "groupwise-q2-v2-symmetricclamp-BYTES-PER-WEIGHT-NOT-SHIPPED-SIZE";
constexpr const char* kQ2EncodeLawV2Note =
    "clamp [-2,+2] symmetric; requires 3 bits/weight, packed here at 1 byte/weight; "
    "NOT a drop-in for Q2G64_F16S (2.25 bpw). Law fixed, packing open.";

struct Q2EncodeLawV2 {
    static constexpr int kGroupK = 64;
    static constexpr int kCodeBytesPerGroup = 64;
    static constexpr int kScaleBytesPerGroup = 2;
    static constexpr int kCodeMin = -2;
    static constexpr int kCodeMax = +2;
    static constexpr double kBpw =
        (kCodeBytesPerGroup + kScaleBytesPerGroup) * 8.0 / kGroupK;
};

inline void q2_quantize_group_v2(const float* w, std::int8_t* codes_out,
                                 std::uint16_t* scale_f16_out) {
    float max_abs = 0.0f;
    for (int i = 0; i < Q2EncodeLawV2::kGroupK; ++i) {
        max_abs = std::max(max_abs, std::fabs(w[i]));
    }
    float scale = max_abs / 2.0f;
    if (scale == 0.0f) { scale = 1.0e-12f; }
    *scale_f16_out = q2_f32_to_f16_host(scale);

    for (int i = 0; i < Q2EncodeLawV2::kGroupK; ++i) {
        const int q = static_cast<int>(
            std::lround(static_cast<double>(w[i]) / static_cast<double>(scale)));
        codes_out[i] = static_cast<std::int8_t>(
            std::max(Q2EncodeLawV2::kCodeMin, std::min(Q2EncodeLawV2::kCodeMax, q)));
    }
}

inline float q2_decode_v2(std::int8_t code, float scale) {
    return static_cast<float>(code) * scale;
}

inline float q2_quantize_group_v2_reference(const float* w, std::uint16_t scale_f16) {
    const float scale = q2_f16_to_f32_host(scale_f16);
    double acc = 0.0;
    for (int i = 0; i < 64; ++i) {
        double q = std::round(static_cast<double>(w[i]) / static_cast<double>(scale));
        if (q > 2.0) q = 2.0;
        if (q < -2.0) q = -2.0;
        const double err = static_cast<double>(w[i]) / static_cast<double>(scale) - q;
        acc += err * err;
    }
    return static_cast<float>(acc);
}

}
