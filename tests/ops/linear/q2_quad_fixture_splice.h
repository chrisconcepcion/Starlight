#pragma once

#include "ops/linear/linear_test_common.h"
#include "ops/linear/q2/q2_quad_codebook_splice.h"
#include "ops/linear/q2/q2_quad_codebook_storage.h"
#include "ops/quantized_weight.h"

#include <cstdint>
#include <stdexcept>

namespace starlight::test::q2quad {

inline quantized_weight::PackedWeight splice_plain_fixture_quad(
    quantized_weight::PackedWeight w) {
    namespace detail = starlight::ops::detail;
    const auto& weight = w.weight;
    w.quad_spliced = true;

    const std::int64_t rows       = static_cast<std::int64_t>(weight.padded_shape[0]);
    const std::int64_t kg         = static_cast<std::int64_t>(weight.padded_shape[1]) / 64;
    const std::size_t groups = detail::q2_quad_codebook_splice(
        w.payload.data(),
        reinterpret_cast<const std::uint16_t*>(w.payload.data() + w.scale_plane_offset),
        rows, kg);
    if (groups == 0 || groups != static_cast<std::size_t>(rows * kg)) {
        throw std::runtime_error("q2 quad fixture splice: reencoded group count mismatch");
    }

    const std::size_t k = static_cast<std::size_t>(weight.k);
    w.dequant.resize(static_cast<std::size_t>(weight.n) * k);
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t g = 0; g < kg; ++g) {
            const std::size_t group_index = static_cast<std::size_t>(row) * kg + g;
            const std::uint16_t sh = *reinterpret_cast<const std::uint16_t*>(
                w.payload.data() + w.scale_plane_offset + group_index * 2);
            const float scale      = detail::q2_f16_to_f32_host(sh);
            const std::uint8_t* cg = w.payload.data() + group_index * 16;
            for (int lane = 0; lane < 64; ++lane) {
                const std::size_t kk = static_cast<std::size_t>(g) * 64 + lane;
                if (kk >= k) { continue; }
                w.dequant[static_cast<std::size_t>(row) * k + kk] =
                    detail::q2_quad_decode_one(cg, lane, scale);
            }
        }
    }
    return w;
}

inline quantized_weight::PackedWeight make_q2g64_f16s_weight_quad(std::int32_t n, std::int32_t k,
                                                                  std::uint32_t seed) {
    return splice_plain_fixture_quad(
        starlight::test::linear::make_q2g64_f16s_weight(n, k, seed));
}

}
