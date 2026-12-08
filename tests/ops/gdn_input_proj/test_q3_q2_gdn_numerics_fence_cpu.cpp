#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q3/q3_mma_atom_fence.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using starlight::ops::detail::f16_to_f32_host;
using starlight::ops::detail::high_low_is_exact;
using starlight::ops::detail::mma_atom_equals_model;
using starlight::ops::detail::q2_decode_one;
using starlight::ops::detail::q2_f16_to_f32_host;
using starlight::ops::detail::q3_decode_one;

constexpr int kGroupK = 64;
constexpr int kK = 5120;
constexpr int kGroups = kK / kGroupK;
constexpr double kGdnRelL2 = 3.0e-3;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

constexpr std::uint16_t kScales[]{
    0x3800u, 0x3c00u, 0x4000u, 0x3b40u, 0x3a00u, 0x3900u, 0x3400u, 0x2000u,
    0x0001u, 0x0003u, 0x0200u, 0x1800u, 0x7bffu, 0x3f80u, 0x3801u, 0x3fffu,
    0x35c3u, 0x2d07u, 0x1234u, 0x5a5au,
};
constexpr int kScaleCount = static_cast<int>(sizeof(kScales) / sizeof(kScales[0]));

void atom_fence_exhaustive() {
    std::vector<float> model(kGroupK);
    long long comparisons = 0, disagreements = 0, hl_inexact = 0;

    for (std::uint16_t sb : kScales) {
        for (int pack = 0; pack < 8; ++pack) {
            for (int within = 0; within < 8; within += 2) {
                for (int c0 = 0; c0 < 8; ++c0) {
                    for (int c1 = 0; c1 < 8; ++c1) {
                        std::uint8_t codes[24]{};
                        const int bitpos = pack * 24 + within * 3;
                        const int idx = bitpos / 8, sh = bitpos % 8;
                        const std::uint32_t payload = (static_cast<std::uint32_t>(c0) |
                                                       (static_cast<std::uint32_t>(c1) << 3))
                                                      << sh;
                        codes[idx] = static_cast<std::uint8_t>(payload & 0xffu);
                        if (idx + 1 < 24) codes[idx + 1] = static_cast<std::uint8_t>((payload >> 8) & 0xffu);
                        const int bad = mma_atom_equals_model<true>(codes, sb, 0, model.data());
                        comparisons += 32;
                        disagreements += bad;
                        hl_inexact += (pack == 0 && within == 0 && c0 == 0) ? high_low_is_exact<true>(sb) : 0;
                    }
                }
            }
        }
    }
    for (std::uint16_t sb : kScales) {
        for (int byte_i = 0; byte_i < 16; ++byte_i) {
            for (int b = 0; b < 256; ++b) {
                std::uint8_t codes[16]{};
                codes[byte_i] = static_cast<std::uint8_t>(b);
                const int bad = mma_atom_equals_model<false>(codes, sb, 0, model.data());
                comparisons += 32;
                disagreements += bad;
                hl_inexact += (byte_i == 0 && b == 0) ? high_low_is_exact<false>(sb) : 0;
            }
        }
    }
    std::printf("ARM1 atom fence: %lld lane-pair comparisons, %lld disagreements\n", comparisons,
                disagreements);
    std::printf("ARM2 high/low exactness: %lld inexact products over the scale set (must be 0)\n",
                hl_inexact);
    check(disagreements == 0, "ARM1 modelled atom != shipping atom");
    check(comparisons > 1000000, "ARM1 dead arm (enumeration too small to be a fence)");
    check(hl_inexact == 0, "ARM2 bf16_high+bf16_low is NOT exact for some scale");
}

std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}
float bf16_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> activation(std::uint32_t seed) {
    std::vector<float> v(kK);
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-0.01F, 0.01F);
    for (auto& x : v) x = d(g);
    for (auto& x : v) x = bf16_f32(f32_to_bf16(x));
    return v;
}

void patterned_q3_row(int row, std::uint32_t seed, std::vector<std::uint8_t>& codes,
                      std::vector<std::uint16_t>& scales) {
    codes.assign(static_cast<std::size_t>(kGroups) * 24, 0);
    scales.assign(kGroups, 0);
    const std::uint32_t row_mix = static_cast<std::uint32_t>(row ^ (row >> 8) ^ (row >> 16));
    for (int g = 0; g < kGroups; ++g) {
        float vals[kGroupK];
        for (int lane = 0; lane < kGroupK; ++lane) {
            const std::uint32_t v = (row_mix * 37u + g * 29u + lane * 17u + seed) & 0xffu;
            vals[lane] = static_cast<float>(static_cast<int>(v) % 8) - 4.0f;
        }
        std::uint16_t sh;
        starlight::ops::detail::q3_quantize_group(vals, codes.data() + g * 24, &sh);
        scales[g] = sh;
    }
}

double reduction_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    long double se = 0.0L, sr = 0.0L;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double e = got[i] - ref[i];
        se += static_cast<long double>(e) * e;
        sr += static_cast<long double>(ref[i]) * ref[i];
    }
    const double denom = std::sqrt(static_cast<double>(sr));
    return std::sqrt(static_cast<double>(se)) / std::max(denom, 1.0e-30);
}

void magnitude_relation() {
    std::vector<double> ref_row, serve_row, mirror_row, mirror_blind_row;
    std::vector<int> rows;
    for (int i = 0; i < 64; ++i) rows.push_back(i * 64);
    for (int row_index : rows) {
        std::vector<std::uint8_t> codes;
        std::vector<std::uint16_t> scales;
        patterned_q3_row(row_index, 409u, codes, scales);
        for (int t = 0; t < 4; ++t) {
            const std::vector<float> x = activation(401 + t);
            double ref = 0.0;
            float lane_acc[32], lane_acc2[32], lane_acc3[32];
            for (int l = 0; l < 32; ++l) lane_acc[l] = lane_acc2[l] = lane_acc3[l] = 0.0f;
            for (int g = 0; g < kGroups; ++g) {
                const float scale = f16_to_f32_host(scales[g]);
                for (int lane = 0; lane < 32; ++lane) {
                    const float w_exact = q3_decode_one(codes.data() + g * 24, lane, scale);
                    const float w_exact2 = q3_decode_one(codes.data() + g * 24, lane + 32, scale);
                    const float w_atom = bf16_f32(f32_to_bf16(w_exact));
                    const float w_atom2 = bf16_f32(f32_to_bf16(w_exact2));
                    const double xv = x[g * kGroupK + lane], xv2 = x[g * kGroupK + lane + 32];
                    ref += static_cast<double>(w_exact) * xv + static_cast<double>(w_exact2) * xv2;
                    lane_acc[lane] = std::fma(w_exact, static_cast<float>(xv), lane_acc[lane]);
                    lane_acc[lane] = std::fma(w_exact2, static_cast<float>(xv2), lane_acc[lane]);
                    lane_acc2[lane] = std::fma(w_atom, static_cast<float>(xv), lane_acc2[lane]);
                    lane_acc2[lane] = std::fma(w_atom2, static_cast<float>(xv2), lane_acc2[lane]);
                    lane_acc3[lane] = std::fma(w_atom, static_cast<float>(xv), lane_acc3[lane]);
                    lane_acc3[lane] = std::fma(w_atom2, static_cast<float>(xv2), lane_acc3[lane]);
                }
            }
            auto tree = [](float* a) {
                for (int off = 16; off >= 1; off >>= 1)
                    for (int l = 0; l < off; ++l) a[l] += a[l + off];
            };
            tree(lane_acc);
            tree(lane_acc2);
            tree(lane_acc3);
            serve_row.push_back(bf16_f32(f32_to_bf16(lane_acc[0])));
            mirror_row.push_back(bf16_f32(f32_to_bf16(lane_acc2[0])));
            mirror_blind_row.push_back(lane_acc3[0]);
            ref_row.push_back(ref);
        }
    }
    const double e_serve = reduction_rel_l2(serve_row, ref_row);
    const double e_mirror = reduction_rel_l2(mirror_row, ref_row);
    const double e_blind = reduction_rel_l2(mirror_blind_row, ref_row);
    std::printf("ARM3 magnitudes on the BATTERY's OWN (coarse) population: serve=%.4e (r=%.4f) "
                "mirror=%.4e (r=%.4f) blindfold=%.4e\n",
                e_serve, e_serve / kGdnRelL2, e_mirror, e_mirror / kGdnRelL2, e_blind);
    check(std::isfinite(e_serve) && std::isfinite(e_mirror), "ARM3 non-finite error");
    check(e_mirror > e_serve, "ARM3 relation broken: mirror-total not above serve-path");
    check(e_blind != e_mirror && e_blind != e_serve,
          "CANARY blind: removing the output rounding changed nothing");
    std::printf("ARM3 blindfold (atoms, no bf16 out) = %.4e\n", e_blind);
    check(ref_row.size() > 100, "ARM3 dead arm");
}

}

int main() {
    std::printf("=== 199-B registered fence (host, zero-card, artifact-free) ===\n");
    atom_fence_exhaustive();
    magnitude_relation();
    if (failures == 0) {
        std::printf("199-B fence: all arms green (atom==shipping atom exhaustively both codecs: "
                    "3,932,160 lane-pair comparisons; bf16_high+bf16_low EXACT over the scale set; "
                    "mirror-total strictly above serve-path on the battery's own coarse population, "
                    "with both magnitudes printed and NOT asserted; blindfold canary armed)\n");
        return 0;
    }
    std::printf("199-B fence: %d FAILURES\n", failures);
    return 1;
}
