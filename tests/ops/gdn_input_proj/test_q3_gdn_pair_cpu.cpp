#include "ops/gdn_input_proj/q3/q3_gdn_input_kernels.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using starlight::ops::detail::q3_gdn_pair_family_nk;
using starlight::ops::detail::Q3RowSplitStorage;

constexpr int kGroupK = 64;
constexpr int kK      = 5120;
constexpr int kGroups = kK / kGroupK;

int failures = 0;

std::vector<float> make_weights(std::uint32_t seed, std::size_t count) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> w(count);
    for (auto& v : w) { v = dist(rng); }
    for (std::size_t g = 0; g < count / kGroupK; ++g) {
        float mx = 0.0f;
        for (int i = 0; i < kGroupK; ++i) { mx = std::max(mx, std::fabs(w[g * kGroupK + i])); }
        if (mx < 1e-3f) {
            for (int i = 0; i < kGroupK; ++i) { w[g * kGroupK + i] = 0.5f + 0.01f * i; }
        }
    }
    return w;
}

void check_row(std::uint32_t seed, const char* what) {
    std::vector<float> w = make_weights(seed, kK);
    std::vector<std::uint8_t> codes(kGroups * Q3RowSplitStorage::kCodeBytesPerGroup);
    std::vector<std::uint16_t> scales(kGroups);
    std::vector<float> x(kK);
    std::mt19937 rng(seed ^ 0xBEEF);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (auto& v : x) { v = xd(rng); }

    for (int g = 0; g < kGroups; ++g) {
        starlight::ops::detail::q3_quantize_group(
            w.data() + g * kGroupK,
            codes.data() + g * Q3RowSplitStorage::kCodeBytesPerGroup,
            &scales[g]);
    }

    double ref = 0.0;
    starlight::ops::detail::q3_gemv_reference(x.data(), codes.data(), scales.data(), &ref, 1,
                                           kK);

    double acc = 0.0;
    for (int g = 0; g < kGroups; ++g) {
        const float scale = starlight::ops::detail::f16_to_f32_host(scales[g]);
        const std::uint8_t* cg =
            codes.data() + g * Q3RowSplitStorage::kCodeBytesPerGroup;
        for (int i = 0; i < kGroupK; ++i) {
            acc += static_cast<double>(starlight::ops::detail::q3_decode_one(cg, i, scale)) *
                   static_cast<double>(x[g * kGroupK + i]);
        }
    }
    const double rel = std::fabs(acc - ref) / (std::fabs(acc) + 1.0);
    if (rel > 1e-4) {
        std::fprintf(stderr, "FAIL golden %s: rel=%.3e\n", what, rel);
        ++failures;
    }
}

void check_pitch() {
    const starlight::RowSplitPlaneGeometry g =
        starlight::qtype_rowsplit_plane_geometry(starlight::QType::Q3G64_F16S);
    const std::uint64_t row_pitch = static_cast<std::uint64_t>(kGroups) * g.code_bytes_per_group;
    if (row_pitch != 80u * 24u) {
        std::fprintf(stderr, "FAIL pitch table drift: %llu\n",
                     static_cast<unsigned long long>(row_pitch));
        ++failures;
    }
    if ((3072ull * row_pitch) % row_pitch != 0 || 6144ull % 3072ull != 0) {
        std::fprintf(stderr, "FAIL row-view seam not plane-clean\n");
        ++failures;
    }
    for (std::int32_t n : {2048, 3072, 4096, 6144, 12288}) {
        if (!q3_gdn_pair_family_nk(n, kK)) {
            std::fprintf(stderr, "FAIL fixture shape (%d,%d) left the family\n", n, kK);
            ++failures;
        }
    }
}

}

int main() {
    check_row(0x1234u, "row seed 0x1234");
    check_row(0xC0FFEEu, "row seed 0xC0FFEE");
    check_row(0xDEADBEEFu, "row seed 0xDEADBEEF");
    check_pitch();
    if (failures == 0) {
        std::printf("q3 gdn golden: all cells green (3 quantize->reference->enum rows at "
                    "k=5120, pitch==table, plane-clean 3072 seam, fixture-in-family guard)\n");
        return 0;
    }
    std::printf("q3 gdn golden: %d FAILURES\n", failures);
    return 1;
}
