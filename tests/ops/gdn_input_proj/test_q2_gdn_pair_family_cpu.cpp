#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"
#include "artifact/reader.h"
#include "core/tensor.h"

#include <cstdio>
#include <span>

namespace {

using starlight::qtype_rowsplit_plane_geometry;
using starlight::ops::detail::q2_gdn_pair_family_nk;

int failures = 0;

void check(bool got, bool want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d want %d\n", what, static_cast<int>(got),
                     static_cast<int>(want));
        ++failures;
    }
}

}

int main() {
    check(q2_gdn_pair_family_nk(4096, 5120), true, "query_key full (wrapper :720/:910/:965)");
    check(q2_gdn_pair_family_nk(2048, 5120), true, "query_key TP2 fused (variant :218)");
    check(q2_gdn_pair_family_nk(12288, 5120), true, "value_z full (wrapper)");
    check(q2_gdn_pair_family_nk(6144, 5120), true, "value_z TP2 fused (variant :219)");
    check(q2_gdn_pair_family_nk(3072, 5120), true, "value_z v/z row-view (verify :288-292)");

    check(q2_gdn_pair_family_nk(1024, 5120), false, "q/k sub-view never served");
    check(q2_gdn_pair_family_nk(5120, 5120), false, "row count belongs to other roles");
    check(q2_gdn_pair_family_nk(3584, 5120), false, "attention qk (Q4/Q5 roles)");
    check(q2_gdn_pair_family_nk(2047, 5120), false, "adjacent below 2048");
    check(q2_gdn_pair_family_nk(2049, 5120), false, "adjacent above 2048");
    check(q2_gdn_pair_family_nk(3071, 5120), false, "adjacent below 3072");
    check(q2_gdn_pair_family_nk(3073, 5120), false, "adjacent above 3072");
    check(q2_gdn_pair_family_nk(0, 5120), false, "degenerate row count");

    check(q2_gdn_pair_family_nk(3072, 3072), false, "K-AXIS CONFUSION: 3072-as-K row");
    check(q2_gdn_pair_family_nk(5120, 3072), false, "gdn/output RowK half (linear_add door)");
    check(q2_gdn_pair_family_nk(3072, 6144), false, "3072 rows at wrong k");
    check(q2_gdn_pair_family_nk(4096, 5119), false, "adjacent below 5120 k");
    check(q2_gdn_pair_family_nk(4096, 5121), false, "adjacent above 5120 k");

    int members = 0;
    for (std::int32_t n = 0; n <= 16384; ++n) {
        if (q2_gdn_pair_family_nk(n, 5120)) { ++members; }
    }
    if (members != 5) {
        std::fprintf(stderr, "FAIL closed set: %d members at k=5120, expected 5\n", members);
        ++failures;
    }

    struct Row {
        starlight::QType qt;
        starlight::artifact::NumericFormat fmt;
        std::uint64_t code_bytes;
        std::uint64_t high_bytes;
        const char* what;
    };
    const Row rows[] = {
        {starlight::QType::Q2G64_F16S, starlight::artifact::NumericFormat::Q2G64_F16S, 16, 0, "Q2"},
        {starlight::QType::Q3G64_F16S, starlight::artifact::NumericFormat::Q3G64_F16S, 24, 0, "Q3"},
        {starlight::QType::Q4G64_F16S, starlight::artifact::NumericFormat::Q4G64_F16S, 32, 0, "Q4"},
        {starlight::QType::Q5G64_F16S, starlight::artifact::NumericFormat::Q5G64_F16S, 32, 8, "Q5"},
        {starlight::QType::Q6G64_F16S, starlight::artifact::NumericFormat::Q6G64_F16S, 32, 16, "Q6"},
        {starlight::QType::W8G32_F16S, starlight::artifact::NumericFormat::W8G32_F16S, 32, 0, "W8"},
    };
    for (const Row& r : rows) {
        const starlight::RowSplitPlaneGeometry g = starlight::qtype_rowsplit_plane_geometry(r.qt);
        if (g.code_bytes_per_group != r.code_bytes || g.high_bytes_per_group != r.high_bytes) {
            std::fprintf(stderr, "FAIL table vs pinned kernel law: %s\n", r.what);
            ++failures;
        }
        const std::uint64_t shape[2] = {2, 5120};
        const starlight::artifact::RowSplitGeometry ag =
            starlight::artifact::row_split_geometry(r.fmt, std::span<const std::uint64_t>(shape));
        if (g.code_bytes_per_group != ag.low_bytes_per_group ||
            g.high_bytes_per_group != ag.high_bytes_per_group) {
            std::fprintf(stderr, "FAIL table vs artifact twin: %s\n", r.what);
            ++failures;
        }
    }

    for (starlight::QType qt : {starlight::QType::Q2G64_F16S, starlight::QType::W8G32_F16S}) {
        const std::uint64_t groups = qt == starlight::QType::W8G32_F16S ? 5120 / 32 : 5120 / 64;
        const starlight::RowSplitPlaneGeometry g = starlight::qtype_rowsplit_plane_geometry(qt);
        if (g.code_bytes_per_group == 0 ||
            3072 * (groups * g.code_bytes_per_group) != (3072 * groups) * g.code_bytes_per_group) {
            std::fprintf(stderr, "FAIL rebase pitch identity\n");
            ++failures;
        }
    }

    bool refused = false;
    try {
        (void)starlight::qtype_rowsplit_plane_geometry(starlight::QType::BF16_CTRL);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused) {
        std::fprintf(stderr, "FAIL non-rowsplit qtype computed instead of refusing\n");
        ++failures;
    }

    if (failures == 0) {
        std::printf("q2_gdn_pair_family battery: all cells green (5 inside, 13 refusals, "
                    "closure at exactly 5 members in 0..16384, 6-format BOTH-plane table == "
                    "kernel law == artifact twin, pitch identities + numeral pins, 7th arm "
                    "unknown-qtype refuses loud)\n");
        return 0;
    }
    std::printf("q2_gdn_pair_family battery: %d FAILURES\n", failures);
    return 1;
}
