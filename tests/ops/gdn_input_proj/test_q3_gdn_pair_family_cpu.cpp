#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"
#include "ops/gdn_input_proj/q3/q3_gdn_input_kernels.h"

#include <cstdio>

namespace {

using starlight::ops::detail::q2_gdn_pair_family_nk;
using starlight::ops::detail::q3_gdn_pair_family_nk;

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
    check(q3_gdn_pair_family_nk(4096, 5120), true, "query_key full (wrapper)");
    check(q3_gdn_pair_family_nk(2048, 5120), true, "query_key TP2 fused");
    check(q3_gdn_pair_family_nk(12288, 5120), true, "value_z full (wrapper)");
    check(q3_gdn_pair_family_nk(6144, 5120), true, "value_z TP2 fused");
    check(q3_gdn_pair_family_nk(3072, 5120), true, "value_z v/z row-view (verify)");

    check(q3_gdn_pair_family_nk(1024, 5120), false, "q/k sub-view never served");
    check(q3_gdn_pair_family_nk(5120, 5120), false, "other roles' row count");
    check(q3_gdn_pair_family_nk(3584, 5120), false, "attention qk");
    check(q3_gdn_pair_family_nk(3071, 5120), false, "adjacent below 3072");
    check(q3_gdn_pair_family_nk(3073, 5120), false, "adjacent above 3072");
    check(q3_gdn_pair_family_nk(3072, 3072), false, "K-AXIS CONFUSION cell");
    check(q3_gdn_pair_family_nk(5120, 3072), false, "gdn/output RowK half (linear_add door)");
    check(q3_gdn_pair_family_nk(4096, 5119), false, "adjacent k below");
    check(q3_gdn_pair_family_nk(4096, 5121), false, "adjacent k above");
    check(q3_gdn_pair_family_nk(0, 5120), false, "degenerate");

    int members = 0;
    for (std::int32_t n = 0; n <= 16384; ++n) {
        if (q3_gdn_pair_family_nk(n, 5120)) { ++members; }
    }
    if (members != 5) {
        std::fprintf(stderr, "FAIL closed q3 set: %d members, expected 5\n", members);
        ++failures;
    }

    for (std::int32_t n = 0; n <= 16384; ++n) {
        for (std::int32_t k : {5120, 3072, 6144}) {
            if (q2_gdn_pair_family_nk(n, k) != q3_gdn_pair_family_nk(n, k)) {
                std::fprintf(stderr, "FAIL cross-width drift at (%d,%d)\n", n, k);
                ++failures;
                break;
            }
        }
    }

    if (failures == 0) {
        std::printf("q3_gdn_pair_family battery: all cells green (5 inside, 10 refusals, "
                    "closure at 5, cross-width equality vs q2 over 16385x3 sweep)\n");
        return 0;
    }
    std::printf("q3_gdn_pair_family battery: %d FAILURES\n", failures);
    return 1;
}
