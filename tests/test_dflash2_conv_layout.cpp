#include "ops/dflash2/dflash2_conv_layout.h"

#include <cstdio>
#include <vector>

using starlight::ops::dflash2::dflash2_conv_base_container_index;
using starlight::ops::dflash2::dflash2_conv_base_kernel_index;
using starlight::ops::dflash2::dflash2_transpose_conv_base;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) { ++failures; }
}

}

int main() {
    constexpr int C = 8, K = 2, S = 2;

    int disagreements = 0;
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
            for (int s = 0; s < S; ++s) {
                if (dflash2_conv_base_container_index(c, k, s, C, K) !=
                    dflash2_conv_base_kernel_index(c, k, s, K, S)) { ++disagreements; }
            }
        }
    }
    check(disagreements > 0, "container and kernel index maps DIFFER (the test is not "
                             "comparing an expression with itself)");

    std::vector<std::uint16_t> src(static_cast<std::size_t>(C) * K * S),
                               dst(static_cast<std::size_t>(C) * K * S);
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
            for (int s = 0; s < S; ++s) {
                src[dflash2_conv_base_container_index(c, k, s, C, K)] =
                    static_cast<std::uint16_t>(100 * c + 10 * k + s);
            }
        }
    }
    dflash2_transpose_conv_base(src.data(), dst.data(), C, K, S);
    bool semantic = true;
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
            for (int s = 0; s < S; ++s) {
                if (dst[dflash2_conv_base_kernel_index(c, k, s, K, S)] !=
                    static_cast<std::uint16_t>(100 * c + 10 * k + s)) { semantic = false; }
            }
        }
    }
    check(semantic, "after the transpose, dst[c*K*S + k*S + s] == 100c + 10k + s "
                    "(the kernel's own reading of the semantic triple)");

    check(dflash2_conv_base_container_index(1, 0, 0, C, K) == 1 &&
              dflash2_conv_base_kernel_index(0, 0, 1, K, S) == 1 &&
              src[1] == 100 && dst[1] == 1,
          "flat index 1 = (c=1,k=0,s=0) to the container (100) and "
          "(c=0,k=0,s=1) to the kernel (1) — the orders differ at the second byte");
    bool first_diff_at_1 = false;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (src[i] != dst[i]) { first_diff_at_1 = (i == 1); break; }
    }
    check(first_diff_at_1, "the FIRST byte where container and kernel order differ is "
                           "flat index 1 (100 vs 1) — an un-transposed bind cannot "
                           "pass by luck");

    bool same_multiset = true;
    {
        std::vector<std::uint16_t> a = src, b = dst;
        for (std::size_t i = 1; i < a.size(); ++i) {
            for (std::size_t j = i; j > 0 && a[j - 1] > a[j]; --j) {
                std::swap(a[j - 1], a[j]);
            }
        }
        for (std::size_t i = 1; i < b.size(); ++i) {
            for (std::size_t j = i; j > 0 && b[j - 1] > b[j]; --j) {
                std::swap(b[j - 1], b[j]);
            }
        }
        same_multiset = (a == b);
    }
    check(same_multiset, "the transpose is a BIJECTION (same multiset in and out — no "
                         "dropped or duplicated element)");

    std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return failures == 0 ? 0 : 1;
}
