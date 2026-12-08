#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace starlight::ops::detail {
int gqa_partial_share_self_test_entry();
int gqa_small_t_bench_entry(int window, int tokens, int splits, int ablate, int reps);
}

int main(int argc, char** argv) {
    if (argc == 7 && std::strcmp(argv[1], "bench") == 0) {
        const int rc = starlight::ops::detail::gqa_small_t_bench_entry(
            std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]),
            std::atoi(argv[6]));
        return rc;
    }
    const int rc = starlight::ops::detail::gqa_partial_share_self_test_entry();
    std::printf("[gqa-share] cell-v3 verdict: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
