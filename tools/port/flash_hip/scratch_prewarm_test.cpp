#include "start_policy.h"

#include <cstdio>

namespace sp = starlight::flash_next::start_policy;

namespace {
int g_ran = 0, g_failed = 0;

void check(const char* name, bool ok) {
    ++g_ran;
    if (!ok) ++g_failed;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    std::fflush(stdout);
}

constexpr long window_bytes(long bytes_per_thread) {
    const long per_wave = (bytes_per_thread * 32 + 255) / 256 * 256;
    return per_wave * sp::kScratchWavesPerWindow;
}
}

int main() {
    check("desktop_prewarm_unset_is_on", sp::scratch_prewarm_enabled(nullptr, true));
    check("desktop_prewarm_empty_is_on", sp::scratch_prewarm_enabled("", true));
    check("desktop_prewarm_0_turns_it_off", !sp::scratch_prewarm_enabled("0", true));
    check("desktop_prewarm_1_is_on", sp::scratch_prewarm_enabled("1", true));
    check("desktop_prewarm_typo_is_on", sp::scratch_prewarm_enabled("x", true));
    check("other_prewarm_unset_is_off", !sp::scratch_prewarm_enabled(nullptr, false));
    check("other_prewarm_empty_is_off", !sp::scratch_prewarm_enabled("", false));
    check("other_prewarm_0_is_off", !sp::scratch_prewarm_enabled("0", false));
    check("other_prewarm_1_turns_it_on", sp::scratch_prewarm_enabled("1", false));
    check("other_prewarm_typo_is_off", !sp::scratch_prewarm_enabled("x", false));

    check("window_math_matches_the_two_measured_windows", window_bytes(36) == 3932160 && window_bytes(228) == 22806528);
    check("prewarm_kernel_asks_for_more_than_the_largest_engine_kernel", sp::kPrewarmPrivateBytes > sp::kEngineLargestPrivateBytes);
    check("prewarm_window_is_bigger_than_the_largest_engine_window", window_bytes(sp::kPrewarmPrivateBytes) > window_bytes(sp::kEngineLargestPrivateBytes));
    check("prewarm_window_is_under_the_single_allocation_limit", window_bytes(sp::kPrewarmPrivateBytes) <= sp::kScratchSingleLimitBytes);
    check("prewarm_window_with_the_compilers_own_bytes_is_under_the_limit_too", window_bytes(sp::kPrewarmPrivateBytes + sp::kPrewarmCompilerSlackBytes) <= sp::kScratchSingleLimitBytes);
    check("the_largest_engine_kernel_is_under_the_single_allocation_limit_too", window_bytes(sp::kEngineLargestPrivateBytes) <= sp::kScratchSingleLimitBytes);
    check("prewarm_bytes_are_a_whole_number_of_words", sp::kPrewarmPrivateBytes % 4 == 0 && sp::kPrewarmPrivateBytes >= 4);
    check("the_biggest_allowed_size_is_1488_bytes_a_thread", window_bytes(1488) <= sp::kScratchSingleLimitBytes && window_bytes(1489) > sp::kScratchSingleLimitBytes);

    std::printf("scratch_prewarm_test: %d checks, %d failed\n", g_ran, g_failed);
    std::fflush(stdout);
    return g_failed == 0 ? 0 : 1;
}
