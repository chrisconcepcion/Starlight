#include "start_policy.h"

#include <cstddef>
#include <cstdio>

using namespace starlight::flash_next::start_policy;

namespace {
int g_ran = 0, g_failed = 0;

void check(const char* name, bool ok) {
    ++g_ran;
    if (!ok) ++g_failed;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
}

constexpr std::size_t mib(std::size_t n) { return n << 20; }

std::size_t leave_bytes(int reserve_mib, bool desktop) { return cache_leave_bytes(clamp_reserve_mib(reserve_mib, desktop), desktop); }
}

int main() {
#if defined(STARLIGHT_FN_GFX1100)
    check("build_is_a_desktop_build_when_gfx1100_is_defined", kDesktopGpu);
#else
    check("build_is_not_a_desktop_build_without_gfx1100", !kDesktopGpu);
#endif

    const std::size_t launcher_env = leave_bytes(1024, true);
    const std::size_t flag_1024 = leave_bytes(1024, true);
    const std::size_t bare = leave_bytes(default_reserve_mib(true, 192), true);
    check("desktop_default_reserve_is_the_one_gib_without_the_margin", default_reserve_mib(true, 192) == kDesktopOpenMiB);
    check("desktop_bare_start_leaves_the_same_bytes_as_the_launcher_env_start", bare == launcher_env);
    check("desktop_flag_start_leaves_the_same_bytes_as_the_launcher_env_start", flag_1024 == launcher_env);
    check("desktop_start_leaves_1536_mib_open", launcher_env == mib(1536) && bare == mib(1536));
    for (int r : {-5, 0, 1, 192, 512, 1023}) {
        char name[96];
        std::snprintf(name, sizeof name, "desktop_reserve_%d_is_raised_to_one_gib_and_leaves_1536_mib", r);
        check(name, clamp_reserve_mib(r, true) == kDesktopOpenMiB && leave_bytes(r, true) == mib(1536) && cache_leave_bytes(r, true) == mib(1536));
    }
    check("desktop_larger_reserve_keeps_the_margin_on_top_once", leave_bytes(2048, true) == mib(2048 + 512) && leave_bytes(1536, true) == mib(1536 + 512));
    check("desktop_leave_never_below_the_floor", leave_bytes(1024, true) >= mib(kDesktopMinLeaveMiB));

    check("other_defaults_are_the_builds_own", default_reserve_mib(false, 192) == 192 && default_reserve_mib(false, 128) == 128);
    check("other_clamp_keeps_the_value", clamp_reserve_mib(0, false) == 0 && clamp_reserve_mib(64, false) == 64 && clamp_reserve_mib(4096, false) == 4096);
    check("other_leave_is_the_reserve_in_bytes", leave_bytes(192, false) == mib(192) && leave_bytes(128, false) == mib(128) && leave_bytes(0, false) == 0);

    check("desktop_prime_unset_is_off", !queue_prime_enabled(nullptr, true));
    check("desktop_prime_empty_is_off", !queue_prime_enabled("", true));
    check("desktop_prime_0_is_off", !queue_prime_enabled("0", true));
    check("desktop_prime_1_turns_the_ballast_on", queue_prime_enabled("1", true));
    check("desktop_prime_typo_is_off", !queue_prime_enabled("x", true));
    check("other_prime_unset_is_on", queue_prime_enabled(nullptr, false));
    check("other_prime_empty_is_on", queue_prime_enabled("", false));
    check("other_prime_0_turns_the_ballast_off", !queue_prime_enabled("0", false));
    check("other_prime_1_is_on", queue_prime_enabled("1", false));
    check("other_prime_typo_is_on", queue_prime_enabled("x", false));

    std::printf("start_policy_test: %d checks, %d failed\n", g_ran, g_failed);
    return g_failed == 0 ? 0 : 1;
}
