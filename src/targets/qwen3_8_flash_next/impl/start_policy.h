#pragma once

#include <algorithm>
#include <cstddef>

namespace starlight::flash_next::start_policy {

#if defined(STARLIGHT_FN_GFX1100)
inline constexpr bool kDesktopGpu = true;
#else
inline constexpr bool kDesktopGpu = false;
#endif

inline constexpr int kDesktopOpenMiB = 1024;
inline constexpr int kDesktopMarginMiB = 512;
inline constexpr int kDesktopMinLeaveMiB = kDesktopOpenMiB + kDesktopMarginMiB;

constexpr int default_reserve_mib(bool desktop_gpu, int other_default) {
#if defined(STARLIGHT_START_POLICY_MUTANT_MARGIN_IN_DEFAULT)
    return desktop_gpu ? kDesktopMinLeaveMiB : other_default;
#else
    return desktop_gpu ? kDesktopOpenMiB : other_default;
#endif
}

constexpr int clamp_reserve_mib(int reserve_mib, bool desktop_gpu) {
    return desktop_gpu ? std::max(reserve_mib, kDesktopOpenMiB) : reserve_mib;
}

constexpr std::size_t cache_leave_bytes(int reserve_mib, bool desktop_gpu) {
    return desktop_gpu ? static_cast<std::size_t>(std::max(clamp_reserve_mib(reserve_mib, true) + kDesktopMarginMiB, kDesktopMinLeaveMiB)) << 20
                       : static_cast<std::size_t>(reserve_mib) << 20;
}

constexpr bool queue_prime_enabled(const char* env, bool desktop_gpu) {
#if defined(STARLIGHT_START_POLICY_MUTANT_PRIME_ENV_IGNORED)
    (void)env;
    return !desktop_gpu;
#else
    if (env && env[0] == '0') return false;
    if (env && env[0] == '1') return true;
    return !desktop_gpu;
#endif
}

constexpr bool selftest_enabled(const char* env, bool desktop_gpu) {
#if defined(STARLIGHT_START_POLICY_MUTANT_SELFTEST_ENV_IGNORED)
    (void)env;
    return desktop_gpu;
#else
    if (env && env[0] == '0') return false;
    if (env && env[0] == '1') return true;
    return desktop_gpu;
#endif
}

inline constexpr int kSelftestDefaultAttempts = 5;

constexpr int selftest_max_attempts(const char* env) {
    if (env && env[0] >= '1' && env[0] <= '9' && env[1] == '\0') return env[0] - '0';
    return kSelftestDefaultAttempts;
}

constexpr int selftest_attempt(const char* env) {
    if (env && env[0] >= '1' && env[0] <= '9' && env[1] == '\0') return env[0] - '0';
    return 1;
}

constexpr bool selftest_restart_allowed(int attempt, int max_attempts) {
#if defined(STARLIGHT_START_POLICY_MUTANT_SELFTEST_UNBOUNDED)
    (void)attempt; (void)max_attempts;
    return true;
#elif defined(STARLIGHT_START_POLICY_MUTANT_SELFTEST_OFF_BY_ONE)
    return attempt <= max_attempts;
#else
    return attempt < max_attempts;
#endif
}

constexpr bool scratch_prewarm_enabled(const char* env, bool desktop_gpu) {
#if defined(STARLIGHT_START_POLICY_MUTANT_PREWARM_ENV_IGNORED)
    (void)env;
    return desktop_gpu;
#else
    if (env && env[0] == '0') return false;
    if (env && env[0] == '1') return true;
    return desktop_gpu;
#endif
}

#if defined(STARLIGHT_START_POLICY_MUTANT_PREWARM_TOO_SMALL)
inline constexpr int kPrewarmPrivateBytes = 1024;
#elif defined(STARLIGHT_START_POLICY_MUTANT_PREWARM_TOO_BIG)
inline constexpr int kPrewarmPrivateBytes = 2048;
#else
inline constexpr int kPrewarmPrivateBytes = 1280;
#endif
inline constexpr int kPrewarmCompilerSlackBytes = 64;
inline constexpr int kEngineLargestPrivateBytes = 1040;
inline constexpr long kScratchWavesPerWindow = 3072;
inline constexpr long kScratchSingleLimitBytes = 140L * 1024 * 1024;

}
