#include "ops/linear/q2/q2_mma_catalog.h"
#include "core/multi_gpu/tp_env.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using starlight::ops::detail::kQ2MmaC128VerifyScheduleName;
using starlight::ops::detail::kQ2MmaC128VerifyMinT;
using starlight::ops::detail::kQ2MmaC16PairMaxT;
using starlight::ops::detail::kQ2MmaC16PairMinT;
using starlight::ops::detail::kQ2MmaC16PairScheduleName;
using namespace starlight::ops::detail;

namespace {
int failures = 0;
void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) ++failures;
}
}

static_assert(q2_mma_c16pair_catalog_is_closed(), "q2 draft closure/band-disjointness");
static_assert(!name_starts_with(kQ2MmaC16PairScheduleName, kQ2MmaPrefillC16NamePrefix),
              "q2 draft/prefill name collision (constexpr)");

int main() {
    std::printf("== [244] q2 three-band door cell (names: draft=%s prefix=%s verify=%s) ==\n",
                kQ2MmaC16PairScheduleName, kQ2MmaPrefillC16NamePrefix, kQ2MmaC128VerifyScheduleName);

    check(q2_mma_c16pair_catalog_is_closed(), "pair-C16 draft catalog closed+band-disjoint");
    check(kQ2MmaC16PairMinT == 4, "knee edge MinT==4 (227-transferred; falsifiable at boot R-0)");
    check(kQ2MmaC16PairMaxT == kQ2MmaC128VerifyMinT && kQ2MmaC128VerifyMinT == 128,
          "coupling law holds: draft MaxT IS the C128 floor (128), one edit moves both");

    check(q2_mma_c16pair_admits(2048, 5120), "c16pair admits 2048@5120 (TP qk half)");
    check(q2_mma_c16pair_admits(3072, 5120),
          "c16pair admits 3072@5120 (row-view IN this band, OUT of c128's — asymmetry asserted, not commented)");
    check(q2_mma_c16pair_admits(6144, 5120), "c16pair admits 6144@5120 (TP vz half)");
    check(!q2_mma_c16pair_admits(4096, 5120),
          "c16pair REFUSES 4096@5120 (single-card full: no T=4 device row, and TP2 verify never feeds it)");
    check(!q2_mma_c16pair_admits(12288, 5120), "c16pair REFUSES 12288@5120 (same law)");
    check(!q2_mma_c16pair_admits(5120, 6144), "c16pair REFUSES the plan-door shapes (k!=5120)");
    check(!q2_mma_c16pair_admits(1024, 5120), "c16pair REFUSES out-of-family n (a row outside is a NEW SHAPE)");

    check(!q2_mma_c16pair_admits_t(2048, 5120, 1), "T=1 stays GEMV territory");
    check(!q2_mma_c16pair_admits_t(2048, 5120, 2), "T=2 stays interim (227-era served WIN there, both tiers)");
    check(!q2_mma_c16pair_admits_t(2048, 5120, 3), "T=3 stays interim");
    check(q2_mma_c16pair_admits_t(2048, 5120, 4), "T=4 admits the draft band (the served verify width at k=3)");
    check(q2_mma_c16pair_admits_t(3072, 5120, 8), "T=8 admits (row-view)");
    check(q2_mma_c16pair_admits_t(6144, 5120, 127), "T=127 admits (last draft row)");
    check(!q2_mma_c16pair_admits_t(6144, 5120, 128), "T=128 REFUSES the draft — floor boundary");
    check(q2_mma_c128_verify_admits_t(6144, 5120, 128), "T=128 ADMITS the C128 (tiling has no gap)");
    check(!q2_mma_c128_verify_admits_t(2048, 5120, 127),
          "ACT-244 FLOOR row: T=127 REFUSES the C128 (pre-244 this slipped through — the 215 door had no floor)");
    check(!q2_mma_c128_verify_admits_t(2048, 5120, 4), "T=4 refuses the C128 (draft band owns it now)");
    check(!q2_mma_c128_verify_admits_t(3072, 5120, 9999),
          "3072 NEVER in the C128 (its catalog rows are {4096,2048,12288,6144}; row-view asymmetry, both axes)");

    bool doubled = false;
    for (int n : {2048, 3072, 6144}) {
        for (int T = 1; T <= 4096; ++T) {
            if (q2_mma_c16pair_admits_t(n, 5120, T) && q2_mma_c128_verify_admits_t(n, 5120, T)) {
                doubled = true;
            }
        }
    }
    check(!doubled, "runtime double-serve sweep 3x4096 clean (one (row,T) -> at most one band)");

    check(q2_mma_c16pair_default_on() == false, "draft switch DEFAULT-OFF constexpr (stays)");
    unsetenv("STARLIGHT_Q2_MMA_C128_VERIFY");
    check(starlight::env_flag("STARLIGHT_Q2_MMA_C128_VERIFY", true), "[260] verify: unset defaults ON (promoted)");
    setenv("STARLIGHT_Q2_MMA_C128_VERIFY", "1", 1);
    check(starlight::env_flag("STARLIGHT_Q2_MMA_C128_VERIFY", true), "[260] verify: =1 opens (explicit, same as default)");
    setenv("STARLIGHT_Q2_MMA_C128_VERIFY", "0", 1);
    check(!starlight::env_flag("STARLIGHT_Q2_MMA_C128_VERIFY", true), "[260] verify: =0 closes (FIXTURE BITES — a default nobody can flip is a dead switch, a fixture nobody re-runs is a dead fixture)");
    unsetenv("STARLIGHT_Q2_MMA_C128_VERIFY");
    check(std::strncmp(kQ2MmaC128VerifyScheduleName, "linear.q2.mma_r64c128", 21) == 0,
          "[260] served verify name keeps the 21-char boot-grep prefix");
    check(std::strstr(kQ2MmaC128VerifyScheduleName, "VERIFY") == nullptr,
          "[260] audit tag retired WITH the door (served rows carry no audit tag)");
    check(!name_starts_with(kQ2MmaC128VerifyScheduleName, kQ2MmaC16PairScheduleName),
          "verify name not shadowed by draft prefix (third direction)");

    std::printf(failures == 0
                    ? "OK Q2_MMA_BAND_DOOR (closed, edges 11/11 incl the FLOOR rows, 3/3 admits, "
                      "4/4 refusals, sweep clean, [260] PROMOTED verify default-ON + fixture bites + "
                      "name-drift both directions, draft default-OFF kept, names 3-way distinct)\n"
                    : "FAIL q2 band door — %d rows dead; the boot must not run on this band\n",
                failures);
    return failures == 0 ? 0 : 1;
}
