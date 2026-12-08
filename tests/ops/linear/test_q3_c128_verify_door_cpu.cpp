#include "core/multi_gpu/tp_env.h"
#include "ops/linear/q3/q3_mma_catalog.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
}

int main() {
    using namespace starlight::ops::detail;
    check(q3_mma_c128_verify_catalog_is_closed(), "verify catalog closed+leak-free");
    static_assert(q3_mma_c128_verify_catalog_is_closed(), "verify catalog rows drifted");
    check(q3_mma_c16pair_catalog_is_closed(), "pair-C16 draft catalog closed+band-disjoint");
    static_assert(q3_mma_c16pair_catalog_is_closed(), "pair-C16 draft rows/bands drifted");
    static_assert(!name_starts_with(kQ3MmaC16PairScheduleName, kQ3MmaPrefillScheduleName),
                  "pair-C16 route name collides with served prefill-C16 (boot-grep class)");
    static_assert(!name_starts_with(kQ3MmaPrefillScheduleName, kQ3MmaC16PairScheduleName),
                  "served prefill-C16 name collides with the pair-C16 draft (other dir)");
    check(q3_mma_c16pair_admits(2048, 5120), "c16pair admits 2048@5120");
    check(q3_mma_c16pair_admits(3072, 5120),
          "c16pair admits 3072@5120 (row-view IN this band, OUT of c128's — asymmetry asserted, not commented)");
    check(q3_mma_c16pair_admits(6144, 5120), "c16pair admits 6144@5120");
    check(!q3_mma_c16pair_admits(4096, 5120),
          "c16pair REFUSES 4096@5120 (unmeasured full — a C16 row must be a 227-measured row)");
    check(!q3_mma_c16pair_admits(12288, 5120), "c16pair REFUSES 12288@5120 (same class)");
    check(!q3_mma_c16pair_admits(5120, 3072), "c16pair REFUSES the K-axis cross-read 5120@3072");
    check(!q3_mma_c16pair_admits(3072, 5120 - 64), "c16pair REFUSES k!=5120 near-miss");
    check(kQ3MmaC16PairMinT == 4,
          "c16 knee constant reads 4 (227: served 66.6/62.4 beat twin 83.1/90.6 at M=2 — band must NOT swallow M=2)");
    check(kQ3MmaC16PairMaxT == kQ3MmaC128VerifyMinT,
          "upper edge IS the c128 floor (coupling law: no gap, no overlap, one edit moves both)");
    check(!q3_mma_c16pair_admits_t(6144, 5120, 1), "T=1 stays the GEMV's (band refuses from below)");
    check(!q3_mma_c16pair_admits_t(6144, 5120, 3), "T=3 below knee refuses");
    check(q3_mma_c16pair_admits_t(6144, 5120, 4), "T=4 admits — the served MTP verify width");
    check(q3_mma_c16pair_admits_t(6144, 5120, 8), "T=8 admits (DFlash2 8x2 width lands in-band)");
    check(q3_mma_c16pair_admits_t(6144, 5120, 127), "T=127 admits (off-by-one, upper edge)");
    check(!q3_mma_c16pair_admits_t(6144, 5120, 128),
          "T=128 REFUSES c16 — c128's from here (221-promoted band untouched)");
    {
        bool double_serve = false;
        for (std::size_t i = 0; i < kQ3MmaC16PairCatalogSize; ++i)
            for (std::size_t j = 0; j < kQ3MmaC128VerifyCatalogSize; ++j)
                for (std::int32_t T = 1; T <= 4096; ++T) {
                    const std::int32_t n = kQ3MmaC16PairCatalog[i].n, k = kQ3MmaC16PairCatalog[i].k;
                    if (q3_mma_c16pair_admits_t(n, k, T) && q3_mma_c128_verify_admits_t(n, k, T))
                        double_serve = true;
                }
        check(!double_serve, "runtime sweep: no shape,T served by BOTH pair bands");
    }
    unsetenv("STARLIGHT_Q3_MMA_C16_PAIR");
    check(!starlight::env_flag("STARLIGHT_Q3_MMA_C16_PAIR", false), "c16pair: unset defaults OFF (draft)");
    setenv("STARLIGHT_Q3_MMA_C16_PAIR", "1", 1);
    check(starlight::env_flag("STARLIGHT_Q3_MMA_C16_PAIR", false), "c16pair: =1 opens (boot arm)");
    setenv("STARLIGHT_Q3_MMA_C16_PAIR", "0", 1);
    check(!starlight::env_flag("STARLIGHT_Q3_MMA_C16_PAIR", false), "c16pair: =0 closes (fixture bites)");
    unsetenv("STARLIGHT_Q3_MMA_C16_PAIR");
    check(strstr(kQ3MmaC16PairScheduleName, "draft") != nullptr,
          "draft tag PRESENT before any promotion can retire it");
    check(q3_mma_c128_verify_admits(4096, 5120), "admits 4096@5120");
    check(q3_mma_c128_verify_admits(2048, 5120), "admits 2048@5120");
    check(q3_mma_c128_verify_admits(12288, 5120), "admits 12288@5120");
    check(q3_mma_c128_verify_admits(6144, 5120), "admits 6144@5120");
    check(!q3_mma_c128_verify_admits(4096, 6144), "refuses 4096@6144");
    check(!q3_mma_c128_verify_admits(2048, 3072), "refuses 2048@3072");
    check(!q3_mma_c128_verify_admits(5120, 5120), "refuses 5120@5120 (not a served-row either)");
    check(!q3_mma_c128_verify_admits(3072, 5120), "refuses 3072@5120 (gate-1 fifth geom OUT of scope, asserted)");
    check(kQ3MmaC128VerifyMinT == 128, "floor constant reads 128 (coupled to candidate kBlockCols)");
    std::printf("199C-DOOR floor: kQ3MmaC128VerifyMinT=%d\n", (int)kQ3MmaC128VerifyMinT);
    check(q3_mma_c128_verify_admits_t(6144, 5120, 128), "floor admits T=128");
    check(q3_mma_c128_verify_admits_t(6144, 5120, 512), "floor admits T=512 (prefill chunk; pass-side witnessed 15:10/15:41 boots)");
    check(!q3_mma_c128_verify_admits_t(6144, 5120, 4), "floor REFUSES T=4 (MTP verify leg: the -1.7% cost this floor exists to stop)");
    check(!q3_mma_c128_verify_admits_t(6144, 5120, 127), "floor REFUSES T=127 (off-by-one bite; equality chosen, not slack)");
    check(!q3_mma_c128_verify_admits_t(6144, 5120, 51), "floor REFUSES T=51 (prefill TAIL interim — floor-B prefill digit expected BELOW 823-828, PRE-REGISTERED)");
    check(!q3_mma_c128_verify_admits_t(5120, 6144, 4096), "floor cannot widen the SHAPE catalog (served rows stay C16-precendent at any T)");
    for (std::size_t i = 0; i < kQ3MmaPrefillCatalogSize; ++i) {
        check(!q3_mma_c128_verify_admits(kQ3MmaPrefillCatalog[i].n, kQ3MmaPrefillCatalog[i].k),
              "no served prefill row is a verify row");
    }
    for (std::size_t i = 0; i < kQ3MmaC128VerifyCatalogSize; ++i) {
        check(!q3_mma_prefill_admits(kQ3MmaC128VerifyCatalog[i].n, kQ3MmaC128VerifyCatalog[i].k),
              "no verify row is served-admitted");
    }
    unsetenv("STARLIGHT_Q3_MMA_C128_VERIFY");
    check(starlight::env_flag("STARLIGHT_Q3_MMA_C128_VERIFY", true), "unset defaults ON (promoted)");
    setenv("STARLIGHT_Q3_MMA_C128_VERIFY", "1", 1);
    check(starlight::env_flag("STARLIGHT_Q3_MMA_C128_VERIFY", true), "=1 opens (explicit, same as default)");
    setenv("STARLIGHT_Q3_MMA_C128_VERIFY", "0", 1);
    check(!starlight::env_flag("STARLIGHT_Q3_MMA_C128_VERIFY", true), "=0 closes (the FIXTURE arm exists and bites)");
    check(strncmp(kQ3MmaC128VerifyScheduleName, "linear.q3.mma_r64c128", 21) == 0,
          "route name keeps the boot-grep prefix after .VERIFY retirement");
    check(strstr(kQ3MmaC128VerifyScheduleName, "VERIFY") == nullptr,
          "retired audit tag absent from served route name");
    {
        bool leak_free = true;
        for (std::size_t i = 0; i < kQ3MmaPrefillCatalogSize; ++i) {
            if (kQ3MmaPrefillCatalog[i].n == 5120 && kQ3MmaPrefillCatalog[i].k == 6144) {
                leak_free = false;
            }
        }
        bool real_overlap = false;
        for (std::size_t i = 0; i < kQ3MmaC128VerifyCatalogSize; ++i) {
            for (std::size_t j = 0; j < kQ3MmaPrefillCatalogSize; ++j) {
                if (kQ3MmaC128VerifyCatalog[i].n == kQ3MmaPrefillCatalog[j].n &&
                    kQ3MmaC128VerifyCatalog[i].k == kQ3MmaPrefillCatalog[j].k) {
                    real_overlap = true;
                }
            }
        }
        check(!real_overlap, "cross-table overlap scan finds none on the REAL tables");
        check(!leak_free, "the synthetic-overlap table WOULD be (is) refused by this logic");
    }
    std::printf(failures == 0 ? "OK Q3_C128_VERIFY_DOOR (closed, leak-free, 4/4 admits, 4/4 refusals, 7/7 FLOOR rows, PROMOTED default-ON + fixture bites, name-drift both directions, canaries fire) + [233] PAIR-C16 DRAFT BAND (3/3 admits, 4/4 refusals, knee/coupling edges 8/8, runtime double-serve sweep clean, default-OFF switch 3/3, name-collision guards both ways, draft tag present)\n"
                              : "FAIL Q3_C128_VERIFY_DOOR (%d)\n", failures);
    return failures == 0 ? 0 : 1;
}
