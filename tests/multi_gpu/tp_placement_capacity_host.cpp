#include "artifact/reader.h"
#include "runtime/tp2/tp2_budget.h"
#include "targets/qwen3_6_27b/impl/load/tp_load.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>

namespace {

constexpr std::uint64_t kQ3MeasuredArenaReserveBytes = 7447410688ULL;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

}

int main() {
    namespace fs = std::filesystem;
    const fs::path candidates[] = {
        "/home/alice/ninfer/worktrees//artifacts/qwen3_8_27b_q3.ninfer",
        "/media/alice/models/qwen3_8_27b_q3.ninfer",
    };
    const fs::path* found = nullptr;
    for (const auto& c : candidates) {
        if (fs::exists(c)) { found = &c; break; }
    }
    if (found == nullptr) {
        std::printf("SKIP: no Q3 artifact on this machine\n");
        return 77;
    }

    using namespace starlight;
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what);
        if (!ok) ++failures;
    };

    artifact::Reader reader(*found);
    const std::uint64_t cap =
        targets::qwen3_6_27b::detail::tp_place_capacity(reader, 2, false);
    check(cap == kQ3MeasuredArenaReserveBytes,
          "tp_place_capacity == measured DeviceArena.reserve bytes (7447410688)");

    runtime::tp2::Budget legacy;
    runtime::tp2::Budget measured = legacy;
    measured.static_weights_bytes = cap;
    const std::uint64_t clean_free = 15514 * kMiB;
    const std::uint64_t fit_legacy   = legacy.max_context_fitting(clean_free, 0);
    const std::uint64_t fit_measured = measured.max_context_fitting(clean_free, 0);
    check(fit_measured > fit_legacy,
          "measured basis proposes strictly more than legacy constant at equal free");
    std::printf("  (legacy fit=%llu, measured fit=%llu tokens)\n",
                static_cast<unsigned long long>(fit_legacy),
                static_cast<unsigned long long>(fit_measured));

    const std::uint64_t dirty_free = 6423 * kMiB;
    check(measured.max_context_fitting(dirty_free, 0) == 0,
          "stale-residue card (6423 MiB) still refuses — live-compare honored");

    const std::string tally = artifact::format_tally(reader.objects());
    check(tally.find("Q3G64_F16S=129") != std::string::npos,
          "format_tally contains Q3G64_F16S=129 (single-card string parity anchor)");
    check(tally.find("Q2G64_F16S") == std::string::npos,
          "format_tally contains NO Q2 (served-tier law visible in the manifest bytes)");
    check(reader.identity().weights_id == "groupwise-q3",
          "manifest weights_id is the real 'groupwise-q3' (what TP2 must now report)");

    if (failures == 0) { std::printf("OK TP2_PLACEMENT_CAPACITY_HOST\n"); return 0; }
    std::printf("FAIL TP2_PLACEMENT_CAPACITY_HOST (%d)\n", failures);
    return 1;
}
