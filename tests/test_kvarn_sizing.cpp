#include "starlight/types.h"
#include "runtime/tp2/tp2_budget.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
        return;
    }
    std::cout << "  ok: " << msg << '\n';
}

void test_common_anchors() {
    using starlight::runtime::tp2::Budget;
    using starlight::KvCacheStorage;

    std::cout << "[Common Anchors]\n";
    const std::uint64_t q4_0 = Budget::int4_kv_bytes_per_token();
    check(q4_0 == 9792ULL, "q4_0 anchor must be exactly 9792 B/tok/rank");

    const std::uint64_t nvfp4 = Budget::nvfp4_kv_bytes_per_token();
    check(nvfp4 == 9792ULL, "nvfp4 anchor must match q4_0 at 9792 B/tok/rank");

    const std::uint64_t k4v2 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK4V2, 0, 0);
    check(k4v2 == 8976ULL, "k4v2 provisions exactly 8976 B/tok/rank");

    const std::uint64_t k3v3 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK3V3, 0, 0);
    check(k3v3 == 8976ULL, "k3v3 provisions exactly 8976 B/tok/rank (equal bit sum to k4v2)");
    check(k3v3 == k4v2, "k3v3 footprint identical to k4v2");

    const std::uint64_t k5v4 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK5V4, 0, 0);
    check(k5v4 == 12240ULL, "k5v4 provisions exactly 12240 B/tok/rank");
}

void test_default_arm() {
    using starlight::runtime::tp2::Budget;
    using starlight::KvCacheStorage;

    std::cout << "[Arm 1: Default Environment (FP16 scale tables)]\n";
    check(!Budget::kvarn_k4v4_fp8_on(), "kvarn_k4v4_fp8_on() must be false in default arm");

    const std::uint64_t q4_0 = Budget::int4_kv_bytes_per_token();
    const std::uint64_t k4v2 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK4V2, 0, 0);
    const std::uint64_t k5v4 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK5V4, 0, 0);

    const std::uint64_t k4v4_def = Budget::kvarn_kv_bytes_per_token(4, 4);
    check(k4v4_def == 11152ULL, "k4v4 default fp16 scale provisions 11152 B/tok/rank");

    check(k4v2 < q4_0, "k4v2 < q4_0");
    check(q4_0 < k4v4_def, "q4_0 < k4v4 (default fp16 is larger than q4_0)");
    check(k4v4_def < k5v4, "k4v4 < k5v4");
}

void test_fp8_arm() {
    using starlight::runtime::tp2::Budget;
    using starlight::KvCacheStorage;

    std::cout << "[Arm 2: OPT-IN Environment (STARLIGHT_KVARN_K4V4_FP8=1, 972-B tile)]\n";
    check(Budget::kvarn_k4v4_fp8_on(), "kvarn_k4v4_fp8_on() must be true in fp8 opt-in arm");

    constexpr std::uint64_t kScolKBytes = 256;
    constexpr std::uint64_t kZpKBytes   = 256;
    constexpr std::uint64_t kSrowKBytes = 64;
    constexpr std::uint64_t kScolVBytes = 256;
    constexpr std::uint64_t kZpVBytes   = 64;
    constexpr std::uint64_t kSrowVBytes = 64;
    constexpr std::uint64_t kFp8FieldBytes = kScolKBytes + kZpKBytes + kSrowKBytes +
                                            kScolVBytes + kZpVBytes + kSrowVBytes;
    check(kFp8FieldBytes == 960ULL, "fp8 scale fields sum to exactly 960 bytes per tile");

    constexpr std::uint64_t kGroupExponents = 6 * sizeof(std::uint16_t);
    check(kGroupExponents == 12ULL, "6 group exponents take 12 bytes");

    constexpr std::uint64_t kTileBytes = kFp8FieldBytes + kGroupExponents;
    check(kTileBytes == 972ULL, "k4v4 block-scaled fp8 tile is exactly 972 bytes");

    constexpr std::uint64_t kS2 = 2 * kTileBytes;
    check(kS2 == 1944ULL, "S2 scale table is exactly 1944 bytes (2 x 972)");

    constexpr std::uint64_t kCodesPerPage = static_cast<std::uint64_t>(256 * 64) * (4 + 4) / 8;
    check(kCodesPerPage == 16384ULL, "k4v4 codes per page is 16384 bytes");

    constexpr std::uint64_t kPageBytes = kCodesPerPage + kS2;
    check(kPageBytes == 18328ULL, "k4v4 page_bytes is exactly 18328 bytes");

    const std::uint64_t k4v4_fp8 = Budget::kvarn_kv_bytes_per_token(4, 4);
    check(k4v4_fp8 == 18496ULL * kPageBytes / 34816ULL, "k4v4 bpt formula exact");
    check(k4v4_fp8 == 9736ULL, "k4v4 block-scaled fp8 provisions exactly 9736 B/tok/rank");

    const std::uint64_t q4_0 = Budget::int4_kv_bytes_per_token();
    check(k4v4_fp8 < q4_0, "k4v4 (" + std::to_string(k4v4_fp8) +
                           ") < q4_0 (" + std::to_string(q4_0) + ")");

    const double delta_pct = (static_cast<double>(q4_0) - static_cast<double>(k4v4_fp8)) /
                             static_cast<double>(q4_0) * 100.0;
    check(delta_pct > 0.50 && delta_pct < 0.65,
          "k4v4 is 0.57% under q4_0 (measured: " + std::to_string(delta_pct) + "%)");

    const std::uint64_t k4v2 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK4V2, 0, 0);
    const std::uint64_t k5v4 = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK5V4, 0, 0);
    check(k4v2 < k4v4_fp8, "k4v2 < k4v4_fp8");
    check(k4v4_fp8 < q4_0, "k4v4_fp8 < q4_0");
    check(q4_0 < k5v4, "q4_0 < k5v4");
}

}

int main(int argc, char** argv) {
    std::string mode = "both";
    if (argc > 1) {
        mode = argv[1];
    }

    if (mode == "--arm=default") {
        test_common_anchors();
        test_default_arm();
        return failures == 0 ? 0 : 1;
    }

    if (mode == "--arm=fp8") {
        test_common_anchors();
        test_fp8_arm();
        return failures == 0 ? 0 : 1;
    }

    std::cout << "=== Running KVarN Sizing Test (Both Arms) ===\n";

    pid_t pid1 = fork();
    if (pid1 == 0) {
        unsetenv("STARLIGHT_KVARN_K4V4_FP8");
        test_common_anchors();
        test_default_arm();
        _exit(failures == 0 ? 0 : 1);
    }
    int status1 = 0;
    waitpid(pid1, &status1, 0);
    if (!WIFEXITED(status1) || WEXITSTATUS(status1) != 0) {
        std::cerr << "Default arm failed with code " << WEXITSTATUS(status1) << '\n';
        return 1;
    }

    pid_t pid2 = fork();
    if (pid2 == 0) {
        setenv("STARLIGHT_KVARN_K4V4_FP8", "1", 1);
        test_common_anchors();
        test_fp8_arm();
        _exit(failures == 0 ? 0 : 1);
    }
    int status2 = 0;
    waitpid(pid2, &status2, 0);
    if (!WIFEXITED(status2) || WEXITSTATUS(status2) != 0) {
        std::cerr << "FP8 opt-in arm failed with code " << WEXITSTATUS(status2) << '\n';
        return 1;
    }

    std::cout << "\nALL KVARN SIZING CHECKS PASSED (both arms green, k4v4 < q4_0 proven)\n";
    return 0;
}
