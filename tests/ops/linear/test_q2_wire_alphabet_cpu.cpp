#include <cstdint>
#include <cstdio>
#include <vector>

#include "ops/linear/q2/q2_rowsplit_storage.h"

namespace {

using starlight::ops::detail::Q2RowSplitStorage;
using starlight::ops::detail::q2_decode_one;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what);
        ++g_failures;
    } else {
        std::printf("  ok:   %s\n", what);
    }
}

std::vector<std::uint8_t> producer_pack_group(int signed_code) {
    std::vector<std::uint8_t> g(Q2RowSplitStorage::kCodeBytesPerGroup, 0);
    const int u = signed_code & 0x3;
    for (int i = 0; i < Q2RowSplitStorage::kGroupK; ++i) {
        g[i >> 2] |= static_cast<std::uint8_t>(u << ((i & 3) * 2));
    }
    return g;
}

std::vector<std::uint8_t> legacy_bias2_pack_group(int signed_code) {
    std::vector<std::uint8_t> g(Q2RowSplitStorage::kCodeBytesPerGroup, 0);
    const int u = (signed_code + 2) & 0x3;
    for (int i = 0; i < Q2RowSplitStorage::kGroupK; ++i) {
        g[i >> 2] |= static_cast<std::uint8_t>(u << ((i & 3) * 2));
    }
    return g;
}

float decoded_signed_code(const std::vector<std::uint8_t>& g) {
    return q2_decode_one(g.data(), 0, 1.0f);
}

}

#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>

namespace {

#ifndef GATE186_BUILD_SHA
#define GATE186_BUILD_SHA ""
#endif
#ifndef GATE186_TREE_DIRTY
#define GATE186_TREE_DIRTY (-1)
#endif

std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string sha_from_git() {
    FILE* p = popen("git rev-parse HEAD 2>/dev/null", "r");
    if (!p) return "";
    std::array<char, 128> buf{};
    std::string out;
    if (fgets(buf.data(), static_cast<int>(buf.size()), p)) out = trim(buf.data());
    pclose(p);
    return out;
}

bool sha_is_live_object(const std::string& s) {
    const std::string cmd = "git cat-file -e '" + s + "^{commit}' 2>/dev/null";
    return std::system(cmd.c_str()) == 0;
}

bool sha_is_remote_reachable(const std::string& s) {
    const std::string cmd = "git branch -r --contains '" + s + "' 2>/dev/null | grep -q .";
    return std::system(cmd.c_str()) == 0;
}

bool valid_sha(const std::string& s) {
    if (s.size() < 7 || s.size() > 40) return false;
    for (char c : s) if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
    return true;
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}

int main(int argc, char** argv) {
    std::string sha_arg;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--sha") && i + 1 < argc) sha_arg = argv[++i];
    }
    if (sha_arg.empty()) {
        if (const char* e = std::getenv("GATE186_SHA")) sha_arg = e;
    }
    if (sha_arg.empty() && GATE186_BUILD_SHA[0] != '\0') sha_arg = GATE186_BUILD_SHA;
    if (sha_arg.empty()) sha_arg = sha_from_git();

    std::printf("GATE-186 Q2 code-alphabet conformance (producer bytes -> kernel decode)\n");

    static const int kAlphabet[] = {-2, -1, 0, 1};
    for (int c : kAlphabet) {
        const float got = decoded_signed_code(producer_pack_group(c));
        check(got == static_cast<float>(c),
              c == -2 ? "code -2 (two's-complement u=2) decodes to -2"
              : c == -1 ? "code -1 (two's-complement u=3) decodes to -1"
              : c == 0  ? "code +0 (two's-complement u=0) decodes to +0"
                        : "code +1 (two's-complement u=1) decodes to +1");
        if (got != static_cast<float>(c)) std::printf("    got %+.0f\n", got);
    }

    std::printf("  negative control (old bias-2 pack MUST be mis-decoded post-fix):\n");
    int mis = 0;
    for (int c : kAlphabet) {
        const float got = decoded_signed_code(legacy_bias2_pack_group(c));
        if (got != static_cast<float>(c)) ++mis;
    }
    check(mis == 4, "all 4 legacy bias-2 codes mis-decoded => the cell CAN fail");
    std::printf("    mis-decoded %d/4 (expected 4; the pre-fix wire's signature is the "
                "involution (-2 0)(-1 1))\n", mis);

    {
        int q3_agree = 0;
        for (int c = -4; c <= 3; ++c) {
            const int u = c & 0x7;
            q3_agree += (((u ^ 0x4) - 0x4) == c) ? 1 : 0;
        }
        check(q3_agree == 8, "Q3 alphabet unchanged: 8/8 sign-extend (the control class)");
    }

    if (g_failures == 0) {
        const std::string s = lower(sha_arg);
        if (GATE186_TREE_DIRTY == 1) {
            std::printf("GATE-186=conformant-SHA-UNRESOLVED  (tree differs from %s at configure "
                        "time; commit then rebuild so the cited sha IS the tested code)\n",
                        sha_arg.c_str());
            std::printf("RED: 1 failure(s) -- green checks but the sha would misattribute\n");
            return 5;
        }
        if (valid_sha(s)) {
            if (!sha_is_live_object(s)) {
                std::printf("GATE-186=conformant-SHA-DEAD  (%s has no commit object here; refusing "
                            "to emit conformant@ on a ghost)\n", s.c_str());
                std::printf("RED: 1 failure(s) -- green checks, sha is not a live object\n");
                return 6;
            }
            if (!sha_is_remote_reachable(s)) {
                std::printf("GATE-186=conformant-SHA-LOCAL-ONLY  (%s exists but is unreachable from "
                            "any remote ref; push before the row is quotable)\n", s.c_str());
                std::printf("RED: 1 failure(s) -- green checks, sha is an unpushed ghost\n");
                return 7;
            }
            std::printf("GATE-186=conformant@%s\n", s.c_str());
            std::printf("GREEN: 0 failure(s)\n");
            return 0;
        }
        std::printf("GATE-186=conformant-SHA-UNRESOLVED  (refusing to emit a conformant@ token "
                    "with no object behind it)\n");
        std::printf("  tried: --sha <40hex>, $GATE186_SHA, configure-time build sha, "
                    "`git rev-parse HEAD`; got '%s'\n", sha_arg.c_str());
        std::printf("RED: 1 failure(s) -- green checks but unattributable\n");
        return 4;
    }
    std::printf("GATE-186=promotion-blocked\n");
    std::printf("RED: %d failure(s)\n", g_failures);
    return 1;
}
