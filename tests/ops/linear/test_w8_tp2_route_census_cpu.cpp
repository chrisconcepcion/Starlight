#include "ops/linear/w8/w8_dispatch.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

using starlight::ops::detail::launch_w8_mma_r64_c128;
using starlight::ops::detail::launch_w8_simt_r8_c4;
using starlight::ops::detail::launch_w8_small_t;
using starlight::ops::detail::select_w8_a16_launch;
using starlight::ops::detail::W8Launch;

constexpr std::int32_t kHidden        = 5120;
constexpr std::int32_t kQkvRows       = 14336;
constexpr std::int32_t kGateUpRows    = 34816;
constexpr std::int32_t kOutProjK      = 6144;
constexpr std::int32_t kDownK         = 17408;
constexpr std::int32_t kVocabRows     = 248320;
constexpr std::int32_t kDraftVocabRow = 40960;

int g_cases    = 0;
int g_failures = 0;

const char* route_name(W8Launch l) {
    if (l == launch_w8_small_t) { return "small_t"; }
    if (l == launch_w8_simt_r8_c4) { return "simt_r8_c4"; }
    if (l == launch_w8_mma_r64_c128) { return "mma_r64_c128"; }
    return "other(simt_r8_c8 / mma / splitk ...)";
}

void expect_route(const char* what, int world, std::int32_t n, std::int32_t k, std::int32_t t, W8Launch want) {
    ++g_cases;
    W8Launch got = nullptr;
    try {
        got = select_w8_a16_launch(n, k, t);
    } catch (const std::exception& e) {
        std::printf("FAIL  %-10s world=%d n=%d k=%d T=%d: dispatch threw: %s\n", what, world, n, k, t, e.what());
        ++g_failures;
        return;
    }
    if (got != want) {
        ++g_failures;
        std::printf("FAIL  %-10s world=%d n=%d k=%d T=%2d: routed to %s, want %s\n", what, world, n, k, t,
                    route_name(got), route_name(want));
    }
}

}

int main() {
    constexpr int kWorld2Shapes = 4;
    for (std::int32_t t = 5; t <= 16; ++t) {
        expect_route("qkv", 2, kQkvRows / 2, kHidden, t, launch_w8_small_t);
        expect_route("gate_up", 2, kGateUpRows / 2, kHidden, t, launch_w8_small_t);
        expect_route("o_proj", 2, kHidden, kOutProjK / 2, t, launch_w8_small_t);
        expect_route("down", 2, kHidden, kDownK / 2, t, launch_w8_small_t);
    }
    for (std::int32_t t = 1; t <= 4; ++t) {
        expect_route("qkv", 2, kQkvRows / 2, kHidden, t, launch_w8_simt_r8_c4);
        expect_route("gate_up", 2, kGateUpRows / 2, kHidden, t, launch_w8_simt_r8_c4);
        expect_route("o_proj", 2, kHidden, kOutProjK / 2, t, launch_w8_simt_r8_c4);
        expect_route("down", 2, kHidden, kDownK / 2, t, launch_w8_simt_r8_c4);
    }
    expect_route("qkv", 2, kQkvRows / 2, kHidden, 17, launch_w8_mma_r64_c128);
    expect_route("gate_up", 2, kGateUpRows / 2, kHidden, 17, launch_w8_mma_r64_c128);
    expect_route("o_proj", 2, kHidden, kOutProjK / 2, 17, launch_w8_mma_r64_c128);
    expect_route("down", 2, kHidden, kDownK / 2, 17, launch_w8_mma_r64_c128);

    for (std::int32_t t = 1; t <= 40; ++t) { expect_route("gate_up", 1, kGateUpRows, kHidden, t, launch_w8_small_t); }
    for (std::int32_t t = 1; t <= 48; ++t) {
        expect_route("qkv", 1, kQkvRows, kHidden, t, launch_w8_small_t);
        expect_route("o_proj", 1, kHidden, kOutProjK, t, launch_w8_small_t);
        expect_route("down", 1, kHidden, kDownK, t, launch_w8_small_t);
    }
    for (std::int32_t t = 1; t <= 33; ++t) {
        expect_route("lm_head", 1, kVocabRows, kHidden, t, launch_w8_small_t);
        expect_route("lm_head", 2, kVocabRows / 2, kHidden, t, launch_w8_small_t);
        expect_route("draft_vocab", 1, kDraftVocabRow, kHidden, t, launch_w8_small_t);
        expect_route("draft_vocab", 2, kDraftVocabRow / 2, kHidden, t, launch_w8_small_t);
    }

    const int expected = 12 * kWorld2Shapes + 4 * kWorld2Shapes + kWorld2Shapes + 40 + 3 * 48 + 4 * 33;
    if (g_cases != expected) {
        std::printf("FAIL  case count %d != %d: the census stopped enumerating (vacuity guard)\n", g_cases, expected);
        return 1;
    }
    if (g_failures != 0) {
        std::printf("FAIL  w8 route census: %d of %d cases routed off the table\n", g_failures, g_cases);
        return 1;
    }
    std::printf("OK  w8 route census: %d cases, every TP1/TP2 MTP-layer + vocabulary W8 projection routes to the "
                "exact-small-T arm over its verify band\n", g_cases);
    return 0;
}
