#include "ops/linear/nvfp4/nvfp4_config.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using starlight::ops::LinearPolicy;
using starlight::ops::detail::is_nvfp4_linear_problem;
using starlight::ops::detail::Nvfp4LinearRoute;
using starlight::ops::detail::Nvfp4Problem;
using starlight::ops::detail::resolve_nvfp4_problem;
using starlight::ops::detail::resolve_nvfp4_route;

namespace {

struct ProblemRow {
    Nvfp4Problem expected;
    std::int32_t n;
    std::int32_t k;
    const char* name;
};

constexpr std::int32_t kExpectedSentinel = 22;

std::int32_t g_cases = 0;

void expect_route(Nvfp4Problem problem, LinearPolicy policy, std::int32_t tokens,
                  Nvfp4LinearRoute want) {
    const Nvfp4LinearRoute got = resolve_nvfp4_route(problem, policy, tokens);
    if (got != want) {
        std::fprintf(stderr, "FAIL: route(problem=%d, policy=%d, t=%d) = %d, want %d\n",
                     static_cast<int>(problem), static_cast<int>(policy), tokens,
                     static_cast<int>(got), static_cast<int>(want));
        std::exit(1);
    }
    ++g_cases;
}

bool expect_throw(Nvfp4Problem problem, LinearPolicy policy, std::int32_t tokens) {
    try {
        (void)resolve_nvfp4_route(problem, policy, tokens);
    } catch (const std::invalid_argument&) {
        ++g_cases;
        return true;
    }
    return false;
}

}

int main() {
    static_assert(static_cast<int>(Nvfp4Problem::Nvfp4ProblemSentinel) == kExpectedSentinel,
                  "new Nvfp4Problem value: extend the test table AND every launcher switch");

    const std::vector<ProblemRow> rows = {
        {Nvfp4Problem::AttnInput, 14336, 5120, "AttnInput"},
        {Nvfp4Problem::GdnInput, 16384, 5120, "GdnInput"},
        {Nvfp4Problem::MlpGateUp, 34816, 5120, "MlpGateUp"},
        {Nvfp4Problem::Residual6144, 5120, 6144, "Residual6144"},
        {Nvfp4Problem::Residual17408, 5120, 17408, "Residual17408"},
        {Nvfp4Problem::AttnInputLocal, 7168, 5120, "AttnInputLocal"},
        {Nvfp4Problem::GdnInputLocal, 8192, 5120, "GdnInputLocal"},
        {Nvfp4Problem::MlpGateUpLocal, 17408, 5120, "MlpGateUpLocal"},
        {Nvfp4Problem::Residual6144Local, 5120, 3072, "Residual6144Local"},
        {Nvfp4Problem::Residual17408Local, 5120, 8704, "Residual17408Local"},
        {Nvfp4Problem::MtpInputProjection, 5120, 10240, "MtpInputProjection"},
        {Nvfp4Problem::ValueZLocal, 3072, 5120, "MtpQPart->ValueZLocal"},
        {Nvfp4Problem::GdnKLocal, 512, 5120, "MtpKvPart->GdnKLocal"},
        {Nvfp4Problem::OutputHead, 141312, 5120, "OutputHead"},
        {Nvfp4Problem::OutputHeadLocal, 70656, 5120, "OutputHeadLocal"},
        {Nvfp4Problem::GdnK, 1024, 5120, "GdnK"},
        {Nvfp4Problem::ValueZ, 6144, 5120, "ValueZ"},
        {Nvfp4Problem::OutputHeadFull, 248320, 5120, "OutputHeadFull"},
        {Nvfp4Problem::OutputHeadFullLocal, 124160, 5120, "OutputHeadFullLocal"},
        {Nvfp4Problem::DraftHead, 131072, 5120, "DraftHead"},
    };
    for (const ProblemRow& r : rows) {
        const Nvfp4Problem got = resolve_nvfp4_problem(r.n, r.k);
        if (got != r.expected) {
            std::fprintf(stderr, "FAIL: resolve_nvfp4_problem(%d, %d) [%s] = %d, want %d\n", r.n,
                         r.k, r.name, static_cast<int>(got), static_cast<int>(r.expected));
            return 1;
        }
        if (!is_nvfp4_linear_problem(r.n, r.k)) {
            std::fprintf(stderr, "FAIL: is_nvfp4_linear_problem(%d, %d) [%s] = false\n", r.n, r.k,
                         r.name);
            return 1;
        }
        ++g_cases;
        ++g_cases;
    }
    if (g_cases != 40) { return 1; }

    const std::vector<std::int32_t> tokens = {1, 3, 4, 5, 7, 8, 9, 32, 33, 1024};
    auto threshold_w4a4 = [](Nvfp4Problem p, std::int32_t t) {
        switch (p) {
        case Nvfp4Problem::AttnInput:
        case Nvfp4Problem::AttnInputLocal:
            return t >= 4;
        case Nvfp4Problem::GdnInput:
        case Nvfp4Problem::GdnInputLocal:
            return true;
        case Nvfp4Problem::MlpGateUp:
        case Nvfp4Problem::MlpGateUpLocal:
            return t >= 5;
        case Nvfp4Problem::GdnK:
        case Nvfp4Problem::ValueZ:
        case Nvfp4Problem::GdnKLocal:
        case Nvfp4Problem::ValueZLocal:
            return false;
        case Nvfp4Problem::Residual6144:
        case Nvfp4Problem::Residual6144Local:
        case Nvfp4Problem::Residual17408:
        case Nvfp4Problem::Residual17408Local:
        case Nvfp4Problem::OutputHead:
        case Nvfp4Problem::OutputHeadLocal:
        case Nvfp4Problem::OutputHeadFull:
        case Nvfp4Problem::OutputHeadFullLocal:
        case Nvfp4Problem::DraftHead:
            return t >= 8;
        case Nvfp4Problem::MtpInputProjection:
        case Nvfp4Problem::MtpQPart:
        case Nvfp4Problem::MtpKvPart:
            return false;
        default:
            return false;
        }
    };
    for (const ProblemRow& r : rows) {
        for (const std::int32_t t : tokens) {
            expect_route(r.expected, LinearPolicy::AllowA4, t,
                         threshold_w4a4(r.expected, t) ? Nvfp4LinearRoute::W4A4
                                                       : Nvfp4LinearRoute::A16);
            expect_route(r.expected, LinearPolicy::A16Only, t, Nvfp4LinearRoute::A16);
        }
        if (!expect_throw(r.expected, static_cast<LinearPolicy>(0xC0), 1024)) {
            std::fprintf(stderr, "FAIL: invalid policy did not throw for problem %d\n",
                         static_cast<int>(r.expected));
            return 1;
        }
    }
    if (g_cases != 40 + 20 * (10 * 2 + 1)) { return 1; }

    if (!expect_throw(Nvfp4Problem::Nvfp4ProblemSentinel, LinearPolicy::AllowA4, 1024)) {
        std::fprintf(stderr, "FAIL: sentinel routed instead of throwing\n");
        return 1;
    }
    if (g_cases != 40 + 20 * (10 * 2 + 1) + 1) { return 1; }

    std::printf("nvfp4_dispatch_table: PASS (%d problems, %d route cells, sentinel pinned)\n",
                static_cast<int>(rows.size()), 20 * 10 * 2);
    return 0;
}
