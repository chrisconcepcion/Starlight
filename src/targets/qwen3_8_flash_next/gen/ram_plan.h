#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace starlight::flash_next {

constexpr double kRamWorkingSetGiB = 8.0;
constexpr double kRamAutoLeaveGiB = 16.0;
constexpr double kRamArenaGiB = 0.25;
constexpr double kRamMinTierGiB = 1.0;

struct RamPlan {
    bool valid = false;
    double n_gib = 0;
    double tier_gib = 0;
    double arena_gib = kRamArenaGiB;
    std::string note;
};

inline RamPlan plan_ram(const std::string& arg, double mem_total_gib) {
    RamPlan p;
    char buf[320];
    if (arg == "auto") {
        p.n_gib = std::max(0.0, mem_total_gib - kRamAutoLeaveGiB);
    } else {
        char* end = nullptr;
        const double v = std::strtod(arg.c_str(), &end);
        if (arg.empty() || end == arg.c_str() || *end != '\0' || !(v >= 0.0) || !std::isfinite(v)) {
            p.note = "--ram-gib wants a number of GiB (0 = no pinned tier) or auto, got '" + arg + "'";
            return p;
        }
        p.n_gib = v;
    }
    p.valid = true;
    const double tier = p.n_gib - kRamWorkingSetGiB;
    p.tier_gib = tier >= kRamMinTierGiB ? std::floor(tier * 2.0) / 2.0 : 0.0;
    if (p.tier_gib > 0)
        std::snprintf(buf, sizeof buf, "--ram-gib %s: %.1f GiB assigned = %.1f GiB working set + %.1f GiB pinned expert tier (the sidecar is cut to what MemAvailable and the cgroup allow); staging arena %.2f GiB; the RAM beyond this stays the OS page cache's",
                      arg.c_str(), p.n_gib, kRamWorkingSetGiB, p.tier_gib, p.arena_gib);
    else
        std::snprintf(buf, sizeof buf, "--ram-gib %s: %.1f GiB assigned is under the %.0f GiB working set + %.0f GiB minimum tier: no pinned tier; staging arena %.2f GiB; the experts come from the OS page cache (and from disk when it is short)",
                      arg.c_str(), p.n_gib, kRamWorkingSetGiB, kRamMinTierGiB, p.arena_gib);
    p.note = buf;
    return p;
}

}
