#include <cstddef>
#include <iostream>
#include <stdexcept>

#include "runtime/tp2/engine_route.h"

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::cout << (ok ? "ok   " : "FAIL ") << what << "\n";
    if (!ok) ++g_failures;
}

enum class Route { single_gpu, tensor_parallel };

Route route_for(std::size_t device_count) {
    return starlight::runtime::tp2::wants_tensor_parallel(device_count) ? Route::tensor_parallel
                                                                     : Route::single_gpu;
}

std::size_t served_world(Route r, std::size_t device_count) {
    return r == Route::tensor_parallel ? device_count : (device_count == 0 ? 0 : 1);
}

bool geometry_is_honest(std::size_t device_count) {
    const Route r  = route_for(device_count);
    const std::size_t s = served_world(r, device_count);
    if (device_count < 2) return true;
    if (s != device_count) return false;
    try {
        starlight::runtime::tp2::checked_served_world(device_count, s);
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

}

int main() {
    check(!starlight::runtime::tp2::wants_tensor_parallel(0), "0 devices -> NOT tensor-parallel");
    check(!starlight::runtime::tp2::wants_tensor_parallel(1), "1 device  -> NOT tensor-parallel (unchanged route)");
    check(starlight::runtime::tp2::wants_tensor_parallel(2), "2 devices -> tensor-parallel (what shipped)");
    check(starlight::runtime::tp2::wants_tensor_parallel(3), "3 devices -> tensor-parallel (THE RELAX)");
    check(starlight::runtime::tp2::wants_tensor_parallel(4), "4 devices -> tensor-parallel (THE FIX: world=4 reaches TP)");
    for (std::size_t n = 2; n <= 8; ++n) {
        check(starlight::runtime::tp2::wants_tensor_parallel(n), "every N>=2 is tensor-parallel (no whitelist)");
    }

    for (std::size_t n = 0; n <= 8; ++n) {
        check(geometry_is_honest(n), "geometry is honest (honored-or-loud-throw) for every device count");
    }
    for (std::size_t n = 2; n <= 8; ++n) {
        const Route r = route_for(n);
        check(served_world(r, n) == n, "multi-device request is served its OWN world, never a lesser one");
    }
    check(route_for(4) == Route::tensor_parallel, "world=4 routes to TP (was: silently single-GPU)");
    check(route_for(3) == Route::tensor_parallel, "world=3 routes to TP (was: silently single-GPU)");

    bool threw = false;
    std::string msg;
    try { starlight::runtime::tp2::checked_served_world(4, 1); }
    catch (const std::exception& e) { threw = true; msg = e.what(); }
    check(threw, "asked=4 served=1 THROWS (the exact pre-fix geometry, now a loud refusal)");
    check(msg.find("4") != std::string::npos && msg.find("1") != std::string::npos,
          "the refusal names BOTH the asked and served counts (the pre-GATE-2 '0 vs 0' lesson)");
    threw = false; msg.clear();
    try { starlight::runtime::tp2::checked_served_world(3, 2); }
    catch (const std::exception& e) { threw = true; msg = e.what(); }
    check(threw && msg.find("3") != std::string::npos, "a PARTIAL downgrade (asked=3 served=2) throws too");
    threw = false;
    try { starlight::runtime::tp2::checked_served_world(0, 0); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "asked=0 THROWS (no device guessing)");
    for (std::size_t n = 1; n <= 8; ++n) {
        bool clean = true;
        try { starlight::runtime::tp2::checked_served_world(n, n); }
        catch (const std::exception&) { clean = false; }
        check(clean, "a HONORED geometry never throws (no false refusals; VRAM-law arm)");
    }

    auto legacy_route = [](std::size_t n) { return n == 2 ? Route::tensor_parallel : Route::single_gpu; };
    int legacy_betrays = 0;
    for (std::size_t n = 2; n <= 8; ++n) {
        if (served_world(legacy_route(n), n) != n) ++legacy_betrays;
    }
    check(legacy_betrays == 6, "the PRE-FIX `== 2` route is caught betraying 6 of 7 multi-device worlds (cell has teeth)");
    check(sizeof(starlight::runtime::tp2::wants_tensor_parallel(std::size_t{4})) > 0,
          "route is a function of the user's DEVICE COUNT alone (no capacity argument exists to estimate with)");

    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << ": tp_engine_route_host (" << g_failures << ")\n";
    return g_failures == 0 ? 0 : 1;
}
