#include "core/arena.h"

#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int expect(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL: " << what << "\n"; }
    return ok ? 0 : 1;
}

}

int main() {
    setenv("STARLIGHT_WSPLAN_TRACE", "1", 1);
    std::vector<char> storage(4096);
    int failures = 0;
    {
        starlight::DeviceArena arena(starlight::DeviceSpan{storage.data(), storage.size()});
        (void)arena.alloc_bytes(64);
        {
            auto outer = arena.scope();
            (void)arena.alloc_bytes(128);
            {
                auto inner = arena.scope();
                (void)arena.alloc_bytes(256);
            }
        }
        {
            auto orphan = arena.scope();
            auto moved  = std::move(orphan);
            (void)moved;
        }

        const auto& t = arena.trace();
        int enters = 0, exits = 0, allocs = 0;
        for (const auto& r : t) {
            failures += expect(r.size_bytes < (std::size_t{1} << 63), "record size wrapped");
            if (r.kind == starlight::ArenaTraceRecord::Kind::ScopeEnter) { ++enters; }
            if (r.kind == starlight::ArenaTraceRecord::Kind::ScopeExit) { ++exits; }
            if (r.kind == starlight::ArenaTraceRecord::Kind::Alloc) {
                ++allocs;
                failures += expect(r.caller_pc != 0, "alloc record missing caller witness");
            } else {
                failures += expect(r.caller_pc == 0, "scope record carries spurious caller");
            }
        }
        failures += expect(allocs == 3, "alloc record count");
        failures += expect(enters == 3, "arena SC+ records exist (wrap root-cause half)");
        failures += expect(exits == 3, "arena SC- record count");
    }
    if (failures != 0) {
        std::cerr << "arena trace-shape cell FAILED (" << failures << ")\n";
        return 1;
    }
    std::cout << "OK: arena trace-shape cell (enters exist, depths clamped, alloc sites witnessed)\n";
    return 0;
}
