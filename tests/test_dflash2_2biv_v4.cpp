#include "runtime/tp2/dflash2_2biv_v4.h"

#include <cstdint>
#include <iostream>

namespace starlight::runtime::tp2 {
namespace {

int failures = 0;
void expect_eq(const DFlash2LaneVerdict& got, const DFlash2LaneVerdict& want,
               const char* what) {
    if (got != want) {
        std::cerr << "FAIL: " << what << " got=" << static_cast<int>(got)
                  << " want=" << static_cast<int>(want) << "\n";
        ++failures;
    } else {
        std::cout << "ok: " << what << "\n";
    }
}

}
}

int main() {
    using namespace starlight::runtime::tp2;

    expect_eq(dflash2_2biv_v4_verdict(0xaaa, 0xbbb, true, false),
              DFlash2LaneVerdict::Normal, "distinct chains, lattice same");
    expect_eq(dflash2_2biv_v4_verdict(0xaaa, 0xaaa, false, false),
              DFlash2LaneVerdict::Normal, "distinct chains, lattice differ, identical windows");

    expect_eq(dflash2_2biv_v4_verdict(0x1111, 0x2222, false, true),
              DFlash2LaneVerdict::LegitimateConvergence,
              "cyclic convergence (distinct windows, equal chains) is silent");

    expect_eq(dflash2_2biv_v4_verdict(0xcafe, 0xcafe, false, true),
              DFlash2LaneVerdict::LegitimateConvergence,
              "census shape (equal windows, DIFFERENT lattice, equal chains) stays silent");

    expect_eq(dflash2_2biv_v4_verdict(0xdeadbeef, 0xdeadbeef, true, true),
              DFlash2LaneVerdict::InputCollapse,
              "identical windows + equal lattice + equal chains fire InputCollapse");

    expect_eq(dflash2_2biv_v4_verdict(0x1234, 0x5678, true, true),
              DFlash2LaneVerdict::WalkLaneBlind,
              "distinct windows + equal lattice + equal chains fire WalkLaneBlind");

    expect_eq(static_cast<DFlash2LaneVerdict>(3), DFlash2LaneVerdict::WalkLaneBlind,
              "WalkLaneBlind enum ordinal");

    if (failures != 0) {
        std::cerr << "FAILURES: " << failures << "\n";
        return 1;
    }
    std::cout << "ALL PASS\n";
    return 0;
}
