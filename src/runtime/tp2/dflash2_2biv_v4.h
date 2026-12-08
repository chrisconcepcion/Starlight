#pragma once

#include <cstdint>

namespace starlight::runtime::tp2 {

enum class DFlash2LaneVerdict { Normal, LegitimateConvergence, InputCollapse, WalkLaneBlind };

inline DFlash2LaneVerdict dflash2_2biv_v4_verdict(std::uint64_t win_hash_a,
                                                  std::uint64_t win_hash_b,
                                                  bool lattice_equal,
                                                  bool chains_equal) {
    if (!chains_equal) { return DFlash2LaneVerdict::Normal; }
    if (!lattice_equal) { return DFlash2LaneVerdict::LegitimateConvergence; }
    return win_hash_a == win_hash_b ? DFlash2LaneVerdict::InputCollapse
                                    : DFlash2LaneVerdict::WalkLaneBlind;
}

}
