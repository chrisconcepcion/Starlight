#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace starlight::runtime::tp2 {

inline int dflash2_budget_extent(int max_output_tokens, int emitted) {
    const int remaining = max_output_tokens - emitted;
    return (remaining - 1) > 1 ? (remaining - 1) - 1 : 0;
}

inline int mtp_budget_extent(int max_output_tokens, int emitted) {
    const int remaining = max_output_tokens - emitted;
    return remaining > 1 ? remaining - 1 : 0;
}

struct BatchedRoundInputs {
    std::vector<int> anchor_h;
    std::vector<int> F_h;
    std::vector<int> ext_h;
    std::vector<int> len_h;
    std::vector<int> slot_h;
    std::vector<int> rows_h;
    std::vector<int> genb_h;
};

struct BatchedRoundVerifyFills {
    std::vector<int> vc_h;
    std::vector<int> win_h2;
    std::vector<int> slt2_h;
    std::vector<int> host_pos;
    int maxwin = 0;
};

template <typename LaneContainer>
inline BatchedRoundInputs compute_batched_round_inputs(
    const std::vector<std::size_t>& live,
    const LaneContainer& lanes)
{
    const int B = static_cast<int>(live.size());
    BatchedRoundInputs res;
    res.anchor_h.resize(B);
    res.F_h.resize(B);
    res.ext_h.resize(B);
    res.len_h.resize(B);
    res.slot_h.resize(B);
    res.rows_h.resize(B);
    res.genb_h.resize(B);

    for (int j = 0; j < B; ++j) {
        const std::size_t b = live[static_cast<std::size_t>(j)];
        res.anchor_h[j] = lanes[b].cur_anchor;
        res.F_h[j]      = lanes[b].cur_F;
        res.ext_h[j]    = lanes[b].extents;
        res.len_h[j]    = static_cast<int>(lanes[b].history.size());
        res.slot_h[j]   = lanes[b].cur_slot;
        res.rows_h[j]   = static_cast<int>(b);
        res.genb_h[j]   = static_cast<int>(lanes[b].generated.size());
    }
    return res;
}

template <typename LaneContainer>
inline BatchedRoundVerifyFills compute_batched_round_verify_fills(
    const std::vector<std::size_t>& live,
    const LaneContainer& lanes,
    const std::vector<int>& rows_h,
    const std::vector<int>& F_h,
    const std::vector<int>& slot_h,
    int step,
    int ring0,
    int T,
    int ring_stride = 0,
    const std::vector<int>* round_extents = nullptr,
    const std::vector<int>* first_round = nullptr)
{
    const int B = static_cast<int>(live.size());
    const int stride = ring_stride > 0 ? ring_stride : T;
    BatchedRoundVerifyFills res;
    res.vc_h.resize(B);
    res.win_h2.resize(B);
    res.slt2_h.resize(2 * B);
    res.host_pos.resize(T * B);
    res.maxwin = 0;

    for (int j = 0; j < B; ++j) {
        const std::size_t b = live[static_cast<std::size_t>(j)];
        const int extent = round_extents != nullptr ? (*round_extents)[static_cast<std::size_t>(j)] : lanes[b].extents;
        res.vc_h[j]  = std::min(T, extent + 1);
        res.slt2_h[B + j] = ring0 + static_cast<int>(b) * stride;
        const bool committed = first_round != nullptr ? (*first_round)[static_cast<std::size_t>(j)] != 0 : step == 1;
        res.slt2_h[j] = committed ? rows_h[j]
                                  : (res.slt2_h[B + j] + slot_h[j]);
        res.win_h2[j] = F_h[j] + T;
        for (int t = 0; t < T; ++t) {
            res.host_pos[j * T + t] = F_h[j] + t;
        }
        res.maxwin = std::max(res.maxwin, res.win_h2[j]);
    }
    return res;
}

}
