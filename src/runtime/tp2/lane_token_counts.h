#pragma once

#include <cstddef>

namespace starlight::runtime::tp2 {

inline constexpr int kLaneCountVocab = 248320;

[[nodiscard]] inline bool lane_has_penalty(float presence_penalty, float frequency_penalty) {
    return presence_penalty != 0.0f || frequency_penalty != 0.0f;
}

[[nodiscard]] inline bool lane_counts_allocated(bool any_penalty_at_start, bool join_armed) {
    return any_penalty_at_start || join_armed;
}

[[nodiscard]] inline int lane_counts_first_word(float temperature, float presence_penalty, float frequency_penalty, int first_token) {
    if (!(temperature > 0.0f)) { return -1; }
    if (!lane_has_penalty(presence_penalty, frequency_penalty)) { return -1; }
    if (first_token < 0 || first_token >= kLaneCountVocab) { return -1; }
    return first_token;
}

template <class ZeroLane, class CountWords>
inline void lane_counts_seat(float temperature, float presence_penalty, float frequency_penalty, int first_token, ZeroLane&& zero_lane, CountWords&& count_words) {
    if (!lane_has_penalty(presence_penalty, frequency_penalty)) { return; }
    zero_lane();
    const int first_word = lane_counts_first_word(temperature, presence_penalty, frequency_penalty, first_token);
    if (first_word >= 0) { count_words(first_word, 1); }
}

}
