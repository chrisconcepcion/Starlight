#pragma once

#include "runtime/tp2/dflash2_window_carry.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline std::size_t host_kv_match_len(const std::vector<int>& prompt, const std::vector<int>& ledger) noexcept {
    std::size_t n = 0;
    while (n < prompt.size() && n < ledger.size() && prompt[n] == ledger[n]) { ++n; }
    return n;
}

struct HostKvLaneView {
    bool valid                  = false;
    std::size_t ledger          = 0;
    std::size_t match           = 0;
    std::int64_t gdn_ckpt_tokens = -1;
};

[[nodiscard]] inline bool host_kv_should_park(const HostKvLaneView& lane, bool better_parked_match) noexcept {
    const bool retained = lane.valid && lane.match >= lane.ledger;
    return lane.valid && !retained && lane.ledger > 0 && (better_parked_match || lane.gdn_ckpt_tokens > 0);
}

[[nodiscard]] inline bool host_kv_should_restore(bool found, std::size_t parked_match, std::size_t lane_match) noexcept {
    return found && parked_match > lane_match;
}

struct HostKvSlotView {
    std::uint64_t tag = 0;
    bool valid        = true;
    bool pinned       = false;
};

[[nodiscard]] inline std::size_t host_kv_slot_victim(const std::vector<HostKvSlotView>& entries, std::uint64_t keep_tag) noexcept {
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].valid && !entries[i].pinned && (keep_tag == 0 || entries[i].tag != keep_tag)) { return i; }
    }
    return static_cast<std::size_t>(-1);
}

inline constexpr std::size_t kHostKvSupersedeSlackTokens = 64;
[[nodiscard]] inline bool host_kv_superseded(const std::vector<int>& lane_ledger, const std::vector<int>& saved_ledger) noexcept {
    if (saved_ledger.empty()) { return false; }
    return host_kv_match_len(lane_ledger, saved_ledger) + kHostKvSupersedeSlackTokens >= saved_ledger.size();
}

[[nodiscard]] inline bool host_kv_lane_parkable(bool ckpt_valid, std::int64_t ckpt_tokens, std::size_t ledger, std::size_t min_tokens) noexcept {
    return ckpt_valid && ckpt_tokens > 0 && ckpt_tokens % 64 == 0 && static_cast<std::size_t>(ckpt_tokens) <= ledger && static_cast<std::size_t>(ckpt_tokens) >= min_tokens;
}

[[nodiscard]] inline bool host_kv_lane_copy_armed(bool join_armed, bool mb_pc, std::size_t host_kv_mib, bool env_enabled) noexcept {
    return join_armed && mb_pc && host_kv_mib > 0 && env_enabled;
}

[[nodiscard]] inline bool host_kv_lane_pages_committed(std::int64_t ckpt_tokens, std::size_t ledger) noexcept {
    return ckpt_tokens > 0 && static_cast<std::size_t>(ckpt_tokens) + 2 <= ledger;
}

[[nodiscard]] inline bool host_kv_lane_drafter_saved(bool present, std::int64_t mtp_ckpt_tokens, std::int64_t gdn_ckpt_tokens) noexcept {
    return present && gdn_ckpt_tokens > 0 && mtp_ckpt_tokens == gdn_ckpt_tokens;
}

[[nodiscard]] inline bool host_kv_lane_savable(bool require_drafter, bool drafter_saved) noexcept {
    return !require_drafter || drafter_saved;
}

[[nodiscard]] inline const char* host_kv_capture_refused_text() noexcept {
    return "cache state went empty (guard/capture race), or the lane of the MTP speed has no drafter checkpoint to save";
}

[[nodiscard]] inline bool host_kv_lane_image_usable(bool need_drafter, bool image_has_drafter) noexcept {
    return !need_drafter || image_has_drafter;
}

[[nodiscard]] inline std::size_t host_kv_lane_image_match(const std::vector<int>& prompt, const std::vector<int>& ledger) noexcept {
    const std::size_t m = host_kv_match_len(prompt, ledger);
    return (!ledger.empty() && m == ledger.size()) ? m : 0;
}

inline void host_kv_restore_carry(const Dflash2WindowCarry& image_carry, Dflash2WindowCarry& lane_carry) {
    if (image_carry.has_image()) {
        lane_carry = image_carry;
    } else {
        lane_carry.clear();
    }
}

}
