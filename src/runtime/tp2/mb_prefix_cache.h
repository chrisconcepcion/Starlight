#pragma once

#include "runtime/tp2/lane_cache_entry.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline std::size_t lane_lcp(const std::vector<int>& a,
                                          const std::vector<int>& b) {
    std::size_t k = 0;
    while (k < a.size() && k < b.size() && a[k] == b[k]) { ++k; }
    return k;
}

[[nodiscard]] inline int prefix_cache_window(int backstop_capacity, int max_context) {
    return std::max(1, std::min(backstop_capacity, max_context));
}

inline constexpr std::uint32_t kPrefixCkptTailMargin = 64;

[[nodiscard]] inline bool ckpt_kept_valid(const LaneCacheEntry& entry, int restore_point) {
    return restore_point > 0 && entry.gdn_ckpt_valid && entry.gdn_ckpt_token_count > 0 &&
           static_cast<std::int64_t>(restore_point) >= entry.gdn_ckpt_token_count;
}

[[nodiscard]] inline bool ckpt_capture_now(std::uint32_t cursor, std::uint32_t end, std::uint32_t chunk,
                                           std::uint32_t margin, bool keep, std::uint32_t start) {
    if (cursor >= end) { return !keep; }
    const std::uint32_t next = std::min<std::uint32_t>(end, cursor + chunk);
    if (cursor + margin <= end && next + margin > end) { return true; }
    return start == 0 && cursor == chunk && cursor + margin > end;
}

struct LanePrefixResolution {
    int prefix_len = 0;
    bool snap_restore = false;
    std::size_t lcp = 0;
};

[[nodiscard]] inline LanePrefixResolution resolve_lane_prefix(
    const LaneCacheEntry& entry, const std::vector<int>& prompt_tokens, int plen, int max_P,
    bool restore_window) {
    LanePrefixResolution r;
    if (!restore_window || !entry.cache_valid || entry.cached_tokens.empty() || plen > max_P) {
        return r;
    }
    const int lcp = static_cast<int>(lane_lcp(prompt_tokens, entry.cached_tokens));
    r.lcp = static_cast<std::size_t>(lcp);
    if (lcp <= 0) { return r; }
    const int park_tc = entry.gdn_ckpt_valid ? (int)entry.gdn_ckpt_token_count : -1;
    const int snap_tc =
        entry.kvarn_prefix_snap.valid ? entry.kvarn_prefix_snap.token_count : -1;
    if (snap_tc > 0 && lcp >= snap_tc && snap_tc == park_tc) {
        r.prefix_len   = snap_tc;
        r.snap_restore = true;
    } else if (park_tc > 0 && lcp >= park_tc) {
        r.prefix_len = static_cast<int>(entry.gdn_ckpt_token_count);
    } else {
        r.prefix_len = 0;
    }
    return r;
}

inline constexpr int kKvarnPageTokens = 64;

[[nodiscard]] inline bool kvarn_snapshot_partial(bool via_checkpoint, bool snap_valid, int snap_tc, int prefix_len) {
    return via_checkpoint && snap_valid && snap_tc > prefix_len && snap_tc - prefix_len < kKvarnPageTokens && snap_tc / kKvarnPageTokens == prefix_len / kKvarnPageTokens;
}

[[nodiscard]] inline bool kvarn_unaligned_gdn_only_restore(int prefix_len, bool snapshot_exact, bool snapshot_partial) {
    return prefix_len > 0 && prefix_len % kKvarnPageTokens != 0 && !snapshot_exact && !snapshot_partial;
}

[[nodiscard]] inline bool mtp_full_hit_has_seed(const LaneCacheEntry& entry, int plen) {
    return entry.kvarn_prefix_snap.valid && entry.kvarn_prefix_snap.token_count == plen && entry.snap_has_mtp &&
           entry.kvarn_prefix_snap.ar_hidden.data != nullptr;
}

}
