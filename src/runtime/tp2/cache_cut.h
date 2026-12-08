#pragma once

#include "runtime/tp2/mb_prefix_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline std::uint32_t cut_end(std::uint32_t cache_prefix_tokens, std::uint32_t plen) {
    return (cache_prefix_tokens > 0 && cache_prefix_tokens < plen) ? cache_prefix_tokens : plen;
}

[[nodiscard]] inline bool cut_ckpt_now(std::uint32_t cursor, std::uint32_t plen, std::uint32_t cache_prefix_tokens, std::uint32_t chunk, bool keep, std::uint32_t start) {
    const std::uint32_t cache_end = cut_end(cache_prefix_tokens, plen);
    return cursor <= cache_end && ckpt_capture_now(cursor, cache_end, chunk, kPrefixCkptTailMargin, keep, start);
}

[[nodiscard]] inline std::vector<int> cut_ledger_prefix(const std::vector<int>& ledger, std::uint32_t cache_prefix_tokens) {
    const std::size_t n = cut_end(cache_prefix_tokens, static_cast<std::uint32_t>(ledger.size()));
    return std::vector<int>(ledger.begin(), ledger.begin() + static_cast<std::ptrdiff_t>(n));
}

[[nodiscard]] inline bool cut_kvarn_keeps_whole_prompt(bool kvarn_storage, bool speculates) noexcept { return kvarn_storage && !speculates; }
[[nodiscard]] inline std::uint32_t cut_request_cache_prefix(std::optional<std::uint32_t> stable_prefix_tokens, std::size_t prompt_tokens, bool whole_prompt_only = false) {
    if (whole_prompt_only || !stable_prefix_tokens.has_value()) { return 0; }
    const std::uint32_t cut = *stable_prefix_tokens;
    return (cut > 0 && cut < prompt_tokens) ? cut : 0;
}

}
