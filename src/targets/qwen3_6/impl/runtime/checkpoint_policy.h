#pragma once

#include <starlight/targets/qwen3_6/prepared_prompt.h>

#include <cstdint>
#include <numeric>
#include <optional>

namespace starlight::targets::qwen3_6::detail {

[[nodiscard]] constexpr std::uint32_t checkpoint_alignment(std::uint32_t prefill_chunk,
                                                           std::uint32_t tile_tokens) noexcept {
    if (prefill_chunk == 0) { return tile_tokens; }
    if (tile_tokens == 0) { return prefill_chunk; }
    return std::lcm(prefill_chunk, tile_tokens);
}

[[nodiscard]] constexpr std::optional<RewriteCheckpointSpec>
tile_aligned_rewrite_checkpoint(const std::optional<RewriteCheckpointSpec>& spec,
                                std::uint32_t tile_tokens) noexcept {
    if (!spec || tile_tokens == 0) { return spec; }
    const std::uint32_t aligned = spec->frontier / tile_tokens * tile_tokens;
    if (aligned == 0) { return std::nullopt; }
    RewriteCheckpointSpec out = *spec;
    out.frontier              = aligned;
    return out;
}

[[nodiscard]] constexpr bool
append_would_strand_checkpoint(std::optional<std::uint32_t> desired_frontier, std::uint32_t append_base,
                               std::optional<std::uint32_t> usable_checkpoint_frontier,
                               std::uint32_t prompt_tokens) noexcept {
    if (!desired_frontier || !usable_checkpoint_frontier) { return false; }
    if (prompt_tokens <= append_base) { return false; }
    if (*usable_checkpoint_frontier >= *desired_frontier) { return false; }
    return *desired_frontier <= append_base;
}

}
