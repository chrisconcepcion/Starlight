#pragma once

#include "runtime/engine/kv_pool_admission.h"
#include "runtime/tp2/lane_pool_plan.h"

#include <algorithm>
#include <cstdint>

namespace starlight::runtime::tp2 {

inline constexpr int kTp2NativeContextTokens = 262144;

struct Tp2PoolGeometry {
    bool shared                    = false;
    std::uint32_t pool_pages       = 0;
    std::uint32_t row_pages        = 0;
    std::uint32_t chat_tokens_max  = 0;
    std::uint32_t slack_tokens     = 0;
};

[[nodiscard]] constexpr Tp2PoolGeometry tp2_pool_geometry(int lane_tokens, int slack, int lanes, bool pool_on) noexcept {
    Tp2PoolGeometry g;
    const std::uint32_t lt = lane_tokens < 1 ? 1U : static_cast<std::uint32_t>(lane_tokens);
    const std::uint32_t sl = slack < 0 ? 0U : static_cast<std::uint32_t>(slack);
    const std::uint32_t ln = lanes < 1 ? 1U : static_cast<std::uint32_t>(lanes);
    const std::uint32_t per_lane = kv_pages_for_tokens(lt + sl);
    g.slack_tokens               = sl;
    g.pool_pages                 = per_lane * ln;
    g.shared                     = pool_on && ln > 1U && ln <= kLanePoolMaxLanes;
    if (!g.shared) {
        g.row_pages       = per_lane;
        g.chat_tokens_max = lt;
        return g;
    }
    const std::uint64_t pool_tokens = static_cast<std::uint64_t>(g.pool_pages) * kKvPoolPageTokens;
    const std::uint64_t room        = pool_tokens > sl ? pool_tokens - sl : 0ULL;
    const std::uint64_t native      = static_cast<std::uint64_t>(kTp2NativeContextTokens);
    const std::uint64_t chat_max    = std::max<std::uint64_t>(lt, std::min(native, room));
    g.chat_tokens_max               = static_cast<std::uint32_t>(chat_max);
    g.row_pages                     = kv_pages_for_tokens(g.chat_tokens_max + sl);
    return g;
}

[[nodiscard]] constexpr std::uint32_t tp2_request_pages(std::uint32_t prompt_tokens, std::uint32_t max_output_tokens, std::uint32_t limit_tokens, std::uint32_t slack,
                                                        std::uint32_t row_pages) noexcept {
    if (prompt_tokens == 0) { return 0; }
    std::uint64_t tokens = static_cast<std::uint64_t>(prompt_tokens) + max_output_tokens;
    if (limit_tokens != 0 && tokens > limit_tokens) { tokens = limit_tokens < prompt_tokens ? prompt_tokens : limit_tokens; }
    tokens += slack;
    const std::uint64_t pages = tokens == 0 ? 0ULL : 1ULL + (tokens - 1ULL) / kKvPoolPageTokens;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(pages, row_pages));
}

}
