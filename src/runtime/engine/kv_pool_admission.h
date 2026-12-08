#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace starlight::runtime {

inline constexpr std::uint32_t kKvPoolPageTokens = 64;

[[nodiscard]] constexpr std::uint32_t kv_pages_for_tokens(std::uint32_t tokens) noexcept {
    return tokens == 0 ? 0U : 1U + (tokens - 1U) / kKvPoolPageTokens;
}

enum class KvBackendCache : std::uint8_t {
    None,
    DraftPages,
    MirrorsText,
};

struct KvRequestShape {
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t requested_output_tokens = 0;
    std::uint32_t capacity_tokens         = 0;
    KvBackendCache backend                = KvBackendCache::None;
    std::uint32_t draft_window            = 0;
};

struct KvRequestEntitlement {
    bool valid                           = false;
    bool output_clipped_by_capacity      = false;
    std::uint32_t effective_output_tokens = 0;
    std::uint32_t reserved_context_tokens = 0;
    std::uint32_t text_pages              = 0;
    std::uint32_t backend_pages           = 0;
};

[[nodiscard]] constexpr KvRequestEntitlement kv_request_entitlement(const KvRequestShape& shape) noexcept {
    KvRequestEntitlement out;
    if (shape.prompt_tokens == 0 || shape.prompt_tokens > shape.capacity_tokens) { return out; }
    const std::uint32_t capacity_output = shape.capacity_tokens - shape.prompt_tokens + 1U;
    out.effective_output_tokens         = std::min(shape.requested_output_tokens, capacity_output);
    out.output_clipped_by_capacity      = shape.requested_output_tokens > capacity_output;
    out.reserved_context_tokens =
        shape.prompt_tokens + (out.effective_output_tokens == 0 ? 0U : out.effective_output_tokens - 1U);
    out.text_pages = kv_pages_for_tokens(out.reserved_context_tokens);
    if (shape.backend == KvBackendCache::DraftPages) {
        const std::uint64_t ahead  = shape.draft_window == 0 ? 0ULL : static_cast<std::uint64_t>(shape.draft_window) - 1ULL;
        const std::uint64_t tokens = std::min<std::uint64_t>(shape.capacity_tokens, static_cast<std::uint64_t>(out.reserved_context_tokens) + ahead);
        out.backend_pages          = kv_pages_for_tokens(static_cast<std::uint32_t>(tokens));
    } else if (shape.backend == KvBackendCache::MirrorsText) {
        out.backend_pages = out.text_pages;
    }
    out.valid = true;
    return out;
}

struct KvPoolCounts {
    std::uint32_t page_group_count      = 0;
    std::uint32_t logical_page_capacity = 0;
    std::uint32_t entitled_pages        = 0;
};

[[nodiscard]] constexpr bool kv_pool_holds(const KvPoolCounts& pool, std::uint32_t old_pages) noexcept {
    return old_pages <= pool.entitled_pages && pool.entitled_pages <= pool.page_group_count;
}

[[nodiscard]] constexpr std::uint32_t kv_pool_free_pages(const KvPoolCounts& pool, std::uint32_t old_pages) noexcept {
    if (!kv_pool_holds(pool, old_pages)) { return 0; }
    return pool.page_group_count - (pool.entitled_pages - old_pages);
}

[[nodiscard]] constexpr bool kv_pool_can_replace(const KvPoolCounts& pool, std::uint32_t old_pages, std::uint32_t new_pages) noexcept {
    if (!kv_pool_holds(pool, old_pages)) { return false; }
    return new_pages <= pool.logical_page_capacity && new_pages <= pool.page_group_count - (pool.entitled_pages - old_pages);
}

[[nodiscard]] constexpr bool kv_pool_can_replace_after_eviction(const KvPoolCounts& pool, std::uint32_t old_pages, std::uint32_t reclaimable_pages,
                                                                std::uint32_t new_pages) noexcept {
    if (!kv_pool_holds(pool, old_pages) || reclaimable_pages > pool.entitled_pages - old_pages || new_pages > pool.logical_page_capacity) {
        return false;
    }
    const std::uint32_t committed = pool.entitled_pages - old_pages - reclaimable_pages;
    return new_pages <= pool.page_group_count - committed;
}

struct KvPoolPair {
    KvPoolCounts text;
    KvPoolCounts backend;
};

struct KvLanePages {
    std::uint32_t text    = 0;
    std::uint32_t backend = 0;
};

[[nodiscard]] constexpr bool kv_pair_can_replace(const KvPoolPair& pool, const KvLanePages& old_pages, const KvLanePages& want) noexcept {
    return kv_pool_can_replace(pool.text, old_pages.text, want.text) && kv_pool_can_replace(pool.backend, old_pages.backend, want.backend);
}

[[nodiscard]] constexpr bool kv_pair_can_replace_after_eviction(const KvPoolPair& pool, const KvLanePages& old_pages,
                                                                const KvLanePages& reclaimable, const KvLanePages& want) noexcept {
    return kv_pool_can_replace_after_eviction(pool.text, old_pages.text, reclaimable.text, want.text) &&
           kv_pool_can_replace_after_eviction(pool.backend, old_pages.backend, reclaimable.backend, want.backend);
}

enum class KvAdmission : std::uint8_t {
    Admit,
    AdmitAfterEviction,
    Wait,
    TooLarge,
};

struct KvAdmissionDecision {
    KvAdmission verdict            = KvAdmission::TooLarge;
    bool binding_is_backend        = false;
    std::uint32_t want_pages       = 0;
    std::uint32_t pool_pages       = 0;
    std::uint32_t row_pages        = 0;
    std::uint32_t free_pages       = 0;
    std::uint32_t reclaimable_pages = 0;
};

namespace detail {

[[nodiscard]] constexpr KvAdmissionDecision kv_pool_decide(const KvPoolCounts& pool, bool backend, std::uint32_t old_pages,
                                                           std::uint32_t reclaimable, std::uint32_t want) noexcept {
    KvAdmissionDecision d;
    d.binding_is_backend = backend;
    d.want_pages         = want;
    d.pool_pages         = pool.page_group_count;
    d.row_pages          = pool.logical_page_capacity;
    d.free_pages         = kv_pool_free_pages(pool, old_pages);
    d.reclaimable_pages  = reclaimable;
    if (want > pool.logical_page_capacity || want > pool.page_group_count) {
        d.verdict = KvAdmission::TooLarge;
    } else if (kv_pool_can_replace(pool, old_pages, want)) {
        d.verdict = KvAdmission::Admit;
    } else if (kv_pool_can_replace_after_eviction(pool, old_pages, reclaimable, want)) {
        d.verdict = KvAdmission::AdmitAfterEviction;
    } else {
        d.verdict = KvAdmission::Wait;
    }
    return d;
}

[[nodiscard]] constexpr int kv_verdict_rank(KvAdmission v) noexcept {
    switch (v) {
    case KvAdmission::Admit: return 0;
    case KvAdmission::AdmitAfterEviction: return 1;
    case KvAdmission::Wait: return 2;
    case KvAdmission::TooLarge: return 3;
    }
    return 3;
}

}

[[nodiscard]] constexpr KvAdmissionDecision kv_pair_decide(const KvPoolPair& pool, const KvLanePages& old_pages, const KvLanePages& reclaimable,
                                                           const KvLanePages& want) noexcept {
    const KvAdmissionDecision text = detail::kv_pool_decide(pool.text, false, old_pages.text, reclaimable.text, want.text);
    const KvAdmissionDecision backend = detail::kv_pool_decide(pool.backend, true, old_pages.backend, reclaimable.backend, want.backend);
    return detail::kv_verdict_rank(backend.verdict) > detail::kv_verdict_rank(text.verdict) ? backend : text;
}

struct KvRetainedLane {
    std::uint32_t lane            = 0;
    KvLanePages pages;
    std::uint32_t retained_tokens = 0;
    std::uint64_t last_admit      = 0;
};

inline constexpr std::size_t kKvNoVictims = static_cast<std::size_t>(-1);

[[nodiscard]] inline std::size_t kv_pair_pick_victims(const KvPoolPair& pool, const KvLanePages& old_pages, const KvLanePages& want,
                                                      std::span<const KvRetainedLane> retained, std::span<KvRetainedLane> scratch,
                                                      std::span<std::uint32_t> out) noexcept {
    if (kv_pair_can_replace(pool, old_pages, want)) { return 0; }
    const std::size_t n = retained.size();
    if (scratch.size() < n || out.size() < n) { return kKvNoVictims; }
    std::copy(retained.begin(), retained.end(), scratch.begin());
    std::sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n), [](const KvRetainedLane& a, const KvRetainedLane& b) {
        if (a.retained_tokens != b.retained_tokens) { return a.retained_tokens < b.retained_tokens; }
        if (a.last_admit != b.last_admit) { return a.last_admit < b.last_admit; }
        return a.lane < b.lane;
    });
    KvLanePages reclaimed;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = scratch[i].lane;
        reclaimed.text += scratch[i].pages.text;
        reclaimed.backend += scratch[i].pages.backend;
        if (kv_pair_can_replace_after_eviction(pool, old_pages, reclaimed, want)) { return i + 1; }
    }
    return kKvNoVictims;
}

}
