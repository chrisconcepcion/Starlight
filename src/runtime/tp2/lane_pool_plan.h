#pragma once

#include "runtime/engine/kv_pool_admission.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace starlight::runtime::tp2 {

inline constexpr std::size_t kLanePoolMaxLanes = 8;

enum class LaneKind : std::uint8_t {
    Idle,
    Assigned,
    Running,
};

struct LanePoolLane {
    LaneKind kind                = LaneKind::Idle;
    std::uint32_t held_text      = 0;
    std::uint32_t held_backend   = 0;
    std::uint32_t retained_text  = 0;
    std::uint32_t retained_tokens = 0;
    std::uint64_t last_used      = 0;
};

struct LanePoolGeometry {
    std::uint32_t text_pool_pages    = 0;
    std::uint32_t backend_pool_pages = 0;
    std::uint32_t row_pages          = 0;
};

struct LanePoolTarget {
    std::uint32_t text    = 0;
    std::uint32_t backend = 0;
};

struct LanePoolPlan {
    KvAdmission verdict = KvAdmission::TooLarge;
    KvAdmissionDecision numbers;
    std::array<LanePoolTarget, kLanePoolMaxLanes> target{};
    std::uint32_t evict_mask = 0;
};

namespace detail {

[[nodiscard]] constexpr LanePoolTarget lane_pool_counted(const LanePoolLane& l) noexcept {
    if (l.kind == LaneKind::Running) { return {l.held_text, l.held_backend}; }
    const std::uint32_t kept = l.retained_text < l.held_text ? l.retained_text : l.held_text;
    return {kept, 0U};
}

}

[[nodiscard]] inline LanePoolPlan lane_pool_plan_take(const LanePoolGeometry& geo, std::span<const LanePoolLane> lanes, std::size_t lane,
                                                      const KvLanePages& want) noexcept {
    LanePoolPlan plan;
    const std::size_t n = lanes.size();
    if (n > kLanePoolMaxLanes || lane >= n) { return plan; }

    std::array<LanePoolTarget, kLanePoolMaxLanes> counted{};
    KvPoolPair pool;
    pool.text.page_group_count        = geo.text_pool_pages;
    pool.text.logical_page_capacity   = geo.row_pages;
    pool.backend.page_group_count     = geo.backend_pool_pages;
    pool.backend.logical_page_capacity = geo.row_pages;
    for (std::size_t i = 0; i < n; ++i) {
        counted[i] = detail::lane_pool_counted(lanes[i]);
        pool.text.entitled_pages += counted[i].text;
        pool.backend.entitled_pages += counted[i].backend;
    }
    const KvLanePages old_pages{counted[lane].text, counted[lane].backend};

    std::array<KvRetainedLane, kLanePoolMaxLanes> retained{};
    std::array<KvRetainedLane, kLanePoolMaxLanes> scratch{};
    std::array<std::uint32_t, kLanePoolMaxLanes> victims{};
    std::size_t candidates = 0;
    KvLanePages reclaimable;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == lane || lanes[i].kind != LaneKind::Idle || counted[i].text == 0) { continue; }
        retained[candidates++] = KvRetainedLane{.lane = static_cast<std::uint32_t>(i),
                                                .pages = KvLanePages{counted[i].text, 0U},
                                                .retained_tokens = lanes[i].retained_tokens,
                                                .last_admit = lanes[i].last_used};
        reclaimable.text += counted[i].text;
    }

    plan.numbers = kv_pair_decide(pool, old_pages, reclaimable, want);
    plan.verdict = plan.numbers.verdict;
    if (plan.verdict == KvAdmission::Wait || plan.verdict == KvAdmission::TooLarge) {
        for (std::size_t i = 0; i < n; ++i) { plan.target[i] = {lanes[i].held_text, lanes[i].held_backend}; }
        return plan;
    }

    std::size_t victim_count = 0;
    if (plan.verdict == KvAdmission::AdmitAfterEviction) {
        victim_count = kv_pair_pick_victims(pool, old_pages, want, std::span<const KvRetainedLane>(retained.data(), candidates),
                                            std::span<KvRetainedLane>(scratch.data(), candidates), std::span<std::uint32_t>(victims.data(), candidates));
        if (victim_count == kKvNoVictims) {
            plan.verdict = KvAdmission::Wait;
            for (std::size_t i = 0; i < n; ++i) { plan.target[i] = {lanes[i].held_text, lanes[i].held_backend}; }
            return plan;
        }
    }
    for (std::size_t i = 0; i < n; ++i) { plan.target[i] = counted[i]; }
    for (std::size_t v = 0; v < victim_count; ++v) {
        plan.target[victims[v]] = {0U, 0U};
        plan.evict_mask |= 1U << victims[v];
    }
    plan.target[lane] = {want.text, want.backend};
    return plan;
}

}
