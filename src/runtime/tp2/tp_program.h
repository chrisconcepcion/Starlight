#pragma once

#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "runtime/tp2/lane_pool_plan.h"
#include "runtime/tp2/tp_unit_port.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

struct TpProgramGeometry {
    std::uint32_t lanes = 1;
    LanePoolGeometry pool;
    std::uint32_t page_tokens = 16;
};

template <class Package, class Model>
class TpProgram {
public:
    using PreparedPrompt  = typename Package::PreparedPrompt;
    using RequestBasePlan = typename Package::RequestBasePlan;
    using RequestPlan     = typename Package::RequestPlan;

    TpProgram(Model& model, UnitPort& port, TpProgramGeometry geometry) : model_(model), port_(port), geometry_(geometry) {
        if (geometry_.lanes == 0 || geometry_.lanes > kLanePoolMaxLanes) { throw std::invalid_argument("the two-card program serves 1 to 8 lanes"); }
        if (geometry_.page_tokens == 0) { throw std::invalid_argument("a page holds at least one token"); }
        book_.assign(geometry_.lanes, LanePoolLane{});
        watch_.assign(geometry_.lanes, nullptr);
    }

    TpProgram(const TpProgram&)            = delete;
    TpProgram& operator=(const TpProgram&) = delete;

    [[nodiscard]] RequestBasePlan plan_request_base(const PreparedPrompt& prompt, const ResolvedExecutionOptions& options) { return model_.plan_base(prompt, options); }

    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt, const RequestBasePlan& base) { return model_.plan_lane(lane, prompt, base); }

    [[nodiscard]] AdmissionResources admission_capacity() const noexcept {
        return AdmissionResources{geometry_.lanes, geometry_.pool.text_pool_pages, geometry_.pool.backend_pool_pages};
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept { return verdict_of(lane, plan) == KvAdmission::Admit; }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane, const RequestPlan& plan) const noexcept {
        const KvAdmission v = verdict_of(lane, plan);
        return v == KvAdmission::Admit || v == KvAdmission::AdmitAfterEviction;
    }

    void watch_cancellation(std::uint32_t lane, const std::atomic<bool>* flag) noexcept {
        if (lane < watch_.size()) { watch_[lane] = flag; }
    }

    [[nodiscard]] static constexpr bool pending_clock_waits_for_reader() noexcept { return true; }

    [[nodiscard]] PrefillStepResult start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt, RequestPlan&& plan, TransientRegion) {
        check_lane(lane);
        const KvLanePages want = pages_wanted(plan);
        const LanePoolPlan take = lane_pool_plan_take(geometry_.pool, book_, lane, want);
        if (take.verdict != KvAdmission::Admit && take.verdict != KvAdmission::AdmitAfterEviction) {
            throw std::logic_error("the pool cannot hold a request the executor admitted (verdict " + std::to_string(static_cast<int>(take.verdict)) + ")");
        }
        for (std::uint32_t v = 0; v < geometry_.lanes; ++v) {
            if ((take.evict_mask >> v) & 1U) { evict_unit(v); }
        }
        UnitCommand c;
        c.kind    = PortUnitKind::Begin;
        c.lane    = lane;
        c.payload = model_.begin_payload(std::move(prompt), std::move(plan));
        c.cancel  = watch_[lane];
        watch_[lane] = nullptr;
        UnitReply r = port_.call(std::move(c));
        LanePoolLane& l = book_[lane];
        l.kind          = LaneKind::Running;
        l.held_text     = want.text;
        l.held_backend  = want.backend;
        l.retained_text = 0;
        l.retained_tokens = 0;
        l.last_used     = ++clock_;
        return r.step;
    }

    [[nodiscard]] PrefillStepResult advance_prefill_lane(std::uint32_t lane) {
        check_lane(lane);
        UnitCommand c;
        c.kind = PortUnitKind::Advance;
        c.lane = lane;
        return port_.call(std::move(c)).step;
    }

    void resolve_prefill_lane(std::uint32_t lane, bool terminal) {
        check_lane(lane);
        UnitCommand c;
        c.kind     = PortUnitKind::ResolveFirst;
        c.lane     = lane;
        c.terminal = terminal;
        const UnitReply r = port_.call(std::move(c));
        if (terminal) { become_idle(lane, r.lane_tokens.empty() ? 0U : r.lane_tokens[0]); }
    }

    [[nodiscard]] BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes, std::span<const RoundBudget> budgets) {
        UnitCommand c;
        c.kind = PortUnitKind::Round;
        c.lanes.assign(lanes.begin(), lanes.end());
        c.budgets.assign(budgets.begin(), budgets.end());
        return port_.call(std::move(c)).round;
    }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted, std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled) {
        UnitCommand c;
        c.kind = PortUnitKind::ResolveRound;
        c.lanes.assign(lanes.begin(), lanes.end());
        c.accepted.assign(accepted.begin(), accepted.end());
        c.terminal_rows.assign(terminal.begin(), terminal.end());
        c.cancelled_rows.assign(cancelled.begin(), cancelled.end());
        const UnitReply r = port_.call(std::move(c));
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (terminal[row] != 0 || cancelled[row] != 0) { become_idle(lanes[row], row < r.lane_tokens.size() ? r.lane_tokens[row] : 0U); }
        }
    }

    void abort_lane(std::uint32_t lane) noexcept {
        if (lane >= geometry_.lanes) { return; }
        try {
            UnitCommand c;
            c.kind = PortUnitKind::Abort;
            c.lane = lane;
            (void)port_.call(std::move(c));
        } catch (...) {
        }
        become_idle(lane, 0U);
    }

    void cancel_lane(std::uint32_t lane) noexcept {
        if (lane >= geometry_.lanes) { return; }
        std::uint32_t kept = 0;
        try {
            UnitCommand c;
            c.kind = PortUnitKind::Cancel;
            c.lane = lane;
            const UnitReply r = port_.call(std::move(c));
            kept              = r.lane_tokens.empty() ? 0U : r.lane_tokens[0];
        } catch (...) {
        }
        become_idle(lane, kept);
    }

    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept {
        return lane < geometry_.lanes && book_[lane].kind == LaneKind::Idle && book_[lane].retained_tokens > 0;
    }
    [[nodiscard]] std::uint32_t retained_lane_tokens(std::uint32_t lane) const noexcept {
        return lane < geometry_.lanes && book_[lane].kind == LaneKind::Idle ? book_[lane].retained_tokens : 0U;
    }
    void evict_retained_lane(std::uint32_t lane) noexcept {
        if (lane >= geometry_.lanes) { return; }
        try {
            evict_unit(lane);
        } catch (...) {
            book_[lane].held_text = book_[lane].retained_text = book_[lane].retained_tokens = 0;
        }
    }

    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept { return model_.timings(lane); }
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const noexcept { return model_.stats(lane); }
    [[nodiscard]] MemorySummary memory_summary() const noexcept { return model_.memory_summary(); }
    void reset_memory_peaks() noexcept { model_.reset_memory_peaks(); }

    [[nodiscard]] const LanePoolLane& book_lane(std::uint32_t lane) const { return book_.at(lane); }

private:
    void check_lane(std::uint32_t lane) const {
        if (lane >= geometry_.lanes) { throw std::out_of_range("lane " + std::to_string(lane) + " does not exist"); }
    }

    [[nodiscard]] static KvLanePages pages_wanted(const RequestPlan& plan) noexcept {
        const AdmissionResources& a = plan.summary().admission;
        return KvLanePages{a.main_kv_pages, a.backend_kv_pages};
    }

    [[nodiscard]] KvAdmission verdict_of(std::uint32_t lane, const RequestPlan& plan) const noexcept {
        if (lane >= geometry_.lanes) { return KvAdmission::TooLarge; }
        return lane_pool_plan_take(geometry_.pool, book_, lane, pages_wanted(plan)).verdict;
    }

    [[nodiscard]] std::uint32_t pages_of_tokens(std::uint32_t tokens) const noexcept { return (tokens + geometry_.page_tokens - 1) / geometry_.page_tokens; }

    void become_idle(std::uint32_t lane, std::uint32_t retained_tokens) noexcept {
        LanePoolLane& l = book_[lane];
        l.kind          = LaneKind::Idle;
        l.held_backend  = 0;
        l.retained_tokens = retained_tokens;
        l.retained_text = std::min(pages_of_tokens(retained_tokens), l.held_text);
        l.last_used     = ++clock_;
    }

    void evict_unit(std::uint32_t lane) {
        UnitCommand c;
        c.kind = PortUnitKind::Evict;
        c.lane = lane;
        (void)port_.call(std::move(c));
        LanePoolLane& l = book_[lane];
        l.held_text = l.held_backend = l.retained_text = l.retained_tokens = 0;
    }

    Model& model_;
    UnitPort& port_;
    TpProgramGeometry geometry_;
    std::vector<LanePoolLane> book_;
    std::vector<const std::atomic<bool>*> watch_;
    std::uint64_t clock_ = 0;
};

}
