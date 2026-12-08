#pragma once

#include "starlight/types.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace starlight::runtime::tp2 {

struct TpLaneNumbers {
    double prefill_ms         = 0.0;
    double decode_seconds     = 0.0;
    long rounds               = 0;
    long accepted_drafts      = 0;
    long extra_drafted_tokens = 0;
};

class TpLaneReports {
public:
    TpLaneReports(std::size_t lanes, int mtp_k, SpeculativeBackend backend) : mtp_k_(mtp_k), backend_(backend), numbers_(lanes) {}

    TpLaneReports(const TpLaneReports&)            = delete;
    TpLaneReports& operator=(const TpLaneReports&) = delete;

    void record(std::size_t lane, const TpLaneNumbers& numbers) {
        std::lock_guard lock(mutex_);
        if (lane < numbers_.size()) { numbers_[lane] = numbers; }
    }

    void clear(std::size_t lane) {
        std::lock_guard lock(mutex_);
        if (lane < numbers_.size()) { numbers_[lane] = TpLaneNumbers{}; }
    }

    [[nodiscard]] GenerationTimings timings(std::size_t lane) const noexcept {
        GenerationTimings t;
        std::lock_guard lock(mutex_);
        if (lane >= numbers_.size()) { return t; }
        const TpLaneNumbers& n = numbers_[lane];
        t.prefill_seconds      = n.prefill_ms / 1000.0;
        t.decode_seconds       = n.decode_seconds;
        return t;
    }

    [[nodiscard]] SpeculativeStats stats(std::size_t lane) const noexcept {
        SpeculativeStats s;
        if (mtp_k_ <= 0) { return s; }
        std::lock_guard lock(mutex_);
        if (lane >= numbers_.size()) { return s; }
        const TpLaneNumbers& n = numbers_[lane];
        s.backend         = backend_ != SpeculativeBackend::None ? backend_ : SpeculativeBackend::Mtp;
        s.enabled         = true;
        s.draft_window    = static_cast<std::uint32_t>(mtp_k_);
        s.rounds          = static_cast<std::uint64_t>(n.rounds);
        s.drafted_tokens  = static_cast<std::uint64_t>(n.rounds * mtp_k_ + n.extra_drafted_tokens);
        s.accepted_tokens = static_cast<std::uint64_t>(n.accepted_drafts);
        return s;
    }

private:
    int mtp_k_;
    SpeculativeBackend backend_;
    mutable std::mutex mutex_;
    std::vector<TpLaneNumbers> numbers_;
};

}
