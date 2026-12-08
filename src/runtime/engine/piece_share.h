#pragma once

#include "runtime/engine/unit_scheduler.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace starlight::runtime {

inline constexpr std::uint32_t kDefaultReadUsPerToken = 1000;

class PieceShare {
public:
    static constexpr int kMaxLanes = 32;

    explicit PieceShare(int lanes, SchedulerConfig cfg = {}) : lanes_(std::clamp(lanes, 1, kMaxLanes)), cfg_(cfg) {
        const std::uint32_t seed = cfg.first_read_us_per_token != 0U ? cfg.first_read_us_per_token : kDefaultReadUsPerToken;
        for (int l = 0; l < kMaxLanes; ++l) {
            w_[static_cast<std::size_t>(l)].lane              = static_cast<std::uint32_t>(l);
            w_[static_cast<std::size_t>(l)].read_us_per_token = seed;
        }
    }

    void ran_round(std::uint32_t writing_mask, std::uint64_t us) {
        apply_mask(writing_mask);
        charge_round(std::span<ChatWork>(w_.data(), static_cast<std::size_t>(lanes_)), std::max<std::uint64_t>(us, 1));
    }

    void begin_read(int lane, std::uint32_t read_tokens, std::uint32_t writing_mask) {
        if (!valid(lane)) { return; }
        apply_mask(writing_mask & ~(1U << lane));
        ChatWork& c = w_[static_cast<std::size_t>(lane)];
        c.read_left = read_tokens;
        c.phase     = read_tokens > 0 ? ChatPhase::Reading : ChatPhase::Writing;
        c.arrival   = ++arrivals_;
        on_work_arrives(std::span<ChatWork>(w_.data(), static_cast<std::size_t>(lanes_)), static_cast<std::size_t>(lane), kArrivalLeadUs);
    }

    [[nodiscard]] Unit next_unit(std::uint32_t writing_mask) {
        apply_mask(writing_mask);
        std::array<ChatWork, kMaxLanes> view = w_;
        for (int l = 0; l < lanes_; ++l) {
            ChatWork& c = view[static_cast<std::size_t>(l)];
            if (c.phase == ChatPhase::Reading && c.read_left == 0) { c.phase = ChatPhase::Idle; }
        }
        return choose_unit(std::span<const ChatWork>(view.data(), static_cast<std::size_t>(lanes_)), cfg_);
    }

    void piece_done(int lane, std::uint32_t tokens, std::uint64_t us) {
        if (!valid(lane)) { return; }
        ChatWork& c = w_[static_cast<std::size_t>(lane)];
        us          = std::max<std::uint64_t>(us, 1);
        charge_read(c, us);
        c.read_left -= std::min(tokens, c.read_left);
        if (tokens == 0) { return; }
        const std::uint64_t per_raw = (us + tokens / 2) / tokens;
        const std::uint32_t per     = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(per_raw, 1, 1'000'000));
        const std::size_t i         = static_cast<std::size_t>(lane);
        c.read_us_per_token         = measured_[i] ? static_cast<std::uint32_t>((3ULL * c.read_us_per_token + per) / 4) : per;
        c.read_us_per_token         = std::max<std::uint32_t>(c.read_us_per_token, 1U);
        measured_[i]                = true;
    }

    void reseed_read_rate(int lane, std::uint32_t us_per_token) {
        if (!valid(lane)) { return; }
        const std::size_t i         = static_cast<std::size_t>(lane);
        w_[i].read_us_per_token     = std::clamp<std::uint32_t>(us_per_token, 1U, 1'000'000U);
        measured_[i]                = true;
    }

    void read_finished(int lane) {
        if (!valid(lane)) { return; }
        ChatWork& c = w_[static_cast<std::size_t>(lane)];
        if (c.phase != ChatPhase::Reading) { return; }
        c.read_left = 0;
        c.phase     = ChatPhase::Writing;
    }

    void abandon(int lane) {
        if (!valid(lane)) { return; }
        ChatWork& c = w_[static_cast<std::size_t>(lane)];
        c.phase     = ChatPhase::Idle;
    }

    [[nodiscard]] bool read_ends_in_one_piece(int lane) const {
        if (!valid(lane)) { return false; }
        const ChatWork& c = w_[static_cast<std::size_t>(lane)];
        return c.phase == ChatPhase::Reading && c.read_left > 0 && piece_tokens(c, cfg_) == c.read_left;
    }

    [[nodiscard]] std::uint64_t charge_of(int lane) const { return valid(lane) ? w_[static_cast<std::size_t>(lane)].vruntime : 0; }

    [[nodiscard]] std::uint32_t read_rate_of(int lane) const { return valid(lane) ? w_[static_cast<std::size_t>(lane)].read_us_per_token : kDefaultReadUsPerToken; }

    [[nodiscard]] const SchedulerConfig& config() const noexcept { return cfg_; }
    void set_config(const SchedulerConfig& cfg) noexcept { cfg_ = cfg; }

private:
    [[nodiscard]] bool valid(int lane) const noexcept { return lane >= 0 && lane < lanes_; }

    void apply_mask(std::uint32_t mask) {
        const std::span<ChatWork> all(w_.data(), static_cast<std::size_t>(lanes_));
        for (int l = 0; l < lanes_; ++l) {
            ChatWork& c = w_[static_cast<std::size_t>(l)];
            if (c.phase == ChatPhase::Reading) { continue; }
            const bool writes = ((mask >> l) & 1U) != 0;
            if (writes && c.phase != ChatPhase::Writing) {
                c.phase   = ChatPhase::Writing;
                c.arrival = ++arrivals_;
                on_work_arrives(all, static_cast<std::size_t>(l), kArrivalLeadUs);
            } else if (!writes && c.phase == ChatPhase::Writing) {
                c.phase = ChatPhase::Idle;
            }
        }
    }

    int lanes_;
    SchedulerConfig cfg_;
    std::array<ChatWork, kMaxLanes> w_{};
    std::array<bool, kMaxLanes> measured_{};
    std::uint64_t arrivals_ = 0;
};

}
