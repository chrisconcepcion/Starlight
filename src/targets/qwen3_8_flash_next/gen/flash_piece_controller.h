#pragma once

#include "runtime/engine/lane_choice.h"
#include "runtime/engine/piece_share.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace starlight::flash_next::multichat {

inline constexpr std::uint64_t kWriterSilenceBoundUs = 1'500'000ULL;
inline constexpr std::uint64_t kTp2SplitPieceUsDefault = 850'000ULL;
#if defined(STARLIGHT_FN_GFX1100)
inline constexpr std::uint64_t kNoWriterSoloPieceUsDefault = 1'400'000ULL;
inline constexpr std::uint64_t kNoWriterReadPieceUsDefault = 1'400'000ULL;
#else
inline constexpr std::uint64_t kNoWriterSoloPieceUsDefault = 4'500'000ULL;
inline constexpr std::uint64_t kNoWriterReadPieceUsDefault = 4'000'000ULL;
#endif

inline bool short_read_first_default() noexcept {
    const char* v = std::getenv("STARLIGHT_FN_SHORT_FIRST");
#if defined(STARLIGHT_FN_GFX1100)
    return !(v && v[0] == '0');
#else
    return v && v[0] == '1';
#endif
}

inline constexpr std::uint64_t kDefaultWriterGraceUs = 0ULL;

inline starlight::runtime::SchedulerConfig default_flash_5070ti_scheduler_config(
    std::uint32_t prefill_chunk = 1024) noexcept {
    const std::uint32_t chunk = (prefill_chunk >= 64U) ? (prefill_chunk & ~63U) : 1024U;
    auto env_u32 = [](const char* name, std::uint32_t def) noexcept -> std::uint32_t {
        const char* v = std::getenv(name);
        if (!v || !v[0]) return def;
        const long parsed = std::atol(v);
        return parsed > 0 ? static_cast<std::uint32_t>(parsed) : def;
    };
    starlight::runtime::SchedulerConfig cfg{};
    const std::uint32_t default_min = std::min(chunk, 256U);
    const std::uint32_t min_tok = env_u32("STARLIGHT_FN_PIECE_MIN", default_min);
    cfg.target_piece_us  = env_u32("STARLIGHT_FN_TARGET_PIECE_US", 1'000'000U);
    cfg.min_piece_tokens = std::min(chunk, (min_tok >= 64U) ? (min_tok & ~63U) : 64U);
    const std::uint32_t default_first = 1000U;
    cfg.max_piece_tokens = chunk;
    cfg.piece_alignment  = 64;
    cfg.write_lead_us    = env_u32("STARLIGHT_FN_WRITE_LEAD_US", std::max<std::uint32_t>(1'000'000U, cfg.target_piece_us + 400'000U));
    cfg.first_read_us_per_token = env_u32("STARLIGHT_FN_FIRST_READ_US", default_first);
    return cfg;
}

struct LaneSlotMeta {
    bool busy = false;
    bool writing = false;
    bool rate_measured = false;
    bool jumped = false;
    bool ever_admitted = false;
    bool ever_finished = false;
    bool cancel_in_flight = false;
    std::uint64_t job_id = 0;
    std::uint32_t remaining_tokens = 0;
    std::uint32_t retained_tokens = 0;
    std::uint64_t last_admit = 0;
    std::chrono::steady_clock::time_point last_finish_at{};
    std::string owner_key;
};

class FlashPieceController {
public:
    explicit FlashPieceController(int n_lanes,
                                  std::uint32_t prefill_chunk = 1024)
        : n_lanes_(std::clamp(n_lanes, 1, starlight::runtime::PieceShare::kMaxLanes)),
          cfg_(default_flash_5070ti_scheduler_config(prefill_chunk)),
          share_(n_lanes_, cfg_),
          meta_(static_cast<std::size_t>(n_lanes_)),
          short_first_(short_read_first_default()),
          short_read_max_tokens_(cfg_.min_piece_tokens),
          since_write_us_(static_cast<std::size_t>(n_lanes_), kNeverWrote) {
        grace_us_ = kDefaultWriterGraceUs;
        if (const char* g = std::getenv("STARLIGHT_FN_WRITER_GRACE_US"); g && g[0]) {
            char* end = nullptr;
            errno = 0;
            const long long parsed = std::strtoll(g, &end, 10);
            if (end != g && *end == '\0' && errno == 0 && parsed >= 0) {
                grace_us_ = std::min(static_cast<std::uint64_t>(parsed), kNeverWrote);
            }
        }
    }

    void enable_adaptive_no_writer_caps(std::uint32_t solo_cap,
                                        std::uint32_t multi_read_cap,
                                        std::uint64_t solo_max_us = kNoWriterSoloPieceUsDefault,
                                        std::uint64_t multi_max_us = kNoWriterReadPieceUsDefault) noexcept {
        adaptive_no_writer_ = true;
        solo_read_cap_ = std::max<std::uint32_t>(64U, solo_cap & ~63U);
        multi_read_cap_ = std::max<std::uint32_t>(64U, multi_read_cap & ~63U);
        solo_max_us_ = solo_max_us;
        multi_max_us_ = multi_max_us;
    }

    std::string describe() const {
        const auto& pc = config();
        std::string s = "piece target " + std::to_string(pc.target_piece_us) + " us, smallest " + std::to_string(pc.min_piece_tokens) +
                        " tokens, largest with a writer " + std::to_string(pc.max_piece_tokens) + " tokens, a lane that has measured nothing is sized at " +
                        std::to_string(pc.first_read_us_per_token) + " us a token, writing lead " + std::to_string(pc.write_lead_us) + " us";
        if (adaptive_no_writer_) {
            s += ", with nobody writing: solo " + std::to_string(solo_read_cap_) + " tokens or " + std::to_string(solo_max_us_) + " us, several readers " +
                 std::to_string(multi_read_cap_) + " tokens or " + std::to_string(multi_max_us_) + " us, only after " + std::to_string(grace_us_) +
                 " us of reading without a writing round of another chat";
        }
        return s;
    }

    void set_writer_active_bounds(std::uint32_t min_piece,
                                  std::uint32_t target_us,
                                  std::uint32_t cold_probe_tokens) noexcept {
        auto cfg = share_.config();
        if (min_piece >= 64U) {
            cfg.min_piece_tokens = std::min(cfg.max_piece_tokens, min_piece & ~63U);
        }
        if (target_us > 0U) cfg.target_piece_us = target_us;
        share_.set_config(cfg);
        if (cold_probe_tokens >= 64U) {
            cold_probe_override_ = true;
            cold_probe_max_ = cold_probe_tokens & ~63U;
        }
    }

    int num_lanes() const noexcept { return n_lanes_; }

    int active_count() const noexcept {
        int n = 0;
        for (const auto& m : meta_) {
            if (m.busy) ++n;
        }
        return n;
    }

    bool has_free_lane() const noexcept {
        for (const auto& m : meta_) {
            if (!m.busy) return true;
        }
        return false;
    }

    bool any_busy() const noexcept {
        for (const auto& m : meta_) {
            if (m.busy) return true;
        }
        return false;
    }

    std::uint32_t writing_mask() const noexcept {
        std::uint32_t mask = 0;
        for (int i = 0; i < n_lanes_; ++i) {
            if (meta_[static_cast<std::size_t>(i)].busy &&
                meta_[static_cast<std::size_t>(i)].writing) {
                mask |= (1U << i);
            }
        }
        return mask;
    }

    int pick_free_lane(const std::vector<std::uint32_t>& reuse_per_lane,
                       const std::string& api_key = "") const noexcept {
        int best = -1;
        int best_tier = -1;
        starlight::runtime::LaneCandidate best_cand{};
        for (int i = 0; i < n_lanes_; ++i) {
            const auto& m = meta_[static_cast<std::size_t>(i)];
            if (m.busy) continue;
            int tier = 1;
            if (!api_key.empty()) {
                if (m.owner_key == api_key) tier = 2;
                else if (m.owner_key.empty()) tier = 1;
                else tier = 0;
            }
            starlight::runtime::LaneCandidate cand{};
            cand.lane = static_cast<std::uint32_t>(i);
            cand.reuse = (static_cast<std::size_t>(i) < reuse_per_lane.size())
                             ? reuse_per_lane[static_cast<std::size_t>(i)]
                             : 0U;
            cand.retained_tokens = m.retained_tokens;
            cand.last_admit = m.last_admit;
            if (best < 0 || tier > best_tier ||
                (tier == best_tier && starlight::runtime::lane_choice_prefers(cand, best_cand))) {
                best = i;
                best_tier = tier;
                best_cand = cand;
            }
        }
        return best;
    }

    void admit(int lane,
               std::uint64_t job_id,
               std::uint32_t prompt_remaining,
               const std::string& api_key = "") noexcept {
        if (lane < 0 || lane >= n_lanes_) return;
        const std::uint32_t prev_mask = writing_mask();
        auto& m = meta_[static_cast<std::size_t>(lane)];
        m.busy = true;
        m.writing = (prompt_remaining == 0);
        m.ever_admitted = true;
        m.cancel_in_flight = false;
        m.job_id = job_id;
        m.remaining_tokens = prompt_remaining;
        m.last_admit = ++admit_seq_;
        if (prompt_remaining > 0) m.rate_measured = false;
        m.jumped = false;
        if (!api_key.empty()) m.owner_key = api_key;
        share_.begin_read(lane, prompt_remaining, prev_mask);
    }

    void short_read_first(starlight::runtime::Unit& u) noexcept {
        if (!short_first_ || u.kind != starlight::runtime::UnitKind::ReadPiece) return;
        auto& first = meta_[static_cast<std::size_t>(u.lane)];
        if (first.rate_measured || first.jumped || first.remaining_tokens <= u.tokens) return;
        int best = -1;
        for (int l = 0; l < n_lanes_; ++l) {
            if (l == static_cast<int>(u.lane)) continue;
            const auto& m = meta_[static_cast<std::size_t>(l)];
            if (!m.busy || m.writing || m.rate_measured || m.cancel_in_flight) continue;
            if (m.remaining_tokens == 0 || m.remaining_tokens > short_read_max_tokens_ || m.remaining_tokens >= u.tokens) continue;
            if (best < 0 || m.remaining_tokens < meta_[static_cast<std::size_t>(best)].remaining_tokens ||
                (m.remaining_tokens == meta_[static_cast<std::size_t>(best)].remaining_tokens &&
                 m.last_admit < meta_[static_cast<std::size_t>(best)].last_admit)) {
                best = l;
            }
        }
        if (best < 0) return;
        first.jumped = true;
        u.lane = static_cast<std::uint32_t>(best);
        u.tokens = meta_[static_cast<std::size_t>(best)].remaining_tokens;
    }

    void mark_cancel_in_flight(int lane) noexcept {
        if (lane < 0 || lane >= n_lanes_) return;
        auto& m = meta_[static_cast<std::size_t>(lane)];
        if (!m.busy || m.cancel_in_flight) return;
        m.cancel_in_flight = true;
        m.writing = false;
        share_.abandon(lane);
    }

    starlight::runtime::Unit next_unit() noexcept {
        const std::uint32_t wmask = writing_mask();
        starlight::runtime::Unit u = share_.next_unit(wmask);
        if (u.kind == starlight::runtime::UnitKind::ReadPiece &&
            meta_[static_cast<std::size_t>(u.lane)].cancel_in_flight) {
            return {};
        }
        short_read_first(u);
        if (u.kind == starlight::runtime::UnitKind::ReadPiece && wmask != 0 &&
            !meta_[static_cast<std::size_t>(u.lane)].rate_measured) {
            const std::uint32_t cold_probe_cap = std::clamp<std::uint32_t>(share_.config().min_piece_tokens, 256U, 512U);
            u.tokens = std::min<std::uint32_t>(u.tokens, cold_probe_cap);
            if (cold_probe_override_ && cold_probe_max_ < u.tokens) u.tokens = cold_probe_max_;
        } else if (adaptive_no_writer_ && u.kind == starlight::runtime::UnitKind::ReadPiece && wmask == 0) {
            bool other_recent_finish = false;
            const int active = active_count();
            const auto now = std::chrono::steady_clock::now();
            for (int j = 0; j < n_lanes_; ++j) {
                if (static_cast<std::uint32_t>(j) == u.lane) continue;
                const auto& om = meta_[static_cast<std::size_t>(j)];
                if (grace_us_ == 0 && om.ever_finished && (now - om.last_finish_at) < std::chrono::seconds(5)) {
                    other_recent_finish = true;
                    break;
                }
            }
            if (other_lanes_since_write_us(u.lane) >= grace_us_) {
                const bool solo = (active <= 1) && !other_recent_finish;
                std::uint32_t cap = solo ? solo_read_cap_
                                         : (other_recent_finish ? std::min(multi_read_cap_, share_.config().max_piece_tokens) : multi_read_cap_);
                const std::uint64_t time_budget = solo ? solo_max_us_
                                                       : (other_recent_finish ? std::min<std::uint64_t>(multi_max_us_, share_.config().target_piece_us) : multi_max_us_);
                if (time_budget > 0) {
                    const std::uint32_t us_per_tok = std::max<std::uint32_t>(1U, share_.read_rate_of(u.lane));
                    const std::uint64_t max_by_time = std::max<std::uint64_t>(u.tokens, time_budget / us_per_tok);
                    cap = std::min<std::uint32_t>(cap, static_cast<std::uint32_t>(std::min<std::uint64_t>(cap, max_by_time)));
                }
                const std::uint32_t rem = meta_[static_cast<std::size_t>(u.lane)].remaining_tokens;
                if (cap > u.tokens && rem > u.tokens) {
                    const std::uint32_t want = std::min(cap, rem);
                    const std::uint32_t aligned = (want < rem) ? (want & ~63U) : want;
                    u.tokens = (aligned > u.tokens) ? aligned : want;
                }
            }
        }
        return u;
    }

    void record_read_piece(int lane,
                           std::uint32_t tokens_done,
                           std::uint64_t elapsed_us,
                           bool prompt_complete) noexcept {
        if (lane < 0 || lane >= n_lanes_) return;
        auto& m = meta_[static_cast<std::size_t>(lane)];
        const bool was_measured = m.rate_measured;
        m.remaining_tokens -= std::min(tokens_done, m.remaining_tokens);
        if (tokens_done > 0) m.rate_measured = true;
        for (auto& clock : since_write_us_) clock = (elapsed_us >= kNeverWrote - clock) ? kNeverWrote : clock + elapsed_us;
        share_.piece_done(lane, tokens_done, elapsed_us);
        if (!was_measured && tokens_done > 0) {
            const std::uint64_t per_raw = (std::max<std::uint64_t>(elapsed_us, 1ULL) + tokens_done / 2ULL) / tokens_done;
            std::uint32_t per = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(per_raw, 1ULL, 1'000'000ULL));
            const auto& cfg = share_.config();
            const std::uint32_t next_step = tokens_done + cfg.piece_alignment;
            if (tokens_done < cfg.max_piece_tokens && next_step <= cfg.max_piece_tokens &&
                elapsed_us <= (static_cast<std::uint64_t>(cfg.target_piece_us) * 9ULL) / 10ULL) {
                const std::uint32_t step_per = std::max<std::uint32_t>(1U, cfg.target_piece_us / next_step);
                if (per > step_per) per = step_per;
            }
            share_.reseed_read_rate(lane, per);
        } else if (tokens_done > 0 && tokens_done <= share_.config().min_piece_tokens &&
                   elapsed_us <= (static_cast<std::uint64_t>(share_.config().target_piece_us) * 7ULL) / 10ULL) {
            const auto& cfg = share_.config();
            const std::uint32_t dbl_step = std::min<std::uint32_t>(
                cfg.max_piece_tokens, std::max<std::uint32_t>(tokens_done + cfg.piece_alignment, tokens_done * 2U));
            if (tokens_done < cfg.max_piece_tokens && dbl_step > tokens_done) {
                const std::uint64_t per_raw = (std::max<std::uint64_t>(elapsed_us, 1ULL) + tokens_done / 2ULL) / tokens_done;
                const std::uint32_t floor_per = std::max<std::uint32_t>(1U, cfg.target_piece_us / dbl_step);
                const std::uint32_t want_per = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    1'000'000ULL, std::max<std::uint64_t>(per_raw, floor_per)));
                if (share_.read_rate_of(lane) > want_per) {
                    share_.reseed_read_rate(lane, want_per);
                }
            }
        }
        if (prompt_complete) {
            share_.read_finished(lane);
            m.writing = true;
            m.remaining_tokens = 0;
        }
    }

    void record_write_round(std::uint64_t elapsed_us) noexcept {
        const std::uint32_t wmask = writing_mask();
        for (int i = 0; i < n_lanes_; ++i) {
            if (wmask & (1U << i)) since_write_us_[static_cast<std::size_t>(i)] = 0;
        }
        share_.ran_round(wmask, elapsed_us);
    }

    void finish_or_cancel(int lane, std::uint32_t retained_tokens = 0) noexcept {
        if (lane < 0 || lane >= n_lanes_) return;
        share_.abandon(lane);
        auto& m = meta_[static_cast<std::size_t>(lane)];
        m.busy = false;
        m.writing = false;
        m.cancel_in_flight = false;
        m.job_id = 0;
        m.remaining_tokens = 0;
        m.retained_tokens = retained_tokens;
        m.ever_finished = true;
        m.last_finish_at = std::chrono::steady_clock::now();
    }

    void clear_retained(int lane) noexcept {
        if (lane < 0 || lane >= n_lanes_) return;
        auto& m = meta_[static_cast<std::size_t>(lane)];
        m.retained_tokens = 0;
        m.ever_finished = false;
        m.owner_key.clear();
    }

    const LaneSlotMeta& lane_meta(int lane) const noexcept {
        return meta_[static_cast<std::size_t>(lane)];
    }
    const starlight::runtime::PieceShare& share() const noexcept { return share_; }
    const starlight::runtime::SchedulerConfig& config() const noexcept { return share_.config(); }

    std::uint64_t other_lanes_since_write_us(int lane) const noexcept {
        std::uint64_t best = kNeverWrote;
        for (int i = 0; i < n_lanes_; ++i) {
            if (i != lane) best = std::min(best, since_write_us_[static_cast<std::size_t>(i)]);
        }
        return best;
    }

private:
    static constexpr std::uint64_t kNeverWrote = ~0ULL / 4;
    int n_lanes_;
    starlight::runtime::SchedulerConfig cfg_;
    starlight::runtime::PieceShare share_;
    std::vector<LaneSlotMeta> meta_;
    bool short_first_ = true;
    std::uint32_t short_read_max_tokens_ = 512U;
    std::vector<std::uint64_t> since_write_us_;
    std::uint64_t grace_us_ = 0;
    std::uint64_t admit_seq_ = 0;
    bool adaptive_no_writer_ = false;
    std::uint32_t solo_read_cap_ = 16384U;
    std::uint32_t multi_read_cap_ = 8192U;
    std::uint64_t solo_max_us_ = 4'500'000ULL;
    std::uint64_t multi_max_us_ = 4'000'000ULL;
    bool cold_probe_override_ = false;
    std::uint32_t cold_probe_max_ = 512U;
};

}
