#pragma once

#include "runtime/contract/types.h"
#include "runtime/tp2/tp_unit_port.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

struct SessionBoundary {
    std::uint32_t live_mask    = 0;
    std::uint32_t free_mask    = 0;
    int reading_lane           = -1;
};

struct SessionOrder {
    enum class Kind : std::uint8_t {
        Round,
        Begin,
        Advance,
        Evict,
        Abort,
        Cancel,
        Stop,
    };
    Kind kind = Kind::Stop;
    std::uint32_t lane = 0;
    std::vector<std::uint32_t> lanes;
    std::vector<RoundBudget> budgets;
    std::shared_ptr<void> payload;
    const std::atomic<bool>* cancel = nullptr;
};

struct SessionRound {
    std::span<const std::uint32_t> lanes;
    BatchedGeneratedRound words;
};

struct SessionRoundVerdict {
    std::vector<std::uint32_t> accepted;
    std::vector<std::uint8_t> terminal;
    std::vector<std::uint8_t> cancelled;
};

class TpSessionDriver {
public:
    using IdleUnit    = std::function<UnitReply(const UnitCommand&)>;
    using RetainedOf  = std::function<std::uint32_t(std::uint32_t lane)>;

    TpSessionDriver(UnitPort& port, IdleUnit idle_unit, RetainedOf retained_of) : port_(port), idle_unit_(std::move(idle_unit)), retained_of_(std::move(retained_of)) {}

    TpSessionDriver(const TpSessionDriver&)            = delete;
    TpSessionDriver& operator=(const TpSessionDriver&) = delete;

    [[nodiscard]] std::optional<SessionOrder> wait_session() {
        for (;;) {
            std::optional<UnitCommand> command = port_.wait();
            if (!command) { return std::nullopt; }
            taken_ = true;
            switch (command->kind) {
            case PortUnitKind::Begin: return order_of(std::move(*command));
            case PortUnitKind::Evict:
            case PortUnitKind::Abort:
            case PortUnitKind::Cancel: answer_idle_unit(*command); break;
            default:
                reply_error(std::make_exception_ptr(std::logic_error("the run that this lane was in is gone: a round or a read needs a live run")));
                break;
            }
        }
    }

    [[nodiscard]] SessionOrder next_order(const SessionBoundary& at) {
        flush_pending();
        (void)at;
        if (taken_) { throw std::logic_error("TpSessionDriver::next_order: the last order was not answered"); }
        for (;;) {
            if (stopping_) { return SessionOrder{}; }
            std::optional<UnitCommand> command = port_.wait();
            if (!command) {
                stopping_ = true;
                return SessionOrder{};
            }
            taken_ = true;
            switch (command->kind) {
            case PortUnitKind::Round:
            case PortUnitKind::Begin:
            case PortUnitKind::Advance:
            case PortUnitKind::Evict:
            case PortUnitKind::Abort:
            case PortUnitKind::Cancel: return order_of(std::move(*command));
            default:
                reply_error(std::make_exception_ptr(std::logic_error("a verdict arrived at a decision point: the executor and the runner disagree about what is in flight")));
                break;
            }
        }
    }

    void order_done(UnitReply reply) {
        require_taken("order_done");
        taken_ = false;
        port_.reply(std::move(reply));
    }

    [[nodiscard]] SessionRoundVerdict round_verdict(const SessionRound& round) {
        require_taken("round_verdict");
        UnitReply words;
        words.round = round.words;
        taken_      = false;
        port_.reply(std::move(words));
        const std::size_t rows = round.lanes.size();
        std::optional<UnitCommand> command = port_.wait();
        if (!command) {
            stopping_ = true;
            SessionRoundVerdict gone;
            gone.accepted.assign(rows, 0);
            for (std::size_t row = 0; row < rows && row < round.words.row_counts.size(); ++row) { gone.accepted[row] = static_cast<std::uint32_t>(std::max<std::int32_t>(0, round.words.row_counts[row])); }
            gone.terminal.assign(rows, 1);
            gone.cancelled.assign(rows, 1);
            return gone;
        }
        taken_ = true;
        if (command->kind != PortUnitKind::ResolveRound || command->accepted.size() != rows || command->terminal_rows.size() != rows || command->cancelled_rows.size() != rows) {
            reply_error(std::make_exception_ptr(std::logic_error("the verdict of a round does not match the round (rows or kind)")));
            SessionRoundVerdict refused;
            refused.accepted.assign(rows, 0);
            refused.terminal.assign(rows, 1);
            refused.cancelled.assign(rows, 1);
            return refused;
        }
        SessionRoundVerdict verdict;
        verdict.accepted  = std::move(command->accepted);
        verdict.terminal  = std::move(command->terminal_rows);
        verdict.cancelled = std::move(command->cancelled_rows);
        pending_          = Pending{PendingKind::Round, std::vector<std::uint32_t>(round.lanes.begin(), round.lanes.end())};
        return verdict;
    }

    [[nodiscard]] bool first_verdict(std::uint32_t lane, const PrefillStepResult& step) {
        require_taken("first_verdict");
        UnitReply out;
        out.step = step;
        taken_   = false;
        port_.reply(std::move(out));
        std::optional<UnitCommand> command = port_.wait();
        if (!command) {
            stopping_ = true;
            return true;
        }
        taken_ = true;
        if (command->kind != PortUnitKind::ResolveFirst || command->lane != lane) {
            reply_error(std::make_exception_ptr(std::logic_error("the verdict of a first word does not match the read (kind or lane)")));
            return true;
        }
        if (!command->terminal) {
            UnitReply keeps;
            keeps.lane_tokens.push_back(0U);
            taken_ = false;
            port_.reply(std::move(keeps));
            return false;
        }
        pending_ = Pending{PendingKind::First, {lane}};
        return command->terminal;
    }

    void fail(std::exception_ptr error) noexcept {
        pending_ = Pending{};
        if (taken_) { reply_error(error); }
    }

    void end_session() { flush_pending(); }

    [[nodiscard]] bool stopping() const noexcept { return stopping_; }

private:
    enum class PendingKind : std::uint8_t { None, Round, First };
    struct Pending {
        PendingKind kind = PendingKind::None;
        std::vector<std::uint32_t> lanes;
    };

    [[nodiscard]] static SessionOrder order_of(UnitCommand&& c) {
        SessionOrder o;
        o.lane = c.lane;
        switch (c.kind) {
        case PortUnitKind::Round:   o.kind = SessionOrder::Kind::Round; break;
        case PortUnitKind::Begin:   o.kind = SessionOrder::Kind::Begin; break;
        case PortUnitKind::Advance: o.kind = SessionOrder::Kind::Advance; break;
        case PortUnitKind::Evict:   o.kind = SessionOrder::Kind::Evict; break;
        case PortUnitKind::Abort:   o.kind = SessionOrder::Kind::Abort; break;
        case PortUnitKind::Cancel:  o.kind = SessionOrder::Kind::Cancel; break;
        default: throw std::logic_error("a verdict is not an order");
        }
        o.lanes   = std::move(c.lanes);
        o.budgets = std::move(c.budgets);
        o.payload = std::move(c.payload);
        o.cancel  = c.cancel;
        return o;
    }

    void require_taken(const char* what) const {
        if (!taken_) { throw std::logic_error(std::string("TpSessionDriver::") + what + ": no command is waiting for an answer"); }
    }

    void reply_error(std::exception_ptr error) noexcept {
        taken_ = false;
        UnitReply r;
        r.error = std::move(error);
        try {
            port_.reply(std::move(r));
        } catch (...) {
        }
    }

    void answer_idle_unit(const UnitCommand& command) {
        UnitReply r;
        try {
            r = idle_unit_(command);
        } catch (...) {
            r.error = std::current_exception();
        }
        taken_ = false;
        port_.reply(std::move(r));
    }

    void flush_pending() {
        if (pending_.kind == PendingKind::None) { return; }
        UnitReply r;
        for (std::uint32_t lane : pending_.lanes) { r.lane_tokens.push_back(retained_of_ ? retained_of_(lane) : 0U); }
        pending_ = Pending{};
        taken_   = false;
        port_.reply(std::move(r));
    }

    UnitPort& port_;
    IdleUnit idle_unit_;
    RetainedOf retained_of_;
    bool taken_    = false;
    bool stopping_ = false;
    Pending pending_;
};

}
