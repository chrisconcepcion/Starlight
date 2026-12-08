#pragma once

#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/tp2_rounds.h"
#include "runtime/tp2/tp_qwen_instance.h"
#include "runtime/tp2/tp_session.h"
#include "runtime/tp2/tp_unit_port.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

struct TpExecutorRouteConfig {
    TpBackend* backend                              = nullptr;
    starlight::targets::qwen3_6::Frontend* frontend = nullptr;
    EngineOptions options;
    TpQwenPlanner planner;
    TpProgramGeometry geometry;
    KvCapacityResolution resolution;
    std::optional<SchedulerConfig> share;
    TpQwenModelHooks hooks;
    std::uint32_t read_piece_tokens = 0;
};

class TpExecutorRoute {
public:
    explicit TpExecutorRoute(TpExecutorRouteConfig config)
        : backend_(*config.backend),
          lanes_(config.geometry.lanes),
          read_piece_tokens_(config.read_piece_tokens),
          driver_(port_, [this](const UnitCommand& command) { return idle_unit(command); }, [this](std::uint32_t lane) -> std::uint32_t { return route_->mirror().retained_tokens(lane); }) {
        if (config.backend == nullptr || config.frontend == nullptr) { throw std::invalid_argument("the executor route needs the backend and the frontend"); }
        route_  = std::make_unique<TpQwenRoute>(*config.frontend, std::move(config.planner), port_, config.geometry, config.options, std::move(config.hooks), config.resolution, config.share);
        thread_ = std::thread([this] { main(); });
    }

    ~TpExecutorRoute() {
        port_.close();
        if (thread_.joinable()) { thread_.join(); }
        route_.reset();
    }

    TpExecutorRoute(const TpExecutorRoute&)            = delete;
    TpExecutorRoute& operator=(const TpExecutorRoute&) = delete;

    [[nodiscard]] ConcurrentExecutor<TpQwenInstance>& executor() noexcept { return route_->executor(); }
    [[nodiscard]] TpQwenRoute& route() noexcept { return *route_; }

private:
    UnitReply idle_unit(const UnitCommand& command) {
        UnitReply reply;
        const std::uint32_t lane = command.lane;
        if (lane >= lanes_) { return reply; }
        switch (command.kind) {
        case PortUnitKind::Evict:
            evict_mask_.fetch_or(1u << lane);
            route_->mirror().clear(lane);
            break;
        case PortUnitKind::Abort:
            for (int r = 0; r < backend_.world(); ++r) {
                auto& ledger = backend_.rank(r).lane_cache;
                if (lane < ledger.size()) {
                    ledger[lane].cache_valid             = false;
                    ledger[lane].kvarn_prefix_snap.valid = false;
                }
            }
            evict_mask_.fetch_and(~(1u << lane));
            route_->mirror().clear(lane);
            break;
        case PortUnitKind::Cancel:
            reply.lane_tokens.push_back(route_->mirror().retained_tokens(lane));
            break;
        default: break;
        }
        return reply;
    }

    void main() {
        for (;;) {
            std::optional<SessionOrder> first;
            try {
                first = driver_.wait_session();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[tp2] executor route: the session thread cannot wait for a chat (%s): it stops\n", e.what());
                break;
            }
            if (!first) { break; }
            try {
                run_session(*first);
            } catch (...) {
                try { throw; } catch (const std::exception& e) {
                    std::fprintf(stderr, "[tp2] executor route: the run ended with an error: %s\n", e.what());
                } catch (...) { std::fprintf(stderr, "[tp2] executor route: the run ended with an unknown error\n"); }
                driver_.fail(std::current_exception());
            }
            driver_.end_session();
        }
    }

    void run_session(const SessionOrder& first) {
        const std::uint32_t lane = first.lane;
        if (lane >= lanes_ || first.payload == nullptr) { throw std::logic_error("the first order of a session names no lane or carries no request"); }
        const auto* request = static_cast<const TpRequestConfig*>(first.payload.get());
        std::vector<TpRequestConfig> requests(lanes_);
        std::vector<TokenCallback> callbacks(lanes_, TokenCallback([](const int*, int) {}));
        for (std::uint32_t l = 0; l < lanes_; ++l) {
            requests[l]                   = *request;
            requests[l].prefill_progress  = nullptr;
            if (l != lane) {
                requests[l].prompt_tokens.clear();
                requests[l].max_output_tokens = 0;
            }
        }
        const std::uint32_t all_lanes = lanes_ >= 32 ? 0xFFFFFFFFu : ((1u << lanes_) - 1u);
        BatchedRunHooks hooks;
        hooks.session           = &driver_;
        hooks.start_free_mask   = all_lanes & ~(1u << lane);
        hooks.start_evict_mask  = evict_mask_.exchange(0u);
        hooks.read_piece_tokens = read_piece_tokens_;
        hooks.start_cancel      = first.cancel;
        hooks.lane_done = [this](std::size_t l, TpRunStats&& stats) {
            route_->reports().record(l, TpLaneNumbers{stats.prefill_ms, stats.decode_seconds, stats.rounds, stats.accepted_drafts, stats.extra_drafted_tokens});
        };
        hooks.lane_cache_changed = [this](std::size_t l) {
            auto& ledger = backend_.rank(0).lane_cache;
            if (l < ledger.size()) { route_->mirror().refresh(l, ledger[l]); }
        };
        const std::size_t gives_back = route_ != nullptr ? static_cast<std::size_t>(route_->mirror().claim(lane, request_ledger(*request))) : 0U;
        std::printf("[tp2] join: chat 1 of 1 starts the run in lane %u (that lane's memory gives back %zu of its %zu prompt tokens; the runner's own restore point is in the lines that follow), %u lane(s) free for the chats that follow\n", lane,
                    gives_back, request->prompt_tokens.size(), lanes_ - 1U);
        std::fflush(stdout);
        (void)run_tp2_requests_batched(backend_, requests, callbacks, {}, false, nullptr, &hooks);
    }

    TpBackend& backend_;
    const std::uint32_t lanes_;
    const std::uint32_t read_piece_tokens_;
    UnitPort port_;
    TpSessionDriver driver_;
    std::atomic<std::uint32_t> evict_mask_{0};
    std::unique_ptr<TpQwenRoute> route_;
    std::thread thread_;
};

}
