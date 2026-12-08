#include "core/buffer_refusal.h"
#include "runtime/engine/concurrent_executor.h"
#include "runtime/tp2/tp_program.h"
#include "runtime/tp2/tp_session.h"
#include "runtime/tp2/tp_unit_port.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::runtime;

int g_failed = 0;
int g_checks = 0;
const char* g_rig = "toy program";

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]: %s\n", g_rig, what.c_str());
    }
}

constexpr int kEos = 2;
constexpr std::uint32_t kPageTokens = 16;
constexpr std::uint32_t kChunk = 32;

int next_word(int before, int place) { return 100 + ((before * 13 + place * 7 + 5) % 800); }

std::uint32_t pages_for(std::uint32_t tokens) { return (tokens + kPageTokens - 1) / kPageTokens; }

std::uint32_t read_steps(std::uint32_t tokens_to_read) { return std::max<std::uint32_t>(1, (tokens_to_read + kChunk - 1) / kChunk); }

struct FakePrompt {
    std::vector<int> tokens;
};

struct FakePublished {
    std::vector<OutputDelta> deltas;
    [[nodiscard]] bool empty() const noexcept { return deltas.empty(); }
    auto begin() { return deltas.begin(); }
    auto end() { return deltas.end(); }
};

class FakeOutputSession {
public:
    FakeOutputSession() = default;
    explicit FakeOutputSession(StopPolicy stop) : stop_(std::move(stop)) {}

    OutputDecision preview(std::span<const TokenId> tokens, std::uint32_t budget_remaining, FinishReason limit_reason) {
        pending_.clear();
        OutputDecision decision;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const TokenId token = tokens[i];
            decision.accepted_tokens = static_cast<std::uint32_t>(i + 1);
            if (token == kEos) {
                decision.finish_reason = FinishReason::StopToken;
                return decision;
            }
            const std::string word = "w" + std::to_string(token) + " ";
            for (const StopString& s : stop_.strings) {
                if (word == s.text) {
                    decision.finish_reason = FinishReason::StopString;
                    return decision;
                }
            }
            pending_ += word;
            if (decision.accepted_tokens == budget_remaining) {
                decision.finish_reason = limit_reason;
                return decision;
            }
        }
        return decision;
    }

    OutputDecision preview_terminal(FinishReason reason) {
        pending_.clear();
        OutputDecision decision;
        decision.finish_reason = reason;
        return decision;
    }

    FakePublished commit_preview() noexcept {
        FakePublished out;
        if (!pending_.empty()) { out.deltas.push_back(OutputDelta{OutputChannel::Content, std::move(pending_)}); }
        pending_.clear();
        return out;
    }

    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return 0; }

private:
    StopPolicy stop_;
    std::string pending_;
};

struct FakeFrontend {
    [[nodiscard]] FakeOutputSession make_output_session(const FakePrompt&, const StopPolicy& stop, const OutputOptions&) const {
        return FakeOutputSession(stop);
    }
};

struct FakePlan {
    RequestPlanSummary value;
    [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return value; }
};

class FakeProgram {
public:
    struct Config {
        std::uint32_t lanes = 2;
        std::uint32_t pages_total = 64;
        std::uint32_t max_context = 1024;
        std::uint32_t spec_rows = 1;
        std::uint32_t step_delay_ms = 0;
        std::uint32_t round_delay_ms = 0;
        bool whole_reads = false;
        bool hold_pending_clock = false;
    };

    explicit FakeProgram(Config config) : config_(config), lanes_(config.lanes) {}

    FakePlan plan_request_base(const FakePrompt& prompt, const ResolvedExecutionOptions& options) {
        wait_gate();
        const std::uint32_t prompt_tokens = static_cast<std::uint32_t>(prompt.tokens.size());
        if (prompt_tokens == 0 || prompt_tokens >= config_.max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded, "the prompt does not fit the window of the toy model");
        }
        FakePlan plan;
        RequestPlanSummary& s = plan.value;
        s.prompt_tokens = prompt_tokens;
        s.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t room = config_.max_context - prompt_tokens;
        s.effective_output_tokens = std::min(options.requested_output_tokens, room);
        s.effective_limit_reason = options.requested_output_tokens <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
        s.transient_bytes = 64;
        s.transient_alignment = 16;
        s.admission = AdmissionResources{1, pages_for(prompt_tokens + s.effective_output_tokens), 0};
        s.service_work_quanta = read_steps(prompt_tokens) + s.effective_output_tokens;
        return plan;
    }

    FakePlan plan_request_for_lane(std::uint32_t lane, const FakePrompt& prompt, const FakePlan& base) {
        FakePlan plan = base;
        const std::vector<int>& kept = lanes_[lane].memory;
        std::uint32_t common = 0;
        while (common < kept.size() && common < prompt.tokens.size() && kept[common] == prompt.tokens[common]) { ++common; }
        plan.value.reusable_prompt_tokens = std::min<std::uint32_t>(common, plan.value.prompt_tokens - 1);
        plan.value.service_work_quanta =
            read_steps(plan.value.prompt_tokens - plan.value.reusable_prompt_tokens) + plan.value.effective_output_tokens;
        return plan;
    }

    [[nodiscard]] AdmissionResources admission_capacity() const noexcept { return AdmissionResources{config_.lanes, config_.pages_total, 0}; }
    [[nodiscard]] std::uint32_t lane_count() const noexcept { return config_.lanes; }
    [[nodiscard]] bool whole_reads() const noexcept { return config_.whole_reads; }

    [[nodiscard]] bool pending_clock_waits_for_reader() const noexcept { return config_.hold_pending_clock; }

    void watch_cancellation(std::uint32_t lane, const std::atomic<bool>* flag) noexcept {
        std::lock_guard lock(mutex_);
        watched_[lane % watched_.size()] = flag;
    }
    [[nodiscard]] bool watched_flag_set(std::uint32_t lane) const {
        std::lock_guard lock(mutex_);
        const std::atomic<bool>* f = watched_[lane % watched_.size()];
        return f != nullptr && f->load(std::memory_order_acquire);
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const FakePlan& plan) const noexcept {
        return pages_held_by_others(lane, true) + plan.value.admission.main_kv_pages <= config_.pages_total;
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane, const FakePlan& plan) const noexcept {
        return pages_held_by_others(lane, false) + plan.value.admission.main_kv_pages <= config_.pages_total;
    }

    PrefillStepResult start_prefill_lane(std::uint32_t lane, FakePrompt&& prompt, FakePlan&& plan, TransientRegion) {
        record("start L" + std::to_string(lane) + " reuse=" + std::to_string(plan.value.reusable_prompt_tokens));
        Lane& l = lanes_[lane];
        l.active = true;
        l.prompt = std::move(prompt.tokens);
        l.reserved_pages = plan.value.admission.main_kv_pages;
        l.reused = plan.value.reusable_prompt_tokens;
        l.memory.resize(l.reused);
        l.cursor = l.reused;
        l.answer_words = static_cast<std::uint32_t>(l.prompt.back());
        l.committed = 0;
        return read_step(lane);
    }

    PrefillStepResult advance_prefill_lane(std::uint32_t lane) {
        record("step L" + std::to_string(lane));
        return read_step(lane);
    }

    void resolve_prefill_lane(std::uint32_t lane, bool terminal) {
        record(std::string("first L") + std::to_string(lane) + (terminal ? " final" : ""));
        Lane& l = lanes_[lane];
        if (!terminal) {
            l.memory.push_back(l.first[0]);
            l.committed = 1;
            l.last = l.first[0];
        } else {
            finish(lane);
        }
    }

    BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes, std::span<const RoundBudget> budgets) {
        std::string who = "round [";
        for (std::size_t i = 0; i < lanes.size(); ++i) { who += (i ? "," : "") + std::to_string(lanes[i]); }
        record(who + "]");
        {
            std::lock_guard lock(mutex_);
            max_rows_in_a_round_ = std::max(max_rows_in_a_round_, lanes.size());
            if (refuse_next_round_) {
                refuse_next_round_ = false;
                throw BufferRefusal("toy.round", 1, 0, 0);
            }
        }
        if (config_.round_delay_ms > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(config_.round_delay_ms)); }
        const std::uint32_t stride = config_.spec_rows;
        round_tokens_.assign(stride * lanes.size(), 0);
        round_counts_.assign(lanes.size(), 0);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const Lane& l = lanes_[lanes[row]];
            std::uint32_t licensed = std::min(stride, budgets[row].generated_tokens_remaining);
            if (stride > 1) { licensed = std::min<std::uint32_t>(licensed, 1 + (round_counter_ + static_cast<std::uint32_t>(row)) % stride); }
            int before = l.last;
            std::uint32_t count = 0;
            for (; count < licensed; ++count) {
                const std::uint32_t place = l.committed + count;
                const int word = place == l.answer_words ? kEos : next_word(before, static_cast<int>(place));
                round_tokens_[row * stride + count] = word;
                before = word;
                if (word == kEos) {
                    ++count;
                    break;
                }
            }
            round_counts_[row] = static_cast<std::int32_t>(count);
        }
        ++round_counter_;
        BatchedGeneratedRound round;
        round.tokens = round_tokens_;
        round.row_counts = stride > 1 ? std::span<const std::int32_t>(round_counts_) : std::span<const std::int32_t>();
        round.row_stride = stride;
        return round;
    }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            Lane& l = lanes_[lanes[row]];
            record("resolve L" + std::to_string(lanes[row]) + " accepted=" + std::to_string(accepted[row]) + (terminal[row] ? " final" : "") +
                   (cancelled[row] ? " cancelled" : ""));
            if (cancelled[row]) {
                l.active = false;
                continue;
            }
            for (std::uint32_t k = 0; k < accepted[row]; ++k) {
                const int word = round_tokens_[row * config_.spec_rows + k];
                if (word != kEos) { l.memory.push_back(word); }
                l.last = word;
            }
            l.committed += accepted[row];
            if (terminal[row]) { finish(lanes[row]); }
        }
    }

    void abort_lane(std::uint32_t lane) noexcept {
        record("abort L" + std::to_string(lane));
        Lane& l = lanes_[lane];
        l.active = false;
        l.memory.clear();
    }

    void cancel_lane(std::uint32_t lane) noexcept {
        record("cancel L" + std::to_string(lane));
        Lane& l = lanes_[lane];
        const bool reading = l.active && l.cursor < l.prompt.size();
        l.active = false;
        if (reading) { l.memory.clear(); }
    }

    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept { return !lanes_[lane].active && !lanes_[lane].memory.empty(); }
    [[nodiscard]] std::uint32_t retained_lane_tokens(std::uint32_t lane) const noexcept {
        return lanes_[lane].active ? 0U : static_cast<std::uint32_t>(lanes_[lane].memory.size());
    }
    void evict_retained_lane(std::uint32_t lane) noexcept {
        record("evict L" + std::to_string(lane));
        lanes_[lane].memory.clear();
    }

    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t) const noexcept { return {}; }
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept { return {}; }
    [[nodiscard]] MemorySummary memory_summary() const noexcept { return {}; }
    void reset_memory_peaks() noexcept {}

    void close_gate() {
        std::lock_guard lock(mutex_);
        gate_open_ = false;
    }
    void open_gate() {
        {
            std::lock_guard lock(mutex_);
            gate_open_ = true;
        }
        gate_cv_.notify_all();
    }
    void refuse_next_round() {
        std::lock_guard lock(mutex_);
        refuse_next_round_ = true;
    }
    [[nodiscard]] std::vector<std::string> events() const {
        std::lock_guard lock(mutex_);
        return events_;
    }
    [[nodiscard]] std::size_t most_lanes_in_a_round() const {
        std::lock_guard lock(mutex_);
        return max_rows_in_a_round_;
    }
    [[nodiscard]] std::uint32_t retained(std::uint32_t lane) const { return retained_lane_tokens(lane); }

private:
    struct Lane {
        std::vector<int> memory;
        bool active = false;
        std::vector<int> prompt;
        std::size_t cursor = 0;
        std::uint32_t reserved_pages = 0;
        std::uint32_t reused = 0;
        std::uint32_t answer_words = 0;
        std::uint32_t committed = 0;
        int last = 0;
        std::vector<TokenId> first = std::vector<TokenId>(1, 0);
    };

    PrefillStepResult read_step(std::uint32_t lane) {
        if (config_.step_delay_ms > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(config_.step_delay_ms)); }
        Lane& l = lanes_[lane];
        const std::size_t n = std::min<std::size_t>(kChunk, l.prompt.size() - l.cursor);
        l.memory.insert(l.memory.end(), l.prompt.begin() + static_cast<std::ptrdiff_t>(l.cursor), l.prompt.begin() + static_cast<std::ptrdiff_t>(l.cursor + n));
        l.cursor += n;
        PrefillStepResult step;
        step.processed_prompt_tokens = static_cast<std::uint32_t>(n);
        if (l.cursor == l.prompt.size()) {
            l.first[0] = l.answer_words == 0 ? kEos : next_word(l.prompt.back(), 0);
            l.last = l.prompt.back();
            step.complete = true;
            step.summary.prompt_tokens = static_cast<std::uint32_t>(l.prompt.size());
            step.summary.reused_prompt_tokens = l.reused;
            step.summary.prefix_reuse_path = l.reused > 0 ? PrefixReusePath::RestoreLaneCache : PrefixReusePath::FullReset;
            step.round.tokens = std::span<const TokenId>(l.first);
        }
        return step;
    }

    void finish(std::uint32_t lane) {
        Lane& l = lanes_[lane];
        l.active = false;
    }

    [[nodiscard]] std::uint32_t pages_held_by_others(std::uint32_t lane, bool count_retained) const noexcept {
        std::uint32_t pages = 0;
        for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
            if (i == lane) { continue; }
            if (lanes_[i].active) {
                pages += lanes_[i].reserved_pages;
            } else if (count_retained) {
                pages += pages_for(static_cast<std::uint32_t>(lanes_[i].memory.size()));
            }
        }
        return pages;
    }

    void record(std::string line) {
        std::lock_guard lock(mutex_);
        events_.push_back(std::move(line));
    }

    void wait_gate() {
        std::unique_lock lock(mutex_);
        gate_cv_.wait(lock, [&] { return gate_open_; });
    }

    Config config_;
    std::vector<Lane> lanes_;
    std::vector<TokenId> round_tokens_;
    std::vector<std::int32_t> round_counts_;
    std::uint32_t round_counter_ = 0;
    mutable std::mutex mutex_;
    std::condition_variable gate_cv_;
    bool gate_open_ = true;
    bool refuse_next_round_ = false;
    std::size_t max_rows_in_a_round_ = 0;
    std::vector<std::string> events_;
    std::array<const std::atomic<bool>*, 8> watched_{};
};

struct FakeRequestMemory {
    void activate(std::size_t, std::size_t) {}
    void deactivate() noexcept {}
    [[nodiscard]] TransientRegion region() const noexcept { return {}; }
    [[nodiscard]] ArenaMemorySummary summary() const noexcept { return {}; }
    void reset_peak() noexcept {}
};

struct FakePackage {
    using Program = FakeProgram;
    using RequestBasePlan = FakePlan;
    using RequestPlan = FakePlan;
    using PreparedPrompt = FakePrompt;
    using OutputSession = FakeOutputSession;
    using PublishedOutput = FakePublished;
};

struct WaitNotes {
    mutable std::atomic<int> waits{0};
    mutable std::atomic<std::uint32_t> waits_needs{0}, waits_capacity{0}, waits_held{0};
    void request_waits(const AdmissionResources& needs, const AdmissionResources& capacity, std::uint32_t held) const {
        waits_needs.store(needs.main_kv_pages);
        waits_capacity.store(capacity.main_kv_pages);
        waits_held.store(held);
        waits.fetch_add(1);
    }
};

struct FakeInstance : WaitNotes {
    using Package = FakePackage;
    struct Loaded {
        FakeFrontend frontend;
    };
    explicit FakeInstance(FakeProgram::Config config) : program(std::make_unique<FakeProgram>(config)), loaded(std::make_unique<Loaded>()) {}
    std::unique_ptr<FakeProgram> program;
    std::unique_ptr<Loaded> loaded;
    FakeRequestMemory request_memory;
    KvCapacityResolution kv_capacity_resolution;
    std::optional<SchedulerConfig> share;
    [[nodiscard]] std::optional<SchedulerConfig> share_config() const { return share; }
    void bind_worker_thread(int) const noexcept {}
};

struct ToyBeginPayload {
    FakePrompt prompt;
    FakePlan plan;
};

struct ToyModel {
    explicit ToyModel(FakeProgram& card) : card_(card) {}
    FakePlan plan_base(const FakePrompt& prompt, const ResolvedExecutionOptions& options) { return card_.plan_request_base(prompt, options); }
    FakePlan plan_lane(std::uint32_t lane, const FakePrompt& prompt, const FakePlan& base) { return card_.plan_request_for_lane(lane, prompt, base); }
    std::shared_ptr<void> begin_payload(FakePrompt&& prompt, FakePlan&& plan) { return std::make_shared<ToyBeginPayload>(ToyBeginPayload{std::move(prompt), std::move(plan)}); }
    GenerationTimings timings(std::uint32_t lane) const noexcept { return card_.generation_timings_lane(lane); }
    SpeculativeStats stats(std::uint32_t lane) const noexcept { return card_.speculative_stats_lane(lane); }
    MemorySummary memory_summary() const noexcept { return card_.memory_summary(); }
    void reset_memory_peaks() noexcept { card_.reset_memory_peaks(); }
    FakeProgram& card_;
};

class ToyRunner {
public:
    ToyRunner(FakeProgram& card, tp2::UnitPort& port) : card_(card), port_(port), thread_([this] { run(); }) {}
    ~ToyRunner() {
        port_.close();
        thread_.join();
    }
    ToyRunner(const ToyRunner&)            = delete;
    ToyRunner& operator=(const ToyRunner&) = delete;

private:
    void run() {
        while (auto command = port_.wait()) {
            tp2::UnitReply reply;
            try {
                reply = handle(*command);
            } catch (...) {
                reply.error = std::current_exception();
            }
            port_.reply(std::move(reply));
        }
    }

    tp2::UnitReply handle(tp2::UnitCommand& c) {
        tp2::UnitReply r;
        switch (c.kind) {
        case tp2::PortUnitKind::Begin: {
            auto payload = std::static_pointer_cast<ToyBeginPayload>(c.payload);
            r.step       = card_.start_prefill_lane(c.lane, std::move(payload->prompt), std::move(payload->plan), TransientRegion{});
            break;
        }
        case tp2::PortUnitKind::Advance: r.step = card_.advance_prefill_lane(c.lane); break;
        case tp2::PortUnitKind::ResolveFirst:
            card_.resolve_prefill_lane(c.lane, c.terminal);
            r.lane_tokens = {card_.retained(c.lane)};
            break;
        case tp2::PortUnitKind::Round: r.round = card_.decode_batch(c.lanes, c.budgets); break;
        case tp2::PortUnitKind::ResolveRound:
            card_.resolve_pending_batch(c.lanes, c.accepted, c.terminal_rows, c.cancelled_rows);
            for (std::uint32_t lane : c.lanes) { r.lane_tokens.push_back(card_.retained(lane)); }
            break;
        case tp2::PortUnitKind::Cancel:
            card_.cancel_lane(c.lane);
            r.lane_tokens = {card_.retained(c.lane)};
            break;
        case tp2::PortUnitKind::Abort: card_.abort_lane(c.lane); break;
        case tp2::PortUnitKind::Evict: card_.evict_retained_lane(c.lane); break;
        }
        return r;
    }

    FakeProgram& card_;
    tp2::UnitPort& port_;
    std::thread thread_;
};

class SessionToyRunner {
public:
    SessionToyRunner(FakeProgram& card, tp2::UnitPort& port)
        : card_(card),
          port_(port),
          driver_(port, [this](const tp2::UnitCommand& c) { return idle_unit(c); }, [this](std::uint32_t lane) { return card_.retained(lane); }),
          thread_([this] { run(); }) {}
    ~SessionToyRunner() {
        port_.close();
        thread_.join();
    }
    SessionToyRunner(const SessionToyRunner&)            = delete;
    SessionToyRunner& operator=(const SessionToyRunner&) = delete;

    [[nodiscard]] std::size_t sessions() const { return sessions_.load(); }
    [[nodiscard]] bool ranks_agreed() const { return ranks_agreed_.load(); }
    [[nodiscard]] const void* last_begin_cancel() const { return last_begin_cancel_.load(); }

private:
    using Kind = tp2::SessionOrder::Kind;

    void run() {
        while (auto first = driver_.wait_session()) {
            sessions_.fetch_add(1);
            try {
                run_session(std::move(*first));
            } catch (...) {
                driver_.fail(std::current_exception());
            }
            driver_.end_session();
        }
    }

    tp2::UnitReply idle_unit(const tp2::UnitCommand& c) {
        tp2::UnitReply r;
        switch (c.kind) {
        case tp2::PortUnitKind::Evict: card_.evict_retained_lane(c.lane); r.lane_tokens = {0}; break;
        case tp2::PortUnitKind::Abort: card_.abort_lane(c.lane); break;
        case tp2::PortUnitKind::Cancel: card_.cancel_lane(c.lane); r.lane_tokens = {card_.retained(c.lane)}; break;
        default: throw std::logic_error("not a unit of an idle lane");
        }
        return r;
    }

    struct Published {
        Kind kind = Kind::Stop;
        std::uint32_t lane = 0;
        bool over = false;
    };

    void run_session(tp2::SessionOrder first) {
        std::barrier<> bar(2);
        Published shared;
        std::vector<Published> seen0, seen1;
        std::thread rank1([&] {
            for (;;) {
                bar.arrive_and_wait();
                const Published p = shared;
                if (p.over) { return; }
                seen1.push_back(p);
                bar.arrive_and_wait();
            }
        });
        const auto publish = [&](Kind kind, std::uint32_t lane) {
            shared = Published{kind, lane, false};
            seen0.push_back(shared);
            bar.arrive_and_wait();
            bar.arrive_and_wait();
        };
        std::exception_ptr error;
        try {
            session_loop(std::move(first), publish);
        } catch (...) {
            error = std::current_exception();
        }
        shared = Published{Kind::Stop, 0, true};
        bar.arrive_and_wait();
        rank1.join();
        bool same = seen0.size() == seen1.size();
        for (std::size_t i = 0; same && i < seen0.size(); ++i) { same = seen0[i].kind == seen1[i].kind && seen0[i].lane == seen1[i].lane; }
        if (!same) { ranks_agreed_.store(false); }
        if (error) { std::rethrow_exception(error); }
    }

    template <class Publish>
    void session_loop(tp2::SessionOrder first, Publish&& publish) {
        std::uint32_t live = 0;
        int reading        = -1;
        const auto lane_bit = [](std::uint32_t lane) { return 1U << lane; };
        const std::uint32_t all = (1U << card_lanes()) - 1U;

        const auto first_word = [&](std::uint32_t lane, const PrefillStepResult& step) {
            const bool terminal = driver_.first_verdict(lane, step);
            card_.resolve_prefill_lane(lane, terminal);
            if (!terminal) { live |= lane_bit(lane); }
            if (reading == static_cast<int>(lane)) { reading = -1; }
        };
        const auto begin = [&](const tp2::SessionOrder& order, bool whole) {
            last_begin_cancel_.store(order.cancel);
            auto payload      = std::static_pointer_cast<ToyBeginPayload>(order.payload);
            PrefillStepResult step = card_.start_prefill_lane(order.lane, std::move(payload->prompt), std::move(payload->plan), TransientRegion{});
            if (whole || card_.whole_reads()) {
                std::uint32_t read = step.processed_prompt_tokens;
                while (!step.complete) {
                    if (order.cancel != nullptr && order.cancel->load(std::memory_order_acquire)) { break; }
                    step = card_.advance_prefill_lane(order.lane);
                    read += step.processed_prompt_tokens;
                }
                step.processed_prompt_tokens = read;
            }
            if (step.complete) {
                first_word(order.lane, step);
            } else {
                reading = static_cast<int>(order.lane);
                tp2::UnitReply r;
                r.step = step;
                driver_.order_done(std::move(r));
            }
        };

        publish(Kind::Begin, first.lane);
        begin(first, true);

        while (live != 0U || reading >= 0) {
            const tp2::SessionBoundary at{live, all & ~live & ~(reading >= 0 ? lane_bit(static_cast<std::uint32_t>(reading)) : 0U), reading};
            tp2::SessionOrder order = driver_.next_order(at);
            publish(order.kind, order.lane);
            switch (order.kind) {
            case Kind::Stop:
                for (std::uint32_t lane = 0; lane < card_lanes(); ++lane) {
                    if ((live & lane_bit(lane)) != 0U || reading == static_cast<int>(lane)) { card_.cancel_lane(lane); }
                }
                return;
            case Kind::Begin:
                if (reading >= 0 || (live & lane_bit(order.lane)) != 0U) { throw std::logic_error("a chat was started in a lane that is not free (or while another is read)"); }
                begin(order, false);
                break;
            case Kind::Advance: {
                if (reading != static_cast<int>(order.lane)) { throw std::logic_error("the next step of a read that is not in flight"); }
                const PrefillStepResult step = card_.advance_prefill_lane(order.lane);
                if (step.complete) {
                    first_word(order.lane, step);
                } else {
                    tp2::UnitReply r;
                    r.step = step;
                    driver_.order_done(std::move(r));
                }
                break;
            }
            case Kind::Round: {
                std::uint32_t named = 0;
                for (std::uint32_t lane : order.lanes) { named |= lane_bit(lane); }
                if (named != live) { throw std::logic_error("a round is for every lane that writes, not for some"); }
                tp2::SessionRound report;
                BatchedGeneratedRound words;
                try {
                    words = card_.decode_batch(order.lanes, order.budgets);
                } catch (...) {
                    throw;
                }
                report.lanes = order.lanes;
                report.words = words;
                const tp2::SessionRoundVerdict v = driver_.round_verdict(report);
                card_.resolve_pending_batch(order.lanes, v.accepted, v.terminal, v.cancelled);
                for (std::size_t row = 0; row < order.lanes.size(); ++row) {
                    if (v.terminal[row] != 0 || v.cancelled[row] != 0) { live &= ~lane_bit(order.lanes[row]); }
                }
                break;
            }
            case Kind::Evict: {
                card_.evict_retained_lane(order.lane);
                tp2::UnitReply r;
                r.lane_tokens = {0};
                driver_.order_done(std::move(r));
                break;
            }
            case Kind::Abort: {
                card_.abort_lane(order.lane);
                live &= ~lane_bit(order.lane);
                if (reading == static_cast<int>(order.lane)) { reading = -1; }
                driver_.order_done(tp2::UnitReply{});
                break;
            }
            case Kind::Cancel: {
                card_.cancel_lane(order.lane);
                live &= ~lane_bit(order.lane);
                if (reading == static_cast<int>(order.lane)) { reading = -1; }
                tp2::UnitReply r;
                r.lane_tokens = {card_.retained(order.lane)};
                driver_.order_done(std::move(r));
                break;
            }
            }
        }
    }

    [[nodiscard]] std::uint32_t card_lanes() const { return card_.lane_count(); }

    FakeProgram& card_;
    tp2::UnitPort& port_;
    tp2::TpSessionDriver driver_;
    std::atomic<std::size_t> sessions_{0};
    std::atomic<bool> ranks_agreed_{true};
    std::atomic<const void*> last_begin_cancel_{nullptr};
    std::thread thread_;
};

tp2::TpProgramGeometry toy_geometry(const FakeProgram::Config& c) {
    tp2::TpProgramGeometry g;
    g.lanes                     = c.lanes;
    g.pool.text_pool_pages      = c.pages_total;
    g.pool.backend_pool_pages   = 0;
    g.pool.row_pages            = c.pages_total;
    g.page_tokens               = kPageTokens;
    return g;
}

struct TpToyProgram : tp2::TpProgram<FakePackage, ToyModel> {
    TpToyProgram(FakeProgram& card, ToyModel& model, tp2::UnitPort& port, const FakeProgram::Config& c)
        : tp2::TpProgram<FakePackage, ToyModel>(model, port, toy_geometry(c)), card_(card) {}
    void close_gate() { card_.close_gate(); }
    void open_gate() { card_.open_gate(); }
    void refuse_next_round() { card_.refuse_next_round(); }
    [[nodiscard]] std::vector<std::string> events() const { return card_.events(); }
    [[nodiscard]] std::size_t most_lanes_in_a_round() const { return card_.most_lanes_in_a_round(); }
    [[nodiscard]] std::uint32_t retained(std::uint32_t lane) const { return retained_lane_tokens(lane); }
    FakeProgram& card_;
};

struct TpToyPackage {
    using Program         = TpToyProgram;
    using RequestBasePlan = FakePlan;
    using RequestPlan     = FakePlan;
    using PreparedPrompt  = FakePrompt;
    using OutputSession   = FakeOutputSession;
    using PublishedOutput = FakePublished;
};

template <class Runner>
struct TpToyInstanceOf : WaitNotes {
    using Package = TpToyPackage;
    struct Loaded {
        FakeFrontend frontend;
    };
    explicit TpToyInstanceOf(FakeProgram::Config config)
        : card(config), model(card), runner(card, port), program(std::make_unique<TpToyProgram>(card, model, port, config)), loaded(std::make_unique<Loaded>()) {}
    FakeProgram card;
    ToyModel model;
    tp2::UnitPort port;
    Runner runner;
    std::unique_ptr<TpToyProgram> program;
    std::unique_ptr<Loaded> loaded;
    FakeRequestMemory request_memory;
    KvCapacityResolution kv_capacity_resolution;
    void bind_worker_thread(int) const noexcept {}
};

using TpToyInstance      = TpToyInstanceOf<ToyRunner>;
using SessionToyInstance = TpToyInstanceOf<SessionToyRunner>;

struct FakeRig {
    using Instance = FakeInstance;
    static constexpr const char* name = "toy program";
};
struct TpToyRig {
    using Instance = TpToyInstance;
    static constexpr const char* name = "two-card program over the port";
};
struct SessionToyRig {
    using Instance = SessionToyInstance;
    static constexpr const char* name = "two-card program over the port, driven by sessions of two rank threads";
};

#define RIG_TYPES using Instance = typename Rig::Instance; using Executor = ConcurrentExecutor<Instance>; (void)sizeof(Executor*); (void)sizeof(Instance*)

EngineOptions options_for(std::uint32_t lanes, std::uint32_t pending = 8, std::uint32_t timeout_ms = 30000) {
    EngineOptions o;
    o.device = 0;
    o.max_concurrency = lanes;
    o.max_pending_requests = pending;
    o.pending_timeout_ms = timeout_ms;
    return o;
}

FakePrompt prompt_of(std::uint32_t length, int answer_words, int seed = 7) {
    FakePrompt p;
    for (std::uint32_t i = 0; i + 1 < length; ++i) { p.tokens.push_back(10 + static_cast<int>((seed * 31 + i * 17) % 80)); }
    p.tokens.push_back(answer_words);
    return p;
}

FakePrompt continued(const FakePrompt& before, const GenerationResult& answer, int answer_words, std::uint32_t extra = 4) {
    FakePrompt p = before;
    for (TokenId t : answer.generated_token_ids) {
        if (t != kEos) { p.tokens.push_back(t); }
    }
    for (std::uint32_t i = 0; i < extra; ++i) { p.tokens.push_back(40 + static_cast<int>(i)); }
    p.tokens.push_back(answer_words);
    return p;
}

ResolvedRequestOptions request_options(std::uint32_t output_tokens, StopPolicy stop = {}) {
    ResolvedRequestOptions o;
    o.execution.requested_output_tokens = output_tokens;
    o.stop = std::move(stop);
    return o;
}

struct Outcome {
    GenerationResult result;
    std::exception_ptr error;
    std::string streamed;
};

struct CollectingSink final : OutputSink {
    std::string text;
    void publish(OutputDelta delta) override { text += delta.text; }
};

template <class Ex>
typename Ex::Submission submit(Ex& ex, const FakePrompt& prompt, std::uint32_t output_tokens, StopPolicy stop = {},
                               typename Ex::Clock::time_point deadline = {}) {
    FakePrompt copy = prompt;
    PromptSummary summary;
    summary.prompt_tokens = static_cast<std::uint32_t>(copy.tokens.size());
    return ex.submit(std::move(copy), summary, 0.0, request_options(output_tokens, std::move(stop)), deadline);
}

template <class Sub>
Outcome finish_request(Sub submission, const CancellationView& cancellation = {}) {
    Outcome out;
    CollectingSink sink;
    try {
        out.result = submission.wait(&sink, cancellation);
    } catch (...) {
        out.error = std::current_exception();
    }
    out.streamed = sink.text;
    return out;
}

template <class Ex>
Outcome run_one(Ex& ex, const FakePrompt& prompt, std::uint32_t output_tokens, StopPolicy stop = {}) {
    return finish_request(submit(ex, prompt, output_tokens, std::move(stop)));
}

std::vector<int> expected_answer(const FakePrompt& prompt, std::uint32_t limit) {
    std::vector<int> words;
    const std::uint32_t n = static_cast<std::uint32_t>(prompt.tokens.back());
    int before = prompt.tokens.back();
    for (std::uint32_t place = 0; place < n && words.size() < limit; ++place) {
        before = next_word(before, static_cast<int>(place));
        words.push_back(before);
    }
    return words;
}

std::string text_of(const std::vector<int>& words) {
    std::string s;
    for (int w : words) { s += "w" + std::to_string(w) + " "; }
    return s;
}

bool failed_with(const Outcome& o, RequestErrorKind kind) {
    if (!o.error) { return false; }
    try {
        std::rethrow_exception(o.error);
    } catch (const RequestError& e) {
        return e.kind() == kind;
    } catch (...) {
        return false;
    }
}

std::size_t position_of(const std::vector<std::string>& events, const std::string& prefix, std::size_t from = 0) {
    for (std::size_t i = from; i < events.size(); ++i) {
        if (events[i].rfind(prefix, 0) == 0) { return i; }
    }
    return events.size();
}

std::size_t count_between(const std::vector<std::string>& events, std::size_t from, std::size_t to, const std::string& prefix) {
    std::size_t n = 0;
    for (std::size_t i = from + 1; i < to && i < events.size(); ++i) { n += events[i].rfind(prefix, 0) == 0 ? 1 : 0; }
    return n;
}

std::size_t count_of(const std::vector<std::string>& events, const std::string& prefix) {
    std::size_t n = 0;
    for (const auto& e : events) { n += e.rfind(prefix, 0) == 0 ? 1 : 0; }
    return n;
}

template <class Rig>
void scenario_one_request() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt p = prompt_of(50, 9);
    const Outcome o = run_one(ex, p, 100);
    check(!o.error, "one request: no error");
    const std::vector<int> want = expected_answer(p, 100);
    std::vector<int> got(o.result.generated_token_ids.begin(), o.result.generated_token_ids.end());
    std::vector<int> want_with_stop = want;
    want_with_stop.push_back(kEos);
    check(got == want_with_stop, "one request: the tokens are the model's words, then the stop token");
    check(o.result.finish_reason == FinishReason::StopToken, "one request: the answer ended on the stop token");
    check(o.result.content == text_of(want) && o.streamed == text_of(want), "one request: the text is the words, the stop token is not published");
    check(o.result.prompt.prompt_tokens == 50, "one request: the prompt length is reported");
    check(o.result.reused_prompt_tokens == 0 && o.result.prefix_reuse_path == PrefixReusePath::FullReset, "one request: a fresh lane reuses nothing");
    check(instance.program->retained(0) + instance.program->retained(1) == 50 + 9, "one request: the lane keeps the conversation (the prompt and the answer, not the stop token)");
}

template <class Rig>
void scenario_output_limit() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt p = prompt_of(50, 40);
    const Outcome o = run_one(ex, p, 12);
    check(!o.error && o.result.finish_reason == FinishReason::OutputLimit, "output limit: the answer ends on the limit");
    check(o.result.generated_token_ids.size() == 12, "output limit: exactly the requested number of tokens");
    const std::vector<int> want = expected_answer(p, 12);
    check(std::vector<int>(o.result.generated_token_ids.begin(), o.result.generated_token_ids.end()) == want, "output limit: the tokens are the first twelve words");
}

template <class Rig>
void scenario_ragged_rounds() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.spec_rows = 4;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt p = prompt_of(50, 30);
    const Outcome o = run_one(ex, p, 100);
    std::vector<int> want = expected_answer(p, 100);
    want.push_back(kEos);
    check(!o.error && std::vector<int>(o.result.generated_token_ids.begin(), o.result.generated_token_ids.end()) == want, "ragged rounds: the same answer as one token a round");
    check(count_of(instance.program->events(), "round") < 30, "ragged rounds: fewer rounds than words");
    const Outcome cut = run_one(ex, prompt_of(40, 30), 7);
    check(!cut.error && cut.result.generated_token_ids.size() == 7 && cut.result.finish_reason == FinishReason::OutputLimit,
          "ragged rounds: the limit cuts a row, the answer has exactly the licensed tokens");
    const FakePrompt sp = prompt_of(50, 30);
    const std::vector<int> words = expected_answer(sp, 100);
    bool all_exact = true;
    for (std::size_t pos = 2; pos < 12; ++pos) {
        Instance one(c);
        Executor e(one, options_for(2));
        StopPolicy stop;
        stop.strings.push_back(StopString{"w" + std::to_string(words[pos]) + " ", OutputChannel::Content, false});
        const Outcome o = run_one(e, sp, 100, stop);
        const bool right_text = !o.error && o.result.content == text_of(std::vector<int>(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(pos)));
        const bool right_memory = one.program->retained(0) + one.program->retained(1) == sp.tokens.size() + pos + 1;
        all_exact = all_exact && right_text && right_memory;
    }
    check(all_exact, "ragged rounds: a stop string in the middle of a row cuts the text there and the lane keeps exactly the accepted words");
}

template <class Rig>
void scenario_stop_string() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt p = prompt_of(50, 20);
    const std::vector<int> words = expected_answer(p, 100);
    StopPolicy stop;
    stop.strings.push_back(StopString{"w" + std::to_string(words[5]) + " ", OutputChannel::Content, false});
    const Outcome o = run_one(ex, p, 100, stop);
    check(!o.error && o.result.finish_reason == FinishReason::StopString, "stop string: the answer ended on the stop string");
    check(o.result.content == text_of(std::vector<int>(words.begin(), words.begin() + 5)), "stop string: the text ends before the stop string");
}

template <class Rig>
void scenario_two_lanes() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt writer = prompt_of(20, 60, 3);
    const FakePrompt reader = prompt_of(160, 5, 5);
    instance.program->close_gate();
    auto a = submit(ex, writer, 200);
    auto b = submit(ex, reader, 200);
    instance.program->open_gate();
    const Outcome oa = finish_request(std::move(a));
    const Outcome ob = finish_request(std::move(b));
    check(!oa.error && !ob.error, "two lanes: both answered");

    std::vector<int> want_a = expected_answer(writer, 200);
    want_a.push_back(kEos);
    std::vector<int> want_b = expected_answer(reader, 200);
    want_b.push_back(kEos);
    check(std::vector<int>(oa.result.generated_token_ids.begin(), oa.result.generated_token_ids.end()) == want_a, "two lanes: the writer's answer is the answer it gives alone");
    check(std::vector<int>(ob.result.generated_token_ids.begin(), ob.result.generated_token_ids.end()) == want_b, "two lanes: the reader's answer is the answer it gives alone");
    check(instance.program->most_lanes_in_a_round() == 2, "two lanes: a round for both chats ran (one forward for two chats)");

    const std::vector<std::string> ev = instance.program->events();
    const std::size_t start_b = position_of(ev, "start L1");
    check(start_b < ev.size(), "two lanes: the reader started on the second lane");
    check(count_between(ev, position_of(ev, "start L0"), start_b, "round") == 0, "two lanes: no round between the start of the first chat and the start of the second (the two began together)");
    std::size_t steps_seen = 0;
    bool alternating = true;
    std::size_t last_step = start_b;
    for (std::size_t i = start_b + 1; i < ev.size() && steps_seen < 4; ++i) {
        if (ev[i] == "step L1") {
            ++steps_seen;
            std::size_t rounds_between = 0;
            for (std::size_t j = last_step + 1; j < i; ++j) { rounds_between += ev[j].rfind("round", 0) == 0 ? 1 : 0; }
            alternating = alternating && rounds_between == 1;
            last_step = i;
        }
    }
    check(steps_seen == 4 && alternating, "two lanes: one round for the writer between two read steps of the reader (the executor alternates)");
}

template <class Rig>
void scenario_reuse() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt first = prompt_of(64, 10);
    const Outcome o1 = run_one(ex, first, 100);
    const FakePrompt second = continued(first, o1.result, 6);
    const Outcome o2 = run_one(ex, second, 100);
    check(!o2.error, "reuse: the second turn answered");
    check(o2.result.reused_prompt_tokens == first.tokens.size() + 10, "reuse: the second turn skipped the first prompt and the first answer");
    check(o2.result.prefix_reuse_path == PrefixReusePath::RestoreLaneCache, "reuse: the path says the lane's own memory served it");
    const std::vector<std::string> ev = instance.program->events();
    check(position_of(ev, "start L0", 0) != ev.size() && count_of(ev, "start L1") == 0, "reuse: both turns ran on the same lane");
    check(count_of(ev, "step") == 1, "reuse: only the first turn needed a second read step (its 64 tokens); the second turn's short tail was read in its first step");
}

template <class Rig>
void scenario_lane_choice() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt chat = prompt_of(96, 8, 11);
    const Outcome o1 = run_one(ex, chat, 100);
    const Outcome side = run_one(ex, prompt_of(30, 4, 99), 100);
    check(!o1.error && !side.error, "lane choice: both answered");
    const std::vector<std::string> ev = instance.program->events();
    check(count_of(ev, "start L0") == 1 && count_of(ev, "start L1") == 1, "lane choice: the unrelated request took the empty lane, not the lane with the conversation");
    const Outcome o3 = run_one(ex, continued(chat, o1.result, 5), 100);
    check(!o3.error && o3.result.reused_prompt_tokens == chat.tokens.size() + 8, "lane choice: the conversation is still there for its next turn");
}

template <class Rig>
void scenario_forget_idle_chats() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt d0 = prompt_of(300, 4, 21);
    const Outcome w0 = run_one(ex, d0, 100);
    const Outcome w1 = run_one(ex, prompt_of(120, 4, 22), 100);
    const Outcome w2 = run_one(ex, continued(d0, w0.result, 4), 100);
    check(!w0.error && !w1.error && !w2.error, "forget: the warm-up chats answered");
    check(instance.program->retained(0) > instance.program->retained(1) && instance.program->retained(1) > 0, "forget: lane 0 holds the longer warm-up document, lane 1 the shorter");
    ex.forget_idle_chats();
    check(instance.program->retained(0) == 0 && instance.program->retained(1) == 0, "forget: both lanes are empty afterwards");
    const FakePrompt a = prompt_of(40, 4, 31);
    const FakePrompt b = prompt_of(42, 4, 32);
    const Outcome a1 = run_one(ex, a, 100);
    const Outcome b1 = run_one(ex, b, 100);
    check(!a1.error && !b1.error, "forget: the first turns answered");
    const std::vector<std::string> ev = instance.program->events();
    const std::size_t after_forget = position_of(ev, "evict L0", 0);
    check(after_forget != ev.size(), "forget: the warm-up document of lane 0 was given up");
    check(position_of(ev, "start L0", after_forget) < position_of(ev, "start L1", after_forget),
          "forget: the first chat takes lane 0 (the order of admissions is forgotten with the chats: lane 1 was the one admitted to longest ago)");
    const Outcome a2 = run_one(ex, continued(a, a1.result, 5), 100);
    const Outcome b2 = run_one(ex, continued(b, b1.result, 5), 100);
    check(!a2.error && a2.result.reused_prompt_tokens == a.tokens.size() + 4, "forget: chat A finds its own lane on its second turn");
    check(!b2.error && b2.result.reused_prompt_tokens == b.tokens.size() + 4, "forget: chat B finds its own lane on its second turn");
    auto writer = submit(ex, prompt_of(30, 400, 41), 500);
    ex.forget_idle_chats();
    const Outcome wr = finish_request(std::move(writer), CancellationView{});
    check(!wr.error && wr.result.generated_token_ids.size() >= 400, "forget: a chat that writes is not disturbed by the call");
}

template <class Rig>
void scenario_cancel() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.round_delay_ms = 2;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt p = prompt_of(64, 400);
    std::atomic<bool> leave{false};
    CollectingSink sink;
    auto s = submit(ex, p, 500);
    std::thread watcher([&] {
        while (instance.program->events().size() < 12) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        leave.store(true);
    });
    GenerationResult r;
    std::exception_ptr err;
    try {
        r = s.wait(&sink, CancellationView([&] { return leave.load(); }));
    } catch (...) {
        err = std::current_exception();
    }
    watcher.join();
    check(!err && r.finish_reason == FinishReason::Cancelled, "cancel: the answer ends as cancelled");
    check(r.generated_token_ids.size() < 400, "cancel: the answer was cut");
    const std::uint32_t kept = instance.program->retained(0) + instance.program->retained(1);
    check(kept >= 64, "cancel: the lane keeps the conversation up to what was committed (the prompt at least)");
}

template <class Rig>
void scenario_cancel_at_a_boundary() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.step_delay_ms = 15;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt writer = prompt_of(20, 400, 3);
    const FakePrompt reader = prompt_of(160, 5, 5);
    std::atomic<bool> leave{false};
    instance.program->close_gate();
    auto a = submit(ex, writer, 500);
    auto b = submit(ex, reader, 200);
    instance.program->open_gate();
    std::thread watcher([&] {
        while (count_of(instance.program->events(), "step") < 2) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        leave.store(true);
    });
    const Outcome oa = finish_request(std::move(a), CancellationView([&] { return leave.load(); }));
    const Outcome ob = finish_request(std::move(b));
    watcher.join();
    check(!oa.error && oa.result.finish_reason == FinishReason::Cancelled, "cancel at a boundary: the writer's answer ends as cancelled");
    check(!ob.error && ob.result.finish_reason == FinishReason::StopToken, "cancel at a boundary: the reader's answer is not touched");
    const std::vector<std::string> ev = instance.program->events();
    check(count_of(ev, "cancel L0") == 1 && count_of(ev, "abort") == 0, "cancel at a boundary: the program is told 'cancel' for the leaver, not 'abort' (an error)");
    check(instance.program->retained(0) >= writer.tokens.size(), "cancel at a boundary: the leaver's lane keeps its conversation");
}

template <class Rig>
void scenario_cancel_in_a_round() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.round_delay_ms = 30;
    c.pages_total    = 48;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt chat = prompt_of(64, 400, 3);
    std::atomic<bool> leave{false};
    auto s = submit(ex, chat, 500);
    std::thread watcher([&] {
        while (count_of(instance.program->events(), "round") < 2) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        leave.store(true);
    });
    const Outcome o = finish_request(std::move(s), CancellationView([&] { return leave.load(); }));
    watcher.join();
    check(!o.error && o.result.finish_reason == FinishReason::Cancelled, "cancel in a round: the answer ends as cancelled");
    const std::vector<std::string> ev = instance.program->events();
    std::size_t told = 0;
    for (const std::string& line : ev) { told += line.find(" cancelled") != std::string::npos ? 1 : 0; }
    check(told == 1 && count_of(ev, "cancel L") == 0, "cancel in a round: the program was told of it with the round's verdict, not by a cancel between two units");
    check(instance.program->retained(0) + instance.program->retained(1) >= 64, "cancel in a round: the lane keeps the conversation up to what was committed (the prompt at least)");
    const Outcome other = run_one(ex, prompt_of(300, 9, 99), 100);
    check(!other.error && count_of(instance.program->events(), "evict L") == 0, "cancel in a round: the pages the chat does not keep are free for another chat, no chat is given up for it");
    const Outcome next = run_one(ex, continued(chat, o.result, 5), 100);
    check(!next.error, "cancel in a round: the next request on the conversation is served");
    check(!next.error && next.result.reused_prompt_tokens >= 64, "cancel in a round: the next request on the conversation finds it still there (at least its prompt)");
}

template <class Rig>
void scenario_cancel_while_its_chat_is_read() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.step_delay_ms = 10;
    c.max_context   = 4096;
    c.pages_total   = 400;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt long_chat = prompt_of(3200, 5, 11);
    std::atomic<bool> leave{false};
    auto s = submit(ex, long_chat, 100);
    std::thread watcher([&] {
        while (count_of(instance.program->events(), "start") + count_of(instance.program->events(), "step") < 8) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        leave.store(true);
    });
    const auto began = std::chrono::steady_clock::now();
    const Outcome o  = finish_request(std::move(s), CancellationView([&] { return leave.load(); }));
    const double took_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    watcher.join();
    const std::vector<std::string> ev = instance.program->events();
    const std::size_t read = count_of(ev, "start") + count_of(ev, "step");
    check(!o.error && o.result.finish_reason == FinishReason::Cancelled, "cancel while its chat is read: the answer ends as cancelled");
    check(read >= 8 && read < 30, "cancel while its chat is read: the read stopped within a few steps of the client leaving (" + std::to_string(read) + " of 100 steps were read)");
    check(took_ms < 600.0, "cancel while its chat is read: the request ended well before the read would have (" + std::to_string(static_cast<int>(took_ms)) + " ms; a whole read takes 1000)");
    check(instance.program->retained(0) + instance.program->retained(1) == 0, "cancel while its chat is read: the half-read chat is not kept as a saved conversation");
    check(count_of(ev, "abort L") == 1, "cancel while its chat is read: the program is told 'abort' for the half-read lane (its state is not a conversation)");
    const FakePrompt next = prompt_of(70, 9, 5);
    const Outcome n       = run_one(ex, next, 100);
    check(!n.error && n.result.finish_reason == FinishReason::StopToken && n.streamed == text_of(expected_answer(next, 100)), "cancel while its chat is read: the next request is answered word for word");
}

template <class Rig>
void scenario_cancel_while_a_joining_chat_is_read_whole() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.step_delay_ms  = 10;
    c.round_delay_ms = 3;
    c.max_context    = 4096;
    c.pages_total    = 600;
    c.whole_reads    = true;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt writer = prompt_of(40, 300, 3);
    const FakePrompt joiner = prompt_of(3200, 5, 13);
    auto a = submit(ex, writer, 400);
    while (count_of(instance.program->events(), "round") < 2) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    std::atomic<bool> leave{false};
    auto b = submit(ex, joiner, 100);
    const std::size_t steps_before = count_of(instance.program->events(), "step");
    std::thread watcher([&] {
        while (count_of(instance.program->events(), "step") < steps_before + 8) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        leave.store(true);
    });
    const Outcome ob = finish_request(std::move(b), CancellationView([&] { return leave.load(); }));
    const Outcome oa = finish_request(std::move(a));
    watcher.join();
    const std::vector<std::string> ev = instance.program->events();
    const std::size_t joiner_steps = count_of(ev, "step") - steps_before + (count_of(ev, "start L") >= 2 ? 1U : 0U);
    check(!ob.error && ob.result.finish_reason == FinishReason::Cancelled, "cancel while a joining chat is read whole: the joiner's answer ends as cancelled");
    check(joiner_steps < 40, "cancel while a joining chat is read whole: its read stopped within a few steps of the client leaving (" + std::to_string(joiner_steps) + " of 100 steps)");
    check(!oa.error && oa.result.finish_reason == FinishReason::StopToken && oa.streamed == text_of(expected_answer(writer, 400)), "cancel while a joining chat is read whole: the chat that writes is answered word for word");
}

void scenario_the_flag_is_for_one_start() {
    g_rig = SessionToyRig::name;
    FakeProgram::Config c;
    SessionToyInstance instance(c);
    std::atomic<bool> flag{false};
    const auto start = [&](bool with_flag) {
        FakePrompt p = prompt_of(40, 0, 3);
        ResolvedExecutionOptions options;
        options.requested_output_tokens = 10;
        FakePlan base = instance.card.plan_request_base(p, options);
        FakePlan plan = instance.card.plan_request_for_lane(0, p, base);
        if (with_flag) { instance.program->watch_cancellation(0, &flag); }
        const PrefillStepResult step = instance.program->start_prefill_lane(0, std::move(p), std::move(plan), TransientRegion{});
        instance.program->resolve_prefill_lane(0, step.complete);
        return step.complete;
    };
    check(start(true), "one-use flag: the read of a short chat ends within its Begin");
    check(instance.runner.last_begin_cancel() == &flag, "one-use flag: the Begin order carries the flag the program was given");
    check(start(false), "one-use flag: a second start, given no flag, reads as well");
    check(instance.runner.last_begin_cancel() == nullptr, "one-use flag: a start that was not given a flag carries none (the flag of the earlier request is not reached again)");
}

template <class Rig>
void scenario_too_big() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.pages_total = 8;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const Outcome big = run_one(ex, prompt_of(100, 50), 100);
    check(failed_with(big, RequestErrorKind::ContextLengthExceeded), "too big: a request the pool can never hold is refused as too long");
    const Outcome small = run_one(ex, prompt_of(30, 5), 20);
    check(!small.error && small.result.finish_reason == FinishReason::StopToken, "too big: the engine answers the next request");
    const Outcome exact = run_one(ex, prompt_of(108, 5), 20);
    check(!exact.error && exact.result.finish_reason == FinishReason::StopToken, "too big: a request that fills the pool exactly is served");
    const Outcome over = run_one(ex, prompt_of(109, 5), 20);
    check(failed_with(over, RequestErrorKind::ContextLengthExceeded), "too big: a request one token over the pool is refused as too long");
    const Outcome beyond = run_one(ex, prompt_of(1100, 5), 10);
    check(failed_with(beyond, RequestErrorKind::ContextLengthExceeded), "too big: a prompt beyond the model's window is refused as too long");
}

template <class Rig>
void scenario_admission_waits() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.pages_total = 12;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    const FakePrompt a = prompt_of(100, 40, 1);
    const FakePrompt b = prompt_of(100, 40, 2);
    instance.program->close_gate();
    auto sa = submit(ex, a, 60);
    auto sb = submit(ex, b, 60);
    instance.program->open_gate();
    const Outcome oa = finish_request(std::move(sa));
    const Outcome ob = finish_request(std::move(sb));
    check(!oa.error && !ob.error, "admission: both answered, the second after the first");
    check(instance.program->most_lanes_in_a_round() == 1, "admission: the two never ran in the same round (the pool holds one)");
    const std::vector<std::string> ev = instance.program->events();
    std::size_t first_final = ev.size();
    for (std::size_t i = 0; i < ev.size() && first_final == ev.size(); ++i) {
        if (ev[i].rfind("resolve", 0) == 0 && ev[i].find("final") != std::string::npos) { first_final = i; }
    }
    const std::size_t first_start = position_of(ev, "start");
    const std::size_t second_start = position_of(ev, "start", first_start + 1);
    check(count_of(ev, "start") == 2 && second_start > first_final, "admission: the second request started after the first one's last resolve");
    check(instance.waits.load() == 1, "admission: the instance was told once that a request waits for the pool (told " + std::to_string(instance.waits.load()) + " times)");
    check(instance.waits_needs.load() == 10 && instance.waits_capacity.load() == 12 && instance.waits_held.load() == 10,
          "admission: the note says the request needs 10 of the pool's 12 pages and the chat that writes holds 10 (it says " + std::to_string(instance.waits_needs.load()) + ", " + std::to_string(instance.waits_capacity.load()) + ", " +
              std::to_string(instance.waits_held.load()) + ")");
}

template <class Rig>
void scenario_eviction() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.pages_total = 18;
    Instance instance(c);
    Executor ex(instance, options_for(2));
    check(!run_one(ex, prompt_of(50, 40, 1), 60).error && !run_one(ex, prompt_of(50, 40, 2), 60).error,
          "eviction: two conversations are kept on the two lanes (6 pages each)");
    const Outcome big = run_one(ex, prompt_of(150, 30, 3), 100);
    check(!big.error && big.result.finish_reason == FinishReason::StopToken, "eviction: the big request was answered");
    const std::vector<std::string> ev = instance.program->events();
    check(count_of(ev, "evict") == 1, "eviction: exactly one idle conversation was freed for it (the program is told: evict)");
}

template <class Rig>
void scenario_empty_answer() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const Outcome o = run_one(ex, prompt_of(40, 0), 10);
    check(!o.error && o.result.finish_reason == FinishReason::StopToken && o.result.content.empty(), "empty answer: it ends on the stop token with no text");
    check(o.result.generated_token_ids.size() == 1 && o.result.generated_token_ids[0] == kEos, "empty answer: the one token is the stop token");
    check(instance.program->retained(0) + instance.program->retained(1) == 40, "empty answer: the lane keeps the prompt and nothing else");
    const Outcome next = run_one(ex, prompt_of(30, 3), 10);
    check(!next.error && next.result.generated_token_ids.size() == 4, "empty answer: the lane and the engine are free for the next request");
}

template <class Rig>
void scenario_queue_timeout() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2, 8, 150));
    instance.program->close_gate();
    auto s = submit(ex, prompt_of(30, 5), 20);
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    instance.program->open_gate();
    const Outcome o = finish_request(std::move(s));
    check(failed_with(o, RequestErrorKind::QueueTimeout), "timeout: a request that waited past its deadline is answered with a queue timeout");
    const Outcome next = run_one(ex, prompt_of(30, 5), 20);
    check(!next.error, "timeout: the engine answers the next request");
    bool threw = false;
    try {
        (void)submit(ex, prompt_of(30, 5), 20, {}, Executor::Clock::now() - std::chrono::milliseconds(1));
    } catch (const RequestError& e) {
        threw = e.kind() == RequestErrorKind::QueueTimeout;
    }
    check(threw, "timeout: a request whose deadline is already past is refused when it is sent");
}

template <class Rig>
void scenario_pending_clock_waits_for_the_reader() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.lanes              = 3;
    c.step_delay_ms      = 25;
    c.max_context        = 4096;
    c.pages_total        = 600;
    c.hold_pending_clock = true;
    Instance instance(c);
    Executor ex(instance, options_for(3, 8, 200));
    const FakePrompt long_chat  = prompt_of(32 * 24, 5, 11);
    const FakePrompt short_chat = prompt_of(70, 9, 5);
    auto a = submit(ex, long_chat, 60);
    while (count_of(instance.program->events(), "start") < 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    auto b = submit(ex, short_chat, 60);
    const Outcome ob = finish_request(std::move(b));
    const Outcome oa = finish_request(std::move(a));
    check(!ob.error && ob.result.finish_reason == FinishReason::StopToken && ob.streamed == text_of(expected_answer(short_chat, 60)),
          "pending clock: a chat that arrives while another chat's prompt is read waits for the reader (three times its pending time) and is answered word for word");
    check(!oa.error && oa.result.finish_reason == FinishReason::StopToken && oa.streamed == text_of(expected_answer(long_chat, 60)), "pending clock: the chat that was read first is answered word for word");
    const std::vector<std::string> ev = instance.program->events();
    const std::size_t start_a         = position_of(ev, "start L");
    const std::size_t first_a         = position_of(ev, "first L");
    const std::size_t start_b         = position_of(ev, "start L", start_a + 1);
    check(start_a < first_a && first_a < start_b && start_b < ev.size(), "pending clock: one reader: the second chat's read began after the first chat's read ended");
}

template <class Rig>
void scenario_pending_clock_runs_while_no_slot_is_free() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.lanes              = 1;
    c.step_delay_ms      = 25;
    c.max_context        = 4096;
    c.pages_total        = 600;
    c.hold_pending_clock = true;
    Instance instance(c);
    Executor ex(instance, options_for(1, 8, 200));
    auto a = submit(ex, prompt_of(32 * 24, 5, 11), 60);
    while (count_of(instance.program->events(), "start") < 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    const auto sent = std::chrono::steady_clock::now();
    auto b          = submit(ex, prompt_of(70, 9, 5), 60);
    const Outcome ob = finish_request(std::move(b));
    const double waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sent).count();
    const Outcome oa = finish_request(std::move(a));
    check(failed_with(ob, RequestErrorKind::QueueTimeout), "pending clock: a request that waits for a slot (every lane busy) still runs out of its pending time while a prompt is read");
    (void)waited_ms;
    if constexpr (!std::is_same_v<Rig, SessionToyRig>) {
        check(waited_ms < 450.0, "pending clock: and it does so at its own time (" + std::to_string(static_cast<int>(waited_ms)) + " ms; the pending time is 200 and the read takes 600)");
    }
    check(!oa.error && oa.result.finish_reason == FinishReason::StopToken, "pending clock: the chat that holds the lane is not disturbed");
}

template <class Rig>
void scenario_pending_clock_counts_from_the_arrival() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.lanes              = 2;
    c.step_delay_ms      = 25;
    c.round_delay_ms     = 20;
    c.max_context        = 4096;
    c.pages_total        = 600;
    c.hold_pending_clock = true;
    Instance instance(c);
    Executor ex(instance, options_for(2, 8, 200));
    const Outcome first = finish_request(submit(ex, prompt_of(32 * 24, 1, 3), 60));
    check(!first.error, "pending clock from the arrival: the long read before is answered");
    auto w1 = submit(ex, prompt_of(40, 90, 4), 120);
    auto w2 = submit(ex, prompt_of(41, 90, 6), 120);
    while (count_of(instance.program->events(), "first L") < 3) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    for (int i = 0; i < 4000 && instance.program->most_lanes_in_a_round() < 2; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    const auto sent = std::chrono::steady_clock::now();
    auto late       = submit(ex, prompt_of(60, 5, 9), 60);
    const Outcome ol = finish_request(std::move(late));
    const double waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sent).count();
    const Outcome o1 = finish_request(std::move(w1));
    const Outcome o2 = finish_request(std::move(w2));
    check(failed_with(ol, RequestErrorKind::QueueTimeout) && waited_ms < 500.0,
          "pending clock from the arrival: a request that comes when no slot is free runs out at its own time, not later by the reader's time from before it came (" + std::to_string(static_cast<int>(waited_ms)) + " ms)");
    check(!o1.error && !o2.error, "pending clock from the arrival: the two chats that write are answered");
}

template <class Rig>
void scenario_pending_clock_held_request_can_be_cancelled() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.lanes              = 3;
    c.step_delay_ms      = 25;
    c.max_context        = 4096;
    c.pages_total        = 600;
    c.hold_pending_clock = true;
    Instance instance(c);
    Executor ex(instance, options_for(3, 8, 200));
    auto a = submit(ex, prompt_of(32 * 24, 5, 11), 60);
    while (count_of(instance.program->events(), "start") < 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    std::atomic<bool> leave{false};
    const auto sent = std::chrono::steady_clock::now();
    auto b          = submit(ex, prompt_of(70, 9, 5), 60);
    std::thread watcher([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        leave.store(true);
    });
    const Outcome ob = finish_request(std::move(b), CancellationView([&] { return leave.load(); }));
    const double took_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sent).count();
    watcher.join();
    const Outcome oa = finish_request(std::move(a));
    check(!ob.error && ob.result.finish_reason == FinishReason::Cancelled, "pending clock: a request that waits for the reader is cancelled when its client leaves");
    (void)took_ms;
    if constexpr (!std::is_same_v<Rig, SessionToyRig>) {
        check(took_ms < 400.0, "pending clock: and at once, not at the end of the read (" + std::to_string(static_cast<int>(took_ms)) + " ms; the read takes 600)");
    }
    check(!oa.error && oa.result.finish_reason == FinishReason::StopToken, "pending clock: the chat that is read is answered");
}

template <class Rig>
void scenario_pending_clock_candidate_behind_a_waiting_head() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.lanes              = 3;
    c.step_delay_ms      = 100;
    c.max_context        = 4096;
    c.pages_total        = 26;
    c.hold_pending_clock = true;
    Instance instance(c);
    Executor ex(instance, options_for(3, 8, 300));
    const FakePrompt a_chat = prompt_of(32 * 9, 5, 11);
    const FakePrompt b_chat = prompt_of(32 * 5, 5, 12);
    const FakePrompt c_chat = prompt_of(20, 5, 13);
    auto a = submit(ex, a_chat, 30);
    while (count_of(instance.program->events(), "start") < 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    auto b = submit(ex, b_chat, 30);
    auto cc = submit(ex, c_chat, 30);
    const Outcome oc = finish_request(std::move(cc));
    const Outcome ob = finish_request(std::move(b));
    const Outcome oa = finish_request(std::move(a));
    check(!oc.error && oc.result.finish_reason == FinishReason::StopToken && oc.streamed == text_of(expected_answer(c_chat, 30)),
          "pending clock, behind a head that waits for the pool: a chat that came during the read (three times its pending time) is taken ahead of the head and answered word for word");
    check(!ob.error && ob.streamed == text_of(expected_answer(b_chat, 30)), "pending clock, behind a head that waits for the pool: the head is answered when the pages are free");
    check(!oa.error && oa.streamed == text_of(expected_answer(a_chat, 30)), "pending clock, behind a head that waits for the pool: the chat that was read first is answered");
    check(instance.waits.load() >= 1, "pending clock, behind a head that waits for the pool: the head did wait for the pool (the instance was told)");
    check(count_of(instance.program->events(), "start") == 3, "pending clock, behind a head that waits for the pool: the three chats were read");
}

void scenario_pending_clock_without_the_program_saying_so() {
    g_rig = FakeRig::name;
    FakeProgram::Config c;
    c.lanes              = 3;
    c.step_delay_ms      = 25;
    c.max_context        = 4096;
    c.pages_total        = 600;
    c.hold_pending_clock = false;
    FakeInstance instance(c);
    ConcurrentExecutor<FakeInstance> ex(instance, options_for(3, 8, 200));
    auto a = submit(ex, prompt_of(32 * 24, 5, 11), 60);
    while (count_of(instance.program->events(), "start") < 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    auto b = submit(ex, prompt_of(70, 9, 5), 60);
    const Outcome ob = finish_request(std::move(b));
    const Outcome oa = finish_request(std::move(a));
    check(failed_with(ob, RequestErrorKind::QueueTimeout), "pending clock without the program saying so: the request behind the reader runs out of its pending time as before");
    check(!oa.error, "pending clock without the program saying so: the chat that is read is answered");
}

void scenario_pending_clock_whole_read() {
    g_rig = SessionToyRig::name;
    FakeProgram::Config c;
    c.lanes              = 3;
    c.step_delay_ms      = 25;
    c.max_context        = 4096;
    c.pages_total        = 600;
    c.whole_reads        = true;
    c.hold_pending_clock = true;
    SessionToyInstance instance(c);
    ConcurrentExecutor<SessionToyInstance> ex(instance, options_for(3, 8, 200));
    const FakePrompt long_chat  = prompt_of(32 * 24, 5, 11);
    const FakePrompt short_chat = prompt_of(70, 9, 5);
    auto a = submit(ex, long_chat, 60);
    while (count_of(instance.program->events(), "start") < 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    auto b = submit(ex, short_chat, 60);
    const Outcome ob = finish_request(std::move(b));
    const Outcome oa = finish_request(std::move(a));
    check(!ob.error && ob.streamed == text_of(expected_answer(short_chat, 60)), "pending clock, whole read: a chat that arrived during a read that runs whole inside one unit is still alive when the read ends, and is answered");
    check(!oa.error && oa.streamed == text_of(expected_answer(long_chat, 60)), "pending clock, whole read: the chat that was read whole is answered word for word");
}

template <class Rig>
void scenario_overload() {
    RIG_TYPES;
    FakeProgram::Config c;
    c.lanes = 1;
    Instance instance(c);
    Executor ex(instance, options_for(1, 1));
    instance.program->close_gate();
    auto s1 = submit(ex, prompt_of(30, 5), 20);
    auto s2 = submit(ex, prompt_of(30, 5), 20);
    bool refused = false;
    try {
        (void)submit(ex, prompt_of(30, 5), 20);
    } catch (const RequestError& e) {
        refused = e.kind() == RequestErrorKind::Overloaded;
    }
    check(refused, "overload: a request beyond the running and the waiting ones is refused as overloaded");
    instance.program->open_gate();
    check(!finish_request(std::move(s1)).error && !finish_request(std::move(s2)).error, "overload: the two accepted requests were answered");
}

template <class Rig>
void scenario_round_refused() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    instance.program->refuse_next_round();
    const Outcome o = run_one(ex, prompt_of(40, 10), 50);
    check(failed_with(o, RequestErrorKind::CapacityRefusal), "refusal: the running request is answered with a capacity refusal");
    const Outcome next = run_one(ex, prompt_of(40, 10), 50);
    check(!next.error && next.result.finish_reason == FinishReason::StopToken, "refusal: the engine survives and answers the next request");
    check(count_of(instance.program->events(), "abort") >= 1, "refusal: the lane of the failed request was wiped (abort), not kept");
}

template <class Rig>
void scenario_stats() {
    RIG_TYPES;
    Instance instance({});
    Executor ex(instance, options_for(2));
    const FakePrompt p = prompt_of(70, 12);
    (void)run_one(ex, p, 100);
    RuntimeStats s = ex.runtime_stats();
    for (int i = 0; i < 200 && (s.committed_decode_tokens != 12 || s.running_requests != 0); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        s = ex.runtime_stats();
    }
    check(s.computed_prefill_tokens == 70, "stats: the prompt tokens that were read are counted");
    check(s.committed_decode_tokens == 12, "stats: the answer's words after the first are counted (the first word comes with the read)");
    check(s.running_requests == 0 && s.waiting_requests == 0, "stats: nothing runs or waits when the engine is idle");
}

void scenario_tp_program_alone() {
    g_rig = "two-card program, called directly";
    FakeProgram::Config c;
    c.lanes       = 3;
    c.pages_total = 20;
    TpToyInstance inst(c);
    tp2::TpProgram<FakePackage, ToyModel>& p = *inst.program;
    const ResolvedExecutionOptions options = request_options(10).execution;
    auto run_to_idle = [&](std::uint32_t lane, const FakePrompt& prompt) {
        const FakePlan base = p.plan_request_base(prompt, options);
        FakePlan plan       = p.plan_request_for_lane(lane, prompt, base);
        check(p.can_admit_lane(lane, plan), "alone: the chat fits");
        FakePrompt copy = prompt;
        PrefillStepResult step = p.start_prefill_lane(lane, std::move(copy), std::move(plan), TransientRegion{});
        while (!step.complete) { step = p.advance_prefill_lane(lane); }
        p.resolve_prefill_lane(lane, true);
    };
    run_to_idle(0, prompt_of(100, 3, 1));
    run_to_idle(1, prompt_of(60, 3, 2));
    check(p.retained_lane_tokens(0) == 100 && p.retained_lane_tokens(1) == 60 && p.has_retained_lane(0) && p.has_retained_lane(1) && !p.has_retained_lane(2),
          "alone: two idle lanes retain the chats they served, the third retains nothing");

    const FakePrompt big = prompt_of(150, 3, 3);
    const FakePlan big_base = p.plan_request_base(big, options);
    FakePlan big_plan       = p.plan_request_for_lane(2, big, big_base);
    check(!p.can_admit_lane(2, big_plan), "alone: it does not fit while both chats are retained");
    check(p.can_admit_lane_after_retained_eviction(2, big_plan), "alone: it fits once one chat is given up");
    FakePrompt big_copy = big;
    PrefillStepResult step = p.start_prefill_lane(2, std::move(big_copy), std::move(big_plan), TransientRegion{});
    check(step.processed_prompt_tokens > 0, "alone: the read started");
    const std::vector<std::string> ev = inst.card.events();
    check(count_of(ev, "evict L1") == 1 && count_of(ev, "evict L0") == 0, "alone: the shortest chat was given up, the longer one was kept");
    check(p.retained_lane_tokens(0) == 100 && p.retained_lane_tokens(1) == 0 && !p.has_retained_lane(1), "alone: the book says the same");
    while (!step.complete) { step = p.advance_prefill_lane(2); }
    p.resolve_prefill_lane(2, true);

    const FakePrompt huge = prompt_of(400, 3, 4);
    const FakePlan huge_base = p.plan_request_base(huge, options);
    FakePlan huge_plan       = p.plan_request_for_lane(0, huge, huge_base);
    check(!p.can_admit_lane(0, huge_plan) && !p.can_admit_lane_after_retained_eviction(0, huge_plan), "alone: a request bigger than the pool fits never");
    bool refused = false;
    try {
        FakePrompt huge_copy = huge;
        (void)p.start_prefill_lane(0, std::move(huge_copy), std::move(huge_plan), TransientRegion{});
    } catch (const std::logic_error&) {
        refused = true;
    }
    check(refused, "alone: starting it anyway is refused loudly");
    check(p.retained_lane_tokens(0) == 100, "alone: the refusal changed nothing");

    {
        const FakePrompt failing = prompt_of(30, 3, 8);
        const FakePlan failing_base = p.plan_request_base(failing, options);
        FakePlan failing_plan       = p.plan_request_for_lane(1, failing, failing_base);
        check(p.can_admit_lane(1, failing_plan), "alone: a small chat fits next to the two retained ones (7 + 10 + 3 pages)");
        FakePrompt failing_copy = failing;
        (void)p.start_prefill_lane(1, std::move(failing_copy), std::move(failing_plan), TransientRegion{});
        p.abort_lane(1);
        check(count_of(inst.card.events(), "abort L1") == 1 && !p.has_retained_lane(1) && p.retained_lane_tokens(1) == 0, "alone: a chat that failed leaves its lane empty");
        const FakePrompt again = prompt_of(30, 3, 9);
        const FakePlan again_base = p.plan_request_base(again, options);
        const FakePlan again_plan = p.plan_request_for_lane(1, again, again_base);
        check(p.can_admit_lane(1, again_plan), "alone: the lane of the chat that failed takes a new chat");
        const FakePrompt wide = prompt_of(150, 3, 10);
        const FakePlan wide_base = p.plan_request_base(wide, options);
        const FakePlan wide_plan = p.plan_request_for_lane(0, wide, wide_base);
        check(p.can_admit_lane(0, wide_plan), "alone: the pages of the chat that failed are free again for the other lanes");
    }

    bool out_of_range = false;
    try {
        (void)p.advance_prefill_lane(9);
    } catch (const std::out_of_range&) {
        out_of_range = true;
    }
    check(out_of_range, "alone: a lane the server does not have is refused");

    {
        TpToyInstance mid(c);
        tp2::TpProgram<FakePackage, ToyModel>& m = *mid.program;
        const FakePrompt chat = prompt_of(40, 50, 11);
        const FakePlan chat_base = m.plan_request_base(chat, options);
        FakePlan chat_plan       = m.plan_request_for_lane(0, chat, chat_base);
        FakePrompt chat_copy     = chat;
        PrefillStepResult first = m.start_prefill_lane(0, std::move(chat_copy), std::move(chat_plan), TransientRegion{});
        while (!first.complete) { first = m.advance_prefill_lane(0); }
        m.resolve_prefill_lane(0, false);
        check(!m.has_retained_lane(0), "alone: a lane that writes keeps nothing for others to take");
        const std::array<std::uint32_t, 1> lanes{0};
        const std::array<RoundBudget, 1> budgets{RoundBudget{20}};
        const std::array<std::uint32_t, 1> accepted{1};
        const std::array<std::uint8_t, 1> not_final{0};
        const std::array<std::uint8_t, 1> left{1};
        (void)m.decode_batch(lanes, budgets);
        m.resolve_pending_batch(lanes, accepted, not_final, left);
        check(m.has_retained_lane(0) && m.retained_lane_tokens(0) >= 40, "alone: a client that left in a round leaves its lane idle with the conversation");
    }

    TpToyInstance twin(c);
    tp2::TpProgram<FakePackage, ToyModel>& q = *twin.program;
    auto run_idle_q = [&](std::uint32_t lane, const FakePrompt& prompt) {
        const FakePlan base = q.plan_request_base(prompt, options);
        FakePlan plan       = q.plan_request_for_lane(lane, prompt, base);
        FakePrompt copy     = prompt;
        PrefillStepResult step = q.start_prefill_lane(lane, std::move(copy), std::move(plan), TransientRegion{});
        while (!step.complete) { step = q.advance_prefill_lane(lane); }
        q.resolve_prefill_lane(lane, true);
    };
    run_idle_q(1, prompt_of(100, 3, 5));
    run_idle_q(0, prompt_of(100, 3, 6));
    const FakePrompt next = prompt_of(150, 3, 7);
    const FakePlan next_base = q.plan_request_base(next, options);
    FakePlan next_plan       = q.plan_request_for_lane(2, next, next_base);
    FakePrompt next_copy     = next;
    (void)q.start_prefill_lane(2, std::move(next_copy), std::move(next_plan), TransientRegion{});
    const std::vector<std::string> ev2 = twin.card.events();
    check(count_of(ev2, "evict L1") == 1 && count_of(ev2, "evict L0") == 0, "alone: of two chats of the same length the one used longest ago is given up");
}

void scenario_sessions() {
    g_rig = SessionToyRig::name;
    using Executor = ConcurrentExecutor<SessionToyInstance>;
    {
        SessionToyInstance instance({});
        {
            Executor ex(instance, options_for(2));
            (void)run_one(ex, prompt_of(40, 10), 50);
            (void)run_one(ex, prompt_of(40, 10, 8), 50);
        }
        check(instance.runner.sessions() == 2, "sessions: a run ends with its last chat, the next chat starts a new run");
        check(instance.runner.ranks_agreed(), "sessions: both ranks saw the same orders in the same order (two chats, one after the other)");
    }
    {
        SessionToyInstance instance({});
        Executor ex(instance, options_for(2));
        const FakePrompt writer = prompt_of(20, 60, 3);
        const FakePrompt reader = prompt_of(160, 5, 5);
        instance.program->close_gate();
        auto a = submit(ex, writer, 200);
        auto b = submit(ex, reader, 200);
        instance.program->open_gate();
        const Outcome oa = finish_request(std::move(a));
        const Outcome ob = finish_request(std::move(b));
        check(!oa.error && !ob.error, "sessions: a chat that arrives while another writes is answered");
        check(instance.runner.sessions() == 1, "sessions: it joined the run that was live (one run for both)");
        check(instance.program->most_lanes_in_a_round() == 2 && instance.runner.ranks_agreed(), "sessions: both ranks went through the same joined run");
    }
    {
        SessionToyInstance instance({});
        Executor ex(instance, options_for(2));
        instance.program->refuse_next_round();
        const Outcome lost = run_one(ex, prompt_of(40, 10), 50);
        check(failed_with(lost, RequestErrorKind::CapacityRefusal), "sessions: a round that fails ends the run and is told to the chat");
        const Outcome next = run_one(ex, prompt_of(40, 10, 9), 50);
        check(!next.error && next.result.finish_reason == FinishReason::StopToken && instance.runner.sessions() == 2, "sessions: the next chat starts a new run and is answered");
        check(instance.runner.ranks_agreed(), "sessions: the ranks agreed through the lost run too");
    }
    {
        SessionToyInstance instance({});
        tp2::TpProgram<FakePackage, ToyModel>& p = *instance.program;
        const ResolvedExecutionOptions options = request_options(10).execution;
        const FakePrompt chat = prompt_of(60, 40, 12);
        const FakePlan base = p.plan_request_base(chat, options);
        FakePlan plan       = p.plan_request_for_lane(0, chat, base);
        FakePrompt copy     = chat;
        PrefillStepResult step = p.start_prefill_lane(0, std::move(copy), std::move(plan), TransientRegion{});
        while (!step.complete) { step = p.advance_prefill_lane(0); }
        p.resolve_prefill_lane(0, false);
        instance.port.close();
        bool cancelled = false;
        for (int i = 0; i < 400 && !cancelled; ++i) {
            cancelled = count_of(instance.card.events(), "cancel L0") == 1;
            if (!cancelled) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
        }
        check(cancelled, "sessions: the engine stopping ends the run and keeps the chat's conversation");
    }
    {
        SessionToyInstance instance({});
        tp2::TpProgram<FakePackage, ToyModel>& p = *instance.program;
        const ResolvedExecutionOptions options = request_options(10).execution;
        const FakePrompt chat = prompt_of(60, 40, 13);
        const FakePlan base = p.plan_request_base(chat, options);
        FakePlan plan       = p.plan_request_for_lane(0, chat, base);
        FakePrompt copy     = chat;
        PrefillStepResult step = p.start_prefill_lane(0, std::move(copy), std::move(plan), TransientRegion{});
        while (!step.complete) { step = p.advance_prefill_lane(0); }
        instance.port.close();
        bool ended = false;
        for (int i = 0; i < 400 && !ended; ++i) {
            ended = count_of(instance.card.events(), "first L0 final") == 1;
            if (!ended) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
        }
        check(ended && count_of(instance.card.events(), "cancel L0") == 0, "sessions: the engine stopping while the first word waits for its verdict ends the chat there");
    }
}

void scenario_session_driver_alone() {
    g_rig = "session driver, called directly";
    const auto read_done = [] {
        PrefillStepResult s;
        s.complete                = true;
        s.processed_prompt_tokens = 5;
        return s;
    };
    const auto command_of = [](tp2::PortUnitKind kind, std::uint32_t lane) {
        tp2::UnitCommand c;
        c.kind = kind;
        c.lane = lane;
        return c;
    };
    const auto idle_unit = [](const tp2::UnitCommand&) { return tp2::UnitReply{}; };
    const auto retained  = [](std::uint32_t) { return 0U; };
    {
        tp2::UnitPort port;
        tp2::TpSessionDriver driver(port, idle_unit, retained);
        std::atomic<bool> end_threw{false};
        std::thread runner([&] {
            auto first = driver.wait_session();
            if (!first) { return; }
            (void)driver.first_verdict(0, read_done());
            driver.fail(std::make_exception_ptr(std::runtime_error("the verdict could not be applied")));
            try {
                driver.end_session();
            } catch (...) {
                end_threw.store(true);
            }
        });
        (void)port.call(command_of(tp2::PortUnitKind::Begin, 0));
        bool told = false;
        try {
            tp2::UnitCommand ends = command_of(tp2::PortUnitKind::ResolveFirst, 0);
            ends.terminal         = true;
            (void)port.call(std::move(ends));
        } catch (const std::runtime_error&) {
            told = true;
        }
        runner.join();
        port.close();
        check(told, "driver alone: a run that fails after a verdict tells the caller who waits for it");
        check(!end_threw.load(), "driver alone: the end of a run that failed sends no second reply");
    }
    {
        tp2::UnitPort port;
        tp2::TpSessionDriver driver(port, idle_unit, retained);
        std::atomic<bool> release{false};
        std::atomic<bool> goes_on{false};
        std::thread runner([&] {
            auto first = driver.wait_session();
            if (!first) { return; }
            goes_on.store(!driver.first_verdict(0, read_done()));
            while (!release.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            driver.end_session();
        });
        (void)port.call(command_of(tp2::PortUnitKind::Begin, 0));
        std::thread watchdog([&] {
            for (int i = 0; i < 1500 && !release.load(); ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            release.store(true);
        });
        const auto reply = port.call(command_of(tp2::PortUnitKind::ResolveFirst, 0));
        const bool answered_at_once = !release.load();
        release.store(true);
        watchdog.join();
        runner.join();
        port.close();
        check(answered_at_once, "driver alone: the verdict of a first word that goes on is answered at once, not at the runner's next order");
        check(goes_on.load(), "driver alone: and the runner is told that the answer goes on");
        check(reply.lane_tokens.size() == 1, "driver alone: the reply names one lane's tokens (nothing is kept by a chat that goes on)");
    }
    {
        tp2::UnitPort port;
        tp2::TpSessionDriver driver(port, idle_unit, retained);
        std::atomic<bool> all_ended{false};
        std::thread runner([&] {
            auto first = driver.wait_session();
            if (!first) { return; }
            (void)driver.first_verdict(0, read_done());
            (void)driver.next_order(tp2::SessionBoundary{});
            const std::array<std::uint32_t, 2> lanes{0, 1};
            const std::array<TokenId, 2> tokens{7, 8};
            const std::array<std::int32_t, 2> counts{1, 1};
            tp2::SessionRound round;
            round.lanes = lanes;
            round.words = BatchedGeneratedRound{tokens, counts, 1};
            const tp2::SessionRoundVerdict v = driver.round_verdict(round);
            all_ended.store(v.terminal.size() == 2 && v.terminal[0] == 1 && v.terminal[1] == 1 && v.cancelled.size() == 2 && v.accepted.size() == 2);
            driver.end_session();
        });
        (void)port.call(command_of(tp2::PortUnitKind::Begin, 0));
        tp2::UnitCommand resolve_first = command_of(tp2::PortUnitKind::ResolveFirst, 0);
        (void)port.call(std::move(resolve_first));
        tp2::UnitCommand round = command_of(tp2::PortUnitKind::Round, 0);
        round.lanes            = {0, 1};
        round.budgets          = {RoundBudget{10}, RoundBudget{10}};
        (void)port.call(std::move(round));
        tp2::UnitCommand bad = command_of(tp2::PortUnitKind::ResolveRound, 0);
        bad.lanes            = {0, 1};
        bad.accepted         = {1};
        bad.terminal_rows    = {0};
        bad.cancelled_rows   = {0};
        bool refused         = false;
        try {
            (void)port.call(std::move(bad));
        } catch (const std::logic_error&) {
            refused = true;
        }
        port.close();
        runner.join();
        check(refused, "driver alone: a verdict that does not match its round is refused to the caller");
        check(all_ended.load(), "driver alone: and every row of that round ends for the runner");
    }
    {
        tp2::UnitPort port;
        tp2::TpSessionDriver driver(port, idle_unit, retained);
        std::atomic<bool> ended{false};
        std::thread runner([&] {
            auto first = driver.wait_session();
            if (!first) { return; }
            ended.store(driver.first_verdict(0, read_done()));
            driver.end_session();
        });
        (void)port.call(command_of(tp2::PortUnitKind::Begin, 0));
        bool refused = false;
        try {
            (void)port.call(command_of(tp2::PortUnitKind::ResolveFirst, 1));
        } catch (const std::logic_error&) {
            refused = true;
        }
        port.close();
        runner.join();
        check(refused && ended.load(), "driver alone: the verdict of a first word for another lane than the one read is refused and the read ends");
    }
    {
        tp2::UnitPort port;
        tp2::TpSessionDriver driver(port, idle_unit, retained);
        std::atomic<bool> refused{false};
        std::thread runner([&] {
            auto first = driver.wait_session();
            if (!first) { return; }
            (void)driver.first_verdict(0, read_done());
            (void)driver.next_order(tp2::SessionBoundary{});
            try {
                (void)driver.next_order(tp2::SessionBoundary{});
            } catch (const std::logic_error&) {
                refused.store(true);
            }
            driver.fail(std::make_exception_ptr(std::runtime_error("the runner lost its place")));
            driver.end_session();
        });
        (void)port.call(command_of(tp2::PortUnitKind::Begin, 0));
        (void)port.call(command_of(tp2::PortUnitKind::ResolveFirst, 0));
        tp2::UnitCommand round = command_of(tp2::PortUnitKind::Round, 0);
        round.lanes            = {0};
        round.budgets          = {RoundBudget{10}};
        bool told              = false;
        try {
            (void)port.call(std::move(round));
        } catch (const std::runtime_error&) {
            told = true;
        }
        port.close();
        runner.join();
        check(refused.load() && told, "driver alone: asking for the next order before the last one is answered is refused");
    }
}

struct ShareArm {
    std::size_t steps = 0, rounds_in_read = 0, longest_gap = 0, gap = 0;
    std::size_t reader_words = 0, writer_words = 0;
    bool ok = false;
};

ShareArm share_arm(bool rule) {
    FakeProgram::Config c;
    c.step_delay_ms  = 20;
    c.round_delay_ms = 2;
    c.pages_total    = 256;
    FakeInstance instance(c);
    if (rule) { instance.share = SchedulerConfig{}; }
    ConcurrentExecutor<FakeInstance> ex(instance, options_for(2));
    const FakePrompt writer = prompt_of(20, 600, 3);
    const FakePrompt reader = prompt_of(32 * 12, 5, 5);
    auto a = submit(ex, writer, 700);
    while (count_of(instance.program->events(), "round") < 5) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    auto b = submit(ex, reader, 50);
    const Outcome ob = finish_request(std::move(b));
    const Outcome oa = finish_request(std::move(a));
    ShareArm out;
    out.ok            = !oa.error && !ob.error;
    out.reader_words  = ob.result.generated_token_ids.size();
    out.writer_words  = oa.result.generated_token_ids.size();
    bool reading = false;
    std::string reader_lane;
    std::size_t starts = 0;
    for (const std::string& e : instance.program->events()) {
        if (e.rfind("start L", 0) == 0 && ++starts == 2) {
            reader_lane = e.substr(6, e.find(' ', 6) - 6);
            reading     = true;
            continue;
        }
        if (!reading) { continue; }
        if (e == "step " + reader_lane) { ++out.steps; out.longest_gap = std::max(out.longest_gap, out.gap); out.gap = 0; }
        else if (e.rfind("round", 0) == 0) { ++out.rounds_in_read; ++out.gap; }
        else if (e.rfind("first " + reader_lane, 0) == 0) { reading = false; }
    }
    return out;
}

void scenario_share_rule() {
    g_rig = "toy program, executor's share rule";
    const ShareArm alternation = share_arm(false);
    const ShareArm shared      = share_arm(true);
    const auto n               = [](std::size_t v) { return std::to_string(v); };
    if (std::getenv("SHARE_DEBUG") != nullptr) { std::fprintf(stderr, "share: alternation %zu rounds/%zu steps, rule %zu rounds/%zu steps\n", alternation.rounds_in_read, alternation.steps, shared.rounds_in_read, shared.steps); }
    check(alternation.ok && shared.ok, "share: both arms ran to their end without an error");
    check(alternation.steps >= 10 && shared.steps >= 10, "share: the reader was read in steps (" + n(alternation.steps) + " and " + n(shared.steps) + ")");
    check(alternation.rounds_in_read <= alternation.steps + 2, "share: without the rule the writer gets one round for every read step (" + n(alternation.rounds_in_read) + " rounds, " + n(alternation.steps) + " steps)");
    check(shared.rounds_in_read >= 5 * shared.steps, "share: with the rule the writer gets about equal card time: at least five rounds for every step (" + n(shared.rounds_in_read) + " rounds, " + n(shared.steps) + " steps)");
    check(shared.longest_gap <= 40, "share: the reader is never kept waiting for much more than equal card time: at most 40 rounds between two steps (" + n(shared.longest_gap) + ")");
    check(shared.reader_words == alternation.reader_words && shared.reader_words >= 5, "share: the reader is read to its end and answers the same words with and without the rule (" + n(shared.reader_words) + ", " + n(alternation.reader_words) + ")");
    check(shared.writer_words == alternation.writer_words && shared.writer_words > 100, "share: the writer writes the same words with and without the rule (" + n(shared.writer_words) + ", " + n(alternation.writer_words) + ")");
}

struct StartArm {
    bool ok = false;
    std::size_t rounds_start_to_start = 0, rounds_in_second_read = 0, rounds_second_to_third = 0;
    std::size_t first_words = 0, second_words = 0, second_want = 0;
};

StartArm start_arm(std::uint32_t second_tokens, bool second_after_rounds, bool third_with_second = false) {
    FakeProgram::Config c;
    c.lanes          = third_with_second ? 3U : 2U;
    c.pages_total    = 1024;
    c.max_context    = 4096;
    c.round_delay_ms = 2;
    FakeInstance instance(c);
    instance.share = SchedulerConfig{};
    ConcurrentExecutor<FakeInstance> ex(instance, options_for(c.lanes));
    const FakePrompt first  = prompt_of(20, 300, 3);
    const FakePrompt second = prompt_of(second_tokens, 40, 5);
    StartArm out;
    ConcurrentExecutor<FakeInstance>::Submission a, b, t;
    if (second_after_rounds) {
        a = submit(ex, first, 400);
        while (count_of(instance.program->events(), "round") < 4) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        b = submit(ex, second, 200);
        if (third_with_second) { t = submit(ex, prompt_of(48, 40, 9), 200); }
    } else {
        instance.program->close_gate();
        a = submit(ex, first, 400);
        b = submit(ex, second, 200);
        instance.program->open_gate();
    }
    const Outcome oa = finish_request(std::move(a));
    const Outcome ob = finish_request(std::move(b));
    const Outcome ot = third_with_second ? finish_request(std::move(t)) : Outcome{};
    out.ok           = !oa.error && !ob.error && !ot.error;
    out.first_words  = oa.result.generated_token_ids.size();
    out.second_words = ob.result.generated_token_ids.size();
    out.second_want  = expected_answer(second, 200).size() + 1;
    const std::vector<std::string> ev = instance.program->events();
    const std::size_t start_b = position_of(ev, "start L1");
    const std::size_t first_b = position_of(ev, "first L1");
    if (std::getenv("START_DEBUG") != nullptr) {
        std::fprintf(stderr, "start arm (%u tokens, later=%d):", second_tokens, second_after_rounds ? 1 : 0);
        for (std::size_t i = 0; i < ev.size() && i < 24; ++i) { std::fprintf(stderr, " | %s", ev[i].c_str()); }
        std::fprintf(stderr, "\n");
    }
    out.rounds_start_to_start = count_between(ev, position_of(ev, "start L0"), start_b, "round");
    out.rounds_in_second_read = count_between(ev, start_b, first_b, "round");
    if (third_with_second) { out.rounds_second_to_third = count_between(ev, first_b, position_of(ev, "start L2"), "round"); }
    return out;
}

void scenario_start_group() {
    g_rig = "toy program, executor's start group";
    const auto n = [](std::size_t v) { return std::to_string(v); };
    const StartArm together = start_arm(48, false);
    const StartArm longer   = start_arm(3000, false);
    const StartArm later    = start_arm(48, true);
    const StartArm third    = start_arm(48, true, true);
    check(together.ok && longer.ok && later.ok && third.ok, "start group: every answer came without an error");
    check(together.rounds_start_to_start == 0, "start group: two chats sent together: no round between the first one's start and the second one's (" + n(together.rounds_start_to_start) + ")");
    check(together.rounds_in_second_read == 0, "start group: two chats sent together: no round between the second one's start and its first word, its read ends within one piece (" + n(together.rounds_in_second_read) + ")");
    check(longer.rounds_start_to_start == 0, "start group: a long second read is admitted at once as well (" + n(longer.rounds_start_to_start) + " rounds before its start)");
    check(longer.rounds_in_second_read >= 1, "start group: a read of more than one piece keeps the share rule: the first chat's rounds come between its steps (" + n(longer.rounds_in_second_read) + ")");
    check(later.rounds_in_second_read >= 1, "start group: a chat that arrives after the first chat has written keeps the alternation: a round comes before its first word (" + n(later.rounds_in_second_read) + ")");
    check(third.rounds_second_to_third >= 1, "start group: outside a start, a chat that waits while another is read is admitted after a round, not at once (" + n(third.rounds_second_to_third) + " rounds between the second one's first word and the third one's start)");
    check(together.second_words == together.second_want && longer.second_words == longer.second_want && later.second_words == later.second_want,
          "start group: the second chat's answer is whole in every arm (" + n(together.second_words) + ", " + n(longer.second_words) + ", " + n(later.second_words) + " words)");
}

template <class Rig>
void run_all() {
    g_rig = Rig::name;
    scenario_one_request<Rig>();
    scenario_output_limit<Rig>();
    scenario_ragged_rounds<Rig>();
    scenario_stop_string<Rig>();
    scenario_two_lanes<Rig>();
    scenario_reuse<Rig>();
    scenario_lane_choice<Rig>();
    scenario_forget_idle_chats<Rig>();
    scenario_cancel<Rig>();
    scenario_cancel_at_a_boundary<Rig>();
    scenario_cancel_in_a_round<Rig>();
    scenario_cancel_while_its_chat_is_read<Rig>();
    scenario_cancel_while_a_joining_chat_is_read_whole<Rig>();
    scenario_too_big<Rig>();
    scenario_admission_waits<Rig>();
    scenario_eviction<Rig>();
    scenario_empty_answer<Rig>();
    scenario_queue_timeout<Rig>();
    scenario_pending_clock_waits_for_the_reader<Rig>();
    scenario_pending_clock_runs_while_no_slot_is_free<Rig>();
    scenario_pending_clock_counts_from_the_arrival<Rig>();
    scenario_pending_clock_held_request_can_be_cancelled<Rig>();
    scenario_pending_clock_candidate_behind_a_waiting_head<Rig>();
    scenario_overload<Rig>();
    scenario_round_refused<Rig>();
    scenario_stats<Rig>();
}

}

int main() {
    run_all<FakeRig>();
    run_all<TpToyRig>();
    run_all<SessionToyRig>();
    scenario_share_rule();
    scenario_start_group();
    scenario_sessions();
    scenario_session_driver_alone();
    scenario_tp_program_alone();
    scenario_the_flag_is_for_one_start();
    scenario_pending_clock_without_the_program_saying_so();
    scenario_pending_clock_whole_read();
    std::printf("executor_conformance: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
