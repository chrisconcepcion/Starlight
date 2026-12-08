#pragma once

#include "runtime/contract/types.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

enum class PortUnitKind : std::uint8_t {
    Begin,
    Advance,
    ResolveFirst,
    Round,
    ResolveRound,
    Cancel,
    Abort,
    Evict,
};

struct UnitCommand {
    PortUnitKind kind = PortUnitKind::Begin;
    std::uint32_t lane = 0;
    bool terminal = false;
    std::vector<std::uint32_t> lanes;
    std::vector<RoundBudget> budgets;
    std::vector<std::uint32_t> accepted;
    std::vector<std::uint8_t> terminal_rows;
    std::vector<std::uint8_t> cancelled_rows;
    std::shared_ptr<void> payload;
    const std::atomic<bool>* cancel = nullptr;
};

struct UnitReply {
    PrefillStepResult step;
    BatchedGeneratedRound round;
    std::vector<std::uint32_t> lane_tokens;
    std::exception_ptr error;
};

class PortClosed : public std::runtime_error {
public:
    PortClosed() : std::runtime_error("the two-card engine's rank threads are gone (the port to them is closed)") {}
};

inline constexpr std::int64_t kPortSpinNs = 200'000;

inline void port_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

class UnitPort {
public:
    UnitReply call(UnitCommand command) {
        std::unique_lock lock(mutex_);
        if (closed_) { throw PortClosed(); }
        if (phase_ != Phase::Idle) { throw std::logic_error("the unit port has a command in flight already (one caller at a time)"); }
        command_ = std::move(command);
        phase_   = Phase::Posted;
        to_runner_.notify_one();
        lock.unlock();
        spin_until([&] { return phase_.load(std::memory_order_acquire) == Phase::Replied || closed_.load(std::memory_order_acquire); });
        lock.lock();
        to_caller_.wait(lock, [&] { return phase_ == Phase::Replied || closed_; });
        if (phase_ != Phase::Replied) {
            phase_ = Phase::Idle;
            throw PortClosed();
        }
        UnitReply out = std::move(reply_);
        reply_        = UnitReply{};
        phase_        = Phase::Idle;
        if (out.error) { std::rethrow_exception(out.error); }
        return out;
    }

    [[nodiscard]] std::optional<UnitCommand> wait() {
        spin_until([&] { return phase_.load(std::memory_order_acquire) == Phase::Posted || closed_.load(std::memory_order_acquire); });
        std::unique_lock lock(mutex_);
        to_runner_.wait(lock, [&] { return phase_ == Phase::Posted || closed_; });
        if (closed_) { return std::nullopt; }
        phase_ = Phase::Taken;
        return std::move(command_);
    }

    void reply(UnitReply reply) {
        std::lock_guard lock(mutex_);
        if (closed_) { return; }
        if (phase_ != Phase::Taken) { throw std::logic_error("the unit port has no command to answer"); }
        reply_ = std::move(reply);
        phase_ = Phase::Replied;
        to_caller_.notify_one();
    }

    void close() noexcept {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        to_caller_.notify_all();
        to_runner_.notify_all();
    }

    [[nodiscard]] bool closed() const noexcept {
        std::lock_guard lock(mutex_);
        return closed_;
    }

private:
    enum class Phase : std::uint8_t { Idle, Posted, Taken, Replied };

    template <class Ready>
    static void spin_until(Ready&& ready) {
        if (ready()) { return; }
        const auto t0 = std::chrono::steady_clock::now();
        for (int n = 1;; ++n) {
            port_cpu_relax();
            if (ready()) { return; }
            if ((n & 63) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::nanoseconds(kPortSpinNs)) { return; }
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable to_runner_;
    std::condition_variable to_caller_;
    std::atomic<Phase> phase_{Phase::Idle};
    std::atomic<bool> closed_{false};
    UnitCommand command_;
    UnitReply reply_;
};

}
