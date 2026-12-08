#include "core/buffer_refusal.h"
#include "runtime/tp2/tp_unit_port.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::runtime;
using namespace starlight::runtime::tp2;

int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

using namespace std::chrono_literals;

struct EchoRunner {
    explicit EchoRunner(UnitPort& p, std::function<UnitReply(const UnitCommand&)> f) : port(p), fn(std::move(f)), thread([this] { run(); }) {}
    ~EchoRunner() {
        port.close();
        thread.join();
    }
    void run() {
        while (auto cmd = port.wait()) {
            ++seen;
            UnitReply r;
            try {
                r = fn(*cmd);
            } catch (...) {
                r.error = std::current_exception();
            }
            port.reply(std::move(r));
        }
        ended = true;
    }
    UnitPort& port;
    std::function<UnitReply(const UnitCommand&)> fn;
    std::atomic<int> seen{0};
    std::atomic<bool> ended{false};
    std::thread thread;
};

UnitCommand command(PortUnitKind kind, std::uint32_t lane) {
    UnitCommand c;
    c.kind = kind;
    c.lane = lane;
    return c;
}

void scenario_ping_pong() {
    UnitPort port;
    std::vector<std::int32_t> counts;
    std::vector<TokenId> words;
    EchoRunner runner(port, [&](const UnitCommand& c) {
        UnitReply r;
        r.step.processed_prompt_tokens = c.lane * 10 + static_cast<std::uint32_t>(c.kind);
        r.step.complete                = c.terminal;
        r.step.summary.prompt_tokens   = static_cast<std::uint32_t>(c.lanes.size() + c.accepted.size() * 100 + c.budgets.size() * 10000);
        counts.assign(c.lanes.begin(), c.lanes.end());
        words.assign(c.accepted.begin(), c.accepted.end());
        r.round.tokens     = words;
        r.round.row_counts = counts;
        r.round.row_stride = c.lanes.empty() ? 1U : static_cast<std::uint32_t>(c.lanes.size());
        return r;
    });
    bool all_right = true;
    for (int i = 0; i < 1000; ++i) {
        UnitCommand c = command(i % 2 ? PortUnitKind::Round : PortUnitKind::ResolveRound, static_cast<std::uint32_t>(i % 3));
        c.terminal    = (i % 5) == 0;
        c.lanes       = {0, 1};
        c.accepted    = {static_cast<std::uint32_t>(i), 7, 9};
        c.budgets.assign(static_cast<std::size_t>(i % 4), RoundBudget{3});
        const UnitReply r = port.call(std::move(c));
        const std::uint32_t want_step = static_cast<std::uint32_t>(i % 3) * 10 + static_cast<std::uint32_t>(i % 2 ? PortUnitKind::Round : PortUnitKind::ResolveRound);
        const std::uint32_t want_sum  = 2 + 3 * 100 + static_cast<std::uint32_t>(i % 4) * 10000;
        all_right = all_right && r.step.processed_prompt_tokens == want_step && r.step.complete == ((i % 5) == 0) && r.step.summary.prompt_tokens == want_sum &&
                    r.round.tokens.size() == 3 && r.round.tokens[0] == i && r.round.tokens[2] == 9 && r.round.row_counts.size() == 2 && r.round.row_stride == 2;
    }
    check(all_right, "ping-pong: 1000 commands, every field of the command and of the reply arrived as it was sent");
    check(runner.seen.load() == 1000, "ping-pong: the runner saw exactly 1000 commands");
}

void scenario_errors() {
    UnitPort port;
    EchoRunner runner(port, [&](const UnitCommand& c) -> UnitReply {
        if (c.kind == PortUnitKind::Round) { throw BufferRefusal("toy.round", 1, 0, 0); }
        if (c.kind == PortUnitKind::Begin) { throw std::runtime_error("the toy card broke"); }
        return UnitReply{};
    });
    bool refusal = false;
    try {
        (void)port.call(command(PortUnitKind::Round, 0));
    } catch (const BufferRefusal&) {
        refusal = true;
    } catch (...) {
    }
    check(refusal, "errors: a refused round is a BufferRefusal in the caller");
    std::string what;
    try {
        (void)port.call(command(PortUnitKind::Begin, 0));
    } catch (const std::runtime_error& e) {
        what = e.what();
    } catch (...) {
    }
    check(what == "the toy card broke", "errors: a failed read keeps its words");
    bool fine = false;
    try {
        (void)port.call(command(PortUnitKind::Advance, 0));
        fine = true;
    } catch (...) {
    }
    check(fine, "errors: after a failed unit the port goes on");
}

void scenario_close() {
    {
        UnitPort port;
        std::atomic<bool> got_nothing{false};
        std::thread runner([&] { got_nothing = !port.wait().has_value(); });
        std::this_thread::sleep_for(20ms);
        port.close();
        runner.join();
        check(got_nothing.load(), "close: a runner that waits for a command is woken and gets none");
    }
    {
        UnitPort port;
        std::atomic<int> state{0};
        std::thread runner([&] {
            auto cmd = port.wait();
            state = cmd.has_value() ? 1 : -1;
        });
        std::thread closer([&] {
            while (state.load() == 0) { std::this_thread::sleep_for(1ms); }
            std::this_thread::sleep_for(20ms);
            port.close();
        });
        bool closed_error = false;
        try {
            (void)port.call(command(PortUnitKind::Round, 0));
        } catch (const PortClosed&) {
            closed_error = true;
        }
        runner.join();
        closer.join();
        check(closed_error, "close: a caller that waits for a reply is woken with PortClosed");
    }
    {
        UnitPort port;
        port.close();
        auto f = std::async(std::launch::async, [&] {
            try {
                (void)port.call(command(PortUnitKind::Round, 0));
            } catch (const PortClosed&) {
                return true;
            }
            return false;
        });
        check(f.wait_for(2s) == std::future_status::ready && f.get(), "close: a call on a closed port throws PortClosed at once");
        check(port.closed(), "close: the port says it is closed");
    }
    {
        UnitPort port;
        std::atomic<bool> taken{false}, answered_quietly{false};
        std::thread runner([&] {
            auto cmd = port.wait();
            taken = true;
            std::this_thread::sleep_for(60ms);
            try {
                port.reply(UnitReply{});
                answered_quietly = true;
            } catch (...) {
            }
        });
        std::thread closer([&] {
            while (!taken.load()) { std::this_thread::sleep_for(1ms); }
            port.close();
        });
        try {
            (void)port.call(command(PortUnitKind::Round, 0));
        } catch (const PortClosed&) {
        }
        runner.join();
        closer.join();
        check(answered_quietly.load(), "close: a reply after the port closed is dropped, not an error");
    }
    {
        UnitPort port;
        port.close();
        port.close();
        check(!port.wait().has_value(), "close: wait on a closed port gives nothing");
    }
}

void scenario_misuse() {
    UnitPort port;
    std::promise<void> release;
    auto released = release.get_future().share();
    std::atomic<bool> taken{false};
    EchoRunner runner(port, [&](const UnitCommand&) {
        taken = true;
        released.wait();
        return UnitReply{};
    });
    std::thread first([&] { (void)port.call(command(PortUnitKind::Round, 0)); });
    while (!taken.load()) { std::this_thread::sleep_for(1ms); }
    bool refused = false;
    try {
        (void)port.call(command(PortUnitKind::Round, 1));
    } catch (const std::logic_error&) {
        refused = true;
    } catch (...) {
    }
    release.set_value();
    first.join();
    check(refused, "misuse: a second command while one is in flight is refused");

    UnitPort lone;
    bool no_command = false;
    try {
        lone.reply(UnitReply{});
    } catch (const std::logic_error&) {
        no_command = true;
    }
    check(no_command, "misuse: an answer when no command was taken is refused");
}

void scenario_stress() {
    UnitPort port;
    std::atomic<std::uint32_t> counter{0};
    EchoRunner runner(port, [&](const UnitCommand& c) {
        if (c.lane % 7 == 0) { std::this_thread::sleep_for(std::chrono::microseconds(300)); }
        UnitReply r;
        r.step.processed_prompt_tokens = c.lane + 1;
        ++counter;
        return r;
    });
    bool all_right = true;
    for (std::uint32_t i = 0; i < 3000; ++i) {
        if (i % 11 == 0) { std::this_thread::sleep_for(std::chrono::microseconds(200)); }
        const UnitReply r = port.call(command(PortUnitKind::Advance, i));
        all_right = all_right && r.step.processed_prompt_tokens == i + 1;
    }
    check(all_right && counter.load() == 3000, "stress: 3000 commands, each answered once with its own answer");
}

}

int main() {
    scenario_ping_pong();
    scenario_errors();
    scenario_close();
    scenario_misuse();
    scenario_stress();
    std::printf("tp_unit_port: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
