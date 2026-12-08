#include "start_selftest.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

using namespace starlight::flash_next;
namespace sp = starlight::flash_next::start_policy;
namespace st = starlight::flash_next::selftest;
namespace serve = starlight::flash_next::serve;

namespace {
int g_ran = 0, g_failed = 0;

void check(const char* name, bool ok) {
    ++g_ran;
    if (!ok) ++g_failed;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    std::fflush(stdout);
}

enum class Mode { Answer, Error, ErrorNoText, Silent };

struct FakeEngine {
    serve::JobQueue q;
    std::thread t;
    std::atomic<int> requests{0}, tasks{0};
    std::mutex m;
    std::string last_prompt;
    int last_max_tokens = 0, last_top_k = 0;
    float last_temperature = -1.f;
    bool last_seed_set = false;

    void start(Mode mode) {
        t = std::thread([this, mode]() {
            for (;;) {
                auto j = q.pop();
                if (!j) return;
                if (j->task) {
                    ++tasks;
                    j->task();
                    continue;
                }
                ++requests;
                {
                    std::lock_guard<std::mutex> lk(m);
                    last_prompt = j->prompt_text;
                    last_max_tokens = j->max_tokens;
                    last_top_k = j->top_k;
                    last_temperature = j->temperature;
                    last_seed_set = j->seed_set;
                }
                switch (mode) {
                    case Mode::Answer: {
                        j->push_text("A refrigerator moves heat ");
                        j->flush();
                        serve::Usage u;
                        u.prompt_tokens = 16;
                        u.completion_tokens = 16;
                        j->finish(u);
                        break;
                    }
                    case Mode::Error: j->fail(500, "flash_next: router ids poll: an illegal memory access was encountered"); break;
                    case Mode::ErrorNoText: j->fail(500, ""); break;
                    case Mode::Silent: break;
                }
            }
        });
    }
    ~FakeEngine() {
        q.close();
        if (t.joinable()) t.join();
    }
};

bool ask_with_watchdog(serve::JobQueue& q, int timeout_s, int watchdog_s, st::Result& out) {
    auto fut = std::make_shared<std::future<st::Result>>(std::async(std::launch::async, [&q, timeout_s]() { return st::ask(q, timeout_s); }));
    if (fut->wait_for(std::chrono::seconds(watchdog_s)) != std::future_status::ready) {
        static std::shared_ptr<std::future<st::Result>> leaked;
        leaked = fut;
        return false;
    }
    out = fut->get();
    return true;
}

struct Chain { int starts = 0; st::Action last = st::Action::Serve; };
Chain run_chain(int fail_first, int max_attempts) {
    Chain c;
    for (int attempt = 1; attempt <= 64; ++attempt) {
        ++c.starts;
        st::Result r;
        r.ok = !(fail_first < 0 || attempt <= fail_first);
        c.last = st::decide(r, attempt, max_attempts);
        if (c.last != st::Action::Restart) return c;
    }
    return c;
}
}

int main() {
    check("desktop_selftest_unset_is_on", sp::selftest_enabled(nullptr, true));
    check("desktop_selftest_empty_is_on", sp::selftest_enabled("", true));
    check("desktop_selftest_0_turns_it_off", !sp::selftest_enabled("0", true));
    check("desktop_selftest_1_is_on", sp::selftest_enabled("1", true));
    check("desktop_selftest_typo_is_on", sp::selftest_enabled("x", true));
    check("other_selftest_unset_is_off", !sp::selftest_enabled(nullptr, false));
    check("other_selftest_empty_is_off", !sp::selftest_enabled("", false));
    check("other_selftest_0_is_off", !sp::selftest_enabled("0", false));
    check("other_selftest_1_turns_it_on", sp::selftest_enabled("1", false));
    check("other_selftest_typo_is_off", !sp::selftest_enabled("x", false));

    check("tries_default_is_5", sp::selftest_max_attempts(nullptr) == 5 && sp::selftest_max_attempts("") == 5 && sp::kSelftestDefaultAttempts == 5);
    check("tries_1_to_9_are_taken", sp::selftest_max_attempts("1") == 1 && sp::selftest_max_attempts("3") == 3 && sp::selftest_max_attempts("9") == 9);
    check("tries_nonsense_is_the_default", sp::selftest_max_attempts("0") == 5 && sp::selftest_max_attempts("10") == 5 && sp::selftest_max_attempts("x") == 5 && sp::selftest_max_attempts("-2") == 5);
    check("attempt_unset_is_1", sp::selftest_attempt(nullptr) == 1 && sp::selftest_attempt("") == 1);
    check("attempt_2_to_9_are_taken", sp::selftest_attempt("2") == 2 && sp::selftest_attempt("9") == 9);
    check("attempt_nonsense_is_1", sp::selftest_attempt("0") == 1 && sp::selftest_attempt("x") == 1 && sp::selftest_attempt("12") == 1);

    check("restart_allowed_on_the_first_start", sp::selftest_restart_allowed(1, 5));
    check("restart_allowed_on_the_fourth_of_five", sp::selftest_restart_allowed(4, 5));
    check("restart_not_allowed_on_the_fifth_of_five", !sp::selftest_restart_allowed(5, 5));
    check("restart_not_allowed_beyond_the_limit", !sp::selftest_restart_allowed(6, 5) && !sp::selftest_restart_allowed(9, 5));
    check("restart_not_allowed_when_one_start_only", !sp::selftest_restart_allowed(1, 1));
    for (int max : {1, 2, 3, 5, 9}) {
        const Chain c = run_chain(-1, max);
        char name[96];
        std::snprintf(name, sizeof name, "chain_of_a_broken_card_ends_after_exactly_%d_starts", max);
        check(name, c.starts == max && c.last == st::Action::GiveUp);
    }
    {
        const Chain c = run_chain(2, 5);
        check("chain_two_faults_then_clean_is_three_starts_and_serves", c.starts == 3 && c.last == st::Action::Serve);
    }
    {
        const Chain c = run_chain(0, 5);
        check("chain_clean_first_start_serves_at_once", c.starts == 1 && c.last == st::Action::Serve);
    }
    {
        const Chain c = run_chain(4, 5);
        check("chain_four_faults_then_clean_on_the_last_start_serves", c.starts == 5 && c.last == st::Action::Serve);
    }

    check("question_is_short_and_the_wait_is_bounded", std::strlen(st::kPrompt) > 20 && st::kMaxTokens >= 8 && st::kMaxTokens <= 64 && st::kTimeoutS >= 60 && st::kTimeoutS <= 600);

    {
        FakeEngine eng;
        eng.start(Mode::Answer);
        st::Result r;
        const bool returned = ask_with_watchdog(eng.q, 5, 20, r);
        check("answer_returns", returned);
        check("answer_passes_and_carries_the_usage", returned && r.ok && r.prompt_tokens == 16 && r.completion_tokens == 16 && r.why.empty());
        std::lock_guard<std::mutex> lk(eng.m);
        check("question_is_the_fixed_text_with_the_fixed_length", eng.requests == 1 && eng.last_prompt == st::kPrompt && eng.last_max_tokens == st::kMaxTokens);
        check("question_is_greedy_and_seeded", eng.last_temperature == 0.f && eng.last_top_k == 1 && eng.last_seed_set);
    }

    {
        FakeEngine eng;
        eng.start(Mode::Error);
        st::Result r;
        const bool returned = ask_with_watchdog(eng.q, 5, 20, r);
        check("engine_error_returns", returned);
        check("engine_error_fails_the_selftest", returned && !r.ok);
        check("engine_error_keeps_the_engines_words", returned && r.why.find("illegal memory access") != std::string::npos);
        st::Result fail_r; fail_r.ok = false;
        check("engine_error_on_a_first_start_means_restart", st::decide(fail_r, 1, 5) == st::Action::Restart);
    }
    {
        FakeEngine eng;
        eng.start(Mode::ErrorNoText);
        st::Result r;
        const bool returned = ask_with_watchdog(eng.q, 5, 20, r);
        check("engine_error_without_text_still_fails", returned && !r.ok && !r.why.empty());
    }

    {
        FakeEngine eng;
        eng.start(Mode::Silent);
        st::Result r;
        const auto t0 = std::chrono::steady_clock::now();
        const bool returned = ask_with_watchdog(eng.q, 1, 8, r);
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check("silent_engine_gives_up_by_itself", returned);
        check("silent_engine_fails_the_selftest_with_a_timeout_text", returned && !r.ok && r.why.find("timed out") != std::string::npos);
        check("silent_engine_wait_is_about_the_timeout", returned && el >= 0.9 && el < 4.0);
        if (!returned) {
            std::printf("start_selftest_test: %d checks, %d failed\n", g_ran, g_failed);
            std::fflush(stdout);
            std::_Exit(1);
        }
    }

    {
        FakeEngine eng;
        eng.start(Mode::Answer);
        std::atomic<int> ran{0};
        const bool ok = st::run_on_engine_thread(eng.q, [&ran]() { ++ran; }, 5);
        check("task_runs_on_the_engine_thread_and_reports_done", ok && ran == 1 && eng.tasks == 1 && eng.requests == 0);
        const bool threw = st::run_on_engine_thread(eng.q, []() { throw 1; }, 5);
        check("task_that_throws_reports_not_done", !threw);
    }

    std::printf("start_selftest_test: %d checks, %d failed\n", g_ran, g_failed);
    std::fflush(stdout);
    return g_failed == 0 ? 0 : 1;
}
