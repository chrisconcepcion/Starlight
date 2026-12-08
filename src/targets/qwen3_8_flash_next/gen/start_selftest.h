#pragma once


#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <utility>

#include "serve_job.h"
#include "start_policy.h"

namespace starlight::flash_next::selftest {

inline constexpr const char* kPrompt = "Explain in about eighty words how a refrigerator keeps food cold.";
inline constexpr int kMaxTokens = 16;
inline constexpr int kTimeoutS = 180;

struct Result {
    bool ok = false;
    std::string why;
    int prompt_tokens = 0, completion_tokens = 0;
    double ms = 0;
};

inline Result ask(serve::JobQueue& q, int timeout_s = kTimeoutS, const char* prompt = kPrompt, int max_tokens = kMaxTokens) {
    auto job = std::make_shared<serve::Job>();
    job->prompt_text = prompt;
    job->max_tokens = max_tokens;
    job->temperature = 0.f;
    job->top_k = 1;
    job->top_p = 1.f;
    job->presence_penalty = 0.f;
    job->seed = 1;
    job->seed_set = true;
    const auto t0 = std::chrono::steady_clock::now();
    q.push(job);
    Result r;
    for (;;) {
        serve::Event ev;
        const auto w = job->wait_event_for(ev, 250);
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (w == serve::Job::Wait::Timeout) {
#if !defined(STARLIGHT_SELFTEST_MUTANT_NO_TIMEOUT)
            if (timeout_s > 0 && el > timeout_s) {
                job->cancelled.store(true);
                r.why = "timed out after " + std::to_string(timeout_s) + " s without an answer";
                r.ms = el * 1000.0;
                return r;
            }
#endif
            continue;
        }
        if (w == serve::Job::Wait::Text) continue;
        r.ms = el * 1000.0;
        if (ev.kind == serve::Event::Done) {
            r.ok = true;
            r.prompt_tokens = ev.usage.prompt_tokens;
            r.completion_tokens = ev.usage.completion_tokens;
            return r;
        }
#if defined(STARLIGHT_SELFTEST_MUTANT_ERROR_IGNORED)
        r.ok = true;
        return r;
#else
        r.why = ev.text.empty() ? "the engine ended the request with an error" : ev.text;
        return r;
#endif
    }
}

inline bool run_on_engine_thread(serve::JobQueue& q, std::function<void()> fn, int timeout_s = 60) {
    auto done = std::make_shared<std::promise<bool>>();
    auto fut = done->get_future();
    auto job = std::make_shared<serve::Job>();
    job->task = [done, fn = std::move(fn)]() {
        try {
            fn();
            done->set_value(true);
        } catch (...) {
            done->set_value(false);
        }
    };
    q.push(job);
    if (fut.wait_for(std::chrono::seconds(timeout_s)) != std::future_status::ready) return false;
    return fut.get();
}

enum class Action { Serve, Restart, GiveUp };

inline Action decide(const Result& r, int attempt, int max_attempts) {
    if (r.ok) return Action::Serve;
    return start_policy::selftest_restart_allowed(attempt, max_attempts) ? Action::Restart : Action::GiveUp;
}

}
