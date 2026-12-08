#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "serve_image.h"

namespace starlight::flash_next::serve {

struct Usage {
    int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    int spec_proposed = 0, spec_accepted = 0;
    std::string finish = "stop";
};

struct Event {
    enum Kind { Text, Done, Error } kind = Text;
    std::string text;
    int tokens = 0;
    int status = 500;
    Usage usage;
};

class Job {
public:
    std::string prompt_text;
    std::string api_key;
    std::vector<std::shared_ptr<const ImageEmb>> images;
    int max_tokens = 256;
    float temperature = 1.0f, top_p = 0.95f, presence_penalty = 0.f;
    int top_k = 20;
    std::uint64_t seed = 0;
    bool seed_set = false;
    bool thinking = true;
    int gate_mode = -1;
    int depth_fixed = -1;
    int copy_min = -1;
    int copy_k = -1;
    int pf_depth = -1;
    int pf_n = -1;
    int dtau_pct = -1;
    std::chrono::steady_clock::time_point submitted = std::chrono::steady_clock::now();
    std::atomic<bool> cancelled{false};
    std::function<void()> task;

    void push_text(const std::string& piece) {
        pending_ += piece;
        ++pending_tokens_;
    }
    void flush() {
        if (pending_.empty()) return;
        std::size_t keep = incomplete_tail(pending_);
        const std::size_t n = pending_.size() - keep;
        if (n == 0) return;
        Event e;
        e.kind = Event::Text;
        e.text = pending_.substr(0, n);
        e.tokens = pending_tokens_;
        pending_.erase(0, n);
        pending_tokens_ = 0;
        post(std::move(e));
    }
    void finish(const Usage& u) {
        if (!pending_.empty()) {
            std::size_t keep = incomplete_tail(pending_);
            if (keep) {
                pending_.erase(pending_.size() - keep);
                pending_ += "\xEF\xBF\xBD";
            }
            flush();
        }
        Event e;
        e.kind = Event::Done;
        e.usage = u;
        post(std::move(e));
    }
    void fail(int status, const std::string& message) {
        Event e;
        e.kind = Event::Error;
        e.status = status;
        e.text = message;
        post(std::move(e));
    }

    bool wait_event(Event& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return !q_.empty(); });
        out = std::move(q_.front());
        q_.pop_front();
        return out.kind == Event::Text;
    }
    enum class Wait { Text, End, Timeout };
    Wait wait_event_for(Event& out, int ms) {
        std::unique_lock<std::mutex> lk(m_);
        if (!cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !q_.empty(); })) return Wait::Timeout;
        out = std::move(q_.front());
        q_.pop_front();
        return out.kind == Event::Text ? Wait::Text : Wait::End;
    }

private:
    void post(Event&& e) {
        {
            std::lock_guard<std::mutex> lk(m_);
            q_.push_back(std::move(e));
        }
        cv_.notify_one();
    }
    static std::size_t incomplete_tail(const std::string& s) {
        const std::size_t n = s.size();
        for (std::size_t back = 1; back <= 3 && back <= n; ++back) {
            const unsigned char c = static_cast<unsigned char>(s[n - back]);
            if ((c & 0xC0) == 0x80) continue;
            const std::size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return need > back ? back : 0;
        }
        return 0;
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Event> q_;
    std::string pending_;
    int pending_tokens_ = 0;
};

class JobQueue {
public:
    void push(std::shared_ptr<Job> j) {
        {
            std::lock_guard<std::mutex> lk(m_);
            q_.push_back(std::move(j));
        }
        cv_.notify_one();
    }
    std::shared_ptr<Job> pop() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return closed_ || !q_.empty(); });
        if (q_.empty()) return nullptr;
        auto j = std::move(q_.front());
        q_.pop_front();
        return j;
    }
    std::shared_ptr<Job> pop_for(int timeout_ms) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait_for(lk, std::chrono::milliseconds(std::max(1, timeout_ms)), [&] { return closed_ || !q_.empty(); });
        if (q_.empty()) return nullptr;
        auto j = std::move(q_.front());
        q_.pop_front();
        return j;
    }
    std::shared_ptr<Job> try_pop() {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return nullptr;
        auto j = std::move(q_.front());
        q_.pop_front();
        return j;
    }
    std::size_t size() {
        std::lock_guard<std::mutex> lk(m_);
        return q_.size();
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(m_);
        return closed_;
    }
    void close() {
        {
            std::lock_guard<std::mutex> lk(m_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool closed_ = false;
};

}
