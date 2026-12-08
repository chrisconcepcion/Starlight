#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace starlight::flash_next {

class StageCore {
public:
    static constexpr int kSlots = 4;
    struct alignas(64) Batch {
        void (*call)(void*, int) = nullptr;
        void* ctx = nullptr;
        int n = 0;
        std::atomic<int> next{0}, done{0}, inside{0};
    };
#if defined(FLASH_STAGEPOOL_TEST_HOOKS)
    std::function<void(Batch*)> hook_loaded;
    std::function<void(Batch*)> hook_registered;
    std::function<void(Batch*)> hook_released;
    int inside_total() {
        int s = 0;
        for (auto& b : pool_) s += b.inside.load(std::memory_order_acquire);
        return s;
    }
#endif

    explicit StageCore(int n_workers, std::function<void()> on_worker_start = {}) : on_start_(std::move(on_worker_start)) {
        for (auto& sl : slot_) sl.store(nullptr);
        for (auto& c : claimed_) c.store(false);
        for (int i = 0; i < n_workers; ++i) ths_.emplace_back([this] { worker(); });
    }
    ~StageCore() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : ths_) t.join();
    }
    StageCore(const StageCore&) = delete;
    StageCore& operator=(const StageCore&) = delete;
    int workers() const { return static_cast<int>(ths_.size()); }

    template <class F>
    void run(int n, F&& f) {
        if (n <= 0) return;
        if (n == 1 || ths_.empty()) {
            for (int i = 0; i < n; ++i) f(i);
            return;
        }
        int sidx = -1;
        Batch* bp = nullptr;
#if defined(FLASH_STAGEPOOL_FALSIFIER_STACK_BATCH)
        Batch local;
        local.n = n;
        local.ctx = &f;
        local.call = [](void* c, int i) { (*static_cast<std::remove_reference_t<F>*>(c))(i); };
        bp = &local;
        while (sidx < 0) {
            for (int k = 0; k < kSlots && sidx < 0; ++k) {
                Batch* expected = nullptr;
                if (slot_[k].compare_exchange_strong(expected, bp, std::memory_order_acq_rel)) sidx = k;
            }
            if (sidx < 0) std::this_thread::yield();
        }
#else
        while (sidx < 0) {
            for (int k = 0; k < kSlots && sidx < 0; ++k) {
                bool expected = false;
                if (claimed_[k].compare_exchange_strong(expected, true, std::memory_order_acq_rel)) sidx = k;
            }
            if (sidx < 0) std::this_thread::yield();
        }
        bp = &pool_[sidx];
        bp->n = n;
        bp->ctx = &f;
        bp->call = [](void* c, int i) { (*static_cast<std::remove_reference_t<F>*>(c))(i); };
        bp->next.store(0, std::memory_order_relaxed);
        bp->done.store(0, std::memory_order_relaxed);
        slot_[sidx].store(bp, std::memory_order_release);
#endif
        Batch& b = *bp;
        live_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            { std::lock_guard<std::mutex> lk(mu_); }
            cv_.notify_all();
        }
        work_on(&b);
        while (b.done.load(std::memory_order_acquire) < n) {
#if defined(__SSE2__)
            _mm_pause();
#endif
        }
        slot_[sidx].store(nullptr, std::memory_order_release);
        live_.fetch_sub(1, std::memory_order_acq_rel);
        while (b.inside.load(std::memory_order_acquire) > 0) {
#if defined(__SSE2__)
            _mm_pause();
#endif
        }
#if !defined(FLASH_STAGEPOOL_FALSIFIER_STACK_BATCH)
        claimed_[sidx].store(false, std::memory_order_release);
#endif
    }

private:
    void work_on(Batch* b) {
        for (;;) {
            const int i = b->next.fetch_add(1, std::memory_order_acq_rel);
            if (i >= b->n) return;
            b->call(b->ctx, i);
            b->done.fetch_add(1, std::memory_order_release);
        }
    }
    void worker() {
        if (on_start_) on_start_();
        int idle = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            bool did = false;
            for (int k = 0; k < kSlots; ++k) {
                Batch* b = slot_[k].load(std::memory_order_acquire);
                if (!b) continue;
#if defined(FLASH_STAGEPOOL_TEST_HOOKS)
                if (hook_loaded) hook_loaded(b);
#endif
                b->inside.fetch_add(1, std::memory_order_acq_rel);
#if defined(FLASH_STAGEPOOL_TEST_HOOKS)
                if (hook_registered) hook_registered(b);
#endif
                if (slot_[k].load(std::memory_order_acquire) != b) {
                    b->inside.fetch_sub(1, std::memory_order_acq_rel);
#if defined(FLASH_STAGEPOOL_TEST_HOOKS)
                    if (hook_released) hook_released(b);
#endif
                    continue;
                }
                if (b->next.load(std::memory_order_acquire) < b->n) did = true;
                work_on(b);
                b->inside.fetch_sub(1, std::memory_order_acq_rel);
            }
            if (did) { idle = 0; continue; }
            if (++idle < 40000) {
#if defined(__SSE2__)
                _mm_pause();
#endif
                continue;
            }
            std::unique_lock<std::mutex> lk(mu_);
            sleeping_.fetch_add(1, std::memory_order_acq_rel);
            cv_.wait_for(lk, std::chrono::milliseconds(2), [&] { return stop_.load(std::memory_order_acquire) || live_.load(std::memory_order_acquire) > 0; });
            sleeping_.fetch_sub(1, std::memory_order_acq_rel);
            idle = 39000;
        }
    }

    alignas(64) std::atomic<Batch*> slot_[kSlots];
    alignas(64) Batch pool_[kSlots];
    alignas(64) std::atomic<bool> claimed_[kSlots];
    std::vector<std::thread> ths_;
    std::atomic<bool> stop_{false};
    std::atomic<int> live_{0}, sleeping_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> on_start_;
};

}
