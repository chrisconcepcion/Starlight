#include "stage_pool.h"

#include <pthread.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

using starlight::flash_next::StageCore;
using Batch = StageCore::Batch;

namespace {

constexpr uint64_t kPattern = 0x1122334455667788ull;
constexpr std::size_t kProbeWords = 8192;

std::atomic<bool> g_armed{false};
std::atomic<bool> g_stalled{false}, g_release{false}, g_registered{false}, g_stored{false}, g_gave_back{false};
std::atomic<bool> g_timeout{false};
std::atomic<Batch*> g_stale{nullptr};
std::atomic<bool> g_seen{false};

bool wait_for(const std::atomic<bool>& f) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!f.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { g_timeout.store(true); return false; }
        std::this_thread::yield();
    }
    return true;
}

int phase_exact() {
    auto pool_p = std::make_unique<StageCore>(3);
    StageCore& pool = *pool_p;
    std::atomic<int> bad{0};
    auto caller = [&](int seed) {
        std::vector<int> acc(32);
        uint32_t x = 2463534242u + 977u * seed;
        for (int it = 0; it < 30000; ++it) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            const int n = 1 + static_cast<int>(x % 16);
            for (int i = 0; i < n; ++i) acc[i] = 0;
            pool.run(n, [&](int i) { acc[i] += i + 1; });
            for (int i = 0; i < n; ++i)
                if (acc[i] != i + 1) { bad.fetch_add(1); break; }
        }
    };
    std::thread t1(caller, 1), t2(caller, 2);
    caller(3);
    t1.join();
    t2.join();
    int leaked = 0;
#if defined(FLASH_STAGEPOOL_TEST_HOOKS)
    leaked = pool.inside_total();
#endif
    std::printf("exactness: %d wrong batches, %d registrations still held\n", bad.load(), leaked);
    return (bad.load() == 0 && leaked == 0) ? 0 : 1;
}

__attribute__((noinline)) void run_once(StageCore& pool) {
    pool.run(2, [&](int i) {
        if (i == 0) wait_for(g_stalled);
    });
}

struct Verdict {
    int changed_words = 0;
    int64_t first_delta = 0;
    bool stale_on_stack = false;
    bool covered = false;
};

__attribute__((noinline)) Verdict probe(const void* stack_lo, const void* stack_hi) {
    Verdict v;
    volatile uint64_t w[kProbeWords];
    g_release.store(true, std::memory_order_release);
    if (!wait_for(g_registered)) return v;
    Batch* b = g_stale.load();
    const auto a = reinterpret_cast<uintptr_t>(&b->inside);
    v.stale_on_stack = a >= reinterpret_cast<uintptr_t>(stack_lo) && a < reinterpret_cast<uintptr_t>(stack_hi);
    v.covered = a >= reinterpret_cast<uintptr_t>(&w[0]) && a < reinterpret_cast<uintptr_t>(&w[kProbeWords]);
    for (std::size_t i = 0; i < kProbeWords; ++i) w[i] = kPattern;
    g_stored.store(true, std::memory_order_release);
    wait_for(g_gave_back);
    for (std::size_t i = 0; i < kProbeWords; ++i)
        if (w[i] != kPattern) {
            if (v.changed_words++ == 0) v.first_delta = static_cast<int64_t>(w[i]) - static_cast<int64_t>(kPattern);
        }
    return v;
}

int phase_stale() {
    pthread_attr_t at;
    void* lo = nullptr;
    std::size_t sz = 0;
    pthread_getattr_np(pthread_self(), &at);
    pthread_attr_getstack(&at, &lo, &sz);
    pthread_attr_destroy(&at);
    const void* hi = static_cast<char*>(lo) + sz;

    auto pool_p = std::make_unique<StageCore>(1);
    StageCore& pool = *pool_p;
    pool.hook_loaded = [](Batch* b) {
        if (!g_armed.load() || g_seen.exchange(true)) return;
        g_stale.store(b);
        g_stalled.store(true, std::memory_order_release);
        wait_for(g_release);
    };
    pool.hook_registered = [](Batch* b) {
        if (b != g_stale.load() || !g_stalled.load()) return;
        g_registered.store(true, std::memory_order_release);
        wait_for(g_stored);
    };
    pool.hook_released = [](Batch* b) {
        if (b == g_stale.load()) g_gave_back.store(true, std::memory_order_release);
    };
    g_armed.store(true);
    run_once(pool);
    const Verdict v = probe(lo, hi);
    g_armed.store(false);
    std::printf("stale window: registration on the caller's stack: %s; probe overlap: %s; words the stale registration changed in the caller's returned frame: %d (first delta %lld)\n",
                v.stale_on_stack ? "yes" : "no", v.covered ? "yes" : "no", v.changed_words, static_cast<long long>(v.first_delta));
    if (g_timeout.load()) { std::printf("stale window: a handshake timed out\n"); return 2; }
    return (v.changed_words == 0 && !v.stale_on_stack) ? 0 : 1;
}

}

int main() {
#if defined(FLASH_STAGEPOOL_FALSIFIER_STACK_BATCH)
    std::printf("stage_pool_test: FALSIFIER build (the batch lives in run()'s frame)\n");
#else
    std::printf("stage_pool_test: production protocol (the batches live in the pool)\n");
#endif
    const int s = phase_stale();
    const int e = phase_exact();
    if (e == 0 && s == 0) { std::printf("stage_pool_test: GREEN\n"); return 0; }
    std::printf("stage_pool_test: RED (exactness %s, stale window %s)\n", e ? "FAILED" : "ok", s == 2 ? "TIMED OUT" : s ? "FAILED" : "ok");
    return s == 2 ? 2 : 1;
}
