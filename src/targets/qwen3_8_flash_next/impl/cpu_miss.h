#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace starlight::flash_next::cpumiss {

constexpr int kMaxPairs = 96;
constexpr int kMaxTokens = 8;
constexpr int kRows1 = 32;
constexpr int kRows2 = 64;

struct Shape {
    int gu_type = -1, d_type = -1;
    int D = 0, FF = 0;
    std::size_t gu_row = 0, d_row = 0;
};

struct PairSpec {
    const std::uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    int token = 0;
    float* out = nullptr;
};

class Executor;

class Call {
public:
    Call();
    ~Call();
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;

    void arm(volatile std::uint32_t* word, std::uint32_t value) { flag = word; seq = value; }
    bool finished() const { return done2.load(std::memory_order_acquire) == total2; }
    struct Times { std::int64_t begin = 0, first = 0, p1 = 0, done = 0; };
    Times times() const { return {t_begin.load(std::memory_order_relaxed), t_first.load(std::memory_order_relaxed), t_p1.load(std::memory_order_relaxed), t_done.load(std::memory_order_relaxed)}; }

private:
    friend class Executor;
    std::atomic<std::int64_t> t_begin{0}, t_first{0}, t_p1{0}, t_done{0};
    volatile std::uint32_t* flag = nullptr;
    std::uint32_t seq = 0;
    Shape sh;
    int n_pairs = 0;
    PairSpec pair[kMaxPairs];
    std::atomic<int> done1{0}, done2{0};
    std::atomic<int> next1{0}, next2{0}, refs{0};
    int total1 = 0, total2 = 0;
    std::size_t xq_row = 0, aq_row = 0, xq_cap = 0, aq_cap = 0;
    std::unique_ptr<std::uint8_t[]> xq_mem, aq_mem;
    std::uint8_t *xq = nullptr, *aq = nullptr;
    int rows2 = 64, nblk = 0;
    bool fast20 = false;
    bool trellis = false;
    const float* x_base = nullptr;
    std::size_t at_cap = 0, ps_cap = 0, d1_cap = 0;
    std::unique_ptr<std::uint8_t[]> at_mem, ps_mem, d1_mem;
    std::int8_t* at = nullptr;
    std::int16_t* ps = nullptr;
    float* d1 = nullptr;
};

struct Stats {
    std::uint64_t begins = 0, pairs = 0, tasks_pool = 0, tasks_caller = 0;
};

std::vector<std::string> library_candidates(const char* env_path, const std::string& exe_dir);
bool ggml_version_ok(const char* version);

class Executor {
public:
    static Executor* instance();

    bool supports(int gu_type, int d_type, int D, int FF) const;

    void begin(Call& c, const Shape& sh, const float* x, const PairSpec* pairs, int n_pairs);
    void finish(Call& c, void (*poll)(void*) = nullptr, void* ctx = nullptr);
    void run(Call& c, const Shape& sh, const float* x, const PairSpec* pairs, int n_pairs) { begin(c, sh, x, pairs, n_pairs); finish(c); }

    bool q20_enabled() const;
    void set_q20_for_test(bool on);

    int threads() const;
    Stats stats() const;
    const char* library() const;

    ~Executor();
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

private:
    Executor();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

inline bool admit_now(std::uint8_t& seen, int threshold) {
    if (threshold <= 0) return false;
    if (static_cast<int>(seen) >= threshold) {
        seen = 0;
        return true;
    }
    if (seen < 255) ++seen;
    return false;
}

inline void forget_halve(std::uint8_t* seen, std::size_t n, int times = 1) {
    const int shift = times < 0 ? 0 : (times > 8 ? 8 : times);
    for (std::size_t i = 0; i < n; ++i) seen[i] = static_cast<std::uint8_t>(seen[i] >> shift);
}

struct ForgetClock {
    int every = 0;
    long tokens = 0;
    long next = 0;
    int last_layer = 1 << 30;
    int on_call(int layer, int rows) {
        const bool new_window = layer <= last_layer;
        last_layer = layer;
        return new_window ? advance(rows) : 0;
    }
    int advance(int n) {
        if (every <= 0 || n <= 0) return 0;
        tokens += n;
        if (next == 0) next = every;
        int due = 0;
        while (tokens >= next) {
            ++due;
            next += every;
        }
        return due;
    }
};

struct MissPlan {
    int np = 0;
    int ne = 0;
    std::uint64_t admitted = 0;
    std::uint64_t over_cap = 0;
    std::uint64_t bg = 0;
    std::uint64_t bg_copy = 0;
};

inline MissPlan plan_misses(const int* order, int n_order, const int* pairs, std::uint8_t* const* seen, int admit, bool bg, int cap, char* take, char* fill) {
    MissPlan p;
    for (int mi = 0; mi < n_order; ++mi) {
        const int g = order[mi];
        const int n = pairs[g];
        if (admit > 0 && admit_now(*seen[g], admit)) {
            ++p.admitted;
            if (!bg) continue;
            if (p.np + n > cap) {
                ++p.bg_copy;
                continue;
            }
            p.np += n;
            ++p.ne;
            take[g] = 1;
            fill[g] = 1;
            ++p.bg;
            continue;
        }
        if (p.np + n > cap) {
            p.over_cap += static_cast<std::uint64_t>(n_order - mi);
            break;
        }
        p.np += n;
        ++p.ne;
        take[g] = 1;
    }
    return p;
}

}
