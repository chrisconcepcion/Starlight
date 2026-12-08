#include "cpu_miss.h"
#include "cpu_miss_q20.h"
#include "cpu_trellis.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPUMISS_PAUSE() _mm_pause()
#else
#define CPUMISS_PAUSE() std::this_thread::yield()
#endif

namespace starlight::flash_next::cpumiss {

namespace {

struct TypeTraitsCpu {
    void (*from_float)(const float* x, void* y, std::int64_t k);
    void (*vec_dot)(int n, float* s, std::size_t bs, const void* x, std::size_t bx, const void* y, std::size_t by, int nrc);
    int vec_dot_type;
    std::int64_t nrows;
};
using GetTraitsFn = const TypeTraitsCpu* (*)(int);
using InitFn = void (*)();

constexpr int kTypeQ8_0 = 8, kTypeQ8_K = 15, kTypeQ2_0 = 42, kTypeCount = 43;
constexpr std::size_t kQ8KBlockBytes = 292, kQ8_0BlockBytes = 34;
constexpr int kRows2Fast = 128;
constexpr int kRows1Trellis = 16;
constexpr int kRows2Trellis = 64;

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<int> parse_cpus(const char* s) {
    std::vector<int> v;
    if (!s) return v;
    const char* p = s;
    while (*p) {
        char* e = nullptr;
        const long a = std::strtol(p, &e, 10);
        if (e == p) break;
        long b = a;
        if (*e == '-') {
            p = e + 1;
            b = std::strtol(p, &e, 10);
        }
        for (long c = a; c <= b && c < 1024; ++c) v.push_back(static_cast<int>(c));
        p = e;
        if (*p == ',') ++p;
    }
    return v;
}

struct Task {
    Call* c = nullptr;
    std::int32_t phase = 0, pair = 0, blk = 0;
};

template <std::size_t N>
class Mpmc {
public:
    Mpmc() {
        for (std::size_t i = 0; i < N; ++i) cells_[i].seq.store(i, std::memory_order_relaxed);
    }
    bool push(const Task& t) {
        std::size_t pos = enq_.load(std::memory_order_relaxed);
        for (;;) {
            Cell& c = cells_[pos & (N - 1)];
            const std::size_t seq = c.seq.load(std::memory_order_acquire);
            const std::intptr_t dif = static_cast<std::intptr_t>(seq) - static_cast<std::intptr_t>(pos);
            if (dif == 0) {
                if (enq_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    c.t = t;
                    c.seq.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (dif < 0) {
                return false;
            } else {
                pos = enq_.load(std::memory_order_relaxed);
            }
        }
    }
    bool pop(Task& t) {
        std::size_t pos = deq_.load(std::memory_order_relaxed);
        for (;;) {
            Cell& c = cells_[pos & (N - 1)];
            const std::size_t seq = c.seq.load(std::memory_order_acquire);
            const std::intptr_t dif = static_cast<std::intptr_t>(seq) - static_cast<std::intptr_t>(pos + 1);
            if (dif == 0) {
                if (deq_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    t = c.t;
                    c.seq.store(pos + N, std::memory_order_release);
                    return true;
                }
            } else if (dif < 0) {
                return false;
            } else {
                pos = deq_.load(std::memory_order_relaxed);
            }
        }
    }
    bool maybe_empty() const { return deq_.load(std::memory_order_relaxed) == enq_.load(std::memory_order_relaxed); }

private:
    struct alignas(64) Cell {
        std::atomic<std::size_t> seq;
        Task t;
    };
    Cell cells_[N];
    alignas(64) std::atomic<std::size_t> enq_{0};
    alignas(64) std::atomic<std::size_t> deq_{0};
};

std::size_t act_row_bytes(int type, int n) { return type == kTypeQ8_K ? std::size_t(n / 256) * kQ8KBlockBytes : std::size_t(n / 32) * kQ8_0BlockBytes; }

}

Call::Call() = default;
Call::~Call() {
    while (refs.load(std::memory_order_acquire) > 0) CPUMISS_PAUSE();
}

struct Executor::Impl {
    void* lib = nullptr;
    std::string lib_path;
    GetTraitsFn get_traits = nullptr;
    const TypeTraitsCpu* tr[kTypeCount] = {};
    std::vector<std::thread> workers;
    Mpmc<8192> q;
    std::atomic<bool> quit{false};
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<int> sleepers{0};
    bool q20 = false;
    double spin_us = 20000.0;
    std::atomic<std::uint64_t> begins{0}, pairs{0}, tasks_pool{0}, tasks_caller{0};

    void notify() {
        if (sleepers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
    }

    void push_blocking(const Task& t) {
        while (!q.push(t)) {
            Task o;
            if (q.pop(o)) run(o, false);
            else CPUMISS_PAUSE();
        }
    }

    int ticket_cap(int total) const {
        if (workers.empty() || total <= 0) return 0;
        const int w = static_cast<int>(workers.size());
        return std::min(total, w);
    }

    void run_p1_block(Call& c, int pair, int blk, bool pool_thread) {
        if (c.t_first.load(std::memory_order_relaxed) == 0) {
            std::int64_t zero = 0;
            c.t_first.compare_exchange_strong(zero, now_ns(), std::memory_order_relaxed);
        }
        const PairSpec& ps = c.pair[pair];
        const TypeTraitsCpu* tg = tr[c.sh.gu_type];
        const int r0 = blk * kRows1;
        const std::uint8_t* xq = c.xq + std::size_t(ps.token) * c.xq_row;
        float act[kRows1];
        for (int i = 0; i < kRows1; ++i) {
            float g = 0.f, u = 0.f;
            tg->vec_dot(c.sh.D, &g, 0, ps.gate + std::size_t(r0 + i) * c.sh.gu_row, 0, xq, 0, 1);
            tg->vec_dot(c.sh.D, &u, 0, ps.up + std::size_t(r0 + i) * c.sh.gu_row, 0, xq, 0, 1);
            act[i] = g / (1.0f + std::exp(-g)) * u;
        }
        std::uint8_t* const qblk = c.aq + std::size_t(pair) * c.aq_row + std::size_t(blk) * kQ8_0BlockBytes;
        tr[kTypeQ8_0]->from_float(act, qblk, kRows1);
        if (c.fast20) {
            const std::size_t o = std::size_t(pair) * c.nblk + blk;
            q20::prepare_block(qblk, c.at + o * 32, c.ps + o * 16, c.d1 + o);
        }
        if (c.done1.fetch_add(1, std::memory_order_acq_rel) + 1 == c.total1) {
            c.t_p1.store(now_ns(), std::memory_order_relaxed);
            const int nt2 = ticket_cap(c.total2);
            if (nt2 > 0) {
                c.refs.fetch_add(nt2, std::memory_order_relaxed);
                for (int i = 0; i < nt2; ++i) {
                    Task t2;
                    t2.c = &c;
                    t2.phase = 2;
                    push_blocking(t2);
                }
                notify();
            }
        }
        (pool_thread ? tasks_pool : tasks_caller).fetch_add(1, std::memory_order_relaxed);
    }

    void run_p2_block(Call& c, int pair, int blk, bool pool_thread) {
        const PairSpec& ps = c.pair[pair];
        const TypeTraitsCpu* td = tr[c.sh.d_type];
        const int r0 = blk * c.rows2, r1 = std::min(c.sh.D, r0 + c.rows2);
        if (c.fast20) {
            const std::size_t o = std::size_t(pair) * c.nblk;
            for (int r = r0; r < r1; ++r) ps.out[r] = q20::dot_row(ps.down + std::size_t(r) * c.sh.d_row, c.sh.FF / q20::kWeightsPerBlock, c.at + o * 32, c.ps + o * 16, c.d1 + o);
        } else {
            const std::uint8_t* aq = c.aq + std::size_t(pair) * c.aq_row;
            for (int r = r0; r < r1; ++r) td->vec_dot(c.sh.FF, &ps.out[r], 0, ps.down + std::size_t(r) * c.sh.d_row, 0, aq, 0, 1);
        }
        volatile std::uint32_t* const fl = c.flag;
        const std::uint32_t sq = c.seq;
        const int total = c.total2;
        const std::int64_t t_now = now_ns();
        std::atomic<std::int64_t>& tdone = c.t_done;
        if (c.done2.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
            tdone.store(t_now, std::memory_order_relaxed);
            if (fl) __atomic_store_n(fl, sq, __ATOMIC_RELEASE);
        }
        (pool_thread ? tasks_pool : tasks_caller).fetch_add(1, std::memory_order_relaxed);
    }


    void run_trellis_pair(Call& c, int pair, bool pool_thread) {
        if (c.t_first.load(std::memory_order_relaxed) == 0) {
            std::int64_t zero = 0;
            c.t_first.compare_exchange_strong(zero, now_ns(), std::memory_order_relaxed);
        }
        const PairSpec& ps = c.pair[pair];
        const float* xin = c.x_base + std::size_t(ps.token) * c.sh.D;
        trellis::trellis_expert_one(c.sh.gu_type, c.sh.d_type, c.sh.D, c.sh.FF, ps.gate, ps.up, ps.down, xin, ps.out);
        volatile std::uint32_t* const fl = c.flag;
        const std::uint32_t sq = c.seq;
        const int tot1 = c.total1, tot2 = c.total2;
        const std::int64_t t_now = now_ns();
        std::atomic<std::int64_t>& tp1 = c.t_p1;
        std::atomic<std::int64_t>& tdone = c.t_done;
        std::atomic<int>& done2 = c.done2;
        if (c.done1.fetch_add(1, std::memory_order_acq_rel) + 1 == tot1) {
            tp1.store(t_now, std::memory_order_relaxed);
            tdone.store(t_now, std::memory_order_relaxed);
            done2.store(tot2, std::memory_order_release);
            if (fl) __atomic_store_n(fl, sq, __ATOMIC_RELEASE);
        }
        (pool_thread ? tasks_pool : tasks_caller).fetch_add(1, std::memory_order_relaxed);
    }

    void run(const Task& t, bool pool_thread) {
        Call& c = *t.c;
        if (c.trellis) {
            for (;;) {
                const int idx = c.next1.fetch_add(1, std::memory_order_relaxed);
                if (idx >= c.total1) break;
                run_trellis_pair(c, idx, pool_thread);
            }
        } else if (t.phase == 1) {
            const int n1 = c.trellis ? (c.sh.FF / kRows1Trellis) : (c.sh.FF / kRows1);
            for (;;) {
                const int idx = c.next1.fetch_add(1, std::memory_order_relaxed);
                if (idx >= c.total1) break;
                run_p1_block(c, idx / n1, idx % n1, pool_thread);
            }
        } else {
            const int n2 = (c.sh.D + c.rows2 - 1) / c.rows2;
            for (;;) {
                const int idx = c.next2.fetch_add(1, std::memory_order_relaxed);
                if (idx >= c.total2) break;
                run_p2_block(c, idx / n2, idx % n2, pool_thread);
            }
        }
        c.refs.fetch_sub(1, std::memory_order_release);
    }

    void worker(int id, int cpu) {
        if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        }
        (void)id;
        double last_work = now_us();
        std::uint32_t idle = 0;
        for (;;) {
            Task t;
            if (q.pop(t)) {
                run(t, true);
                last_work = now_us();
                idle = 0;
                continue;
            }
            if (quit.load(std::memory_order_relaxed)) return;
            CPUMISS_PAUSE();
            if ((++idle & 0x3FF) == 0 && now_us() - last_work > spin_us) {
                std::unique_lock<std::mutex> lk(mu);
                sleepers.fetch_add(1, std::memory_order_seq_cst);
                if (q.maybe_empty() && !quit.load()) cv.wait_for(lk, std::chrono::milliseconds(50));
                sleepers.fetch_sub(1, std::memory_order_seq_cst);
                last_work = now_us();
                idle = 0;
            }
        }
    }
};

Executor::Executor() : p_(new Impl) {}

Executor::~Executor() {
    if (!p_) return;
    p_->quit.store(true);
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->cv.notify_all();
    }
    for (auto& t : p_->workers) t.join();
    if (p_->lib) dlclose(p_->lib);
}

std::vector<std::string> library_candidates(const char* env_path, const std::string& exe_dir) {
    std::vector<std::string> c;
    if (env_path && env_path[0]) {
        c.push_back(env_path);
        return c;
    }
    if (!exe_dir.empty()) c.push_back(exe_dir + "/ggml_cpu/libggml-cpu.so.0");
    c.push_back("libggml-cpu.so.0");
    c.push_back("libggml-cpu.so");
    return c;
}

bool ggml_version_ok(const char* version) { return version != nullptr && std::strcmp(version, "0.24.0") == 0; }

Executor* Executor::instance() {
    static Executor* inst = []() -> Executor* {
        std::unique_ptr<Executor> e(new Executor);
        Impl& m = *e->p_;
        std::string exe_dir;
        {
            char buf[4096];
            const ssize_t len = readlink("/proc/self/exe", buf, sizeof buf - 1);
            if (len > 0) {
                buf[len] = 0;
                const std::string p(buf);
                if (const auto s = p.rfind('/'); s != std::string::npos) exe_dir = p.substr(0, s);
            }
        }
        const std::vector<std::string> cands = library_candidates(std::getenv("STARLIGHT_FN_CPU_GGML"), exe_dir);
        std::string why;
        for (const auto& c : cands) {
            if (const auto s = c.rfind('/'); s != std::string::npos) {
                dlopen((c.substr(0, s) + "/libggml-base.so.0").c_str(), RTLD_NOW | RTLD_GLOBAL);
                (void)dlerror();
            }
            m.lib = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (m.lib) {
                m.lib_path = c;
                break;
            }
            const char* de = dlerror();
            why += std::string(why.empty() ? "" : "; ") + c + ": " + (de ? de : "?");
        }
        const char* version = "n/a";
        if (!m.lib) {
            std::fprintf(stderr, "flash_next: CPU-computed misses: ggml CPU library not loaded (%s): IQ expert dots off; trellis (type 144) still runs on cpu_trellis\n", why.c_str());
        } else {
            using VersionFn = const char* (*)();
            const auto version_fn = reinterpret_cast<VersionFn>(dlsym(m.lib, "ggml_version"));
            version = version_fn ? version_fn() : nullptr;
            if (!ggml_version_ok(version)) {
                std::fprintf(stderr, "flash_next: CPU-computed misses: %s is ggml %s (need 0.24.0): closing ggml; trellis path still available\n", m.lib_path.c_str(), version ? version : "unknown");
                dlclose(m.lib);
                m.lib = nullptr;
                m.lib_path.clear();
                version = "n/a";
            } else {
                m.get_traits = reinterpret_cast<GetTraitsFn>(dlsym(m.lib, "ggml_get_type_traits_cpu"));
                auto init = reinterpret_cast<InitFn>(dlsym(m.lib, "ggml_cpu_init"));
                if (!m.get_traits || !init) {
                    std::fprintf(stderr, "flash_next: CPU-computed misses: %s missing ggml CPU symbols: closing ggml\n", m.lib_path.c_str());
                    dlclose(m.lib);
                    m.lib = nullptr;
                    m.lib_path.clear();
                    version = "n/a";
                } else {
                    init();
                    for (int t = 0; t < kTypeCount; ++t) m.tr[t] = m.get_traits(t);
                }
            }
        }
        int n = sysconf(_SC_NPROCESSORS_ONLN) >= 16 ? 10 : 6;
        if (const char* t = std::getenv("STARLIGHT_FN_CPU_THREADS")) n = std::max(0, std::min(64, std::atoi(t)));
        if (const char* s = std::getenv("STARLIGHT_FN_CPU_SPIN_MS")) m.spin_us = std::max(0.0, std::atof(s)) * 1000.0;
        const std::vector<int> cpus = parse_cpus(std::getenv("STARLIGHT_FN_CPU_CPUS"));
        for (int i = 0; i < n; ++i) {
            const int cpu = cpus.empty() ? -1 : cpus[std::size_t(i) % cpus.size()];
            m.workers.emplace_back([impl = &m, i, cpu] { impl->worker(i, cpu); });
        }
        const char* q20env = std::getenv("STARLIGHT_FN_CPU_Q20");
        m.q20 = q20::cpu_ok() && !(q20env && q20env[0] == '0');
        std::fprintf(stderr, "flash_next: CPU-computed misses: ggml %s%s%s, %d pool thread(s)%s, caller joins while it waits; Q2_0 down %s; trellis type 144 on cpu_trellis\n", version,
                     m.lib ? " from " : "", m.lib ? m.lib_path.c_str() : "", n, cpus.empty() ? "" : " pinned",
                     m.lib && m.q20 ? "AVX2 q20 kernel" : (m.lib ? "ggml loop" : "off"));
        return e.release();
    }();
    return inst;
}

int Executor::threads() const { return static_cast<int>(p_->workers.size()); }
const char* Executor::library() const { return p_->lib_path.c_str(); }
bool Executor::q20_enabled() const { return p_->q20; }
void Executor::set_q20_for_test(bool on) { p_->q20 = on && q20::cpu_ok(); }

Stats Executor::stats() const {
    Stats s;
    s.begins = p_->begins.load();
    s.pairs = p_->pairs.load();
    s.tasks_pool = p_->tasks_pool.load();
    s.tasks_caller = p_->tasks_caller.load();
    return s;
}

bool Executor::supports(int gu_type, int d_type, int D, int FF) const {
    if (trellis::trellis_expert_supported(gu_type, d_type, D, FF)) return true;
    if (gu_type < 0 || gu_type >= kTypeCount || d_type < 0 || d_type >= kTypeCount) return false;
    const TypeTraitsCpu *tg = p_->tr[gu_type], *td = p_->tr[d_type];
    if (!tg || !td || !tg->vec_dot || !td->vec_dot) return false;
    if (tg->vec_dot_type != kTypeQ8_K && tg->vec_dot_type != kTypeQ8_0) return false;
    if (td->vec_dot_type != kTypeQ8_0) return false;
    const int bx = tg->vec_dot_type == kTypeQ8_K ? 256 : 32;
    if (D % bx != 0 || D % kRows2 != 0 || FF % kRows1 != 0 || FF % 64 != 0) return false;
    const auto* aq = p_->tr[tg->vec_dot_type];
    return aq && aq->from_float && p_->tr[kTypeQ8_0] && p_->tr[kTypeQ8_0]->from_float;
}

void Executor::begin(Call& c, const Shape& sh, const float* x, const PairSpec* pairs, int n_pairs) {
    Impl& m = *p_;
    if (n_pairs <= 0 || n_pairs > kMaxPairs) {
        std::fprintf(stderr, "cpu_miss: %d pairs (1..%d allowed)\n", n_pairs, kMaxPairs);
        std::abort();
    }
    while (c.refs.load(std::memory_order_acquire) > 0) CPUMISS_PAUSE();
    c.sh = sh;
    c.n_pairs = n_pairs;
    c.trellis = trellis::trellis_expert_supported(sh.gu_type, sh.d_type, sh.D, sh.FF);
    if (c.trellis) {
        c.x_base = x;
        for (int i = 0; i < n_pairs; ++i) c.pair[i] = pairs[i];
        c.total1 = n_pairs;
        c.total2 = n_pairs;
        c.next1.store(0, std::memory_order_relaxed);
        c.next2.store(0, std::memory_order_relaxed);
        c.done1.store(0, std::memory_order_relaxed);
        c.done2.store(0, std::memory_order_relaxed);
        c.t_first.store(0, std::memory_order_relaxed);
        c.t_p1.store(0, std::memory_order_relaxed);
        c.t_done.store(0, std::memory_order_relaxed);
        c.t_begin.store(now_ns(), std::memory_order_relaxed);
        m.begins.fetch_add(1, std::memory_order_relaxed);
        m.pairs.fetch_add(static_cast<std::uint64_t>(n_pairs), std::memory_order_relaxed);
        const int nt1 = m.ticket_cap(c.total1);
        if (nt1 > 0) {
            c.refs.store(nt1, std::memory_order_relaxed);
            for (int i = 0; i < nt1; ++i) {
                Task t;
                t.c = &c;
                t.phase = 1;
                m.push_blocking(t);
            }
            m.notify();
        }
        return;
    }
    if (!m.get_traits) {
        std::fprintf(stderr, "cpu_miss: ggml CPU library unavailable for IQ types (gu=%d d=%d)\n", sh.gu_type, sh.d_type);
        std::abort();
    }
    const TypeTraitsCpu* tg = m.tr[sh.gu_type];
    if (!tg || !tg->vec_dot) {
        std::fprintf(stderr, "cpu_miss: no ggml dot for gu type %d\n", sh.gu_type);
        std::abort();
    }
    const int xt = tg->vec_dot_type;
    c.xq_row = act_row_bytes(xt, sh.D);
    c.aq_row = (act_row_bytes(kTypeQ8_0, sh.FF) + 63) & ~std::size_t(63);
    const std::size_t xq_need = c.xq_row * kMaxTokens + 64, aq_need = c.aq_row * kMaxPairs + 64;
    if (c.xq_cap < xq_need) {
        c.xq_mem.reset(new std::uint8_t[xq_need]);
        c.xq_cap = xq_need;
    }
    if (c.aq_cap < aq_need) {
        c.aq_mem.reset(new std::uint8_t[aq_need]);
        c.aq_cap = aq_need;
    }
    c.fast20 = m.q20 && sh.d_type == kTypeQ2_0 && sh.FF % q20::kWeightsPerBlock == 0;
    c.rows2 = c.fast20 ? kRows2Fast : kRows2;
    if (c.fast20) {
        c.nblk = sh.FF / 32;
        const std::size_t at_need = std::size_t(kMaxPairs) * c.nblk * 32 + 64, d1_need = std::size_t(kMaxPairs) * c.nblk * sizeof(float) + 64;
        if (c.at_cap < at_need) {
            c.at_mem.reset(new std::uint8_t[at_need]);
            c.at_cap = at_need;
        }
        if (c.ps_cap < at_need) {
            c.ps_mem.reset(new std::uint8_t[at_need]);
            c.ps_cap = at_need;
        }
        if (c.d1_cap < d1_need) {
            c.d1_mem.reset(new std::uint8_t[d1_need]);
            c.d1_cap = d1_need;
        }
        c.at = reinterpret_cast<std::int8_t*>((reinterpret_cast<std::uintptr_t>(c.at_mem.get()) + 63) & ~std::uintptr_t(63));
        c.ps = reinterpret_cast<std::int16_t*>((reinterpret_cast<std::uintptr_t>(c.ps_mem.get()) + 63) & ~std::uintptr_t(63));
        c.d1 = reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(c.d1_mem.get()) + 63) & ~std::uintptr_t(63));
    }
    c.xq = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(c.xq_mem.get()) + 63) & ~std::uintptr_t(63));
    c.aq = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(c.aq_mem.get()) + 63) & ~std::uintptr_t(63));
    bool tok_done[kMaxTokens] = {};
    for (int i = 0; i < n_pairs; ++i) {
        c.pair[i] = pairs[i];
        const int t = pairs[i].token;
        if (t < 0 || t >= kMaxTokens) {
            std::fprintf(stderr, "cpu_miss: token %d out of range\n", t);
            std::abort();
        }
        if (!tok_done[t]) {
            tok_done[t] = true;
            m.tr[xt]->from_float(x + std::size_t(t) * sh.D, c.xq + std::size_t(t) * c.xq_row, sh.D);
        }
    }
    c.total1 = n_pairs * (sh.FF / kRows1);
    c.total2 = n_pairs * ((sh.D + c.rows2 - 1) / c.rows2);
    c.next1.store(0, std::memory_order_relaxed);
    c.next2.store(0, std::memory_order_relaxed);
    c.done1.store(0, std::memory_order_relaxed);
    c.done2.store(0, std::memory_order_relaxed);
    c.t_first.store(0, std::memory_order_relaxed);
    c.t_p1.store(0, std::memory_order_relaxed);
    c.t_done.store(0, std::memory_order_relaxed);
    c.t_begin.store(now_ns(), std::memory_order_relaxed);
    m.begins.fetch_add(1, std::memory_order_relaxed);
    m.pairs.fetch_add(static_cast<std::uint64_t>(n_pairs), std::memory_order_relaxed);
    const int nt1 = m.ticket_cap(c.total1);
    if (nt1 > 0) {
        c.refs.store(nt1, std::memory_order_relaxed);
        for (int i = 0; i < nt1; ++i) {
            Task t;
            t.c = &c;
            t.phase = 1;
            m.push_blocking(t);
        }
        m.notify();
    }
}

void Executor::finish(Call& c, void (*poll)(void*), void* ctx) {
    Impl& m = *p_;
    const int n1 = c.trellis ? (c.sh.FF / kRows1Trellis) : (c.sh.FF / kRows1);
    const int n2 = (c.sh.D + c.rows2 - 1) / c.rows2;
    std::uint32_t idle = 0;
    while (c.done2.load(std::memory_order_acquire) != c.total2) {
        bool did = false;
        if (c.trellis) {
            if (c.next1.load(std::memory_order_relaxed) < c.total1) {
                const int idx = c.next1.fetch_add(1, std::memory_order_relaxed);
                if (idx < c.total1) {
                    m.run_trellis_pair(c, idx, false);
                    did = true;
                }
            }
        } else if (c.next1.load(std::memory_order_relaxed) < c.total1) {
            const int idx = c.next1.fetch_add(1, std::memory_order_relaxed);
            if (idx < c.total1) {
                m.run_p1_block(c, idx / n1, idx % n1, false);
                did = true;
            }
        } else if (c.done1.load(std::memory_order_acquire) == c.total1 && c.next2.load(std::memory_order_relaxed) < c.total2) {
            const int idx = c.next2.fetch_add(1, std::memory_order_relaxed);
            if (idx < c.total2) {
                m.run_p2_block(c, idx / n2, idx % n2, false);
                did = true;
            }
        }
        if (!did) {
            Task t;
            if (m.q.pop(t)) {
                m.run(t, false);
            } else {
                CPUMISS_PAUSE();
                if (poll && (++idle & 0x3FF) == 0) poll(ctx);
            }
        }
    }
}

}
