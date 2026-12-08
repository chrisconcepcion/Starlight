#include "engine.h"
#include "trellis_engine.h"
#include "starlight/kernels/trellis_internal.hpp"
#include "vision_positions.h"

#include "arena_policy.h"
#include "kv_slots_policy.h"
#include "mtp_hot_order.h"
#include "stage_pool.h"
#include "core/host_tier_backing.h"
#include "zerocopy_policy.h"
#include "host_alloc.h"
#include "host_probe.h"
#if defined(__HIP_PLATFORM_AMD__)
#include "kfd_pin.h"
#endif
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
#include "drafter.h"
#endif
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
#include "loop_adapter.h"
#endif
#include "host_pressure.h"
#include "loan_guard.h"

#include "slgguf/kernels/iq_kernels.hpp"
#include "slgguf/kernels/native_mmvq.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <sys/resource.h>
#include <functional>
#include <type_traits>
#include <mutex>
#include <thread>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <sched.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__SSE2__)
#include <emmintrin.h>
#include <xmmintrin.h>
#endif

#if defined(STARLIGHT_FN_PREFILL_GEMM) || defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
#define STARLIGHT_FN_PG_CORE 1
#endif

#if defined(STARLIGHT_FN_PG_CORE)
namespace starlight::flash_next {
void* rb_create(void* stream);
void rb_destroy(void* handle);
void rb_gemm(void* handle, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha);
void rb_warm(void* handle);
}
#endif

#if defined(STARLIGHT_FN_PG_CORE) && defined(STARLIGHT_FN_CUDA_F16ACC)
namespace starlight::flash_next {
void rb_gemm_f16(void* handle, const std::uint16_t* W16, const std::uint16_t* X, float* Y, void* x16, void* y16, int n_in, int n_out, int T, float alpha, bool convert_x);
void rb_gemm_f16_raw(void* handle, const std::uint16_t* W16, const void* x16, void* y16, int n_in, int n_out, int T, float alpha);
unsigned* rb_f16_counters(void* handle);
void rb_warm_f16(void* handle);
}
#endif

#if defined(STARLIGHT_FN_GDN_CHUNK)
extern "C" int r4d_gdn_kkt_solve_k128_c64_bf16(const void* k, const void* beta, const void* g, void* A, const void* cu, int N, int T, int H, int Hg, int K, int bt, void* stream);
extern "C" int r4d_gdn_chunk_scan_k128_v128_c64_bf16(const void* q, const void* k, const void* v, const void* A, const void* g, const void* beta, const void* h0, void* o, void* ht, const void* cu,
                                                     int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream);
#endif

#if defined(STARLIGHT_FN_DENSE_DECODE)
#include "dense_decode.h"
#include "hc_fp8.h"
#include "moe_decode.h"
#include "k8_head.h"
#include "launch_order.h"
#define FN_ANY_ORDER(name) ::starlight::flash_next::k::AnyOrder name(anyord_)
#else
#define FN_ANY_ORDER(name) ((void) 0)
#if defined(STARLIGHT_FN_CUDA_HCFP8)
#include "hc_fp8.h"
#endif
#if defined(STARLIGHT_FN_CUDA_TQDEC)
#include "moe_decode.h"
#else
namespace starlight::flash_next::k {
inline bool moe_decode_supported(const slgguf::kernels::NativeExpertLayout&) { return false; }
inline bool tq_rot_q81(const float*, int, int, void*, void*) { return false; }
}
#endif
#endif

#if defined(STARLIGHT_FN_CUDA_TQDEC)
template <class LayerMap>
static bool gyro_tq_layers(const LayerMap& layers) {
    int n = 0, tq = 0;
    for (const auto& kv : layers) {
        ++n;
        tq += ::starlight::flash_next::k::moe_decode_supported(kv.second->expert_layout) ? 1 : 0;
    }
    return n > 0 && 2 * tq > n;
}
#endif

#if defined(STARLIGHT_FN_CUDA_SPECALT)
namespace starlight::flash_next::k {
void gdn_step_io(const float* S_in, float* S_out, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k, int n_v, bool modulo_pairing, cudaStream_t s);
void gdn_step_io_batch(const unsigned long long* tbl, int n_layers, int T, int n_k, int n_v, bool modulo_pairing, cudaStream_t s);
void hist_replay_batch(const unsigned long long* tbl, int n_layers, int Tm, int C, int H, cudaStream_t s);
void copy_batch(const unsigned long long* table, int n, std::size_t max_bytes, cudaStream_t s);
}
#endif
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_SPECALT)
#define FN_SPEC_ALT 1
#endif

#if defined(STARLIGHT_FN_CUDA_CAR)
namespace starlight::flash_next::k {
bool router_topk_wave_car(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, cudaStream_t s, std::int32_t* ids_host, std::int32_t ids_tag, const std::uint32_t* res_bits, float beta,
                          int keep, unsigned long long* stat = nullptr, int conf = 0, float beta_win = 1.f);
}
#endif

#if defined(STARLIGHT_FN_MOE_WMMA)
namespace starlight::flash_next {
bool moe_wmma_supported(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff);
void moe_wmma_pack_x(const float* h, std::uint16_t* xh, std::size_t n, void* stream);
int moe_wmma_make_tasks(const std::int32_t* gstart, int n_groups, int tpt, bool biggest_first, std::int32_t* out);
void moe_wmma_gate_up(int gu_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t gu_row, std::size_t up_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_tok, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* xh, std::uint16_t* hbuf, void* stream);
void moe_wmma_down(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                   const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* hbuf, float* out, void* stream);
bool qsa_flash_supported(int H, int KV, int hd);
void qsa_flash_sel_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* ublk, const int* nU, const unsigned* rmask, int mw,
                      int pos_first, float* o, int T, int H, int KV, int hd, int max_ctx, void* stream);
void qsa_flash_row_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* sel, const int* seqused, int selw, float* o, int T, int H, int KV,
                      int hd, int max_ctx, void* stream);
void qsa_flash_wmma(const float* q, const float* qg, const float* kc, const float* vc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx, void* stream);
void qsa_flash_wmma_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx,
                       void* stream);
bool router_topk_exact(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, void* stream, std::int32_t* ids_host, std::int32_t ids_tag, int fence);
void moe_wmma_tq_rotate_h(std::uint16_t* hbuf, int n_ent, int n_ff, const float* signs_640, void* stream);
}
#include "k15_sidecar.h"
#include "k15b_sidecar.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(STARLIGHT_FN_MOE_WMMA) || defined(STARLIGHT_FN_CUDA_MMA)
#define STARLIGHT_FN_EXPERT_MMA 1
#endif
#if defined(STARLIGHT_FN_CUDA_MMA)
namespace starlight::flash_next {
bool moe_wmma_supported(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff);
void moe_wmma_pack_x(const float* h, std::uint16_t* xh, std::size_t n, void* stream);
int moe_wmma_make_tasks(const std::int32_t* gstart, int n_groups, int tpt, bool biggest_first, std::int32_t* out);
void moe_wmma_gate_up(int gu_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t gu_row, std::size_t up_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_tok, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* xh, std::uint16_t* hbuf, void* stream);
void moe_wmma_down(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                   const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* hbuf, float* out, void* stream);
int moe_wmma_f16acc_fl();
bool moe_wmma_down_i8_supported(int d_type, std::int64_t n_embd, std::int64_t n_ff);
void moe_i8_quant_h(const std::uint16_t* hbuf, std::int8_t* h8, float* hs, int n_ent, std::int64_t n_ff, void* stream);
void moe_wmma_down_i8(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::int8_t* h8, const float* hs, int n_ent, float* out, void* stream, bool out16 = false);
bool moe_combine_fast(const void* rows, const float* w, const float* sgate_logit, const float* shared, float* out, int T, int K, int D, bool rows16, void* stream);
bool moe_combine_fast_sh16(const void* rows, const float* w, const float* sgate_logit, const void* shared16, float* out, int T, int K, int D, void* stream);
bool moe_rows16_report(unsigned long long* nonfinite, unsigned long long* clamped, float* max_abs);
void moe_rows16_reset();
void moe_wmma_tq_rotate_h(std::uint16_t* hbuf, int n_ent, int n_ff, const float* signs_640, void* stream);
}
#endif
#if defined(STARLIGHT_FN_CUDA_FLASH)
namespace starlight::flash_next {
bool qsa_flash_supported(int H, int KV, int hd);
void qsa_flash_wmma_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx,
                       void* stream);
}
#endif
#if defined(STARLIGHT_FN_CUDA_GDN)
#include "../../../../tools/nvidia_flash/gdn_mma.h"
#endif
#if defined(STARLIGHT_FN_CUDA_DFLASH)
#include "../../../../tools/nvidia_flash/dflash2/tap.h"
#endif
#if defined(STARLIGHT_FN_CUDA_QSAIDX)
namespace starlight::flash_next {
void qsa_flash_sel_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* ublk, const int* nU, const unsigned* rmask, int mw,
                      int pos_first, float* o, int T, int H, int KV, int hd, int max_ctx, void* stream);
}
#endif

#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
namespace starlight::flash_next {
#if !defined(STARLIGHT_FN_MOE_WMMA)
bool router_topk_exact(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, void* stream, std::int32_t* ids_host, std::int32_t ids_tag, int fence);
#endif
void router_ids_publish(const std::int32_t* ids, std::int32_t* ids_host, int n_words, void* stream);
static inline bool topk_exact_rows(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, void* stream, std::int32_t* ids_host, std::int32_t ids_tag) {
    static const bool on = !(std::getenv("STARLIGHT_FN_TOPK_EXACT") && std::getenv("STARLIGHT_FN_TOPK_EXACT")[0] == '0');
    static const int fence = std::getenv("STARLIGHT_FN_TOPK_FENCE") ? std::atoi(std::getenv("STARLIGHT_FN_TOPK_FENCE")) : 3;
    return on && router_topk_exact(logits, ids, w, T, n_exp, K, stream, ids_host, ids_tag, fence);
}
}
#endif


#if !defined(STARLIGHT_FN_MOE_WMMA) && !defined(STARLIGHT_FN_DENSE_DECODE)
#include "../../../../tools/port/flash_hip/k15_sidecar.h"
#include "../../../../tools/port/flash_hip/k15b_sidecar.h"
#include <fcntl.h>
#include <sys/stat.h>
#endif
#if defined(STARLIGHT_FN_DENSE_DECODE) && !defined(STARLIGHT_FN_MOE_WMMA)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(STARLIGHT_FN_CUDA_TP2)
#include "tp_kernels.h"
#include "k8_tp.h"
#endif
#if defined(STARLIGHT_FN_CUDA_CPU_MISS)
#include "cpu_miss.h"
#include "cpu_rows.h"
#endif
#include "qsa_index.h"

namespace starlight::flash_next {

struct ExpSrc {
    const std::uint8_t *g, *u, *d, *rec;
};
static inline ExpSrc exp_src(const LayerWeights& w, int e, std::size_t gate_b, std::size_t up_b, std::size_t down_b, const std::uint8_t* tier_layer = nullptr) {
    const std::uint8_t* base = w.k15_rec ? w.k15_rec : tier_layer;
    if (base) {
        const std::uint8_t* r = base + std::size_t(e) * w.expert_layout.bytes;
        return {r, r + gate_b, r + gate_b + up_b, r};
    }
    return {w.gate_exps->data + std::size_t(e) * gate_b, w.up_exps->data + std::size_t(e) * up_b, w.down_exps->data + std::size_t(e) * down_b, nullptr};
}

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }




struct HostProf {
    struct Acc { double ms = 0; std::uint64_t n = 0; };
    std::map<std::string, Acc> acc;
    bool on = std::getenv("STARLIGHT_FN_HOSTPROF") != nullptr;
    ~HostProf() {
        if (!on) return;
        std::vector<std::pair<std::string, Acc>> v(acc.begin(), acc.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        for (const auto& [k, a] : v) std::fprintf(stderr, "hostprof %-28s %9.2f ms  n=%-7llu  avg %.1f us\n", k.c_str(), a.ms, static_cast<unsigned long long>(a.n), 1000.0 * a.ms / double(std::max<std::uint64_t>(1, a.n)));
    }
};
static HostProf g_hp;
struct HpScope {
    const char* name;
    double t0;
    explicit HpScope(const char* n) : name(n), t0(g_hp.on ? now_ms() : 0) {}
    ~HpScope() {
        if (!g_hp.on) return;
        const double dt = now_ms() - t0;
        static std::mutex mu;
        std::lock_guard<std::mutex> g(mu);
        auto& a = g_hp.acc[name];
        a.ms += dt;
        ++a.n;
    }
};
#define HP_CAT2(a, b) a##b
#define HP_CAT(a, b) HP_CAT2(a, b)
#define HP(name) HpScope HP_CAT(hp_scope_, __LINE__)(name)

struct LayerStats {
    bool on = false;
    std::uint64_t calls[64] = {}, hit[64] = {}, miss[64] = {}, used[64] = {}, fill[64] = {};
    const char* flog = nullptr;
    std::vector<std::uint32_t> rec_key, rec_kind;
    LayerStats() {
        if (const char* v = std::getenv("STARLIGHT_FN_LAYER_STATS")) on = v[0] != '0';
        if (const char* f = std::getenv("STARLIGHT_FN_FILL_LOG")) if (f[0]) flog = f;
    }
    void fill_rec(std::uint32_t key, std::uint32_t kind) {
        if (!flog) return;
        rec_key.push_back(key);
        rec_kind.push_back(kind);
    }
    ~LayerStats() {
        if (flog) {
            if (std::FILE* fp = std::fopen(flog, "w")) {
                for (std::size_t i = 0; i < rec_key.size(); ++i) std::fprintf(fp, "%zu %u %u %u\n", i, rec_key[i] >> 16, rec_key[i] & 0xFFFFu, rec_kind[i]);
                std::fclose(fp);
            }
        }
        if (!on) return;
        std::fprintf(stderr, "layer_stats layer     calls      hits    misses spec_fill spec_used\n");
        for (int l = 0; l < 64; ++l)
            if (calls[l] || fill[l])
                std::fprintf(stderr, "layer_stats %5d %9llu %9llu %9llu %9llu %9llu\n", l, static_cast<unsigned long long>(calls[l]), static_cast<unsigned long long>(hit[l]), static_cast<unsigned long long>(miss[l]),
                             static_cast<unsigned long long>(fill[l]), static_cast<unsigned long long>(used[l]));
    }
};
static LayerStats g_ls;

static void parse_layer_list(const char* s, bool (&mask)[64]) {
    for (bool& b : mask) b = false;
    if (!s) return;
    int a = -1, b = -1;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) { ++p; continue; }
        a = static_cast<int>(v);
        b = a;
        p = end;
        if (*p == '-') {
            const long w = std::strtol(p + 1, &end, 10);
            if (end != p + 1) { b = static_cast<int>(w); p = end; }
        }
        for (int l = std::max(0, a); l <= std::min(63, b); ++l) mask[l] = true;
    }
}

namespace bk = slgguf::kernels;

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("flash_next: " + m); }


void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}

void sync_demand_stream_at_loan_boundary(cudaStream_t dmd, const char* boundary) {
    if (!dmd) return;
    const cudaError_t q = cudaStreamQuery(dmd);
    if (q != cudaSuccess && q != cudaErrorNotReady) cuda_ok(q, "loan boundary: demand copy stream query");
    if (q == cudaErrorNotReady) {
        static std::atomic<unsigned> in_flight{0};
        const unsigned n = ++in_flight;
        if (n <= 20 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "flash_next: %s: the demand-copy stream still had work in flight at the prompt-loan boundary (%u time%s so far); waiting for it\n", boundary, n, n == 1 ? "" : "s");
    }
    cuda_ok(cudaStreamSynchronize(dmd), "loan boundary: sync demand copy stream");
}

struct DevScope {
    int prev = -1;
    explicit DevScope(int dev) {
        cuda_ok(cudaGetDevice(&prev), "cudaGetDevice");
        if (prev != dev) cuda_ok(cudaSetDevice(dev), "cudaSetDevice");
    }
    ~DevScope() {
        int now = -1;
        if (prev >= 0 && cudaGetDevice(&now) == cudaSuccess && now != prev) (void)cudaSetDevice(prev);
    }
    DevScope(const DevScope&) = delete;
    DevScope& operator=(const DevScope&) = delete;
};

constexpr int kT = k::kMaxT;
constexpr int kTpSnapKey = 1000;

namespace cold {
constexpr std::size_t kMeterMin = 256u << 10;
constexpr double kSlowGBs = 3.0;
constexpr int kHoldLayers = 16;
inline int mode() {
    static const int m = [] {
        const char* e = std::getenv("STARLIGHT_FN_COLD_HINT");
        return e ? std::atoi(e) : 2;
    }();
    return m;
}
struct Stats {
    std::atomic<std::uint64_t> slow{0}, total{0}, hints{0}, hint_bytes{0}, layers{0}, layers_on{0};
    ~Stats() {
        if (hints.load() > 0)
            std::fprintf(stderr, "flash_next: cold-read hints (P-41): %llu records, %.2f GiB, hint mode on for %llu of %llu layer calls\n", static_cast<unsigned long long>(hints.load()),
                         double(hint_bytes.load()) / double(1ull << 30), static_cast<unsigned long long>(layers_on.load()), static_cast<unsigned long long>(layers.load()));
    }
};
inline Stats& stats() {
    static Stats s;
    return s;
}
inline std::atomic<bool>& flag() {
    static std::atomic<bool> b{mode() != 0};
    return b;
}
inline std::atomic<bool>& cg_tight() {
    static std::atomic<bool> t{false};
    return t;
}
inline bool on() { return flag().load(std::memory_order_relaxed); }
inline void update() {
    const int m = mode();
    if (m == 0) return;
    Stats& s = stats();
    s.layers.fetch_add(1, std::memory_order_relaxed);
    if (m == 2) {
        s.layers_on.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    static std::atomic<int> hold_a{kHoldLayers};
    int hold = hold_a.load(std::memory_order_relaxed);
    const std::uint64_t t = s.total.exchange(0, std::memory_order_relaxed), sl = s.slow.exchange(0, std::memory_order_relaxed);
    if (t >= 4 && sl * 20 >= t) hold = kHoldLayers;
    flag().store(hold > 0, std::memory_order_relaxed);
    if (hold > 0) {
        --hold;
        hold_a.store(hold, std::memory_order_relaxed);
        s.layers_on.fetch_add(1, std::memory_order_relaxed);
    }
}
inline void note(std::size_t n, std::int64_t ns) {
    Stats& s = stats();
    s.total.fetch_add(1, std::memory_order_relaxed);
    if (ns > 0 && double(n) / double(ns) < kSlowGBs) s.slow.fetch_add(1, std::memory_order_relaxed);
}
class Pool {
public:
    static constexpr std::size_t kPiece = std::size_t(128) << 10;
    Pool() {
        const char* e = std::getenv("STARLIGHT_FN_COLD_THREADS");
        const int n = std::min(8, std::max(1, e ? std::atoi(e) : 3));
        for (int i = 0; i < n; ++i) th_.emplace_back([this] { run(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    void submit(std::uintptr_t a, std::size_t len) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.emplace_back(a, len);
        }
        cv_.notify_one();
    }

private:
    void run() {
        for (;;) {
            std::pair<std::uintptr_t, std::size_t> r;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                r = q_.front();
                q_.pop_front();
            }
            for (std::size_t o = 0; o < r.second; o += kPiece) {
                if (cg_tight().load(std::memory_order_relaxed)) break;
                (void)::madvise(reinterpret_cast<void*>(r.first + o), std::min(kPiece, r.second - o), MADV_WILLNEED);
            }
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<std::uintptr_t, std::size_t>> q_;
    std::vector<std::thread> th_;
    bool stop_ = false;
};
inline Pool& pool() {
    static Pool p;
    return p;
}
inline void hint(const void* p, std::size_t n) {
    if (n == 0 || !on() || cg_tight().load(std::memory_order_relaxed)) return;
    const auto a0 = reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t(4095);
    const std::size_t len = (reinterpret_cast<std::uintptr_t>(p) + n - a0 + 4095) & ~std::size_t(4095);
    pool().submit(a0, len);
    Stats& s = stats();
    s.hints.fetch_add(1, std::memory_order_relaxed);
    s.hint_bytes.fetch_add(len, std::memory_order_relaxed);
}
inline void hint_expert(const ExpSrc& xs, std::size_t gate_b, std::size_t up_b, std::size_t down_b) {
    if (!on() || cg_tight().load(std::memory_order_relaxed)) return;
    if (xs.rec) {
        hint(xs.rec, gate_b + up_b + down_b);
        return;
    }
    hint(xs.g, gate_b);
    hint(xs.u, up_b);
    hint(xs.d, down_b);
}
inline void hint_expert_always(const ExpSrc& xs, std::size_t gate_b, std::size_t up_b, std::size_t down_b) {
    if (mode() == 0 || cg_tight().load(std::memory_order_relaxed)) return;
    const auto put = [](const void* p, std::size_t n) {
        if (n == 0) return;
        const auto a0 = reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t(4095);
        const std::size_t len = (reinterpret_cast<std::uintptr_t>(p) + n - a0 + 4095) & ~std::size_t(4095);
        pool().submit(a0, len);
        Stats& s = stats();
        s.hints.fetch_add(1, std::memory_order_relaxed);
        s.hint_bytes.fetch_add(len, std::memory_order_relaxed);
    };
    if (xs.rec) {
        put(xs.rec, gate_b + up_b + down_b);
        return;
    }
    put(xs.g, gate_b);
    put(xs.u, up_b);
    put(xs.d, down_b);
}
}

void stage_copy_raw(void* dst, const void* src, std::size_t n) {
#if defined(__SSE2__)
    static const bool nt = [] {
        const char* e = std::getenv("STARLIGHT_FN_NT_COPY");
        return !(e && e[0] == '0');
    }();
    if (nt && n >= 4096) {
        auto* d = static_cast<unsigned char*>(dst);
        const auto* s = static_cast<const unsigned char*>(src);
        std::size_t i = 0;
        while ((reinterpret_cast<std::uintptr_t>(d + i) & 15u) != 0 && i < n) { d[i] = s[i]; ++i; }
        for (; i + 128 <= n; i += 128) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 16));
            const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 32));
            const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 48));
            const __m128i a4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 64));
            const __m128i a5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 80));
            const __m128i a6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 96));
            const __m128i a7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 112));
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i), a0);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 16), a1);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 32), a2);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 48), a3);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 64), a4);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 80), a5);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 96), a6);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 112), a7);
            if ((i & 1023u) == 0) _mm_prefetch(reinterpret_cast<const char*>(s + i + 2048), _MM_HINT_NTA);
        }
        if (i < n) std::memcpy(d + i, s + i, n - i);
        _mm_sfence();
        return;
    }
#endif
    std::memcpy(dst, src, n);
}
void stage_copy(void* dst, const void* src, std::size_t n) {
    if (n < cold::kMeterMin || cold::mode() == 0) {
        stage_copy_raw(dst, src, n);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    stage_copy_raw(dst, src, n);
    cold::note(n, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}
constexpr std::size_t kAlign = 256;
std::size_t round_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
    return sign ? -v : v;
}

constexpr int kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void dequant_iq4_nl_row(const std::uint8_t* row, int n, float* out) {
    for (int b = 0; b < n / 32; ++b) {
        const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
        std::uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = half_to_float(dh);
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * static_cast<float>(kIq4nl[blk[2 + j] & 0xf]);
            out[b * 32 + j + 16] = d * static_cast<float>(kIq4nl[blk[2 + j] >> 4]);
        }
    }
}

}

struct Engine::LayerState {
    std::vector<std::unique_ptr<starlight::HostTierBacking>> kv_backing;
    std::vector<starlight::HostBackedRange> kv_host;
    DeviceBuffer S, conv;
    DeviceBuffer kc, vc;
    DeviceBuffer ksc, vsc;
    DeviceBuffer ple_hist;
    DeviceBuffer idx_bk, idx_ring;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    DeviceBuffer idx_ring_snap;
#endif
    DeviceBuffer S_snap, conv_snap, ple_snap;
    DeviceBuffer cap_qkv, cap_qkv_conv, cap_gg, cap_gbeta;
};

template <class T>
struct PinnedArray {
    T* p = nullptr;
    T* dp = nullptr;
    std::size_t n = 0;
    PinnedArray() = default;
    explicit PinnedArray(std::size_t count) : n(count) {
        cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(1, n) * sizeof(T), cudaHostAllocPortable), "cudaHostAlloc");
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess) dp = static_cast<T*>(d); else (void)cudaGetLastError();
    }
    PinnedArray(const PinnedArray&) = delete;
    PinnedArray& operator=(const PinnedArray&) = delete;
    PinnedArray(PinnedArray&& o) noexcept : p(o.p), dp(o.dp), n(o.n) { o.p = nullptr; o.dp = nullptr; o.n = 0; }
    PinnedArray& operator=(PinnedArray&& o) noexcept {
        if (this != &o) { if (p) cudaFreeHost(p); p = o.p; dp = o.dp; n = o.n; o.p = nullptr; o.dp = nullptr; o.n = 0; }
        return *this;
    }
    ~PinnedArray() { if (p) cudaFreeHost(p); }
    T* data() { return p; }
    const T* data() const { return p; }
    T* begin() { return p; }
    const T* begin() const { return p; }
    T& operator[](std::size_t i) { return p[i]; }
    const T& operator[](std::size_t i) const { return p[i]; }
};

#define FN_HOST_EVENT_FLAGS() cudaEventDisableTiming

struct Engine::Mtp {
    std::shared_ptr<artifact::GgufModel> gguf;
    std::unique_ptr<MtpWeights> w;
    LayerState st;
    DeviceBuffer tok_d, e_rows, e_n, e_proj, h_n, h_proj, xr, xp, xo, fm, logits, amv, ami, ids_d;
    DeviceBuffer tk_part, tk_out;
#if defined(STARLIGHT_FN_DENSE_DECODE)
    DeviceBuffer k8_shadow, k8_gmax;
    unsigned k8_epoch = 0;
    float k8_delta = 6.f, k8_delta_s = 8.f;
    int k8_check = 0;
    std::uint64_t k8_calls = 0, k8_checked = 0, k8_miss = 0;
    DeviceBuffer k8_chk_logits, k8_chk_ids;
    ~Mtp() {
        if (k8_checked > 0) std::fprintf(stderr, "mtp: K8 check: %llu of %llu draft steps compared with the exact head, %llu argmax misses (window %.1f / %.1f)\n", static_cast<unsigned long long>(k8_checked),
                                         static_cast<unsigned long long>(k8_calls), static_cast<unsigned long long>(k8_miss), k8_delta, k8_delta_s);
    }
#endif
    DeviceBuffer tk_dump;
    std::vector<unsigned long long> dump_h;
    bool dump = false;
    PinnedArray<unsigned long long> keys_h;
    bool keys_on = false;
    DeviceBuffer q_rows, drafts_d;
    PinnedArray<std::int32_t> tok_h, ids_h, drafts_h;
    DeviceBuffer ids_dbg;
    std::vector<std::uint32_t> use_count;
    bool route_stats = false;
    std::string route_path;
    PinnedArray<std::uint8_t> cold;
    DeviceBuffer ptab;
    std::vector<unsigned long long> ptab_h;
    int n_cold = 0;
    int dbg_steps = 0;
    int q_n = 0, q_pos0 = 0;
    std::int32_t q_tok[8] = {};
    int eh_swap = 0, norm1 = 0, hn_stream = 1;
    std::uint64_t steps = 0, history = 0;
    std::uint64_t hist_gemm_rows = 0;
    int hist_ok = -1;
    double ms = 0;
};

#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
struct Engine::Dfd {
    std::unique_ptr<starlight::flash_next::dfdraft::Drafter> d;
    DeviceBuffer anchor, tok_d, logits, tk_part, tk_out, out_d;
    PinnedArray<std::int32_t> out_h;
    std::uint64_t drafts = 0, skipped = 0, rows_drafted = 0;
    double ms = 0;
    starlight::flash_next::dfdraft::Drafter::Stats prev;
};
#endif

struct Engine::Scratch {
    DeviceBuffer hc_n, hc_a, hc_g, mixed, inj, q8, q8h, qkv, qkv_conv, z, ga, gb, gg, gbeta, gout, gy, mix_out, qg, kk, vv, q_out, attn_o;
    DeviceBuffer chk_mixed, chk_inj, chk_st;
    DeviceBuffer attn_ws;
#if defined(STARLIGHT_FN_QSA_INDEX)
    DeviceBuffer idx_mem;
    qidx::Scratch idx;
#endif
    DeviceBuffer router_logits, ids, rw, rows, sh_g, sh_u, shared, sgl, moe_out, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, exp_scratch;
    DeviceBuffer ple_emb, ple_key, ple_key_n, ple_q_n, ple_val, ple_gv, ple_gvn, tok, fm, blobs;
    std::size_t blob_stride = 0;
    PinnedArray<std::int32_t> ids_h;
    DeviceBuffer rdone;
    DeviceBuffer car_stat;
    std::vector<std::uint32_t> car_bits;
    std::vector<float> rw_h;
    PinnedArray<unsigned long long> grp_ptr_h;
    PinnedArray<std::int32_t> grp_start_h, ent_dst_h, ent_tok_h;
    PinnedArray<std::int32_t> ng_h;
    PinnedArray<float> ple_emb_h;
    PinnedArray<float> cpu_h, cpu_y;
    PinnedArray<unsigned> cpu_flag, cpu_err;
    static constexpr int kOverlayRing = 4;
    PinnedArray<std::uint8_t> overlay_miss[kOverlayRing];
    cudaEvent_t overlay_ev[kOverlayRing] = {};
    bool overlay_busy[kOverlayRing] = {};
    std::size_t overlay_miss_cap = 0;
    unsigned overlay_next = 0;
    ~Scratch() {
        for (int i = 0; i < kOverlayRing; ++i)
            if (overlay_ev[i]) (void)cudaEventDestroy(overlay_ev[i]);
    }
};

#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
constexpr bool kCachePolicyDefaultLfu = true;
#else
constexpr bool kCachePolicyDefaultLfu = false;
#endif

struct SlotLRU {
    static constexpr std::uint32_t kFree = 0xffffffffu;
    static constexpr std::uint32_t kRetired = 0xfffffffdu;
    std::size_t slot_bytes = 0;
    int n_slots = 0;
    int n_primary = 0;
    int n_retired_f = 0;
    std::vector<std::uint32_t> key;
    std::vector<int> prev, next;
    std::vector<std::uint64_t> epoch;
    std::unique_ptr<std::atomic<std::uint8_t>[]> pending;
    std::vector<std::uint8_t> spec;
    std::vector<std::uint8_t> spec_rank;
    std::uint64_t rank_filled[16] = {}, rank_used[16] = {}, rank_wasted[16] = {};
    std::uint64_t conf_filled[8] = {}, conf_used[8] = {}, conf_wasted[8] = {};
    std::unordered_map<std::uint32_t, int> where;
    std::vector<int> free_list;
    int head = -1, tail = -1;
    std::uint64_t call = 0;
    std::uint32_t* resbits = nullptr;
    std::size_t resbits_n = 0;
    bool drift_fault = false;
    void mark(std::uint32_t k, std::uint8_t v) {
        if (!resbits || (k & 0xFFFFu) >= 512u) return;
        const std::size_t i = std::size_t(k >> 16) * 16 + ((k & 0xFFFFu) >> 5);
        if (i >= resbits_n) return;
        const std::uint32_t bit = 1u << (k & 31u);
        if (v) resbits[i] |= bit; else resbits[i] &= ~bit;
    }
    bool lfu = false;
    int lfu_window = 384;
    std::vector<float> score;
    std::vector<std::uint64_t> score_at;
    const std::vector<float>* decay = nullptr;
    float score_now(int s) const {
        const std::uint64_t d = call - std::min(call, score_at[std::size_t(s)]);
        return d >= decay->size() ? 0.f : score[std::size_t(s)] * (*decay)[std::size_t(d)];
    }
    void bump(int s, float add) {
        score[std::size_t(s)] = score_now(s) + add;
        score_at[std::size_t(s)] = call;
    }

    void init(int n, std::size_t bytes_per_slot, bool all_free, int n_prim = -1) {
        n_slots = n;
        n_primary = n_prim < 0 ? n : std::min(n, n_prim);
        n_retired_f = n - n_primary;
        slot_bytes = bytes_per_slot;
        key.assign(std::size_t(n), kFree);
        for (int i = n_primary; i < n; ++i) key[std::size_t(i)] = kRetired;
        prev.assign(std::size_t(n), -1);
        next.assign(std::size_t(n), -1);
        epoch.assign(std::size_t(n), 0);
        pending.reset(new std::atomic<std::uint8_t>[std::size_t(n)]);
        for (int i = 0; i < n; ++i) pending[std::size_t(i)].store(0, std::memory_order_relaxed);
        spec.assign(std::size_t(n), 0);
        spec_rank.assign(std::size_t(n), 0);
        score.assign(std::size_t(n), 0.f);
        score_at.assign(std::size_t(n), 0);
        where.reserve(std::size_t(n) * 2);
        free_list.clear();
        if (all_free)
            for (int i = n_primary - 1; i >= 0; --i) free_list.push_back(i);
    }
    bool foreign_retire(int s) {
        const std::uint32_t k = key[std::size_t(s)];
        if (k == kRetired) return false;
        bool live = false;
        if (k == kFree) {
            free_list.erase(std::remove(free_list.begin(), free_list.end(), s), free_list.end());
        } else {
            live = true;
            mark(k, 0);
            where.erase(k);
            unlink(s);
        }
        spec[std::size_t(s)] = 0;
        epoch[std::size_t(s)] = 0;
        score[std::size_t(s)] = 0.f;
        key[std::size_t(s)] = kRetired;
        ++n_retired_f;
        return live;
    }
    void foreign_activate(int s, bool front) {
        if (key[std::size_t(s)] != kRetired) return;
        key[std::size_t(s)] = kFree;
        prev[std::size_t(s)] = next[std::size_t(s)] = -1;
        epoch[std::size_t(s)] = 0;
        spec[std::size_t(s)] = 0;
        score[std::size_t(s)] = 0.f;
        set_pending(s, false);
        if (front) free_list.insert(free_list.begin(), s); else free_list.push_back(s);
        --n_retired_f;
    }
    bool is_pending(int s) const { return pending[std::size_t(s)].load(std::memory_order_acquire) != 0; }
    void set_pending(int s, bool v) { pending[std::size_t(s)].store(v ? 1 : 0, std::memory_order_release); }
    void unlink(int s) {
        const int p = prev[std::size_t(s)], n = next[std::size_t(s)];
        if (p >= 0) next[std::size_t(p)] = n; else head = n;
        if (n >= 0) prev[std::size_t(n)] = p; else tail = p;
        prev[std::size_t(s)] = next[std::size_t(s)] = -1;
    }
    void push_front(int s) {
        prev[std::size_t(s)] = -1;
        next[std::size_t(s)] = head;
        if (head >= 0) prev[std::size_t(head)] = s;
        head = s;
        if (tail < 0) tail = s;
    }
    void push_back(int s) {
        next[std::size_t(s)] = -1;
        prev[std::size_t(s)] = tail;
        if (tail >= 0) next[std::size_t(tail)] = s;
        tail = s;
        if (head < 0) head = s;
    }
    void touch(int s) {
        if (head == s) return;
        unlink(s);
        push_front(s);
    }
    void use(int s) {
        touch(s);
        if (lfu) bump(s, 1.0f);
    }
    int victim() const {
        if (!lfu) {
            for (int s = tail; s >= 0; s = prev[std::size_t(s)])
                if (epoch[std::size_t(s)] < call && !is_pending(s)) return s;
            return -1;
        }
        int best = -1, seen = 0;
        float bs = 3.0e38f;
        for (int s = tail; s >= 0 && seen < lfu_window; s = prev[std::size_t(s)]) {
            if (epoch[std::size_t(s)] >= call || is_pending(s)) continue;
            ++seen;
            const float sc = score_now(s);
            if (sc < bs) {
                bs = sc;
                best = s;
            }
        }
        return best;
    }
    int take_victim(std::uint64_t* wasted, std::uint32_t* evicted_key = nullptr) {
        const int s = victim();
        if (s < 0) return -1;
        if (spec[std::size_t(s)]) { if (wasted) { ++*wasted; ++rank_wasted[spec_rank[std::size_t(s)] & 15]; ++conf_wasted[(spec_rank[std::size_t(s)] >> 4) & 7]; } spec[std::size_t(s)] = 0; }
        const std::uint32_t k = key[std::size_t(s)];
        if (evicted_key) *evicted_key = k;
        if (!drift_fault) mark(k, 0);
        where.erase(k);
        unlink(s);
        return s;
    }
    void assign(int s, std::uint32_t k, std::uint64_t protect_until, bool at_lru_end = false) {
        key[std::size_t(s)] = k;
        where[k] = s;
        mark(k, 1);
        if (at_lru_end) push_back(s);
        else push_front(s);
        epoch[std::size_t(s)] = protect_until;
        if (lfu) {
            score[std::size_t(s)] = at_lru_end ? 0.3f : 1.0f;
            score_at[std::size_t(s)] = call;
        }
    }
    static constexpr std::uint32_t kLent = 0xfffffffeu;
    int lent = 0;
    int n_avail() const { return n_primary - lent; }
    int lend(int m) {
        const int hi = n_primary - lent, lo = hi - m;
        for (int s = lo; s < hi; ++s) {
            const std::uint32_t k = key[std::size_t(s)];
            if (k != kFree) {
                mark(k, 0);
                where.erase(k);
                unlink(s);
            }
            key[std::size_t(s)] = kLent;
            spec[std::size_t(s)] = 0;
            epoch[std::size_t(s)] = 0;
        }
        const int np = n_primary;
        free_list.erase(std::remove_if(free_list.begin(), free_list.end(), [lo, np](int s) { return s >= lo && s < np; }), free_list.end());
        lent += m;
        return lo;
    }
    void unlend_to(int keep) {
        const int old_lo = n_primary - lent, new_lo = n_primary - keep;
        for (int s = old_lo; s < new_lo; ++s) {
            key[std::size_t(s)] = kFree;
            prev[std::size_t(s)] = next[std::size_t(s)] = -1;
        }
        for (int s = new_lo - 1; s >= old_lo; --s) free_list.push_back(s);
        lent = keep;
    }
};

static bool loan_shadow_on() {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_LOAN_REWARM"); return e != nullptr && e[0] == '1'; }();
    return on;
}

static bool loan_freeze_on() {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_LOAN_FREEZE"); return e != nullptr && e[0] == '1'; }();
    return on;
}

struct Engine::ExpertCache : SlotLRU {
    DeviceBuffer slab;
    std::vector<std::uint8_t*> fptr;
    bool l2_mode = false;
    VictimL2 l2;
    std::uint64_t hits = 0, misses = 0, overflow = 0, spec_filled = 0, spec_used = 0, spec_wasted = 0, prefetch_batches = 0, spec_bytes = 0;
    struct SavedSlot {
        std::uint32_t key;
        std::uint64_t epoch;
        std::uint8_t spec, spec_rank;
        float score;
        std::uint64_t score_at;
    };
    struct ShadowRun {
        int first, count;
        PinnedArray<std::uint8_t> bytes;
    };
    std::vector<ShadowRun> shadow_runs;
    std::vector<SavedSlot> shadow_slots;
    std::vector<int> shadow_prev, shadow_next;
    int shadow_head = -1, shadow_tail = -1;
    std::size_t shadow_bytes = 0;
    bool freeze_alloc = false;

    void shadow_save(int first, int count, cudaStream_t cs) {
        if (count <= 0 || first < 0 || first + count > n_primary) fail("loan shadow: bad lent range");
        if (shadow_runs.empty()) {
            shadow_prev.resize(n_primary);
            shadow_next.resize(n_primary);
            for (int s = 0; s < n_primary; ++s) {
                shadow_prev[std::size_t(s)] = prev[std::size_t(s)];
                shadow_next[std::size_t(s)] = next[std::size_t(s)];
            }
            shadow_head = head;
            shadow_tail = tail;
        }
        const std::size_t bytes = std::size_t(count) * slot_bytes;
        shadow_runs.push_back(ShadowRun{first, count, PinnedArray<std::uint8_t>(bytes)});
        auto& run = shadow_runs.back();
        std::string lock_err;
        if (!starlight::flash_next::hostprobe::lock_range(run.bytes.data(), bytes, &lock_err))
            fail("loan shadow: the borrowed expert tail cannot be pinned: " + lock_err);
        cuda_ok(cudaMemcpyAsync(run.bytes.data(), addr(first), bytes, cudaMemcpyDeviceToHost, cs), "loan shadow: D2H");
        for (int s = first; s < first + count; ++s) {
            shadow_slots.push_back(SavedSlot{key[std::size_t(s)], epoch[std::size_t(s)],
                                             spec[std::size_t(s)], spec_rank[std::size_t(s)],
                                             score.empty() ? 0.f : score[std::size_t(s)],
                                             score_at.empty() ? 0 : score_at[std::size_t(s)]});
        }
        shadow_bytes += bytes;
    }

    void loan_rollback(int keep, cudaStream_t cs) {
        if (!shadow_runs.empty()) cuda_ok(cudaStreamSynchronize(cs), "loan shadow: rollback sync");
        shadow_runs.clear();
        shadow_slots.clear();
        shadow_prev.clear();
        shadow_next.clear();
        shadow_bytes = 0;
        SlotLRU::unlend_to(keep);
    }

    void loan_restore(cudaStream_t cs) {
        if (shadow_runs.empty()) { SlotLRU::unlend_to(0); return; }
        for (auto& run : shadow_runs) {
            const std::size_t bytes = std::size_t(run.count) * slot_bytes;
            cuda_ok(cudaMemcpyAsync(addr(run.first), run.bytes.data(), bytes, cudaMemcpyHostToDevice, cs), "loan shadow: H2D");
        }
        cuda_ok(cudaStreamSynchronize(cs), "loan shadow: restore sync");
        std::size_t at = 0;
        for (const auto& run : shadow_runs) {
            for (int s = run.first; s < run.first + run.count; ++s, ++at) {
                const SavedSlot& m = shadow_slots.at(at);
                key[std::size_t(s)] = m.key;
                prev[std::size_t(s)] = next[std::size_t(s)] = -1;
                epoch[std::size_t(s)] = m.epoch;
                spec[std::size_t(s)] = m.spec;
                spec_rank[std::size_t(s)] = m.spec_rank;
                if (!score.empty()) score[std::size_t(s)] = m.score;
                if (!score_at.empty()) score_at[std::size_t(s)] = m.score_at;
                if (m.key != kFree && where.find(m.key) == where.end()) {
                    where[m.key] = s;
                    mark(m.key, 1);
                } else {
                    key[std::size_t(s)] = kFree;
                    free_list.push_back(s);
                }
            }
        }
        for (int s = 0; s < n_primary; ++s) {
            prev[std::size_t(s)] = shadow_prev[std::size_t(s)];
            next[std::size_t(s)] = shadow_next[std::size_t(s)];
        }
        head = shadow_head;
        tail = shadow_tail;
        lent = 0;
        std::fprintf(stderr, "flash_next: prompt loan shadow: restored %.1f MiB in %zu run(s), %zu slot(s) - the borrowed expert tier is back byte-for-byte\n",
                     double(shadow_bytes) / 1048576.0, shadow_runs.size(), shadow_slots.size());
        shadow_runs.clear();
        shadow_slots.clear();
        shadow_prev.clear();
        shadow_next.clear();
        shadow_bytes = 0;
    }

    int alloc_slot(std::uint32_t* evicted_key = nullptr) {
        if (freeze_alloc) { return -1; }
        if (!free_list.empty()) {
            if (evicted_key) *evicted_key = kFree;
            const int s = free_list.back();
            free_list.pop_back();
            return s;
        }
        return take_victim(&spec_wasted, evicted_key);
    }
    std::uint8_t* addr(int s) { return s < n_primary ? slab.as<std::uint8_t>() + std::size_t(s) * slot_bytes : fptr[std::size_t(s - n_primary)]; }
    std::uint8_t* l2_addr(int local) { return fptr[std::size_t(local)]; }
};

struct Engine::KvTail {
    struct Slot {
        ExpertCache* pool;
        int s;
        int thr;
    };
    std::vector<Slot> slots;
    int n_retired = 0;
    bool l2_mode = false;
    bool first = false;
    bool never = false;
    bool verbose = false;
    int planes = 0;
    std::size_t bytes = 0;
    std::uint64_t events = 0, retired = 0, evicted = 0, rearmed = 0;
};

static std::size_t mem_available_bytes();
static std::size_t mem_free_bytes();

struct Engine::HostArena : SlotLRU {
    std::vector<std::uint8_t*> chunks;
    int slots_per_chunk = 0, allocated = 0;
    std::uint64_t demand_hits = 0, demand_stages = 0, pf_hits = 0, pf_stages = 0, pf_pageable = 0;
    std::uint64_t warm_staged = 0, warm_used = 0, warm_wasted = 0;
    std::thread grower;
    std::mutex gmu;
    std::vector<std::uint8_t*> ready_chunks;
    std::atomic<int> ready_n{0};
    std::atomic<bool> stop_grow{false}, grow_failed{false};
    std::atomic<int> grown_slots{0};
    double grow_ms = 0;
    int dev = 0;
    std::size_t floor_bytes = 0;
    std::size_t free_reserve_bytes = std::size_t(4) << 30;
    std::size_t min_pool_bytes = 0;
    std::size_t pool_free_reserve_bytes = starlight::flash_next::kPoolFreeReserveDefault;
    std::size_t pool_floor_available_bytes = starlight::flash_next::kPoolFloorAvailableDefault;
    std::atomic<std::uint64_t> waits{0};
    double wait_ms = 0;
    bool sync_grow = false;

    ~HostArena() {
        stop_grow.store(true);
        if (grower.joinable()) grower.join();
        if (!chunks.empty() || !ready_chunks.empty())
            std::fprintf(stderr, "flash_next: host arena grew %zu chunks (%d of %d slots) in %.2f s of cudaHostAlloc; deferred %llu time(s) / %.1f s to keep %.1f GiB MemFree (%.2f GiB while filling the %.2f GiB pool)%s\n",
                         chunks.size() + ready_chunks.size(), grown_slots.load(), n_slots, grow_ms / 1000.0, static_cast<unsigned long long>(waits.load()), wait_ms / 1000.0,
                         double(free_reserve_bytes) / double(std::size_t(1) << 30), double(pool_free_reserve_bytes) / double(std::size_t(1) << 30), double(min_pool_bytes) / double(std::size_t(1) << 30),
                         grow_failed.load() ? " (stopped early: the allocator said no)" : "");
        for (auto* c : chunks) cudaFreeHost(c);
        for (auto* c : ready_chunks) cudaFreeHost(c);
    }
    enum class Step { Grew, Done, Waiting, Failed };
    Step grow_one() {
        const int have = grown_slots.load();
        if (have >= n_slots) return Step::Done;
        const int n = std::min(slots_per_chunk, n_slots - have);
        const std::size_t bytes = std::size_t(n) * slot_bytes;
        ArenaGrowInputs in;
        in.chunk_bytes = bytes;
        in.mem_free = mem_free_bytes();
        in.mem_available = mem_available_bytes();
        in.floor_available = floor_bytes;
        in.free_reserve = free_reserve_bytes;
        in.bytes_grown = static_cast<std::size_t>(have) * slot_bytes;
        in.min_pool_bytes = min_pool_bytes;
        in.pool_free_reserve = pool_free_reserve_bytes;
        in.pool_floor_available = pool_floor_available_bytes;
        if (arena_grow_decision(in) == ArenaGrow::Wait) { waits.fetch_add(1); return Step::Waiting; }
        std::uint8_t* c = nullptr;
        const double t0 = now_ms();
        const bool ok = cudaHostAlloc(reinterpret_cast<void**>(&c), bytes, cudaHostAllocPortable) == cudaSuccess;
        grow_ms += now_ms() - t0;
        if (!ok) { cudaGetLastError(); grow_failed.store(true); return Step::Failed; }
        {
            std::lock_guard<std::mutex> lk(gmu);
            ready_chunks.push_back(c);
            ready_n.fetch_add(1, std::memory_order_release);
        }
        grown_slots.fetch_add(n);
        return Step::Grew;
    }
    void start_growth() {
        if (sync_grow) return;
        grower = std::thread([this] {
            cudaSetDevice(dev);
            while (!stop_grow.load()) {
                const Step st = grow_one();
                if (st == Step::Done || st == Step::Failed) break;
                if (st == Step::Waiting) {
                    const double w0 = now_ms();
                    for (int i = 0; i < 10 && !stop_grow.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(25));
                    wait_ms += now_ms() - w0;
                }
            }
        });
    }
    void drain_ready() {
        if (ready_n.load(std::memory_order_acquire) == 0) return;
        std::lock_guard<std::mutex> lk(gmu);
        for (std::uint8_t* c : ready_chunks) {
            const int n = std::min(slots_per_chunk, n_slots - allocated);
            chunks.push_back(c);
            for (int i = allocated + n - 1; i >= allocated; --i) free_list.push_back(i);
            allocated += n;
        }
        ready_chunks.clear();
        ready_n.store(0, std::memory_order_release);
    }
    int alloc_slot() {
        if (sync_grow && free_list.empty()) grow_one();
        drain_ready();
        if (!free_list.empty()) {
            const int s = free_list.back();
            free_list.pop_back();
            return s;
        }
        return take_victim(&warm_wasted);
    }
    std::uint8_t* addr(int s) { return chunks[std::size_t(s / slots_per_chunk)] + std::size_t(s % slots_per_chunk) * slot_bytes; }
};

struct Engine::PredState {
    static constexpr int kKinds = 5, kNs = 7;
    static constexpr int Ns[kNs] = {6, 8, 10, 12, 16, 20, 32};
    DeviceBuffer pmixed, pinj, plog;
    std::vector<std::array<std::vector<float>, kKinds>> logits;
    double hit[kKinds][kNs] = {}, pred[kKinds][kNs] = {}, novel_hit[kKinds][kNs] = {};
    double actual_total = 0, novel_total = 0, evals = 0;
    double act_k[kKinds] = {}, novel_k[kKinds] = {};
    ~PredState() {
        if (evals == 0) return;
        static const char* names[kKinds] = {"P1 router_j(h_l)            ", "P2 router_j(HCffn_j(x_l_mid))", "P3 router_j(HCffn_j(x_l_full))", "P4 two-ahead  (x_l_mid, j=l+2)", "P5 three-ahead(x_l_mid, j=l+3)"};
        std::fprintf(stderr, "predict-stats: %.0f layer calls scored, %.2f cache-missed experts per call (of 10)\n", evals, novel_total / evals);
        for (int k = 0; k < kKinds; ++k)
            for (int n = 0; n < kNs; ++n)
                std::fprintf(stderr, "predict-stats: %s N=%-2d recall %.3f  miss-coverage %.3f  precision %.3f\n", names[k], Ns[n], hit[k][n] / std::max(1.0, act_k[k]), novel_hit[k][n] / std::max(1.0, novel_k[k]),
                             hit[k][n] / std::max(1.0, pred[k][n]));
    }
};

struct Engine::Chunk {
    int cap = 0;
    int ring_slots = 0;
    std::size_t slot = 0;
    std::size_t device_bytes = 0;
    DeviceBuffer x, h, inj, moe_out, logits, ids, rw, q8, rows, shared, sgl;
    DeviceBuffer xr;
    DeviceBuffer grp_ptr, grp_start, ngs, ent_dst, ent_tok, exp_scratch, ring, tasks;
    PinnedArray<std::int32_t> ids_h, ent_tok_h, ent_dst_h, gs_h, ngs_h, tk_h;
    PinnedArray<unsigned long long> grp_ptr_h;
    std::vector<std::int32_t> ids_snap;
    PinnedArray<std::uint8_t> stage;
    int n_stage = 0, stage_next = 0;
    std::vector<cudaEvent_t> stage_ev;
    std::vector<std::uint8_t> stage_used;
    cudaStream_t cs = nullptr;
    cudaStream_t pub = nullptr;
    cudaEvent_t pub_in_ev = nullptr;
    cudaEvent_t copy_done[2] = {nullptr, nullptr}, compute_done[2] = {nullptr, nullptr};
    struct Batch {
        int g0 = 0, g1 = 0, e0 = 0, e1 = 0, xfer_n = 0, ring_n = 0;
        int task0 = 0, ntask = 0;
#if defined(STARLIGHT_FN_CUDA_RING)
        int half = 0;
#endif
    };
#if defined(STARLIGHT_FN_CUDA_RING)
    std::vector<int> border;
    cudaEvent_t tbl_ev = nullptr;
#endif
    std::vector<int> cnt, fillp, g_exp, g_first, order, fair;
    std::vector<std::uint8_t> g_kind;
    std::vector<std::uint8_t*> g_ptr;
    int lb_slots = 0, c0 = 0;
    DeviceBuffer lb;
    cudaEvent_t ids0_ev = nullptr, lb_free_ev = nullptr, spec_done_ev = nullptr, rk_ev = nullptr;
    std::vector<int> spec_slot;
    std::vector<int> spec_list;
    std::vector<std::uint8_t*> g_dst;
    static constexpr int kMaxSb = 128;
    bool prog = true;
    bool ready_first = true;
    int nsb = 0;
    bool sh_fp16 = false;
    bool pend_inj = false;
    std::array<cudaEvent_t, kMaxSb> sb_ev{};
    int lb2_slots = 0;
    DeviceBuffer lb2;
    std::vector<int> pend;
    int pre_slots = 0, pre_cur = 0;
    DeviceBuffer pre[2];
    cudaEvent_t pre_free_ev[2] = {nullptr, nullptr};
    cudaEvent_t pre_done_ev = nullptr;
    int pre_layer = -1, pre_n = 0, pre_buf = 0;
    std::vector<float> hist;
    int lb_total() const { return lb_slots + lb2_slots; }
    std::uint8_t* lb_at(int j) {
        if (j < lb_slots) return lb.as<std::uint8_t>() + std::size_t(j) * slot;
        if (j < lb_slots + lb2_slots) return lb2.as<std::uint8_t>() + std::size_t(j - lb_slots) * slot;
        return pre[pre_cur].as<std::uint8_t>() + std::size_t(j - lb_slots - lb2_slots) * slot;
    }
    std::vector<Batch> batches;
    bool fill = true;
    int tpt = 2;
    bool wmma = true;
    bool i8dn = false;
    bool rows16 = false;
    bool combine_v = true;
    int tp_rows_fmt = -1;
    ChunkStats st;
    ChunkStats st_trace;
    int trace_k = 0;
    int base_cap = 0, loan_max = 0;
    bool loaned = false, pf_was_on = false;
    bool lend_all = false;
    std::vector<DeviceBuffer> held;
    std::array<DeviceBuffer*, 14> scratch_ptrs() { return {&x, &h, &inj, &moe_out, &logits, &ids, &rw, &q8, &rows, &shared, &sgl, &ent_dst, &ent_tok, &exp_scratch}; }
    ~Chunk() {
        if (cs) cudaStreamSynchronize(cs);
        for (auto e : stage_ev) if (e) cudaEventDestroy(e);
        for (int i = 0; i < 2; ++i) {
            if (copy_done[i]) cudaEventDestroy(copy_done[i]);
            if (compute_done[i]) cudaEventDestroy(compute_done[i]);
        }
#if defined(STARLIGHT_FN_CUDA_RING)
        if (tbl_ev) cudaEventDestroy(tbl_ev);
#endif
        if (ids0_ev) cudaEventDestroy(ids0_ev);
        if (lb_free_ev) cudaEventDestroy(lb_free_ev);
        for (auto e : pre_free_ev) if (e) cudaEventDestroy(e);
        if (pre_done_ev) cudaEventDestroy(pre_done_ev);
        if (spec_done_ev) cudaEventDestroy(spec_done_ev);
        if (rk_ev) cudaEventDestroy(rk_ev);
        for (auto e : sb_ev) if (e) cudaEventDestroy(e);
        if (cs) cudaStreamDestroy(cs);
        if (pub) cudaStreamDestroy(pub);
        if (pub_in_ev) cudaEventDestroy(pub_in_ev);
    }
};

struct Engine::PipeStage {
    PinnedArray<std::uint8_t> fwd[2], back[2];
    std::size_t bytes = 0;
};

struct Engine::PipeRun {
    struct Job {
        const std::int32_t* tokens = nullptr;
        int C = 0, pos0 = 0, idx = 0;
        bool snap = false;
    };
    struct Rec {
        const std::int32_t* tokens = nullptr;
        int C = 0, pos0 = 0, idx = 0, Tl = 0;
        bool snap = false;
        StateSnapshot front;
    };
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::map<int, StateSnapshot> tail_snaps;
    std::deque<Rec> recs;
    float* x_last = nullptr;
    int issued = 0;
    int done = 0;
    int consumed = 0;
    bool stop = false, failed = false;
    bool running = false;
    std::string what;
    double ms_front = 0, ms_wait = 0, ms_consume = 0, ms_hand = 0;
    double ms_tail = 0;
    int chunks = 0, rows = 0;
    double t_begin = 0;
};

static int tp_fault_take(int kind);
static int g_tp_r0_fault_at = -1;
#if defined(STARLIGHT_FN_CUDA_TP2)
struct Engine::Tp {
    std::shared_ptr<tp::Channel> chan;
    Engine* other = nullptr;
    std::uint32_t seq = 0;
    std::uint64_t windows = 0, exchanges = 0;
    std::vector<std::uint8_t> own;
    DeviceBuffer own_dev;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false, job = false, busy = false, failed = false;
    int job_T = 0, job_pos0 = 0;
    bool job_chunk = false;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    int job_passes = 0;
#endif
    PinnedArray<std::uint8_t> emb_pin;
    const void* emb_d = nullptr;
    int emb_type = 0;
    std::size_t emb_row_bytes = 0;
    bool local_embed = false;
    std::vector<std::int32_t> job_tokens;
    std::vector<std::int32_t> job_hint;
    bool job_local = false;
    std::string what;
    DeviceBuffer x;
    std::uint64_t chunks = 0;
    double ms_xchg_enqueue = 0;
    cudaEvent_t ev_x = nullptr;
    cudaEvent_t ev_done = nullptr;
    int dev_x = -1, dev_done = -1;
    bool owns_x = false;
    bool done_valid = false;
    bool win_open = false;
    cudaStream_t cs = nullptr;
    int dev_cs = -1;
    static constexpr int kRing = 64, kMaxBlk = 128;
    std::vector<cudaEvent_t> ring;
    std::size_t ring_i = 0;
    std::vector<cudaEvent_t> mx_ev;
    bool pend_on = false;
    int pend_C = 0, pend_nblk = 0, pend_cb = 0;
    int pend_issued = 0;
    int look = 2;
    bool xchg16 = true;
    bool overlap = true;
    double ms_issue = 0;
    struct CarSync {
        static constexpr int kLayers = 64;
        struct Row {
            std::atomic<std::uint64_t> stamp{0};
            std::uint32_t w[16] = {};
        };
        Row row[2][kLayers];
    };
    std::shared_ptr<CarSync> car;
    bool car_active = false;
    bool car_snap = false;
    std::uint64_t cur_win = 0;
    std::uint64_t job_win = 0;
    bool job_car = false;
    std::uint64_t route_hash = 14695981039346656037ull, route_calls = 0;
    std::uint64_t route_windows = 0, route_bad = 0;
    std::uint64_t car_waits = 0, car_wait_ns = 0;
    bool lm_planned = false;
    bool lm_on = false;
    int lm_v0 = 0;
    QMat lm_half;
    std::vector<DeviceBuffer> lm_bufs;
    std::size_t lm_bytes = 0;
    DeviceBuffer lm_q8;
    DeviceBuffer lm_tmp;
    DeviceBuffer lm_in;
    cudaEvent_t lm_ev_q = nullptr;
    cudaEvent_t lm_ev_r = nullptr;
    int lm_dev_q = -1, lm_dev_r = -1;
    std::atomic<std::uint32_t> lm_post{0}, lm_ack{0};
    std::atomic<int> lm_T{0};
    std::atomic<bool> lm_failed{false};
    std::string lm_what;
    bool topk_on = false;
    DeviceBuffer lm_valid;
    std::vector<unsigned char> valid_h;
    bool valid_mirrored = false;
    DeviceBuffer lm_part, lm_keys;
    DeviceBuffer lm_keys_in, lm_keys0;
    int lm_topk_K = 0, lm_topk_row0 = 0, lm_topk_rows = 0;
    k::ArgmaxExcl lm_topk_excl;
    bool lm_topk_swap = false;
    float lm_topk_k8 = -1.f;
    DeviceBuffer k8_shadow, k8_gmax;
    unsigned k8_epoch = 0;
    bool k8_on = false;
    float k8_delta_s = 8.f;
    int k8_check = 0;
    DeviceBuffer k8_chk_logits, k8_chk_ids;
    std::uint64_t k8_calls = 0, k8_checked = 0, k8_miss = 0;
    std::atomic<bool> job_a{false};
    std::uint64_t lm_calls = 0;
    double lm_wait_ms = 0;
    ~Tp();
};
#else
struct Engine::Tp { bool win_open = false; };
#endif

struct Engine::PleAhead {
    PinnedArray<float> buf;
    std::vector<std::int64_t> ids;
    std::unique_ptr<std::atomic<int>[]> done;
    std::atomic<int> next_gather{0}, next_pf{0};
    std::vector<std::thread> th;
    cudaEvent_t ev = nullptr;
    int pos0 = -1, rows = 0, nsb = 0, cb = 0;
    void join() {
        for (auto& t : th)
            if (t.joinable()) t.join();
        th.clear();
    }
    ~PleAhead() {
        join();
        if (ev) cudaEventDestroy(ev);
    }
};

static bool ple_ahead_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_AHEAD");
        return !(e && e[0] == '0');
    }();
    return on;
}

struct Engine::PG {
    void* rb = nullptr;
    int cb = 0, cap = 0;
    bool lend = false;
    int cb_cfg = 0;
    std::size_t wbf_bytes = 0, hcw_bytes = 0;
    DeviceBuffer wbf, xbf, xbf2, hbf;
    DeviceBuffer tp_sum;
    DeviceBuffer mix_out2, inj2, tp_sum2, tp_stage16;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    bool f16acc = false;
    int f16_in = 0, f16_out = 0;
    DeviceBuffer x16, y16;
    DeviceBuffer h16;
    bool out16 = false;
    bool mix_conv = false;
#endif
    DeviceBuffer hcw;
    std::array<std::pair<const void*, const std::uint16_t*>, 4> hcc{};
    std::array<bool, 4> hcc_ext{};
    std::array<bool, 4> hcc_h{};
    int hcc_n = 0;
    std::array<std::pair<const QMat*, const std::uint16_t*>, 8> wc{};
    int wc_n = 0;
    DeviceBuffer hc_n, hc_a, hc_g, mixed, inj, mix_out;
    DeviceBuffer hc_inv;
    DeviceBuffer qkv, qkv_conv, z, ga, gb, gg, gbeta, gout, gy;
    DeviceBuffer gcu;
    DeviceBuffer qg, kk, vv, q_out, attn_o;
    DeviceBuffer sh_g, sh_u;
    PinnedArray<float> ple_h[2];
    cudaEvent_t ple_ev[2] = {nullptr, nullptr};
    int ple_i = 0;
    std::unique_ptr<Engine::PleAhead> ple_cur, ple_nxt;
    std::size_t bytes = 0;
    ~PG() {
#if defined(STARLIGHT_FN_PG_CORE)
        if (rb) rb_destroy(rb);
#endif
        for (auto e : ple_ev)
            if (e) cudaEventDestroy(e);
    }
};

struct Engine::LaneSet {
    struct Stream {
        cudaStream_t s = nullptr;
        ~Stream() {
            if (s) cudaStreamDestroy(s);
        }
    } stream;
    PG spare;
    cudaEvent_t start_ev = nullptr, join_ev = nullptr;
    std::array<cudaEvent_t, 3> chain{};
    bool swapped = false;
    bool own = false;
    ~LaneSet() {
        for (auto e : chain)
            if (e) cudaEventDestroy(e);
        if (start_ev) cudaEventDestroy(start_ev);
        if (join_ev) cudaEventDestroy(join_ev);
    }
};

struct Engine::Populate {
    std::vector<std::thread> th;
    std::atomic<bool> stop{false};
    std::atomic<int> live{0}, rc_errno{0};
    std::atomic<std::uint64_t> total{0}, mapped{0};
    double t0 = 0;
    ~Populate() {
        stop.store(true);
        for (auto& t : th)
            if (t.joinable()) t.join();
    }
};

#if defined(STARLIGHT_FN_PG_CORE)
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
static inline bool fn_host_register(void* p, std::size_t n, std::string* err) {
    const cudaError_t e = cudaHostRegister(p, n, cudaHostRegisterPortable);
    if (e == cudaSuccess) return true;
    (void)cudaGetLastError();
    *err = cudaGetErrorString(e);
    return false;
}
static inline void fn_host_unregister(void* p) { (void)cudaHostUnregister(p); }
static inline bool fn_host_lock(void*, std::size_t, std::string*, const char* what = nullptr) { return true; }
static inline bool fn_host_pin(void*, std::size_t, std::string*) { return true; }
#else
static inline bool fn_host_register(void* p, std::size_t n, std::string* err) {
    const hipError_t e = hipHostRegister(p, n, hipHostRegisterPortable);
    if (e == hipSuccess) return true;
    (void)hipGetLastError();
    *err = hipGetErrorString(e);
    return false;
}
static inline void fn_host_unregister(void* p) { (void)hipHostUnregister(p); }
static inline bool fn_host_lock(void* p, std::size_t n, std::string* err, const char* what = nullptr);
static inline bool fn_host_lock(void* p, std::size_t n, std::string* err, const char* what) {
    if (auto* m = ::starlight::flash_next::hostpressure::engine_manager()) {
        std::string why;
        if (!m->may_lock(n, &why, what)) {
            if (err) *err = why;
            return false;
        }
    }
    return ::starlight::flash_next::hostprobe::lock_range(p, n, err);
}
static inline bool fn_host_pin(void* p, std::size_t n, std::string* err) { return starlight::flash_next::hostprobe::pin_range(p, n, err); }
#endif
static inline bool fn_host_lock_say(const char* what, void* p, std::size_t n, bool anonymous = true) {
    std::string why;
    if (!fn_host_lock(p, n, &why, what)) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "flash_next: WARNING: %s NOT locked in RAM (%s): the kernel can swap it out and the card stops until it is read back\n", what, why.c_str());
        return false;
    }
    if (auto* m = ::starlight::flash_next::hostpressure::engine_manager()) m->register_range(what, p, n);
    if (anonymous && !fn_host_pin(p, n, &why)) {
        static std::atomic<bool> said_pin{false};
        if (!said_pin.exchange(true))
            std::fprintf(stderr, "flash_next: %s locked in RAM but NOT pinned (%s): memory compaction can still move it and the card pauses for a moment each time\n", what, why.c_str());
    }
    return true;
}
#endif

[[maybe_unused]] static bool preadv_full(int fd, std::vector<struct iovec>& iov, std::size_t n, off_t off) {
    std::size_t first = 0;
    while (first < n) {
        const ssize_t r = ::preadv(fd, iov.data() + first, static_cast<int>(n - first), off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            errno = 0;
            return false;
        }
        off += r;
        std::size_t left = static_cast<std::size_t>(r);
        while (first < n && left >= iov[first].iov_len) {
            left -= iov[first].iov_len;
            ++first;
        }
        if (first < n && left > 0) {
            iov[first].iov_base = static_cast<char*>(iov[first].iov_base) + left;
            iov[first].iov_len -= left;
        }
    }
    return true;
}

[[maybe_unused]] static bool slab_record_native(const LayerWeights& w, int ne) {
    if (!w.gate_exps || !w.up_exps || !w.down_exps || ne <= 0) return false;
    const std::size_t n = static_cast<std::size_t>(ne);
    const std::size_t gb = w.gate_exps->nbytes / n, ub = w.up_exps->nbytes / n, db = w.down_exps->nbytes / n;
    const auto& L = w.expert_layout;
    return gb == L.up_off && gb + ub == L.down_off && gb + ub + db == L.bytes;
}

struct Engine::PinTier {
    struct Slot {
        int layer = -1;
        std::size_t bytes = 0, off = 0;
        std::size_t src[3] = {0, 0, 0}, unit[3] = {0, 0, 0};
        int ne = 0;
        std::atomic<std::uint8_t*> ptr{nullptr};
    };
    std::vector<std::unique_ptr<Slot>> slots;
    std::map<int, Slot*> by_layer;
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    std::atomic<int> failed{0};
    std::mutex mu;
    std::string why;
    std::string path;
    bool lock_pages = true;
    std::atomic<std::size_t> locked_bytes{0};
    std::atomic<int> lock_failed{0};
    std::string lock_why;
    std::atomic<std::size_t> pinned_bytes{0};
    std::atomic<int> pin_failed{0};
    std::string pin_why;
    bool slabs = false;
    bool overlay_slabs = false;
    int dev = 0;
    double t0 = 0;
    double budget_gib = 0, avail_gib = 0, reserve_gib = 0;
    bool planned(int layer) const { return by_layer.count(layer) != 0; }
    const std::uint8_t* ready(int layer) const {
        const auto it = by_layer.find(layer);
        return it == by_layer.end() ? nullptr : it->second->ptr.load(std::memory_order_acquire);
    }
    void fail(const std::string& w) {
        std::lock_guard<std::mutex> lk(mu);
        if (!failed.exchange(1)) why = w;
    }
    void join() {
        for (auto& t : th)
            if (t.joinable()) t.join();
        th.clear();
    }
    void worker() {
#if defined(STARLIGHT_FN_PG_CORE)
        (void)cudaSetDevice(dev);
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fail(std::string("open ") + path + ": " + std::strerror(errno));
            return;
        }
        constexpr std::size_t kStep = std::size_t(32) << 20;
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= static_cast<int>(slots.size()) || failed.load()) break;
            Slot& s = *slots[static_cast<std::size_t>(i)];
            void* p = ::mmap(nullptr, s.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p == MAP_FAILED) {
                fail("mmap of layer " + std::to_string(s.layer) + " (" + std::to_string(s.bytes >> 20) + " MiB): " + std::strerror(errno));
                break;
            }
            auto* d = static_cast<std::uint8_t*>(p);
            bool ok = true;
            if (slabs) {
                const std::size_t rec = s.unit[0] + s.unit[1] + s.unit[2];
                constexpr int kBlk = 16;
                std::vector<struct iovec> iov(static_cast<std::size_t>(kBlk));
                for (int e0 = 0; e0 < s.ne && ok; e0 += kBlk) {
                    const int nb = std::min(kBlk, s.ne - e0);
                    std::size_t col = 0;
                    for (int j = 0; j < 3 && ok; ++j) {
                        for (int i = 0; i < nb; ++i) iov[static_cast<std::size_t>(i)] = {d + static_cast<std::size_t>(e0 + i) * rec + col, s.unit[j]};
                        const off_t at = static_cast<off_t>(s.src[j] + static_cast<std::size_t>(e0) * s.unit[j]);
                        if (!preadv_full(fd, iov, static_cast<std::size_t>(nb), at)) {
                            fail("read of layer " + std::to_string(s.layer) + " from the model file: " + (errno ? std::strerror(errno) : "short read"));
                            ok = false;
                            break;
                        }
                        (void)::posix_fadvise(fd, at, static_cast<off_t>(static_cast<std::size_t>(nb) * s.unit[j]), POSIX_FADV_DONTNEED);
                        col += s.unit[j];
                    }
                }
            } else {
                for (std::size_t o = 0; o < s.bytes && ok; o += kStep) {
                    const std::size_t len = std::min(kStep, s.bytes - o);
                    std::size_t got = 0;
                    while (got < len) {
                        const ssize_t n = ::pread(fd, d + o + got, len - got, static_cast<off_t>(s.off + o + got));
                        if (n <= 0) {
                            fail("read of layer " + std::to_string(s.layer) + " from the sidecar: " + (n < 0 ? std::strerror(errno) : "short read"));
                            ok = false;
                            break;
                        }
                        got += static_cast<std::size_t>(n);
                    }
                    if (ok) (void)::posix_fadvise(fd, static_cast<off_t>(s.off + o), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
                }
            }
            if (ok && lock_pages && !lock_failed.load()) {
                std::string why_lock;
                if (fn_host_lock(p, s.bytes, &why_lock, "pinned expert tier slab")) {
                    if (auto* m = ::starlight::flash_next::hostpressure::engine_manager()) m->register_range("pinned expert tier slab", p, s.bytes);
                    locked_bytes.fetch_add(s.bytes);
                    if (!pin_failed.load()) {
                        std::string why_pin;
                        if (fn_host_pin(p, s.bytes, &why_pin)) {
                            pinned_bytes.fetch_add(s.bytes);
                        } else if (!pin_failed.exchange(1)) {
                            std::lock_guard<std::mutex> lk(mu);
                            pin_why = why_pin;
                        }
                    }
                } else if (!lock_failed.exchange(1)) {
                    std::lock_guard<std::mutex> lk(mu);
                    lock_why = why_lock;
                }
            }
            if (ok) {
                std::string why_reg;
                if (!fn_host_register(p, s.bytes, &why_reg)) {
                    fail("host registration of layer " + std::to_string(s.layer) + " (" + std::to_string(s.bytes >> 20) + " MiB): " + why_reg);
                    ok = false;
                }
            }
            if (!ok) {
                ::munmap(p, s.bytes);
                break;
            }
            s.ptr.store(d, std::memory_order_release);
        }
        ::close(fd);
#endif
    }
    ~PinTier() {
        join();
        for (auto& s : slots)
            if (std::uint8_t* p = s->ptr.load()) {
#if defined(STARLIGHT_FN_PG_CORE)
                fn_host_unregister(p);
#endif
                ::munmap(p, s->bytes);
            }
    }
};

struct Engine::StagePool : StageCore {
    static std::function<void()> bind_current_device() {
        int dev = 0;
        cuda_ok(cudaGetDevice(&dev), "device");
        return [dev] { cudaSetDevice(dev); };
    }
    explicit StagePool(int n_workers) : StageCore(n_workers, bind_current_device()) {}
};




static void memtrace_e(const char* what) {
    static const bool on = std::getenv("STARLIGHT_FN_MEMTRACE") != nullptr;
    if (!on) return;
    std::size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { cudaGetLastError(); return; }
    std::fprintf(stderr, "[memtrace] %-38s used %8.1f MiB  free %8.1f MiB\n", what, double(t - f) / 1048576.0, double(f) / 1048576.0);
}

std::string ple_sidecar_mismatch(const artifact::GgufModel& art, const artifact::GgufModel& side, int pages) {
    static const std::string kName = "per_layer_token_embd.weight";
    const auto is_table = [](const artifact::GgufTensorInfo& t) { return t.name == kName || t.name.rfind(kName + ".seg", 0) == 0; };
    std::size_t n_art = 0, n_side = 0;
    for (const auto& t : art.tensors()) n_art += is_table(t) ? 1 : 0;
    for (const auto& t : side.tensors()) n_side += is_table(t) ? 1 : 0;
    if (n_side == 0) return "the sidecar holds no " + kName + " tensor";
    if (n_art != n_side) return "the model has " + std::to_string(n_art) + " table tensors, the sidecar " + std::to_string(n_side);
    const artifact::GgufValue *ra = art.meta("starlight.ple.seg_rows"), *rs = side.meta("starlight.ple.seg_rows");
    if ((ra == nullptr) != (rs == nullptr) || (ra && (ra->au != rs->au))) return "starlight.ple.seg_rows differ";
    for (const auto& t : side.tensors()) {
        if (!is_table(t)) continue;
        const artifact::GgufTensorInfo* a = art.find(t.name);
        if (!a || !a->available || !t.available) return t.name + " is missing or unreadable";
        if (a->type_id != t.type_id || a->dims != t.dims || a->nbytes != t.nbytes) return t.name + ": type, dims or size differ (model " + a->type_name + " " + std::to_string(a->nbytes) + " B, sidecar " + t.type_name + " " + std::to_string(t.nbytes) + " B)";
    }
    for (const auto& t : side.tensors()) {
        if (!is_table(t)) continue;
        const artifact::GgufTensorInfo* a = art.find(t.name);
        const std::uint64_t n_pages = t.nbytes / 4096;
        std::uint64_t x = t.nbytes * 0x9E3779B97F4A7C15ull + t.name.size();
        for (int i = -2; i < pages; ++i) {
            std::uint64_t off;
            if (i == -2) off = 0;
            else if (i == -1) off = t.nbytes >= 4096 ? t.nbytes - 4096 : 0;
            else {
                x += 0x9E3779B97F4A7C15ull;
                std::uint64_t z = x;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                off = n_pages ? ((z ^ (z >> 31)) % n_pages) * 4096 : 0;
            }
            const std::size_t len = static_cast<std::size_t>(std::min<std::uint64_t>(4096, t.nbytes - off));
            if (std::memcmp(a->data + off, t.data + off, len) != 0) return t.name + ": the page at byte " + std::to_string(off) + " differs";
        }
    }
    return "";
}

std::string k15b_mismatch(const artifact::GgufModel& art, int n_expert, const std::string& a_path, const std::string& b_path, int pages, std::vector<K15bLayer>* layers, int* chunk_experts, bool verify_main) {
#if defined(STARLIGHT_FN_MOE_WMMA) || !defined(STARLIGHT_FN_DENSE_DECODE)
    struct File {
        int fd = -1;
        std::uint64_t size = 0;
        ~File() {
            if (fd >= 0) ::close(fd);
        }
    };
    File A, B;
    const auto open_one = [&](const std::string& path, File& f, const std::string& who, void* hdr, std::size_t hdr_bytes) -> std::string {
        f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (f.fd < 0) return who + " " + path + ": " + std::strerror(errno);
        struct stat sb;
        if (::fstat(f.fd, &sb) != 0 || static_cast<std::size_t>(sb.st_size) < k15::kHeaderBytes) return who + ": too small to be a sidecar";
        f.size = static_cast<std::uint64_t>(sb.st_size);
        if (::pread(f.fd, hdr, hdr_bytes, 0) != static_cast<ssize_t>(hdr_bytes)) return who + ": header read failed";
        return "";
    };
    auto ha = std::make_unique<k15::Header>();
    auto hb = std::make_unique<k15b::Header>();
    if (const std::string why = open_one(a_path, A, "the main sidecar", ha.get(), sizeof(k15::Header)); !why.empty()) return why;
    if (const std::string why = open_one(b_path, B, "the second sidecar", hb.get(), sizeof(k15b::Header)); !why.empty()) return why;
    if (std::memcmp(ha->magic, k15::kMagic, 8) != 0 || ha->version != k15::kVersion) return "the main sidecar: bad magic / version";
    if (ha->n_layers == 0 || ha->n_layers > static_cast<std::uint32_t>(k15::kMaxLayers) || ha->file_bytes != A.size) return "the main sidecar: layer count, or size differs from its header";
    if (std::memcmp(hb->magic, k15b::kMagic, 8) != 0 || hb->version != k15b::kVersion) return "the second sidecar: bad magic / version";
    if (hb->n_layers == 0 || hb->n_layers > static_cast<std::uint32_t>(k15::kMaxLayers)) return "the second sidecar: layer count";
    if (hb->file_bytes != B.size) return "the second sidecar: size differs from its header (half-written?)";
    const std::uint64_t NE = static_cast<std::uint64_t>(n_expert > 0 ? n_expert : static_cast<int>(ha->n_expert));
    if (ha->n_expert != NE || hb->n_expert != NE) return "expert count: main " + std::to_string(ha->n_expert) + ", second " + std::to_string(hb->n_expert) + ", model " + std::to_string(NE);
    if (hb->a_fingerprint != ha->fingerprint) return "the second sidecar was cut from another main sidecar (identity differs): re-run k15b_pack.py";
    if (verify_main) {
        std::uint64_t fp = k15::mix_model(0xcbf29ce484222325ULL, art);
        for (std::uint32_t i = 0; i < ha->n_layers; ++i) {
            const k15::Entry& en = ha->entries[i];
            const std::string nm = "blk." + std::to_string(en.layer) + ".";
            const artifact::GgufTensorInfo* sl[3] = {find_weight_tensor(art, nm + "ffn_gate_exps.weight"), find_weight_tensor(art, nm + "ffn_up_exps.weight"), find_weight_tensor(art, nm + "ffn_down_exps.weight")};
            if (!sl[0] || !sl[1] || !sl[2] || !sl[0]->data || !sl[1]->data || !sl[2]->data) return "the main sidecar: layer " + std::to_string(en.layer) + ": a slab is missing in the model";
            if (sl[0]->nbytes / NE != en.gate_b || sl[1]->nbytes / NE != en.up_b || sl[2]->nbytes / NE != en.down_b || en.rec_bytes != en.gate_b + en.up_b + en.down_b) return "the main sidecar: layer " + std::to_string(en.layer) + ": slab sizes differ from the model's";
            if (en.offset % k15::kAlign != 0 || en.offset + en.rec_bytes * NE > A.size) return "the main sidecar: layer " + std::to_string(en.layer) + ": data outside the file";
            fp = k15::mix_layer(fp, sl);
        }
        if (fp != ha->fingerprint) return "the main sidecar's fingerprint differs: it was packed from another artifact";
    }
    const std::uint64_t chunk = hb->chunk_experts;
    if (chunk == 0 || NE % chunk != 0) return "chunk size " + std::to_string(chunk) + " does not divide the expert count " + std::to_string(NE);
    const std::uint64_t n_chunks = NE / chunk;
    if (n_chunks > static_cast<std::uint64_t>(k15b::kMaxChunks)) return std::to_string(n_chunks) + " chunks per layer (the mask holds " + std::to_string(k15b::kMaxChunks) + ")";
    std::map<std::uint32_t, const k15::Entry*> in_a;
    for (std::uint32_t i = 0; i < ha->n_layers; ++i) in_a[ha->entries[i].layer] = &ha->entries[i];
    std::vector<K15bLayer> got;
    std::set<std::uint32_t> seen;
    for (std::uint32_t i = 0; i < hb->n_layers; ++i) {
        const k15b::Entry& eb = hb->entries[i];
        const std::string L = "layer " + std::to_string(eb.layer);
        const auto it = in_a.find(eb.layer);
        if (it == in_a.end()) return L + " is not in the main sidecar";
        if (!seen.insert(eb.layer).second) return L + " appears twice";
        const k15::Entry& ea = *it->second;
        if (ea.rec_bytes != eb.rec_bytes) return L + ": record size differs from the main sidecar's";
        if ((chunk * ea.rec_bytes) % static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE)) != 0) return L + ": a chunk of " + std::to_string(chunk) + " records is not a multiple of the page size";
        if (eb.mask == 0 || (n_chunks < 64 && (eb.mask >> n_chunks) != 0)) return L + ": the chunk mask names no chunk, or chunks beyond " + std::to_string(n_chunks);
        const std::uint64_t held = static_cast<std::uint64_t>(__builtin_popcountll(eb.mask)) * chunk * ea.rec_bytes;
        if (eb.offset % k15::kAlign != 0 || eb.offset < k15::kHeaderBytes || eb.offset + held > B.size) return L + ": data outside the file";
        got.push_back({static_cast<int>(eb.layer), eb.offset, eb.mask, ea.rec_bytes});
    }
    std::vector<std::uint8_t> pa(k15::kAlign), pb(k15::kAlign);
    for (const K15bLayer& kl : got) {
        const k15::Entry& ea = *in_a.at(static_cast<std::uint32_t>(kl.layer));
        const std::uint64_t csz = chunk * kl.rec_bytes, held = static_cast<std::uint64_t>(__builtin_popcountll(kl.mask)) * csz, n_pages = held / k15::kAlign;
        std::uint64_t x = held * 0x9E3779B97F4A7C15ull + static_cast<std::uint64_t>(kl.layer);
        for (int k = -2; k < pages; ++k) {
            std::uint64_t pg;
            if (k == -2) pg = 0;
            else if (k == -1) pg = n_pages - 1;
            else {
                x += 0x9E3779B97F4A7C15ull;
                std::uint64_t z = x;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                pg = (z ^ (z >> 31)) % n_pages;
            }
            const std::uint64_t off_b = pg * k15::kAlign, j = off_b / csz;
            std::uint64_t c = 0, seen_bits = 0;
            for (; c < n_chunks; ++c)
                if ((kl.mask >> c) & 1) {
                    if (seen_bits == j) break;
                    ++seen_bits;
                }
            const std::uint64_t off_a = ea.offset + c * csz + (off_b - j * csz);
            if (::pread(A.fd, pa.data(), k15::kAlign, static_cast<off_t>(off_a)) != static_cast<ssize_t>(k15::kAlign)) return "layer " + std::to_string(kl.layer) + ": read of the main sidecar failed at byte " + std::to_string(off_a);
            if (::pread(B.fd, pb.data(), k15::kAlign, static_cast<off_t>(kl.offset_b + off_b)) != static_cast<ssize_t>(k15::kAlign)) return "layer " + std::to_string(kl.layer) + ": read of the second sidecar failed at byte " + std::to_string(kl.offset_b + off_b);
            if (std::memcmp(pa.data(), pb.data(), k15::kAlign) != 0) return "layer " + std::to_string(kl.layer) + ": the page at byte " + std::to_string(off_b) + " of its data differs from the main sidecar's";
        }
    }
    if (layers) *layers = std::move(got);
    if (chunk_experts) *chunk_experts = static_cast<int>(chunk);
    return "";
#else
    (void)art; (void)n_expert; (void)a_path; (void)b_path; (void)pages; (void)layers; (void)chunk_experts; (void)verify_main;
    return "the K15B sidecar is not part of this build";
#endif
}

Engine::Engine(std::shared_ptr<const artifact::GgufModel> gguf, EngineOptions options) : gguf_(std::move(gguf)), opt_(options) {
    cfg_ = Config::from_gguf(*gguf_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    loop_passes_ = opt_.loop_passes;
    loop_cd_omega_ = opt_.loop_cd_omega;
    if (loop_passes_ < 1 || loop_passes_ > 3) fail("EngineOptions: loop_passes must be 1..3");
    if (loop_passes_ > 1 && opt_.loop_adapter_path.empty()) fail("EngineOptions: loop_passes > 1 requires loop_adapter_path (--loop-adapter FILE)");
#endif
    cfg_full_ = cfg_;
    tp_rank_ = opt_.tp_rank;
    tp_world_ = opt_.tp_world;
    if (tp_world_ != 1) {
#if defined(STARLIGHT_FN_CUDA_TP2)
        if (tp_world_ != 2 || tp_rank_ < 0 || tp_rank_ > 1) fail("EngineOptions: a tensor split is two ranks (tp_world 2, tp_rank 0 or 1)");
        if (cfg_.ssm_Hk % 2 || cfg_.ssm_Hv % 2 || cfg_.ssm_Hv % cfg_.ssm_Hk) fail("EngineOptions: the GDN head counts do not split over two ranks");
        cfg_.ssm_Hk /= 2;
        cfg_.ssm_Hv /= 2;
        tp_ = std::make_unique<Tp>();
#else
        fail("EngineOptions: tp_world 2 needs the tensor-split build (CUDA, STARLIGHT_FN_CUDA_TP2)");
#endif
    }
    lb_ = opt_.layer_begin;
    le_ = opt_.layer_end < 0 ? cfg_.L : opt_.layer_end;
    head_ = opt_.head;
    if (lb_ < 0 || le_ > cfg_.L || lb_ >= le_) fail("EngineOptions: layer range [" + std::to_string(lb_) + ", " + std::to_string(le_) + ") is not inside the model's " + std::to_string(cfg_.L) + " layers");
    if (tp_world_ > 1 && (lb_ != 0 || le_ != cfg_.L)) fail("EngineOptions: a tensor-split rank runs every layer (layer_begin 0, layer_end = the model's)");
    if (tp_world_ > 1 && !head_ && tp_rank_ == 0) fail("EngineOptions: tensor-split rank 0 owns the head");
    if (tp_world_ > 1 && head_ && tp_rank_ != 0) fail("EngineOptions: only tensor-split rank 0 owns the head (embedding, final mix, LM head, MTP)");
    if (!(tp_world_ > 1) && head_ != (lb_ == 0)) fail("EngineOptions: the head (embedding, final mix, LM head, MTP) belongs to the stage that owns layer 0 and only to it (layer_begin " + std::to_string(lb_) + ", head " + (head_ ? "true" : "false") + ")");
    trellis::validate_boot(*gguf_, tp_world_, lb_, le_, cfg_full_.L);
    cuda_ok(cudaSetDevice(opt_.device), "cudaSetDevice");
    cuda_ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    memtrace_e("  ctor: device + stream");
    {
        int nw = 0;
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
        nw = 2;
#endif
        if (const char* v = std::getenv("STARLIGHT_FN_STAGE_THREADS")) nw = std::max(0, std::atoi(v));
        if (nw > 0) sp_ = std::make_unique<StagePool>(nw);
        if (const char* v = std::getenv("STARLIGHT_FN_PF_WINDOW")) pf_window_ = v[0] != '0';
        if (const char* v = std::getenv("STARLIGHT_FN_PF_START")) pf_start_ = v[0] != '0';
        if (const char* v = std::getenv("STARLIGHT_FN_PF_SIDE")) { pf_side_ = v[0] != '0'; pf_side_mode_ = pf_side_ ? std::atoi(v) : 0; if (pf_side_ && pf_side_mode_ < 1) pf_side_mode_ = 1; }
        parse_layer_list(std::getenv("STARLIGHT_FN_PF_SKIP"), pf_skip_l_);
    }
    bk::native_mmvq_set_multi_exact(true);
    bk::native_grouped_set_mma_hint(true);
    bk::native_mmvq_set_mma(true);
#if defined(STARLIGHT_FN_CUDA_TP2) || defined(STARLIGHT_FN_DENSE_DECODE)
    {
        const char* r = std::getenv("STARLIGHT_FN_MMVQ_R2");
        const bool on = r ? r[0] != '0' : true;
        bk::native_mmvq_set_multi_r2(on);
        if (on) std::fprintf(stderr, "flash_next: dense matvecs of 4 and 5 columns take two rows per block (Q4_K, Q5_K, Q6_K, n_out even and at least 1024; STARLIGHT_FN_MMVQ_R2=0 turns it off)\n");
    }
#endif
    if (const char* q = std::getenv("STARLIGHT_FN_QUANT")) vendored_quant_ = std::string(q) == "vendored";
    if (const char* z = std::getenv("STARLIGHT_FN_IDS_ZC")) ids_zc_ = z[0] != '0';
    if (const char* f = std::getenv("STARLIGHT_FN_FUSE")) fuse_ = f[0] != '0';
    if (const char* a = std::getenv("STARLIGHT_FN_ANYORDER")) anyord_ = a[0] != '0';
    if (const char* a = std::getenv("STARLIGHT_FN_IDS_POLL")) ids_poll_ = a[0] != '0';
    if (const char* a = std::getenv("STARLIGHT_FN_TOPK_WAVE")) topk_wave_ = a[0] != '0';
    if (const char* a = std::getenv("STARLIGHT_FN_ROUTER_FUSE")) rfuse_ = a[0] != '0';
    if (const char* a = std::getenv("STARLIGHT_FN_CAR")) {
        const double d = std::atof(a);
        if (d > 0.0) {
            car_beta_ = static_cast<float>(std::exp(d));
            car_on_ = true;
            if (const char* kp = std::getenv("STARLIGHT_FN_CAR_KEEP")) car_keep_ = std::max(0, std::atoi(kp));
            car_audit_ = std::getenv("STARLIGHT_FN_CAR_AUDIT") && std::getenv("STARLIGHT_FN_CAR_AUDIT")[0] == '1';
            std::fprintf(stderr, "flash_next: STARLIGHT_FN_CAR=%g: cache-aware routing ON (from rank %d on, a resident expert's probability counts x%.4f in the top-K selection of decode / verify rows)\n", d, car_keep_ + 1, double(car_beta_));
#if defined(STARLIGHT_FN_CUDA_CAR)
            if (const char* wd = std::getenv("STARLIGHT_FN_CAR_WIN")) {
                const double dw = std::atof(wd);
                if (dw > 0.0) {
                    car_win_beta_ = static_cast<float>(std::exp(dw));
                    std::fprintf(stderr, "flash_next: STARLIGHT_FN_CAR_WIN=%g: window-union routing ON (an expert already chosen by an earlier row of the window counts x%.4f more, from rank %d on)\n", dw, double(car_win_beta_), car_keep_ + 1);
                }
            }
#endif
#if !defined(STARLIGHT_FN_DENSE_DECODE) && !defined(STARLIGHT_FN_CUDA_CAR)
            std::fprintf(stderr, "flash_next: WARNING: this build has no residency-biased router (STARLIGHT_FN_DENSE_DECODE and STARLIGHT_FN_CUDA_CAR are both off): CAR only narrows the prefetch width, the routing stays the plain top-K\n");
#endif
        }
    }
    if (const char* hf = std::getenv("STARLIGHT_FN_HCFUSE")) {
        hc_fused_ = !(hf[0] == '0');
        if (hf[0] == 't') hc_fused_max_t_ = 1;
    }
#if defined(STARLIGHT_FN_DENSE_DECODE)
    dd_mask_ = 255;
    if (const char* dd = std::getenv("STARLIGHT_FN_DENSE_DECODE")) dd_mask_ = std::atoi(dd);
#elif defined(STARLIGHT_FN_CUDA_TQDEC)
    dd_mask_ = 8;
#endif
    if (const char* tg = std::getenv("STARLIGHT_FN_TABLE_GATHER")) {
        table_gather_ = tg[0] != '0';
        table_gather_explicit_ = tg[0] == '1';
    }
    if (const char* am = std::getenv("STARLIGHT_FN_ATTN")) {
        const std::string a(am);
        if (a == "auto") attn_mode_ = 0;
        else if (a == "dense") attn_mode_ = 1;
        else if (a == "split") attn_mode_ = 2;
        else fail("STARLIGHT_FN_ATTN must be auto, dense or split (got '" + a + "')");
    }
    if (const char* sm = std::getenv("STARLIGHT_FN_ATTN_SPLIT_MIN")) attn_split_min_ = std::max(0, std::atoi(sm));
    if (const char* qi = std::getenv("STARLIGHT_FN_QSA_INDEX")) qsa_index_ = qi[0] != '0';
    if (const char* mq = std::getenv("STARLIGHT_FN_MTP_QSA")) mtp_qsa_ = mq[0] != '0';
#if defined(STARLIGHT_FN_CUDA_QSAIDX)
    if (const char* sm2 = std::getenv("STARLIGHT_FN_SEL_MMA")) sel_mma_ = sm2[0] != '0';
    sel_wmma_ = sel_mma_;
#endif
    if (const char* sw = std::getenv("STARLIGHT_FN_SEL_WMMA")) sel_wmma_ = sw[0] != '0';
    if (const char* sr = std::getenv("STARLIGHT_FN_SEL_ROW")) sel_row_ = sr[0] != '0';
#if defined(STARLIGHT_FN_CUDA_QSAIDX)
    if (!sel_row_) sel_wmma_ = false;
#endif
    if (const char* qb = std::getenv("STARLIGHT_FN_QSA_BOUND")) qsa_bound_ = std::max(qidx::kBound, std::atoi(qb));
    if (const char* rf = std::getenv("STARLIGHT_FN_QSA_RECALL_FROM")) recall_from_ = std::atol(rf);
    if (const char* rp = std::getenv("STARLIGHT_FN_QSA_RECALL")) recall_fp_ = std::fopen(rp, "w");
    if (const char* aw = std::getenv("STARLIGHT_FN_ATTN_WMMA")) attn_wmma_ = aw[0] != '0';
    kv_dtype_ = attn_mode_ == 1 ? k::kKvF32 : k::kKvQ4;
    if (const char* kd = std::getenv("STARLIGHT_FN_KV_DTYPE")) {
        const std::string v(kd);
        if (v == "f32") kv_dtype_ = k::kKvF32;
        else if (v == "f16") kv_dtype_ = k::kKvF16;
        else if (v == "q8") kv_dtype_ = k::kKvQ8;
        else if (v == "q4") kv_dtype_ = k::kKvQ4;
        else fail("STARLIGHT_FN_KV_DTYPE must be f32, f16, q8 or q4 (got '" + v + "')");
        if (kv_dtype_ != k::kKvF32 && attn_mode_ == 1)
            fail("STARLIGHT_FN_KV_DTYPE=" + v + " needs the split-KV attention (the dense kernel reads only the f32 cache); unset STARLIGHT_FN_ATTN=dense");
    }
    std::fprintf(stderr, "flash_next: Q8_1 activation quantiser = %s\n", vendored_quant_ ? "vendored (fast-math)" : "exact (IEEE)");
    if (const char* sb = std::getenv("STARLIGHT_FN_SABOTAGE")) {
        std::string tok;
        for (const char* q = sb;; ++q) {
            if (*q == ',' || *q == '\0') {
                if (!tok.empty()) sabotage_.insert(tok);
                tok.clear();
                if (*q == '\0') break;
            } else tok += *q;
        }
        for (const auto& t : sabotage_) std::fprintf(stderr, "flash_next: *** SABOTAGE ACTIVE: %s ***\n", t.c_str());
        if (sab("trellis_no_signs_rank1") && tp_world_ > 1 && tp_rank_ == 1) starlight::kernels::detail::trellis_drop_card_signs(opt_.device);
    }
    if (const char* e = std::getenv("STARLIGHT_FN_PP_VERIFY_RESET"); e && e[0] && std::strcmp(e, "0") != 0) {
        verify_reset_ = true;
        std::fprintf(stderr, "flash_next: STARLIGHT_FN_PP_VERIFY_RESET on -- after every reset the recurrent / ring state of every stage is read back and must be zero (a test witness, slow)\n");
    }
    if (const char* rt = std::getenv("STARLIGHT_FN_ROUTE_TRACE")) {
        route_trace_ = std::fopen(rt, "wb");
        if (!route_trace_) fail(std::string("cannot open STARLIGHT_FN_ROUTE_TRACE file ") + rt);
        std::fprintf(stderr, "flash_next: recording the routing stream to %s\n", rt);
    }
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ == 2) {
        static const bool lm_split = [] {
            const char* e = std::getenv("STARLIGHT_FN_TP_LMSPLIT");
            return !(e && e[0] == '0');
        }();
        if (lm_split && cfg_.vocab >= 64) {
            tp_->lm_planned = true;
            tp_->lm_v0 = (cfg_.vocab / 2 + 7) / 8 * 8;
        }
    }
#endif
    if (head_) {
#if defined(STARLIGHT_FN_CUDA_TP2)
        if (tp_world_ == 2 && tp_->lm_planned) globals_ = load_globals(*gguf_, cfg_, 0, tp_->lm_v0);
        else
#endif
            globals_ = load_globals(*gguf_, cfg_);
    }
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ == 2 && tp_rank_ == 1 && tp_->lm_planned) tp_->lm_half = load_lm_head_rows(*gguf_, cfg_, tp_->lm_v0, cfg_.vocab - tp_->lm_v0, tp_->lm_bufs, tp_->lm_bytes);
#endif
    register_embed_host();
    ple_table_ = gguf_->find("per_layer_token_embd.weight");
    if (const char* pf = std::getenv("STARLIGHT_FN_PLE_FILE"); pf && pf[0]) {
        ple_alt_ = std::make_shared<artifact::GgufModel>(artifact::GgufModel::open({std::filesystem::path(pf)}));
        ple_table_ = ple_alt_->find("per_layer_token_embd.weight");
        std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_FILE: the per-layer table is read from %s\n", pf);
    } else if (!opt_.ple_file.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        ple_alt_ = std::make_shared<artifact::GgufModel>(artifact::GgufModel::open({std::filesystem::path(opt_.ple_file)}));
        const std::string why = ple_sidecar_mismatch(*gguf_, *ple_alt_, 64);
        if (!why.empty())
            fail("the PLE sidecar " + opt_.ple_file + " is not a copy of this model's per-layer table (" + why + "): rebuild it with tools/nvidia_flash_tp2/ple_split.py, delete it, or run with STARLIGHT_FN_PLE_SIDECAR=0 to read the table from the model file");
        ple_table_ = ple_alt_->find("per_layer_token_embd.weight");
        std::fprintf(stderr, "[flash_next] PLE sidecar %s: the per-layer table is read from it (checked against the model in %.0f ms)\n", opt_.ple_file.c_str(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (!ple_table_ || !ple_table_->available) fail("per_layer_token_embd.weight missing (is the second shard next to the first?)");
    {
        const artifact::GgufModel& pm = ple_alt_ ? *ple_alt_ : *gguf_;
        try {
            ple_tab_ = plequant::Table::open(pm, cfg_.ple_row);
        } catch (const std::exception& e) {
            fail(std::string("per-layer table: ") + e.what());
        }
        ple_nrows_ = ple_tab_.rows();
        for (std::size_t k = 0; k < ple_tab_.segs().size(); ++k) {
            const auto& sg = ple_tab_.segs()[k];
            if (sg.layout.grouped() || ple_tab_.segs().size() > 1)
                std::fprintf(stderr, "[flash_next] per-layer table segment %zu: %s, %s, rows [%llu, %llu)\n", k, sg.t->name.c_str(), sg.t->type_name.c_str(), static_cast<unsigned long long>(sg.first),
                             static_cast<unsigned long long>(sg.first + sg.nrows));
        }
    }
    for (const auto& sg : ple_tab_.segs()) (ple_alt_ ? *ple_alt_ : *gguf_).advise(*sg.t, artifact::GgufModel::Advice::Random);
    if (const char* pp = std::getenv("STARLIGHT_FN_PLE_PATCH"); pp && pp[0]) {
        if (ple_tab_.segs().size() != 1 || ple_tab_.segs()[0].layout.grouped()) fail(std::string("STARLIGHT_FN_PLE_PATCH patches the shipped single-segment IQ4_NL table; this one is ") + ple_table_->type_name);
        std::FILE* f = std::fopen(pp, "rb");
        if (!f) fail(std::string("cannot open STARLIGHT_FN_PLE_PATCH file ") + pp);
        std::int64_t n = 0;
        const std::size_t rbp = ple_table_->row_bytes();
        bool ok = std::fread(&n, sizeof n, 1, f) == 1 && n > 0 && static_cast<std::uint64_t>(n) <= ple_nrows_;
        if (ok) {
            ple_patch_ids_.resize(static_cast<std::size_t>(n));
            ple_patch_rows_.resize(static_cast<std::size_t>(n) * rbp);
            ok = std::fread(ple_patch_ids_.data(), sizeof(std::int64_t), ple_patch_ids_.size(), f) == ple_patch_ids_.size() &&
                 std::fread(ple_patch_rows_.data(), 1, ple_patch_rows_.size(), f) == ple_patch_rows_.size();
        }
        std::fclose(f);
        if (!ok) fail(std::string("STARLIGHT_FN_PLE_PATCH ") + pp + ": truncated or empty (expected int64 n, int64 ids[n], rows[n*row_bytes])");
        for (std::size_t i = 0; i < ple_patch_ids_.size(); ++i)
            if (ple_patch_ids_[i] < 0 || static_cast<std::uint64_t>(ple_patch_ids_[i]) >= ple_nrows_ || (i && ple_patch_ids_[i] <= ple_patch_ids_[i - 1]))
                fail(std::string("STARLIGHT_FN_PLE_PATCH ") + pp + ": ids must be ascending and inside the table");
        std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_PATCH: %zu rows of the per-layer table replaced from %s\n", ple_patch_ids_.size(), pp);
    }
    if (const char* rl = std::getenv("STARLIGHT_FN_PLE_ROWLOG"); rl && rl[0]) {
        ple_rowlog_path_ = rl;
        std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_ROWLOG: the per-layer rows this run reads go to %s at exit\n", rl);
    }
    if (const char* pf32 = std::getenv("STARLIGHT_FN_PLE_ROWS_F32"); pf32 && pf32[0]) {
        std::FILE* f = std::fopen(pf32, "rb");
        if (!f) fail(std::string("cannot open STARLIGHT_FN_PLE_ROWS_F32 file ") + pf32);
        std::int64_t n = 0;
        bool ok = std::fread(&n, sizeof n, 1, f) == 1 && n > 0 && n < (std::int64_t(1) << 31);
        if (ok) {
            ple_f32_ids_.resize(static_cast<std::size_t>(n));
            ple_f32_rows_.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(cfg_.ple_row));
            ok = std::fread(ple_f32_ids_.data(), sizeof(std::int64_t), ple_f32_ids_.size(), f) == ple_f32_ids_.size() &&
                 std::fread(ple_f32_rows_.data(), sizeof(float), ple_f32_rows_.size(), f) == ple_f32_rows_.size();
        }
        std::fclose(f);
        if (!ok) fail(std::string("STARLIGHT_FN_PLE_ROWS_F32 ") + pf32 + ": truncated or empty (expected int64 n, int64 ids[n], float rows[n * ple_row])");
        for (std::size_t i = 0; i < ple_f32_ids_.size(); ++i)
            if (ple_f32_ids_[i] < 0 || static_cast<std::uint64_t>(ple_f32_ids_[i]) >= ple_nrows_ || (i && ple_f32_ids_[i] <= ple_f32_ids_[i - 1]))
                fail(std::string("STARLIGHT_FN_PLE_ROWS_F32 ") + pf32 + ": ids must be ascending and inside the table");
        std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_ROWS_F32: %zu rows of the per-layer table replaced from %s\n", ple_f32_ids_.size(), pf32);
    }

    sc_ = std::make_unique<Scratch>();
    auto& s = *sc_;
    const int D = cfg_.D, S = cfg_.stream_elems(), K = cfg_.K;
    auto f = [](std::size_t n) { return DeviceBuffer(n * sizeof(float)); };
    memtrace_e("  ctor: before Scratch");
    s.hc_n = f(std::size_t(kT) * S);
    s.hc_a = f(std::size_t(kT) * cfg_.rank);
    s.hc_g = f(std::size_t(kT) * S);
    s.mixed = f(std::size_t(kT) * D);
    s.inj = f(std::size_t(kT) * cfg_.HC);
    if (const char* hc = std::getenv("STARLIGHT_FN_HC_CHECK")) hc_check_ = hc[0] == '1';
    if (hc_check_) {
        s.chk_mixed = f(D);
        s.chk_inj = f(8);
        s.chk_st = f(std::size_t(6) * 65536);
    }
    const int key = cfg_.ssm_Hk * cfg_.ssm_dk, val = cfg_.ssm_Hv * cfg_.ssm_dv;
    const int conv_c = 2 * key + val;
    s.q8 = DeviceBuffer(std::max({bk::native_q8_1_bytes(D, kT), bk::native_q8_1_bytes(val, kT), bk::native_q8_1_bytes(cfg_.H * cfg_.hd, kT)}));
    s.q8h = DeviceBuffer(bk::native_q8_1_bytes(cfg_.FF, kT));
    s.qkv = f(std::size_t(kT) * conv_c);
    s.qkv_conv = f(std::size_t(kT) * conv_c);
    s.z = f(std::size_t(kT) * val);
    s.ga = f(std::size_t(kT) * cfg_.ssm_Hv);
    s.gb = f(std::size_t(kT) * cfg_.ssm_Hv);
    s.gg = f(std::size_t(kT) * cfg_.ssm_Hv);
    s.gbeta = f(std::size_t(kT) * cfg_.ssm_Hv);
    s.gout = f(std::size_t(kT) * val);
    s.gy = f(std::size_t(kT) * val);
    s.mix_out = f(std::size_t(kT) * D);
    s.qg = f(std::size_t(kT) * cfg_.H * 2 * cfg_.hd);
    s.kk = f(std::size_t(kT) * cfg_.KV * cfg_.hd);
    s.vv = f(std::size_t(kT) * cfg_.KV * cfg_.hd);
    s.q_out = f(std::size_t(kT) * cfg_.H * cfg_.hd);
    s.attn_o = f(std::size_t(kT) * cfg_.H * cfg_.hd);
    s.router_logits = f(std::size_t(kT) * cfg_.NE);
    s.rdone = DeviceBuffer(16 * sizeof(unsigned));
    cuda_ok(cudaMemset(s.rdone.data(), 0, 16 * sizeof(unsigned)), "router counters");
    s.ids = DeviceBuffer(std::size_t(kT) * K * sizeof(std::int32_t));
    s.rw = f(std::size_t(kT) * K);
    s.rows = f(std::size_t(kT) * K * D);
    s.sh_g = f(std::size_t(kT) * cfg_.FF);
    s.sh_u = f(std::size_t(kT) * cfg_.FF);
    s.shared = f(std::size_t(kT) * D);
    s.sgl = f(kT);
    s.moe_out = f(std::size_t(kT) * D);
    if (tp_world_ > 1) {
        cuda_ok(cudaMemset(s.rows.data(), 0, s.rows.size()), "tp: zero the expert rows");
        cuda_ok(cudaMemset(s.shared.data(), 0, s.shared.size()), "tp: zero the shared-expert row");
    }
    const int cap = kT * K;
    s.grp_ptr = DeviceBuffer(std::size_t(cap) * sizeof(unsigned long long));
    s.grp_start = DeviceBuffer(std::size_t(cap + 1) * sizeof(std::int32_t));
    s.n_groups = DeviceBuffer(2 * sizeof(std::int32_t));
    s.ent_dst = DeviceBuffer(std::size_t(cap) * sizeof(std::int32_t));
    s.ent_tok = DeviceBuffer(std::size_t(cap) * sizeof(std::int32_t));
    memtrace_e("  ctor: Scratch before exp_scratch");
    s.exp_scratch = DeviceBuffer(bk::native_expert_scratch_bytes(cap, cfg_.FF));
    memtrace_e("  ctor: Scratch with exp_scratch");
    s.ple_emb = f(std::size_t(kT) * D);
    s.ple_key = f(std::size_t(kT) * S);
    s.ple_key_n = f(std::size_t(kT) * S);
    s.ple_q_n = f(std::size_t(kT) * S);
    s.ple_val = f(std::size_t(kT) * D);
    s.ple_gv = f(std::size_t(kT) * S);
    s.ple_gvn = f(std::size_t(kT) * S);
    s.tok = DeviceBuffer(kT * sizeof(std::int32_t));
    s.fm = f(std::size_t(kT) * D);
    s.ids_h = PinnedArray<std::int32_t>(std::size_t(cap));
    s.rw_h.resize(std::size_t(cap));
    s.grp_ptr_h = PinnedArray<unsigned long long>(std::size_t(cap));
    s.grp_start_h = PinnedArray<std::int32_t>(std::size_t(cap) + 1);
    s.ent_dst_h = PinnedArray<std::int32_t>(std::size_t(cap));
    s.ent_tok_h = PinnedArray<std::int32_t>(std::size_t(cap));
    s.ng_h = PinnedArray<std::int32_t>(2);
    if (table_gather_ && (!s.grp_ptr_h.dp || !s.grp_start_h.dp || !s.ent_dst_h.dp || !s.ent_tok_h.dp || !s.ng_h.dp)) {
        if (table_gather_explicit_)
            fail("STARLIGHT_FN_TABLE_GATHER=1 but the runtime gave no device address for the page-locked group tables (cudaHostGetDevicePointer); unset it to use the five-copy path");
        table_gather_ = false;
        std::fprintf(stderr, "flash_next: the runtime gave no device address for the page-locked group tables (cudaHostGetDevicePointer): the default gather falls back to five async copies\n");
    }
    std::fprintf(stderr, "flash_next: MoE group tables = %s\n",
                 table_gather_ ? "one gather kernel reading the page-locked host tables (default; STARLIGHT_FN_TABLE_GATHER=0 = five async copies)"
                               : "five async copies (STARLIGHT_FN_TABLE_GATHER=0, or no device address for page-locked memory)");
    const bool attn_split_possible = attn_mode_ == 2 || kv_dtype_ != k::kKvF32 || (attn_mode_ == 0 && opt_.max_ctx > attn_split_threshold());
    if (attn_split_possible) {
        if (cfg_.H != 12 * cfg_.KV || cfg_.hd != 256) fail("STARLIGHT_FN_ATTN: the split-KV attention is written for hd 256 and 12 query heads per kv head");
        memtrace_e("  ctor: scratch buffers so far");
        s.attn_ws = DeviceBuffer(k::qsa_split_ws_bytes(cfg_.H, cfg_.hd, opt_.max_ctx));
        memtrace_e("  ctor: + attn_ws");
    }
    std::fprintf(stderr, "flash_next: attention = %s\n",
                 !attn_split_possible ? "dense (STARLIGHT_FN_ATTN=dense, or max-ctx within the auto threshold)"
                 : kv_dtype_ != k::kKvF32 ? "split-KV, GQA-shared, every row (the non-f32 KV cache has no dense reader)"
                 : attn_mode_ == 2    ? "split-KV, GQA-shared, every row (STARLIGHT_FN_ATTN=split)"
                                      : ("auto: dense up to " + std::to_string(attn_split_threshold()) + " keys (" + (attn_split_min_ >= 0 ? "STARLIGHT_FN_ATTN_SPLIT_MIN" : "the measured dense/split crossover")
                                         + "), split-KV (GQA-shared, no key ceiling) above").c_str());
    {
        static const char* const kNames[] = {"f32", "f16", "q8", "q4"};
        const std::size_t rb = k::kv_row_bytes(kv_dtype_, cfg_.hd), sb = k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
        std::fprintf(stderr, "flash_next: kv cache = %s (%zu B per K or V row%s; f32 = %zu B)\n", kNames[kv_dtype_], rb + sb,
                     sb ? ", int8/4-bit values + one fp16 scale per 32" : "", k::kv_row_bytes(k::kKvF32, cfg_.hd));
    }
    s.ple_emb_h = PinnedArray<float>(std::size_t(kT) * D);
#if defined(STARLIGHT_FN_CUDA_CPU_MISS)
    if (const char* cm = std::getenv("STARLIGHT_FN_CPU_MISS"); cm && cm[0] && cm[0] != '0') {
        if (cpumiss::Executor* ex = cpumiss::Executor::instance()) {
            if (D % 4 != 0 || D > 4096 || k::kCpuRowMax != cpumiss::kMaxPairs) fail("STARLIGHT_FN_CPU_MISS: the rows kernel takes D % 4 == 0 and D <= 4096 (cpu_rows.h)");
            cpu_ex_ = ex;
            cpu_miss_ = std::max(1, std::atoi(cm));
            if (const char* cp = std::getenv("STARLIGHT_FN_CPU_MISS_PAIRS")) cpu_miss_cap_ = std::max(1, std::min(cpumiss::kMaxPairs, std::atoi(cp)));
            if (const char* ad = std::getenv("STARLIGHT_FN_CPU_MISS_ADMIT")) cpu_admit_ = std::max(0, std::min(255, std::atoi(ad)));
            if (const char* kp = std::getenv("STARLIGHT_FN_CPU_MISS_KEEP")) cpu_keep_ = std::max(0, std::min(64, std::atoi(kp)));
            if (const char* fr = std::getenv("STARLIGHT_FN_CPU_MISS_FRAC")) cpu_frac_ = std::max(0, std::min(100, std::atoi(fr)));
            if (const char* as = std::getenv("STARLIGHT_FN_CPU_MISS_ASYNC")) cpu_async_ = as[0] != '0';
            if (const char* ch = std::getenv("STARLIGHT_FN_CPU_HINT")) cpu_hint_ = ch[0] != '0';
            if (const char* rn = std::getenv("STARLIGHT_FN_CPU_RING")) cpu_ring_ = std::max(2, std::min(64, std::atoi(rn)));
            cuda_ok(cudaEventCreateWithFlags(&cpu_ev_, cudaEventDisableTiming), "cpu miss event");
            s.cpu_h = PinnedArray<float>(std::size_t(kT) * D);
            s.cpu_y = PinnedArray<float>(std::size_t(cpumiss::kMaxPairs) * D * (cpu_async_ ? std::size_t(cpu_ring_) : std::size_t(1)));
            s.cpu_flag = PinnedArray<unsigned>(std::size_t(cpu_ring_) * 16);
            s.cpu_err = PinnedArray<unsigned>(16);
            if (!s.cpu_y.dp || !s.cpu_flag.dp || !s.cpu_err.dp) fail("STARLIGHT_FN_CPU_MISS: the runtime gave no device address for the page-locked rows / flag buffers");
            std::memset(s.cpu_flag.data(), 0, std::size_t(cpu_ring_) * 16 * sizeof(unsigned));
            std::memset(s.cpu_err.data(), 0, 16 * sizeof(unsigned));
            cpu_layer_ok_.assign(64, std::int8_t(-1));
            cpu_call_ = new cpumiss::Call();
            if (cpu_async_) {
                for (int i = 0; i < cpu_ring_; ++i) {
                    cpu_ring_call_.push_back(new cpumiss::Call());
                    cudaEvent_t e = nullptr;
                    cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cpu ring event");
                    cpu_ring_ev_.push_back(e);
                }
            }
            if (cpu_keep_ > 0 || cpu_frac_ < 100)
                std::fprintf(stderr, "flash_next: STARLIGHT_FN_CPU_MISS: the link keeps the %d largest missed experts of a call and at least %d %% of the rest (STARLIGHT_FN_CPU_MISS_KEEP=%d, _FRAC=%d): the CPU takes at most floor(misses * %d / 100) of the cheapest []\n", cpu_keep_, 100 - cpu_frac_, cpu_keep_, cpu_frac_, cpu_frac_);
            std::fprintf(stderr, "flash_next: STARLIGHT_FN_CPU_MISS=%d: decode / verify layer calls compute missing experts on the CPU (up to %d (expert, token) pairs a call; the rest copies as before; %s; %s) []\n", cpu_miss_, cpu_miss_cap_,
                         cpu_admit_ > 0 ? ("an expert the CPU has computed " + std::to_string(cpu_admit_) + " times takes the copy path on its next miss and is admitted to the cache (STARLIGHT_FN_CPU_MISS_ADMIT)").c_str() : "no admission to the cache",
                         cpu_async_ ? ("the card waits for a flag word the pool stores, ring of " + std::to_string(cpu_ring_) + " calls").c_str() : "the host joins the pool before the combine (STARLIGHT_FN_CPU_MISS_ASYNC=0)");
        } else {
            std::fprintf(stderr, "flash_next: STARLIGHT_FN_CPU_MISS is set but the executor is unavailable: off\n");
        }
    }
#endif

    const int half = cfg_.rd / 2;
    std::vector<float> cs(std::size_t(opt_.max_ctx) * half), sn(std::size_t(opt_.max_ctx) * half);
    for (int p = 0; p < opt_.max_ctx; ++p) {
        for (int j = 0; j < half; ++j) {
            const double inv = 1.0 / std::pow(cfg_.theta, static_cast<double>(2 * j) / static_cast<double>(cfg_.rd));
            const double a = static_cast<double>(p) * inv;
            cs[std::size_t(p) * half + j] = static_cast<float>(std::cos(a));
            sn[std::size_t(p) * half + j] = static_cast<float>(std::sin(a));
        }
    }
    rope_cos_ = DeviceBuffer(cs.size() * sizeof(float));
    rope_sin_ = DeviceBuffer(sn.size() * sizeof(float));
    cuda_ok(cudaMemcpy(rope_cos_.data(), cs.data(), cs.size() * sizeof(float), cudaMemcpyHostToDevice), "rope cos");
    cuda_ok(cudaMemcpy(rope_sin_.data(), sn.data(), sn.size() * sizeof(float), cudaMemcpyHostToDevice), "rope sin");
    if (opt_.vision) {
        rope_cos_h_ = cs;
        rope_sin_h_ = sn;
    }
    memtrace_e("  ctor: + rope tables");
    {
        const char* ab = std::getenv("STARLIGHT_FN_ABLATE");
        const bool off = ab && std::string(ab) == "off";
        std::vector<float> r;
        std::string from;
        if (ab && ab[0] && !off) {
            r.resize(static_cast<std::size_t>(cfg_.D));
            std::FILE* f = std::fopen(ab, "rb");
            if (!f) fail(std::string("STARLIGHT_FN_ABLATE: cannot open ") + ab);
            const std::size_t got = std::fread(r.data(), sizeof(float), r.size(), f);
            char extra = 0;
            const bool more = std::fread(&extra, 1, 1, f) == 1;
            std::fclose(f);
            if (got != r.size() || more) fail(std::string("STARLIGHT_FN_ABLATE: ") + ab + " must hold exactly D=" + std::to_string(cfg_.D) + " float32 values");
            from = ab;
        } else if (!off) {
            if (const artifact::GgufTensorInfo* t = find_weight_tensor(*gguf_, "starlight.ablate_r"); t && t->data) {
                if (t->type_name != "F32" || t->n_elements != static_cast<std::uint64_t>(cfg_.D)) fail("starlight.ablate_r: must be F32 with exactly D=" + std::to_string(cfg_.D) + " elements");
                r.resize(static_cast<std::size_t>(cfg_.D));
                std::memcpy(r.data(), t->data, r.size() * sizeof(float));
                from = "the GGUF tensor starlight.ablate_r";
            }
        }
        if (!r.empty()) {
            double n2 = 0;
            for (float v : r) n2 += double(v) * double(v);
            if (!(std::fabs(n2 - 1.0) < 1e-3)) fail("STARLIGHT_FN_ABLATE: the vector is not unit norm (|r|^2 = " + std::to_string(n2) + ")");
            abl_r_ = DeviceBuffer(r.size() * sizeof(float));
            cuda_ok(cudaMemcpy(abl_r_.data(), r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice), "ablation direction");
            std::fprintf(stderr, "[flash_next] STARLIGHT_FN_ABLATE: writers projected off the direction in %s (D=%d)\n", from.c_str(), cfg_.D);
        }
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        if (r.empty()) {
            const char* ai = std::getenv("STARLIGHT_FN_ABL_ID");
            if (!(ai && ai[0] == '0') && cfg_.D > 0 && cfg_.D % 8 == 0) {
                abl_id_ = DeviceBuffer(std::size_t(cfg_.D) * sizeof(float));
                cuda_ok(cudaMemset(abl_id_.data(), 0, abl_id_.size()), "identity direction");
                std::fprintf(stderr, "flash_next: no ablation direction: the fp16 prefill chain runs with the identity direction (r = 0; STARLIGHT_FN_ABL_ID=0: the chain stays off, as it did)\n");
            }
        }
#endif
    }
    cuda_ok(cudaEventCreateWithFlags(&ids_ev_, FN_HOST_EVENT_FLAGS()), "ids event");
    cuda_ok(cudaStreamCreateWithFlags(&dmd_stream_, cudaStreamNonBlocking), "demand copy stream");
    cuda_ok(cudaEventCreateWithFlags(&dmd_ev_, cudaEventDisableTiming), "demand copy event");

#if defined(STARLIGHT_FN_GFX1100)
    hitmiss_ = true;
    dmd_sep_ = true;
#endif
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    if (const char* ab = std::getenv("STARLIGHT_FN_AB_FUSE")) ab_fuse_ = ab[0] != '0';
    if (ab_fuse_) std::fprintf(stderr, "flash_next: the GDN alpha and beta GEMVs are one launch with all loads issued first (STARLIGHT_FN_AB_FUSE)\n");
#endif
    if (const char* hm = std::getenv("STARLIGHT_FN_HITMISS")) hitmiss_ = hm[0] != '0';
    if (const char* ge = std::getenv("STARLIGHT_FN_GATHER_EARLY")) gather_early_ = ge[0] != '0';
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    dmd_sep_ = true;
#endif
    if (const char* ds = std::getenv("STARLIGHT_FN_DMD_SEP")) dmd_sep_ = ds[0] != '0';
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    win_overlap_ = tp_world_ > 1 ? 2 : 3;
#endif
    if (const char* wo = std::getenv("STARLIGHT_FN_WIN_OVERLAP")) win_overlap_ = std::max(0, std::min(3, std::atoi(wo)));
    if (win_overlap_ > 0) std::fprintf(stderr, "flash_next: verify-window demand copies on the demand stream, level %d (STARLIGHT_FN_WIN_OVERLAP=0 is the old order)\n", win_overlap_);
    if (const char* tv = std::getenv("STARLIGHT_FN_TBL_VAL")) tbl_val_ = tv[0] != '0';
    if (const char* hv = std::getenv("STARLIGHT_FN_HM_VAL")) hm_val_ = hv[0] != '0';
#if defined(FN_SPEC_ALT)
    spec_alt_ = true;
    if (const char* sa = std::getenv("STARLIGHT_FN_SPEC_ALT")) spec_alt_ = sa[0] != '0';
#endif
    if (std::getenv("STARLIGHT_FN_PREDICT_STATS")) {
        ps_ = std::make_unique<PredState>();
        ps_->pmixed = DeviceBuffer(std::size_t(D) * sizeof(float));
        ps_->pinj = DeviceBuffer(std::size_t(cfg_.HC) * sizeof(float));
        ps_->plog = DeviceBuffer(std::size_t(cfg_.NE) * sizeof(float));
        ps_->logits.resize(std::size_t(cfg_.L));
        std::fprintf(stderr, "flash_next: STARLIGHT_FN_PREDICT_STATS on (measurement only; decode T=1 layers 1..L-1)\n");
    }
    memtrace_e("  ctor: end (before reset)");
    reset();
    memtrace_e("  ctor: end (after reset)");
}

std::string Engine::cpu_miss_counters(int rank) const {
    char b[720];
    const double n = double(std::max<std::uint64_t>(1, cpu_lat_n_));
    std::snprintf(b, sizeof b, "cpu_miss%s: %llu layer calls took %llu experts (%llu pairs) off the link; %llu over the pair cap, %llu sent to the copy path by the admission rule, %llu layers without CPU kernels; h D2H wait %.1f ms, join wait %.1f ms, ring stalls %llu; pool latency (us, mean over %llu calls) first task %.1f, SwiGLU done %.1f, rows done %.1f, begin() %.1f",
                  rank >= 0 ? (rank == 0 ? " rank 0" : " rank 1") : "", static_cast<unsigned long long>(cpu_calls_), static_cast<unsigned long long>(cpu_experts_), static_cast<unsigned long long>(cpu_pairs_),
                  static_cast<unsigned long long>(cpu_over_cap_), static_cast<unsigned long long>(cpu_admitted_), static_cast<unsigned long long>(cpu_unsupported_), cpu_d2h_ms_, cpu_wait_ms_,
                  static_cast<unsigned long long>(cpu_slot_stalls_), static_cast<unsigned long long>(cpu_lat_n_), cpu_lat_first_us_ / n, cpu_lat_p1_us_ / n, cpu_lat_done_us_ / n,
                  cpu_calls_ ? cpu_lat_begin_us_ / double(cpu_calls_) : 0.0);
    return std::string(b);
}

std::string Engine::cpu_miss_line() const {
    if (!cpu_miss_) return {};
    const bool split = tp_world_ > 1 && tp_rank_ == 0 && peer_ && peer_->cpu_miss_;
    std::string r = cpu_miss_counters(split ? 0 : -1);
    cpu_line_out_ = true;
    if (split) {
        r += "\n" + peer_->cpu_miss_counters(1);
        peer_->cpu_line_out_ = true;
    }
    return r;
}

Engine::~Engine() {
    (void)cudaSetDevice(opt_.device);
#if defined(STARLIGHT_FN_CUDA_CPU_MISS)
    if (cpu_miss_ && cpu_calls_ > 0 && !cpu_line_out_)
        std::fprintf(stderr, "%s\n", cpu_miss_counters(tp_world_ > 1 ? tp_rank_ : -1).c_str());
    if (cpu_call_) {
        (void)cudaDeviceSynchronize();
        const auto settle = [](cpumiss::Call* c) {
            for (int i = 0; i < 5000 && !c->finished(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        settle(static_cast<cpumiss::Call*>(cpu_call_));
        for (void* c : cpu_ring_call_) settle(static_cast<cpumiss::Call*>(c));
        delete static_cast<cpumiss::Call*>(cpu_call_);
        cpu_call_ = nullptr;
        for (void* c : cpu_ring_call_) delete static_cast<cpumiss::Call*>(c);
        cpu_ring_call_.clear();
        for (cudaEvent_t e : cpu_ring_ev_) (void)cudaEventDestroy(e);
        cpu_ring_ev_.clear();
        if (cpu_ev_) { (void)cudaEventDestroy(cpu_ev_); cpu_ev_ = nullptr; }
    }
#endif
    if (kv_host_bytes_ > 0) (void)cudaDeviceSynchronize();
    tp_.reset();
    try { pipe_stop(false); } catch (...) {}
    pipe_.reset();
    pf_.reset();
    pf_scratch_.reset();
    for (auto& t : ple_pf_threads_) t.join();
    if (pg_) {
        pg_->ple_cur.reset();
        pg_->ple_nxt.reset();
    }
    if (!ple_f32_ids_.empty())
        std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_ROWS_F32: %llu row reads came from the file, %llu from the table\n", static_cast<unsigned long long>(ple_f32_hit_.load()),
                     static_cast<unsigned long long>(ple_f32_miss_.load()));
    if (!ple_rowlog_path_.empty()) {
        std::vector<std::int64_t> v(ple_rowlog_.begin(), ple_rowlog_.end());
        std::sort(v.begin(), v.end());
        if (std::FILE* f = std::fopen(ple_rowlog_path_.c_str(), "wb")) {
            const std::int64_t n = static_cast<std::int64_t>(v.size());
            std::fwrite(&n, sizeof n, 1, f);
            std::fwrite(v.data(), sizeof(std::int64_t), v.size(), f);
            std::fclose(f);
            std::fprintf(stderr, "[flash_next] STARLIGHT_FN_PLE_ROWLOG: %zu distinct per-layer rows written to %s\n", v.size(), ple_rowlog_path_.c_str());
        }
    }
    populate_.reset();
#if defined(STARLIGHT_FN_PREFILL_GEMM)
    if (k15_base_) {
        if (stream_) cudaStreamSynchronize(stream_);
        for (const auto& r : k15_reg_) (void)hipHostUnregister(reinterpret_cast<void*>(r.first));
        k15_reg_.clear();
        ::munmap(const_cast<std::uint8_t*>(k15_base_), k15_size_);
        k15_base_ = nullptr;
    }
#else
    if (k15_base_) {
        if (stream_) cudaStreamSynchronize(stream_);
        ::munmap(const_cast<std::uint8_t*>(k15_base_), k15_size_);
        k15_base_ = nullptr;
    }
#if defined(STARLIGHT_FN_PG_CORE)
    if (pin_) {
        if (stream_) cudaStreamSynchronize(stream_);
        pin_.reset();
    }
#endif
#endif
#if defined(STARLIGHT_FN_PREFILL_GEMM)
    if (embed_pin_) {
        if (stream_) cudaStreamSynchronize(stream_);
        cudaFreeHost(embed_pin_);
        embed_pin_ = nullptr;
    }
#endif
    for (int fd : unpinned_fds_)
        if (fd >= 0) ::close(fd);
    unpinned_fds_.clear();
    if (l2_ev_) { cudaEventDestroy(l2_ev_); l2_ev_ = nullptr; }
    if (route_trace_) std::fclose(route_trace_);
    if (stream_) {
        cudaStreamSynchronize(stream_);
        car_audit_report();
        if (car_on_ && sc_ && sc_->car_stat.data()) {
            unsigned long long st[4] = {0, 0, 0, 0};
            if (cudaMemcpy(st, sc_->car_stat.data(), sizeof st, cudaMemcpyDeviceToHost) == cudaSuccess && st[1] > 0)
                std::fprintf(stderr, "car_stats: %llu router rows, %.2f%% of the chosen expert slots were swapped in (%.3f per row of %d), %.4f of the routing probability per row moved to them\n", st[1],
                             100.0 * double(st[0]) / (double(st[1]) * double(cfg_.K)), double(st[0]) / double(st[1]), cfg_.K, double(st[2]) * 1e-6 / double(st[1]));
        }
        if (hc_check_ && sc_ && !hc_check_tag_.empty()) {
            const std::size_t n = hc_check_tag_.size();
            std::vector<float> st(6 * n);
            if (cudaMemcpy(st.data(), sc_->chk_st.data(), st.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::vector<std::pair<double, std::size_t>> rl2(n), rinf(n), rinj(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const float* p = &st[6 * i];
                    rl2[i] = {std::sqrt(static_cast<double>(p[3]) / std::max(static_cast<double>(p[2]), 1e-30)), i};
                    rinf[i] = {static_cast<double>(p[1]) / std::max(static_cast<double>(p[0]), 1e-30), i};
                    rinj[i] = {static_cast<double>(p[5]) / std::max(static_cast<double>(p[4]), 1e-30), i};
                }
                auto rep = [&](const char* name, std::vector<std::pair<double, std::size_t>>& v) {
                    std::sort(v.begin(), v.end());
                    std::fprintf(stderr, "hc_check %-9s calls %zu  median %.3e  p95 %.3e  p99 %.3e  max %.3e  (worst at layer tags:", name, n, v[n / 2].first, v[(n * 95) / 100].first,
                                 v[(n * 99) / 100].first, v[n - 1].first);
                    for (std::size_t j = 0; j < 5 && j < n; ++j) std::fprintf(stderr, " L%d:%.2e", hc_check_tag_[v[n - 1 - j].second], v[n - 1 - j].first);
                    std::fprintf(stderr, ")\n");
                };
                rep("mixed_l2", rl2);
                rep("mixed_inf", rinf);
                rep("inj_inf", rinj);
            }
        }
        ps_.reset();
        pf_.reset();
        sp_.reset();
        lanes_.clear();
        mtp_.reset();
        ck_.reset();
        ha_.reset();
        xc_of_layer_.clear();
        xcs_.clear();
        if (ids_ev_) cudaEventDestroy(ids_ev_);
        if (dmd_ev_) cudaEventDestroy(dmd_ev_);
        if (dmd_stream_) {
            cudaStreamSynchronize(dmd_stream_);
            cudaStreamDestroy(dmd_stream_);
        }
        layers_.clear();
        states_.clear();
        sc_.reset();
        globals_.reset();
        rope_cos_.reset();
        rope_sin_.reset();
        cudaStreamDestroy(stream_);
    }
}

void Engine::reset() {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    spec_active_ = false;
    kv_host_digest_valid_ = false;
    if (mtp_) mtp_->q_n = 0;
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    dflash_forget();
#endif
    for (auto& [i, st] : states_) {
        if (st->S.data()) cuda_ok(cudaMemsetAsync(st->S.data(), 0, st->S.size(), stream_), "zero S");
        if (st->conv.data()) cuda_ok(cudaMemsetAsync(st->conv.data(), 0, st->conv.size(), stream_), "zero conv");
        if (st->ple_hist.data()) cuda_ok(cudaMemsetAsync(st->ple_hist.data(), 0, st->ple_hist.size(), stream_), "zero ple hist");
        if (st->idx_ring.data()) cuda_ok(cudaMemsetAsync(st->idx_ring.data(), 0, st->idx_ring.size(), stream_), "zero idx ring");
    }
    if (mtp_ && mtp_->st.idx_ring.data()) cuda_ok(cudaMemsetAsync(mtp_->st.idx_ring.data(), 0, mtp_->st.idx_ring.size(), stream_), "zero head idx ring");
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    hist_.assign(static_cast<std::size_t>(cfg_.ple_ngram - 1), cfg_.ple_eos);
    prev_eos_.clear();
    last_eos_ = -1;
    for (std::size_t q = 0; q < hist_.size(); ++q) {
        prev_eos_.push_back(last_eos_);
        last_eos_ = static_cast<std::int64_t>(q);
    }
    kv_tail_drain();
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    kv_tail_rearm(0);
    tp_drain();
    if (peer_ && !sab("pp_reset_nofwd")) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->reset(); }
    if (tp_world_ > 1 && tp_rank_ == 0 && peer_) tp_resync();
    if (verify_reset_ && head_) {
        std::string bad = unzeroed_state();
        if (peer_) {
            tp_quiesce();
            DevScope ds(peer_->opt_.device);
            const std::string pb = peer_->unzeroed_state();
            if (!pb.empty()) bad += std::string(bad.empty() ? "" : "; ") + "tail stage (device " + std::to_string(peer_->opt_.device) + "): " + pb;
        }
        if (bad.empty()) std::fprintf(stderr, "flash_next: reset verify: every state array of every stage reads back zero\n");
        else std::fprintf(stderr, "flash_next: reset verify: NOT ZERO -- %s\n", bad.c_str());
    }
}

std::string Engine::unzeroed_state() const {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    std::vector<unsigned char> host(std::size_t(1) << 20);
    std::string bad;
    auto scan = [&](int layer, const char* what, const DeviceBuffer& b) {
        if (!bad.empty() || !b.data() || b.size() == 0) return;
        for (std::size_t off = 0; off < b.size() && bad.empty(); off += host.size()) {
            const std::size_t n = std::min(host.size(), b.size() - off);
            cuda_ok(cudaMemcpy(host.data(), static_cast<const unsigned char*>(b.data()) + off, n, cudaMemcpyDeviceToHost), "reset verify: read back");
            for (std::size_t i = 0; i < n; ++i)
                if (host[i]) { bad = (layer >= 0 ? "layer " + std::to_string(layer) + " " : std::string("head ")) + what + " byte " + std::to_string(off + i) + " is not zero"; break; }
        }
    };
    for (const auto& [i, st] : states_) {
        scan(i, "S", st->S);
        scan(i, "conv", st->conv);
        scan(i, "ple_hist", st->ple_hist);
        scan(i, "idx_ring", st->idx_ring);
    }
    if (mtp_) scan(-1, "idx_ring", mtp_->st.idx_ring);
    return bad;
}

void Engine::set_tail_prefetch(bool on) {
    tp_quiesce();
    tail_pf_ = on;
    if (peer_) peer_->tail_pf_ = on;
}

void Engine::snap_hist(StateSnapshot& snap) const {
    snap.hist = hist_;
    snap.prev_eos = prev_eos_;
    snap.last_eos = last_eos_;
}

void Engine::snap_layers_issue(StateSnapshot& snap) {
    const auto grab = [&](SnapBytes& dst, const DeviceBuffer& src, const char* what) {
        if (!src.data() || src.size() == 0) return;
        dst.resize(src.size());
        cuda_ok(cudaMemcpyAsync(dst.data(), src.data(), src.size(), cudaMemcpyDeviceToHost, stream_), what);
    };
    for (const auto& [i, st] : states_) {
        StateSnapshot::LayerSnap ls;
        grab(ls.S, st->S, "snap S D2H");
        grab(ls.conv, st->conv, "snap conv D2H");
        grab(ls.ple_hist, st->ple_hist, "snap ple_hist D2H");
        grab(ls.idx_ring, st->idx_ring, "snap idx_ring D2H");
        snap.layers.emplace(i, std::move(ls));
    }
}

void Engine::snap_layers(StateSnapshot& snap) {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    struct Drain {
        cudaStream_t s;
        ~Drain() { (void)cudaStreamSynchronize(s); }
    } drain{stream_};
    snap_layers_issue(snap);
    cuda_ok(cudaStreamSynchronize(stream_), "snap D2H sync");
}

void Engine::snap_head(StateSnapshot& snap) {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    if (mtp_ && mtp_->st.idx_ring.data() && mtp_->st.idx_ring.size() > 0) {
        snap.head_idx_ring.resize(mtp_->st.idx_ring.size());
        cuda_ok(cudaMemcpy(snap.head_idx_ring.data(), mtp_->st.idx_ring.data(), mtp_->st.idx_ring.size(), cudaMemcpyDeviceToHost), "snap head idx_ring D2H");
    }
    if (mtp_ && mtp_->q_n > 0) {
        const std::size_t S = std::size_t(cfg_.stream_elems());
        snap.mtp_q_n = mtp_->q_n;
        snap.mtp_q_pos0 = mtp_->q_pos0;
        std::memcpy(snap.mtp_q_tok, mtp_->q_tok, sizeof(snap.mtp_q_tok));
        snap.mtp_q_rows.resize(std::size_t(mtp_->q_n) * S);
        cuda_ok(cudaMemcpy(snap.mtp_q_rows.data(), mtp_->q_rows.data(), snap.mtp_q_rows.size() * sizeof(float), cudaMemcpyDeviceToHost), "snap mtp queue D2H");
    }
}

Engine::StateSnapshot Engine::save_snapshot() {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    StateSnapshot snap;
    snap_hist(snap);
    StateSnapshot ps;
    {
        struct Drain {
            Engine* e;
            ~Drain() {
                (void)cudaStreamSynchronize(e->stream_);
                if (e->peer_) {
                    DevScope ds(e->peer_->opt_.device);
                    (void)cudaStreamSynchronize(e->peer_->stream_);
                }
            }
        } drain{this};
        snap_layers_issue(snap);
        if (peer_ && !sab("tp_snap_nopeer")) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->snap_layers_issue(ps); }
        cuda_ok(cudaStreamSynchronize(stream_), "snap D2H sync");
        if (peer_) { DevScope ds(peer_->opt_.device); cuda_ok(cudaStreamSynchronize(peer_->stream_), "snap D2H sync (peer)"); }
    }
    snap_head(snap);
#if !defined(__HIP_PLATFORM_AMD__)
    if (tp_world_ > 1 && peer_) {
        static const int check_n = [] { const char* e = std::getenv("STARLIGHT_FN_SNAP_STAGED_CHECK"); return e ? std::max(0, std::atoi(e)) : 0; }();
        static int check_done = 0;
        if (check_n > 0 && check_done < check_n) {
            ++check_done;
            static const bool fault = [] { const char* e = std::getenv("STARLIGHT_FN_SNAP_STAGED_FAULT"); return e && e[0] == '1'; }();
            std::vector<std::uint8_t> ref;
            for (int r = 0; r < 2; ++r) {
                Engine* const e = r == 0 ? this : peer_;
                StateSnapshot& got = r == 0 ? snap : ps;
                DevScope ds(e->opt_.device);
                cuda_ok(cudaStreamSynchronize(e->stream_), "snap check sync");
                std::size_t pieces = 0, total_bytes = 0;
                std::string bad;
                if (fault && r == 0 && !got.layers.empty()) {
                    for (auto& kv : got.layers) {
                        if (!kv.second.S.empty()) { kv.second.S[0] ^= 0x5a; break; }
                    }
                }
                const auto cmp_buf = [&](int lid, const char* fname, const DeviceBuffer& src, const SnapBytes& dst) {
                    if (!bad.empty() || !src.data() || src.size() == 0) return;
                    ++pieces;
                    total_bytes += src.size();
                    if (dst.size() != src.size()) {
                        bad = "layer " + std::to_string(lid) + " " + fname + " size";
                        return;
                    }
                    ref.resize(src.size());
                    cuda_ok(cudaMemcpy(ref.data(), src.data(), src.size(), cudaMemcpyDeviceToHost), "snap check ref D2H");
                    if (std::memcmp(ref.data(), dst.data(), src.size()) != 0) {
                        bad = "layer " + std::to_string(lid) + " " + fname;
                    }
                };
                if (got.layers.size() != e->states_.size()) {
                    bad = "the layer count";
                } else {
                    for (const auto& [lid, st] : e->states_) {
                        const auto it = got.layers.find(lid);
                        if (it == got.layers.end()) { bad = "missing layer " + std::to_string(lid); break; }
                        cmp_buf(lid, "S", st->S, it->second.S);
                        cmp_buf(lid, "conv", st->conv, it->second.conv);
                        cmp_buf(lid, "ple_hist", st->ple_hist, it->second.ple_hist);
                        cmp_buf(lid, "idx_ring", st->idx_ring, it->second.idx_ring);
                        if (!bad.empty()) break;
                    }
                }
                if (bad.empty()) {
                    std::fprintf(stderr, "snapshot-check: rank %d: staged == generic: %zu pieces, %zu bytes identical (check %d of %d)\n",
                                 r, pieces, total_bytes, check_done, check_n);
                } else {
                    std::fprintf(stderr, "snapshot-check: rank %d: MISMATCH in %s (staged against generic)\n", r, bad.c_str());
                    fail("snapshot-check: the staged snapshot differs from the generic one in " + bad);
                }
            }
        }
    }
#endif
    for (auto& kv : ps.layers) snap.layers.emplace(tp_world_ > 1 ? kv.first + kTpSnapKey : kv.first, std::move(kv.second));
    return snap;
}

void Engine::warm_snapshot_pool() {
    std::vector<StateSnapshot> held;
    for (int i = 0; i < 4; ++i) held.push_back(save_snapshot());
}

#if defined(__HIP_PLATFORM_AMD__)
void Engine::prime_hw_queues() {
    if (!start_policy::queue_prime_enabled(std::getenv("STARLIGHT_FN_QUEUE_PRIME"), start_policy::kDesktopGpu)) {
        if (start_policy::kDesktopGpu) std::fprintf(stderr, "flash_next: HW queues: ballast skipped on gfx1100 desktop GPU (>= 1 GiB VRAM kept open; STARLIGHT_FN_QUEUE_PRIME=1 runs it)\n");
        return;
    }
    if (start_policy::kDesktopGpu) std::fprintf(stderr, "flash_next: HW queues: ballast ON by STARLIGHT_FN_QUEUE_PRIME=1 on a desktop GPU: the reserve is held for the priming, a desktop allocation in that moment can fail\n");
    auto n_queues = []() {
        std::error_code ec;
        int n = 0;
        for (const auto& de : std::filesystem::directory_iterator("/sys/class/kfd/kfd/proc/" + std::to_string(static_cast<long>(::getpid())) + "/queues", ec)) { (void)de; ++n; }
        return ec ? -1 : n;
    };
    constexpr std::size_t kLeave = std::size_t(16) << 20;
    constexpr int kStreams = 8;
    std::size_t free0 = 0, total = 0, free_held = 0, free1 = 0;
    cuda_ok(cudaMemGetInfo(&free0, &total), "cudaMemGetInfo (queue prime)");
    const int q0 = n_queues();
    std::vector<void*> ballast;
    std::size_t held = 0;
    cudaStream_t ss[kStreams] = {};
    int made = 0;
    std::string why;
    try {
        for (const std::size_t chunk : {std::size_t(256) << 20, std::size_t(32) << 20, std::size_t(4) << 20, std::size_t(1) << 20}) {
            while (free0 > held + kLeave + chunk) {
                void* p = nullptr;
                if (cudaMalloc(&p, chunk) != cudaSuccess) { cudaGetLastError(); break; }
                ballast.push_back(p);
                held += chunk;
            }
        }
        cuda_ok(cudaMemGetInfo(&free_held, &total), "cudaMemGetInfo (queue prime, ballast held)");
        for (int i = 0; i < kStreams; ++i) {
            cudaEvent_t ev = nullptr;
            cuda_ok(cudaStreamCreateWithFlags(&ss[i], cudaStreamNonBlocking), "queue prime stream");
            ++made;
            cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "queue prime event");
            cuda_ok(cudaEventRecord(ev, ss[i]), "queue prime record");
            const cudaError_t sy = cudaEventSynchronize(ev);
            cudaEventDestroy(ev);
            cuda_ok(sy, "queue prime sync");
        }
    } catch (const std::exception& ex) {
        why = ex.what();
    }
    for (int i = 0; i < made; ++i) cudaStreamDestroy(ss[i]);
    for (void* p : ballast) cudaFree(p);
    cudaGetLastError();
    cudaMemGetInfo(&free1, &total);
    std::fprintf(stderr, "flash_next: HW queues primed: %d -> %d KFD queues, ballast %.0f MiB (free %.1f MiB while held), free %.1f MiB before, %.1f MiB after%s%s\n", q0, n_queues(), double(held) / 1048576.0,
                 double(free_held) / 1048576.0, double(free0) / 1048576.0, double(free1) / 1048576.0, why.empty() ? "" : "; stopped early: ", why.c_str());
}

namespace {
__global__ void __launch_bounds__(64) scratch_prewarm_k(float* sink, int flag) {
    volatile float buf[start_policy::kPrewarmPrivateBytes / 4];
    for (int i = 0; i < start_policy::kPrewarmPrivateBytes / 4; ++i) buf[i] = static_cast<float>(i + static_cast<int>(threadIdx.x));
    float acc = 0.f;
    for (int i = 0; i < start_policy::kPrewarmPrivateBytes / 4; ++i) acc += buf[i];
    if (flag != 0) sink[threadIdx.x] = acc;
}
}

void Engine::prewarm_scratch() {
    if (!start_policy::scratch_prewarm_enabled(std::getenv("STARLIGHT_FN_SCRATCH_PREWARM"), start_policy::kDesktopGpu)) {
        std::fprintf(stderr, "flash_next: scratch pre-grow off (STARLIGHT_FN_SCRATCH_PREWARM)\n");
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    long private_bytes = -1;
    {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&scratch_prewarm_k)) == cudaSuccess) private_bytes = static_cast<long>(fa.localSizeBytes);
        cudaGetLastError();
    }
    if (private_bytes >= 0 && private_bytes <= start_policy::kEngineLargestPrivateBytes)
        std::fprintf(stderr, "flash_next: WARNING scratch pre-grow kernel has only %ld private bytes a thread (the engine's largest kernel has %d): the window will NOT be final\n", private_bytes,
                     start_policy::kEngineLargestPrivateBytes);
    auto one = [&](cudaStream_t s, const char* what) {
        scratch_prewarm_k<<<1, 64, 0, s>>>(nullptr, 0);
        cuda_ok(cudaGetLastError(), "scratch pre-grow launch");
        cuda_ok(cudaStreamSynchronize(s), "scratch pre-grow wait");
        std::fprintf(stderr, "flash_next: scratch pre-grown on the %s stream (%ld private bytes a thread, array %d)\n", what, private_bytes, start_policy::kPrewarmPrivateBytes);
    };
    one(stream_, "compute");
    if (lane_) one(lane_->stream.s, "lane");
    std::fprintf(stderr, "flash_next: scratch pre-grow took %.1f ms (STARLIGHT_FN_SCRATCH_PREWARM=0 switches it off)\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}
#endif

void Engine::restore_snapshot(const StateSnapshot& snap) {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    dflash_forget();
#endif
    hist_ = snap.hist;
    prev_eos_ = snap.prev_eos;
    last_eos_ = snap.last_eos;
    for (const auto& [key, ls] : snap.layers) {
        int i = key;
        if (tp_world_ > 1) {
            if ((key >= kTpSnapKey) != (tp_rank_ == 1)) continue;
            i = key - (tp_rank_ == 1 ? kTpSnapKey : 0);
        }
        auto it = states_.find(i);
        if (it == states_.end()) continue;
        auto& st = *it->second;
        if (!ls.S.empty() && st.S.data()) {
            cuda_ok(cudaMemcpyAsync(st.S.data(), ls.S.data(), ls.S.size(), cudaMemcpyHostToDevice, stream_), "restore S H2D");
        }
        if (!ls.conv.empty() && st.conv.data()) {
            cuda_ok(cudaMemcpyAsync(st.conv.data(), ls.conv.data(), ls.conv.size(), cudaMemcpyHostToDevice, stream_), "restore conv H2D");
        }
        if (!ls.ple_hist.empty() && st.ple_hist.data()) {
            cuda_ok(cudaMemcpyAsync(st.ple_hist.data(), ls.ple_hist.data(), ls.ple_hist.size(), cudaMemcpyHostToDevice, stream_), "restore ple_hist H2D");
        }
        if (!ls.idx_ring.empty() && st.idx_ring.data()) {
            cuda_ok(cudaMemcpyAsync(st.idx_ring.data(), ls.idx_ring.data(), ls.idx_ring.size(), cudaMemcpyHostToDevice, stream_), "restore idx_ring H2D");
        }
    }
    if (!snap.head_idx_ring.empty() && mtp_ && mtp_->st.idx_ring.data() && mtp_->st.idx_ring.size() == snap.head_idx_ring.size())
        cuda_ok(cudaMemcpyAsync(mtp_->st.idx_ring.data(), snap.head_idx_ring.data(), snap.head_idx_ring.size(), cudaMemcpyHostToDevice, stream_), "restore head idx_ring H2D");
    kv_tail_rearm(static_cast<int>(hist_.size()));
    kv_host_digest_valid_ = false;
    if (mtp_ && !std::getenv("STARLIGHT_FN_SNAP_NO_MTPQ")) {
        mtp_->q_n = snap.mtp_q_n;
        mtp_->q_pos0 = snap.mtp_q_pos0;
        std::memcpy(mtp_->q_tok, snap.mtp_q_tok, sizeof(mtp_->q_tok));
        if (snap.mtp_q_n > 0)
            cuda_ok(cudaMemcpyAsync(mtp_->q_rows.data(), snap.mtp_q_rows.data(), snap.mtp_q_rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "restore mtp queue H2D");
    }
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->restore_snapshot(snap); }
}

template <class F>
void Engine::kv_walk(int na, int nb, F&& f) {
    const std::size_t row_bytes = k::kv_row_bytes(kv_dtype_, cfg_.hd), sc_bytes = k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
    const std::size_t rows = static_cast<std::size_t>(opt_.max_ctx), rows_bk = static_cast<std::size_t>(opt_.max_ctx / 4 + 4);
    const std::size_t a = static_cast<std::size_t>(std::max(0, na)), b = static_cast<std::size_t>(std::max(0, nb));
    const std::vector<starlight::HostBackedRange>* const none = nullptr;
    auto add = [&](LayerState& st) {
        for (DeviceBuffer* buf : {&st.kc, &st.vc})
            if (buf->data()) f(buf->as<std::uint8_t>(), row_bytes, cfg_.KV, rows, std::min(a, rows), std::min(b, rows), st.kv_host.empty() ? none : &st.kv_host);
        if (sc_bytes)
            for (DeviceBuffer* buf : {&st.ksc, &st.vsc})
                if (buf->data()) f(buf->as<std::uint8_t>(), sc_bytes, cfg_.KV, rows, std::min(a, rows), std::min(b, rows), none);
        if (st.idx_bk.data())
            f(st.idx_bk.as<std::uint8_t>(), 128 * sizeof(std::uint16_t), 1, rows_bk, std::min((a + 3) / 4 + 1, rows_bk), std::min((b + 3) / 4 + 1, rows_bk), none);
    };
    for (auto& [li, st] : states_)
        if (cfg_.is_qsa(li)) add(*st);
    if (mtp_) add(mtp_->st);
}

std::size_t Engine::kv_stash_bytes(int n) {
    std::size_t total = 0;
    kv_walk(n, n, [&](std::uint8_t*, std::size_t rb, int heads, std::size_t, std::size_t ua, std::size_t, const std::vector<starlight::HostBackedRange>*) { total += static_cast<std::size_t>(heads) * ua * rb; });
    if (peer_ && tp_world_ == 1 && !sab("pp_kv_nofwd")) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        total += peer_->kv_stash_bytes(n);
    }
    return total;
}

template <class P>
static void kv_pieces(const std::vector<starlight::HostBackedRange>& host, int heads, std::size_t head_stride, std::size_t used, std::size_t buffer_pitch, P&& piece) {
    for (int h = 0; h < heads; ++h) {
        const std::size_t lo = static_cast<std::size_t>(h) * head_stride, hi = lo + used;
        for (std::size_t c = lo; c < hi;) {
            std::size_t end = hi;
            bool in_ram = false;
            for (const starlight::HostBackedRange& r : host) {
                if (c >= r.offset && c < r.offset + r.bytes) { in_ram = true; end = std::min(hi, r.offset + r.bytes); break; }
                if (r.offset > c) end = std::min(end, r.offset);
            }
            piece(c, end - c, static_cast<std::size_t>(h) * buffer_pitch + (c - lo), in_ram);
            c = end;
        }
    }
}

void Engine::kv_export(int n, std::uint8_t* dst) {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    std::size_t off = 0;
    kv_walk(n, n, [&](std::uint8_t* base, std::size_t rb, int heads, std::size_t rows, std::size_t ua, std::size_t, const std::vector<starlight::HostBackedRange>* host) {
        if (ua > 0 && !host) cuda_ok(cudaMemcpy2D(dst + off, ua * rb, base, rows * rb, ua * rb, static_cast<std::size_t>(heads), cudaMemcpyDeviceToHost), "kv export D2H");
        else if (ua > 0)
            kv_pieces(*host, heads, rows * rb, ua * rb, ua * rb, [&](std::size_t po, std::size_t len, std::size_t bo, bool in_ram) {
                cuda_ok(cudaMemcpy(dst + off + bo, base + po, len, in_ram ? cudaMemcpyDefault : cudaMemcpyDeviceToHost), "kv export D2H (hosted plane)");
            });
        off += static_cast<std::size_t>(heads) * ua * rb;
    });
    if (peer_ && tp_world_ == 1 && !sab("pp_kv_nofwd")) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        peer_->kv_export(n, dst + off);
    }
}

void Engine::kv_import(int n, int src_n, const std::uint8_t* src) {
    if (n > src_n) fail("kv import: " + std::to_string(n) + " rows asked of an export of " + std::to_string(src_n));
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    dflash_forget();
#endif
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    kv_tail_retire(n);
    const bool skip = sab("stash_nokv");
    std::size_t off = 0, gi = 0;
    kv_walk(n, src_n, [&](std::uint8_t* base, std::size_t rb, int heads, std::size_t rows, std::size_t ua, std::size_t ub, const std::vector<starlight::HostBackedRange>* host) {
        if (ua > 0 && !(skip && gi % 5 == 0)) {
            if (!host) cuda_ok(cudaMemcpy2DAsync(base, rows * rb, src + off, ub * rb, ua * rb, static_cast<std::size_t>(heads), cudaMemcpyHostToDevice, stream_), "kv import H2D");
            else
                kv_pieces(*host, heads, rows * rb, ua * rb, ub * rb, [&](std::size_t po, std::size_t len, std::size_t bo, bool in_ram) {
                    cuda_ok(cudaMemcpyAsync(base + po, src + off + bo, len, in_ram ? cudaMemcpyDefault : cudaMemcpyHostToDevice, stream_), "kv import H2D (hosted plane)");
                });
        }
        off += static_cast<std::size_t>(heads) * ub * rb;
        ++gi;
    });
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    if (peer_ && !sab("pp_kv_nofwd")) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        peer_->kv_import(n, src_n, tp_world_ > 1 ? src : src + off);
    }
}

void Engine::enable_spec_rollback() {
    if (spec_rollback_) return;
    const int S = cfg_.stream_elems();
    const int conv_c = 2 * cfg_.ssm_Hk * cfg_.ssm_dk + cfg_.ssm_Hv * cfg_.ssm_dv;
    std::size_t bytes = 0;
    for (auto& [i, stp] : states_) {
        LayerState& st = *stp;
        if (st.S.data()) {
            st.S_snap = DeviceBuffer(st.S.size());
            st.conv_snap = DeviceBuffer(st.conv.size());
            st.cap_qkv = DeviceBuffer(std::size_t(kT) * conv_c * sizeof(float));
            st.cap_qkv_conv = DeviceBuffer(std::size_t(kT) * conv_c * sizeof(float));
            st.cap_gg = DeviceBuffer(std::size_t(kT) * cfg_.ssm_Hv * sizeof(float));
            st.cap_gbeta = DeviceBuffer(std::size_t(kT) * cfg_.ssm_Hv * sizeof(float));
            bytes += st.S_snap.size() + st.conv_snap.size() + st.cap_qkv.size() + st.cap_qkv_conv.size() + st.cap_gg.size() + st.cap_gbeta.size();
        }
        if (st.ple_hist.data()) {
            st.ple_snap = DeviceBuffer(st.ple_hist.size());
            bytes += st.ple_snap.size();
        }
    }
    (void)S;
#if defined(FN_SPEC_ALT)
    if (spec_alt_) {
        std::vector<unsigned long long> tbl;
        bool ok = true;
        snap_max_ = 0;
        auto add = [&](const DeviceBuffer& dst, const DeviceBuffer& src) {
            const auto a = reinterpret_cast<std::uintptr_t>(dst.data()), b = reinterpret_cast<std::uintptr_t>(src.data());
            if (dst.size() != src.size() || dst.size() % 16 != 0 || a % 16 != 0 || b % 16 != 0) { ok = false; return; }
            tbl.push_back(a);
            tbl.push_back(b);
            tbl.push_back(dst.size());
            snap_max_ = std::max<std::size_t>(snap_max_, dst.size());
        };
        for (auto& [i, stp] : states_) {
            LayerState& st = *stp;
            if (st.S.data()) {
                if (st.S_snap.size() != st.S.size()) ok = false;
                add(st.conv_snap, st.conv);
            }
            if (st.ple_hist.data()) add(st.ple_snap, st.ple_hist);
        }
        if (!ok || tbl.empty()) {
            std::fprintf(stderr, "flash_next: STARLIGHT_FN_SPEC_ALT: a snapshot buffer is not 16-byte sized/aligned -- using the copy path\n");
            spec_alt_ = false;
        } else {
            snap_n_ = static_cast<int>(tbl.size() / 3);
            snap_tbl_ = DeviceBuffer(tbl.size() * sizeof(unsigned long long));
            cuda_ok(cudaMemcpy(snap_tbl_.data(), tbl.data(), tbl.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "snapshot table");
            std::fprintf(stderr, "flash_next: speculative windows: alternate GDN state buffers (no per-window state copy), %d conv / PLE snapshot copies in one launch\n", snap_n_);
            if (const char* rb = std::getenv("STARLIGHT_FN_REPLAY_BATCH"); !(rb && rb[0] == '0')) {
                std::vector<unsigned long long> ta, tb, tc;
                auto A = [](const DeviceBuffer& b) { return static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(b.data())); };
                for (auto& [i, stp] : states_) {
                    LayerState& st = *stp;
                    if (!st.S.data()) continue;
                    ta.insert(ta.end(), {A(st.S), A(st.S_snap), A(st.cap_qkv_conv), A(st.cap_gg), A(st.cap_gbeta)});
                    tb.insert(tb.end(), {A(st.S_snap), A(st.S), A(st.cap_qkv_conv), A(st.cap_gg), A(st.cap_gbeta)});
                    tc.insert(tc.end(), {A(st.conv_snap), A(st.cap_qkv), A(st.conv)});
                }
                if (!ta.empty()) {
                    replay_n_ = static_cast<int>(ta.size() / 5);
                    replay_tbl_[0] = DeviceBuffer(ta.size() * sizeof(unsigned long long));
                    replay_tbl_[1] = DeviceBuffer(tb.size() * sizeof(unsigned long long));
                    conv_tbl_ = DeviceBuffer(tc.size() * sizeof(unsigned long long));
                    cuda_ok(cudaMemcpy(replay_tbl_[0].data(), ta.data(), ta.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "replay table 0");
                    cuda_ok(cudaMemcpy(replay_tbl_[1].data(), tb.data(), tb.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "replay table 1");
                    cuda_ok(cudaMemcpy(conv_tbl_.data(), tc.data(), tc.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "conv replay table");
                    spec_par_ = 0;
                    replay_batch_ = true;
                    std::fprintf(stderr, "flash_next: speculative windows: partial-accept replay of %d recurrent layers in one launch (STARLIGHT_FN_REPLAY_BATCH=0: one per layer)\n", replay_n_);
                }
            }
        }
    }
#endif
    spec_rollback_ = true;
    std::fprintf(stderr, "flash_next: speculative rollback buffers = %.1f MiB (device-side window snapshots + recurrence captures)%s\n", double(bytes) / (1024.0 * 1024.0), lb_ > 0 ? " [pipeline tail stage]" : "");
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->enable_spec_rollback(); }
}

void Engine::spec_swap_states() {
    for (auto& [i, stp] : states_) {
        LayerState& st = *stp;
        if (st.S.data()) std::swap(st.S, st.S_snap);
    }
    spec_par_ ^= 1;
}

void Engine::spec_begin(int T) {
    if (!spec_rollback_) fail("spec_begin: enable_spec_rollback() was not called before the layers were sized");
    if (T < 1 || T > kT) fail("spec_begin: T must be 1.." + std::to_string(kT));
#if defined(FN_SPEC_ALT)
    if (spec_alt_) {
        if (spec_active_) spec_swap_states();
        k::copy_batch(snap_tbl_.as<unsigned long long>(), snap_n_, snap_max_, stream_);
    } else
#endif
    for (auto& [i, stp] : states_) {
        LayerState& st = *stp;
        if (st.S.data()) {
            cuda_ok(cudaMemcpyAsync(st.S_snap.data(), st.S.data(), st.S.size(), cudaMemcpyDeviceToDevice, stream_), "spec snap S");
            cuda_ok(cudaMemcpyAsync(st.conv_snap.data(), st.conv.data(), st.conv.size(), cudaMemcpyDeviceToDevice, stream_), "spec snap conv");
        }
        if (st.ple_hist.data()) cuda_ok(cudaMemcpyAsync(st.ple_snap.data(), st.ple_hist.data(), st.ple_hist.size(), cudaMemcpyDeviceToDevice, stream_), "spec snap ple");
    }
    spec_T_ = T;
    spec_hist_n_ = hist_.size();
    spec_active_ = true;
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->spec_begin(T); }
}

void Engine::spec_commit(int m) {
    if (!spec_active_) fail("spec_commit without spec_begin");
    if (m < 0 || m >= spec_T_) fail("spec_commit: m out of the window");
    const int Tm = m + 1;
    spec_active_ = false;
    if (peer_ && !sab("pp_spec_nofwd")) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->spec_commit(m); }
    if (Tm == spec_T_) {
#if defined(FN_SPEC_ALT)
        if (spec_alt_) spec_swap_states();
#endif
        return;
    }
    auto& s = *sc_;
    const int S = cfg_.stream_elems();
    const int conv_c = 2 * cfg_.ssm_Hk * cfg_.ssm_dk + cfg_.ssm_Hv * cfg_.ssm_dv;
    bool batched = false;
#if defined(FN_SPEC_ALT)
    if (spec_alt_ && replay_batch_) {
        k::gdn_step_io_batch(replay_tbl_[spec_par_].as<unsigned long long>(), replay_n_, Tm, cfg_.ssm_Hk, cfg_.ssm_Hv, !sab("gdn_interleave"), stream_);
        k::hist_replay_batch(conv_tbl_.as<unsigned long long>(), replay_n_, Tm, conv_c, cfg_.ssm_K - 1, stream_);
        batched = true;
    }
#endif
    for (auto& [i, stp] : states_) {
        LayerState& st = *stp;
        if (st.S.data() && !batched) {
#if defined(FN_SPEC_ALT)
            if (spec_alt_)
                k::gdn_step_io(st.S.as<float>(), st.S_snap.as<float>(), st.cap_qkv_conv.as<float>(), st.cap_gg.as<float>(), st.cap_gbeta.as<float>(), s.gout.as<float>(), Tm, cfg_.ssm_Hk, cfg_.ssm_Hv, !sab("gdn_interleave"), stream_);
            else
#endif
            {
                cuda_ok(cudaMemcpyAsync(st.S.data(), st.S_snap.data(), st.S.size(), cudaMemcpyDeviceToDevice, stream_), "spec restore S");
                k::gdn_step(st.S.as<float>(), st.cap_qkv_conv.as<float>(), st.cap_gg.as<float>(), st.cap_gbeta.as<float>(), s.gout.as<float>(), Tm, cfg_.ssm_Hk, cfg_.ssm_Hv, !sab("gdn_interleave"), stream_);
            }
            k::hist_replay(st.conv_snap.as<float>(), st.cap_qkv.as<float>(), st.conv.as<float>(), Tm, conv_c, cfg_.ssm_K - 1, stream_);
        }
        if (st.ple_hist.data()) k::hist_replay(st.ple_snap.as<float>(), s.ple_gvn.as<float>(), st.ple_hist.as<float>(), Tm, S, cfg_.ple_ngram * (cfg_.ple_conv_k - 1), stream_);
    }
#if defined(FN_SPEC_ALT)
    if (spec_alt_) spec_swap_states();
#endif
    const std::size_t keep = spec_hist_n_ + static_cast<std::size_t>(Tm);
    hist_.resize(keep);
    prev_eos_.resize(keep);
    last_eos_ = -1;
    for (std::size_t q = keep; q-- > 0;)
        if (hist_[q] == cfg_.ple_eos) { last_eos_ = static_cast<std::int64_t>(q); break; }
}

void Engine::pp_require_owned(int i, const char* what) const {
    if (i < lb_ || i >= le_)
        fail(std::string(what) + ": layer " + std::to_string(i) + " is outside this engine's range [" + std::to_string(lb_) + ", " + std::to_string(le_) + ") -- a pipeline stage touched a layer it does not own");
}

LayerWeights& Engine::acquire(int i) {
    pp_require_owned(i, "acquire");
    auto it = layers_.find(i);
    if (it == layers_.end()) {
        {
            TpShard shard{tp_rank_, tp_world_};
            if (const char* e = std::getenv("STARLIGHT_FN_TP_SHARED")) shard.shared_split = e[0] == 's';
            {
                const char* e = std::getenv("STARLIGHT_FN_TP_ATTN_SHARD");
                shard.attn_shard = tp_world_ == 2 && !(e && e[0] == '0');
                tp_attn_shard_ = shard.attn_shard;
                static std::atomic<unsigned> said{0};
                if (tp_world_ == 2 && !(said.fetch_or(1u << (tp_rank_ & 7)) & (1u << (tp_rank_ & 7))))
                    std::fprintf(stderr, "flash_next: tensor split: QSA prefill head sharding %s on rank %d (STARLIGHT_FN_TP_ATTN_SHARD)\n", shard.attn_shard ? "ON: this rank attends over its 12 query heads and kv head in the batched prefill" : "OFF: the replicated attention", tp_rank_);
            }
            it = layers_.emplace(i, load_layer(*gguf_, cfg_full_, i, tp_world_ > 1 ? &shard : nullptr)).first;
        }
        open_k15();
        attach_k15(*it->second, i);
        cuda_ok(cudaDeviceSynchronize(), "weights landed");
    }
    return *it->second;
}

void Engine::release_layer(int i) {
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    layers_.erase(i);
}

std::size_t Engine::layer_weight_bytes(int i) { return acquire(i).bytes; }

void Engine::preload_dense() {
    open_k15();
    plan_pin();
    start_populate_experts();
    for (int i = lb_; i < le_; ++i) {
        acquire(i);
        state(i);
        if (i == 0 || i == 3 || i == 4) memtrace_e(("  layer " + std::to_string(i) + " acquired + state").c_str());
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (!opt_.loop_adapter_path.empty()) {
        TpShard shard{tp_rank_, tp_world_};
        if (const char* e = std::getenv("STARLIGHT_FN_TP_SHARED")) shard.shared_split = e[0] == 's';
        shard.attn_shard = tp_attn_shard_;
        loop_adapter_ = std::make_unique<LoopAdapter>();
        loop_adapter_->load(opt_.loop_adapter_path, cfg_full_, tp_world_ > 1 ? &shard : nullptr);
        if (loop_cd_omega_ != 0.f) loop_adapter_->ensure_scratch(loop_adapter_->scratch_cap_T(), true);
        for (int p = 1; p < loop_passes_; ++p) {
            for (int l = loop_adapter_->core_start(); l < loop_adapter_->core_end(); ++l) {
                if (l >= lb_ && l < le_) state_pass(l, p);
            }
        }
        std::fprintf(stderr, "flash_next: loop adapter loaded (%s): T=%d passes (core [%d,%d), coda %d, cd_omega=%.3f, weights=%.1f MiB, scratch=%.1f MiB)\n",
                     opt_.loop_adapter_path.c_str(), loop_passes_, loop_adapter_->core_start(), loop_adapter_->core_end(),
                     loop_adapter_->config().coda_lora_layers, loop_cd_omega_,
                     loop_adapter_->weight_bytes() / (1024.0 * 1024.0), loop_adapter_->scratch_bytes() / (1024.0 * 1024.0));
    }
#endif
    memtrace_e("  all layers acquired + states");
#if defined(STARLIGHT_FN_QSA_INDEX)
    {
        int n_idx = 0;
        for (const auto& kv : states_) n_idx += kv.second->idx_bk.data() != nullptr;
        if (n_idx > 0 && sc_->attn_ws.data() != nullptr) {
            const std::size_t need = qidx::scratch_bytes(1024, 128, opt_.max_ctx);
            sc_->idx_mem = DeviceBuffer(need);
            qidx::scratch_init(sc_->idx, sc_->idx_mem.data(), 1024, 128, opt_.max_ctx, reinterpret_cast<void*>(stream_));
            if (mtp_ && qsa_index_ && mtp_qsa_ && kv_dtype_ != k::kKvF32 && mtp_->w->layer->idx_qk.d && mtp_->st.idx_bk.data() == nullptr) idx_alloc(mtp_->st);
            std::fprintf(stderr, "flash_next: QSA indexer = on, %d layers (MTP head: %s): per layer 4-token block keys (%.1f MiB) and a 16-row raw-key ring; from %d visible keys a query attends to its top %d blocks + the tail "
                         "(gathered split-KV attention, <= %d keys), scratch %.1f MiB; STARLIGHT_FN_QSA_INDEX=0 = dense attention\n",
                         n_idx, !mtp_ ? "not loaded" : mtp_->st.idx_bk.data() ? "yes" : "NO (dense)", double(std::size_t(opt_.max_ctx / 4 + 4) * 256) / (1024.0 * 1024.0), qidx::kBound + 1, qidx::kTopk, k::kSelKeysMax,
                         double(need) / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "flash_next: QSA indexer = off (%s)\n", !qsa_index_ ? "STARLIGHT_FN_QSA_INDEX=0" : kv_dtype_ == k::kKvF32 ? "the f32 KV cache has no gathered reader" : "the file has no indexer weights");
        }
    }
#endif
    std::fprintf(stderr, "flash_next: kv cache allocated = %.1f MiB (max_ctx %d)\n", double(kv_bytes_) / (1024.0 * 1024.0), opt_.max_ctx);
    if (kv_host_bytes_ > 0) {
        const std::size_t gran = starlight::HostTierBacking::granularity(), rb = k::kv_row_bytes(kv_dtype_, cfg_.hd);
        std::fprintf(stderr, "flash_next: kv host tier: %.1f MiB of K/V data in %d planes live in pinned system RAM (rows from %d up of every KV head, in whole %zu MiB granules = %zu rows); the first rows, the scales and the indexer's block keys stay on the card\n",
                     double(kv_host_bytes_) / (1024.0 * 1024.0), kv_host_planes_, opt_.kv_host_from, gran >> 20, gran / rb);
        std::fprintf(stderr, "flash_next: kv host integrity gate: 4x64 B sampled per hosted range across written rows, synced before decode (checked on the first decode window after each prefill and every 16th thereafter)\n");
    } else if (opt_.kv_host_from > 0) {
        std::fprintf(stderr, "flash_next: kv host tier: asked for rows from %d up, but max_ctx %d leaves no whole granule above them: every row stays on the card\n", opt_.kv_host_from, opt_.max_ctx);
    }
    if (const char* eb = std::getenv("STARLIGHT_FN_EAGER_BLOBS"); eb && eb[0] == '1') {
        std::size_t mx = 0;
        for (int i = lb_; i < le_; ++i) mx = std::max(mx, acquire(i).expert_layout.bytes);
        ensure_blob_capacity(mx);
    }
    cuda_ok(cudaDeviceSynchronize(), "preload");
    finish_pin();
    for (int i = lb_; i < le_; ++i)
        if (const auto it = layers_.find(i); it != layers_.end()) attach_k15(*it->second, i);
    register_experts_zerocopy();
    init_cgroup_trim();
#if defined(STARLIGHT_FN_CUDA_TQDEC)
    if (mtp_auto_ && !std::getenv("STARLIGHT_FN_PF_WINDOW") && gyro_tq_layers(layers_)) {
        pf_window_ = false;
        if (peer_) peer_->pf_window_ = false;
        std::fprintf(stderr, "flash_next: verify windows: layer-ahead prediction OFF for this Gyro file (STARLIGHT_FN_PF_WINDOW=1 = on)\n");
    }
#endif
    if (peer_) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        if (tp_world_ > 1 && !sab("tp_tier_per_rank")) {
            peer_->pin_ = pin_;
            peer_->pin_tried_ = true;
        }
        peer_->preload_dense();
    }
}

std::size_t engine_abi_sizeof() noexcept { return sizeof(Engine); }
std::size_t engine_options_abi_sizeof() noexcept { return sizeof(EngineOptions); }

Engine::LaneSlot::LaneSlot() = default;
Engine::LaneSlot::~LaneSlot() = default;
Engine::LaneSlot::LaneSlot(LaneSlot&&) noexcept = default;
Engine::LaneSlot& Engine::LaneSlot::operator=(LaneSlot&&) noexcept = default;

void Engine::init_lanes(int n_lanes) {
    if (n_lanes <= 1) {
        num_lanes_ = 1;
        cur_lane_ = 0;
        lanes_.clear();
        if (peer_) {
            tp_quiesce();
            DevScope ds(peer_->opt_.device);
            peer_->init_lanes(n_lanes);
        }
        return;
    }
    num_lanes_ = n_lanes;
    cur_lane_ = 0;
    lanes_.clear();
    lanes_.resize(static_cast<std::size_t>(n_lanes));
    const std::size_t kv_before = kv_bytes_;

    for (int l = 1; l < n_lanes; ++l) {
        LaneSlot& slot = lanes_[static_cast<std::size_t>(l)];
        slot.hist = hist_;
        slot.prev_eos = prev_eos_;
        slot.last_eos = last_eos_;

        for (const auto& [i, st0] : states_) {
            auto st = std::make_unique<LayerState>();
            if (cfg_.is_qsa(i)) {
                const std::size_t rows = std::size_t(cfg_.KV) * opt_.max_ctx;
                const std::size_t n = rows * k::kv_row_bytes(kv_dtype_, cfg_.hd);
                const std::size_t ns = rows * k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
                kv_data_alloc(*st, n);
                if (ns) {
                    st->ksc = DeviceBuffer(ns);
                    st->vsc = DeviceBuffer(ns);
                    kv_bytes_ += 2 * ns;
                }
#if defined(STARLIGHT_FN_QSA_INDEX)
                if (st0->idx_bk.data()) idx_alloc(*st);
#endif
            } else {
                st->S = DeviceBuffer(st0->S.size());
                st->conv = DeviceBuffer(st0->conv.size());
                cuda_ok(cudaMemset(st->S.data(), 0, st->S.size()), "lane zero S");
                cuda_ok(cudaMemset(st->conv.data(), 0, st->conv.size()), "lane zero conv");
                if (st0->S_snap.data()) {
                    st->S_snap = DeviceBuffer(st0->S_snap.size());
                    st->conv_snap = DeviceBuffer(st0->conv_snap.size());
                    st->cap_qkv = DeviceBuffer(st0->cap_qkv.size());
                    st->cap_qkv_conv = DeviceBuffer(st0->cap_qkv_conv.size());
                    st->cap_gg = DeviceBuffer(st0->cap_gg.size());
                    st->cap_gbeta = DeviceBuffer(st0->cap_gbeta.size());
                }
            }
            if (st0->ple_hist.data()) {
                st->ple_hist = DeviceBuffer(st0->ple_hist.size());
                cuda_ok(cudaMemset(st->ple_hist.data(), 0, st->ple_hist.size()), "lane zero ple hist");
                if (st0->ple_snap.data()) st->ple_snap = DeviceBuffer(st0->ple_snap.size());
            }
            slot.states.emplace(i, std::move(st));
        }

#if defined(FN_SPEC_ALT)
        if (spec_rollback_ && spec_alt_) {
            std::vector<unsigned long long> tbl;
            auto add = [&](const DeviceBuffer& dst, const DeviceBuffer& src) {
                tbl.push_back(static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(dst.data())));
                tbl.push_back(static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(src.data())));
                tbl.push_back(dst.size());
            };
            for (const auto& [i, stp] : slot.states) {
                const LayerState& st = *stp;
                if (st.S.data()) add(st.conv_snap, st.conv);
                if (st.ple_hist.data()) add(st.ple_snap, st.ple_hist);
            }
            if (!tbl.empty()) {
                slot.snap_tbl = DeviceBuffer(tbl.size() * sizeof(unsigned long long));
                cuda_ok(cudaMemcpy(slot.snap_tbl.data(), tbl.data(), tbl.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "lane snapshot table");
            }
            if (replay_batch_) {
                std::vector<unsigned long long> ta, tb, tc;
                auto A = [](const DeviceBuffer& b) { return static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(b.data())); };
                for (const auto& [i, stp] : slot.states) {
                    const LayerState& st = *stp;
                    if (!st.S.data()) continue;
                    ta.insert(ta.end(), {A(st.S), A(st.S_snap), A(st.cap_qkv_conv), A(st.cap_gg), A(st.cap_gbeta)});
                    tb.insert(tb.end(), {A(st.S_snap), A(st.S), A(st.cap_qkv_conv), A(st.cap_gg), A(st.cap_gbeta)});
                    tc.insert(tc.end(), {A(st.conv_snap), A(st.cap_qkv), A(st.conv)});
                }
                if (!ta.empty()) {
                    slot.replay_tbl[0] = DeviceBuffer(ta.size() * sizeof(unsigned long long));
                    slot.replay_tbl[1] = DeviceBuffer(tb.size() * sizeof(unsigned long long));
                    slot.conv_tbl = DeviceBuffer(tc.size() * sizeof(unsigned long long));
                    cuda_ok(cudaMemcpy(slot.replay_tbl[0].data(), ta.data(), ta.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "lane replay table 0");
                    cuda_ok(cudaMemcpy(slot.replay_tbl[1].data(), tb.data(), tb.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "lane replay table 1");
                    cuda_ok(cudaMemcpy(slot.conv_tbl.data(), tc.data(), tc.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "lane conv replay table");
                }
            }
        }
#endif

        if (mtp_) {
            auto mst = std::make_unique<LayerState>();
            if (mtp_->st.kc.data()) {
                mst->kc = DeviceBuffer(mtp_->st.kc.size());
                mst->vc = DeviceBuffer(mtp_->st.vc.size());
                kv_bytes_ += mst->kc.size() + mst->vc.size();
            }
            if (mtp_->st.ksc.data()) {
                mst->ksc = DeviceBuffer(mtp_->st.ksc.size());
                mst->vsc = DeviceBuffer(mtp_->st.vsc.size());
                kv_bytes_ += mst->ksc.size() + mst->vsc.size();
            }
            if (mtp_->st.idx_bk.data()) {
                mst->idx_bk = DeviceBuffer(mtp_->st.idx_bk.size());
                kv_bytes_ += mst->idx_bk.size();
            }
            if (mtp_->st.idx_ring.data()) {
                mst->idx_ring = DeviceBuffer(mtp_->st.idx_ring.size());
                cuda_ok(cudaMemset(mst->idx_ring.data(), 0, mst->idx_ring.size()), "lane zero mtp idx ring");
                kv_bytes_ += mst->idx_ring.size();
            }
            slot.mtp_st = std::move(mst);
            if (mtp_->q_rows.data()) {
                slot.mtp_q_rows = DeviceBuffer(mtp_->q_rows.size());
            }
        }
    }
    std::fprintf(stderr, "flash_next: initialized %d on-card chat lanes (+%.2f GiB KV/state)\n",
                 num_lanes_, double(kv_bytes_ - kv_before) / 1073741824.0);
    if (peer_) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        peer_->init_lanes(n_lanes);
    }
}


void Engine::select_lane(int lane) {
    if (lane == cur_lane_ || lane < 0 || lane >= num_lanes_ || lanes_.empty()) return;
    if (sab("lane_noswap")) return;
    if (peer_) tp_quiesce();
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    dflash_forget();
#endif
    auto swap_with = [&](int idx) {
        LaneSlot& s = lanes_[static_cast<std::size_t>(idx)];
        std::swap(states_, s.states);
        std::swap(snap_tbl_, s.snap_tbl);
        std::swap(replay_tbl_[0], s.replay_tbl[0]);
        std::swap(replay_tbl_[1], s.replay_tbl[1]);
        std::swap(conv_tbl_, s.conv_tbl);
        std::swap(spec_par_, s.spec_par);
        std::swap(hist_, s.hist);
        std::swap(prev_eos_, s.prev_eos);
        std::swap(last_eos_, s.last_eos);
        std::swap(kvt_, s.kvt);
        std::swap(kvt_next_, s.kvt_next);
        std::swap(kv_host_digest_, s.kv_host_digest);
        std::swap(kv_host_digest_valid_, s.kv_host_digest_valid);
        std::swap(kv_host_digest_pos_, s.kv_host_digest_pos);
        std::swap(img_spans_, s.img_spans);
        std::swap(img_gen_, s.img_gen);
        std::swap(img_first_, s.img_first);
        std::swap(img_last_end_, s.img_last_end);
        std::swap(img_delta_, s.img_delta);
        std::swap(img_cos_, s.img_cos);
        std::swap(img_sin_, s.img_sin);
        if (mtp_) {
            if (!s.mtp_st) s.mtp_st = std::make_unique<LayerState>();
            std::swap(mtp_->st, *s.mtp_st);
            std::swap(mtp_->q_rows, s.mtp_q_rows);
            std::swap(mtp_->q_n, s.mtp_q_n);
            std::swap(mtp_->q_pos0, s.mtp_q_pos0);
            for (int k = 0; k < 8; ++k) std::swap(mtp_->q_tok[k], s.mtp_q_tok[k]);
        }
    };
    swap_with(cur_lane_);
    swap_with(lane);
    cur_lane_ = lane;
    if (peer_ && !sab("tp2_lane_nopeer")) {
        DevScope ds(peer_->opt_.device);
        peer_->select_lane(lane);
        if (peer_->cur_lane_ != cur_lane_) {
            throw std::runtime_error("flash_next: peer lane drift after select_lane (expected " +
                                     std::to_string(cur_lane_) + ", got " + std::to_string(peer_->cur_lane_) + ")");
        }
    }
}

void Engine::register_embed_host() {
#if defined(STARLIGHT_FN_PREFILL_GEMM) || defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    if (!globals_) return;
    auto& g = *globals_;
    if (!g.embed_host || g.embed.d) return;
    const std::size_t n = g.embed_info->nbytes;
    void* p = nullptr;
    if (cudaHostAlloc(&p, n, cudaHostAllocPortable) == cudaSuccess) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess) {
            std::memcpy(p, g.embed_info->data, n);
            embed_pin_ = p;
            g.embed.d = d;
            std::fprintf(stderr, "flash_next: token embedding (%.1f MiB) stays on the host (page-locked, read in place by the GPU; STARLIGHT_FN_EMBED_HOST=0: uploaded to VRAM)\n", double(n) / 1048576.0);
            return;
        }
        cudaFreeHost(p);
    }
    (void)cudaGetLastError();
    std::fprintf(stderr, "flash_next: token embedding: no page-locked host copy (%s): uploading it to VRAM\n", cudaGetErrorString(cudaGetLastError()));
    DeviceBuffer b(n);
    cuda_ok(cudaMemcpy(b.data(), g.embed_info->data, n, cudaMemcpyHostToDevice), "embedding upload");
    g.embed.d = b.data();
    g.bytes += n;
    g.bufs.push_back(std::move(b));
    g.embed_host = false;
#endif
}

void Engine::open_k15() {
#if defined(STARLIGHT_FN_MOE_WMMA) || !defined(STARLIGHT_FN_DENSE_DECODE)
    if (k15_tried_) return;
    k15_tried_ = true;
    const char* off = std::getenv("STARLIGHT_FN_K15");
    if (off && off[0] == '0') return;
    std::string path = opt_.k15_file;
    if (const char* f = std::getenv("STARLIGHT_FN_K15_FILE")) path = f;
    if (path.empty()) return;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno != ENOENT) std::fprintf(stderr, "flash_next: K15 sidecar %s: %s -- the three-slab expert path stays\n", path.c_str(), std::strerror(errno));
        return;
    }
    auto bad = [&](const std::string& why) {
        std::fprintf(stderr, "flash_next: K15 sidecar %s ignored (%s): the three-slab expert path stays\n", path.c_str(), why.c_str());
        ::close(fd);
    };
    struct stat sb;
    if (::fstat(fd, &sb) != 0 || static_cast<std::size_t>(sb.st_size) < k15::kHeaderBytes) return bad("not a K15 file (too small)");
    auto hdr = std::make_unique<k15::Header>();
    if (::pread(fd, hdr.get(), sizeof(k15::Header), 0) != static_cast<ssize_t>(sizeof(k15::Header))) return bad("header read failed");
    if (std::memcmp(hdr->magic, k15::kMagic, 8) != 0 || hdr->version != k15::kVersion) return bad("bad magic / version");
    if (hdr->n_expert != static_cast<std::uint32_t>(cfg_.NE)) return bad("expert count " + std::to_string(hdr->n_expert) + " != " + std::to_string(cfg_.NE));
    if (hdr->n_layers == 0 || hdr->n_layers > static_cast<std::uint32_t>(k15::kMaxLayers)) return bad("layer count");
    if (hdr->file_bytes != static_cast<std::uint64_t>(sb.st_size)) return bad("size differs from its header (half-written?)");
    std::uint64_t fp = k15::mix_model(0xcbf29ce484222325ULL, *gguf_);
    std::map<int, std::pair<std::uint64_t, std::uint64_t>> offs;
    for (std::uint32_t i = 0; i < hdr->n_layers; ++i) {
        const k15::Entry& en = hdr->entries[i];
        const std::string nm = "blk." + std::to_string(en.layer) + ".";
        const artifact::GgufTensorInfo* sl[3] = {find_weight_tensor(*gguf_, nm + "ffn_gate_exps.weight"), find_weight_tensor(*gguf_, nm + "ffn_up_exps.weight"),
                                                 find_weight_tensor(*gguf_, nm + "ffn_down_exps.weight")};
        if (!sl[0] || !sl[1] || !sl[2] || !sl[0]->data || !sl[1]->data || !sl[2]->data) return bad("layer " + std::to_string(en.layer) + ": a slab is missing in the model");
        const std::uint64_t NE = static_cast<std::uint64_t>(cfg_.NE);
        if (sl[0]->nbytes / NE != en.gate_b || sl[1]->nbytes / NE != en.up_b || sl[2]->nbytes / NE != en.down_b || en.rec_bytes != en.gate_b + en.up_b + en.down_b)
            return bad("layer " + std::to_string(en.layer) + ": slab sizes differ from the model's");
        if (en.offset % k15::kAlign != 0 || en.offset + en.rec_bytes * NE > static_cast<std::uint64_t>(sb.st_size)) return bad("layer " + std::to_string(en.layer) + ": data outside the file");
        fp = k15::mix_layer(fp, sl);
        offs[static_cast<int>(en.layer)] = {en.offset, en.rec_bytes};
    }
    if (fp != hdr->fingerprint) return bad("fingerprint differs: it was packed from another artifact");
    void* m = ::mmap(nullptr, static_cast<std::size_t>(sb.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "flash_next: K15 sidecar %s: mmap failed (%s): the three-slab expert path stays\n", path.c_str(), std::strerror(errno));
        return;
    }
    k15_base_ = static_cast<const std::uint8_t*>(m);
    k15_size_ = static_cast<std::size_t>(sb.st_size);
    k15_path_ = path;
    k15_off_ = std::move(offs);
    std::fprintf(stderr, "flash_next: K15 expert-contiguous sidecar %s: %zu layers x %d records (%.2f GiB), fingerprint %016llx matches the model; one DMA per expert (STARLIGHT_FN_K15=0: the three-slab GGUF path)\n", path.c_str(),
                 k15_off_.size(), cfg_.NE, double(k15_size_) / 1073741824.0, static_cast<unsigned long long>(fp));
    open_k15b();
#endif
}

void Engine::open_k15b() {
#if defined(STARLIGHT_FN_MOE_WMMA) || !defined(STARLIGHT_FN_DENSE_DECODE)
    if (!k15_base_ || opt_.k15b_file.empty()) return;
    const std::string& path = opt_.k15b_file;
    std::vector<K15bLayer> layers;
    int chunk = 0;
    if (const std::string why = k15b_mismatch(*gguf_, cfg_.NE, k15_path_, path, 8, &layers, &chunk, false); !why.empty()) {
        std::fprintf(stderr, "flash_next: K15B second sidecar %s ignored (%s): every record reads from the main sidecar\n", path.c_str(), why.c_str());
        return;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::fprintf(stderr, "flash_next: K15B second sidecar %s: %s -- every record reads from the main sidecar\n", path.c_str(), std::strerror(errno));
        return;
    }
    const int n_chunks = cfg_.NE / chunk;
    std::size_t mapped = 0, failed = 0, bytes = 0, total = 0;
    for (const K15bLayer& kl : layers) {
        const auto it = k15_off_.find(kl.layer);
        if (it == k15_off_.end()) continue;
        const std::size_t csz = static_cast<std::size_t>(chunk) * static_cast<std::size_t>(kl.rec_bytes);
        total += static_cast<std::size_t>(n_chunks) * csz;
        std::size_t j = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (!((kl.mask >> c) & 1)) continue;
            std::uint8_t* at = const_cast<std::uint8_t*>(k15_base_) + it->second.first + static_cast<std::size_t>(c) * csz;
            void* m = ::mmap(at, csz, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd, static_cast<off_t>(kl.offset_b + j * csz));
            ++j;
            if (m == MAP_FAILED) {
                ++failed;
                continue;
            }
            ++mapped;
            bytes += csz;
        }
    }
    ::close(fd);
    if (failed) std::fprintf(stderr, "flash_next: K15B: %zu chunks could not be mapped (%s): they stay on the main sidecar\n", failed, std::strerror(errno));
    std::fprintf(stderr, "flash_next: K15B second expert sidecar %s: %zu chunks of %d experts over %zu layers (%.2f GiB = %.0f %% of the records) are read from it instead of the main sidecar -- a layer's cold reads go to both disks at once (STARLIGHT_FN_K15B=0: off)\n",
                 path.c_str(), mapped, chunk, layers.size(), double(bytes) / 1073741824.0, total ? 100.0 * double(bytes) / double(total) : 0.0);
#endif
}

void Engine::attach_k15(LayerWeights& w, int layer) {
#if defined(STARLIGHT_FN_MOE_WMMA) || !defined(STARLIGHT_FN_DENSE_DECODE)
    if (!k15_base_) {
#if defined(STARLIGHT_FN_PG_CORE)
        if (pin_ && pin_->slabs)
            if (const std::uint8_t* p = pin_->ready(layer)) {
                w.k15_rec = p;
                w.k15_pinned = true;
            }
#endif
        return;
    }
    const auto it = k15_off_.find(layer);
    if (it == k15_off_.end()) return;
    const auto& L = w.expert_layout;
    const std::size_t gate_b = w.gate_exps->nbytes / static_cast<std::size_t>(cfg_.NE), up_b = w.up_exps->nbytes / static_cast<std::size_t>(cfg_.NE);
    if (it->second.second != L.bytes || gate_b != L.up_off || gate_b + up_b != L.down_off) {
        std::fprintf(stderr, "flash_next: K15: layer %d record (%llu B) is not the native expert blob (%zu B): that layer keeps the three-slab path\n", layer, static_cast<unsigned long long>(it->second.second), std::size_t(L.bytes));
        return;
    }
    w.k15_rec = k15_base_ + it->second.first;
    w.k15_pinned = false;
#if defined(STARLIGHT_FN_PG_CORE)
    if (pin_)
        if (const std::uint8_t* p = pin_->ready(layer)) {
            w.k15_rec = p;
            w.k15_pinned = true;
        }
#endif
#else
    (void)w;
    (void)layer;
#endif
}

static std::size_t mem_available_bytes();

static std::string own_cgroup_dir() {
    std::string rel;
    if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, "0::", 3) == 0) {
                rel = line + 3;
                while (!rel.empty() && (rel.back() == '\n' || rel.back() == '\r')) rel.pop_back();
            }
        std::fclose(f);
    }
    if (rel.empty()) return std::string();
    return "/sys/fs/cgroup" + rel;
}

static double cgroup_headroom_bytes() {
    const std::string dir = own_cgroup_dir();
    if (dir.empty()) return -1;
    double lim = -1;
    if (std::FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
        char b[64] = {0};
        if (std::fgets(b, sizeof b, f) && std::isdigit(static_cast<unsigned char>(b[0]))) lim = std::strtod(b, nullptr);
        std::fclose(f);
    }
    if (lim < 0) return -1;
    double used = 0;
    if (std::FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r")) {
        char k[64];
        unsigned long long v;
        while (std::fscanf(f, "%63s %llu", k, &v) == 2)
            if (!std::strcmp(k, "anon") || !std::strcmp(k, "kernel") || !std::strcmp(k, "shmem")) used += static_cast<double>(v);
        std::fclose(f);
    }
    return std::max(0.0, lim - used);
}

[[maybe_unused]] static double cgroup_unreclaimable_headroom_bytes() {
    const std::string dir = own_cgroup_dir();
    if (dir.empty()) return -1;
    double lim = -1;
    if (std::FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
        char b[64] = {0};
        if (std::fgets(b, sizeof b, f) && std::isdigit(static_cast<unsigned char>(b[0]))) lim = std::strtod(b, nullptr);
        std::fclose(f);
    }
    if (lim < 0) return -1;
    char stat[16384];
    std::size_t got = 0;
    if (std::FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r")) {
        got = std::fread(stat, 1, sizeof stat - 1, f);
        std::fclose(f);
    }
    if (got == 0) return -1;
    stat[got] = '\0';
    return std::max(0.0, lim - starlight::flash_next::cgroup_unreclaimable_from_stat(stat));
}

[[maybe_unused]] static long long non_resident_bytes(std::uintptr_t begin, std::uintptr_t end) {
    if (end <= begin) return 0;
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t len = static_cast<std::size_t>(end - begin);
    std::vector<unsigned char> vec((len + page - 1) / page);
    if (::mincore(reinterpret_cast<void*>(begin), len, vec.data()) != 0) return -1;
    std::size_t cold = 0;
    for (unsigned char b : vec)
        if (!(b & 1)) cold += page;
    return static_cast<long long>(cold);
}

struct FnPinReserves { double avail; double cg; };
static inline FnPinReserves fn_pin_reserve_gib(bool desktop_active, const char* env_override) {
    if (env_override) {
        const double ov = std::max(0.0, std::atof(env_override));
        return {ov, ov};
    }
    double avail_gib = 6.0;
#if defined(STARLIGHT_FN_GFX1100)
    if (desktop_active) avail_gib = 12.0;
#else
    (void)desktop_active;
#endif
#if defined(__HIP_PLATFORM_AMD__)
    const double cg_gib = 9.0;
#else
    const double cg_gib = 6.0;
#endif
    return {avail_gib, cg_gib};
}

void Engine::plan_pin() {
#if defined(STARLIGHT_FN_PG_CORE)
    if (pin_ || pin_tried_) return;
    const bool from_slabs = !k15_base_;
    if (!from_slabs && k15_off_.empty()) return;
    pin_tried_ = true;
    const char* e = std::getenv("STARLIGHT_FN_PIN_GIB");
    if (!e || !e[0]) return;
    constexpr double kGiB = 1073741824.0;
    const double want = std::strcmp(e, "all") == 0 ? 1e12 : std::atof(e) * kGiB;
    if (want <= 0) return;
    const bool desktop_active = (std::getenv("DISPLAY") != nullptr && std::getenv("DISPLAY")[0] != '\0') ||
                                (std::getenv("WAYLAND_DISPLAY") != nullptr && std::getenv("WAYLAND_DISPLAY")[0] != '\0');
    const double avail = static_cast<double>(mem_available_bytes());
    const double cg = cgroup_headroom_bytes();
    const FnPinReserves res = fn_pin_reserve_gib(desktop_active, std::getenv("STARLIGHT_FN_PIN_RESERVE_GIB"));
    const double reserve = (cg >= 0 && res.cg > res.avail ? res.cg : res.avail) * kGiB;
    double limit = std::min(want, std::max(0.0, avail - res.avail * kGiB));
    if (cg >= 0) limit = std::min(limit, std::max(0.0, cg - res.cg * kGiB));
    struct SlabGeom { std::size_t src[3], unit[3]; };
    std::map<int, SlabGeom> geom;
    std::string slab_read_path;
    bool overlay_slabs = false;
    if (from_slabs) {
        const std::size_t NE = static_cast<std::size_t>(cfg_.NE);
        const auto fill_geom = [&](const artifact::GgufModel& file, bool base_file_only) {
            for (int l = 0; l < cfg_.L; ++l) {
                const std::string nm = "blk." + std::to_string(l) + ".";
                SlabGeom g{};
                bool good = true;
                int j = 0;
                for (const char* kind : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                    const std::string tn = nm + kind;
                    const artifact::GgufTensorInfo* t = find_weight_tensor(*gguf_, tn);
                    const artifact::GgufTensorInfo* in_file = file.find(tn);
                    if (!t || !in_file || t != in_file || !t->data || t->nbytes == 0 || t->nbytes % NE != 0 || t->shard != 0) {
                        good = false;
                        break;
                    }
                    if (base_file_only) {
                        if (t != gguf_->find(tn)) {
                            good = false;
                            break;
                        }
                    } else if (const artifact::GgufTensorInfo* bt = gguf_->find(tn); bt && t == bt) {
                        good = false;
                        break;
                    }
                    g.unit[j] = static_cast<std::size_t>(t->nbytes) / NE;
                    g.src[j] = static_cast<std::size_t>(file.data_start(0) + t->offset);
                    ++j;
                }
                if (good) geom[l] = g;
            }
        };
        if (!opt_.gguf_path.empty() && gguf_->shard_count() == 1) {
            fill_geom(*gguf_, true);
            if (!geom.empty()) slab_read_path = opt_.gguf_path;
        }
        if (geom.empty()) {
            const artifact::GgufModel* esc = experts_sidecar_model();
            const std::string& esc_path = experts_sidecar_path();
            if (esc && !esc_path.empty() && esc->shard_count() == 1) {
                fill_geom(*esc, false);
                if (!geom.empty()) {
                    slab_read_path = esc_path;
                    overlay_slabs = true;
                }
            }
        }
        if (geom.empty()) {
            if (experts_sidecar_model())
                std::fprintf(stderr, "flash_next: pinned expert tier: Gyro experts overlay present but no layer with its three expert slabs in the sidecar file: the page-cache path stays\n");
            else if (opt_.gguf_path.empty() || gguf_->shard_count() != 1)
                std::fprintf(stderr, "flash_next: pinned expert tier: no sidecar and %s: the page-cache path stays\n", opt_.gguf_path.empty() ? "the model file's path is unknown" : "the model is split over several files");
            else
                std::fprintf(stderr, "flash_next: pinned expert tier: no sidecar and no layer with its three expert slabs in the model file: the page-cache path stays\n");
            return;
        }
    }
    std::vector<int> ls;
    const auto mine = [&](int l) { return le_ <= lb_ || (l >= lb_ && l < le_); };
    if (from_slabs) {
        for (const auto& kv : geom)
            if (mine(kv.first)) ls.push_back(kv.first);
    } else {
        for (const auto& kv : k15_off_)
            if (mine(kv.first)) ls.push_back(kv.first);
    }
    const int n = static_cast<int>(ls.size());
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    std::vector<int> order;
    for (int k = 0; k < (1 << bits); ++k) {
        int r = 0;
        for (int b = 0; b < bits; ++b)
            if ((k >> b) & 1) r |= 1 << (bits - 1 - b);
        if (r < n) order.push_back(ls[static_cast<std::size_t>(r)]);
    }
    auto P = std::make_unique<PinTier>();
    P->slabs = from_slabs;
    P->overlay_slabs = overlay_slabs;
    if (const char* v = std::getenv("STARLIGHT_FN_PIN_LOCK"); v && v[0] == '0') P->lock_pages = false;
    double used = 0;
    for (const int l : order) {
        std::size_t rec = 0;
        if (from_slabs) {
            const SlabGeom& g = geom.at(l);
            rec = g.unit[0] + g.unit[1] + g.unit[2];
        } else {
            rec = static_cast<std::size_t>(k15_off_.at(l).second);
        }
        const double b = static_cast<double>(rec) * static_cast<double>(cfg_.NE);
        if (used + b > limit) continue;
        auto s = std::make_unique<PinTier::Slot>();
        s->layer = l;
        s->bytes = static_cast<std::size_t>(b);
        if (from_slabs) {
            const SlabGeom& g = geom.at(l);
            for (int j = 0; j < 3; ++j) {
                s->src[j] = g.src[j];
                s->unit[j] = g.unit[j];
            }
            s->ne = cfg_.NE;
        } else {
            s->off = static_cast<std::size_t>(k15_off_.at(l).first);
        }
        P->by_layer[l] = s.get();
        P->slots.push_back(std::move(s));
        used += b;
    }
    P->budget_gib = std::min(want, 1e12) / kGiB;
    P->avail_gib = avail / kGiB;
    P->reserve_gib = reserve / kGiB;
    std::fprintf(stderr, "flash_next: pin plan: want %.2f GiB, MemAvailable %.2f GiB, cgroup headroom %s GiB, reserve %.1f GiB (desktop %d; STARLIGHT_FN_PIN_RESERVE_GIB overrides): the page-lock budget the engine takes at boot\n",
                 std::min(want, 1e12) / kGiB, avail / kGiB, cg < 0 ? std::string("none").c_str() : std::to_string(cg / kGiB).c_str(), reserve / kGiB, desktop_active ? 1 : 0);
    if (P->slots.empty()) {
        std::fprintf(stderr, "flash_next: pinned expert tier: nothing fits (asked %s GiB, MemAvailable %.1f GiB, cgroup headroom %.1f GiB, reserve %.1f GiB): the page-cache path stays\n", e, avail / kGiB, cg / kGiB, reserve / kGiB);
        return;
    }
    int nth = 4;
    if (const char* t = std::getenv("STARLIGHT_FN_PIN_THREADS")) nth = std::max(1, std::min(16, std::atoi(t)));
    nth = std::min(nth, static_cast<int>(P->slots.size()));
    P->path = from_slabs ? slab_read_path : k15_path_;
    (void)cudaGetDevice(&P->dev);
    P->t0 = now_ms();
    PinTier* raw = P.get();
    for (int i = 0; i < nth; ++i) P->th.emplace_back([raw] { raw->worker(); });
    const char* slab_note = "";
    if (from_slabs) slab_note = overlay_slabs ? ", built from the Gyro experts sidecar (overlay GGUF)" : ", built from the model file's own expert slabs (no sidecar)";
    std::fprintf(stderr, "flash_next: pinned expert tier: %zu of %d layers (%.2f GiB) filling in the background by %d threads%s (asked %s GiB, MemAvailable %.1f GiB, cgroup headroom %s, reserve %.1f GiB; STARLIGHT_FN_PIN_GIB=0: off)\n",
                 P->slots.size(), n, used / kGiB, nth, slab_note, e, avail / kGiB, cg < 0 ? "none" : (std::to_string(cg / kGiB).substr(0, 5) + " GiB").c_str(), reserve / kGiB);
    pin_ = std::move(P);
#endif
}

static bool expert_host_dma_direct(const LayerWeights& w, bool zc, bool pin_planned, const std::uint8_t* tier_layer = nullptr) {
    if (w.k15_rec || tier_layer) return true;
    if (pin_planned) return false;
    if (experts_sidecar_model()) return false;
    return zc;
}

void Engine::finish_pin() {
#if defined(STARLIGHT_FN_PG_CORE)
    if (!pin_) return;
    PinTier& P = *pin_;
    P.join();
    int ok = 0;
    std::size_t bytes = 0;
    for (const auto& s : P.slots) {
        const std::uint8_t* p = s->ptr.load(std::memory_order_acquire);
        if (!p) continue;
        ++ok;
        bytes += s->bytes;
        const auto it = layers_.find(s->layer);
        if (it != layers_.end()) {
            const std::size_t rec = s->bytes / static_cast<std::size_t>(cfg_.NE);
            if (P.slabs && rec != it->second->expert_layout.bytes) {
                std::fprintf(stderr, "flash_next: pinned expert tier: layer %d record size %zu B != expert blob %zu B: that layer keeps the three-slab path\n", s->layer, rec, it->second->expert_layout.bytes);
                continue;
            }
            it->second->k15_rec = p;
            it->second->k15_pinned = true;
        }
    }
    const double dt = (now_ms() - P.t0) / 1e3;
    if (P.failed.load()) std::fprintf(stderr, "flash_next: pinned expert tier stopped early (%s): the other layers keep the page-cache path\n", P.why.c_str());
    std::fprintf(stderr, "flash_next: pinned expert tier: %d of %zu layers (%.2f GiB) registered with the driver and read in %.2f s (%.1f GB/s); their blobs DMA straight from it (no staging copy, no arena slot)\n", ok, P.slots.size(),
                 double(bytes) / 1073741824.0, dt, double(bytes) / 1e9 / std::max(dt, 1e-9));
    {
        auto& ts = starlight::flash_next::hostprobe::tier();
        ts.registered_bytes.store(static_cast<long long>(bytes));
        ts.locked_bytes.store(static_cast<long long>(P.locked_bytes.load()));
        ts.pinned_bytes.store(static_cast<long long>(P.pinned_bytes.load()));
        std::string why, why_pin;
        {
            std::lock_guard<std::mutex> lk(P.mu);
            why = P.lock_why;
            why_pin = P.pin_why;
        }
        {
            std::lock_guard<std::mutex> lk(ts.mu);
            ts.why_not_locked = why;
            ts.why_not_pinned = why_pin;
        }
#if !defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
        if (!P.lock_pages)
            std::fprintf(stderr, "flash_next: pinned expert tier: NOT locked in RAM (STARLIGHT_FN_PIN_LOCK=0): the kernel can swap it out and every swap-out stops the card\n");
        else if (P.locked_bytes.load() >= bytes && P.pinned_bytes.load() >= bytes)
            std::fprintf(stderr, "flash_next: pinned expert tier: %.2f GiB locked in RAM and pinned (the kernel can neither swap it out nor move it: no swap-out and no compaction stalls)\n", double(P.locked_bytes.load()) / 1073741824.0);
        else if (P.locked_bytes.load() >= bytes)
            std::fprintf(stderr, "flash_next: pinned expert tier: %.2f GiB locked in RAM (the kernel cannot swap it out) but only %.2f GiB pinned (%s): memory compaction can still move the rest and the card pauses for a moment each time\n",
                         double(P.locked_bytes.load()) / 1073741824.0, double(P.pinned_bytes.load()) / 1073741824.0, why_pin.empty() ? "unknown reason" : why_pin.c_str());
        else
            std::fprintf(stderr, "flash_next: pinned expert tier: WARNING only %.2f of %.2f GiB locked in RAM (%s): a PC short of memory can swap the rest out and the card stops until it is back\n",
                         double(P.locked_bytes.load()) / 1073741824.0, double(bytes) / 1073741824.0, why.empty() ? "unknown reason" : why.c_str());
#if defined(__HIP_PLATFORM_AMD__)
        std::fprintf(stderr, "flash_next: %s\n", starlight::flash_next::kfdpin::summary().c_str());
#endif
#endif
    }
    if (sab("pin_corrupt"))
        for (const auto& s : P.slots)
            if (std::uint8_t* p = s->ptr.load(std::memory_order_acquire)) {
                p[12345] ^= 0x5a;
                break;
            }
    if (const char* v = std::getenv("STARLIGHT_FN_PIN_VERIFY"); v && v[0] == '1') {
        int bad = 0;
        const char* src_name = P.slabs ? (P.overlay_slabs ? "the Gyro experts sidecar" : "the model file's slabs") : "the sidecar file";
        const int fd = ::open(P.slabs ? P.path.c_str() : k15_path_.c_str(), O_RDONLY | O_CLOEXEC);
        std::vector<std::uint8_t> buf(std::size_t(32) << 20);
        for (const auto& s : P.slots) {
            const std::uint8_t* p = s->ptr.load(std::memory_order_acquire);
            if (!p) continue;
            bool same = fd >= 0;
            if (P.slabs) {
                const std::size_t rec = s->unit[0] + s->unit[1] + s->unit[2];
                for (int e0 = 0; same && e0 < s->ne; e0 += 16) {
                    const int nb = std::min(16, s->ne - e0);
                    std::size_t col = 0;
                    for (int j = 0; same && j < 3; ++j) {
                        const std::size_t len = static_cast<std::size_t>(nb) * s->unit[j];
                        const off_t at = static_cast<off_t>(s->src[j] + static_cast<std::size_t>(e0) * s->unit[j]);
                        std::size_t got = 0;
                        while (got < len) {
                            const ssize_t n = ::pread(fd, buf.data() + got, len - got, at + static_cast<off_t>(got));
                            if (n <= 0) break;
                            got += static_cast<std::size_t>(n);
                        }
                        same = got == len;
                        for (int i = 0; same && i < nb; ++i)
                            same = std::memcmp(p + static_cast<std::size_t>(e0 + i) * rec + col, buf.data() + static_cast<std::size_t>(i) * s->unit[j], s->unit[j]) == 0;
                        (void)::posix_fadvise(fd, at, static_cast<off_t>(len), POSIX_FADV_DONTNEED);
                        col += s->unit[j];
                    }
                }
            }
            for (std::size_t o = 0; !P.slabs && same && o < s->bytes; o += buf.size()) {
                const std::size_t len = std::min(buf.size(), s->bytes - o);
                std::size_t got = 0;
                while (got < len) {
                    const ssize_t n = ::pread(fd, buf.data() + got, len - got, static_cast<off_t>(s->off + o + got));
                    if (n <= 0) break;
                    got += static_cast<std::size_t>(n);
                }
                same = got == len && std::memcmp(p + o, buf.data(), len) == 0;
                (void)::posix_fadvise(fd, static_cast<off_t>(s->off + o), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
            }
            if (!same) {
                ++bad;
                std::fprintf(stderr, "flash_next: pinned expert tier VERIFY: layer %d DIFFERS from %s\n", s->layer, P.slabs ? (P.overlay_slabs ? "the Gyro experts sidecar" : "the model file's slabs") : "the sidecar");
            }
        }
        if (fd >= 0) ::close(fd);
        std::fprintf(stderr, "flash_next: pinned expert tier VERIFY: %d layers compared against %s, %d differ\n", ok, src_name, bad);
        if (bad > 0)
            throw std::runtime_error(std::string("pinned expert tier: a layer differs from ") + (P.slabs ? (P.overlay_slabs ? "the Gyro experts sidecar" : "the model file's slabs") : "the sidecar") + " (STARLIGHT_FN_PIN_VERIFY)");
    }
    if (ok == 0) pin_.reset();
#endif
}

void Engine::init_cgroup_trim() {
    cg_mem_max_ = 0;
    cg_mem_cur_path_.clear();
    cg_mem_stat_path_.clear();
    unpinned_slabs_.clear();
    for (int fd : unpinned_fds_)
        if (fd >= 0) ::close(fd);
    unpinned_fds_.clear();
    cg_trim_cursor_ = 0;
    cg_last_trim_ms_ = 0;
    cg_trim_events_ = 0;
    cold::cg_tight().store(false, std::memory_order_relaxed);

    std::string rel;
    if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, "0::", 3) == 0) {
                rel = line + 3;
                while (!rel.empty() && (rel.back() == '\n' || rel.back() == '\r')) rel.pop_back();
            }
        std::fclose(f);
    }
    if (rel.empty()) return;
    const std::string dir = "/sys/fs/cgroup" + rel;
    if (std::FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
        char b[64] = {0};
        if (std::fgets(b, sizeof b, f) && std::isdigit(static_cast<unsigned char>(b[0]))) {
            cg_mem_max_ = static_cast<std::size_t>(std::strtoull(b, nullptr, 10));
        }
        std::fclose(f);
    }
    if (cg_mem_max_ == 0) return;
    cg_mem_cur_path_ = dir + "/memory.current";
    cg_mem_stat_path_ = dir + "/memory.stat";

    std::unordered_map<std::string, int> fd_by_path;
    auto open_fd = [&](const std::string& path) -> int {
        if (path.empty()) return -1;
        auto it = fd_by_path.find(path);
        if (it != fd_by_path.end()) return it->second;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            unpinned_fds_.push_back(fd);
            fd_by_path.emplace(path, fd);
        }
        return fd;
    };
    const artifact::GgufModel* esc = experts_sidecar_model();
    const std::string& esc_path = experts_sidecar_path();
    const int k15_fd = (k15_base_ && !k15_path_.empty()) ? open_fd(k15_path_) : -1;

    auto add_tensor_span = [&](const artifact::GgufTensorInfo* t, const std::string& tname, int layer) {
        if (!t || !t->data || t->nbytes < 8192) return;
        const artifact::GgufModel* owner = nullptr;
        std::string path;
        if (esc && esc->find(tname) == t) {
            owner = esc;
            path = esc_path;
        } else if (gguf_ && gguf_->find(tname) == t) {
            owner = gguf_.get();
            path = gguf_->shard_path(t->shard).string();
        }
        const int fd = open_fd(path);
        const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(t->data);
        const std::uintptr_t a1 = a0 + static_cast<std::size_t>(t->nbytes);
        const std::uintptr_t pa0 = (a0 + 4095) & ~std::uintptr_t(4095);
        const std::uintptr_t pa1 = a1 & ~std::uintptr_t(4095);
        if (pa1 <= pa0) return;
        std::int64_t foff = -1;
        if (fd >= 0 && owner && t->shard < owner->shard_count()) {
            foff = static_cast<std::int64_t>(owner->data_start(t->shard) + t->offset + (pa0 - a0));
        }
        unpinned_slabs_.push_back({pa0, static_cast<std::size_t>(pa1 - pa0), foff, fd, layer});
    };

    for (const auto& kv : layers_) {
        const int layer = kv.first;
        const LayerWeights* wp = kv.second.get();
        if (!wp || wp->k15_pinned) continue;
        if (k15_base_ && wp->k15_rec) {
            const auto kit = k15_off_.find(layer);
            if (kit != k15_off_.end()) {
                const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(k15_base_ + kit->second.first);
                const std::size_t bytes = static_cast<std::size_t>(kit->second.second) * static_cast<std::size_t>(cfg_.NE);
                const std::uintptr_t a1 = a0 + bytes;
                const std::uintptr_t pa0 = (a0 + 4095) & ~std::uintptr_t(4095);
                const std::uintptr_t pa1 = a1 & ~std::uintptr_t(4095);
                if (pa1 > pa0) {
                    const std::int64_t foff = static_cast<std::int64_t>(kit->second.first + (pa0 - a0));
                    unpinned_slabs_.push_back({pa0, static_cast<std::size_t>(pa1 - pa0), foff, k15_fd, layer});
                }
            }
        }
        const std::string pfx = "blk." + std::to_string(layer) + ".";
        add_tensor_span(wp->gate_exps, pfx + "ffn_gate_exps.weight", layer);
        add_tensor_span(wp->up_exps, pfx + "ffn_up_exps.weight", layer);
        add_tensor_span(wp->down_exps, pfx + "ffn_down_exps.weight", layer);
    }
    if (!unpinned_slabs_.empty()) {
        std::size_t total_unpinned = 0;
        for (const auto& s : unpinned_slabs_) total_unpinned += s.len;
        std::fprintf(stderr, "flash_next: cgroup readahead guard armed: %zu unpinned expert spans (%.2f GiB) under MemoryMax %.2f GiB\n",
                     unpinned_slabs_.size(), double(total_unpinned) / 1073741824.0, double(cg_mem_max_) / 1073741824.0);
    }
    if (gguf_) {
        std::size_t released = 0;
        const std::string mtp_pfx = "blk." + std::to_string(cfg_.L) + ".";
        for (const auto& t : gguf_->tensors()) {
            if (!t.data || t.nbytes < 65536) continue;
            const bool is_blk_dense = (t.name.rfind("blk.", 0) == 0) && (t.name.find("exps.weight") == std::string::npos);
            const bool is_head = (t.name.rfind("output", 0) == 0) || (t.name == "token_embd.weight");
            const bool is_mtp_uploaded = (mtp_ != nullptr) && (t.name.rfind(mtp_pfx, 0) == 0);
            if (!is_blk_dense && !is_head && !is_mtp_uploaded) continue;
            const int dfd = (t.shard < gguf_->shard_count()) ? open_fd(gguf_->shard_path(t.shard).string()) : -1;
            const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(t.data);
            const std::uintptr_t a1 = a0 + static_cast<std::size_t>(t.nbytes);
            const std::uintptr_t pa0 = (a0 + 4095) & ~std::uintptr_t(4095);
            const std::uintptr_t pa1 = a1 & ~std::uintptr_t(4095);
            if (pa1 > pa0) {
                const std::size_t plen = static_cast<std::size_t>(pa1 - pa0);
                (void)::madvise(reinterpret_cast<void*>(pa0), plen, MADV_DONTNEED);
                if (dfd >= 0) {
                    const off_t foff = static_cast<off_t>(gguf_->data_start(t.shard) + t.offset + (pa0 - a0));
                    (void)::posix_fadvise(dfd, foff, static_cast<off_t>(plen), POSIX_FADV_DONTNEED);
                }
                released += plen;
            }
        }
        if (released > 0) {
            std::fprintf(stderr, "flash_next: cgroup startup pageout released %.2f GiB of uploaded dense weight cache\n",
                         double(released) / 1073741824.0);
        }
    }
}

void Engine::maybe_trim_cgroup_slabs() {
    if (cg_mem_max_ == 0 || cg_mem_cur_path_.empty() || unpinned_slabs_.empty()) return;
    const std::int64_t now = static_cast<std::int64_t>(now_ms());
    if (cg_last_trim_ms_ != 0 && now - cg_last_trim_ms_ < 40) return;
    cg_last_trim_ms_ = now;
    std::size_t cur = 0;
    if (std::FILE* f = std::fopen(cg_mem_cur_path_.c_str(), "r")) {
        char b[64] = {0};
        if (std::fgets(b, sizeof b, f) && std::isdigit(static_cast<unsigned char>(b[0]))) {
            cur = static_cast<std::size_t>(std::strtoull(b, nullptr, 10));
        }
        std::fclose(f);
    }
    if (cur == 0) return;
    constexpr std::size_t kMiB = std::size_t(1) << 20;
    const std::size_t tight_hi = cg_mem_max_ > 1024 * kMiB ? cg_mem_max_ - 1024 * kMiB : (cg_mem_max_ * 92) / 100;
    const std::size_t tight_lo = cg_mem_max_ > 2048 * kMiB ? cg_mem_max_ - 2048 * kMiB : (cg_mem_max_ * 88) / 100;
    if (cur >= tight_hi) cold::cg_tight().store(true, std::memory_order_relaxed);
    else if (cur <= tight_lo) cold::cg_tight().store(false, std::memory_order_relaxed);
}

const std::uint8_t* Engine::tier_expert_base(int layer) const {
#if defined(STARLIGHT_FN_PG_CORE)
    if (pin_ && pin_->slabs) return pin_->ready(layer);
#endif
    (void)layer;
    return nullptr;
}

void Engine::sync_tier_expert_pin(int layer) {
#if defined(STARLIGHT_FN_PG_CORE)
    if (const std::uint8_t* p = tier_expert_base(layer)) {
        if (const auto it = layers_.find(layer); it != layers_.end()) {
            it->second->k15_rec = p;
            it->second->k15_pinned = true;
        }
    }
#else
    (void)layer;
#endif
}

void Engine::register_experts_zerocopy() {
#if defined(STARLIGHT_FN_PREFILL_GEMM)
    const char* env = std::getenv("STARLIGHT_FN_ZEROCOPY");
    if (zc_ || (env && env[0] == '0')) return;
    struct Range { std::uintptr_t begin, end; };
    std::vector<Range> ranges;
    const std::uintptr_t page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    open_k15();
    if (k15_base_) {
        for (const auto& kv : k15_off_) {
            if (kv.first < lb_ || kv.first >= le_) continue;
            if (pin_ && pin_->ready(kv.first)) continue;
            const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(k15_base_) + static_cast<std::uintptr_t>(kv.second.first);
            ranges.push_back({b & ~(page - 1), (b + static_cast<std::uintptr_t>(kv.second.second) * static_cast<std::uintptr_t>(cfg_.NE) + page - 1) & ~(page - 1)});
        }
    } else {
        for (const auto& kv : layers_) {
            if (pin_ && pin_->ready(kv.first)) continue;
            for (const artifact::GgufTensorInfo* t : {kv.second->gate_exps, kv.second->up_exps, kv.second->down_exps})
                if (t && t->data && t->nbytes) {
                    const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(t->data);
                    ranges.push_back({b & ~(page - 1), (b + t->nbytes + page - 1) & ~(page - 1)});
                }
        }
    }
    if (ranges.empty()) {
        if (pin_) {
            bool all_pinned = true;
            for (const auto& kv : layers_) {
                if (!pin_->ready(kv.first)) { all_pinned = false; break; }
            }
            if (all_pinned) {
                zc_ = true;
                std::fprintf(stderr, "flash_next: zero-copy experts: all %zu layers are in the pinned tier; blobs DMA directly from pinned host RAM\n", layers_.size());
            }
        }
        return;
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.begin < b.begin; });
    std::vector<Range> disjoint;
    for (Range r : ranges) {
        if (!disjoint.empty() && r.begin < disjoint.back().end) r.begin = disjoint.back().end;
        if (r.begin < r.end) disjoint.push_back(r);
    }
    {
        std::size_t total = 0;
        for (const Range& r : disjoint) total += static_cast<std::size_t>(r.end - r.begin);
        const std::size_t avail = mem_available_bytes();
        std::size_t spare = kZeroCopySpareBytes;
        if (const char* se = std::getenv("STARLIGHT_FN_ZEROCOPY_SPARE_GIB")) {
            const double g = std::atof(se);
            if (g > 0) spare = static_cast<std::size_t>(g * double(std::size_t(1) << 30));
        } else if (std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY")) {
            spare = std::size_t(12) << 30;
        }
        if (!zerocopy_registration_allowed(avail, total, env && env[0] == '1', spare)) {
            std::fprintf(stderr, "flash_next: zero-copy experts OFF: %.2f GiB of expert records would have to stay resident in the page cache for the GPU's mirror, MemAvailable is %.1f GiB (needs that + %.1f GiB spare): "
                                 "staging copies run instead (a mirror that cannot stay resident livelocks the restore worker: measured at 32 GB, 129 s to register and the boot never finished); STARLIGHT_FN_ZEROCOPY=1 forces the registration\n",
                         double(total) / 1073741824.0, double(avail) / 1073741824.0, double(spare) / 1073741824.0);
            return;
        }
    }
    {
        long long cold = 0;
        for (const Range& r : disjoint) {
            const long long c = non_resident_bytes(r.begin, r.end);
            if (c < 0) { cold = -1; break; }
            cold += c;
        }
        const double hr = cgroup_unreclaimable_headroom_bytes();
        if (hr >= 0 && cold >= 0) {
            std::size_t total_reg = 0;
            for (const Range& r : disjoint) total_reg += static_cast<std::size_t>(r.end - r.begin);
            const bool ok = (env && env[0] == '1') || zerocopy_cgroup_allows(hr, static_cast<std::size_t>(cold));
            std::fprintf(stderr, "flash_next: zero-copy experts, memory cgroup: %.2f of the %.2f GiB to register are not in the page cache (the registration reads them and charges them to this cgroup), %.2f GiB are left below memory.max after what cannot be reclaimed, %.1f GiB must stay: %s\n",
                         double(cold) / 1073741824.0, double(total_reg) / 1073741824.0, hr / 1073741824.0,
                         double(starlight::flash_next::kZeroCopyCgroupFloorBytes) / 1073741824.0,
                         ok ? "registering" : "NOT registering -- staging copies run instead (a registration that does not fit is the kernel's OOM kill, not an error; STARLIGHT_FN_ZEROCOPY=1 forces it)");
            if (!ok) return;
        }
    }
    const double t0 = now_ms();
    std::size_t bytes = 0, done = 0;
    for (const Range& r : disjoint) {
#if defined(STARLIGHT_FN_PG_CORE)
        (void)fn_host_lock_say("the zero-copy expert slabs", reinterpret_cast<void*>(r.begin), r.end - r.begin, false);
#endif
        const hipError_t e = hipHostRegister(reinterpret_cast<void*>(r.begin), r.end - r.begin, 0x08 );
        if (e != hipSuccess) {
            std::fprintf(stderr, "flash_next: zero-copy experts unavailable (hipHostRegister of slab %zu of %zu: %s): staging copies stay\n", done, disjoint.size(), hipGetErrorString(e));
            (void)hipGetLastError();
            for (std::size_t i = 0; i < done; ++i) (void)hipHostUnregister(reinterpret_cast<void*>(disjoint[i].begin));
            return;
        }
        bytes += r.end - r.begin;
        ++done;
    }
    zc_ = true;
    if (k15_base_)
        for (const Range& r : disjoint) k15_reg_.emplace_back(r.begin, static_cast<std::size_t>(r.end - r.begin));
    std::fprintf(stderr, "flash_next: zero-copy experts: %zu expert %s (%.2f GiB of the mapping) registered with the GPU in %.2f s; blobs are DMA'd out of the page cache (STARLIGHT_FN_ZEROCOPY=0: staging copies)\n",
                 disjoint.size(), k15_base_ ? "record regions (K15 sidecar)" : "slabs", double(bytes) / 1073741824.0, (now_ms() - t0) / 1e3);
#endif
}

void Engine::start_populate_experts() {
    const char* env = std::getenv("STARLIGHT_FN_POPULATE");
    if (populate_ || (env && env[0] == '0')) return;
    const bool read_ahead = env && std::strcmp(env, "all") == 0;
    struct Range { std::uintptr_t begin, end; };
    std::vector<Range> ranges;
    const std::uintptr_t page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    open_k15();
    plan_pin();
    if (k15_base_) {
        for (const auto& kv : k15_off_) {
            if (kv.first < lb_ || kv.first >= le_) continue;
#if defined(STARLIGHT_FN_PG_CORE)
            if (pin_ && pin_->planned(kv.first)) continue;
#endif
            const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(k15_base_) + static_cast<std::uintptr_t>(kv.second.first);
            ranges.push_back({b & ~(page - 1), (b + static_cast<std::uintptr_t>(kv.second.second) * static_cast<std::uintptr_t>(cfg_.NE) + page - 1) & ~(page - 1)});
        }
    } else {
    for (int i = lb_; i < le_; ++i) {
#if defined(STARLIGHT_FN_PG_CORE)
        if (pin_ && pin_->planned(i)) continue;
#endif
        for (const char* nm : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            const artifact::GgufTensorInfo* t = find_weight_tensor(*gguf_, "blk." + std::to_string(i) + "." + nm + ".weight");
            if (t && t->data && t->nbytes) {
                const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(t->data);
                ranges.push_back({b & ~(page - 1), (b + t->nbytes + page - 1) & ~(page - 1)});
            }
        }
    }
    }
    if (ranges.empty()) return;
    int nth = 3;
    if (const char* nt = std::getenv("STARLIGHT_FN_POPULATE_THREADS")) nth = std::max(1, std::min(8, std::atoi(nt)));
    populate_ = std::make_unique<Populate>();
    Populate* P = populate_.get();
    P->t0 = now_ms();
    P->live.store(nth);
    for (int ti = 0; ti < nth; ++ti)
        P->th.emplace_back([ranges, P, read_ahead, page, ti, nth] {
            constexpr std::uintptr_t kStep = 64u << 20;
            std::vector<unsigned char> vec(kStep / page);
            std::uint64_t total = 0, mapped = 0;
            int rc_errno = 0;
            for (std::size_t ri = static_cast<std::size_t>(ti); ri < ranges.size() && !rc_errno; ri += static_cast<std::size_t>(nth)) {
                const Range& r = ranges[ri];
                for (std::uintptr_t a = r.begin; a < r.end && !P->stop.load(std::memory_order_relaxed); a += kStep) {
                    const std::uintptr_t len = std::min<std::uintptr_t>(kStep, r.end - a);
                    total += len;
                    if (read_ahead) {
                        if (::madvise(reinterpret_cast<void*>(a), len, 22 ) != 0) { rc_errno = errno; break; }
                        mapped += len;
                        continue;
                    }
                    if (::mincore(reinterpret_cast<void*>(a), len, vec.data()) != 0) { rc_errno = errno; break; }
                    const std::size_t np = static_cast<std::size_t>(len / page);
                    for (std::size_t i = 0; i < np;) {
                        if (!(vec[i] & 1)) { ++i; continue; }
                        std::size_t j = i;
                        while (j < np && (vec[j] & 1)) ++j;
                        if (::madvise(reinterpret_cast<void*>(a + i * page), (j - i) * page, 22) != 0) { rc_errno = errno; break; }
                        mapped += (j - i) * page;
                        i = j;
                    }
                    if (rc_errno) break;
                }
                if (P->stop.load(std::memory_order_relaxed)) break;
            }
            P->total.fetch_add(total);
            P->mapped.fetch_add(mapped);
            if (rc_errno) P->rc_errno.store(rc_errno);
            if (P->live.fetch_sub(1) != 1) return;
            const double dt = (now_ms() - P->t0) / 1e3;
            const std::uint64_t tot = P->total.load(), map = P->mapped.load();
            if (const int e = P->rc_errno.load()) std::fprintf(stderr, "flash_next: expert page-table population stopped (%s); staging copies fault their pages in on demand\n", std::strerror(e));
            else std::fprintf(stderr, "flash_next: expert page tables built in the background by %d threads: %.2f of %.2f GiB mapped in %.2f s (%.1f GB/s)%s\n", nth, double(map) / 1073741824.0, double(tot) / 1073741824.0, dt,
                              double(map) / 1e9 / std::max(dt, 1e-9), (!read_ahead && map < tot) ? "; the rest was not in the page cache and is left to demand" : "");
        });
}


std::size_t Engine::enable_expert_cache(std::size_t bytes, std::size_t reserve_bytes) {
    std::vector<std::size_t> lay(static_cast<std::size_t>(cfg_.L), 0);
    for (const auto& kv : layers_)
        if (kv.first >= 0 && kv.first < cfg_.L) lay[static_cast<std::size_t>(kv.first)] = round_up(kv.second->expert_layout.bytes, kAlign);
    for (int l = lb_; l < le_; ++l)
        if (lay[static_cast<std::size_t>(l)] == 0) fail("enable_expert_cache: call preload_dense() first");
    std::vector<std::size_t> dist(lay.begin() + lb_, lay.begin() + le_);
    std::sort(dist.begin(), dist.end());
    dist.erase(std::unique(dist.begin(), dist.end()), dist.end());
    const int m = static_cast<int>(dist.size());
    int want_classes = 5;
    if (const char* nc = std::getenv("STARLIGHT_FN_CACHE_CLASSES")) want_classes = std::max(1, std::atoi(nc));
    const int KC = std::min(want_classes, m);
    auto waste = [&](int i, int j) {
        double c = 0;
        for (const std::size_t b : lay)
            if (b >= dist[static_cast<std::size_t>(i)] && b <= dist[static_cast<std::size_t>(j)]) c += double(dist[static_cast<std::size_t>(j)] - b);
        return c;
    };
    const double inf = 1e300;
    std::vector<std::vector<double>> dp(static_cast<std::size_t>(KC) + 1, std::vector<double>(static_cast<std::size_t>(m), inf));
    std::vector<std::vector<int>> cut(static_cast<std::size_t>(KC) + 1, std::vector<int>(static_cast<std::size_t>(m), -1));
    for (int j = 0; j < m; ++j) dp[1][static_cast<std::size_t>(j)] = waste(0, j);
    for (int kk = 2; kk <= KC; ++kk)
        for (int j = kk - 1; j < m; ++j)
            for (int i = kk - 1; i <= j; ++i) {
                const double c = dp[static_cast<std::size_t>(kk) - 1][static_cast<std::size_t>(i) - 1] + waste(i, j);
                if (c < dp[static_cast<std::size_t>(kk)][static_cast<std::size_t>(j)]) {
                    dp[static_cast<std::size_t>(kk)][static_cast<std::size_t>(j)] = c;
                    cut[static_cast<std::size_t>(kk)][static_cast<std::size_t>(j)] = i;
                }
            }
    std::vector<std::size_t> cls_size;
    for (int kk = KC, j = m - 1; kk >= 1; --kk) {
        cls_size.push_back(dist[static_cast<std::size_t>(j)]);
        j = kk == 1 ? -1 : cut[static_cast<std::size_t>(kk)][static_cast<std::size_t>(j)] - 1;
    }
    std::reverse(cls_size.begin(), cls_size.end());
    std::vector<int> cls_of(static_cast<std::size_t>(cfg_.L), 0), cls_layers(cls_size.size(), 0);
    std::size_t sum_bytes = 0;
    for (int l = lb_; l < le_; ++l) {
        int c = 0;
        while (cls_size[static_cast<std::size_t>(c)] < lay[static_cast<std::size_t>(l)]) ++c;
        cls_of[static_cast<std::size_t>(l)] = c;
        ++cls_layers[static_cast<std::size_t>(c)];
        sum_bytes += cls_size[static_cast<std::size_t>(c)];
    }
    struct KvForeign {
        std::uint8_t* ptr;
        int thr;
        int lane;
    };
    std::vector<std::vector<KvForeign>> kvf(cls_size.size());
    int kvf_planes = 0, kvf_min = 2048;
#if defined(STARLIGHT_FN_PREFILL_GEMM) || defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    {
        const bool want = kv_slots_enabled(kv_dtype_ == k::kKvQ4, num_lanes_, car_on_, std::getenv("STARLIGHT_FN_KV_SLOTS"));
        if (want && !states_.empty()) {
            if (const char* e = std::getenv("STARLIGHT_FN_KV_SLOT_MIN")) kvf_min = std::max(0, std::atoi(e));
            if (const char* e = std::getenv("STARLIGHT_FN_KV_SLOT_SOFT")) kvt_soft_ = std::max(16, std::atoi(e));
            int kinds = 7;
            if (const char* e = std::getenv("STARLIGHT_FN_KV_SLOTS_PLANES")) kinds = std::atoi(e);
            struct Plane {
                std::uint8_t* base;
                std::size_t row_bytes;
                int rows;
                int ppr;
                int min_first;
                int lane;
            };
            std::vector<Plane> planes;
            const std::size_t row_bytes = k::kv_row_bytes(kv_dtype_, cfg_.hd), sc_bytes = k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
            const int rows = opt_.max_ctx;
            auto add_planes = [&](LayerState& st, int lane_idx) {
                if ((kinds & 1) && st.kv_backing.empty())
                    for (DeviceBuffer* b : {&st.kc, &st.vc})
                        if (b->data())
                            for (int h = 0; h < cfg_.KV; ++h) planes.push_back({b->as<std::uint8_t>() + std::size_t(h) * std::size_t(rows) * row_bytes, row_bytes, rows, 1, kvf_min, lane_idx});
                if ((kinds & 2) && sc_bytes)
                    for (DeviceBuffer* b : {&st.ksc, &st.vsc})
                        if (b->data())
                            for (int h = 0; h < cfg_.KV; ++h) planes.push_back({b->as<std::uint8_t>() + std::size_t(h) * std::size_t(rows) * sc_bytes, sc_bytes, rows, 1, std::max(kvf_min, 8192), lane_idx});
                if ((kinds & 4) && st.idx_bk.data()) planes.push_back({st.idx_bk.as<std::uint8_t>(), 128 * sizeof(std::uint16_t), opt_.max_ctx / 4 + 4, 4, std::max(kvf_min, 8192), lane_idx});
            };
            const int n_kv_lanes = lanes_.empty() ? 1 : num_lanes_;
            for (int l = 0; l < n_kv_lanes; ++l) {
                if (l == cur_lane_) {
                    for (auto& [li, st] : states_)
                        if (cfg_.is_qsa(li)) add_planes(*st, l);
                    if (mtp_) add_planes(mtp_->st, l);
                } else {
                    auto& slot = lanes_[static_cast<std::size_t>(l)];
                    for (auto& [li, st] : slot.states)
                        if (cfg_.is_qsa(li)) add_planes(*st, l);
                    if (slot.mtp_st) add_planes(*slot.mtp_st, l);
                }
            }
            std::vector<int> assigned(cls_size.size(), 0);
            for (const Plane& pl : planes) {
                int best = -1, best_rows = 0;
                double bv = 1e300;
                for (std::size_t c = 0; c < cls_size.size(); ++c) {
                    const int sr = static_cast<int>((cls_size[c] + pl.row_bytes - 1) / pl.row_bytes);
                    if (sr < 1 || ((static_cast<long long>(pl.rows) - sr) & ~15LL) * pl.ppr < pl.min_first) continue;
                    const double v = double(assigned[c]) / double(std::max(1, cls_layers[c]));
                    if (v <= bv) {
                        bv = v;
                        best = static_cast<int>(c);
                        best_rows = sr;
                    }
                }
                if (best < 0) continue;
                for (int thr = (pl.rows - best_rows) & ~15; static_cast<long long>(thr) * pl.ppr >= kvf_min; thr = (thr - best_rows) & ~15) {
                    kvf[std::size_t(best)].push_back({pl.base + std::size_t(thr) * pl.row_bytes, thr * pl.ppr, pl.lane});
                    ++assigned[std::size_t(best)];
                }
                ++kvf_planes;
            }
        }
    }
#endif
    std::size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::size_t budget = bytes ? bytes : (free_b > reserve_bytes ? free_b - reserve_bytes : 0);
    xc_of_layer_.clear();
    xcs_.clear();
    std::vector<int> n_slots(cls_size.size(), 0);
    if (car_on_ && sc_) {
        sc_->car_bits.assign(std::size_t(cfg_.L) * 16, 0u);
        if (std::getenv("STARLIGHT_FN_CAR_STATS") && !sc_->car_stat.data()) {
#if defined(STARLIGHT_FN_CUDA_CAR)
            sc_->car_stat = DeviceBuffer(8 * sizeof(unsigned long long));
            cuda_ok(cudaMemset(sc_->car_stat.data(), 0, 8 * sizeof(unsigned long long)), "car_stat memset");
#else
            sc_->car_stat = DeviceBuffer(4 * sizeof(unsigned long long));
            cuda_ok(cudaMemset(sc_->car_stat.data(), 0, 4 * sizeof(unsigned long long)), "car_stat memset");
#endif
        }
    }
    bool ok = false;
    for (std::size_t attempt = budget; attempt >= sum_bytes && !ok; attempt -= std::max<std::size_t>(1, attempt / 64)) {
        const double per_layer = double(attempt) / double(sum_bytes);
        xcs_.clear();
        ok = true;
        for (std::size_t c = 0; c < cls_size.size() && ok; ++c) {
            n_slots[c] = std::max(1, static_cast<int>(per_layer * double(cls_layers[c])));
            auto pool = std::make_unique<ExpertCache>();
            try {
                pool->slab = DeviceBuffer(std::size_t(n_slots[c]) * cls_size[c]);
            } catch (const std::exception&) {
                cudaGetLastError();
                ok = false;
                break;
            }
            pool->init(n_slots[c] + static_cast<int>(kvf[c].size()), cls_size[c], true, n_slots[c]);
            if (car_on_ && sc_ && !sc_->car_bits.empty()) { pool->resbits = sc_->car_bits.data(); pool->resbits_n = sc_->car_bits.size(); pool->drift_fault = sab("car_drift"); }
            for (const auto& f : kvf[c]) pool->fptr.push_back(f.ptr);
            xcs_.push_back(std::move(pool));
        }
    }
    if (!ok) {
        xcs_.clear();
        std::size_t other = 0;
        if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); other = peer_->enable_expert_cache(bytes, reserve_bytes); }
        return other;
    }
    xc_of_layer_.assign(static_cast<std::size_t>(cfg_.L), nullptr);
    for (int l = lb_; l < le_; ++l) xc_of_layer_[static_cast<std::size_t>(l)] = xcs_[static_cast<std::size_t>(cls_of[static_cast<std::size_t>(l)])].get();
    xc_max_slot_ = cls_size.back();
    kvt_.reset();
    kvt_next_ = 0x7fffffff;
    for (auto& slot : lanes_) {
        slot.kvt.reset();
        slot.kvt_next = 0x7fffffff;
    }
    {
        std::size_t nf = 0;
        for (const auto& v : kvf) nf += v.size();
        if (nf > 0) {
            const int n_kv_lanes = lanes_.empty() ? 1 : num_lanes_;
            bool first_opt = false, verbose_opt = false, never_opt = false;
            if (const char* e = std::getenv("STARLIGHT_FN_KV_SLOTS_FIRST")) first_opt = e[0] == '1';
            if (const char* e = std::getenv("STARLIGHT_FN_KV_SLOTS_LOG")) verbose_opt = e[0] == '1';
            if (const char* e = std::getenv("STARLIGHT_FN_KV_SLOTS_NEVER")) never_opt = e[0] == '1';
            const char* poison = std::getenv("STARLIGHT_FN_KV_POISON");
            if (poison) cuda_ok(cudaStreamSynchronize(stream_), "sync");
            std::vector<std::unique_ptr<KvTail>> per_lane(static_cast<std::size_t>(n_kv_lanes));
            for (int l = 0; l < n_kv_lanes; ++l) {
                per_lane[static_cast<std::size_t>(l)] = std::make_unique<KvTail>();
                per_lane[static_cast<std::size_t>(l)]->first = first_opt;
                per_lane[static_cast<std::size_t>(l)]->verbose = verbose_opt;
                per_lane[static_cast<std::size_t>(l)]->never = never_opt;
            }
            for (std::size_t c = 0; c < kvf.size(); ++c)
                for (std::size_t j = 0; j < kvf[c].size(); ++j) {
                    const int l = std::clamp(kvf[c][j].lane, 0, n_kv_lanes - 1);
                    per_lane[static_cast<std::size_t>(l)]->slots.push_back({xcs_[c].get(), xcs_[c]->n_primary + static_cast<int>(j), kvf[c][j].thr});
                    if (poison) cuda_ok(cudaMemset(kvf[c][j].ptr, static_cast<int>(std::strtol(poison, nullptr, 16)) & 0xff, cls_size[c]), "kv tail poison");
                }
            std::size_t total_bytes = 0;
            int min_thr = 0x7fffffff, max_thr = 0;
            for (int l = 0; l < n_kv_lanes; ++l) {
                auto& K = per_lane[static_cast<std::size_t>(l)];
                if (K->slots.empty()) continue;
                std::stable_sort(K->slots.begin(), K->slots.end(), [](const KvTail::Slot& a, const KvTail::Slot& b) { return a.thr < b.thr; });
                for (const auto& sl : K->slots) {
                    if (!K->never) sl.pool->foreign_activate(sl.s, !K->first);
                    K->bytes += sl.pool->slot_bytes;
                }
                K->planes = kvf_planes;
                total_bytes += K->bytes;
                min_thr = std::min(min_thr, K->slots.front().thr);
                max_thr = std::max(max_thr, K->slots.back().thr);
                const int next_thr = K->never ? 0x7fffffff : K->slots.front().thr;
                if (l == cur_lane_) {
                    kvt_next_ = next_thr;
                    kvt_ = std::move(K);
                } else {
                    lanes_[static_cast<std::size_t>(l)].kvt_next = next_thr;
                    lanes_[static_cast<std::size_t>(l)].kvt = std::move(K);
                }
            }
            std::fprintf(stderr, "flash_next: KV-tail expert slots: %zu slots (%.2f GiB) in the tails of %d KV planes (first positions %d..%d), taken back when the context comes within %d positions of one (STARLIGHT_FN_KV_SLOTS=0 disables)\n", nf,
                         double(total_bytes) / 1073741824.0, kvf_planes, min_thr, max_thr, kvt_soft_);
        }
    }
    {
        const char* pol = std::getenv("STARLIGHT_FN_CACHE_POLICY");
        const bool want_lfu = pol ? std::string(pol) == "lfu" : kCachePolicyDefaultLfu;
        double hl = 12.0;
        if (const char* e = std::getenv("STARLIGHT_FN_CACHE_HALFLIFE")) hl = std::max(0.5, std::atof(e));
        int win = 384;
        if (const char* e = std::getenv("STARLIGHT_FN_CACHE_LFU_WINDOW")) win = std::max(8, std::atoi(e));
        const double nown = double(le_ - lb_);
        const double per_call = std::pow(0.5, 1.0 / (hl * nown));
        lfu_decay_.assign(static_cast<std::size_t>(hl * nown * 6.0) + 1, 0.f);
        double f = 1.0;
        for (auto& d : lfu_decay_) {
            d = static_cast<float>(f);
            f *= per_call;
        }
        for (auto& pool : xcs_) {
            pool->lfu = want_lfu;
            pool->lfu_window = win;
            pool->decay = &lfu_decay_;
        }
        if (want_lfu) std::fprintf(stderr, "flash_next: expert cache replacement = decayed LFU (half-life %.1f windows, %d tail candidates)\n", hl, win);
    }
    pf_.reset();
    { const char* e = std::getenv("STARLIGHT_FN_PREFETCH"); if (!(e && e[0] == '0')) set_prefetch_stage(true); }
    std::size_t total_bytes = 0;
    int total_slots = 0;
    std::string desc;
    for (std::size_t c = 0; c < cls_size.size(); ++c) {
        total_bytes += std::size_t(n_slots[c]) * cls_size[c];
        total_slots += n_slots[c];
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s%.2f MB x %d (%d layers)", c ? ", " : "", double(cls_size[c]) / 1e6, n_slots[c], cls_layers[c]);
        desc += buf;
    }
    std::fprintf(stderr, "flash_next: expert cache = %d slots in %zu size classes [%s] = %.2f GiB (free %.2f GiB of %.2f before; reserve %.0f MiB)%s\n", total_slots, cls_size.size(),
                 desc.c_str(), double(total_bytes) / 1073741824.0, double(free_b) / 1073741824.0, double(total_b) / 1073741824.0, double(reserve_bytes) / 1048576.0,
                 (lb_ > 0 || le_ < cfg_.L) ? (std::string(" [pipeline stage: layers ") + std::to_string(lb_) + ".." + std::to_string(le_ - 1) + ", device " + std::to_string(opt_.device) + "]").c_str() : "");
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); total_bytes += peer_->enable_expert_cache(bytes, reserve_bytes); }
    return total_bytes;
}

CacheStats Engine::cache_stats() const {
    CacheStats c;
    for (const auto& p : xcs_) {
        c.slots += static_cast<std::uint64_t>(p->n_slots - p->n_retired_f);
        c.slot_bytes = std::max<std::uint64_t>(c.slot_bytes, p->slot_bytes);
        c.hits += p->hits;
        c.misses += p->misses;
        c.overflow += p->overflow;
        c.spec_filled += p->spec_filled;
        c.spec_used += p->spec_used;
        c.spec_wasted += p->spec_wasted;
        c.spec_bytes += p->spec_bytes;
        for (int r = 0; r < 16; ++r) { c.rank_filled[r] += p->rank_filled[r]; c.rank_used[r] += p->rank_used[r]; c.rank_wasted[r] += p->rank_wasted[r]; }
        for (int q = 0; q < 8; ++q) { c.conf_filled[q] += p->conf_filled[q]; c.conf_used[q] += p->conf_used[q]; c.conf_wasted[q] += p->conf_wasted[q]; }
        c.prefetch_batches += p->prefetch_batches;
    }
    c.size_classes = static_cast<int>(xcs_.size());
    if (ha_) {
        c.arena_slots = static_cast<std::uint64_t>(ha_->n_slots);
        c.arena_allocated = static_cast<std::uint64_t>(ha_->grown_slots.load());
        c.arena_demand_hits = ha_->demand_hits;
        c.arena_demand_stages = ha_->demand_stages;
        c.arena_pf_hits = ha_->pf_hits;
        c.arena_pf_stages = ha_->pf_stages;
        c.arena_pf_pageable = ha_->pf_pageable;
        c.arena_warm_staged = ha_->warm_staged;
        c.arena_warm_used = ha_->warm_used;
        c.arena_warm_wasted = ha_->warm_wasted;
    }
    return c;
}

#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
Engine::LayerState& Engine::state(int i) { return state_pass(i, 0); }

Engine::LayerState& Engine::state_pass(int i, int pass) {
    const int key = (pass == 0) ? i : (i + pass * cfg_.L);
    auto it = states_.find(key);
#else
Engine::LayerState& Engine::state(int i) {
    const int key = i;
    auto it = states_.find(key);
#endif
    if (it != states_.end()) return *it->second;
    auto st = std::make_unique<LayerState>();
    const int S = cfg_.stream_elems();
    if (cfg_.is_qsa(i)) {
        const std::size_t rows = std::size_t(cfg_.KV) * opt_.max_ctx;
        const std::size_t n = rows * k::kv_row_bytes(kv_dtype_, cfg_.hd), ns = rows * k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
        kv_data_alloc(*st, n);
        if (ns) {
            st->ksc = DeviceBuffer(ns);
            st->vsc = DeviceBuffer(ns);
            kv_bytes_ += 2 * ns;
        }
#if defined(STARLIGHT_FN_QSA_INDEX)
        if (qsa_index_ && kv_dtype_ != k::kKvF32) {
            auto lw = layers_.find(i);
            if (lw != layers_.end() && lw->second->idx_qk.d) idx_alloc(*st);
        }
#endif
    } else {
        const int conv_c = 2 * cfg_.ssm_Hk * cfg_.ssm_dk + cfg_.ssm_Hv * cfg_.ssm_dv;
        st->S = DeviceBuffer(std::size_t(cfg_.ssm_Hv) * cfg_.ssm_dk * cfg_.ssm_dv * sizeof(float));
        st->conv = DeviceBuffer(std::size_t(conv_c) * (cfg_.ssm_K - 1) * sizeof(float));
        cuda_ok(cudaMemset(st->S.data(), 0, st->S.size()), "zero S");
        cuda_ok(cudaMemset(st->conv.data(), 0, st->conv.size()), "zero conv");
    }
    if (cfg_.has_ple(i)) {
        st->ple_hist = DeviceBuffer(std::size_t(S) * cfg_.ple_ngram * (cfg_.ple_conv_k - 1) * sizeof(float));
        cuda_ok(cudaMemset(st->ple_hist.data(), 0, st->ple_hist.size()), "zero ple hist");
    }
    return *states_.emplace(key, std::move(st)).first->second;
}

void Engine::kv_data_alloc(LayerState& st, std::size_t plane_bytes) {
    std::vector<starlight::HostBackedRange> host;
    if (opt_.kv_host_from > 0) {
        const std::size_t gran = starlight::HostTierBacking::granularity();
        const std::size_t head_bytes = std::size_t(opt_.max_ctx) * k::kv_row_bytes(kv_dtype_, cfg_.hd), row_bytes = k::kv_row_bytes(kv_dtype_, cfg_.hd);
        for (int h = 0; h < cfg_.KV; ++h) {
            const std::size_t lo = std::size_t(h) * head_bytes + std::size_t(opt_.kv_host_from) * row_bytes, hi = (std::size_t(h) + 1) * head_bytes;
            const std::size_t a = (lo + gran - 1) / gran * gran, b = hi / gran * gran;
            if (b > a) host.push_back({a, b - a});
        }
    }
    if (host.empty()) {
        st.kc = DeviceBuffer(plane_bytes);
        st.vc = DeviceBuffer(plane_bytes);
        kv_bytes_ += 2 * plane_bytes;
        return;
    }
    for (DeviceBuffer* plane : {&st.kc, &st.vc}) {
        auto backing = std::make_unique<starlight::HostTierBacking>(plane_bytes, host);
#if defined(STARLIGHT_FN_PG_CORE)
        for (const auto& r : host) (void)fn_host_lock_say("the KV host tier rows", static_cast<std::uint8_t*>(backing->base()) + r.offset, r.bytes);
#endif
        *plane = DeviceBuffer::view(backing->base(), plane_bytes);
        kv_bytes_ += backing->device_bytes();
        kv_host_bytes_ += backing->host_bytes();
        ++kv_host_planes_;
        st.kv_backing.push_back(std::move(backing));
    }
    st.kv_host = std::move(host);
}

void Engine::kv_tier_zero_hosted() {
    if (kv_host_bytes_ == 0) return;
    cuda_ok(cudaStreamSynchronize(stream_), "kv tier sabotage: sync");
    std::size_t zeroed = 0;
    auto one = [&](LayerState& st) {
        for (auto& backing : st.kv_backing)
            for (const auto& r : st.kv_host) {
                cuda_ok(cudaMemset(static_cast<std::uint8_t*>(backing->base()) + r.offset, 0, r.bytes), "kv tier sabotage: zero the hosted rows");
                zeroed += r.bytes;
            }
    };
    for (auto& [li, st] : states_) one(*st);
    if (mtp_) one(mtp_->st);
    cuda_ok(cudaDeviceSynchronize(), "kv tier sabotage: sync");
    std::fprintf(stderr, "flash_next: *** SABOTAGE kvtier_zero_hosted: %.1f MiB of hosted K/V rows zeroed after the prefill ***\n", double(zeroed) / 1048576.0);
}

std::uint64_t Engine::kv_host_compute_digest(int pos, bool& any) const {
    const std::size_t row_bytes = k::kv_row_bytes(kv_dtype_, cfg_.hd);
    if (opt_.max_ctx <= 0 || row_bytes == 0) return 0;
    const std::size_t head_bytes = std::size_t(opt_.max_ctx) * row_bytes;
    std::uint64_t h = 14695981039346656037ULL;
    std::uint8_t buf[64];
    auto hash_state = [&](const LayerState& st) {
        for (const auto& backing : st.kv_backing) {
            for (const auto& r : st.kv_host) {
                const int first_row = static_cast<int>((r.offset % head_bytes) / row_bytes);
                if (pos <= first_row) continue;
                const std::size_t avail = std::min(r.bytes, std::size_t(pos - first_row) * row_bytes);
                if (avail == 0) continue;
                const std::size_t n = std::min<std::size_t>(sizeof(buf), avail);
                const std::size_t offs[4] = {0, avail / 3, (2 * avail) / 3, avail - n};
                for (std::size_t k = 0; k < 4; ++k) {
                    if (k > 0 && offs[k] == offs[k - 1]) continue;
                    cuda_ok(cudaMemcpy(buf, static_cast<const std::uint8_t*>(backing->base()) + r.offset + offs[k], n, cudaMemcpyDeviceToHost), "kv host digest: read");
                    for (std::size_t i = 0; i < n; ++i) {
                        h ^= buf[i];
                        h *= 1099511628211ULL;
                    }
                }
                any = true;
            }
        }
    };
    for (const auto& [li, st] : states_) hash_state(*st);
    if (mtp_) hash_state(mtp_->st);
    return h;
}

void Engine::kv_host_arm_digest() {
    if (kv_host_digest_valid_ || kv_host_bytes_ == 0 || opt_.kv_host_from <= 0) return;
    const int pos = static_cast<int>(hist_.size()) - (cfg_.ple_ngram - 1);
    if (pos <= opt_.kv_host_from) return;
    cuda_ok(cudaStreamSynchronize(stream_), "kv host digest: sync");
    bool any = false;
    const std::uint64_t h = kv_host_compute_digest(pos, any);
    if (any) {
        kv_host_digest_ = h;
        kv_host_digest_pos_ = pos;
        kv_host_digest_valid_ = true;
        kv_host_checks_ = 0;
    }
}

void Engine::kv_host_check_digest() const {
    if (!kv_host_digest_valid_ || kv_host_bytes_ == 0 || opt_.kv_host_from <= 0) return;
    const int n = kv_host_checks_++;
    if (n > 0 && (n & 15) != 0) return;
    cuda_ok(cudaStreamSynchronize(stream_), "kv host digest: sync");
    bool any = false;
    const std::uint64_t h = kv_host_compute_digest(kv_host_digest_pos_, any);
    if (h != kv_host_digest_) {
        fail("kv host tier: hosted K/V rows failed integrity check after prefill");
    }
}

void Engine::prepare_routed_q8(const float* h, int D, int T, void* q8, int gu_type) {
    if (!trellis::type_id(gu_type)) return;
    if (!vendored_quant_ && k::tq_rot_q81(h, D, T, q8, reinterpret_cast<void*>(stream_))) return;
    constexpr int kRotSlice = 256;
    const std::size_t need = std::size_t(D) * std::size_t(kRotSlice) * sizeof(float);
    if (trellis_rot_.size() < need) trellis_rot_ = DeviceBuffer(need);
    trellis::requantize_routed_input(h, D, T, q8, vendored_quant_, stream_, trellis_rot_.data(), kRotSlice);
}

void Engine::quantize(const float* x, int n_in, int T) {
    const float* const pre = q8_of_;
    q8_of_ = nullptr;
    if (pre == x && n_in == cfg_.D) return;
    HP("quantize");
    if (vendored_quant_) bk::native_quantize_q8_1(x, sc_->q8.data(), n_in, T, reinterpret_cast<void*>(stream_));
    else k::quantize_q8_1(x, sc_->q8.data(), n_in * T, stream_);
    if (trace_ && trace_->capture_q8) {
        const std::size_t bytes = bk::native_q8_1_bytes(n_in, T);
        cuda_ok(cudaStreamSynchronize(stream_), "q8 capture sync");
        std::vector<float> in(std::size_t(n_in) * T);
        std::vector<std::uint8_t> codes(bytes);
        cuda_ok(cudaMemcpy(in.data(), x, in.size() * sizeof(float), cudaMemcpyDeviceToHost), "q8 capture x");
        cuda_ok(cudaMemcpy(codes.data(), sc_->q8.data(), bytes, cudaMemcpyDeviceToHost), "q8 capture codes");
        trace_->q8_inputs.push_back(std::move(in));
        trace_->q8_codes.push_back(std::move(codes));
    }
}

void Engine::matvec(const QMat& m, const void* q8, float* y, int T) {
    HP("matvec");
    void* st = reinterpret_cast<void*>(stream_);
#if defined(STARLIGHT_FN_DENSE_DECODE)
    if ((dd_mask_ & 1) && m.type == 23 && T <= kT && k::dense_iq4_xs_mmvq(m.d, q8, y, m.n_in, m.n_out, T, stream_)) return;
    if ((dd_mask_ & 16) && m.type == 20 && T <= kT && k::dense_iq4_nl_mmvq(m.d, q8, y, m.n_in, m.n_out, T, stream_)) return;
    if ((dd_mask_ & 64) && (m.type == 12 || m.type == 13 || m.type == 14) && T >= 1 && k::dense_kquant_mmvq(m.type, m.d, q8, y, m.n_in, m.n_out, T, stream_)) return;
    if ((dd_mask_ & 64) && m.type == 8 && T >= 1 && k::dense_q8_0_mmvq(m.d, q8, y, m.n_in, m.n_out, T, stream_)) return;
#endif
    if (bk::native_mmvq_supported(m.type)) bk::native_mmvq(m.type, m.d, q8, y, m.n_in, m.n_out, T, st);
    else bk::iq_mmvq(m.type, m.d, q8, y, m.n_in, m.n_out, T, st);
}

void Engine::sync_copy(std::vector<float>& dst, const float* dev, std::size_t n) {
    dst.resize(n);
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    cuda_ok(cudaMemcpy(dst.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost), "trace copy");
}

void Engine::hc_pre(const HcWeights& hc, const float* x, int T, float* mixed, float* inj, bool want_q8) {
    HP("hc_pre");
    auto& s = *sc_;
    const int D = cfg_.D, S = cfg_.stream_elems();
    const float alpha_d = 1.f / static_cast<float>((sab("hc_alpha") || (T == 1 && sab("hc_alpha_t1"))) ? cfg_.HC + 1 : cfg_.HC);
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8)
    if (hc.down8.q) {
        const bool q8_here = want_q8 && fuse_ && !trace_ && !vendored_quant_;
        if (T <= hc_fused_max_t_ && hc_fused_ && cfg_.HC == 4 &&
            k::hc_pre_fused_fp8(hc.down8.q, hc.down8.sc, hc.up8.q, hc.up8.sc, inj ? hc.inject.d : nullptr, hc.norm, x, mixed, inj, s.hc_a.as<float>(), s.hc_n.as<float>(), T, D, cfg_.rank,
                                eps(), alpha_d, 1.f / static_cast<float>(cfg_.HC), stream_, q8_here ? s.q8.data() : nullptr)) {
            if (q8_here) q8_of_ = mixed;
            return;
        }
        k::grouped_rmsnorm(x, hc.norm, s.hc_n.as<float>(), T, cfg_.HC, D, eps(), stream_);
        k::gemv_fp8blk(hc.down8.q, hc.down8.sc, s.hc_n.as<float>(), s.hc_a.as<float>(), S, cfg_.rank, T, alpha_d, k::Act::Silu, stream_);
        k::gemv_fp8blk(hc.up8.q, hc.up8.sc, s.hc_a.as<float>(), s.hc_g.as<float>(), cfg_.rank, S, T, 1.f, k::Act::Sigmoid, stream_);
        k::hc_combine(s.hc_g.as<float>(), s.hc_n.as<float>(), mixed, T, D, stream_);
        if (inj) k::gemv_bf16(hc.inject.d, s.hc_n.as<float>(), inj, S, cfg_.HC, T, 1.f / static_cast<float>(cfg_.HC), k::Act::TwoSigmoid, stream_);
        return;
    }
#endif
    if (T <= hc_fused_max_t_ && hc_fused_ && cfg_.HC == 4 &&
        k::hc_pre_fused(hc.down.d, hc.up.d, inj ? hc.inject.d : nullptr, hc.norm, x, mixed, inj, s.hc_a.as<float>(), s.hc_n.as<float>(), T, D, cfg_.rank, eps(), alpha_d,
                        1.f / static_cast<float>(cfg_.HC), stream_)) {
        if (hc_check_ && T == 1 && hc_check_tag_.size() < 65536) {
            const std::size_t n = hc_check_tag_.size();
            hc_check_tag_.push_back(cur_layer_);
            k::grouped_rmsnorm(x, hc.norm, s.hc_n.as<float>(), 1, cfg_.HC, D, eps(), stream_);
            k::gemv_bf16(hc.down.d, s.hc_n.as<float>(), s.hc_a.as<float>(), S, cfg_.rank, 1, alpha_d, k::Act::Silu, stream_);
            k::gemv_bf16(hc.up.d, s.hc_a.as<float>(), s.hc_g.as<float>(), cfg_.rank, S, 1, 1.f, k::Act::Sigmoid, stream_);
            k::hc_combine(s.hc_g.as<float>(), s.hc_n.as<float>(), s.chk_mixed.as<float>(), 1, D, stream_);
            if (inj) k::gemv_bf16(hc.inject.d, s.hc_n.as<float>(), s.chk_inj.as<float>(), S, cfg_.HC, 1, 1.f / static_cast<float>(cfg_.HC), k::Act::TwoSigmoid, stream_);
            k::hc_cmp(mixed, s.chk_mixed.as<float>(), inj, inj ? s.chk_inj.as<float>() : nullptr, D, s.chk_st.as<float>() + 6 * n, stream_);
        }
        return;
    }
    k::grouped_rmsnorm(x, hc.norm, s.hc_n.as<float>(), T, cfg_.HC, D, eps(), stream_);
    k::gemv_bf16(hc.down.d, s.hc_n.as<float>(), s.hc_a.as<float>(), S, cfg_.rank, T, alpha_d, k::Act::Silu, stream_);
    k::gemv_bf16(hc.up.d, s.hc_a.as<float>(), s.hc_g.as<float>(), cfg_.rank, S, T, 1.f, k::Act::Sigmoid, stream_);
    k::hc_combine(s.hc_g.as<float>(), s.hc_n.as<float>(), mixed, T, D, stream_);
    if (inj) k::gemv_bf16(hc.inject.d, s.hc_n.as<float>(), inj, S, cfg_.HC, T, 1.f / static_cast<float>(cfg_.HC), k::Act::TwoSigmoid, stream_);
}

void Engine::apply_image_rows(float* mixed, int pos_abs, int T) {
    for (const ImageSpan& sp : img_spans_) {
        const int lo = std::max(pos_abs, sp.begin), hi = std::min(pos_abs + T, sp.begin + sp.n);
        if (lo >= hi) continue;
        cuda_ok(cudaMemcpyAsync(mixed + std::size_t(lo - pos_abs) * cfg_.D, sp.rows + std::size_t(lo - sp.begin) * cfg_.D, std::size_t(hi - lo) * cfg_.D * sizeof(float), cudaMemcpyHostToDevice, stream_), "image rows");
    }
}

void Engine::embed(const std::int32_t* tokens, int T, float* x_dev) {
    if (T < 1 || T > kT) fail("embed: T must be 1.." + std::to_string(kT));
    if (!head_) fail("embed: this pipeline stage has no embedding (only the stage that owns layer 0 does)");
    auto& s = *sc_;
    const int pos_abs = static_cast<int>(hist_.size()) - (cfg_.ple_ngram - 1);
    hist_append(tokens, T);
    if (peer_ && !(pipe_ && pipe_->running)) { tp_quiesce(); peer_->hist_append(tokens, T); }
    cuda_ok(cudaMemcpyAsync(s.tok.data(), tokens, std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "tokens");
#if defined(STARLIGHT_FN_DENSE_DECODE)
    if (!k::embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, s.tok.as<std::int32_t>(), T, cfg_.D, s.mixed.as<float>(), stream_))
#endif
    bk::iq_embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, s.tok.as<std::int32_t>(), T, cfg_.D, s.mixed.as<float>(),
                      reinterpret_cast<void*>(stream_));
    apply_image_rows(s.mixed.as<float>(), pos_abs, T);
    k::hc_expand(x_dev, s.mixed.as<float>(), T, cfg_.D, stream_);
    if (ple_pf_embed_ && ple_table_ && !cfg_.ple_layers.empty()) {
        const auto ids = ple_ids(T, static_cast<int>(hist_.size()) - T - (cfg_.ple_ngram - 1));
        ple_prefetch(ids.data(), ids.size());
    }
}

bool Engine::embed_chunk_batched(const std::int32_t* tokens, int C, float* x_dev) {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_CHUNK_EMBED_BATCH");
        return !(e && e[0] == '0');
    }();
    if (!on || !head_ || !ck_ || C < 2 * kT) return false;
    auto& c = *ck_;
    const std::size_t D = static_cast<std::size_t>(cfg_.D);
    if (c.h.size() < std::size_t(C) * D * sizeof(float) || c.ids.size() < std::size_t(C) * sizeof(std::int32_t)) return false;
    const int pos_abs = static_cast<int>(hist_.size()) - (cfg_.ple_ngram - 1);
    hist_append(tokens, C);
    if (peer_ && !(pipe_ && pipe_->running)) { tp_quiesce(); peer_->hist_append(tokens, C); }
    cuda_ok(cudaMemcpyAsync(c.ids.data(), tokens, std::size_t(C) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "chunk tokens");
#if defined(STARLIGHT_FN_DENSE_DECODE)
    if (!k::embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, c.ids.as<std::int32_t>(), C, cfg_.D, c.h.as<float>(), stream_))
#endif
    bk::iq_embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, c.ids.as<std::int32_t>(), C, cfg_.D, c.h.as<float>(), reinterpret_cast<void*>(stream_));
    apply_image_rows(c.h.as<float>(), pos_abs, C);
    k::hc_expand(x_dev, c.h.as<float>(), C, cfg_.D, stream_);
    return true;
}

void Engine::hist_append(const std::int32_t* tokens, int T) {
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= cfg_.vocab) fail("embed: token id out of range");
        std::int64_t tok = tokens[t];
        if (!cfg_.vocab_old_ids.empty()) {
            tok = cfg_.vocab_old_ids[static_cast<std::size_t>(tok)];
            if (tok < 0 || tok > 0xFFFFFFF0ll) fail("embed: token id " + std::to_string(tokens[t]) + " is a pad row of the pruned vocabulary");
        }
        const std::int64_t n = static_cast<std::int64_t>(hist_.size());
        prev_eos_.push_back(last_eos_);
        hist_.push_back(tok);
        if (tok == cfg_.ple_eos) last_eos_ = n;
    }
}

void Engine::restore_rope_dirty() {
    if (rope_dirty_from_ < 0 || rope_dirty_to_ <= rope_dirty_from_) {
        dev_img_gen_ = 0;
        rope_dirty_from_ = -1;
        rope_dirty_to_ = -1;
        return;
    }
    const int half = cfg_.rd / 2, first = rope_dirty_from_;
    const std::size_t n = static_cast<std::size_t>(rope_dirty_to_ - first) * half;
    cuda_ok(cudaMemcpyAsync(rope_cos_.as<float>() + static_cast<std::size_t>(first) * half,
                            rope_cos_h_.data() + static_cast<std::size_t>(first) * half, n * sizeof(float), cudaMemcpyHostToDevice, stream_),
            "plain rope cos");
    cuda_ok(cudaMemcpyAsync(rope_sin_.as<float>() + static_cast<std::size_t>(first) * half,
                            rope_sin_h_.data() + static_cast<std::size_t>(first) * half, n * sizeof(float), cudaMemcpyHostToDevice, stream_),
            "plain rope sin");
    dev_img_gen_ = 0;
    rope_dirty_from_ = -1;
    rope_dirty_to_ = -1;
}

void Engine::ensure_rope_range(int pos0, int T) {
    if (img_gen_ == 0 && dev_img_gen_ == 0) return;
    if (img_gen_ == 0) {
        restore_rope_dirty();
        return;
    }
    if (rope_cos_h_.empty()) return;
    const int req_from = std::max(img_first_, pos0);
    const int req_to = std::min(opt_.max_ctx, pos0 + T);
    if (dev_img_gen_ == img_gen_ && (req_from >= req_to || (rope_dirty_from_ <= req_from && req_to <= rope_dirty_to_))) {
        return;
    }
    if (dev_img_gen_ != 0 && (dev_img_gen_ != img_gen_ || (req_from < req_to && (req_to < rope_dirty_from_ || req_from > rope_dirty_to_)))) {
        restore_rope_dirty();
    }
    if (req_from >= req_to) return;
    const int half = cfg_.rd / 2;
    auto upload_slice = [&](int u0, int u1) {
        if (u0 >= u1) return;
        const int img_u1 = std::min(u1, img_last_end_);
        if (u0 < img_u1) {
            const std::size_t n = static_cast<std::size_t>(img_u1 - u0) * half;
            const std::size_t src_off = static_cast<std::size_t>(u0 - img_first_) * half;
            const std::size_t dst_off = static_cast<std::size_t>(u0) * half;
            cuda_ok(cudaMemcpyAsync(rope_cos_.as<float>() + dst_off, img_cos_.data() + src_off, n * sizeof(float), cudaMemcpyHostToDevice, stream_), "image rope cos");
            cuda_ok(cudaMemcpyAsync(rope_sin_.as<float>() + dst_off, img_sin_.data() + src_off, n * sizeof(float), cudaMemcpyHostToDevice, stream_), "image rope sin");
        }
        const int txt_u0 = std::max(u0, img_last_end_);
        if (txt_u0 < u1) {
            const std::size_t n = static_cast<std::size_t>(u1 - txt_u0) * half;
            const std::size_t src_off = static_cast<std::size_t>(txt_u0 - img_delta_) * half;
            const std::size_t dst_off = static_cast<std::size_t>(txt_u0) * half;
            cuda_ok(cudaMemcpyAsync(rope_cos_.as<float>() + dst_off, rope_cos_h_.data() + src_off, n * sizeof(float), cudaMemcpyHostToDevice, stream_), "image shift rope cos");
            cuda_ok(cudaMemcpyAsync(rope_sin_.as<float>() + dst_off, rope_sin_h_.data() + src_off, n * sizeof(float), cudaMemcpyHostToDevice, stream_), "image shift rope sin");
        }
    };
    if (dev_img_gen_ == img_gen_) {
        if (req_from < rope_dirty_from_) {
            upload_slice(req_from, rope_dirty_from_);
            rope_dirty_from_ = req_from;
        }
        if (req_to > rope_dirty_to_) {
            upload_slice(rope_dirty_to_, req_to);
            rope_dirty_to_ = req_to;
        }
    } else {
        upload_slice(req_from, req_to);
        dev_img_gen_ = img_gen_;
        rope_dirty_from_ = req_from;
        rope_dirty_to_ = req_to;
    }
}

void Engine::set_images(const std::vector<ImageSpan>& spans) {
    clear_images();
    if (spans.empty()) return;
    if (rope_cos_h_.empty()) fail("set_images: the engine was started without image input (EngineOptions::vision)");
    const int half = cfg_.rd / 2, max_ctx = opt_.max_ctx;
    if (cfg_.rope_sections.size() < 3) fail("set_images: rope.dimension_sections needs three sections");
    const int sec_h = cfg_.rope_sections[1], sec_w = cfg_.rope_sections[2];
    std::vector<vision::Span> vs;
    int delta = 0;
    for (const ImageSpan& sp : spans) {
        if (!sp.rows) fail("set_images: a span has no rows");
        vs.push_back(vision::Span{sp.begin, sp.n, sp.nx, sp.ny});
        delta += sp.n - std::max(sp.nx, sp.ny);
    }
    const int first = spans.front().begin;
    const int last_end = spans.back().begin + spans.back().n;
    if (last_end > max_ctx) fail("set_images: pictures extend past max_ctx");
    std::vector<vision::Pos3> pos;
    try {
        pos = vision::row_positions(vs, first, last_end);
    } catch (const std::invalid_argument& e) {
        fail(std::string("set_images: ") + e.what());
    }
    const std::size_t rows = static_cast<std::size_t>(last_end - first);
    std::vector<float> cs(rows * half), sn(rows * half);
    std::vector<double> inv(static_cast<std::size_t>(half));
    std::vector<int> stream(static_cast<std::size_t>(half));
    for (int j = 0; j < half; ++j) {
        inv[static_cast<std::size_t>(j)] = 1.0 / std::pow(cfg_.theta, static_cast<double>(2 * j) / static_cast<double>(cfg_.rd));
        stream[static_cast<std::size_t>(j)] = vision::pair_stream(j, sec_h, sec_w);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const vision::Pos3 p = pos[r];
        if (p.t == p.h && p.t == p.w) {
            std::memcpy(cs.data() + r * half, rope_cos_h_.data() + static_cast<std::size_t>(p.t) * half, static_cast<std::size_t>(half) * sizeof(float));
            std::memcpy(sn.data() + r * half, rope_sin_h_.data() + static_cast<std::size_t>(p.t) * half, static_cast<std::size_t>(half) * sizeof(float));
            continue;
        }
        for (int j = 0; j < half; ++j) {
            const int s = stream[static_cast<std::size_t>(j)];
            const double ang = static_cast<double>(s == 1 ? p.h : s == 2 ? p.w : p.t) * inv[static_cast<std::size_t>(j)];
            cs[r * half + j] = static_cast<float>(std::cos(ang));
            sn[r * half + j] = static_cast<float>(std::sin(ang));
        }
    }
    img_first_ = first;
    img_last_end_ = last_end;
    img_delta_ = delta;
    img_cos_ = std::move(cs);
    img_sin_ = std::move(sn);
    img_spans_ = spans;
    img_gen_ = ++img_gen_next_;
    if (peer_ && !sab("tp_img_nopeer")) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->set_images(spans); }
}

void Engine::clear_images() {
    img_spans_.clear();
    img_gen_ = 0;
    img_first_ = -1;
    img_last_end_ = 0;
    img_delta_ = 0;
    img_cos_.clear();
    img_sin_.clear();
    if (peer_ && !sab("tp_img_nopeer") && !sab("tp_img_noclear")) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->clear_images(); }
    if (rope_dirty_from_ < 0) {
        dev_img_gen_ = 0;
        rope_dirty_to_ = -1;
        return;
    }
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    restore_rope_dirty();
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
}

std::vector<std::int64_t> Engine::ple_ids(int T, int pos0) const { return ple_ids_of(hist_, prev_eos_, T, pos0); }

std::vector<std::int64_t> Engine::ple_ids_of(const std::vector<std::int64_t>& hist, const std::vector<std::int64_t>& prev_eos, int T, int pos0) const {
    const int ng = cfg_.ple_ngram, hp = cfg_.ple_hp;
    const std::int64_t eos = cfg_.ple_eos;
    auto shifted = [&](int sh, std::int64_t q) -> std::int64_t {
        if (sh == 0) return hist[static_cast<std::size_t>(q)];
        const bool ok = (q - (prev_eos[static_cast<std::size_t>(q)] + 1) >= sh) && (q - sh >= 0);
        return ok ? hist[static_cast<std::size_t>(q - sh)] : eos;
    };
    std::vector<std::int64_t> ids(static_cast<std::size_t>(T) * (ng - 1) * hp);
    for (int t = 0; t < T; ++t) {
        const std::int64_t q = static_cast<std::int64_t>(pos0) + t + (ng - 1);
        if (q >= static_cast<std::int64_t>(hist.size())) fail("ple: token history is shorter than the positions asked for (call embed first)");
        for (int g = 2; g <= ng; ++g) {
            std::int64_t mixed = 0;
            if (__builtin_mul_overflow(shifted(0, q), cfg_.ple_mult[0], &mixed)) fail("ple: hash product overflows int64");
            for (int j = 1; j < g; ++j) {
                std::int64_t term = 0;
                if (__builtin_mul_overflow(shifted(j, q), cfg_.ple_mult[static_cast<std::size_t>(j)], &term)) fail("ple: hash product overflows int64");
                mixed ^= term;
            }
            for (int j = 0; j < hp; ++j) {
                const int hh = (g - 2) * hp + j;
                ids[static_cast<std::size_t>(t) * (ng - 1) * hp + hh] = mixed % cfg_.ple_sizes[static_cast<std::size_t>(hh)] + cfg_.ple_offs[static_cast<std::size_t>(hh)];
            }
        }
    }
    return ids;
}

const std::uint8_t* Engine::ple_row_ptr(std::int64_t row) const {
    const std::size_t rb = ple_table_->row_bytes();
    if (!ple_patch_ids_.empty()) {
        const auto it = std::lower_bound(ple_patch_ids_.begin(), ple_patch_ids_.end(), row);
        if (it != ple_patch_ids_.end() && *it == row) return ple_patch_rows_.data() + static_cast<std::size_t>(it - ple_patch_ids_.begin()) * rb;
    }
    const auto& sg = ple_tab_.seg_of(static_cast<std::uint64_t>(row));
    if (sg.datap) return sg.datap + (static_cast<std::size_t>(row) - static_cast<std::size_t>(sg.first)) * sg.t->row_bytes();
    return ple_table_->data + static_cast<std::size_t>(row) * rb;
}

void Engine::ple_decode_row(std::int64_t row, float* out) const {
    if (!ple_f32_ids_.empty()) {
        const auto it = std::lower_bound(ple_f32_ids_.begin(), ple_f32_ids_.end(), row);
        if (it != ple_f32_ids_.end() && *it == row) {
            std::memcpy(out, ple_f32_rows_.data() + static_cast<std::size_t>(it - ple_f32_ids_.begin()) * static_cast<std::size_t>(cfg_.ple_row), static_cast<std::size_t>(cfg_.ple_row) * sizeof(float));
            ple_f32_hit_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        ple_f32_miss_.fetch_add(1, std::memory_order_relaxed);
    }
    if (!ple_patch_ids_.empty()) dequant_iq4_nl_row(ple_row_ptr(row), cfg_.ple_row, out);
    else ple_tab_.decode(static_cast<std::uint64_t>(row), out);
}

void Engine::ple_log_rows(const std::int64_t* ids, std::size_t n) {
    if (ple_rowlog_path_.empty()) return;
    for (std::size_t i = 0; i < n; ++i) ple_rowlog_.insert(ids[i]);
}

void Engine::ple_prefetch(const std::int64_t* ids, std::size_t n) const {
    const std::uint64_t rows = ple_nrows_;
    const std::uintptr_t page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    std::uintptr_t last0 = 0, last1 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || static_cast<std::uint64_t>(ids[i]) >= rows) continue;
        const std::uint8_t* sp = nullptr;
        std::size_t rb = 0;
        ple_tab_.span(static_cast<std::uint64_t>(ids[i]), &sp, &rb);
        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(sp);
        const std::uintptr_t p0 = a & ~(page - 1), p1 = (a + rb + page - 1) & ~(page - 1);
        if (p0 == last0 && p1 == last1) continue;
        (void)::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
        last0 = p0;
        last1 = p1;
    }
}

void Engine::ple_prefetch_chunk(int C, int pos0) {
    for (auto& t : ple_pf_threads_) t.join();
    ple_pf_threads_.clear();
    if (!ple_table_ || cfg_.ple_layers.empty()) return;
    auto ids = std::make_shared<std::vector<std::int64_t>>(ple_ids(C, pos0));
    constexpr int kThreads = 4;
    for (int k = 0; k < kThreads; ++k) {
        const std::size_t a = ids->size() * static_cast<std::size_t>(k) / kThreads, b = ids->size() * static_cast<std::size_t>(k + 1) / kThreads;
        ple_pf_threads_.emplace_back([this, ids, a, b] { ple_prefetch(ids->data() + a, b - a); });
    }
}

void Engine::ple_next_chunk(const std::int32_t* tokens, int n) {
    ple_hint_tok_ = n > 0 ? tokens : nullptr;
    ple_hint_n_ = n > 0 ? n : 0;
}


bool Engine::ple_ahead_issue(PleAhead& a, std::vector<std::int64_t>&& ids, int pos0, int rows) {
    auto& p = *pg_;
    const int D = cfg_.D, heads = (cfg_.ple_ngram - 1) * cfg_.ple_hp;
    a.join();
    a.pos0 = -1;
    for (const std::int64_t r : ids)
        if (r < 0 || static_cast<std::uint64_t>(r) >= ple_nrows_) return false;
    if (a.ev) cuda_ok(cudaEventSynchronize(a.ev), "ple ahead buffer");
    else cuda_ok(cudaEventCreateWithFlags(&a.ev, cudaEventDisableTiming), "ple ahead event");
    const std::size_t need = std::size_t(rows) * std::size_t(D);
    if (a.buf.n < need) a.buf = PinnedArray<float>(need);
    a.ids = std::move(ids);
    a.rows = rows;
    a.cb = p.cb;
    a.nsb = (rows + p.cb - 1) / p.cb;
    a.done.reset(new std::atomic<int>[static_cast<std::size_t>(a.nsb)]);
    for (int i = 0; i < a.nsb; ++i) a.done[static_cast<std::size_t>(i)].store(0, std::memory_order_relaxed);
    a.next_gather.store(0);
    a.next_pf.store(0);
    static const int npf = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_AHEAD_PF");
        return e ? std::max(0, std::atoi(e)) : 4;
    }();
    static const int nga = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_AHEAD_THREADS");
        return e ? std::max(1, std::atoi(e)) : 4;
    }();
    static const int delay_us = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_AHEAD_DELAY_US");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    static const bool idle_prio = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_AHEAD_IDLE");
        return !(e && e[0] == '0');
    }();
    PleAhead* ap = &a;
    for (int k = 0; k < npf; ++k)
        a.th.emplace_back([this, ap, heads] {
            if (idle_prio) {
                sched_param sp{};
                (void)::sched_setscheduler(0, SCHED_IDLE, &sp);
            }
            for (;;) {
                const int sb = ap->next_pf.fetch_add(1);
                if (sb >= ap->nsb) break;
                const std::size_t r0 = std::size_t(sb) * std::size_t(ap->cb), r1 = std::min<std::size_t>(std::size_t(ap->rows), r0 + std::size_t(ap->cb));
                ple_prefetch(ap->ids.data() + r0 * std::size_t(heads), (r1 - r0) * std::size_t(heads));
            }
        });
    for (int k = 0; k < nga; ++k)
        a.th.emplace_back([this, ap, heads, D] {
            if (idle_prio) {
                sched_param sp{};
                (void)::sched_setscheduler(0, SCHED_IDLE, &sp);
            }
            for (;;) {
                const int sb = ap->next_gather.fetch_add(1);
                if (sb >= ap->nsb) break;
                if (delay_us) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                const std::size_t r0 = std::size_t(sb) * std::size_t(ap->cb), r1 = std::min<std::size_t>(std::size_t(ap->rows), r0 + std::size_t(ap->cb));
                for (std::size_t t = r0; t < r1; ++t)
                    for (int h = 0; h < heads; ++h)
                        ple_decode_row(ap->ids[t * std::size_t(heads) + std::size_t(h)], ap->buf.data() + t * std::size_t(D) + std::size_t(h) * std::size_t(cfg_.ple_row));
                ap->done[static_cast<std::size_t>(sb)].store(1, std::memory_order_release);
            }
        });
    a.pos0 = pos0;
    return true;
}

void Engine::ple_ahead_roll(int C, int pos0, const std::int32_t* next, int next_n) {
    auto& p = *pg_;
    if (!p.ple_cur) p.ple_cur = std::make_unique<PleAhead>();
    auto ids = ple_ids(C, pos0);
    const bool nocheck = sab("ple_ahead_nocheck");
    static const bool bad_hint = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_AHEAD_BADHINT");
        return e && e[0] == '1';
    }();
    if (ck_) ++ck_->st.ple_la_calls;
    if (p.ple_nxt && p.ple_nxt->pos0 == pos0 && p.ple_nxt->rows == C && p.ple_nxt->cb == p.cb && (nocheck || p.ple_nxt->ids == ids)) {
        if (ck_) ++ck_->st.ple_la_taken;
        std::swap(p.ple_cur, p.ple_nxt);
        p.ple_nxt->pos0 = -1;
    } else {
        if (p.ple_nxt) p.ple_nxt->pos0 = -1;
        (void)ple_ahead_issue(*p.ple_cur, std::move(ids), pos0, C);
    }
    if (!next || next_n < 1) return;
    try {
        std::vector<std::int64_t> h2 = hist_, pe2 = prev_eos_;
        std::int64_t le2 = last_eos_;
        h2.reserve(h2.size() + std::size_t(next_n));
        pe2.reserve(pe2.size() + std::size_t(next_n));
        for (int t = 0; t < next_n; ++t) {
            std::int64_t tok = next[t];
            if (bad_hint && t == 0 && tok >= 0 && tok < cfg_.vocab) tok = (tok + 1) % cfg_.vocab;
            if (tok < 0 || tok >= cfg_.vocab) return;
            if (!cfg_.vocab_old_ids.empty()) {
                tok = cfg_.vocab_old_ids[static_cast<std::size_t>(tok)];
                if (tok < 0 || tok > 0xFFFFFFF0ll) return;
            }
            const std::int64_t n = static_cast<std::int64_t>(h2.size());
            pe2.push_back(le2);
            h2.push_back(tok);
            if (tok == cfg_.ple_eos) le2 = n;
        }
        if (!p.ple_nxt) p.ple_nxt = std::make_unique<PleAhead>();
        (void)ple_ahead_issue(*p.ple_nxt, ple_ids_of(h2, pe2, next_n, pos0 + C), pos0 + C, next_n);
    } catch (const std::exception&) {
        if (p.ple_nxt) p.ple_nxt->pos0 = -1;
    }
}

void Engine::ple(const LayerWeights& w, LayerState& st, float* x, int T, int pos0) {
    auto& s = *sc_;
    const int D = cfg_.D, S = cfg_.stream_elems();
    const auto ids = ple_ids(T, pos0);
    const int heads = (cfg_.ple_ngram - 1) * cfg_.ple_hp;
    ple_log_rows(ids.data(), ids.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            const std::int64_t row = ids[static_cast<std::size_t>(t) * heads + h];
            if (row < 0 || static_cast<std::uint64_t>(row) >= ple_nrows_) fail("ple: row id out of range");
            ple_decode_row(row, s.ple_emb_h.data() + static_cast<std::size_t>(t) * D + static_cast<std::size_t>(h) * cfg_.ple_row);
        }
    }
    cuda_ok(cudaMemcpyAsync(s.ple_emb.data(), s.ple_emb_h.data(), std::size_t(T) * D * sizeof(float), cudaMemcpyHostToDevice, stream_), "ple emb");
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    float* emb = s.ple_emb.as<float>();
    gemv_bf16_wide(w.ple_key.d, emb, s.ple_key.as<float>(), S, T);
    k::grouped_rmsnorm(s.ple_key.as<float>(), w.ple_norm_key, s.ple_key_n.as<float>(), T, cfg_.HC, D, eps(), stream_);
    gemv_bf16_wide(w.ple_value.d, emb, s.ple_val.as<float>(), D, T);
    k::grouped_rmsnorm(x, w.ple_norm_query, s.ple_q_n.as<float>(), T, cfg_.HC, D, eps(), stream_);
    k::ple_gate(s.ple_key_n.as<float>(), s.ple_q_n.as<float>(), s.ple_val.as<float>(), s.ple_gv.as<float>(), T, D, stream_);
    k::grouped_rmsnorm(s.ple_gv.as<float>(), w.ple_norm_conv, s.ple_gvn.as<float>(), T, cfg_.HC, D, eps(), stream_);
    k::ple_conv_add(x, s.ple_gv.as<float>(), s.ple_gvn.as<float>(), w.ple_conv, st.ple_hist.as<float>(), T, S, cfg_.ple_conv_k, sab("ple_dil1") ? 1 : cfg_.ple_ngram, stream_);
}

void Engine::gdn(const LayerWeights& w, LayerState& st, const float* mixed, int T, float* out) {
    auto& s = *sc_;
    const int D = cfg_.D, Hk = cfg_.ssm_Hk, Hv = cfg_.ssm_Hv, val = Hv * cfg_.ssm_dv;
    const bool cap = spec_active_ && st.cap_qkv.data() != nullptr;
    float* const p_qkv = cap ? st.cap_qkv.as<float>() : s.qkv.as<float>();
    float* const p_qkv_conv = cap ? st.cap_qkv_conv.as<float>() : s.qkv_conv.as<float>();
    float* const p_gg = cap ? st.cap_gg.as<float>() : s.gg.as<float>();
    float* const p_gbeta = cap ? st.cap_gbeta.as<float>() : s.gbeta.as<float>();
    quantize(mixed, D, T);
    matvec(w.qkv, s.q8.data(), p_qkv, T);
    {
        FN_ANY_ORDER(ao);
        matvec(w.z, s.q8.data(), s.z.as<float>(), T);
#if defined(STARLIGHT_FN_DENSE_DECODE)
        if ((dd_mask_ & 4) && T <= kT) {
            k::gdn_alpha_beta_fused_bf16(w.alpha.d, w.beta.d, mixed, s.ga.as<float>(), s.gb.as<float>(), D, Hv, T, stream_);
        } else
#endif
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
        if (ab_fuse_ && T <= k::kMaxT) {
            if (!ab_fuse_seen_) { ab_fuse_seen_ = true; std::fprintf(stderr, "flash_next:the first fused alpha/beta GEMV: T %d\n", T); }
            k::gemv_bf16_x2p(w.alpha.d, w.beta.d, mixed, s.ga.as<float>(), s.gb.as<float>(), D, Hv, Hv, T, stream_);
        } else
#endif
        {
            k::gemv_bf16(w.alpha.d, mixed, s.ga.as<float>(), D, Hv, T, 1.f, k::Act::None, stream_);
            k::gemv_bf16(w.beta.d, mixed, s.gb.as<float>(), D, Hv, T, 1.f, k::Act::None, stream_);
        }
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnQkv, mixed, LoopPrec::F32, p_qkv, LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnZ, mixed, LoopPrec::F32, s.z.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnA, mixed, LoopPrec::F32, s.ga.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnB, mixed, LoopPrec::F32, s.gb.data(), LoopPrec::F32, T, stream_);
    }
#endif
    if (fuse_) {
        k::gdn_conv_l2_gates(p_qkv, w.conv_w, st.conv.as<float>(), p_qkv_conv, s.ga.as<float>(), s.gb.as<float>(), w.ssm_a, w.dt_bias, p_gg, p_gbeta, T, Hk, Hv, stream_);
    } else {
        k::gdn_conv_l2(p_qkv, w.conv_w, st.conv.as<float>(), p_qkv_conv, T, Hk, Hv, stream_);
        k::gdn_gates(s.ga.as<float>(), s.gb.as<float>(), w.ssm_a, w.dt_bias, p_gg, p_gbeta, T, Hv, stream_);
    }
#if defined(FN_SPEC_ALT)
    if (cap && spec_alt_)
        k::gdn_step_io(st.S.as<float>(), st.S_snap.as<float>(), p_qkv_conv, p_gg, p_gbeta, s.gout.as<float>(), T, Hk, Hv, !sab("gdn_interleave"), stream_);
    else
#endif
    k::gdn_step(st.S.as<float>(), p_qkv_conv, p_gg, p_gbeta, s.gout.as<float>(), T, Hk, Hv, !sab("gdn_interleave"), stream_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    const bool gdn_out_lora = loop_adapter_ && loop_adapter_->has_lora(cur_layer_, cur_pass_, LoopLoraSlot::GdnOut);
    if (fuse_ && !trace_ && !vendored_quant_ && !gdn_out_lora) {
#else
    if (fuse_ && !trace_ && !vendored_quant_) {
#endif
        k::gdn_out_norm_q8(s.gout.as<float>(), s.z.as<float>(), w.ssm_norm, s.q8.data(), T, Hv, eps(), stream_);
    } else {
        k::gdn_out_norm(s.gout.as<float>(), s.z.as<float>(), w.ssm_norm, s.gy.as<float>(), T, Hv, eps(), stream_);
        quantize(s.gy.as<float>(), val, T);
    }
    matvec(w.ssm_out, s.q8.data(), out, T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (gdn_out_lora) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnOut, s.gy.data(), LoopPrec::F32, out, LoopPrec::F32, T, stream_);
    }
#endif
}


void Engine::qsa(const LayerWeights& w, LayerState& st, const float* mixed, int T, int pos0, float* out) {
    auto& s = *sc_;
    const int D = cfg_.D;
    if (pos0 + T > opt_.max_ctx) fail("qsa: position beyond max_ctx");
    kv_tail_check(pos0 + T);
    quantize(mixed, D, T);
    matvec(w.q, s.q8.data(), s.qg.as<float>(), T);
    {
        FN_ANY_ORDER(ao);
        matvec(w.k, s.q8.data(), s.kk.as<float>(), T);
        matvec(w.v, s.q8.data(), s.vv.as<float>(), T);
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::QsaQ, mixed, LoopPrec::F32, s.qg.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::QsaK, mixed, LoopPrec::F32, s.kk.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::QsaV, mixed, LoopPrec::F32, s.vv.data(), LoopPrec::F32, T, stream_);
    }
#endif
    if (sab("pos0_lost")) pos0 = 0;
    ensure_rope_range(pos0, T);
    k::qsa_prep(s.qg.as<float>(), s.kk.as<float>(), s.vv.as<float>(), w.q_scale, w.k_scale, rope_cos_.as<float>(), rope_sin_.as<float>(),
                s.q_out.as<float>(), st.kc.data(), st.vc.data(), st.ksc.data(), st.vsc.data(), kv_dtype_, T, pos0, cfg_.H, cfg_.KV, cfg_.hd, sab("rope32") ? 32 : cfg_.rd,
                opt_.max_ctx, eps(), stream_);
    int Td = T;
#if defined(STARLIGHT_FN_QSA_INDEX)
    const bool gather = idx_active(w, st);
    if (gather) {
        Td = std::clamp(qsa_bound_ - pos0, 0, T);
        idx_update(w, st, mixed, T, pos0, Td < T);
    }
#endif
    if (Td > 0) {
        const bool use_split = !sab("gqa_map") && s.attn_ws.data() != nullptr && (attn_mode_ == 2 || kv_dtype_ != k::kKvF32 || (attn_mode_ == 0 && pos0 + Td > attn_split_threshold()));
        if (kv_dtype_ != k::kKvF32 && !use_split) fail("the non-f32 KV cache needs the split-KV attention (STARLIGHT_FN_SABOTAGE=gqa_map forces the dense kernel, which cannot read it)");
        if (use_split)
            k::qsa_attn_split(s.q_out.as<float>(), s.qg.as<float>(), st.kc.data(), st.vc.data(), st.ksc.data(), st.vsc.data(), kv_dtype_, s.attn_o.as<float>(), s.attn_ws.as<float>(), Td, pos0,
                              cfg_.H, cfg_.KV, cfg_.hd, opt_.max_ctx, sab("attn_drop_tail") ? 1 : 0, stream_);
        else
            k::qsa_attn(s.q_out.as<float>(), s.qg.as<float>(), st.kc.as<float>(), st.vc.as<float>(), s.attn_o.as<float>(), Td, pos0, cfg_.H, sab("gqa_map") ? 1 : cfg_.KV, cfg_.hd,
                        opt_.max_ctx, stream_);
    }
#if defined(STARLIGHT_FN_QSA_INDEX)
    if (gather && Td < T) idx_attend(st, s.q_out.as<float>(), s.qg.as<float>(), s.attn_o.as<float>(), T, Td, pos0);
#endif
    quantize(s.attn_o.as<float>(), cfg_.H * cfg_.hd, T);
    matvec(w.o, s.q8.data(), out, T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::QsaO, s.attn_o.data(), LoopPrec::F32, out, LoopPrec::F32, T, stream_);
    }
#endif
}

Engine::QsaCache Engine::qsa_cache(const LayerState& st, bool shard) const {
    QsaCache v;
    v.H = cfg_.H;
    v.KV = cfg_.KV;
    v.kc = st.kc.data();
    v.vc = st.vc.data();
    v.ksc = st.ksc.data();
    v.vsc = st.vsc.data();
    if (!shard) return v;
    const std::size_t head = sab("attn_shard_wrong_head") ? 0 : static_cast<std::size_t>(tp_rank_);
    const std::size_t rb = k::kv_row_bytes(kv_dtype_, cfg_.hd), sb = k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
    v.H = cfg_.H / cfg_.KV;
    v.KV = 1;
    v.kc = static_cast<std::uint8_t*>(v.kc) + head * std::size_t(opt_.max_ctx) * rb;
    v.vc = static_cast<std::uint8_t*>(v.vc) + head * std::size_t(opt_.max_ctx) * rb;
    if (v.ksc) v.ksc = static_cast<std::uint8_t*>(v.ksc) + head * std::size_t(opt_.max_ctx) * sb;
    if (v.vsc) v.vsc = static_cast<std::uint8_t*>(v.vsc) + head * std::size_t(opt_.max_ctx) * sb;
    return v;
}

bool Engine::attn_sharded(const LayerWeights& w) const {
#if defined(STARLIGHT_FN_MOE_WMMA) || defined(STARLIGHT_FN_CUDA_FLASH)
    return tp_attn_shard_ && tp_world_ == 2 && w.qsa && w.q_sh.d && w.o_sh.d && attn_wmma_ && kv_dtype_ == k::kKvQ4 && recall_from_ < 0 && !sab("gqa_map") && !sab("attn_drop_tail") &&
           qsa_flash_supported(cfg_.H / cfg_.KV, 1, cfg_.hd);
#else
    (void) w;
    return false;
#endif
}

#if defined(STARLIGHT_FN_QSA_INDEX)
void Engine::idx_alloc(LayerState& st) {
    const std::size_t bk = std::size_t(opt_.max_ctx / 4 + 4) * 128 * sizeof(std::uint16_t), ring = std::size_t(qidx::kRing) * 128 * sizeof(std::uint16_t);
    st.idx_bk = DeviceBuffer(bk);
    st.idx_ring = DeviceBuffer(ring);
    cuda_ok(cudaMemset(st.idx_ring.data(), 0, ring), "zero idx ring");
    kv_bytes_ += bk + ring;
}

bool Engine::idx_active(const LayerWeights& w, const LayerState& st) const { return qsa_index_ && w.idx_qk.d && st.idx_bk.data() != nullptr && sc_->idx.rows > 0; }

void Engine::idx_update(const LayerWeights& w, LayerState& st, const float* mixed, int T, int pos0, bool queries) {
    auto& q = sc_->idx;
    void* stream = reinterpret_cast<void*>(stream_);
    qidx::project(w.idx_qk.d, mixed, T, cfg_.D, q, stream, !queries);
    qidx::prep(w.idx_qn, T, pos0, eps(), static_cast<float>(cfg_.theta), q, stream, !queries);
    if (!qidx::update(st.idx_bk.as<std::uint16_t>(), st.idx_ring.as<std::uint16_t>(), w.idx_kn, T, pos0, eps(), static_cast<float>(cfg_.theta), q, stream)) fail("qsa indexer: update refused (T=" + std::to_string(T) + ")");
}

void Engine::idx_attend(LayerState& st, const float* q, const float* qg, float* o, int T, int Td, int pos0) {
    auto& s = *sc_;
    auto& qs = s.idx;
    const int H = cfg_.H, hd = cfg_.hd, n = T - Td;
    if (!qidx::select(st.idx_bk.as<std::uint16_t>(), Td, n, (pos0 + T) / 4 + 2, qs, reinterpret_cast<void*>(stream_))) fail("qsa indexer: select refused");
    sel_attn(q + std::size_t(Td) * H * hd, qg + std::size_t(Td) * H * 2 * hd, qsa_cache(st, false), qs.sel, qs.seqused, o + std::size_t(Td) * H * hd, n, 32);
}

void Engine::sel_attn(const float* q, const float* qg, const QsaCache& kv, const int* sel, const int* nk, float* o, int n, int chunk) {
#if defined(STARLIGHT_FN_CUDA_QSAIDX)
    if (sel_mma_ && kv_dtype_ == k::kKvQ4) {
        k::qsa_attn_sel_mma(q, qg, kv.kc, kv.vc, kv.ksc, kv.vsc, sel, nk, qidx::kSelW, o, sc_->attn_ws.as<float>(), n, kv.H, kv.KV, cfg_.hd, opt_.max_ctx, stream_);
        return;
    }
#endif
    k::qsa_attn_split_sel(q, qg, kv.kc, kv.vc, kv.ksc, kv.vsc, kv_dtype_, sel, nk, qidx::kSelW, o, sc_->attn_ws.as<float>(), n, chunk, kv.H, kv.KV, cfg_.hd, opt_.max_ctx, stream_);
}


void Engine::qsa_recall(LayerState& st, int t0, int rs, int Tn, int pos0) {
    const int H = cfg_.H, hd = cfg_.hd;
    auto& qs = sc_->idx;
    int a = std::max<long>(rs, recall_from_ - (pos0 + t0));
    if (Tn - a > 128) a = Tn - 128;
    if (a >= Tn) return;
    const int n = Tn - a;
    if (recall_buf_.size() < std::size_t(128) * H * 4 * sizeof(float)) recall_buf_ = DeviceBuffer(std::size_t(128) * H * 4 * sizeof(float));
    if (!qidx::recall(pg_->q_out.as<float>() + std::size_t(t0 + a) * H * hd, st.kc.data(), st.ksc.data(), qs, a - rs, n, pos0 + t0 + a, H, cfg_.KV, opt_.max_ctx, recall_buf_.as<float>(), reinterpret_cast<void*>(stream_))) return;
    std::vector<float> h(std::size_t(n) * H * 4);
    cuda_ok(cudaMemcpy(h.data(), recall_buf_.data(), h.size() * sizeof(float), cudaMemcpyDeviceToHost), "recall D2H");
    if (!recall_fp_) return;
    for (int r = 0; r < n; ++r)
        for (int hh = 0; hh < H; ++hh) {
            const float* o = &h[(std::size_t(r) * H + hh) * 4];
            std::fprintf(recall_fp_, "%d,%d,%d,%.5f,%d,%d,%.5f\n", cur_layer_, pos0 + t0 + a + r, hh, o[0], int(o[1]), int(o[2]), o[3]);
        }
    std::fflush(recall_fp_);
}

void Engine::pg_idx(const LayerWeights& w, LayerState& st, const std::uint16_t* xb, int T, int pos0, int Td, const QsaCache& kv) {
    auto& p = *pg_;
    auto& s = *sc_;
    auto& qs = s.idx;
    const int D = cfg_.D, H = kv.H, hd = cfg_.hd;
    void* stream = reinterpret_cast<void*>(stream_);
    constexpr int kSelRows = 60;
    for (int t0 = 0; t0 < T; t0 += qs.rows) {
        const int Tn = std::min(qs.rows, T - t0);
        const bool queries = t0 + Tn > Td;
        pg_gemm_b(w.idx_qk, xb + std::size_t(t0) * D, qs.qk, Tn);
        qidx::prep(w.idx_qn, Tn, pos0 + t0, eps(), static_cast<float>(cfg_.theta), qs, stream, !queries);
        if (!qidx::update(st.idx_bk.as<std::uint16_t>(), st.idx_ring.as<std::uint16_t>(), w.idx_kn, Tn, pos0 + t0, eps(), static_cast<float>(cfg_.theta), qs, stream)) fail("qsa indexer: update refused (prefill)");
        if (!queries) continue;
        const int rs = std::max(Td - t0, 0), nrow = Tn - rs;
        const int blocks = (pos0 + t0 + Tn) / 4 + 2;
        const std::size_t row = std::size_t(t0 + rs);
        const bool wmma = sel_wmma_ && kv_dtype_ == k::kKvQ4;
        for (int r0 = rs; r0 < Tn; r0 += (wmma ? qs.srows : kSelRows)) {
            const int n = std::min(wmma ? qs.srows : kSelRows, Tn - r0);
            if (!qidx::select(st.idx_bk.as<std::uint16_t>(), r0, n, blocks, qs, stream, wmma ? r0 - rs : 0)) fail("qsa indexer: select refused (prefill)");
            if (!wmma)
                sel_attn(p.q_out.as<float>() + std::size_t(t0 + r0) * H * hd, p.qg.as<float>() + std::size_t(t0 + r0) * H * 2 * hd, kv, qs.sel, qs.seqused, p.attn_o.as<float>() + std::size_t(t0 + r0) * H * hd, n, 128);
        }
        if (wmma && recall_from_ >= 0) qsa_recall(st, t0, rs, Tn, pos0);
        if (wmma && sel_row_ && recall_from_ < 0) {
#if defined(STARLIGHT_FN_CUDA_QSAIDX)
            sel_attn(p.q_out.as<float>() + row * H * hd, p.qg.as<float>() + row * H * 2 * hd, kv, qs.sel, qs.seqused, p.attn_o.as<float>() + row * H * hd, nrow, 128);
#else
            qsa_flash_row_q4(p.q_out.as<float>() + row * H * hd, p.qg.as<float>() + row * H * 2 * hd, kv.kc, kv.vc, kv.ksc, kv.vsc, qs.sel, qs.seqused, qidx::kSelW,
                             p.attn_o.as<float>() + row * H * hd, nrow, H, kv.KV, hd, opt_.max_ctx, stream);
#endif
            continue;
        }
        if (wmma) {
            static const bool union_refuse = std::getenv("STARLIGHT_FN_UNION_REFUSE") != nullptr;
            if (union_refuse || !qidx::union_tiles(qs, nrow, blocks, stream)) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr, "flash_next: qsa indexer: union tables refused (%d block ids, %d rows): prefill sub-batches like this one use the per-row gathered kernel (slower; STARLIGHT_FN_SEL_WMMA=0 does that everywhere)\n", blocks, nrow);
                }
                for (int r = 0; r < nrow; r += kSelRows) {
                    const int n = std::min(kSelRows, nrow - r);
                    k::qsa_attn_split_sel(p.q_out.as<float>() + (row + std::size_t(r)) * H * hd, p.qg.as<float>() + (row + std::size_t(r)) * H * 2 * hd, kv.kc, kv.vc, kv.ksc, kv.vsc, kv_dtype_,
                                          qs.sel + std::size_t(r) * qidx::kSelW, qs.seqused + r, qidx::kSelW, p.attn_o.as<float>() + (row + std::size_t(r)) * H * hd, s.attn_ws.as<float>(), n, 128, H, kv.KV, hd, opt_.max_ctx, stream_);
                }
                continue;
            }
            static const bool union_stat = std::getenv("STARLIGHT_FN_QSA_UNION_STAT") != nullptr;
            if (union_stat || (recall_from_ >= 0 && pos0 + t0 + Tn > recall_from_)) {
                std::vector<std::int32_t> nu((nrow + qidx::kUnionTile - 1) / qidx::kUnionTile);
                cuda_ok(cudaMemcpy(nu.data(), qs.nU, nu.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "union stats D2H");
                double sum = 0;
                int mx = 0;
                for (int u : nu) { sum += u; mx = std::max(mx, u); }
                std::fprintf(stderr, "QSA_UNION layer %d rows at %d..%d: %zu tiles, union blocks mean %.0f max %d (a row selects <= 513)\n", cur_layer_, pos0 + t0 + rs, pos0 + t0 + Tn - 1, nu.size(), sum / nu.size(), mx);
            static const bool union_hist = std::getenv("STARLIGHT_FN_QSA_UNION_HIST") != nullptr;
            if (union_hist) {
                const std::size_t nt = (nrow + qidx::kUnionTile - 1) / qidx::kUnionTile;
                std::vector<std::int32_t> nu(nt), ub(nt * std::size_t(qidx::kUnionCap));
                std::vector<std::uint32_t> rm(nt * std::size_t(qs.mw));
                cuda_ok(cudaMemcpy(nu.data(), qs.nU, nt * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "union hist D2H nU");
                cuda_ok(cudaMemcpy(ub.data(), qs.ublk, ub.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "union hist D2H ublk");
                cuda_ok(cudaMemcpy(rm.data(), qs.rmask, rm.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "union hist D2H rmask");
                double hist[17] = {};
                for (std::size_t t = 0; t < nt; ++t)
                    for (int u = 0; u < nu[t]; ++u) {
                        const int b = ub[t * qidx::kUnionCap + u];
                        const unsigned m = (rm[t * qs.mw + (b >> 1)] >> (16 * (b & 1))) & 0xFFFFu;
                        hist[__builtin_popcount(m)] += 1;
                    }
                std::fprintf(stderr, "QSA_HIST layer %d rows at %d: blocks per tile by number of selecting rows:", cur_layer_, pos0 + t0 + rs);
                for (int c = 1; c <= 16; ++c) std::fprintf(stderr, " %.0f", hist[c] / nt);
                std::fprintf(stderr, "\n");
            }
            }
            qsa_flash_sel_q4(p.q_out.as<float>() + row * H * hd, p.qg.as<float>() + row * H * 2 * hd, kv.kc, kv.vc, kv.ksc, kv.vsc, qs.ublk, qs.nU, qs.rmask, qs.mw,
                             pos0 + t0 + rs, p.attn_o.as<float>() + row * H * hd, nrow, H, kv.KV, hd, opt_.max_ctx, stream);
        }
    }
}
#endif

void Engine::ensure_blob_capacity(std::size_t blob_bytes) {
    auto& s = *sc_;
    const std::size_t stride = round_up(blob_bytes, kAlign);
    if (stride <= s.blob_stride) return;
    cuda_ok(cudaStreamSynchronize(stream_), "sync");
    s.blobs = DeviceBuffer(stride * std::size_t(kT) * cfg_.K);
    s.blob_stride = stride;
}


void Engine::pstat_capture(int target, int kind, const float* src, bool apply_hc) {
    auto& s = *sc_;
    auto& P = *ps_;
    LayerWeights& wt = acquire(target);
    const float* feat = src;
    if (apply_hc) {
        hc_pre(wt.hc_ffn, src, 1, P.pmixed.as<float>(), P.pinj.as<float>());
        feat = P.pmixed.as<float>();
    }
    k::gemv_bf16(wt.router.d, feat, P.plog.as<float>(), cfg_.D, cfg_.NE, 1, 1.f, k::Act::None, stream_);
    std::vector<float> lg(static_cast<std::size_t>(cfg_.NE));
    cuda_ok(cudaMemcpyAsync(lg.data(), P.plog.data(), lg.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "predict logits");
    cuda_ok(cudaStreamSynchronize(stream_), "predict sync");
    (void)s;
    P.logits[static_cast<std::size_t>(target)][static_cast<std::size_t>(kind)] = std::move(lg);
}

void Engine::pstat_evaluate(int layer, const std::vector<int>& actual, const std::vector<int>& missed) {
    auto& P = *ps_;
    P.evals += 1;
    P.actual_total += double(actual.size());
    P.novel_total += double(missed.size());
    for (int k = 0; k < PredState::kKinds; ++k) {
        const auto& lg = P.logits[static_cast<std::size_t>(layer)][static_cast<std::size_t>(k)];
        if (lg.empty()) continue;
        P.act_k[k] += double(actual.size());
        P.novel_k[k] += double(missed.size());
        std::vector<int> order(lg.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        std::partial_sort(order.begin(), order.begin() + 32, order.end(), [&](int a, int b) { return lg[std::size_t(a)] > lg[std::size_t(b)]; });
        for (int n = 0; n < PredState::kNs; ++n) {
            int h = 0, nh = 0;
            for (int r = 0; r < PredState::Ns[n]; ++r) {
                const int e = order[std::size_t(r)];
                if (std::find(actual.begin(), actual.end(), e) != actual.end()) ++h;
                if (std::find(missed.begin(), missed.end(), e) != missed.end()) ++nh;
            }
            P.hit[k][n] += h;
            P.pred[k][n] += PredState::Ns[n];
            P.novel_hit[k][n] += nh;
        }
    }
}

struct Engine::Prefetch {
    static constexpr int kMaxLayers = 64;
    struct Req {
        std::uint8_t* dst = nullptr;
        const std::uint8_t* src[3] = {nullptr, nullptr, nullptr};
        const std::uint8_t* rec = nullptr;
        std::size_t off[3] = {0, 0, 0}, bytes[3] = {0, 0, 0};
        std::uint8_t* arena = nullptr;
        bool stage = false;
        int arena_slot = -1;
        std::size_t total = 0;
    };
    struct Batch {
        std::vector<Req> reqs;
        std::vector<Req> warm;
        std::atomic<bool> warm_busy{false};
        std::vector<int> slots;
        cudaEvent_t ev = nullptr;
        bool active = false, issued = false;
    };
    cudaStream_t copy_stream = nullptr;
    std::atomic<int> depth{0};
    int depth_default = 0;
#if !defined(STARLIGHT_FN_PREFILL_GEMM)
    bool stage_first = true;
    std::size_t chunk_bytes = 0;
#endif
    static constexpr int kRing = 16;
    cudaEvent_t ring[kRing] = {};
    long ring_rec[kRing];
    long ring_n = 0;
    DeviceBuffer pmixed, plog, pids, prw;
    DeviceBuffer side_a, side_n;
    cudaStream_t side_stream = nullptr;
    cudaEvent_t ev_side_in = nullptr, ev_side_out = nullptr;
    PinnedArray<std::int32_t> pids_h;
    cudaEvent_t ev_pred = nullptr;
    std::int32_t tag = 0;
    bool fused_live = false;
    std::int32_t fused_tag = 0;
    int cur_target = -1;
    std::array<Batch, kMaxLayers> batch;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    std::deque<int> q;
    bool stop = false;
    std::string err;
    SlotLRU* arena = nullptr;
    StagePool* sp = nullptr;
    int dev = 0;
    int slow_us = 0;
    bool warm_wrong = false;

    void worker() {
        cudaSetDevice(dev);
        for (;;) {
            int tgt = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (q.empty()) return;
                tgt = q.front();
                q.pop_front();
            }
            Batch& b = batch[static_cast<std::size_t>(tgt)];
            if (slow_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(slow_us));
            cudaError_t e = cudaSuccess;
            if (sp && b.reqs.size() > 1) {
                const int n = static_cast<int>(b.reqs.size());
                std::vector<std::pair<int, int>> tasks;
                tasks.reserve(static_cast<std::size_t>(n) * 3);
                std::unique_ptr<std::atomic<int>[]> rem(new std::atomic<int>[static_cast<std::size_t>(n)]);
                for (int i = 0; i < n; ++i) {
                    const Req& r = b.reqs[static_cast<std::size_t>(i)];
                    rem[static_cast<std::size_t>(i)].store(3, std::memory_order_relaxed);
                    if (r.arena && r.stage) {
                        for (int p = 0; p < 3; ++p) tasks.emplace_back(i, p);
                    } else {
                        tasks.emplace_back(i, 3);
                    }
                }
                std::atomic<int> perr{0};
                auto task = [&](int ti) {
                    const int i = tasks[static_cast<std::size_t>(ti)].first, p = tasks[static_cast<std::size_t>(ti)].second;
                    const Req& r = b.reqs[static_cast<std::size_t>(i)];
                    if (p < 3) {
                        stage_copy(r.arena + r.off[p], r.src[p], r.bytes[p]);
                        if (rem[static_cast<std::size_t>(i)].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
                        arena->set_pending(r.arena_slot, false);
                    }
                    cudaError_t ee = cudaSuccess;
                    if (r.arena) ee = cudaMemcpyAsync(r.dst, r.arena, r.total, cudaMemcpyHostToDevice, copy_stream);
                    else if (r.rec) ee = cudaMemcpyAsync(r.dst, r.rec, r.total, cudaMemcpyHostToDevice, copy_stream);
                    else
                        for (int q = 0; q < 3 && ee == cudaSuccess; ++q) ee = cudaMemcpyAsync(r.dst + r.off[q], r.src[q], r.bytes[q], cudaMemcpyHostToDevice, copy_stream);
                    if (ee != cudaSuccess) perr.store(static_cast<int>(ee), std::memory_order_relaxed);
                };
                sp->run(static_cast<int>(tasks.size()), task);
                if (perr.load() != 0) e = static_cast<cudaError_t>(perr.load());
            } else {
                const int dep = std::min<int>(depth.load(std::memory_order_relaxed), kRing - 1);
#if !defined(STARLIGHT_FN_PREFILL_GEMM)
                auto throttle = [&] {
                    if (dep > 0 && ring_n >= dep) {
                        const long wn = ring_n - dep;
                        if (ring_rec[wn % kRing] == wn) (void)cudaEventSynchronize(ring[wn % kRing]);
                    }
                };
                auto mark = [&] {
                    if (dep > 0) {
                        (void)cudaEventRecord(ring[ring_n % kRing], copy_stream);
                        ring_rec[ring_n % kRing] = ring_n;
                        ++ring_n;
                    }
                };
                for (const Req& r : b.reqs) {
                    if (r.arena) {
                        if (!stage_first) throttle();
                        if (r.stage) {
                            for (int p = 0; p < 3; ++p) stage_copy(r.arena + r.off[p], r.src[p], r.bytes[p]);
                            arena->set_pending(r.arena_slot, false);
                        }
                        const std::size_t step = chunk_bytes > 0 ? chunk_bytes : r.total;
                        for (std::size_t o = 0; o < r.total && e == cudaSuccess; o += step) {
                            throttle();
                            e = cudaMemcpyAsync(r.dst + o, r.arena + o, std::min(step, r.total - o), cudaMemcpyHostToDevice, copy_stream);
                            if (e == cudaSuccess) mark();
                        }
                    } else {
                        throttle();
                        if (r.rec) {
                            e = cudaMemcpyAsync(r.dst, r.rec, r.total, cudaMemcpyHostToDevice, copy_stream);
                        } else {
                            for (int p = 0; p < 3 && e == cudaSuccess; ++p) e = cudaMemcpyAsync(r.dst + r.off[p], r.src[p], r.bytes[p], cudaMemcpyHostToDevice, copy_stream);
                        }
                        if (e == cudaSuccess) mark();
                    }
                    if (e != cudaSuccess) break;
                }
#else
                for (const Req& r : b.reqs) {
                    if (dep > 0 && ring_n >= dep) {
                        const long wn = ring_n - dep;
                        if (ring_rec[wn % kRing] == wn) (void)cudaEventSynchronize(ring[wn % kRing]);
                    }
                    if (r.arena) {
                        if (r.stage) {
                            for (int p = 0; p < 3; ++p) stage_copy(r.arena + r.off[p], r.src[p], r.bytes[p]);
                            arena->set_pending(r.arena_slot, false);
                        }
                        e = cudaMemcpyAsync(r.dst, r.arena, r.total, cudaMemcpyHostToDevice, copy_stream);
                    } else if (r.rec) {
                        e = cudaMemcpyAsync(r.dst, r.rec, r.total, cudaMemcpyHostToDevice, copy_stream);
                    } else {
                        for (int p = 0; p < 3 && e == cudaSuccess; ++p) e = cudaMemcpyAsync(r.dst + r.off[p], r.src[p], r.bytes[p], cudaMemcpyHostToDevice, copy_stream);
                    }
                    if (e != cudaSuccess) break;
                    if (dep > 0) {
                        (void)cudaEventRecord(ring[ring_n % kRing], copy_stream);
                        ring_rec[ring_n % kRing] = ring_n;
                        ++ring_n;
                    }
                }
#endif
            }
            if (e == cudaSuccess) e = cudaEventRecord(b.ev, copy_stream);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (e != cudaSuccess) err = cudaGetErrorString(e);
                b.issued = true;
            }
            cv_done.notify_all();
            if (sp && b.warm.size() > 1) {
                const int n = static_cast<int>(b.warm.size());
                std::unique_ptr<std::atomic<int>[]> rem(new std::atomic<int>[static_cast<std::size_t>(n)]);
                for (int i = 0; i < n; ++i) rem[static_cast<std::size_t>(i)].store(3, std::memory_order_relaxed);
                sp->run(n * 3, [&](int ti) {
                    const Req& r = b.warm[static_cast<std::size_t>(ti / 3)];
                    const int p = ti % 3;
                    stage_copy(r.arena + r.off[p] + ((warm_wrong && p == 1) ? 64 : 0), r.src[p], r.bytes[p]);
                    if (rem[static_cast<std::size_t>(ti / 3)].fetch_sub(1, std::memory_order_acq_rel) == 1) arena->set_pending(r.arena_slot, false);
                });
            } else {
                for (const Req& r : b.warm) {
                    for (int p = 0; p < 3; ++p) stage_copy(r.arena + r.off[p] + ((warm_wrong && p == 1) ? 64 : 0), r.src[p], r.bytes[p]);
                    arena->set_pending(r.arena_slot, false);
                }
            }
            b.warm_busy.store(false, std::memory_order_release);
        }
    }
    ~Prefetch() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (auto& b : batch)
            if (b.ev) cudaEventDestroy(b.ev);
        if (ev_pred) cudaEventDestroy(ev_pred);
        for (auto& ev : ring)
            if (ev) cudaEventDestroy(ev);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (side_stream) { cudaStreamSynchronize(side_stream); cudaStreamDestroy(side_stream); }
        if (ev_side_in) cudaEventDestroy(ev_side_in);
        if (ev_side_out) cudaEventDestroy(ev_side_out);
    }
};

struct Engine::PrefetchScratch {
    DeviceBuffer pmixed, plog, pids, prw;
    DeviceBuffer side_a, side_n;
    PinnedArray<std::int32_t> pids_h;
};

void Engine::set_prefetch(bool on) {
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->set_prefetch(on); }
    set_prefetch_stage(on);
}

void Engine::set_prefetch_stage(bool on) {
    if (!on) {
        if (pf_) {
            cuda_ok(cudaStreamSynchronize(stream_), "sync");
            if (!pf_scratch_) pf_scratch_ = std::make_unique<PrefetchScratch>();
            pf_scratch_->pmixed = std::move(pf_->pmixed);
            pf_scratch_->plog = std::move(pf_->plog);
            pf_scratch_->pids = std::move(pf_->pids);
            pf_scratch_->prw = std::move(pf_->prw);
            if (pf_->side_a.data()) pf_scratch_->side_a = std::move(pf_->side_a);
            if (pf_->side_n.data()) pf_scratch_->side_n = std::move(pf_->side_n);
            if (pf_->pids_h.data()) pf_scratch_->pids_h = std::move(pf_->pids_h);
            pf_.reset();
        }
        return;
    }
    if (pf_ || xcs_.empty()) return;
    auto pf = std::make_unique<Prefetch>();
    cuda_ok(cudaGetDevice(&pf->dev), "device");
    cuda_ok(cudaStreamCreateWithFlags(&pf->copy_stream, cudaStreamNonBlocking), "copy stream");
    cuda_ok(cudaEventCreateWithFlags(&pf->ev_pred, cudaEventDisableTiming), "event");
    for (auto& b : pf->batch) cuda_ok(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming), "event");
    for (auto& ev : pf->ring) cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event");
    for (auto& rr : pf->ring_rec) rr = -1;
#if !defined(STARLIGHT_FN_PREFILL_GEMM)
    pf->depth_default = 4;
    pf->chunk_bytes = std::size_t(512) << 10;
#endif
    if (const char* pd = std::getenv("STARLIGHT_FN_PF_DEPTH")) pf->depth_default = std::max(0, std::atoi(pd));
#if !defined(STARLIGHT_FN_PREFILL_GEMM)
    if (const char* sf = std::getenv("STARLIGHT_FN_PF_STAGE_FIRST")) pf->stage_first = sf[0] != '0';
    if (const char* ck = std::getenv("STARLIGHT_FN_PF_CHUNK_KIB")) pf->chunk_bytes = static_cast<std::size_t>(std::max(0, std::atoi(ck))) << 10;
    std::fprintf(stderr, "flash_next: speculative copy issue: %s\n", pf->depth_default <= 0 ? "unbounded train (STARLIGHT_FN_PF_DEPTH=0)"
                 : (std::to_string(pf->depth_default) + " DMAs outstanding x " + (pf->chunk_bytes > 0 ? std::to_string(pf->chunk_bytes >> 10) + " KiB pieces" : std::string("one expert each")) +
                    (pf->stage_first ? ", the next expert staged before the wait" : ", wait before staging")).c_str());
#endif
    pf->depth.store(pf->depth_default);
    const std::size_t pmixed_bytes = std::size_t(kPfRows) * std::size_t(cfg_.D) * sizeof(float);
    const std::size_t plog_bytes = std::size_t(kPfRows) * std::size_t(cfg_.NE) * sizeof(float);
    if (pf_scratch_ && pf_scratch_->pmixed.size() >= pmixed_bytes) pf->pmixed = std::move(pf_scratch_->pmixed);
    else pf->pmixed = DeviceBuffer(pmixed_bytes);
    if (pf_scratch_ && pf_scratch_->plog.size() >= plog_bytes) pf->plog = std::move(pf_scratch_->plog);
    else pf->plog = DeviceBuffer(plog_bytes);
    if (pf_side_) {
        cuda_ok(cudaStreamCreateWithFlags(&pf->side_stream, cudaStreamNonBlocking), "prediction side stream");
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
        unsigned evf = static_cast<unsigned>(cudaEventDisableTiming);
#else
        unsigned evf = static_cast<unsigned>(cudaEventDisableTiming) | 0x40000000u;
#endif
        if (const char* v = std::getenv("STARLIGHT_FN_PF_SIDE_EVFLAGS")) evf = static_cast<unsigned>(cudaEventDisableTiming) | static_cast<unsigned>(std::strtoul(v, nullptr, 0));
        cuda_ok(cudaEventCreateWithFlags(&pf->ev_side_in, evf), "event");
        cuda_ok(cudaEventCreateWithFlags(&pf->ev_side_out, evf), "event");
        const std::size_t sa_bytes = std::size_t(kPfRows) * 320 * sizeof(float);
        const std::size_t sn_bytes = std::size_t(kPfRows) * 16 * sizeof(float);
        if (pf_scratch_ && pf_scratch_->side_a.size() >= sa_bytes) pf->side_a = std::move(pf_scratch_->side_a);
        else pf->side_a = DeviceBuffer(sa_bytes);
        if (pf_scratch_ && pf_scratch_->side_n.size() >= sn_bytes) pf->side_n = std::move(pf_scratch_->side_n);
        else pf->side_n = DeviceBuffer(sn_bytes);
    }
    pf_n_ = std::min(cfg_.K, 8);
    if (car_on_) pf_n_ = std::min(pf_n_, 6);
    if (const char* pn = std::getenv("STARLIGHT_FN_PF_N")) pf_n_ = std::min(16, std::max(1, std::atoi(pn)));
    pf_vram_n_ = pf_n_;
    if (const char* pv = std::getenv("STARLIGHT_FN_PF_VRAM")) pf_vram_n_ = std::min(pf_n_, std::max(0, std::atoi(pv)));
    pf_n_default_ = pf_n_;
    pf_vram_n_default_ = pf_vram_n_;
    if (const char* q = std::getenv("STARLIGHT_FN_PF_QMAX")) pf_qmax_ = std::min(7, std::max(0, std::atoi(q)));
    pf_qwarm_ = pf_qmax_;
    if (const char* q = std::getenv("STARLIGHT_FN_PF_QWARM")) pf_qwarm_ = std::min(7, std::max(pf_qmax_, std::atoi(q)));
    pf_conf_ = pf_qmax_ < 7 || (std::getenv("STARLIGHT_FN_PF_QSTATS") && std::getenv("STARLIGHT_FN_PF_QSTATS")[0] == '1');
    const std::size_t pids_cnt = std::size_t(16) * kPfRows;
    if (pf_scratch_ && pf_scratch_->pids.size() >= pids_cnt * sizeof(std::int32_t)) pf->pids = std::move(pf_scratch_->pids);
    else pf->pids = DeviceBuffer(pids_cnt * sizeof(std::int32_t));
    if (pf_scratch_ && pf_scratch_->prw.size() >= pids_cnt * sizeof(float)) pf->prw = std::move(pf_scratch_->prw);
    else pf->prw = DeviceBuffer(pids_cnt * sizeof(float));
    if (pf_scratch_ && pf_scratch_->pids_h.n >= pids_cnt) {
        pf->pids_h = std::move(pf_scratch_->pids_h);
    } else {
        pf->pids_h = PinnedArray<std::int32_t>(pids_cnt);
    }
    pf->sp = sp_.get();
    if (sab("pf_slow")) pf->slow_us = 3000;
    pf->warm_wrong = sab("pf_warm_wrong");
    pf->arena = ha_.get();
    Prefetch* raw = pf.get();
    pf->th = std::thread([raw] { raw->worker(); });
    pf_ = std::move(pf);
}

bool Engine::prefetch_enabled() const { return pf_ != nullptr; }

void Engine::set_pf_n(int n) {
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->set_pf_n(n); }
    if (!pf_) return;
    if (n <= 0) {
        pf_n_ = pf_n_default_;
        pf_vram_n_ = pf_vram_n_default_;
        return;
    }
    pf_n_ = std::min(16, n);
    pf_vram_n_ = std::min(pf_n_, pf_vram_n_default_ < pf_n_default_ ? pf_vram_n_default_ : pf_n_);
}

void Engine::set_pf_depth(int d) {
    if (peer_) peer_->set_pf_depth(d);
    if (pf_) pf_->depth.store(d >= 0 ? d : pf_->depth_default, std::memory_order_relaxed);
}

int Engine::attn_split_threshold() const { return attn_split_min_ >= 0 ? attn_split_min_ : std::min(192, k::qsa_dense_max_keys(cfg_.hd)); }

static std::size_t meminfo_bytes(const char* fmt) {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    std::size_t kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, fmt, &kb) == 1) break;
    std::fclose(f);
    return kb * 1024;
}
static std::size_t mem_available_bytes() { return meminfo_bytes("MemAvailable: %zu kB"); }
static std::size_t mem_free_bytes() { return meminfo_bytes("MemFree: %zu kB"); }

std::size_t Engine::enable_host_arena(std::size_t bytes, double pool_mib) {
    ha_.reset();
    if (pf_) pf_->arena = nullptr;
    if (xcs_.empty()) return 0;
    if (zc_ && !experts_sidecar_model()) {
        std::fprintf(stderr, "flash_next: host arena off: zero-copy experts DMA straight from the page cache\n");
        return 0;
    }
    const std::size_t avail = mem_available_bytes();
    const std::size_t free_now = mem_free_bytes();
    constexpr std::size_t kGiB = std::size_t(1) << 30;
    std::size_t budget = bytes;
    if (budget == 0) {
        const std::size_t floor_b = 32 * kGiB;
        budget = avail > floor_b ? std::min<std::size_t>(12 * kGiB, avail - floor_b) : 0;
        if (pool_mib != 0) budget = std::max(budget, pool_mib < 0 ? starlight::flash_next::kPoolDefaultBytes : static_cast<std::size_t>(pool_mib * 1048576.0));
    }
    const int n = static_cast<int>(budget / xc_max_slot_);
    if (n < 1) {
        std::fprintf(stderr, "flash_next: host arena off (budget %.2f GiB; MemAvailable %.1f GiB)\n", double(budget) / double(kGiB), double(avail) / double(kGiB));
        return 0;
    }
    auto ha = std::make_unique<HostArena>();
    ha->init(n, xc_max_slot_, false);
    ha->slots_per_chunk = std::max<int>(1, static_cast<int>((std::size_t(128) << 20) / xc_max_slot_));
    if (pool_mib != 0) {
        const std::size_t chunk_b = static_cast<std::size_t>(ha->slots_per_chunk) * xc_max_slot_, budget_b = static_cast<std::size_t>(n) * xc_max_slot_;
        const std::size_t want = pool_mib < 0 ? starlight::flash_next::kPoolDefaultBytes : static_cast<std::size_t>(pool_mib * 1048576.0);
        ha->min_pool_bytes = std::min(budget_b, (std::min(want, budget_b) + chunk_b - 1) / chunk_b * chunk_b);
        if (const char* pr = std::getenv("STARLIGHT_FN_ARENA_POOL_RESERVE_MIB")) ha->pool_free_reserve_bytes = static_cast<std::size_t>(std::max(0L, std::atol(pr))) << 20;
    }
    cuda_ok(cudaGetDevice(&ha->dev), "device");
    ha->floor_bytes = bytes ? 8 * kGiB : 32 * kGiB;
    if (const char* fr = std::getenv("STARLIGHT_FN_ARENA_FREE_RESERVE_MIB")) ha->free_reserve_bytes = static_cast<std::size_t>(std::max(0L, std::atol(fr))) << 20;
    if (const char* sg = std::getenv("STARLIGHT_FN_ARENA_SYNC")) ha->sync_grow = sg[0] == '1';
    ha->start_growth();
    ha_ = std::move(ha);
    if (pf_) pf_->arena = ha_.get();
    std::fprintf(stderr, "flash_next: pinned host arena budget %.2f GiB = %d expert slots (grown lazily from FREE memory only: keeps %.1f GiB MemFree; MemFree %.1f GiB, MemAvailable %.1f GiB)\n",
                 double(std::size_t(n) * xc_max_slot_) / double(kGiB), n, double(ha_->free_reserve_bytes) / double(kGiB), double(free_now) / double(kGiB), double(avail) / double(kGiB));
    if (ha_->min_pool_bytes)
        std::fprintf(stderr, "flash_next: host arena pool %d slots (%.2f GiB) taken first under a %.2f GiB MemFree reserve instead of %.1f GiB (the kernel's own watermarks keep it clear of reclaim; plan R22)\n",
                     static_cast<int>(ha_->min_pool_bytes / xc_max_slot_), double(ha_->min_pool_bytes) / double(kGiB), double(ha_->pool_free_reserve_bytes) / double(kGiB), double(ha_->free_reserve_bytes) / double(kGiB));
    return std::size_t(n) * xc_max_slot_;
}




void Engine::wait_tagged_ids(std::int32_t* words, std::size_t n, std::int32_t tag) {
    const std::int32_t want = tag << 12;
    volatile const std::int32_t* v = words;
    std::uint64_t spins = 0;
    const double t0 = now_ms();
    for (std::size_t i = 0; i < n;) {
        if ((v[i] & ~0xFFF) == want) {
            ++i;
            continue;
        }
        _mm_pause();
        if ((++spins & 0xFFFFF) == 0) {
            const cudaError_t e = cudaStreamQuery(stream_);
            if (e != cudaSuccess && e != cudaErrorNotReady) cuda_ok(e, "router ids poll");
            if (e == cudaSuccess && (v[i] & ~0xFFF) != want) fail("router ids: the stream is idle but the top-k's ids never arrived");
            if (now_ms() - t0 > 120000.0) fail("router ids: timed out");
        }
    }
    for (std::size_t i = 0; i < n; ++i) words[i] = v[i] & (cfg_.NE - 1);
}

void Engine::router_gemv(const std::uint16_t* W, const float* x, float* y, int T) {
    gemv_bf16_wide(W, x, y, cfg_.NE, T);
}

#if defined(STARLIGHT_FN_DENSE_DECODE)
static bool wide_gemv_off() {
    static const bool off = std::getenv("STARLIGHT_FN_WIDE_GEMV") && std::getenv("STARLIGHT_FN_WIDE_GEMV")[0] == '0';
    return off;
}
#endif

void Engine::gemv_bf16_wide(const std::uint16_t* W, const float* x, float* y, int n_out, int T) {
#if defined(STARLIGHT_FN_DENSE_DECODE)
    const bool wide_off = wide_gemv_off();
    if ((dd_mask_ & 32) && cfg_.D == 2560 && T <= kT) {
        if (n_out >= 2048) {
            if (!wide_off && k::dense_gemv_bf16_2560_mc(W, x, y, n_out, T, stream_)) return;
        } else if (k::dense_gemv_bf16_2560(W, x, y, n_out, T, stream_)) {
            return;
        }
    }
#endif
    k::gemv_bf16(W, x, y, cfg_.D, n_out, T, 1.f, k::Act::None, stream_);
}

void Engine::pf_predict(int target, const float* x_stream, int T) {
    auto& P = *pf_;
    P.cur_target = target;
    LayerWeights& wt = acquire(target);
    hc_pre(wt.hc_ffn, x_stream, T, P.pmixed.as<float>(), nullptr);
    if (!pf_router_fused(wt.router.d, T)) router_gemv(wt.router.d, P.pmixed.as<float>(), P.plog.as<float>(), T);
    pf_topk(T);
}

bool Engine::pf_router_fused(const std::uint16_t* Wr, int T) {
#if defined(STARLIGHT_FN_DENSE_DECODE)
    auto& P = *pf_;
    if (!rfuse_ || !topk_wave_ || !(dd_mask_ & 32) || !(dd_mask_ & 2) || cfg_.D != 2560 || cfg_.NE != 512 || T > kT || pf_n_ < 1 || pf_n_ > 16 || !sc_ || !sc_->rdone.data()) return false;
    const bool poll = ids_poll_ && ids_zc_ && P.pids_h.dp;
    std::int32_t tag = 0;
    if (poll) {
        pred_tag_ = (pred_tag_ + 1) & 0x7FFFF;
        if (pred_tag_ == 0) pred_tag_ = 1;
        tag = pred_tag_;
    }
    const bool conf = pf_conf_ && ids_zc_ && P.pids_h.dp;
#if defined(STARLIGHT_FN_GFX1100)
    static const bool pf_car = [] {
        const char* e = std::getenv("STARLIGHT_FN_PF_CAR");
        return !e || e[0] != '0';
    }();
#else
    static const bool pf_car = [] {
        const char* e = std::getenv("STARLIGHT_FN_PF_CAR");
        return e && e[0] == '1';
    }();
#endif
    const bool use_car = pf_car && car_on_ && sc_ && !sc_->car_bits.empty() && P.cur_target >= 0 && std::size_t(P.cur_target + 1) * 16 <= sc_->car_bits.size();
    const std::uint32_t* car_ptr = use_car ? sc_->car_bits.data() + std::size_t(P.cur_target) * 16 : nullptr;
    const float cbeta = use_car ? car_beta_ : 1.f;
    const int ckeep = use_car ? car_keep_ : pf_n_;
    HP("moe.pf_router_fused");
    if (!k::router_gemv_topk(Wr, nullptr, P.pmixed.as<float>(), P.plog.as<float>(), nullptr, cfg_.NE, 0, T, P.pids.as<std::int32_t>(), P.prw.as<float>(), pf_n_, stream_, ids_zc_ ? P.pids_h.dp : nullptr, tag << 12,
                             car_ptr, cbeta, ckeep, nullptr, conf ? 1 : 0, sc_->rdone.as<unsigned>() + 8)) {
        if (poll) pred_tag_ = (pred_tag_ - 1) & 0x7FFFF;
        return false;
    }
    pf_conf_valid_ = conf;
    P.fused_live = true;
    P.fused_tag = tag;
    return true;
#else
    (void)Wr; (void)T;
    return false;
#endif
}

void Engine::pf_topk(int T) {
    auto& P = *pf_;
    const bool poll = ids_poll_ && ids_zc_ && P.pids_h.dp;
    std::int32_t tag = 0;
    bool launched = false;
    if (P.fused_live) {
        P.fused_live = false;
        tag = P.fused_tag;
        launched = true;
    } else {
        if (poll) {
            pred_tag_ = (pred_tag_ + 1) & 0x7FFFF;
            if (pred_tag_ == 0) pred_tag_ = 1;
            tag = pred_tag_;
        }
        pf_conf_valid_ = false;
    }
#if defined(STARLIGHT_FN_DENSE_DECODE)
    if (!launched && pf_conf_ && topk_wave_ && (dd_mask_ & 2) && T <= kT && ids_zc_ && P.pids_h.dp) {
        static const std::uint32_t no_bias[16] = {};
        launched = pf_conf_valid_ = k::router_topk_wave_car(P.plog.as<float>(), P.pids.as<std::int32_t>(), P.prw.as<float>(), T, cfg_.NE, pf_n_, stream_, P.pids_h.dp, tag << 12, no_bias, 1.f, pf_n_, nullptr, 1);
    }
    if (!launched && topk_wave_ && (dd_mask_ & 2) && T <= kT)
        launched = k::router_topk_wave(P.plog.as<float>(), P.pids.as<std::int32_t>(), P.prw.as<float>(), T, cfg_.NE, pf_n_, stream_, ids_zc_ ? P.pids_h.dp : nullptr, tag << 12);
#endif
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
    if (!launched) launched = topk_exact_rows(P.plog.as<float>(), P.pids.as<std::int32_t>(), P.prw.as<float>(), T, cfg_.NE, pf_n_, stream_, ids_zc_ ? P.pids_h.dp : nullptr, tag << 12);
#endif
    if (!launched) k::router_topk(P.plog.as<float>(), P.pids.as<std::int32_t>(), P.prw.as<float>(), T, cfg_.NE, pf_n_, stream_, ids_zc_ ? P.pids_h.dp : nullptr, tag << 12);
    P.tag = tag;
    if (poll) return;
    if (!(ids_zc_ && P.pids_h.dp)) cuda_ok(cudaMemcpyAsync(P.pids_h.data(), P.pids.data(), std::size_t(T) * std::size_t(pf_n_) * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "pred D2H");
    cuda_ok(cudaEventRecord(P.ev_pred, stream_), "pred event");
}


bool Engine::pf_predict_stage(int stage, int target, const float* x_stream, int T, bool side) {
    auto& P = *pf_;
    P.cur_target = target;
    LayerWeights& wt = acquire(target);
    switch (stage) {
        case 0:
        case 1: {
#if defined(STARLIGHT_FN_DENSE_DECODE)
            const HcWeights& hc = wt.hc_ffn;
            if (!hc.down8.q || T > hc_fused_max_t_ || !hc_fused_ || cfg_.HC != 4) return false;
            const float alpha_d = 1.f / static_cast<float>((sab("hc_alpha") || (T == 1 && sab("hc_alpha_t1"))) ? cfg_.HC + 1 : cfg_.HC);
            return k::hc_pre_fused_fp8(hc.down8.q, hc.down8.sc, hc.up8.q, hc.up8.sc, nullptr, hc.norm, x_stream, P.pmixed.as<float>(), nullptr, side ? P.side_a.as<float>() : sc_->hc_a.as<float>(), side ? P.side_n.as<float>() : sc_->hc_n.as<float>(), T, cfg_.D,
                                       cfg_.rank, eps(), alpha_d, 1.f / static_cast<float>(cfg_.HC), stream_, nullptr, stage == 0 ? 1 : 2);
#else
            return false;
#endif
        }
        case 2:
            if (!pf_router_fused(wt.router.d, T)) router_gemv(wt.router.d, P.pmixed.as<float>(), P.plog.as<float>(), T);
            return true;
        default:
            pf_topk(T);
            return true;
    }
}

bool Engine::pf_side_begin(const LayerWeights& w, int i, const float* x, int T) {
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_pf_suppress_next(i)) return false;
#endif
    if (!pf_ || !pf_->side_stream || i + 1 >= le_ || pf_start_ || pf_skip_l_[static_cast<std::size_t>(i + 1) & 63]) return false;
    if (xc_of_layer_.empty()) return false;
    const ExpertCache* xc = xc_of_layer_[static_cast<std::size_t>(w.index)];
    if (!xc || w.expert_layout.bytes > xc->slot_bytes || xc->n_slots < 1) return false;
    if (!(T == 1 || ((spec_active_ || tail_pf_) && pf_window_ && T <= kPfRows))) return false;
    auto& P = *pf_;
    HP("moe.pf_side_begin");
    const cudaStream_t main_stream = stream_;
    if (pf_side_mode_ == 2) {
        cuda_ok(cudaEventRecord(P.ev_side_in, main_stream), "side in");
        cuda_ok(cudaStreamWaitEvent(P.side_stream, P.ev_side_in, 0), "side wait");
        cuda_ok(cudaEventRecord(P.ev_side_out, P.side_stream), "side out");
        pf_side_events_live_ = true;
        return false;
    }
    if (pf_side_mode_ != 4 && pf_side_mode_ != 5) {
        HP("moe.pf_side_event_in");
        cuda_ok(cudaEventRecord(P.ev_side_in, main_stream), "side in");
        cuda_ok(cudaStreamWaitEvent(P.side_stream, P.ev_side_in, 0), "side wait");
    }
    stream_ = P.side_stream;
    bool ok = false;
    try {
        ok = pf_predict_stage(0, i + 1, x, T, true);
        if (ok) {
            ok = pf_predict_stage(1, i + 1, x, T, true);
            if (!ok) fail("prediction side stream: the up projection refused a shape the down projection took");
            pf_predict_stage(2, i + 1, x, T, true);
            pf_predict_stage(3, i + 1, x, T, true);
            if (pf_side_mode_ != 5) cuda_ok(cudaEventRecord(P.ev_side_out, P.side_stream), "side out");
        }
    } catch (...) {
        stream_ = main_stream;
        throw;
    }
    stream_ = main_stream;
    return ok;
}


void Engine::pf_issue(int target, int T) {
    auto& P = *pf_;
    auto& xc = *xc_of_layer_[static_cast<std::size_t>(target)];
    sync_tier_expert_pin(target);
    const LayerWeights& wt = acquire(target);
    const std::uint8_t* tier = tier_expert_base(target);
    const auto& L = wt.expert_layout;
    if (L.bytes > xc.slot_bytes || xc.n_slots < 1) return;
    if (P.tag) wait_tagged_ids(P.pids_h.data(), std::size_t(T) * std::size_t(pf_n_), P.tag);
    else cuda_ok(cudaEventSynchronize(P.ev_pred), "pred wait");
    const int NE = cfg_.NE, K = pf_n_;
    const std::size_t gate_b = wt.gate_exps->nbytes / NE, up_b = wt.up_exps->nbytes / NE, down_b = wt.down_exps->nbytes / NE;
    Prefetch::Batch& b = P.batch[static_cast<std::size_t>(target)];
    if (b.active) fail("prefetch: a batch for this layer is still outstanding");
    while (b.warm_busy.load(std::memory_order_acquire)) std::this_thread::yield();
    b.reqs.clear();
    b.warm.clear();
    b.slots.clear();
    std::vector<std::pair<int, int>> want;
    std::vector<std::pair<int, int>> warm;
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(NE), 0);
    for (int j = 0; j < K; ++j) {
        for (int t = 0; t < T; ++t) {
            const std::int32_t wd = P.pids_h[std::size_t(t) * std::size_t(K) + std::size_t(j)];
            const int e = pf_conf_valid_ ? (wd & 0x1FF) : wd;
            const int q = pf_conf_valid_ ? ((wd >> 9) & 7) : 0;
            if (e < 0 || e >= NE || seen[static_cast<std::size_t>(e)]) continue;
            if (tp_world_ > 1 && !tp_owns(target, e)) continue;
            const std::uint32_t k = (static_cast<std::uint32_t>(target) << 16) | static_cast<std::uint32_t>(e);
            auto it = xc.where.find(k);
            if (it != xc.where.end()) {
                seen[static_cast<std::size_t>(e)] = 1;
                xc.touch(it->second);
                xc.epoch[static_cast<std::size_t>(it->second)] = std::max(xc.epoch[static_cast<std::size_t>(it->second)], xc.call + 1);
            } else {
                const int jq = j | (q << 4);
                if (q > pf_qmax_ && !sab("pf_gate_off")) {
                    if (q <= pf_qwarm_ && ha_) { seen[static_cast<std::size_t>(e)] = 1; warm.emplace_back(e, jq); }
                    continue;
                }
                seen[static_cast<std::size_t>(e)] = 1;
                if (j < pf_vram_n_) want.emplace_back(e, jq);
                else warm.emplace_back(e, jq);
            }
        }
    }
    for (const auto& [e, rank] : want) {
        const ExpSrc xs = exp_src(wt, e, gate_b, up_b, down_b, tier);
        if (!xs.rec && experts_sidecar_model() && !ha_) continue;
        const int slot = xc.alloc_slot();
        if (slot < 0) break;
        const std::uint32_t k = (static_cast<std::uint32_t>(target) << 16) | static_cast<std::uint32_t>(e);
        xc.assign(slot, k, xc.call + 1, !sab("pf_mru"));
        xc.spec[static_cast<std::size_t>(slot)] = 1;
        xc.spec_rank[static_cast<std::size_t>(slot)] = static_cast<std::uint8_t>(rank);
        xc.set_pending(slot, true);
        ++xc.spec_filled;
        if (g_ls.on) ++g_ls.fill[target & 63];
        g_ls.fill_rec(k, 1);
        ++xc.rank_filled[rank & 15];
        ++xc.conf_filled[(rank >> 4) & 7];
        xc.spec_bytes += L.bytes;
        Prefetch::Req r;
        r.dst = xc.addr(slot);
        r.total = L.bytes;
        {
            r.src[0] = xs.g;
            r.src[1] = xs.u;
            r.src[2] = xs.d;
            r.rec = xs.rec;
            if (!wt.k15_pinned && !tier) cold::hint_expert(xs, gate_b, up_b, down_b);
        }
        r.off[0] = 0;
        r.off[1] = L.up_off;
        r.off[2] = L.down_off;
        r.bytes[0] = gate_b;
        r.bytes[1] = up_b;
        r.bytes[2] = down_b;
        if (ha_ && !wt.k15_pinned && !tier) {
            auto it = ha_->where.find(k);
            if (it != ha_->where.end()) {
                ha_->touch(it->second);
                ha_->epoch[static_cast<std::size_t>(it->second)] = std::max(ha_->epoch[static_cast<std::size_t>(it->second)], xc.call + 1);
                if (ha_->spec[static_cast<std::size_t>(it->second)]) { ha_->spec[static_cast<std::size_t>(it->second)] = 0; ++ha_->warm_used; }
                r.arena = ha_->addr(it->second);
                ++ha_->pf_hits;
            } else if (const int as = ha_->alloc_slot(); as >= 0) {
                ha_->assign(as, k, xc.call + 1);
                ha_->set_pending(as, true);
                r.arena = ha_->addr(as);
                r.stage = true;
                r.arena_slot = as;
                ++ha_->pf_stages;
            } else if (!r.rec && experts_sidecar_model()) {
                xc.set_pending(slot, false);
                xc.spec[static_cast<std::size_t>(slot)] = 0;
                --xc.spec_filled;
                xc.spec_bytes -= L.bytes;
                continue;
            } else {
                ++ha_->pf_pageable;
            }
        }
        b.reqs.push_back(r);
        b.slots.push_back(slot);
    }
    if (ha_ && !wt.k15_pinned && !tier) {
        for (const auto& [e, rank] : warm) {
            (void)rank;
            const std::uint32_t k = (static_cast<std::uint32_t>(target) << 16) | static_cast<std::uint32_t>(e);
            if (ha_->where.find(k) != ha_->where.end()) continue;
            const int as = ha_->alloc_slot();
            if (as < 0) break;
            ha_->assign(as, k, 0, true);
            ha_->spec[static_cast<std::size_t>(as)] = 1;
            ha_->set_pending(as, true);
            Prefetch::Req r;
            r.arena = ha_->addr(as);
            r.stage = true;
            r.arena_slot = as;
            {
                const ExpSrc xs = exp_src(wt, e, gate_b, up_b, down_b, tier);
                r.src[0] = xs.g;
                r.src[1] = xs.u;
                r.src[2] = xs.d;
                r.rec = xs.rec;
                cold::hint_expert(xs, gate_b, up_b, down_b);
            }
            r.off[0] = 0;
            r.off[1] = L.up_off;
            r.off[2] = L.down_off;
            r.bytes[0] = gate_b;
            r.bytes[1] = up_b;
            r.bytes[2] = down_b;
            r.total = L.bytes;
            b.warm.push_back(r);
            ++ha_->warm_staged;
        }
    }
    if (b.reqs.empty() && b.warm.empty()) return;
    b.active = !b.reqs.empty();
    b.issued = false;
    if (!b.warm.empty()) b.warm_busy.store(true, std::memory_order_release);
    ++xc.prefetch_batches;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.q.push_back(target);
    }
    P.cv.notify_one();
}


void Engine::pf_consume(int layer) {
    auto& P = *pf_;
    Prefetch::Batch& b = P.batch[static_cast<std::size_t>(layer)];
    if (!b.active) return;
    {
        std::unique_lock<std::mutex> lk(P.mu);
        P.cv_done.wait(lk, [&] { return b.issued; });
        if (!P.err.empty()) fail("prefetch copy: " + P.err);
    }
    if (!sab("pf_no_event_wait")) cuda_ok(cudaStreamWaitEvent(stream_, b.ev, 0), "prefetch wait");
    for (const int slot : b.slots) xc_of_layer_[static_cast<std::size_t>(layer)]->set_pending(slot, false);
    b.active = false;
    b.issued = false;
}

void Engine::kv_tail_drain() {
    if (pf_) {
        for (int l = 0; l < cfg_.L && l < Prefetch::kMaxLayers; ++l)
            if (pf_->batch[static_cast<std::size_t>(l)].active) pf_consume(l);
    }
    if ((kvt_ && kvt_->l2_mode) || kvt_car_retired_) {
        if (stream_) cuda_ok(cudaStreamSynchronize(stream_), "kv tail l2 sync");
        if (dmd_stream_) cuda_ok(cudaStreamSynchronize(dmd_stream_), "kv tail dmd sync");
    }
}

void Engine::kv_tail_move(int frontier, bool allow_activate) {
    if (!kvt_) return;
    auto& K = *kvt_;
    const int lim = frontier + kvt_soft_;
    const int tgt = static_cast<int>(std::lower_bound(K.slots.begin(), K.slots.end(), lim, [](const KvTail::Slot& a, int v) { return a.thr < v; }) - K.slots.begin());
    if (tgt > K.n_retired) {
        kv_tail_drain();
        ++K.events;
        int live = 0;
        for (int i = K.n_retired; i < tgt; ++i) {
            auto& sl = K.slots[static_cast<std::size_t>(i)];
            if (sl.pool->is_pending(sl.s)) fail("kv tail: a slot being taken back still has a copy in flight");
            if (K.l2_mode || sl.pool->l2_mode) {
                if (sl.pool->l2.retire(sl.s - sl.pool->n_primary)) ++live;
            } else {
                if (sl.pool->foreign_retire(sl.s)) ++live;
            }
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
            if (sab("kvtail_poison")) cuda_ok(cudaMemsetAsync(sl.pool->addr(sl.s), 0xFF, sl.pool->slot_bytes, stream_), "kv tail poison"); else
#endif
            if (!sab("kvtail_noscrub")) cuda_ok(cudaMemsetAsync(sl.pool->addr(sl.s), 0, sl.pool->slot_bytes, stream_), "kv tail scrub");
            ++K.retired;
        }
        K.evicted += static_cast<std::uint64_t>(live);
        if (K.verbose) std::fprintf(stderr, "flash_next: KV-tail slots: %d taken back at position %d (%d held live experts; %d of %zu still lent)\n", tgt - K.n_retired, frontier, live, static_cast<int>(K.slots.size()) - tgt, K.slots.size());
    } else if (tgt < K.n_retired) {
        if (!allow_activate || (kvt_car_retired_ && !K.l2_mode)) return;
        for (int i = tgt; i < K.n_retired; ++i) {
            auto& sl = K.slots[static_cast<std::size_t>(i)];
            if (K.l2_mode || sl.pool->l2_mode) sl.pool->l2.activate(sl.s - sl.pool->n_primary);
            else sl.pool->foreign_activate(sl.s, !K.first);
            ++K.rearmed;
        }
        if (K.verbose) std::fprintf(stderr, "flash_next: KV-tail slots: %d lent again at frontier %d (%d of %zu lent)\n", K.n_retired - tgt, frontier, static_cast<int>(K.slots.size()) - tgt, K.slots.size());
    }
    K.n_retired = tgt;
    kvt_next_ = tgt < static_cast<int>(K.slots.size()) ? K.slots[static_cast<std::size_t>(tgt)].thr : 0x7fffffff;
}

void Engine::kv_tail_retire(int pos_end) {
    if (sab("kvtail_noretire")) return;
    if (sab("kvtail_noguard_all")) return;
    kv_tail_move(pos_end, false);
}

void Engine::kv_tail_rearm(int frontier) {
    if (sab("kvtail_noretire") || (kvt_ && kvt_->never)) return;
    kv_tail_move(frontier, true);
}

void Engine::kv_tail_check(int pos_end) const {
    if (pos_end > kvt_next_ && !sab("kvtail_noretire"))
        fail("kv tail: a KV write up to position " + std::to_string(pos_end) + " reaches the lent cache slot starting at row " + std::to_string(kvt_next_) + " (a KV-writing entry point skipped kv_tail_ensure)");
}

bool Engine::retire_kv_tail_slots_if_concurrent(int active_lanes) {
    if (kvt_car_retired_) return true;
    if (!kv_slots_should_retire_for_concurrent(car_on_, active_lanes, std::getenv("STARLIGHT_FN_KV_SLOTS"))) return false;
    auto has_unretired = [](const std::unique_ptr<KvTail>& k) {
        return k && !k->never && !k->l2_mode && k->n_retired < static_cast<int>(k->slots.size());
    };
    bool any = has_unretired(kvt_);
    for (const auto& slot : lanes_) {
        if (has_unretired(slot.kvt)) any = true;
    }
    if (!any) {
        if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); if (peer_->retire_kv_tail_slots_if_concurrent(active_lanes)) kvt_car_retired_ = true; }
        return kvt_car_retired_;
    }
    if (any) {
        if (stream_) cuda_ok(cudaStreamSynchronize(stream_), "retire_kv_tail_slots sync");
        if (dmd_stream_) cuda_ok(cudaStreamSynchronize(dmd_stream_), "retire_kv_tail_slots dmd sync");
        if (ck_ && ck_->cs) cuda_ok(cudaStreamSynchronize(ck_->cs), "retire_kv_tail_slots cs sync");
        if (pf_) {
            for (int l = 0; l < cfg_.L && l < Prefetch::kMaxLayers; ++l)
                if (pf_->batch[static_cast<std::size_t>(l)].active) pf_consume(l);
        }
        for (auto& pool : xcs_) {
            if (!pool->fptr.empty() && !pool->l2_mode) {
                pool->l2.init(static_cast<int>(pool->fptr.size()));
                pool->l2_mode = true;
            }
        }
        std::size_t moved = 0, live_evicted = 0;
        auto move_to_l2 = [&](std::unique_ptr<KvTail>& k) {
            if (!has_unretired(k)) return;
            for (int i = k->n_retired; i < static_cast<int>(k->slots.size()); ++i) {
                auto& sl = k->slots[static_cast<std::size_t>(i)];
                if (sl.pool->is_pending(sl.s)) fail("retire_kv_tail_slots: a slot moving to L2 still has a copy in flight");
                if (sl.pool->foreign_retire(sl.s)) ++live_evicted;
                sl.pool->l2.activate(sl.s - sl.pool->n_primary);
                ++moved;
            }
            k->l2_mode = true;
        };
        move_to_l2(kvt_);
        for (auto& slot : lanes_) move_to_l2(slot.kvt);
        if (stream_) cuda_ok(cudaStreamSynchronize(stream_), "retire_kv_tail_slots drain");
        std::fprintf(stderr, "flash_next: KV-tail slots moved %zu slots to VictimL2 (%zu held live L1 experts) for concurrent multi-lane CAR\n", moved, live_evicted);
    }
    kvt_car_retired_ = true;
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); if (peer_->retire_kv_tail_slots_if_concurrent(active_lanes)) kvt_car_retired_ = true; }
    return kvt_car_retired_;
}

void Engine::rearm_kv_tail_slots_if_idle(int active_lanes, double single_elapsed_s, double cooldown_s) {
    if (!kvt_car_retired_) return;
    if (!kv_slots_should_rearm_after_idle(car_on_, active_lanes, single_elapsed_s, cooldown_s, std::getenv("STARLIGHT_FN_KV_SLOTS"))) return;
    kvt_car_retired_ = false;
    if (stream_) cuda_ok(cudaStreamSynchronize(stream_), "rearm_kv_tail_slots sync");
    if (dmd_stream_) cuda_ok(cudaStreamSynchronize(dmd_stream_), "rearm_kv_tail_slots dmd sync");
    if (ck_ && ck_->cs) cuda_ok(cudaStreamSynchronize(ck_->cs), "rearm_kv_tail_slots cs sync");
    if (pf_) {
        for (int l = 0; l < cfg_.L && l < Prefetch::kMaxLayers; ++l)
            if (pf_->batch[static_cast<std::size_t>(l)].active) pf_consume(l);
    }
    for (auto& pool : xcs_) {
        pool->l2.flush();
        pool->l2_mode = false;
    }
    const int prev_lane = cur_lane_;
    std::size_t active_slots = 0;
    auto count_active = [](const std::unique_ptr<KvTail>& k) -> std::size_t {
        if (!k || k->n_retired >= static_cast<int>(k->slots.size())) return 0;
        return k->slots.size() - static_cast<std::size_t>(k->n_retired);
    };
    auto move_back_to_l1 = [&](std::unique_ptr<KvTail>& k) {
        if (!k) return;
        k->l2_mode = false;
        if (!k->never) {
            for (int i = k->n_retired; i < static_cast<int>(k->slots.size()); ++i) {
                auto& sl = k->slots[static_cast<std::size_t>(i)];
                sl.pool->foreign_activate(sl.s, !k->first);
                ++k->rearmed;
            }
        }
    };
    if (lanes_.empty()) {
        move_back_to_l1(kvt_);
        kv_tail_rearm(static_cast<int>(hist_.size()));
        active_slots = count_active(kvt_);
    } else {
        for (int l = 0; l < static_cast<int>(lanes_.size()); ++l) {
            select_lane(l);
            move_back_to_l1(kvt_);
            kv_tail_rearm(static_cast<int>(hist_.size()));
            active_slots += count_active(kvt_);
        }
        if (cur_lane_ != prev_lane) select_lane(prev_lane);
    }
    if (stream_) cuda_ok(cudaStreamSynchronize(stream_), "rearm_kv_tail_slots drain");
    std::fprintf(stderr, "flash_next: KV-tail slots re-armed to L1 after %.1fs single/idle cooldown (%zu unused tail slots available)\n",
                 single_elapsed_s, active_slots);
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->rearm_kv_tail_slots_if_idle(active_lanes, single_elapsed_s, cooldown_s); }
}


void Engine::moe(const LayerWeights& w, const float* h, const float* x_stream, int T, float* out, LayerTrace* tr, float* x_inject) {
    const double t_enter = now_ms();
    maybe_trim_cgroup_slabs();
    cold::update();
    sync_tier_expert_pin(w.index);
    const std::uint8_t* tier = tier_expert_base(w.index);
    auto& s = *sc_;
    const int D = cfg_.D, K = cfg_.K, FF = cfg_.FF, NE = cfg_.NE;
    const auto& L = w.expert_layout;
    ExpertCache* xc = (!xc_of_layer_.empty() && L.bytes <= xc_of_layer_[static_cast<std::size_t>(w.index)]->slot_bytes && xc_of_layer_[static_cast<std::size_t>(w.index)]->n_slots > 0)
                          ? xc_of_layer_[static_cast<std::size_t>(w.index)]
                          : nullptr;
    if (!xc) ensure_blob_capacity(L.bytes);
    const bool use_pf = xc && pf_ && !tr && (T == 1 || ((spec_active_ || tail_pf_) && pf_window_ && T <= kPfRows));


    const bool poll = ids_poll_ && ids_zc_ && s.ids_h.dp;
    std::int32_t ids_tag = 0;
    if (poll) {
        ids_tag_ = (ids_tag_ + 1) & 0x7FFFF;
        if (ids_tag_ == 0) ids_tag_ = 1;
        ids_tag = ids_tag_;
    }
    std::int32_t* const zc = ids_zc_ ? s.ids_h.dp : nullptr;
    bool rfused = false;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    const bool moe_gate_lora = loop_adapter_ && loop_adapter_->has_lora(cur_layer_, cur_pass_, LoopLoraSlot::MoeGate);
#else
    constexpr bool moe_gate_lora = false;
#endif
#if defined(STARLIGHT_FN_DENSE_DECODE)
    if (!moe_gate_lora && rfuse_ && fuse_ && (dd_mask_ & 32) && (dd_mask_ & 2) && D == 2560 && NE == 512 && T <= kT && K >= 1 && K <= 16 && s.rdone.data()) {
        const bool car = car_on_ && xc && !tr && !s.car_bits.empty() && w.index >= 0 && std::size_t(w.index + 1) * 16 <= s.car_bits.size();
        if (car || topk_wave_) {
            HP("moe.router_fused");
            if (car_audit_ && (++car_audit_calls_ & 0xFFFu) == 0) car_audit("moe");
            rfused = k::router_gemv_topk(w.router.d, w.shared_gate.d, h, s.router_logits.as<float>(), s.sgl.as<float>(), NE, 1, T, s.ids.as<std::int32_t>(), s.rw.as<float>(), K, stream_, zc, ids_tag << 12,
                                         car ? s.car_bits.data() + std::size_t(w.index) * 16 : nullptr, car_beta_, car_keep_, car && s.car_stat.data() ? s.car_stat.as<unsigned long long>() : nullptr, 0, s.rdone.as<unsigned>());
        }
    }
#endif
    if (!rfused) {
        HP("moe.router_gemv");
        if (fuse_) {
#if defined(STARLIGHT_FN_DENSE_DECODE)
            if (!((dd_mask_ & 32) && D == 2560 && T <= kT && k::dense_gemv_bf16_x2_2560(w.router.d, w.shared_gate.d, h, s.router_logits.as<float>(), s.sgl.as<float>(), NE, 1, T, stream_)))
#endif
                k::gemv_bf16_x2(w.router.d, w.shared_gate.d, h, s.router_logits.as<float>(), s.sgl.as<float>(), D, NE, 1, T, stream_);
        } else {
            router_gemv(w.router.d, h, s.router_logits.as<float>(), T);
        }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (moe_gate_lora) {
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::MoeGate, h, LoopPrec::F32, s.router_logits.data(), LoopPrec::F32, T, stream_);
        }
#endif
    }
    if (!rfused) {
        HP("moe.router_topk");
#if defined(STARLIGHT_FN_DENSE_DECODE)
        if ((dd_mask_ & 2) && T <= kT) {
            if (car_audit_ && (++car_audit_calls_ & 0xFFFu) == 0) car_audit("moe");
            if (car_on_ && xc && !tr && !s.car_bits.empty() && w.index >= 0 && std::size_t(w.index + 1) * 16 <= s.car_bits.size() &&
                k::router_topk_wave_car(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_, zc, ids_tag << 12, s.car_bits.data() + std::size_t(w.index) * 16, car_beta_, car_keep_, s.car_stat.data() ? s.car_stat.as<unsigned long long>() : nullptr)) {
            } else if (!(topk_wave_ && k::router_topk_wave(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_, zc, ids_tag << 12)))
                k::router_topk_fast(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_, zc, ids_tag << 12);
        } else
#elif defined(STARLIGHT_FN_CUDA_CAR)
        if (car_audit_ && (++car_audit_calls_ & 0xFFFu) == 0) car_audit("moe");
        std::uint32_t car_merged[16];
        const std::uint32_t* car_row = nullptr;
        if (car_on_ && !tr && T <= kT && w.index >= 0) {
#if defined(STARLIGHT_FN_CUDA_TP2)
            if (tp_world_ > 1) {
                if (tp_car_row(w.index, car_merged)) car_row = car_merged;
            } else
#endif
            if (xc && !s.car_bits.empty() && std::size_t(w.index + 1) * 16 <= s.car_bits.size()) car_row = s.car_bits.data() + std::size_t(w.index) * 16;
        }
        if (car_row && k::router_topk_wave_car(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_, zc, ids_tag << 12, car_row, car_beta_, car_keep_, s.car_stat.data() ? s.car_stat.as<unsigned long long>() : nullptr, 0, car_win_beta_)) {
        } else
#endif
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
        if (!topk_exact_rows(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_, zc, ids_tag << 12))
#endif
        k::router_topk(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_, zc, ids_tag << 12);
    }
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ > 1) {
        HP("moe.tp_own_mask");
        tp::own_mask(s.ids.as<std::int32_t>(), s.rw.as<float>(), T * K, tp_->own_dev.as<std::uint8_t>() + std::size_t(cur_layer_) * NE, tp_rank_, stream_);
    }
#endif
    if (!poll) {
        HP("moe.ids_d2h");
        if (!(ids_zc_ && s.ids_h.dp)) cuda_ok(cudaMemcpyAsync(s.ids_h.data(), s.ids.data(), std::size_t(T) * K * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "ids D2H");
        cuda_ok(cudaEventRecord(ids_ev_, stream_), "ids event");
    }

    const bool q8_launched = q8_of_ != h;
    quantize(h, D, T);
    const bool side_live = pf_side_live_;
    pf_side_live_ = false;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    const bool pf_next = use_pf && cur_layer_ + 1 < le_ && !pf_start_ && !pf_skip_l_[(cur_layer_ + 1) & 63] && !loop_pf_suppress_next(cur_layer_);
#else
    const bool pf_next = use_pf && cur_layer_ + 1 < le_ && !pf_start_ && !pf_skip_l_[(cur_layer_ + 1) & 63];
#endif
    const bool has_sh = w.sh_gate.d != nullptr;
    bool il = has_sh && pf_next && anyord_ && !side_live;
    if (has_sh) {
    if (q8_launched) matvec(sab("shared_swap") ? w.sh_up : w.sh_gate, s.q8.data(), s.sh_g.as<float>(), T);
    {
        FN_ANY_ORDER(ao);
        if (!q8_launched) matvec(sab("shared_swap") ? w.sh_up : w.sh_gate, s.q8.data(), s.sh_g.as<float>(), T);
        matvec(sab("shared_swap") ? w.sh_gate : w.sh_up, s.q8.data(), s.sh_u.as<float>(), T);
        if (il) il = pf_predict_stage(0, cur_layer_ + 1, x_stream, T);
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShGate, h, LoopPrec::F32, s.sh_g.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShUp, h, LoopPrec::F32, s.sh_u.data(), LoopPrec::F32, T, stream_);
    }
#endif
    {
        HP("moe.shared_swiglu");
        const int FFs = w.sh_gate.n_out;
        if (vendored_quant_) bk::native_swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FFs, T, reinterpret_cast<void*>(stream_));
        else k::swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FFs * T, stream_);
    }
    if (il) {
        FN_ANY_ORDER(ao);
        pf_predict_stage(1, cur_layer_ + 1, x_stream, T);
    }
    matvec(w.sh_down, s.q8h.data(), s.shared.as<float>(), T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_ && loop_adapter_->has_lora(cur_layer_, cur_pass_, LoopLoraSlot::ShDown)) {
        const int FFs = w.sh_gate.n_out;
        LoopAdapter::swiglu_f32(s.sh_g.as<float>(), s.sh_u.as<float>(), s.sh_g.as<float>(), FFs * T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShDown, s.sh_g.data(), LoopPrec::F32, s.shared.data(), LoopPrec::F32, T, stream_);
    }
#endif
    }
    if (il) {
        {
            FN_ANY_ORDER(ao);
            pf_predict_stage(2, cur_layer_ + 1, x_stream, T);
        }
        pf_predict_stage(3, cur_layer_ + 1, x_stream, T);
    }
    if (!fuse_) {
        HP("moe.shared_gate_gemv");
        k::gemv_bf16(w.shared_gate.d, h, s.sgl.as<float>(), D, 1, T, 1.f, k::Act::None, stream_);
    }
    if (sab("shared_gate0")) cuda_ok(cudaMemsetAsync(s.sgl.data(), 0, std::size_t(T) * sizeof(float), stream_), "sabotage");
    if (pf_next && !il && !side_live) pf_predict(cur_layer_ + 1, x_stream, T);

    if (p3_pending_) {
        p3_pending_ = false;
        HP("moe.pf_issue_p3");
        pf_issue(cur_layer_, T);
    }
    const double t_pre_sync = now_ms();
    if (poll) wait_tagged_ids(s.ids_h.data(), std::size_t(T) * K, ids_tag);
    else cuda_ok(cudaEventSynchronize(ids_ev_), "router ids");
    const double t_post_sync = now_ms();
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ > 1) tp_route_note(s.ids_h.data(), std::size_t(T) * K);
#endif
    if (route_trace_) {
        const std::int32_t hdr[3] = {cur_layer_, T, cur_pos0_};
        if (std::fwrite(hdr, sizeof hdr, 1, route_trace_) != 1 || std::fwrite(s.ids_h.data(), sizeof(std::int32_t), std::size_t(T) * K, route_trace_) != std::size_t(T) * K)
            fail("route trace write failed");
    }

    {
        bool bad = false;
        for (std::size_t i = 0; i < std::size_t(T) * K && !bad; ++i) bad = s.ids_h[i] < 0 || s.ids_h[i] >= NE;
        if (bad) {
            static int recovered = 0;
            const std::int32_t first_bad = [&] { for (std::size_t i = 0; i < std::size_t(T) * K; ++i) if (s.ids_h[i] < 0 || s.ids_h[i] >= NE) return s.ids_h[i]; return -1; }();
            cuda_ok(cudaStreamSynchronize(stream_), "ids recovery sync");
            std::vector<std::int32_t> dv(std::size_t(T) * K);
            cuda_ok(cudaMemcpy(dv.data(), s.ids.data(), dv.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "ids recovery copy");
            std::size_t same = 0;
            for (std::size_t i = 0; i < dv.size(); ++i) same += (dv[i] == s.ids_h[i]);
            if (++recovered <= 5)
                std::fprintf(stderr, "flash_next: router id mirror held a bad word (%d, layer %d, T %d, %zu of %zu words match the device's copy): re-read from the device (recovery #%d)\n", first_bad, cur_layer_, T, same, dv.size(), recovered);
            for (std::size_t i = 0; i < dv.size(); ++i) s.ids_h[i] = dv[i];
        }
    }
    std::unordered_map<int, int> group_of;
    std::vector<int> experts;
    std::vector<std::vector<std::pair<int, int>>> members;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            int e = s.ids_h[std::size_t(t) * K + j];
            if (e >= NE) e &= (NE - 1);
            if (e < 0 || e >= NE) {
                cuda_ok(cudaStreamSynchronize(stream_), "ids recovery sync");
                cuda_ok(cudaMemcpy(&e, s.ids.as<std::int32_t>() + (std::size_t(t) * K + j), sizeof(int), cudaMemcpyDeviceToHost), "id recovery copy");
                e &= (NE - 1);
            }
            if (e < 0 || e >= NE) fail("router produced an out-of-range expert id [moe(decode): id " + std::to_string(e) + ", layer " + std::to_string(cur_layer_) + "]");
            if (tp_world_ > 1 && !tp_owns(cur_layer_, e)) continue;
            auto it = group_of.find(e);
            if (it == group_of.end()) {
                it = group_of.emplace(e, static_cast<int>(experts.size())).first;
                experts.push_back(e);
                members.emplace_back();
            }
            members[static_cast<std::size_t>(it->second)].emplace_back(t, j);
        }
    }
#if defined(STARLIGHT_FN_CUDA_CPU_MISS)
    cpumiss::Call* cpu_call = nullptr;
    int cpu_slot = 0;
    unsigned cpu_want = 0;
    std::vector<std::pair<int, int>> cpu_dst;
#endif
#if defined(STARLIGHT_FN_CUDA_CPU_MISS)
    if (cpu_miss_ && xc && !tr && T <= kT && w.index >= 0 && w.index < 64 && !experts.empty()) {
        auto* const cex = static_cast<cpumiss::Executor*>(cpu_ex_);
        std::int8_t& lok = cpu_layer_ok_[static_cast<std::size_t>(w.index)];
        if (lok < 0) lok = (L.n_embd == D && L.n_ff == FF && cex->supports(L.gu_type, L.d_type, D, FF)) ? 1 : 0;
        if (lok == 1) {
            const auto mkey = [&](int e) { return (static_cast<std::uint32_t>(cur_layer_) << 16) | static_cast<std::uint32_t>(e); };
            std::vector<int> miss_g;
            for (int g = 0; g < static_cast<int>(experts.size()); ++g)
                if (xc->where.find(mkey(experts[static_cast<std::size_t>(g)])) == xc->where.end()) miss_g.push_back(g);
            if (!miss_g.empty()) {
                std::stable_sort(miss_g.begin(), miss_g.end(), [&](int a, int b) { return members[static_cast<std::size_t>(a)].size() < members[static_cast<std::size_t>(b)].size(); });
                std::vector<char> take(experts.size(), 0), fill(experts.size(), 0);
                if (cpu_admit_ > 0 && cpu_seen_.empty()) cpu_seen_.assign(std::size_t(64) * static_cast<std::size_t>(NE), 0);
                std::vector<int> npairs(experts.size(), 0);
                std::vector<std::uint8_t*> seenp(experts.size(), nullptr);
                for (std::size_t g = 0; g < experts.size(); ++g) {
                    npairs[g] = static_cast<int>(members[g].size());
                    if (cpu_admit_ > 0) seenp[g] = &cpu_seen_[static_cast<std::size_t>(w.index) * static_cast<std::size_t>(NE) + static_cast<std::size_t>(experts[g])];
                }
                int n_plan = static_cast<int>(miss_g.size());
                if (cpu_keep_ > 0) n_plan = std::max(0, n_plan - cpu_keep_);
                if (cpu_frac_ < 100) n_plan = std::min(n_plan, static_cast<int>(miss_g.size()) * cpu_frac_ / 100);
                const cpumiss::MissPlan plan = cpumiss::plan_misses(miss_g.data(), n_plan, npairs.data(), seenp.data(), cpu_admit_, false, cpu_miss_cap_, take.data(), fill.data());
                const int np = plan.np, ne = plan.ne;
                cpu_admitted_ += plan.admitted;
                cpu_over_cap_ += plan.over_cap;
                if (np > 0) {
                    const double t_h0 = now_ms();
                    if (cpu_async_) {
                        if (++cpu_seq_ == 0) cpu_seq_ = 1;
                        cpu_want = cpu_seq_;
                        cpu_slot = static_cast<int>(cpu_want % static_cast<unsigned>(cpu_ring_));
                        if (cudaEventQuery(cpu_ring_ev_[static_cast<std::size_t>(cpu_slot)]) != cudaSuccess) {
                            (void)cudaGetLastError();
                            cuda_ok(cudaEventSynchronize(cpu_ring_ev_[static_cast<std::size_t>(cpu_slot)]), "cpu ring slot");
                            ++cpu_slot_stalls_;
                        }
                        if (s.cpu_err.p[0]) fail("CPU-computed misses: the card's wait for the CPU's rows ran out (the CPU pool did not finish a call in 2 s)");
                        {
                            const cpumiss::Call::Times tt = static_cast<cpumiss::Call*>(cpu_ring_call_[static_cast<std::size_t>(cpu_slot)])->times();
                            if (tt.begin > 0 && tt.done >= tt.begin && tt.first >= tt.begin && tt.p1 >= tt.first) {
                                cpu_lat_first_us_ += double(tt.first - tt.begin) / 1e3;
                                cpu_lat_p1_us_ += double(tt.p1 - tt.begin) / 1e3;
                                cpu_lat_done_us_ += double(tt.done - tt.begin) / 1e3;
                                ++cpu_lat_n_;
                            }
                        }
                    }
                    float* const cpu_y_base = s.cpu_y.data() + (cpu_async_ ? static_cast<std::size_t>(cpu_slot) * static_cast<std::size_t>(cpumiss::kMaxPairs) * static_cast<std::size_t>(D) : std::size_t(0));
                    {
                        HP("moe.cpu_h_d2h");
                        cuda_ok(cudaMemcpyAsync(s.cpu_h.data(), h, std::size_t(T) * D * sizeof(float), cudaMemcpyDeviceToHost, dmd_stream_ ? dmd_stream_ : stream_), "cpu miss h D2H");
                        cuda_ok(cudaEventRecord(cpu_ev_, dmd_stream_ ? dmd_stream_ : stream_), "cpu miss h event");
                    }
                    const std::size_t cgb = w.gate_exps->nbytes / NE, cub = w.up_exps->nbytes / NE, cdb = w.down_exps->nbytes / NE;
                    std::vector<cpumiss::PairSpec> specs;
                    specs.reserve(static_cast<std::size_t>(np));
                    std::vector<int> keep_e;
                    std::vector<std::vector<std::pair<int, int>>> keep_m;
                    for (std::size_t g = 0; g < experts.size(); ++g) {
                        if (!take[g]) {
                            keep_e.push_back(experts[g]);
                            keep_m.push_back(std::move(members[g]));
                            continue;
                        }
                        const ExpSrc xs = exp_src(w, experts[g], cgb, cub, cdb, tier);
                        if (cpu_hint_ && !w.k15_pinned && !tier) cold::hint_expert_always(xs, cgb, cub, cdb);
                        for (const auto& [t, j] : members[g]) {
                            cpumiss::PairSpec ps;
                            ps.gate = xs.g;
                            ps.up = xs.u;
                            ps.down = xs.d;
                            ps.token = t;
                            ps.out = cpu_y_base + specs.size() * static_cast<std::size_t>(D);
                            specs.push_back(ps);
                            cpu_dst.emplace_back(t, j);
                        }
                    }
                    experts.swap(keep_e);
                    members.swap(keep_m);
                    {
                        std::uint32_t spins = 0;
                        for (;;) {
                            const cudaError_t ce = cudaEventQuery(cpu_ev_);
                            if (ce == cudaSuccess) break;
                            if (ce != cudaErrorNotReady) cuda_ok(ce, "cpu miss h copy");
                            _mm_pause();
                            if ((++spins & 0x3FF) == 0) {
                                const cudaError_t q = cudaStreamQuery(stream_);
                                if (q != cudaSuccess && q != cudaErrorNotReady) cuda_ok(q, "cpu miss stream poll");
                            }
                        }
                    }
                    cpu_d2h_ms_ += now_ms() - t_h0;
                    cpumiss::Shape csh;
                    csh.gu_type = L.gu_type;
                    csh.d_type = L.d_type;
                    csh.D = D;
                    csh.FF = FF;
                    csh.gu_row = L.gu_row;
                    csh.d_row = L.d_row;
                    cpu_call = static_cast<cpumiss::Call*>(cpu_async_ ? cpu_ring_call_[static_cast<std::size_t>(cpu_slot)] : cpu_call_);
                    if (cpu_async_) cpu_call->arm(s.cpu_flag.data() + static_cast<std::size_t>(cpu_slot) * 16, cpu_want);
                    const double t_b0 = now_ms();
                    cex->begin(*cpu_call, csh, s.cpu_h.data(), specs.data(), static_cast<int>(specs.size()));
                    cpu_lat_begin_us_ += (now_ms() - t_b0) * 1e3;
                    ++cpu_calls_;
                    cpu_pairs_ += specs.size();
                    cpu_experts_ += static_cast<std::uint64_t>(ne);
                }
            }
        } else {
            ++cpu_unsupported_;
        }
    }
#endif
    const int G = static_cast<int>(experts.size());
    const std::size_t gate_b = w.gate_exps->nbytes / NE, up_b = w.up_exps->nbytes / NE, down_b = w.down_exps->nbytes / NE;
    if (gate_b != L.up_off || up_b != L.down_off - L.up_off || gate_b + up_b + down_b != L.bytes)
        fail("expert slab sizes do not match the native blob layout");
    int e_count = 0;
    s.grp_start_h[0] = 0;
    if (xc) {
        ++xc_call_;
        for (auto& p : xcs_) p->call = xc_call_;
        if (ha_) ha_->call = xc_call_;
    }
    if (g_ls.on && xc) ++g_ls.calls[cur_layer_ & 63];
    std::uint64_t fetched = 0;
    std::vector<int> missed_dbg;
    std::vector<std::uint8_t*> blobs(static_cast<std::size_t>(G), nullptr);
    std::vector<std::uint8_t> need(static_cast<std::size_t>(G), 1);
    std::vector<std::pair<int, int>> ev_saves;
    std::vector<int> l2_held;
    auto ckey = [&](int e) { return (static_cast<std::uint32_t>(cur_layer_) << 16) | static_cast<std::uint32_t>(e); };
    if (xc) {
        for (int g = 0; g < G; ++g) {
            auto it = xc->where.find(ckey(experts[static_cast<std::size_t>(g)]));
            if (it == xc->where.end()) continue;
            const int slot = it->second;
            xc->use(slot);
            xc->epoch[static_cast<std::size_t>(slot)] = std::max(xc->epoch[static_cast<std::size_t>(slot)], xc->call);
            if (g_ls.on) { ++g_ls.hit[cur_layer_ & 63]; if (xc->spec[static_cast<std::size_t>(slot)]) ++g_ls.used[cur_layer_ & 63]; }
            if (xc->spec[static_cast<std::size_t>(slot)]) { xc->spec[static_cast<std::size_t>(slot)] = 0; ++xc->spec_used; ++xc->rank_used[xc->spec_rank[static_cast<std::size_t>(slot)] & 15]; ++xc->conf_used[(xc->spec_rank[static_cast<std::size_t>(slot)] >> 4) & 7]; }
            blobs[static_cast<std::size_t>(g)] = xc->addr(slot);
            need[static_cast<std::size_t>(g)] = 0;
            ++xc->hits;
        }
        if (xc->l2_mode) {
            for (int g = 0; g < G; ++g) {
                if (!need[static_cast<std::size_t>(g)]) continue;
                const int l2_local = xc->l2.use_hit(ckey(experts[static_cast<std::size_t>(g)]), xc->call);
                if (l2_local < 0) continue;
                blobs[static_cast<std::size_t>(g)] = xc->l2_addr(l2_local);
                l2_held.push_back(l2_local);
                need[static_cast<std::size_t>(g)] = 0;
                ++xc->hits;
            }
        }
        for (int g = 0; g < G; ++g) {
            if (!need[static_cast<std::size_t>(g)]) continue;
            const std::uint32_t ek = ckey(experts[static_cast<std::size_t>(g)]);
            std::uint32_t ev_k = SlotLRU::kFree;
            const int slot = xc->alloc_slot(&ev_k);
            if (slot < 0) {
                ++xc->overflow;
                continue;
            }
            if (ev_k < SlotLRU::kRetired && xc->l2_mode) {
                const int save_local = xc->l2.alloc_save(ev_k, xc->call, 4ULL);
                if (save_local >= 0) ev_saves.emplace_back(slot, save_local);
            }
            xc->assign(slot, ek, xc->call);
            blobs[static_cast<std::size_t>(g)] = xc->addr(slot);
            ++xc->misses;
            if (g_ls.on) ++g_ls.miss[cur_layer_ & 63];
            g_ls.fill_rec(ek, 0);
        }
        for (const auto& [src_slot, dst_local] : ev_saves)
            cuda_ok(cudaMemcpyAsync(xc->l2_addr(dst_local), xc->addr(src_slot), xc->slot_bytes, cudaMemcpyDeviceToDevice, stream_), "moe l2 save");
        if (!ev_saves.empty() && dmd_stream_) {
            if (!l2_ev_) cuda_ok(cudaEventCreateWithFlags(&l2_ev_, cudaEventDisableTiming), "moe l2 save event");
            cuda_ok(cudaEventRecord(l2_ev_, stream_), "moe l2 save event");
        }
        for (const int local : l2_held)
            xc->l2.release_use(local);
    }
    struct CopyJob {
        std::uint8_t* blob;
        const std::uint8_t* from;
        bool stage;
        const std::uint8_t* src[3];
        std::atomic<int> remaining{3};
    };
    std::deque<CopyJob> jobs;
    const bool win_any = win_overlap_ > 0 && xc && !tr && T <= kT && dmd_stream_ && G > 0;
    const bool win_dm = win_any && ((!use_pf && T > 1) || win_overlap_ >= 3);
    const bool win_miss = win_dm && std::any_of(need.begin(), need.end(), [](std::uint8_t n) { return n != 0; });
    const bool hm = (hitmiss_ && table_gather_ && (dd_mask_ & 8) && use_pf && dmd_stream_ && T <= kT && k::moe_decode_supported(L)) || (win_miss && win_overlap_ >= 2 && table_gather_);
    const bool dsep = !hm && dmd_sep_ && (use_pf || win_dm) && dmd_stream_ && T <= kT;
    const cudaStream_t dma_stream = (hm || dsep) ? dmd_stream_ : stream_;
    if (!ev_saves.empty() && dma_stream != stream_)
        cuda_ok(cudaStreamWaitEvent(dma_stream, l2_ev_, 0), "moe l2 save wait");
    std::vector<int> ord(static_cast<std::size_t>(G));
    int nH = G;
    if (hm) {
        nH = 0;
        for (int g = 0; g < G; ++g) nH += need[static_cast<std::size_t>(g)] ? 0 : 1;
    }
    {
        int ih = 0, im = 0;
        for (int g = 0; g < G; ++g) ord[static_cast<std::size_t>(hm ? (need[static_cast<std::size_t>(g)] ? nH + im++ : ih++) : g)] = g;
    }
    for (int gi = 0; gi < G; ++gi) {
        const int g = ord[static_cast<std::size_t>(gi)];
        const int e = experts[static_cast<std::size_t>(g)];
        std::uint8_t* blob = blobs[static_cast<std::size_t>(g)];
        if (!blob) {
            ensure_blob_capacity(L.bytes);
            blob = s.blobs.as<std::uint8_t>() + std::size_t(g) * s.blob_stride;
        }
        if (need[static_cast<std::size_t>(g)]) {
            const ExpSrc xs = exp_src(w, e, gate_b, up_b, down_b, tier);
            if (!w.k15_pinned && !tier) cold::hint_expert(xs, gate_b, up_b, down_b);
            const std::uint8_t *gsrc = xs.g, *usrc = xs.u, *dsrc = xs.d;
            bool done = false;
            if (ha_ && xc && !w.k15_pinned && !tier && L.bytes <= ha_->slot_bytes && blobs[static_cast<std::size_t>(g)]) {
                const std::uint32_t k = ckey(e);
                auto it = ha_->where.find(k);
                const std::uint8_t* from = nullptr;
                bool stage_now = false;
                if (it != ha_->where.end()) {
                    if (!ha_->is_pending(it->second)) {
                        if (ha_->spec[static_cast<std::size_t>(it->second)]) { ha_->spec[static_cast<std::size_t>(it->second)] = 0; ++ha_->warm_used; }
                        ha_->touch(it->second);
                        ha_->epoch[static_cast<std::size_t>(it->second)] = std::max(ha_->epoch[static_cast<std::size_t>(it->second)], xc->call);
                        from = ha_->addr(it->second);
                        ++ha_->demand_hits;
                    }
                } else if (const int as = ha_->alloc_slot(); as >= 0) {
                    ha_->assign(as, k, xc->call);
                    from = ha_->addr(as);
                    stage_now = true;
                    ++ha_->demand_stages;
                }
                if (from) {
                    CopyJob& j = jobs.emplace_back();
                    j.blob = blob;
                    j.from = from;
                    j.stage = stage_now;
                    j.src[0] = gsrc;
                    j.src[1] = usrc;
                    j.src[2] = dsrc;
                    done = true;
                }
            }
            if (!done && xs.rec) {
                cuda_ok(cudaMemcpyAsync(blob, xs.rec, L.bytes, cudaMemcpyHostToDevice, dma_stream), "expert blob");
            } else if (!done && !experts_sidecar_model()) {
                cuda_ok(cudaMemcpyAsync(blob, gsrc, gate_b, cudaMemcpyHostToDevice, dma_stream), "expert gate");
                cuda_ok(cudaMemcpyAsync(blob + L.up_off, usrc, up_b, cudaMemcpyHostToDevice, dma_stream), "expert up");
                cuda_ok(cudaMemcpyAsync(blob + L.down_off, dsrc, down_b, cudaMemcpyHostToDevice, dma_stream), "expert down");
            } else if (!done) {
                if (L.bytes > s.overlay_miss_cap) {
                    for (int i = 0; i < Scratch::kOverlayRing; ++i) {
                        if (s.overlay_busy[i]) cuda_ok(cudaEventSynchronize(s.overlay_ev[i]), "overlay staging slot");
                        s.overlay_busy[i] = false;
                        s.overlay_miss[i] = PinnedArray<std::uint8_t>(L.bytes);
                    }
                    s.overlay_miss_cap = L.bytes;
                }
                const bool no_wait = !sabotage_.empty() && sab("overlay_no_wait");
                const int slot = no_wait ? 0 : static_cast<int>(s.overlay_next++ % static_cast<unsigned>(Scratch::kOverlayRing));
                if (!s.overlay_ev[slot]) cuda_ok(cudaEventCreateWithFlags(&s.overlay_ev[slot], cudaEventDisableTiming), "overlay staging event");
                if (!no_wait && s.overlay_busy[slot]) cuda_ok(cudaEventSynchronize(s.overlay_ev[slot]), "overlay staging slot");
                std::uint8_t* host = s.overlay_miss[slot].data();
                stage_copy(host, gsrc, gate_b);
                stage_copy(host + L.up_off, usrc, up_b);
                stage_copy(host + L.down_off, dsrc, down_b);
                if (!sabotage_.empty() && sab("overlay_slow_copy")) k::spin_ns(3000000ULL, dma_stream);
                cuda_ok(cudaMemcpyAsync(blob, host, L.bytes, cudaMemcpyHostToDevice, dma_stream), "expert blob (overlay staged)");
                cuda_ok(cudaEventRecord(s.overlay_ev[slot], dma_stream), "overlay staging event");
                s.overlay_busy[slot] = true;
            }
            ++fetched;
            if (ps_) missed_dbg.push_back(e);
        }
        s.grp_ptr_h[static_cast<std::size_t>(gi)] = reinterpret_cast<unsigned long long>(blob);
        for (const auto& [t, j] : members[static_cast<std::size_t>(g)]) {
            s.ent_dst_h[static_cast<std::size_t>(e_count)] = t * K + j;
            s.ent_tok_h[static_cast<std::size_t>(e_count)] = t;
            ++e_count;
        }
        s.grp_start_h[static_cast<std::size_t>(gi) + 1] = e_count;
    }
    static const bool x_nostage = std::getenv("STARLIGHT_FN_X_NOSTAGE") != nullptr;
    auto run_stage = [&]() {
        if (jobs.empty() || x_nostage) return;
        HP("moe.stage_pool");
        std::vector<std::pair<int, int>> tasks;
        tasks.reserve(jobs.size() * 3);
        for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
            if (jobs[ji].stage) {
                for (int p = 0; p < 3; ++p) tasks.emplace_back(static_cast<int>(ji), p);
            } else {
                tasks.emplace_back(static_cast<int>(ji), 3);
            }
        }
        const std::size_t slab_bytes[3] = {gate_b, up_b, down_b};
        const std::size_t slab_off[3] = {0, L.up_off, L.down_off};
        std::atomic<int> copy_err{0};
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
        static const std::size_t piece_kib = [] {
            const char* e = std::getenv("STARLIGHT_FN_DMD_PIECE_KIB");
            return e ? static_cast<std::size_t>(std::max(0, std::atoi(e))) : std::size_t(1);
        }();
        auto task = [&](int ti) {
            CopyJob& j = jobs[static_cast<std::size_t>(tasks[static_cast<std::size_t>(ti)].first)];
            const int p = tasks[static_cast<std::size_t>(ti)].second;
            if (p < 3) {
                std::uint8_t* host = const_cast<std::uint8_t*>(j.from) + slab_off[p];
                if (piece_kib != 0) {
                    const std::size_t step = piece_kib == 1 ? slab_bytes[p] : piece_kib * 1024;
                    for (std::size_t o = 0; o < slab_bytes[p]; o += step) {
                        const std::size_t len = std::min(step, slab_bytes[p] - o);
                        stage_copy(host + o, j.src[p] + o, len);
                        const cudaError_t e = cudaMemcpyAsync(j.blob + slab_off[p] + o, host + o, len, cudaMemcpyHostToDevice, dma_stream);
                        if (e != cudaSuccess) copy_err.store(static_cast<int>(e), std::memory_order_relaxed);
                    }
                    return;
                }
                stage_copy(host, j.src[p], slab_bytes[p]);
                if (j.remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            }
            const cudaError_t e = cudaMemcpyAsync(j.blob, j.from, L.bytes, cudaMemcpyHostToDevice, dma_stream);
            if (e != cudaSuccess) copy_err.store(static_cast<int>(e), std::memory_order_relaxed);
        };
#else
        auto task = [&](int ti) {
            CopyJob& j = jobs[static_cast<std::size_t>(tasks[static_cast<std::size_t>(ti)].first)];
            const int p = tasks[static_cast<std::size_t>(ti)].second;
            if (p < 3) {
                stage_copy(const_cast<std::uint8_t*>(j.from) + slab_off[p], j.src[p], slab_bytes[p]);
                if (j.remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            }
            const cudaError_t e = cudaMemcpyAsync(j.blob, j.from, L.bytes, cudaMemcpyHostToDevice, dma_stream);
            if (e != cudaSuccess) copy_err.store(static_cast<int>(e), std::memory_order_relaxed);
        };
#endif
        if (sp_) sp_->run(static_cast<int>(tasks.size()), task);
        else
            for (std::size_t ti = 0; ti < tasks.size(); ++ti) task(static_cast<int>(ti));
        if (copy_err.load() != 0) fail(std::string("expert blob copy: ") + cudaGetErrorString(static_cast<cudaError_t>(copy_err.load())));
    };
    const std::int32_t ng = G;
    bool tv_ok = false;
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_TQDEC)
    k::MoeTblV tvv;

    k::MoeTblV tvv_miss;
    tv_ok = tbl_val_ && (!hm || true) && (dd_mask_ & 8) && T <= kT && k::moe_decode_supported(L) && G > 0 && G <= k::kMoeTblMax && e_count <= k::kMoeTblMax && !sab("tbl_slow") && !sab("tbl_poison");
    if (tv_ok) {
        const int nh_groups = hm ? nH : G;
        const int e_hit = s.grp_start_h[static_cast<std::size_t>(nh_groups)];
        tvv.n_groups = nh_groups;
        for (int gi = 0; gi < nh_groups; ++gi) tvv.grp_ptr[gi] = s.grp_ptr_h[static_cast<std::size_t>(gi)];
        for (int gi = 0; gi <= nh_groups; ++gi) tvv.grp_start[gi] = s.grp_start_h[static_cast<std::size_t>(gi)];
        for (int ei = 0; ei < e_hit; ++ei) {
            tvv.ent_tok[ei] = static_cast<std::uint8_t>(s.ent_tok_h[static_cast<std::size_t>(ei)]);
            tvv.ent_dst[ei] = static_cast<std::uint8_t>(s.ent_dst_h[static_cast<std::size_t>(ei)]);
        }
        if (hm && G - nH > 0) {
            const int nm = G - nH;
            tvv_miss.n_groups = nm;
            for (int gi = 0; gi < nm; ++gi) tvv_miss.grp_ptr[gi] = s.grp_ptr_h[static_cast<std::size_t>(nH + gi)];
            for (int gi = 0; gi <= nm; ++gi) tvv_miss.grp_start[gi] = s.grp_start_h[static_cast<std::size_t>(nH + gi)] - e_hit;
            for (int ei = 0; ei < e_count - e_hit; ++ei) {
                tvv_miss.ent_tok[ei] = static_cast<std::uint8_t>(s.ent_tok_h[static_cast<std::size_t>(e_hit + ei)]);
                tvv_miss.ent_dst[ei] = static_cast<std::uint8_t>(s.ent_dst_h[static_cast<std::size_t>(e_hit + ei)]);
            }
        }
    }
#endif
    auto issue_tables = [&]() {
        if (G == 0) return;
        {
            HP("moe.table_uploads");
            if (sab("tbl_slow")) k::spin_ns(1000000ULL, stream_);
            if (table_gather_) {
                HP("moe.tbl.gather");
                s.ng_h[0] = hm ? nH : ng;
                s.ng_h[1] = hm ? G - nH : 0;
                k::moe_tables_gather(static_cast<unsigned long long*>(s.grp_ptr.data()), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(), s.ent_dst.as<std::int32_t>(),
                                     s.ent_tok.as<std::int32_t>(), s.grp_ptr_h.dp, s.grp_start_h.dp, s.ng_h.dp, s.ent_dst_h.dp, s.ent_tok_h.dp, int(G), int(e_count), stream_);
            } else {
                { HP("moe.tbl.grp_ptr"); cuda_ok(cudaMemcpyAsync(s.grp_ptr.data(), s.grp_ptr_h.data(), std::size_t(G) * sizeof(unsigned long long), cudaMemcpyHostToDevice, stream_), "grp_ptr"); }
                { HP("moe.tbl.grp_start"); cuda_ok(cudaMemcpyAsync(s.grp_start.data(), s.grp_start_h.data(), std::size_t(G + 1) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "grp_start"); }
                { HP("moe.tbl.n_groups"); cuda_ok(cudaMemcpyAsync(s.n_groups.data(), &ng, sizeof(ng), cudaMemcpyHostToDevice, stream_), "n_groups"); }
                { HP("moe.tbl.ent_dst"); cuda_ok(cudaMemcpyAsync(s.ent_dst.data(), s.ent_dst_h.data(), std::size_t(e_count) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "ent_dst"); }
                { HP("moe.tbl.ent_tok"); cuda_ok(cudaMemcpyAsync(s.ent_tok.data(), s.ent_tok_h.data(), std::size_t(e_count) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "ent_tok"); }
            }
            if (sab("tbl_poison"))
                for (std::size_t gi = 1; gi < static_cast<std::size_t>(G); ++gi) s.grp_ptr_h[gi] = s.grp_ptr_h[0];
        }
    };
    const bool gather_early = !hm && !tv_ok && (gather_early_ || dsep);
    if (gather_early) issue_tables();
    if (!hm) run_stage();
    if (use_pf) pf_consume(cur_layer_);
    const double t_fetch_end = now_ms();
    if (ps_ && T == 1 && cur_layer_ >= 1) pstat_evaluate(cur_layer_, experts, missed_dbg);
    fetch_.router_issue_ms += t_pre_sync - t_enter;
    fetch_.sync_ms += t_post_sync - t_pre_sync;
    fetch_.fetch_issue_ms += t_fetch_end - t_post_sync;
    fetch_.layer_calls += 1;
    fetch_.experts_fetched += fetched;
    fetch_.bytes_fetched += fetched * L.bytes;
    if (!gather_early && !tv_ok) issue_tables();
    {
        prepare_routed_q8(h, D, T, s.q8.data(), L.gu_type);
        HP("moe.experts_grouped");
        const auto launch_experts = [&](const unsigned long long* gp, const std::int32_t* gs, const std::int32_t* ngp, std::int64_t grid, bool is_miss_half = false) {
            if (G == 0) return;
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_TQDEC)
            if (tv_ok) {

                k::moe_decode_grouped_v(L, is_miss_half ? tvv_miss : tvv, std::int64_t(T) * K, std::int64_t(T) * K, s.q8.data(), s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_), grid);
                return;
            }
            if ((dd_mask_ & 8) && T <= kT)
                k::moe_decode_grouped(L, gp, gs, ngp, s.ent_dst.as<std::int32_t>(), s.ent_tok.as<std::int32_t>(), std::int64_t(T) * K, std::int64_t(T) * K, s.q8.data(),
                                      s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_), grid);
            else
#endif
            bk::native_expert_grouped(L, gp, gs, ngp, s.ent_dst.as<std::int32_t>(), s.ent_tok.as<std::int32_t>(), std::int64_t(T) * K, std::int64_t(T) * K, s.q8.data(),
                                      s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_), grid);
        };
        const auto* gp0 = static_cast<const unsigned long long*>(s.grp_ptr.data());
        const std::int32_t* gs0 = s.grp_start.as<std::int32_t>();
        const std::int32_t* ng0 = s.n_groups.as<std::int32_t>();
        double stage_ms = 0;
        if (!hm) {
            if (dsep && fetched > 0) {
                cuda_ok(cudaEventRecord(dmd_ev_, dmd_stream_), "demand copy event");
                cuda_ok(cudaStreamWaitEvent(stream_, dmd_ev_, 0), "demand copy wait");
            }
            launch_experts(gp0, gs0, ng0, 0);
        } else {
            if (nH > 0) launch_experts(gp0, gs0, ng0, tv_ok ? 0 : nH, false);
            const double t_st = now_ms();
            run_stage();
            stage_ms = now_ms() - t_st;
            fetch_.fetch_issue_ms += stage_ms;
            if (fetched > 0) {
                cuda_ok(cudaEventRecord(dmd_ev_, dmd_stream_), "demand copy event");
                cuda_ok(cudaStreamWaitEvent(stream_, dmd_ev_, 0), "demand copy wait");
            }

            if (G - nH > 0) launch_experts(gp0 + nH, gs0 + nH, ng0 + 1, G - nH, true);
        }
        fetch_.expert_issue_ms -= stage_ms;
    }
    if ((side_live && pf_side_mode_ != 3 && pf_side_mode_ != 5) || pf_side_events_live_) {
        HP("moe.pf_side_join");
        cuda_ok(cudaStreamWaitEvent(stream_, pf_->ev_side_out, 0), "side join");
    }
    pf_side_events_live_ = false;
#if defined(STARLIGHT_FN_CUDA_CPU_MISS)
    if (cpu_call) {
        HP("moe.cpu_misses");
        k::CpuRowDst rd{};
        for (std::size_t i = 0; i < cpu_dst.size(); ++i) rd.row[i] = static_cast<std::int32_t>(cpu_dst[i].first * K + cpu_dst[i].second);
        if (cpu_async_) {
            const std::size_t slot_off = static_cast<std::size_t>(cpu_slot) * static_cast<std::size_t>(cpumiss::kMaxPairs) * static_cast<std::size_t>(D);
            cuda_ok(k::cpu_rows_wait_scatter(s.rows.as<float>(), s.cpu_y.dp + slot_off, rd, static_cast<int>(cpu_dst.size()), D, s.cpu_flag.dp + static_cast<std::size_t>(cpu_slot) * 16, cpu_want, s.cpu_err.dp, stream_), "cpu rows wait kernel");
            cuda_ok(cudaEventRecord(cpu_ring_ev_[static_cast<std::size_t>(cpu_slot)], stream_), "cpu ring event record");
        } else {
            const double t_w0 = now_ms();
            struct PollCtx { cudaStream_t st; } pctx{stream_};
            static_cast<cpumiss::Executor*>(cpu_ex_)->finish(*cpu_call, [](void* c) { (void)cudaStreamQuery(static_cast<PollCtx*>(c)->st); }, &pctx);
            cpu_wait_ms_ += now_ms() - t_w0;
            cuda_ok(k::cpu_rows_wait_scatter(s.rows.as<float>(), s.cpu_y.dp, rd, static_cast<int>(cpu_dst.size()), D, nullptr, 0u, s.cpu_err.dp, stream_), "cpu rows kernel");
        }
    }
#endif
    {
        HP("moe.combine");
        if (G == 0 && tp_world_ > 1 && sab("tp_empty_nocombine")) {
        } else
        if (x_inject) {
#if defined(STARLIGHT_FN_DENSE_DECODE)
            if (abl_r_.data()) {
                if (!k::moe_combine_inject_abl(s.rows.as<float>(), s.rw.as<float>(), s.sgl.as<float>(), s.shared.as<float>(), x_inject, s.inj.as<float>(), abl_r_.as<float>(), T, K, D, stream_)) fail("moe: fused injected combine refused its shape");
            } else
#endif
            k::moe_combine_inject(s.rows.as<float>(), s.rw.as<float>(), s.sgl.as<float>(), s.shared.as<float>(), x_inject, s.inj.as<float>(), T, K, D, stream_);
        } else k::moe_combine(s.rows.as<float>(), s.rw.as<float>(), s.sgl.as<float>(), s.shared.as<float>(), out, T, K, D, stream_);
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (use_pf && cur_layer_ + 1 < le_ && !pf_start_ && !pf_skip_l_[(cur_layer_ + 1) & 63] && !loop_pf_suppress_next(cur_layer_)) {
#else
    if (use_pf && cur_layer_ + 1 < le_ && !pf_start_ && !pf_skip_l_[(cur_layer_ + 1) & 63]) {
#endif
        HP("moe.pf_issue");
        pf_issue(cur_layer_ + 1, T);
    }
    fetch_.expert_issue_ms += now_ms() - t_fetch_end;
    if (tr) {
        cuda_ok(cudaStreamSynchronize(stream_), "sync");
        tr->router_ids.assign(s.ids_h.begin(), s.ids_h.begin() + std::size_t(T) * K);
        sync_copy(tr->router_w, s.rw.as<float>(), std::size_t(T) * K);
    }
}

#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
void Engine::layer(int i, float* x, int T, int pos0, LayerTrace* tr) {
    layer_pass(i, x, T, pos0, 0, 1, tr);
}

void Engine::layer_pass(int i, float* x, int T, int pos0, int pass, int total_passes, LayerTrace* tr) {
    [[maybe_unused]] const int cur_pass_local = pass;
#else
void Engine::layer(int i, float* x, int T, int pos0, LayerTrace* tr) {
#endif
    if (T < 1 || T > kT) fail("layer: T must be 1.." + std::to_string(kT));
    if (i >= le_ && peer_) { pp_remote_layer(i, x, T, pos0, tr); return; }
    if (tp_world_ > 1) {
        if (tr) fail("layer: the oracle's layer trace is not available in a tensor split");
        if (!tp_ready()) fail("layer: a tensor-split rank without its peer attached (Engine::attach_tp_peer)");
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (tp_rank_ == 0 && !run_layers_open_) {
#else
        if (tp_rank_ == 0) {
#endif
            if (i == lb_) tp_begin_window(x, T, pos0);
            else if (!tp_->win_open) fail("layer: tensor split: layer " + std::to_string(i) + " of a window that did not start at layer 0");
            if (i == le_ - 1) tp_->win_open = false;
            if (!sabotage_.empty() && sab("tp_rank0_throw")) {
                if (i == lb_) g_tp_r0_fault_at = tp_fault_take(3);
                if (i == g_tp_r0_fault_at) {
                    g_tp_r0_fault_at = -1;
                    fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank0_throw): rank 0 stops at layer " + std::to_string(i) + " of a window");
                }
            }
        }
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (pass == 0 && !sab("kvtail_noguard_layer")) kv_tail_ensure(pos0 + T);
    if (i == lb_ && pass == 0) kv_host_check_digest();
#else
    if (!sab("kvtail_noguard_layer")) kv_tail_ensure(pos0 + T);
    if (i == lb_) kv_host_check_digest();
#endif
    struct TraceScope {
        LayerTrace*& slot;
        TraceScope(LayerTrace*& s, LayerTrace* t) : slot(s) { slot = t; }
        ~TraceScope() { slot = nullptr; }
    } trace_scope(trace_, tr);
    LayerWeights& w = acquire(i);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    LayerState& st = state_pass(i, pass);
    cur_pass_ = pass;
    cur_total_passes_ = total_passes;
#else
    LayerState& st = state(i);
#endif
    auto& s = *sc_;
    const int D = cfg_.D, S = cfg_.stream_elems();
    cur_layer_ = i;
    cur_pos0_ = pos0;
    if (!sabotage_.empty()) {
        if (sab("gdn_state_reset") && !w.qsa) cuda_ok(cudaMemsetAsync(st.S.data(), 0, st.S.size(), stream_), "sabotage");
        if (sab("conv_state_reset") && !w.qsa) cuda_ok(cudaMemsetAsync(st.conv.data(), 0, st.conv.size(), stream_), "sabotage");
        if (sab("ple_hist_reset") && w.has_ple) cuda_ok(cudaMemsetAsync(st.ple_hist.data(), 0, st.ple_hist.size(), stream_), "sabotage");
    }
    HP("layer.total");
    if (w.has_ple && !sab("no_ple")) {
        HP("layer.ple");
        ple(w, st, x, T, pos0);
        if (tr) sync_copy(tr->ple_out_streams, x, std::size_t(T) * S);
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_ && pass >= 1) {
        loop_adapter_->apply_cross_pass_mixer(i, pass, total_passes, x, T, stream_);
    }
#endif
    p3_pending_ = false;
    if (pf_start_ && pf_ && i > lb_ && !tr && !xc_of_layer_.empty() && (T == 1 || ((spec_active_ || tail_pf_) && pf_window_ && T <= kPfRows))) {
        const ExpertCache* xcp = xc_of_layer_[static_cast<std::size_t>(i)];
        if (xcp && w.expert_layout.bytes <= xcp->slot_bytes && xcp->n_slots > 0) {
            pf_predict(i, x, T);
            p3_pending_ = true;
        }
    }
    auto force = [&](const std::vector<float>& f) {
        if (f.empty()) return;
        if (f.size() != std::size_t(T) * D) fail("layer: forced mix has the wrong size");
        cuda_ok(cudaMemcpyAsync(s.mixed.data(), f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "force upload");
        cuda_ok(cudaStreamSynchronize(stream_), "force sync");
    };
    if (ps_ && T == 1 && i >= 1) pstat_capture(i, 2, x, true);
    hc_pre(w.hc_attn, x, T, s.mixed.as<float>(), s.inj.as<float>(), true);
    if (tr) {
        sync_copy(tr->attn_mixed, s.mixed.as<float>(), std::size_t(T) * D);
        sync_copy(tr->attn_inj, s.inj.as<float>(), std::size_t(T) * cfg_.HC);
        force(tr->force_attn_mixed);
    }
    {
        HP(w.qsa ? "layer.qsa" : "layer.gdn");
        if (w.qsa) qsa(w, st, s.mixed.as<float>(), T, pos0, s.mix_out.as<float>());
        else gdn(w, st, s.mixed.as<float>(), T, s.mix_out.as<float>());
    }
    if (tp_world_ > 1 && !w.qsa) {
        HP("layer.tp_xchg_mix");
        tp_exchange(s.mix_out.as<float>(), T * D);
    }
    if (tr) sync_copy(tr->mixer, s.mix_out.as<float>(), std::size_t(T) * D);
    {
        HP("layer.hc_inject");
        inject(x, s.mix_out.as<float>(), s.inj.as<float>(), T);
    }
    if (tr) {
        sync_copy(tr->after_mixer, x, std::size_t(T) * S);
        if (!tr->force_ffn_x.empty()) {
            if (tr->force_ffn_x.size() != std::size_t(T) * S) fail("layer: forced streams have the wrong size");
            cuda_ok(cudaMemcpyAsync(x, tr->force_ffn_x.data(), tr->force_ffn_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "force streams upload");
            cuda_ok(cudaStreamSynchronize(stream_), "force streams sync");
        }
    }

    pf_side_live_ = false;
    if (pf_side_ && !tr) pf_side_live_ = pf_side_begin(w, i, x, T);
    hc_pre(w.hc_ffn, x, T, s.mixed.as<float>(), s.inj.as<float>(), true);
    if (ps_ && T == 1 && i + 1 < cfg_.L) {
        pstat_capture(i + 1, 0, s.mixed.as<float>(), false);
        pstat_capture(i + 1, 1, x, true);
        if (i + 2 < cfg_.L) pstat_capture(i + 2, 3, x, true);
        if (i + 3 < cfg_.L) pstat_capture(i + 3, 4, x, true);
    }
    if (tr) {
        sync_copy(tr->ffn_mixed, s.mixed.as<float>(), std::size_t(T) * D);
        sync_copy(tr->ffn_inj, s.inj.as<float>(), std::size_t(T) * cfg_.HC);
        force(tr->force_ffn_mixed);
    }
    bool abl_fused = false;
#if defined(STARLIGHT_FN_DENSE_DECODE)
    abl_fused = (dd_mask_ & 128) && abl_r_.data() && T <= kT && cfg_.D % 128 == 0 && cfg_.D / 4 <= 1024 && cfg_.K <= 16;
#endif
    const bool inj_in_moe = fuse_ && !tr && tp_world_ == 1 && (!abl_r_.data() || abl_fused);
    {
        HP("layer.moe_total");
        moe(w, s.mixed.as<float>(), x, T, s.moe_out.as<float>(), tr, inj_in_moe ? x : nullptr);
    }
#if defined(STARLIGHT_FN_CUDA_TP2)
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (tp_world_ > 1 && pass == 0 && i + 1 + tp_car_lag() < le_) tp_car_publish(i + 1 + tp_car_lag());
#else
    if (tp_world_ > 1 && i + 1 + tp_car_lag() < le_) tp_car_publish(i + 1 + tp_car_lag());
#endif
#endif
    if (tp_world_ > 1) {
        HP("layer.tp_xchg_moe");
        tp_exchange(s.moe_out.as<float>(), T * D);
    }
    if (tr) sync_copy(tr->moe, s.moe_out.as<float>(), std::size_t(T) * D);
    if (!inj_in_moe) {
        HP("layer.hc_inject");
        inject(x, s.moe_out.as<float>(), s.inj.as<float>(), T);
    }
    if (tr) sync_copy(tr->out, x, std::size_t(T) * S);
#if defined(STARLIGHT_FN_CUDA_DFLASH)
    if (starlight::flash_next::dflash2::tap_on()) starlight::flash_next::dflash2::tap_rows(i, x, T, pos0, cfg_.HC, D, hist_, cfg_.ple_ngram - 1, stream_);
#endif
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    if (dfd_) {
        const int ts = starlight::flash_next::dfdraft::tap_slot(i);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        const bool tap_ok = (ts >= 0) && !draft_state_saved_ && (!loop_adapter_ || !loop_adapter_->is_core_layer(i) || pass == total_passes - 1);
        if (tap_ok) {
            if (loop_adapter_ && loop_adapter_->has_dflash_bridge(i)) {
                const float* h_br = loop_adapter_->prepare_dflash_tap(i, x, T, cfg_.HC, nullptr, nullptr, nullptr, stream_);
                dfd_->d->tap_rows(ts, h_br, T, pos0, 1, nullptr, nullptr, nullptr);
            } else {
                dfd_->d->tap_rows(ts, x, T, pos0, cfg_.HC, nullptr, nullptr, nullptr);
            }
        }
#else
        if (ts >= 0) dfd_->d->tap_rows(ts, x, T, pos0, cfg_.HC, nullptr, nullptr, nullptr);
#endif
    }
#endif
}

#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
bool Engine::loop_pf_suppress_next(int i) const {
    return loop_adapter_ && cur_total_passes_ > 1 &&
           i + 1 == loop_adapter_->core_end() &&
           cur_pass_ + 1 < cur_total_passes_;
}

void Engine::run_layers(float* x, int T, int pos0, int passes_override, LayerTrace* tr) {
    const int eff_T = loop_adapter_ ? (passes_override > 0 ? passes_override : loop_passes_) : 1;
    if (eff_T < 1 || eff_T > 3) fail("run_layers: passes must be 1..3");
    if (eff_T > 1 && !loop_adapter_) fail("run_layers: loop_passes > 1 requires --loop-adapter");
    if (loop_adapter_ && peer_ && tp_world_ == 1) fail("run_layers: pipeline split with loop_adapter is not supported");
    run_layers_open_ = true;
    struct OpenReset { bool& b; ~OpenReset() { b = false; } } open_guard{run_layers_open_};
    if (tp_world_ > 1 && tp_rank_ == 0) {
        if (tr) fail("run_layers: the oracle's layer trace is not available in a tensor split");
        if (!tp_ready()) fail("run_layers: a tensor-split rank without its peer attached");
        tp_begin_window_loop(x, T, pos0, eff_T);
    }
    if (!loop_adapter_ || eff_T == 1) {
        for (int i = lb_; i < le_; ++i) layer_pass(i, x, T, pos0, 0, 1, tr);
    } else {
        const int cs = std::max(lb_, loop_adapter_->core_start());
        const int ce = std::min(le_, loop_adapter_->core_end());
        for (int i = lb_; i < cs; ++i) layer_pass(i, x, T, pos0, 0, eff_T, tr);
        loop_adapter_->save_anchor(x, T, stream_);
        for (int pass = 0; pass < eff_T; ++pass) {
            if (pass > 0) {
                loop_adapter_->save_m_prev(x, T, stream_);
                if (pass == eff_T - 1 && loop_cd_omega_ != 0.f) {
                    loop_adapter_->save_m_ref(x, T, stream_);
                }
                loop_adapter_->apply_workspace_entry(x, pass, eff_T, T, stream_);
            }
            for (int i = cs; i < ce; ++i) layer_pass(i, x, T, pos0, pass, eff_T, tr);
        }
        if (loop_cd_omega_ != 0.f) {
            loop_adapter_->apply_loop_cd(x, loop_cd_omega_, T, stream_);
        }
        for (int i = ce; i < le_; ++i) layer_pass(i, x, T, pos0, 0, eff_T, tr);
        ++loop_calls_;
    }
    if (tp_world_ > 1 && tp_rank_ == 0) tp_->win_open = false;
}
#endif


void Engine::inject(float* x, const float* y, const float* inj, int T) {
    if (abl_r_.data()) k::hc_inject_abl(x, y, inj, abl_r_.as<float>(), T, cfg_.D, stream_);
    else k::hc_inject(x, y, inj, T, cfg_.D, stream_);
}

void Engine::final_logits(const float* x, int T, float* logits, float* final_mix) {
    if (T < 1 || T > kT) fail("final_logits: T must be 1.." + std::to_string(kT));
    auto& s = *sc_;
    const auto& hc = globals_->final_hc;
    float* fm = final_mix ? final_mix : s.fm.as<float>();
    hc_pre(hc, x, T, fm, nullptr);
    quantize(fm, cfg_.D, T);
    lm_head_logits(s.q8.data(), T, logits);
    if (logits_chain_on()) logits_chain_fold(logits, T);
}

void Engine::final_topk(const float* x, int T, const TopkReq& req) {
    if (T < 1 || T > kT) fail("final_topk: T must be 1.." + std::to_string(kT));
    if (logits_chain_on()) {
        if (!req.logits) fail("final_topk: the logits chain is on and the request has no logits buffer");
        final_logits(x, T, req.logits);
        k::topk_rows(req.logits + static_cast<std::size_t>(req.row0) * static_cast<std::size_t>(cfg_.vocab), req.rows, cfg_.vocab, req.valid, req.excl, req.K, req.part, req.out, stream_);
        return;
    }
    auto& s = *sc_;
    hc_pre(globals_->final_hc, x, T, s.fm.as<float>(), nullptr);
    quantize(s.fm.as<float>(), cfg_.D, T);
    lm_head_topk(s.q8.data(), T, req);
}

static int poison_byte() {
    static const int v = [] {
        const char* e = std::getenv("STARLIGHT_FN_POISON");
        return (e && e[0]) ? static_cast<int>(std::strtol(e, nullptr, 16) & 0xff) : -1;
    }();
    return v;
}
static bool probe_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("STARLIGHT_FN_PROBE");
        return e && e[0] && e[0] != '0';
    }();
    return v;
}
static constexpr int kProbeKinds = 9;
static const char kProbeNames[kProbeKinds + 1] = "ahqiwrsmx";
static std::size_t probe_rows_before(int C, int K, int kind) { return std::size_t(C) * std::size_t(kind <= 5 ? kind : kind - 1 + K); }
static std::size_t probe_rows_of(int C, int K, int kind) { return std::size_t(C) * std::size_t(kind == 5 ? K : 1); }

struct Engine::ProbeState {
    DeviceBuffer rows_dev;
    DeviceBuffer blob_dev;
    int cap = 0, C = 0;
    std::vector<std::vector<std::int16_t>> gexp;
    std::vector<std::vector<std::uint8_t>> gkind;
    std::map<std::uint64_t, std::vector<unsigned long long>> ref;
    std::vector<unsigned long long> blob_ref;
    int reports = 0;
    std::size_t stale_ids = 0;
};

void Engine::probe_alloc(int cap_tokens) {
    if (!probe_enabled()) return;
    probe_ = std::make_unique<ProbeState>();
    auto& p = *probe_;
    p.cap = cap_tokens;
    p.rows_dev = DeviceBuffer(std::size_t(cfg_.L) * std::size_t(kProbeKinds - 1 + cfg_.K) * std::size_t(cap_tokens) * sizeof(unsigned long long));
    p.blob_dev = DeviceBuffer(std::size_t(cfg_.L) * std::size_t(cfg_.NE) * sizeof(unsigned long long));
    p.gexp.assign(std::size_t(cfg_.L), {});
    p.gkind.assign(std::size_t(cfg_.L), {});
    p.blob_ref.assign(std::size_t(cfg_.L) * std::size_t(cfg_.NE), 0);
    std::fprintf(stderr, "flash_next: STARLIGHT_FN_PROBE: row fingerprints for %d tokens x %d layers (%.0f MiB)\n", cap_tokens, cfg_.L, double(p.rows_dev.size()) / 1048576.0);
}

void Engine::probe_begin(int C) {
    if (!probe_) return;
    if (C > probe_->cap) fail("probe: the chunk is larger than the fingerprint table");
    probe_->C = C;
}

void Engine::probe(int layer, int kind, const void* ptr, std::size_t row_bytes, int rows) {
    if (!probe_ || !ptr || rows <= 0) return;
    auto& p = *probe_;
    const std::size_t per_layer = std::size_t(p.C) * std::size_t(kProbeKinds - 1 + cfg_.K);
    k::probe_rows(ptr, row_bytes, rows, p.rows_dev.as<unsigned long long>() + std::size_t(layer) * per_layer + probe_rows_before(p.C, cfg_.K, kind), stream_);
}

void Engine::probe_groups(int layer, int G, const int* g_exp, const std::uint8_t* g_kind) {
    if (!probe_) return;
    auto& p = *probe_;
    p.gexp[std::size_t(layer)].assign(g_exp, g_exp + G);
    p.gkind[std::size_t(layer)].assign(g_kind, g_kind + G);
}

void Engine::probe_blobs(int layer, int g0, int n, const unsigned long long* ptrs, std::size_t blob_bytes) {
    if (!probe_ || n <= 0) return;
    k::probe_blobs(ptrs, blob_bytes, n, probe_->blob_dev.as<unsigned long long>() + std::size_t(layer) * std::size_t(cfg_.NE) + std::size_t(g0), stream_);
}

void Engine::probe_ids_check(int layer, const std::int32_t* host_ids, std::size_t n) {
    if (!probe_) return;
    std::vector<std::int32_t> dev(n);
    cuda_ok(cudaMemcpyAsync(dev.data(), ck_->ids.data(), n * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "probe ids D2H");
    cuda_ok(cudaStreamSynchronize(stream_), "probe ids sync");
    std::size_t bad = 0, first = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (host_ids[i] != dev[i]) {
            if (!bad) first = i;
            ++bad;
        }
    probe_->stale_ids += bad;
    if (bad) std::fprintf(stderr, "probe STALE IDS L%02d: the plan used %zu of %zu ids that differ from the device router's (first at entry %zu = token %zu slot %zu: plan %d, device %d)\n", layer, bad, n, first, first / std::size_t(cfg_.K), first % std::size_t(cfg_.K), host_ids[first], dev[first]);
}

void Engine::probe_report(int C, int pos0) {
    if (!probe_) return;
    auto& p = *probe_;
    const int L = cfg_.L, K = cfg_.K, NE = cfg_.NE;
    const std::size_t per_layer = std::size_t(C) * std::size_t(kProbeKinds - 1 + K);
    std::vector<unsigned long long> rows(std::size_t(L) * per_layer), blob(std::size_t(L) * std::size_t(NE));
    cuda_ok(cudaStreamSynchronize(stream_), "probe sync");
    cuda_ok(cudaMemcpy(rows.data(), p.rows_dev.data(), rows.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "probe rows D2H");
    cuda_ok(cudaMemcpy(blob.data(), p.blob_dev.data(), blob.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "probe blob D2H");
    ++p.reports;
    int blob_bad = 0, blob_seen = 0;
    for (int l = 0; l < L; ++l)
        for (std::size_t g = 0; g < p.gexp[std::size_t(l)].size(); ++g) {
            const int e = p.gexp[std::size_t(l)][g];
            const unsigned long long f = blob[std::size_t(l) * std::size_t(NE) + g];
            unsigned long long& r = p.blob_ref[std::size_t(l) * std::size_t(NE) + std::size_t(e)];
            if (r == 0) {
                r = f;
                continue;
            }
            ++blob_seen;
            if (r != f && blob_bad++ < 12)
                std::fprintf(stderr, "probe BLOB DIFF L%02d expert %3d (source kind %d): %016llx vs first sighting %016llx\n", l, e, int(p.gkind[std::size_t(l)][g]), f, r);
        }
    for (int l = 0; l < L; ++l) {
        std::fprintf(stderr, "probe L%02d", l);
        for (int q = 0; q < kProbeKinds; ++q) {
            unsigned long long f = 0;
            const unsigned long long* b = rows.data() + std::size_t(l) * per_layer + probe_rows_before(C, K, q);
            for (std::size_t r = 0, n = probe_rows_of(C, K, q); r < n; ++r) f += b[r];
            std::fprintf(stderr, " %c=%016llx", kProbeNames[q], f);
        }
        std::fprintf(stderr, "\n");
    }
    const std::uint64_t key = (std::uint64_t(C) << 32) | std::uint32_t(pos0);
    const auto it = p.ref.find(key);
    if (it == p.ref.end()) {
        p.ref[key] = std::move(rows);
        std::fprintf(stderr, "probe: reference stored for C=%d pos0=%d; blobs compared %d, differing %d\n", C, pos0, blob_seen, blob_bad);
        return;
    }
    const auto& ref = it->second;
    int bad_buf = 0;
    for (int l = 0; l < L; ++l)
        for (int q = 0; q < kProbeKinds; ++q) {
            const std::size_t off = std::size_t(l) * per_layer + probe_rows_before(C, K, q), n = probe_rows_of(C, K, q);
            std::size_t cnt = 0;
            long long first[3] = {-1, -1, -1};
            for (std::size_t r = 0; r < n; ++r)
                if (rows[off + r] != ref[off + r]) {
                    if (cnt < 3) first[cnt] = static_cast<long long>(r);
                    ++cnt;
                }
            if (cnt && bad_buf++ < 12)
                std::fprintf(stderr, "probe DIFF L%02d %c: %zu of %zu rows differ; first rows %lld %lld %lld\n", l, kProbeNames[q], cnt, n, first[0], first[1], first[2]);
        }
    std::fprintf(stderr, "probe: %s the reference for C=%d pos0=%d (%d buffers differ; blobs compared %d, differing %d; stale plan ids so far %zu)\n", (bad_buf || blob_bad) ? "DIFFERS from" : "identical to", C, pos0, bad_buf, blob_seen, blob_bad, p.stale_ids);
}

std::size_t Engine::car_audit(const char* when) {
    if (!sc_ || sc_->car_bits.empty()) return 0;
    std::vector<std::uint32_t> want(sc_->car_bits.size(), 0u);
    for (const auto& pool : xcs_)
        for (const auto& kv : pool->where) {
            const std::uint32_t k = kv.first;
            const std::size_t i = std::size_t(k >> 16) * 16 + ((k & 0xFFFFu) >> 5);
            if ((k & 0xFFFFu) < 512u && i < want.size()) want[i] |= 1u << (k & 31u);
        }
    std::size_t bad = 0, first = want.size();
    for (std::size_t i = 0; i < want.size(); ++i) {
        const std::uint32_t d = want[i] ^ sc_->car_bits[i];
        if (d) {
            bad += static_cast<std::size_t>(__builtin_popcount(d));
            if (first == want.size()) first = i;
        }
    }
    ++car_audit_n_;
    car_audit_bad_ += bad;
    if (bad && car_audit_bad_ == bad)
        std::fprintf(stderr, "car_audit: MISMATCH at %s: %zu residency bits differ from the cache (first: layer %zu word %zu, bits %08x, cache %08x)\n", when, bad, first / 16, first % 16, sc_->car_bits[first], want[first]);
    return bad;
}

void Engine::car_audit_report() {
#if defined(STARLIGHT_FN_CUDA_CAR)
    if (car_on_ && sc_ && sc_->car_stat.data()) {
        if (stream_) cudaStreamSynchronize(stream_);
        unsigned long long st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool got = cudaMemcpy(st, sc_->car_stat.data(), sizeof st, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (got && st[1] > 0)
            std::fprintf(stderr, "car_stats: %llu router rows, %.2f%% of the chosen expert slots were swapped in (%.3f per row of %d), %.4f of the routing probability per row moved to them\n", st[1],
                         100.0 * double(st[0]) / (double(st[1]) * double(cfg_.K)), double(st[0]) / double(st[1]), cfg_.K, double(st[2]) * 1e-6 / double(st[1]));
        if (got && st[4] > 0)
            std::fprintf(stderr, "car_win_stats: %llu window rows >= 1: new non-resident experts per row %.3f with resident-only routing -> %.3f with window-union routing (%.1f%% fewer); new experts of any residency per row %.3f -> %.3f (%.1f%% fewer)\n",
                         st[4], double(st[5]) / double(st[4]), double(st[6]) / double(st[4]), st[5] ? 100.0 * (1.0 - double(st[6]) / double(st[5])) : 0.0, double(st[3]) / double(st[4]), double(st[7]) / double(st[4]),
                         st[3] ? 100.0 * (1.0 - double(st[7]) / double(st[3])) : 0.0);
    }
#endif
#if defined(STARLIGHT_FN_CUDA_MMA)
    if (ck_ && ck_->rows16) {
        if (stream_) cudaStreamSynchronize(stream_);
        unsigned long long nfin = 0, clamped = 0;
        float mx = 0.f;
        if (moe_rows16_report(&nfin, &clamped, &mx))
            std::fprintf(stderr, "flash_next: fp16 expert rows: %llu non-finite, %llu clamped to +-65504, max |row element| %.1f (fp16 limit 65504)%s\n", nfin, clamped, double(mx),
                         (nfin || clamped) ? "  <-- THE RESULTS ARE WRONG, set STARLIGHT_FN_ROWS16=0" : "");
    }
#endif
    if (lane_layers_ > 0) std::fprintf(stderr, "flash_next: prefill lanes: %ld GDN layer calls ran their odd sub-batches on the second stream\n", lane_layers_);
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ > 1 && tp_rank_ == 0 && tp_ && tp_->chan) tp_->chan->prof_report();
#endif
    if (!car_audit_) return;
    if (stream_) cudaStreamSynchronize(stream_);
    car_audit("report");
    std::fprintf(stderr, "car_audit: %s (%llu audits, %llu mismatching bits)\n", car_audit_bad_ ? "MISMATCH" : "OK", static_cast<unsigned long long>(car_audit_n_), static_cast<unsigned long long>(car_audit_bad_));
}

void Engine::flush_expert_cache() {
    cuda_ok(cudaStreamSynchronize(stream_), "flush: sync");
    if (ck_ && ck_->cs) cuda_ok(cudaStreamSynchronize(ck_->cs), "flush: sync copy stream");
    for (auto& pool : xcs_) {
        const int keep = pool->lent, m = pool->n_avail();
        if (m > 0) {
            pool->lend(m);
            pool->unlend_to(keep);
        }
        if (pool->l2_mode) pool->l2.flush();
    }
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->flush_expert_cache(); }
}

#if defined(STARLIGHT_FN_PG_CORE)
#if defined(STARLIGHT_FN_CUDA_F16ACC)
static bool f16_dense_mat(const QMat& m) { return m.n_in >= 2048 && m.n_out >= 2048 && m.n_in % 8 == 0 && m.n_out % 8 == 0; }
#endif
#if defined(STARLIGHT_FN_CUDA_F16ACC)
static bool shared16_env() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_SHARED16");
        return !(e && e[0] == '0');
    }();
    return on;
}
#endif
std::vector<std::pair<DeviceBuffer*, std::size_t>> Engine::pg_buffers(PG& p, int cb, int cap_rows) const {
    const int D = cfg_.D, S = cfg_.stream_elems(), R = cfg_.rank, HC = cfg_.HC, FF = cfg_.FF;
    const int Hk = cfg_.ssm_Hk, Hv = cfg_.ssm_Hv, val = Hv * cfg_.ssm_dv, Cq = 2 * Hk * cfg_.ssm_dk + val;
    const int H = cfg_.H, KV = cfg_.KV, hd = cfg_.hd;
    const std::size_t B = std::size_t(cb), F = sizeof(float), CR = std::size_t(cap_rows);
    std::vector<std::pair<DeviceBuffer*, std::size_t>> v =
           {{&p.wbf, p.wbf_bytes},
            {&p.hcw, p.hcw_bytes},
            {&p.xbf, std::max(B * std::size_t(std::max({S, D, H * hd, val})), CR * FF) * 2},
            {&p.xbf2, B * std::size_t(R) * 2},
            {&p.hbf, CR * D * 2},
            {&p.hc_n, B * S * F},
            {&p.hc_inv, B * HC * F},
            {&p.hc_a, B * std::size_t(hc_rows()) * F},
            {&p.hc_g, B * S * F},
            {&p.mixed, B * D * F},
            {&p.inj, B * HC * F},
            {&p.mix_out, B * D * F},
            {&p.qkv, B * std::size_t(std::max(Cq, tp_world_ > 1 ? S : 0)) * F},
            {&p.qkv_conv, B * std::size_t(std::max(Cq, tp_world_ > 1 ? S : 0)) * F},
            {&p.z, B * val * F},
            {&p.ga, B * Hv * F},
            {&p.gb, B * Hv * F},
            {&p.gg, B * Hv * F},
            {&p.gbeta, B * Hv * F},
            {&p.gout, B * val * F},
            {&p.gy, B * val * F},
            {&p.qg, B * H * 2 * hd * F},
            {&p.kk, B * KV * hd * F},
            {&p.vv, B * KV * hd * F},
            {&p.q_out, B * H * hd * F},
            {&p.attn_o, B * H * hd * F},
            {&p.sh_g, CR * FF * F},
            {&p.sh_u, CR * FF * F}};
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    if (p.f16acc) {
        v.push_back({&p.x16, B * std::size_t(p.f16_in) * 2});
        v.push_back({&p.y16, B * std::size_t(p.f16_out) * 2});
        if (shared16_env()) v.push_back({&p.h16, CR * D * 2});
    }
#endif
    if (tp_world_ > 1) {
        v.push_back({&p.tp_sum, B * std::size_t(D) * F});
        v.push_back({&p.tp_sum2, B * std::size_t(D) * F});
        v.push_back({&p.mix_out2, B * std::size_t(D) * F});
        v.push_back({&p.inj2, B * std::size_t(HC) * F});
        v.push_back({&p.tp_stage16, B * std::size_t(D) * 2});
    }
    return v;
}

std::vector<DeviceBuffer*> Engine::lane_buffers(PG& p) const {
    std::vector<DeviceBuffer*> v = {&p.xbf, &p.xbf2, &p.hc_n, &p.hc_inv, &p.hc_a, &p.hc_g, &p.mixed, &p.inj, &p.mix_out, &p.qkv, &p.qkv_conv, &p.z, &p.ga, &p.gb, &p.gg, &p.gbeta, &p.gout, &p.gy};
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    if (p.f16acc) {
        v.push_back(&p.x16);
        v.push_back(&p.y16);
    }
#endif
    return v;
}

std::vector<std::pair<DeviceBuffer*, std::size_t>> Engine::lane_pg_buffers(int cb) {
    std::vector<std::pair<DeviceBuffer*, std::size_t>> out;
    if (!lane_) return out;
    const auto keep = lane_buffers(lane_->spare);
    for (const auto& b : pg_buffers(lane_->spare, cb, 1))
        if (b.second > 0 && std::find(keep.begin(), keep.end(), b.first) != keep.end()) out.push_back(b);
    return out;
}

void Engine::lane_swap() {
    auto& a = *pg_;
    auto& b = lane_->spare;
    if (!sab("lane_noswap")) {
        const auto va = lane_buffers(a);
        const auto vb = lane_buffers(b);
        for (std::size_t i = 0; i < va.size(); ++i) std::swap(*va[i], *vb[i]);
    }
    std::swap(a.rb, b.rb);
    std::swap(stream_, lane_->stream.s);
    lane_->swapped = !lane_->swapped;
}

void Engine::lane_wait(int op) {
    if (lane_on_) cuda_ok(cudaStreamWaitEvent(stream_, lane_->chain[std::size_t(op)], 0), "lane wait");
}

void Engine::lane_done(int op) {
    if (lane_on_) cuda_ok(cudaEventRecord(lane_->chain[std::size_t(op)], stream_), "lane record");
}

void Engine::enable_prefill_gemm(int cap_rows, bool lend) {
    lane_.reset();
    pg_.reset();
    if (const char* e = std::getenv("STARLIGHT_FN_PREFILL_GEMM")) {
        if (e[0] == '0') return;
    }
    std::size_t max_w = 0;
    int bad_type = -1;
    auto note = [&](const QMat& m) -> bool {
        if (m.n_in == 0 || m.n_out == 0) return true;
        if (m.type != 8 && m.type != 12 && m.type != 13 && m.type != 14 && m.type != 20 && m.type != 23) {
            bad_type = m.type;
            return false;
        }
        max_w = std::max(max_w, std::size_t(m.n_in) * std::size_t(m.n_out) * 2);
        return true;
    };
    max_w = std::max(max_w, std::size_t(cfg_.stream_elems()) * std::size_t(cfg_.rank) * 2);
    for (const auto& kv : layers_) {
        const LayerWeights& w = *kv.second;
        bool ok = true;
        if (w.qsa) ok = note(w.q) && note(w.k) && note(w.v) && note(w.o);
        else ok = note(w.qkv) && note(w.z) && note(w.ssm_out);
        ok = ok && note(w.sh_gate) && note(w.sh_up) && note(w.sh_down);
        if (!ok) {
            std::fprintf(stderr, "flash_next: batched prefill GEMM disabled: layer %d has a dense matrix of GGML type %d it cannot dequantise (supported: 8 12 13 14 20 23); every prompt now runs its dense matrices as per-token matvecs (~10x slower prefill)\n", kv.first, bad_type);
            return;
        }
    }
    auto cache_bytes = [](const QMat& m) -> std::size_t { return m.n_in && m.n_out ? round_up(std::size_t(m.n_in) * std::size_t(m.n_out) * 2, kAlign) : 0; };
    std::size_t max_layer = 0;
    for (const auto& kv : layers_) {
        const LayerWeights& w = *kv.second;
        max_layer = std::max(max_layer, w.qsa ? cache_bytes(w.q) + cache_bytes(w.k) + cache_bytes(w.v) + cache_bytes(w.o) : cache_bytes(w.qkv) + cache_bytes(w.z) + cache_bytes(w.ssm_out));
    }
    const std::size_t hc_w = std::size_t(cfg_.stream_elems()) * std::size_t(hc_rows()) * 2;
    const std::size_t wbf_bytes = std::max(max_w, max_layer);
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    bool f16acc = true;
    int f16_in = 0, f16_out = 0;
    if (const char* e = std::getenv("STARLIGHT_FN_PG_F16ACC")) f16acc = e[0] != '0';
    if (f16acc) {
        auto note16 = [&](const QMat& m) {
            if (!f16_dense_mat(m)) return;
            f16_in = std::max(f16_in, m.n_in);
            f16_out = std::max(f16_out, m.n_out);
        };
        for (const auto& kv : layers_) {
            const LayerWeights& w = *kv.second;
            if (w.qsa) {
                note16(w.q);
                note16(w.k);
                note16(w.v);
                note16(w.o);
            } else {
                note16(w.qkv);
                note16(w.z);
                note16(w.ssm_out);
            }
        }
        if (f16_in == 0) f16acc = false;
    }
#endif
    int cb = 1024;
#if !defined(STARLIGHT_FN_PREFILL_GEMM)
    cb = 512;
#endif
    if (const char* e = std::getenv("STARLIGHT_FN_PG_ROWS")) cb = std::max(kT, std::atoi(e) / kT * kT);
    const int D = cfg_.D;
    for (; cb >= 64; cb = (cb / 2) / kT * kT) {
        auto p = std::make_unique<PG>();
        p->wbf_bytes = wbf_bytes;
        p->hcw_bytes = 4 * round_up(hc_w, kAlign);
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        p->f16acc = f16acc;
        p->f16_in = f16_in;
        p->f16_out = f16_out;
#endif
        std::size_t bytes = 0;
        try {
            auto dev = [&](DeviceBuffer& b, std::size_t n) {
                b = DeviceBuffer(n);
                bytes += n;
            };
            dev(p->gcu, 256);
            if (!lend)
                for (auto& b : pg_buffers(*p, cb, cap_rows)) dev(*b.first, b.second);
        } catch (const std::exception& e) {
            if (std::string(e.what()).find("out of memory") == std::string::npos) throw;
            cudaGetLastError();
            continue;
        }
        p->cb = p->cb_cfg = cb;
        p->cap = lend ? 0 : cap_rows;
        p->lend = lend;
        p->bytes = bytes;
        if (lend) {
            std::size_t would = 0;
            for (auto& b : pg_buffers(*p, cb, cap_rows)) would += b.second;
            std::fprintf(stderr, "flash_next: batched prefill GEMM scratch (%.0f MiB at %d rows / %d-token chunks) is lent from the expert cache for each prompt, not allocated\n", double(would) / 1048576.0, cb, cap_rows);
        }
        p->rb = rb_create(reinterpret_cast<void*>(stream_));
        rb_warm(p->rb);
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        if (f16acc) {
            rb_warm_f16(p->rb);
            std::fprintf(stderr, "flash_next: dense prefill GEMMs (n_in, n_out >= 2048: qkv, z, ssm_out, q, o): fp16 operands, fp16 accumulation (STARLIGHT_FN_PG_F16ACC=1; fp16 scratch %.1f MiB at %d rows; the run report prints the non-finite count at exit)\n",
                         double(std::size_t(cb) * (std::size_t(f16_in) + std::size_t(f16_out)) * 2) / 1048576.0, cb);
        }
#endif
        if (ple_table_ && !cfg_.ple_layers.empty()) {
            for (auto& h : p->ple_h) h = PinnedArray<float>(std::size_t(cb) * std::size_t(D));
            for (auto& e : p->ple_ev) cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "ple event");
            bool runs_ple = false;
            for (const int l : cfg_.ple_layers) runs_ple = runs_ple || (l >= lb_ && l < le_);
            if (ple_ahead_enabled() && runs_ple)
                for (auto* ap : {&p->ple_cur, &p->ple_nxt}) {
                    *ap = std::make_unique<PleAhead>();
                    (*ap)->buf = PinnedArray<float>(std::size_t(cap_rows) * std::size_t(D));
                    cuda_ok(cudaEventCreateWithFlags(&(*ap)->ev, cudaEventDisableTiming), "ple ahead event");
                }
        }
        if (!lend)
            std::fprintf(stderr, "flash_next: batched prefill GEMM: %d rows per sub-batch, %.0f MiB device (bf16 weights: %.1f MiB tile, %.1f MiB one-layer cache)\n", cb, double(bytes) / 1048576.0,
                         double(max_w) / 1048576.0, double(max_layer) / 1048576.0);
        pg_ = std::move(p);
#if defined(STARLIGHT_FN_CUDA_F16ACC) && defined(STARLIGHT_FN_PG_CORE)
        const char* lanes_env = std::getenv("STARLIGHT_FN_LANES");
        if ((lanes_env ? std::atoi(lanes_env) : 2) >= 2 && pg_->f16acc && tp_world_ == 1) {
            auto ls = std::make_unique<LaneSet>();
            int prio_lo = 0, prio_hi = 0;
            cuda_ok(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi), "lane priority range");
            const char* pe = std::getenv("STARLIGHT_FN_LANE_PRIO");
            cuda_ok(cudaStreamCreateWithPriority(&ls->stream.s, cudaStreamNonBlocking, pe && std::atoi(pe) > 0 ? prio_hi : 0), "lane stream");
            cuda_ok(cudaEventCreateWithFlags(&ls->start_ev, cudaEventDisableTiming), "lane start event");
            cuda_ok(cudaEventCreateWithFlags(&ls->join_ev, cudaEventDisableTiming), "lane join event");
            for (auto& ev : ls->chain) cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "lane chain event");
            ls->spare.f16acc = pg_->f16acc;
            ls->spare.f16_in = pg_->f16_in;
            ls->spare.f16_out = pg_->f16_out;
            ls->spare.cb = ls->spare.cb_cfg = pg_->cb_cfg;
            ls->spare.lend = lend;
            ls->spare.rb = rb_create(reinterpret_cast<void*>(ls->stream.s));
            rb_warm(ls->spare.rb);
            rb_warm_f16(ls->spare.rb);
            ls->own = !lend;
            lane_ = std::move(ls);
            if (!lend) {
                try {
                    for (auto& b : lane_pg_buffers(pg_->cb_cfg)) b.first[0] = DeviceBuffer(b.second);
                } catch (const std::exception& ex) {
                    if (std::string(ex.what()).find("out of memory") == std::string::npos) throw;
                    cudaGetLastError();
                    lane_.reset();
                    std::fprintf(stderr, "flash_next: prefill lanes: no device memory for the second lane's scratch -- one lane\n");
                }
            }
            if (lane_)
                std::fprintf(stderr, "flash_next: prefill lanes: 2 (STARLIGHT_FN_LANES=0 for one): GDN layers run their odd sub-batches on a second stream with its own scratch%s\n", lend ? ", lent with the prompt" : "");
        }
#endif
#if defined(STARLIGHT_FN_GDN_CHUNK)
        if (const char* e = std::getenv("STARLIGHT_FN_GDN_CHUNK")) gdn_chunk_ = e[0] != '0';
        if (const char* e = std::getenv("STARLIGHT_FN_GDN_CHECK")) gdn_check_ = e[0] != '0';
        if (const char* e = std::getenv("STARLIGHT_FN_GDN_MIN_ROWS")) gdn_min_rows_ = std::max(1, std::atoi(e));
        if (cfg_.ssm_dk != 128 || cfg_.ssm_dv != 128 || cfg_.ssm_Hk < 1 || cfg_.ssm_Hv % cfg_.ssm_Hk != 0) gdn_chunk_ = false;
        std::fprintf(stderr, "flash_next: GDN prefill: %s%s\n", gdn_chunk_ ? "chunk-parallel units (Radiance kkt_solve + chunk_scan, bf16 operands)" : "sequential walk (gdn_step_k)",
                     gdn_chunk_ && gdn_check_ ? " + per-sub-batch check against the walk (STARLIGHT_FN_GDN_CHECK)" : "");
#else
        gdn_chunk_ = false;
#endif
#if defined(STARLIGHT_FN_CUDA_GDN)
        if (const char* e = std::getenv("STARLIGHT_FN_GDN_MMA")) gdn_mma_ = e[0] != '0';
        if (const char* e = std::getenv("STARLIGHT_FN_GDN_MIN_ROWS")) gdn_min_rows_ = std::max(1, std::atoi(e));
        if (!k::gdn_mma_supported(cfg_.ssm_Hk, cfg_.ssm_Hv, cfg_.ssm_dk, cfg_.ssm_dv)) gdn_mma_ = false;
        std::fprintf(stderr, "flash_next: GDN prefill: %s\n",
                     gdn_mma_ ? "chunk-parallel tensor-core scan (P-21: fp16 operands, fp32 accumulators; STARLIGHT_FN_GDN_MMA=0 for the sequential walk)" : "sequential walk (gdn_step_k)");
#endif
        return;
    }
    std::fprintf(stderr, "flash_next: batched prefill GEMM disabled (the scratch does not fit)\n");
}

#if defined(STARLIGHT_FN_CUDA_F16ACC)
static bool pg_dequant(bool f16, const QMat& m, std::uint16_t* dst, cudaStream_t s) {
    return f16 ? k::dequant_to_f16(m.type, m.d, dst, m.n_out, m.n_in, s) : k::dequant_to_bf16(m.type, m.d, dst, m.n_out, m.n_in, s);
}
#endif

#if defined(STARLIGHT_FN_CUDA_F16ACC)
static bool pg_dequant_f16_ok(const QMat& m) {
    switch (m.type) {
        case 8: case 20: if (m.n_in % 32) return false; break;
        case 12: case 13: case 14: case 23: if (m.n_in % 256) return false; break;
        default: return false;
    }
    return m.n_in % 8 == 0 && m.n_out % 8 == 0 && m.n_in > 0 && m.n_out > 0;
}
#endif

const std::uint16_t* Engine::pg_wmat(const QMat& m, bool f16) {
    auto& p = *pg_;
    for (int j = 0; j < p.wc_n; ++j)
        if (p.wc[std::size_t(j)].first == &m) return p.wc[std::size_t(j)].second;
    if (p.wc_n > 0) fail("pg_gemm_q: a matrix outside the layer cache while the cache is live");
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    if (!pg_dequant(f16, m, p.wbf.as<std::uint16_t>(), stream_)) fail("pg_gemm_q: no dequantiser for type " + std::to_string(m.type));
#else
    (void) f16;
    if (!k::dequant_to_bf16(m.type, m.d, p.wbf.as<std::uint16_t>(), m.n_out, m.n_in, stream_)) fail("pg_gemm_q: no dequantiser for type " + std::to_string(m.type));
#endif
    return p.wbf.as<std::uint16_t>();
}

#if defined(STARLIGHT_FN_CUDA_F16ACC)
void Engine::pg_gemm_q16(const QMat& m, const std::uint16_t* x16, std::uint16_t* y16, int T) {
    auto& p = *pg_;
    if (T > p.cb) fail("pg_gemm_q16: more rows than a sub-batch");
    rb_gemm_f16_raw(p.rb, pg_wmat(m, true), x16, y16, m.n_in, m.n_out, T, 1.f);
}

bool Engine::pg_h16(const LayerWeights& w) const {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_PG_H16");
        return !(e && e[0] == '0');
    }();
    const auto& p = *pg_;
    return on && p.f16acc && !gdn_chunk_ && abl_chain_r() && k::hc_inject_abl_h_supported(cfg_.D) && cfg_.D % 8 == 0 && f16_dense_mat(w.qkv) && f16_dense_mat(w.z) && f16_dense_mat(w.ssm_out) &&
           rb_f16_counters(p.rb) != nullptr;
}
#endif

void Engine::pg_gemm_q(const QMat& m, const std::uint16_t* xbf, float* y, int T, float alpha) {
    auto& p = *pg_;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    const bool f16 = p.f16acc && f16_dense_mat(m);
#else
    const bool f16 = false;
#endif
    const std::uint16_t* w = pg_wmat(m, f16);
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    if (f16) {
        if (T > p.cb) fail("pg_gemm_q: an fp16-accumulate GEMM over more rows than a sub-batch");
        rb_gemm_f16(p.rb, w, xbf, y, p.x16.as<std::uint8_t>(), p.y16.as<std::uint8_t>(), m.n_in, m.n_out, T, alpha, !(sab("dense_f16_stale_x") && m.n_in > 4096));
        return;
    }
#endif
    rb_gemm(p.rb, w, xbf, y, m.n_in, m.n_out, T, alpha);
}

void Engine::pg_layer_cache(const std::vector<const QMat*>& mats) {
    auto& p = *pg_;
    p.wc_n = 0;
    std::size_t off = 0;
    for (const QMat* m : mats) {
        if (m->n_in == 0 || m->n_out == 0) continue;
        const std::size_t bytes = round_up(std::size_t(m->n_in) * std::size_t(m->n_out) * 2, kAlign);
        if (off + bytes > p.wbf.size() || p.wc_n >= static_cast<int>(p.wc.size())) {
            p.wc_n = 0;
            return;
        }
        std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(p.wbf.as<std::uint8_t>() + off);
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        if (!pg_dequant(p.f16acc && f16_dense_mat(*m), *m, dst, stream_)) fail("pg_layer_cache: no dequantiser for type " + std::to_string(m->type));
#else
        if (!k::dequant_to_bf16(m->type, m->d, dst, m->n_out, m->n_in, stream_)) fail("pg_layer_cache: no dequantiser for type " + std::to_string(m->type));
#endif
        p.wc[std::size_t(p.wc_n++)] = {m, dst};
        off += bytes;
    }
}

void Engine::pg_gemm_b(const BMat& m, const std::uint16_t* xbf, float* y, int T, float alpha) { rb_gemm(pg_->rb, m.d, xbf, y, m.n_in, m.n_out, T, alpha); }

bool Engine::ple_rows(const LayerWeights& w, LayerState& st, float* x, int T, int pos0) {
    auto& p = *pg_;
    const int D = cfg_.D, S = cfg_.stream_elems(), heads = (cfg_.ple_ngram - 1) * cfg_.ple_hp;
    const std::size_t bS = std::size_t(T) * std::size_t(S) * sizeof(float), bD = std::size_t(T) * std::size_t(D) * sizeof(float);
    if (!p.ple_h[0].p || T < 1 || T > p.cb || p.qkv.size() < bS || p.qkv_conv.size() < bS || p.hc_n.size() < bS || p.hc_g.size() < bS || p.mixed.size() < bD || p.mix_out.size() < bD ||
        p.xbf.size() < bD / 2)
        return false;
    float* key = p.qkv.as<float>();
    float* key_n = p.qkv_conv.as<float>();
    float* q_n = p.hc_n.as<float>();
    float* gv = p.hc_g.as<float>();
    float* val = p.mixed.as<float>();
    float* emb = p.mix_out.as<float>();
    std::uint16_t* emb_bf = p.xbf.as<std::uint16_t>();

    PleAhead* pa = nullptr;
    if (p.ple_cur && p.ple_cur->pos0 >= 0 && p.ple_cur->cb == p.cb && pos0 >= p.ple_cur->pos0 && pos0 + T <= p.ple_cur->pos0 + p.ple_cur->rows && (pos0 - p.ple_cur->pos0) % p.cb == 0 &&
        T == std::min(p.cb, p.ple_cur->pos0 + p.ple_cur->rows - pos0))
        pa = p.ple_cur.get();
    if (pa) {
        const int sb = (pos0 - pa->pos0) / pa->cb;
        auto& ready = pa->done[static_cast<std::size_t>(sb)];
        if (!sab("ple_ahead_nowait") && !ready.load(std::memory_order_acquire)) {
            const auto tw = std::chrono::steady_clock::now();
            while (!ready.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(20));
            ck_->st.ms_ple_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
        }
        const std::size_t row0 = std::size_t(pos0 - pa->pos0);
        ple_log_rows(pa->ids.data() + row0 * std::size_t(heads), std::size_t(T) * std::size_t(heads));
        cuda_ok(cudaMemcpyAsync(emb, pa->buf.data() + row0 * std::size_t(D), bD, cudaMemcpyHostToDevice, stream_), "ple emb");
        cuda_ok(cudaEventRecord(pa->ev, stream_), "ple ahead event");
    } else {
        const int bi = p.ple_i;
        p.ple_i ^= 1;
        if (p.ple_ev[bi]) cuda_ok(cudaEventSynchronize(p.ple_ev[bi]), "ple buffer");
        const auto ids = ple_ids(T, pos0);
        const std::uint64_t nrows = ple_nrows_;
        for (const std::int64_t r : ids)
            if (r < 0 || static_cast<std::uint64_t>(r) >= nrows) fail("ple: row id out of range");
        ple_log_rows(ids.data(), ids.size());
        float* hbuf = p.ple_h[bi].data();
        auto gather = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int h = 0; h < heads; ++h)
                    ple_decode_row(ids[std::size_t(t) * heads + h], hbuf + std::size_t(t) * D + std::size_t(h) * cfg_.ple_row);
        };
        const int nth = std::max(1, std::min(6, T / 64));
        std::vector<std::thread> th;
        for (int j = 1; j < nth; ++j) th.emplace_back(gather, T * j / nth, T * (j + 1) / nth);
        gather(0, T / nth);
        for (auto& t : th) t.join();

        cuda_ok(cudaMemcpyAsync(emb, hbuf, bD, cudaMemcpyHostToDevice, stream_), "ple emb");
        cuda_ok(cudaEventRecord(p.ple_ev[bi], stream_), "ple event");
    }
    k::f32_to_bf16(emb, emb_bf, std::size_t(T) * D, stream_);
    pg_gemm_b(w.ple_key, emb_bf, key, T);
    k::grouped_rmsnorm(key, w.ple_norm_key, key_n, T, cfg_.HC, D, eps(), stream_);
    pg_gemm_b(w.ple_value, emb_bf, val, T);
    k::grouped_rmsnorm(x, w.ple_norm_query, q_n, T, cfg_.HC, D, eps(), stream_);
    k::ple_gate(key_n, q_n, val, gv, T, D, stream_);
    k::grouped_rmsnorm(gv, w.ple_norm_conv, key, T, cfg_.HC, D, eps(), stream_);
    lane_wait(kLanePle);
    k::ple_conv_add_rows(x, gv, key, w.ple_conv, st.ple_hist.as<float>(), T, S, cfg_.ple_conv_k, sab("ple_dil1") ? 1 : cfg_.ple_ngram, stream_);
    lane_done(kLanePle);
    return true;
}


void Engine::pg_hc_cache(const LayerWeights& w) {
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8)
    auto& p = *pg_;
    p.hcc_n = 0;
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_DEQ_HOIST");
        return !(e && e[0] == '0');
    }();
    if (!on) return;
    const int S = cfg_.stream_elems(), R = cfg_.rank, HC = cfg_.HC;
    const std::size_t slot = round_up(std::size_t(S) * std::size_t(hc_rows()) * 2, kAlign);
    static const bool merge = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_INJ_MERGE");
        return !(e && e[0] == '0');
    }();
    const bool h16 = hc_f16_on() && merge;
    int n = 0;
    auto put = [&](const Fp8Mat& m, int rows, int cols, const std::uint16_t* inject) {
        if (!m.q) return;
        if (std::size_t(n + 1) * slot > p.hcw.size() || n >= static_cast<int>(p.hcc.size())) return;
        std::uint16_t* dst = reinterpret_cast<std::uint16_t*>(p.hcw.as<std::uint8_t>() + std::size_t(n) * slot);
        k::dequant_fp8blk_to_bf16(m.q, m.sc, dst, rows, cols, stream_);
        p.hcc_ext[std::size_t(n)] = false;
        if (merge && inject) {
            cuda_ok(cudaMemcpyAsync(dst + std::size_t(rows) * std::size_t(cols), inject, std::size_t(HC) * std::size_t(cols) * 2, cudaMemcpyDeviceToDevice, stream_), "hc inject rows");
            if (hc_rows() > rows + HC)
                cuda_ok(cudaMemsetAsync(dst + std::size_t(rows + HC) * std::size_t(cols), 0, std::size_t(hc_rows() - rows - HC) * std::size_t(cols) * 2, stream_), "hc inject pad");
            p.hcc_ext[std::size_t(n)] = true;
        }
        p.hcc_h[std::size_t(n)] = false;
#if defined(STARLIGHT_FN_PG_CORE) && defined(STARLIGHT_FN_CUDA_F16ACC)
        if (h16) {
            const std::size_t nrows = p.hcc_ext[std::size_t(n)] ? std::size_t(hc_rows()) : std::size_t(rows);
            k::bf16_to_f16_inplace(dst, nrows * std::size_t(cols), rb_f16_counters(p.rb), stream_);
            p.hcc_h[std::size_t(n)] = true;
        }
#else
        (void) h16;
#endif
        p.hcc[std::size_t(n++)] = {m.q, dst};
    };
    put(w.hc_attn.down8, R, S, w.hc_attn.inject.d);
    put(w.hc_attn.up8, S, R, nullptr);
    put(w.hc_ffn.down8, R, S, w.hc_ffn.inject.d);
    put(w.hc_ffn.up8, S, R, nullptr);
    p.hcc_n = n;
#else
    (void) w;
#endif
}

bool Engine::hc_f16_on() const {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_F16");
        return !(e && e[0] == '0');
    }();
    return on;
}

int Engine::hc_combine_mode() const {
    static const int mode = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_COMBINE");
        const int v = e && e[0] ? std::atoi(e) : 2;
        return v < 0 ? 0 : (v > 2 ? 2 : v);
    }();
    return mode;
}

bool Engine::pg_shared16() const {
#if defined(STARLIGHT_FN_PG_CORE) && defined(STARLIGHT_FN_CUDA_F16ACC) && defined(STARLIGHT_FN_CUDA_MMA)
    return shared16_env() && pg_ && pg_->f16acc && pg_->h16.data() && ck_ && ck_->combine_v && rb_f16_counters(pg_->rb) != nullptr && cfg_.D % 8 == 0;
#else
    return false;
#endif
}

bool Engine::pg_hc_cached_h(const void* q) const {
    const auto& p = *pg_;
    for (int j = 0; j < p.hcc_n; ++j)
        if (p.hcc[std::size_t(j)].first == q) return p.hcc_h[std::size_t(j)];
    return false;
}

int Engine::hc_rows() const {
    static const int pad_to = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_INJ_RN");
        return e ? std::atoi(e) : 0;
    }();
    const int rn = std::max(cfg_.rank + cfg_.HC, pad_to);
    return hc_f16_on() ? (rn + 7) & ~7 : rn;
}

bool Engine::pg_hc_cached_ext(const void* q) const {
    const auto& p = *pg_;
    for (int j = 0; j < p.hcc_n; ++j)
        if (p.hcc[std::size_t(j)].first == q) return p.hcc_ext[std::size_t(j)];
    return false;
}

const std::uint16_t* Engine::pg_hc_cached(const void* q) const {
    const auto& p = *pg_;
    for (int j = 0; j < p.hcc_n; ++j)
        if (p.hcc[std::size_t(j)].first == q) return p.hcc[std::size_t(j)].second;
    if (p.hcc_n > 0) fail("pg_hc_pre: a hyper-connection matrix outside the layer's cache while the cache is live");
    return nullptr;
}

bool Engine::pg_hc_f16_path(const HcWeights& hc, const float* inj) const {
#if defined(STARLIGHT_FN_PG_CORE) && defined(STARLIGHT_FN_CUDA_F16ACC) && (defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8))
    static const bool fuse = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_FUSE");
        return !(e && e[0] == '0');
    }();
    return fuse && inj && hc.down8.q && hc.up8.q && pg_hc_cached_ext(hc.down8.q) && pg_hc_cached_h(hc.down8.q) && pg_hc_cached_h(hc.up8.q);
#else
    (void)hc;
    (void)inj;
    return false;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
static bool hip_inject_norm_ok(const float* r, const float* scale, int D) {
    static const bool fuse = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_FUSE");
        return !(e && e[0] == '0');
    }();
    return fuse && k::hc_inject_norm_bf16_supported(D, r, scale);
}
#endif


void Engine::pg_hc_pre(const HcWeights& hc, const float* x, int T, float* mixed, float* inj, bool norm_done, bool conv_out) {
    HP("pg_hc_pre");
    auto& p = *pg_;
    const int D = cfg_.D, S = cfg_.stream_elems(), R = cfg_.rank, HC = cfg_.HC;
    const float alpha_d = 1.f / static_cast<float>(HC);
    std::uint16_t* xb = p.xbf.as<std::uint16_t>();
    static const bool fuse = [] {
        const char* e = std::getenv("STARLIGHT_FN_HC_FUSE");
        return !(e && e[0] == '0');
    }();
#if defined(__HIP_PLATFORM_AMD__)
    if (norm_done && !fuse) fail("pg_hc_pre: norm_done needs the fused bf16 chain (STARLIGHT_FN_HC_FUSE)");
#else
    if (norm_done && !pg_hc_f16_path(hc, inj)) fail("pg_hc_pre: norm_done on a pre-mix that does not run the fp16 chain");
#endif
#if defined(STARLIGHT_FN_PG_CORE) && defined(STARLIGHT_FN_CUDA_F16ACC) && (defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8))
    if (pg_hc_f16_path(hc, inj)) {
        unsigned* st = rb_f16_counters(p.rb);
        const int RN = hc_rows();
        std::uint16_t* a16 = p.hc_a.as<std::uint16_t>();
        std::uint16_t* x2 = p.xbf2.as<std::uint16_t>();
        std::uint16_t* g16 = p.hc_g.as<std::uint16_t>();
        if (!norm_done) k::hc_norm_f16(x, hc.norm, xb, p.hc_inv.as<float>(), T, HC, D, eps(), st, stream_);
        rb_gemm_f16_raw(pg_->rb, pg_hc_cached(hc.down8.q), xb, a16, S, RN, T, alpha_d);
        k::hc_split_act_h(a16, x2, inj, T, R, HC, RN, st, stream_);
        rb_gemm_f16_raw(pg_->rb, pg_hc_cached(hc.up8.q), x2, g16, R, S, T, 1.f);
        if (conv_out && hc_combine_mode() != 2) fail("pg_hc_pre: conv_out needs STARLIGHT_FN_HC_COMBINE=2");
        if (hc_combine_mode() >= 1) {
            if (conv_out) k::hc_sig_combine_x2(g16, xb, reinterpret_cast<std::uint16_t*>(mixed), p.x16.as<std::uint16_t>(), T, D, st, stream_);
            else k::hc_sig_combine_x(g16, xb, mixed, T, D, st, stream_);
        } else {
            k::hc_sig_combine_h(g16, x, hc.norm, p.hc_inv.as<float>(), mixed, T, D, st, stream_);
        }
        return;
    }
#endif
    if (fuse) {
        if (!norm_done) k::hc_norm_bf16(x, hc.norm, xb, p.hc_inv.as<float>(), T, HC, D, eps(), stream_);
    } else {
        k::grouped_rmsnorm(x, hc.norm, p.hc_n.as<float>(), T, HC, D, eps(), stream_);
        k::f32_to_bf16(p.hc_n.as<float>(), xb, std::size_t(T) * S, stream_);
    }
    const std::uint16_t* wdown = hc.down.d;
    const std::uint16_t* wup = hc.up.d;
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8)
    if (hc.down8.q) {
        if (const std::uint16_t* cached = pg_hc_cached(hc.down8.q)) {
            wdown = cached;
        } else {
            k::dequant_fp8blk_to_bf16(hc.down8.q, hc.down8.sc, p.hcw.as<std::uint16_t>(), R, S, stream_);
            wdown = p.hcw.as<std::uint16_t>();
        }
    }
#endif
    bool merged = false;
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8)
    merged = inj && hc.down8.q && pg_hc_cached_ext(hc.down8.q);
#endif
    if (merged) {
        rb_gemm(pg_->rb, wdown, xb, p.hc_a.as<float>(), S, hc_rows(), T, alpha_d);
        k::hc_split_act(p.hc_a.as<float>(), p.xbf2.as<std::uint16_t>(), inj, T, R, HC, hc_rows(), stream_);
    } else {
        rb_gemm(pg_->rb, wdown, xb, p.hc_a.as<float>(), S, R, T, alpha_d);
        k::act_to_bf16(p.hc_a.as<float>(), p.xbf2.as<std::uint16_t>(), std::size_t(T) * R, k::Act::Silu, stream_);
    }
#if defined(STARLIGHT_FN_DENSE_DECODE) || defined(STARLIGHT_FN_CUDA_HCFP8)
    if (hc.up8.q) {
        if (const std::uint16_t* cached = pg_hc_cached(hc.up8.q)) {
            wup = cached;
        } else {
            k::dequant_fp8blk_to_bf16(hc.up8.q, hc.up8.sc, p.hcw.as<std::uint16_t>(), S, R, stream_);
            wup = p.hcw.as<std::uint16_t>();
        }
    }
#endif
    rb_gemm(pg_->rb, wup, p.xbf2.as<std::uint16_t>(), p.hc_g.as<float>(), R, S, T, 1.f);
    if (fuse) {
        k::hc_sig_combine(p.hc_g.as<float>(), x, hc.norm, p.hc_inv.as<float>(), mixed, T, D, stream_);
    } else {
        k::act_inplace(p.hc_g.as<float>(), std::size_t(T) * S, k::Act::Sigmoid, stream_);
        k::hc_combine(p.hc_g.as<float>(), p.hc_n.as<float>(), mixed, T, D, stream_);
    }
    if (inj && !merged) {
        rb_gemm(pg_->rb, hc.inject.d, xb, inj, S, HC, T, 1.f / static_cast<float>(HC));
        k::act_inplace(inj, std::size_t(T) * HC, k::Act::TwoSigmoid, stream_);
    }
}

void Engine::pg_gdn(const LayerWeights& w, LayerState& st, const float* mixed, int T, float* out) {
    auto& p = *pg_;
    ++pf_chain_.gdn;
    const int D = cfg_.D, Hk = cfg_.ssm_Hk, Hv = cfg_.ssm_Hv, val = Hv * cfg_.ssm_dv;
    std::uint16_t* xb = p.xbf.as<std::uint16_t>();
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    p.out16 = false;
    if (pg_h16(w)) {
        ++pf_chain_.h16;
        unsigned* cnt = rb_f16_counters(p.rb);
        std::uint16_t* x16 = p.x16.as<std::uint16_t>();
        std::uint16_t* qkv16 = p.qkv.as<std::uint16_t>();
        std::uint16_t* z16 = p.z.as<std::uint16_t>();
        const std::uint16_t* xbg = xb;
        if (p.mix_conv) {
            xbg = reinterpret_cast<const std::uint16_t*>(mixed);
        } else {
            k::f32_to_bf16_f16(mixed, xb, x16, std::size_t(T) * D, cnt, stream_);
        }
        pg_gemm_q16(w.qkv, x16, qkv16, T);
        pg_gemm_q16(w.z, x16, z16, T);
        pg_gemm_b(w.alpha, xbg, p.ga.as<float>(), T);
        pg_gemm_b(w.beta, xbg, p.gb.as<float>(), T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_) {
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnQkv, x16, LoopPrec::F16, qkv16, LoopPrec::F16, T, stream_);
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnZ, x16, LoopPrec::F16, z16, LoopPrec::F16, T, stream_);
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnA, x16, LoopPrec::F16, p.ga.data(), LoopPrec::F32, T, stream_);
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnB, x16, LoopPrec::F16, p.gb.data(), LoopPrec::F32, T, stream_);
        }
#endif
        std::uint16_t* xo = sab("dense_f16_stale_x") ? p.y16.as<std::uint16_t>() : x16;
#if defined(STARLIGHT_FN_CUDA_GDN)
        if (T < gdn_min_rows_) ++pf_chain_.below;
        k::GdnMmaWs gws;
        if (gdn_mma_ && T >= gdn_min_rows_ && k::gdn_mma_carve(gws, p.qkv_conv.data(), p.qkv_conv.size(), p.gout.data(), p.gout.size(), p.gy.data(), p.gy.size(), T, Hk, Hv)) {
            ++pf_chain_.mma;
            const bool modulo = !sab("gdn_interleave");
            lane_wait(kLaneConv);
            k::gdn_mma_prep(qkv16, w.conv_w, st.conv.as<float>(), gws.qh, gws.kh, gws.vh, T, Hk, Hv, modulo, cnt, stream_);
            lane_done(kLaneConv);
            k::gdn_mma_gates(p.ga.as<float>(), p.gb.as<float>(), w.ssm_a, w.dt_bias, p.gg.as<float>(), p.gbeta.as<float>(), T, Hk, Hv, modulo, stream_);
            k::gdn_mma_pre(gws, p.gg.as<float>(), p.gbeta.as<float>(), T, Hk, Hv, nullptr, stream_);
            lane_wait(kLaneStep);
            k::gdn_mma_scan(gws, p.gg.as<float>(), st.S.as<float>(), T, Hk, Hv, modulo, nullptr, stream_, sab("gdn_mma_decay") ? 1 : (sab("gdn_mma_weights") ? 2 : 0));
            lane_done(kLaneStep);
            k::gdn_mma_out_norm_x16(gws.o, z16, w.ssm_norm, xo, T, Hk, Hv, eps(), modulo, cnt, stream_);
        } else
#endif
        {
            lane_wait(kLaneConv);
            k::gdn_conv_l2_rows_h(qkv16, w.conv_w, st.conv.as<float>(), p.qkv_conv.as<float>(), T, Hk, Hv, cnt, stream_);
            lane_done(kLaneConv);
            k::gdn_gates(p.ga.as<float>(), p.gb.as<float>(), w.ssm_a, w.dt_bias, p.gg.as<float>(), p.gbeta.as<float>(), T, Hv, stream_);
            lane_wait(kLaneStep);
            k::gdn_step(st.S.as<float>(), p.qkv_conv.as<float>(), p.gg.as<float>(), p.gbeta.as<float>(), p.gout.as<float>(), T, Hk, Hv, !sab("gdn_interleave"), stream_);
            lane_done(kLaneStep);
            k::gdn_out_norm_x16(p.gout.as<float>(), z16, w.ssm_norm, xo, T, Hv, eps(), cnt, stream_);
        }
        pg_gemm_q16(w.ssm_out, x16, reinterpret_cast<std::uint16_t*>(out), T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_) {
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnOut, xo, LoopPrec::F16, out, LoopPrec::F16, T, stream_);
        }
#endif
        p.out16 = true;
        return;
    }
#endif
    k::f32_to_bf16(mixed, xb, std::size_t(T) * D, stream_);
    pg_gemm_q(w.qkv, xb, p.qkv.as<float>(), T);
    pg_gemm_q(w.z, xb, p.z.as<float>(), T);
    pg_gemm_b(w.alpha, xb, p.ga.as<float>(), T);
    pg_gemm_b(w.beta, xb, p.gb.as<float>(), T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnQkv, mixed, LoopPrec::F32, p.qkv.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnZ, mixed, LoopPrec::F32, p.z.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnA, mixed, LoopPrec::F32, p.ga.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnB, mixed, LoopPrec::F32, p.gb.data(), LoopPrec::F32, T, stream_);
    }
#endif
    if (pg_gdn_chunk(w, st, T, out)) return;
    lane_wait(kLaneConv);
    k::gdn_conv_l2_rows(p.qkv.as<float>(), w.conv_w, st.conv.as<float>(), p.qkv_conv.as<float>(), T, Hk, Hv, stream_);
    lane_done(kLaneConv);
    k::gdn_gates(p.ga.as<float>(), p.gb.as<float>(), w.ssm_a, w.dt_bias, p.gg.as<float>(), p.gbeta.as<float>(), T, Hv, stream_);
    lane_wait(kLaneStep);
    k::gdn_step(st.S.as<float>(), p.qkv_conv.as<float>(), p.gg.as<float>(), p.gbeta.as<float>(), p.gout.as<float>(), T, Hk, Hv, !sab("gdn_interleave"), stream_);
    lane_done(kLaneStep);
    k::gdn_out_norm(p.gout.as<float>(), p.z.as<float>(), w.ssm_norm, p.gy.as<float>(), T, Hv, eps(), stream_);
    k::f32_to_bf16(p.gy.as<float>(), xb, std::size_t(T) * val, stream_);
    pg_gemm_q(w.ssm_out, xb, out, T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::GdnOut, p.gy.data(), LoopPrec::F32, out, LoopPrec::F32, T, stream_);
    }
#endif
}

std::string Engine::prefill_chain_line() const {
    if (pf_chain_.gdn == 0) return {};
    return "prefill chain: GDN layer passes " + std::to_string(pf_chain_.gdn) + ", fp16 chain " + std::to_string(pf_chain_.h16) + ", tensor-core scan " + std::to_string(pf_chain_.mma) + ", walk " +
           std::to_string(pf_chain_.gdn - std::min(pf_chain_.gdn, pf_chain_.mma)) + " (of which sub-batches under the scan's row line: " + std::to_string(pf_chain_.below) + ") (direction: " + (abl_r_.data() ? "ablation tensor" : abl_id_.data() ? "identity" : "none") + ")";
}

bool Engine::pg_gdn_chunk(const LayerWeights& w, LayerState& st, int T, float* out) {
#if defined(STARLIGHT_FN_GDN_CHUNK)
    auto& p = *pg_;
    const int Hk = cfg_.ssm_Hk, Hv = cfg_.ssm_Hv;
    if (!gdn_chunk_ || T < gdn_min_rows_ || !p.gcu.data()) return false;
    const bool modulo = !sab("gdn_interleave");
    const std::size_t Tn = std::size_t(T), q_b = Tn * Hk * 128 * 2, v_b = Tn * Hv * 128 * 2, A_b = Tn * Hv * 64 * 2, R_b = std::size_t(Hv) * 128 * 128 * sizeof(float);
    if (p.qkv_conv.size() < 2 * q_b + v_b + A_b || p.gout.size() < v_b + R_b || p.gg.size() < Tn * Hv * sizeof(float) || p.gbeta.size() < Tn * Hv * sizeof(float)) return false;
    auto* q = p.qkv_conv.as<std::uint16_t>();
    auto* kk = reinterpret_cast<std::uint16_t*>(reinterpret_cast<char*>(q) + q_b);
    auto* vv = reinterpret_cast<std::uint16_t*>(reinterpret_cast<char*>(kk) + q_b);
    auto* A = reinterpret_cast<std::uint16_t*>(reinterpret_cast<char*>(vv) + v_b);
    auto* o = p.gout.as<std::uint16_t>();
    auto* R = reinterpret_cast<float*>(reinterpret_cast<char*>(o) + v_b);
    float* G = p.gg.as<float>();
    float* beta = p.gbeta.as<float>();
    int* cu = p.gcu.as<int>();
    void* const s = reinterpret_cast<void*>(stream_);

    DeviceBuffer c_conv, c_S, c_qc, c_gg, c_gb, c_go;
    if (gdn_check_) {
        const int Cq = 2 * Hk * 128 + Hv * 128;
        c_conv = DeviceBuffer(std::size_t(Cq) * 3 * sizeof(float));
        c_S = DeviceBuffer(R_b);
        c_qc = DeviceBuffer(Tn * Cq * sizeof(float));
        c_gg = DeviceBuffer(Tn * Hv * sizeof(float));
        c_gb = DeviceBuffer(Tn * Hv * sizeof(float));
        c_go = DeviceBuffer(Tn * Hv * 128 * sizeof(float));
        cuda_ok(cudaMemcpyAsync(c_conv.data(), st.conv.data(), c_conv.size(), cudaMemcpyDeviceToDevice, stream_), "gdn check conv copy");
        cuda_ok(cudaMemcpyAsync(c_S.data(), st.S.data(), R_b, cudaMemcpyDeviceToDevice, stream_), "gdn check S copy");
        k::gdn_conv_l2_rows(p.qkv.as<float>(), w.conv_w, c_conv.as<float>(), c_qc.as<float>(), T, Hk, Hv, stream_);
        k::gdn_gates(p.ga.as<float>(), p.gb.as<float>(), w.ssm_a, w.dt_bias, c_gg.as<float>(), c_gb.as<float>(), T, Hv, stream_);
        k::gdn_step(c_S.as<float>(), c_qc.as<float>(), c_gg.as<float>(), c_gb.as<float>(), c_go.as<float>(), T, Hk, Hv, modulo, stream_);
    }

    k::gdn_chunk_prep(p.qkv.as<float>(), w.conv_w, st.conv.as<float>(), p.ga.as<float>(), p.gb.as<float>(), w.ssm_a, w.dt_bias, q, kk, vv, G, beta, cu, T, Hk, Hv, modulo, stream_);
    if (const int rc = r4d_gdn_kkt_solve_k128_c64_bf16(kk, beta, G, A, cu, 1, T, Hv, Hk, 128, 64, s)) fail("gdn kkt_solve failed (" + std::to_string(rc) + ")");
    k::gdn_state_to_rad(st.S.as<float>(), R, Hk, Hv, modulo, stream_);
    if (const int rc = r4d_gdn_chunk_scan_k128_v128_c64_bf16(q, kk, vv, A, G, beta, R, o, R, cu, 1, Hv, Hk, 128, 128, 64, 0.08838834764831845f, 0, s)) fail("gdn chunk_scan failed (" + std::to_string(rc) + ")");
    k::gdn_state_from_rad(R, st.S.as<float>(), Hk, Hv, modulo, stream_);

    if (gdn_check_) {
        cuda_ok(cudaStreamSynchronize(stream_), "gdn check sync");
        std::vector<std::uint16_t> ho(Tn * Hv * 128);
        std::vector<float> hg(Tn * Hv * 128), hs(R_b / 4), hc(R_b / 4);
        cuda_ok(cudaMemcpy(ho.data(), o, ho.size() * 2, cudaMemcpyDeviceToHost), "gdn check o");
        cuda_ok(cudaMemcpy(hg.data(), c_go.data(), hg.size() * 4, cudaMemcpyDeviceToHost), "gdn check go");
        cuda_ok(cudaMemcpy(hs.data(), st.S.data(), R_b, cudaMemcpyDeviceToHost), "gdn check S");
        cuda_ok(cudaMemcpy(hc.data(), c_S.data(), R_b, cudaMemcpyDeviceToHost), "gdn check Sref");
        double d2 = 0, r2 = 0, dmax = 0, sd2 = 0, sr2 = 0;
        const int R_ = Hv / Hk;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < Hv; ++h) {
                const int hr = modulo ? (h % Hk) * R_ + h / Hk : h;
                for (int j = 0; j < 128; ++j) {
                    std::uint32_t u = std::uint32_t(ho[(std::size_t(t) * Hv + hr) * 128 + j]) << 16;
                    float a;
                    std::memcpy(&a, &u, 4);
                    const double b = hg[(std::size_t(t) * Hv + h) * 128 + j], d = double(a) - b;
                    d2 += d * d, r2 += b * b, dmax = std::max(dmax, std::fabs(d));
                }
            }
        for (std::size_t i = 0; i < hs.size(); ++i) {
            const double d = double(hs[i]) - double(hc[i]);
            sd2 += d * d, sr2 += double(hc[i]) * double(hc[i]);
        }
        static int n_check = 0;
        std::fprintf(stderr, "GDN_CHECK #%d T=%d o: rel_l2 %.3e max_abs %.3e (ref rms %.3e)  state: rel_l2 %.3e (ref rms %.3e)\n", n_check++, T, std::sqrt(d2 / std::max(r2, 1e-30)), dmax,
                     std::sqrt(r2 / double(ho.size())), std::sqrt(sd2 / std::max(sr2, 1e-30)), std::sqrt(sr2 / double(hs.size())));
    }

    std::uint16_t* xb = p.xbf.as<std::uint16_t>();
    k::gdn_out_norm_rad(o, p.z.as<float>(), w.ssm_norm, xb, T, Hk, Hv, eps(), modulo, stream_);
    pg_gemm_q(w.ssm_out, xb, out, T);
    return true;
#else
    (void)w, (void)st, (void)T, (void)out;
    return false;
#endif
}

void Engine::pg_qsa(const LayerWeights& w, LayerState& st, const float* mixed, int T, int pos0, float* out) {
    auto& p = *pg_;
    auto& s = *sc_;
    const bool sh = attn_sharded(w);
    const QsaCache kv = qsa_cache(st, sh);
    const int D = cfg_.D, H = kv.H, KV = kv.KV, hd = cfg_.hd;
    if (pos0 + T > opt_.max_ctx) fail("qsa: position beyond max_ctx");
    kv_tail_check(pos0 + T);
    std::uint16_t* xb = p.xbf.as<std::uint16_t>();
    k::f32_to_bf16(mixed, xb, std::size_t(T) * D, stream_);
    pg_gemm_q(sh ? w.q_sh : w.q, xb, p.qg.as<float>(), T);
    pg_gemm_q(w.k, xb, p.kk.as<float>(), T);
    pg_gemm_q(w.v, xb, p.vv.as<float>(), T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, sh ? LoopLoraSlot::QsaQSharded : LoopLoraSlot::QsaQ, mixed, LoopPrec::F32, p.qg.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::QsaK, mixed, LoopPrec::F32, p.kk.data(), LoopPrec::F32, T, stream_);
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::QsaV, mixed, LoopPrec::F32, p.vv.data(), LoopPrec::F32, T, stream_);
    }
#endif
    ensure_rope_range(pos0, T);
    k::qsa_prep(p.qg.as<float>(), p.kk.as<float>(), p.vv.as<float>(), w.q_scale, w.k_scale, rope_cos_.as<float>(), rope_sin_.as<float>(), p.q_out.as<float>(), st.kc.data(), st.vc.data(),
                st.ksc.data(), st.vsc.data(), kv_dtype_, T, pos0, H, cfg_.KV, hd, sab("rope32") ? 32 : cfg_.rd, opt_.max_ctx, eps(), stream_);
    int Td = T;
#if defined(STARLIGHT_FN_QSA_INDEX)
    const bool gather = idx_active(w, st);
    if (gather) Td = std::clamp(qsa_bound_ - pos0, 0, T);
#endif
#if defined(STARLIGHT_FN_MOE_WMMA)
    if (Td > 0 && attn_wmma_ && (kv_dtype_ == k::kKvF32 || kv_dtype_ == k::kKvQ4) && !sab("gqa_map") && !sab("attn_drop_tail") && qsa_flash_supported(H, KV, hd)) {
        if (kv_dtype_ == k::kKvF32)
            qsa_flash_wmma(p.q_out.as<float>(), p.qg.as<float>(), st.kc.as<float>(), st.vc.as<float>(), p.attn_o.as<float>(), Td, pos0, H, KV, hd, opt_.max_ctx, reinterpret_cast<void*>(stream_));
        else
            qsa_flash_wmma_q4(p.q_out.as<float>(), p.qg.as<float>(), kv.kc, kv.vc, kv.ksc, kv.vsc, p.attn_o.as<float>(), Td, pos0, H, KV, hd, opt_.max_ctx,
                              reinterpret_cast<void*>(stream_));
    } else
#elif defined(STARLIGHT_FN_CUDA_FLASH)
    if (Td > 0 && attn_wmma_ && kv_dtype_ == k::kKvQ4 && !sab("gqa_map") && !sab("attn_drop_tail") && qsa_flash_supported(H, KV, hd)) {
        qsa_flash_wmma_q4(p.q_out.as<float>(), p.qg.as<float>(), kv.kc, kv.vc, kv.ksc, kv.vsc, p.attn_o.as<float>(), Td, pos0, H, KV, hd, opt_.max_ctx,
                          reinterpret_cast<void*>(stream_));
    } else
#endif
    for (int s0 = 0; s0 < Td; s0 += kT) {
        const int Ts = std::min(kT, Td - s0), ps = pos0 + s0;
        const bool use_split = !sab("gqa_map") && s.attn_ws.data() != nullptr && (attn_mode_ == 2 || kv_dtype_ != k::kKvF32 || (attn_mode_ == 0 && ps + Ts > attn_split_threshold()));
        if (kv_dtype_ != k::kKvF32 && !use_split) fail("the non-f32 KV cache needs the split-KV attention");
        const float* qo = p.q_out.as<float>() + std::size_t(s0) * H * hd;
        const float* qgs = p.qg.as<float>() + std::size_t(s0) * H * 2 * hd;
        float* ao = p.attn_o.as<float>() + std::size_t(s0) * H * hd;
        if (use_split)
            k::qsa_attn_split(qo, qgs, kv.kc, kv.vc, kv.ksc, kv.vsc, kv_dtype_, ao, s.attn_ws.as<float>(), Ts, ps, H, KV, hd, opt_.max_ctx, sab("attn_drop_tail") ? 1 : 0, stream_);
        else
            k::qsa_attn(qo, qgs, st.kc.as<float>(), st.vc.as<float>(), ao, Ts, ps, H, sab("gqa_map") ? 1 : KV, hd, opt_.max_ctx, stream_);
    }
#if defined(STARLIGHT_FN_QSA_INDEX)
    if (gather) pg_idx(w, st, xb, T, pos0, Td, kv);
#endif
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    if (sh && p.f16acc && f16_dense_mat(w.o_sh) && rb_f16_counters(p.rb) != nullptr && !sab("attn_shard_f32_partial")) {
        std::uint16_t* x16 = p.x16.as<std::uint16_t>();
        k::f32_to_bf16_f16(p.attn_o.as<float>(), xb, x16, std::size_t(T) * H * hd, rb_f16_counters(p.rb), stream_);
        pg_gemm_q16(w.o_sh, x16, reinterpret_cast<std::uint16_t*>(out), T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_) {
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, sh ? LoopLoraSlot::QsaOSharded : LoopLoraSlot::QsaO, x16, LoopPrec::F16, out, LoopPrec::F16, T, stream_);
        }
#endif
        p.out16 = true;
        return;
    }
#endif
    k::f32_to_bf16(p.attn_o.as<float>(), xb, std::size_t(T) * H * hd, stream_);
    pg_gemm_q(sh ? w.o_sh : w.o, xb, out, T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, sh ? LoopLoraSlot::QsaOSharded : LoopLoraSlot::QsaO, p.attn_o.data(), LoopPrec::F32, out, LoopPrec::F32, T, stream_);
    }
#endif
}



void Engine::layer_chunk_gemm(int i, int C, int pos0) {
    LayerWeights& w = acquire(i);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    LayerState& st = state_pass(i, cur_pass_);
#else
    LayerState& st = state(i);
#endif
    auto& c = *ck_;
    auto& p = *pg_;
    const int D = cfg_.D, S = cfg_.stream_elems(), HC = cfg_.HC;
    cur_layer_ = i;
    cur_pos0_ = pos0;
    float* x = c.x.as<float>();
    const bool pend_in = c.pend_inj;
    c.pend_inj = false;
    if (poison_byte() >= 0) poison_chunk_scratch(static_cast<unsigned char>(poison_byte()), false);
    p.wc_n = 0;
    const bool prog = c.prog && c.lb_total() > 0 && C > p.cb && c.ids_h.dp && (C + p.cb - 1) / p.cb <= Chunk::kMaxSb;
    c.nsb = 0;
    p.hcc_n = 0;
    const bool attn_sh = tp_world_ > 1 && attn_sharded(w);
    if (C > p.cb) {
        if (w.qsa && attn_sh) pg_layer_cache({&w.q_sh, &w.k, &w.v, &w.o_sh});
        else if (w.qsa) pg_layer_cache({&w.q, &w.k, &w.v, &w.o});
        else pg_layer_cache({&w.qkv, &w.z, &w.ssm_out});
        pg_hc_cache(w);
    }
    static const bool rows_on = [] {
        const char* e = std::getenv("STARLIGHT_FN_PLE_ROWS");
        return !(e && e[0] == '0');
    }();
    const bool lanes = lane_ && lane_->spare.cb >= p.cb && p.cb > 0 && C > p.cb && !w.qsa && p.wc_n > 0 && p.hcc_n > 0 && (!w.has_ple || (rows_on && p.ple_h[0].p)) && !gdn_chunk_;
    struct LaneRun {
        Engine& e;
        bool on;
        LaneRun(Engine& en, bool o) : e(en), on(o) {
            if (!on) return;
            cuda_ok(cudaEventRecord(e.lane_->start_ev, e.stream_), "lane start");
            cuda_ok(cudaStreamWaitEvent(e.lane_->stream.s, e.lane_->start_ev, 0), "lane start wait");
            e.lane_on_ = true;
            ++e.lane_layers_;
        }
        void finish() {
            if (!on) return;
            on = false;
            if (e.lane_->swapped) e.lane_swap();
            (void)cudaEventRecord(e.lane_->join_ev, e.lane_->stream.s);
            (void)cudaStreamWaitEvent(e.stream_, e.lane_->join_ev, 0);
            e.lane_on_ = false;
            if (e.pg_->ple_cur && e.pg_->ple_cur->ev) (void)cudaEventRecord(e.pg_->ple_cur->ev, e.stream_);
        }
        ~LaneRun() { finish(); }
    } lane_run(*this, lanes);
    const bool tp_defer = tp_world_ > 1 && tp_overlap_on(C, p.cb);
    const bool tp_pipe = tp_defer && (!w.qsa || attn_sh) && !w.has_ple && C > p.cb && !lanes;
    auto stage_b = [&](int b0, int Tb, [[maybe_unused]] bool o16, const float* mixer_out, const float* injp, bool lane_main) {
        float* xb = x + std::size_t(b0) * S;
        float* const ffn_inj = c.inj.as<float>() + std::size_t(b0) * HC;
        bool norm_done = false;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        if (abl_chain_r() && pg_hc_f16_path(w.hc_ffn, ffn_inj) && k::hc_inject_norm_supported(D, abl_chain_r(), w.hc_ffn.norm)) {
            unsigned* hst = rb_f16_counters(p.rb);
            if (o16) k::hc_inject_norm_h(xb, reinterpret_cast<const std::uint16_t*>(mixer_out), injp, abl_chain_r(), w.hc_ffn.norm, p.xbf.as<std::uint16_t>(), p.hc_inv.as<float>(), Tb, D, eps(), hst, stream_);
            else k::hc_inject_norm(xb, mixer_out, injp, abl_chain_r(), w.hc_ffn.norm, p.xbf.as<std::uint16_t>(), p.hc_inv.as<float>(), Tb, D, eps(), hst, stream_);
            norm_done = true;
        } else if (o16) {
            k::hc_inject_abl_h(xb, reinterpret_cast<const std::uint16_t*>(mixer_out), injp, abl_chain_r(), Tb, D, rb_f16_counters(p.rb), stream_);
        } else {
            inject(xb, mixer_out, injp, Tb);
        }
#elif defined(__HIP_PLATFORM_AMD__)
        if (hip_inject_norm_ok(abl_r_.data() ? abl_r_.as<float>() : nullptr, w.hc_ffn.norm, D)) {
            k::hc_inject_norm_bf16(xb, mixer_out, injp, abl_r_.data() ? abl_r_.as<float>() : nullptr, w.hc_ffn.norm, p.xbf.as<std::uint16_t>(), p.hc_inv.as<float>(), Tb, D, eps(), stream_);
            norm_done = true;
        } else {
            inject(xb, mixer_out, injp, Tb);
        }
#else
        inject(xb, mixer_out, injp, Tb);
#endif
        pg_hc_pre(w.hc_ffn, xb, Tb, c.h.as<float>() + std::size_t(b0) * D, ffn_inj, norm_done);
        if (prog) {
            const int sb = b0 / p.cb;
            if (lane_main && sab("lane_slow_main")) k::spin_ns(6000000ULL, stream_);
            chunk_router(w, b0, b0 + Tb, c.sb_ev[static_cast<std::size_t>(sb)], true, true);
            c.nsb = sb + 1;
        } else if (b0 == 0 && c.lb_total() > 0 && C > Tb) {
            chunk_router(w, 0, Tb, c.ids0_ev);
            c.c0 = Tb;
        }
    };
    struct Held {
        int b0 = 0, Tb = 0;
        const float* sum = nullptr;
        const float* inj = nullptr;
        cudaEvent_t ev = nullptr;
        bool valid = false;
    } held;
    auto land_held = [&] {
        if (!held.valid) return;
        cuda_ok(cudaStreamWaitEvent(stream_, held.ev, 0), "tp: wait for a mixer exchange");
        stage_b(held.b0, held.Tb, false, held.sum, held.inj, false);
        held.valid = false;
    };
    for (int b0 = 0; b0 < C; b0 += p.cb) {
        const int Tb = std::min(p.cb, C - b0);
        float* xb = x + std::size_t(b0) * S;
        const int pb = pos0 + b0;
        struct LaneSub {
            Engine& e;
            bool on;
            LaneSub(Engine& en, bool o) : e(en), on(o) {
                if (on) e.lane_swap();
            }
            ~LaneSub() {
                if (on && e.lane_->swapped) e.lane_swap();
            }
        } lane_sub(*this, lanes && ((b0 / p.cb) & 1) != 0);
        bool attn_norm_done = false;
        if (tp_defer && tp_pending()) {
            tp_moe_apply(b0 / p.cb, b0, Tb);
        } else if (pend_in) {
            const float* y_in = c.moe_out.as<float>() + std::size_t(b0) * D;
            const float* j_in = c.inj.as<float>() + std::size_t(b0) * HC;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
            if (!w.has_ple && abl_chain_r() && pg_hc_f16_path(w.hc_attn, p.inj.as<float>()) && k::hc_inject_norm_supported(D, abl_chain_r(), w.hc_attn.norm)
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
                && (!loop_adapter_ || cur_pass_ == 0)
#endif
            ) {
                k::hc_inject_norm(xb, y_in, j_in, abl_chain_r(), w.hc_attn.norm, p.xbf.as<std::uint16_t>(), p.hc_inv.as<float>(), Tb, D, eps(), rb_f16_counters(p.rb), stream_);
                attn_norm_done = true;
            } else
#elif defined(__HIP_PLATFORM_AMD__)
            if (!w.has_ple && hip_inject_norm_ok(abl_r_.data() ? abl_r_.as<float>() : nullptr, w.hc_attn.norm, D)) {
                k::hc_inject_norm_bf16(xb, y_in, j_in, abl_r_.data() ? abl_r_.as<float>() : nullptr, w.hc_attn.norm, p.xbf.as<std::uint16_t>(), p.hc_inv.as<float>(), Tb, D, eps(), stream_);
                attn_norm_done = true;
            } else
#endif
            {
                inject(xb, y_in, j_in, Tb);
            }
        }
        if (w.has_ple && !sab("no_ple")) {
            const auto t_ple = std::chrono::steady_clock::now();
            if (!(rows_on && ple_rows(w, st, xb, Tb, pb))) {
                if (rows_on) {
                    static std::atomic<unsigned> warned{0};
                    const unsigned bit = 1u << (tp_rank_ & 7);
                    if (!(warned.fetch_or(bit) & bit))
                        std::fprintf(stderr, "flash_next: WARNING: the PLE layer (layer %d) takes the slices of 8 (ple_rows refused T=%d rows at sub-batch %d: scratch or host buffers too small) -- slow path, rank %d\n", i, Tb, p.cb, tp_rank_);
                }
                for (int s0 = 0; s0 < Tb; s0 += kT) ple(w, st, xb + std::size_t(s0) * S, std::min(kT, Tb - s0), pb + s0);
            }
            c.st.ms_ple += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple).count();
        }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_ && cur_pass_ >= 1) {
            loop_adapter_->apply_cross_pass_mixer(i, cur_pass_, cur_total_passes_, xb, Tb, stream_);
        }
#endif
        const bool odd = tp_pipe && ((b0 / p.cb) & 1) != 0;
        float* const injp = odd ? p.inj2.as<float>() : p.inj.as<float>();
        float* const mixp = odd ? p.mix_out2.as<float>() : p.mix_out.as<float>();
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        const bool conv_in = hc_combine_mode() == 2 && !w.qsa && pg_h16(w) && pg_hc_f16_path(w.hc_attn, injp);
        pg_hc_pre(w.hc_attn, xb, Tb, p.mixed.as<float>(), injp, attn_norm_done, conv_in);
        p.out16 = false;
        p.mix_conv = conv_in;
#else
        pg_hc_pre(w.hc_attn, xb, Tb, p.mixed.as<float>(), injp, attn_norm_done);
#endif
        if (w.qsa) pg_qsa(w, st, p.mixed.as<float>(), Tb, pb, mixp);
        else pg_gdn(w, st, p.mixed.as<float>(), Tb, mixp);
        const float* mixer_out = mixp;
        bool o16 = false;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        o16 = p.out16;
#endif
        if (tp_world_ > 1 && (!w.qsa || attn_sh)) {
            if (tp_pipe) {
                float* const sum = o16 ? (odd ? p.tp_sum2.as<float>() : p.tp_sum.as<float>()) : mixp;
                const cudaEvent_t ev = tp_mix_issue(o16, mixp, sum, std::size_t(Tb) * D);
                land_held();
                held = {b0, Tb, sum, injp, ev, true};
                continue;
            }
            if (tp_defer && !sab("tp_mix_on_compute")) {
                float* const sum = o16 ? p.tp_sum.as<float>() : mixp;
                const cudaEvent_t ev = tp_mix_issue(o16, mixp, sum, std::size_t(Tb) * D);
                cuda_ok(cudaStreamWaitEvent(stream_, ev, 0), "tp: wait for the mixer exchange");
                mixer_out = sum;
                o16 = false;
            } else if (o16) {
                tp_exchange_h16(reinterpret_cast<const std::uint16_t*>(mixp), p.tp_sum.as<float>(), std::size_t(Tb) * D);
                mixer_out = p.tp_sum.as<float>();
                o16 = false;
            } else {
                tp_exchange_bulk(mixp, std::size_t(Tb) * D);
            }
        }
        stage_b(b0, Tb, o16, mixer_out, injp, lanes && !lane_sub.on);
    }
    land_held();
    lane_run.finish();
    if (prog) c.c0 = C;
    probe(i, 0, x, std::size_t(S) * sizeof(float), C);
    probe(i, 1, c.h.data(), std::size_t(D) * sizeof(float), C);
    p.wc_n = 0;
    moe_chunk(w, C);
    probe(i, 2, c.q8.data(), std::size_t(D / 32) * 36, C);
    probe(i, 3, c.ids.data(), std::size_t(cfg_.K) * sizeof(std::int32_t), C);
    probe(i, 4, c.rw.data(), std::size_t(cfg_.K) * sizeof(float), C);
    probe(i, 5, c.rows.data(), std::size_t(D) * sizeof(float), C * cfg_.K);
    probe(i, 6, c.shared.data(), std::size_t(D) * (c.sh_fp16 ? sizeof(std::uint16_t) : sizeof(float)), C);
    probe(i, 7, c.moe_out.data(), std::size_t(D) * sizeof(float), C);
    if (tp_world_ > 1) {
        tp_moe_issue(C, tp_defer);
    } else {
        static const bool defer_inj = [] {
            const char* e = std::getenv("STARLIGHT_FN_INJ_DEFER");
            return !(e && e[0] == '0');
        }();
        if (defer_inj && i + 1 < cfg_.L && !probe_enabled() && poison_byte() < 0) {
            c.pend_inj = true;
        } else {
            inject(x, c.moe_out.as<float>(), c.inj.as<float>(), C);
        }
    }
    probe(i, 8, x, std::size_t(S) * sizeof(float), C);
    c.st.layer_calls += 1;
}

void Engine::poison_chunk_scratch(unsigned char byte, bool with_x) {
    auto& c = *ck_;
    if (tp_world_ > 1) tp_moe_flush();
    cuda_ok(cudaStreamSynchronize(stream_), "poison: sync");
    cuda_ok(cudaStreamSynchronize(c.cs), "poison: sync copy stream");
    auto fill = [&](const DeviceBuffer& b) {
        if (b.data() && b.size()) cuda_ok(cudaMemsetAsync(b.data(), byte, b.size(), stream_), "poison");
    };
    const auto ptrs = c.scratch_ptrs();
    for (std::size_t i = with_x ? 0 : 1; i < ptrs.size(); ++i) fill(*ptrs[i]);
    fill(c.ring);
    fill(c.lb);
    fill(c.lb2);
    fill(c.grp_ptr);
    fill(c.grp_start);
    fill(c.ngs);
    fill(c.tasks);
    if (pg_)
        for (const auto& b : pg_buffers(*pg_, 1, 1)) fill(*b.first);
    if (lane_)
        for (const DeviceBuffer* b : lane_buffers(lane_->spare)) fill(*b);
    cuda_ok(cudaStreamSynchronize(stream_), "poison: sync after");
    if (c.ids_h.p) std::memset(c.ids_h.p, byte, c.ids_h.n * sizeof(std::int32_t));
}


#if defined(STARLIGHT_FN_PG_CORE)
void Engine::prestage_layer(int next, int C) {
    auto& c = *ck_;
    if (c.pre_slots <= 0 || next >= le_ || c.pre_n > 0 || !c.spec_list.empty()) return;
    const auto it = layers_.find(next);
    if (it == layers_.end()) return;
    sync_tier_expert_pin(next);
    const LayerWeights& wn = *it->second;
    const std::uint8_t* tier = tier_expert_base(next);
    const bool pin_planned = pin_ && pin_->planned(next);
    if (!expert_host_dma_direct(wn, zc_, pin_planned, tier)) return;
    const auto& L = wn.expert_layout;
    const int NE = cfg_.NE;
    if (L.bytes > c.slot || wn.index != next) return;
    const std::size_t gate_b = wn.gate_exps->nbytes / NE, up_b = wn.up_exps->nbytes / NE, down_b = wn.down_exps->nbytes / NE;
    if (gate_b != L.up_off || up_b != L.down_off - L.up_off || gate_b + up_b + down_b != L.bytes) return;
    ExpertCache* xc = (!xc_of_layer_.empty() && L.bytes <= xc_of_layer_[static_cast<std::size_t>(next)]->slot_bytes && xc_of_layer_[static_cast<std::size_t>(next)]->n_slots > 0)
                          ? xc_of_layer_[static_cast<std::size_t>(next)]
                          : nullptr;
    c.order.clear();
    for (int e = 0; e < NE; ++e) {
        if (tp_world_ > 1 && !tp_owns(next, e)) continue;
        if (xc) {
            const auto f = xc->where.find((static_cast<std::uint32_t>(next) << 16) | static_cast<std::uint32_t>(e));
            if (f != xc->where.end() && !xc->is_pending(f->second)) continue;
        }
        c.order.push_back(e);
    }
    const int want = std::min<int>(std::min<int>(c.pre_slots, std::max(C, 16)), static_cast<int>(c.order.size()));
    if (want <= 0) return;
    const float* const h = c.hist.data() + std::size_t(next) * std::size_t(NE);
    std::partial_sort(c.order.begin(), c.order.begin() + want, c.order.end(), [&](int a, int b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    const int buf = next & 1;
    std::uint8_t* const base = c.pre[buf].as<std::uint8_t>();
    cuda_ok(cudaStreamWaitEvent(c.cs, c.pre_free_ev[buf], 0), "pre buffer reuse wait");
    for (int j = 0; j < want; ++j) {
        const int e = c.order[static_cast<std::size_t>(j)];
        std::uint8_t* const d = base + std::size_t(j) * c.slot;
        const ExpSrc xs = exp_src(wn, e, gate_b, up_b, down_b, tier);
        if (xs.rec) {
            cuda_ok(cudaMemcpyAsync(d, xs.rec, L.bytes, cudaMemcpyHostToDevice, c.cs), "prestage DMA (K15 record)");
        } else {
            cuda_ok(cudaMemcpyAsync(d, xs.g, gate_b, cudaMemcpyHostToDevice, c.cs), "prestage DMA (gate)");
            cuda_ok(cudaMemcpyAsync(d + L.up_off, xs.u, up_b, cudaMemcpyHostToDevice, c.cs), "prestage DMA (up)");
            cuda_ok(cudaMemcpyAsync(d + L.down_off, xs.d, down_b, cudaMemcpyHostToDevice, c.cs), "prestage DMA (down)");
        }
        c.spec_slot[static_cast<std::size_t>(e)] = c.lb_total() + j;
        c.spec_list.push_back(e);
    }
    cuda_ok(cudaEventRecord(c.pre_done_ev, c.cs), "prestage done");
    c.pre_layer = next;
    c.pre_n = want;
    c.pre_buf = buf;
}
#else
void Engine::prestage_layer(int, int) {}
#endif
#else
void Engine::enable_prefill_gemm(int, bool) {}
std::vector<std::pair<DeviceBuffer*, std::size_t>> Engine::pg_buffers(PG&, int, int) const { return {}; }
std::vector<DeviceBuffer*> Engine::lane_buffers(PG&) const { return {}; }
std::vector<std::pair<DeviceBuffer*, std::size_t>> Engine::lane_pg_buffers(int) { return {}; }
void Engine::lane_swap() {}
void Engine::lane_wait(int) {}
void Engine::lane_done(int) {}
void Engine::layer_chunk_gemm(int, int, int) {}
void Engine::poison_chunk_scratch(unsigned char, bool) {}
void Engine::prestage_layer(int, int) {}
void Engine::pg_gemm_q(const QMat&, const std::uint16_t*, float*, int, float) { fail("pg_gemm_q: this build has no prefill GEMM (STARLIGHT_FN_PREFILL_GEMM)"); }
void Engine::pg_gemm_b(const BMat&, const std::uint16_t*, float*, int, float) { fail("pg_gemm_b: this build has no prefill GEMM (STARLIGHT_FN_PREFILL_GEMM)"); }
#endif

static std::array<std::size_t, 14> chunk_scratch_sizes(const Config& cfg, int cap) {
    const std::size_t C = std::size_t(cap), entries = C * std::size_t(cfg.K);
    const std::size_t D = std::size_t(cfg.D), S = std::size_t(cfg.stream_elems()), HC = std::size_t(cfg.HC), NE = std::size_t(cfg.NE);
    return {C * S * sizeof(float),
            C * D * sizeof(float),
            C * HC * sizeof(float),
            C * D * sizeof(float),
            C * NE * sizeof(float),
            entries * sizeof(std::int32_t),
            entries * sizeof(float),
            C * (D / 32) * 36,
            entries * D * sizeof(float),
            C * D * sizeof(float),
            C * sizeof(float),
            entries * sizeof(std::int32_t),
            entries * sizeof(std::int32_t),
            bk::native_expert_scratch_bytes(std::int64_t(entries), cfg.FF)};
}

std::size_t Engine::enable_chunk_prefill(int max_chunk_tokens, int ring_experts, int loan_max_tokens, bool lend_all) {
    ck_.reset();
    tp_chunk_ok_ = false;
    if (tp_world_ > 1) {
        const char* e = std::getenv("STARLIGHT_FN_TP_CHUNK");
        if (e && e[0] == '0') {
            if (max_chunk_tokens >= kT && tp_rank_ == 0) std::fprintf(stderr, "flash_next: tensor split: chunked prefill off (STARLIGHT_FN_TP_CHUNK=0): a prompt runs through the decode windows of %d tokens\n", kT);
            return 0;
        }
    }
    if (max_chunk_tokens < kT) return 0;
    if (layers_.size() != static_cast<std::size_t>(le_ - lb_)) fail("enable_chunk_prefill: call preload_dense() first");
    if (ring_experts < 1) ring_experts = 1;
    const int D = cfg_.D, S = cfg_.stream_elems(), K = cfg_.K, NE = cfg_.NE, FF = cfg_.FF, HC = cfg_.HC;
    std::size_t slot = 0;
    for (const auto& kv : layers_) slot = std::max(slot, round_up(kv.second->expert_layout.bytes, kAlign));
    const int loan_cap = loan_max_tokens >= 2 * kT ? (loan_max_tokens / kT) * kT : 0;
    for (int cap = (max_chunk_tokens / kT) * kT; cap >= kT; cap = cap > kT ? std::max(kT, (cap / 2) / kT * kT) : 0) {
        auto c = std::make_unique<Chunk>();
        std::size_t bytes = 0;
        try {
            auto dev = [&](DeviceBuffer& b, std::size_t n) {
                b = DeviceBuffer(n);
                bytes += n;
            };
            const std::size_t entries = std::size_t(std::max(cap, loan_cap)) * K;
            if (!lend_all) {
                const auto sz = chunk_scratch_sizes(cfg_, cap);
                const auto ptrs = c->scratch_ptrs();
                for (std::size_t i = 0; i < ptrs.size(); ++i) dev(*ptrs[i], sz[i]);
            }
            dev(c->grp_ptr, std::size_t(NE + 1) * sizeof(unsigned long long));
            dev(c->grp_start, std::size_t(2 * NE + 2) * sizeof(std::int32_t));
            dev(c->ngs, std::size_t(NE + 1) * sizeof(std::int32_t));
            dev(c->tasks, std::size_t(2) * (std::size_t(NE) + entries / 64 + 64) * sizeof(std::int32_t));
            if (!lend_all) dev(c->ring, std::size_t(2) * ring_experts * slot);
            c->n_stage = 32;
            c->stage = PinnedArray<std::uint8_t>(std::size_t(c->n_stage) * slot);
            c->ids_h = PinnedArray<std::int32_t>(entries);
            c->ent_tok_h = PinnedArray<std::int32_t>(entries);
            c->ent_dst_h = PinnedArray<std::int32_t>(entries);
            c->gs_h = PinnedArray<std::int32_t>(std::size_t(2 * NE + 2));
            c->ngs_h = PinnedArray<std::int32_t>(std::size_t(NE + 1));
            c->tk_h = PinnedArray<std::int32_t>(std::size_t(2) * (std::size_t(NE) + entries / 64 + 64));
            c->grp_ptr_h = PinnedArray<unsigned long long>(std::size_t(NE + 1));
        } catch (const std::exception& e) {
            if (std::string(e.what()).find("out of memory") == std::string::npos) throw;
            cudaGetLastError();
            std::fprintf(stderr, "flash_next: chunked prefill of %d tokens does not fit (%s); trying a smaller chunk\n", cap, e.what());
            continue;
        }
        c->lend_all = lend_all;
        c->cap = c->base_cap = lend_all ? 0 : cap;
        c->loan_max = std::max(cap, loan_cap);
        c->ring_slots = ring_experts;
        c->slot = slot;
        {
            int want = lend_all ? 0 : (opt_.lanes > 1 && tp_world_ == 2 ? 64 : 192);
            if (const char* s = std::getenv("STARLIGHT_FN_SPEC_SLOTS")) want = lend_all ? 0 : std::max(0, std::atoi(s));
            while (want > 0) {
                try {
                    c->lb = DeviceBuffer(std::size_t(want) * slot);
                    bytes += std::size_t(want) * slot;
                    c->lb_slots = want;
                    break;
                } catch (const std::exception& ex) {
                    if (std::string(ex.what()).find("out of memory") == std::string::npos) throw;
                    cudaGetLastError();
                    want /= 2;
                }
            }
            for (cudaEvent_t* ev : {&c->ids0_ev, &c->lb_free_ev, &c->spec_done_ev, &c->rk_ev, &c->pre_free_ev[0], &c->pre_free_ev[1], &c->pre_done_ev}) cuda_ok(cudaEventCreateWithFlags(ev, FN_HOST_EVENT_FLAGS()), "chunk spec event");
            c->hist.assign(std::size_t(cfg_.L) * std::size_t(NE), 0.f);
            for (auto& ev : c->sb_ev) cuda_ok(cudaEventCreateWithFlags(&ev, FN_HOST_EVENT_FLAGS()), "chunk sub-batch event");
            if (const char* e = std::getenv("STARLIGHT_FN_SPEC_PROG")) c->prog = e[0] != '0';
            if (const char* e = std::getenv("STARLIGHT_FN_READY_FIRST")) c->ready_first = e[0] != '0';
            c->spec_slot.assign(std::size_t(NE), -1);
            c->g_dst.assign(std::size_t(NE), nullptr);
        }
        c->device_bytes = bytes;
        cuda_ok(cudaStreamCreateWithFlags(&c->cs, cudaStreamNonBlocking), "chunk copy stream");
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
        {
            int lo = 0, hi = 0;
            cuda_ok(cudaDeviceGetStreamPriorityRange(&lo, &hi), "stream priority range");
            cuda_ok(cudaStreamCreateWithPriority(&c->pub, cudaStreamNonBlocking, hi), "chunk publish stream");
            cuda_ok(cudaEventCreateWithFlags(&c->pub_in_ev, cudaEventDisableTiming), "chunk publish event");
        }
#endif
        for (int i = 0; i < 2; ++i) {
            cuda_ok(cudaEventCreateWithFlags(&c->copy_done[i], cudaEventDisableTiming), "chunk event");
            cuda_ok(cudaEventCreateWithFlags(&c->compute_done[i], cudaEventDisableTiming), "chunk event");
        }
#if defined(STARLIGHT_FN_CUDA_RING)
        cuda_ok(cudaEventCreateWithFlags(&c->tbl_ev, cudaEventDisableTiming), "chunk table event");
#endif
        c->stage_ev.assign(std::size_t(c->n_stage), nullptr);
        for (auto& e : c->stage_ev) cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "chunk stage event");
        c->stage_used.assign(std::size_t(c->n_stage), 0);
        c->cnt.assign(std::size_t(NE), 0);
        c->fillp.assign(std::size_t(NE), 0);
        c->g_exp.assign(std::size_t(NE), 0);
        c->g_first.assign(std::size_t(NE) + 1, 0);
        c->g_kind.assign(std::size_t(NE), 2);
        c->order.reserve(std::size_t(NE));
        if (const char* f = std::getenv("STARLIGHT_FN_CHUNK_FILL")) c->fill = !(f[0] == '0');
#if defined(STARLIGHT_FN_MOE_WMMA)
        if (const char* w = std::getenv("STARLIGHT_FN_MOE_WMMA")) c->wmma = w[0] != '0';
        if (const char* w = std::getenv("STARLIGHT_FN_MOE_TPT")) c->tpt = std::max(0, std::atoi(w));
        std::fprintf(stderr, "flash_next: chunk experts on %s\n", c->wmma ? "gfx12 fp16 WMMA (gate/up IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS, down IQ4_NL/Q2_0; other layers on the dp4a kernels)" : "the dp4a kernels");
        if (c->wmma && moe_wmma_supported(144, 144, cfg_.D, cfg_.FF))
            std::fprintf(stderr, "flash_next: chunk experts: TQ2_T (Gyro) gate/up and down on the tensor cores (STARLIGHT_FN_MMA_TQ=0 = the dp4a kernels)\n");
        std::fprintf(stderr, "flash_next: prefill attention on %s\n",
                     attn_wmma_ && kv_dtype_ == k::kKvF32 ? "the gfx12 WMMA flash kernel (f32 KV cache)" : attn_wmma_ && kv_dtype_ == k::kKvQ4 ? "the gfx12 WMMA flash kernel (q4 KV cache, dequantised in the tile loader)" : "the split-KV kernels, slices of 8 rows");
        if (qsa_index_ && sel_wmma_ && kv_dtype_ == k::kKvQ4)
            std::fprintf(stderr, "flash_next: prefill gathered attention (rows past the indexer bound) on the %s (STARLIGHT_FN_SEL_ROW=%d; 0 = the union-tile kernel)\n", sel_row_ ? "per-row WMMA kernel" : "union-tile WMMA kernel", sel_row_ ? 1 : 0);
#elif defined(STARLIGHT_FN_CUDA_MMA)
        if (const char* w = std::getenv("STARLIGHT_FN_MOE_WMMA")) c->wmma = w[0] != '0';
        if (const char* w = std::getenv("STARLIGHT_FN_MOE_TPT")) c->tpt = std::max(0, std::atoi(w));
        std::fprintf(stderr, "flash_next: chunk experts on %s\n", c->wmma ? "sm_80+ fp16 tensor cores (mma.sync; gate/up IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS, down IQ4_NL/Q2_0; other layers on the dp4a kernels)" : "the dp4a kernels");
        if (c->wmma && moe_wmma_supported(144, 144, cfg_.D, cfg_.FF))
            std::fprintf(stderr, "flash_next: chunk experts: TQ2_T (Gyro) gate/up and down on the tensor cores (STARLIGHT_FN_MMA_TQ=0 = the dp4a kernels)\n");
        if (c->wmma && moe_wmma_supported(29, 20, cfg_.D, cfg_.FF))
            std::fprintf(stderr, "flash_next: chunk experts: IQ1_M gate/up (layer 37) on the tensor cores too (STARLIGHT_FN_MMA_IQ1M=1)\n");
        c->i8dn = true;
        if (const char* w = std::getenv("STARLIGHT_FN_MMA_I8DN")) c->i8dn = w[0] != '0';
        if (c->wmma && moe_wmma_f16acc_fl() > 0)
            std::fprintf(stderr, "flash_next: chunk experts: fp16 accumulation in the MMAs, flushed into f32 every %d x 32 k (STARLIGHT_FN_MMA_F16ACC=%d)\n", moe_wmma_f16acc_fl(), moe_wmma_f16acc_fl());
        if (c->wmma && c->i8dn)
            std::fprintf(stderr, "flash_next: chunk experts: down projection (IQ4_NL / Q2_0) on the s8 tensor cores, H quantised to int8 per 32 (STARLIGHT_FN_MMA_I8DN=1)\n");
        c->rows16 = true;
        if (const char* w = std::getenv("STARLIGHT_FN_ROWS16")) c->rows16 = w[0] != '0';
        if (const char* w = std::getenv("STARLIGHT_FN_COMBINE_V")) c->combine_v = w[0] != '0';
        if (c->wmma && c->i8dn && c->rows16)
            std::fprintf(stderr, "flash_next: chunk experts: routed rows stored as fp16 (cvt.rn.satfinite) and combined from fp16 (STARLIGHT_FN_ROWS16=1)\n");
#if defined(STARLIGHT_FN_CUDA_FLASH)
        std::fprintf(stderr, "flash_next: prefill attention on %s\n",
                     attn_wmma_ && kv_dtype_ == k::kKvQ4 ? "the sm_80+ tensor-core flash kernel (mma.sync, q4 KV cache dequantised in the tile loader)" : "the split-KV kernels, slices of 8 rows");
#endif
#endif
        c->g_ptr.assign(std::size_t(NE), nullptr);
        c->batches.reserve(std::size_t(NE) + 1);
        c->st.capacity = cap;
        c->st.ring_experts = ring_experts;
        if (lend_all)
            std::fprintf(stderr, "flash_next: chunked prefill: no permanent scratch -- the chunk buffers, the expert ring (2 x %d x %.2f MiB), the layer buffer and the batched-GEMM scratch are lent from the expert cache for each prompt of 16+ tokens (%.0f MiB permanent: launch tables), %d pinned staging slots\n", ring_experts,
                         double(slot) / 1048576.0, double(bytes) / 1048576.0, c->n_stage);
        else
        std::fprintf(stderr, "flash_next: chunked prefill: %d tokens/chunk, expert ring 2 x %d x %.2f MiB, %.0f MiB device (activations+scratch %.0f, ring %.0f, speculative layer buffer %d x %.2f MiB), %d pinned staging slots\n", cap, ring_experts,
                     double(slot) / 1048576.0, double(bytes) / 1048576.0, double(bytes - c->ring.size() - c->lb.size()) / 1048576.0, double(c->ring.size()) / 1048576.0, c->lb_slots, double(slot) / 1048576.0, c->n_stage);
        const int pg_cap = std::max(cap, loan_cap);
        ck_ = std::move(c);
        probe_alloc(pg_cap);
        enable_prefill_gemm(pg_cap, lend_all);
        tp_chunk_ok_ = tp_world_ > 1 && pg_ != nullptr;
        std::size_t other = 0;
        if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); other = peer_->enable_chunk_prefill(max_chunk_tokens, ring_experts, loan_max_tokens, lend_all); }
        if (tp_world_ > 1 && tp_rank_ == 0 && !tp_chunk_ready()) {
            std::fprintf(stderr, "flash_next: tensor split: chunked prefill needs the batched-GEMM path on both ranks (STARLIGHT_FN_PREFILL_GEMM=0 or an allocation refused it): a prompt runs through the decode windows of %d tokens\n", kT);
            ck_.reset();
            tp_chunk_ok_ = false;
            if (peer_) { DevScope ds(peer_->opt_.device); peer_->ck_.reset(); peer_->tp_chunk_ok_ = false; }
            return 0;
        }
        if (tp_world_ > 1 && tp_rank_ == 0) std::fprintf(stderr, "flash_next: tensor split: prefill chunks run on BOTH ranks (each layer's gated-delta-net heads and routed experts split, two exchanges per layer per sub-batch/chunk)\n");
        return bytes + other;
    }
    std::fprintf(stderr, "flash_next: chunked prefill disabled (not even %d tokens fit)\n", kT);
    return 0;
}

int Engine::chunk_capacity() const { return ck_ ? ck_->cap : 0; }

bool Engine::loan_carve(int C) {
    auto& c = *ck_;
    {
        std::string why;
        if (!loanguard::resolve_kib(std::getenv("STARLIGHT_FN_LOAN_GUARD"), std::getenv("STARLIGHT_FN_LOAN_GUARD_UNSAFE_OFF"), &loan_guard_bytes_, &why)) fail(why);
        if (loan_guard_bytes_ < (loanguard::kMinGuardKib << 10)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "flash_next: *** THE LOAN GUARD IS %s (STARLIGHT_FN_LOAN_GUARD_UNSAFE_OFF acknowledged): a stray write can take a chip off the bus and the machine needs a restart; never a product setting ***\n",
                             loan_guard_bytes_ == 0 ? "OFF" : "UNDER ITS MINIMUM");
            }
        }
        if (!loan_zones_.empty()) loan_zones_check("loan reset");
        loan_zones_.clear();
    }
    const auto sz = chunk_scratch_sizes(cfg_, C);
    std::vector<std::size_t> want(sz.begin(), sz.end());
    const bool with_xr = xr_wanted_ && peer_ && C < plan_n_;
    const std::size_t xr_at = want.size();
    if (with_xr) want.push_back(std::size_t(C) * std::size_t(cfg_.stream_elems()) * sizeof(float));
    std::size_t ring_at = want.size(), pg_at = want.size();
    std::vector<std::pair<DeviceBuffer*, std::size_t>> pgb;
    int pg_cb = 0;
    if (c.lend_all) {
        ring_at = want.size();
        want.push_back(std::size_t(2) * std::size_t(c.ring_slots) * c.slot);
        if (pg_) {
            pg_cb = std::min(pg_->cb_cfg, (C + kT - 1) / kT * kT);
            if (kvt_car_retired_ && car_on_ && pg_cb > 512) pg_cb = 512;
            pgb = pg_buffers(*pg_, pg_cb, C);
            pg_at = want.size();
            for (const auto& b : pgb) want.push_back(b.second);
        }
    }
    std::vector<std::string> wname;
    {
        static const char* const kNames[14] = {"x", "h", "inj", "moe_out", "logits", "ids", "rw", "q8", "rows", "shared", "sgl", "ent_dst", "ent_tok", "exp_scratch"};
        for (std::size_t i = 0; i < want.size(); ++i)
            wname.push_back(i < 14 ? std::string(kNames[i])
                            : i == ring_at ? std::string("ring")
                            : i == xr_at   ? std::string("xr")
                            : i >= pg_at   ? "pg[" + std::to_string(i - pg_at) + "]"
                                           : "want[" + std::to_string(i) + "]");
    }
    std::vector<int> order(want.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return want[std::size_t(a)] != want[std::size_t(b)] ? want[std::size_t(a)] > want[std::size_t(b)] : a < b; });
    std::vector<int> before;
    for (const auto& pool : xcs_) before.push_back(pool->lent);
    std::vector<std::uint8_t*> at(want.size(), nullptr);
    bool ok = true;
    for (const int i : order) {
        const std::size_t need = loanguard::carve_bytes(want[std::size_t(i)], loan_guard_bytes_, kAlign);
        ExpertCache* best = nullptr;
        std::size_t best_free = 0;
        for (const auto& pool : xcs_) {
            const std::size_t fr = loanguard::room_slots(pool->n_avail(), pool->slot_bytes, loan_guard_bytes_ > 0) * pool->slot_bytes;
            if (fr > best_free) {
                best = pool.get();
                best_free = fr;
            }
        }
        if (!best || need > best_free) {
            ok = false;
            break;
        }
        const int m = static_cast<int>((need + best->slot_bytes - 1) / best->slot_bytes);
        const int lo = best->n_primary - best->lent - m;
        if (loan_shadow_on()) best->shadow_save(lo, m, c.cs);
        at[std::size_t(i)] = best->addr(best->lend(m));
    }
    if (!ok) {
        for (std::size_t k = 0; k < xcs_.size(); ++k) xcs_[k]->loan_rollback(before[k], c.cs);
        return false;
    }
    std::vector<std::pair<DeviceBuffer*, std::size_t>> lane_req;
    std::vector<std::uint8_t*> lane_at;
    if (lane_ && !lane_->own && c.lend_all && pg_ && pg_cb > 0) {
        lane_req = lane_pg_buffers(pg_cb);
        std::vector<int> mark;
        for (const auto& pool : xcs_) mark.push_back(pool->lent);
        bool got = !lane_req.empty();
        for (const auto& b : lane_req) {
            const std::size_t need = loanguard::carve_bytes(b.second, loan_guard_bytes_, kAlign);
            ExpertCache* best = nullptr;
            std::size_t best_free = 0;
            for (const auto& pool : xcs_) {
                const int keep = (kvt_car_retired_ && car_on_) ? (pool->n_primary / 2) : 0;
                const int avail = std::max(0, pool->n_avail() - keep);
                const std::size_t fr = loanguard::room_slots(avail, pool->slot_bytes, loan_guard_bytes_ > 0) * pool->slot_bytes;
                if (fr > best_free) {
                    best = pool.get();
                    best_free = fr;
                }
            }
            if (!best || need > best_free) {
                got = false;
                break;
            }
            const int m = static_cast<int>((need + best->slot_bytes - 1) / best->slot_bytes);
            const int lo = best->n_primary - best->lent - m;
            if (loan_shadow_on()) best->shadow_save(lo, m, c.cs);
            lane_at.push_back(best->addr(best->lend(m)));
        }
        if (!got) {
            for (std::size_t k = 0; k < xcs_.size(); ++k) xcs_[k]->loan_rollback(mark[k], c.cs);
            lane_req.clear();
            lane_at.clear();
        }
    }
    c.lb2 = DeviceBuffer();
    c.lb2_slots = 0;
    if ((c.prog || c.lend_all) && pg_) {
        int want_slots = c.lend_all ? 384 : 192;
        if (const char* e = std::getenv("STARLIGHT_FN_SPEC_LOAN")) want_slots = std::max(0, std::atoi(e));
        for (; want_slots >= 16; want_slots = want_slots > 16 ? std::max(16, want_slots / 2) : 0) {
            const std::size_t need = std::size_t(want_slots) * c.slot;
            ExpertCache* best = nullptr;
            std::size_t best_free = 0;
            for (const auto& pool : xcs_) {
                const int keep = (kvt_car_retired_ && car_on_) ? (pool->n_primary / 2) : 0;
                const int avail = std::max(0, pool->n_avail() - keep);
                const std::size_t fr = loanguard::room_slots(avail, pool->slot_bytes, loan_guard_bytes_ > 0) * pool->slot_bytes;
                if (fr > best_free) {
                    best = pool.get();
                    best_free = fr;
                }
            }
            const std::size_t carve = need + loan_guard_bytes_;
            if (!best || carve > best_free) continue;
            const int m = static_cast<int>((carve + best->slot_bytes - 1) / best->slot_bytes);
            const int lo = best->n_primary - best->lent - m;
            if (loan_shadow_on()) best->shadow_save(lo, m, c.cs);
            c.lb2 = DeviceBuffer::view(best->addr(best->lend(m)), need);
            c.lb2_slots = want_slots;
            loan_zone_note(c.lb2.as<std::uint8_t>(), need, "lb2");
            break;
        }
    }
#if defined(STARLIGHT_FN_PG_CORE)
    c.pre[0] = DeviceBuffer();
    c.pre[1] = DeviceBuffer();
    c.pre_slots = 0;
    c.pre_layer = -1;
    c.pre_n = 0;
    const bool prestage_src = zc_ || (pin_ && !pin_->by_layer.empty());
    if ((c.prog || c.lend_all) && pg_ && c.lb_total() > 0 && poison_byte() < 0 && prestage_src) {
        int want_pre = 256;
#if defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
        if (tp_world_ == 1) want_pre = 0;
#endif
        if (const char* e = std::getenv("STARLIGHT_FN_PRESTAGE")) want_pre = std::max(0, std::atoi(e));
        int max_rows = 10240;
        if (const char* e = std::getenv("STARLIGHT_FN_PRESTAGE_MAXC")) max_rows = std::max(0, std::atoi(e));
        if (C > max_rows) want_pre = 0;
        std::vector<int> base;
        for (const auto& pool : xcs_) base.push_back(pool->lent);
        for (; want_pre >= 16; want_pre = want_pre > 16 ? std::max(16, want_pre / 2) : 0) {
            const std::size_t need = std::size_t(want_pre) * c.slot;
            bool got = true;
            for (int b = 0; b < 2 && got; ++b) {
                ExpertCache* best = nullptr;
                std::size_t best_free = 0;
                for (const auto& pool : xcs_) {
                    const std::size_t fr = std::size_t(pool->n_avail()) * pool->slot_bytes;
                    if (fr > best_free) {
                        best = pool.get();
                        best_free = fr;
                    }
                }
                const std::size_t carve = need + loan_guard_bytes_;
                if (!best || carve > best_free) {
                    got = false;
                    break;
                }
                const int m = static_cast<int>((carve + best->slot_bytes - 1) / best->slot_bytes);
                const int lo = best->n_primary - best->lent - m;
                if (loan_shadow_on()) best->shadow_save(lo, m, c.cs);
                c.pre[b] = DeviceBuffer::view(best->addr(best->lend(m)), need);
            }
            if (got) {
                c.pre_slots = want_pre;
                loan_zone_note(c.pre[0].as<std::uint8_t>(), need, "pre[0]");
                loan_zone_note(c.pre[1].as<std::uint8_t>(), need, "pre[1]");
                break;
            }
            c.pre[0] = DeviceBuffer();
            c.pre[1] = DeviceBuffer();
            for (std::size_t k = 0; k < xcs_.size(); ++k) xcs_[k]->loan_rollback(base[k], c.cs);
        }
    }
    if (std::getenv("STARLIGHT_FN_PRESTAGE_LOG"))
        std::fprintf(stderr, "flash_next: prestage[rank %d]: %d slots per buffer for a chunk of %d rows (prog %d, lend_all %d, pg %d, lb_total %d, poison %d, source %d: zero-copy %d, pinned layers %d)\n", tp_rank_, c.pre_slots, C, int(c.prog), int(c.lend_all),
                     int(pg_ != nullptr), c.lb_total(), poison_byte(), int(prestage_src), int(zc_), pin_ ? int(pin_->by_layer.size()) : 0);
#endif
    c.held.clear();
    const auto ptrs = c.scratch_ptrs();
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < ptrs.size(); ++i) {
        c.held.push_back(std::move(*ptrs[i]));
        *ptrs[i] = DeviceBuffer::view(at[i], sz[i]);
        bytes += sz[i];
    }
    c.xr = DeviceBuffer();
    if (with_xr) {
        c.xr = DeviceBuffer::view(at[xr_at], want[xr_at]);
        bytes += want[xr_at];
    }
    if (c.lend_all) {
        c.ring = DeviceBuffer::view(at[ring_at], want[ring_at]);
        bytes += want[ring_at];
        if (pg_) {
            for (std::size_t k = 0; k < pgb.size(); ++k) {
                *pgb[k].first = DeviceBuffer::view(at[pg_at + k], pgb[k].second);
                bytes += pgb[k].second;
            }
            pg_->cb = pg_cb;
            pg_->cap = C;
            pg_->wc_n = 0;
            pg_->hcc_n = 0;
        }
        if (lane_ && !lane_->own) {
            for (std::size_t k = 0; k < lane_req.size(); ++k) {
                *lane_req[k].first = DeviceBuffer::view(lane_at[k], lane_req[k].second);
                bytes += lane_req[k].second;
            }
            lane_->spare.cb = lane_req.empty() ? 0 : pg_cb;
        }
    }
    if (loan_guard_bytes_ > 0) {
        for (std::size_t i = 0; i < want.size(); ++i) loan_zone_note(at[i], want[i], wname[i]);
        for (std::size_t k = 0; k < lane_at.size() && k < lane_req.size(); ++k) loan_zone_note(lane_at[k], lane_req[k].second, "lane[" + std::to_string(k) + "]");
        for (std::size_t k = 0; k < xcs_.size(); ++k) {
            ExpertCache& pool = *xcs_[k];
            if (pool.lent <= before[k]) continue;
            const int m = loanguard::front_slots(pool.slot_bytes);
            if (m <= 0) continue;
            if (pool.n_avail() < m) fail("loan_carve: the front strip of pool " + std::to_string(k) + " cannot be placed (" + std::to_string(pool.n_avail()) + " slots left, " + std::to_string(m) + " wanted): a lent buffer would sit on the first byte of a slab with nothing of ours below it");
            const int lo = pool.n_primary - pool.lent - m;
            if (loan_shadow_on()) pool.shadow_save(lo, m, c.cs);
            std::uint8_t* strip = pool.addr(pool.lend(m));
            loan_zone_note(strip, 0, "front_pool" + std::to_string(k), std::size_t(m) * pool.slot_bytes);
        }
        loan_geometry_log();
        loan_zones_arm();
    }
    c.cap = C;
    c.st.capacity = C;
    c.loaned = true;
    c.fair.clear();
    c.st.loan_bytes = bytes + std::size_t(c.lb2_slots) * c.slot + std::size_t(2) * std::size_t(c.pre_slots) * c.slot;
    if (loan_shadow_on()) {
        cuda_ok(cudaStreamSynchronize(c.cs), "loan shadow: save sync");
        std::size_t sb = 0, sr = 0, ss = 0;
        for (const auto& pool : xcs_) {
            sb += pool->shadow_bytes;
            sr += pool->shadow_runs.size();
            ss += pool->shadow_slots.size();
        }
        if (sb) std::fprintf(stderr, "flash_next: prompt loan shadow: saved %.1f MiB in %zu run(s), %zu slot(s) before the prompt\n",
                             double(sb) / 1048576.0, sr, ss);
    }
    return true;
}

namespace {
struct PipeKnobs {
    bool enabled = false;
    int chunk = 0, min_tokens = 8704;
};
const PipeKnobs& pipe_knobs() {
    static const PipeKnobs k = [] {
        PipeKnobs v;
        if (const char* e = std::getenv("STARLIGHT_FN_PP_PIPE")) v.enabled = e[0] != '\0' && e[0] != '0';
        v.chunk = v.enabled ? 6144 : 0;
        if (const char* e = std::getenv("STARLIGHT_FN_PP_PIPE_CHUNK")) v.chunk = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("STARLIGHT_FN_PP_PIPE_MIN")) v.min_tokens = std::max(0, std::atoi(e));
        return v;
    }();
    return k;
}
}

namespace {
[[maybe_unused]] starlight::flash_next::hostpressure::Manager& host_pressure_manager() {
    static starlight::flash_next::hostpressure::Manager m(
        [](starlight::flash_next::hostpressure::Reading* r) { return starlight::flash_next::hostpressure::readings_from_proc(r); },
        starlight::flash_next::hostpressure::LockFns{
            [](void* p, std::size_t n, std::string* e) { return starlight::flash_next::hostprobe::lock_range(p, n, e); },
            [](void* p, std::size_t n, std::string*) { return ::munlock(p, n) == 0; }},
        stderr);
    return m;
}
}
#if defined(STARLIGHT_FN_GFX1100)
#define FN_HOST_PRESSURE_TICK() ((void)host_pressure_manager().tick())
static const bool g_host_pressure_installed = [] {
    auto* m = &host_pressure_manager();
    ::starlight::flash_next::hostpressure::engine_manager() = m;
    if (const char* ra = std::getenv("STARLIGHT_FN_RAM_ASSIGNED_GIB")) {
        char* endp = nullptr;
        const double v = std::strtod(ra, &endp);
        if (endp == ra || *endp != '\0' || v <= 0)
            std::fprintf(stderr, "flash_next: STARLIGHT_FN_RAM_ASSIGNED_GIB=%s is refused (a number of GiB > 0 was expected): no lock ceiling is set, the pre-law arm runs\n", ra);
        else m->set_assignment_gib(v);
    }
    starlight::flash_next::hostpressure::Reading r{};
    if (starlight::flash_next::hostpressure::readings_from_proc(&r)) {
        char assigned[48];
        if (m->assignment_gib() > 0) std::snprintf(assigned, sizeof assigned, "%.2f GiB", m->assignment_gib());
        else std::snprintf(assigned, sizeof assigned, "not named");
        std::fprintf(stderr, "flash_next: host-pressure manager installed (MemAvailable %.2f GiB, PSI some %.2f%%, RAM assigned %s): new locks stop at the measured watermark and at the assignment (locked + %.1f GiB working set <= assigned), held locks shed most-cheaply-first under pressure and re-lock with hysteresis\n",
                     r.mem_available_gib, r.psi_mem_some_avg10, assigned,
                     starlight::flash_next::hostpressure::kAssignedWorkingSetGiB);
    }
    return true;
}();
#else
static const bool g_host_pressure_installed = false;
#define FN_HOST_PRESSURE_TICK() ((void)0)
#endif
int Engine::prefill_begin(int n_tokens, bool allow_pipe) {
    (void)g_host_pressure_installed;
    FN_HOST_PRESSURE_TICK();
    pipe_stop(false);
    pipe_.reset();
    const PipeKnobs& K = pipe_knobs();
    int limit = 0;
    if (peer_ && tp_world_ == 1 && ck_ && ck_->lend_all && K.chunk > 0 && n_tokens >= K.min_tokens) limit = K.chunk;
    plan_limit_ = limit;
    xr_wanted_ = allow_pipe && K.enabled && limit > 0 && !trace_ && !ps_ && !probe_ && poison_byte() < 0;
    int cap = prefill_begin_stage(n_tokens);
    if (peer_) {
        int other = 0;
        { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->plan_limit_ = limit; other = peer_->prefill_begin_stage(n_tokens); }
        cap = std::min(cap, other);
        if (tp_world_ > 1 && ck_ && peer_->ck_ && pg_ && peer_->pg_) {
            const int cb = std::min(pg_->cb, peer_->pg_->cb);
            pg_->cb = cb;
            peer_->pg_->cb = cb;
        }
    }
    bool pipe_ok = xr_wanted_ && peer_ && ck_ && ck_->loaned && ck_->xr.data() && peer_->ck_ && peer_->ck_->loaned && cap >= 2 * kT && cap < n_tokens;
    xr_wanted_ = false;
    plan_limit_ = 0;
    if (peer_) peer_->plan_limit_ = 0;
    if (pipe_ok) pipe_ok = pipe_stage_ensure(std::size_t(cap) * std::size_t(cfg_.stream_elems()) * sizeof(float));
    if (pipe_ok) {
        pipe_ = std::make_unique<PipeRun>();
        pipe_->t_begin = now_ms();
        std::fprintf(stderr, "flash_next: pipelined prefill: %d-token prompt in chunks of %d, the two stages work on different chunks at the same time\n", n_tokens, cap);
    }
    return cap;
}

bool Engine::prefill_pipelined() const { return pipe_ != nullptr; }

void Engine::prefill_end() {
    pipe_stop(false);
    pipe_.reset();
    prefill_end_stage();
    if (peer_) { tp_quiesce(); DevScope ds(peer_->opt_.device); peer_->prefill_end(); }
    kv_host_arm_digest();
    if (!sabotage_.empty() && sab("kvtier_zero_hosted")) kv_tier_zero_hosted();
}


int Engine::prefill_begin_stage(int n_tokens) {
    if (!ck_) return 0;
    auto& c = *ck_;
    if (c.loaned) prefill_end_stage();
    c.cap = c.base_cap;
    c.st.capacity = c.cap;
    c.trace_k = 0;
    c.st_trace = c.st;
    if (c.lend_all && n_tokens < 2 * kT) return c.cap;
    if (n_tokens <= c.base_cap || c.loan_max <= c.base_cap || xcs_.empty() || (std::getenv("STARLIGHT_FN_LOAN") && std::getenv("STARLIGHT_FN_LOAN")[0] == '0')) return c.cap;
    const double t0 = now_ms();
    cuda_ok(cudaStreamSynchronize(stream_), "prefill_begin: sync");
    cuda_ok(cudaStreamSynchronize(c.cs), "prefill_begin: sync copy stream");
    sync_demand_stream_at_loan_boundary(dmd_stream_, "prefill_begin");
    c.pf_was_on = pf_ != nullptr;
    if (c.pf_was_on) set_prefetch_stage(false);
    for (auto& pool : xcs_)
        for (int sl = 0; sl < pool->n_slots; ++sl) pool->set_pending(sl, false);
    const int align = pg_ ? std::max(kT, pg_->cb_cfg) : kT;
    bool got = false;
    int lmax = plan_limit_ > 0 ? std::min(c.loan_max, std::max(plan_limit_, align)) : c.loan_max;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_ && loop_passes_ > 1) lmax = std::min(lmax, std::max(align, loop_adapter_->scratch_cap_T()));
#endif
    plan_n_ = n_tokens;
    for (int m = (n_tokens + lmax - 1) / lmax; !got; ++m) {
        int C = m == 1 ? n_tokens : (n_tokens + m - 1) / m;
        if (m > 1) C = std::min(n_tokens, (C + align - 1) / align * align);
        if (C <= c.base_cap || (c.lend_all && C < 2 * kT)) break;
        got = loan_carve(C);
        if (!got && (C <= align || C < 2 * kT)) break;
    }
    if (!got && c.pf_was_on) set_prefetch_stage(true);
    if (got && loan_shadow_on() && loan_freeze_on()) {
        for (auto& pool : xcs_) pool->freeze_alloc = true;
        std::fprintf(stderr, "flash_next: prompt loan freeze: new expert-cache allocations OFF during the shadowed prompt (arm B)\n");
    }
    c.st.loans += got ? 1 : 0;
    c.st.ms_loan += now_ms() - t0;
    if (got) std::fprintf(stderr, "flash_next: prompt loan: %d-token chunks for a %d-token prompt (own buffers %d), %.0f MiB of expert-cache tail lent for the prompt\n", c.cap, n_tokens, c.base_cap, double(c.st.loan_bytes) / 1048576.0);
    return c.cap;
}

void Engine::prefill_end_stage() {
    if (!ck_ || !ck_->loaned) return;
    auto& c = *ck_;
    cuda_ok(cudaStreamSynchronize(stream_), "prefill_end: sync");
    cuda_ok(cudaStreamSynchronize(c.cs), "prefill_end: sync copy stream");
    sync_demand_stream_at_loan_boundary(dmd_stream_, "prefill_end");
    FN_HOST_PRESSURE_TICK();
    loan_zones_check("prefill_end");
    const auto ptrs = c.scratch_ptrs();
    for (std::size_t i = 0; i < ptrs.size(); ++i) *ptrs[i] = std::move(c.held[i]);
    c.held.clear();
    c.lb2 = DeviceBuffer();
    c.lb2_slots = 0;
    c.xr = DeviceBuffer();
    if (c.pre_n > 0) {
        for (const int e : c.spec_list) c.spec_slot[static_cast<std::size_t>(e)] = -1;
        c.spec_list.clear();
    }
    c.pre[0] = DeviceBuffer();
    c.pre[1] = DeviceBuffer();
    c.pre_slots = 0;
    c.pre_layer = -1;
    c.pre_n = 0;
    if (c.lend_all) {
        c.ring = DeviceBuffer();
        if (pg_) {
            for (const auto& b : pg_buffers(*pg_, 1, 1)) *b.first = DeviceBuffer();
            pg_->wc_n = 0;
            pg_->hcc_n = 0;
            pg_->cap = 0;
            pg_->cb = pg_->cb_cfg;
        }
        if (lane_ && !lane_->own) {
            for (const auto& b : lane_pg_buffers(1)) *b.first = DeviceBuffer();
            lane_->spare.cb = 0;
        }
    }
    for (auto& pool : xcs_) pool->freeze_alloc = false;
    for (auto& pool : xcs_) pool->loan_restore(c.cs);
    c.cap = c.base_cap;
    c.st.capacity = c.cap;
    c.loaned = false;
    c.fair.clear();
    if (c.pf_was_on) set_prefetch_stage(true);
    c.pf_was_on = false;
}

ChunkStats Engine::chunk_stats() const { return ck_ ? ck_->st : ChunkStats{}; }
ChunkStats Engine::peer_chunk_stats() const { return tp_world_ > 1 && peer_ && peer_->ck_ ? peer_->ck_->st : ChunkStats{}; }

void Engine::chunk_trace(int C, int pos0, double t_start) {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_CHUNK_TRACE");
        return e && e[0] && std::strcmp(e, "0") != 0;
    }();
    if (!on || !ck_) return;
    auto& c = *ck_;
    const ChunkStats& a = c.st_trace;
    const ChunkStats& b = c.st;
    const double nl = std::max(1.0, double(b.layer_calls - a.layer_calls));
    const double groups = double(b.groups - a.groups) / nl, res = double(b.resident - a.resident) / nl;
    std::fprintf(stderr, "flash_next: chunk trace [layers %d..%d) chunk %d, %d rows at %d: per layer call %.1f groups = %.1f resident (%.0f %%) + %.1f filled + %.1f ring (%.0f MB over the link); stage memcpy %.0f ms, layer loop %.0f ms\n", lb_, le_,
                 c.trace_k++, C, pos0, groups, res, groups > 0 ? 100.0 * res / groups : 0.0, double(b.filled - a.filled) / nl, double(b.streamed - a.streamed) / nl, double(b.streamed_bytes - a.streamed_bytes) / 1e6 / nl, b.ms_stage - a.ms_stage,
                 now_ms() - t_start);
    c.st_trace = c.st;
}

bool Engine::prefill_chunk(const std::int32_t* tokens, int C, int pos0, float* x_last, int* T_last, bool last, bool want_snap) {
    if (pipe_) {
        prefill_chunk_pipe(tokens, C, pos0, x_last, T_last, last, want_snap);
        return true;
    }
    const std::int32_t* hint_tok = ple_hint_tok_;
    const int hint_n = ple_hint_n_;
    ple_hint_tok_ = nullptr;
    ple_hint_n_ = 0;
    if (!ck_) fail("prefill_chunk: chunked prefill is not enabled");
    auto& c = *ck_;
    if (C < 1 || C > c.cap) fail("prefill_chunk: C must be 1.." + std::to_string(c.cap));
    if (pos0 < 0 || pos0 + C > opt_.max_ctx) fail("prefill_chunk: positions " + std::to_string(pos0) + ".." + std::to_string(pos0 + C - 1) + " exceed max_ctx " + std::to_string(opt_.max_ctx));
    if (trace_ || ps_) fail("prefill_chunk: not available with a layer trace or STARLIGHT_FN_PREDICT_STATS");
    kv_tail_ensure(pos0 + C);
    const double t0 = now_ms();
    const int S = cfg_.stream_elems();
    float* x = c.x.as<float>();
    probe_begin(C);
    if (poison_byte() >= 0) poison_chunk_scratch(static_cast<unsigned char>(poison_byte()), true);
    ple_pf_embed_ = false;
    if (!embed_chunk_batched(tokens, C, x))
        for (int s0 = 0; s0 < C; s0 += kT) embed(tokens + s0, std::min(kT, C - s0), x + std::size_t(s0) * S);
    ple_pf_embed_ = true;
    if (tp_world_ > 1) {
        const bool pic_rows = images_overlap(pos0, C) && !sab("tp_img_localembed");
        tp_chunk_begin(x, C, pos0, pic_rows ? nullptr : tokens, hint_tok, hint_n);
        tp_chunk_prep(C, pos0);
    }
    if (ple_ahead_enabled() && pg_ && ple_table_ && !cfg_.ple_layers.empty()) ple_ahead_roll(C, pos0, hint_tok, hint_n);
    else ple_prefetch_chunk(C, pos0);
    c.pend_inj = false;
    const int r0_fault = tp_world_ > 1 && !sabotage_.empty() && sab("tp_rank0_throw") ? tp_fault_take(4) : -1;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    auto flush_pend = [&]() {
        if (c.pend_inj) {
            inject(x, c.moe_out.as<float>(), c.inj.as<float>(), C);
            c.pend_inj = false;
        }
    };
    auto check_cancel_or_fault = [&](int i) -> bool {
        if (tp_world_ == 1 && !pipe_ && prefill_cancel_ && prefill_cancel_->load(std::memory_order_relaxed)) {
            if (pg_) {
                if (pg_->ple_cur) { pg_->ple_cur->join(); pg_->ple_cur->pos0 = -1; }
                if (pg_->ple_nxt) { pg_->ple_nxt->join(); pg_->ple_nxt->pos0 = -1; }
            }
            c.pend_inj = false;
            return false;
        }
        if (i == r0_fault) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank0_throw): rank 0 stops at layer " + std::to_string(i) + " of a prefill chunk");
        return true;
    };
    auto run_one_chunk_layer = [&](int i, int pass, int total_passes) -> bool {
        if (!check_cancel_or_fault(i)) return false;
        cur_pass_ = pass;
        cur_total_passes_ = total_passes;
        if (pg_) layer_chunk_gemm(i, C, pos0);
        else layer_chunk(i, C, pos0);
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        if (dfd_) {
            const bool tap_ok = !loop_adapter_ || !loop_adapter_->is_core_layer(i) || pass == total_passes - 1;
            if (tap_ok) dflash_tap_chunk(i, C, pos0);
        }
#endif
        return true;
    };
    if (!loop_adapter_ || loop_passes_ <= 1) {
        cur_total_passes_ = 1;
        for (int i = lb_; i < le_; ++i) {
            if (!run_one_chunk_layer(i, 0, 1)) return false;
        }
    } else {
        const int cs = std::max(lb_, loop_adapter_->core_start());
        const int ce = std::min(le_, loop_adapter_->core_end());
        for (int i = lb_; i < cs; ++i) {
            if (!run_one_chunk_layer(i, 0, loop_passes_)) return false;
        }
        if (tp_world_ > 1) tp_moe_flush();
        flush_pend();
        loop_adapter_->save_anchor(x, C, stream_);
        for (int pass = 0; pass < loop_passes_; ++pass) {
            if (pass > 0) {
                if (tp_world_ > 1) tp_moe_flush();
                flush_pend();
                loop_adapter_->save_m_prev(x, C, stream_);
                if (pass == loop_passes_ - 1 && loop_cd_omega_ != 0.f) {
                    loop_adapter_->save_m_ref(x, C, stream_);
                }
                loop_adapter_->apply_workspace_entry(x, pass, loop_passes_, C, stream_);
            }
            for (int i = cs; i < ce; ++i) {
                if (!run_one_chunk_layer(i, pass, loop_passes_)) return false;
            }
        }
        if (loop_cd_omega_ != 0.f) {
            if (tp_world_ > 1) tp_moe_flush();
            flush_pend();
            loop_adapter_->apply_loop_cd(x, loop_cd_omega_, C, stream_);
        }
        for (int i = ce; i < le_; ++i) {
            if (!run_one_chunk_layer(i, 0, loop_passes_)) return false;
        }
    }
    cur_pass_ = 0;
    cur_total_passes_ = 1;
#else
    for (int i = lb_; i < le_; ++i) {
        if (tp_world_ == 1 && !pipe_ && prefill_cancel_ && prefill_cancel_->load(std::memory_order_relaxed)) {
            if (pg_) {
                if (pg_->ple_cur) {
                    pg_->ple_cur->join();
                    pg_->ple_cur->pos0 = -1;
                }
                if (pg_->ple_nxt) {
                    pg_->ple_nxt->join();
                    pg_->ple_nxt->pos0 = -1;
                }
            }
            c.pend_inj = false;
            return false;
        }
        if (i == r0_fault) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank0_throw): rank 0 stops at layer " + std::to_string(i) + " of a prefill chunk");
        if (pg_) layer_chunk_gemm(i, C, pos0);
        else layer_chunk(i, C, pos0);
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
        if (dfd_) dflash_tap_chunk(i, C, pos0);
#endif
    }
#endif
    if (tp_world_ > 1) tp_moe_flush();
    if (c.pend_inj) {
        inject(x, c.moe_out.as<float>(), c.inj.as<float>(), C);
        c.pend_inj = false;
    }
    if (pg_ && pg_->ple_cur) pg_->ple_cur->pos0 = -1;
    chunk_trace(C, pos0, t0);
    if (peer_ && tp_world_ == 1) pp_chunk_tail(C, pos0);
    if (tp_world_ > 1) tp_check_error("prefill chunk");
    probe_report(C, pos0);
    const int Tl = C - ((C - 1) / kT) * kT;
    if (mtp_ && mtp_auto_) mtp_chunk_history(x, tokens, C, pos0);
    cuda_ok(cudaMemcpyAsync(x_last, x + std::size_t(C - Tl) * S, std::size_t(Tl) * S * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "chunk x_last");
    *T_last = Tl;
    c.st.chunks += 1;
    c.st.tokens += std::uint64_t(C);
    c.st.ms_total += now_ms() - t0;
    (void)last;
    if (want_snap && ckpt_sink_) ckpt_sink_(pos0 + C, save_snapshot());
    return true;
}

const float* Engine::chunk_streams() const { return ck_ ? ck_->x.as<float>() : nullptr; }

void Engine::layer_chunk(int i, int C, int pos0) {
    LayerWeights& w = acquire(i);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    LayerState& st = state_pass(i, cur_pass_);
#else
    LayerState& st = state(i);
#endif
    auto& s = *sc_;
    auto& c = *ck_;
    const int D = cfg_.D, S = cfg_.stream_elems(), HC = cfg_.HC;
    cur_layer_ = i;
    cur_pos0_ = pos0;
    float* x = c.x.as<float>();
    for (int s0 = 0; s0 < C; s0 += kT) {
        const int Ts = std::min(kT, C - s0);
        float* xs = x + std::size_t(s0) * S;
        const int p = pos0 + (sab("chunk_pos_lost") ? 0 : s0);
        if (w.has_ple && !sab("no_ple")) ple(w, st, xs, Ts, p);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_ && cur_pass_ >= 1) {
            loop_adapter_->apply_cross_pass_mixer(i, cur_pass_, cur_total_passes_, xs, Ts, stream_);
        }
#endif
        hc_pre(w.hc_attn, xs, Ts, s.mixed.as<float>(), s.inj.as<float>());
        if (w.qsa) qsa(w, st, s.mixed.as<float>(), Ts, p, s.mix_out.as<float>());
        else gdn(w, st, s.mixed.as<float>(), Ts, s.mix_out.as<float>());
        inject(xs, s.mix_out.as<float>(), s.inj.as<float>(), Ts);
        hc_pre(w.hc_ffn, xs, Ts, c.h.as<float>() + std::size_t(s0) * D, c.inj.as<float>() + std::size_t(s0) * HC);
    }
    moe_chunk(w, C);
    for (int s0 = 0; s0 < C; s0 += kT) {
        const int Ts = std::min(kT, C - s0);
        inject(x + std::size_t(s0) * S, c.moe_out.as<float>() + std::size_t(s0) * D, c.inj.as<float>() + std::size_t(s0) * HC, Ts);
    }
    c.st.layer_calls += 1;
}

void Engine::chunk_ids_copy(int r0, int r1, cudaEvent_t ev) {
    auto& c = *ck_;
    const int K = cfg_.K;
    cuda_ok(cudaMemcpyAsync(c.ids_h.data() + std::size_t(r0) * K, c.ids.as<std::int32_t>() + std::size_t(r0) * K, std::size_t(r1 - r0) * K * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "chunk ids D2H");
    cuda_ok(cudaEventRecord(ev, stream_), "chunk ids event");
}

void Engine::chunk_router(const LayerWeights& w, int r0, int r1, cudaEvent_t ev, bool defer_copy, bool zero_copy) {
    auto& c = *ck_;
    const int D = cfg_.D, K = cfg_.K, NE = cfg_.NE, n = r1 - r0;
    if (pg_) {
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        if (pg_shared16())
            k::f32_to_bf16_f16(c.h.as<float>() + std::size_t(r0) * D, pg_->hbf.as<std::uint16_t>() + std::size_t(r0) * D, pg_->h16.as<std::uint16_t>() + std::size_t(r0) * D, std::size_t(n) * D,
                               rb_f16_counters(pg_->rb), stream_);
        else
#endif
        k::f32_to_bf16(c.h.as<float>() + std::size_t(r0) * D, pg_->hbf.as<std::uint16_t>() + std::size_t(r0) * D, std::size_t(n) * D, stream_);
        for (int b0 = 0; b0 < n; b0 += pg_->cb)
            pg_gemm_b(w.router, pg_->hbf.as<std::uint16_t>() + std::size_t(r0 + b0) * D, c.logits.as<float>() + std::size_t(r0 + b0) * NE, std::min(pg_->cb, n - b0));
    } else {
        for (int s0 = 0; s0 < n; s0 += kT)
            k::gemv_bf16(w.router.d, c.h.as<float>() + std::size_t(r0 + s0) * D, c.logits.as<float>() + std::size_t(r0 + s0) * NE, D, NE, std::min(kT, n - s0), 1.f, k::Act::None, stream_);
    }
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_) {
        loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::MoeGate,
                                c.h.as<float>() + std::size_t(r0) * D, LoopPrec::F32,
                                c.logits.as<float>() + std::size_t(r0) * NE, LoopPrec::F32, n, stream_);
    }
#endif
    [[maybe_unused]] bool pub = false;
    {
        static const bool pf_wave = std::getenv("STARLIGHT_FN_PF_TOPK_WAVE") && std::getenv("STARLIGHT_FN_PF_TOPK_WAVE")[0] == '1';
        bool done = false;
#if defined(STARLIGHT_FN_DENSE_DECODE)
        if (pf_wave && topk_wave_ && (dd_mask_ & 2))
            done = k::router_topk_wave(c.logits.as<float>() + std::size_t(r0) * NE, c.ids.as<std::int32_t>() + std::size_t(r0) * K, c.rw.as<float>() + std::size_t(r0) * K, n, NE, K, stream_,
                                       zero_copy ? c.ids_h.dp + std::size_t(r0) * K : nullptr, 0, true);
#endif
#if defined(STARLIGHT_FN_MOE_WMMA) || defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
        static const bool pf_exact = !(std::getenv("STARLIGHT_FN_PF_TOPK_EXACT") && std::getenv("STARLIGHT_FN_PF_TOPK_EXACT")[0] == '0');
        static const int pf_fence = std::getenv("STARLIGHT_FN_PF_TOPK_FENCE") ? std::atoi(std::getenv("STARLIGHT_FN_PF_TOPK_FENCE")) : 2;
        static const bool pf_pub = !(std::getenv("STARLIGHT_FN_PF_PUB") && std::getenv("STARLIGHT_FN_PF_PUB")[0] == '0');
        pub = zero_copy && pf_pub && pf_exact && c.pub != nullptr && !done;
        if (pub) cuda_ok(cudaStreamWaitEvent(stream_, ev, 0), "router ids: previous publish");
        if (!done && pf_exact)
            done = router_topk_exact(c.logits.as<float>() + std::size_t(r0) * NE, c.ids.as<std::int32_t>() + std::size_t(r0) * K, c.rw.as<float>() + std::size_t(r0) * K, n, NE, K, stream_,
                                     (zero_copy && !pub) ? c.ids_h.dp + std::size_t(r0) * K : nullptr, 0, pf_fence);
        pub = pub && done;
#endif
        if (!done)
            k::router_topk(c.logits.as<float>() + std::size_t(r0) * NE, c.ids.as<std::int32_t>() + std::size_t(r0) * K, c.rw.as<float>() + std::size_t(r0) * K, n, NE, K, stream_,
                           zero_copy ? c.ids_h.dp + std::size_t(r0) * K : nullptr);
        {
            static const bool rw_noise = std::getenv("STARLIGHT_FN_PF_RW_NOISE") && std::getenv("STARLIGHT_FN_PF_RW_NOISE")[0] == '1';
            if (rw_noise) k::rw_ulp_noise(c.rw.as<float>() + std::size_t(r0) * K, std::size_t(n) * K, static_cast<std::uint32_t>(w.index) * 7919u + static_cast<std::uint32_t>(r0), stream_);
        }
#if defined(STARLIGHT_FN_DENSE_DECODE)
        static const bool topk_check = std::getenv("STARLIGHT_FN_PF_TOPK_CHECK") && std::getenv("STARLIGHT_FN_PF_TOPK_CHECK")[0] == '1';
        if (topk_check) {
            std::int32_t *i1 = nullptr, *i2 = nullptr;
            float *w1 = nullptr, *w2 = nullptr;
            cuda_ok(cudaMalloc(&i1, std::size_t(n) * K * 4), "chk");
            cuda_ok(cudaMalloc(&i2, std::size_t(n) * K * 4), "chk");
            cuda_ok(cudaMalloc(&w1, std::size_t(n) * K * 4), "chk");
            cuda_ok(cudaMalloc(&w2, std::size_t(n) * K * 4), "chk");
            k::router_topk(c.logits.as<float>() + std::size_t(r0) * NE, i1, w1, n, NE, K, stream_, nullptr);
            const bool ran = k::router_topk_wave(c.logits.as<float>() + std::size_t(r0) * NE, i2, w2, n, NE, K, stream_, nullptr, 0, false);
            std::vector<std::int32_t> a(std::size_t(n) * K), b(std::size_t(n) * K);
            std::vector<float> wa(std::size_t(n) * K), wb(std::size_t(n) * K);
            cuda_ok(cudaStreamSynchronize(stream_), "chk");
            cuda_ok(cudaMemcpy(a.data(), i1, a.size() * 4, cudaMemcpyDeviceToHost), "chk");
            cuda_ok(cudaMemcpy(b.data(), i2, b.size() * 4, cudaMemcpyDeviceToHost), "chk");
            cuda_ok(cudaMemcpy(wa.data(), w1, wa.size() * 4, cudaMemcpyDeviceToHost), "chk");
            cuda_ok(cudaMemcpy(wb.data(), w2, wb.size() * 4, cudaMemcpyDeviceToHost), "chk");
            int rows_bad = 0, sets_bad = 0;
            double worst = 0;
            for (int t = 0; t < n; ++t) {
                bool rb = false;
                std::vector<int> sa(a.begin() + std::size_t(t) * K, a.begin() + std::size_t(t + 1) * K), sb2(b.begin() + std::size_t(t) * K, b.begin() + std::size_t(t + 1) * K);
                for (int j = 0; j < K; ++j) { rb |= sa[j] != sb2[j]; worst = std::max(worst, double(std::fabs(wa[std::size_t(t) * K + j] - wb[std::size_t(t) * K + j]) / std::max(1e-30f, wa[std::size_t(t) * K + j]))); }
                std::sort(sa.begin(), sa.end()); std::sort(sb2.begin(), sb2.end());
                rows_bad += rb; sets_bad += sa != sb2;
            }
            static int calls = 0;
            static double worst_all = 0; worst_all = std::max(worst_all, worst);
            if (++calls <= 6 || rows_bad || sets_bad || worst > 1e-5 || calls % 64 == 0) std::fprintf(stderr, "topk-check (worst so far %.3e) call %d layer r0=%d n=%d ran=%d: rows with different id order %d, different id SETS %d, worst rel dw %.3e\n", calls, r0, n, int(ran), rows_bad, sets_bad, worst);
            cudaFree(i1); cudaFree(i2); cudaFree(w1); cudaFree(w2);
        }
#endif
    }
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ > 1)
        tp::own_mask(c.ids.as<std::int32_t>() + std::size_t(r0) * K, c.rw.as<float>() + std::size_t(r0) * K, n * K, tp_->own_dev.as<std::uint8_t>() + std::size_t(w.index) * NE, tp_rank_, stream_);
#endif
#if defined(STARLIGHT_FN_CUDA_ROUTER_WAVE)
    if (pub) {
        cuda_ok(cudaEventRecord(c.pub_in_ev, stream_), "router ids: router done");
        cuda_ok(cudaStreamWaitEvent(c.pub, c.pub_in_ev, 0), "router ids: publish waits");
        if (sab("pub_slow")) k::spin_ns(6000000ULL, c.pub);
        router_ids_publish(c.ids.as<std::int32_t>() + std::size_t(r0) * K, c.ids_h.dp + std::size_t(r0) * K, n * K, c.pub);
        cuda_ok(cudaEventRecord(ev, sab("pub_event_early") ? stream_ : c.pub), "router ids: published");
        return;
    }
#endif
    if (defer_copy || zero_copy) {
        cuda_ok(cudaEventRecord(ev, stream_), "chunk router event");
        return;
    }
    chunk_ids_copy(r0, r1, ev);
}

void Engine::moe_chunk(const LayerWeights& w, int C) {
    auto& s = *sc_;
    auto& c = *ck_;
    const int D = cfg_.D, K = cfg_.K, FF = cfg_.FF, NE = cfg_.NE, layer = w.index;
    maybe_trim_cgroup_slabs();
    sync_tier_expert_pin(layer);
    const std::uint8_t* tier = tier_expert_base(layer);
    const auto& L = w.expert_layout;
    const std::size_t entries = std::size_t(C) * K;
    if (L.bytes > c.slot) fail("moe_chunk: an expert blob does not fit a ring slot");
    const double t_enter = now_ms();
    void* const st_raw = reinterpret_cast<void*>(stream_);
    cold::update();
    const std::uint8_t* own_row = nullptr;
#if defined(STARLIGHT_FN_CUDA_TP2)
    if (tp_world_ > 1) own_row = tp_->own.data() + std::size_t(layer) * std::size_t(NE);
#endif
    const int own_rank = tp_rank_;
    auto owned = [&](int e) { return own_row == nullptr || static_cast<int>(own_row[e]) == own_rank; };
    const bool shared_here = w.sh_gate.d != nullptr;
    const int FFs = w.sh_gate.n_out;

    const bool spec_on = c.c0 > 0 && c.lb_total() > 0;
    const bool prog = spec_on && c.nsb > 0 && c.c0 >= C;
    if (!prog) chunk_router(w, c.c0, C, spec_on ? c.rk_ev : ids_ev_, spec_on);

    int n_pre = 0;
    if (c.pre_n > 0) {
        if (c.pre_layer == layer && c.pre_slots > 0) {
            n_pre = c.pre_n;
            c.pre_cur = c.pre_buf;
        } else {
            for (const int e : c.spec_list) c.spec_slot[static_cast<std::size_t>(e)] = -1;
            c.spec_list.clear();
        }
        c.pre_n = 0;
        c.pre_layer = -1;
    }

    const std::size_t q8_row = std::size_t(D / 32) * 36;
    if (vendored_quant_)
        for (int s0 = 0; s0 < C; s0 += kT) bk::native_quantize_q8_1(c.h.as<float>() + std::size_t(s0) * D, c.q8.as<std::uint8_t>() + std::size_t(s0) * q8_row, D, std::min(kT, C - s0), st_raw);
    else k::quantize_q8_1(c.h.as<float>(), c.q8.data(), D * C, stream_);
    bool sh16 = false;
#if defined(STARLIGHT_FN_CUDA_F16ACC) && defined(STARLIGHT_FN_CUDA_MMA) && defined(STARLIGHT_FN_EXPERT_MMA)
    sh16 = pg_ && shared_here && FFs == FF && pg_shared16() && c.wmma && c.i8dn && c.rows16 && moe_wmma_supported(L.gu_type, L.d_type, D, FF) && moe_wmma_down_i8_supported(L.d_type, D, FF) && FF % 4 == 0 && D % 8 == 0 &&
           pg_dequant_f16_ok(w.sh_gate) && pg_dequant_f16_ok(w.sh_up) && pg_dequant_f16_ok(w.sh_down);
#endif
    c.sh_fp16 = sh16;
    if (pg_ && shared_here) {
        const std::uint16_t* hb = pg_->hbf.as<std::uint16_t>();
#if defined(STARLIGHT_FN_CUDA_F16ACC)
        if (sh16) {
            auto& p = *pg_;
            unsigned* cnt = rb_f16_counters(p.rb);
            std::uint16_t* g16 = p.sh_g.as<std::uint16_t>();
            std::uint16_t* u16 = p.sh_u.as<std::uint16_t>();
            std::uint16_t* a16 = p.xbf.as<std::uint16_t>();
            rb_gemm_f16_raw(p.rb, pg_wmat(sab("shared_swap") ? w.sh_up : w.sh_gate, true), p.h16.as<std::uint16_t>(), g16, D, FF, C, 1.f);
            rb_gemm_f16_raw(p.rb, pg_wmat(sab("shared_swap") ? w.sh_gate : w.sh_up, true), p.h16.as<std::uint16_t>(), u16, D, FF, C, 1.f);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
            if (loop_adapter_) {
                loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShGate, p.h16.data(), LoopPrec::F16, g16, LoopPrec::F16, C, stream_);
                loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShUp, p.h16.data(), LoopPrec::F16, u16, LoopPrec::F16, C, stream_);
            }
#endif
            k::swiglu_f16(g16, u16, a16, std::size_t(C) * FF, cnt, stream_);
            rb_gemm_f16_raw(p.rb, pg_wmat(w.sh_down, true), a16, c.shared.as<std::uint16_t>(), FF, D, C, 1.f);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
            if (loop_adapter_) {
                loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShDown, a16, LoopPrec::F16, c.shared.data(), LoopPrec::F16, C, stream_);
            }
#endif
        } else
#endif
        {
            pg_gemm_q(sab("shared_swap") ? w.sh_up : w.sh_gate, hb, pg_->sh_g.as<float>(), C);
            pg_gemm_q(sab("shared_swap") ? w.sh_gate : w.sh_up, hb, pg_->sh_u.as<float>(), C);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
            if (loop_adapter_) {
                loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShGate, c.h.data(), LoopPrec::F32, pg_->sh_g.data(), LoopPrec::F32, C, stream_);
                loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShUp, c.h.data(), LoopPrec::F32, pg_->sh_u.data(), LoopPrec::F32, C, stream_);
            }
#endif
            k::swiglu_to_bf16(pg_->sh_g.as<float>(), pg_->sh_u.as<float>(), pg_->xbf.as<std::uint16_t>(), std::size_t(C) * FFs, stream_);
            pg_gemm_q(w.sh_down, pg_->xbf.as<std::uint16_t>(), c.shared.as<float>(), C);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
            if (loop_adapter_ && loop_adapter_->has_lora(cur_layer_, cur_pass_, LoopLoraSlot::ShDown)) {
                LoopAdapter::swiglu_f32(pg_->sh_g.as<float>(), pg_->sh_u.as<float>(), pg_->sh_g.as<float>(), C * FFs, stream_);
                loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShDown, pg_->sh_g.data(), LoopPrec::F32, c.shared.data(), LoopPrec::F32, C, stream_);
            }
#endif
        }
        pg_gemm_b(w.shared_gate, hb, c.sgl.as<float>(), C);
    }
    for (int s0 = 0; s0 < C && !pg_ && shared_here; s0 += kT) {
        const int Ts = std::min(kT, C - s0);
        const void* q8s = c.q8.as<std::uint8_t>() + std::size_t(s0) * q8_row;
        matvec(sab("shared_swap") ? w.sh_up : w.sh_gate, q8s, s.sh_g.as<float>(), Ts);
        matvec(sab("shared_swap") ? w.sh_gate : w.sh_up, q8s, s.sh_u.as<float>(), Ts);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_) {
            const float* hs = c.h.as<float>() + std::size_t(s0) * D;
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShGate, hs, LoopPrec::F32, s.sh_g.data(), LoopPrec::F32, Ts, stream_);
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShUp, hs, LoopPrec::F32, s.sh_u.data(), LoopPrec::F32, Ts, stream_);
        }
#endif
        if (vendored_quant_) bk::native_swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FFs, Ts, st_raw);
        else k::swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FFs * Ts, stream_);
        matvec(w.sh_down, s.q8h.data(), c.shared.as<float>() + std::size_t(s0) * D, Ts);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        if (loop_adapter_ && loop_adapter_->has_lora(cur_layer_, cur_pass_, LoopLoraSlot::ShDown)) {
            LoopAdapter::swiglu_f32(s.sh_g.as<float>(), s.sh_u.as<float>(), s.sh_g.as<float>(), FFs * Ts, stream_);
            loop_adapter_->add_lora(cur_layer_, cur_pass_, cur_total_passes_, LoopLoraSlot::ShDown, s.sh_g.data(), LoopPrec::F32, c.shared.as<float>() + std::size_t(s0) * D, LoopPrec::F32, Ts, stream_);
        }
#endif
        k::gemv_bf16(w.shared_gate.d, c.h.as<float>() + std::size_t(s0) * D, c.sgl.as<float>() + s0, D, 1, Ts, 1.f, k::Act::None, stream_);
    }
    if (sab("shared_gate0")) cuda_ok(cudaMemsetAsync(c.sgl.data(), 0, std::size_t(C) * sizeof(float), stream_), "sabotage");
    {
        bool routed_q8 = true;
#if defined(STARLIGHT_FN_EXPERT_MMA)
        if (c.wmma && trellis::type_id(L.gu_type) && moe_wmma_supported(L.gu_type, L.d_type, D, FF)) routed_q8 = false;
#endif
        if (routed_q8) prepare_routed_q8(c.h.as<float>(), D, C, c.q8.data(), L.gu_type);
    }

    const std::size_t gate_b = w.gate_exps->nbytes / NE, up_b = w.up_exps->nbytes / NE, down_b = w.down_exps->nbytes / NE;
    if (gate_b != L.up_off || up_b != L.down_off - L.up_off || gate_b + up_b + down_b != L.bytes) fail("expert slab sizes do not match the native blob layout");
    ExpertCache* xc = (!xc_of_layer_.empty() && L.bytes <= xc_of_layer_[static_cast<std::size_t>(layer)]->slot_bytes && xc_of_layer_[static_cast<std::size_t>(layer)]->n_slots > 0)
                          ? xc_of_layer_[static_cast<std::size_t>(layer)]
                          : nullptr;
    auto ckey = [&](int e) { return (static_cast<std::uint32_t>(layer) << 16) | static_cast<std::uint32_t>(e); };

    int n_spec = 0;
    const double t_spec0 = now_ms();
    auto resident = [&](int e) {
        if (!xc) return false;
        auto it = xc->where.find(ckey(e));
        return it != xc->where.end() && !xc->is_pending(it->second);
    };
    auto zc_dma = [&](void* dev_slot, int e) {
        auto* dst = static_cast<std::uint8_t*>(dev_slot);
        const ExpSrc xs = exp_src(w, e, gate_b, up_b, down_b, tier);
        if (xs.rec) {
            cuda_ok(cudaMemcpyAsync(dst, xs.rec, L.bytes, cudaMemcpyHostToDevice, c.cs), "zero-copy expert DMA (K15 record)");
            return;
        }
        cuda_ok(cudaMemcpyAsync(dst, xs.g, gate_b, cudaMemcpyHostToDevice, c.cs), "zero-copy expert DMA (gate)");
        cuda_ok(cudaMemcpyAsync(dst + L.up_off, xs.u, up_b, cudaMemcpyHostToDevice, c.cs), "zero-copy expert DMA (up)");
        cuda_ok(cudaMemcpyAsync(dst + L.down_off, xs.d, down_b, cudaMemcpyHostToDevice, c.cs), "zero-copy expert DMA (down)");
    };
    auto spec_stage_n = [&](const int* es, int m) {
        if (expert_host_dma_direct(w, zc_, pin_ && pin_->planned(layer), tier)) {
            for (int j = 0; j < m; ++j) {
                zc_dma(c.lb_at(n_spec), es[j]);
                c.spec_slot[static_cast<std::size_t>(es[j])] = n_spec++;
                c.spec_list.push_back(es[j]);
            }
            return;
        }
        int si[32];
        std::uint8_t* dst[32];
        m = std::min(m, 32);
        for (int j = 0; j < m; ++j) cold::hint_expert(exp_src(w, es[j], gate_b, up_b, down_b, tier), gate_b, up_b, down_b);
        for (int j = 0; j < m; ++j) {
            si[j] = c.stage_next++ % c.n_stage;
            if (c.stage_used[static_cast<std::size_t>(si[j])]) cuda_ok(cudaEventSynchronize(c.stage_ev[static_cast<std::size_t>(si[j])]), "stage slot wait");
            dst[j] = c.stage.data() + std::size_t(si[j]) * c.slot;
        }
        auto copy_part = [&](int t) {
            const int j = t / 3, e = es[j];
            const ExpSrc xs = exp_src(w, e, gate_b, up_b, down_b, tier);
            switch (t % 3) {
                case 0: stage_copy(dst[j], xs.g, gate_b); break;
                case 1: stage_copy(dst[j] + L.up_off, xs.u, up_b); break;
                default: stage_copy(dst[j] + L.down_off, xs.d, down_b); break;
            }
        };
        if (sp_ && m > 1) sp_->run(3 * m, copy_part);
        else for (int t = 0; t < 3 * m; ++t) copy_part(t);
        for (int j = 0; j < m; ++j) {
            cuda_ok(cudaMemcpyAsync(c.lb_at(n_spec), dst[j], L.bytes, cudaMemcpyHostToDevice, c.cs), "speculative expert DMA");
            cuda_ok(cudaEventRecord(c.stage_ev[static_cast<std::size_t>(si[j])], c.cs), "stage event");
            c.stage_used[static_cast<std::size_t>(si[j])] = 1;
            c.spec_slot[static_cast<std::size_t>(es[j])] = n_spec++;
            c.spec_list.push_back(es[j]);
        }
    };
    auto spec_stage = [&](int e) { spec_stage_n(&e, 1); };
    if (spec_on) cuda_ok(cudaStreamWaitEvent(c.cs, c.lb_free_ev, 0), "layer buffer reuse wait");
    if (spec_on && !prog) {
        cuda_ok(cudaEventSynchronize(c.ids0_ev), "chunk early ids");
        std::fill(c.cnt.begin(), c.cnt.end(), 0);
        for (std::size_t i = 0; i < std::size_t(c.c0) * K; ++i) {
            int e = c.ids_h[i];
            if (e >= NE) e &= (NE - 1);
            if (e < 0 || e >= NE) {
                cuda_ok(cudaMemcpy(&e, c.ids.as<std::int32_t>() + i, sizeof(int), cudaMemcpyDeviceToHost), "chunk(a) id fallback");
                e &= (NE - 1);
            }
            if (e < 0 || e >= NE) fail("router produced an out-of-range expert id [chunk(a): id " + std::to_string(e) + ", layer " + std::to_string(layer) + "]");
            if (!owned(e)) continue;
            ++c.cnt[static_cast<std::size_t>(e)];
        }
        c.order.clear();
        for (int e = 0; e < NE; ++e) {
            if (!c.cnt[static_cast<std::size_t>(e)] || resident(e)) continue;
            c.order.push_back(e);
        }
        const int want = std::min<int>(c.lb_total(), static_cast<int>(c.order.size()));
        std::partial_sort(c.order.begin(), c.order.begin() + want, c.order.end(), [&](int a, int b) {
            const int ca = c.cnt[static_cast<std::size_t>(a)], cb = c.cnt[static_cast<std::size_t>(b)];
            return ca != cb ? ca > cb : a < b;
        });
        for (int j = 0; j < want; ++j) {
            if (cudaEventQuery(c.rk_ev) == cudaSuccess) break;
            spec_stage(c.order[static_cast<std::size_t>(j)]);
        }
        cudaGetLastError();
    }
    if (prog) {
        std::fill(c.cnt.begin(), c.cnt.end(), 0);
        c.pend.clear();
        const int cbk = pg_->cb, total = c.lb_total();
        int absorbed = 0;
        auto absorb = [&](int b) {
            const std::size_t i0 = std::size_t(b) * cbk * K, i1 = std::size_t(std::min(C, (b + 1) * cbk)) * K;
            for (std::size_t i = i0; i < i1; ++i) {
                int e = c.ids_h[i];
                if (e >= NE) e &= (NE - 1);
                if (e < 0 || e >= NE) {
                    cuda_ok(cudaMemcpy(&e, c.ids.as<std::int32_t>() + i, sizeof(int), cudaMemcpyDeviceToHost), "chunk(b) id fallback");
                    e &= (NE - 1);
                }
                if (e < 0 || e >= NE) fail("router produced an out-of-range expert id [chunk(b): id " + std::to_string(e) + ", layer " + std::to_string(layer) + "]");
                if (!owned(e)) continue;
                if (c.cnt[static_cast<std::size_t>(e)]++ == 0 && c.spec_slot[static_cast<std::size_t>(e)] < 0 && !resident(e)) c.pend.push_back(e);
            }
        };
        auto hotter = [&](int a, int b) {
            const int ca = c.cnt[static_cast<std::size_t>(a)], cb = c.cnt[static_cast<std::size_t>(b)];
            return ca != cb ? ca > cb : a < b;
        };
        const int prog_step = [&] {
            const char* e = std::getenv("STARLIGHT_FN_PROG_STEP");
            return e ? std::max(1, std::atoi(e)) : (sp_ ? 8 : 4);
        }();
#if defined(STARLIGHT_FN_CUDA_PRIOR)
        static const bool prior_on = !(std::getenv("STARLIGHT_FN_PRIOR") && std::getenv("STARLIGHT_FN_PRIOR")[0] == '0');
        static const int prior_cap = std::getenv("STARLIGHT_FN_PRIOR_MAX") ? std::max(0, std::atoi(std::getenv("STARLIGHT_FN_PRIOR_MAX"))) : 1 << 20;
        int prior_next = 0, prior_done = 0;
        bool prior_ready = false;
        auto prior_step = [&]() -> bool {
            if (!prior_on || n_spec >= total || prior_done >= prior_cap) return false;
            if (!prior_ready) {
                prior_ready = true;
                c.order.clear();
                for (int e = 0; e < NE; ++e)
                    if (owned(e) && c.spec_slot[static_cast<std::size_t>(e)] < 0 && !resident(e)) c.order.push_back(e);
                const float* const h = c.hist.data() + std::size_t(layer) * std::size_t(NE);
                const int want = std::min(total - n_spec, static_cast<int>(c.order.size()));
                std::partial_sort(c.order.begin(), c.order.begin() + want, c.order.end(), [&](int a, int b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
                c.order.resize(static_cast<std::size_t>(want));
            }
            int es[32], m = 0;
            const int room = std::min(std::min(prog_step, 32), std::min(total - n_spec, prior_cap - prior_done));
            while (prior_next < static_cast<int>(c.order.size()) && m < room) {
                const int e = c.order[static_cast<std::size_t>(prior_next++)];
                if (c.spec_slot[static_cast<std::size_t>(e)] < 0) es[m++] = e;
            }
            if (m == 0) return false;
            spec_stage_n(es, m);
            prior_done += m;
            return true;
        };
#endif
        while (true) {
            while (absorbed < c.nsb && cudaEventQuery(c.sb_ev[static_cast<std::size_t>(absorbed)]) == cudaSuccess) absorb(absorbed++);
            if (absorbed >= c.nsb || n_spec >= total || (absorbed >= 1 && sab("lane_early_exit"))) break;
            if (c.pend.empty()) {
#if defined(STARLIGHT_FN_CUDA_PRIOR)
                if (prior_step()) continue;
#endif
                cuda_ok(cudaEventSynchronize(c.sb_ev[static_cast<std::size_t>(absorbed)]), "chunk sub-batch router");
                continue;
            }
            const int m = std::min(std::min(prog_step, static_cast<int>(c.pend.size())), total - n_spec);
            std::partial_sort(c.pend.begin(), c.pend.begin() + m, c.pend.end(), hotter);
            spec_stage_n(c.pend.data(), m);
            c.pend.erase(c.pend.begin(), c.pend.begin() + m);
        }
        cudaGetLastError();
    }
    if (spec_on) cuda_ok(cudaEventRecord(c.spec_done_ev, c.cs), "speculative DMAs done");
    if (prog) {
        for (int b = sab("lane_last_event_only") ? c.nsb - 1 : 0; b < c.nsb; ++b) cuda_ok(cudaEventSynchronize(c.sb_ev[static_cast<std::size_t>(b)]), "chunk router ids");
    } else if (spec_on) {
        cuda_ok(cudaEventSynchronize(c.rk_ev), "chunk router");
        chunk_ids_copy(c.c0, C, ids_ev_);
    }
    const double t_pre_sync = now_ms();
    c.st.ms_spec += t_pre_sync - t_spec0;
    if (!prog) cuda_ok(cudaEventSynchronize(ids_ev_), "chunk router ids");
    const double t_post_sync = now_ms();

    c.ids_snap.assign(c.ids_h.data(), c.ids_h.data() + entries);
    {
        bool chunk_ids_bad = false;
        for (std::size_t i = 0; i < entries && !chunk_ids_bad; ++i) chunk_ids_bad = (c.ids_snap[i] < 0 || c.ids_snap[i] >= NE);
        if (chunk_ids_bad) {
            cuda_ok(cudaStreamSynchronize(stream_), "chunk ids recovery sync");
            cuda_ok(cudaMemcpy(c.ids_snap.data(), c.ids.as<std::int32_t>(), entries * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "chunk ids recovery copy");
        }
    }
    {
        static const bool host_check = std::getenv("STARLIGHT_FN_PF_TOPK_CHECK") && std::getenv("STARLIGHT_FN_PF_TOPK_CHECK")[0] == '1';
        if (host_check) {
            cuda_ok(cudaStreamSynchronize(stream_), "chk host ids");
            std::vector<std::int32_t> dv(entries);
            cuda_ok(cudaMemcpy(dv.data(), c.ids.as<std::int32_t>(), entries * 4, cudaMemcpyDeviceToHost), "chk host ids");
            std::size_t bad = 0, first = 0;
            for (std::size_t i = 0; i < entries; ++i)
                if (dv[i] != c.ids_snap[i]) { if (!bad) first = i; ++bad; }
            static int hc = 0;
            ++hc;
            if (bad || hc <= 3) std::fprintf(stderr, "host-ids-check layer %d call %d: %zu of %zu host ids differ from the device's (first at %zu: host %d device %d)\n", layer, hc, bad, entries, first, bad ? c.ids_snap[first] : -1, bad ? dv[first] : -1);
        }
    }
    const std::int32_t* const ids_p = c.ids_snap.data();
    std::fill(c.cnt.begin(), c.cnt.end(), 0);
    for (std::size_t i = 0; i < entries; ++i) {
        int e = ids_p[i];
        if (e >= NE) e &= (NE - 1);
        if (e < 0 || e >= NE) fail("router produced an out-of-range expert id [chunk(plan): id " + std::to_string(e) + ", layer " + std::to_string(layer) + "]");
        if (!owned(e)) continue;
        ++c.cnt[static_cast<std::size_t>(e)];
    }
    if (!c.hist.empty()) {
        float* const hl = c.hist.data() + std::size_t(layer) * std::size_t(NE);
        const float inv = 1.f / float(C);
        for (int e = 0; e < NE; ++e) hl[e] = float(c.cnt[static_cast<std::size_t>(e)]) * inv;
    }
    int G = 0, e_total = 0;
    const bool ready_first = c.ready_first && xc != nullptr;
    for (int pass = 0; pass < (ready_first ? 2 : 1); ++pass)
        for (int e = 0; e < NE; ++e) {
            if (!c.cnt[static_cast<std::size_t>(e)]) continue;
            if (ready_first && (c.spec_slot[static_cast<std::size_t>(e)] >= 0 || resident(e)) != (pass == 0)) continue;
            c.g_exp[static_cast<std::size_t>(G)] = e;
            c.g_first[static_cast<std::size_t>(G)] = e_total;
            c.fillp[static_cast<std::size_t>(e)] = e_total;
            e_total += c.cnt[static_cast<std::size_t>(e)];
            ++G;
        }
    c.g_first[static_cast<std::size_t>(G)] = e_total;
    for (int t = 0; t < C; ++t) {
        for (int j = 0; j < K; ++j) {
            const int e = ids_p[std::size_t(t) * K + j];
            if (!owned(e)) continue;
            const int idx = c.fillp[static_cast<std::size_t>(e)]++;
            c.ent_tok_h[static_cast<std::size_t>(idx)] = t;
            c.ent_dst_h[static_cast<std::size_t>(idx)] = t * K + j;
        }
    }
    probe_ids_check(layer, ids_p, entries);
    std::uint8_t* const ring = c.ring.as<std::uint8_t>();
    std::uint64_t n_resident = 0, n_streamed = 0, n_fill = 0, n_fill_total = 0, n_spec_used = 0, n_pre_used = 0;
    for (int g = 0; g < G; ++g) c.g_kind[static_cast<std::size_t>(g)] = 2;
    if (xc) {
        ++xc_call_;
        for (auto& pool : xcs_) pool->call = xc_call_;
        if (ha_) ha_->call = xc_call_;
        for (int g = 0; g < G && !sab("chunk_no_resident"); ++g) {
            auto it = xc->where.find(ckey(c.g_exp[static_cast<std::size_t>(g)]));
            if (it == xc->where.end() || xc->is_pending(it->second)) continue;
            const int slot = it->second;
            xc->use(slot);
            xc->epoch[static_cast<std::size_t>(slot)] = std::max(xc->epoch[static_cast<std::size_t>(slot)], xc->call);
            xc->spec[static_cast<std::size_t>(slot)] = 0;
            c.g_ptr[static_cast<std::size_t>(g)] = xc->addr(sab("chunk_resident_off") ? (slot + 1) % xc->n_slots : slot);
            c.g_kind[static_cast<std::size_t>(g)] = 0;
            ++n_resident;
        }
        if (n_spec > 0 || n_pre > 0)
            for (int g = 0; g < G; ++g) {
                if (c.g_kind[static_cast<std::size_t>(g)] != 2) continue;
                const int j = c.spec_slot[static_cast<std::size_t>(c.g_exp[static_cast<std::size_t>(g)])];
                if (j < 0) continue;
                c.g_ptr[static_cast<std::size_t>(g)] = c.lb_at(j);
                c.g_kind[static_cast<std::size_t>(g)] = 3;
                if (j >= c.lb_total()) ++n_pre_used;
                else ++n_spec_used;
            }
        std::vector<int> l2_held;
        if (xc->l2_mode && !sab("chunk_no_resident")) {
            for (int g = 0; g < G; ++g) {
                if (c.g_kind[static_cast<std::size_t>(g)] != 2) continue;
                const int e = c.g_exp[static_cast<std::size_t>(g)];
                const std::uint32_t ek = ckey(sab("chunk_fill_wrong_key") ? (e + 1) % NE : e);
                const int l2_local = xc->l2.use_hit(ek, xc->call);
                if (l2_local < 0) continue;
                c.g_ptr[static_cast<std::size_t>(g)] = xc->l2_addr(l2_local);
                c.g_kind[static_cast<std::size_t>(g)] = 0;
                l2_held.push_back(l2_local);
                ++n_resident;
            }
        }
        if (c.fill && !sab("chunk_no_fill")) {
            if (c.fair.empty()) {
                c.fair.assign(std::size_t(cfg_.L), 0);
                std::map<const ExpertCache*, int> layers_in;
                for (int i = lb_; i < le_; ++i) ++layers_in[xc_of_layer_[static_cast<std::size_t>(i)]];
                for (int i = lb_; i < le_; ++i) c.fair[static_cast<std::size_t>(i)] = xc_of_layer_[static_cast<std::size_t>(i)]->n_avail() / std::max(1, layers_in[xc_of_layer_[static_cast<std::size_t>(i)]]);
            }
            c.order.clear();
            for (int g = 0; g < G; ++g)
                if (c.g_kind[static_cast<std::size_t>(g)] >= 2) c.order.push_back(g);
            const int l2_avail = xc->l2_mode ? static_cast<int>(xc->l2.where.size() + xc->l2.free_list.size()) : 0;
            const int l2_fair = (l2_avail > 0 && cfg_.L > 0) ? std::max(1, l2_avail / cfg_.L) : 0;
            const int l1_cap = (xc->l2_mode && car_on_ && l2_fair > 0) ? 0 : c.fair[static_cast<std::size_t>(layer)];
            const int budget = std::min<int>(l1_cap, static_cast<int>(c.order.size()));
            const int total_budget = std::min<int>(static_cast<int>(c.order.size()), budget + l2_fair);
            std::partial_sort(c.order.begin(), c.order.begin() + total_budget, c.order.end(), [&](int a, int b) {
                const int ca = c.cnt[static_cast<std::size_t>(c.g_exp[static_cast<std::size_t>(a)])], cb = c.cnt[static_cast<std::size_t>(c.g_exp[static_cast<std::size_t>(b)])];
                return ca != cb ? ca > cb : a < b;
            });
            int filled_l1 = 0;
            for (; filled_l1 < budget; ++filled_l1) {
                const int g = c.order[static_cast<std::size_t>(filled_l1)];
                const int slot = xc->alloc_slot();
                if (slot < 0) break;
                const int e = c.g_exp[static_cast<std::size_t>(g)];
                xc->assign(slot, ckey(sab("chunk_fill_wrong_key") ? (e + 1) % NE : e), xc->call);
                if (c.g_kind[static_cast<std::size_t>(g)] == 3) {
                    c.g_dst[static_cast<std::size_t>(g)] = xc->addr(slot);
                    c.g_kind[static_cast<std::size_t>(g)] = 4;
                } else {
                    c.g_ptr[static_cast<std::size_t>(g)] = xc->addr(slot);
                    c.g_kind[static_cast<std::size_t>(g)] = 1;
                    ++n_fill;
                }
                ++n_fill_total;
            }
            for (int i = filled_l1; i < total_budget; ++i) {
                const int g = c.order[static_cast<std::size_t>(i)];
                if (c.g_kind[static_cast<std::size_t>(g)] != 2) continue;
                const int e = c.g_exp[static_cast<std::size_t>(g)];
                const std::uint32_t ek = ckey(sab("chunk_fill_wrong_key") ? (e + 1) % NE : e);
                const int save_local = xc->l2.alloc_save(ek, xc->call, 4ULL);
                if (save_local < 0) break;
                c.g_ptr[static_cast<std::size_t>(g)] = xc->l2_addr(save_local);
                c.g_kind[static_cast<std::size_t>(g)] = 1;
                ++n_fill;
                ++n_fill_total;
            }
        }
        for (const int local : l2_held)
            xc->l2.release_use(local);
    }
    c.batches.clear();
    c.batches.emplace_back();
    for (int g = 0; g < G; ++g) {
        if (c.g_kind[static_cast<std::size_t>(g)] == 0 || c.g_kind[static_cast<std::size_t>(g)] >= 3) continue;
        if (c.batches.back().xfer_n == c.ring_slots || (ready_first && c.batches.back().xfer_n == 0 && g > c.batches.back().g0)) {
            c.batches.back().g1 = g;
            c.batches.emplace_back();
            c.batches.back().g0 = g;
        }
        auto& b = c.batches.back();
        ++b.xfer_n;
        if (c.g_kind[static_cast<std::size_t>(g)] == 2) {
            const int half = static_cast<int>(c.batches.size() - 1) & 1;
            c.g_ptr[static_cast<std::size_t>(g)] = ring + std::size_t(half * c.ring_slots + b.ring_n++) * c.slot;
            ++n_streamed;
        }
    }
    c.batches.back().g1 = G;
#if defined(STARLIGHT_FN_CUDA_RING)
    {
        static const char* const sl_env = std::getenv("STARLIGHT_FN_READY_SLICES");
        static const int sl_max = sl_env ? std::max(0, std::atoi(sl_env)) : 16;
        const int m = static_cast<int>(c.batches.size()) - 1;
        for (std::size_t i = 0; i < c.batches.size(); ++i) c.batches[i].half = static_cast<int>(i) & 1;
        c.border.clear();
        const int g_r = c.batches[0].g1;
        if (sl_max > 0 && ready_first && m >= 1 && c.batches[0].xfer_n == 0 && g_r >= 2) {
            const int ns = std::min(std::min(m, sl_max), g_r);
            long tiles = 0;
            for (int g = 0; g < g_r; ++g) tiles += (c.g_first[static_cast<std::size_t>(g + 1)] - c.g_first[static_cast<std::size_t>(g)] + 63) / 64;
            const long per = std::max(1L, (tiles + ns - 1) / ns);
            decltype(c.batches) nbv;
            int g = 0;
            for (int s = 0; s < ns && g < g_r; ++s) {
                Chunk::Batch sb;
                sb.g0 = g;
                long acc = 0;
                while (g < g_r && (s == ns - 1 || acc < per)) {
                    acc += (c.g_first[static_cast<std::size_t>(g + 1)] - c.g_first[static_cast<std::size_t>(g)] + 63) / 64;
                    ++g;
                }
                sb.g1 = g;
                nbv.push_back(sb);
            }
            const int nslice = static_cast<int>(nbv.size());
            for (int i = 1; i <= m; ++i) nbv.push_back(c.batches[static_cast<std::size_t>(i)]);
            c.batches = std::move(nbv);
            for (int i = 0; i < std::max(nslice, m); ++i) {
                if (i < nslice) c.border.push_back(i);
                if (i < m) c.border.push_back(nslice + i);
            }
        } else {
            for (int i = 0; i < static_cast<int>(c.batches.size()); ++i) c.border.push_back(i);
        }
    }
#endif
    const int nb = static_cast<int>(c.batches.size());
    for (auto& b : c.batches) {
        b.e0 = c.g_first[static_cast<std::size_t>(b.g0)];
        b.e1 = c.g_first[static_cast<std::size_t>(b.g1)];
    }
    for (int b = 0; b < nb; ++b) {
        const auto& bt = c.batches[static_cast<std::size_t>(b)];
        for (int g = bt.g0; g <= bt.g1; ++g) c.gs_h[static_cast<std::size_t>(g + b)] = c.g_first[static_cast<std::size_t>(g)] - bt.e0;
        c.ngs_h[static_cast<std::size_t>(b)] = bt.g1 - bt.g0;
    }
#if defined(STARLIGHT_FN_EXPERT_MMA)
    int n_tk = 0;
    if (c.wmma)
        for (int b = 0; b < nb; ++b) {
            auto& bt = c.batches[static_cast<std::size_t>(b)];
            bt.task0 = n_tk;
            if (std::size_t(2) * (n_tk + (bt.g1 - bt.g0) + (bt.e1 - bt.e0) / 64 + 1) > c.tk_h.n) fail("moe_chunk: the WMMA task list does not fit");
            bt.ntask = moe_wmma_make_tasks(c.gs_h.data() + (bt.g0 + b), bt.g1 - bt.g0, c.tpt, c.tpt > 0, c.tk_h.data() + std::size_t(2) * n_tk);
            n_tk += bt.ntask;
        }
#endif
    for (int g = 0; g < G; ++g) c.grp_ptr_h[static_cast<std::size_t>(g)] = reinterpret_cast<unsigned long long>(c.g_ptr[static_cast<std::size_t>(g)]);
    probe_groups(layer, G, c.g_exp.data(), c.g_kind.data());
    if (sab("chunk_dst_shift"))
        for (int b = 1; b < nb; ++b) c.ent_dst_h[static_cast<std::size_t>(c.batches[static_cast<std::size_t>(b)].e0)] += 1;
#if defined(STARLIGHT_FN_CUDA_RING)
    static const bool tbl_cs = !(std::getenv("STARLIGHT_FN_TBL_CS") && std::getenv("STARLIGHT_FN_TBL_CS")[0] == '0');
    const cudaStream_t tbl_st = tbl_cs ? c.cs : stream_;
#define STARLIGHT_FN_TBL_ST tbl_st
#else
#define STARLIGHT_FN_TBL_ST stream_
#endif
    cuda_ok(cudaMemcpyAsync(c.grp_ptr.data(), c.grp_ptr_h.data(), std::size_t(G) * sizeof(unsigned long long), cudaMemcpyHostToDevice, STARLIGHT_FN_TBL_ST), "chunk grp_ptr");
    cuda_ok(cudaMemcpyAsync(c.grp_start.data(), c.gs_h.data(), std::size_t(G + nb) * sizeof(std::int32_t), cudaMemcpyHostToDevice, STARLIGHT_FN_TBL_ST), "chunk grp_start");
    cuda_ok(cudaMemcpyAsync(c.ngs.data(), c.ngs_h.data(), std::size_t(nb) * sizeof(std::int32_t), cudaMemcpyHostToDevice, STARLIGHT_FN_TBL_ST), "chunk ngs");
#if defined(STARLIGHT_FN_EXPERT_MMA)
    if (c.wmma && n_tk > 0) cuda_ok(cudaMemcpyAsync(c.tasks.data(), c.tk_h.data(), std::size_t(2) * n_tk * sizeof(std::int32_t), cudaMemcpyHostToDevice, STARLIGHT_FN_TBL_ST), "chunk tasks");
#endif
    cuda_ok(cudaMemcpyAsync(c.ent_dst.data(), c.ent_dst_h.data(), std::size_t(e_total) * sizeof(std::int32_t), cudaMemcpyHostToDevice, STARLIGHT_FN_TBL_ST), "chunk ent_dst");
    cuda_ok(cudaMemcpyAsync(c.ent_tok.data(), c.ent_tok_h.data(), std::size_t(e_total) * sizeof(std::int32_t), cudaMemcpyHostToDevice, STARLIGHT_FN_TBL_ST), "chunk ent_tok");
#undef STARLIGHT_FN_TBL_ST
#if defined(STARLIGHT_FN_CUDA_RING)
    if (tbl_cs) {
        cuda_ok(cudaEventRecord(c.tbl_ev, c.cs), "plan tables done");
        cuda_ok(cudaStreamWaitEvent(stream_, c.tbl_ev, 0), "plan tables wait");
    }
#endif
    const double t_plan_end = now_ms();

    double ms_stage = 0;
    auto* const grp_ptr_d = static_cast<const unsigned long long*>(c.grp_ptr.data());
    bool wmma = false;
    std::uint16_t* wmma_hb = nullptr;
    const std::uint16_t* wmma_xh = nullptr;
    bool i8dn = false;
    bool rows16 = false;
    std::int8_t* wmma_h8 = nullptr;
    float* wmma_hs = nullptr;
#if defined(STARLIGHT_FN_EXPERT_MMA)
    wmma = c.wmma && moe_wmma_supported(L.gu_type, L.d_type, D, FF);
    if (wmma) {
        const std::size_t xh_elems = std::size_t(C) * D;
#if defined(STARLIGHT_FN_CUDA_MMA)
        i8dn = c.i8dn && moe_wmma_down_i8_supported(L.d_type, D, FF);
        rows16 = i8dn && c.rows16;
#endif
        const std::size_t i8_bytes = i8dn ? std::size_t(e_total) * (std::size_t(FF) + std::size_t(FF / 32) * sizeof(float)) : 0;
        if ((xh_elems + std::size_t(e_total) * FF) * sizeof(std::uint16_t) + i8_bytes > c.exp_scratch.size()) fail("moe_chunk: the WMMA scratch does not fit exp_scratch");
        std::uint16_t* xh = c.exp_scratch.as<std::uint16_t>();
        const bool wmma_tq = trellis::type_id(L.gu_type);
        if (wmma_tq) {
            starlight::kernels::trellis_rotate_rows_h16(c.h.as<float>(), xh, C, D, stream_);
        } else
            moe_wmma_pack_x(c.h.as<float>(), xh, xh_elems, st_raw);
        wmma_xh = xh;
        wmma_hb = xh + xh_elems;
        if (i8dn) {
            wmma_h8 = reinterpret_cast<std::int8_t*>(wmma_hb + std::size_t(e_total) * FF);
            wmma_hs = reinterpret_cast<float*>(wmma_h8 + std::size_t(e_total) * FF);
        }
    }
#endif
    if (own_row != nullptr && c.tp_rows_fmt != (rows16 ? 1 : 0)) {
        cuda_ok(cudaMemsetAsync(c.rows.data(), 0, std::min(c.rows.size(), entries * std::size_t(D) * sizeof(float)), stream_), "tp: clear the rows buffer");
        c.tp_rows_fmt = rows16 ? 1 : 0;
    }
    if (n_spec_used > 0) cuda_ok(cudaStreamWaitEvent(stream_, c.spec_done_ev, 0), "speculative DMAs wait");
    if (n_pre_used > 0) cuda_ok(cudaStreamWaitEvent(stream_, c.pre_done_ev, 0), "prestage DMAs wait");
    if (cold::on() && !zc_ && !w.k15_pinned) {
        for (int g = 0; g < G; ++g) {
            const int kd = c.g_kind[static_cast<std::size_t>(g)];
            if (kd == 1 || kd == 2) cold::hint_expert(exp_src(w, c.g_exp[static_cast<std::size_t>(g)], gate_b, up_b, down_b, tier), gate_b, up_b, down_b);
        }
    }
#if defined(STARLIGHT_FN_CUDA_RING)
    for (int oi = 0; oi < nb; ++oi) {
        const int b = c.border[static_cast<std::size_t>(oi)];
        const auto& bt = c.batches[static_cast<std::size_t>(b)];
        const int half = bt.half;
#else
    for (int b = 0; b < nb; ++b) {
        const auto& bt = c.batches[static_cast<std::size_t>(b)];
        const int half = b & 1;
#endif
        if (bt.xfer_n > 0) {
            if (bt.ring_n > 0 && !sab("chunk_no_reuse_wait")) cuda_ok(cudaStreamWaitEvent(c.cs, c.compute_done[half], 0), "ring reuse wait");
            if (sab("chunk_slow_copy")) k::spin_ns(2000000ULL, c.cs);
            for (int g = bt.g0; g < bt.g1; ++g) {
                if (c.g_kind[static_cast<std::size_t>(g)] == 0 || c.g_kind[static_cast<std::size_t>(g)] >= 3) continue;
                const int e = c.g_exp[static_cast<std::size_t>(g)];
                if (expert_host_dma_direct(w, zc_, pin_ && pin_->planned(layer), tier)) {
                    zc_dma(c.g_ptr[static_cast<std::size_t>(g)], e);
                    continue;
                }
                const int si = c.stage_next++ % c.n_stage;
                if (c.stage_used[static_cast<std::size_t>(si)] && !sab("chunk_no_stage_wait")) cuda_ok(cudaEventSynchronize(c.stage_ev[static_cast<std::size_t>(si)]), "stage slot wait");
                std::uint8_t* dst = c.stage.data() + std::size_t(si) * c.slot;
                const double ts = now_ms();
                {
                    const ExpSrc xs = exp_src(w, e, gate_b, up_b, down_b, tier);
                    stage_copy(dst, xs.g, gate_b);
                    stage_copy(dst + L.up_off, xs.u, up_b);
                    stage_copy(dst + L.down_off, xs.d, down_b);
                }
                {
                    const double dt = now_ms() - ts;
                    ms_stage += dt;
                    int hb = 0;
                    for (double lim = 0.125; hb < 7 && dt >= lim; lim *= 2) ++hb;
                    ++c.st.stage_hist[hb];
                }
                cuda_ok(cudaMemcpyAsync(c.g_ptr[static_cast<std::size_t>(g)], dst, L.bytes, cudaMemcpyHostToDevice, c.cs), "chunk expert DMA");
                cuda_ok(cudaEventRecord(c.stage_ev[static_cast<std::size_t>(si)], c.cs), "stage event");
                c.stage_used[static_cast<std::size_t>(si)] = 1;
            }
            cuda_ok(cudaEventRecord(c.copy_done[half], c.cs), "copy done");
            if (!sab("chunk_no_copy_wait")) cuda_ok(cudaStreamWaitEvent(stream_, c.copy_done[half], 0), "copy wait");
        }
        if (sab("chunk_slow")) k::spin_ns(4000000ULL, stream_);
        const int ng = bt.g1 - bt.g0, ne = bt.e1 - bt.e0;
        if (ng == 0) continue;
        probe_blobs(layer, bt.g0, ng, grp_ptr_d + bt.g0, L.bytes);
        if (const char* dump = std::getenv("STARLIGHT_FN_DUMP_BATCHES")) {
            static std::FILE* df = std::fopen(dump, "w");
            if (df) {
                std::fprintf(df, "%d %d %d %d", layer, b, L.gu_type, ng);
                for (int g = bt.g0; g < bt.g1; ++g) std::fprintf(df, " %d", c.g_first[static_cast<std::size_t>(g + 1)] - c.g_first[static_cast<std::size_t>(g)]);
                std::fprintf(df, "\n");
                std::fflush(df);
            }
        }
#if defined(STARLIGHT_FN_EXPERT_MMA)
        if (wmma) {
            const std::int32_t* tk_d = c.tasks.as<std::int32_t>() + std::size_t(2) * bt.task0;
            moe_wmma_gate_up(L.gu_type, D, FF, L.gu_row, L.up_off, grp_ptr_d + bt.g0, c.grp_start.as<std::int32_t>() + (bt.g0 + b), c.ent_tok.as<std::int32_t>() + bt.e0, tk_d, bt.ntask, c.tpt, wmma_xh, wmma_hb, st_raw);
            if (trellis::type_id(L.gu_type)) {
                const float* s640 = starlight::kernels::detail::trellis_rotation().signs_640;
                moe_wmma_tq_rotate_h(wmma_hb, ne, FF, s640, st_raw);
            }
#if defined(STARLIGHT_FN_CUDA_MMA)
            if (i8dn) {
                moe_i8_quant_h(wmma_hb, wmma_h8, wmma_hs, ne, FF, st_raw);
                moe_wmma_down_i8(L.d_type, D, FF, L.d_row, L.down_off, grp_ptr_d + bt.g0, c.grp_start.as<std::int32_t>() + (bt.g0 + b), c.ent_dst.as<std::int32_t>() + bt.e0, tk_d, bt.ntask, c.tpt, wmma_h8, wmma_hs, ne,
                                 c.rows.as<float>(), st_raw, rows16);
            } else
#endif
            moe_wmma_down(L.d_type, D, FF, L.d_row, L.down_off, grp_ptr_d + bt.g0, c.grp_start.as<std::int32_t>() + (bt.g0 + b), c.ent_dst.as<std::int32_t>() + bt.e0, tk_d, bt.ntask, c.tpt, wmma_hb, c.rows.as<float>(), st_raw);
        } else
#endif
        bk::native_expert_grouped(L, grp_ptr_d + bt.g0, c.grp_start.as<std::int32_t>() + (bt.g0 + b), c.ngs.as<std::int32_t>() + b, c.ent_dst.as<std::int32_t>() + bt.e0,
                                  c.ent_tok.as<std::int32_t>() + bt.e0, ng, ne, c.q8.data(), c.exp_scratch.data(), c.rows.as<float>(), st_raw, ng);
        if (bt.ring_n > 0) cuda_ok(cudaEventRecord(c.compute_done[half], stream_), "compute done");
    }
    for (int g = 0; g < G; ++g)
        if (c.g_kind[static_cast<std::size_t>(g)] == 4) cuda_ok(cudaMemcpyAsync(c.g_dst[static_cast<std::size_t>(g)], c.g_ptr[static_cast<std::size_t>(g)], L.bytes, cudaMemcpyDeviceToDevice, stream_), "chunk layer-buffer fill");
    if (n_spec > 0 || n_pre > 0) {
        cuda_ok(cudaEventRecord(c.lb_free_ev, stream_), "layer buffer free");
        if (n_pre > 0) cuda_ok(cudaEventRecord(c.pre_free_ev[c.pre_cur], stream_), "pre buffer free");
        for (const int e : c.spec_list) c.spec_slot[static_cast<std::size_t>(e)] = -1;
        c.spec_list.clear();
    }
    prestage_layer(layer + 1, C);
    c.c0 = 0;
    c.nsb = 0;
    bool combined = false;
#if defined(STARLIGHT_FN_CUDA_MMA)
    if (sh16) {
        if (!rows16 || !moe_combine_fast_sh16(c.rows.data(), c.rw.as<float>(), c.sgl.as<float>(), c.shared.data(), c.moe_out.as<float>(), C, K, D, st_raw)) fail("moe_chunk: the fp16 shared expert needs the vectorised fp16-rows combine");
        combined = true;
    } else {
        combined = c.combine_v && moe_combine_fast(c.rows.data(), c.rw.as<float>(), c.sgl.as<float>(), c.shared.as<float>(), c.moe_out.as<float>(), C, K, D, rows16, st_raw);
    }
    if (!combined && rows16) fail("moe_chunk: fp16 rows need the vectorised combine (STARLIGHT_FN_COMBINE_V=0 with STARLIGHT_FN_ROWS16=1, or an unsupported geometry)");
#endif
    if (!combined) k::moe_combine(c.rows.as<float>(), c.rw.as<float>(), c.sgl.as<float>(), c.shared.as<float>(), c.moe_out.as<float>(), C, K, D, stream_);
    const double t_end = now_ms();

    c.st.groups += std::uint64_t(G);
    c.st.entries += std::uint64_t(e_total);
    c.st.batches += std::uint64_t(nb);
    c.st.streamed += n_streamed;
    c.st.streamed_bytes += (n_streamed + n_fill + std::uint64_t(n_spec) + std::uint64_t(n_pre)) * L.bytes;
    c.st.resident += n_resident;
    c.st.filled += n_fill_total;
    c.st.spec_staged += std::uint64_t(n_spec);
    c.st.spec_used += n_spec_used;
    c.st.pre_staged += std::uint64_t(n_pre);
    c.st.pre_used += n_pre_used;
    c.st.ms_wait_ids += t_post_sync - t_pre_sync;
    c.st.ms_plan += t_plan_end - t_post_sync;
    c.st.ms_stage += ms_stage;
    c.st.ms_issue += (t_spec0 - t_enter) + (t_end - t_plan_end - ms_stage);
}


#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
void Engine::loop1_draft_begin() {
    if (!spec_rollback_) fail("loop1_draft_begin: enable_spec_rollback() required");
    if (spec_active_) fail("loop1_draft_begin: cannot start while verify window is open");
    if (draft_state_saved_) fail("loop1_draft_begin: already inside a draft episode");
    if (tp_world_ > 1 && tp_rank_ == 0 && peer_) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        peer_->loop1_draft_begin();
    }
    const bool deep_pfx = [] {
        const char* e = std::getenv("STARLIGHT_FN_LOOP_DRAFT_DEEP_PREFIX");
        return e && e[0] == '1';
    }();
    for (int i = lb_; i < le_; ++i) {
        auto it = states_.find(i);
        if (it == states_.end()) continue;
        LayerState& st = *it->second;
        if (st.S.data()) {
            cuda_ok(cudaMemcpyAsync(st.S_snap.data(), st.S.data(), st.S.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 snap S");
            cuda_ok(cudaMemcpyAsync(st.conv_snap.data(), st.conv.data(), st.conv.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 snap conv");
        }
        if (st.ple_hist.data()) {
            cuda_ok(cudaMemcpyAsync(st.ple_snap.data(), st.ple_hist.data(), st.ple_hist.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 snap ple");
        }
        if (st.idx_ring.data()) {
            if (!st.idx_ring_snap.data()) st.idx_ring_snap = DeviceBuffer(st.idx_ring.size());
            cuda_ok(cudaMemcpyAsync(st.idx_ring_snap.data(), st.idx_ring.data(), st.idx_ring.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 snap idx_ring");
        }
    }
    if (deep_pfx && loop_adapter_ && loop_passes_ > 1) {
        const int p_last = loop_passes_ - 1;
        for (int i = loop_adapter_->core_start(); i < loop_adapter_->core_end(); ++i) {
            if (i < lb_ || i >= le_ || cfg_.is_qsa(i)) continue;
            auto it0 = states_.find(i);
            auto itL = states_.find(i + p_last * cfg_.L);
            if (it0 != states_.end() && itL != states_.end()) {
                LayerState& s0 = *it0->second;
                const LayerState& sL = *itL->second;
                if (s0.S.data() && sL.S.data()) {
                    cuda_ok(cudaMemcpyAsync(s0.S.data(), sL.S.data(), s0.S.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 deep_pfx S");
                    cuda_ok(cudaMemcpyAsync(s0.conv.data(), sL.conv.data(), s0.conv.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 deep_pfx conv");
                }
            }
        }
    }
    draft_hist_n_ = hist_.size();
    draft_last_eos_ = last_eos_;
    draft_state_saved_ = true;
}

void Engine::loop1_draft_step(float* x_dev, int pos0) {
    if (!draft_state_saved_) fail("loop1_draft_step without loop1_draft_begin");
    run_layers(x_dev, 1, pos0, 1, nullptr);
    ++loop_draft_steps_;
}

void Engine::loop1_draft_end() {
    if (!draft_state_saved_) return;
    if (tp_world_ > 1 && tp_rank_ == 0 && peer_) {
        tp_quiesce();
        DevScope ds(peer_->opt_.device);
        peer_->loop1_draft_end();
    }
    for (int i = lb_; i < le_; ++i) {
        auto it = states_.find(i);
        if (it == states_.end()) continue;
        LayerState& st = *it->second;
        if (st.S.data()) {
            cuda_ok(cudaMemcpyAsync(st.S.data(), st.S_snap.data(), st.S.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 restore S");
            cuda_ok(cudaMemcpyAsync(st.conv.data(), st.conv_snap.data(), st.conv.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 restore conv");
        }
        if (st.ple_hist.data()) {
            cuda_ok(cudaMemcpyAsync(st.ple_hist.data(), st.ple_snap.data(), st.ple_hist.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 restore ple");
        }
        if (st.idx_ring.data() && st.idx_ring_snap.data()) {
            cuda_ok(cudaMemcpyAsync(st.idx_ring.data(), st.idx_ring_snap.data(), st.idx_ring.size(), cudaMemcpyDeviceToDevice, stream_), "loop1 restore idx_ring");
        }
    }
    hist_.resize(draft_hist_n_);
    prev_eos_.resize(draft_hist_n_);
    last_eos_ = draft_last_eos_;
    draft_state_saved_ = false;
}

std::string Engine::loop_stats_line() const {
    if (!loop_adapter_ && loop_passes_ <= 1) return {};
    return "loop_adapter: passes=" + std::to_string(loop_passes_) +
           " cd_omega=" + std::to_string(loop_cd_omega_) +
           " calls=" + std::to_string(loop_calls_) +
           " loop1_draft_steps=" + std::to_string(loop_draft_steps_);
}
#endif

#include "engine_mtp.inc"
#include "engine_pp.inc"
#include "engine_tp.inc"
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
#include "engine_dflash.inc"
#endif
#include "engine_tp4_loan_guard.inc"

}
