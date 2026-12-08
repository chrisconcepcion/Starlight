#include "generator.h"
#include "ckpt_thin.h"
#include "host_alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <stdexcept>


namespace starlight::flash_next {

struct TtftTrace {
    bool on = false;
    int depth = 0;
    std::chrono::steady_clock::time_point last{}, first{};
    std::string line;
    TtftTrace() {
        const char* e = std::getenv("STARLIGHT_FN_TTFT_TRACE");
        on = e && e[0] && e[0] != '0';
    }
    void begin() {
        if (!on || depth++ > 0) return;
        first = last = std::chrono::steady_clock::now();
        line = "ttft_trace:";
    }
    void mark(const char* what) {
        if (!on) return;
        const auto n = std::chrono::steady_clock::now();
        char b[96];
        std::snprintf(b, sizeof(b), " %s %.1f |", what, std::chrono::duration<double, std::milli>(n - last).count());
        line += b;
        last = n;
    }
    int feeds = 0;
    void markf(int i, const char* what) {
        if (!on) return;
        char b[48];
        std::snprintf(b, sizeof(b), "f%d.%s", i, what);
        mark(b);
    }
    void end() {
        if (!on || --depth > 0) return;
        char b[64];
        std::snprintf(b, sizeof(b), " total %.1f ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first).count());
        std::fprintf(stderr, "%s%s\n", line.c_str(), b);
    }
};
static TtftTrace g_ttft;
struct TailPrefetch {
    Engine& e;
    bool on = false;
    TailPrefetch(Engine& eng, bool want) : e(eng) {
        static const bool enabled = [] { const char* v = std::getenv("STARLIGHT_FN_TAIL_PF"); return !(v && v[0] == '0'); }();
        if (want && enabled) { e.set_tail_prefetch(true); on = true; }
    }
    ~TailPrefetch() {
        if (!on) return;
        try { e.set_tail_prefetch(false); } catch (...) {}
    }
};
struct TtftScope {
    TtftScope() { g_ttft.begin(); }
    ~TtftScope() { g_ttft.end(); }
};


namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("generator: ") + what + ": " + cudaGetErrorString(e));
}
}

#define FN_HB_DECODE() ((void)0)
#define FN_HB_QUIET() ((void)0)

#if !defined(__HIP_PLATFORM_AMD__)
namespace {
void fc_lap(const char* what, int n) {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_FEED_TRACE"); return e && e[0] == '1'; }();
    if (!on) return;
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    std::fprintf(stderr, "feed_trace: %-30s +%8.1f ms  (n=%d)\n", what, std::chrono::duration<double, std::milli>(now - last).count(), n);
    last = now;
}
}
#define FC_LAP(what, n) fc_lap(what, n)
#else
#define FC_LAP(what, n) ((void)0)
#endif

Generator::Generator(Engine& engine) : eng_(engine) {
    const Config& c = eng_.config();
    ck(cudaSetDevice(eng_.options().device), "cudaSetDevice");
    ck(cudaMalloc(&x_dev_, std::size_t(k::kMaxT) * c.stream_elems() * sizeof(float)), "alloc x");
    ck(cudaMalloc(&logits_dev_, std::size_t(k::kMaxT) * c.vocab * sizeof(float)), "alloc logits");
    ck(cudaMalloc(&amax_val_, std::size_t(k::kMaxT) * k::kArgmaxBlocks * sizeof(float)), "alloc argmax values");
    ck(cudaMalloc(&amax_idx_, std::size_t(k::kMaxT) * k::kArgmaxBlocks * sizeof(int)), "alloc argmax indices");
    ck(cudaMalloc(&ids_dev_, std::size_t(k::kMaxT) * sizeof(int)), "alloc argmax ids");
    ck(cudaMalloc(&top1_dev_, std::size_t(k::kMaxT) * sizeof(float)), "alloc argmax values");
    ck(cudaHostAlloc(reinterpret_cast<void**>(&top1_h_), std::size_t(k::kMaxT) * sizeof(float), cudaHostAllocPortable), "alloc argmax values host");
    ck(cudaHostAlloc(reinterpret_cast<void**>(&ids_h_), std::size_t(k::kMaxT) * sizeof(std::int32_t), cudaHostAllocPortable), "alloc argmax ids host");
    ck(cudaMalloc(&valid_dev_, static_cast<std::size_t>(c.vocab)), "alloc valid mask");
    ck(cudaMemset(valid_dev_, 1, static_cast<std::size_t>(c.vocab)), "init valid mask");
    logits_h_.resize(c.vocab);
}

Generator::~Generator() {
    FN_HB_QUIET();
    if (x_dev_) cudaFree(x_dev_);
    if (logits_dev_) cudaFree(logits_dev_);
    if (valid_dev_) cudaFree(valid_dev_);
    if (amax_val_) cudaFree(amax_val_);
    if (amax_idx_) cudaFree(amax_idx_);
    if (ids_dev_) cudaFree(ids_dev_);
    if (ids_h_) cudaFreeHost(ids_h_);
    if (top1_dev_) cudaFree(top1_dev_);
    if (top1_h_) cudaFreeHost(top1_h_);
    if (topk_part_) cudaFree(topk_part_);
    if (topk_dev_) cudaFree(topk_dev_);
    if (topk_keys_h_) cudaFreeHost(topk_keys_h_);
}

void Generator::set_valid_mask(const std::vector<unsigned char>& valid) {
    const Config& c = eng_.config();
    if (valid.size() != static_cast<std::size_t>(c.vocab)) throw std::runtime_error("generator: the validity mask must have one byte per vocabulary id");
    if (!valid_dev_) ck(cudaMalloc(&valid_dev_, valid.size()), "alloc valid mask");
    ck(cudaMemcpy(valid_dev_, valid.data(), valid.size(), cudaMemcpyHostToDevice), "valid mask H2D");
    valid_h_ = valid;
    eng_.tp_set_valid(valid.data(), valid.size());
}

const std::int32_t* Generator::feed_window_argmax(const std::int32_t* tokens, int T, const k::ArgmaxExcl& excl) {
    if (T < 1 || T > k::kMaxT) throw std::runtime_error("generator: feed_window_argmax needs 1 <= T <= kMaxT");
    if (!valid_dev_) throw std::runtime_error("generator: feed_window_argmax before set_valid_mask");
    FN_HB_DECODE();
    const Config& c = eng_.config();
    const auto t0 = std::chrono::steady_clock::now();
    eng_.spec_begin(T);
    eng_.embed(tokens, T, x_dev_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
    eng_.final_logits(x_dev_, T, logits_dev_);
    k::argmax_rows(logits_dev_, T, c.vocab, valid_dev_, excl, amax_val_, amax_idx_, ids_dev_, eng_.stream(), top1_dev_);
    ck(cudaMemcpyAsync(ids_h_, ids_dev_, std::size_t(T) * sizeof(std::int32_t), cudaMemcpyDeviceToHost, eng_.stream()), "ids D2H");
    ck(cudaMemcpyAsync(top1_h_, top1_dev_, std::size_t(T) * sizeof(float), cudaMemcpyDeviceToHost, eng_.stream()), "top1 D2H");
    ck(cudaStreamSynchronize(eng_.stream()), "sync");
    spec_pos0_ = pos_;
    pos_ += T;
    std::memcpy(win_tok_, tokens, std::size_t(T) * sizeof(std::int32_t));
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ids_h_;
}

const float* Generator::feed_window_logits(const std::int32_t* tokens, int T) {
    if (T < 1 || T > k::kMaxT) throw std::runtime_error("generator: feed_window_logits needs 1 <= T <= kMaxT");
    FN_HB_DECODE();
    const Config& c = eng_.config();
    const auto t0 = std::chrono::steady_clock::now();
    eng_.spec_begin(T);
    eng_.embed(tokens, T, x_dev_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
    eng_.final_logits(x_dev_, T, logits_dev_);
    ck(cudaStreamSynchronize(eng_.stream()), "sync");
    window_logits_h_.resize(std::size_t(T) * c.vocab);
    ck(cudaMemcpy(window_logits_h_.data(), logits_dev_, window_logits_h_.size() * sizeof(float), cudaMemcpyDeviceToHost), "window logits D2H");
    spec_pos0_ = pos_;
    pos_ += T;
    std::memcpy(win_tok_, tokens, std::size_t(T) * sizeof(std::int32_t));
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return window_logits_h_.data();
}

void Generator::spec_commit(int m) {
    eng_.spec_commit(m);
    pos_ = spec_pos0_ + m + 1;
    if (mtp_) eng_.mtp_rows(x_dev_, win_tok_, m + 1, spec_pos0_);
}

void Generator::reset() {
    FN_HB_QUIET();
    eng_.reset();
    pos_ = 0;
}

const std::vector<float>& Generator::feed(const std::int32_t* tokens, int n, std::vector<float>* all_logits) {
    if (n < 1) throw std::runtime_error("generator: feed needs at least one token");
    TtftScope ttft_scope;
    const int ttft_i = ++g_ttft.feeds;
    if (n == 1) FN_HB_DECODE();
    else FN_HB_QUIET();
    const Config& c = eng_.config();
    const auto t0 = std::chrono::steady_clock::now();
    struct LoanScope {
        Engine& e;
        ~LoanScope() {
            try {
                e.prefill_end();
            } catch (...) {
            }
        }
    };
    FC_LAP("feed: entry", n);
    const int cap = all_logits ? 0 : eng_.prefill_begin(n, true);
    FC_LAP("feed: prefill_begin", n);
    LoanScope loan{eng_};
    struct CancelScope {
        Engine& e;
        explicit CancelScope(Engine& x, const std::atomic<bool>* c) noexcept : e(x) { e.set_prefill_cancel(c); }
        ~CancelScope() { e.set_prefill_cancel(nullptr); }
    } cancel_scope{eng_, cancel_};
    g_ttft.markf(ttft_i, "begin");
    struct SinkScope {
        Engine& e;
        bool on;
        ~SinkScope() {
            if (on) e.set_ckpt_sink({});
        }
    } sink_scope{eng_, false};
    if (record_ckpts_) {
        std::vector<PrefixCkpt>* const out = record_ckpts_;
        eng_.set_ckpt_sink([this, out](int pos, Engine::StateSnapshot&& snap) {
            PrefixCkpt ck;
            ck.pos = pos;
            auto st = std::make_shared<State>();
            st->eng_snap = std::move(snap);
            st->pos = pos;
            ck.st = std::move(st);
            out->push_back(std::move(ck));
        });
        sink_scope.on = true;
    }
    auto read_last = [&](int T) {
        if (topk_req_ && !topk_check_ && eng_.tp_topk_split(valid_dev_)) {
            eng_.final_topk(x_dev_, T, topk_request(T - 1, 1, topk_excl_));
            read_topk(nullptr, 1, topk_excl_, true);
            return;
        }
        eng_.final_logits(x_dev_, T, logits_dev_);
        if (topk_req_) {
            read_topk(logits_dev_ + std::size_t(T - 1) * c.vocab, 1, topk_excl_);
            return;
        }
        if (argmax_req_) {
            k::argmax_rows(logits_dev_ + std::size_t(T - 1) * c.vocab, 1, c.vocab, valid_dev_, argmax_excl_, amax_val_, amax_idx_, ids_dev_, eng_.stream(), top1_dev_);
            ck(cudaMemcpyAsync(ids_h_, ids_dev_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, eng_.stream()), "ids D2H");
            ck(cudaMemcpyAsync(top1_h_, top1_dev_, sizeof(float), cudaMemcpyDeviceToHost, eng_.stream()), "top1 D2H");
            ck(cudaStreamSynchronize(eng_.stream()), "sync");
            return;
        }
        ck(cudaStreamSynchronize(eng_.stream()), "sync");
        ck(cudaMemcpy(logits_h_.data(), logits_dev_ + std::size_t(T - 1) * c.vocab, logits_h_.size() * sizeof(float), cudaMemcpyDeviceToHost), "logits D2H");
    };
    int c0 = 0;
#if defined(STARLIGHT_FN_CUDA_DFLASH)
    static const int tap_tail = [] { const char* e = std::getenv("STARLIGHT_FN_DFLASH_TAIL"); return e ? std::atoi(e) : 0; }();
#endif
    while (c0 < n) {
        if (cancel_ && cancel_->load(std::memory_order_relaxed)) {
            eng_.prefill_flush();
            throw PrefillCancelled(pos_);
        }
        if (cap >= 2 * k::kMaxT && n - c0 >= 2 * k::kMaxT) {
#if defined(STARLIGHT_FN_CUDA_DFLASH)
            if (tap_tail > 0) {
                const int room = n - c0 - tap_tail;
                if (room < 2 * k::kMaxT) goto tap_decode_slice;
                const int Ct = std::min(cap, (room / k::kMaxT) * k::kMaxT);
                int T_tail = 0;
                eng_.ple_next_chunk(tokens + c0 + Ct, 0);
                eng_.prefill_chunk(tokens + c0, Ct, pos_, x_dev_, &T_tail);
                pos_ += Ct;
                c0 += Ct;
                continue;
            }
#endif
            const int C = std::min(cap, n - c0);
            const int rest = n - c0 - C;
            int T_last = 0;
            eng_.ple_next_chunk(tokens + c0 + C, rest >= 2 * k::kMaxT ? std::min(cap, rest) : 0);
            if (!eng_.prefill_chunk(tokens + c0, C, pos_, x_dev_, &T_last, rest < 2 * k::kMaxT, record_ckpts_ != nullptr && rest > 0)) {
                eng_.prefill_flush();
                throw PrefillCancelled(pos_);
            }
            g_ttft.markf(ttft_i, "chunk");
            pos_ += C;
            c0 += C;
            if (c0 == n && !skip_last_logits_) read_last(T_last);
            continue;
        }
#if defined(STARLIGHT_FN_CUDA_DFLASH)
    tap_decode_slice:
#endif
        eng_.prefill_flush();
        const int T = std::min(k::kMaxT, n - c0);
        {
            TailPrefetch tail_pf(eng_, !all_logits);
            eng_.embed(tokens + c0, T, x_dev_);
        #if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
        }
        pos_ += T;
        if (mtp_) eng_.mtp_rows(x_dev_, tokens + c0, T, pos_ - T);
        c0 += T;
        if (all_logits) {
            eng_.final_logits(x_dev_, T, logits_dev_);
            ck(cudaStreamSynchronize(eng_.stream()), "sync");
            const std::size_t at = all_logits->size();
            all_logits->resize(at + std::size_t(T) * c.vocab);
            ck(cudaMemcpy(all_logits->data() + at, logits_dev_, std::size_t(T) * c.vocab * sizeof(float), cudaMemcpyDeviceToHost), "all logits D2H");
        } else if (c0 == n && !skip_last_logits_) {
            read_last(T);
        }
    }
    g_ttft.markf(ttft_i, "loop+last");
    FC_LAP("feed: layers done", n);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return logits_h_;
}

void Generator::score_chunked(const std::int32_t* tokens, int n, int first, int domain, std::vector<ScoreRow>& rows, KlRef* save, const KlRef* ref) {
    if (n < 2) throw std::runtime_error("generator: score_chunked needs at least two tokens");
    FN_HB_QUIET();
    if (first < 0 || first > n - 2) throw std::runtime_error("generator: score_chunked: `first` must lie in 0 .. n-2");
    const Config& c = eng_.config();
    if (domain < 1 || domain > c.vocab) throw std::runtime_error("generator: score_chunked: domain must lie in 1 .. vocab");
    const int V = c.vocab;
    const int m = n - 1 - first;
    int Ksave = 0, Kref = 0;
    if (save) {
        Ksave = save->K > 0 ? save->K : k::kTopkMax;
        if (Ksave > k::kTopkMax) throw std::runtime_error("generator: score_chunked: the KL reference K must lie in 1 .. 64");
    }
    if (ref) {
        Kref = ref->K;
        if (Kref < 1 || Kref > k::kTopkMax || ref->ids.size() != std::size_t(m) * Kref || ref->lp.size() != std::size_t(m) * Kref)
            throw std::runtime_error("generator: score_chunked: the KL reference does not match this text (rows or K)");
    }
    const int S = c.stream_elems();
    const auto t0 = std::chrono::steady_clock::now();
    struct LoanScope {
        Engine& e;
        ~LoanScope() {
            try {
                e.prefill_end();
            } catch (...) {
            }
        }
    };
    const int cap = eng_.prefill_begin(n);
    LoanScope loan{eng_};
    struct CancelScope {
        Engine& e;
        explicit CancelScope(Engine& x, const std::atomic<bool>* c) noexcept : e(x) { e.set_prefill_cancel(c); }
        ~CancelScope() { e.set_prefill_cancel(nullptr); }
    } cancel_scope{eng_, cancel_};
    struct Dev {
        std::int32_t* tgt = nullptr;
        float* nll = nullptr;
        std::int32_t* top1 = nullptr;
        float* p1 = nullptr;
        float* kl = nullptr;
        float* dp0 = nullptr;
        std::int32_t* ref_ids = nullptr;
        float* ref_lp = nullptr;
        unsigned char* valid = nullptr;
        unsigned long long* tk_part = nullptr;
        unsigned long long* tk_out = nullptr;
        ~Dev() {
            for (void* q : {static_cast<void*>(tgt), static_cast<void*>(nll), static_cast<void*>(top1), static_cast<void*>(p1), static_cast<void*>(kl), static_cast<void*>(dp0), static_cast<void*>(ref_ids),
                            static_cast<void*>(ref_lp), static_cast<void*>(valid), static_cast<void*>(tk_part), static_cast<void*>(tk_out)})
                if (q) cudaFree(q);
        }
    } d;
    ck(cudaMalloc(&d.tgt, std::size_t(n + 1) * sizeof(std::int32_t)), "alloc score targets");
    ck(cudaMalloc(&d.nll, std::size_t(n) * sizeof(float)), "alloc score nll");
    ck(cudaMalloc(&d.top1, std::size_t(n) * sizeof(std::int32_t)), "alloc score top1");
    ck(cudaMalloc(&d.p1, std::size_t(n) * sizeof(float)), "alloc score p1");
    std::vector<std::int32_t> tgt_h(tokens, tokens + n);
    tgt_h.push_back(-1);
    ck(cudaMemcpy(d.tgt, tgt_h.data(), tgt_h.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice), "score targets H2D");
    ck(cudaMemset(d.nll, 0, std::size_t(n) * sizeof(float)), "score nll memset");
    if (ref) {
        ck(cudaMalloc(&d.kl, std::size_t(n) * sizeof(float)), "alloc score kl");
        ck(cudaMalloc(&d.dp0, std::size_t(n) * sizeof(float)), "alloc score dp0");
        ck(cudaMalloc(&d.ref_ids, std::size_t(n) * Kref * sizeof(std::int32_t)), "alloc KL reference ids");
        ck(cudaMalloc(&d.ref_lp, std::size_t(n) * Kref * sizeof(float)), "alloc KL reference log-probs");
        ck(cudaMemset(d.ref_ids, 0, std::size_t(n) * Kref * sizeof(std::int32_t)), "KL reference ids memset");
        ck(cudaMemset(d.ref_lp, 0, std::size_t(n) * Kref * sizeof(float)), "KL reference log-probs memset");
        ck(cudaMemcpy(d.ref_ids + std::size_t(first) * Kref, ref->ids.data(), ref->ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice), "KL reference ids H2D");
        ck(cudaMemcpy(d.ref_lp + std::size_t(first) * Kref, ref->lp.data(), ref->lp.size() * sizeof(float), cudaMemcpyHostToDevice), "KL reference log-probs H2D");
    }
    if (save) {
        std::vector<unsigned char> vm(V, 0);
        std::fill(vm.begin(), vm.begin() + domain, static_cast<unsigned char>(1));
        ck(cudaMalloc(&d.valid, std::size_t(V)), "alloc top-K mask");
        ck(cudaMemcpy(d.valid, vm.data(), vm.size(), cudaMemcpyHostToDevice), "top-K mask H2D");
        ck(cudaMalloc(&d.tk_part, std::size_t(k::kMaxT) * k::kTopkBlocks * k::kTopkMax * sizeof(unsigned long long)), "alloc top-K scratch");
        ck(cudaMalloc(&d.tk_out, std::size_t(n) * k::kTopkMax * sizeof(unsigned long long)), "alloc top-K record");
        ck(cudaMemset(d.tk_out, 0, std::size_t(n) * k::kTopkMax * sizeof(unsigned long long)), "top-K record memset");
    }
    auto score_slice = [&](const float* xs, int T, int row0) {
        eng_.final_logits(xs, T, logits_dev_);
        if (ref)
            k::nll_kl_rows(logits_dev_, T, V, domain, d.tgt + row0 + 1, d.ref_ids + std::size_t(row0) * Kref, d.ref_lp + std::size_t(row0) * Kref, Kref, d.nll + row0, d.top1 + row0, d.p1 + row0, d.kl + row0,
                           d.dp0 + row0, eng_.stream());
        else
            k::nll_rows(logits_dev_, T, V, domain, d.tgt + row0 + 1, d.nll + row0, d.top1 + row0, d.p1 + row0, eng_.stream());
        if (save) k::topk_rows(logits_dev_, T, V, d.valid, k::ArgmaxExcl{}, Ksave, d.tk_part, d.tk_out + std::size_t(row0) * k::kTopkMax, eng_.stream());
    };
    static const bool decode1 = std::getenv("STARLIGHT_FN_SCORE_DECODE") && std::getenv("STARLIGHT_FN_SCORE_DECODE")[0] == '1';
    const int stage1_end = decode1 ? first : n;
    int c0 = 0;
    while (c0 < stage1_end) {
        if (cap >= 2 * k::kMaxT && stage1_end - c0 >= 2 * k::kMaxT) {
            const int C = std::min(cap, stage1_end - c0);
            int T_last = 0;
            {
                const int rest = stage1_end - c0 - C;
                eng_.ple_next_chunk(tokens + c0 + C, rest >= 2 * k::kMaxT ? std::min(cap, rest) : 0);
            }
            eng_.prefill_chunk(tokens + c0, C, pos_, x_dev_, &T_last);
            pos_ += C;
            if (c0 + C > first) {
                const float* xs = eng_.chunk_streams();
                if (!xs) throw std::runtime_error("generator: score_chunked: the chunk streams are not available");
                for (int s0 = 0; s0 < C; s0 += k::kMaxT) {
                    const int T = std::min(k::kMaxT, C - s0);
                    if (c0 + s0 + T <= first) continue;
                    score_slice(xs + std::size_t(s0) * S, T, c0 + s0);
                }
            }
            c0 += C;
            continue;
        }
        const int T = std::min(k::kMaxT, stage1_end - c0);
        eng_.embed(tokens + c0, T, x_dev_);
    #if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
        pos_ += T;
        if (c0 + T > first) score_slice(x_dev_, T, c0);
        c0 += T;
    }
    if (decode1) {
        eng_.prefill_end();
#if defined(STARLIGHT_FN_CUDA_SCORE_WINDOW)
        static const int win = [] {
            const char* e = std::getenv("STARLIGHT_FN_SCORE_WINDOW");
            const int v = e ? std::atoi(e) : 1;
            return v < 1 ? 1 : (v > k::kMaxT ? k::kMaxT : v);
        }();
        for (int p = first; p < n; p += win) {
            const int T = std::min(win, n - p);
            eng_.embed(tokens + p, T, x_dev_);
        #if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
            pos_ += T;
            score_slice(x_dev_, T, p);
        }
#else
        for (int p = first; p < n; ++p) {
            eng_.embed(tokens + p, 1, x_dev_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
            eng_.run_layers(x_dev_, 1, pos_);
#else
            for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, 1, pos_);
#endif
            pos_ += 1;
            score_slice(x_dev_, 1, p);
        }
#endif
    }
    ck(cudaStreamSynchronize(eng_.stream()), "sync");
    std::vector<float> nll_h(m), p1_h(m);
    std::vector<std::int32_t> top1_h(m);
    ck(cudaMemcpy(nll_h.data(), d.nll + first, std::size_t(m) * sizeof(float), cudaMemcpyDeviceToHost), "score nll D2H");
    ck(cudaMemcpy(top1_h.data(), d.top1 + first, std::size_t(m) * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "score top1 D2H");
    ck(cudaMemcpy(p1_h.data(), d.p1 + first, std::size_t(m) * sizeof(float), cudaMemcpyDeviceToHost), "score p1 D2H");
    rows.resize(m);
    for (int i = 0; i < m; ++i) {
        rows[i] = ScoreRow{};
        rows[i].nll = nll_h[i];
        rows[i].p1 = p1_h[i];
        rows[i].top1 = top1_h[i];
    }
    if (ref) {
        std::vector<float> kl_h(m), dp0_h(m);
        ck(cudaMemcpy(kl_h.data(), d.kl + first, std::size_t(m) * sizeof(float), cudaMemcpyDeviceToHost), "score kl D2H");
        ck(cudaMemcpy(dp0_h.data(), d.dp0 + first, std::size_t(m) * sizeof(float), cudaMemcpyDeviceToHost), "score dp0 D2H");
        for (int i = 0; i < m; ++i) {
            rows[i].kl = kl_h[i];
            rows[i].dp0 = dp0_h[i];
        }
    }
    if (save) {
        std::vector<unsigned long long> keys(std::size_t(m) * k::kTopkMax);
        ck(cudaMemcpy(keys.data(), d.tk_out + std::size_t(first) * k::kTopkMax, keys.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "top-K record D2H");
        save->K = Ksave;
        save->ids.assign(std::size_t(m) * Ksave, 0);
        save->lp.assign(std::size_t(m) * Ksave, 0.f);
        for (int i = 0; i < m; ++i) {
            const unsigned long long* kr = keys.data() + std::size_t(i) * k::kTopkMax;
            int id0 = 0;
            float mx = 0.f;
            if (!k::topk_key_decode(kr[0], &id0, &mx) || !(p1_h[i] > 0.f)) throw std::runtime_error("generator: score_chunked: a row has no top-K candidate");
            const double lse = double(mx) - std::log(double(p1_h[i]));
            for (int j = 0; j < Ksave; ++j) {
                int id = 0;
                float lg = 0.f;
                if (!k::topk_key_decode(kr[j], &id, &lg)) throw std::runtime_error("generator: score_chunked: fewer than K top-K candidates in a row");
                save->ids[std::size_t(i) * Ksave + j] = id;
                save->lp[std::size_t(i) * Ksave + j] = static_cast<float>(double(lg) - lse);
            }
        }
    }
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

const float* Generator::feed_window(const std::int32_t* tokens, int T) {
    if (T < 1 || T > k::kMaxT) throw std::runtime_error("generator: feed_window needs 1 <= T <= kMaxT");
    FN_HB_DECODE();
    const Config& c = eng_.config();
    const auto t0 = std::chrono::steady_clock::now();
    eng_.embed(tokens, T, x_dev_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
    pos_ += T;
    eng_.final_logits(x_dev_, T, logits_dev_);
    ck(cudaStreamSynchronize(eng_.stream()), "sync");
    window_logits_h_.resize(std::size_t(T) * c.vocab);
    ck(cudaMemcpy(window_logits_h_.data(), logits_dev_, window_logits_h_.size() * sizeof(float), cudaMemcpyDeviceToHost), "window logits D2H");
    std::memcpy(logits_h_.data(), window_logits_h_.data() + std::size_t(T - 1) * c.vocab, c.vocab * sizeof(float));
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return window_logits_h_.data();
}

void Generator::set_topk(int K) {
    if (K < 0 || K > k::kTopkMax) throw std::runtime_error("generator: set_topk needs 0 <= K <= kTopkMax");
    topk_K_ = K;
    topk_check_ = std::getenv("STARLIGHT_FN_TOPK_CHECK") != nullptr && std::string(std::getenv("STARLIGHT_FN_TOPK_CHECK")) != "0";
    if (K > 0 && !topk_part_) {
        ck(cudaMalloc(&topk_part_, std::size_t(k::kMaxT) * k::kTopkBlocks * k::kTopkMax * sizeof(unsigned long long)), "alloc topk partials");
        ck(cudaMalloc(&topk_dev_, std::size_t(k::kMaxT) * k::kTopkMax * sizeof(unsigned long long)), "alloc topk keys");
        ck(cudaHostAlloc(reinterpret_cast<void**>(&topk_keys_h_), std::size_t(k::kMaxT) * k::kTopkMax * sizeof(unsigned long long), cudaHostAllocPortable), "alloc topk keys host");
    }
}

void Generator::read_topk(const float* dev_logits, int rows, const k::ArgmaxExcl& excl, bool keys_ready) {
    const Config& c = eng_.config();
    if (topk_K_ <= 0 || !valid_dev_) throw std::runtime_error("generator: top-K read-out before set_topk / set_valid_mask");
    if (keys_ready && topk_check_) throw std::runtime_error("generator: STARLIGHT_FN_TOPK_CHECK needs the logits rows (read_topk with keys_ready)");
    if (!keys_ready) k::topk_rows(dev_logits, rows, c.vocab, valid_dev_, excl, topk_K_, topk_part_, topk_dev_, eng_.stream());
    ck(cudaMemcpyAsync(topk_keys_h_, topk_dev_, std::size_t(rows) * k::kTopkMax * sizeof(unsigned long long), cudaMemcpyDeviceToHost, eng_.stream()), "topk keys D2H");
    std::vector<float> chk;
    if (topk_check_) {
        chk.resize(std::size_t(rows) * c.vocab);
        ck(cudaMemcpyAsync(chk.data(), dev_logits, chk.size() * sizeof(float), cudaMemcpyDeviceToHost, eng_.stream()), "topk check logits D2H");
    }
    ck(cudaStreamSynchronize(eng_.stream()), "sync");
    topk_.rows = rows;
    for (int r = 0; r < rows; ++r) {
        int n = 0;
        for (int j = 0; j < topk_K_; ++j) {
            int id;
            float lg;
            if (!k::topk_key_decode(topk_keys_h_[std::size_t(r) * k::kTopkMax + j], &id, &lg)) break;
            topk_.id[r][n] = id;
            topk_.logit[r][n] = lg;
            ++n;
        }
        topk_.n[r] = n;
        if (topk_check_) {
            const float* lg = chk.data() + std::size_t(r) * c.vocab;
            std::vector<int> idx;
            for (int i = 0; i < c.vocab; ++i) {
                bool ok = lg[i] == lg[i] && (i < static_cast<int>(valid_h_.size()) && valid_h_[i]);
                for (int e = 0; e < excl.n; ++e) ok = ok && i != excl.id[e];
                if (ok) idx.push_back(i);
            }
            const int kk = std::min<int>(topk_K_, static_cast<int>(idx.size()));
            std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            bool same = kk == n;
            for (int j = 0; same && j < kk; ++j) same = idx[j] == topk_.id[r][j] && lg[idx[j]] == topk_.logit[r][j];
            if (!same) {
                std::string msg = "generator: device top-K differs from the host ranking (row " + std::to_string(r) + "): host";
                for (int j = 0; j < std::min(kk, 6); ++j) msg += " " + std::to_string(idx[j]) + ":" + std::to_string(lg[idx[j]]);
                msg += " | device (n=" + std::to_string(n) + ")";
                for (int j = 0; j < std::min(n, 6); ++j) msg += " " + std::to_string(topk_.id[r][j]) + ":" + std::to_string(topk_.logit[r][j]);
                throw std::runtime_error(msg);
            }
        }
    }
}

Engine::TopkReq Generator::topk_request(int row0, int rows, const k::ArgmaxExcl& excl) const {
    Engine::TopkReq q;
    q.K = topk_K_;
    q.row0 = row0;
    q.rows = rows;
    q.valid = valid_dev_;
    q.excl = excl;
    q.part = topk_part_;
    q.out = topk_dev_;
    q.logits = logits_dev_;
    return q;
}

const Generator::TopK& Generator::feed_topk(const std::int32_t* tokens, int n, const k::ArgmaxExcl& excl) {
    if (topk_K_ <= 0) throw std::runtime_error("generator: feed_topk before set_topk");
    topk_req_ = true;
    topk_excl_ = excl;
    struct Reset {
        bool& f;
        ~Reset() { f = false; }
    } reset{topk_req_};
    feed(tokens, n);
    return topk_;
}

int Generator::feed_argmax(const std::int32_t* tokens, int n, const k::ArgmaxExcl& excl) {
    if (!valid_dev_) throw std::runtime_error("generator: feed_argmax before set_valid_mask");
    argmax_req_ = true;
    argmax_excl_ = excl;
    struct Reset {
        Generator& g;
        ~Reset() {
            g.argmax_req_ = false;
        }
    } reset{*this};
    feed(tokens, n);
    return ids_h_[0];
}

const Generator::TopK& Generator::feed_window_topk(const std::int32_t* tokens, int T, const k::ArgmaxExcl& excl) {
    if (T < 1 || T > k::kMaxT) throw std::runtime_error("generator: feed_window_topk needs 1 <= T <= kMaxT");
    FN_HB_DECODE();
    const Config& c = eng_.config();
    const auto t0 = std::chrono::steady_clock::now();
    eng_.spec_begin(T);
    eng_.embed(tokens, T, x_dev_);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    eng_.run_layers(x_dev_, T, pos_);
#else
    for (int i = 0; i < c.L; ++i) eng_.layer(i, x_dev_, T, pos_);
#endif
    if (!topk_check_ && eng_.tp_topk_split(valid_dev_)) {
        eng_.final_topk(x_dev_, T, topk_request(0, T, excl));
        read_topk(nullptr, T, excl, true);
    } else {
        eng_.final_logits(x_dev_, T, logits_dev_);
        read_topk(logits_dev_, T, excl);
    }
    spec_pos0_ = pos_;
    pos_ += T;
    std::memcpy(win_tok_, tokens, std::size_t(T) * sizeof(std::int32_t));
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return topk_;
}

int Generator::sample_topk_at(const TopK& t, int row, const SamplerOptions& o, std::uint64_t index) {
    const int n = t.n[row];
    if (n <= 0) return -1;
    return sample_from_ranked_c(t.id[row], t.logit[row], n, o, o.seed, index);
}

int Generator::sample_topk(const TopK& t, int row, const SamplerOptions& o) {
    if (!rng_seeded_) {
        rng_.seed(o.seed);
        rng_seeded_ = true;
    }
    const int n = t.n[row];
    if (n <= 0) return -1;
    return sample_from_ranked(t.id[row], t.logit[row], n, o, rng_);
}

Generator::State Generator::save_state() {
    FN_HB_QUIET();
    State s;
    s.eng_snap = eng_.save_snapshot();
    s.pos = pos_;
    s.logits_h = logits_h_;
    return s;
}

void Generator::restore_state(const State& s) {
    FN_HB_QUIET();
    eng_.restore_snapshot(s.eng_snap);
    pos_ = s.pos;
    if (!s.logits_h.empty()) logits_h_ = s.logits_h;
}

void Generator::clear_prefix_cache() {
    cached_prefix_tokens_.clear();
    prefix_ckpts_.clear();
    has_prefix_cache_ = false;
    stashes_.clear();
    prefix_stats_.stashed = 0;
}

void Generator::clear_lane_prefix_cache() {
    cached_prefix_tokens_.clear();
    prefix_ckpts_.clear();
    has_prefix_cache_ = false;
}

namespace {
double mem_available_gib() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    double gib = -1;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            gib = double(kb) / 1048576.0;
            break;
        }
    }
    std::fclose(f);
    return gib;
}
}

double Generator::SeqStash::bytes() const {
    double b = double(kv_bytes) + double(tokens.size()) * sizeof(std::int32_t);
    for (const auto& c : ckpts) b += double(c.st->eng_snap.bytes()) + double(c.st->logits_h.size()) * sizeof(float);
    return b;
}

int Generator::pick_ckpt(const std::vector<std::int32_t>& ctoks, const std::vector<PrefixCkpt>& cks, const std::int32_t* tokens, int n, int* common_out) {
    int common = 0;
    const int lim = std::min<int>(n, static_cast<int>(ctoks.size()));
    while (common < lim && tokens[common] == ctoks[static_cast<std::size_t>(common)]) ++common;
    *common_out = common;
    for (int i = static_cast<int>(cks.size()) - 1; i >= 0; --i) {
        const PrefixCkpt& c = cks[static_cast<std::size_t>(i)];
        if (c.pos <= common && (c.pos < n || !c.st->logits_h.empty())) return i;
    }
    return -1;
}

bool Generator::stash_live() {
    FN_HB_QUIET();
    const int len = static_cast<int>(cached_prefix_tokens_.size());
    if (!has_prefix_cache_ || len < 1 || stash_max_ <= 0) return false;
    SeqStash s;
    s.kv_bytes = eng_.kv_stash_bytes(len);
    const double need = double(s.kv_bytes);
    const double avail = mem_available_gib();
    if (avail >= 0 && avail * 1073741824.0 < need + 8.0 * 1073741824.0) {
        std::fprintf(stderr, "flash_next: stash: %.2f GiB of rows do not fit (MemAvailable %.1f GiB, 8 GiB kept): the old sequence is dropped\n", need / 1073741824.0, avail);
        return false;
    }
    try {
        s.kv.reset(new std::uint8_t[s.kv_bytes]);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "flash_next: stash: could not allocate %.2f GiB: the old sequence is dropped\n", need / 1073741824.0);
        return false;
    }
    eng_.kv_export(len, s.kv.get());
    s.tokens = cached_prefix_tokens_;
    s.ckpts = prefix_ckpts_;
    s.tick = ++stash_tick_;
    stashes_.push_back(std::move(s));
    auto total = [&] { double t = 0; for (const auto& x : stashes_) t += x.bytes(); return t; };
    while (stashes_.size() > static_cast<std::size_t>(stash_max_) || (stashes_.size() > 1 && total() > stash_cap_gib_ * 1073741824.0)) {
        std::size_t victim = 0;
        for (std::size_t i = 1; i + 1 < stashes_.size(); ++i)
            if (stashes_[i].tick < stashes_[victim].tick) victim = i;
        stashes_.erase(stashes_.begin() + static_cast<std::ptrdiff_t>(victim));
    }
    prefix_stats_.stashed = static_cast<int>(stashes_.size());
    return true;
}

void Generator::stash_plan(const std::int32_t* tokens, int n) {
    if (!stash_env_) {
        stash_env_ = true;
        if (const char* e = std::getenv("STARLIGHT_FN_STASH_MAX")) stash_max_ = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("STARLIGHT_FN_STASH_GIB")) stash_cap_gib_ = std::max(0.1, std::atof(e));
        if (const char* e = std::getenv("STARLIGHT_FN_STASH_MIN_TOKENS")) stash_min_tokens_ = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("STARLIGHT_FN_STASH_MIN_LOST")) stash_min_lost_ = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("STARLIGHT_FN_STASH_MARGIN")) stash_margin_ = std::max(0, std::atoi(e));
    }
    if (stash_max_ <= 0) return;
    int common_l = 0;
    const int use_l = has_prefix_cache_ ? pick_ckpt(cached_prefix_tokens_, prefix_ckpts_, tokens, n, &common_l) : -1;
    const int rp_l = use_l >= 0 ? prefix_ckpts_[static_cast<std::size_t>(use_l)].pos : 0;
    const int live_len = has_prefix_cache_ ? static_cast<int>(cached_prefix_tokens_.size()) : 0;

    int best = -1, best_use = -1, best_rp = rp_l + stash_margin_;
    for (std::size_t i = 0; i < stashes_.size(); ++i) {
        int c = 0;
        const int u = pick_ckpt(stashes_[i].tokens, stashes_[i].ckpts, tokens, n, &c);
        const int rp = u >= 0 ? stashes_[i].ckpts[static_cast<std::size_t>(u)].pos : 0;
        if (rp > best_rp) {
            best = static_cast<int>(i);
            best_use = u;
            best_rp = rp;
        }
    }
    if (best >= 0) {
        SeqStash in = std::move(stashes_[static_cast<std::size_t>(best)]);
        stashes_.erase(stashes_.begin() + best);
        const int in_len = static_cast<int>(in.tokens.size());
        const bool kept = live_len >= stash_min_tokens_ && stash_live();
        eng_.kv_import(best_rp, in_len, in.kv.get());
        cached_prefix_tokens_ = std::move(in.tokens);
        prefix_ckpts_ = std::move(in.ckpts);
        has_prefix_cache_ = true;
        prefix_stats_.stash = 2;
        prefix_stats_.stashed = static_cast<int>(stashes_.size());
        std::fprintf(stderr, "flash_next: stash: swapped in a sequence of %d tokens (restoring at %d; the live one of %d tokens %s)\n", in_len, best_rp, live_len, kept ? "was stashed" : "was dropped");
        (void)best_use;
        return;
    }
    if (live_len >= stash_min_tokens_ && live_len - rp_l >= stash_min_lost_ && stash_live()) {
        prefix_stats_.stash = 1;
        std::fprintf(stderr, "flash_next: stash: the live sequence of %d tokens is kept in host memory (this request shares %d of them; %d stashed)\n", live_len, common_l, int(stashes_.size()));
    }
}

void Generator::cancel_keep(int at) {
    const int keep = prefix_ckpts_.empty() ? 0 : prefix_ckpts_.back().pos;
    prefix_stats_.cancelled_at = at;
    prefix_stats_.kept = keep;
    if (keep <= 0) {
        cached_prefix_tokens_.clear();
        prefix_ckpts_.clear();
        has_prefix_cache_ = false;
        prefix_stats_.checkpoints = 0;
        return;
    }
    if (static_cast<std::size_t>(keep) < cached_prefix_tokens_.size()) cached_prefix_tokens_.resize(static_cast<std::size_t>(keep));
    prefix_stats_.checkpoints = static_cast<int>(prefix_ckpts_.size());
}

void Generator::thin_prefix_ckpts() {
    if (!ckpt_env_) {
        ckpt_env_ = true;
        if (const char* e = std::getenv("STARLIGHT_FN_CKPT_SPACING")) ckpt_spacing_ = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("STARLIGHT_FN_CKPT_RECENT")) ckpt_recent_ = std::max(2, std::atoi(e));
    }
    prefix_stats_.dropped = 0;
    if (ckpt_spacing_ <= 0 || prefix_ckpts_.size() < 3) return;
    std::vector<int> pos;
    pos.reserve(prefix_ckpts_.size());
    for (const auto& c : prefix_ckpts_) pos.push_back(c.pos);
    const std::vector<bool> keep = thin_checkpoints(pos, ckpt_spacing_, ckpt_recent_);
    std::size_t w = 0;
    for (std::size_t i = 0; i < prefix_ckpts_.size(); ++i) {
        if (!keep[i]) continue;
        if (w != i) prefix_ckpts_[w] = std::move(prefix_ckpts_[i]);
        ++w;
    }
    prefix_stats_.dropped = static_cast<int>(prefix_ckpts_.size() - w);
    prefix_ckpts_.resize(w);
}

const std::vector<float>& Generator::feed_cached(const std::int32_t* tokens, int n, int mark, const std::int32_t* feed_tokens) {
    if (n < 1) throw std::runtime_error("generator: feed_cached needs at least one token");
    TtftScope ttft_scope;
    g_ttft.feeds = 0;
    const std::int32_t* const fed = feed_tokens ? feed_tokens : tokens;
    const auto t0 = std::chrono::steady_clock::now();
    FC_LAP("feed_cached: begin", n);
    prefix_stats_.stash = 0;
    prefix_stats_.stash_ms = 0;
    prefix_stats_.cancelled_at = -1;
    prefix_stats_.kept = 0;
    try {
        stash_plan(tokens, n);
    } catch (...) {
        clear_prefix_cache();
        throw;
    }
    prefix_stats_.stash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_ttft.mark("stash_plan");
    FC_LAP("feed_cached: stash_plan", n);

    int common = 0;
    const int use = has_prefix_cache_ ? pick_ckpt(cached_prefix_tokens_, prefix_ckpts_, tokens, n, &common) : -1;
    int start = 0;
    if (use >= 0) {
        restore_state(*prefix_ckpts_[static_cast<std::size_t>(use)].st);
        start = prefix_ckpts_[static_cast<std::size_t>(use)].pos;
        prefix_ckpts_.resize(static_cast<std::size_t>(use) + 1);
    } else {
        reset();
        prefix_ckpts_.clear();
    }
    g_ttft.mark("reset/restore");
    FC_LAP("feed_cached: restore/reset", n);
    prefix_stats_.common = common;
    prefix_stats_.restored_pos = use >= 0 ? start : -1;
    cached_prefix_tokens_.assign(tokens, tokens + n);
    has_prefix_cache_ = true;

    if (start < n) {
        record_ckpts_ = &prefix_ckpts_;
        try {
            if (mark > start && mark < n) {
                feed(fed + start, mark - start);
                g_ttft.mark("feed1.ret");
                FC_LAP("feed_cached: feed #1 returned", mark - start);
                FN_HB_QUIET();
                PrefixCkpt mk;
                mk.pos = pos_;
                auto st = std::make_shared<State>();
                st->eng_snap = eng_.save_snapshot();
                st->pos = pos_;
                mk.st = std::move(st);
                prefix_ckpts_.push_back(std::move(mk));
                g_ttft.mark("mark_snap");
                FC_LAP("feed_cached: mark snapshot", n);
                feed(fed + mark, n - mark);
                g_ttft.mark("feed2.ret");
                FC_LAP("feed_cached: feed #2 returned", n - mark);
            } else {
                feed(fed + start, n - start);
                FC_LAP("feed_cached: feed returned", n - start);
            }
        } catch (const PrefillCancelled& pc) {
            record_ckpts_ = nullptr;
            cancel_keep(pc.pos);
            throw;
        } catch (...) {
            record_ckpts_ = nullptr;
            clear_prefix_cache();
            throw;
        }
        record_ckpts_ = nullptr;
        PrefixCkpt end;
        end.pos = n;
        end.st = std::make_shared<State>(save_state());
        prefix_ckpts_.push_back(std::move(end));
        g_ttft.mark("end_snap");
        FC_LAP("feed_cached: end save_state", n);
    }
    thin_prefix_ckpts();
    prefix_stats_.checkpoints = static_cast<int>(prefix_ckpts_.size());
    double bytes = 0;
    for (const auto& c : prefix_ckpts_) bytes += static_cast<double>(c.st->eng_snap.bytes()) + static_cast<double>(c.st->logits_h.size()) * sizeof(float);
    prefix_stats_.mib = bytes / 1048576.0;

    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return logits_h_;
}

void Generator::init_lanes(int n_lanes) {
    if (n_lanes <= 1) {
        num_lanes_ = 1;
        cur_lane_ = 0;
        gen_lanes_.clear();
        return;
    }
    num_lanes_ = n_lanes;
    cur_lane_ = 0;
    gen_lanes_.clear();
    gen_lanes_.resize(static_cast<std::size_t>(n_lanes));
    const std::size_t v = static_cast<std::size_t>(eng_.config().vocab);
    if (logits_h_.size() != v) logits_h_.resize(v);
    for (int l = 0; l < n_lanes; ++l) {
        gen_lanes_[static_cast<std::size_t>(l)].logits_h.resize(v);
    }
}

void Generator::select_lane(int lane) {
    if (lane == cur_lane_ || lane < 0 || lane >= num_lanes_ || gen_lanes_.empty()) return;
    auto swap_host = [&](int idx) {
        GenLaneState& g = gen_lanes_[static_cast<std::size_t>(idx)];
        std::swap(pos_, g.pos);
        std::swap(logits_h_, g.logits_h);
        std::swap(rng_, g.rng);
        std::swap(rng_seeded_, g.rng_seeded);
        std::swap(cached_prefix_tokens_, g.cached_prefix_tokens);
        std::swap(prefix_ckpts_, g.prefix_ckpts);
        std::swap(prefix_stats_, g.prefix_stats);
        std::swap(has_prefix_cache_, g.has_prefix_cache);
    };
    swap_host(cur_lane_);
    swap_host(lane);
    cur_lane_ = lane;
    const std::size_t v = static_cast<std::size_t>(eng_.config().vocab);
    if (logits_h_.size() != v) logits_h_.resize(v);
    eng_.select_lane(lane);
}

int Generator::prefix_reuse_tokens(const std::int32_t* tokens, int n) const {
    if (!has_prefix_cache_ || n < 1) return 0;
    int common = 0;
    const int use = pick_ckpt(cached_prefix_tokens_, prefix_ckpts_, tokens, n, &common);
    return use >= 0 ? prefix_ckpts_[static_cast<std::size_t>(use)].pos : 0;
}

int Generator::prefix_reuse_tokens_for_lane(int lane, const std::int32_t* tokens, int n) const {
    if (n < 1) return 0;
    if (lane == cur_lane_ || gen_lanes_.empty()) {
        return prefix_reuse_tokens(tokens, n);
    }
    if (lane < 0 || lane >= num_lanes_) return 0;
    const GenLaneState& g = gen_lanes_[static_cast<std::size_t>(lane)];
    if (!g.has_prefix_cache) return 0;
    int common = 0;
    const int use = pick_ckpt(g.cached_prefix_tokens, g.prefix_ckpts, tokens, n, &common);
    return use >= 0 ? g.prefix_ckpts[static_cast<std::size_t>(use)].pos : 0;
}

int Generator::begin_feed_cached(const std::int32_t* tokens, int n, int mark) {
    if (n < 1) throw std::runtime_error("generator: begin_feed_cached needs at least one token");
    const auto t0 = std::chrono::steady_clock::now();
    prefix_stats_.stash = 0;
    prefix_stats_.stash_ms = 0;
    prefix_stats_.cancelled_at = -1;
    prefix_stats_.kept = 0;
    try {
        stash_plan(tokens, n);
    } catch (...) {
        clear_prefix_cache();
        throw;
    }
    prefix_stats_.stash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    int common = 0;
    const int use = has_prefix_cache_ ? pick_ckpt(cached_prefix_tokens_, prefix_ckpts_, tokens, n, &common) : -1;
    int start = 0;
    if (use >= 0) {
        restore_state(*prefix_ckpts_[static_cast<std::size_t>(use)].st);
        start = prefix_ckpts_[static_cast<std::size_t>(use)].pos;
        prefix_ckpts_.resize(static_cast<std::size_t>(use) + 1);
    } else {
        reset();
        prefix_ckpts_.clear();
    }
    prefix_stats_.common = common;
    prefix_stats_.restored_pos = use >= 0 ? start : -1;
    cached_prefix_tokens_.assign(tokens, tokens + n);
    has_prefix_cache_ = true;
    (void)mark;
    return start;
}

void Generator::step_feed_piece(const std::int32_t* fed, int n, int mark, int piece_start, int piece_len) {
    if (piece_len <= 0) return;
    record_ckpts_ = &prefix_ckpts_;
    struct LogitSkipGuard {
        bool& f;
        explicit LogitSkipGuard(bool& flag, bool skip) noexcept : f(flag) { f = skip; }
        ~LogitSkipGuard() { f = false; }
    };
    try {
        const int piece_end = std::min(n, piece_start + piece_len);
        if (mark > piece_start && mark <= piece_end) {
            {
                LogitSkipGuard skip_pre_mark(skip_last_logits_, mark < n);
                feed(fed + piece_start, mark - piece_start);
            }
            PrefixCkpt mk;
            mk.pos = pos_;
            auto st = std::make_shared<State>();
            st->eng_snap = eng_.save_snapshot();
            st->pos = pos_;
            mk.st = std::move(st);
            prefix_ckpts_.push_back(std::move(mk));
            if (mark < piece_end) {
                LogitSkipGuard skip_post_mark(skip_last_logits_, piece_end < n);
                feed(fed + mark, piece_end - mark);
            }
        } else {
            LogitSkipGuard skip_piece(skip_last_logits_, piece_end < n);
            feed(fed + piece_start, piece_end - piece_start);
        }
    } catch (const PrefillCancelled& pc) {
        record_ckpts_ = nullptr;
        cancel_keep(pc.pos);
        throw;
    } catch (...) {
        record_ckpts_ = nullptr;
        clear_prefix_cache();
        throw;
    }
    record_ckpts_ = nullptr;
}

const std::vector<float>& Generator::finish_feed_cached(int n) {
    if (prefix_ckpts_.empty() || prefix_ckpts_.back().pos != n) {
        PrefixCkpt end;
        end.pos = n;
        end.st = std::make_shared<State>(save_state());
        prefix_ckpts_.push_back(std::move(end));
        thin_prefix_ckpts();
    }
    prefix_stats_.checkpoints = static_cast<int>(prefix_ckpts_.size());
    double bytes = 0;
    for (const auto& c : prefix_ckpts_)
        bytes += static_cast<double>(c.st->eng_snap.bytes()) + static_cast<double>(c.st->logits_h.size()) * sizeof(float);
    prefix_stats_.mib = bytes / 1048576.0;
    return logits_h_;
}

void Generator::abort_feed_cached(int at) {
    record_ckpts_ = nullptr;
    cancel_keep(at);
}


#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
int Generator::draft_loop1(std::int32_t pending, int max_draft, std::int32_t* out, const Engine::MtpSampling* sp) {
    if (max_draft <= 0 || !out) return 0;
    const Config& c = eng_.config();
    eng_.loop1_draft_begin();
    struct DraftGuard {
        Engine& e;
        ~DraftGuard() { e.loop1_draft_end(); }
    } draft_guard{eng_};

    std::int32_t tok = pending;
    int drafted = 0;
    const k::ArgmaxExcl empty_excl{};
    for (int step = 0; step < max_draft; ++step) {
        eng_.embed(&tok, 1, x_dev_);
        eng_.loop1_draft_step(x_dev_, pos_ + step);
        int id = -1;
        if (sp && sp->valid) {
            SamplerOptions so{};
            so.temperature = sp->temperature;
            so.top_p = sp->top_p;
            so.top_k = sp->K > 0 ? sp->K : 20;
            so.seed = sp->seed;
            so.presence_penalty = 0.f;
            if (!topk_check_ && eng_.tp_topk_split(sp->valid)) {
                eng_.final_topk(x_dev_, 1, topk_request(0, 1, sp->excl));
                read_topk(nullptr, 1, sp->excl, true);
            } else {
                eng_.final_logits(x_dev_, 1, logits_dev_);
                read_topk(logits_dev_, 1, sp->excl);
            }
            const int n = topk_.n[0];
            if (n > 0) {
                if (sp->gumbel) {
                    id = sample_from_ranked_g(topk_.id[0], topk_.logit[0], n, so, sp->seed, sp->index0 + static_cast<std::uint64_t>(step));
                } else {
                    id = sample_from_ranked_u(topk_.id[0], topk_.logit[0], n, so, sp->u[step]);
                }
            }
        } else {
            eng_.final_logits(x_dev_, 1, logits_dev_);
            k::argmax_rows(logits_dev_, 1, c.vocab, valid_dev_, sp ? sp->excl : empty_excl, amax_val_, amax_idx_, ids_dev_, eng_.stream(), top1_dev_);
            ck(cudaMemcpyAsync(ids_h_, ids_dev_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, eng_.stream()), "loop1 draft argmax");
            ck(cudaStreamSynchronize(eng_.stream()), "loop1 draft sync");
            id = ids_h_[0];
        }
        if (id < 0) break;
        out[drafted++] = id;
        tok = id;
    }
    return drafted;
}
#endif

}
