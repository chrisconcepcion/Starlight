#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.h"
#include "kernels.h"
#include "suffix_drafter.h"
#include "sampler.h"

namespace starlight::flash_next {

struct PrefillCancelled : std::runtime_error {
    int pos;
    explicit PrefillCancelled(int p) : std::runtime_error("prefill cancelled at position " + std::to_string(p)), pos(p) {}
};

class Generator {
public:
    explicit Generator(Engine& engine);
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    void reset();
    int position() const { return pos_; }

    const std::vector<float>& feed(const std::int32_t* tokens, int n, std::vector<float>* all_logits = nullptr);
    void set_cancel(const std::atomic<bool>* flag) { cancel_ = flag; }

    struct ScoreRow {
        float nll = 0.f;
        float p1 = 0.f;
        std::int32_t top1 = -1;
        float kl = std::nanf("");
        float dp0 = std::nanf("");
    };
    struct KlRef {
        int K = 0;
        std::vector<std::int32_t> ids;
        std::vector<float> lp;
    };
    void score_chunked(const std::int32_t* tokens, int n, int first, int domain, std::vector<ScoreRow>& rows, KlRef* save = nullptr, const KlRef* ref = nullptr);

    const float* feed_window(const std::int32_t* tokens, int T);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    int draft_loop1(std::int32_t pending, int max_draft, std::int32_t* out, const Engine::MtpSampling* sp = nullptr);
#endif

    void set_valid_mask(const std::vector<unsigned char>& valid);
    const std::int32_t* feed_window_argmax(const std::int32_t* tokens, int T, const k::ArgmaxExcl& excl);
    const float* window_top1() const { return top1_h_; }
    void spec_commit(int m);
    const float* window_streams() const { return x_dev_; }
    const float* feed_window_logits(const std::int32_t* tokens, int T);
    struct TopK {
        int rows = 0;
        int n[k::kMaxT] = {};
        int id[k::kMaxT][k::kTopkMax] = {};
        float logit[k::kMaxT][k::kTopkMax] = {};
    };
    void set_topk(int K);
    bool topk_enabled() const { return topk_K_ > 0; }
    const TopK& feed_topk(const std::int32_t* tokens, int n, const k::ArgmaxExcl& excl);
    int feed_argmax(const std::int32_t* tokens, int n, const k::ArgmaxExcl& excl);
    const TopK& feed_window_topk(const std::int32_t* tokens, int T, const k::ArgmaxExcl& excl);
    int sample_topk(const TopK& t, int row, const SamplerOptions& o);
    int sample_topk_at(const TopK& t, int row, const SamplerOptions& o, std::uint64_t index);
    template <class ValidFn>
    int sample_at(const std::vector<float>& logits, int valid_below, ValidFn valid, const SamplerOptions& o, std::uint64_t index) {
        return sample_next_at(logits, valid_below, valid, o, index);
    }
    const unsigned char* valid_mask_dev() const { return valid_dev_; }
    void set_mtp(bool on) {
        mtp_ = on;
        eng_.mtp_auto(on);
    }

    struct State {
        Engine::StateSnapshot eng_snap;
        int pos = 0;
        std::vector<float> logits_h;
    };
    State save_state();
    void restore_state(const State& st);

    const std::vector<float>& feed_cached(const std::int32_t* tokens, int n, int mark = -1, const std::int32_t* feed_tokens = nullptr);
    void clear_prefix_cache();
    void clear_lane_prefix_cache();
    void init_lanes(int n_lanes);
    void select_lane(int lane);
    int current_lane() const noexcept { return cur_lane_; }
    int prefix_reuse_tokens(const std::int32_t* tokens, int n) const;
    int prefix_reuse_tokens_for_lane(int lane, const std::int32_t* tokens, int n) const;
    int begin_feed_cached(const std::int32_t* tokens, int n, int mark = -1);
    void step_feed_piece(const std::int32_t* fed, int n, int mark, int piece_start, int piece_len);
    const std::vector<float>& finish_feed_cached(int n);
    void abort_feed_cached(int at);
    struct PrefixStats { int checkpoints = 0; double mib = 0; int restored_pos = -1; int common = 0; int stash = 0;  double stash_ms = 0; int stashed = 0;
                        int cancelled_at = -1;  int kept = 0;
                        int dropped = 0;  };
    const PrefixStats& prefix_stats() const { return prefix_stats_; }

    template <class ValidFn>
    int sample(const std::vector<float>& logits, int valid_below, ValidFn valid, const SamplerOptions& o);

    double last_feed_ms() const { return last_ms_; }
    const std::vector<float>& last_logits() const { return logits_h_; }

private:
    Engine& eng_;
    float* x_dev_ = nullptr;
    float* logits_dev_ = nullptr;
    unsigned char* valid_dev_ = nullptr;
    float* amax_val_ = nullptr;
    int* amax_idx_ = nullptr;
    int* ids_dev_ = nullptr;
    float* top1_dev_ = nullptr;
    float* top1_h_ = nullptr;
    std::int32_t* ids_h_ = nullptr;
    int spec_pos0_ = 0;
    int topk_K_ = 0;
    bool topk_req_ = false;
    bool argmax_req_ = false;
    k::ArgmaxExcl argmax_excl_;
    bool topk_check_ = false;
    k::ArgmaxExcl topk_excl_;
    unsigned long long* topk_part_ = nullptr;
    unsigned long long* topk_dev_ = nullptr;
    unsigned long long* topk_keys_h_ = nullptr;
    std::vector<unsigned char> valid_h_;
    TopK topk_;
    void read_topk(const float* dev_logits, int rows, const k::ArgmaxExcl& excl, bool keys_ready = false);
    Engine::TopkReq topk_request(int row0, int rows, const k::ArgmaxExcl& excl) const;
    bool mtp_ = false;
    std::int32_t win_tok_[8] = {};
    int pos_ = 0;
    std::vector<float> logits_h_;
    std::vector<float> window_logits_h_;
    std::mt19937_64 rng_{1};
    bool rng_seeded_ = false;
    double last_ms_ = 0;
    struct PrefixCkpt {
        int pos = 0;
        std::shared_ptr<const State> st;
    };
    std::vector<std::int32_t> cached_prefix_tokens_;
    std::vector<PrefixCkpt> prefix_ckpts_;
    std::vector<PrefixCkpt>* record_ckpts_ = nullptr;
    bool skip_last_logits_ = false;
    PrefixStats prefix_stats_;
    bool has_prefix_cache_ = false;
    const std::atomic<bool>* cancel_ = nullptr;
    void cancel_keep(int at);
    struct SeqStash {
        std::vector<std::int32_t> tokens;
        std::vector<PrefixCkpt> ckpts;
        std::unique_ptr<std::uint8_t[]> kv;
        std::size_t kv_bytes = 0;
        std::uint64_t tick = 0;
        double bytes() const;
    };
    std::vector<SeqStash> stashes_;
    std::uint64_t stash_tick_ = 0;
    bool stash_env_ = false;
    int stash_max_ = 2;
    int stash_min_tokens_ = 8192, stash_min_lost_ = 8192, stash_margin_ = 2048;
    double stash_cap_gib_ = 5.0;
    bool ckpt_env_ = false;
    int ckpt_spacing_ = 16384, ckpt_recent_ = 6;
    void thin_prefix_ckpts();
    static int pick_ckpt(const std::vector<std::int32_t>& ctoks, const std::vector<PrefixCkpt>& cks, const std::int32_t* tokens, int n, int* common);
    void stash_plan(const std::int32_t* tokens, int n);
    bool stash_live();

    struct GenLaneState {
        int pos = 0;
        std::vector<float> logits_h;
        std::mt19937_64 rng{1};
        bool rng_seeded = false;
        std::vector<std::int32_t> cached_prefix_tokens;
        std::vector<PrefixCkpt> prefix_ckpts;
        PrefixStats prefix_stats{};
        bool has_prefix_cache = false;
    };
    int cur_lane_ = 0;
    int num_lanes_ = 1;
    std::vector<GenLaneState> gen_lanes_;
};

template <class ValidFn>
int Generator::sample(const std::vector<float>& logits, int valid_below, ValidFn valid, const SamplerOptions& o) {
    return sample_next(logits, valid_below, valid, o, rng_, rng_seeded_);
}

}
