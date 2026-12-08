#pragma once

#include "config.h"
#include "host_pin_pool.h"
#include "kernels.h"
#include "model.h"
#include "ple_quant.h"
#include "start_policy.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace starlight::flash_next {

#if defined(STARLIGHT_FN_GFX1100)
inline constexpr int kDefaultReserveMiB = start_policy::default_reserve_mib(true, 0);
#elif defined(__HIP_PLATFORM_AMD__)
inline constexpr int kDefaultReserveMiB = 192;
#else
inline constexpr int kDefaultReserveMiB = 128;
#endif

#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
class LoopAdapter;
#endif

struct EngineOptions {
    int max_ctx = 4096;
    int device = 0;
    std::string k15_file;
    std::string k15b_file;
    std::string ple_file;
    int layer_begin = 0;
    int layer_end = -1;
    bool head = true;
    int tp_rank = 0;
    int tp_world = 1;
    std::string gguf_path;
    bool vision = false;
    int kv_host_from = 0;
    int lanes = 1;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    std::string loop_adapter_path;
    int loop_passes = 1;
    float loop_cd_omega = 0.0f;
#endif
};


std::string ple_sidecar_mismatch(const artifact::GgufModel& art, const artifact::GgufModel& side, int pages);

struct K15bLayer {
    int layer;
    std::uint64_t offset_b, mask, rec_bytes;
};
std::string k15b_mismatch(const artifact::GgufModel& art, int n_expert, const std::string& a_path, const std::string& b_path, int pages, std::vector<K15bLayer>* layers, int* chunk_experts, bool verify_main);

struct LayerTrace {
    std::vector<float> ple_out_streams, attn_mixed, attn_inj, mixer, after_mixer, ffn_mixed, ffn_inj, moe, out;
    std::vector<std::int32_t> router_ids;
    std::vector<float> router_w;
    std::vector<float> force_attn_mixed, force_ffn_x, force_ffn_mixed;
    bool capture_q8 = false;
    std::vector<std::vector<float>> q8_inputs;
    std::vector<std::vector<std::uint8_t>> q8_codes;
};

struct FetchStats {
    std::uint64_t layer_calls = 0, experts_fetched = 0, bytes_fetched = 0;
    double router_issue_ms = 0, sync_ms = 0, fetch_issue_ms = 0, expert_issue_ms = 0;
};

struct CacheStats {
    std::uint64_t slots = 0, slot_bytes = 0, hits = 0, misses = 0, overflow = 0;
    int size_classes = 0;
    std::uint64_t prefetch_batches = 0, spec_filled = 0, spec_used = 0, spec_wasted = 0;
    std::uint64_t spec_bytes = 0;
    std::uint64_t rank_filled[16] = {}, rank_used[16] = {}, rank_wasted[16] = {};
    std::uint64_t conf_filled[8] = {}, conf_used[8] = {}, conf_wasted[8] = {};
    std::uint64_t arena_slots = 0, arena_allocated = 0, arena_demand_hits = 0, arena_demand_stages = 0, arena_pf_hits = 0, arena_pf_stages = 0, arena_pf_pageable = 0, arena_warm_staged = 0, arena_warm_used = 0, arena_warm_wasted = 0;
};

struct ChunkStats {
    int capacity = 0, ring_experts = 0;
    std::uint64_t chunks = 0, tokens = 0, layer_calls = 0;
    std::uint64_t groups = 0, entries = 0, batches = 0;
    std::uint64_t streamed = 0, streamed_bytes = 0, resident = 0, filled = 0;
    std::uint64_t spec_staged = 0, spec_used = 0;
    std::uint64_t pre_staged = 0, pre_used = 0;
    double ms_spec = 0;
    std::uint64_t loans = 0, loan_bytes = 0;
    double ms_loan = 0;
    double ms_ple_wait = 0;
    std::uint64_t ple_la_calls = 0, ple_la_taken = 0;
    double ms_total = 0, ms_wait_ids = 0, ms_plan = 0, ms_stage = 0, ms_issue = 0, ms_ple = 0;
    std::uint64_t stage_hist[8] = {};
};

class Engine {
public:
    Engine(std::shared_ptr<const artifact::GgufModel> gguf, EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const Config& config() const { return cfg_; }
    const EngineOptions& options() const { return opt_; }
    cudaStream_t stream() const { return stream_; }
    const FetchStats& fetch_stats() const { return fetch_; }
    void attach_peer(Engine* peer);
    void attach_tp_peer(Engine* peer);
    int tp_world() const { return tp_world_; }
    int tp_rank() const { return tp_rank_; }
    std::string tp_stats_line() const;
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    Engine* peer() const { return peer_; }
    std::string pp_stats_line() const;
    std::string prefill_chain_line() const;
    std::string cpu_miss_line() const;
    std::string cpu_miss_counters(int rank) const;
    std::string logits_chain_line() const;
    void car_audit_report();
    void tp_route_report();

    void reset();

    using SnapBytes = std::vector<uint8_t, PinAlloc<uint8_t>>;
    struct StateSnapshot {
        struct LayerSnap {
            SnapBytes S;
            SnapBytes conv;
            SnapBytes ple_hist;
            SnapBytes idx_ring;
        };
        std::map<int, LayerSnap> layers;
        SnapBytes head_idx_ring;
        int mtp_q_n = 0, mtp_q_pos0 = 0;
        std::int32_t mtp_q_tok[8] = {};
        std::vector<float> mtp_q_rows;
        std::size_t bytes() const {
            std::size_t b = head_idx_ring.size() + mtp_q_rows.size() * sizeof(float) + (hist.size() + prev_eos.size()) * sizeof(std::int64_t);
            for (const auto& [i, l] : layers) b += l.S.size() + l.conv.size() + l.ple_hist.size() + l.idx_ring.size();
            return b;
        }
        std::vector<std::int64_t> hist;
        std::vector<std::int64_t> prev_eos;
        std::int64_t last_eos = -1;
    };
    StateSnapshot save_snapshot();
    void warm_snapshot_pool();
#if defined(__HIP_PLATFORM_AMD__)
    void prime_hw_queues();
    void prewarm_scratch();
#endif
    void restore_snapshot(const StateSnapshot& snap);

    std::size_t kv_stash_bytes(int n);
    void kv_export(int n, std::uint8_t* dst);
    void kv_import(int n, int src_n, const std::uint8_t* src);

    void enable_spec_rollback();
    bool spec_rollback_enabled() const { return spec_rollback_; }
    void spec_begin(int T);
    void spec_commit(int m);

    void embed(const std::int32_t* tokens, int T, float* x_dev);
    bool embed_chunk_batched(const std::int32_t* tokens, int C, float* x_dev);

    struct ImageSpan {
        int begin = 0;
        int n = 0;
        int nx = 0, ny = 0;
        const float* rows = nullptr;
    };
    void set_images(const std::vector<ImageSpan>& spans);
    void clear_images();
    bool images_active() const { return !img_spans_.empty(); }
    bool images_overlap(int pos0, int n) const {
        for (const ImageSpan& sp : img_spans_)
            if (sp.begin < pos0 + n && pos0 < sp.begin + sp.n) return true;
        return false;
    }
    void layer(int i, float* x_dev, int T, int pos0, LayerTrace* trace = nullptr);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    void run_layers(float* x_dev, int T, int pos0, int passes_override = 0, LayerTrace* trace = nullptr);
    bool loop_adapter_active() const { return loop_adapter_ != nullptr; }
    int loop_passes() const { return loop_passes_; }
    float loop_cd_omega() const { return loop_cd_omega_; }
    std::string loop_stats_line() const;

    void loop1_draft_begin();
    void loop1_draft_step(float* x_dev, int pos0);
    void loop1_draft_end();
#endif
    void final_logits(const float* x_dev, int T, float* logits_dev, float* final_mix_dev = nullptr);
    struct TopkReq {
        int K = 0;
        int row0 = 0, rows = 1;
        const unsigned char* valid = nullptr;
        k::ArgmaxExcl excl;
        unsigned long long* part = nullptr;
        unsigned long long* out = nullptr;
        float* logits = nullptr;
        float k8_delta = -1.f;
    };
    void final_topk(const float* x_dev, int T, const TopkReq& req);
    bool tp_topk_split(const unsigned char* valid) const;
    void tp_set_valid(const unsigned char* host_mask, std::size_t n);

    void release_layer(int i);
    std::size_t layer_weight_bytes(int i);

    void preload_dense();
    void start_populate_experts();
    void register_experts_zerocopy();
    void open_k15();
    void open_k15b();
    void attach_k15(LayerWeights& w, int layer);
    void plan_pin();
    void finish_pin();
    const std::uint8_t* tier_expert_base(int layer) const;
    void sync_tier_expert_pin(int layer);
    std::size_t enable_expert_cache(std::size_t bytes, std::size_t reserve_bytes);
    CacheStats cache_stats() const;
    std::size_t enable_host_arena(std::size_t bytes, double pool_mib = -1);
    std::size_t enable_chunk_prefill(int max_chunk_tokens, int ring_experts = 32, int loan_max_tokens = 0, bool lend_all = false);
    int chunk_capacity() const;
    int prefill_begin(int n_tokens, bool allow_pipe = false);
    void prefill_end();
    ChunkStats chunk_stats() const;
    ChunkStats peer_chunk_stats() const;
    bool prefill_chunk(const std::int32_t* tokens, int C, int pos0, float* x_last, int* T_last, bool last = true, bool want_snap = false);
    void set_prefill_cancel(const std::atomic<bool>* c) noexcept { prefill_cancel_ = c; }
    bool retire_kv_tail_slots_if_concurrent(int active_lanes);
    void rearm_kv_tail_slots_if_idle(int active_lanes, double single_elapsed_s, double cooldown_s);
    bool kv_tail_car_retired() const noexcept { return kvt_car_retired_; }
    void prefill_flush();
    bool prefill_pipelined() const;
    void set_ckpt_sink(std::function<void(int pos, StateSnapshot&& snap)> sink) { ckpt_sink_ = std::move(sink); }
    void ple_next_chunk(const std::int32_t* tokens, int n);
    const float* chunk_streams() const;
    void flush_expert_cache();

    void set_prefetch(bool on);
    void set_prefetch_stage(bool on);
    bool prefetch_enabled() const;
    void set_pf_depth(int d);
    void set_pf_n(int n);

    struct MtpSampling {
        const unsigned char* valid = nullptr;
        k::ArgmaxExcl excl;
        int K = 20;
        float temperature = 1.0f, top_p = 0.95f;
        double u[8] = {};
        bool gumbel = false;
        std::uint64_t seed = 0, index0 = 0;
        std::function<bool(int c, const unsigned long long* keys)> gate;
    };

    void mtp_load(const std::string& path);
    bool mtp_loaded() const { return mtp_ != nullptr; }
    void mtp_stash(const float* x_row_dev);
    int mtp_step(std::int32_t token, int pos, bool want_logits, std::vector<std::int32_t>* top = nullptr);
    struct MtpStats { std::uint64_t steps = 0, history = 0; double ms = 0; };
    MtpStats mtp_stats() const;
    void mtp_rows(const float* x_rows_dev, const std::int32_t* own_tokens, int T, int pos0);
    int mtp_draft(std::int32_t pending, int K, std::int32_t* out, const MtpSampling* sp = nullptr);
    void mtp_keys_arm(bool on);
    const unsigned long long* mtp_dump_keys(int c) const;
    void mtp_reset_queue();
    void mtp_auto(bool on);
    void set_tail_prefetch(bool on);
    void mtp_route_report() const;
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    void dflash_load(const std::string& sidecar);
    bool dflash_loaded() const { return dfd_ != nullptr; }
    int dflash_draft(std::int32_t pending, int pos, int K, std::int32_t* out, const MtpSampling* sp, bool coupled);
    void dflash_forget();
    std::string dflash_report();
#endif
    void init_lanes(int n_lanes);
    void select_lane(int lane);
    int current_lane() const noexcept { return cur_lane_; }
    int num_lanes() const noexcept { return num_lanes_; }

private:
    struct LoanZone { std::uint8_t* at; std::size_t logical; std::size_t guard; std::string name; };
    std::size_t loan_guard_bytes_ = 0;
    std::vector<LoanZone> loan_zones_;
    bool loan_geometry_said_ = false;
    void loan_geometry_log();
    void loan_zone_note(std::uint8_t* at, std::size_t logical, const std::string& name, std::size_t guard = 0);
    void loan_zones_arm();
    int loan_zones_check(const char* when);
    struct LayerState;
    struct Scratch;
    struct ExpertCache;
    struct PredState;
    struct Prefetch;
    struct PrefetchScratch;
    struct HostArena;
    struct Chunk;
    struct StagePool;
    struct PG;
    struct Populate;
    struct PinTier;
    struct Mtp;
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    struct Dfd;
#endif

    LayerWeights& acquire(int i);
    LayerState& state(int i);
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    LayerState& state_pass(int i, int pass);
    void layer_pass(int i, float* x_dev, int T, int pos0, int pass, int total_passes, LayerTrace* trace = nullptr);
    void tp_begin_window_loop(float* x, int T, int pos0, int passes);
    bool loop_pf_suppress_next(int i) const;
#endif
    void hc_pre(const HcWeights& hc, const float* x, int T, float* mixed, float* inj, bool want_q8 = false);
    void ple(const LayerWeights& w, LayerState& st, float* x, int T, int pos0);
    void gdn(const LayerWeights& w, LayerState& st, const float* mixed, int T, float* out);
    void qsa(const LayerWeights& w, LayerState& st, const float* mixed, int T, int pos0, float* out);
    bool idx_active(const LayerWeights& w, const LayerState& st) const;
    void idx_update(const LayerWeights& w, LayerState& st, const float* mixed, int T, int pos0, bool queries);
    void idx_attend(LayerState& st, const float* q, const float* qg, float* o, int T, int Td, int pos0);
    struct QsaCache {
        int H = 0, KV = 0;
        void *kc = nullptr, *vc = nullptr, *ksc = nullptr, *vsc = nullptr;
    };
    QsaCache qsa_cache(const LayerState& st, bool shard) const;
    bool attn_sharded(const LayerWeights& w) const;
    void sel_attn(const float* q, const float* qg, const QsaCache& kv, const int* sel, const int* nk, float* o, int n, int chunk);
    void pg_idx(const LayerWeights& w, LayerState& st, const std::uint16_t* xb, int T, int pos0, int Td, const QsaCache& kv);
    void idx_alloc(LayerState& st);
    void kv_data_alloc(LayerState& st, std::size_t plane_bytes);
    void kv_tier_zero_hosted();
    void moe(const LayerWeights& w, const float* h, const float* x_stream, int T, float* out, LayerTrace* tr, float* x_inject = nullptr);
    void mtp_moe(const float* h, int T, float* out);
    void mtp_moe_dev(const float* h, float* out);
    void mtp_front(const float* xprev, const std::int32_t* tok_dev, int T);
    void mtp_kv_rows(const float* rows_dev, const std::int32_t* next_host, int T, int pos0);
    void mtp_chunk_history(const float* rows_dev, const std::int32_t* tokens, int C, int pos0);
    bool mtp_history_gemm(const float* rows_dev, const std::int32_t* next_host, int n, int pos0);
    void mtp_tail(float* x, int idx, const MtpSampling* sp = nullptr);
    static constexpr int kPfRows = 8;
    void pf_predict(int target, const float* x_stream, int T);
    bool pf_predict_stage(int stage, int target, const float* x_stream, int T, bool side = false);
    bool pf_side_begin(const LayerWeights& w, int i, const float* x, int T);
    void pf_topk(int T);
    bool pf_router_fused(const std::uint16_t* Wr, int T);
    void router_gemv(const std::uint16_t* W, const float* x, float* y, int T);
    void gemv_bf16_wide(const std::uint16_t* W, const float* x, float* y, int n_out, int T);
    void pf_issue(int target, int T);
    void pf_consume(int layer);
    void layer_chunk(int i, int C, int pos0);
    void layer_chunk_gemm(int i, int C, int pos0);
    void pg_hc_pre(const HcWeights& hc, const float* x, int T, float* mixed, float* inj, bool norm_done = false, bool conv_out = false);
    bool pg_hc_f16_path(const HcWeights& hc, const float* inj) const;
    void pg_gdn(const LayerWeights& w, LayerState& st, const float* mixed, int T, float* out);
    bool pg_gdn_chunk(const LayerWeights& w, LayerState& st, int T, float* out);
    void pg_qsa(const LayerWeights& w, LayerState& st, const float* mixed, int T, int pos0, float* out);
    void pg_gemm_q(const QMat& m, const std::uint16_t* xbf, float* y, int T, float alpha = 1.f);
    const std::uint16_t* pg_wmat(const QMat& m, bool f16);
    void pg_gemm_q16(const QMat& m, const std::uint16_t* x16, std::uint16_t* y16, int T);
    bool pg_h16(const LayerWeights& w) const;
    void pg_layer_cache(const std::vector<const QMat*>& mats);
    void pg_hc_cache(const LayerWeights& w);
    const std::uint16_t* pg_hc_cached(const void* q) const;
    bool pg_hc_cached_ext(const void* q) const;
    bool hc_f16_on() const;
    bool pg_shared16() const;
    int hc_combine_mode() const;
    bool pg_hc_cached_h(const void* q) const;
    int hc_rows() const;
    void pg_gemm_b(const BMat& m, const std::uint16_t* xbf, float* y, int T, float alpha = 1.f);
    bool ple_rows(const LayerWeights& w, LayerState& st, float* x, int T, int pos0);
    void enable_prefill_gemm(int cap_rows, bool lend = false);
    std::vector<std::pair<DeviceBuffer*, std::size_t>> pg_buffers(PG& p, int cb, int cap_rows) const;
    bool loan_carve(int C);
    void moe_chunk(const LayerWeights& w, int C);
    void prestage_layer(int next, int C);
    void chunk_router(const LayerWeights& w, int r0, int r1, cudaEvent_t ev, bool defer_copy = false, bool zero_copy = false);
    void chunk_ids_copy(int r0, int r1, cudaEvent_t ev);
    void quantize(const float* x, int n_in, int T);
    void matvec(const QMat& m, const void* q8, float* y, int T);
    void ensure_blob_capacity(std::size_t blob_bytes);
    void pstat_capture(int target, int kind, const float* src, bool apply_hc);
    void pstat_evaluate(int layer, const std::vector<int>& actual, const std::vector<int>& missed);
    void sync_copy(std::vector<float>& dst, const float* dev, std::size_t n);
    std::vector<std::int64_t> ple_ids(int T, int pos0) const;
    std::vector<std::int64_t> ple_ids_of(const std::vector<std::int64_t>& hist, const std::vector<std::int64_t>& prev_eos, int T, int pos0) const;
    struct PleAhead;
    bool ple_ahead_issue(PleAhead& a, std::vector<std::int64_t>&& ids, int pos0, int rows);
    void ple_ahead_roll(int C, int pos0, const std::int32_t* next, int next_n);
    const std::int32_t* ple_hint_tok_ = nullptr;
    int ple_hint_n_ = 0;
    void ple_prefetch(const std::int64_t* ids, std::size_t n) const;
    void ple_prefetch_chunk(int C, int pos0);

    int lb_ = 0, le_ = 0;
    bool head_ = true;
    Engine* peer_ = nullptr;
    struct Hop;
    std::unique_ptr<Hop> hop_;
    DeviceBuffer hop_x_;
    void hist_append(const std::int32_t* tokens, int T);
    void pp_hop(Engine& from, const void* src, Engine& to, void* dst, std::size_t bytes);
    void pp_remote_layer(int i, float* x, int T, int pos0, LayerTrace* tr);
    void pp_chunk_tail(int C, int pos0);
    void pp_chunk_layers(int C, int pos0);
    void chunk_trace(int C, int pos0, double t_start);
    int prefill_begin_stage(int n_tokens);
    void prefill_end_stage();
    struct PipeRun;
    struct PipeStage;
    std::unique_ptr<PipeRun> pipe_;
    std::unique_ptr<PipeStage> pipe_stage_;
    int plan_limit_ = 0, plan_n_ = 0;
    bool xr_wanted_ = false;
    std::function<void(int, StateSnapshot&&)> ckpt_sink_;
    void prefill_chunk_pipe(const std::int32_t* tokens, int C, int pos0, float* x_last, int* T_last, bool last, bool want_snap);
    void pipe_worker_main();
    void pipe_consume_one(float* x_last);
    void pipe_drain_all();
    void pipe_stop(bool drain);
    bool pipe_stage_ensure(std::size_t bytes);
    void snap_hist(StateSnapshot& s) const;
    void snap_layers(StateSnapshot& s);
    void snap_layers_issue(StateSnapshot& s);
    void snap_head(StateSnapshot& s);
    void pp_require_owned(int i, const char* what) const;
    bool logits_chain_on() const;
    void logits_chain_fold(const float* logits_dev, int T);
    std::uint64_t lchain_hash_ = 0, lchain_rows_ = 0;

    int tp_rank_ = 0, tp_world_ = 1;
    struct Tp;
    std::unique_ptr<Tp> tp_;
    bool tp_ready() const;
    bool tp_owns(int layer, int e) const;
    void tp_begin_window(float* x, int T, int pos0);
    void tp_quiesce();
    void tp_drain();
    void tp_exchange(float* buf, int n);
    void tp_exchange_bulk(float* buf, std::size_t n, cudaStream_t s = nullptr);
    void tp_exchange_h16(const std::uint16_t* mine, float* out, std::size_t n, cudaStream_t s = nullptr);
    cudaEvent_t tp_ev();
    void tp_comm_wait_compute();
    cudaEvent_t tp_mix_issue(bool h16, const void* part, float* sum, std::size_t n);
    void tp_moe_issue(int C, bool defer);
    void tp_moe_pump(int upto);
    bool tp_overlap_on(int C, int cb) const;
    bool tp_pending() const;
    void tp_moe_apply(int blk, int b0, int Tb);
    void tp_moe_flush();
    void tp_chunk_begin(float* x, int C, int pos0, const std::int32_t* tokens, const std::int32_t* hint = nullptr, int hint_n = 0);
    void tp_chunk_embed_local(int C, const std::int32_t* tokens);
    void tp_chunk_prep(int C, int pos0, const std::int32_t* hint = nullptr, int hint_n = 0);
    bool tp_chunk_ready() const;
    bool tp_chunk_ok_ = false;
    void tp_worker_main();
    void tp_resync();
    void tp_check_error(const char* where);
    void tp_car_publish(int layer);
    static int tp_car_lag();
    bool tp_car_row(int layer, std::uint32_t* out);
    void tp_route_note(const std::int32_t* ids, std::size_t n);
    void tp_route_check();
    void lm_head_logits(const void* q8, int T, float* logits);
    void tp_lm_head(const void* q8, int T, float* logits);
    void tp_lm_run(int T);
    float tp_k8_delta(float temperature) const;
    void tp_k8_half(const QMat& rows, const void* q8, float* out, const unsigned char* valid, const k::ArgmaxExcl& excl, int id0, float delta);
    bool tp_lm_planned() const;
    void lm_head_topk(const void* q8, int T, const TopkReq& req);
    void tp_lm_head_topk(const void* q8, int T, const TopkReq& req);
    std::shared_ptr<const artifact::GgufModel> gguf_;
    EngineOptions opt_;
    Config cfg_;
    Config cfg_full_;
    cudaStream_t stream_ = nullptr;
    std::unique_ptr<GlobalWeights> globals_;
    std::map<int, std::unique_ptr<LayerWeights>> layers_;
    std::map<int, std::unique_ptr<LayerState>> states_;
    std::unique_ptr<Scratch> sc_;
    std::vector<std::unique_ptr<ExpertCache>> xcs_;
    std::vector<ExpertCache*> xc_of_layer_;
    std::vector<float> lfu_decay_;
    std::uint64_t xc_call_ = 0;
    std::size_t xc_max_slot_ = 0;
    std::unique_ptr<HostArena> ha_;
    std::unique_ptr<Prefetch> pf_;
    std::unique_ptr<PrefetchScratch> pf_scratch_;
    std::unique_ptr<Chunk> ck_;
    std::unique_ptr<PG> pg_;
    struct LaneSet;
    std::unique_ptr<LaneSet> lane_;
    bool lane_on_ = false;
    long lane_layers_ = 0;
    std::vector<DeviceBuffer*> lane_buffers(PG& p) const;
    std::vector<std::pair<DeviceBuffer*, std::size_t>> lane_pg_buffers(int cb);
    void lane_swap();
    void lane_wait(int op);
    void lane_done(int op);
    enum { kLanePle = 0, kLaneConv = 1, kLaneStep = 2 };
    std::unique_ptr<Mtp> mtp_;
    bool mtp_auto_ = false;
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
    std::unique_ptr<Dfd> dfd_;
    void dflash_tap_chunk(int layer, int C, int pos0);
#endif
    struct ProbeState;
    std::unique_ptr<ProbeState> probe_;
    void probe_alloc(int cap_tokens);
    void probe_begin(int C);
    void probe(int layer, int kind, const void* p, std::size_t row_bytes, int rows);
    void probe_groups(int layer, int G, const int* g_exp, const std::uint8_t* g_kind);
    void probe_blobs(int layer, int g0, int n, const unsigned long long* ptrs, std::size_t blob_bytes);
    void probe_ids_check(int layer, const std::int32_t* host_ids, std::size_t n);
    void probe_report(int C, int pos0);
    void poison_chunk_scratch(unsigned char byte, bool with_x);
    void register_embed_host();
    void* embed_pin_ = nullptr;
    struct KvTail;
    template <class F> void kv_walk(int na, int nb, F&& f);
    std::unique_ptr<KvTail> kvt_;
    int kvt_next_ = 0x7fffffff;
    int kvt_soft_ = 256;
    bool kvt_car_retired_ = false;
    void kv_tail_ensure(int pos_end) { if (pos_end + kvt_soft_ > kvt_next_) kv_tail_retire(pos_end); }
    void kv_tail_retire(int pos_end);
    void kv_tail_rearm(int frontier);
    void kv_tail_move(int frontier, bool allow_activate);
    void kv_tail_drain();
    void kv_tail_check(int pos_end) const;
    std::uint64_t kv_host_digest_ = 0;
    bool kv_host_digest_valid_ = false;
    int kv_host_digest_pos_ = 0;
    mutable int kv_host_checks_ = 0;
    void kv_host_arm_digest();
    void kv_host_check_digest() const;
    std::uint64_t kv_host_compute_digest(int pos, bool& any) const;
    bool k15_tried_ = false;
    const std::uint8_t* k15_base_ = nullptr;
    std::size_t k15_size_ = 0;
    std::map<int, std::pair<std::uint64_t, std::uint64_t>> k15_off_;
    std::vector<std::pair<std::uintptr_t, std::size_t>> k15_reg_;
    std::string k15_path_;
    std::shared_ptr<PinTier> pin_;
    bool pin_tried_ = false;
    bool zc_ = false;
    std::unique_ptr<Populate> populate_;
    std::unique_ptr<StagePool> sp_;
    cudaEvent_t ids_ev_ = nullptr;
    cudaEvent_t l2_ev_ = nullptr;
    struct UnpinnedSlabSpan {
        std::uintptr_t addr = 0;
        std::size_t len = 0;
        std::int64_t file_off = -1;
        int fd = -1;
        int layer = -1;
    };
    std::vector<UnpinnedSlabSpan> unpinned_slabs_;
    std::vector<int> unpinned_fds_;
    std::size_t cg_mem_max_ = 0;
    std::string cg_mem_cur_path_;
    std::string cg_mem_stat_path_;
    std::size_t cg_trim_cursor_ = 0;
    std::int64_t cg_last_trim_ms_ = 0;
    std::uint64_t cg_trim_events_ = 0;
    void init_cgroup_trim();
    void maybe_trim_cgroup_slabs();
    const std::atomic<bool>* prefill_cancel_ = nullptr;
    std::unique_ptr<PredState> ps_;
    DeviceBuffer rope_cos_, rope_sin_;
    std::vector<float> rope_cos_h_, rope_sin_h_;
    int rope_dirty_from_ = -1;
    int rope_dirty_to_ = -1;
    std::uint64_t img_gen_next_ = 0;
    std::uint64_t img_gen_ = 0;
    std::uint64_t dev_img_gen_ = 0;
    int img_first_ = -1;
    int img_last_end_ = 0;
    int img_delta_ = 0;
    std::vector<float> img_cos_, img_sin_;
    std::vector<ImageSpan> img_spans_;
    void apply_image_rows(float* mixed, int pos_abs, int T);
    void ensure_rope_range(int pos0, int T);
    void restore_rope_dirty();
    std::vector<std::int64_t> hist_;
    std::vector<std::int64_t> prev_eos_;
    std::int64_t last_eos_ = -1;
    const artifact::GgufTensorInfo* ple_table_ = nullptr;
    std::shared_ptr<artifact::GgufModel> ple_alt_;
    plequant::Table ple_tab_;
    std::uint64_t ple_nrows_ = 0;
    std::vector<std::thread> ple_pf_threads_;
    std::vector<std::int64_t> ple_patch_ids_;
    std::vector<std::uint8_t> ple_patch_rows_;
    std::vector<std::int64_t> ple_f32_ids_;
    std::vector<float> ple_f32_rows_;
    mutable std::atomic<std::uint64_t> ple_f32_hit_{0}, ple_f32_miss_{0};
    std::unordered_set<std::int64_t> ple_rowlog_;
    std::string ple_rowlog_path_;
    const std::uint8_t* ple_row_ptr(std::int64_t row) const;
    void ple_decode_row(std::int64_t row, float* out) const;
    void ple_log_rows(const std::int64_t* ids, std::size_t n);
    bool ple_pf_embed_ = true;
    FetchStats fetch_;
    bool vendored_quant_ = false;
    DeviceBuffer trellis_rot_;
    void prepare_routed_q8(const float* h, int D, int T, void* q8, int gu_type);
    LayerTrace* trace_ = nullptr;
    std::FILE* route_trace_ = nullptr;
    int cur_layer_ = -1, cur_pos0_ = 0;
    bool tail_pf_ = false;
    bool pf_window_ = false;
    bool pf_start_ = false;
    bool p3_pending_ = false;
    bool pf_side_ = false;
    int pf_side_mode_ = 0;
    bool pf_side_events_live_ = false;
    bool pf_side_live_ = false;
    bool pf_skip_l_[64] = {};
    bool spec_rollback_ = false, spec_active_ = false;
    int spec_T_ = 0;
    std::size_t spec_hist_n_ = 0;
    bool spec_alt_ = false;
    DeviceBuffer snap_tbl_;
    int snap_n_ = 0;
    std::size_t snap_max_ = 0;
    void spec_swap_states();
    DeviceBuffer replay_tbl_[2], conv_tbl_;
    int replay_n_ = 0, spec_par_ = 0;
    bool replay_batch_ = false;
    std::set<std::string> sabotage_;
    bool sab(const char* name) const { return !sabotage_.empty() && sabotage_.count(name) != 0; }
    bool verify_reset_ = false;
    std::string unzeroed_state() const;
    bool hc_fused_ = true;
    int hc_fused_max_t_ = 8;
    const float* q8_of_ = nullptr;
    bool ids_poll_ = true;
    bool topk_wave_ = true;
    bool rfuse_ = true;
    std::int32_t ids_tag_ = 0, pred_tag_ = 0;
    void wait_tagged_ids(std::int32_t* words, std::size_t n, std::int32_t tag);
    bool anyord_ = true;
    bool fuse_ = true;
    DeviceBuffer abl_r_;
    DeviceBuffer abl_id_;
    struct PfChain { std::uint64_t gdn = 0, h16 = 0, mma = 0, below = 0; } pf_chain_;
    const float* abl_chain_r() const { return abl_r_.data() ? abl_r_.as<float>() : abl_id_.as<float>(); }
    void inject(float* x, const float* y, const float* inj, int T);
    bool ids_zc_ = true;
    bool car_on_ = false;
    float car_beta_ = 1.f;
    int car_keep_ = 3;
    float car_win_beta_ = 1.f;
    bool car_audit_ = false;
    std::uint64_t car_audit_calls_ = 0, car_audit_n_ = 0, car_audit_bad_ = 0;
    std::size_t car_audit(const char* when);
    bool hc_check_ = false;
    std::vector<int> hc_check_tag_;
    int dd_mask_ = 0;
    bool gather_early_ = false;
    bool hitmiss_ = false;
    bool dmd_sep_ = false;
    int win_overlap_ = 0;
    cudaStream_t dmd_stream_ = nullptr;
    cudaEvent_t dmd_ev_ = nullptr;
    int cpu_miss_ = 0;
    int cpu_miss_cap_ = 6;
    int cpu_keep_ = 0;
    int cpu_frac_ = 100;
    int cpu_admit_ = 2;
    bool cpu_hint_ = true;
    std::vector<std::uint8_t> cpu_seen_;
    std::uint64_t cpu_admitted_ = 0, cpu_over_cap_ = 0;
    std::vector<std::int8_t> cpu_layer_ok_;
    cudaEvent_t cpu_ev_ = nullptr;
    void* cpu_ex_ = nullptr;
    void* cpu_call_ = nullptr;
    bool cpu_async_ = true;
    int cpu_ring_ = 4;
    std::uint32_t cpu_seq_ = 0;
    std::vector<void*> cpu_ring_call_;
    std::vector<cudaEvent_t> cpu_ring_ev_;
    std::uint64_t cpu_calls_ = 0, cpu_pairs_ = 0, cpu_experts_ = 0, cpu_unsupported_ = 0, cpu_slot_stalls_ = 0;
    double cpu_d2h_ms_ = 0, cpu_wait_ms_ = 0, cpu_lat_begin_us_ = 0, cpu_lat_first_us_ = 0, cpu_lat_p1_us_ = 0, cpu_lat_done_us_ = 0;
    std::uint64_t cpu_lat_n_ = 0;
    mutable bool cpu_line_out_ = false;
    int ab_fuse_ = 0;
    bool ab_fuse_seen_ = false;
    bool table_gather_ = true;
    bool tbl_val_ = true;
    bool hm_val_ = true;
    bool table_gather_explicit_ = false;
    bool attn_wmma_ = true;
    bool tp_attn_shard_ = false;
    bool qsa_index_ = true;
    bool sel_mma_ = true;
    bool mtp_qsa_ = true;
    bool sel_wmma_ = true;
    bool sel_row_ = true;
    bool gdn_chunk_ = true;
    bool gdn_check_ = false;
    bool gdn_mma_ = true;
    int gdn_min_rows_ = 64;
    int qsa_bound_ = 2051;
    long recall_from_ = -1;
    std::FILE* recall_fp_ = nullptr;
    DeviceBuffer recall_buf_;
    void qsa_recall(LayerState& st, int t0, int rs, int Tn, int pos0);
    int attn_mode_ = 0;
    int attn_split_min_ = -1;
    int attn_split_threshold() const;
    int kv_dtype_ = 0;
    std::size_t kv_bytes_ = 0;
    std::size_t kv_host_bytes_ = 0;
    int kv_host_planes_ = 0;
    int pf_n_ = 10;
    int pf_qmax_ = 7, pf_qwarm_ = 7;
    bool pf_conf_ = false;
    bool pf_conf_valid_ = false;
    int pf_n_default_ = -1, pf_vram_n_default_ = -1;
    int pf_vram_n_ = 10;
    float eps() const { return sab("eps10") ? cfg_.eps * 10.f : cfg_.eps; }

    struct LaneSlot {
        LaneSlot();
        ~LaneSlot();
        LaneSlot(LaneSlot&&) noexcept;
        LaneSlot& operator=(LaneSlot&&) noexcept;
        std::map<int, std::unique_ptr<LayerState>> states;
        std::unique_ptr<LayerState> mtp_st;
        DeviceBuffer mtp_q_rows;
        int mtp_q_n = 0;
        int mtp_q_pos0 = 0;
        std::int32_t mtp_q_tok[8] = {};
        DeviceBuffer snap_tbl;
        DeviceBuffer replay_tbl[2];
        DeviceBuffer conv_tbl;
        int spec_par = 0;
        std::vector<std::int64_t> hist;
        std::vector<std::int64_t> prev_eos;
        std::int64_t last_eos = -1;
        std::vector<ImageSpan> img_spans;
        std::uint64_t img_gen = 0;
        int img_first = -1;
        int img_last_end = 0;
        int img_delta = 0;
        std::vector<float> img_cos;
        std::vector<float> img_sin;
        std::unique_ptr<KvTail> kvt;
        int kvt_next = 0x7fffffff;
        std::uint64_t kv_host_digest = 0;
        bool kv_host_digest_valid = false;
        int kv_host_digest_pos = 0;
    };
    int cur_lane_ = 0;
    int num_lanes_ = 1;
    std::vector<LaneSlot> lanes_;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    std::unique_ptr<LoopAdapter> loop_adapter_;
    int loop_passes_ = 1;
    float loop_cd_omega_ = 0.0f;
    int cur_pass_ = 0;
    int cur_total_passes_ = 1;
    bool run_layers_open_ = false;
    bool draft_state_saved_ = false;
    std::size_t draft_hist_n_ = 0;
    std::int64_t draft_last_eos_ = -1;
    std::uint64_t loop_calls_ = 0;
    std::uint64_t loop_draft_steps_ = 0;
#endif
};

std::size_t engine_abi_sizeof() noexcept;
std::size_t engine_options_abi_sizeof() noexcept;

}
