#pragma once

#include "targets/qwen3_8_flash_next/gen/flash_piece_controller.h"
#include "targets/qwen3_8_flash_next/gen/serve_http.h"
#include "targets/qwen3_8_flash_next/gen/serve_job.h"
#include "targets/qwen3_8_flash_next/impl/generator.h"
#include "targets/qwen3_8_flash_next/impl/host_probe.h"
#include "targets/qwen3_8_flash_next/impl/kv_slots_policy.h"
#include "targets/qwen3_8_flash_next/impl/sampler.h"
#include "targets/qwen3_8_flash_next/impl/spec_depth.h"
#include "targets/qwen3_8_flash_next/impl/spec_gate.h"
#include "targets/qwen3_8_flash_next/impl/suffix_drafter.h"
#include "targets/qwen3_8_flash_next/impl/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace starlight::flash_next {

struct MultichatServeParams {
    int lanes = 1;
    int max_ctx = 32768;
    int prefill_chunk = 1024;
    int spec_k = 0;
    bool use_mtp = false;
    bool use_df = false;
    bool gate_default_on = false;
    bool gate_default_force = false;
    bool adapt_on = true;
    int copy_default_min = 0;
    int copy_default_k = 6;
    float draft_tau_default = 1.0f;
    double spec_keep_p = 0.0;
    int min_new = 0;
    int idle_lane_ttl_s = 0;
};

struct FlashChatLane {
    explicit FlashChatLane(int vocab, int spec_k, bool adapt_on, bool gate_on, bool gate_force)
        : counts(vocab),
          depth_policy(std::max(1, std::min(spec_k, k::kMaxT - 1)), adapt_on),
          spec_gate(std::max(1, std::min(spec_k, k::kMaxT - 1)), gate_on) {
        spec_gate.set_force(gate_force);
    }

    bool active = false;
    bool reading = false;
    bool writing = false;
    std::uint64_t job_id = 0;
    std::shared_ptr<serve::Job> job;

    std::vector<std::int32_t> prompt_ids;
    std::vector<std::int32_t> cache_keys;
    std::vector<Engine::ImageSpan> img_spans;
    int ckpt_mark = -1;
    int prefill_cursor = 0;
    int cached_tokens = 0;
    int n_new = 0;

    SamplerOptions so{};
    TokenCounts counts;
    SuffixDrafter drafter;
    SpecDepth depth_policy;
    SpecGate spec_gate;
    int depth_fixed = -1;
    int copy_lmin = 0;
    int copy_kmax = 6;
    float draft_tau = 1.0f;

    bool fast_spec = false;
    bool sampled_spec = false;
    bool device_topk = false;
    bool device_argmax = false;
    bool coupled_drafts = false;

    std::vector<float> first_logits;
    Generator::TopK cur_topk{};
    bool have_logits = false;
    bool have_topk = false;
    bool have_pending = false;
    int pending_id = -1;
    int generated_count = 0;
    int spec_proposed = 0;
    int spec_accepted = 0;
    int spec_relaxed = 0;

    std::chrono::steady_clock::time_point t_pf0{};
    std::chrono::steady_clock::time_point t_dec0{};
    double pf_ms = 0.0;
    hostprobe::Snap hs0{};
};

inline void run_multichat_serve_loop(
    Engine& eng,
    Generator& gen,
    const FlashTokenizer& tok,
    serve::JobQueue& jobq,
    std::atomic<bool>& engine_busy,
    std::mt19937_64& serve_seed_rng,
    const MultichatServeParams& p,
    hostprobe::Watch* host_watch = nullptr) {
    const int n_lanes = std::max(1, p.lanes);
    const std::uint32_t env_write_cap = [] {
        const char* v = std::getenv("STARLIGHT_FN_WRITE_PIECE_MAX");
        if (!v || !v[0]) v = std::getenv("STARLIGHT_FN_PIECE_MAX");
        return (v && v[0]) ? static_cast<std::uint32_t>(std::max(256, std::atoi(v))) : 1024U;
    }();
    const bool has_split = (eng.tp_world() > 1 || eng.peer() != nullptr);
    const bool tp2_split = (eng.tp_world() == 2);
    const std::uint32_t env_solo_cap = [tp2_split] {
        const char* v = std::getenv("STARLIGHT_FN_SOLO_PIECE_MAX");
        return (v && v[0]) ? static_cast<std::uint32_t>(std::max(256, std::atoi(v)))
                           : (tp2_split ? 1024U : 16384U);
    }();
    const std::uint32_t env_read_cap = [tp2_split] {
        const char* v = std::getenv("STARLIGHT_FN_READ_PIECE_MAX");
        return (v && v[0]) ? static_cast<std::uint32_t>(std::max(256, std::atoi(v)))
                           : (tp2_split ? 1024U : 8192U);
    }();
    const std::uint64_t env_solo_us = [tp2_split]() -> std::uint64_t {
        const char* v = std::getenv("STARLIGHT_FN_SOLO_PIECE_US");
        if (!v || !v[0]) return tp2_split ? multichat::kTp2SplitPieceUsDefault : multichat::kNoWriterSoloPieceUsDefault;
        const long long parsed = std::atoll(v);
        return parsed > 0 ? static_cast<std::uint64_t>(parsed) : 0ULL;
    }();
    const std::uint64_t env_read_us = [tp2_split]() -> std::uint64_t {
        const char* v = std::getenv("STARLIGHT_FN_READ_PIECE_US");
        if (!v || !v[0]) return tp2_split ? multichat::kTp2SplitPieceUsDefault : multichat::kNoWriterReadPieceUsDefault;
        const long long parsed = std::atoll(v);
        return parsed > 0 ? static_cast<std::uint64_t>(parsed) : 0ULL;
    }();
    const std::uint32_t piece_cap = std::max<std::uint32_t>(64U, env_write_cap);
    if (p.idle_lane_ttl_s > 0) {
        std::fprintf(stderr, "serve: idle chat expiry: %d s (an idle lane is cleared that long after its chat finishes, so a lone chat gets solo speed; --idle-lane-ttl-s)\n",
                     p.idle_lane_ttl_s);
    } else {
        std::fprintf(stderr, "serve: idle chat expiry: off (--idle-lane-ttl-s 0): an idle lane keeps its chat's cache until the lane is needed\n");
    }
    multichat::FlashPieceController ctrl(n_lanes, piece_cap);
    const double rearm_cooldown_s = kv_rearm_cooldown_seconds(std::getenv("STARLIGHT_FN_KV_REARM_COOLDOWN_S"));
    auto last_multi_at = std::chrono::steady_clock::now();
    if (tp2_split) {
        const char* pm = std::getenv("STARLIGHT_FN_PIECE_MIN");
        const char* tp = std::getenv("STARLIGHT_FN_TARGET_PIECE_US");
        const bool has_pm = (pm && pm[0]);
        const bool has_tp = (tp && tp[0]);
        ctrl.set_writer_active_bounds(has_pm ? 0U : 320U, has_tp ? 0U : 1'000'000U, 128U);
    }

    const bool adaptive_caps = !(std::getenv("STARLIGHT_FN_ADAPTIVE_CAPS") && std::getenv("STARLIGHT_FN_ADAPTIVE_CAPS")[0] == '0');
    if (adaptive_caps) {
        ctrl.enable_adaptive_no_writer_caps(env_solo_cap, env_read_cap, env_solo_us, env_read_us);
    }
    std::fprintf(stderr, "serve: piece plan: %s\n", ctrl.describe().c_str());
    {
        const auto& scfg = ctrl.config();
        if (adaptive_caps) {
            std::fprintf(stderr,
                         "serve: scheduler config: path=multi-chat target_piece_us=%u min_piece_tokens=%u max_piece_tokens=%u write_lead_us=%u adaptive_caps=on solo_cap=%u multi_cap=%u solo_us=%llu multi_us=%llu (caps_source=env_or_default)\n",
                         scfg.target_piece_us, scfg.min_piece_tokens, scfg.max_piece_tokens, scfg.write_lead_us,
                         env_solo_cap, env_read_cap,
                         static_cast<unsigned long long>(env_solo_us), static_cast<unsigned long long>(env_read_us));
        } else {
            std::fprintf(stderr,
                         "serve: scheduler config: path=multi-chat target_piece_us=%u min_piece_tokens=%u max_piece_tokens=%u write_lead_us=%u adaptive_caps=off (caps_source=env_or_default)\n",
                         scfg.target_piece_us, scfg.min_piece_tokens, scfg.max_piece_tokens, scfg.write_lead_us);
        }
    }

    std::vector<FlashChatLane> lanes;
    lanes.reserve(static_cast<std::size_t>(n_lanes));
    for (int i = 0; i < n_lanes; ++i) {
        lanes.emplace_back(eng.config().vocab, p.spec_k, p.adapt_on, p.gate_default_on, p.gate_default_force);
    }

    {
        std::vector<unsigned char> mask(static_cast<std::size_t>(eng.config().vocab), 0);
        for (int i = 0; i < std::min(tok.domain(), eng.config().vocab); ++i) {
            mask[static_cast<std::size_t>(i)] = tok.valid(i) ? 1 : 0;
        }
        gen.set_valid_mask(mask);
    }

    const bool unit_log = [] {
        const char* e = std::getenv("STARLIGHT_FN_UNIT_LOG");
        return e && e[0] == '1';
    }();
    const auto t_boot = std::chrono::steady_clock::now();
    auto now_s = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot).count();
    };

    std::uint64_t next_job_id = 1;
    bool poisoned = false;

    auto release_lane_state = [&](int l, bool select_first, bool clear_device_images) {
        FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
        if (clear_device_images && !L.img_spans.empty()) {
            try {
                if (select_first) gen.select_lane(l);
                eng.clear_images();
            } catch (...) {}
        }
        L.active = false;
        L.reading = false;
        L.writing = false;
        L.job.reset();
        L.have_logits = false;
        L.have_topk = false;
        L.have_pending = false;
        L.pending_id = -1;
        L.first_logits.clear();
        L.img_spans.clear();
        L.cache_keys.clear();
        L.prompt_ids.clear();
    };

    auto fail_lane_job = [&](int l, const std::string& msg, bool select_first) {
        FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
        if (L.job) L.job->fail(500, msg);
        if (host_watch) {
            host_watch->note("failed", L.hs0, true);
            host_watch->request_end();
        }
        release_lane_state(l, select_first, !poisoned);
        ctrl.finish_or_cancel(l, 0);
    };

    auto finish_lane_job = [&](int l, const char* finish_reason, bool select_first = false) {
        FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
        if (!L.active) return;
        if (L.job) {
            serve::Usage u;
            u.prompt_tokens = static_cast<int>(L.prompt_ids.size());
            u.completion_tokens = L.generated_count;
            u.cached_tokens = L.cached_tokens;
            u.prefill_ms = L.pf_ms;
            u.decode_ms = L.writing ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - L.t_dec0).count() : 0.0;
            u.spec_proposed = L.spec_proposed;
            u.spec_accepted = L.spec_accepted;
            u.finish = finish_reason;
            L.job->finish(u);
            std::fprintf(stderr, "serve[lane %d]: reply %d tokens in %.1f ms (%.2f tok/s), finish %s\n",
                         l, L.generated_count, u.decode_ms,
                         u.decode_ms > 0 ? 1000.0 * std::max(0, L.generated_count - 1) / u.decode_ms : 0.0,
                         u.finish.c_str());
        }
        const std::uint32_t retained = L.reading ? 0u : static_cast<std::uint32_t>(std::max(0, L.prefill_cursor));
        if (host_watch) {
            host_watch->note(finish_reason, L.hs0, std::string(finish_reason) == "failed");
            host_watch->request_end();
        }
        release_lane_state(l, select_first, true);
        ctrl.finish_or_cancel(l, retained);
    };

    auto step_1b_failed = [&](const std::exception& e) {
        std::fprintf(stderr, "serve: the KV-tail slot rule failed: %s\n", e.what());
        if (has_split) {
            poisoned = true;
            return;
        }
        for (int l = 0; l < n_lanes; ++l) {
            FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
            if (!L.active) continue;
            if (L.reading) {
                try {
                    gen.select_lane(l);
                    gen.abort_feed_cached(L.prefill_cursor);
                } catch (const std::exception& e_abort) {
                    std::fprintf(stderr, "serve[lane %d]: abort_feed_cached after the KV-tail slot rule failed: %s\n", l, e_abort.what());
                }
            }
            fail_lane_job(l, e.what(), false);
        }
    };

    auto admit_job = [&](std::shared_ptr<serve::Job> sjob) {
        if (!sjob) return;
        if (sjob->task) {
            sjob->task();
            return;
        }
        if (sjob->cancelled.load()) {
            serve::Usage u;
            u.finish = "cancelled";
            sjob->finish(u);
            return;
        }
        std::vector<int> ids = tok.encode(sjob->prompt_text);
        if (static_cast<int>(ids.size()) >= p.max_ctx) {
            sjob->fail(400, "This model's maximum context length is " + std::to_string(p.max_ctx) +
                                " tokens. However, your messages resulted in " + std::to_string(ids.size()) +
                                " tokens. Please reduce the length of the messages.");
            return;
        }
        std::vector<std::int32_t> prompt_ids(ids.begin(), ids.end());
        std::vector<Engine::ImageSpan> img_spans;
        std::vector<std::int32_t> cache_keys;
        if (!sjob->images.empty()) {
            const std::vector<int> padv = tok.encode(serve::kImagePad);
            if (padv.size() != 1) {
                sjob->fail(400, "the tokenizer has no single image placeholder token");
                return;
            }
            const std::int32_t pad = padv[0];
            std::vector<std::pair<int, int>> runs;
            const int n_p = static_cast<int>(prompt_ids.size());
            for (int i = 0; i < n_p;) {
                if (prompt_ids[static_cast<std::size_t>(i)] != pad) { ++i; continue; }
                int j = i;
                while (j < n_p && prompt_ids[static_cast<std::size_t>(j)] == pad) ++j;
                runs.emplace_back(i, j - i);
                i = j;
            }
            bool match = runs.size() == sjob->images.size();
            for (std::size_t k = 0; match && k < runs.size(); ++k) match = runs[k].second == sjob->images[k]->n;
            if (!match) {
                sjob->fail(400, "the picture placeholders in the prompt do not match the pictures sent");
                return;
            }
            cache_keys = prompt_ids;
            for (std::size_t k = 0; k < runs.size(); ++k) {
                const serve::ImageEmb& im = *sjob->images[k];
                img_spans.push_back(Engine::ImageSpan{runs[k].first, im.n, im.nx, im.ny, im.rows.data()});
                for (int r = 0; r < im.n; ++r) {
                    std::uint64_t z = im.key + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(r) + 1);
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                    z ^= z >> 31;
                    cache_keys[static_cast<std::size_t>(runs[k].first + r)] = static_cast<std::int32_t>(0x40000000u | static_cast<std::uint32_t>(z & 0x3FFFFFFFu));
                }
            }
        }

        if (poisoned) {
            sjob->fail(500, "flash_next: engine poisoned after peer lane drift");
            return;
        }
        const std::int32_t* key_ptr = cache_keys.empty() ? prompt_ids.data() : cache_keys.data();
        const int n_p = static_cast<int>(prompt_ids.size());
        std::vector<std::uint32_t> reuse(static_cast<std::size_t>(n_lanes), 0);
        int lane = -1;
        try {
            for (int l = 0; l < n_lanes; ++l) {
                if (ctrl.lane_meta(l).busy) continue;
                reuse[static_cast<std::size_t>(l)] = static_cast<std::uint32_t>(gen.prefix_reuse_tokens_for_lane(l, key_ptr, n_p));
            }
            lane = ctrl.pick_free_lane(reuse, sjob->api_key);
            if (lane < 0) {
                sjob->fail(503, "no free lane");
                return;
            }
            gen.select_lane(lane);
        } catch (const std::exception& e) {
            poisoned = true;
            std::fprintf(stderr, "serve: lane select failed (poisoning engine): %s\n", e.what());
            sjob->fail(500, e.what());
            return;
        }
        FlashChatLane& L = lanes[static_cast<std::size_t>(lane)];
        if (host_watch) {
            L.hs0 = host_watch->snap();
            host_watch->request_begin();
        }
        L.active = true;
        L.reading = true;
        L.writing = false;
        L.job_id = next_job_id++;
        L.job = std::move(sjob);
        L.prompt_ids = std::move(prompt_ids);
        L.cache_keys = std::move(cache_keys);
        L.img_spans = std::move(img_spans);
        L.n_new = std::min(L.job->max_tokens, p.max_ctx - n_p);
        L.generated_count = 0;
        L.spec_proposed = 0;
        L.spec_accepted = 0;
        L.spec_relaxed = 0;
        L.have_logits = false;
        L.have_topk = false;
        L.have_pending = false;
        L.pending_id = -1;
        L.first_logits.clear();

        L.ckpt_mark = -1;
        {
            const std::vector<int> im = tok.encode("<|im_start|>");
            if (im.size() == 1) {
                for (int i = n_p - 1; i > 0 && i >= n_p - 16; --i) {
                    if (L.prompt_ids[static_cast<std::size_t>(i)] == im[0]) {
                        L.ckpt_mark = i;
                        break;
                    }
                }
            }
            if (n_p >= 64 && L.ckpt_mark == -1) {
                std::fprintf(stderr, "serve[lane %d]: note: prompt (%d tokens) has no <|im_start|> in last 16 tokens; checkpoint restore inactive\n",
                             lane, n_p);
            }
        }

        L.so = SamplerOptions{};
        L.so.temperature = L.job->temperature;
        L.so.top_k = L.job->top_k;
        L.so.top_p = L.job->top_p;
        L.so.presence_penalty = L.job->temperature > 0.f ? L.job->presence_penalty : 0.f;
        L.so.seed = L.job->seed_set ? L.job->seed : static_cast<std::uint64_t>(serve_seed_rng());
        std::fill(L.counts.v.begin(), L.counts.v.end(), 0);
        L.so.counts = &L.counts.v;

        L.drafter = SuffixDrafter{};
        for (int id : L.prompt_ids) L.drafter.append(id);

        L.spec_gate.set_enabled(p.use_mtp && (L.job->gate_mode >= 0 ? L.job->gate_mode > 0 : p.gate_default_on));
        L.spec_gate.set_force(L.job->gate_mode >= 0 ? L.job->gate_mode == 2 : p.gate_default_force);
        if (p.use_df) L.spec_gate.set_enabled(false);
        L.spec_gate.set_kmax(L.job->gate_mode >= 10
                                 ? std::min(L.job->gate_mode - 10, std::min(p.spec_k, k::kMaxT - 1))
                                 : std::min(p.spec_k, k::kMaxT - 1));
        L.depth_fixed = L.job->depth_fixed;
        L.copy_lmin = L.job->copy_min >= 0 ? L.job->copy_min : p.copy_default_min;
        L.copy_kmax = L.job->copy_k > 0 ? std::min(L.job->copy_k, k::kMaxT - 1) : p.copy_default_k;
        L.draft_tau = L.job->dtau_pct > 0
                          ? std::max(0.2f, std::min(2.0f, static_cast<float>(L.job->dtau_pct) / 100.f))
                          : p.draft_tau_default;

        L.fast_spec = p.spec_k > 0 && L.so.temperature <= 0.f && L.so.presence_penalty == 0.f &&
                      eng.spec_rollback_enabled() && tok.stop_ids().size() <= 8;
        L.sampled_spec = p.use_mtp && p.spec_k > 0 && !L.fast_spec && eng.spec_rollback_enabled();
        const char* dtk_env = std::getenv("STARLIGHT_FN_DEVICE_TOPK");
        L.device_topk = L.so.temperature > 0.f && L.so.presence_penalty == 0.f &&
                        L.so.top_k >= 1 && L.so.top_k <= k::kTopkMax && tok.stop_ids().size() <= 8 &&
                        !(dtk_env && std::string(dtk_env) == "0");
        const char* darg_env = std::getenv("STARLIGHT_FN_DEVICE_ARGMAX");
        const char* tt_env = std::getenv("STARLIGHT_FN_TRACE_TOP1");
        L.device_argmax = L.so.temperature <= 0.f && L.so.presence_penalty == 0.f && tok.stop_ids().size() <= 8 &&
                          !(tt_env && tt_env[0] == '1') && !(darg_env && darg_env[0] == '0');
        L.coupled_drafts = p.use_mtp && L.device_topk &&
                           !(std::getenv("STARLIGHT_FN_SPEC_COUPLED") && std::getenv("STARLIGHT_FN_SPEC_COUPLED")[0] == '0');

        eng.clear_images();
        if (!L.img_spans.empty()) {
            eng.set_images(L.img_spans);
            std::fprintf(stderr, "serve[lane %d]: %zu picture(s) in the prompt: %zu image rows at positions",
                         lane, L.img_spans.size(),
                         static_cast<std::size_t>(std::accumulate(L.img_spans.begin(), L.img_spans.end(), 0,
                             [](int a, const Engine::ImageSpan& sp) { return a + sp.n; })));
            for (const auto& sp : L.img_spans) std::fprintf(stderr, " %d..%d (%d x %d)", sp.begin, sp.begin + sp.n - 1, sp.nx, sp.ny);
            std::fprintf(stderr, "\n");
        }
        eng.set_pf_depth(L.job->pf_depth);
        eng.set_pf_n(L.job->pf_n);

        L.t_pf0 = std::chrono::steady_clock::now();
        int start = 0;
        std::uint32_t remaining = 0;
        try {
            start = gen.begin_feed_cached(L.cache_keys.empty() ? L.prompt_ids.data() : L.cache_keys.data(), n_p, L.ckpt_mark);
            remaining = static_cast<std::uint32_t>(std::max(0, n_p - start));
            if (remaining == 0) {
                (void)gen.finish_feed_cached(n_p);
                L.have_logits = true;
            }
        } catch (const std::exception& e) {
            if (L.job) L.job->fail(500, e.what());
            if (host_watch) {
                host_watch->note("failed", L.hs0, true);
                host_watch->request_end();
            }
            release_lane_state(lane, false, true);
            return;
        }
        L.cached_tokens = std::max(0, start);
        L.prefill_cursor = start;
        ctrl.admit(lane, L.job_id, remaining, L.job->api_key);

        if (remaining == 0) {
            L.pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - L.t_pf0).count();
            L.reading = false;
            L.writing = true;
            L.t_dec0 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "serve[lane %d]: prefill %d tokens, %d restored from cache (0 prefilled)\n",
                         lane, n_p, L.cached_tokens);
        }
    };

    auto run_write_step = [&](int l) {
        FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
        if (!L.active || !L.writing) return;
        if (L.job && L.job->cancelled.load()) {
            finish_lane_job(l, "cancelled");
            return;
        }
        if (L.generated_count >= L.n_new) {
            finish_lane_job(l, "length");
            return;
        }
        if (L.device_topk) gen.set_topk(L.so.top_k);

        const StopPolicy stop_policy{p.min_new};
        auto valid = make_valid([&](int id) { return tok.valid(id); }, tok.stop_ids(), stop_policy, L.generated_count);
        auto stop_excl = [&]() {
            k::ArgmaxExcl e;
            if (L.generated_count < p.min_new) {
                for (int sid : tok.stop_ids()) e.id[e.n++] = sid;
            }
            return e;
        };

        const int next_id = L.have_pending
                                ? L.pending_id
                                : (L.have_topk
                                       ? gen.sample_topk_at(L.cur_topk, 0, L.so, static_cast<std::uint64_t>(gen.position()))
                                       : gen.sample_at(L.have_logits ? gen.last_logits() : L.first_logits, tok.domain(), valid, L.so, static_cast<std::uint64_t>(gen.position())));
        L.have_pending = false;
        L.have_topk = false;
        L.have_logits = false;
        if (next_id < 0) {
            finish_lane_job(l, "length");
            return;
        }
        const bool stop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), next_id) != tok.stop_ids().end();
        const std::string piece = tok.decode_token(next_id);
        if (!stop && L.job) L.job->push_text(piece);
        if (L.job) L.job->flush();
        L.drafter.append(next_id);
        ++L.generated_count;
        L.counts.add(next_id);
        if (stop) {
            finish_lane_job(l, "stop");
            return;
        }
        if (L.generated_count >= L.n_new) {
            finish_lane_job(l, "length");
            return;
        }

        int draft_k = 0;
        bool gated_cycle = false;
        double gate_q[8] = {};
        auto gate_row_conf = [&](const unsigned long long* keys) {
            float lg[k::kTopkMax];
            int id = 0, n = 0;
            while (n < L.so.top_k && n < k::kTopkMax && keys && k::topk_key_decode(keys[n], &id, &lg[n])) ++n;
            return SpecGate::nucleus_top1(lg, n, L.so.temperature, L.so.top_p);
        };
        std::int32_t draft_tokens[8];
        bool copy_cycle = false;
        if (p.spec_k > 0 && p.use_mtp && L.copy_lmin >= 3 && L.depth_fixed < 0 && (L.fast_spec || L.sampled_spec)) {
            int cm = std::min({L.copy_kmax, k::kMaxT - 1, L.n_new - L.generated_count});
            if (L.generated_count < p.min_new) cm = std::min(cm, p.min_new - L.generated_count - 1);
            if (cm > 0) {
                std::int32_t ct[8];
                const int cn = L.drafter.propose(cm, ct);
                if (cn > 0 && L.drafter.last_match() >= L.copy_lmin) {
                    copy_cycle = true;
                    draft_k = cn;
                    for (int c = 0; c < cn; ++c) draft_tokens[c] = ct[c];
                }
            }
        }
        if (p.spec_k > 0 && !copy_cycle) {
            int max_draft = std::min({p.spec_k, k::kMaxT - 1, L.n_new - L.generated_count});
            if (p.use_mtp && L.generated_count < p.min_new) max_draft = std::min(max_draft, p.min_new - L.generated_count - 1);
            const bool gated = p.use_mtp && L.coupled_drafts && L.spec_gate.enabled() && L.depth_fixed < 0;
            if (p.use_mtp && max_draft > 0 && L.depth_fixed >= 0) max_draft = std::min(max_draft, L.depth_fixed);
            else if (p.use_mtp && max_draft > 0 && !gated) max_draft = L.depth_policy.choose(max_draft);
#if defined(STARLIGHT_FN_CUDA_DFLASH_DRAFT)
            if (p.use_df) {
                if (max_draft > 0) {
                    Engine::MtpSampling sp;
                    sp.valid = gen.valid_mask_dev();
                    sp.excl = stop_excl();
                    sp.K = L.so.top_k;
                    sp.temperature = L.so.temperature * L.draft_tau;
                    sp.top_p = L.so.top_p;
                    for (int c = 0; c < 8; ++c) sp.u[c] = unit_uniform(L.so.seed, static_cast<std::uint64_t>(gen.position() + 1 + c));
                    sp.gumbel = coupling_gumbel();
                    sp.seed = L.so.seed;
                    sp.index0 = static_cast<std::uint64_t>(gen.position() + 1);
                    draft_k = eng.dflash_draft(next_id, gen.position(), max_draft, draft_tokens, &sp, L.coupled_drafts);
                }
            } else
#endif
            if (p.use_mtp && max_draft > 0) {
                if (L.coupled_drafts) {
                    Engine::MtpSampling sp;
                    sp.valid = gen.valid_mask_dev();
                    sp.excl = stop_excl();
                    sp.K = L.so.top_k;
                    sp.temperature = L.so.temperature * L.draft_tau;
                    sp.top_p = L.so.top_p;
                    for (int c = 0; c < 8; ++c) sp.u[c] = unit_uniform(L.so.seed, static_cast<std::uint64_t>(gen.position() + 1 + c));
                    sp.gumbel = coupling_gumbel();
                    sp.seed = L.so.seed;
                    sp.index0 = static_cast<std::uint64_t>(gen.position() + 1);
                    eng.mtp_keys_arm(gated);
                    if (gated) {
                        sp.gate = [&](int c, const unsigned long long* keys) {
                            gate_q[c] = gate_row_conf(keys);
                            return L.spec_gate.extend(c + 1, gate_q);
                        };
                    }
                    draft_k = eng.mtp_draft(next_id, max_draft, draft_tokens, &sp);
                    gated_cycle = gated;
                } else {
                    eng.mtp_draft(next_id, max_draft, draft_tokens);
                    draft_k = max_draft;
                }
            } else if (!p.use_mtp) {
                draft_k = L.drafter.propose(max_draft, draft_tokens);
            }
        }

        const auto t_step0 = std::chrono::steady_clock::now();
        if (draft_k <= 0) {
            const std::int32_t t = next_id;
            if (L.device_topk) {
                L.cur_topk = gen.feed_topk(&t, 1, stop_excl());
                L.have_topk = true;
            } else if (L.device_argmax) {
                L.pending_id = gen.feed_argmax(&t, 1, stop_excl());
                L.have_pending = true;
            } else {
                (void)gen.feed(&t, 1);
                L.have_logits = true;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            if (p.use_mtp) L.depth_policy.record(0, ms, 0);
        } else if (L.fast_spec && (L.generated_count >= p.min_new || L.generated_count + draft_k < p.min_new)) {
            L.spec_proposed += draft_k;
            std::int32_t win_tokens[9];
            win_tokens[0] = next_id;
            for (int d = 0; d < draft_k; ++d) win_tokens[d + 1] = draft_tokens[d];
            const int win_T = 1 + draft_k;
            k::ArgmaxExcl excl;
            if (L.generated_count < p.min_new) {
                for (int sid : tok.stop_ids()) excl.id[excl.n++] = sid;
            }
            const std::int32_t* y = gen.feed_window_argmax(win_tokens, win_T, excl);
            int accepted = 0;
            bool halt = false;
            for (int d = 0; d < draft_k; ++d) {
                if (y[d] != draft_tokens[d]) break;
                const int did = draft_tokens[d];
                const bool dstop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), did) != tok.stop_ids().end();
                if (!dstop && L.job) L.job->push_text(tok.decode_token(did));
                L.drafter.append(did);
                ++L.generated_count;
                L.counts.add(did);
                ++accepted;
                if (dstop) halt = true;
                if (dstop || L.generated_count >= L.n_new) break;
            }
            if (L.job) L.job->flush();
            L.spec_accepted += accepted;
            gen.spec_commit(accepted);
            L.have_pending = true;
            L.pending_id = y[accepted];
            if (halt) {
                finish_lane_job(l, "stop");
                return;
            }
            if (L.generated_count >= L.n_new) {
                finish_lane_job(l, "length");
                return;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            if (p.use_mtp && !copy_cycle) L.depth_policy.record(draft_k, ms, accepted);
        } else if (L.sampled_spec) {
            L.spec_proposed += draft_k;
            std::int32_t win_tokens[9];
            win_tokens[0] = next_id;
            for (int d = 0; d < draft_k; ++d) win_tokens[d + 1] = draft_tokens[d];
            const int win_T = 1 + draft_k;
            const int win_pos0 = gen.position();
            const float* win_lg = nullptr;
            const Generator::TopK* win_topk = nullptr;
            if (L.device_topk) win_topk = &gen.feed_window_topk(win_tokens, win_T, stop_excl());
            else win_lg = gen.feed_window_logits(win_tokens, win_T);
            const int V = eng.config().vocab;
            int accepted = 0, bonus = -1;
            bool halt = false;
            std::vector<float> lg_at(L.device_topk ? 0 : static_cast<std::size_t>(V));
            for (int d = 0; d <= draft_k; ++d) {
                int sampled_id;
                bool kept_relaxed = false;
                if (win_topk) {
                    if (p.spec_keep_p > 0.0 && !copy_cycle && d < draft_k) {
                        const RowVerdict rv = verify_row(win_topk->id[d], win_topk->logit[d], win_topk->n[d], L.so, L.so.seed,
                                                         static_cast<std::uint64_t>(win_pos0 + d + 1), draft_tokens[d], p.spec_keep_p);
                        sampled_id = rv.emit;
                        kept_relaxed = rv.relaxed;
                    } else {
                        sampled_id = gen.sample_topk_at(*win_topk, d, L.so, static_cast<std::uint64_t>(win_pos0 + d + 1));
                    }
                } else {
                    std::copy_n(win_lg + std::size_t(d) * V, V, lg_at.data());
                    auto wvalid = make_valid([&](int id) { return tok.valid(id); }, tok.stop_ids(), stop_policy, L.generated_count);
                    sampled_id = gen.sample_at(lg_at, tok.domain(), wvalid, L.so, static_cast<std::uint64_t>(win_pos0 + d + 1));
                }
                if (d == draft_k) {
                    bonus = sampled_id;
                    break;
                }
                if (sampled_id != draft_tokens[d]) {
                    bonus = sampled_id;
                    break;
                }
                if (kept_relaxed) ++L.spec_relaxed;
                const int did = draft_tokens[d];
                const bool dstop = std::find(tok.stop_ids().begin(), tok.stop_ids().end(), did) != tok.stop_ids().end();
                if (!dstop && L.job) L.job->push_text(tok.decode_token(did));
                L.drafter.append(did);
                ++L.generated_count;
                L.counts.add(did);
                ++accepted;
                if (dstop) halt = true;
                if (dstop || L.generated_count >= L.n_new) break;
            }
            if (L.job) L.job->flush();
            L.spec_accepted += accepted;
            gen.spec_commit(accepted);
            if (bonus >= 0) {
                L.have_pending = true;
                L.pending_id = bonus;
            }
            if (halt) {
                finish_lane_job(l, "stop");
                return;
            }
            if (L.generated_count >= L.n_new) {
                finish_lane_job(l, "length");
                return;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            if (gated_cycle) {
                for (int d = 0; d < draft_k; ++d) gate_q[d] = gate_row_conf(eng.mtp_dump_keys(d));
                L.spec_gate.observe(draft_k, gate_q, accepted);
                L.spec_gate.cycle(draft_k, ms, 1 + accepted);
            }
            if (p.use_mtp && !copy_cycle) L.depth_policy.record(draft_k, ms, accepted);
        } else {
            const std::int32_t t = next_id;
            if (L.device_topk) {
                L.cur_topk = gen.feed_topk(&t, 1, stop_excl());
                L.have_topk = true;
            } else if (L.device_argmax) {
                L.pending_id = gen.feed_argmax(&t, 1, stop_excl());
                L.have_pending = true;
            } else {
                (void)gen.feed(&t, 1);
                L.have_logits = true;
            }
        }
    };

    auto cancel_if_requested = [&](int l) -> bool {
        FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
        if (!L.active || !L.job || !L.job->cancelled.load(std::memory_order_acquire)) return false;
        ctrl.mark_cancel_in_flight(l);
        if (L.reading) {
            gen.select_lane(l);
            gen.abort_feed_cached(L.prefill_cursor);
        }
        if (unit_log) {
            std::fprintf(stderr, "{\"event\":\"cancel\",\"lane\":%d,\"job_id\":%llu,\"t_s\":%.6f}\n",
                         l, static_cast<unsigned long long>(L.job_id), now_s());
        }
        finish_lane_job(l, "cancelled");
        return true;
    };

    for (;;) {
        for (int l = 0; l < n_lanes; ++l) cancel_if_requested(l);

        const auto now_tp = std::chrono::steady_clock::now();
        try {
            if (ctrl.active_count() > 1) {
                last_multi_at = now_tp;
                eng.retire_kv_tail_slots_if_concurrent(ctrl.active_count());
            } else {
                if (p.idle_lane_ttl_s > 0) {
                    for (int l = 0; l < n_lanes; ++l) {
                        const FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
                        const auto& lm = ctrl.lane_meta(l);
                        const double idle_s = std::chrono::duration<double>(now_tp - lm.last_finish_at).count();
                        if (idle_lane_should_evict(L.active || lm.busy, lm.ever_finished, lm.retained_tokens, idle_s, p.idle_lane_ttl_s)) {
                            std::fprintf(stderr, "serve[lane %d]: idle TTL %d s expired (%u retained tokens cleared)\n",
                                         l, p.idle_lane_ttl_s, lm.retained_tokens);
                            gen.select_lane(l);
                            gen.clear_lane_prefix_cache();
                            gen.reset();
                            ctrl.clear_retained(l);
                        }
                    }
                }
                const double single_elapsed_s = std::chrono::duration<double>(now_tp - last_multi_at).count();
                eng.rearm_kv_tail_slots_if_idle(ctrl.active_count(), single_elapsed_s, rearm_cooldown_s);
            }
        } catch (const std::exception& e) {
            step_1b_failed(e);
        }

        while (ctrl.has_free_lane()) {
            const bool need_wake = (p.idle_lane_ttl_s > 0) || eng.kv_tail_car_retired();
            std::shared_ptr<serve::Job> next_j = ctrl.any_busy() ? jobq.try_pop() : (need_wake ? jobq.pop_for(500) : jobq.pop());
            if (!next_j) {
                if (!ctrl.any_busy() && jobq.closed()) return;
                break;
            }
            try {
                admit_job(std::move(next_j));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "serve: admit failed: %s\n", e.what());
            }
        }

        if (poisoned) {
            for (int l = 0; l < n_lanes; ++l) {
                FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
                if (!L.active) continue;
                if (L.reading) {
                    try {
                        gen.abort_feed_cached(L.prefill_cursor);
                    } catch (const std::exception& e_abort) {
                        std::fprintf(stderr, "serve[lane %d]: abort_feed_cached on poison failed: %s\n", l, e_abort.what());
                    }
                }
                fail_lane_job(l, "flash_next: engine poisoned after peer lane drift", false);
            }
            engine_busy.store(false);
            continue;
        }
        for (int l = 0; l < n_lanes; ++l) cancel_if_requested(l);

        const starlight::runtime::Unit u = ctrl.next_unit();
        if (u.kind == starlight::runtime::UnitKind::None) continue;

        engine_busy.store(true);
        const double t0_s = now_s();
        const auto t_u0 = std::chrono::steady_clock::now();

        if (u.kind == starlight::runtime::UnitKind::ReadPiece) {
            const int l = static_cast<int>(u.lane);
            if (cancel_if_requested(l)) {
                engine_busy.store(ctrl.any_busy());
                continue;
            }
            FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
            gen.select_lane(l);
            if (L.job) {
                eng.set_pf_depth(L.job->pf_depth);
                eng.set_pf_n(L.job->pf_n);
            }
            const int total = static_cast<int>(L.prompt_ids.size());
            const int piece_len = std::min(static_cast<int>(u.tokens), std::max(0, total - L.prefill_cursor));
            try {
                gen.set_cancel(L.job ? &L.job->cancelled : nullptr);
                gen.step_feed_piece(L.prompt_ids.data(), total, L.ckpt_mark, L.prefill_cursor, piece_len);
                gen.set_cancel(nullptr);
                L.prefill_cursor += piece_len;
                const bool complete = (L.prefill_cursor >= total);
                const std::uint64_t us = static_cast<std::uint64_t>(std::max<long long>(1,
                    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_u0).count()));
                if (complete) {
                    (void)gen.finish_feed_cached(total);
                    L.have_logits = true;
                    L.pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - L.t_pf0).count();
                    L.reading = false;
                    L.writing = true;
                    L.t_dec0 = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "serve[lane %d]: prefill %d tokens, %d restored, %d prefilled in %.1f ms\n",
                                 l, total, L.cached_tokens, total - L.cached_tokens, L.pf_ms);
                }
                ctrl.record_read_piece(l, static_cast<std::uint32_t>(piece_len), us, complete);
                if (unit_log) {
                    std::fprintf(stderr, "{\"event\":\"unit\",\"kind\":\"read_piece\",\"lane\":%d,\"job_id\":%llu,\"tokens\":%d,\"t_start_s\":%.6f,\"t_end_s\":%.6f}\n",
                                 l, static_cast<unsigned long long>(L.job_id), piece_len, t0_s, now_s());
                }
            } catch (const PrefillCancelled& pc) {
                gen.set_cancel(nullptr);
                gen.abort_feed_cached(pc.pos);
                finish_lane_job(l, "cancelled");
            } catch (const std::exception& e) {
                gen.set_cancel(nullptr);
                if (L.reading) {
                    try {
                        gen.abort_feed_cached(L.prefill_cursor);
                    } catch (const std::exception& e_abort) {
                        std::fprintf(stderr, "serve[lane %d]: abort_feed_cached failed: %s\n", l, e_abort.what());
                    }
                }
                if (has_split) poisoned = true;
                fail_lane_job(l, e.what(), false);
            }
        } else if (u.kind == starlight::runtime::UnitKind::WriteRound) {
            for (int l = 0; l < n_lanes; ++l) {
                FlashChatLane& L = lanes[static_cast<std::size_t>(l)];
                if (!L.active || !L.writing) continue;
                gen.select_lane(l);
                if (L.job) {
                    eng.set_pf_depth(L.job->pf_depth);
                    eng.set_pf_n(L.job->pf_n);
                }
                try {
                    run_write_step(l);
                } catch (const std::exception& e) {
                    if (has_split) poisoned = true;
                    fail_lane_job(l, e.what(), false);
                    if (poisoned) break;
                }
            }
            const std::uint64_t us = static_cast<std::uint64_t>(std::max<long long>(1,
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_u0).count()));
            ctrl.record_write_round(us);
            if (unit_log) {
                std::fprintf(stderr, "{\"event\":\"unit\",\"kind\":\"write_round\",\"t_start_s\":%.6f,\"t_end_s\":%.6f}\n",
                             t0_s, now_s());
            }
        }
        engine_busy.store(ctrl.any_busy());
    }
}

}
