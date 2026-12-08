#include "runtime/tp2/tp_engine.h"
#include "runtime/tp2/mb_prefix_cache.h"
#include "runtime/tp2/tp_executor_route.h"
#include "runtime/engine/request_options.h"
#include "runtime/tp2/tp_request_build.h"
#include "runtime/tp2/request_limits.h"
#include "runtime/tp2/cache_cut.h"
#include "runtime/tp2/join_policy.h"
#include "runtime/tp2/limit_words.h"
#include "runtime/engine/piece_share.h"
#include "runtime/tp2/host_kv_parked.h"
#include "runtime/tp2/tp2_budget.h"
#include "artifact/reader.h"
#include "product/engine_admission.h"
#include "targets/qwen3_6_27b/impl/load/tp_load.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_sidecar.h"
#include "ops/dflash2/dflash2_attention.cuh"
#include "core/vram_trace.h"

#include <cuda_runtime.h>
#include "runtime/contract/sampling.h"
#include "runtime/engine/engine_handle_impl.h"
#include <starlight/targets/qwen3_6/frontend_resources.h>
#include <starlight/targets/qwen3_6/prepared_prompt.h>
#include <starlight/targets/qwen3_6/vision_control.h>

#include <algorithm>
#include <numeric>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <stdexcept>
#include <string>
#include <functional>
#include <thread>
#include <utility>

namespace starlight::runtime {
template class ConcurrentExecutor<tp2::TpQwenInstance>;
}

namespace starlight::runtime::tp2 {

using starlight::targets::qwen3_6::FrontendResources;
using starlight::targets::qwen3_6::FrontendOptions;
using starlight::targets::qwen3_6::OutputSession;
using starlight::targets::qwen3_6::PreparedPromptAccess;
using starlight::targets::qwen3_6::PreparedPromptData;
using starlight::targets::qwen3_6::PublishedOutput;
using starlight::targets::qwen3_6::frontend_internal::Tokenizer;
using starlight::targets::qwen3_6::frontend_internal::TokenizerResources;

namespace {

std::size_t valid_utf8_prefix_size(std::string_view bytes) {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const auto lead         = static_cast<unsigned char>(bytes[offset]);
        std::size_t length      = 0;
        std::uint32_t codepoint = 0;
        std::uint32_t minimum   = 0;
        if (lead <= 0x7fU) {
            length    = 1;
            codepoint = lead;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length    = 2;
            codepoint = lead & 0x1fU;
            minimum   = 0x80U;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length    = 3;
            codepoint = lead & 0x0fU;
            minimum   = 0x800U;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length    = 4;
            codepoint = lead & 0x07U;
            minimum   = 0x10000U;
        } else {
            return offset;
        }
        if (offset + length > bytes.size()) { return offset; }
        for (std::size_t index = 1; index < length; ++index) {
            const auto byte = static_cast<unsigned char>(bytes[offset + index]);
            if ((byte & 0xc0U) != 0x80U) { return offset; }
            codepoint = (codepoint << 6U) | (byte & 0x3fU);
        }
        if (codepoint < minimum || (codepoint >= 0xd800U && codepoint <= 0xdfffU) ||
            codepoint > 0x10ffffU) {
            return offset;
        }
        offset += length;
    }
    return offset;
}

struct Utf8StreamBuffer {
    std::string pending;

    std::string feed(std::string_view bytes) {
        pending.append(bytes);
        const std::size_t valid = valid_utf8_prefix_size(pending);
        if (valid == 0) { return {}; }
        std::string ready = pending.substr(0, valid);
        pending.erase(0, valid);
        return ready;
    }

    std::string finish() {
        if (pending.empty()) { return {}; }
        pending.clear();
        return "\xef\xbf\xbd";
    }
};

void append_published(const PublishedOutput& published, OutputSink* sink,
                      Utf8StreamBuffer& content_utf8, Utf8StreamBuffer& reasoning_utf8,
                      std::string& content, std::string& reasoning) {
    for (const OutputDelta& delta : published) {
        std::string& full =
            delta.channel == OutputChannel::Reasoning ? reasoning : content;
        Utf8StreamBuffer& buf =
            delta.channel == OutputChannel::Reasoning ? reasoning_utf8 : content_utf8;
        const std::string ready = buf.feed(delta.text);
        full += ready;
        if (sink != nullptr && !ready.empty()) {
            sink->publish(OutputDelta{delta.channel, ready});
        }
    }
}

}

namespace {

constexpr bool kJoinDefaultOn = true;
bool join_switch_on() {
    static const bool on = [] {
        const char* v = std::getenv("STARLIGHT_JOIN");
        if (v == nullptr || v[0] == '\0') { return kJoinDefaultOn; }
        return v[0] != '0';
    }();
    return on;
}

JoinSpeed join_speed_of(const TpBackendOptions& bo, bool request_mtp) {
    if (bo.speculative_backend == SpeculativeBackend::DFlash2) { return JoinSpeed::DFlash2; }
    return request_mtp ? JoinSpeed::Mtp : JoinSpeed::Plain;
}

constexpr bool kShareDefaultOn = true;
bool share_switch_on() {
    static const bool on = [] {
        const char* v = std::getenv("STARLIGHT_SHARE");
        if (v == nullptr || v[0] == '\0') { return kShareDefaultOn; }
        return v[0] != '0';
    }();
    return on;
}

constexpr std::uint32_t kReadPieceDefault = 512;
std::uint32_t read_piece_tokens_now() {
    static const std::uint32_t tokens = [] {
        const char* v = std::getenv("STARLIGHT_READ_PIECE");
        if (v == nullptr || v[0] == '\0') { return kReadPieceDefault; }
        const long n = std::strtol(v, nullptr, 10);
        if (n <= 0) { return std::uint32_t{0}; }
        const std::uint32_t c = static_cast<std::uint32_t>(std::clamp<long>(n, 64, 1024));
        return c - c % 64;
    }();
    return tokens;
}

std::uint32_t write_lead_us_now() {
    static const std::uint32_t us = [] {
        const char* v = std::getenv("STARLIGHT_WRITE_LEAD_MS");
        if (v == nullptr || v[0] == '\0') { return std::uint32_t{500'000}; }
        const long ms = std::strtol(v, nullptr, 10);
        return static_cast<std::uint32_t>(std::clamp<long>(ms, 0, 60'000) * 1000);
    }();
    return us;
}

}

TPEngine::TPEngine(EngineOptions options)
    : options_(options),
      shared_(std::make_shared<SharedState>()) {
    shared_->options = options;

    TpBackendOptions b_opts;
    b_opts.kvarn_k_bits = options.cache_type_k_bits;
    b_opts.kvarn_v_bits = options.cache_type_v_bits;
    if (options.devices.size() >= 2) {
        b_opts.devices = options.devices;
    } else {
        b_opts.devices = {0, 1};
    }
    const int tp_world = static_cast<int>(b_opts.devices.size());
    if (tp_world < 2) {
        static const bool allow_w1 = [] {
            const char* v = std::getenv("STARLIGHT_TP_ALLOW_WORLD1");
            return v != nullptr && v[0] == '1';
        }();
        if (!allow_w1 || tp_world < 1) {
            throw std::invalid_argument(
                "TPEngine: world=" + std::to_string(tp_world) + " requested; TP needs >=2 ranks to "
                "reduce across. Refusing before any device touch — this is a CAPABILITY gate, not a "
                "capacity verdict." +
                std::string(tp_world == 1 && !allow_w1
                                ? " (STARLIGHT_TP_ALLOW_WORLD1=1 admits a deliberate single-rank probe.)"
                                : ""));
        }
    }
    b_opts.workspace_bytes =
        (1ULL << 30) + 2ULL * 1024 * 1024 * (options.prefill_chunk > 512 ? options.prefill_chunk - 512 : 0);
    if (const char* ws_env = std::getenv("STARLIGHT_WORKSPACE_MIB")) {
        const long ws_mib = std::strtol(ws_env, nullptr, 10);
        if (ws_mib <= 0) {
            throw std::invalid_argument("STARLIGHT_WORKSPACE_MIB must be a positive integer (MiB)");
        }
        if (static_cast<std::uint64_t>(ws_mib) * 1024ULL * 1024ULL < b_opts.workspace_bytes) {
            std::fprintf(stderr,
                         "[tp2] STARLIGHT_WORKSPACE_MIB=%ld overrides the %llu MiB default work arena "
                         "(supported only at proportionally small --prefill-chunk; arena throws loudly on exhaustion)\n",
                         ws_mib,
                         static_cast<unsigned long long>(b_opts.workspace_bytes / (1024ULL * 1024ULL)));
            b_opts.workspace_bytes = static_cast<std::uint64_t>(ws_mib) * 1024ULL * 1024ULL;
        }
    }

    if (const auto why = starlight::product::two_card_refusal(options)) { throw std::invalid_argument(*why); }
    static_assert(starlight::product::kDFlash2MaxLanes == starlight::ops::dflash2::kDFlash2MaxLanes,
                  "product::kDFlash2MaxLanes (the table's lane limit) must be the DFlash2 launchers' own constant");

    int draft_tokens = options.speculative.draft_tokens;
    if (options.speculative.backend == SpeculativeBackend::DFlash2) {
        if (draft_tokens == 0) {
            draft_tokens = starlight::product::kDFlash2MaxWindow;
        }
    } else if (options.speculative.backend != SpeculativeBackend::None) {
        if (draft_tokens == 0) {
            draft_tokens = 3;
        }
        if (options.speculative.mtp_adaptive) {
            draft_tokens = std::max(1, std::min(static_cast<int>(options.speculative.mtp_draft_min_adaptive),
                                       5));
        }
    } else {
        draft_tokens = 0;
    }
    b_opts.mtp_k = draft_tokens;
    b_opts.vision                  = options.enable_vision;
    b_opts.vision_max_tokens       = options.vision_max_tokens;
    b_opts.speculative_backend = options.speculative.backend;
    {
        const char* pool_env = std::getenv("STARLIGHT_KV_POOL");
        b_opts.kv_pool_shared = !(pool_env != nullptr && pool_env[0] == '0');
    }
    b_opts.mtp_adaptive            = options.speculative.mtp_adaptive;
    b_opts.mtp_draft_max           = static_cast<int>(options.speculative.mtp_draft_max);
    b_opts.mtp_draft_min_adaptive  = static_cast<int>(options.speculative.mtp_draft_min_adaptive);
    b_opts.mtp_ngram_mod           = options.speculative.mtp_ngram_mod;
    b_opts.ngram_mod_n_min         = static_cast<int>(options.speculative.ngram_mod_n_min);
    b_opts.ngram_mod_n_max         = static_cast<int>(options.speculative.ngram_mod_n_max);
    b_opts.ngram_mod_seed          = options.speculative.ngram_mod_seed;
    b_opts.dflash2_sidecar         = options.dflash2_sidecar;
    b_opts.max_concurrency = static_cast<int>(options.max_concurrency);
    if (b_opts.speculative_backend == SpeculativeBackend::DFlash2 && b_opts.max_concurrency >= 1) {
        b_opts.d2_mb_band_cols = TpBackend::dflash2_mb_band_cols(options.artifact_path.string());
    }
    b_opts.prefill_chunk   = options.prefill_chunk;
    const bool prefix_cache_resident = tp2::Budget::is_prefix_cache_resident(
        options.prefix_cache, options.prefix_cache_capacity);
    b_opts.prefix_cache    = prefix_cache_resident;
    const bool is_kvarn = is_kvarn_storage(options.kv_cache);
    const bool is_i8_kv = options.kv_cache == KvCacheStorage::Int8Group64;
    const bool is_i4_kv = options.kv_cache == KvCacheStorage::Int4Group64;
    const bool is_nvfp4_kv = options.kv_cache == KvCacheStorage::Nvfp4Group16;
    const bool is_bf16_kv = !is_kvarn && !is_i8_kv && !is_i4_kv && !is_nvfp4_kv;
    tp2::DrafterBudgetBackend drafter_backend = tp2::DrafterBudgetBackend::None;
    std::uint64_t drafter_measured_weights_bytes = 0;
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        break;
    case SpeculativeBackend::Mtp:
        drafter_backend = tp2::DrafterBudgetBackend::Mtp;
        break;
    case SpeculativeBackend::DFlash:
        throw std::logic_error("TP2: --spec dflash reached the drafter mapping (product::two_card_refusal must have refused it)");
    case SpeculativeBackend::DFlash2:
        drafter_backend = tp2::DrafterBudgetBackend::DFlash2;
        drafter_measured_weights_bytes =
            starlight::targets::qwen3_6_27b::detail::DFlash2Sidecar::measure_backing_bytes(
                options.dflash2_sidecar);
        std::printf("[tp2] drafter-weights MEASURED (dflash2 sidecar): %llu MiB/rank backing from %s\n",
                    static_cast<unsigned long long>(drafter_measured_weights_bytes / (1024 * 1024)),
                    options.dflash2_sidecar.string().c_str());
        break;
    }
    const std::uint64_t tier_kv_bytes_per_token = tp2::Budget::kv_bytes_for_tier(
        options.kv_cache, options.cache_type_k_bits, options.cache_type_v_bits);
    const std::uint64_t kv_lanes = static_cast<std::uint64_t>(std::max(1, b_opts.max_concurrency));
    std::uint64_t lane_state_bytes = 0;
    if (kv_lanes > 1) {
        TpBackendOptions plan_opts = b_opts;
        plan_opts.kv_cache = options.kv_cache;
        lane_state_bytes = TpBackend::planned_lane_state_bytes(plan_opts, tp_world,
                                                               static_cast<int>(kv_lanes));
        std::printf("[tp2] lanes=%llu: each lane owns its KV region (--kv-capacity / --max-context are "
                    "PER-LANE sizes); decoder-state growth beyond the KV regions = %llu MiB/rank "
                    "(planned)\n",
                    static_cast<unsigned long long>(kv_lanes),
                    static_cast<unsigned long long>(lane_state_bytes / (1024 * 1024)));
    }
    std::uint64_t decoder_excess_bytes = 0;
    {
        TpBackendOptions plan_opts = b_opts;
        plan_opts.kv_cache = options.kv_cache;
        decoder_excess_bytes = TpBackend::planned_base_state_excess_bytes(
            plan_opts, tp_world, tp2::Budget::kDecoderFixedBaseBytes);
        std::printf("[tp2] decoder-state arena (non-KV) beyond the budget's %llu MiB base = %llu MiB/rank "
                    "(planned, priced into the auto proposal)\n",
                    static_cast<unsigned long long>(tp2::Budget::kDecoderFixedBaseBytes / (1024 * 1024)),
                    static_cast<unsigned long long>(decoder_excess_bytes / (1024 * 1024)));
    }
    std::uint64_t boot_cache_fixed_bytes = 0;
    std::uint64_t park_bytes_per_token   = 0;
    if (prefix_cache_resident) {
        TpBackendOptions plan_opts = b_opts;
        plan_opts.kv_cache = options.kv_cache;
        const TpBackend::PlannedBootCache boot_cache = TpBackend::planned_boot_cache(plan_opts, tp_world);
        boot_cache_fixed_bytes = boot_cache.fixed_bytes(kv_lanes);
        park_bytes_per_token   = boot_cache.park_bytes_per_token;
        std::printf("[tp2] prefix-cache boot buffers per rank (planned, priced into the auto proposal): "
                    "%llu MiB fixed (%llu lane(s): %llu extra GDN slab(s) x %.1f MiB, sidecar + granule rounding) "
                    "+ %llu B per token of each lane's capacity (drafter-KV checkpoint)\n",
                    static_cast<unsigned long long>(boot_cache_fixed_bytes / (1024 * 1024)),
                    static_cast<unsigned long long>(kv_lanes),
                    static_cast<unsigned long long>(kv_lanes - 1),
                    static_cast<double>(boot_cache.gdn_slab_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(park_bytes_per_token));
    }
    const bool include_mtp_placement = TpBackend::materializes_mtp_weights(b_opts);
    std::uint64_t placement_weights_bytes = 0;
    const char* placement_basis           = "measured-manifest";
    try {
        const artifact::Reader placement_reader(options.artifact_path);
        placement_weights_bytes = targets::qwen3_6_27b::detail::tp_place_capacity(
            placement_reader, tp_world, include_mtp_placement);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("TP2 INSTRUMENT ERROR (placement reader — artifact corruption/missing, NOT a VRAM ") +
            "verdict): cannot read per-rank placement bytes from the artifact manifest; fix the artifact "
            "(path/truncation) and relaunch. Underlying reader error: " + e.what());
    }
    const KvCapacityMode requested_kv_mode = options.kv_capacity.mode;
    tp2::Budget telemetry_budget =
        tp2::Budget::build(drafter_backend, static_cast<std::uint64_t>(b_opts.mtp_k),
                           static_cast<std::uint64_t>(b_opts.max_concurrency),
                           tier_kv_bytes_per_token, b_opts.workspace_bytes,
                           options.prefix_cache_capacity, drafter_measured_weights_bytes,
                           static_cast<std::uint64_t>(options.prefill_chunk),
                           prefix_cache_resident);
    telemetry_budget.static_weights_bytes = placement_weights_bytes;
    if (is_bf16_kv && b_opts.max_concurrency >= 2) {
        telemetry_budget.tp2_runtime_reserve_bytes = tp2::Budget::kTp2RuntimeReserveBytes;
    }
    const std::uint64_t telemetry_engine_charge = telemetry_budget.fixed_bytes();
    std::uint64_t telemetry_free_bytes = 0;
    bool telemetry_free_measured       = false;
    if (options.kv_capacity.mode == KvCapacityMode::Automatic) {
        tp2::Budget probe = tp2::Budget::build(
            drafter_backend, static_cast<std::uint64_t>(b_opts.mtp_k),
            static_cast<std::uint64_t>(options.max_concurrency),
            tier_kv_bytes_per_token, b_opts.workspace_bytes,
            options.prefix_cache_capacity, drafter_measured_weights_bytes,
            static_cast<std::uint64_t>(options.prefill_chunk),
            prefix_cache_resident);
        probe.static_weights_bytes = placement_weights_bytes;
        probe.kv_lanes         = kv_lanes;
        probe.lane_state_bytes = lane_state_bytes;
        probe.decoder_excess_bytes = decoder_excess_bytes;
        probe.lane_boot_fixed_bytes = boot_cache_fixed_bytes;
        probe.park_bytes_per_token  = park_bytes_per_token;
        if (is_bf16_kv && b_opts.max_concurrency >= 2) {
            probe.tp2_runtime_reserve_bytes = tp2::Budget::kTp2RuntimeReserveBytes;
        }
        std::uint64_t free_bytes = 0;
        bool first_rank = true;
        for (const int dev : b_opts.devices) {
            cudaSetDevice(dev);
            std::uint64_t f = 0, t = 0;
            if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
                throw std::runtime_error(
                    "TP2 INSTRUMENT ERROR (cudaMemGetInfo failed on device " + std::to_string(dev) +
                    "): cannot read live free VRAM — refusing to decide on a non-measurement.");
            }
            free_bytes = first_rank ? f : std::min(free_bytes, f);
            first_rank = false;
        }
        const std::uint64_t fitting = (probe.max_context_fitting(free_bytes, draft_tokens) / 64) * 64;
        telemetry_free_bytes    = free_bytes;
        telemetry_free_measured = true;
        if (fitting == 0) {
            throw std::invalid_argument(
                "TP2 --kv-capacity auto: no feasible capacity — free VRAM is " +
                std::to_string(free_bytes / (1024 * 1024)) + " MiB per rank (min of both "
                "devices), placement basis " +
                std::string(placement_basis) + " = " +
                std::to_string(probe.static_weights_bytes / (1024 * 1024)) + " MiB, fixed " +
                std::to_string(probe.fixed_bytes() / (1024 * 1024)) +
                " MiB total" +
                (kv_lanes > 1 ? std::string(" + ") + std::to_string(lane_state_bytes / (1024 * 1024)) +
                                    " MiB lane state (" + std::to_string(kv_lanes) +
                                    " lanes, each with its own KV region)"
                              : std::string()) +
                (decoder_excess_bytes > 0 ? std::string(" + ") + std::to_string(decoder_excess_bytes / (1024 * 1024)) +
                                                " MiB decoder-state arena beyond the budget base (planned)"
                                          : std::string()) +
                "; a stale-residue card or foreign contexts can cause this — "
                "re-guard the devices.");
        }
        if (options.max_context_explicit && fitting < options.max_context) {
            throw std::invalid_argument(
                "TP2 --kv-capacity auto: max feasible is " + std::to_string(fitting) +
                " tokens" + (kv_lanes > 1 ? std::string(" PER LANE (") + std::to_string(kv_lanes) +
                                                " lanes, each with its own KV region; a conservative proposal — "
                                                "an explicit --kv-capacity skips it and meets the allocator)"
                                          : std::string()) +
                ", but --max-context=" + std::to_string(options.max_context) + " was requested.");
        }
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(fitting));
        if (!options.max_context_explicit) {
            options.max_context = static_cast<std::uint32_t>(
                std::min<uint64_t>(fitting, 262144ULL));
        }
        options_ = options;
        shared_->options = options;
        std::printf("[tp2] auto KV: free=%llu MiB (min both ranks), placement=%llu MiB/rank "
                    "(%s), drafter=%llu MiB/rank (%s) -> capacity=%u tokens, max-context=%u\n",
                    static_cast<unsigned long long>(free_bytes / (1024 * 1024)),
                    static_cast<unsigned long long>(probe.static_weights_bytes / (1024 * 1024)),
                    placement_basis,
                    static_cast<unsigned long long>(drafter_measured_weights_bytes / (1024 * 1024)),
                    drafter_backend == tp2::DrafterBudgetBackend::DFlash2 ? "measured-container"
                                                                          : "none",
                    options.kv_capacity.explicit_tokens, options.max_context);
    }
    b_opts.max_context = options.max_context;
    const std::uint32_t kv_capacity =
        (options.kv_capacity.mode == KvCapacityMode::Explicit && options.kv_capacity.explicit_tokens > 0)
            ? options.kv_capacity.explicit_tokens
            : options.max_context;
    if (kv_capacity < options.max_context) {
        throw std::invalid_argument(
            "--kv-capacity must be >= --max-context (got " + std::to_string(kv_capacity) +
            " < " + std::to_string(options.max_context) + ")");
    }
    b_opts.kv_capacity = static_cast<int>(kv_capacity);
    kv_capacity_       = kv_capacity;
    kv_telemetry_ = tp2::detail::build_tp2_kv_telemetry(tp2::detail::Tp2KvTelemetryInputs{
        .requested_mode                   = requested_kv_mode,
        .effective_mode                   = options.kv_capacity.mode,
        .free_after_weights_bytes         = telemetry_free_bytes,
        .free_measured                    = telemetry_free_measured,
        .engine_charge_bytes              = telemetry_engine_charge + lane_state_bytes + decoder_excess_bytes +
                                            boot_cache_fixed_bytes,
        .placement_weights_per_rank_bytes = placement_weights_bytes,
        .placement_basis_measured         = std::string_view(placement_basis) == "measured-manifest",
        .kv_bytes_per_token               = (tier_kv_bytes_per_token + park_bytes_per_token) * kv_lanes,
        .resolved_tokens                  = kv_capacity,
        .max_context_tokens               = options.max_context,
    });
    b_opts.prefix_cache_capacity = static_cast<int>(
        std::min<std::uint32_t>(options.prefix_cache_capacity, starlight::kPrefixCacheCapacityUnclamped));
    b_opts.mb_prefix_cache = options.mb_prefix_cache;
    b_opts.host_kv_mib          = options.host_kv_mib;
    b_opts.host_state_slots     = options.host_state_slots;
    b_opts.host_kv_min_pages    = options.host_kv_min_pages;
    b_opts.kv_cache = options.kv_cache;
    b_opts.draft_vocab = "tests/multi_gpu/data/qwen38_draft_vocab_ids.json";

    tp2::Budget budget;
    budget.static_weights_bytes  = placement_weights_bytes;
    budget.prefix_cache_capacity = options.prefix_cache_capacity;
    budget.prefill_chunk         = options.prefill_chunk;
    budget.set_prefix_cache_resident(prefix_cache_resident);
    budget.workspace_bytes       = b_opts.workspace_bytes;
    if (is_bf16_kv && options.max_concurrency >= 2) {
        budget.tp2_runtime_reserve_bytes = tp2::Budget::kTp2RuntimeReserveBytes;
    }
    budget.decoder_fixed_bytes +=
        tp2::Budget::drafter_fixed_bytes(drafter_backend,
                                         static_cast<std::uint64_t>(b_opts.mtp_k),
                                         static_cast<std::uint64_t>(options.max_concurrency),
                                         drafter_measured_weights_bytes);
    Budget::validate_cache_type_widths(options.kv_cache, options.cache_type_k_bits,
                                       options.cache_type_v_bits);
    budget.kv_bytes_per_token = tp2::Budget::kv_bytes_for_tier(
        options.kv_cache, options.cache_type_k_bits, options.cache_type_v_bits);
    budget.verify_no_divergence();
    budget.kv_bytes_per_token_check = budget.kv_bytes_per_token;
    std::vector<std::pair<int, std::uint64_t>> live_free;
    {
        std::uint64_t total = 0;
        for (const int dev : b_opts.devices) {
            cudaSetDevice(dev);
            std::uint64_t f = 0;
            if (cudaMemGetInfo(&f, &total) != cudaSuccess) {
                throw std::runtime_error(
                    "TP2 INSTRUMENT ERROR (cudaMemGetInfo failed on device " + std::to_string(dev) +
                    "): preflight cannot decide without a live free-VRAM measurement.");
            }
            live_free.emplace_back(dev, f);
        }
    }
    std::uint64_t live_free_min = live_free.front().second;
    for (const auto& [dev, f] : live_free) { live_free_min = std::min(live_free_min, f); }

    const char* kv_tag = is_kvarn ? "KVarN" : (is_i4_kv ? "I4" : (is_i8_kv ? "I8" : "BF16"));

    int budget_draft = b_opts.mtp_k;
    if (options.speculative.mtp_adaptive) {
        budget_draft = std::max(budget_draft, static_cast<int>(options.speculative.mtp_draft_max));
    }
    if (options.speculative.mtp_ngram_mod) {
        budget_draft = std::max(budget_draft, static_cast<int>(options.speculative.ngram_mod_n_max));
    }
    const std::uint64_t total_required_vram = budget.required_bytes(kv_capacity, budget_draft);
    const long long slack_mib =
        (long long)((live_free_min > total_required_vram ? live_free_min - total_required_vram
                        : total_required_vram - live_free_min)
                    / (1024 * 1024))
        * (live_free_min >= total_required_vram ? 1 : -1);
    std::printf(
        "[preflight] required %llu MiB / usable %llu MiB (fixed %llu MiB, "
        "context %llu MiB, prefix cap %u, ws %zu MiB, slack %lld MiB; usable=LIVE min-rank)\n",
        static_cast<unsigned long long>(total_required_vram / (1024 * 1024)),
        static_cast<unsigned long long>(live_free_min / (1024 * 1024)),
        static_cast<unsigned long long>(budget.fixed_bytes() / (1024 * 1024)),
        static_cast<unsigned long long>((total_required_vram - budget.fixed_bytes()) / (1024 * 1024)),
        options.prefix_cache_capacity,
        static_cast<std::size_t>(budget.workspace_bytes / (1024 * 1024)),
        slack_mib);
    for (const auto& [dev, f] : live_free) {
        std::printf("[preflight] live-free dev%d: %llu MiB (gate uses the min over the world)\n",
                    dev, static_cast<unsigned long long>(f / (1024 * 1024)));
    }
    std::printf(
        "[preflight] composition/rank: weights(%s) %llu + decoder_fixed(incl drafter) %llu + "
        "workspace %llu + staging %llu + arena_padding %llu + tp2_runtime_reserve(bf16,conc>=2) %llu "
        "= fixed %llu | hidden_state(chunk plane %u cols; prefix cap sizes no buffer) %llu + "
        "kv(%llu B/t x %u tok + mtp %d) %llu\n",
        placement_basis,
        static_cast<unsigned long long>(budget.static_weights_bytes / (1024 * 1024)),
        static_cast<unsigned long long>(budget.decoder_fixed_bytes / (1024 * 1024)),
        static_cast<unsigned long long>(budget.workspace_bytes / (1024 * 1024)),
        static_cast<unsigned long long>(budget.staging_bytes / (1024 * 1024)),
        static_cast<unsigned long long>(budget.arena_padding_bytes / (1024 * 1024)),
        static_cast<unsigned long long>(budget.tp2_runtime_reserve_bytes / (1024 * 1024)),
        static_cast<unsigned long long>(budget.fixed_bytes() / (1024 * 1024)),
        static_cast<unsigned>(options.prefill_chunk),
        static_cast<unsigned long long>(budget.hidden_state_bytes(kv_capacity) / (1024 * 1024)),
        static_cast<unsigned long long>(budget.kv_unit_bytes()),
        kv_capacity, budget_draft,
        static_cast<unsigned long long>(
            (static_cast<std::uint64_t>(kv_capacity + budget_draft + 4) * budget.kv_unit_bytes()) / (1024 * 1024)));
    if (kv_lanes > 1 || boot_cache_fixed_bytes + park_bytes_per_token + decoder_excess_bytes > 0) {
        const std::uint64_t other_regions =
            (kv_lanes - 1) * static_cast<std::uint64_t>(kv_capacity + budget_draft + 4) *
            budget.kv_unit_bytes();
        const std::uint64_t boot_cache_total =
            boot_cache_fixed_bytes +
            kv_lanes * static_cast<std::uint64_t>(kv_capacity + budget_draft + 4) * park_bytes_per_token;
        const std::uint64_t lane_aware_required =
            total_required_vram + other_regions + lane_state_bytes + decoder_excess_bytes + boot_cache_total;
        std::printf("[preflight] lanes=%llu: the gate charges ONE KV region; the arena also holds %llu more "
                    "(+%llu MiB), %llu MiB of lane state, %llu MiB of non-KV arena beyond the budget base and "
                    "%llu MiB of prefix-cache boot buffers => "
                    "lane-aware required %llu MiB vs live %llu MiB "
                    "(informational, never refuses; the allocator is the gate)\n",
                    static_cast<unsigned long long>(kv_lanes),
                    static_cast<unsigned long long>(kv_lanes - 1),
                    static_cast<unsigned long long>(other_regions / (1024 * 1024)),
                    static_cast<unsigned long long>(lane_state_bytes / (1024 * 1024)),
                    static_cast<unsigned long long>(decoder_excess_bytes / (1024 * 1024)),
                    static_cast<unsigned long long>(boot_cache_total / (1024 * 1024)),
                    static_cast<unsigned long long>(lane_aware_required / (1024 * 1024)),
                    static_cast<unsigned long long>(live_free_min / (1024 * 1024)));
    }
    {
        std::string rows;
        std::uint64_t displaced_total = 0;
        for (const auto& fc : budget.feature_charges()) {
            if (fc.bytes == 0) { continue; }
            const std::uint64_t tok = budget.displaced_tokens(fc.bytes);
            displaced_total += tok;
            rows += (rows.empty() ? "" : " | ") + std::string(fc.name) + " " +
                    std::to_string(fc.bytes / (1024 * 1024)) + " MiB = " + std::to_string(tok) + " tok";
        }
        const long long headroom_tok =
            (slack_mib * 1024LL * 1024LL) / static_cast<long long>(std::max<std::uint64_t>(budget.kv_unit_bytes(), 1));
        std::printf("[headroom] per-rank pool accounting (KV %llu B/tok; this launch's pool %u tok): %s | "
                    "resident features displace %llu tok | unspent headroom %lld MiB = %lld tok\n",
                    static_cast<unsigned long long>(budget.kv_unit_bytes()), static_cast<unsigned>(kv_capacity),
                    rows.c_str(), static_cast<unsigned long long>(displaced_total), slack_mib, headroom_tok);
    }
    const bool preflight_gate_disabled = getenv("STARLIGHT_PREFLIGHT_DISABLE") != nullptr;
    if (preflight_gate_disabled && total_required_vram > live_free_min) {
        std::printf("[preflight] GATE DISABLED (STARLIGHT_PREFLIGHT_DISABLE) — required %llu MiB > live free %llu MiB; launching anyway per operator override\n",
                    static_cast<unsigned long long>(total_required_vram / (1024 * 1024)),
                    static_cast<unsigned long long>(live_free_min / (1024 * 1024)));
        std::fflush(stdout);
    }
    if (!preflight_gate_disabled && total_required_vram > live_free_min) {
        int binding_dev = live_free.front().first;
        std::string per_rank;
        for (const auto& [dev, f] : live_free) {
            per_rank += "dev" + std::to_string(dev) + "=" + std::to_string(f / (1024 * 1024)) + " MiB ";
            if (f == live_free_min) { binding_dev = dev; }
        }
        throw std::invalid_argument(
            "Requested max_context=" + std::to_string(options.max_context) +
            " (" + kv_tag + " KV, prefix cap " + std::to_string(budget.prefix_cache_capacity) +
            ") requires " + std::to_string(total_required_vram / (1024 * 1024)) +
            " MiB VRAM per rank (fixed: " + std::to_string(budget.fixed_bytes() / (1024 * 1024)) +
            " MiB, context: " +
            std::to_string((total_required_vram - budget.fixed_bytes()) / (1024 * 1024)) +
            " MiB), exceeding LIVE measured free VRAM " + std::to_string(live_free_min / (1024 * 1024)) +
            " MiB (binding rank dev" + std::to_string(binding_dev) + "; world: " + per_rank +
            "at this instant).");
    }

    shared_->backend = TpBackend::create(options.artifact_path.string(), b_opts);
    starlight::vram_trace_phase("startup.backend_created.weights");
    kv_capacity_ = shared_->backend->kv_capacity_tokens();
    if (shared_->backend->pool_geometry().shared) {
        std::printf("[pool] the lanes of this server take their pages from one pool of %u pages (a chat holds at most %u tokens; the window of a lane was %u)\n",
                    shared_->backend->pool_geometry().pool_pages, shared_->backend->pool_geometry().chat_tokens_max, static_cast<std::uint32_t>(std::max<std::int64_t>(options.max_context, b_opts.kv_capacity)));
        std::fflush(stdout);
    }

    for (const auto& [dev, free_before] : live_free) {
        cudaSetDevice(dev);
        std::uint64_t free_after = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_after, &total_mem) != cudaSuccess) { continue; }
        const long long footprint_mib =
            (static_cast<long long>(free_before) - static_cast<long long>(free_after)) / (1024 * 1024);
        const long long charged_mib = static_cast<long long>(total_required_vram / (1024 * 1024));
        std::printf("[ledger] dev%d boot footprint %lld MiB (live free %llu -> %llu MiB) vs budget "
                    "charged %lld MiB => budget %s by %lld MiB | prefix cache %s (GDN ckpt charge %llu MiB)\n",
                    dev, footprint_mib, static_cast<unsigned long long>(free_before / (1024 * 1024)),
                    static_cast<unsigned long long>(free_after / (1024 * 1024)), charged_mib,
                    charged_mib >= footprint_mib ? "OVER-charges" : "UNDER-charges",
                    charged_mib >= footprint_mib ? charged_mib - footprint_mib : footprint_mib - charged_mib,
                    prefix_cache_resident ? "resident" : "NOT resident",
                    static_cast<unsigned long long>(
                        prefix_cache_resident ? tp2::Budget::kGdnPrefixCkptChargeBytes / (1024 * 1024) : 0));
    }
    std::fflush(stdout);

    frontend_ = std::make_unique<targets::qwen3_6::Frontend>(starlight::targets::qwen3_6::make_frontend(
        shared_->backend->frontend_resources(),
        FrontendOptions{
            .vision_enabled = options.enable_vision,
            .max_context = options.max_context,
            .media_cache_bytes = options.media_cache_bytes,
            .media_live_bytes = options.media_live_bytes,
            .media_preprocess_threads = options.media_preprocess_threads,
            .vocab_rows = static_cast<std::size_t>(shared_->backend->vocab_domain().rows),
        }));

    shared_->tokenizer = std::make_unique<Tokenizer>(TokenizerResources{
        .tokenizer_json = shared_->backend->tokenizer_json(),
        .tokenizer_config_json = shared_->backend->tokenizer_config_json(),
        .generation_config_json = shared_->backend->generation_config_json(),
    });
    starlight::vram_trace_phase("startup.done");

    sampling_defaults_ = tp2_sampling_defaults();

    load_summary_.target = "qwen3_6_27b";
    load_summary_.model_id = shared_->backend->model_id();
    {
        try {
            const artifact::Reader summary_reader(options.artifact_path);
            load_summary_.weights_id   = summary_reader.identity().weights_id;
            load_summary_.format_tally = artifact::format_tally(summary_reader.objects());
        } catch (const std::exception& e) {
            std::printf("[tp2] summary identity reader failed (%s) — weights_id=unknown\n", e.what());
            load_summary_.weights_id   = "unknown";
            load_summary_.format_tally = "";
        }
    }

    {
        const TpBackendOptions& bo = shared_->backend->options();
        const JoinPlan jplan       = join_runner_plan(join_speed_of(bo, bo.speculative_backend != SpeculativeBackend::None), join_switch_on());
        const std::uint32_t route_lane_count = route_lanes(jplan, bo.max_concurrency);
        const Tp2PoolGeometry pool = shared_->backend->pool_geometry();
        const bool drafter_pages   = pool.shared && options.speculative.backend == SpeculativeBackend::Mtp;
        const std::uint32_t piece_chunk = share_switch_on() && jplan.pieces ? read_piece_tokens_now() : 0U;
        TpExecutorRouteConfig rc;
        rc.backend  = shared_->backend.get();
        rc.frontend = frontend_.get();
        rc.options  = options_;
        TpBackend* const backend = shared_->backend.get();
        rc.planner.window            = RequestWindow{kv_capacity_, static_cast<std::uint32_t>(options.max_context), pool.shared};
        rc.planner.pages             = [backend, shared = pool.shared, drafter_pages](std::size_t prompt_tokens, int max_tokens, std::uint32_t max_context) -> KvLanePages {
            if (!shared) { return KvLanePages{}; }
            const std::uint32_t chat = backend->request_pool_pages(prompt_tokens, max_tokens, static_cast<int>(max_context));
            return KvLanePages{chat, drafter_pages ? chat : 0U};
        };
        rc.planner.server_keeps_chats = tp2::Budget::is_prefix_cache_resident(options.prefix_cache, options.prefix_cache_capacity);
        rc.planner.read_chunk         = piece_chunk > 0 ? piece_chunk : 2048U;
        rc.planner.kvarn_keeps_whole  = cut_kvarn_keeps_whole_prompt(is_kvarn_storage(options.kv_cache), options.speculative.backend != SpeculativeBackend::None);
        rc.planner.use_lookup         = options.lookup || (std::getenv("LOOKUP") != nullptr && std::atoi(std::getenv("LOOKUP")) > 0);
        if (rc.planner.use_lookup) {
            std::fprintf(stderr, "[tp2] prompt lookup (--lookup or LOOKUP) is read by no speed of the two-card route: the Fast speed has its own prompt lookup (on unless RADIANCE_LOOKUP_DRAFT=0), the MTP speed does not use one, the plain speed does not read the switch\n");
        }
        rc.planner.mtp_k              = options.speculative.backend == SpeculativeBackend::None ? 0 : bo.mtp_k;
        rc.geometry.lanes                   = route_lane_count;
        rc.geometry.pool.text_pool_pages    = pool.pool_pages;
        rc.geometry.pool.backend_pool_pages = drafter_pages ? pool.pool_pages : 0U;
        rc.geometry.pool.row_pages          = pool.row_pages;
        rc.geometry.page_tokens             = 16;
        rc.read_piece_tokens                = piece_chunk;
        if (share_switch_on() && piece_chunk > 0) {
            SchedulerConfig share;
            share.min_piece_tokens = piece_chunk;
            share.piece_alignment  = piece_chunk;
            share.max_piece_tokens = std::max<std::uint32_t>(piece_chunk, share.max_piece_tokens / piece_chunk * piece_chunk);
            share.write_lead_us    = write_lead_us_now();
            rc.share               = share;
        }
        {
            const MemorySummary m = engine_memory_summary();
            KvCapacityResolution r;
            r.mode                                 = m.kv_capacity_effective_mode;
            r.main_page_groups                     = m.kv_capacity_page_groups;
            r.maximum_main_page_groups             = m.kv_capacity_max_page_groups;
            r.resolved_tokens                      = m.kv_capacity;
            r.minimum_runtime_reservation_bytes    = m.minimum_runtime_reservation_bytes;
            r.bytes_per_additional_main_page_group = m.kv_capacity_increment_bytes;
            r.runtime_reservation_bytes            = m.runtime_reservation_bytes;
            r.available_after_weights_bytes        = m.available_after_weights_bytes;
            r.available_after_startup_bytes        = m.available_after_startup_bytes;
            r.automatic_headroom_bytes             = m.kv_capacity_headroom_bytes;
            r.planned_slack_bytes                  = m.planned_slack_bytes;
            r.host_page_groups                     = m.kv_host_page_groups;
            r.host_bytes                           = m.kv_host_bytes;
            rc.resolution                          = r;
        }
        rc.hooks.memory      = [this] { return engine_memory_summary(); };
        rc.hooks.reset_peaks = [] {};
        rc.hooks.say         = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
        rc.hooks.media_control = [backend](const starlight::targets::qwen3_6::PreparedPromptData& pdata) {
            auto control = std::make_shared<starlight::targets::qwen3_6::VisionControl>(starlight::targets::qwen3_6::build_vision_control(pdata));
            backend->validate_media_request(pdata, *control);
            return std::shared_ptr<const starlight::targets::qwen3_6::VisionControl>(std::move(control));
        };
        route_ = std::make_shared<TpExecutorRoute>(std::move(rc));
        std::printf("[tp2] executor route: requests go through the generic executor; %u lane(s)%s, chats are read %s\n", static_cast<unsigned>(route_lane_count),
                    jplan.join_runner ? "" : (std::string(" (the chats of this start take turns: ") + join_why_not_text(jplan.why_not) + ")").c_str(),
                    piece_chunk > 0 ? ("in pieces of " + std::to_string(piece_chunk) + " tokens").c_str() : "whole");
        std::fflush(stdout);
    }
}

TPEngine::~TPEngine() {
    route_.reset();
}

starlight::PreparedPrompt TPEngine::prepare(PromptInput input, const PreparationControl& control) const {
    const SamplingMode sampling_mode =
        input.options.enable_thinking ? SamplingMode::Thinking : SamplingMode::NonThinking;
    auto prepared = frontend_->prepare(std::move(input), control);
    PromptSummary info = prepared.summary();
    check_prompt_fits(RequestWindow{kv_capacity_, static_cast<std::uint32_t>(options_.max_context), false}, info.prompt_tokens);
    const PromptPreparationStats prep_stats = prepared.preparation_stats();
    return starlight::PreparedPrompt(std::make_unique<starlight::PreparedPrompt::Impl>(
        info, prep_stats, sampling_mode, std::move(prepared)));
}

starlight::PreparedPrompt TPEngine::prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity) const {
    auto prepared = frontend_->prepare_tokens(std::move(token_ids), allow_prefix_identity);
    PromptSummary info = prepared.summary();
    check_prompt_fits(RequestWindow{kv_capacity_, static_cast<std::uint32_t>(options_.max_context), false}, info.prompt_tokens);
    const PromptPreparationStats prep_stats = prepared.preparation_stats();
    return starlight::PreparedPrompt(std::make_unique<starlight::PreparedPrompt::Impl>(
        info, prep_stats, SamplingMode::Thinking, std::move(prepared)));
}

std::uint32_t TPEngine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return frontend_->count_tokens(std::move(input), control);
}

PromptCapabilities TPEngine::prompt_capabilities() const {
    return frontend_->prompt_capabilities();
}

ModelSamplingDefaults TPEngine::sampling_defaults() const {
    return sampling_defaults_;
}

starlight::GenerationHandle TPEngine::submit(starlight::PreparedPrompt prompt, RequestOptions options,
                                          std::chrono::steady_clock::time_point pending_deadline) {
    auto& pimpl = prompt.impl();
    if (!pimpl) {
        throw std::invalid_argument("PreparedPrompt is empty");
    }
    runtime::ResolvedRequestOptions resolved = runtime::resolve_request_options(sampling_defaults_, pimpl->sampling_mode, std::move(options));
    const ResolvedSamplingParameters resolved_sampling = resolved.execution.sampling;
    const PromptSummary prompt_summary                 = pimpl->summary;
    const double prepare_seconds                       = pimpl->prepare.seconds;
    if (const char* dump_dir = std::getenv("STARLIGHT_DUMP_PROMPT_IDS")) {
        const PreparedPromptData& pdata = PreparedPromptAccess::view(pimpl->view<starlight::targets::qwen3_6::PreparedPrompt>());
        static std::atomic<unsigned> dump_seq{0};
        const unsigned n = dump_seq.fetch_add(1, std::memory_order_relaxed);
        const std::string path = std::string(dump_dir) + "/prompt_" + std::to_string(n) + ".txt";
        if (FILE* fp = std::fopen(path.c_str(), "w")) {
            for (TokenId t : pdata.token_ids) { std::fprintf(fp, "%d\n", static_cast<int>(t)); }
            std::fclose(fp);
            std::fprintf(stderr, "[PROMPTDUMP] %s : %zu ids\n", path.c_str(), pdata.token_ids.size());
        } else {
            std::fprintf(stderr, "[PROMPTDUMP] cannot open '%s' (does the directory exist?)\n", path.c_str());
        }
    }
    if (resolved.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            GenerationResult wait(OutputSink*, const CancellationView& cancellation) {
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate;
        immediate.result.prompt                  = prompt_summary;
        immediate.result.finish_reason           = FinishReason::OutputLimit;
        immediate.result.timings.prepare_seconds = prepare_seconds;
        immediate.result.timings.total_seconds   = prepare_seconds;
        pimpl.reset();
        return starlight::GenerationHandle(std::make_unique<starlight::GenerationHandle::Impl>(route_, std::move(immediate), resolved_sampling));
    }
    auto submission = route_->executor().submit(pimpl->take<starlight::targets::qwen3_6::PreparedPrompt>(), prompt_summary, prepare_seconds, std::move(resolved), pending_deadline);
    pimpl.reset();
    return starlight::GenerationHandle(std::make_unique<starlight::GenerationHandle::Impl>(route_, std::move(submission), resolved_sampling));
}

const EngineOptions& TPEngine::options() const {
    return options_;
}

LoadSummary TPEngine::load_summary() const {
    return load_summary_;
}

MemorySummary TPEngine::memory_summary() const {
    MemorySummary out        = route_->executor().memory_summary();
    const MemorySummary mine = engine_memory_summary();
    out.kv_capacity_mode           = mine.kv_capacity_mode;
    out.kv_capacity_effective_mode = mine.kv_capacity_effective_mode;
    out.kv_capacity_mode_rewritten = mine.kv_capacity_mode_rewritten;
    return out;
}

MemorySummary TPEngine::engine_memory_summary() const {
    MemorySummary mem;
    mem.device = options_.devices.empty() ? 0 : options_.devices[0];
    mem.max_context = options_.max_context;
    mem.kv_capacity = shared_->backend ? shared_->backend->kv_capacity_tokens() : options_.max_context;
    if (shared_->backend) {
        mem.weights.capacity_bytes = shared_->backend->vram_per_rank_bytes();
        mem.weights.used_bytes = mem.weights.capacity_bytes;
    }
    mem.kv_capacity_mode             = kv_telemetry_.requested_mode;
    mem.kv_capacity_effective_mode   = kv_telemetry_.effective_mode;
    mem.kv_capacity_mode_rewritten   = kv_telemetry_.mode_rewritten;
    mem.kv_capacity                  = kv_telemetry_.resolved_tokens;
    mem.minimum_runtime_reservation_bytes = kv_telemetry_.engine_charge_bytes;
    mem.kv_capacity_increment_bytes  = kv_telemetry_.kv_bytes_per_token;
    mem.runtime_reservation_bytes    = kv_telemetry_.accounted_bytes;
    mem.available_after_weights_bytes =
        kv_telemetry_.free_measured ? kv_telemetry_.free_after_weights_bytes : 0;
    mem.planned_slack_bytes = kv_telemetry_.slack_negative
                                  ? 0
                                  : static_cast<std::size_t>(kv_telemetry_.planned_slack_bytes);
    mem.kv_capacity_headroom_bytes = kv_telemetry_.policy_reserve_bytes;
    return mem;
}

RuntimeStats TPEngine::runtime_stats() const {
    RuntimeStats stats = route_->executor().runtime_stats();
    const tp2::HostKvSnapshot hk = tp2::host_kv_snapshot();
    stats.host_kv_occupied_bytes = hk.occupied_bytes;
    stats.host_kv_capacity_bytes = hk.capacity_bytes;
    stats.host_kv_entries        = hk.entries;
    stats.host_kv_max_entries    = hk.max_entries;
    stats.host_kv_parks            = hk.parks;
    stats.host_kv_restores         = hk.restores;
    stats.host_kv_evictions        = hk.evictions;
    stats.host_kv_restore_failures = hk.restore_failures;
    return stats;
}

MediaCacheSummary TPEngine::media_cache_summary() const {
    return MediaCacheSummary{};
}

void TPEngine::reset_memory_peaks() noexcept {
    route_->executor().reset_memory_peaks();
}

void TPEngine::forget_idle_chats() noexcept {
    route_->executor().forget_idle_chats();
}

}
