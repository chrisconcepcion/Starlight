#pragma once

#include "starlight/types.h"
#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/tp2_request.h"
#include "runtime/tp2/mtp_confidence_break.h"
#include "runtime/tp2/tp_session.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

namespace starlight::runtime::tp2 {

struct TpRunStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_seconds = 0.0;
    double decode_tps = 0.0;
    double total_seconds = 0.0;
    int rounds = 0;
    long accepted_drafts = 0;
    long extra_drafted_tokens = 0;
    double acceptance_rate = 0.0;
    double mean_a_per_round = 0.0;
    double tokens_per_round = 0.0;
    FinishReason finish_reason = FinishReason::OutputLimit;
    PrefixReusePath prefix_reuse_path = PrefixReusePath::FullReset;
    std::uint32_t reused_prompt_tokens = 0;
    std::vector<int> output_tokens;
    std::vector<int> first_drafts;
    FirstMissHistogram first_miss;
};

using TokenCallback = std::function<void(const int* tokens, int count)>;

TpRunStats run_tp2_one_request(TpBackend& backend,
                               const TpRequestConfig& req,
                               TokenCallback token_cb = nullptr,
                               const CancellationView& cancellation = {},
                               bool print_timing = false);

struct BatchedRunHooks {
    std::function<void(std::size_t lane, TpRunStats&& stats)> lane_done;
    std::uint32_t start_free_mask = 0;
    std::uint32_t read_piece_tokens = 0;
    TpSessionDriver* session = nullptr;
    std::function<void(std::size_t lane)> lane_cache_changed;
    std::uint32_t start_evict_mask = 0;
    const std::atomic<bool>* start_cancel = nullptr;
};

std::vector<TpRunStats> run_tp2_requests_batched(
    TpBackend& backend, const std::vector<TpRequestConfig>& requests,
    const std::vector<TokenCallback>& token_cbs, const CancellationView& cancellation = {},
    bool print_timing = false,
    const std::vector<CancellationView>* lane_cancellations = nullptr,
    const BatchedRunHooks* hooks = nullptr);

}
