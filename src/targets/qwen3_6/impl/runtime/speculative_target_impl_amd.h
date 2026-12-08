#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/schedule.h"

#include "starlight/ops/scatter.h"
#include "starlight/ops/speculative_round.h"

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::GqaExecutionEnvelope envelope) {
    if (frame.replay_records == nullptr) {
        throw std::logic_error("speculative target verify has no ReplaySSM record storage");
    }
    const char* bisect_rec = std::getenv("STARLIGHT_GRAPH_BISECT");
    if (bisect_rec == nullptr || bisect_rec[0] != 'r') {
        card.set_gdn_state_action(GdnStateAction::RecordForReplay, frame.replay_records);
    }
    const char* bisect = std::getenv("STARLIGHT_GRAPH_BISECT");
    const bool bisect_forward_only = bisect != nullptr && bisect[0] == 'm';
    if (frame.feature_sink != nullptr) {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.lanes, envelope,
                                 frame.target_hidden, frame.target_logits, frame.target_tokens,
                                 *frame.feature_sink);
    } else {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.lanes, envelope,
                                 frame.target_hidden, frame.target_logits, frame.target_tokens);
    }
    const char* vcd = std::getenv("STARLIGHT_VERIFY_COL_DUMP");
    if (vcd != nullptr) {
        hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
        (void)hipStreamIsCapturing(execution.device.stream, &capture_status);
        if (capture_status == hipStreamCaptureStatusNone) {
            static std::atomic<unsigned> vseq{0};
            const unsigned n = vseq.fetch_add(1);
            const int T = static_cast<int>(frame.target_tokens.ne[1]);
            std::vector<int> tt(static_cast<std::size_t>(T));
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(tt.data(), frame.target_tokens.data,
                                              tt.size() * sizeof(int), GpuMemcpyDeviceToHost,
                                              execution.device.stream));
            std::vector<int> dr(static_cast<std::size_t>(frame.drafts.ne[0]) * 2, -1);
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(dr.data(), frame.drafts.data,
                                              dr.size() * sizeof(int), GpuMemcpyDeviceToHost,
                                              execution.device.stream));
            STARLIGHT_GPU_CHECK(gpu_stream_synchronize(execution.device.stream));
            std::fprintf(stderr, "[vcoldump] r=%u T=%d tgt=[", n, T);
            for (int i = 0; i < T; ++i) { std::fprintf(stderr, "%d%s", tt[i], i + 1 < T ? " " : ""); }
            std::fprintf(stderr, "] drafts=[");
            for (std::size_t i = 0; i < dr.size(); ++i) {
                std::fprintf(stderr, "%d%s", dr[i], i + 1 < dr.size() ? " " : "");
            }
            std::fprintf(stderr, "]\n");
        }
    }
    if (bisect_forward_only) { return; }
    const ops::SpeculativeProposal proposal{
        .ids = frame.proposal_ids.data != nullptr ? &frame.proposal_ids : nullptr,
        .probs = frame.proposal_probs.data != nullptr ? &frame.proposal_probs : nullptr,
        .block_verify = frame.proposal_ids.data != nullptr && dflash2_block_verify(),
    };
    if (const char* witness = std::getenv("STARLIGHT_D2_STOCH_WITNESS");
        witness != nullptr && witness[0] != '\0' && witness[0] != '0' && proposal.ids != nullptr) {
        std::fprintf(stderr, "[d2-proposal] target accept ids=%d probs=%d block=%d\n",
                     proposal.ids != nullptr, proposal.probs != nullptr, proposal.block_verify);
    }
    ops::speculative_accept_greedy_drafts(frame.target_tokens, frame.target_logits, frame.drafts,
                                          frame.current_extents, frame.frontiers, frame.anchors,
                                          frame.licensed_tokens, frame.licensed_counts,
                                          frame.accepted_drafts,
                                          execution.model.vocab_domain.valid,
                                          frame.sampling, execution.work, execution.device.stream,
                                          &proposal);
    ops::speculative_select_accepted_hidden(frame.target_hidden, frame.accepted_drafts,
                                            frame.selected_hidden, execution.device.stream);
    ops::scatter(frame.selected_hidden, frame.lanes, continuation_hidden_store,
                 execution.device.stream);
}

}
