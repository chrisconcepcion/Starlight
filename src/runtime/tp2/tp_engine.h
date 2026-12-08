#pragma once

#include "starlight/engine.h"
#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/tp2_rounds.h"
#include "runtime/tp2/tp_kv_telemetry.h"
#include <starlight/targets/qwen3_6/frontend.h>
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace starlight::runtime::tp2 {

class TpExecutorRoute;

class TPEngine final : public Engine {
public:
    explicit TPEngine(EngineOptions options);
    ~TPEngine() override;

    [[nodiscard]] starlight::PreparedPrompt prepare(PromptInput input,
                                                 const PreparationControl& control = {}) const override;

    [[nodiscard]] starlight::PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                        bool allow_prefix_identity = true) const override;

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const override;

    [[nodiscard]] PromptCapabilities prompt_capabilities() const override;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const override;

    [[nodiscard]] starlight::GenerationHandle
    submit(starlight::PreparedPrompt prompt, RequestOptions options,
           std::chrono::steady_clock::time_point pending_deadline = {}) override;

    [[nodiscard]] const EngineOptions& options() const override;
    [[nodiscard]] LoadSummary load_summary() const override;
    [[nodiscard]] MemorySummary memory_summary() const override;
    [[nodiscard]] RuntimeStats runtime_stats() const override;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const override;
    void reset_memory_peaks() noexcept override;
    void forget_idle_chats() noexcept override;

    struct SharedState {
        EngineOptions options;
        std::unique_ptr<TpBackend> backend;
        std::unique_ptr<starlight::targets::qwen3_6::frontend_internal::Tokenizer> tokenizer;
    };

private:
    EngineOptions options_;
    std::uint32_t kv_capacity_ = 0;
    tp2::detail::Tp2KvTelemetry kv_telemetry_{};
    std::shared_ptr<SharedState> shared_;
    std::unique_ptr<targets::qwen3_6::Frontend> frontend_;
    std::shared_ptr<TpExecutorRoute> route_;
    ModelSamplingDefaults sampling_defaults_;
    LoadSummary load_summary_;

    [[nodiscard]] MemorySummary engine_memory_summary() const;
};

}
