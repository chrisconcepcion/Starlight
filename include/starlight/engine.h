#pragma once

#include "starlight/types.h"

#include <chrono>
#include <memory>

namespace starlight {

class Engine;

class PreparedPrompt {
public:
    class Impl;

    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    [[nodiscard]] const std::unique_ptr<Impl>& impl() const noexcept { return impl_; }
    [[nodiscard]] std::unique_ptr<Impl>& impl() noexcept { return impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

class GenerationHandle {
public:
    class Impl;

    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;

    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    [[nodiscard]] const std::unique_ptr<Impl>& impl() const noexcept { return impl_; }
    [[nodiscard]] std::unique_ptr<Impl>& impl() noexcept { return impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    virtual ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] virtual PreparedPrompt prepare(PromptInput input,
                                                 const PreparationControl& control = {}) const;

    [[nodiscard]] virtual PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                        bool allow_prefix_identity = true) const;

    [[nodiscard]] virtual std::uint32_t count_tokens(PromptInput input,
                                                     const PreparationControl& control = {}) const;
    [[nodiscard]] virtual PromptCapabilities prompt_capabilities() const;
    [[nodiscard]] virtual ModelSamplingDefaults sampling_defaults() const;

    [[nodiscard]] virtual GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           std::chrono::steady_clock::time_point pending_deadline = {});

    virtual GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                                      OutputSink* sink                     = nullptr,
                                      const CancellationView& cancellation = {});

    [[nodiscard]] virtual const EngineOptions& options() const;
    [[nodiscard]] virtual LoadSummary load_summary() const;
    [[nodiscard]] virtual MemorySummary memory_summary() const;
    [[nodiscard]] virtual RuntimeStats runtime_stats() const;
    [[nodiscard]] virtual MediaCacheSummary media_cache_summary() const;
    virtual void reset_memory_peaks() noexcept;
    virtual void forget_idle_chats() noexcept;

protected:
    Engine() noexcept = default;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

std::unique_ptr<Engine> make_engine(EngineOptions options);

}
