#pragma once

#include "starlight/engine.h"
#include "starlight/types.h"
#include "runtime/contract/types.h"

#include <memory>
#include <stdexcept>
#include <utility>

namespace starlight {

class PreparedPrompt::Impl {
public:
    template <class Prepared>
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         Prepared prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value_(std::make_unique<Box<Prepared>>(std::move(prepared))) {}

    template <class Prepared>
    [[nodiscard]] Prepared take() {
        if (value_ == nullptr || value_->tag != tag_of<Prepared>()) {
            throw std::logic_error("the prepared prompt belongs to another model than the engine that was asked to run it");
        }
        return std::move(static_cast<Box<Prepared>&>(*value_).value);
    }

    template <class Prepared>
    [[nodiscard]] Prepared& view() {
        if (value_ == nullptr || value_->tag != tag_of<Prepared>()) {
            throw std::logic_error("the prepared prompt belongs to another model than the engine that was asked to run it");
        }
        return static_cast<Box<Prepared>&>(*value_).value;
    }

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;

private:
    template <class Prepared>
    static const void* tag_of() noexcept {
        static const char tag = 0;
        return &tag;
    }

    struct Held {
        explicit Held(const void* kind) noexcept : tag(kind) {}
        virtual ~Held() = default;
        const void* tag;
    };

    template <class Prepared>
    struct Box final : Held {
        explicit Box(Prepared prepared) : Held(tag_of<Prepared>()), value(std::move(prepared)) {}
        Prepared value;
    };

    std::unique_ptr<Held> value_;
};

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

}
