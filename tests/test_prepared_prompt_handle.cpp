#include "runtime/engine/engine_handle_impl.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int g_failed = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct ModelAPrompt {
    explicit ModelAPrompt(std::string text) : words(std::make_unique<std::string>(std::move(text))) {}
    ModelAPrompt(ModelAPrompt&&) noexcept            = default;
    ModelAPrompt& operator=(ModelAPrompt&&) noexcept = default;
    std::unique_ptr<std::string> words;
};

struct ModelBPrompt {
    explicit ModelBPrompt(int n) : number(n) {}
    int number;
};

template <class Fn>
bool throws_logic_error(Fn&& fn, const char* must_say) {
    try {
        fn();
    } catch (const std::logic_error& e) {
        return std::string(e.what()).find(must_say) != std::string::npos;
    } catch (...) {
        return false;
    }
    return false;
}

}

int main() {
    using starlight::PreparedPrompt;
    using starlight::PromptPreparationStats;
    using starlight::PromptSummary;
    using starlight::SamplingMode;

    PromptSummary summary;
    summary.prompt_tokens = 7;
    PromptPreparationStats stats;
    stats.seconds = 0.25;

    {
        PreparedPrompt::Impl impl(summary, stats, SamplingMode::NonThinking, ModelAPrompt("hello"));
        check(impl.summary.prompt_tokens == 7, "the summary is kept");
        check(impl.prepare.seconds == 0.25, "the preparation stats are kept");
        check(impl.sampling_mode == SamplingMode::NonThinking, "the sampling mode is kept");
        ModelAPrompt out = impl.take<ModelAPrompt>();
        check(out.words != nullptr && *out.words == "hello", "the prompt comes out as it went in (moved, not copied)");
    }

    {
        PreparedPrompt::Impl impl(summary, stats, SamplingMode::Thinking, ModelAPrompt("x"));
        check(throws_logic_error([&] { (void)impl.take<ModelBPrompt>(); }, "another model"),
              "take of the wrong model's type is a logic error that says another model");
        check(throws_logic_error([&] { (void)impl.view<ModelBPrompt>(); }, "another model"),
              "view of the wrong model's type is a logic error that says another model");
        ModelAPrompt out = impl.take<ModelAPrompt>();
        check(out.words != nullptr && *out.words == "x", "a refused take leaves the prompt where it was");
    }

    {
        PreparedPrompt::Impl impl(summary, stats, SamplingMode::Thinking, ModelBPrompt(41));
        ModelBPrompt& seen = impl.view<ModelBPrompt>();
        seen.number += 1;
        check(impl.view<ModelBPrompt>().number == 42, "view gives the object, not a copy");
        ModelBPrompt out = impl.take<ModelBPrompt>();
        check(out.number == 42, "take moves out the same object view looked at");
    }

    {
        PreparedPrompt::Impl a(summary, stats, SamplingMode::Thinking, ModelAPrompt("a"));
        PreparedPrompt::Impl b(summary, stats, SamplingMode::Thinking, ModelBPrompt(2));
        check(throws_logic_error([&] { (void)a.take<ModelBPrompt>(); }, "another model"), "A's handle is not B's prompt");
        check(throws_logic_error([&] { (void)b.take<ModelAPrompt>(); }, "another model"), "B's handle is not A's prompt");
        check(b.take<ModelBPrompt>().number == 2, "B's own take works after the refusal");
        check(*a.take<ModelAPrompt>().words == "a", "A's own take works after the refusal");
    }

    std::printf("prepared_prompt_handle: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
