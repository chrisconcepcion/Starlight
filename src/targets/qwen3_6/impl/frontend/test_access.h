#pragma once

#include <starlight/targets/qwen3_6/frontend.h>
#include <starlight/targets/qwen3_6/frontend_resources.h>
#include <starlight/targets/qwen3_6/prepared_prompt.h>

#include <cstddef>

namespace starlight::targets::qwen3_6 {

namespace frontend_internal {
class Tokenizer;
struct ChatRenderOptions;
}

class FrontendTestAccess {
public:
    [[nodiscard]] static Frontend create_component(const FrontendResources& resources,
                                                   bool vision_enabled = true);
    [[nodiscard]] static const PreparedPromptData& inspect(const PreparedPrompt& prompt);
    static void validate_registered_tokenizer(const frontend_internal::Tokenizer& tokenizer,
                                             std::size_t vocab_rows);
    [[nodiscard]] static frontend_internal::ChatRenderOptions render_options(const PromptOptions& options);
};

}
