#pragma once

#include "starlight/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <functional>

namespace starlight::serve {

using MediaAcquirer = std::function<starlight::OwnedMedia(const ContentPart&)>;

struct ResolvedPromptSemantics {
    bool enable_thinking = true;
    std::optional<starlight::ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
};

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server,
                                                 const starlight::PromptCapabilities& capabilities);

starlight::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media);

starlight::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server);

const char* finish_reason_wire(starlight::FinishReason reason);

}
