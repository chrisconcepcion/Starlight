#include "serve/openai_schema.h"
#include "serve/request.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <iostream>
#include <string>

namespace {

using Json = nlohmann::json;
using namespace starlight::serve;

int failures = 0;

void check(bool ok, const std::string& label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << "\n";
        ++failures;
    }
}

bool throws_api(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException&) { return true; } catch (...) {
        return false;
    }
    return false;
}

Json chat(bool assistant_last, const Json& flag, bool has_flag) {
    Json messages = Json::array({Json{{"role", "user"}, {"content", "List it."}}});
    if (assistant_last) {
        messages.push_back(Json{{"role", "assistant"}, {"content", ""}, {"reasoning_content", "Let me check.\n\nWait, I'm starting to repeat myself."}});
    }
    Json body = {{"model", "m"}, {"messages", messages}};
    if (has_flag) { body["continue_final_message"] = flag; }
    return body;
}

RequestLimits limits() { return RequestLimits{}; }

}

int main() {
    {
        const GenerationRequest request = parse_chat_completion_request(chat(true, true, true), limits());
        check(request.continue_final_message, "continue_final_message: true is read");
        check(request.messages.size() == 2 && request.messages.back().role == starlight::ChatRole::Assistant &&
                  request.messages.back().reasoning_content == "Let me check.\n\nWait, I'm starting to repeat myself.",
              "the last message keeps its thoughts");
    }
    {
        const GenerationRequest request = parse_chat_completion_request(chat(true, false, true), limits());
        check(!request.continue_final_message, "continue_final_message: false is read");
    }
    {
        const GenerationRequest request = parse_chat_completion_request(chat(true, Json(), false), limits());
        check(!request.continue_final_message, "no field: not a continuation");
    }
    {
        const GenerationRequest request = parse_chat_completion_request(chat(true, Json(nullptr), true), limits());
        check(!request.continue_final_message, "null field: not a continuation");
    }

    check(throws_api([] { (void)parse_chat_completion_request(chat(false, true, true), limits()); }),
          "continue_final_message with a chat that ends with the user is refused");
    check(throws_api([] { (void)parse_chat_completion_request(chat(true, "yes", true), limits()); }), "a field that is not a boolean is refused");
    check(!throws_api([] { (void)parse_chat_completion_request(chat(false, false, true), limits()); }),
          "continue_final_message: false on a chat that ends with the user is an ordinary request");

    {
        const GenerationRequest request = parse_chat_completion_request(chat(true, true, true), limits());
        ResolvedPromptSemantics semantics;
        semantics.enable_thinking          = true;
        const starlight::PromptInput input = to_prompt_input(request, semantics, nullptr);
        check(input.options.continuation == starlight::PromptContinuationMode::ContinueFinalAssistant, "the continuation mode reaches the engine's options");
        check(!input.options.add_generation_prompt, "the generation prompt is off for a continuation");
        check(input.options.enable_thinking, "thinking stays on");
        check(input.messages.size() == 2 && input.messages.back().reasoning_content == "Let me check.\n\nWait, I'm starting to repeat myself.",
              "the thoughts reach the engine's last message");
    }
    {
        const GenerationRequest request = parse_chat_completion_request(chat(true, Json(), false), limits());
        ResolvedPromptSemantics semantics;
        const starlight::PromptInput input = to_prompt_input(request, semantics, nullptr);
        check(input.options.continuation == starlight::PromptContinuationMode::NewAssistantTurn, "an ordinary request opens a new turn");
        check(input.options.add_generation_prompt, "an ordinary request has the generation prompt");
    }

    if (failures == 0) { std::cout << "ALL CONTINUE-FINAL-MESSAGE CHECKS PASSED\n"; }
    return failures == 0 ? 0 : 1;
}
