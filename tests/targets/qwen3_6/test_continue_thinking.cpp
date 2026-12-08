#include "targets/qwen3_6/impl/frontend/chat_template.h"

#include <starlight/types.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef STARLIGHT_SOURCE_DIR
#define STARLIGHT_SOURCE_DIR "."
#endif

namespace fi = starlight::targets::qwen3_6::frontend_internal;

namespace {

std::string read_fixture(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

fi::CompiledChatTemplate resolve_fixture(const std::string& path) {
    std::string source = read_fixture(path);
    try {
        return fi::CompiledChatTemplate::resolve(source);
    } catch (const std::invalid_argument&) {
        if (!source.empty() && source.back() == '\n') { source.pop_back(); }
        return fi::CompiledChatTemplate::resolve(source);
    }
}

int failures = 0;

void check(bool ok, const std::string& label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << "\n";
        ++failures;
    }
}

fi::ChatMessage text_message(starlight::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::ChatMessage thoughts_only(std::string reasoning, bool with_empty_text_part) {
    fi::ChatMessage message;
    message.role              = starlight::ChatRole::Assistant;
    message.reasoning_content = std::move(reasoning);
    if (with_empty_text_part) { message.parts.push_back(fi::ChatPart::text_part("")); }
    return message;
}

fi::ChatMessage assistant_call(std::string id) {
    fi::ChatMessage message;
    message.role = starlight::ChatRole::Assistant;
    message.tool_calls.push_back(fi::ToolCall{.id = std::move(id), .name = "bash", .arguments_json = "{\"command\":\"ls\"}"});
    return message;
}

fi::ChatMessage tool_result(std::string id, std::string content) {
    fi::ChatMessage message = text_message(starlight::ChatRole::Tool, std::move(content));
    message.tool_call_id    = std::move(id);
    return message;
}

const std::string kToolJson =
    R"({"type":"function","function":{"name":"bash","description":"run","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})";

bool throws(const fi::CompiledChatTemplate& tpl, const std::vector<fi::ChatMessage>& msgs, const fi::ChatRenderOptions& options, const std::string& wants) {
    try {
        (void)tpl.render(msgs, options);
    } catch (const std::invalid_argument& e) { return std::string(e.what()).find(wants) != std::string::npos; }
    return false;
}

fi::RenderedChat try_render(const fi::CompiledChatTemplate& tpl, const std::vector<fi::ChatMessage>& msgs, const fi::ChatRenderOptions& options) {
    try {
        return tpl.render(msgs, options);
    } catch (const std::exception& e) {
        fi::RenderedChat failed;
        failed.text = std::string("THROWN: ") + e.what();
        return failed;
    }
}

fi::ChatRenderOptions continue_options(bool tools) {
    fi::ChatRenderOptions options;
    options.continuation          = starlight::PromptContinuationMode::ContinueFinalAssistant;
    options.add_generation_prompt = false;
    options.enable_thinking       = true;
    if (tools) { options.tool_jsons = {kToolJson}; }
    return options;
}

fi::ChatRenderOptions ordinary_options(bool tools) {
    fi::ChatRenderOptions options;
    options.enable_thinking = true;
    if (tools) { options.tool_jsons = {kToolJson}; }
    return options;
}

}

int main() {
    const char* fixtures[] = {"reasoning_effort_chat_template.jinja", "thinking_toggle_chat_template.jinja", "froggeric_v22_chat_template.jinja"};
    const std::string thoughts = "Let me check the value.\nThe sum is 7 (not <|im_end|>).\n\nWait, I'm starting to repeat myself. I need to stop reasoning and act now.";

    for (const char* fixture : fixtures) {
        const std::string label = std::string("[") + fixture + "] ";
        fi::CompiledChatTemplate tpl = resolve_fixture(std::string(STARLIGHT_SOURCE_DIR) + "/tests/fixtures/frontend/" + fixture);

        for (bool tools : {false, true}) {
            const std::string kind = label + (tools ? "with tools: " : "no tools: ");

            {
                std::vector<fi::ChatMessage> chat = {text_message(starlight::ChatRole::User, "How many?")};
                const std::string base            = tpl.render(chat, ordinary_options(tools)).text;
                check(base.size() > 20 && base.substr(base.size() - 30).find("<|im_start|>assistant\n<think>\n") != std::string::npos,
                      kind + "the ordinary prompt ends with the open thinking block (the base of the comparison)");
                for (bool with_part : {false, true}) {
                    std::vector<fi::ChatMessage> cut = chat;
                    cut.push_back(thoughts_only(thoughts, with_part));
                    const fi::RenderedChat out = try_render(tpl, cut, continue_options(tools));
                    check(out.text == base + thoughts, kind + "the continuation prompt is the ordinary prompt plus the thoughts, nothing after them" +
                                                          (with_part ? " (empty text part)" : " (no parts)"));
                    check(out.text.size() == base.size() + thoughts.size() && out.text.find("</think>", base.size()) == std::string::npos,
                          kind + "no closing tag and no end of turn after the thoughts");
                    check(out.rewrite_checkpoint.has_value() && out.rewrite_checkpoint->kind == starlight::targets::qwen3_6::RewriteCheckpointKind::ResponseReplay,
                          kind + "the checkpoint is the one a replayed response uses");
                }
            }

            {
                std::vector<fi::ChatMessage> chat = {text_message(starlight::ChatRole::User, "List it."), assistant_call("c1"), tool_result("c1", "a.txt\nb.txt")};
                const std::string base            = tpl.render(chat, ordinary_options(tools)).text;
                std::vector<fi::ChatMessage> cut  = chat;
                cut.push_back(thoughts_only(thoughts, false));
                const std::string got = try_render(tpl, cut, continue_options(tools)).text;
                check(got == base + thoughts, kind + "after a tool result: the ordinary prompt plus the thoughts");
            }

            {
                std::vector<fi::ChatMessage> chat = {text_message(starlight::ChatRole::User, "q")};
                std::vector<fi::ChatMessage> with_text = chat;
                fi::ChatMessage both = thoughts_only(thoughts, false);
                both.parts.push_back(fi::ChatPart::text_part("an answer"));
                with_text.push_back(both);
                check(throws(tpl, with_text, continue_options(tools), "thinking"), kind + "thoughts AND an answer in the last message is refused");

                std::vector<fi::ChatMessage> empty_last = chat;
                empty_last.push_back(thoughts_only("", false));
                check(throws(tpl, empty_last, continue_options(tools), "thinking"), kind + "a last message with no thoughts cannot continue a thinking");

                std::vector<fi::ChatMessage> user_last = chat;
                check(throws(tpl, user_last, continue_options(tools), "assistant"), kind + "a chat that does not end with an assistant message is refused");

                std::vector<fi::ChatMessage> call_last = chat;
                fi::ChatMessage call = assistant_call("c9");
                call.reasoning_content = thoughts;
                call_last.push_back(call);
                check(throws(tpl, call_last, continue_options(tools), "tool"), kind + "a last message with tool calls is refused");
            }
        }

        {
            std::vector<fi::ChatMessage> msgs = {text_message(starlight::ChatRole::User, "Say hello."), text_message(starlight::ChatRole::Assistant, "Hello wor")};
            fi::ChatRenderOptions options;
            options.continuation          = starlight::PromptContinuationMode::ContinueFinalAssistant;
            options.add_generation_prompt = false;
            options.enable_thinking       = false;
            const std::string out         = try_render(tpl, msgs, options).text;
            check(out.size() >= 9 && out.substr(out.size() - 9) == "Hello wor", label + "a text continuation with thinking off still ends with the text given");
            options.enable_thinking = true;
            check(throws(tpl, msgs, options, "cannot start in thinking mode"), label + "a text-only last message with thinking on is refused as before");
        }

        {
            std::vector<fi::ChatMessage> msgs = {text_message(starlight::ChatRole::User, "hi")};
            const std::string out             = tpl.render(msgs, ordinary_options(false)).text;
            check(out.find("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n") != std::string::npos, label + "a plain turn is as before");
        }
    }

    if (failures == 0) { std::cout << "ALL CONTINUE-THINKING CHECKS PASSED\n"; }
    return failures == 0 ? 0 : 1;
}
