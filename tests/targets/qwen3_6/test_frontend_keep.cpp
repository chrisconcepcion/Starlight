#include <starlight/targets/qwen3_6/frontend.h>
#include <starlight/targets/qwen3_6/frontend_resources.h>

#include "targets/qwen3_6/impl/frontend/chat_template.h"
#include "targets/qwen3_6/impl/frontend/processor.h"
#include "targets/qwen3_6/impl/frontend/test_access.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#ifndef STARLIGHT_SOURCE_DIR
#define STARLIGHT_SOURCE_DIR "."
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Frontend          = starlight::targets::qwen3_6::Frontend;
using FrontendFactory   = starlight::targets::qwen3_6::FrontendTestAccess;
using FrontendResources = starlight::targets::qwen3_6::FrontendResources;
namespace fi            = starlight::targets::qwen3_6::frontend_internal;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string read_template_fixture(const char* path) {
    std::string source = read_file(path);
    if (!source.empty() && source.back() == '\n') { source.pop_back(); }
    return source;
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const std::string source = read_template_fixture(
        STARLIGHT_SOURCE_DIR "/tests/fixtures/frontend/thinking_toggle_chat_template.jinja");
    static const fi::CompiledChatTemplate value = fi::CompiledChatTemplate::resolve(source);
    return value;
}

const fi::CompiledChatTemplate& reasoning_effort_template() {
    static const std::string source = read_template_fixture(
        STARLIGHT_SOURCE_DIR "/tests/fixtures/frontend/reasoning_effort_chat_template.jinja");
    static const fi::CompiledChatTemplate value = fi::CompiledChatTemplate::resolve(source);
    return value;
}

fi::ChatMessage chat_message(starlight::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

int test_template_keeps_the_sentence() {
    constexpr std::string_view low_instructions =
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
        "to the conclusion without unnecessary elaboration.";
    constexpr std::string_view xhigh_instructions =
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
        "and clarity in the final answer.";
    fi::ChatRenderOptions disabled;
    disabled.enable_thinking  = false;
    disabled.reasoning_effort = starlight::ReasoningEffort::Low;
    int failures              = 0;

    const auto render_hello = [](const fi::ChatRenderOptions& options) {
        try {
            return reasoning_effort_template()
                .render({chat_message(starlight::ChatRole::User, "hello")}, options)
                .text;
        } catch (const std::exception& error) { return std::string("THREW: ") + error.what(); }
    };
    const std::string off_tail = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    fi::ChatRenderOptions kept_low = disabled;
    kept_low.keep_reasoning_instructions = true;
    failures += check(render_hello(kept_low) == "<|im_start|>system\n" + std::string(low_instructions) + "<|im_end|>\n" + off_tail,
                      "keep_reasoning_instructions did not write the low effort sentence with thinking off");
    fi::ChatRenderOptions on_xhigh;
    on_xhigh.reasoning_effort = starlight::ReasoningEffort::XHigh;
    fi::ChatRenderOptions kept_xhigh   = on_xhigh;
    kept_xhigh.enable_thinking         = false;
    kept_xhigh.keep_reasoning_instructions = true;
    const std::string with_thinking    = render_hello(on_xhigh);
    const std::string without_thinking = render_hello(kept_xhigh);
    const std::string generation       = "<|im_start|>assistant\n";
    const std::size_t generation_at    = with_thinking.rfind(generation);
    failures += check(generation_at != std::string::npos && without_thinking.rfind(generation) == generation_at &&
                          with_thinking.compare(0, generation_at, without_thinking, 0, generation_at) == 0 &&
                          with_thinking.substr(generation_at) == generation + "<think>\n" &&
                          without_thinking.substr(generation_at) == generation + "<think>\n\n</think>\n\n",
                      "thinking off with keep_reasoning_instructions did not share every byte up to the generation prompt with thinking on");
    fi::ChatRenderOptions kept_default;
    kept_default.enable_thinking             = false;
    kept_default.keep_reasoning_instructions = true;
    failures += check(render_hello(kept_default) == "<|im_start|>system\n" + std::string(xhigh_instructions) + "<|im_end|>\n" + off_tail,
                      "keep_reasoning_instructions with no effort named did not write the template's default sentence");
    fi::ChatRenderOptions kept_medium = disabled;
    kept_medium.reasoning_effort           = starlight::ReasoningEffort::Medium;
    kept_medium.keep_reasoning_instructions = true;
    failures += check(render_hello(kept_medium) == off_tail, "keep_reasoning_instructions wrote a sentence for medium effort");
    fi::ChatRenderOptions on_kept = on_xhigh;
    on_kept.keep_reasoning_instructions = true;
    failures += check(render_hello(on_kept) == with_thinking, "keep_reasoning_instructions changed a request with thinking on");
    fi::ChatRenderOptions plain_off;
    plain_off.enable_thinking = false;
    failures += check(render_hello(plain_off) == off_tail, "thinking off without the flag wrote a sentence");
    const auto render_hello_with_tools = [&](const fi::ChatRenderOptions& base) {
        fi::ChatRenderOptions options = base;
        options.tool_jsons = {R"({"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}})"};
        try {
            return reasoning_effort_template().render({chat_message(starlight::ChatRole::System, "be brief"), chat_message(starlight::ChatRole::User, "hello")}, options).text;
        } catch (const std::exception& error) { return std::string("THREW: ") + error.what(); }
    };
    const std::string tools_on  = render_hello_with_tools(on_xhigh);
    const std::string tools_off = render_hello_with_tools(kept_xhigh);
    const std::size_t tools_gen = tools_on.rfind(generation);
    failures += check(tools_gen != std::string::npos && tools_off.rfind(generation) == tools_gen && tools_on.compare(0, tools_gen, tools_off, 0, tools_gen) == 0 &&
                          tools_on.find(std::string(xhigh_instructions)) != std::string::npos && tools_on.find("be brief") != std::string::npos,
                      "with tools and a leading system message, thinking off with keep_reasoning_instructions did not share every byte up to the generation prompt");
    fi::ChatRenderOptions toggle_kept;
    toggle_kept.enable_thinking             = false;
    toggle_kept.keep_reasoning_instructions = true;
    fi::ChatRenderOptions toggle_plain;
    toggle_plain.enable_thinking = false;
    failures += check(thinking_toggle_template().render({chat_message(starlight::ChatRole::User, "hello")}, toggle_kept).text ==
                          thinking_toggle_template().render({chat_message(starlight::ChatRole::User, "hello")}, toggle_plain).text,
                      "keep_reasoning_instructions changed a template without effort control");

    return failures;
}

int test_option_mapping() {
    int failures = 0;
    {
        starlight::PromptOptions kept;
        kept.enable_thinking  = false;
        kept.reasoning_effort = starlight::ReasoningEffort::Low;
        starlight::PromptOptions plain_off;
        plain_off.enable_thinking = false;
        starlight::PromptOptions on_low;
        on_low.reasoning_effort = starlight::ReasoningEffort::Low;
        const fi::ChatRenderOptions kept_render = FrontendFactory::render_options(kept);
        failures += check(kept_render.keep_reasoning_instructions && !kept_render.enable_thinking &&
                              kept_render.reasoning_effort == starlight::ReasoningEffort::Low,
                          "the frontend did not derive keep_reasoning_instructions from thinking off with an effort named");
        failures += check(!FrontendFactory::render_options(plain_off).keep_reasoning_instructions &&
                              !FrontendFactory::render_options(on_low).keep_reasoning_instructions &&
                              !FrontendFactory::render_options(starlight::PromptOptions{}).keep_reasoning_instructions,
                          "the frontend derived keep_reasoning_instructions for a request that had no effort sentence to keep");
        const auto hello = [](const fi::ChatRenderOptions& options) {
            try {
                return reasoning_effort_template().render({chat_message(starlight::ChatRole::User, "hello")}, options).text;
            } catch (const std::exception& error) { return std::string("THREW: ") + error.what(); }
        };
        const std::string with_thinking = hello(FrontendFactory::render_options(on_low));
        const std::string kept_text     = hello(kept_render);
        const std::size_t generation_at = with_thinking.rfind("<|im_start|>assistant\n");
        failures += check(generation_at != std::string::npos && kept_text.compare(0, generation_at, with_thinking, 0, generation_at) == 0,
                          "the options the frontend derives for thinking off with an effort named did not share every byte with thinking on");
    }

    return failures;
}

starlight::ChatMessage public_message(starlight::ChatRole role, std::string text) {
    starlight::ChatMessage message;
    message.role = role;
    message.parts.push_back(starlight::MessagePart{
        .kind = starlight::MessagePartKind::Text, .text = std::move(text), .media = {}});
    return message;
}

std::size_t common_token_prefix(const std::vector<starlight::TokenId>& a,
                                const std::vector<starlight::TokenId>& b) {
    std::size_t length = 0;
    while (length < a.size() && length < b.size() && a[length] == b[length]) { ++length; }
    return length;
}

FrontendResources read_real_resources(const std::string& dir) {
    FrontendResources real;
    real.tokenizer_json                 = read_file((dir + "/tokenizer.json").c_str());
    real.tokenizer_config_json          = read_file((dir + "/tokenizer_config.json").c_str());
    real.chat_template_jinja            = read_file((dir + "/chat_template.jinja").c_str());
    real.generation_config_json         = read_file((dir + "/generation_config.json").c_str());
    real.preprocessor_config_json       = read_file((dir + "/preprocessor_config.json").c_str());
    real.video_preprocessor_config_json = read_file((dir + "/video_preprocessor_config.json").c_str());
    return real;
}

struct Chat {
    const char* name;
    std::vector<starlight::ChatMessage> messages;
    std::vector<std::string> tools;
    std::vector<starlight::ChatMessage> next_extra;
};

std::vector<Chat> real_token_chats() {
    std::vector<Chat> chats;
    {
        starlight::ChatMessage answer = public_message(starlight::ChatRole::Assistant, "It starts the server and reads the flags.");
        answer.reasoning_content      = "I should say what the file does.";
        starlight::ChatMessage next_answer = public_message(starlight::ChatRole::Assistant, "The bug is in the flag parser: it never checks the count.");
        next_answer.reasoning_content      = "The count is read before it is checked.";
        chats.push_back({"question and answer with a system message",
                         {public_message(starlight::ChatRole::System, "You are a careful coding assistant. Answer briefly."),
                          public_message(starlight::ChatRole::User, "Please read src/main.cpp and tell me what it does."), answer,
                          public_message(starlight::ChatRole::User, "Now find the bug in the flag parsing and fix it.")},
                         {},
                         {next_answer, public_message(starlight::ChatRole::User, "Thanks, now add a test for it.")}});
    }
    {
        starlight::ChatMessage first = public_message(starlight::ChatRole::Assistant, "");
        first.tool_calls.push_back({.id = "call_1", .name = "read", .arguments_json = "{\"path\":\"src/main.cpp\"}"});
        starlight::ChatMessage result = public_message(starlight::ChatRole::Tool, "int main() { return parse_flags(); }");
        result.tool_call_id           = "call_1";
        starlight::ChatMessage second = public_message(starlight::ChatRole::Assistant, "");
        second.reasoning_content      = "The flags are parsed in parse_flags.";
        second.tool_calls.push_back({.id = "call_2", .name = "read", .arguments_json = "{\"path\":\"src/flags.cpp\"}"});
        starlight::ChatMessage result2 = public_message(starlight::ChatRole::Tool, "bool parse_flags() { return true; }");
        result2.tool_call_id           = "call_2";
        starlight::ChatMessage third   = public_message(starlight::ChatRole::Assistant, "");
        third.reasoning_content        = "Now the tests.";
        third.tool_calls.push_back({.id = "call_3", .name = "read", .arguments_json = "{\"path\":\"tests/flags_test.cpp\"}"});
        starlight::ChatMessage result3 = public_message(starlight::ChatRole::Tool, "TEST(flags, parses) {}");
        result3.tool_call_id           = "call_3";
        chats.push_back(
            {"tool loop with tools and a system message",
             {public_message(starlight::ChatRole::System, "You are a coding agent."),
              public_message(starlight::ChatRole::User, "Read the entry point and the flag parser, then explain them."), first, result,
              second, result2},
             {"{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read a file\","
              "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}"},
             {third, result3}});
    }
    return chats;
}

int test_keep_reasoning_instructions_real_tokens(const std::string& dir) {
    const FrontendResources real = read_real_resources(dir);
    const Frontend frontend      = FrontendFactory::create_component(real, false);
    const std::vector<Chat> chats = real_token_chats();

    const auto prepare = [&](const Chat& chat, bool thinking, std::optional<starlight::ReasoningEffort> effort) {
        starlight::PromptInput input;
        input.messages                 = chat.messages;
        input.options.enable_thinking  = thinking;
        input.options.reasoning_effort = effort;
        input.options.tool_jsons       = chat.tools;
        return frontend.prepare(std::move(input));
    };
    struct Effort {
        const char* name;
        starlight::ReasoningEffort value;
        bool writes_sentence;
    };
    const Effort efforts[] = {{"xhigh", starlight::ReasoningEffort::XHigh, true},
                              {"low", starlight::ReasoningEffort::Low, true},
                              {"medium", starlight::ReasoningEffort::Medium, false}};

    int failures = 0;
    for (const Chat& chat : chats) {
        auto plain_prompt = prepare(chat, false, std::nullopt);
        const auto& plain = FrontendFactory::inspect(plain_prompt);
        for (const Effort& effort : efforts) {
            const std::string label = std::string(chat.name) + ", effort " + effort.name + ": ";
            std::optional<starlight::targets::qwen3_6::PreparedPrompt> on_prompt;
            std::optional<starlight::targets::qwen3_6::PreparedPrompt> kept_prompt;
            try {
                on_prompt.emplace(prepare(chat, true, effort.value));
                kept_prompt.emplace(prepare(chat, false, effort.value));
            } catch (const std::exception& error) {
                failures += check(false, (label + "preparing the chat threw: " + error.what()).c_str());
                continue;
            }
            const auto& on   = FrontendFactory::inspect(*on_prompt);
            const auto& kept = FrontendFactory::inspect(*kept_prompt);
            const std::uint32_t frontier = on.identity.rewrite_checkpoint ? on.identity.rewrite_checkpoint->frontier : 0;
            const std::size_t kept_shared  = common_token_prefix(on.token_ids, kept.token_ids);
            const std::size_t plain_shared = common_token_prefix(on.token_ids, plain.token_ids);
            std::fprintf(stderr,
                         "real tokens: %-44s effort %-6s on %5zu tokens, frontier %5u | thinking off + sentence kept: %5zu tokens, "
                         "shares %5zu | plain thinking off: %5zu tokens, shares %5zu\n",
                         chat.name, effort.name, on.token_ids.size(), frontier, kept.token_ids.size(), kept_shared,
                         plain.token_ids.size(), plain_shared);
            failures += check(frontier > 0 && kept.identity.rewrite_checkpoint &&
                                  kept.identity.rewrite_checkpoint->frontier == frontier,
                              (label + "thinking off with the sentence kept did not get the same frontier as thinking on").c_str());
            failures += check(kept_shared >= frontier,
                              (label + "thinking off with the sentence kept does not share every token up to the frontier").c_str());
            failures += check(on.starts_in_reasoning && !kept.starts_in_reasoning,
                              (label + "thinking on must start inside the open thought and thinking off with the sentence kept must not").c_str());
            if (effort.writes_sentence) {
                failures += check(kept.token_ids.size() > plain.token_ids.size() && plain_shared < frontier,
                                  (label + "plain thinking off should have moved the start (it is the case this change fixes)").c_str());
            } else {
                failures += check(kept.token_ids == plain.token_ids && plain_shared >= frontier,
                                  (label + "medium effort writes no sentence, so thinking off must be the plain prompt that shares the start").c_str());
            }
        }
    }
    return failures;
}


std::size_t common_byte_prefix(const std::string& a, const std::string& b) {
    std::size_t length = 0;
    while (length < a.size() && length < b.size() && a[length] == b[length]) { ++length; }
    return length;
}

fi::ChatMessage assistant_message(std::string content, std::string reasoning, std::string tool_name = {}) {
    fi::ChatMessage message = chat_message(starlight::ChatRole::Assistant, std::move(content));
    message.reasoning_content = std::move(reasoning);
    if (!tool_name.empty()) {
        message.tool_calls.push_back({.id = "call_" + tool_name, .name = tool_name, .arguments_json = "{\"path\":\"a.cpp\"}"});
    }
    return message;
}

fi::ChatMessage tool_message(std::string content, std::string call_id) {
    fi::ChatMessage message = chat_message(starlight::ChatRole::Tool, std::move(content));
    message.tool_call_id    = std::move(call_id);
    return message;
}

int test_stable_prefix_in_the_template() {
    struct NoteChat {
        const char* name;
        std::vector<fi::ChatMessage> own;
        std::vector<fi::ChatMessage> next_extra;
    };
    std::vector<NoteChat> chats;
    chats.push_back({"question, answer, question",
                     {chat_message(starlight::ChatRole::System, "You are careful."), chat_message(starlight::ChatRole::User, "What does main do?"),
                      assistant_message("It starts the server.", "Say what the file does."), chat_message(starlight::ChatRole::User, "Find the bug.")},
                     {assistant_message("It is in the parser.", "The count is not checked."), chat_message(starlight::ChatRole::User, "Thanks, add a test.")}});
    chats.push_back({"tool loop (assistant turns after the last question)",
                     {chat_message(starlight::ChatRole::System, "You are an agent."), chat_message(starlight::ChatRole::User, "Read main and the parser."),
                      assistant_message("", "Open main first.", "read"), tool_message("int main() {}", "call_read"),
                      assistant_message("", "Now the parser.", "read"), tool_message("bool parse() {}", "call_read")},
                     {assistant_message("", "Now the tests.", "read"), tool_message("TEST(a, b) {}", "call_read")}});
    chats.push_back({"one question only", {chat_message(starlight::ChatRole::User, "hello")},
                     {assistant_message("Hello.", "Greet."), chat_message(starlight::ChatRole::User, "bye")}});

    int failures = 0;
    for (const bool preserve : {true, false}) {
        for (const NoteChat& chat : chats) {
            const std::string label = std::string(chat.name) + (preserve ? ", thinking preserved: " : ", thinking not preserved: ");
            fi::ChatRenderOptions options;
            options.reasoning_effort = starlight::ReasoningEffort::XHigh;
            options.preserve_thinking = preserve;
            try {
                const fi::RenderedChat own = reasoning_effort_template().render(chat.own, options);
                std::vector<fi::ChatMessage> with_note = chat.own;
                with_note.push_back(chat_message(starlight::ChatRole::User, "NOTE: the last try looped; answer without repeating yourself."));
                const fi::RenderedChat note = reasoning_effort_template().render(with_note, options);
                std::vector<fi::ChatMessage> next = chat.own;
                for (const fi::ChatMessage& extra : chat.next_extra) { next.push_back(extra); }
                const fi::RenderedChat next_render = reasoning_effort_template().render(next, options);

                failures += check(own.rewrite_checkpoint.has_value() && note.rewrite_checkpoint.has_value(), (label + "a render has no rewrite checkpoint").c_str());
                if (!own.rewrite_checkpoint || !note.rewrite_checkpoint) { continue; }
                const std::size_t frontier = own.rewrite_checkpoint->offset;
                const std::size_t shared   = common_byte_prefix(note.text, next_render.text);
                std::fprintf(stderr, "template: %-58s own %6zu bytes, frontier %6zu | note render %6zu bytes (its frontier %6zu) | shared with the next request %6zu\n",
                             (std::string(chat.name) + (preserve ? " [preserve]" : " [no preserve]")).c_str(), own.text.size(), frontier, note.text.size(),
                             note.rewrite_checkpoint->offset, shared);
                failures += check(frontier > 0 && frontier <= own.text.size() && own.text.compare(0, frontier, note.text, 0, frontier) == 0,
                                  (label + "the frontier of the client's own render is not a byte prefix of the render that carries the note").c_str());
                failures += check(frontier <= shared, (label + "the next request does not share every byte up to the frontier of the client's own render").c_str());
                failures += check(shared - frontier <= 40,
                                  (label + "the frontier is far before what the next request shares (it would throw away more of the chat than it must)").c_str());
                failures += check(note.rewrite_checkpoint->offset > frontier,
                                  (label + "the note render's own frontier is not after the client's: the cap would change nothing").c_str());
                if (preserve) {
                    failures += check(own.text.substr(frontier) == "<|im_start|>assistant\n<think>\n",
                                      (label + "with the thinking preserved the frontier must sit right before the generation prompt").c_str());
                }
            } catch (const std::exception& error) { failures += check(false, (label + "rendering threw: " + error.what()).c_str()); }
        }
    }
    return failures;
}

int test_stable_prefix_rule(const fi::Tokenizer& tokenizer) {
    int failures = 0;
    const auto render_of = [](std::string text, std::optional<std::size_t> offset) {
        fi::RenderedChat chat;
        chat.text = std::move(text);
        if (offset) { chat.rewrite_checkpoint = fi::RewriteCheckpointByteSpec{.kind = starlight::targets::qwen3_6::RewriteCheckpointKind::ResponseReplay, .offset = *offset}; }
        return chat;
    };
    const std::string own_text  = "<|im_start|>user\nhello there<|im_end|>\n";
    const std::string full_text = own_text + "<|im_start|>user\nthe note<|im_end|>\n<|im_start|>assistant\n<think>\n";
    const fi::RenderedChat own  = render_of(own_text, own_text.size());
    const fi::RenderedChat full = render_of(full_text, std::nullopt);
    const std::vector<int> full_ids   = tokenizer.encode(full_text);
    const std::vector<int> prefix_ids = tokenizer.encode(own_text);
    const auto stable = [&](const fi::RenderedChat& a, const fi::RenderedChat& b) { return fi::stable_prefix_tokens(tokenizer, a, b, tokenizer.encode(b.text)); };

    failures += check(!prefix_ids.empty() && prefix_ids.size() < full_ids.size(), "the crafted chat does not tokenize to a shorter prefix and a longer whole");
    failures += check(stable(own, full) == std::optional<std::uint32_t>(static_cast<std::uint32_t>(prefix_ids.size())),
                      "the stable prefix of a chat followed by a note is not the token count of the client's own render");
    failures += check(!fi::stable_prefix_tokens(tokenizer, render_of(own_text, std::nullopt), full, full_ids).has_value(), "a render without a rewrite checkpoint gave a stable prefix");
    failures += check(!stable(render_of(own_text, 0), full).has_value(), "a frontier at byte 0 gave a stable prefix");
    failures += check(!stable(render_of(own_text, own_text.size() + 1), full).has_value(), "a frontier beyond the client's own text gave a stable prefix");
    failures += check(!stable(render_of(full_text + "more", full_text.size() + 2), full).has_value(), "a frontier beyond the full text gave a stable prefix");
    failures += check(!stable(own, own).has_value(), "a frontier at the very end of the prompt (no note) gave a stable prefix: a cap equal to the prompt is no cap");
    failures += check(!stable(own, render_of("<|im_start|>user\nhello THERE<|im_end|>\n<|im_start|>user\nthe note<|im_end|>\n", std::nullopt)).has_value(),
                      "a request whose first bytes differ from the client's own render gave a stable prefix");
    const std::string word_text = "<|im_start|>user\nhello extraordinarily long words<|im_end|>\n<|im_start|>assistant\n";
    bool found_split = false;
    for (std::size_t cut = std::string("<|im_start|>user\nhello ex").size(); cut < word_text.size() - 40 && !found_split; ++cut) {
        const std::vector<int> whole = tokenizer.encode(word_text);
        const std::vector<int> head  = tokenizer.encode(word_text.substr(0, cut));
        if (head.empty() || head.size() > whole.size() || !std::equal(head.begin(), head.end(), whole.begin())) {
            found_split = true;
            failures += check(!fi::stable_prefix_tokens(tokenizer, render_of(word_text.substr(0, cut), cut), render_of(word_text, std::nullopt), whole).has_value(),
                              "a frontier that is not an exact token prefix gave a stable prefix");
        }
    }
    failures += check(found_split, "the crafted text had no cut that splits a token (the cell cannot show the refusal)");
    return failures;
}


int test_stable_prefix_real_tokens(const std::string& dir) {
    const FrontendResources real  = read_real_resources(dir);
    const Frontend frontend       = FrontendFactory::create_component(real, false);
    const std::vector<Chat> chats = real_token_chats();
    const fi::Tokenizer tokenizer(fi::TokenizerResources{.tokenizer_json = real.tokenizer_json, .tokenizer_config_json = real.tokenizer_config_json,
                                                         .generation_config_json = real.generation_config_json});
    int failures = test_stable_prefix_rule(tokenizer);

    std::string note_text = "The last try looped.  Answer once, without repeating yourself or restating what you already tried.";
    for (int i = 0; i < 40; ++i) { note_text += "  Keep the answer short and go straight to the next action; do not list the options again."; }

    struct Variant {
        const char* name;
        bool thinking;
        bool preserve;
    };
    const Variant variants[] = {{"thinking on, preserved", true, true},
                                {"thinking off + sentence kept, preserved", false, true},
                                {"thinking on, not preserved", true, false},
                                {"thinking off + sentence kept, not preserved", false, false}};
    const auto prepare = [&](const std::vector<starlight::ChatMessage>& messages, const std::vector<std::string>& tools, bool thinking, bool preserve,
                             std::optional<std::uint32_t> cache_prefix_messages) {
        starlight::PromptInput input;
        input.messages                        = messages;
        input.options.enable_thinking         = thinking;
        input.options.reasoning_effort        = starlight::ReasoningEffort::XHigh;
        input.options.preserve_thinking       = preserve;
        input.options.tool_jsons              = tools;
        input.options.cache_prefix_messages   = cache_prefix_messages;
        return frontend.prepare(std::move(input));
    };
    for (const Chat& chat : chats) {
        for (const Variant& variant : variants) {
            const std::string label = std::string(chat.name) + ", " + variant.name + ": ";
            try {
                std::vector<starlight::ChatMessage> with_note = chat.messages;
                with_note.push_back(public_message(starlight::ChatRole::User, note_text));
                std::vector<starlight::ChatMessage> next = chat.messages;
                for (const starlight::ChatMessage& extra : chat.next_extra) { next.push_back(extra); }
                const std::uint32_t own_count = static_cast<std::uint32_t>(chat.messages.size());

                const auto own_prompt  = prepare(chat.messages, chat.tools, true, variant.preserve, std::nullopt);
                const auto note_prompt = prepare(with_note, chat.tools, variant.thinking, variant.preserve, own_count);
                const auto next_prompt = prepare(next, chat.tools, true, variant.preserve, std::nullopt);
                const auto& own_data   = FrontendFactory::inspect(own_prompt);
                const auto& note_data  = FrontendFactory::inspect(note_prompt);
                const auto& next_data  = FrontendFactory::inspect(next_prompt);

                const std::uint32_t own_frontier  = own_data.identity.rewrite_checkpoint ? own_data.identity.rewrite_checkpoint->frontier : 0;
                const std::uint32_t note_frontier = note_data.identity.rewrite_checkpoint ? note_data.identity.rewrite_checkpoint->frontier : 0;
                const std::size_t shared          = common_token_prefix(note_data.token_ids, next_data.token_ids);
                const std::uint32_t stable        = note_data.identity.stable_prefix_tokens.value_or(0);
                std::fprintf(stderr,
                             "real tokens: %-44s %-44s own %6zu tokens (frontier %6u) | note prompt %6zu tokens (frontier %6u, STABLE PREFIX %6u) | the next request shares %6zu\n",
                             chat.name, variant.name, own_data.token_ids.size(), own_frontier, note_data.token_ids.size(), note_frontier, stable, shared);

                failures += check(note_data.identity.stable_prefix_tokens.has_value() && stable > 0 && stable < note_data.token_ids.size(),
                                  (label + "the note-carrying prompt got no stable prefix (or one that is not inside the prompt)").c_str());
                failures += check(stable == own_frontier,
                                  (label + "the stable prefix is not the frontier of the client's own request").c_str());
                failures += check(stable <= shared,
                                  (label + "the stable prefix lies past what the client's next request shares: the engine would save a restore point that request cannot use").c_str());
                failures += check(shared - std::min<std::size_t>(shared, stable) <= 8,
                                  (label + "the stable prefix is far before what the client's next request shares").c_str());
                failures += check(note_frontier > stable, (label + "the note prompt's own frontier is not after the stable prefix: the cap would change nothing").c_str());
                for (const std::optional<std::uint32_t> other : {std::optional<std::uint32_t>(), std::optional<std::uint32_t>(0U), std::optional<std::uint32_t>(own_count + 1U),
                                                                 std::optional<std::uint32_t>(own_count + 7U)}) {
                    const auto uncapped = prepare(with_note, chat.tools, variant.thinking, variant.preserve, other);
                    const auto& uncapped_data = FrontendFactory::inspect(uncapped);
                    failures += check(!uncapped_data.identity.stable_prefix_tokens.has_value() && uncapped_data.token_ids == note_data.token_ids &&
                                          uncapped_data.identity.rewrite_checkpoint.has_value() && note_data.identity.rewrite_checkpoint.has_value() &&
                                          uncapped_data.identity.rewrite_checkpoint->frontier == note_frontier,
                                      (label + "without a usable cache_prefix_messages the prompt got a stable prefix or changed").c_str());
                }
                failures += check(!own_data.identity.stable_prefix_tokens.has_value() && !next_data.identity.stable_prefix_tokens.has_value(),
                                  (label + "a request without the field got a stable prefix").c_str());
            } catch (const std::exception& error) { failures += check(false, (label + "preparing the chats threw: " + error.what()).c_str()); }
        }
    }
    return failures;
}


std::vector<std::uint8_t> gradient_ppm(int width, int height, int salt) {
    const std::string header = "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm(header.begin(), header.end());
    for (int index = 0; index < width * height; ++index) {
        ppm.push_back(static_cast<std::uint8_t>((index + salt) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3 + salt * 5) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7 + salt * 11) & 0xff));
    }
    return ppm;
}

int test_stable_prefix_with_pictures(const std::string& dir) {
    const FrontendResources real = read_real_resources(dir);
    const Frontend frontend      = FrontendFactory::create_component(real, true);
    const auto text_message = [](starlight::ChatRole role, std::string text) { return public_message(role, std::move(text)); };
    const auto picture_message = [&](std::string text, std::vector<std::uint8_t> bytes, std::string name) {
        starlight::ChatMessage message = text_message(starlight::ChatRole::User, std::move(text));
        starlight::MessagePart image;
        image.kind              = starlight::MessagePartKind::Media;
        image.media.kind        = starlight::MediaKind::Image;
        image.media.bytes       = std::move(bytes);
        image.media.media_type  = "image/x-portable-pixmap";
        image.media.source_name = std::move(name);
        message.parts.insert(message.parts.begin(), std::move(image));
        return message;
    };
    struct PictureChat {
        const char* name;
        std::vector<starlight::ChatMessage> own;
        std::vector<starlight::ChatMessage> next_extra;
        bool note_has_picture = false;
    };
    std::vector<PictureChat> chats;
    chats.push_back({"one picture in the first question",
                     {picture_message("What is in this picture?", gradient_ppm(256, 256, 1), "a.ppm")},
                     {text_message(starlight::ChatRole::Assistant, "A gradient."), text_message(starlight::ChatRole::User, "Make it bluer.")}});
    chats.push_back({"two pictures, system message first",
                     {text_message(starlight::ChatRole::System, "You are careful."), picture_message("Compare these.", gradient_ppm(256, 256, 1), "a.ppm"),
                      text_message(starlight::ChatRole::Assistant, "They differ."), picture_message("And this one?", gradient_ppm(192, 256, 2), "b.ppm")},
                     {text_message(starlight::ChatRole::Assistant, "Grey."), text_message(starlight::ChatRole::User, "Thanks.")}});
    chats.push_back({"a picture in a later own turn only",
                     {text_message(starlight::ChatRole::User, "hello"), text_message(starlight::ChatRole::Assistant, "Hello."),
                      picture_message("Look at this.", gradient_ppm(256, 128, 3), "c.ppm")},
                     {text_message(starlight::ChatRole::Assistant, "A block."), text_message(starlight::ChatRole::User, "ok")}});
    chats.push_back({"no picture in the own part, one in the note",
                     {text_message(starlight::ChatRole::System, "You are careful."), text_message(starlight::ChatRole::User, "hello")},
                     {text_message(starlight::ChatRole::Assistant, "Hello."), text_message(starlight::ChatRole::User, "bye")}, true});

    int failures = 0;
    for (const bool preserve : {true, false}) {
        for (const PictureChat& chat : chats) {
            const std::string label = std::string("S2n, ") + chat.name + (preserve ? ", thinking preserved: " : ", thinking not preserved: ");
            try {
                const auto prepare = [&](std::vector<starlight::ChatMessage> messages, std::optional<std::uint32_t> own_messages) {
                    starlight::PromptInput input;
                    input.messages                      = std::move(messages);
                    input.options.reasoning_effort      = starlight::ReasoningEffort::XHigh;
                    input.options.preserve_thinking     = preserve;
                    input.options.cache_prefix_messages = own_messages;
                    return frontend.prepare(std::move(input));
                };
                std::vector<starlight::ChatMessage> with_note = chat.own;
                with_note.push_back(chat.note_has_picture ? picture_message("NOTE: the last try looped; answer without repeating yourself.", gradient_ppm(256, 256, 4), "n.ppm")
                                                          : text_message(starlight::ChatRole::User, "NOTE: the last try looped; answer without repeating yourself."));
                std::vector<starlight::ChatMessage> next = chat.own;
                for (const starlight::ChatMessage& extra : chat.next_extra) { next.push_back(extra); }
                const std::uint32_t own_count = static_cast<std::uint32_t>(chat.own.size());

                const auto own_prompt   = prepare(chat.own, std::nullopt);
                const auto note_prompt  = prepare(with_note, own_count);
                const auto plain_prompt = prepare(with_note, std::nullopt);
                const auto next_prompt  = prepare(next, std::nullopt);
                const auto& own_data    = FrontendFactory::inspect(own_prompt);
                const auto& note_data   = FrontendFactory::inspect(note_prompt);
                const auto& plain_data  = FrontendFactory::inspect(plain_prompt);
                const auto& next_data   = FrontendFactory::inspect(next_prompt);

                const std::uint32_t own_frontier = own_data.identity.rewrite_checkpoint ? own_data.identity.rewrite_checkpoint->frontier : 0;
                const std::uint32_t stable       = note_data.identity.stable_prefix_tokens.value_or(0);
                std::size_t shared = 0;
                while (shared < note_data.token_ids.size() && shared < next_data.token_ids.size() && note_data.token_ids[shared] == next_data.token_ids[shared]) { ++shared; }
                std::size_t last_column = 0;
                {
                    std::size_t own_columns = 0;
                    for (const starlight::ChatMessage& message : chat.own) {
                        for (const starlight::MessagePart& part : message.parts) { own_columns += part.kind == starlight::MessagePartKind::Media ? 1 : 0; }
                    }
                    for (std::size_t i = 0; i < own_columns && i < note_data.vision_items.size(); ++i) {
                        for (const auto& span : note_data.vision_items[i].token_spans) { last_column = std::max<std::size_t>(last_column, span.begin + span.count); }
                    }
                }
                std::fprintf(stderr, "S2n %-48s %-9s own %5zu tokens (frontier %5u) | note prompt %5zu tokens, STABLE PREFIX %5u, last own picture column ends at %5zu | the next request shares %5zu\n", chat.name,
                             preserve ? "preserved" : "plain", own_data.token_ids.size(), own_frontier, note_data.token_ids.size(), stable, last_column, shared);

                failures += check(note_data.has_media() == (!chat.own.empty() && (chat.note_has_picture || last_column > 0)), (label + "the chat's pictures are not in the prepared prompt").c_str());
                failures += check(note_data.identity.stable_prefix_tokens.has_value() && stable > 0 && stable < note_data.token_ids.size(),
                                  (label + "the note-carrying prompt got no stable prefix (or one that is not inside the prompt)").c_str());
                failures += check(stable == own_frontier, (label + "the stable prefix is not the frontier of the client's own request prepared alone").c_str());
                failures += check(stable >= last_column, (label + "the stable prefix lies inside or before a picture of the client's own messages").c_str());
                failures += check(stable <= shared, (label + "the stable prefix lies past what the client's next request shares: the engine would save a restore point that request cannot use").c_str());
                failures += check(shared - std::min<std::size_t>(shared, stable) <= 8, (label + "the stable prefix is far before what the client's next request shares").c_str());
                failures += check(std::equal(own_data.token_ids.begin(), own_data.token_ids.begin() + stable, note_data.token_ids.begin()),
                                  (label + "the first part of the note prompt is not the client's own prompt (a picture's columns changed)").c_str());
                failures += check(!plain_data.identity.stable_prefix_tokens.has_value() && plain_data.token_ids == note_data.token_ids && plain_data.token_types == note_data.token_types &&
                                      plain_data.positions == note_data.positions && plain_data.rope_delta == note_data.rope_delta && plain_data.vision_items.size() == note_data.vision_items.size() &&
                                      plain_data.identity.rewrite_checkpoint.has_value() && note_data.identity.rewrite_checkpoint.has_value() &&
                                      plain_data.identity.rewrite_checkpoint->frontier == note_data.identity.rewrite_checkpoint->frontier,
                                  (label + "the field changed the prompt (ids, types, positions, rope delta, items or its own frontier)").c_str());
                failures += check(!own_data.identity.stable_prefix_tokens.has_value() && !next_data.identity.stable_prefix_tokens.has_value(), (label + "a request without the field got a stable prefix").c_str());
                for (const std::uint32_t other : {0U, own_count + 1U, own_count + 7U}) {
                    const auto odd = prepare(with_note, other);
                    const auto& odd_data = FrontendFactory::inspect(odd);
                    failures += check(!odd_data.identity.stable_prefix_tokens.has_value() && odd_data.token_ids == note_data.token_ids,
                                      (label + "a field that names no part of the request gave a stable prefix or changed the prompt").c_str());
                }
            } catch (const std::exception& error) {
                if (std::string(error.what()).find("media decode unavailable") != std::string::npos) {
                    std::fprintf(stderr, "SKIPPED-NEEDS-FFMPEG: test_stable_prefix_with_pictures (this build cannot decode a picture)\n");
                    return failures;
                }
                failures += check(false, (label + "preparing the chats threw: " + error.what()).c_str());
            }
        }
    }
    return failures;
}

}

int main() {
    int failures = 0;
    failures += test_template_keeps_the_sentence();
    failures += test_option_mapping();
    failures += test_stable_prefix_in_the_template();
    if (const char* artifact_dir = ::getenv("STARLIGHT_QWEN36_ARTIFACT_FRONTEND_DIR");
        artifact_dir != nullptr && artifact_dir[0] != '\0') {
        failures += test_keep_reasoning_instructions_real_tokens(artifact_dir);
        failures += test_stable_prefix_real_tokens(artifact_dir);
        failures += test_stable_prefix_with_pictures(artifact_dir);
    } else {
        std::fprintf(stderr,
                     "SKIPPED-NEEDS-ARTIFACT-FRONTEND: test_keep_reasoning_instructions_real_tokens and test_stable_prefix_real_tokens (set "
                     "STARLIGHT_QWEN36_ARTIFACT_FRONTEND_DIR to a folder written by tools/ops/extract_frontend_resources.py)\n");
    }
    if (failures != 0) {
        std::fprintf(stderr, "starlight_qwen3_6_frontend_keep_test: %d cell(s) FAILED\n", failures);
        return 1;
    }
    std::fprintf(stderr, "starlight_qwen3_6_frontend_keep_test: all cells passed\n");
    return 0;
}
