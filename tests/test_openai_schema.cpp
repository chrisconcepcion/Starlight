#include "serve/openai_schema.h"
#include "serve/request.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <iostream>
#include <string>
#include <utility>

namespace {

using Json = nlohmann::json;
using namespace starlight::serve;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

bool throws_api(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException&) { return true; } catch (...) {
        return false;
    }
    return false;
}

std::string api_code(const std::function<void()>& f) {
    try {
        f();
    } catch (const ApiException& error) { return error.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

RequestLimits default_limits() {
    RequestLimits limits;
    limits.default_max_tokens = 512;
    return limits;
}

ServeOptions default_server() { return ServeOptions{}; }

starlight::PromptCapabilities effort_capabilities() {
    starlight::PromptCapabilities capabilities;
    capabilities.enable_thinking                 = true;
    capabilities.reasoning_effort.low            = true;
    capabilities.reasoning_effort.medium         = true;
    capabilities.reasoning_effort.xhigh          = true;
    capabilities.reasoning_effort.default_effort = starlight::ReasoningEffort::XHigh;
    return capabilities;
}

starlight::OwnedMedia fake_media(const ContentPart& part) {
    starlight::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? starlight::MediaKind::Image : starlight::MediaKind::Video;
    media.bytes.push_back(0);
    media.media_type = part.source.media_type;
    return media;
}

starlight::PromptInput translate(const GenerationRequest& req) {
    const ServeOptions server = default_server();
    return to_prompt_input(req, resolve_prompt_semantics(req, server, effort_capabilities()),
                           fake_media);
}

std::string joined_text(const starlight::ChatMessage& message) {
    std::string text;
    for (const starlight::MessagePart& part : message.parts) {
        if (part.kind == starlight::MessagePartKind::Text) { text += part.text; }
    }
    return text;
}

Json parse_sse(const std::string& event) {
    const std::string prefix = "data: ";
    const std::string suffix = "\n\n";
    if (event.rfind(prefix, 0) != 0 || event.size() < prefix.size() + suffix.size()) {
        throw std::runtime_error("bad SSE framing: " + event);
    }
    const std::string json =
        event.substr(prefix.size(), event.size() - prefix.size() - suffix.size());
    return Json::parse(json);
}

int test_parse_string_content() {
    int failures                = 0;
    const Json body             = {{"model", "qwen3.6-27b"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.model == "qwen3.6-27b", "model parsed");
    failures += check(req.messages.size() == 1, "one message parsed");
    failures += check(req.messages[0].role == starlight::ChatRole::User, "role parsed");
    failures += check(req.messages[0].content.size() == 1, "one content part");
    failures += check(req.messages[0].content[0].kind == ContentKind::Text, "text part kind");
    failures += check(req.messages[0].content[0].text == "hello", "text part content");
    failures += check(!req.stream, "stream defaults false");
    failures += check(req.max_tokens == 512, "max_tokens default applied");
    failures += check(!req.max_tokens_set, "max_tokens_set false when defaulted");
    return failures;
}

int test_preserve_thinking_options() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json kwargs                    = base;
    kwargs["chat_template_kwargs"] = Json{{"preserve_thinking", true}};
    const GenerationRequest kwargs_request =
        parse_chat_completion_request(kwargs, default_limits());
    failures += check(kwargs_request.preserve_thinking == true,
                      "chat_template_kwargs preserve_thinking parsed");
    failures += check(translate(kwargs_request).options.preserve_thinking,
                      "resolved preserve_thinking reached PromptInput");

    Json alias                 = base;
    alias["preserve_thinking"] = false;
    failures +=
        check(parse_chat_completion_request(alias, default_limits()).preserve_thinking == false,
              "top-level preserve_thinking alias parsed");

    Json same                 = kwargs;
    same["preserve_thinking"] = true;
    failures +=
        check(parse_chat_completion_request(same, default_limits()).preserve_thinking == true,
              "matching preserve_thinking values rejected");

    Json nulls                    = base;
    nulls["preserve_thinking"]    = nullptr;
    nulls["chat_template_kwargs"] = Json{{"preserve_thinking", nullptr}, {"future", nullptr}};
    failures +=
        check(!parse_chat_completion_request(nulls, default_limits()).preserve_thinking.has_value(),
              "null preserve_thinking did not remain omitted");

    Json conflict                 = kwargs;
    conflict["preserve_thinking"] = false;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(conflict, default_limits()); }),
              "conflicting preserve_thinking values accepted");

    Json bad_kwargs                    = base;
    bad_kwargs["chat_template_kwargs"] = true;
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(bad_kwargs, default_limits()); }),
        "non-object chat_template_kwargs accepted");
    Json bad_value                    = base;
    bad_value["chat_template_kwargs"] = Json{{"preserve_thinking", "yes"}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_value, default_limits()); }),
              "non-boolean preserve_thinking accepted");
    Json unknown                    = base;
    unknown["chat_template_kwargs"] = Json{{"preserve_thinking", true}, {"foo", 1}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown non-null chat template option accepted");
    return failures;
}

int test_reasoning_effort() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;

    Json low                            = base;
    low["reasoning_effort"]             = "low";
    const GenerationRequest low_request = parse_chat_completion_request(low, default_limits());
    failures += check(low_request.reasoning_effort == RequestedReasoningEffort::Low,
                      "Chat Completions reasoning_effort was not parsed");
    const starlight::PromptInput low_prompt = translate(low_request);
    failures += check(low_prompt.options.enable_thinking &&
                          low_prompt.options.reasoning_effort == starlight::ReasoningEffort::Low,
                      "Chat Completions low effort did not reach PromptInput");

    Json none                = base;
    none["reasoning_effort"] = "none";
    const starlight::PromptInput none_prompt =
        translate(parse_chat_completion_request(none, default_limits()));
    failures += check(!none_prompt.options.enable_thinking && !none_prompt.options.reasoning_effort,
                      "Chat Completions none effort did not disable thinking");

    for (const auto& [wire, expected] :
         std::array<std::pair<const char*, RequestedReasoningEffort>, 6>{
             {{"minimal", RequestedReasoningEffort::Minimal},
              {"medium", RequestedReasoningEffort::Medium},
              {"high", RequestedReasoningEffort::High},
              {"xhigh", RequestedReasoningEffort::XHigh},
              {"max", RequestedReasoningEffort::Max},
              {"none", RequestedReasoningEffort::None}}}) {
        Json body                = base;
        body["reasoning_effort"] = wire;
        failures += check(parse_chat_completion_request(body, default_limits()).reasoning_effort ==
                              expected,
                          std::string("Chat Completions did not accept protocol effort ") + wire);
    }

    Json high                            = base;
    high["reasoning_effort"]             = "high";
    const GenerationRequest high_request = parse_chat_completion_request(high, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(high_request, default_server(),
                                                         effort_capabilities());
                      }) == "reasoning_effort_not_supported",
                      "protocol-valid high effort was not rejected by template capability");

    starlight::PromptCapabilities toggle_capabilities;
    toggle_capabilities.enable_thinking = true;
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(low_request, default_server(),
                                                         toggle_capabilities);
                      }) == "reasoning_effort_not_supported",
                      "reasoning effort was accepted without template support");

    Json conflict               = low;
    conflict["enable_thinking"] = false;
    const GenerationRequest conflicting_request =
        parse_chat_completion_request(conflict, default_limits());
    failures += check(api_code([&] {
                          (void)resolve_prompt_semantics(conflicting_request, default_server(),
                                                         effort_capabilities());
                      }) == "conflicting_template_option",
                      "conflicting enable_thinking and reasoning_effort were accepted");

    Json invalid                = base;
    invalid["reasoning_effort"] = "ultra";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "unknown Chat Completions reasoning effort was accepted");
    invalid["reasoning_effort"] = 1;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(invalid, default_limits()); }),
              "non-string Chat Completions reasoning effort was accepted");
    return failures;
}

int test_keep_reasoning_instructions() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
    };
    int failures = 0;
    const auto resolve_raw = [](const Json& body, const ServeOptions& server, const starlight::PromptCapabilities& capabilities) {
        return resolve_prompt_semantics(parse_chat_completion_request(body, default_limits()), server, capabilities);
    };
    struct Resolved {
        bool ok = false;
        ResolvedPromptSemantics semantics;
    };
    const auto resolve = [&](const Json& body, const ServeOptions& server, const starlight::PromptCapabilities& capabilities) {
        Resolved result;
        try {
            result.semantics = resolve_raw(body, server, capabilities);
            result.ok        = true;
        } catch (const ApiException&) {}
        return result;
    };

    Json keep                           = base;
    keep["enable_thinking"]             = false;
    keep["reasoning_effort"]            = "xhigh";
    keep["keep_reasoning_instructions"] = true;
    const GenerationRequest keep_request = parse_chat_completion_request(keep, default_limits());
    failures += check(keep_request.keep_reasoning_instructions == std::optional<bool>(true), "keep_reasoning_instructions was not parsed");
    Json nulled                           = keep;
    nulled["keep_reasoning_instructions"] = nullptr;
    failures += check(!parse_chat_completion_request(nulled, default_limits()).keep_reasoning_instructions.has_value(),
                      "null keep_reasoning_instructions did not remain omitted");
    Json bad                           = keep;
    bad["keep_reasoning_instructions"] = "yes";
    failures += check(throws_api([&] { (void)parse_chat_completion_request(bad, default_limits()); }), "non-boolean keep_reasoning_instructions accepted");

    const Resolved named = resolve(keep, default_server(), effort_capabilities());
    failures += check(named.ok && !named.semantics.enable_thinking && named.semantics.reasoning_effort == starlight::ReasoningEffort::XHigh,
                      "keep_reasoning_instructions with thinking off and xhigh named did not resolve to thinking off with xhigh");
    bool translated = false;
    starlight::PromptInput prompt;
    try {
        prompt     = translate(keep_request);
        translated = true;
    } catch (const ApiException&) {}
    failures += check(translated && !prompt.options.enable_thinking && prompt.options.reasoning_effort == starlight::ReasoningEffort::XHigh,
                      "keep_reasoning_instructions with thinking off and xhigh named did not reach PromptInput");
    Json low_keep                  = keep;
    low_keep["reasoning_effort"]   = "low";
    const Resolved low = resolve(low_keep, default_server(), effort_capabilities());
    failures += check(low.ok && !low.semantics.enable_thinking && low.semantics.reasoning_effort == starlight::ReasoningEffort::Low,
                      "keep_reasoning_instructions with thinking off and low named did not keep low");
    Json medium_keep                = keep;
    medium_keep["reasoning_effort"] = "medium";
    const Resolved medium = resolve(medium_keep, default_server(), effort_capabilities());
    failures += check(medium.ok && !medium.semantics.enable_thinking && medium.semantics.reasoning_effort == starlight::ReasoningEffort::Medium,
                      "keep_reasoning_instructions with thinking off and medium named did not keep medium");

    Json unnamed = keep;
    unnamed.erase("reasoning_effort");
    const Resolved template_default = resolve(unnamed, default_server(), effort_capabilities());
    failures += check(template_default.ok && !template_default.semantics.enable_thinking &&
                          template_default.semantics.reasoning_effort == starlight::ReasoningEffort::XHigh,
                      "keep_reasoning_instructions with no effort named did not use the template's default");
    ServeOptions server_low = default_server();
    server_low.reasoning_effort = starlight::ReasoningEffort::Low;
    const Resolved server_default = resolve(unnamed, server_low, effort_capabilities());
    failures += check(server_default.ok && !server_default.semantics.enable_thinking &&
                          server_default.semantics.reasoning_effort == starlight::ReasoningEffort::Low,
                      "keep_reasoning_instructions with no effort named did not use the server's default effort");

    Json none_keep                = keep;
    none_keep["reasoning_effort"] = "none";
    const Resolved none = resolve(none_keep, default_server(), effort_capabilities());
    failures += check(none.ok && !none.semantics.enable_thinking && !none.semantics.reasoning_effort, "keep_reasoning_instructions with effort none kept an effort");
    starlight::PromptCapabilities toggle_capabilities;
    toggle_capabilities.enable_thinking = true;
    const Resolved toggle = resolve(unnamed, default_server(), toggle_capabilities);
    failures += check(toggle.ok && !toggle.semantics.enable_thinking && !toggle.semantics.reasoning_effort,
                      "keep_reasoning_instructions on a template without effort control changed the request");

    Json on                       = base;
    on["reasoning_effort"]        = "low";
    on["keep_reasoning_instructions"] = true;
    const Resolved on_kept = resolve(on, default_server(), effort_capabilities());
    failures += check(on_kept.ok && on_kept.semantics.enable_thinking && on_kept.semantics.reasoning_effort == starlight::ReasoningEffort::Low,
                      "keep_reasoning_instructions changed a request with thinking on");

    Json no_field = keep;
    no_field.erase("keep_reasoning_instructions");
    failures += check(api_code([&] { (void)resolve_raw(no_field, default_server(), effort_capabilities()); }) == "conflicting_template_option",
                      "without keep_reasoning_instructions, thinking off with an effort named was not refused");
    Json is_false                           = keep;
    is_false["keep_reasoning_instructions"] = false;
    failures += check(api_code([&] { (void)resolve_raw(is_false, default_server(), effort_capabilities()); }) == "conflicting_template_option",
                      "keep_reasoning_instructions false did not leave the conflict in place");
    Json none_and_thinking                           = base;
    none_and_thinking["enable_thinking"]             = true;
    none_and_thinking["reasoning_effort"]            = "none";
    none_and_thinking["keep_reasoning_instructions"] = true;
    failures += check(api_code([&] { (void)resolve_raw(none_and_thinking, default_server(), effort_capabilities()); }) == "conflicting_template_option",
                      "keep_reasoning_instructions excused effort none with thinking forced on");
    return failures;
}

int test_cache_prefix_messages() {
    const Json base = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "one"}},
                                  Json{{"role", "assistant"}, {"content", "two"}},
                                  Json{{"role", "user"}, {"content", "the note"}}})},
    };
    int failures = 0;

    failures += check(!parse_chat_completion_request(base, default_limits()).cache_prefix_messages.has_value(),
                      "a request without cache_prefix_messages got one");
    Json two                      = base;
    two["cache_prefix_messages"]  = 2;
    const GenerationRequest two_request = parse_chat_completion_request(two, default_limits());
    failures += check(two_request.cache_prefix_messages == std::optional<std::uint32_t>(2), "cache_prefix_messages 2 was not parsed");
    Json nulled                     = base;
    nulled["cache_prefix_messages"] = nullptr;
    failures += check(!parse_chat_completion_request(nulled, default_limits()).cache_prefix_messages.has_value(),
                      "null cache_prefix_messages did not remain omitted");
    Json zero                     = base;
    zero["cache_prefix_messages"] = 0;
    failures += check(parse_chat_completion_request(zero, default_limits()).cache_prefix_messages == std::optional<std::uint32_t>(0),
                      "cache_prefix_messages 0 was not parsed (it is ignored later, not refused)");
    for (const Json& bad_value : {Json("yes"), Json(-1), Json(1.5), Json(true), Json::array({2}), Json::object()}) {
        Json bad                     = base;
        bad["cache_prefix_messages"] = bad_value;
        failures += check(throws_api([&] { (void)parse_chat_completion_request(bad, default_limits()); }),
                          "cache_prefix_messages accepted " + bad_value.dump());
    }

    const auto carried = [&](int n) {
        Json body                     = base;
        body["cache_prefix_messages"] = n;
        return translate(parse_chat_completion_request(body, default_limits())).options.cache_prefix_messages;
    };
    failures += check(carried(2) == std::optional<std::uint32_t>(2), "cache_prefix_messages 2 of 3 did not reach PromptInput");
    failures += check(carried(1) == std::optional<std::uint32_t>(1), "cache_prefix_messages 1 of 3 did not reach PromptInput");
    failures += check(!carried(0).has_value(), "cache_prefix_messages 0 reached PromptInput");
    failures += check(!carried(3).has_value(), "cache_prefix_messages equal to the number of messages reached PromptInput (nothing follows: there is no note)");
    failures += check(!carried(9).has_value(), "cache_prefix_messages beyond the number of messages reached PromptInput");
    failures += check(!translate(parse_chat_completion_request(base, default_limits())).options.cache_prefix_messages.has_value(),
                      "a request without the field reached PromptInput with one");

    const starlight::PromptInput plain = translate(parse_chat_completion_request(base, default_limits()));
    const starlight::PromptInput with  = translate(two_request);
    failures += check(plain.messages.size() == with.messages.size() && plain.options.enable_thinking == with.options.enable_thinking &&
                          plain.options.reasoning_effort == with.options.reasoning_effort && plain.options.preserve_thinking == with.options.preserve_thinking &&
                          plain.options.tool_jsons == with.options.tool_jsons,
                      "cache_prefix_messages changed the messages or the options of the prompt");
    return failures;
}

int test_parse_parts_and_flatten() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{{"role", "user"},
                           {"content", Json::array({Json{{"type", "text"}, {"text", "a"}},
                                                    Json{{"type", "text"}, {"text", "b"}}})}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages[0].content.size() == 2, "two content parts");
    const starlight::PromptInput prompt = translate(req);
    failures += check(prompt.messages.size() == 1, "flattened to one message");
    failures += check(joined_text(prompt.messages[0]) == "a\nb", "text parts joined");
    return failures;
}

int test_parse_media_in_translate() {
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array({Json{
             {"role", "user"},
             {"content",
              Json::array(
                  {Json{{"type", "image_url"},
                        {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}},
                   Json{{"type", "video_url"},
                        {"video_url", Json{{"url", "https://example.test/clip.mp4"}}}}})}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const starlight::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures += check(req.messages[0].content[0].kind == ContentKind::Image,
                      "image content kind preserved");
    failures += check(req.messages[0].content[0].source.kind ==
                          starlight::product::media_acquire::SourceKind::Data,
                      "image data URI source preserved");
    failures += check(prompt.messages[0].parts[0].kind == starlight::MessagePartKind::Media &&
                          prompt.messages[0].parts[0].media.kind == starlight::MediaKind::Image,
                      "image translated to structured chat part");
    failures += check(req.messages[0].content[1].kind == ContentKind::Video,
                      "video content kind preserved");
    failures += check(req.messages[0].content[1].source.kind ==
                          starlight::product::media_acquire::SourceKind::Url,
                      "video URL source preserved");
    failures += check(prompt.messages[0].parts[1].kind == starlight::MessagePartKind::Media &&
                          prompt.messages[0].parts[1].media.kind == starlight::MediaKind::Video,
                      "video translated to structured chat part");
    return failures;
}

int test_instruction_roles_preserved() {
    const Json body = {
        {"model", "m"},
        {"messages", Json::array({Json{{"role", "developer"}, {"content", "be terse"}},
                                  Json{{"role", "user"}, {"content", "hi"}},
                                  Json{{"role", "system"}, {"content", "new context"}}})}};
    const GenerationRequest req      = parse_chat_completion_request(body, default_limits());
    const starlight::PromptInput prompt = translate(req);
    int failures                     = 0;
    failures +=
        check(req.messages.size() == 3 && req.messages[0].role == starlight::ChatRole::Developer &&
                  req.messages[1].role == starlight::ChatRole::User &&
                  req.messages[2].role == starlight::ChatRole::System,
              "schema did not preserve ordered developer/system roles");
    failures += check(prompt.messages.size() == 3 &&
                          prompt.messages[0].role == starlight::ChatRole::Developer &&
                          prompt.messages[1].role == starlight::ChatRole::User &&
                          prompt.messages[2].role == starlight::ChatRole::System,
                      "translation changed roles before target-specific lowering");
    return failures;
}

int test_reject_unsupported() {
    int failures    = 0;
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};

    Json n2 = base;
    n2["n"] = 2;
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(n2, default_limits()); }),
              "n>1 rejected");

    Json custom_tool = base;
    custom_tool["tools"] =
        Json::array({Json{{"type", "custom"}, {"custom", Json{{"name", "search"}}}}});
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(custom_tool, default_limits()); }),
        "custom tools rejected");

    Json functions         = base;
    functions["functions"] = Json::array({Json::object()});
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(functions, default_limits()); }),
              "deprecated functions rejected");

    Json function_call             = base;
    function_call["function_call"] = "auto";
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_call, default_limits()); }),
        "deprecated function_call rejected");

    Json rf               = base;
    rf["response_format"] = Json{{"type", "json_object"}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(rf, default_limits()); }),
              "json response_format rejected");

    Json rf_text               = base;
    rf_text["response_format"] = Json{{"type", "text"}};
    bool text_ok               = true;
    try {
        (void)parse_chat_completion_request(rf_text, default_limits());
    } catch (...) { text_ok = false; }
    failures += check(text_ok, "text response_format accepted");

    Json no_model = {{"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(no_model, default_limits()); }),
              "missing model rejected");

    Json function_role = {
        {"model", "m"}, {"messages", Json::array({Json{{"role", "function"}, {"content", "x"}}})}};
    failures += check(
        throws_api([&] { (void)parse_chat_completion_request(function_role, default_limits()); }),
        "function role rejected");
    return failures;
}

int test_parse_function_tools_and_choices() {
    int failures = 0;
    const Json tool =
        Json{{"type", "function"},
             {"function",
              Json{{"name", "get_weather"},
                   {"description", "Fetch weather"},
                   {"parameters", Json{{"type", "object"},
                                       {"properties", Json{{"city", Json{{"type", "string"}}}}},
                                       {"required", Json::array({"city"})}}},
                   {"strict", true}}}};
    const Json base = {{"model", "m"},
                       {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                       {"tools", Json::array({tool})}};

    GenerationRequest req = parse_chat_completion_request(base, default_limits());
    failures += check(req.tools.size() == 1, "one tool parsed");
    failures += check(req.tools[0].name == "get_weather", "tool name parsed");
    failures += check(req.tools[0].description == "Fetch weather", "tool description parsed");
    failures += check(req.tools[0].strict, "tool strict metadata parsed");
    failures += check(Json::parse(req.tools[0].parameters_json).at("required").at(0) == "city",
                      "tool parameters carried");
    failures += check(Json::parse(req.tools[0].definition_json).at("type") == "function",
                      "tool definition json carried");
    failures += check(req.tool_choice.mode == ToolChoiceMode::Auto, "default tool choice is auto");
    failures += check(req.uses_tools(), "tools enabled by default");
    failures += check(to_request_options(req, default_server()).output.preserve_special_tokens,
                      "active tools preserve special tokens in Engine output");

    Json none           = base;
    none["tool_choice"] = "none";
    req                 = parse_chat_completion_request(none, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::None, "tool_choice none parsed");
    failures += check(!req.uses_tools(), "tool_choice none disables tools");
    failures += check(!to_request_options(req, default_server()).output.preserve_special_tokens,
                      "disabled tools do not preserve special tokens");

    Json required           = base;
    required["tool_choice"] = "required";
    req                     = parse_chat_completion_request(required, default_limits());
    failures +=
        check(req.tool_choice.mode == ToolChoiceMode::Required, "tool_choice required parsed");

    Json named           = base;
    named["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "get_weather"}}}};
    req                  = parse_chat_completion_request(named, default_limits());
    failures += check(req.tool_choice.mode == ToolChoiceMode::Named, "named tool_choice parsed");
    failures += check(req.tool_choice.name == "get_weather", "named tool_choice name parsed");

    Json unknown           = base;
    unknown["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}};
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(unknown, default_limits()); }),
              "unknown named tool_choice rejected");
    return failures;
}

int test_parse_tool_history_messages() {
    int failures    = 0;
    const Json body = {
        {"model", "m"},
        {"messages",
         Json::array(
             {Json{{"role", "user"}, {"content", "weather?"}},
              Json{{"role", "assistant"},
                   {"content", nullptr},
                   {"tool_calls",
                    Json::array({Json{{"id", "call_1"},
                                      {"type", "function"},
                                      {"function", Json{{"name", "get_weather"},
                                                        {"arguments", R"({"city":"Paris"})"}}}}})}},
              Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", R"({"temp":20})"}}})}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.messages.size() == 3, "tool history message count");
    failures += check(req.messages[1].tool_calls.size() == 1, "assistant tool call parsed");
    failures += check(req.messages[1].tool_calls[0].id == "call_1", "tool call id parsed");
    failures += check(req.messages[1].tool_calls[0].name == "get_weather", "tool call name parsed");
    failures += check(req.messages[1].tool_calls[0].arguments_json == R"({"city":"Paris"})",
                      "tool call arguments parsed");
    failures += check(req.messages[2].role == starlight::ChatRole::Tool, "tool role parsed");
    failures += check(req.messages[2].tool_call_id == "call_1", "tool_call_id parsed");
    failures +=
        check(req.messages[2].content.at(0).text == R"({"temp":20})", "tool content parsed");
    failures += check(to_request_options(req, default_server()).output.preserve_special_tokens,
                      "tool history preserves special tokens in Engine output");

    Json bad_args                                                     = body;
    bad_args["messages"][1]["tool_calls"][0]["function"]["arguments"] = R"(["Paris"])";
    failures +=
        check(throws_api([&] { (void)parse_chat_completion_request(bad_args, default_limits()); }),
              "non-object tool call arguments rejected");
    return failures;
}

int test_parse_stop_and_max_tokens() {
    int failures          = 0;
    Json body             = {{"model", "m"},
                             {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                             {"stop", Json::array({"</s>", "STOP"})},
                             {"max_completion_tokens", 42}};
    GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.stop_strings.size() == 2, "two stop strings");
    failures += check(req.stop_strings[0] == "</s>", "stop string 0");
    failures += check(req.max_tokens == 42 && req.max_tokens_set, "max_completion_tokens alias");
    const starlight::RequestOptions options = to_request_options(req, default_server());
    failures += check(options.execution.requested_output_tokens == 42,
                      "max_completion_tokens reaches Engine options");
    failures += check(options.stop.strings.size() == 2 && options.stop.strings[0].text == "</s>" &&
                          options.stop.strings[1].text == "STOP",
                      "stop strings reach Engine options");

    Json single = {{"model", "m"},
                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                   {"stop", "END"}};
    req         = parse_chat_completion_request(single, default_limits());
    failures +=
        check(req.stop_strings.size() == 1 && req.stop_strings[0] == "END", "single stop string");
    return failures;
}

int test_parse_sampling_carried() {
    int failures                = 0;
    const Json body             = {{"model", "m"},
                                   {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
                                   {"temperature", 0.7},
                                   {"top_p", 0.9},
                                   {"seed", 123},
                                   {"logit_bias", Json{{"5", -1.5}}}};
    const GenerationRequest req = parse_chat_completion_request(body, default_limits());
    failures += check(req.sampling.temperature.has_value() && *req.sampling.temperature == 0.7,
                      "temperature carried");
    failures +=
        check(req.sampling.top_p.has_value() && *req.sampling.top_p == 0.9, "top_p carried");
    failures += check(req.sampling.seed.has_value() && *req.sampling.seed == 123u, "seed carried");
    failures +=
        check(req.sampling.logit_bias.count(5) == 1 && req.sampling.logit_bias.at(5) == -1.5,
              "logit_bias carried");
    const starlight::RequestOptions options = to_request_options(req, default_server());
    failures += check(options.execution.sampling.temperature == 0.7F,
                      "temperature reaches Engine overrides");
    failures += check(options.execution.sampling.top_p == 0.9F, "top_p reaches Engine overrides");
    failures += check(options.execution.sampling.seed == 123u, "seed reaches Engine overrides");
    failures +=
        check(!options.execution.sampling.top_k && !options.execution.sampling.presence_penalty,
              "omitted request fields unexpectedly replaced model defaults");
    return failures;
}

int test_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{10, 3};
    const Json j = Json::parse(
        make_chat_completion_response("id-1", "m", 111, "hello world", "", "stop", usage));
    failures += check(j.at("object") == "chat.completion", "response object");
    failures += check(j.at("id") == "id-1", "response id");
    failures +=
        check(j.at("choices").at(0).at("message").at("role") == "assistant", "assistant role");
    failures += check(j.at("choices").at(0).at("message").at("content") == "hello world",
                      "response content");
    failures += check(!j.at("choices").at(0).at("message").contains("reasoning_content"),
                      "no reasoning_content when reasoning empty");
    failures +=
        check(j.at("choices").at(0).at("finish_reason") == "stop", "response finish_reason");
    failures += check(j.at("usage").at("prompt_tokens") == 10, "usage prompt_tokens");
    failures += check(j.at("usage").at("completion_tokens") == 3, "usage completion_tokens");
    failures += check(j.at("usage").at("total_tokens") == 13, "usage total_tokens");
    failures += check(j.at("usage").contains("prompt_tokens_details") &&
                          j.at("usage").at("prompt_tokens_details").at("cached_tokens") == 0,
                      "usage prompt_tokens_details.cached_tokens present and 0 by default");
    {
        const CompletionUsage hit{12, 3, 9};
        const Json jh = Json::parse(
            make_chat_completion_response("id-h", "m", 111, "hello", "", "stop", hit));
        failures += check(jh.at("usage").at("prompt_tokens") == 12 &&
                              jh.at("usage").at("total_tokens") == 15 &&
                              jh.at("usage").at("prompt_tokens_details").at("cached_tokens") == 9,
                          "usage prompt_tokens_details.cached_tokens carries the restored prefix");
        const std::vector<ToolCall> calls = {ToolCall{"call_x", "f", R"({})"}};
        const Json jt = Json::parse(make_chat_completion_tool_response("id-t", "m", 111, "", "", calls, hit));
        failures += check(jt.at("usage").at("prompt_tokens_details").at("cached_tokens") == 9,
                          "tool-call response carries cached_tokens");
    }

    const Json jr = Json::parse(make_chat_completion_response("id-2", "m", 111, "the answer",
                                                              "let me think", "stop", usage));
    failures += check(jr.at("choices").at(0).at("message").at("content") == "the answer",
                      "reasoning response content is answer only");
    failures +=
        check(jr.at("choices").at(0).at("message").at("reasoning_content") == "let me think",
              "reasoning_content carried");
    return failures;
}

int test_tool_response_serialization() {
    int failures = 0;
    const CompletionUsage usage{12, 6};
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json j = Json::parse(
        make_chat_completion_tool_response("id-tool", "m", 222, "", "need weather", calls, usage));

    failures += check(j.at("object") == "chat.completion", "tool response object");
    const Json& choice = j.at("choices").at(0);
    failures += check(choice.at("finish_reason") == "tool_calls", "tool finish reason");
    const Json& message = choice.at("message");
    failures += check(message.at("role") == "assistant", "tool message role");
    failures += check(message.at("content").is_null(), "empty tool content is null");
    failures += check(message.at("reasoning_content") == "need weather", "tool reasoning carried");
    const Json& call = message.at("tool_calls").at(0);
    failures += check(call.at("id") == "call_abc", "tool call id");
    failures += check(call.at("type") == "function", "tool call type");
    failures += check(call.at("function").at("name") == "get_weather", "tool function name");
    failures += check(call.at("function").at("arguments") == R"({"city":"Paris"})",
                      "tool function arguments");
    failures += check(j.at("usage").at("total_tokens") == 18, "tool usage total");

    const Json with_content = Json::parse(make_chat_completion_tool_response(
        "id-tool-2", "m", 223, "Calling weather.", "", calls, usage));
    failures +=
        check(with_content.at("choices").at(0).at("message").at("content") == "Calling weather.",
              "tool content prefix carried");
    return failures;
}

int test_chunk_serialization() {
    int failures    = 0;
    const Json role = parse_sse(make_chat_chunk_role("id", "m", 1, false));
    failures += check(role.at("object") == "chat.completion.chunk", "chunk object");
    failures += check(role.at("choices").at(0).at("delta").at("role") == "assistant", "role delta");
    failures += check(!role.contains("usage"), "no usage key when include_usage=false");

    const Json content = parse_sse(make_chat_chunk_content("id", "m", 1, "tok", false));
    failures +=
        check(content.at("choices").at(0).at("delta").at("content") == "tok", "content delta");

    const Json reasoning = parse_sse(make_chat_chunk_reasoning("id", "m", 1, "why", false));
    failures += check(reasoning.at("choices").at(0).at("delta").at("reasoning_content") == "why",
                      "reasoning delta");
    failures += check(!reasoning.at("choices").at(0).at("delta").contains("content"),
                      "reasoning delta has no content key");

    const Json role_usage = parse_sse(make_chat_chunk_role("id", "m", 1, true));
    failures += check(role_usage.contains("usage") && role_usage.at("usage").is_null(),
                      "role usage null when include_usage=true");
    const Json content_usage = parse_sse(make_chat_chunk_content("id", "m", 1, "x", true));
    failures += check(content_usage.contains("usage") && content_usage.at("usage").is_null(),
                      "content usage null when include_usage=true");

    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "length", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "length",
                      "final finish_reason");
    failures += check(final_chunk.at("choices").at(0).at("delta").empty(), "final delta empty");
    failures += check(final_chunk.contains("usage") && final_chunk.at("usage").is_null(),
                      "final usage null (stats live on dedicated chunk)");

    const Json final_no_usage = parse_sse(make_chat_chunk_final("id", "m", 1, "stop", false));
    failures += check(!final_no_usage.contains("usage"), "no usage key when include_usage=false");

    const CompletionUsage usage{2, 5};
    const Json usage_chunk = parse_sse(make_chat_chunk_usage("id", "m", 1, usage));
    failures += check(usage_chunk.at("choices").is_array() && usage_chunk.at("choices").empty(),
                      "usage chunk has empty choices");
    failures +=
        check(usage_chunk.at("usage").at("prompt_tokens") == 2, "usage chunk prompt_tokens");
    failures += check(usage_chunk.at("usage").at("total_tokens") == 7, "usage chunk total");
    failures += check(usage_chunk.at("usage").at("prompt_tokens_details").at("cached_tokens") == 0,
                      "usage chunk cached_tokens defaults to 0");
    {
        const CompletionUsage hit{20, 5, 16};
        const Json uc = parse_sse(make_chat_chunk_usage("id", "m", 1, hit));
        failures += check(uc.at("usage").at("prompt_tokens_details").at("cached_tokens") == 16,
                          "usage chunk carries cached_tokens");
    }

    failures += check(sse_done() == "data: [DONE]\n\n", "done sentinel");
    return failures;
}

int test_tool_chunk_serialization() {
    int failures                      = 0;
    const std::vector<ToolCall> calls = {
        ToolCall{"call_abc", "get_weather", R"({"city":"Paris"})"}};
    const Json chunk = parse_sse(make_chat_chunk_tool_calls("id", "m", 1, calls, true));
    failures += check(chunk.at("object") == "chat.completion.chunk", "tool chunk object");
    const Json& delta = chunk.at("choices").at(0).at("delta");
    const Json& call  = delta.at("tool_calls").at(0);
    failures += check(call.at("index") == 0, "tool chunk index");
    failures += check(call.at("id") == "call_abc", "tool chunk id");
    failures += check(call.at("type") == "function", "tool chunk type");
    failures += check(call.at("function").at("name") == "get_weather", "tool chunk name");
    failures +=
        check(call.at("function").at("arguments") == R"({"city":"Paris"})", "tool chunk arguments");
    failures +=
        check(chunk.contains("usage") && chunk.at("usage").is_null(), "tool chunk usage null");

    const Json final_chunk = parse_sse(make_chat_chunk_final("id", "m", 1, "tool_calls", true));
    failures += check(final_chunk.at("choices").at(0).at("finish_reason") == "tool_calls",
                      "tool final finish reason");
    return failures;
}

int test_models_and_error() {
    int failures    = 0;
    const Json list = Json::parse(make_models_list("qwen3.6-27b", 1));
    failures += check(list.at("object") == "list", "models list object");
    failures += check(list.at("data").at(0).at("id") == "qwen3.6-27b", "models list id");
    failures += check(list.at("data").at(0).at("object") == "model", "models list entry object");
    failures += check(list.at("data").at(0).at("owned_by") == "starlight", "models list owner");

    const Json one = Json::parse(make_model_object("qwen3.6-27b", 1));
    failures += check(one.at("id") == "qwen3.6-27b" && one.at("object") == "model", "model object");
    failures += check(one.at("owned_by") == "starlight", "model owner");

    ApiError error;
    error.status   = 400;
    error.type     = "invalid_request_error";
    error.message  = "bad";
    error.param    = "messages";
    const Json err = Json::parse(make_error_body(error));
    failures += check(err.at("error").at("message") == "bad", "error message");
    failures += check(err.at("error").at("type") == "invalid_request_error", "error type");
    failures += check(err.at("error").at("param") == "messages", "error param");
    failures += check(err.at("error").at("code").is_null(), "error code null when empty");
    return failures;
}

int test_finish_reason_wire() {
    int failures = 0;
    failures += check(std::string(finish_reason_wire(starlight::FinishReason::StopToken)) == "stop",
                      "stop token wire");
    failures +=
        check(std::string(finish_reason_wire(starlight::FinishReason::OutputLimit)) == "length",
              "output limit wire");
    failures += check(std::string(finish_reason_wire(starlight::FinishReason::Cancelled)) == "stop",
                      "cancelled maps to stop");
    return failures;
}

}

int main() {
    int failures = 0;
    failures += test_parse_string_content();
    failures += test_preserve_thinking_options();
    failures += test_reasoning_effort();
    failures += test_keep_reasoning_instructions();
    failures += test_cache_prefix_messages();
    failures += test_parse_parts_and_flatten();
    failures += test_instruction_roles_preserved();
    failures += test_parse_media_in_translate();
    failures += test_reject_unsupported();
    failures += test_parse_function_tools_and_choices();
    failures += test_parse_tool_history_messages();
    failures += test_parse_stop_and_max_tokens();
    failures += test_parse_sampling_carried();
    failures += test_response_serialization();
    failures += test_tool_response_serialization();
    failures += test_chunk_serialization();
    failures += test_tool_chunk_serialization();
    failures += test_models_and_error();
    failures += test_finish_reason_wire();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
