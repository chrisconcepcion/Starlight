#include "serve/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace {

using Json = nlohmann::json;
using namespace starlight::serve;

const std::string TCO = std::string("<") + "tool_call>";
const std::string TCC = std::string("</") + "tool_call" + ">";
const std::string FNO = std::string("<") + "function=";
const std::string FNC = std::string("</") + "function" + ">";
const std::string PTO = std::string("<") + "parameter=";
const std::string PTC = std::string("</") + "parameter" + ">";

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

std::string one(const std::string& name, const std::string& params) {
    return TCO + "\n" + FNO + name + ">\n" + params + FNC + "\n" + TCC;
}
std::string param(const std::string& key, const std::string& value) {
    return PTO + key + ">\n" + value + "\n" + PTC;
}

bool id_shape_ok(const std::string& id) {
    if (id.rfind("call_", 0) != 0 || id.size() != 21) { return false; }
    for (std::size_t i = 5; i < id.size(); ++i) {
        const char c = id[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) { return false; }
    }
    return true;
}

int f01_no_marker() {
    const ParsedToolCallOutput r = parse_qwen_tool_call_output("just text", 64);
    int failures = 0;
    failures += check(!r.is_tool_call_response, "F01 not tool response");
    failures += check(r.content == "just text", "F01 content verbatim");
    failures += check(r.tool_calls.empty(), "F01 no calls");
    return failures;
}

int f02_basic_prefix() {
    const std::string text = "Calling weather.\n" + one("get_weather", param("city", "Paris") + "\n" + param("days", "2"));
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response, "F02 tool response");
    failures += check(r.content == "Calling weather.", "F02 prefix rtrim");
    failures += check(r.tool_calls.size() == 1, "F02 one call");
    failures += check(r.tool_calls[0].name == "get_weather", "F02 name");
    failures += check(r.tool_calls[0].arguments_json == "{\"city\":\"Paris\",\"days\":2}", "F02 args bytes");
    failures += check(id_shape_ok(r.tool_calls[0].id), "F02 id shape call_%016llx");
    return failures;
}

int f03_multi_call_sniff() {
    const std::string text = one("first", param("p", "{\"ok\":true,\"items\":[1,2]}")) + "\n" +
                             one("second", param("v", "plain text"));
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response && r.tool_calls.size() == 2, "F03 two calls");
    failures += check(r.tool_calls[0].arguments_json == "{\"p\":{\"items\":[1,2],\"ok\":true}}",
                      "F03 object decode + key sort (nlohmann std::map order)");
    failures += check(r.tool_calls[1].arguments_json == "{\"v\":\"plain text\"}", "F03 plain string stays");
    return failures;
}

int f04_sniff_matrix() {
    const std::string text = one("f", param("a", "2") + "\n" + param("b", "true") + "\n" +
                                    param("c", "{\"a\":[1,2]}") + "\n" + param("d", "plain text") + "\n" +
                                    param("e", "null") + "\n" + param("f", "1.5") + "\n" +
                                    param("g", "[1,\"x\"]") + "\n" + param("h", "\"quoted\"") + "\n" +
                                    param("i", "\t2\t"));
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response, "F04 tool response");
    failures += check(r.tool_calls[0].arguments_json ==
                          "{\"a\":2,\"b\":true,\"c\":{\"a\":[1,2]},\"d\":\"plain text\",\"e\":null,"
                          "\"f\":1.5,\"g\":[1,\"x\"],\"h\":\"quoted\",\"i\":2}",
                      "F04 full sniff matrix");
    return failures;
}

int f05_invalid_json_stays_string() {
    const std::string text = one("f", param("a", "not json {") + "\n" + param("b", "True") + "\n" +
                                    param("c", "0x10"));
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response, "F05 tool response");
    failures += check(r.tool_calls[0].arguments_json ==
                          "{\"a\":\"not json {\",\"b\":\"True\",\"c\":\"0x10\"}",
                      "F05 Python True/0x10/garbage kept as strings (no coercion)");
    return failures;
}

int f06_empty_param() {
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(one("f", PTO + "a>" + PTC), 64);
    int failures = 0;
    failures += check(r.is_tool_call_response, "F06 tool response");
    failures += check(r.tool_calls[0].arguments_json == "{\"a\":\"\"}", "F06 empty value -> \"\"");
    return failures;
}

int f07_malformed_verbatim() {
    const std::string text = TCO + "\n" + FNO + "get_weather>\n";
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0
;
    failures += check(!r.is_tool_call_response && r.content == text, "F07 unclosed verbatim");
    return failures;
}

int f08_partial_param() {
    const std::string text = one("f", PTO + "a>\n1\n");
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(!r.is_tool_call_response && r.content == text, "F08 partial param verbatim");
    return failures;
}

int f09_suffix_fallback() {
    const std::string text = one("get_weather", param("city", "Paris")) + "\nextra answer";
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(!r.is_tool_call_response && r.content == text, "F09 suffix all-or-nothing");
    return failures;
}

int f10_ws_only_suffix() {
    const std::string text = one("get_weather", param("city", "Paris")) + "\n   \n";
    const ParsedToolCallOutput r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response && r.content.empty() && r.tool_calls.size() == 1,
                      "F10 ws-only suffix parses, content empty");
    return failures;
}

int f11_name_limits() {
    const std::string name128(128, 'a');
    int failures = 0;
    {
        const auto r = parse_qwen_tool_call_output(one(name128, ""), 128);
        failures += check(r.is_tool_call_response && r.tool_calls[0].name == name128 &&
                              r.tool_calls[0].arguments_json == "{}",
                          "F11 128-char name accepted at max=128, empty args {}");
    }
    {
        const auto r = parse_qwen_tool_call_output(one(name128, ""), 64);
        failures += check(!r.is_tool_call_response, "F11 128-char name rejected at max=64");
    }
    {
        const auto r = parse_qwen_tool_call_output(one(std::string(129, 'a'), ""), 128);
        failures += check(!r.is_tool_call_response, "F11 129-char name rejected at max=128");
    }
    return failures;
}

int f12_nested_markers_first_occurrence() {
    int failures = 0;
    {
        const std::string text =
            one("edit", param("code", "auto x = \"" + FNO + "inner>" + PTO + "v>q" + PTC + FNC + "\";"));
        const auto r = parse_qwen_tool_call_output(text, 64);
        failures += check(!r.is_tool_call_response && r.content == text,
                          "F12a balanced-nested-in-value -> verbatim text (first-close truncation)");
    }
    {
        const std::string text = one("f", PTO + "a>\n" + PTO + "b>v\n" + PTC);
        const auto r = parse_qwen_tool_call_output(text, 64);
        const std::string expected_args = std::string("{\"a\":\"") + PTO + "b>v\"}";
        failures += check(r.is_tool_call_response && r.tool_calls.size() == 1 &&
                              r.tool_calls[0].arguments_json == expected_args,
                          "F12b unbalanced-open-in-value -> marker text absorbed as value");
    }
    {
        const std::string text = one("f", PTO + "a>\nx\n" + PTC + "\n" + PTC);
        const auto r = parse_qwen_tool_call_output(text, 64);
        failures += check(!r.is_tool_call_response && r.content == text,
                          "F12c unbalanced-close-in-value -> verbatim text");
    }
    {
        const std::string text = one("outer", param("a", "\n" + one("inner", param("b", "1")) + "\n"));
        const auto r = parse_qwen_tool_call_output(text, 64);
        failures += check(!r.is_tool_call_response && r.content == text,
                          "F12d whole-toolcall-in-value -> verbatim text");
    }
    {
        const std::string text = one("f", param("a", "1")) + FNC;
        const auto r = parse_qwen_tool_call_output(text, 64);
        failures += check(!r.is_tool_call_response && r.content == text,
                          "F12e dup-close-function -> verbatim text (strict, no tolerant mode)");
    }
    return failures;
}

int f13_crlf() {
    const std::string text = TCO + "\r\n" + FNO + "f>\r\n" + PTO + "a>\r\nParis\r\n" + PTC + "\r\n" +
                             FNC + "\r\n" + TCC;
    const auto r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response, "F13 CRLF-framed call parses");
    failures += check(r.tool_calls[0].arguments_json == "{\"a\":\"Paris\"}",
                      "F13 CRLF framing trimmed as whitespace (no dedicated CRLF strip)");
    return failures;
}

int f14_interior_spaces() {
    const auto r = parse_qwen_tool_call_output(one("f", param("a", " Paris ")), 64);
    int failures = 0;
    failures += check(r.is_tool_call_response && r.tool_calls[0].arguments_json == "{\"a\":\"Paris\"}",
                      "F14 leading+trailing spaces trimmed");
    const auto r2 = parse_qwen_tool_call_output(one("f", param("a", "  {\"x\":1}\n\n")), 64);
    failures += check(r2.is_tool_call_response &&
                          r2.tool_calls[0].arguments_json == "{\"a\":{\"x\":1}}",
                      "F14 brace-led value with interior newlines decodes as object (trim-then-sniff)");
    return failures;
}

int f15_id_synthesis() {
    const std::string text = one("f", param("_id", "call_c0ffee123456789a") + "\n" + param("a", "1"));
    const auto r = parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(r.is_tool_call_response && r.tool_calls.size() == 1, "F15 parses");
    failures += check(r.tool_calls[0].id != "call_c0ffee123456789a",
                      "F15 model-emitted _id argument must not become wire id");
    failures += check(id_shape_ok(r.tool_calls[0].id), "F15 wire id is synthesized call_%016llx");
    failures += check(r.tool_calls[0].arguments_json == "{\"_id\":\"call_c0ffee123456789a\",\"a\":1}",
                      "F15 model id survives verbatim as an argument");
    const auto a = parse_qwen_tool_call_output(one("f", param("a", "1")), 64);
    const auto b = parse_qwen_tool_call_output(one("f", param("a", "1")), 64);
    failures += check(a.tool_calls[0].id != b.tool_calls[0].id,
                      "F15 ids differ per synthesis (random, not counter)");
    return failures;
}

int f16_stream_filter() {
    int failures = 0;
    {
        const std::string text = "Calling weather.  \n" + one("get_weather", param("city", "Paris"));
        ToolCallStreamFilter f;
        std::string vis;
        for (std::size_t i = 0; i < text.size(); ++i) {
            vis += f.feed(std::string_view(text).substr(i, 1));
        }
        const std::string tail = f.finish(true);
        failures += check(vis == "Calling weather." && tail.empty(),
                          "F16a valid: prefix visible, tool region discarded at finish");
        failures += check(f.emitted_bytes() == vis.size(), "F16a emitted_bytes accounting");
    }
    {
        const std::string original = "prefix  \n" + TCO + "\n" + FNO + "broken>";
        ToolCallStreamFilter f;
        std::string restored;
        for (std::size_t i = 0; i < original.size(); i += 10) {
            restored += f.feed(std::string_view(original).substr(i, 10));
        }
        restored += f.finish(false);
        failures += check(restored == original, "F16b malformed -> verbatim restore");
    }
    {
        ToolCallStreamFilter f;
        std::string s;
        s += f.feed("ordinary text  ");
        s += f.finish(false);
        failures += check(s == "ordinary text  ", "F16c trailing whitespace preserved");
        ToolCallStreamFilter g;
        std::string p;
        p += g.feed("  <too");
        p += g.feed("l_x then <tool_");
        p += g.finish(false);
        failures += check(p == "  <tool_x then <tool_", "F16d split-marker mismatch restores raw bytes");
    }
    {
        const std::string text = "what is " + TCO + "?";
        ToolCallStreamFilter f;
        std::string vis;
        vis += f.feed(text.substr(0, 12));
        vis += f.feed(text.substr(12));
        const std::string tail = f.finish(true);
        failures += check(vis == "what is" && tail.empty(),
                          "F16e marker hit trims pre-marker ws; finish(true) drops tool region");
    }
    return failures;
}

}

int main() {
    int failures = 0;
    failures += f01_no_marker();
    failures += f02_basic_prefix();
    failures += f03_multi_call_sniff();
    failures += f04_sniff_matrix();
    failures += f05_invalid_json_stays_string();
    failures += f06_empty_param();
    failures += f07_malformed_verbatim();
    failures += f08_partial_param();
    failures += f09_suffix_fallback();
    failures += f10_ws_only_suffix();
    failures += f11_name_limits();
    failures += f12_nested_markers_first_occurrence();
    failures += f13_crlf();
    failures += f14_interior_spaces();
    failures += f15_id_synthesis();
    failures += f16_stream_filter();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
