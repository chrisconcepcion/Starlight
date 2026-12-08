#include "serve/tool_call_parser.h"
#include "targets/qwen3_6/impl/frontend/tool_call_parser.h"

#include <iostream>
#include <regex>
#include <string>
#include <vector>

namespace {

namespace sv = starlight::serve;
namespace fi = starlight::targets::qwen3_6::frontend_internal;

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

struct Row {
    std::string tag;
    std::string text;
    std::size_t max;
};

std::vector<Row> battery() {
    return {
        {"P01", "Calling weather.\n" + one("get_weather", param("city", "Paris") + "\n" + param("days", "2")), 64},
        {"P02", one("first", param("p", "{\"ok\":true,\"items\":[1,2]}")) + "\n" + one("second", param("v", "plain text")), 64},
        {"P03", TCO + "\n" + FNO + "get_weather>\n", 64},
        {"P04", one("get_weather", param("city", "Paris")) + "\nextra answer", 64},
        {"P05", one("get_weather", param("city", "Paris")) + "\n   \n", 64},
        {"P06", one(std::string(128, 'a'), ""), 128},
        {"P07", one(std::string(128, 'a'), ""), 64},
        {"P08", one(std::string(129, 'a'), ""), 128},
        {"P09", one("f", PTO + "a>" + PTC), 64},
        {"P10", one("f", param("a", "2") + "\n" + param("b", "true") + "\n" + param("c", "{\"a\":[1,2]}") + "\n" +
                                    param("d", "plain text") + "\n" + param("e", "null") + "\n" +
                                    param("f", "1.5") + "\n" + param("g", "[1,\"x\"]") + "\n" +
                                    param("h", "\"quoted\"")), 64},
        {"P11", one("f", param("a", "not json {") + "\n" + param("b", "True") + "\n" + param("c", "0x10")), 64},
        {"P12", one("edit", param("code", "auto x = \"" + FNO + "inner>" + PTO + "v>q" + PTC + FNC + "\";")), 64},
        {"P13", one("f", PTO + "a>\n" + PTO + "b>v\n" + PTC), 64},
        {"P14", one("f", PTO + "a>\nx\n" + PTC + "\n" + PTC), 64},
        {"P15", one("outer", param("a", "\n" + one("inner", param("b", "1")) + "\n")), 64},
        {"P16", one("f", param("a", "1")) + FNC, 64},
        {"P17", "just text", 64},
        {"P18", TCO + "\r\n" + FNO + "f>\r\n" + PTO + "a>\r\nParis\r\n" + PTC + "\r\n" + FNC + "\r\n" + TCC, 64},
        {"P19", one("f", PTO + " a >\n1\n" + PTC), 64},
        {"P20", one("f", param("_id", "call_c0ffee123456789a") + "\n" + param("a", "1")), 64},
    };
}

std::string wire_dump(const sv::ParsedToolCallOutput& r) {
    std::string out = std::string(r.is_tool_call_response ? "Y" : "N") + "|" + r.content;
    for (const auto& c : r.tool_calls) { out += "|" + c.name + "|" + c.arguments_json; }
    return out;
}

int test_t1_compat_parity() {
    int failures = 0;
    for (const auto& row : battery()) {
        const auto legacy = sv::parse_qwen_tool_call_output(row.text, row.max);
        const auto compat = sv::parse_qwen_tool_call_output_serve_compat(row.text, row.max);
        failures += check(wire_dump(legacy) == wire_dump(compat),
                          "(A) compat/serve byte-delta on " + row.tag);
        static const std::regex kIdRe(R"(^call_[0-9a-f]{16}$)");
        for (const auto& c : compat.tool_calls) {
            failures += check(std::regex_match(c.id, kIdRe), "(A) compat id shape on " + row.tag);
        }
    }
    return failures;
}

int test_default_scan_is_loud() {
    int failures = 0;
    static const fi::ToolArgumentTypeContracts empty;
    const auto rows = battery();
    const auto f12 = fi::parse_qwen_tool_call_output(rows[11].text, 64, empty, false);
    failures += check(f12.is_tool_call_response && f12.tool_calls.size() == 1,
                      "(B) frontend default no longer depth-matched (SILENT FLIP)");
    const auto f12e =
        fi::parse_qwen_tool_call_output(rows[11].text, 64, empty, false, fi::CloseScan::DepthMatched);
    failures += check(f12e.is_tool_call_response == f12.is_tool_call_response,
                      "(B) explicit DepthMatched != 4-arg default");
    return failures;
}

int test_p13_both_sides() {
    int failures = 0;
    static const fi::ToolArgumentTypeContracts empty;
    const auto p13 = battery()[12];
    const auto compat = sv::parse_qwen_tool_call_output_serve_compat(p13.text, 64);
    const std::string absorbed = "{\"a\":\"" + PTO + "b>v\"}";
    failures += check(compat.is_tool_call_response && compat.tool_calls.size() == 1 &&
                          compat.tool_calls[0].arguments_json == absorbed,
                      "(C) compat lost serve's absorb semantics");
    const auto fe = fi::parse_qwen_tool_call_output(p13.text, 64, empty, false);
    failures += check(!fe.is_tool_call_response && fe.content == p13.text,
                      "(C) frontend-default lost its reject semantics");
    return failures;
}

int test_adapter_ids() {
    int failures = 0;
    const auto row = battery()[19];
    const auto a = sv::parse_qwen_tool_call_output_serve_compat(row.text, 64);
    const auto b = sv::parse_qwen_tool_call_output_serve_compat(row.text, 64);
    failures += check(a.is_tool_call_response && a.tool_calls.size() == 1, "(D) P20 parses via compat");
    failures += check(a.tool_calls[0].id != "call_c0ffee123456789a",
                      "(D) model-origin id leaked to wire id");
    failures += check(a.tool_calls[0].id != b.tool_calls[0].id, "(D) ids not per-call distinct");
    failures += check(a.tool_calls[0].arguments_json.find("call_c0ffee123456789a") != std::string::npos,
                      "(D) model-origin id vanished from arguments");
    return failures;
}

}

int main() {
    int failures = 0;
    failures += test_t1_compat_parity();
    failures += test_default_scan_is_loud();
    failures += test_p13_both_sides();
    failures += test_adapter_ids();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}