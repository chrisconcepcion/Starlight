#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace starlight::flash_next::chat {

struct ToolCall {
    std::string name;
    std::vector<std::pair<std::string, std::string>> args;
};

struct Msg {
    std::string role;
    std::string content;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
};

namespace detail {
inline std::size_t ws_len_at(const std::string& s, std::size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if ((c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20)) return 1;
    auto at = [&](std::size_t k) { return i + k < s.size() ? static_cast<unsigned char>(s[i + k]) : 0u; };
    if (c == 0xc2 && (at(1) == 0x85 || at(1) == 0xa0)) return 2;
    if (c == 0xe1 && at(1) == 0x9a && at(2) == 0x80) return 3;
    if (c == 0xe2 && at(1) == 0x80 && ((at(2) >= 0x80 && at(2) <= 0x8a) || at(2) == 0xa8 || at(2) == 0xa9 || at(2) == 0xaf)) return 3;
    if (c == 0xe2 && at(1) == 0x81 && at(2) == 0x9f) return 3;
    if (c == 0xe3 && at(1) == 0x80 && at(2) == 0x80) return 3;
    return 0;
}
}

inline std::string trim(const std::string& s) {
    std::size_t b = 0;
    while (b < s.size()) {
        const std::size_t n = detail::ws_len_at(s, b);
        if (!n) break;
        b += n;
    }
    std::size_t e = s.size();
    while (e > b) {
        std::size_t st = e - 1;
        while (st > b && (static_cast<unsigned char>(s[st]) & 0xc0) == 0x80) --st;
        const std::size_t n = detail::ws_len_at(s, st);
        if (!n || st + n != e) break;
        e = st;
    }
    return s.substr(b, e - b);
}

inline std::string render(const std::vector<Msg>& msgs, const std::vector<std::string>& tools, bool thinking, const std::string& effort, bool preserve_thinking = true) {
    if (msgs.empty()) throw std::invalid_argument("No messages provided.");

    std::size_t num_sys = 0;
    std::string merged_system;
    for (std::size_t i = 0; i < msgs.size() && (msgs[i].role == "system" || msgs[i].role == "developer"); ++i) {
        const std::string c = trim(msgs[i].content);
        if (!c.empty()) merged_system += (merged_system.empty() ? "" : "\n") + c;
        ++num_sys;
    }

    std::string reasoning_instructions;
    if (thinking) {
        std::string resolved = effort.empty() ? "xhigh" : effort;
        if (resolved == "high") resolved = "xhigh";
        if (resolved != "xhigh" && resolved != "medium" && resolved != "low")
            throw std::invalid_argument("Unexpected reasoning effort " + effort + ". Supported types are xhigh (default), medium, and low.");
        if (resolved == "xhigh")
            reasoning_instructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
        else if (resolved == "low")
            reasoning_instructions = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    }

    std::string out;
    if (!tools.empty()) {
        out += "<|im_start|>system\n";
        if (!reasoning_instructions.empty()) out += reasoning_instructions + "\n\n";
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const std::string& t : tools) out += "\n" + t;
        out += "\n</tools>";
        out += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
        if (!merged_system.empty()) out += "\n\n" + merged_system;
        out += "<|im_end|>\n";
    } else if (!merged_system.empty()) out += "<|im_start|>system\n" + (reasoning_instructions.empty() ? std::string() : reasoning_instructions + "\n\n") + merged_system + "<|im_end|>\n";
    else if (!reasoning_instructions.empty()) out += "<|im_start|>system\n" + reasoning_instructions + "<|im_end|>\n";

    std::size_t last_query = msgs.size() - 1;
    for (std::size_t k = msgs.size(); k-- > 0;) {
        if (msgs[k].role != "user") continue;
        const std::string c = trim(msgs[k].content);
        const bool tool_resp = c.rfind("<tool_response>", 0) == 0 && c.size() >= 16 && c.compare(c.size() - 16, 16, "</tool_response>") == 0;
        if (!tool_resp) {
            last_query = k;
            break;
        }
    }

    for (std::size_t i = num_sys; i < msgs.size(); ++i) {
        const Msg& m = msgs[i];
        const std::string content = trim(m.content);
        if (m.role == "system" || m.role == "developer") throw std::invalid_argument("System message must be at the beginning.");
        if (m.role == "user") {
            out += "<|im_start|>user\n" + content + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            if (preserve_thinking || i > last_query) out += "<|im_start|>assistant\n<think>\n" + trim(m.reasoning) + "\n</think>\n\n" + content;
            else out += "<|im_start|>assistant\n" + content;
            for (std::size_t k = 0; k < m.tool_calls.size(); ++k) {
                const ToolCall& tc = m.tool_calls[k];
                if (k == 0) out += content.empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=";
                else out += "\n<tool_call>\n<function=";
                out += tc.name + ">\n";
                for (const auto& [an, av] : tc.args) out += "<parameter=" + an + ">\n" + av + "\n</parameter>\n";
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i > 0 && msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (i + 1 == msgs.size() || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        } else {
            throw std::invalid_argument("Unexpected message role.");
        }
    }

    out += "<|im_start|>assistant\n";
    out += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return out;
}

inline std::string render(const std::vector<Msg>& msgs, bool thinking, const std::string& effort, bool preserve_thinking = true) {
    return render(msgs, std::vector<std::string>{}, thinking, effort, preserve_thinking);
}

}
