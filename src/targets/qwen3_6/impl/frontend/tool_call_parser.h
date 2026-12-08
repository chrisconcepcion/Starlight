#pragma once

#include "starlight/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace starlight::targets::qwen3_6::frontend_internal {

struct ToolArgumentTypeContracts {
    enum class Encoding : std::uint8_t {
        Json,
        String,
    };

    struct Parameter {
        std::string name;
        Encoding encoding = Encoding::Json;
    };

    struct Tool {
        std::string name;
        std::vector<Parameter> parameters;
        bool unambiguous = true;
    };

    std::vector<Tool> tools;
    bool enforce_declared_names = false;
};

enum class CloseScan : std::uint8_t {
    DepthMatched,
    FirstOccurrence,
};

struct ToolCallOutputContract {
    ToolArgumentTypeContracts argument_types;
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<GeneratedToolCall> tool_calls;
};

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled);

[[nodiscard]] ParsedToolCallOutput
parse_qwen_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                            const ToolArgumentTypeContracts& contracts, bool tolerant = false);
[[nodiscard]] ParsedToolCallOutput
parse_qwen_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                            const ToolArgumentTypeContracts& contracts, bool tolerant,
                            CloseScan scan);

class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length, bool tolerant = false);
    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length, bool tolerant, CloseScan scan);

    [[nodiscard]] std::string feed(std::string_view text);
    [[nodiscard]] Terminal finish();

private:
    std::shared_ptr<const ToolCallOutputContract> contract_;
    std::string trailing_whitespace_;
    std::string tool_region_;
    std::size_t marker_prefix_bytes_  = 0;
    std::size_t max_tool_name_length_ = 0;
    CloseScan close_scan_             = CloseScan::DepthMatched;
    bool tolerant_                     = false;
    bool saw_tool_marker_             = false;
    bool finished_                    = false;
};

}
