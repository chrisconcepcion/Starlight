#pragma once

#include "serve/request.h"
#include "targets/qwen3_6/impl/frontend/tool_call_parser.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace starlight::serve {

constexpr auto kServeCloseScan = starlight::targets::qwen3_6::frontend_internal::CloseScan::FirstOccurrence;

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length);

[[nodiscard]] ParsedToolCallOutput parse_qwen_tool_call_output_serve_compat(
    const std::string& text, std::size_t max_tool_name_length);

struct ToolRegionLoopGuard {
    std::size_t span       = 8192;
    std::size_t max_period = 512;
    std::size_t stride     = 1024;
};

[[nodiscard]] bool tail_is_periodic(std::string_view text, std::size_t span, std::size_t max_period);

class ToolCallStreamFilter {
public:
    ToolCallStreamFilter() = default;
    explicit ToolCallStreamFilter(ToolRegionLoopGuard guard) : guard_(guard) {}

    std::string feed(std::string_view text);
    std::string finish(bool is_tool_call_response);

    [[nodiscard]] std::size_t emitted_bytes() const noexcept { return emitted_bytes_; }
    [[nodiscard]] bool released() const noexcept { return released_; }

private:
    std::string release_if_loop();

    ToolRegionLoopGuard guard_{};
    std::string pending_;
    std::string tool_region_;
    std::size_t emitted_bytes_ = 0;
    std::size_t checked_at_    = 0;
    bool saw_tool_marker_      = false;
    bool released_             = false;
    bool finished_             = false;
};

}
