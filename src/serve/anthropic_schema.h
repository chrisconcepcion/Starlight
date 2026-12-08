#pragma once

#include "serve/request.h"
#include "starlight/types.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace starlight::serve {

GenerationRequest parse_messages_request(const nlohmann::json& body, const RequestLimits& limits);

const char* messages_stop_reason(starlight::FinishReason reason, bool has_tool_calls);

std::string make_messages_response(const std::string& id, const std::string& model,
                                   const std::string& content, const std::string& reasoning,
                                   const std::vector<ToolCall>& tool_calls, const char* stop_reason,
                                   const CompletionUsage& usage);

std::string make_message_start(const std::string& id, const std::string& model, int input_tokens);
std::string make_content_block_start_text(int index);
std::string make_content_block_start_thinking(int index);
std::string make_content_block_start_tool_use(int index, const ToolCall& call);
std::string make_content_block_delta_text(int index, const std::string& delta_text);
std::string make_content_block_delta_thinking(int index, const std::string& delta_text);
std::string make_content_block_delta_tool_json(int index, const std::string& partial_json);
std::string make_content_block_stop(int index);
std::string make_message_delta(const char* stop_reason, int output_tokens);
std::string make_message_stop();
std::string make_messages_ping();

std::string make_messages_error_body(const ApiError& error);
std::string messages_sse_error_event(const ApiError& error);

std::string make_count_tokens_response(int input_tokens);

std::string new_message_id();

}
