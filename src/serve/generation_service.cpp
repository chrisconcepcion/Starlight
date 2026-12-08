#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include "core/buffer_refusal.h"
#include "serve/console_log.h"
#include "serve/engine_options_from_serve.h"
#include "serve/stop_request.h"
#include "serve/tool_call_parser.h"
#include "serve/translate.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace starlight::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const starlight::RequestError& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case starlight::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case starlight::RequestErrorKind::CapacityRefusal:
        error.status = 400;
        error.code   = "capacity_refusal";
        break;
    case starlight::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case starlight::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case starlight::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case starlight::RequestErrorKind::Cancelled:
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case starlight::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const starlight::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case starlight::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case starlight::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case starlight::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case starlight::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case starlight::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception,
                                      const char* code = "invalid_media") {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

starlight::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(starlight::product::media_acquire::Error(
            starlight::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    starlight::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = starlight::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const starlight::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }

    remaining_bytes -= source_bytes.size();
    starlight::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? starlight::MediaKind::Image : starlight::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case starlight::product::media_acquire::SourceKind::Path:
    case starlight::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case starlight::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case starlight::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes = std::move(source_bytes);
    return media;
}

[[noreturn]] void throw_request_error(const starlight::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(starlight::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

std::size_t valid_utf8_prefix_size(std::string_view bytes) {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const auto lead         = static_cast<unsigned char>(bytes[offset]);
        std::size_t length      = 0;
        std::uint32_t codepoint = 0;
        std::uint32_t minimum   = 0;
        if (lead <= 0x7fU) {
            length    = 1;
            codepoint = lead;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length    = 2;
            codepoint = lead & 0x1fU;
            minimum   = 0x80U;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length    = 3;
            codepoint = lead & 0x0fU;
            minimum   = 0x800U;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length    = 4;
            codepoint = lead & 0x07U;
            minimum   = 0x10000U;
        } else {
            return offset;
        }
        if (offset + length > bytes.size()) { return offset; }
        for (std::size_t index = 1; index < length; ++index) {
            const auto byte = static_cast<unsigned char>(bytes[offset + index]);
            if ((byte & 0xc0U) != 0x80U) { return offset; }
            codepoint = (codepoint << 6U) | (byte & 0x3fU);
        }
        if (codepoint < minimum || (codepoint >= 0xd800U && codepoint <= 0xdfffU) ||
            codepoint > 0x10ffffU) {
            return offset;
        }
        offset += length;
    }
    return offset;
}

struct Utf8StreamBuffer {
    std::string pending;

    std::string feed(std::string_view bytes) {
        pending.append(bytes);
        const std::size_t valid = valid_utf8_prefix_size(pending);
        if (valid == 0) { return {}; }
        std::string ready = pending.substr(0, valid);
        pending.erase(0, valid);
        return ready;
    }

    std::string finish() {
        if (pending.empty()) { return {}; }
        pending.clear();
        return "\xef\xbf\xbd";
    }
};

class ServiceOutputSink final : public starlight::OutputSink {
public:
    ServiceOutputSink(const StreamSink& sink, bool filter_tool_calls, ToolRegionLoopGuard loop_guard)
        : sink_(&sink), filter_tool_calls_(filter_tool_calls), tool_filter_(loop_guard) {}

    [[nodiscard]] bool tool_region_released() const noexcept { return tool_filter_.released(); }

    void publish(starlight::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        Utf8StreamBuffer& buffer =
            delta.channel == starlight::OutputChannel::Reasoning ? reasoning_utf8_ : content_utf8_;
        std::string ready = buffer.feed(delta.text);
        if (ready.empty()) { return; }
        if (delta.channel == starlight::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(ready); }
        } else {
            std::string visible =
                filter_tool_calls_ ? tool_filter_.feed(ready) : std::move(ready);
            publish_content(visible);
        }
    }

    std::size_t finish(bool is_tool_call_response) {
        std::string tail = content_utf8_.finish();
        if (!tail.empty()) { publish_content(tail); }
        tail = reasoning_utf8_.finish();
        if (!tail.empty() && sink_->on_reasoning) { sink_->on_reasoning(tail); }
        if (filter_tool_calls_) { publish_content(tool_filter_.finish(is_tool_call_response)); }
        return content_bytes_;
    }

private:
    void publish_content(const std::string& text) {
        if (text.empty() || !sink_->on_content) { return; }
        sink_->on_content(text);
        content_bytes_ += text.size();
    }

    const StreamSink* sink_ = nullptr;
    bool filter_tool_calls_ = false;
    ToolCallStreamFilter tool_filter_;
    Utf8StreamBuffer content_utf8_;
    Utf8StreamBuffer reasoning_utf8_;
    std::size_t content_bytes_ = 0;
};

}

GenerationService::GenerationService(ServeOptions options, LoadProgress load_progress)
    : options_(std::move(options)) {
    starlight::EngineOptions engine_options = engine_options_from_serve(options_);
#if defined(STARLIGHT_USE_HIP)
    if (options_.use_cuda_graph && options_.max_context_explicit &&
        options_.max_context > 8192) {
        engine_options.use_cuda_graph = false;
        std::fprintf(stderr,
                     "[serve] max-context %d > 8192: CUDA graphs disabled (long-ctx graph "
                     "fault §8.9) — serving eager\n",
                     options_.max_context);
        std::fflush(stderr);
    }
#endif
    engine_options.load_progress            = std::move(load_progress);
    engine_              = starlight::make_engine(std::move(engine_options));
    prompt_capabilities_ = engine_->prompt_capabilities();
    request_capacity_    = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
}

std::shared_ptr<RequestLifetime> GenerationService::acquire_request_lifetime() const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(starlight::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        return std::make_shared<RequestLifetime>(
            request_capacity_, started,
            started + std::chrono::milliseconds(options_.pending_timeout_ms));
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled,
                                           ProgressFn progress) const {
    PreparedRequest prepared;
    auto wdbg = [](const char* where) {
        if (getenv("STARLIGHT_BATCH_DBG")) {
            std::fprintf(stderr, "[WDBG] %s thread=%zu\n", where,
                         std::hash<std::thread::id>{}(std::this_thread::get_id()));
            std::fflush(stderr);
        }
    };
    if (getenv("STARLIGHT_BATCH_DBG")) {
        std::fprintf(stderr, "[WDBG] 1b-prepare-entry thread=%zu cap-mutex=%p\n",
                     std::hash<std::thread::id>{}(std::this_thread::get_id()),
                     static_cast<const void*>(&request_capacity_->mutex));
        std::fflush(stderr);
    }
    starlight::RequestOptions request_options = to_request_options(request, options_);
    request_options.progress = std::move(progress);
    prepared.include_usage                 = request.include_usage;
    prepared.tool_capable                  = request.uses_tools() || request.has_tool_history();
    prepared.tool_name_max_length          = request.tool_name_max_length;
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    prepared.enable_thinking                   = semantics.enable_thinking;
    prepared.preserve_thinking                 = semantics.preserve_thinking;
    prepared.preserve_thinking_semantic_change = request.preserve_thinking_semantic_change;
    const bool request_has_media               = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    prepared.lifetime = acquire_request_lifetime();
    wdbg("1c-lifetimed");

    try {
        const auto acquisition_started = Clock::now();
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, starlight::kMaximumPromptMediaBytes);
        starlight::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                     remaining_media_bytes);
            });
        prepared.acquisition_seconds =
            std::chrono::duration<double>(Clock::now() - acquisition_started).count();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        wdbg("1d-input-built");
        starlight::PreparedPrompt prompt = engine_->prepare(std::move(input), control);
        wdbg("1e-engine-prepared");
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        if (!request.max_tokens_set && request_options.execution.requested_output_tokens > 0) {
            const std::uint32_t prompt_u32 = static_cast<std::uint32_t>(prepared.prompt_tokens);
            const std::uint32_t kv_cap = engine_->memory_summary().kv_capacity;
            const std::uint32_t limit =
                prompt_u32 > options_.max_context ? kv_cap : options_.max_context;
            const std::uint32_t room = (limit > prompt_u32 + 16) ? limit - prompt_u32 - 16 : 0;
            if (room > 0 && request_options.execution.requested_output_tokens > room) {
                request_options.execution.requested_output_tokens = room;
            }
        }
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              prepared.lifetime->deadline);
        prepared.sampling   = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const starlight::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, starlight::kMaximumPromptMediaBytes);
        starlight::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            });
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const starlight::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) {
        ToolRegionLoopGuard loop_guard;
        loop_guard.span = options_.tool_loop_chars;
        output_sink = std::make_unique<ServiceOutputSink>(*sink, prepared.tool_capable, loop_guard);
    }
    starlight::OutputSink* public_sink = output_sink.get();
    starlight::CancellationView cancellation;
    cancellation = starlight::CancellationView([external = std::move(is_cancelled), sink]() {
        return process_stop_requested() || (external && external()) ||
               (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
    });

    starlight::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const starlight::BufferRefusal& refusal) {
        throw_request_error(starlight::RequestError(starlight::RequestErrorKind::CapacityRefusal,
                                                 refusal.what()));
    } catch (const starlight::RequestError& exception) { throw_request_error(exception); }
    GenerationOutcome outcome;
    outcome.text              = std::move(result.content);
    outcome.reasoning         = std::move(result.reasoning);
    outcome.prompt_tokens     = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens = static_cast<int>(result.generated_token_ids.size());
    outcome.reasoning_tokens  = static_cast<int>(result.reasoning_tokens);
    outcome.finish_reason     = result.finish_reason;

    outcome.metrics.prepare_seconds = prepared.prepare_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds  = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds  = result.timings.decode_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);

    bool is_tool_call_response = false;
    if (prepared.tool_capable) {
        ParsedToolCallOutput parsed =
            parse_qwen_tool_call_output_serve_compat(outcome.text, prepared.tool_name_max_length);
        outcome.text          = std::move(parsed.content);
        is_tool_call_response = parsed.is_tool_call_response;
        if (is_tool_call_response) { outcome.tool_calls = std::move(parsed.tool_calls); }
    }
    if (output_sink) {
        outcome.streamed_content_bytes = output_sink->finish(is_tool_call_response);
        if (output_sink->tool_region_released()) {
            std::fprintf(stderr,
                         "[serve] tool-call region released early: its last %u bytes were one repeating stretch, so it was streamed as it was written "
                         "(--tool-loop-chars; %zu bytes went out, terminal reading: %s)\n",
                         options_.tool_loop_chars, outcome.streamed_content_bytes,
                         is_tool_call_response ? "a tool call" : "text");
            std::fflush(stderr);
            outcome.streamed_content_bytes =
                std::min(outcome.streamed_content_bytes, outcome.text.size());
        }
    }
    return outcome;
}

namespace {

std::string warmup_document(int lane) {
    std::string text = "Warm-up document " + std::to_string(lane) + ". ";
    for (int i = 0; i < 55; ++i) {
        text += "Note " + std::to_string(lane * 1000 + i) +
                ": the quick brown fox jumps over the lazy dog near the river bank. ";
    }
    text += "Reply with one short sentence.";
    return text;
}

GenerationRequest warmup_text_request(int lane, int max_tokens) {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart content;
    content.kind     = ContentKind::Text;
    content.text     = warmup_document(lane);
    content.type_raw = "text";
    turn.content.push_back(std::move(content));
    request.messages.push_back(std::move(turn));
    request.max_tokens       = max_tokens;
    request.max_tokens_set   = true;
    request.enable_thinking  = false;
    return request;
}

const std::vector<std::uint8_t>& warmup_picture_png() {
    static const std::vector<std::uint8_t> png = {
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0xe0, 0x00, 0x00, 0x00, 0xe0, 0x08, 0x02, 0x00, 0x00, 0x00, 0x95, 0x4f, 0xfd,
    0xb6, 0x00, 0x00, 0x01, 0xaf, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0xed, 0xd2, 0x01, 0x09, 0x00,
    0x00, 0x0c, 0xc3, 0xb0, 0x29, 0x99, 0x7f, 0x29, 0x97, 0x75, 0x1b, 0x3f, 0x04, 0xa2, 0xa0, 0x34,
    0xd3, 0xc2, 0x59, 0x91, 0x00, 0x83, 0x82, 0x41, 0x31, 0x28, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1,
    0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05, 0x83, 0x62,
    0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82, 0x41, 0x31, 0x28, 0x18, 0x14, 0x83, 0xaa, 0x80, 0x41,
    0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05, 0x83,
    0x62, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82, 0x41, 0x31, 0x28, 0x18, 0x14, 0x83, 0x82, 0x41,
    0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0x55, 0xc0, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05,
    0x83, 0x62, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82, 0x41, 0x31, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82, 0x41, 0x31, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0x31, 0x28, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0x31, 0x28, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0x31, 0x28, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x18, 0x14, 0x83, 0x82,
    0x41, 0x31, 0x28, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82,
    0x41, 0x31, 0x28, 0x18, 0x14, 0x0c, 0x8a, 0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82,
    0x41, 0x31, 0x28, 0x18, 0x14, 0x83, 0x82, 0x41, 0xc1, 0xa0, 0x18, 0x14, 0x0c, 0x0a, 0x06, 0xc5,
    0xa0, 0x60, 0x50, 0x0c, 0x0a, 0x06, 0x05, 0x83, 0x62, 0x50, 0x30, 0x28, 0x06, 0x05, 0x83, 0x82,
    0x41, 0xf9, 0x68, 0x01, 0x89, 0xda, 0x1b, 0xaa, 0x11, 0x88, 0xb9, 0x1d, 0x00, 0x00, 0x00, 0x00,
    0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };
    return png;
}

GenerationRequest warmup_picture_request(int max_tokens) {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart picture;
    picture.kind                = ContentKind::Image;
    picture.type_raw            = "image_url";
    picture.source.kind         = starlight::product::media_acquire::SourceKind::Bytes;
    picture.source.media_type   = "image/png";
    picture.source.bytes        = warmup_picture_png();
    turn.content.push_back(std::move(picture));
    ContentPart question;
    question.kind     = ContentKind::Text;
    question.text     = "What colour is this picture? Answer with one word.";
    question.type_raw = "text";
    turn.content.push_back(std::move(question));
    request.messages.push_back(std::move(turn));
    request.max_tokens       = max_tokens;
    request.max_tokens_set   = true;
    request.enable_thinking  = false;
    return request;
}

}

void GenerationService::warmup() {
    struct ForgetWarmupChats {
        starlight::Engine* engine;
        ~ForgetWarmupChats() { engine->forget_idle_chats(); }
    } forget_warmup_chats{engine_.get()};
    try {
        GenerationRequest request;
        ChatTurn turn;
        turn.role = ChatRole::User;
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = "hi";
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens       = 4;
        request.max_tokens_set   = true;
        PreparedRequest prepared = prepare(request);
        run(prepared, nullptr);
    } catch (const std::exception& exception) {
        write_console_log(ConsoleLogLevel::Warning,
                          std::string("warmup failed (continuing): ") + exception.what());
    }
#if defined(STARLIGHT_USE_HIP)
    warmup_full_chunk();
#endif

    const char* deep_env = std::getenv("STARLIGHT_WARMUP_DEEP");
#if defined(STARLIGHT_USE_HIP)
      if (deep_env == nullptr || std::string(deep_env) != "1") { return; }
#else
    if (deep_env != nullptr && std::string(deep_env) == "0") { return; }
#endif
    const auto deep_start = Clock::now();
    const int lanes       = std::max(1, static_cast<int>(options_.max_concurrency));
    std::atomic<int> failed{0};
    int requests = 0;
    auto round   = [&](const std::vector<GenerationRequest>& batch, const char* what) {
        std::atomic<int> ready{0};
        std::vector<std::thread> threads;
        threads.reserve(batch.size());
        for (const GenerationRequest& item : batch) {
            ++requests;
            threads.emplace_back([&, what] {
                ++ready;
                while (ready.load() < static_cast<int>(batch.size())) { std::this_thread::yield(); }
                try {
                    PreparedRequest prepared = prepare(item);
                    run(prepared, nullptr);
                } catch (const std::exception& exception) {
                    ++failed;
                    write_console_log(ConsoleLogLevel::Warning,
                                      std::string("warm-up ") + what + " failed (continuing): " + exception.what());
                } catch (...) {
                    ++failed;
                    write_console_log(ConsoleLogLevel::Warning,
                                      std::string("warm-up ") + what + " failed (continuing): unknown exception");
                }
            });
        }
        for (std::thread& thread : threads) { thread.join(); }
    };
    for (int m = 1; m <= lanes; ++m) {
        std::vector<GenerationRequest> batch;
        for (int lane = 0; lane < m; ++lane) { batch.push_back(warmup_text_request(lane, 12)); }
        round(batch, "text round");
    }
    {
        std::vector<GenerationRequest> batch;
        for (int lane = 0; lane < lanes; ++lane) { batch.push_back(warmup_text_request(lane, 12)); }
        round(batch, "restore round");
    }
    if (options_.enable_vision) { round({warmup_picture_request(8)}, "picture"); }
    {
        GenerationRequest sampled = warmup_text_request(0, 8);
        sampled.sampling.temperature      = 0.7;
        sampled.sampling.top_p            = 0.9;
        sampled.sampling.top_k            = 40;
        sampled.sampling.presence_penalty = 0.1;
        sampled.sampling.seed             = 7;
        round({sampled}, "sampled");
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - deep_start).count();
    char line[256];
    std::snprintf(line, sizeof(line),
                  "warm-up: %d requests over %d lane(s)%s in %.1f s (%d failed): first-use allocations are part of the boot",
                  requests, lanes, options_.enable_vision ? " + a picture" : "", seconds, failed.load());
    write_console_log(failed.load() == 0 ? ConsoleLogLevel::Info : ConsoleLogLevel::Warning, line);
}

void GenerationService::warmup_full_chunk() {
    const std::uint32_t chunk = options_.prefill_chunk;
    const int draft_tokens    = static_cast<int>(options_.speculative.draft_tokens);
    const int max_new = draft_tokens + 8;
    const std::int64_t window = static_cast<std::int64_t>(engine_->memory_summary().max_context);
    std::int64_t target = static_cast<std::int64_t>(chunk) + 64;
    const std::int64_t room = window - max_new - 32;
    if (room < 64) {
        write_console_log(ConsoleLogLevel::Info,
                          "warm-up: full-chunk request skipped (resolved context window " +
                              std::to_string(window) + " too small)");
        return;
    }
    target = std::min(target, room);

    const auto make_request = [&](int repetitions) {
        static const char* const kSentence =
            "The quick brown fox jumps over the lazy dog while the rain keeps falling on the quiet town. ";
        std::string text;
        text.reserve(static_cast<std::size_t>(repetitions) * 96);
        for (int i = 0; i < repetitions; ++i) { text += kSentence; }
        GenerationRequest request;
        ChatTurn turn;
        turn.role = ChatRole::User;
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = std::move(text);
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens           = max_new;
        request.max_tokens_set       = true;
        request.enable_thinking      = false;
        request.sampling.temperature = 0.0;
        return request;
    };

    try {
        const int t1 = count_prompt_tokens(make_request(1));
        const int t9 = count_prompt_tokens(make_request(9));
        const double per_unit = std::max(1.0, static_cast<double>(t9 - t1) / 8.0);
        int repetitions = std::max(1, static_cast<int>(std::ceil((static_cast<double>(target) - (static_cast<double>(t1) - per_unit)) / per_unit)));
        GenerationRequest request = make_request(repetitions);
        int tokens = count_prompt_tokens(request);
        for (int attempt = 0; attempt < 8; ++attempt) {
            if (tokens < target) {
                repetitions += std::max(1, static_cast<int>(std::ceil(static_cast<double>(target - tokens) / per_unit)));
            } else if ((tokens > room || static_cast<double>(tokens) >= static_cast<double>(target) + 2.0 * per_unit) && repetitions > 1) {
                repetitions -= std::max(1, static_cast<int>(static_cast<double>(tokens - target) / per_unit));
                repetitions = std::max(1, repetitions);
            } else {
                break;
            }
            request = make_request(repetitions);
            tokens  = count_prompt_tokens(request);
        }
        while (tokens > room && repetitions > 1) {
            --repetitions;
            request = make_request(repetitions);
            tokens  = count_prompt_tokens(request);
        }
        write_console_log(ConsoleLogLevel::Info,
                          "warm-up: full-shape request, prompt_tokens=" + std::to_string(tokens) +
                              " (prefill chunk " + std::to_string(chunk) + "), max_new=" +
                              std::to_string(max_new) + ", draft_tokens=" + std::to_string(draft_tokens));
        const auto started = Clock::now();
        PreparedRequest prepared = prepare(request);
        const GenerationOutcome outcome = run(prepared, nullptr);
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        write_console_log(ConsoleLogLevel::Info,
                          "warm-up: full-shape request done in " + std::to_string(seconds) + " s, speculative rounds=" +
                              std::to_string(outcome.metrics.speculative_rounds) + " draft_window=" +
                              std::to_string(outcome.metrics.speculative_draft_window));
    } catch (const std::exception& exception) {
        throw std::runtime_error(std::string("boot refused: the warm-up request (one full prefill chunk + one speculative round) failed: ") +
                                 exception.what());
    }
}

namespace {

constexpr const char* kCompactSummaryPrompt =
    "Summarize the following conversation segment so that a later reader can continue "
    "the work without seeing it. Preserve: decisions and their reasons, facts, file "
    "paths, code and configuration, constraints, task state, and open questions. Be "
    "dense and factual; no preamble, no commentary.";

}

CompactResult GenerationService::compact(const std::vector<ChatTurn>& messages,
                                         int target_tokens,
                                         std::function<bool()> is_cancelled) {
    const int window = static_cast<int>(engine_->memory_summary().max_context);
    return compact_conversation(
        messages, target_tokens, window,
        [&](const std::vector<ChatTurn>& msgs) -> int {
            GenerationRequest probe;
            probe.messages = msgs;
            return count_prompt_tokens(probe, is_cancelled);
        },
        [&](std::vector<ChatTurn> segment) -> std::string {
            ChatTurn instruction;
            instruction.role     = ChatRole::System;
            ContentPart part;
            part.kind            = ContentKind::Text;
            part.text            = kCompactSummaryPrompt;
            part.type_raw        = "text";
            instruction.content.push_back(std::move(part));

            GenerationRequest request;
            request.messages.reserve(segment.size() + 1);
            request.messages.push_back(std::move(instruction));
            for (auto& turn : segment) {
                request.messages.push_back(std::move(turn));
            }
            request.max_tokens       = 4096;
            request.max_tokens_set   = true;
            request.enable_thinking  = false;
            request.sampling.temperature = 0.0;

            PreparedRequest prepared = prepare(request, is_cancelled);
            const GenerationOutcome outcome = run(prepared, nullptr, is_cancelled);
            if (outcome.text.empty()) {
                throw std::runtime_error("compaction: summarization produced no text");
            }
            return outcome.text;
        });
}

}
