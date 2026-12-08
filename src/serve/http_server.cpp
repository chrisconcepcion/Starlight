#include "serve/http_server.h"
#include "serve/exclusive_socket.h"

#include "serve/anthropic_schema.h"
#include "serve/console_log.h"
#include "serve/dashboard_html.h"
#include "serve/openai_schema.h"
#include "serve/request_log.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace starlight::serve {
namespace {

struct StreamingRequest {
    explicit StreamingRequest(PreparedRequest request) : prepared(std::move(request)) {}

    PreparedRequest prepared;
    std::atomic<bool> cancelled{false};
    bool started = false;
};

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

void write_stream_item(httplib::DataSink& sink, StreamingRequest& request,
                       const std::string& item) {
    if (request.cancelled.load(std::memory_order_acquire) ||
        (sink.is_writable && !sink.is_writable()) || !sink.write(item.data(), item.size())) {
        request.cancelled.store(true, std::memory_order_release);
        throw ClientDisconnected();
    }
}

void set_owned_content(httplib::Response& response, std::string body,
                       std::shared_ptr<RequestLifetime> lifetime) {
    response.set_content(std::move(body), "application/json");
    response.hold_resource(std::move(lifetime));
}

void write_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_error_body(error), "application/json");
}

void write_messages_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(make_messages_error_body(error), "application/json");
}

void write_exception(httplib::Response& res, const std::exception& ex) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = ex.what();
    write_error(res, error);
}

std::string sse_error_event(const ApiError& error) {
    return "data: " + make_error_body(error) + "\n\n";
}

ThroughputReport make_throughput_report(const starlight::RuntimeStats& previous,
                                        const starlight::RuntimeStats& current,
                                        double interval_seconds, std::uint32_t max_context) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .scheduler         = current,
        .max_context       = max_context,
    };
}

bool report_has_activity(const ThroughputReport& report) {
    return report.scheduler.running_requests + report.scheduler.prefilling_requests +
               report.scheduler.decode_ready_requests + report.scheduler.waiting_requests >
           0;
}

std::string_view unstreamed_content(const GenerationOutcome& outcome) {
    if (outcome.streamed_content_bytes > outcome.text.size()) {
        throw std::logic_error("streamed content exceeds terminal content");
    }
    return std::string_view(outcome.text).substr(outcome.streamed_content_bytes);
}

CompletionUsage chat_completion_usage(const GenerationOutcome& outcome) {
    const int cached = static_cast<int>(
        std::min<std::uint64_t>(outcome.metrics.prefix_cache_hit_tokens,
                                static_cast<std::uint64_t>(std::max(outcome.prompt_tokens, 0))));
    return CompletionUsage{outcome.prompt_tokens, outcome.completion_tokens, cached};
}

}

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    if (response.status != 413 || !response.body.empty()) {
        return httplib::Server::HandlerResponse::Unhandled;
    }

    ApiError error;
    error.status  = 413;
    error.type    = "invalid_request_error";
    error.code    = "request_too_large";
    error.message = "request body exceeds the configured payload limit of " +
                    std::to_string(options.max_request_bytes) + " bytes";
    if (request.path.rfind("/v1/messages", 0) == 0) {
        write_messages_error(response, error);
    } else {
        write_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

HttpServer::HttpServer(ServeOptions options)
    : options_(std::move(options)),
      response_store_(options_.response_store_max_records, options_.response_store_max_bytes),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path),
      request_history_(options_.history_limit, options_.history_max_bytes) {
    if (!options_.api_keys_file.empty()) {
        api_keys_ = std::make_unique<ApiKeyManager>(
            ApiKeyManager::Config{options_.api_keys_file, options_.admin_key, true});
        if (!options_.api_key.empty()) {
            ApiKeyRecord root;
            root.key         = options_.api_key;
            root.user        = "root";
            root.pool_tokens = ~0ULL / 2;
            api_keys_->insert(root);
        }
    }
    const std::size_t queued_requests =
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1;
    server_.new_task_queue         = [queued_requests, worker_count] {
        return new httplib::ThreadPool(worker_count, queued_requests);
    };
    server_.set_payload_max_length(options_.max_request_bytes);
    server_.set_socket_options(exclusive_socket_options);
    register_routes();
}

void HttpServer::log_line(const std::string& line) {
    write_console_log(ConsoleLogLevel::Info, line);
}

GenerationService::ProgressFn HttpServer::make_progress_logger(std::uint64_t req_id) {
    struct State {
        bool have_last     = false;
        bool last_prefill  = true;
        std::uint32_t last_done = 0;
        std::chrono::steady_clock::time_point last_time{};
    };
    auto state = std::make_shared<State>();
    return [this, req_id, state](const starlight::GenerationProgress& p) {
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
        double rate = 0.0;
        if (state->have_last && p.prefill == state->last_prefill && p.phase_done > state->last_done) {
            const double dt = std::chrono::duration<double>(now - state->last_time).count();
            if (dt > 0.1) { rate = static_cast<double>(p.phase_done - state->last_done) / dt; }
        }
        state->have_last    = true;
        state->last_prefill = p.prefill;
        state->last_done    = p.phase_done;
        state->last_time    = now;
        log_line(format_progress(req_id, p, rate));
    };
}

void HttpServer::log_request_start(const RequestLogContext& context) {
    RequestLogContext stamped = context;
    stamped.key_name = auth_key_name();
    log_line(format_request_start(stamped));
    request_jsonl_.write_request_start(stamped);
    request_history_.record_start(stamped);
}

void HttpServer::log_request_rejected(const RequestRejectionLogContext& context) {
    RequestRejectionLogContext stamped = context;
    stamped.key_name = auth_key_name();
    log_line(format_request_rejected(stamped));
    request_jsonl_.write_request_rejected(stamped);
    request_history_.record_rejected(stamped);
}

void HttpServer::log_request_done(const RequestLogContext& context,
                                  const GenerationOutcome& outcome) {
    RequestLogContext stamped = context;
    stamped.key_name = auth_key_name();
    log_line(format_request_done(stamped, outcome));
    request_jsonl_.write_request_done(stamped, outcome);
    request_history_.record_done(stamped, outcome);
}

void HttpServer::log_request_error(const RequestLogContext& context, const std::string& message) {
    RequestLogContext stamped = context;
    stamped.key_name = auth_key_name();
    log_line(format_request_error(stamped, message));
    request_jsonl_.write_request_error(stamped, message);
    request_history_.record_error(stamped, message);
}

void HttpServer::log_throughput(const ThroughputReport& report) {
    for (const std::string& line : format_throughput_lines(report)) { log_line(line); }
    request_jsonl_.write_throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock                     = std::chrono::steady_clock;
    starlight::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_for(lock, interval, [this] { return stats_stopping_; })) { break; }
        }

        const starlight::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        const ThroughputReport report      = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count(),
            options_.max_context);
        if (report_has_activity(report)) { log_throughput(report); }
        previous      = current;
        previous_time = now;
    }

    const starlight::RuntimeStats current = service_->runtime_stats();
    const Clock::time_point now        = Clock::now();
    const ThroughputReport tail        = make_throughput_report(
        previous, current, std::chrono::duration<double>(now - previous_time).count(),
        options_.max_context);
    if (tail.computed_prefill_tokens != 0 || tail.committed_decode_tokens != 0 ||
        tail.decode_rounds != 0) {
        log_throughput(tail);
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        tls_auth_key_name_.clear();
        tls_auth_is_master_ = false;

        if (options_.no_dashboard && (req.path == "/dashboard" || req.path.rfind("/v1/dashboard", 0) == 0)) {
            res.status = 404;
            res.set_content(nlohmann::json{{"error", "Not Found"}}.dump(), "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }

        if (req.path == "/health" || req.path == "/dashboard" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (api_keys_) {
            const std::string presented = extract_api_key(req);
            auto deny = [&](const char* code) {
                ApiError error;
                error.status  = 401;
                error.type    = "invalid_request_error";
                error.code    = code;
                error.message = "missing or invalid API key";
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    write_messages_error(res, error);
                } else {
                    write_error(res, error);
                }
                return httplib::Server::HandlerResponse::Handled;
            };
            if (req.path.rfind("/v1/admin", 0) == 0) {
                if (presented.empty() || presented != api_keys_->admin_key()) {
                    return deny("invalid_admin_key");
                }
                tls_auth_key_name_  = "admin";
                tls_auth_is_master_ = true;
                return httplib::Server::HandlerResponse::Unhandled;
            }
            if (!presented.empty() && presented == api_keys_->admin_key()) {
                tls_auth_key_name_  = "admin";
                tls_auth_is_master_ = true;
                return pre_attach_guard_(req, res);
            }
            ApiKeyRecord rec;
            if (api_keys_->authenticate(presented, rec) != ApiKeyManager::Auth::Ok) {
                return deny("invalid_api_key");
            }
            tls_auth_key_name_  = rec.user.empty() ? "keyed" : rec.user;
            tls_auth_is_master_ = rec.user == "root";
            return pre_attach_guard_(req, res);
        }
        if (req.path == "/health" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (options_.api_key.empty()) {
            return pre_attach_guard_(req, res);
        }
        const bool bearer_ok =
            req.get_header_value("Authorization") == ("Bearer " + options_.api_key);
        const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
        if (!bearer_ok && !x_api_key_ok) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            if (req.path.rfind("/v1/messages", 0) == 0) {
                write_messages_error(res, error);
            } else {
                write_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        tls_auth_key_name_  = "master";
        tls_auth_is_master_ = true;
        return pre_attach_guard_(req, res);
    });
    server_.set_exception_handler(
        [](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                write_error(res, e.error());
            } catch (const std::exception& e) { write_exception(res, e); } catch (...) {
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                write_error(res, error);
            }
        });

    server_.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(nlohmann::json{{"status", "ok"}}.dump(), "application/json");
    });
    if (!options_.no_dashboard) {
        server_.Get("/dashboard", [this](const httplib::Request& req, httplib::Response& res) {
            handle_dashboard(req, res);
        });
        server_.Get("/v1/dashboard/entries", [this](const httplib::Request& req, httplib::Response& res) {
            handle_dashboard_entries(req, res);
        });
        server_.Get("/v1/dashboard/summary", [this](const httplib::Request& req, httplib::Response& res) {
            handle_dashboard_summary(req, res);
        });
    }
    server_.Get("/v1/keys", [this](const httplib::Request& req, httplib::Response& res) {
        handle_keys_list(req, res);
    });
    server_.Post("/v1/keys", [this](const httplib::Request& req, httplib::Response& res) {
        handle_keys_create(req, res);
    });
    server_.Delete(R"(/v1/keys/([^/]+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_keys_revoke(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/compact", [this](const httplib::Request& req, httplib::Response& res) {
        handle_compact(req, res);
    });
    server_.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/responses/input_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post("/v1/responses/compact",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        handle_messages(req, res);
    });
    server_.Post("/v1/admin/keys", [this](const httplib::Request& req, httplib::Response& res) {
        handle_admin_keys(req, res);
    });
    server_.Get("/v1/admin/keys", [this](const httplib::Request& req, httplib::Response& res) {
        handle_admin_keys(req, res);
    });
    server_.Delete(R"(/v1/admin/keys/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_admin_keys_delete(req, res);
                   });
}

bool HttpServer::acquire_user_pool(const httplib::Request& req,
                                   const GenerationRequest& request,
                                   const PreparedRequest& prepared,
                                   std::optional<ApiKeyManager::Lease>& lease,
                                   ApiError& err) {
    if (!api_keys_) {
        return true;
    }
    const std::string presented = extract_api_key(req);
    ApiKeyRecord rec;
    if (api_keys_->authenticate(presented, rec) != ApiKeyManager::Auth::Ok) {
        err.status  = 401;
        err.type    = "invalid_request_error";
        err.code    = "invalid_api_key";
        err.message = "missing or invalid API key";
        return false;
    }
    const std::uint64_t max_tokens =
        request.max_tokens > 0 ? static_cast<std::uint64_t>(request.max_tokens)
                               : static_cast<std::uint64_t>(options_.default_max_tokens);
    const std::uint64_t need =
        static_cast<std::uint64_t>(prepared.prompt_tokens) + max_tokens;
    if (rec.max_context != 0 && need > rec.max_context) {
        err.status  = 400;
        err.type    = "invalid_request_error";
        err.code    = "context_length_exceeded";
        err.message = "prompt + max_tokens (" + std::to_string(need) +
                      ") exceeds this key's context cap (" +
                      std::to_string(rec.max_context) + ")";
        return false;
    }
    auto result = api_keys_->try_acquire(presented, need);
    if (!result.lease) {
        err.status  = result.too_large ? 400 : 429;
        err.type    = "invalid_request_error";
        err.code    = result.too_large ? "context_length_exceeded" : "pool_exhausted";
        err.message = result.error;
        return false;
    }
    lease.emplace(std::move(result.lease.value()));
    return true;
}

void HttpServer::handle_admin_keys(const httplib::Request& req, httplib::Response& res) {
    if (!api_keys_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "not_found";
        error.message = "key administration requires --api-keys-file";
        write_error(res, error);
        return;
    }
    if (req.method == "POST") {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception&) {
            ApiError error;
            error.status  = 400;
            error.message = "request body is not valid JSON";
            write_error(res, error);
            return;
        }
        const std::string user  = body.value("user", "session");
        const std::uint64_t pool = body.value("pool_tokens", std::uint64_t{0});
        const std::uint64_t mctx = body.value("max_context", std::uint64_t{0});
        if (pool == 0) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.code    = "invalid_pool_tokens";
            error.message = "pool_tokens must be > 0 (this key's ISOLATED context budget)";
            write_error(res, error);
            return;
        }
        const ApiKeyRecord rec = api_keys_->create(user, pool, mctx);
        res.set_content(
            nlohmann::json{{"key", rec.key},
                           {"user", rec.user},
                           {"pool_tokens", rec.pool_tokens},
                           {"max_context", rec.max_context},
                           {"created_at", rec.created_at}}
                .dump(),
            "application/json");
        return;
    }
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& ku : api_keys_->list()) {
        arr.push_back({{"key", ku.record.key},
                       {"user", ku.record.user},
                       {"pool_tokens", ku.record.pool_tokens},
                       {"max_context", ku.record.max_context},
                       {"revoked", ku.record.revoked},
                       {"in_flight_tokens", ku.in_flight_tokens}});
    }
    res.set_content(nlohmann::json{{"keys", arr}}.dump(), "application/json");
}

void HttpServer::handle_admin_keys_delete(const httplib::Request& req,
                                          httplib::Response& res) {
    if (!api_keys_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "not_found";
        error.message = "key administration requires --api-keys-file";
        write_error(res, error);
        return;
    }
    const std::string key = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (!api_keys_->revoke(key)) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "key_not_found";
        error.message = "key not found or already revoked";
        write_error(res, error);
        return;
    }
    res.set_content(nlohmann::json{{"revoked", key}}.dump(), "application/json");
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(public_model_id_, unix_time_now()), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_error(res, error);
        return;
    }
    res.set_content(make_model_object(public_model_id_, unix_time_now()), "application/json");
}

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    if (getenv("STARLIGHT_BATCH_DBG")) {
        std::fprintf(stderr, "[WDBG] 1-handler-entry thread=%zu\n",
                     std::hash<std::thread::id>{}(std::this_thread::get_id()));
        std::fflush(stderr);
    }
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_error(res, error);
        return;
    }

    GenerationRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request                   = parse_chat_completion_request(body, limits);
        if (getenv("STARLIGHT_BATCH_DBG")) {
            std::fprintf(stderr, "[WDBG] 1a-parsed thread=%zu\n",
                         std::hash<std::thread::id>{}(std::this_thread::get_id()));
            std::fflush(stderr);
        }
        if (request.model != public_model_id_) {
            ApiError error;
            error.status  = 404;
            error.type    = "invalid_request_error";
            error.code    = "model_not_found";
            error.message = "model '" + request.model + "' not found";
            throw ApiException(std::move(error));
        }
    } catch (const ApiException& e) {
        write_error(res, e.error());
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(request,
                                     [&req] {
                                         return req.is_connection_alive && !req.is_connection_alive();
                                     },
                                     make_progress_logger(req_id));
        if (getenv("STARLIGHT_BATCH_DBG")) {
            std::fprintf(stderr, "[WDBG] 2-prepared thread=%zu req=%llu\n",
                         std::hash<std::thread::id>{}(std::this_thread::get_id()),
                         (unsigned long long)req_id);
            std::fflush(stderr);
        }
    } catch (const ApiException& e) {
        log_request_rejected(make_request_rejection_log_context(req_id, "openai_chat_completions",
                                                                request, e.error()));
        write_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        log_request_rejected(
            make_request_rejection_log_context(req_id, "openai_chat_completions", request, error));
        write_error(res, error);
        return;
    }

    std::optional<ApiKeyManager::Lease> key_lease;
    {
        ApiError err;
        if (!acquire_user_pool(req, request, prepared, key_lease, err)) {
            log_request_rejected(make_request_rejection_log_context(
                req_id, "openai_chat_completions", request, err));
            write_error(res, err);
            return;
        }
    }

    const std::string id       = new_chat_completion_id();
    const std::int64_t created = unix_time_now();
    const std::string model    = request.model;

    const RequestLogContext log_context =
        make_request_log_context(req_id, "openai_chat_completions", request, prepared);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            const GenerationOutcome outcome = service_->run(prepared, nullptr, [&req] {
                return req.is_connection_alive && !req.is_connection_alive();
            });
            log_request_done(log_context, outcome);
            const CompletionUsage usage = chat_completion_usage(outcome);
            std::string response_body;
            if (!outcome.tool_calls.empty()) {
                response_body = make_chat_completion_tool_response(
                    id, model, created, outcome.text, outcome.reasoning, outcome.tool_calls, usage);
            } else {
                response_body = make_chat_completion_response(
                    id, model, created, outcome.text, outcome.reasoning,
                    finish_reason_wire(outcome.finish_reason), usage);
            }
            set_owned_content(res, std::move(response_body), prepared.lifetime);
        } catch (const std::exception& e) {
            log_request_error(log_context, e.what());
            throw;
        }
        return;
    }

    auto stream              = std::make_shared<StreamingRequest>(std::move(prepared));
    auto key_lease_ptr       = std::make_shared<std::optional<ApiKeyManager::Lease>>(
        std::move(key_lease));
    const bool include_usage = stream->prepared.include_usage;
    const bool tool_capable  = stream->prepared.tool_capable;

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, created, model, include_usage, tool_capable,
         log_context, key_lease_ptr](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;
            try {
                write_stream_item(sink, *stream,
                                  make_chat_chunk_role(id, model, created, include_usage));
                StreamSink output;
                output.on_content = [&](const std::string& text) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_content(id, model, created, text, include_usage));
                };
                output.on_reasoning = [&](const std::string& text) {
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_reasoning(id, model, created, text, include_usage));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = service_->run(stream->prepared, &output);
                log_request_done(log_context, outcome);
                const std::string_view remaining = unstreamed_content(outcome);
                if (!outcome.tool_calls.empty()) {
                    if (!remaining.empty()) {
                        write_stream_item(sink, *stream,
                                          make_chat_chunk_content(id, model, created,
                                                                  std::string(remaining),
                                                                  include_usage));
                    }
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_tool_calls(
                                          id, model, created, outcome.tool_calls, include_usage));
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_final(id, model, created, "tool_calls", include_usage));
                } else {
                    if (!remaining.empty()) {
                        write_stream_item(sink, *stream,
                                          make_chat_chunk_content(id, model, created,
                                                                  std::string(remaining),
                                                                  include_usage));
                    }
                    write_stream_item(
                        sink, *stream,
                        make_chat_chunk_final(id, model, created,
                                              finish_reason_wire(outcome.finish_reason),
                                              include_usage));
                }
                if (include_usage) {
                    const CompletionUsage usage = chat_completion_usage(outcome);
                    write_stream_item(sink, *stream,
                                      make_chat_chunk_usage(id, model, created, usage));
                }
                write_stream_item(sink, *stream, sse_done());
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                log_request_error(log_context, e.what());
                return false;
            } catch (const ApiException& e) {
                log_request_error(log_context, e.error().message);
                try {
                    write_stream_item(sink, *stream, sse_error_event(e.error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                log_request_error(log_context, e.what());
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                try {
                    write_stream_item(sink, *stream, sse_error_event(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

namespace {

std::string compact_role_name(ChatRole role) {
    switch (role) {
        case ChatRole::System: return "system";
        case ChatRole::Developer: return "developer";
        case ChatRole::User: return "user";
        case ChatRole::Assistant: return "assistant";
        case ChatRole::Tool: return "tool";
    }
    return "user";
}

nlohmann::json compact_turn_json(const ChatTurn& turn) {
    nlohmann::json j;
    j["role"] = compact_role_name(turn.role);
    std::string text;
    for (const ContentPart& part : turn.content) {
        if (part.kind == ContentKind::Text) {
            text += part.text;
        }
    }
    j["content"] = text;
    if (!turn.tool_call_id.empty()) {
        j["tool_call_id"] = turn.tool_call_id;
    }
    if (!turn.tool_calls.empty()) {
        nlohmann::json calls = nlohmann::json::array();
        for (const ToolCall& call : turn.tool_calls) {
            calls.push_back({{"id", call.id}, {"type", "function"},
                             {"function", {{"name", call.name}, {"arguments", call.arguments_json}}}});
        }
        j["tool_calls"] = calls;
    }
    return j;
}

}

void HttpServer::handle_compact(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_error(res, error);
        return;
    }
    try {
        if (!body.contains("model")) {
            body["model"] = public_model_id_;
        }
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        const GenerationRequest request = parse_chat_completion_request(body, limits);
        int target_tokens = static_cast<int>(service_->resolved_max_context());
        if (body.contains("target_tokens") && body["target_tokens"].is_number_integer()) {
            target_tokens = body["target_tokens"].get<int>();
            if (target_tokens <= 0) {
                throw std::invalid_argument("target_tokens must be positive");
            }
        }
        const CompactResult result = service_->compact(
            request.messages, target_tokens,
            [&req] { return req.is_connection_alive && !req.is_connection_alive(); });

        nlohmann::json out;
        nlohmann::json messages = nlohmann::json::array();
        for (const ChatTurn& turn : result.messages) {
            messages.push_back(compact_turn_json(turn));
        }
        out["messages"]      = messages;
        out["passes"]        = result.passes;
        out["before_tokens"] = result.before_tokens;
        out["after_tokens"]  = result.after_tokens;
        res.set_content(out.dump(), "application/json");
    } catch (const ApiException& e) {
        write_error(res, e.error());
    } catch (const std::invalid_argument& e) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.code    = "compaction_failed";
        error.message = e.what();
        write_error(res, error);
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        write_error(res, error);
    }
}

void HttpServer::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_messages_error(res, error);
        return;
    }
    try {
        RequestLimits limits;
        limits.default_max_tokens       = options_.default_max_tokens;
        const GenerationRequest request = parse_messages_request(body, limits);
        const int input_tokens          = service_->count_prompt_tokens(
            request, [&req] { return req.is_connection_alive && !req.is_connection_alive(); });
        res.set_content(make_count_tokens_response(input_tokens), "application/json");
    } catch (const ApiException& e) {
        write_messages_error(res, e.error());
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        write_messages_error(res, error);
    }
}

void HttpServer::handle_messages(const httplib::Request& req, httplib::Response& res) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.message = "request body is not valid JSON";
        write_messages_error(res, error);
        return;
    }

    GenerationRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request = parse_messages_request(body, limits);
    } catch (const ApiException& e) {
        write_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        write_messages_error(res, error);
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(request,
                                     [&req] {
                                         return req.is_connection_alive && !req.is_connection_alive();
                                     },
                                     make_progress_logger(req_id));
    } catch (const ApiException& e) {
        log_request_rejected(
            make_request_rejection_log_context(req_id, "anthropic_messages", request, e.error()));
        write_messages_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = e.what();
        log_request_rejected(
            make_request_rejection_log_context(req_id, "anthropic_messages", request, error));
        write_messages_error(res, error);
        return;
    }

    std::optional<ApiKeyManager::Lease> key_lease;
    {
        ApiError err;
        if (!acquire_user_pool(req, request, prepared, key_lease, err)) {
            log_request_rejected(make_request_rejection_log_context(
                req_id, "anthropic_messages", request, err));
            write_messages_error(res, err);
            return;
        }
    }

    const std::string id    = new_message_id();
    const std::string model = request.model;
    const int input_tokens  = prepared.prompt_tokens;

    const RequestLogContext log_context =
        make_request_log_context(req_id, "anthropic_messages", request, prepared);
    log_request_start(log_context);

    if (!request.stream) {
        try {
            const GenerationOutcome outcome = service_->run(prepared, nullptr, [&req] {
                return req.is_connection_alive && !req.is_connection_alive();
            });
            log_request_done(log_context, outcome);
            const CompletionUsage usage{outcome.prompt_tokens, outcome.completion_tokens};
            const char* stop_reason =
                messages_stop_reason(outcome.finish_reason, !outcome.tool_calls.empty());
            set_owned_content(res,
                              make_messages_response(id, model, outcome.text, outcome.reasoning,
                                                     outcome.tool_calls, stop_reason, usage),
                              prepared.lifetime);
        } catch (const ApiException& e) {
            log_request_error(log_context, e.error().message);
            write_messages_error(res, e.error());
        } catch (const std::exception& e) {
            log_request_error(log_context, e.what());
            ApiError error;
            error.status  = 500;
            error.type    = "internal_error";
            error.message = e.what();
            write_messages_error(res, error);
        }
        return;
    }

    auto stream             = std::make_shared<StreamingRequest>(std::move(prepared));
    const bool tool_capable = stream->prepared.tool_capable;

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, id, model, input_tokens, tool_capable,
         log_context](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started) {
                sink.done();
                return true;
            }
            stream->started = true;

            int next_index     = 0;
            bool thinking_open = false;
            int thinking_index = -1;
            bool text_open     = false;
            int text_index     = -1;
            try {
                write_stream_item(sink, *stream, make_message_start(id, model, input_tokens));

                StreamSink output;
                output.on_reasoning = [&](const std::string& text) {
                    if (!thinking_open) {
                        thinking_index = next_index++;
                        thinking_open  = true;
                        write_stream_item(sink, *stream,
                                          make_content_block_start_thinking(thinking_index));
                    }
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_thinking(thinking_index, text));
                };
                output.on_content = [&](const std::string& text) {
                    if (thinking_open) {
                        write_stream_item(sink, *stream, make_content_block_stop(thinking_index));
                        thinking_open = false;
                    }
                    if (!text_open) {
                        text_index = next_index++;
                        text_open  = true;
                        write_stream_item(sink, *stream, make_content_block_start_text(text_index));
                    }
                    write_stream_item(sink, *stream,
                                      make_content_block_delta_text(text_index, text));
                };
                output.is_cancelled = [&] {
                    return stream->cancelled.load(std::memory_order_acquire) ||
                           (sink.is_writable && !sink.is_writable());
                };

                const GenerationOutcome outcome = service_->run(stream->prepared, &output);
                log_request_done(log_context, outcome);
                const std::string_view remaining = unstreamed_content(outcome);

                if (thinking_open) {
                    write_stream_item(sink, *stream, make_content_block_stop(thinking_index));
                    thinking_open = false;
                }
                if (text_open) {
                    write_stream_item(sink, *stream, make_content_block_stop(text_index));
                    text_open = false;
                }

                if (tool_capable) {
                    if (!remaining.empty()) {
                        const int idx = next_index++;
                        write_stream_item(sink, *stream, make_content_block_start_text(idx));
                        write_stream_item(
                            sink, *stream,
                            make_content_block_delta_text(idx, std::string(remaining)));
                        write_stream_item(sink, *stream, make_content_block_stop(idx));
                    }
                    for (const ToolCall& call : outcome.tool_calls) {
                        const int idx = next_index++;
                        write_stream_item(sink, *stream,
                                          make_content_block_start_tool_use(idx, call));
                        write_stream_item(
                            sink, *stream,
                            make_content_block_delta_tool_json(idx, call.arguments_json));
                        write_stream_item(sink, *stream, make_content_block_stop(idx));
                    }
                }

                if (next_index == 0) {
                    const int idx = next_index++;
                    write_stream_item(sink, *stream, make_content_block_start_text(idx));
                    write_stream_item(sink, *stream, make_content_block_stop(idx));
                }

                const char* stop_reason =
                    messages_stop_reason(outcome.finish_reason, !outcome.tool_calls.empty());
                write_stream_item(sink, *stream,
                                  make_message_delta(stop_reason, outcome.completion_tokens));
                write_stream_item(sink, *stream, make_message_stop());
                sink.done();
                return true;
            } catch (const ClientDisconnected& e) {
                log_request_error(log_context, e.what());
                return false;
            } catch (const ApiException& e) {
                log_request_error(log_context, e.error().message);
                try {
                    write_stream_item(sink, *stream, messages_sse_error_event(e.error()));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            } catch (const std::exception& e) {
                log_request_error(log_context, e.what());
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = e.what();
                try {
                    write_stream_item(sink, *stream, messages_sse_error_event(error));
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) { return false; }
            }
        },
        [stream](bool) { stream->cancelled.store(true, std::memory_order_release); });
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const starlight::LoadSummary load = service.load_summary();
    public_model_id_               = resolve_public_model_id(options_, load.model_id);
    service_                       = &service;
    request_jsonl_.write_server_start(options_, service.sampling_defaults(), public_model_id_, load,
                                      service.memory_summary());
}

bool HttpServer::listen() {
    if (service_ != nullptr && options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

httplib::Server::HandlerResponse HttpServer::pre_attach_guard_(const httplib::Request& req,
                                                               httplib::Response& res) {
    if (service_ == nullptr) {
        if (req.path.rfind("/v1/keys", 0) == 0) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        res.status = 503;
        res.set_content(nlohmann::json{{"error", "loading"}}.dump(), "application/json");
        return httplib::Server::HandlerResponse::Handled;
    }
    return httplib::Server::HandlerResponse::Unhandled;
}

void HttpServer::handle_dashboard(const httplib::Request&, httplib::Response& res) {
    res.set_content(std::string(kDashboardHtml), "text/html; charset=utf-8");
}

void HttpServer::handle_dashboard_entries(const httplib::Request& req, httplib::Response& res) {
    std::optional<std::uint64_t> cursor;
    if (req.has_param("cursor")) {
        try {
            cursor = std::stoull(req.get_param_value("cursor"));
        } catch (...) {}
    }
    std::size_t limit = 100;
    if (req.has_param("limit")) {
        try {
            limit = std::stoull(req.get_param_value("limit"));
        } catch (...) {}
    }
    const auto entries = request_history_.get_entries(cursor, limit);
    const std::uint64_t latest = request_history_.latest_cursor();
    res.set_content(format_dashboard_entries_json(entries, latest), "application/json");
}

void HttpServer::handle_dashboard_summary(const httplib::Request&, httplib::Response& res) {
    ServerSummary summary;
    summary.model = public_model_id_.empty() ? "unattached" : public_model_id_;
    summary.host = options_.host;
    summary.port = options_.port;
    const auto now = std::chrono::steady_clock::now();
    summary.uptime_seconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(now - start_time_).count());
    if (service_ != nullptr) {
        summary.kv_capacity = service_->memory_summary().kv_capacity;
    }
    summary.master_key_registered =
        !options_.api_key.empty() || api_keys_ != nullptr;
    summary.history_count = request_history_.count();
    summary.history_max_entries = options_.history_limit;
    summary.history_bytes = request_history_.total_bytes();
    summary.history_max_bytes = options_.history_max_bytes;
    if (api_keys_ != nullptr) {
        const auto keys = api_keys_->list();
        summary.active_keys_count = static_cast<std::size_t>(
            std::count_if(keys.begin(), keys.end(),
                          [](const auto& k) { return !k.record.revoked; }));
    }
    res.set_content(format_dashboard_summary_json(summary), "application/json");
}

void HttpServer::handle_keys_list(const httplib::Request&, httplib::Response& res) {
    if (!auth_is_master()) {
        ApiError error;
        error.status  = 403;
        error.type    = "permission_error";
        error.message = "Master key required for key management";
        write_error(res, error);
        return;
    }
    if (api_keys_ == nullptr) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "API key store is not configured (--api-keys-file)";
        write_error(res, error);
        return;
    }
    std::vector<ApiKeyManager::KeyUsage> visible;
    for (const auto& usage : api_keys_->list()) {
        if (usage.record.user == "root") { continue; }
        visible.push_back(usage);
    }
    res.set_content(format_dashboard_keys_json(visible), "application/json");
}

void HttpServer::handle_keys_create(const httplib::Request& req, httplib::Response& res) {
    if (!auth_is_master()) {
        ApiError error;
        error.status  = 403;
        error.type    = "permission_error";
        error.message = "Master key required for key management";
        write_error(res, error);
        return;
    }
    if (api_keys_ == nullptr) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "API key store is not configured (--api-keys-file)";
        write_error(res, error);
        return;
    }
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(req.body);
    } catch (...) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "request body is not valid JSON";
        write_error(res, error);
        return;
    }
    std::string name;
    if (body.contains("name") && body["name"].is_string()) {
        name = body["name"].get<std::string>();
    }
    if (name.empty()) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "Field 'name' is required and cannot be empty";
        write_error(res, error);
        return;
    }
    std::uint64_t pool_tokens = ~0ULL / 2;
    std::uint64_t max_context = 0;
    if (body.contains("pool_tokens") && body["pool_tokens"].is_number_unsigned()) {
        pool_tokens = body["pool_tokens"].get<std::uint64_t>();
    }
    if (body.contains("max_context") && body["max_context"].is_number_unsigned()) {
        max_context = body["max_context"].get<std::uint64_t>();
    }
    const ApiKeyRecord created = api_keys_->create(name, pool_tokens, max_context);
    nlohmann::json resp;
    resp["id"]         = api_key_id(created.key);
    resp["name"]       = created.user;
    resp["prefix"]     = created.key.substr(0, 12);
    resp["secret"]     = created.key;
    resp["created_ms"] = static_cast<std::uint64_t>(created.created_at) * 1000ULL;
    res.status = 201;
    res.set_content(resp.dump(), "application/json");
}

void HttpServer::handle_keys_revoke(const httplib::Request& req, httplib::Response& res) {
    if (!auth_is_master()) {
        ApiError error;
        error.status  = 403;
        error.type    = "permission_error";
        error.message = "Master key required for key management";
        write_error(res, error);
        return;
    }
    if (api_keys_ == nullptr) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "API key store is not configured (--api-keys-file)";
        write_error(res, error);
        return;
    }
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    std::string key;
    for (const auto& usage : api_keys_->list()) {
        if (api_key_id(usage.record.key) == id) {
            key = usage.record.key;
            break;
        }
    }
    if (key.empty() || !api_keys_->revoke(key)) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.message = "API key not found";
        write_error(res, error);
        return;
    }
    nlohmann::json resp;
    resp["deleted"] = true;
    resp["id"]      = id;
    res.status      = 200;
    res.set_content(resp.dump(), "application/json");
}

}
