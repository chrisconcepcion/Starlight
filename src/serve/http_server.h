#pragma once

#include "serve/api_keys.h"
#include "serve/generation_service.h"
#include "serve/response_store.h"
#include "serve/request_history.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <thread>

namespace starlight::serve {

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

class HttpServer {
public:
    explicit HttpServer(ServeOptions options);

    bool bind();
    void attach(GenerationService& service);
    bool listen();
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return public_model_id_; }

private:
    void register_routes();
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_compact(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_response_get(const httplib::Request& req, httplib::Response& res);
    void handle_response_delete(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_items(const httplib::Request& req, httplib::Response& res);
    void handle_response_cancel(const httplib::Request& req, httplib::Response& res);
    void handle_response_compact(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    void handle_admin_keys(const httplib::Request& req, httplib::Response& res);
    void handle_admin_keys_delete(const httplib::Request& req, httplib::Response& res);
    bool acquire_user_pool(const httplib::Request& req, const GenerationRequest& request,
                           const PreparedRequest& prepared,
                           std::optional<ApiKeyManager::Lease>& lease, ApiError& err);
    void handle_model(const httplib::Request& req, httplib::Response& res) const;
    void handle_dashboard(const httplib::Request& req, httplib::Response& res);
    void handle_dashboard_entries(const httplib::Request& req, httplib::Response& res);
    void handle_dashboard_summary(const httplib::Request& req, httplib::Response& res);
    void handle_keys_list(const httplib::Request& req, httplib::Response& res);
    void handle_keys_create(const httplib::Request& req, httplib::Response& res);
    void handle_keys_revoke(const httplib::Request& req, httplib::Response& res);

    inline static thread_local std::string tls_auth_key_name_;
    inline static thread_local bool tls_auth_is_master_{false};
    [[nodiscard]] std::string auth_key_name() const { return tls_auth_key_name_; }
    [[nodiscard]] bool auth_is_master() const { return tls_auth_is_master_; }

    httplib::Server::HandlerResponse pre_attach_guard_(const httplib::Request& req,
                                                       httplib::Response& res);

    void log_line(const std::string& line);
    [[nodiscard]] GenerationService::ProgressFn make_progress_logger(std::uint64_t req_id);
    void log_request_start(const RequestLogContext& context);
    void log_request_rejected(const RequestRejectionLogContext& context);
    void log_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void log_request_error(const RequestLogContext& context, const std::string& message);
    void log_throughput(const ThroughputReport& report);
    void run_stats_reporter();
    void stop_stats_reporter();

    GenerationService* service_ = nullptr;
    ServeOptions options_;
    std::unique_ptr<ApiKeyManager> api_keys_;
    std::string public_model_id_;
    ResponseStore response_store_;
    JsonlRequestLog request_jsonl_;
    RequestHistory request_history_;
    httplib::Server server_;
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
    std::chrono::steady_clock::time_point start_time_{std::chrono::steady_clock::now()};
};

}
