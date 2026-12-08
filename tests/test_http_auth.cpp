#include "serve/http_server.h"
#include "serve/api_keys.h"
#include "serve/serve_options.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace starlight::serve;
using Json = nlohmann::json;

int check(bool condition, const std::string& message) {
    if (condition) {
        return 0;
    }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

class ScopedServer {
public:
    explicit ScopedServer(ServeOptions options) {
        std::srand(static_cast<unsigned>(std::chrono::steady_clock::now().time_since_epoch().count()));
        for (int retry = 0; retry < 20; ++retry) {
            options.port = 30000 + (std::rand() % 25000);
            server_ = std::make_unique<HttpServer>(options);
            if (server_->bind()) {
                port_ = options.port;
                break;
            }
            server_.reset();
        }
        if (!server_) {
            throw std::runtime_error("failed to bind HttpServer after retries");
        }

        thread_ = std::thread([this] { server_->listen(); });

        httplib::Client client("127.0.0.1", port_);
        client.set_connection_timeout(2);
        client.set_read_timeout(2);
        bool ready = false;
        for (int i = 0; i < 100; ++i) {
            auto res = client.Get("/health");
            if (res && res->status == 200) {
                ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!ready) {
            server_->stop();
            if (thread_.joinable()) thread_.join();
            throw std::runtime_error("ScopedServer failed to become responsive on port " + std::to_string(port_));
        }
    }

    ~ScopedServer() {
        if (server_) {
            server_->stop();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    [[nodiscard]] int port() const noexcept { return port_; }

private:
    int port_ = 0;
    std::unique_ptr<HttpServer> server_;
    std::thread thread_;
};

int test_unauthenticated_server() {
    int failures = 0;
    ServeOptions opts;
    opts.host = "127.0.0.1";
    opts.api_key.clear();
    opts.api_keys_file.clear();

    ScopedServer server(opts);
    httplib::Client client("127.0.0.1", server.port());
    client.set_connection_timeout(3);
    client.set_read_timeout(3);

    auto health_res = client.Get("/health");
    failures += check(health_res && health_res->status == 200, "/health must return 200");

    auto dash_res = client.Get("/dashboard");
    failures += check(dash_res && dash_res->status == 200, "/dashboard shell must return 200 without auth");
    failures += check(dash_res && dash_res->get_header_value("Content-Type").find("text/html") != std::string::npos,
                      "/dashboard Content-Type must be text/html");
    failures += check(dash_res && dash_res->body.find("Starlight") != std::string::npos,
                      "/dashboard body must contain dashboard markup");

    auto entries_res = client.Get("/v1/dashboard/entries");
    failures += check(entries_res && entries_res->status == 503, "unattached /v1/dashboard/entries must 503");
    failures += check(entries_res && entries_res->body.find(R"("loading")") != std::string::npos,
                      "503 body must be {\"error\":\"loading\"}");

    auto summary_res = client.Get("/v1/dashboard/summary");
    failures += check(summary_res && summary_res->status == 503, "unattached /v1/dashboard/summary must 503");

    auto chat_res = client.Post("/v1/chat/completions", "{}", "application/json");
    failures += check(chat_res && chat_res->status == 503, "unattached /v1/chat/completions must 503");

    auto keys_res = client.Get("/v1/keys");
    failures += check(keys_res && keys_res->status == 403, "/v1/keys without master key must 403");

    return failures;
}

int test_authenticated_server_and_key_lifecycle() {
    int failures = 0;
    const std::string tmp_keys_path = "/tmp/starlight_test_keys_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";

    ServeOptions opts;
    opts.host = "127.0.0.1";
    opts.api_key = "master_key_secret_xyz";
    opts.api_keys_file = tmp_keys_path;
    opts.enable_cors = true;

    {
        ScopedServer server(opts);
        httplib::Client client("127.0.0.1", server.port());
        client.set_connection_timeout(3);
        client.set_read_timeout(3);

        auto health_res = client.Get("/health");
        failures += check(health_res && health_res->status == 200, "/health must remain auth-exempt");

        auto dash_noauth = client.Get("/dashboard");
        failures += check(dash_noauth && dash_noauth->status == 200, "/dashboard shell must be auth-exempt");

        auto entries_noauth = client.Get("/v1/dashboard/entries");
        failures += check(entries_noauth && entries_noauth->status == 401, "/v1/dashboard/entries without key must 401");

        httplib::Headers bad_headers = {{"Authorization", "Bearer invalid_key"}};
        auto entries_bad = client.Get("/v1/dashboard/entries", bad_headers);
        failures += check(entries_bad && entries_bad->status == 401, "invalid key must 401");

        httplib::Headers master_headers = {{"Authorization", "Bearer master_key_secret_xyz"}};
        auto entries_master = client.Get("/v1/dashboard/entries", master_headers);
        failures += check(entries_master && entries_master->status == 503, "master key on unattached server must 503");
        failures += check(entries_master && entries_master->body.find(R"("loading")") != std::string::npos,
                          "pre-attach body must be {\"error\":\"loading\"}");

        auto keys_list_res = client.Get("/v1/keys", master_headers);
        failures += check(keys_list_res && keys_list_res->status == 200, "master key GET /v1/keys must 200");
        if (keys_list_res) {
            Json keys_json = Json::parse(keys_list_res->body, nullptr, false);
            failures += check(keys_json.contains("keys") && keys_json["keys"].is_array() && keys_json["keys"].empty(),
                              "initial keys list must be empty array");
        }

        auto create_bad = client.Post("/v1/keys", master_headers, "{}", "application/json");
        failures += check(create_bad && create_bad->status == 400, "POST /v1/keys without name must 400");

        auto create_res = client.Post("/v1/keys", master_headers, R"({"name":"test-worker"})", "application/json");
        failures += check(create_res && create_res->status == 201, "POST /v1/keys with name must 201");
        std::string created_id;
        std::string created_secret;
        if (create_res && create_res->status == 201) {
            Json created_json = Json::parse(create_res->body, nullptr, false);
            failures += check(created_json.value("name", "") == "test-worker", "created key name match");
            created_id = created_json.value("id", "");
            created_secret = created_json.value("secret", "");
            failures += check(!created_id.empty() && !created_secret.empty(), "created key id and secret non-empty");
            failures += check(created_secret.rfind("starlight_", 0) == 0, "secret must start with starlight_");
        }

        auto keys_list_after = client.Get("/v1/keys", master_headers);
        failures += check(keys_list_after && keys_list_after->status == 200, "GET /v1/keys after creation must 200");
        if (keys_list_after) {
            failures += check(!created_secret.empty() && keys_list_after->body.find(created_secret) == std::string::npos,
                              "GET /v1/keys MUST NEVER leak the secret");
            failures += check(keys_list_after->body.find("sha256") == std::string::npos,
                              "GET /v1/keys MUST NEVER serialize sha256 hashes");
        }

        if (!created_secret.empty()) {
            httplib::Headers stored_headers = {{"Authorization", "Bearer " + created_secret}};
            auto stored_get_keys = client.Get("/v1/keys", stored_headers);
            failures += check(stored_get_keys && stored_get_keys->status == 403, "stored key GET /v1/keys must 403");

            auto stored_post_keys = client.Post("/v1/keys", stored_headers, R"({"name":"sub-key"})", "application/json");
            failures += check(stored_post_keys && stored_post_keys->status == 403, "stored key POST /v1/keys must 403");

            httplib::Headers stored_xapi_headers = {{"x-api-key", created_secret}};
            auto stored_xapi_post = client.Post("/v1/keys", stored_xapi_headers, R"({"name":"sub-key"})", "application/json");
            failures += check(stored_xapi_post && stored_xapi_post->status == 403, "stored x-api-key POST /v1/keys must 403");

            auto stored_entries = client.Get("/v1/dashboard/entries", stored_headers);
            failures += check(stored_entries && stored_entries->status == 503,
                              "stored key on data endpoint must authenticate and hit 503 pre-attach");

            auto revoke_res = client.Delete("/v1/keys/" + created_id, master_headers);
            failures += check(revoke_res && revoke_res->status == 200, "DELETE /v1/keys/<id> must 200");
            if (revoke_res) {
                Json revoke_json = Json::parse(revoke_res->body, nullptr, false);
                failures += check(revoke_json.value("deleted", false) == true, "deleted: true in response");
            }

            auto revoke_bad = client.Delete("/v1/keys/nonexistent", master_headers);
            failures += check(revoke_bad && revoke_bad->status == 404, "DELETE /v1/keys/nonexistent must 404");

            auto revoked_attempt = client.Get("/v1/dashboard/entries", stored_headers);
            failures += check(revoked_attempt && revoked_attempt->status == 401,
                              "revoked key must immediately return 401");
        }

        auto cors_res = client.Options("/v1/dashboard/entries");
        failures += check(cors_res && cors_res->status == 204, "CORS preflight OPTIONS must 204");
        failures += check(cors_res && cors_res->get_header_value("Access-Control-Allow-Origin") == "*",
                          "CORS Access-Control-Allow-Origin must be *");
    }

    if (std::filesystem::exists(tmp_keys_path)) {
        std::filesystem::remove(tmp_keys_path);
    }

    return failures;
}

int test_no_dashboard_flag() {
    int failures = 0;
    ServeOptions opts;
    opts.host = "127.0.0.1";
    opts.no_dashboard = true;

    ScopedServer server(opts);
    httplib::Client client("127.0.0.1", server.port());
    client.set_connection_timeout(3);
    client.set_read_timeout(3);

    auto dash_res = client.Get("/dashboard");
    failures += check(dash_res && dash_res->status == 404, "--no-dashboard must cause /dashboard to 404");

    auto entries_res = client.Get("/v1/dashboard/entries");
    failures += check(entries_res && entries_res->status == 404, "--no-dashboard must cause /v1/dashboard/entries to 404");

    return failures;
}

}

int main() {
    int failures = 0;
    std::cout << "Running HTTP auth, dashboard, and pre-attach tests...\n";

    failures += test_unauthenticated_server();
    failures += test_authenticated_server_and_key_lifecycle();
    failures += test_no_dashboard_flag();

    if (failures == 0) {
        std::cout << "PASS: all HTTP auth, dashboard, and pre-attach tests passed cleanly.\n";
        return 0;
    }
    std::cerr << "FAILED with " << failures << " error(s).\n";
    return 1;
}
