#include "product/load_progress/load_progress.h"
#include "core/multi_gpu/tp_env.h"
#include "serve/console_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"
#include "serve/serves_table.h"
#include "serve/stop_request.h"
#include "starlight/ops/speculative_keep.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::atomic<starlight::serve::HttpServer*> g_server{nullptr};

void handle_signal(int) {
    starlight::serve::request_process_stop();
    starlight::serve::HttpServer* server = g_server.load();
    if (server != nullptr) { server->stop(); }
}

std::string format_bytes(std::size_t bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream out;
    out << std::fixed << std::setprecision(2);
    if (static_cast<double>(bytes) >= kGiB) {
        out << static_cast<double>(bytes) / kGiB << " GiB";
    } else {
        out << static_cast<double>(bytes) / kMiB << " MiB";
    }
    return out.str();
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--print-serves") {
            std::cout << starlight::serve::serves_table_dump(starlight::serve::serves_table());
            return 0;
        }
        if (argc >= 3 && std::string_view(argv[1]) == "--check-serves") {
            std::vector<char*> start_args;
            start_args.push_back(argv[0]);
            for (int i = 2; i < argc; ++i) { start_args.push_back(argv[i]); }
            const auto why = starlight::serve::serves_argv_refusal(static_cast<int>(start_args.size()), start_args.data());
            nlohmann::json verdict = {{"serves", !why.has_value()}};
            if (why) { verdict["why"] = *why; }
            std::cout << verdict.dump() << "\n";
            return why ? 3 : 0;
        }
        starlight::serve::ServeOptions options = starlight::serve::parse_serve_options(argc, argv);
        if (options.help_requested) {
            std::cout << starlight::serve::serve_usage_text(argv[0]);
            return 0;
        }

        std::string exposed_master_key;
        if (options.expose) {
            if (options.api_keys_file.empty()) {
                const char* home = std::getenv("HOME");
                if (home != nullptr && *home != '\0') {
                    options.api_keys_file = std::string(home) + "/.starlight/serve-api-keys.json";
                } else {
                    options.api_keys_file = ".starlight/serve-api-keys.json";
                }
            }
            exposed_master_key = starlight::serve::generate_api_key_secret();
            options.api_key = exposed_master_key;
        }

        using Clock = std::chrono::steady_clock;
        starlight::serve::HttpServer server(options);
        if (!server.bind()) {
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Error,
                                             "failed to bind " + options.host + ':' +
                                                 std::to_string(options.port));
            return 1;
        }
        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                                            "request queue: " + std::to_string(options.max_concurrency) + " running, up to " +
                                                std::to_string(options.max_pending_requests) + " waiting, a waiting request is dropped after " +
                                                std::to_string(options.pending_timeout_ms / 1000) + " s");

        if (options.spec_keep_p.has_value()) {
            char keep_text[32];
            std::snprintf(keep_text, sizeof keep_text, "%.9g", static_cast<double>(*options.spec_keep_p));
            ::setenv(starlight::ops::kSpeculativeKeepEnv, keep_text, 1);
        }
        {
            const float keep = starlight::ops::speculative_keep_p();
            std::ostringstream keep_line;
            if (keep > 0.0f) {
                keep_line << "relaxed acceptance ON (--spec-keep-p " << keep
                          << "): a sampled word the MTP head guessed is also kept when the full model gives it at least "
                          << keep << " (greedy requests and DFlash2 drafts never change; --spec-keep-p 0 turns it off)";
            } else {
                keep_line << "relaxed acceptance OFF (exact drafting is mandatory; confidence mode is retired)";
            }
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, keep_line.str());
        }
        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, "loading model...");
        auto load_progress_options        = starlight::product::stderr_load_progress_options();
        load_progress_options.line_prefix = [] {
            return starlight::serve::current_console_log_prefix(starlight::serve::ConsoleLogLevel::Info);
        };
        starlight::product::LoadProgressRenderer load_progress(std::cerr,
                                                            std::move(load_progress_options));
        const auto load_start = Clock::now();
        starlight::serve::GenerationService service(options, load_progress.callback());
        server.attach(service);
        std::ostringstream loaded;
        loaded << "model loaded in "
               << std::chrono::duration<double>(Clock::now() - load_start).count() << " s";
        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, loaded.str());
        const starlight::LoadSummary load = service.load_summary();
        if (const std::string weights = load.weights_id; !weights.empty()) {
            std::ostringstream identity;
            identity << "load: identity " << load.model_id << '/' << weights;
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                                             identity.str());
        }
        if (const std::string tally = load.format_tally; !tally.empty()) {
            std::ostringstream formats;
            formats << "load: formats " << tally;
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, formats.str());
        }
        if (load.host_mapped_bytes != 0) {
            std::ostringstream mapped;
            mapped << "load: host_mapped_bytes " << load.host_mapped_bytes
                   << " (VRAM delta 0, zero-copy device alias)";
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                                             mapped.str());
        }
        {
            std::ostringstream routes;
            routes << "load: routes q3_mma_prefill="
                   << (starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true) ? "on" : "off")
                   << " tp_t1_gemv_q4="
                   << (starlight::env_flag("STARLIGHT_TP_T1_GEMV_Q4", true) ? "on" : "off");
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, routes.str());
        }
        for (const auto& row : load.consumed_provenance) {
            std::ostringstream prov;
            prov << "load: provenance " << row
                 << " (R4-32(a) consumed-with-verdict; LOADED-AND-READ, retires the (b) "
                    "exemption)";
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, prov.str());
        }

        const starlight::MemorySummary memory = service.memory_summary();
        std::ostringstream capacity;
        capacity << "KV capacity "
                 << (memory.kv_capacity_mode == starlight::KvCapacityMode::Automatic ? "auto"
                                                                                  : "explicit");
        if (memory.kv_capacity_mode_rewritten) {
            capacity << "->" << (memory.kv_capacity_effective_mode ==
                                                 starlight::KvCapacityMode::Automatic
                                             ? "auto"
                                             : "explicit_materialized");
        }
        capacity << " resolved=" << memory.kv_capacity
                 << " tokens pages=" << memory.kv_capacity_page_groups << '/'
                 << memory.kv_capacity_max_page_groups
                 << " runtime=" << format_bytes(memory.runtime_reservation_bytes)
                 << " free-after-weights=" << format_bytes(memory.available_after_weights_bytes)
                 << " free-after-startup=" << format_bytes(memory.available_after_startup_bytes)
                 << " headroom=" << format_bytes(memory.kv_capacity_headroom_bytes)
                 << " slack=" << format_bytes(memory.planned_slack_bytes)
                 << " graphs=" << format_bytes(memory.cuda_graph_observed_bytes) << '/'
                 << format_bytes(memory.cuda_graph_allowance_bytes);
        if (memory.kv_host_page_groups != 0) {
            capacity << " kv-host-tier=" << memory.kv_host_page_groups << " page-groups ("
                     << memory.kv_host_page_groups * 64U << " tokens, " << format_bytes(memory.kv_host_bytes)
                     << " pinned host)";
        }
        if (options.enable_vision) {
            const starlight::MediaCacheSummary media = service.media_cache_summary();
            capacity << " media-workers=" << media.preprocess_threads
                     << " media-cache=" << format_bytes(media.capacity_bytes)
                     << " media-live=" << format_bytes(media.live_capacity_bytes);
        }
        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, capacity.str());

        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, "warming up...");
        try {
            service.warmup();
        } catch (const std::exception& exception) {
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Error, exception.what());
            return 1;
        }

        g_server.store(&server);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        std::ostringstream listening;
        listening << "listening on http://" << options.host << ':' << options.port
                  << " (model id: " << server.public_model_id()
                  << ", auth: " << (options.api_key.empty() ? "disabled" : "bearer") << ')';
        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info, listening.str());

        if (options.expose) {
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "============================================================");
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "Server URL:    http://" + options.host + ":" + std::to_string(options.port));
            if (!options.no_dashboard) {
                starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                    "Dashboard URL: http://" + options.host + ":" + std::to_string(options.port) + "/dashboard");
            }
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "Master API Key (save now, never shown again):");
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "  " + exposed_master_key);
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "Key file:      " + options.api_keys_file);
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "WAN guidance:  Recommended via Tailscale (mesh-encrypted, no port forward).");
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "               If using public internet, terminate TLS via reverse proxy (Caddy/nginx).");
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "============================================================");
        } else if (!options.api_keys_file.empty()) {
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Info,
                "key management: active with store at " + options.api_keys_file);
        }

        const bool ok = server.listen();
        g_server.store(nullptr);
        if (!ok) {
            starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Error,
                                             "failed to bind " + options.host + ':' +
                                                 std::to_string(options.port));
            return 1;
        }
        return 0;
    } catch (const std::exception& exception) {
        starlight::serve::write_console_log(starlight::serve::ConsoleLogLevel::Error, exception.what());
        std::cerr << starlight::serve::serve_usage_text(argv[0]);
        return 1;
    }
}
