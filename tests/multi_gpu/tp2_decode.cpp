#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/tp2_rounds.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;
using starlight::targets::qwen3_6::frontend_internal::Tokenizer;
using starlight::targets::qwen3_6::frontend_internal::TokenizerResources;

struct Options {
    std::filesystem::path artifact;
    std::string prompt   = "Hello, world!";
    int tokens           = 64;
    int ctx              = 4096;
    int mtp_k            = 3;
    bool noverify        = false;
    bool fakeaccept      = false;
    int dev0             = 0;
    int dev1             = 1;
    std::uint64_t workspace_bytes = 2ULL * 1024 * 1024 * 1024;
    std::string draft_vocab = "tests/multi_gpu/data/qwen38_draft_vocab_ids.json";
    std::string draft_head_quant = "w8";
    bool use_lookup = false;
    std::string cal_dump;
    bool stream       = false;
    std::string prompt_file;
    std::string prompt_ids_file;
    std::string dump_tokens;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    unsigned long long seed = 0;
    starlight::KvCacheStorage kv_cache = starlight::KvCacheStorage::BFloat16;
    bool no_prefix_cache = false;
    int prefix_cache_capacity = 16384;
    std::string prompt2;
    int repeat = 1;
    bool pf_warm = false;
};

[[noreturn]] void usage() {
    std::cerr << "usage: tp2_decode --artifact <path> [--prompt S] [--tokens N] [--ctx C] "
                 "[--mtp K] [--devices a,b] [--workspace-gb N] [--draft-vocab <path>|--no-draft-vocab] "
                 "[--draft-head-quant <w8|q4>] [--lookup] [--cal-dump DIR] [--stream] [--prompt-file PATH] [--dump-tokens PATH] "
                 "[--temp F] [--top-k N] [--top-p F] [--min-p F] [--presence-penalty F] [--frequency-penalty F] [--seed N] "
                 "[--kv-dtype int8|bf16] [--no-prefix-cache] [--prefix-cache-capacity N] [--prompt2 S] [--repeat N] [--pf-warm]\n";
    std::exit(2);
}

Options parse_options(int argc, char** argv) {
    Options o;
    if (const char* env_lookup = std::getenv("LOOKUP")) {
        if (std::atoi(env_lookup) > 0) o.use_lookup = true;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); }
            return argv[++i];
        };
        if (a == "--artifact") {
            o.artifact = next();
        } else if (a == "--prompt") {
            o.prompt = next();
        } else if (a == "--tokens") {
            o.tokens = std::atoi(next().c_str());
        } else if (a == "--ctx") {
            o.ctx = std::atoi(next().c_str());
        } else if (a == "--mtp") {
            o.mtp_k = std::atoi(next().c_str());
        } else if (a == "--noverify") {
            o.noverify = true;
        } else if (a == "--fakeaccept") {
            o.fakeaccept = true;
        } else if (a == "--temp" || a == "--temperature") {
            o.temperature = std::stof(next());
        } else if (a == "--top-k") {
            o.top_k = std::atoi(next().c_str());
        } else if (a == "--top-p") {
            o.top_p = std::stof(next());
        } else if (a == "--min-p") {
            o.min_p = std::stof(next());
        } else if (a == "--presence-penalty") {
            o.presence_penalty = std::stof(next());
        } else if (a == "--frequency-penalty") {
            o.frequency_penalty = std::stof(next());
        } else if (a == "--seed") {
            o.seed = std::stoull(next());
        } else if (a == "--no-graph") {
        } else if (a == "--cal-dump") {
            o.cal_dump = next();
        } else if (a == "--stream") {
            o.stream = true;
        } else if (a == "--dump-tokens") {
            o.dump_tokens = next();
        } else if (a == "--prompt-file") {
            o.prompt_file = next();
        } else if (a == "--prompt-ids-file") {
            o.prompt_ids_file = next();
        } else if (a == "--lookup") {
            o.use_lookup = true;
        } else if (a == "--no-lookup") {
            o.use_lookup = false;
        } else if (a == "--devices") {
            const std::string d = next();
            const auto c        = d.find(',');
            if (c == std::string::npos) { usage(); }
            o.dev0 = std::atoi(d.substr(0, c).c_str());
            o.dev1 = std::atoi(d.substr(c + 1).c_str());
        } else if (a == "--workspace-gb") {
            o.workspace_bytes =
                static_cast<std::uint64_t>(std::stod(next())) * 1024ULL * 1024ULL * 1024ULL;
        } else if (a == "--draft-vocab") {
            o.draft_vocab = next();
        } else if (a == "--no-draft-vocab") {
            o.draft_vocab = "";
        } else if (a == "--draft-head-quant") {
            o.draft_head_quant = next();
        } else if (a == "--kv-dtype" || a == "--kv-cache") {
            const std::string v = next();
            if (v == "int8" || v == "i8" || v == "q8" || v == "q8_0") {
                o.kv_cache = starlight::KvCacheStorage::Int8Group64;
            } else if (v == "kvarn" || v == "kvarn_k4v2" || v == "k4v2") {
                o.kv_cache = starlight::KvCacheStorage::KvarnK4V2;
            } else {
                o.kv_cache = starlight::KvCacheStorage::BFloat16;
            }
        } else if (a == "--no-prefix-cache") {
            o.no_prefix_cache = true;
        } else if (a == "--prefix-cache-capacity") {
            o.prefix_cache_capacity = std::atoi(next().c_str());
        } else if (a == "--prompt2") {
            o.prompt2 = next();
        } else if (a == "--repeat") {
            o.repeat = std::atoi(next().c_str());
        } else if (a == "--pf-warm") {
            o.pf_warm = true;
        } else {
            usage();
        }
    }
    if (o.artifact.empty()) {
        o.artifact = "/home/alice/models/qwen3_8_27b.ninfer";
    }
    if (o.tokens <= 0 || o.mtp_k < 0 || o.mtp_k > 8 || o.repeat <= 0) { usage(); }
    if (!std::ifstream(o.artifact).good()) {
        std::fprintf(stderr, "SKIPPED-NEEDS-ARTIFACT: %s not present on this box\n",
                     o.artifact.c_str());
        std::exit(77);
    }
    return o;
}

int main(int argc, char** argv) {
    const Options o = parse_options(argc, argv);
    const auto t_start = std::chrono::steady_clock::now();

    std::string prompt = o.prompt;
    if (!o.prompt_file.empty()) {
        std::ifstream pf(o.prompt_file);
        if (!pf.is_open()) {
            std::cerr << "failed to open prompt file: " << o.prompt_file << "\n";
            return 1;
        }
        prompt.assign((std::istreambuf_iterator<char>(pf)),
                      std::istreambuf_iterator<char>());
    }

    TpBackendOptions b_opts;
    b_opts.devices = {o.dev0, o.dev1};
    b_opts.workspace_bytes = o.workspace_bytes;
    b_opts.mtp_k = o.mtp_k;
    b_opts.max_context = o.ctx;
    b_opts.kv_cache = o.kv_cache;
    b_opts.prefix_cache_capacity = o.prefix_cache_capacity;
    b_opts.draft_vocab = o.draft_vocab;
    b_opts.draft_head_quant = o.draft_head_quant;

    auto backend = TpBackend::create(o.artifact.string(), b_opts);

    Tokenizer tokenizer(TokenizerResources{
        .tokenizer_json         = backend->tokenizer_json(),
        .tokenizer_config_json  = backend->tokenizer_config_json(),
        .generation_config_json = backend->generation_config_json(),
    });

    const std::vector<int> prompt_ids = [&] {
        if (!o.prompt_ids_file.empty()) {
            std::ifstream idf(o.prompt_ids_file);
            if (!idf.is_open()) {
                std::cerr << "failed to open prompt-ids file: " << o.prompt_ids_file << "\n";
                std::exit(1);
            }
            std::vector<int> v;
            long t = 0;
            while (idf >> t) { v.push_back(static_cast<int>(t)); }
            std::printf("prompt: %zu ids from %s\n", v.size(), o.prompt_ids_file.c_str());
            return v;
        }
        return tokenizer.encode(prompt);
    }();
    if (prompt_ids.empty()) {
        std::cerr << "tp2_decode: empty prompt encoding\n";
        return 1;
    }
    std::printf("prompt: %d tokens (%s)\n", static_cast<int>(prompt_ids.size()), prompt.c_str());
    std::printf("mode: %s (k=%d), tokens=%d\n", (o.mtp_k > 0) ? "MTP" : "plain TP2 decode", o.mtp_k, o.tokens);

    TpRequestConfig req;
    req.prompt_tokens = prompt_ids;
    req.max_output_tokens = o.tokens;
    req.max_context = o.ctx;
    req.mtp_k = o.mtp_k;
    req.use_lookup = o.use_lookup;
    req.noverify = o.noverify;
    req.fakeaccept = o.fakeaccept;
    req.sampling.temperature       = o.temperature;
    req.sampling.top_k             = o.top_k;
    req.sampling.top_p             = o.top_p;
    req.sampling.min_p             = o.min_p;
    req.sampling.presence_penalty  = o.presence_penalty;
    req.sampling.frequency_penalty = o.frequency_penalty;
    req.sampling.seed              = o.seed;
    req.prefix_cache = !o.no_prefix_cache;

    TokenCallback cb = nullptr;
    if (o.stream) {
        cb = [&](const int* tokens, int count) {
            for (int i = 0; i < count; ++i) {
                if (tokenizer.is_valid_token(tokens[i])) {
                    std::string text = tokenizer.decode_token_bytes(tokens[i], false);
                    std::cout << text << std::flush;
                }
            }
        };
    }

    if (o.pf_warm) {
        TpRequestConfig warm = req;
        warm.prompt_tokens = tokenizer.encode("warm");
        warm.max_output_tokens = 1;
        warm.mtp_k = 0;
        const auto w_t0 = std::chrono::steady_clock::now();
        run_tp2_one_request(*backend, warm, nullptr, {}, false);
        const double w_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w_t0)
                .count();
        std::printf("[pf-warm] first-request init absorbed (%.0f ms)\n", w_ms);
        std::fflush(stdout);
    }

    for (int rep = 0; rep < o.repeat; ++rep) {
        if (o.repeat > 1) {
            std::printf("\n=== [repeat %d/%d] ===\n", rep + 1, o.repeat);
        }
        TpRunStats stats = run_tp2_one_request(*backend, req, cb, {}, !o.stream);

        if (!o.stream) {
            std::printf("prefill: %d tokens in %.3f ms (%.3f t/s %s)\n",
                        stats.prompt_tokens, stats.prefill_ms, stats.prefill_tps,
                        stats.reused_prompt_tokens > 0 ? "effective cached" : "pp");
            std::printf("decoded %d tokens in %.2f s (%.2f t/s)\n", stats.generated_tokens,
                        stats.decode_seconds, stats.decode_tps);
            if (o.mtp_k > 0 && stats.rounds > 0) {
                std::printf("MTP acceptance: %.3f mean a/round | %.1f%% of proposed drafts accepted "
                            "(%ld/%ld) | %.2f tokens/round over %d rounds\n",
                            stats.mean_a_per_round, stats.acceptance_rate * 100.0,
                            stats.accepted_drafts, static_cast<long>(stats.rounds * o.mtp_k),
                            stats.tokens_per_round, stats.rounds);
            }
            std::fflush(stdout);

            std::string output;
            for (int id : prompt_ids) {
                if (tokenizer.is_valid_token(id)) output += tokenizer.decode_token_bytes(id, false);
            }
            for (int id : stats.output_tokens) {
                if (tokenizer.is_valid_token(id)) output += tokenizer.decode_token_bytes(id, false);
            }
            std::printf("---- output ----\n%s\n---- end ----\n", output.c_str());
            std::fflush(stdout);

            if (!o.dump_tokens.empty()) {
                std::ofstream dt(o.dump_tokens, std::ios::trunc);
                if (!dt) {
                    std::fprintf(stderr, "tp2_decode: cannot open --dump-tokens target %s\n",
                                 o.dump_tokens.c_str());
                    return 1;
                }
                const char* kvname =
                    o.kv_cache == starlight::KvCacheStorage::KvarnK4V2
                        ? "kvarn"
                        : (o.kv_cache == starlight::KvCacheStorage::Int8Group64 ? "int8" : "bf16");
                dt << "# kv=" << kvname << " mtp=" << o.mtp_k
                   << " gen=" << o.tokens << " ctx=" << o.ctx
                   << " temp=" << o.temperature << " seed=" << o.seed
                   << " prompt_tokens=" << prompt_ids.size()
                   << " generated=" << stats.output_tokens.size() << "\n";
                for (int id : stats.output_tokens) { dt << id << "\n"; }
                dt.flush();
                if (!dt) {
                    std::fprintf(stderr, "tp2_decode: failed writing --dump-tokens %s\n",
                                 o.dump_tokens.c_str());
                    return 1;
                }
                std::printf("[dump-tokens] %s : %zu ids\n", o.dump_tokens.c_str(),
                            stats.output_tokens.size());
                std::fflush(stdout);
            }

            if (!o.prompt2.empty()) {
                std::vector<int> p2_ids = tokenizer.encode(o.prompt2);
                if (p2_ids.empty()) { std::cerr << "tp2_decode: empty prompt2 encoding\n"; return 1; }
                std::printf("prompt2: %d tokens (prefix-cache=%s)\n", static_cast<int>(p2_ids.size()),
                            o.no_prefix_cache ? "off" : "on");
                TpRequestConfig req2 = req;
                req2.prompt_tokens = p2_ids;
                TpRunStats s2 = run_tp2_one_request(*backend, req2, nullptr, {}, true);
                std::printf("prefill: %d tokens in %.3f ms (%.3f t/s %s)\n",
                            s2.prompt_tokens, s2.prefill_ms, s2.prefill_tps,
                            s2.reused_prompt_tokens > 0 ? "effective cached" : "pp");
                std::printf("decoded2 %d tokens in %.2f s (%.2f t/s)\n", s2.generated_tokens,
                            s2.decode_seconds, s2.decode_tps);
                if (o.mtp_k > 0 && s2.rounds > 0) {
                    std::printf("MTP acceptance2: %.3f mean a/round | %.1f%% of proposed drafts accepted "
                                "| %.2f tokens/round over %d rounds\n",
                                s2.mean_a_per_round, s2.acceptance_rate * 100.0, s2.tokens_per_round, s2.rounds);
                }
                std::string out2;
                for (int id : p2_ids) { if (tokenizer.is_valid_token(id)) out2 += tokenizer.decode_token_bytes(id, false); }
                for (int id : s2.output_tokens) { if (tokenizer.is_valid_token(id)) out2 += tokenizer.decode_token_bytes(id, false); }
                std::printf("---- output2 ----\n%s\n---- end2 ----\n", out2.c_str());
                std::fflush(stdout);
            }
        } else {
            std::cout << std::endl;
            std::fprintf(stderr, "\ndecoded %d tokens in %.2f s (%.2f t/s)\n", stats.generated_tokens,
                         stats.decode_seconds, stats.decode_tps);
            if (o.mtp_k > 0 && stats.rounds > 0) {
                std::fprintf(stderr, "MTP acceptance: %.3f mean a/round | %.1f%% of proposed drafts accepted "
                                     "(%ld/%ld) | %.2f tokens/round over %d rounds\n",
                             stats.mean_a_per_round, stats.acceptance_rate * 100.0,
                             stats.accepted_drafts, static_cast<long>(stats.rounds * o.mtp_k),
                             stats.tokens_per_round, stats.rounds);
            }
        }
    }

    const double t_total =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("total wall time: %.2f s\n", t_total);
    return 0;
}
