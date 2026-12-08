#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/tp2_rounds.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <cassert>
#include <fstream>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;
using starlight::targets::qwen3_6::frontend_internal::Tokenizer;
using starlight::targets::qwen3_6::frontend_internal::TokenizerResources;

int main(int argc, char** argv) {
    std::filesystem::path artifact_path = "/home/alice/models/qwen3_8_27b.ninfer";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--artifact" && i + 1 < argc) {
            artifact_path = argv[++i];
        }
    }

    if (!std::filesystem::exists(artifact_path)) {
        std::cerr << "Artifact not found at " << artifact_path << "; skipping GPU test.\n";
        return 77;
    }

    {
        std::ifstream mi("/proc/meminfo");
        std::string k; std::string u; unsigned long long avail_kb = 0;
        while (mi >> k >> avail_kb >> u) {
            if (k.rfind("MemAvailable:", 0) == 0) break;
            avail_kb = 0;
        }
        constexpr unsigned long long kMinAvailKiB = 20ull * 1024 * 1024;
        if (avail_kb != 0 && avail_kb < kMinAvailKiB) {
            std::printf("SKIP: MemAvailable %llu MiB < %llu MiB floor (double-artifact staging "
                        "would bad_alloc); rerun when host has headroom.\n",
                        avail_kb / 1024, kMinAvailKiB / 1024);
            return 77;
        }
    }

    std::cout << "[test_tp2_interleaved_prefill] Running Phase P2 exactness test with artifact: "
              << artifact_path << "\n";

    std::string sentence = "The exploration of deep space presents unprecedented engineering and scientific challenges. ";
    std::string full_prompt;
    while (full_prompt.size() < 60000) {
        full_prompt += sentence;
    }

    constexpr int kMtpK = 3;
    constexpr int kMaxContext = 16384;
    std::string draft_vocab = "tests/multi_gpu/data/qwen38_draft_vocab_ids.json";

    std::vector<int> prompt_tokens;
    {
        TpBackendOptions init_opts;
        init_opts.devices = {0, 1};
        init_opts.mtp_k = kMtpK;
        init_opts.max_context = kMaxContext;
        init_opts.prefix_cache_capacity = 16384;
        init_opts.draft_vocab = draft_vocab;

        auto temp_backend = TpBackend::create(artifact_path.string(), init_opts);
        Tokenizer tokenizer(TokenizerResources{
            .tokenizer_json         = temp_backend->tokenizer_json(),
            .tokenizer_config_json  = temp_backend->tokenizer_config_json(),
            .generation_config_json = temp_backend->generation_config_json(),
        });
        auto raw_tokens = tokenizer.encode(full_prompt);
        if (raw_tokens.size() < 12000) {
            while (raw_tokens.size() < 12000) {
                raw_tokens.insert(raw_tokens.end(), raw_tokens.begin(), raw_tokens.begin() + std::min<size_t>(raw_tokens.size(), 12000 - raw_tokens.size()));
            }
        }
        prompt_tokens.assign(raw_tokens.begin(), raw_tokens.begin() + 12000);
        std::cout << "[test_tp2_interleaved_prefill] Prepared prompt of length " << prompt_tokens.size() << " tokens.\n";
    }

    std::vector<int> out1_tokens;
    std::vector<int> first_drafts_1, first_drafts_2;
    {
        std::cout << "[test_tp2_interleaved_prefill] Pass 1: P=16384 (plen <= P path)...\n";
        TpBackendOptions b_opts1;
        b_opts1.devices = {0, 1};
        b_opts1.mtp_k = kMtpK;
        b_opts1.max_context = kMaxContext;
        b_opts1.prefix_cache_capacity = 16384;
        b_opts1.draft_vocab = draft_vocab;
        b_opts1.kv_cache = starlight::KvCacheStorage::Int8Group64;

        auto backend1 = TpBackend::create(artifact_path.string(), b_opts1);

        TpRequestConfig req1;
        req1.prompt_tokens = prompt_tokens;
        req1.max_output_tokens = 96;
        req1.max_context = kMaxContext;
        req1.sampling.temperature = 0.0f;
        req1.prefix_cache = false;

        auto stats1 = run_tp2_one_request(*backend1, req1, nullptr, starlight::CancellationView{});
        out1_tokens = stats1.output_tokens;
        first_drafts_1 = stats1.first_drafts;
        std::cout << "[test_tp2_interleaved_prefill] Pass 1 generated " << out1_tokens.size()
                  << " token(s), first=" << (out1_tokens.empty() ? -1 : out1_tokens[0])
                  << ", acceptance=" << stats1.acceptance_rate
                  << ", drafts=[";
        for (int d : stats1.first_drafts) std::cout << d << " ";
        std::cout << "]\n";
    }

    std::vector<int> out2_tokens;
    {
        std::cout << "[test_tp2_interleaved_prefill] Pass 2: P=4096 (plen > P interleaved path)...\n";
        TpBackendOptions b_opts2;
        b_opts2.devices = {0, 1};
        b_opts2.mtp_k = kMtpK;
        b_opts2.max_context = kMaxContext;
        b_opts2.prefix_cache_capacity = 4096;
        b_opts2.draft_vocab = draft_vocab;
        b_opts2.kv_cache = starlight::KvCacheStorage::Int8Group64;

        auto backend2 = TpBackend::create(artifact_path.string(), b_opts2);

        TpRequestConfig req2;
        req2.prompt_tokens = prompt_tokens;
        req2.max_output_tokens = 96;
        req2.max_context = kMaxContext;
        req2.sampling.temperature = 0.0f;
        req2.prefix_cache = false;

        auto stats2 = run_tp2_one_request(*backend2, req2, nullptr, starlight::CancellationView{});
        out2_tokens = stats2.output_tokens;
        first_drafts_2 = stats2.first_drafts;
        std::cout << "[test_tp2_interleaved_prefill] Pass 2 generated " << out2_tokens.size()
                  << " token(s), first=" << (out2_tokens.empty() ? -1 : out2_tokens[0])
                  << ", acceptance=" << stats2.acceptance_rate
                  << ", drafts=[";
        for (int d : stats2.first_drafts) std::cout << d << " ";
        std::cout << "]\n";
    }

    if (out1_tokens.empty() || out2_tokens.empty()) {
        std::cerr << "FAIL: Pass 1 or Pass 2 produced empty output\n";
        return 1;
    }

    if (out1_tokens.size() != out2_tokens.size()) {
        std::cerr << "FAIL: Output length mismatch: Pass 1 " << out1_tokens.size()
                  << ", Pass 2 " << out2_tokens.size() << "\n";
        return 1;
    }
    for (std::size_t i = 0; i < out1_tokens.size(); ++i) {
        if (out1_tokens[i] != out2_tokens[i]) {
            std::cerr << "FAIL: Token mismatch at index " << i << ": Pass 1 (plen <= P) produced "
                      << out1_tokens[i] << ", Pass 2 (plen > P interleaved) produced "
                      << out2_tokens[i] << "\n";
            return 1;
        }
    }

    if (first_drafts_1 != first_drafts_2) {
        std::cerr << "FAIL: Round-0 draft mismatch: Pass 1 [";
        for (int d : first_drafts_1) std::cerr << d << " ";
        std::cerr << "] vs Pass 2 [";
        for (int d : first_drafts_2) std::cerr << d << " ]\n";
        return 1;
    }

    std::cout << "tp2_interleaved_prefill: all checks passed (" << out1_tokens.size()
              << " tokens + " << first_drafts_1.size() << " round-0 drafts identical)\n";
    return 0;
}
