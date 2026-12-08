#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/tp2_rounds.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>
#include <memory>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;
using starlight::targets::qwen3_6::frontend_internal::Tokenizer;
using starlight::targets::qwen3_6::frontend_internal::TokenizerResources;

namespace {

struct Options {
    std::string artifact;
    std::string prompt_a = "The capital of France is";
    std::string prompt_b = "Write a haiku about the sea.";
    std::string ids_a;
    std::string ids_b;
    int tokens = 48;
    int mtp_k = 0;
    std::string kv_dtype = "kvarn";
    int ctx = 4096;
    int dev0 = 0;
    int dev1 = 1;
    std::uint64_t workspace_bytes = 2ULL * 1024 * 1024 * 1024;
};

Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--artifact") o.artifact = next();
        else if (a == "--prompt-a") o.prompt_a = next();
        else if (a == "--prompt-b") o.prompt_b = next();
        else if (a == "--prompt-a-ids") o.ids_a = next();
        else if (a == "--prompt-b-ids") o.ids_b = next();
        else if (a == "--tokens") o.tokens = std::atoi(next().c_str());
        else if (a == "--mtp") o.mtp_k = std::atoi(next().c_str());
        else if (a == "--kv-dtype") o.kv_dtype = next();
        else if (a == "--ctx") o.ctx = std::atoi(next().c_str());
        else if (a == "--dev0") o.dev0 = std::atoi(next().c_str());
        else if (a == "--dev1") o.dev1 = std::atoi(next().c_str());
    }
    return o;
}

static void dump_tokens(const std::string& path, const std::vector<int>& toks) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot open dump path '%s' (does the directory exist?)\n",
                     path.c_str());
        return;
    }
    for (int t : toks) fprintf(f, "%d\n", t);
    fclose(f);
}

std::set<std::string> phase_dump_names(const std::filesystem::path& dir) {
    std::set<std::string> names;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        if (n.size() > 4 && n[0] == 'B' && (n[1] == '1' || n[1] == '4' || n[1] == '5') && n[2] == '_' && n.compare(n.size() - 4, 4, ".bin") == 0) names.insert(n);
    }
    return names;
}

std::vector<int> run_reference(TpBackend& backend, const std::vector<int>& ids, int tokens, int mtp_k = 0);

std::vector<int> run_single(TpBackend& backend, const std::vector<int>& ids,
                            int tokens, int mtp_k = 0) {
    TpRequestConfig req;
    req.prompt_tokens = ids;
    req.max_output_tokens = tokens;
    req.max_context = getenv("STARLIGHT_MB_REF_CTX") ? atoi(getenv("STARLIGHT_MB_REF_CTX")) : 4096;
    req.mtp_k = mtp_k;
    req.prefix_cache = getenv("STARLIGHT_MB_REF_PREFIX") != nullptr;
    std::vector<int> out;
    TokenCallback cb = [&](const int* toks, int count) {
        for (int i = 0; i < count; ++i) out.push_back(toks[i]);
    };
    run_tp2_one_request(backend, req, cb, {}, false);
    return out;
}

std::vector<int> run_reference(TpBackend& backend, const std::vector<int>& ids, int tokens, int mtp_k) {
    const char* gate_dir = getenv("STARLIGHT_MB_PHASEGATE");
    if (gate_dir == nullptr) return run_single(backend, ids, tokens, mtp_k);
    const std::filesystem::path dir(gate_dir);
    const std::set<std::string> before = phase_dump_names(dir);
    std::vector<int> out = run_single(backend, ids, tokens, mtp_k);
    int renamed = 0;
    for (const std::string& n : phase_dump_names(dir)) {
        if (before.count(n) != 0) continue;
        std::error_code ec;
        std::filesystem::rename(dir / n, dir / ("R" + n.substr(1)), ec);
        if (ec) std::fprintf(stderr, "ERROR: cannot retag the reference dump %s: %s\n", n.c_str(), ec.message().c_str());
        else ++renamed;
    }
    std::printf("[phase-gate] reference run: %d dump file(s) retagged B -> R\n", renamed);
    return out;
}

}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    Options o = parse_options(argc, argv);
    if (o.artifact.empty()) {
        o.artifact = "/home/alice/models/qwen3_8_27b.ninfer";
    }
    if (o.artifact.empty()) {
        std::printf("usage: %s --artifact <path> [options]\n", argv[0]);
        return 2;
    }
    if (std::FILE* probe = std::fopen(o.artifact.c_str(), "rb")) {
        std::fclose(probe);
    } else {
        std::fprintf(stderr, "SKIPPED-NEEDS-ARTIFACT: %s not present on this box\n",
                     o.artifact.c_str());
        return 77;
    }
    TpBackendOptions b_opts;
    b_opts.devices = {o.dev0, o.dev1};
    b_opts.workspace_bytes = o.workspace_bytes;
    if (const char* e = getenv("STARLIGHT_TEST_WS_BYTES")) { b_opts.workspace_bytes = std::strtoull(e, nullptr, 10); }
    b_opts.mtp_k = o.mtp_k;
    b_opts.max_context = o.ctx;
    b_opts.kv_capacity = o.ctx;
    if (o.kv_dtype == "i8") {
        b_opts.kv_cache = starlight::KvCacheStorage::Int8Group64;
    } else if (o.kv_dtype == "bf16") {
        b_opts.kv_cache = starlight::KvCacheStorage::BFloat16;
    } else if (o.kv_dtype == "kvarn_k5v4") {
        b_opts.kv_cache = starlight::KvCacheStorage::KvarnK5V4;
    } else if (o.kv_dtype == "kvarn_k4v4") {
        b_opts.kv_cache = starlight::KvCacheStorage::KvarnK4V4;
    } else {
        b_opts.kv_cache = starlight::KvCacheStorage::KvarnK4V2;
    }
    b_opts.max_concurrency = 2;
    auto backend = TpBackend::create(o.artifact, b_opts);

    Tokenizer tok(TokenizerResources{
        .tokenizer_json         = backend->tokenizer_json(),
        .tokenizer_config_json  = backend->tokenizer_config_json(),
        .generation_config_json = backend->generation_config_json(),
    });

    const std::string prompts[2] = {o.prompt_a, o.prompt_b};
    auto load_ids = [](const std::string& path) -> std::vector<int> {
        FILE* fp = fopen(path.c_str(), "r");
        if (!fp) {
            std::fprintf(stderr, "ERROR: cannot open token-id file '%s'\n", path.c_str());
            std::exit(2);
        }
        std::vector<int> v;
        long t = 0;
        while (fscanf(fp, "%ld", &t) == 1) { v.push_back(static_cast<int>(t)); }
        fclose(fp);
        std::printf("[ids] %s : %zu ids\n", path.c_str(), v.size());
        return v;
    };
    std::vector<std::vector<int>> ids(2);
    for (int i = 0; i < 2; ++i) {
        if (i == 0 && !o.ids_a.empty()) { ids[0] = load_ids(o.ids_a); continue; }
        if (i == 1 && !o.ids_b.empty()) { ids[1] = load_ids(o.ids_b); continue; }
        const auto e = tok.encode(prompts[i]);
        ids[i].assign(e.begin(), e.end());
    }

    const bool seq_first = getenv("STARLIGHT_MB_SEQ_FIRST") != nullptr;
    auto lane_tokens = [&](int i) {
        return (i == 0 && getenv("STARLIGHT_LANE0_TOKENS")) ? atoi(getenv("STARLIGHT_LANE0_TOKENS")) : o.tokens;
    };
    std::vector<std::vector<int>> seq_out(2);
    if (seq_first) {
        for (int i = 0; i < 2; ++i) seq_out[i] = run_reference(*backend, ids[static_cast<std::size_t>(i)], lane_tokens(i), o.mtp_k);
    }

    std::vector<TpRequestConfig> reqs(2);
    std::vector<std::vector<int>> batched_out(2);
    std::vector<TokenCallback> cbs(2);
    for (int i = 0; i < 2; ++i) {
        reqs[i].prompt_tokens = ids[i];
        reqs[i].max_output_tokens = o.tokens;
        if (i == 0 && getenv("STARLIGHT_LANE0_TOKENS")) reqs[0].max_output_tokens = atoi(getenv("STARLIGHT_LANE0_TOKENS"));
        reqs[i].max_context = o.ctx;
        reqs[i].mtp_k = o.mtp_k;
        reqs[i].prefix_cache = false;
        cbs[i] = [i, &batched_out](const int* toks, int count) {
            for (int j = 0; j < count; ++j) batched_out[static_cast<std::size_t>(i)].push_back(toks[j]);
        };
    }
    auto t0 = std::chrono::steady_clock::now();
    auto bstats = run_tp2_requests_batched(*backend, reqs, cbs, {}, false);
    if (const char* dd = getenv("STARLIGHT_DUMP_BATCHED")) {
        for (int i = 0; i < 2; ++i) {
            std::string fp = std::string(dd) + "/batched_mtp_lane" + std::to_string(i) + ".txt";
            dump_tokens(fp, batched_out[static_cast<std::size_t>(i)]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    const double batched_s = std::chrono::duration<double>(t1 - t0).count();
    int total_batched = 0;
    for (int i = 0; i < 2; ++i) total_batched += bstats[static_cast<std::size_t>(i)].generated_tokens;
    std::printf("[batched] 2 lanes finished in %.1fs, %d tokens total\n", batched_s, total_batched);

    if (const char* only = getenv("STARLIGHT_SEQ_ONLY")) {
        for (int i = 0; i < 2; ++i) {
            const auto m = run_reference(*backend, ids[static_cast<std::size_t>(i)], lane_tokens(i), o.mtp_k);
            std::string fp = std::string(only) + "/seq_mtp_lane" + std::to_string(i) + ".txt";
            dump_tokens(fp, m);
            const auto pl = run_reference(*backend, ids[static_cast<std::size_t>(i)], lane_tokens(i), 0);
            fp = std::string(only) + "/seq_plain_lane" + std::to_string(i) + ".txt";
            dump_tokens(fp, pl);
        }
        std::printf("[SEQ-ONLY] dumped single-seq MTP + plain for both lanes\n");
        return 0;
    }
    if (getenv("STARLIGHT_MTP_LOSSLESS") != nullptr) {
        for (int i = 0; i < 2; ++i) {
            const auto m = run_reference(*backend, ids[static_cast<std::size_t>(i)], lane_tokens(i), o.mtp_k);
            const auto pl = run_reference(*backend, ids[static_cast<std::size_t>(i)], lane_tokens(i), 0);
            std::size_t d = 0, n = std::min(m.size(), pl.size());
            while (d < n && m[d] == pl[d]) ++d;
            std::printf("[MTP-LOSSLESS] lane %d: single-seq MTP vs plain -> %s (lens %zu/%zu, first diff @%zu m=%d plain=%d)\n",
                        i, d == pl.size() && m.size() == pl.size() ? "MATCH" : "DIFFER",
                        m.size(), pl.size(), d,
                        d < m.size() ? m[d] : -1, d < pl.size() ? pl[d] : -1);
        }
    }
    const int div_tol = getenv("STARLIGHT_MB_DIVERGENCE_TOLERANCE")
        ? atoi(getenv("STARLIGHT_MB_DIVERGENCE_TOLERANCE")) : 50;
    int total_seq = 0;
    auto s0 = std::chrono::steady_clock::now();
    int fails = 0;
    std::vector<std::vector<int>> seq_dumped(2);
    for (int i = 0; i < 2; ++i) {
        const auto seq = seq_first ? seq_out[i]
                                   : run_reference(*backend, ids[static_cast<std::size_t>(i)], lane_tokens(i), o.mtp_k);
        seq_dumped[static_cast<std::size_t>(i)] = seq;
        if (seq != batched_out[static_cast<std::size_t>(i)]) {
            const std::size_t n = std::min(seq.size(), batched_out[static_cast<std::size_t>(i)].size());
            std::size_t d = 0;
            while (d < n && seq[d] == batched_out[static_cast<std::size_t>(i)][d]) ++d;
            if (static_cast<int>(d) >= div_tol && div_tol > 0) {
                std::printf("  lane %d: TOLERATED - first divergence at %zu >= %d (kernel-swap numeric class), "
                            "lens %zu/%zu\n", i, d, div_tol, batched_out[i].size(), seq.size());
                total_seq += static_cast<int>(seq.size());
                continue;
            }
            std::printf("  lane%d batched[0..19] =", i);
            for (std::size_t k2 = 0; k2 < batched_out[i].size() && k2 < 20; ++k2)
                std::printf(" %d", batched_out[i][k2]);
            std::printf("\n  lane%d seq    [0..19] =", i);
            for (std::size_t k2 = 0; k2 < seq.size() && k2 < 20; ++k2)
                std::printf(" %d", seq[k2]);
            std::printf("\n");
            std::printf("FAIL lane %d: token divergence at %zu (batched=%d seq=%d), lens %zu/%zu (tolerance %d)\n",
                        i, d, d < batched_out[i].size() ? batched_out[i][d] : -1,
                        d < seq.size() ? seq[d] : -1, batched_out[i].size(), seq.size(), div_tol);
            ++fails;
            continue;
        }
        total_seq += static_cast<int>(seq.size());
        std::printf("  lane %d: %zu tokens MATCH sequential\n", i, batched_out[i].size());
    }
    if (prompts[0] == prompts[1] && batched_out[0] != batched_out[1]) {
        std::printf("FAIL: identical prompts produced different batched lane outputs "
                    "(cross-lane state contamination)\n");
        ++fails;
    }
    auto s1 = std::chrono::steady_clock::now();
    const double seq_s = std::chrono::duration<double>(s1 - s0).count();

    {
        FILE* fp = fopen("/tmp/mbdbg_batched_l0.txt", "wb");
        if (fp) { for (int t : batched_out[0]) fprintf(fp, "%d\n", t); fclose(fp); }
        fp = fopen("/tmp/mbdbg_seq_l0.txt", "wb");
        if (fp) { for (int t : seq_dumped[0]) fprintf(fp, "%d\n", t); fclose(fp); }
        fp = fopen("/tmp/mbdbg_seq_l1.txt", "wb");
        if (fp) { for (int t : seq_dumped[1]) fprintf(fp, "%d\n", t); fclose(fp); }
        fp = fopen("/tmp/mbdbg_batched_l1.txt", "wb");
        if (fp) { for (int t : batched_out[1]) fprintf(fp, "%d\n", t); fclose(fp); }
    }
    if (fails) return 1;
    std::printf("RESULT: PASS — batched(%.1fs) vs sequential(%.1fs) = %.2fx aggregate throughput\n",
                batched_s, seq_s, seq_s / batched_s);
    (void)total_seq; (void)total_batched;
    return 0;
}
