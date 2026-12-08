#include "runtime/tp2/tp_request_build.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace starlight::runtime::tp2;
using starlight::targets::qwen3_6::PreparedPromptData;
using starlight::targets::qwen3_6::VisionControl;

long long g_checks = 0;
int g_failed       = 0;

#define CHECK(cond, ...)                                  \
    do {                                                  \
        ++g_checks;                                       \
        if (!(cond)) {                                    \
            ++g_failed;                                   \
            std::fprintf(stderr, "FAIL: " __VA_ARGS__);   \
            std::fprintf(stderr, "\n");                   \
        }                                                 \
    } while (0)

int g_dummy_media = 0;
int g_dummy_control = 0;
std::shared_ptr<const PreparedPromptData> a_media() { return std::shared_ptr<const PreparedPromptData>(reinterpret_cast<const PreparedPromptData*>(&g_dummy_media), [](const PreparedPromptData*) {}); }
std::shared_ptr<const VisionControl> a_control() { return std::shared_ptr<const VisionControl>(reinterpret_cast<const VisionControl*>(&g_dummy_control), [](const VisionControl*) {}); }

void set_env(const char* name, bool on) {
    if (on) { ::setenv(name, "1", 1); } else { ::unsetenv(name); }
}

TpRequestConfig old_build(const std::vector<int>& prompt_tokens, int max_tokens, std::uint32_t max_context, int mtp_k, bool use_lookup, bool prefix_cache, const SamplingOptions& sampling,
                          const std::optional<std::uint32_t>& rewrite_checkpoint_frontier, std::uint32_t cache_prefix_tokens,
                          const std::shared_ptr<const PreparedPromptData>& media, const std::shared_ptr<const VisionControl>& media_control, const std::vector<int>& ledger_tokens) {
    TpRequestConfig req;
    req.prompt_tokens = prompt_tokens;
    req.max_output_tokens = max_tokens;
    req.max_context = static_cast<int>(max_context);
    req.mtp_k = mtp_k;
    req.use_lookup = use_lookup;
    req.prefix_cache = prefix_cache;
    req.sampling = sampling;
    req.rewrite_checkpoint_frontier = rewrite_checkpoint_frontier;
    req.cache_prefix_tokens = cache_prefix_tokens;
    if (getenv("STARLIGHT_NO_FRONTIER")) { req.rewrite_checkpoint_frontier.reset(); }
    if (media) {
        if (getenv("STARLIGHT_TP2_MEDIA_PLAIN") != nullptr) { req.mtp_k = 0; }
        req.use_lookup                  = false;
        req.media                       = media;
        req.media_control               = media_control;
        if (getenv("STARLIGHT_TP2_MEDIA_NOCACHE") != nullptr) {
            req.prefix_cache = false;
            req.rewrite_checkpoint_frontier.reset();
        } else {
            req.ledger_tokens = ledger_tokens;
        }
    }
    return req;
}

bool same(const TpRequestConfig& a, const TpRequestConfig& b) {
    return a.prompt_tokens == b.prompt_tokens && a.max_output_tokens == b.max_output_tokens && a.max_context == b.max_context && a.mtp_k == b.mtp_k && a.use_lookup == b.use_lookup &&
           a.prefix_cache == b.prefix_cache && a.noverify == b.noverify && a.fakeaccept == b.fakeaccept && a.stop_token_ids == b.stop_token_ids && a.sampling.temperature == b.sampling.temperature &&
           a.sampling.top_k == b.sampling.top_k && a.sampling.top_p == b.sampling.top_p && a.sampling.min_p == b.sampling.min_p && a.sampling.presence_penalty == b.sampling.presence_penalty &&
           a.sampling.frequency_penalty == b.sampling.frequency_penalty && a.sampling.seed == b.sampling.seed && a.rewrite_checkpoint_frontier == b.rewrite_checkpoint_frontier &&
           static_cast<bool>(a.prefill_progress) == static_cast<bool>(b.prefill_progress) && a.media == b.media && a.media_control == b.media_control && a.ledger_tokens == b.ledger_tokens &&
           a.cache_prefix_tokens == b.cache_prefix_tokens;
}

void test_grid() {
    long long cells = 0, differ = 0;
    const std::vector<int> prompt = {5, 6, 7, 8, 9, 10, 11};
    const std::vector<int> ledger = {500, 501, 7, 8, 9, 10, 11};
    SamplingOptions samp;
    samp.temperature = 0.7f; samp.top_k = 40; samp.top_p = 0.9f; samp.min_p = 0.05f; samp.presence_penalty = 0.3f; samp.frequency_penalty = 0.2f; samp.seed = 1234567890123ULL;
    for (const bool media : {false, true}) {
        for (const int mtp_k : {0, 3}) {
            for (const bool lookup : {false, true}) {
                for (const bool cache : {false, true}) {
                    for (const bool frontier_set : {false, true}) {
                        for (const std::uint32_t cut : {0U, 5U}) {
                            for (const bool e_front : {false, true}) {
                                for (const bool e_plain : {false, true}) {
                                    for (const bool e_nocache : {false, true}) {
                                        set_env("STARLIGHT_NO_FRONTIER", e_front);
                                        set_env("STARLIGHT_TP2_MEDIA_PLAIN", e_plain);
                                        set_env("STARLIGHT_TP2_MEDIA_NOCACHE", e_nocache);
                                        const std::optional<std::uint32_t> frontier = frontier_set ? std::optional<std::uint32_t>(4U) : std::nullopt;
                                        const auto m = media ? a_media() : nullptr;
                                        const auto c = media ? a_control() : nullptr;
                                        const TpRequestConfig want = old_build(prompt, 64, 2048, mtp_k, lookup, cache, samp, frontier, cut, m, c, media ? ledger : std::vector<int>{});
                                        TpRequestFacts f;
                                        f.prompt_ids = prompt; f.max_tokens = 64; f.max_context = 2048; f.mtp_k = mtp_k; f.use_lookup = lookup; f.prefix_cache = cache; f.sampling = samp;
                                        f.rewrite_checkpoint_frontier = frontier; f.cache_prefix_tokens = cut; f.media = m; f.media_control = c; f.ledger_tokens = media ? ledger : std::vector<int>{};
                                        const TpRequestConfig got = build_request_config(std::move(f));
                                        ++cells;
                                        if (!same(want, got)) {
                                            ++differ;
                                            if (differ <= 3) { std::fprintf(stderr, "  differs: media=%d k=%d lookup=%d cache=%d frontier=%d cut=%u env(front,plain,nocache)=%d%d%d\n", media, mtp_k, lookup, cache, frontier_set, cut, e_front, e_plain, e_nocache); }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    set_env("STARLIGHT_NO_FRONTIER", false); set_env("STARLIGHT_TP2_MEDIA_PLAIN", false); set_env("STARLIGHT_TP2_MEDIA_NOCACHE", false);
    CHECK(differ == 0, "A1 the header builds exactly what the old lines built in every cell (%lld cells, %lld differ)", cells, differ);
    CHECK(cells == 2 * 2 * 2 * 2 * 2 * 2 * 2 * 2 * 2, "A2 the grid is the whole grid (%lld)", cells);
}

void test_ledger() {
    TpRequestConfig text;
    text.prompt_tokens = {1, 2, 3, 4};
    CHECK(&request_ledger(text) == &text.prompt_tokens, "L1 a request without pictures is keyed on its own ids");
    TpRequestConfig pic;
    pic.prompt_tokens = {1, 7, 7, 4};
    pic.ledger_tokens = {1, 500, 501, 4};
    pic.media         = a_media();
    CHECK(&request_ledger(pic) == &pic.ledger_tokens && request_ledger(pic) == std::vector<int>({1, 500, 501, 4}), "L2 a request with pictures is keyed on its pseudo ids, never on the placeholder (7, 7)");
    pic.ledger_tokens.clear();
    CHECK(&request_ledger(pic) == &pic.prompt_tokens, "L3 a request with pictures and no ledger (the no-cache switch) is keyed on its ids and the engine keeps it out of every cache");
    text.ledger_tokens = {9, 9, 9, 9};
    CHECK(&request_ledger(text) == &text.prompt_tokens, "L4 a ledger on a request without pictures is not believed");
}

void test_meaning() {
    set_env("STARLIGHT_NO_FRONTIER", false); set_env("STARLIGHT_TP2_MEDIA_PLAIN", false); set_env("STARLIGHT_TP2_MEDIA_NOCACHE", false);
    const auto make = [](bool media) {
        TpRequestFacts f;
        f.prompt_ids = {1, 2, 3, 4};
        f.max_tokens = 10; f.max_context = 100; f.mtp_k = 3; f.use_lookup = true; f.prefix_cache = true;
        f.rewrite_checkpoint_frontier = 3; f.cache_prefix_tokens = 2;
        if (media) { f.media = a_media(); f.media_control = a_control(); f.ledger_tokens = {9, 9, 3, 4}; }
        return f;
    };
    {
        const TpRequestConfig r = build_request_config(make(false));
        CHECK(r.prompt_tokens == std::vector<int>({1, 2, 3, 4}) && r.max_output_tokens == 10 && r.max_context == 100 && r.mtp_k == 3 && r.use_lookup && r.prefix_cache, "B1 a text request is handed what the engine settled");
        CHECK(r.rewrite_checkpoint_frontier == std::optional<std::uint32_t>(3) && r.cache_prefix_tokens == 2, "B2 and the cut of its chat's cache");
        CHECK(!r.media && !r.media_control && r.ledger_tokens.empty() && !r.prefill_progress && r.stop_token_ids.empty() && !r.noverify && !r.fakeaccept, "B3 a text request has no pictures, no ledger of its own, no progress hook (the old route sets that after) and no stop ids (the output policy stops)");
    }
    {
        const TpRequestConfig r = build_request_config(make(true));
        CHECK(r.media && r.media_control && !r.use_lookup && r.mtp_k == 3 && r.prefix_cache && r.ledger_tokens == std::vector<int>({9, 9, 3, 4}), "B4 a picture request uses the ledger of its pseudo ids, never the lookup, still guesses words, and keeps the cache");
        CHECK(r.rewrite_checkpoint_frontier == std::optional<std::uint32_t>(3), "B5 and its rewrite checkpoint");
    }
    {
        set_env("STARLIGHT_NO_FRONTIER", true);
        const TpRequestConfig r = build_request_config(make(false));
        CHECK(!r.rewrite_checkpoint_frontier.has_value() && r.cache_prefix_tokens == 2, "B6 the no-frontier switch drops the rewrite checkpoint and nothing else");
        set_env("STARLIGHT_NO_FRONTIER", false);
    }
    {
        set_env("STARLIGHT_TP2_MEDIA_PLAIN", true);
        CHECK(build_request_config(make(true)).mtp_k == 0, "B7 the plain switch decodes a picture request without guessed words");
        CHECK(build_request_config(make(false)).mtp_k == 3, "B8 and does not touch a text request");
        set_env("STARLIGHT_TP2_MEDIA_PLAIN", false);
    }
    {
        set_env("STARLIGHT_TP2_MEDIA_NOCACHE", true);
        const TpRequestConfig r = build_request_config(make(true));
        CHECK(!r.prefix_cache && !r.rewrite_checkpoint_frontier.has_value() && r.ledger_tokens.empty() && r.media, "B9 the no-cache switch makes a picture request neither read nor write the ledger");
        CHECK(build_request_config(make(false)).prefix_cache, "B10 and does not touch a text request");
        set_env("STARLIGHT_TP2_MEDIA_NOCACHE", false);
    }
    {
        TpRequestFacts f = make(false);
        f.prompt_ids.assign(5000, 7);
        const TpRequestConfig r = build_request_config(std::move(f));
        CHECK(r.prompt_tokens.size() == 5000, "B11 a long prompt arrives whole");
    }
    {
        TpRequestFacts f = make(false);
        f.sampling.temperature = 0.5f; f.sampling.top_k = 7; f.sampling.top_p = 0.8f; f.sampling.min_p = 0.1f; f.sampling.presence_penalty = 1.5f; f.sampling.frequency_penalty = 2.5f; f.sampling.seed = 99;
        const TpRequestConfig r = build_request_config(std::move(f));
        CHECK(r.sampling.temperature == 0.5f && r.sampling.top_k == 7 && r.sampling.top_p == 0.8f && r.sampling.min_p == 0.1f && r.sampling.presence_penalty == 1.5f && r.sampling.frequency_penalty == 2.5f && r.sampling.seed == 99, "B12 the sampling arrives field by field");
    }
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::size_t count_of(const std::string& hay, const std::string& needle) {
    std::size_t n = 0, at = 0;
    while ((at = hay.find(needle, at)) != std::string::npos) { ++n; at += needle.size(); }
    return n;
}

std::string squash(const std::string& s) {
    std::string out;
    bool sp = false;
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { sp = true; continue; }
        if (sp && !out.empty()) { out.push_back(' '); }
        sp = false;
        out.push_back(c);
    }
    return out;
}

void test_engine_source(const std::string& engine_path, const std::string& plan_path, const std::string& model_path) {
    const std::string e = read_file(engine_path), p = read_file(plan_path), m = read_file(model_path);
    CHECK(!e.empty() && !p.empty() && !m.empty(), "D0 the sources can be read");
    if (e.empty() || p.empty() || m.empty()) { return; }
    const std::string qe = squash(e), qp = squash(p), qm = squash(m);
    CHECK(m.find("#include \"runtime/tp2/tp_request_build.h\"") != std::string::npos || p.find("#include \"runtime/tp2/tp_request_build.h\"") != std::string::npos, "D1 the route includes the header");
    CHECK(count_of(m, "build_request_config(") == 1 && count_of(p, "build_request_config(") == 0 && count_of(e, "build_request_config(") == 0, "D2 the route builds a request in one place, with the header (%zu)", count_of(m, "build_request_config("));
    for (const std::string* src : {&e, &p, &m}) {
        CHECK(src->find("STARLIGHT_NO_FRONTIER") == std::string::npos && src->find("STARLIGHT_TP2_MEDIA_PLAIN") == std::string::npos && src->find("STARLIGHT_TP2_MEDIA_NOCACHE") == std::string::npos, "D3 no copy of the bisect switches");
        const std::string q = squash(*src);
        CHECK(src->find("TpRequestConfig req;") == std::string::npos && q.find("req.use_lookup =") == std::string::npos && q.find("req.rewrite_checkpoint_frontier") == std::string::npos && q.find("req.cache_prefix_tokens =") == std::string::npos && q.find("req.prefix_cache =") == std::string::npos && q.find("req.media =") == std::string::npos && q.find("req.media_control =") == std::string::npos && q.find("req.max_context =") == std::string::npos, "D4 no second place fills a request's fields");
    }
    CHECK(qm.find("TpRequestConfig request = build_request_config(TpQwenPlanner::request_facts(plan));") != std::string::npos, "D5 the request is built from the plan's facts");
    CHECK(qp.find("if (plan.ids != nullptr) { f.prompt_ids = *plan.ids; }") != std::string::npos && qp.find("f.max_tokens = plan.max_tokens;") != std::string::npos, "D6 the facts carry the prompt and its words");
    CHECK(qp.find("f.use_lookup = plan.use_lookup; f.prefix_cache = plan.reuse_allowed; f.sampling = plan.sampling; f.rewrite_checkpoint_frontier = plan.rewrite_frontier; f.cache_prefix_tokens = plan.cache_prefix_tokens;") != std::string::npos &&
          qp.find("f.media = plan.media; f.media_control = plan.media_control; if (plan.ledger != nullptr) { f.ledger_tokens = *plan.ledger; }") != std::string::npos,
          "D7 the facts carry every field a request has, from the plan's own");
    CHECK(qp.find("f.max_context = plan.max_context;") != std::string::npos && qp.find("plan.max_context = limit;") != std::string::npos, "D9 the request's stop boundary is the plan's limit (request_limits.h effective_limit over the backend's capacity, the window and whether the server is pooled)");
    CHECK(qp.find("f.mtp_k = plan.mtp_k;") != std::string::npos && qe.find("rc.planner.mtp_k = options.speculative.backend == SpeculativeBackend::None ? 0 : bo.mtp_k;") != std::string::npos, "D8 the speed's guessed words come from the engine's speculative backend");
}

}

int main(int argc, char** argv) {
    std::string engine, plan, model;
    if (argc >= 4) {
        engine = argv[1];
        plan   = argv[2];
        model  = argv[3];
    } else {
#ifdef STARLIGHT_SOURCE_DIR
        engine = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp_engine.cpp";
        plan   = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp_qwen_plan.h";
        model  = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp_qwen_model.h";
#else
        std::printf("FAIL no source path: give tp_engine.cpp, tp_qwen_plan.h and tp_qwen_model.h as arguments\n");
        return 1;
#endif
    }
    test_grid();
    test_ledger();
    test_meaning();
    test_engine_source(engine, plan, model);
    std::printf("tp_request_build: %lld checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
