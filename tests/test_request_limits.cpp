#include "runtime/tp2/request_limits.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using namespace starlight;
using namespace starlight::runtime::tp2;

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

std::string old_context_capacity_error(std::uint32_t prompt_tokens, std::uint32_t limit, const char* what) {
    return "prepared prompt has " + std::to_string(prompt_tokens) + " tokens, exceeding TPEngine " + what + " " + std::to_string(limit);
}

std::uint32_t old_effective_limit(bool pooled_server, std::uint32_t kv_capacity_, std::uint32_t prompt_tokens, std::uint32_t max_context) {
    return pooled_server ? kv_capacity_ : (prompt_tokens > max_context ? kv_capacity_ : max_context);
}

std::uint32_t old_req_max_context(bool pooled_backend, std::uint32_t prompt_tokens, std::uint32_t options_max_context, std::uint32_t kv_cap) {
    return pooled_backend || prompt_tokens > options_max_context ? kv_cap : options_max_context;
}

struct Thrown {
    bool thrown = false;
    RequestErrorKind kind{};
    std::string what;
};

template <class F>
Thrown run(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const RequestError& e) {
        t.thrown = true;
        t.kind   = e.kind();
        t.what   = e.what();
    }
    return t;
}

Thrown old_submit_checks(bool pooled_server, std::uint32_t kv_capacity_, std::uint32_t options_max_context, std::uint32_t prompt, std::uint32_t requested) {
    return run([&] {
        if (prompt > kv_capacity_) { throw RequestError(RequestErrorKind::ContextLengthExceeded, old_context_capacity_error(prompt, kv_capacity_, "kv capacity")); }
        const std::uint32_t effective_limit = old_effective_limit(pooled_server, kv_capacity_, prompt, options_max_context);
        int max_tokens = requested > 0 ? static_cast<int>(requested) : 512;
        const std::uint32_t total_tokens = prompt + static_cast<std::uint32_t>(max_tokens);
        if (total_tokens > effective_limit) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt tokens (" + std::to_string(prompt) + ") + max_tokens (" + std::to_string(max_tokens) + ") exceed " + (prompt > options_max_context ? "kv capacity " : "max_context ") + std::to_string(effective_limit));
        }
    });
}

Thrown new_submit_checks(bool pooled_server, std::uint32_t kv_capacity_, std::uint32_t options_max_context, std::uint32_t prompt, std::uint32_t requested) {
    return run([&] {
        const RequestWindow w{kv_capacity_, options_max_context, pooled_server};
        check_prompt_fits(w, prompt);
        check_total_fits(w, prompt, resolve_output_tokens(requested));
    });
}

void test_grid() {
    const std::uint32_t caps[]   = {1000, 4096, 32768, 131072};
    const std::uint32_t ctxs[]   = {512, 4096, 8192, 65536, 131072};
    const std::uint32_t prompts[] = {0, 1, 511, 512, 513, 1000, 1001, 4096, 4097, 8000, 8192, 65535, 65536, 65537, 131072, 131073, 200000};
    const std::uint32_t asks[]   = {0, 1, 7, 511, 512, 513, 4096, 100000};
    long long cells = 0, thrown = 0, disagree = 0;
    for (bool pooled : {false, true}) {
        for (std::uint32_t cap : caps) {
            for (std::uint32_t ctx : ctxs) {
                for (std::uint32_t p : prompts) {
                    for (std::uint32_t a : asks) {
                        ++cells;
                        const Thrown o = old_submit_checks(pooled, cap, ctx, p, a);
                        const Thrown n = new_submit_checks(pooled, cap, ctx, p, a);
                        if (o.thrown) { ++thrown; }
                        const bool same = o.thrown == n.thrown && (!o.thrown || (o.kind == n.kind && o.what == n.what));
                        if (!same) {
                            ++disagree;
                            if (disagree <= 5) { std::fprintf(stderr, "  differs: pooled=%d cap=%u ctx=%u prompt=%u ask=%u\n    old: %d '%s'\n    new: %d '%s'\n", pooled, cap, ctx, p, a, o.thrown, o.what.c_str(), n.thrown, n.what.c_str()); }
                        }
                        const std::uint32_t rm_old = old_req_max_context(pooled, p, ctx, cap);
                        const std::uint32_t rm_new = effective_limit(RequestWindow{cap, ctx, pooled}, p);
                        if (rm_old != rm_new) { ++disagree; }
                    }
                }
            }
        }
    }
    CHECK(disagree == 0, "A1 the header equals the old lines in every cell (%lld cells, %lld differ)", cells, disagree);
    CHECK(thrown > 1000 && thrown < cells - 1000, "A2 the grid has both refusals and requests that are taken (%lld of %lld refused)", thrown, cells);
}

void test_words() {
    {
        const Thrown t = run([] { check_prompt_fits(RequestWindow{4096, 2048, false}, 5000); });
        CHECK(t.thrown && t.kind == RequestErrorKind::ContextLengthExceeded && t.what == "prepared prompt has 5000 tokens, exceeding TPEngine kv capacity 4096", "B1 a prompt that does not fit says so in the engine's words: '%s'", t.what.c_str());
    }
    {
        const Thrown t = run([] { check_prompt_fits(RequestWindow{4096, 2048, false}, 4096); });
        CHECK(!t.thrown, "B2 a prompt that is exactly the capacity is taken");
    }
    {
        const Thrown t = run([] { check_total_fits(RequestWindow{4096, 2048, false}, 1500, 600); });
        CHECK(t.thrown && t.kind == RequestErrorKind::ContextLengthExceeded && t.what == "prompt tokens (1500) + max_tokens (600) exceed max_context 2048", "B3 inside the window the limit is the window: '%s'", t.what.c_str());
    }
    {
        const Thrown t = run([] { check_total_fits(RequestWindow{4096, 2048, false}, 3000, 1200); });
        CHECK(t.thrown && t.what == "prompt tokens (3000) + max_tokens (1200) exceed kv capacity 4096", "B4 a prompt past the window is judged against the capacity (the tolerance zone): '%s'", t.what.c_str());
    }
    {
        const Thrown t = run([] { check_total_fits(RequestWindow{4096, 2048, false}, 3000, 1096); });
        CHECK(!t.thrown, "B5 the tolerance zone takes an answer that fits the capacity exactly");
    }
    {
        const Thrown t = run([] { check_total_fits(RequestWindow{100000, 2048, true}, 50000, 30000); });
        CHECK(!t.thrown, "B6 on a pooled server one chat may hold what the pool gives it, whatever the window said");
    }
    {
        const Thrown t = run([] { check_total_fits(RequestWindow{100000, 2048, true}, 1500, 600); });
        CHECK(!t.thrown, "B7 on a pooled server a small request is taken too");
        const Thrown u = run([] { check_total_fits(RequestWindow{100000, 2048, true}, 99000, 2000); });
        CHECK(u.thrown && u.what == "prompt tokens (99000) + max_tokens (2000) exceed kv capacity 100000", "B8 on a pooled server the capacity is the limit, and a prompt past the window names 'kv capacity': '%s'", u.what.c_str());
        const Thrown v = run([] { check_total_fits(RequestWindow{100000, 2048, true}, 1000, 99500); });
        CHECK(v.thrown && v.what == "prompt tokens (1000) + max_tokens (99500) exceed max_context 100000", "B9 on a pooled server a prompt inside the window names 'max_context' with the capacity as the number (the old words, kept): '%s'", v.what.c_str());
    }
    CHECK(resolve_output_tokens(0) == 512 && resolve_output_tokens(1) == 1 && resolve_output_tokens(300) == 300, "B10 a request that does not say how many words it wants gets 512");
    CHECK(kDefaultOutputTokens == 512, "B11 the default is 512");
}

void test_sampling() {
    const auto bad = [](ResolvedSamplingParameters s, const char* words) {
        const Thrown t = run([&] { check_sampling(s); });
        CHECK(t.thrown && t.kind == RequestErrorKind::Unavailable && t.what == words, "C a sampling the cards cannot run is refused with '%s' (got '%s')", words, t.what.c_str());
    };
    const auto good = [](ResolvedSamplingParameters s, const char* why) {
        const Thrown t = run([&] { check_sampling(s); });
        CHECK(!t.thrown, "C the sampling is taken: %s", why);
    };
    ResolvedSamplingParameters s;
    good(s, "the defaults");
    s.temperature = -0.1f; bad(s, "temperature must be non-negative");
    s = {}; s.temperature = 0.0f; good(s, "temperature zero");
    s = {}; s.top_k = -1; bad(s, "top_k must be non-negative");
    s = {}; s.top_k = 0; good(s, "top_k zero");
    s = {}; s.top_p = 0.0f; bad(s, "top_p must be in (0, 1]");
    s = {}; s.top_p = 1.0001f; bad(s, "top_p must be in (0, 1]");
    s = {}; s.top_p = 1.0f; good(s, "top_p one");
    s = {}; s.top_p = 0.0001f; good(s, "top_p small");
    s = {}; s.min_p = -0.01f; bad(s, "min_p must be in [0, 1)");
    s = {}; s.min_p = 1.0f; bad(s, "min_p must be in [0, 1)");
    s = {}; s.min_p = 0.999f; good(s, "min_p just under one");
    s = {}; s.min_p = 0.0f; good(s, "min_p zero");
    s = {}; s.temperature = -1.0f; s.top_k = -1; s.top_p = 5.0f; s.min_p = 2.0f;
    { const Thrown t = run([&] { check_sampling(s); }); CHECK(t.what == "temperature must be non-negative", "C the first fault is named: %s", t.what.c_str()); }
    s.temperature = 0.0f;
    { const Thrown t = run([&] { check_sampling(s); }); CHECK(t.what == "top_k must be non-negative", "C then top_k: %s", t.what.c_str()); }
    s.top_k = 0;
    { const Thrown t = run([&] { check_sampling(s); }); CHECK(t.what == "top_p must be in (0, 1]", "C then top_p: %s", t.what.c_str()); }
    s.top_p = 1.0f;
    { const Thrown t = run([&] { check_sampling(s); }); CHECK(t.what == "min_p must be in [0, 1)", "C then min_p: %s", t.what.c_str()); }
}

void test_sampling_defaults() {
    const ModelSamplingDefaults d = tp2_sampling_defaults();
    const struct { const SamplingPreset* preset; const char* mode; } presets[] = {{&d.thinking, "thinking"}, {&d.non_thinking, "non-thinking"}};
    for (const auto& pm : presets) {
        const SamplingPreset& p = *pm.preset;
        CHECK(p.temperature == 0.0f, "E1 (%s) a request that says nothing about the temperature is greedy (%g)", pm.mode, static_cast<double>(p.temperature));
        CHECK(p.top_k == 0, "E2 (%s) no top-k cut: a top-k of 1 leaves one candidate, so any temperature is greedy and the seed changes nothing (%d)", pm.mode, static_cast<int>(p.top_k));
        CHECK(p.top_p == 1.0f, "E3 (%s) no nucleus cut (%g)", pm.mode, static_cast<double>(p.top_p));
        CHECK(p.min_p == 0.0f, "E4 (%s) no min-p cut (%g)", pm.mode, static_cast<double>(p.min_p));
        CHECK(p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f, "E5 (%s) no penalty (%g, %g)", pm.mode, static_cast<double>(p.presence_penalty), static_cast<double>(p.frequency_penalty));
    }
    for (const float t : {0.0f, 0.3f, 0.8f, 1.0f, 2.0f}) {
        ResolvedSamplingParameters r;
        r.temperature       = t;
        r.top_k             = d.thinking.top_k;
        r.top_p             = d.thinking.top_p;
        r.min_p             = d.thinking.min_p;
        r.presence_penalty  = d.thinking.presence_penalty;
        r.frequency_penalty = d.thinking.frequency_penalty;
        const Thrown th = run([&] { check_sampling(r); });
        CHECK(!th.thrown, "E6 a temperature of %g alone is a sampling the cards can run ('%s')", static_cast<double>(t), th.what.c_str());
    }
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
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

std::size_t count_of(const std::string& hay, const std::string& needle) {
    std::size_t n = 0, at = 0;
    while ((at = hay.find(needle, at)) != std::string::npos) { ++n; at += needle.size(); }
    return n;
}

void test_engine_source(const std::string& engine_path, const std::string& plan_path) {
    const std::string e = read_file(engine_path), p = read_file(plan_path);
    CHECK(!e.empty() && !p.empty(), "D0 the sources can be read");
    if (e.empty() || p.empty()) { return; }
    CHECK(e.find("#include \"runtime/tp2/request_limits.h\"") != std::string::npos && p.find("#include \"runtime/tp2/request_limits.h\"") != std::string::npos, "D1 the engine and the planner include the header");
    CHECK(count_of(e, "check_prompt_fits(") == 2, "D2 the two places of the engine that refuse a prompt that does not fit (prepare, prepare_tokens) ask the header (%zu)", count_of(e, "check_prompt_fits("));
    CHECK(count_of(p, "check_prompt_fits(") == 1, "D2b ... and the planner asks it once more, with the window of its start (%zu)", count_of(p, "check_prompt_fits("));
    CHECK(count_of(p, "check_total_fits(") == 1 && count_of(p, "resolve_output_tokens(") == 1, "D3 the planner asks the header for the answer's length and for whether both fit");
    CHECK(count_of(p, "check_sampling(") == 1, "D4 the planner asks the header for the sampling checks");
    CHECK(count_of(p, "effective_limit(") == 1 && count_of(e, "effective_limit(") == 0, "D5 the stop boundary of a request's answer is the header's limit, asked in one place");
    for (const std::string* src : {&e, &p}) {
        CHECK(src->find("must be non-negative") == std::string::npos && src->find("must be in (0, 1]") == std::string::npos && src->find("must be in [0, 1)") == std::string::npos, "D6 no copy of the sampling words");
        CHECK(src->find("exceeding TPEngine") == std::string::npos && src->find("context_capacity_error") == std::string::npos, "D7 no copy of the prompt's words");
        CHECK(src->find(") + max_tokens (") == std::string::npos, "D8 no copy of the length's words");
    }
    const std::string q = squash(e), r = squash(p);
    CHECK(q.find("rc.planner.window = RequestWindow{kv_capacity_, static_cast<std::uint32_t>(options.max_context), pool.shared};") != std::string::npos,
          "D9 the planner judges a request by the window of the backend (capacity, window, pooled)");
    const std::size_t fits  = r.find("check_prompt_fits(window, prompt_tokens);");
    const std::size_t asked = r.find("const int asked_tokens = resolve_output_tokens(options.requested_output_tokens); check_total_fits(window, prompt_tokens, asked_tokens); check_sampling(options.sampling);");
    const std::size_t limit = r.find("const std::uint32_t limit = effective_limit(window, prompt_tokens);");
    CHECK(fits != std::string::npos && asked != std::string::npos && limit != std::string::npos && fits < asked && asked < limit, "D10 the planner asks the prompt's fit, the answer's length and whether both fit, the sampling, and the stop boundary, in that order");
    CHECK(count_of(q, "check_prompt_fits(RequestWindow{kv_capacity_, static_cast<std::uint32_t>(options_.max_context), false}, info.prompt_tokens);") == 2, "D11 prepare and prepare_tokens each judge a prompt by the engine's capacity and window");
    CHECK(count_of(q, "sampling_defaults_ = tp2_sampling_defaults();") == 1, "D12 the engine takes the sampling a request that leaves a field out gets from the header (%zu)", count_of(q, "sampling_defaults_ = tp2_sampling_defaults();"));
    CHECK(e.find("sampling_defaults_.thinking") == std::string::npos && e.find("sampling_defaults_.non_thinking") == std::string::npos, "D13 no second copy of the preset in the engine");
}

}

int main(int argc, char** argv) {
    std::string engine, plan;
    if (argc >= 3) {
        engine = argv[1];
        plan   = argv[2];
    } else {
#ifdef STARLIGHT_SOURCE_DIR
        engine = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp_engine.cpp";
        plan   = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp_qwen_plan.h";
#else
        std::printf("FAIL no source path: give tp_engine.cpp and tp_qwen_plan.h as arguments\n");
        return 1;
#endif
    }
    test_grid();
    test_words();
    test_sampling();
    test_sampling_defaults();
    test_engine_source(engine, plan);
    std::printf("request_limits: %lld checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
