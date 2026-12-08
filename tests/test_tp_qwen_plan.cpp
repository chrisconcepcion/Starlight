#include "runtime/tp2/media_ledger.h"
#include "runtime/tp2/media_ledger.h"
#include "runtime/tp2/tp_qwen_plan.h"

#include <starlight/targets/qwen3_6/prepared_prompt.h>
#include <starlight/targets/qwen3_6/vision_control.h>

#include <starlight/targets/qwen3_6/prepared_prompt.h>
#include <starlight/targets/qwen3_6/vision_control.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::runtime;
using namespace starlight::runtime::tp2;

static int failures     = 0;
static long long checks = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++checks;                                                              \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("  FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

static std::vector<int> tokens_of(int count, int seed) {
    std::vector<int> t;
    for (int i = 0; i < count; ++i) { t.push_back(10 + (seed * 7 + i * 13) % 97); }
    return t;
}

static LaneCacheEntry entry_of(std::vector<int> tokens, bool valid, long long ckpt) {
    LaneCacheEntry e;
    e.cached_tokens        = std::move(tokens);
    e.cache_valid          = valid;
    e.gdn_ckpt_valid       = ckpt >= 0;
    e.gdn_ckpt_token_count = ckpt;
    return e;
}

struct Seen {
    int calls                  = 0;
    std::size_t prompt_tokens  = 0;
    int max_tokens             = 0;
    std::uint32_t max_context  = 0;
};

static TpQwenPlanner planner_of(const TpLaneMirror* mirror, Seen* seen, RequestWindow w = RequestWindow{4096, 2048, false}) {
    TpQwenPlanner p;
    p.window = w;
    p.pages  = [seen](std::size_t prompt_tokens, int max_tokens, std::uint32_t max_context) {
        if (seen != nullptr) { ++seen->calls; seen->prompt_tokens = prompt_tokens; seen->max_tokens = max_tokens; seen->max_context = max_context; }
        return KvLanePages{static_cast<std::uint32_t>((prompt_tokens + static_cast<std::size_t>(max_tokens) + 15) / 16), 7U};
    };
    p.mirror = mirror;
    return p;
}

static ResolvedExecutionOptions options_of(std::uint32_t words, bool reuse = true) {
    ResolvedExecutionOptions o;
    o.requested_output_tokens = words;
    o.allow_prefix_reuse      = reuse;
    return o;
}

static TpPromptFacts picture_prompt_of(int tokens, int seed, int first, int picture_cols, int picture) {
    TpPromptFacts f;
    f.ids       = tokens_of(tokens, seed);
    for (int c = 0; c < picture_cols && first + c < tokens; ++c) { f.ids[static_cast<std::size_t>(first + c)] = 151655; }
    f.has_media = true;
    f.ledger    = f.ids;
    for (int c = 0; c < picture_cols && first + c < tokens; ++c) { f.ledger[static_cast<std::size_t>(first + c)] = kMediaLedgerBase + picture * 100000 + c; }
    f.media         = std::make_shared<const starlight::targets::qwen3_6::PreparedPromptData>();
    f.media_control = std::make_shared<const starlight::targets::qwen3_6::VisionControl>();
    return f;
}

static TpPromptFacts prompt_of(int tokens, int seed = 1, bool media = false) {
    if (media) { return picture_prompt_of(tokens, seed, tokens / 4, tokens / 4, 1); }
    TpPromptFacts f;
    f.ids       = tokens_of(tokens, seed);
    return f;
}

template <class F>
static std::string words_of_refusal(F&& f, RequestErrorKind* kind = nullptr) {
    try {
        f();
    } catch (const RequestError& e) {
        if (kind != nullptr) { *kind = e.kind(); }
        return e.what();
    }
    return "(taken)";
}

static void test_refusals() {
    TpLaneMirror mirror(2);
    const TpQwenPlanner p = planner_of(&mirror, nullptr);
    RequestErrorKind kind{};
    std::string w = words_of_refusal([&] { (void)p.base(prompt_of(5000), options_of(10)); }, &kind);
    CHECK(kind == RequestErrorKind::ContextLengthExceeded && w == "prepared prompt has 5000 tokens, exceeding TPEngine kv capacity 4096", "A1 a prompt past the capacity: '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(1500), options_of(600)); }, &kind);
    CHECK(kind == RequestErrorKind::ContextLengthExceeded && w == "prompt tokens (1500) + max_tokens (600) exceed max_context 2048", "A2 a prompt and its answer past the window: '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(100), options_of(0)); }, &kind);
    CHECK(w == "(taken)", "A3 a request that does not say how many words it wants is taken (the default is 512): '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(1600), options_of(0)); }, &kind);
    CHECK(kind == RequestErrorKind::ContextLengthExceeded && w == "prompt tokens (1600) + max_tokens (512) exceed max_context 2048", "A4 the default 512 counts against the window: '%s'", w.c_str());
    ResolvedExecutionOptions bad = options_of(10);
    bad.sampling.top_p = 0.0f;
    w = words_of_refusal([&] { (void)p.base(prompt_of(100), bad); }, &kind);
    CHECK(kind == RequestErrorKind::Unavailable && w == "top_p must be in (0, 1]", "A5 a sampling the cards cannot run: '%s'", w.c_str());
    bad.sampling.temperature = -1.0f;
    w = words_of_refusal([&] { (void)p.base(prompt_of(5000), bad); }, &kind);
    CHECK(w.rfind("prepared prompt has", 0) == 0, "A6 the prompt is judged before the sampling: '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(1500), [&] { auto o = bad; o.requested_output_tokens = 600; return o; }()); }, &kind);
    CHECK(w.rfind("prompt tokens (1500)", 0) == 0, "A7 the length is judged before the sampling: '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(100), bad); }, &kind);
    CHECK(w == "temperature must be non-negative", "A8 the sampling is judged last: '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(100, 1, true), options_of(10)); }, &kind);
    CHECK(w == "(taken)", "A9 a request with pictures is taken: '%s'", w.c_str());
    w = words_of_refusal([&] { (void)p.base(prompt_of(5000, 1, true), options_of(10)); }, &kind);
    CHECK(kind == RequestErrorKind::ContextLengthExceeded && w == "prepared prompt has 5000 tokens, exceeding TPEngine kv capacity 4096", "A9b a prompt with pictures that does not fit is refused with the same words as a text prompt: '%s'", w.c_str());
    TpPromptFacts lost = prompt_of(100, 1, true);
    lost.media.reset();
    w = words_of_refusal([&] { (void)p.base(lost, options_of(10)); }, &kind);
    CHECK(kind == RequestErrorKind::Unavailable && w.find("without its pictures") != std::string::npos, "A9c a prompt that says it has pictures and brings none is refused, not read as text: '%s'", w.c_str());
    lost = prompt_of(100, 1, true);
    lost.media_control.reset();
    w = words_of_refusal([&] { (void)p.base(lost, options_of(10)); }, &kind);
    CHECK(kind == RequestErrorKind::Unavailable && w.find("control") != std::string::npos, "A9d nor without the control the cards read: '%s'", w.c_str());
    lost = prompt_of(100, 1, true);
    lost.ledger.pop_back();
    w = words_of_refusal([&] { (void)p.base(lost, options_of(10)); }, &kind);
    CHECK(kind == RequestErrorKind::Unavailable && w.find("ledger") != std::string::npos, "A9e nor with a ledger that is not the prompt's length: '%s'", w.c_str());
    const TpQwenPlanner pooled = planner_of(&mirror, nullptr, RequestWindow{100000, 2048, true});
    w = words_of_refusal([&] { (void)pooled.base(prompt_of(60000), options_of(30000)); }, &kind);
    CHECK(w == "(taken)", "A10 a pooled server takes what the pool can hold whatever the window said: '%s'", w.c_str());
}

static void test_numbers() {
    TpLaneMirror mirror(2);
    Seen seen;
    const TpQwenPlanner p = planner_of(&mirror, &seen);
    const TpQwenPlan plan = p.base(prompt_of(1000), options_of(200));
    const RequestPlanSummary& s = plan.summary();
    CHECK(s.prompt_tokens == 1000 && s.reusable_prompt_tokens == 0, "B1 the base plan reuses nothing (no lane yet)");
    CHECK(s.requested_output_tokens == 200 && s.effective_output_tokens == 200 && s.effective_limit_reason == FinishReason::OutputLimit, "B2 the words asked for are the words allowed, and the limit that ends them is the output limit");
    CHECK(s.admission.active_lanes == 1 && s.admission.main_kv_pages == (1000 + 200 + 15) / 16 && s.admission.backend_kv_pages == 7, "B3 the request owns one lane and the pages the pool says (%u, %u)", s.admission.main_kv_pages, s.admission.backend_kv_pages);
    CHECK(seen.calls == 1 && seen.prompt_tokens == 1000 && seen.max_tokens == 200 && seen.max_context == 2048, "B4 the pool is asked for the prompt, the words and the request's own stop boundary (%d calls, %zu, %d, %u)", seen.calls, seen.prompt_tokens, seen.max_tokens, seen.max_context);
    CHECK(s.transient_bytes == 0 && s.transient_alignment >= 1, "B5 the executor lends no staging: the ranks own theirs");
    CHECK(s.service_work_quanta == 1 + 1 + 200, "B6 the work is the start of the read (one), the read in chunks of 2048 (one) and the words (%llu)", static_cast<unsigned long long>(s.service_work_quanta));
    CHECK(plan.max_tokens == 200 && plan.max_context == 2048 && !plan.lane.has_value(), "B7 the plan carries the words and the stop boundary; no lane yet");
    const TpQwenPlan dflt = p.base(prompt_of(100), options_of(0));
    CHECK(dflt.summary().requested_output_tokens == 0 && dflt.summary().effective_output_tokens == 512 && dflt.max_tokens == 512, "B8 a request that does not say gets 512 words and says so in the plan (asked 0, allowed 512)");
    seen = Seen{};
    const TpQwenPlan zone = p.base(prompt_of(3000), options_of(500));
    CHECK(zone.max_context == 4096, "B9 a prompt past the window stops at the capacity (the tolerance zone): %u", zone.max_context);
    CHECK(seen.calls == 1 && seen.max_context == 4096 && seen.prompt_tokens == 3000 && seen.max_tokens == 500, "B9b and the pool is asked for that stop boundary, not the window (%u)", seen.max_context);
    const TpQwenPlan big = p.base(prompt_of(4000), options_of(10));
    CHECK(big.summary().service_work_quanta == 1 + 2 + 10, "B10 4000 tokens are the start, two read steps of 2048 and ten words: %llu", static_cast<unsigned long long>(big.summary().service_work_quanta));
    const TpQwenPlan tiny = p.base(prompt_of(1), options_of(1));
    CHECK(tiny.summary().service_work_quanta == 3, "B11 even a one-token request costs the start of a read, a read and a word: %llu", static_cast<unsigned long long>(tiny.summary().service_work_quanta));
    TpQwenPlanner zero_chunk = p;
    zero_chunk.read_chunk = 0;
    const TpQwenPlan zc = zero_chunk.base(prompt_of(100), options_of(10));
    CHECK(zc.summary().service_work_quanta == 1 + 100 + 10, "B13 a read chunk of zero counts a step a token: %llu", static_cast<unsigned long long>(zc.summary().service_work_quanta));
    const TpQwenPlan empty = p.base(prompt_of(0), options_of(10));
    CHECK(empty.summary().service_work_quanta == 1 + 1 + 10 && empty.summary().service_work_quanta > 0, "B14 an empty prompt still costs a read step: %llu", static_cast<unsigned long long>(empty.summary().service_work_quanta));
    TpQwenPlanner none = p;
    none.pages = nullptr;
    const TpQwenPlan np = none.base(prompt_of(100), options_of(10));
    CHECK(np.summary().admission.main_kv_pages == 0 && np.summary().admission.backend_kv_pages == 0 && np.summary().admission.active_lanes == 1, "B12 without a pool the request owns a lane and no pages");
}

static void test_lane_plans() {
    const std::vector<int> chat = tokens_of(400, 3);
    TpLaneMirror mirror(3);
    mirror.refresh(1, entry_of(chat, true, 256));
    mirror.refresh(2, entry_of(tokens_of(400, 9), true, 256));
    Seen seen;
    TpQwenPlanner p = planner_of(&mirror, &seen, RequestWindow{8192, 8192, false});
    p.read_chunk = 64;
    TpPromptFacts next;
    next.ids = chat;
    for (int i = 0; i < 50; ++i) { next.ids.push_back(700 + i); }
    const TpQwenPlan base = p.base(next, options_of(100));
    const std::vector<LaneCacheEntry> original{LaneCacheEntry{}, entry_of(chat, true, 256), entry_of(tokens_of(400, 9), true, 256)};
    const std::uint32_t want1 = static_cast<std::uint32_t>(join_lane_claim(next.ids, original, 1));
    CHECK(want1 > 0, "C0 the shape of the test: the chat's own lane gives back a part of its prompt (%u)", want1);
    const TpQwenPlan l0 = p.for_lane(0, base);
    const TpQwenPlan l1 = p.for_lane(1, base);
    const TpQwenPlan l2 = p.for_lane(2, base);
    CHECK(l1.summary().reusable_prompt_tokens == want1, "C1 the chat's own lane gives back what the old engine's join rule says (%u against %u)", l1.summary().reusable_prompt_tokens, want1);
    CHECK(l0.summary().reusable_prompt_tokens == 0 && l2.summary().reusable_prompt_tokens == 0, "C2 an empty lane and another chat's lane give back nothing (%u, %u)", l0.summary().reusable_prompt_tokens, l2.summary().reusable_prompt_tokens);
    CHECK(l1.lane.has_value() && *l1.lane == 1 && l0.lane.has_value() && *l0.lane == 0, "C3 a lane's plan names its lane");
    CHECK(!base.lane.has_value() && base.summary().reusable_prompt_tokens == 0, "C4 the base plan is not changed by planning a lane");
    const std::uint64_t base_work = 1 + (450 + 63) / 64 + 100;
    const std::uint64_t lane_work = base_work;
    CHECK(base.summary().service_work_quanta == base_work, "C5 the base plan's work is the start, the whole read in chunks of 64 and the words (%llu against %llu)", static_cast<unsigned long long>(base.summary().service_work_quanta), static_cast<unsigned long long>(base_work));
    CHECK(l1.summary().service_work_quanta == lane_work, "C6 a lane that reuses is charged the whole read (the restore point can be lower than the claim): %llu against %llu", static_cast<unsigned long long>(l1.summary().service_work_quanta), static_cast<unsigned long long>(base_work));
    CHECK(l1.summary().admission.main_kv_pages == base.summary().admission.main_kv_pages && l1.summary().prompt_tokens == base.summary().prompt_tokens && l1.max_tokens == base.max_tokens && l1.max_context == base.max_context, "C7 a lane's plan keeps the base plan's pages, length and words");
    CHECK(l1.ids == base.ids && l1.ids.use_count() >= 3, "C8 the prompt's ids are shared, not copied for every lane (%ld holders)", l1.ids.use_count());
    CHECK(seen.calls == 1, "C9 planning lanes does not ask the pool again (%d calls)", seen.calls);
    TpPromptFacts same;
    same.ids = chat;
    const TpQwenPlan sb = p.base(same, options_of(10));
    const TpQwenPlan sl = p.for_lane(1, sb);
    const std::uint32_t whole = static_cast<std::uint32_t>(join_lane_claim(same.ids, original, 1));
    CHECK(whole > 0 && sl.summary().reusable_prompt_tokens == std::min<std::uint32_t>(whole, 399), "C10 a prompt that is saved whole still reads one token (claim %u, reuse %u of %zu)", whole, sl.summary().reusable_prompt_tokens, same.ids.size());
    CHECK(sl.summary().reusable_prompt_tokens < sl.summary().prompt_tokens, "C11 reuse stays below the prompt");
    const TpQwenPlan nr = p.base(next, options_of(100, false));
    CHECK(p.for_lane(1, nr).summary().reusable_prompt_tokens == 0 && !nr.reuse_allowed, "C12 a request that says it takes no saved chat reads whole");
    TpQwenPlanner no_chats = p;
    no_chats.server_keeps_chats = false;
    const TpQwenPlan nk = no_chats.base(next, options_of(100));
    CHECK(no_chats.for_lane(1, nk).summary().reusable_prompt_tokens == 0 && !nk.reuse_allowed, "C13 a server that keeps no chats reads every prompt whole");
    TpQwenPlanner no_mirror = p;
    no_mirror.mirror = nullptr;
    CHECK(no_mirror.for_lane(1, base).summary().reusable_prompt_tokens == 0, "C14 without the copy of the lanes' memory nothing is reused");
    mirror.clear(1);
    CHECK(p.for_lane(1, base).summary().reusable_prompt_tokens == 0, "C15 a lane that was wiped gives back nothing");
    mirror.refresh(0, entry_of(chat, true, 256));
    CHECK(p.for_lane(0, base).summary().reusable_prompt_tokens == want1, "C16 a lane that was refreshed gives back its chat (%u)", p.for_lane(0, base).summary().reusable_prompt_tokens);
}

static void test_pictures() {
    const TpPromptFacts first = picture_prompt_of(400, 3, 100, 120, 1);
    TpLaneMirror mirror(4);
    mirror.refresh(0, entry_of(first.ledger, true, 256));
    mirror.refresh(1, entry_of(first.ids, true, 256));
    mirror.refresh(2, entry_of(picture_prompt_of(400, 3, 100, 120, 2).ledger, true, 256));
    TpQwenPlanner p = planner_of(&mirror, nullptr, RequestWindow{8192, 8192, false});
    p.mtp_k = 3;
    TpPromptFacts next = first;
    for (int i = 0; i < 50; ++i) { next.ids.push_back(700 + i); next.ledger.push_back(700 + i); }
    const TpQwenPlan base = p.base(next, options_of(100));
    CHECK(base.ledger != nullptr && *base.ledger == next.ledger && base.media == next.media && base.media_control == next.media_control, "F1 the plan carries the ledger, the pictures and their control");
    CHECK(base.key() == next.ledger && base.key() != *base.ids, "F2 the key of the chat's memory is the ledger, not the ids");
    const TpQwenPlan l0 = p.for_lane(0, base);
    const TpQwenPlan l1 = p.for_lane(1, base);
    const TpQwenPlan l2 = p.for_lane(2, base);
    CHECK(l0.summary().reusable_prompt_tokens > 120, "F3 the lane that holds the chat gives back what it holds past the picture (%u)", l0.summary().reusable_prompt_tokens);
    CHECK(l1.summary().reusable_prompt_tokens <= 100, "F4 a lane that holds only the placeholder ids gives back nothing past the first picture column (%u)", l1.summary().reusable_prompt_tokens);
    CHECK(l2.summary().reusable_prompt_tokens <= 100, "F5 a lane that holds another picture gives back nothing past the first picture column (%u)", l2.summary().reusable_prompt_tokens);
    CHECK(l0.ledger == base.ledger && l0.media == base.media && l0.media_control == base.media_control, "F6 a lane's plan keeps the pictures of the base plan");
    const TpRequestConfig req = build_request_config(TpQwenPlanner::request_facts(l0));
    CHECK(req.media == next.media && req.media_control == next.media_control && req.ledger_tokens == next.ledger && req.prompt_tokens == next.ids, "F7 the request the runner is handed carries the pictures, their control, the ledger and the prompt's real ids");
    CHECK(request_ledger(req) == next.ledger, "F8 the key the runner keeps the chat under is the ledger");
    CHECK(!req.use_lookup && req.mtp_k == 3, "F9 the guessing head stays on, the prompt lookup is off (the old route's rule for pictures)");
    const TpQwenPlan text = p.base(prompt_of(100), options_of(10));
    CHECK(text.ledger == nullptr && text.media == nullptr && text.media_control == nullptr && &text.key() == text.ids.get(), "F10 a text plan carries no picture and its key is the ids");
    const TpRequestConfig treq = build_request_config(TpQwenPlanner::request_facts(text));
    CHECK(treq.media == nullptr && treq.ledger_tokens.empty() && request_ledger(treq) == treq.prompt_tokens, "F11 and hands the runner none");
}

static void test_executor_shape() {
    TpLaneMirror mirror(2);
    const TpQwenPlanner p = planner_of(&mirror, nullptr);
    for (const int tokens : {1, 2, 100, 2047, 2048, 2049, 4000}) {
        for (const std::uint32_t words : {0U, 1U, 10U, 300U}) {
            try {
                const TpQwenPlan plan = p.base(prompt_of(tokens), options_of(words));
                const RequestPlanSummary& s = plan.summary();
                CHECK(s.admission.active_lanes == 1 && s.service_work_quanta > 0, "D1 the executor's two requirements hold (tokens %d, words %u)", tokens, words);
                CHECK(s.effective_output_tokens > 0 && s.reusable_prompt_tokens < s.prompt_tokens, "D2 the plan asks for at least one word and one token to read (tokens %d, words %u)", tokens, words);
                const TpQwenPlan lane = p.for_lane(0, plan);
                CHECK(lane.summary().service_work_quanta > 0 && lane.summary().reusable_prompt_tokens < lane.summary().prompt_tokens, "D3 and so does a lane's plan");
            } catch (const RequestError&) {
            }
        }
    }
}

static void test_request_for_the_runner() {
    TpLaneMirror mirror(2);
    long long cells = 0, differ = 0;
    for (const bool kvarn_whole : {false, true}) {
        for (const bool lookup : {false, true}) {
            for (const int mtp_k : {0, 3}) {
                for (const bool reuse : {false, true}) {
                    for (const bool keeps : {false, true}) {
                        for (const int stable : {-1, 0, 10, 99, 100, 150}) {
                            for (const int frontier : {-1, 40}) {
                                TpQwenPlanner p = planner_of(&mirror, nullptr, RequestWindow{8192, 4096, false});
                                p.kvarn_keeps_whole = kvarn_whole;
                                p.use_lookup        = lookup;
                                p.mtp_k             = mtp_k;
                                p.server_keeps_chats = keeps;
                                TpPromptFacts prompt = prompt_of(100, 4);
                                if (stable >= 0) { prompt.stable_prefix_tokens = static_cast<std::uint32_t>(stable); }
                                if (frontier >= 0) { prompt.rewrite_frontier = static_cast<std::uint32_t>(frontier); }
                                ResolvedExecutionOptions o = options_of(77, reuse);
                                o.sampling.temperature = 0.6f; o.sampling.top_k = 20; o.sampling.top_p = 0.95f; o.sampling.min_p = 0.02f; o.sampling.presence_penalty = 0.5f; o.sampling.frequency_penalty = 0.25f; o.sampling.seed = 424242424242ULL;
                                const TpQwenPlan plan = p.base(prompt, o);
                                TpRequestConfig got = build_request_config(TpQwenPlanner::request_facts(plan));
                                TpRequestConfig want;
                                want.prompt_tokens = prompt.ids;
                                want.max_output_tokens = 77;
                                want.max_context = static_cast<int>(effective_limit(p.window, 100));
                                want.mtp_k = mtp_k;
                                want.use_lookup = lookup;
                                want.prefix_cache = reuse && keeps;
                                want.sampling = SamplingOptions{.temperature = 0.6f, .top_k = 20, .top_p = 0.95f, .min_p = 0.02f, .presence_penalty = 0.5f, .frequency_penalty = 0.25f, .seed = 424242424242ULL};
                                if (frontier >= 0) { want.rewrite_checkpoint_frontier = static_cast<std::uint32_t>(frontier); }
                                want.cache_prefix_tokens = cut_request_cache_prefix(stable >= 0 ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(stable)) : std::nullopt, 100, kvarn_whole);
                                ++cells;
                                const bool same = got.prompt_tokens == want.prompt_tokens && got.max_output_tokens == want.max_output_tokens && got.max_context == want.max_context && got.mtp_k == want.mtp_k && got.use_lookup == want.use_lookup &&
                                                  got.prefix_cache == want.prefix_cache && got.sampling.temperature == want.sampling.temperature && got.sampling.top_k == want.sampling.top_k && got.sampling.top_p == want.sampling.top_p &&
                                                  got.sampling.min_p == want.sampling.min_p && got.sampling.presence_penalty == want.sampling.presence_penalty && got.sampling.frequency_penalty == want.sampling.frequency_penalty &&
                                                  got.sampling.seed == want.sampling.seed && got.rewrite_checkpoint_frontier == want.rewrite_checkpoint_frontier && got.cache_prefix_tokens == want.cache_prefix_tokens && !got.media && got.ledger_tokens.empty();
                                if (!same) { ++differ; }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(differ == 0 && cells == 2 * 2 * 2 * 2 * 2 * 6 * 2, "E1 the request the runner is handed is the old route's in every cell (%lld cells, %lld differ)", cells, differ);
    TpLaneMirror m2(2);
    TpQwenPlanner p = planner_of(&m2, nullptr);
    p.mtp_k = 3;
    TpPromptFacts prompt = prompt_of(100, 4);
    prompt.stable_prefix_tokens = 60;
    const TpQwenPlan base = p.base(prompt, options_of(20));
    const TpQwenPlan lane = p.for_lane(1, base);
    const TpRequestConfig a = build_request_config(TpQwenPlanner::request_facts(base));
    const TpRequestConfig b = build_request_config(TpQwenPlanner::request_facts(lane));
    CHECK(a.prompt_tokens == b.prompt_tokens && a.max_context == b.max_context && a.cache_prefix_tokens == 60 && b.cache_prefix_tokens == 60 && a.mtp_k == 3 && b.mtp_k == 3, "E2 a lane's plan hands the runner the same request as the base plan");
}

static void test_window_end() {
    TpLaneMirror mirror(2);
    Seen seen;
    TpQwenPlanner g = planner_of(&mirror, &seen);
    g.mtp_k = 3;
    const TpQwenPlan edge = g.base(prompt_of(1500), options_of(548));
    CHECK(edge.max_tokens == 544 && edge.summary().effective_output_tokens == 544 && edge.summary().requested_output_tokens == 548, "G1 the very end of the window is mtp_k + 1 = 4 words short: %d / %u asked %u", edge.max_tokens, edge.summary().effective_output_tokens, edge.summary().requested_output_tokens);
    CHECK(edge.summary().effective_limit_reason == FinishReason::OutputLimit, "G2 and it ends with the output limit, as the old route's did");
    CHECK(seen.max_tokens == 544 && edge.summary().service_work_quanta == 1 + 1 + 544, "G3 the pool and the work are counted for the words that can be written (%d, %llu)", seen.max_tokens, static_cast<unsigned long long>(edge.summary().service_work_quanta));
    CHECK(g.base(prompt_of(1500), options_of(544)).max_tokens == 544 && g.base(prompt_of(1500), options_of(545)).max_tokens == 544 && g.base(prompt_of(1500), options_of(543)).max_tokens == 543, "G4 the edge is exact: 543 stays, 544 stays, 545 is cut to 544");
    CHECK(g.base(prompt_of(1500), options_of(200)).max_tokens == 200, "G5 an answer that stops well before the window's end is not touched");
    TpQwenPlanner plain = planner_of(&mirror, nullptr);
    plain.mtp_k = 0;
    CHECK(plain.base(prompt_of(1500), options_of(548)).max_tokens == 548, "G6 a speed that guesses no words keeps every word the window allows");
    const TpQwenPlan zone = g.base(prompt_of(4090), options_of(6));
    CHECK(zone.max_context == 4096 && zone.max_tokens == 2, "G7 in the tolerance zone the end is the capacity's: %d words of 6", zone.max_tokens);
    const TpQwenPlan none = g.base(prompt_of(4095), options_of(1));
    CHECK(none.max_tokens == 1 && none.summary().effective_output_tokens == 1, "G8 at least one word is always allowed (the prompt's first word comes from its last token)");
    TpQwenPlanner pooled = g;
    pooled.window = RequestWindow{4096, 2048, true};
    CHECK(pooled.base(prompt_of(4000), options_of(96)).max_tokens == 92, "G9 a pooled server's end is the capacity's too: %d", pooled.base(prompt_of(4000), options_of(96)).max_tokens);
    const TpQwenPlan lane = g.for_lane(1, edge);
    CHECK(lane.max_tokens == 544 && lane.summary().effective_output_tokens == 544, "G10 a lane's plan keeps the cut");
    const TpRequestFacts f = TpQwenPlanner::request_facts(edge);
    CHECK(f.max_tokens == 544, "G11 the runner is handed the same number of words as the executor counts (%d)", f.max_tokens);
}

static void test_never_below_the_charge() {
    TpLaneMirror mirror(2);
    Seen seen;
    const TpQwenPlanner p = [&] { TpQwenPlanner q = planner_of(&mirror, &seen); q.read_chunk = 512; return q; }();
    long long grid = 0, below = 0;
    for (int prompt = 1; prompt <= 1900; prompt += (prompt < 60 ? 1 : 37)) {
        for (int words : {1, 2, 5, 40}) {
            const TpQwenPlan plan = p.base(prompt_of(static_cast<std::size_t>(prompt)), options_of(words));
            for (int restore = 0; restore < prompt; restore += (prompt < 80 ? 1 : 53)) {
                const long long to_read = prompt - restore;
                const long long pieces  = (to_read + 511) / 512;
                const long long charged = 1 + pieces + (words - 1);
                ++grid;
                if (static_cast<long long>(plan.summary().service_work_quanta) < charged) { ++below; }
            }
        }
    }
    CHECK(grid > 1000 && below == 0, "H1 whatever point the runner restores from, the plan is never below what the executor charges (%lld cases, %lld below)", grid, below);
}

int main() {
    test_never_below_the_charge();
    test_refusals();
    test_numbers();
    test_window_end();
    test_lane_plans();
    test_pictures();
    test_executor_shape();
    test_request_for_the_runner();
    std::printf("tp_qwen_plan: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
