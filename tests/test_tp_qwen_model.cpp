#include "runtime/tp2/media_ledger.h"
#include "runtime/tp2/tp_program.h"
#include "runtime/tp2/tp_qwen_model.h"

#include <starlight/targets/qwen3_6/vision_control.h>

#include <cstdint>
#include <cstdio>
#include <memory>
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

struct ToyPrompt {
    TpPromptFacts facts;
};
struct ToyReader {
    static TpPromptFacts facts(const ToyPrompt& p) { return p.facts; }
};
using Model = TpQwenModelOf<ToyPrompt, ToyReader>;

struct ToyPackage {
    using PreparedPrompt  = ToyPrompt;
    using RequestBasePlan = TpQwenPlan;
    using RequestPlan     = TpQwenPlan;
};

static std::vector<int> tokens_of(int count, int seed) {
    std::vector<int> t;
    for (int i = 0; i < count; ++i) { t.push_back(10 + (seed * 7 + i * 13) % 97); }
    return t;
}

static ToyPrompt prompt_of(int tokens, int seed = 1) {
    ToyPrompt p;
    p.facts.ids = tokens_of(tokens, seed);
    return p;
}

static ResolvedExecutionOptions options_of(std::uint32_t words, bool reuse = true) {
    ResolvedExecutionOptions o;
    o.requested_output_tokens = words;
    o.allow_prefix_reuse      = reuse;
    return o;
}

static TpQwenPlanner planner_of(const TpLaneMirror* mirror) {
    TpQwenPlanner p;
    p.window = RequestWindow{4096, 2048, false};
    p.pages  = [](std::size_t prompt_tokens, int max_tokens, std::uint32_t) { return KvLanePages{static_cast<std::uint32_t>((prompt_tokens + static_cast<std::size_t>(max_tokens) + 15) / 16), 7U}; };
    p.mirror = mirror;
    p.mtp_k  = 3;
    return p;
}

static void test_facts() {
    using namespace starlight::targets::qwen3_6;
    PreparedPromptData d;
    d.token_ids = {5, 6, 7, 8};
    TpPromptFacts f = prompt_facts_of(d);
    CHECK(f.ids == std::vector<int>({5, 6, 7, 8}) && !f.has_media && !f.rewrite_frontier.has_value() && !f.stable_prefix_tokens.has_value(), "A1 a plain prompt: its ids and nothing else");
    CHECK(f.ledger.empty() && f.media == nullptr && f.media_control == nullptr, "A1b a plain prompt carries no ledger and no pictures (its ids are its key)");
    d.identity.rewrite_checkpoint = RewriteCheckpointSpec{RewriteCheckpointKind::TurnClosure, 3};
    d.identity.stable_prefix_tokens = 2;
    d.token_ids = {5, 151655, 151655, 8};
    d.vision_items.emplace_back();
    d.vision_items[0].content_digest[0] = 0x42;
    d.vision_items[0].grid           = starlight::targets::qwen3_6::VisionGrid{1, 4, 6};
    d.vision_items[0].token_spans.push_back(starlight::targets::qwen3_6::TokenSpan{1, 2});
    f = prompt_facts_of(d);
    CHECK(f.has_media, "A2 a prompt with a picture says so");
    CHECK(f.media != nullptr && f.media->token_ids == d.token_ids && f.media->vision_items.size() == 1 && f.media_control == nullptr, "A2b the pictures travel with the facts (the control is the model's to build)");
    CHECK(f.ledger.size() == 4 && f.ledger[0] == 5 && f.ledger[3] == 8 && f.ledger[1] >= kMediaLedgerBase && f.ledger[2] >= kMediaLedgerBase && f.ledger[1] != f.ledger[2], "A2c the ledger holds the real ids outside the picture and a pseudo id for each of its columns");
    d.vision_items[0].content_digest[0] = 0x43;
    CHECK(prompt_facts_of(d).ledger[1] != f.ledger[1], "A2d another picture at the same columns has other ledger ids");
    d.vision_items[0].content_digest[0] = 0x42;
    {
        auto other = d;
        other.vision_items[0].grid.width = 7;
        CHECK(prompt_facts_of(other).ledger[1] != f.ledger[1], "A2e the same picture sampled to another grid has other ledger ids");
        other = d;
        other.vision_items[0].modality = starlight::targets::qwen3_6::PromptModality::Video;
        CHECK(prompt_facts_of(other).ledger[1] != f.ledger[1], "A2f a video is not the image of the same bytes");
        other = d;
        other.vision_items[0].timestamps = {0.5, 1.0};
        CHECK(prompt_facts_of(other).ledger[1] != f.ledger[1], "A2g two samplings of one video have other ledger ids");
        other = d;
        other.vision_items[0].token_spans[0] = starlight::targets::qwen3_6::TokenSpan{2, 1};
        const std::vector<int> moved = prompt_facts_of(other).ledger;
        CHECK(moved[1] == 151655 && moved[2] >= kMediaLedgerBase, "A2h only the columns of the picture's spans hold pseudo ids (%d, %d)", moved[1], moved[2]);
    }
    CHECK(f.rewrite_frontier.has_value() && *f.rewrite_frontier == 3, "A3 the rewrite checkpoint's frontier is read from the prompt's identity");
    CHECK(f.stable_prefix_tokens.has_value() && *f.stable_prefix_tokens == 2, "A4 the stable prefix is read from the prompt's identity");
    d.identity.rewrite_checkpoint.reset();
    d.identity.stable_prefix_tokens.reset();
    f = prompt_facts_of(d);
    CHECK(!f.rewrite_frontier.has_value() && !f.stable_prefix_tokens.has_value(), "A5 a prompt that names neither has neither");
}

static void test_repair_line() {
    long long cells = 0, wrong = 0;
    for (const bool whole : {false, true}) {
        for (const int stable : {-1, 0, 5, 9, 10, 11}) {
            const std::optional<std::uint32_t> s = stable < 0 ? std::nullopt : std::optional<std::uint32_t>(static_cast<std::uint32_t>(stable));
            const bool want = whole && stable > 0 && stable < 10;
            ++cells;
            if (repair_cut_is_dropped(whole, s, 10) != want) { ++wrong; }
        }
    }
    CHECK(wrong == 0 && cells == 12, "B1 the cut is dropped only on the plain speed on the KVarN cache, for a stable prefix inside the prompt (%lld wrong of %lld)", wrong, cells);
    CHECK(repair_cut_is_dropped(true, std::optional<std::uint32_t>(9), 10) && !repair_cut_is_dropped(true, std::optional<std::uint32_t>(10), 10) && !repair_cut_is_dropped(true, std::optional<std::uint32_t>(0), 10),
          "B2 the edges: one token inside is dropped, the whole prompt and zero are not");
}

static void test_plans() {
    TpLaneMirror mirror(2);
    TpLaneReports reports(2, 3, SpeculativeBackend::Mtp);
    std::vector<std::string> said;
    TpQwenModelHooks hooks;
    hooks.say = [&](const std::string& s) { said.push_back(s); };
    TpQwenPlanner planner = planner_of(&mirror);
    Model model(planner, reports, hooks);

    const ToyPrompt p = prompt_of(300, 4);
    const TpQwenPlan base = model.plan_base(p, options_of(40));
    const TpQwenPlan want = planner.base(p.facts, options_of(40));
    CHECK(base.value.prompt_tokens == want.value.prompt_tokens && base.value.admission.main_kv_pages == want.value.admission.main_kv_pages && base.value.admission.backend_kv_pages == want.value.admission.backend_kv_pages &&
              base.max_tokens == want.max_tokens && base.max_context == want.max_context && base.mtp_k == 3 && *base.ids == p.facts.ids && !base.lane.has_value(),
          "C1 the base plan is the planner's, for the prompt the reader gave");
    CHECK(said.empty(), "C2 a request with no cut to keep says nothing");

    LaneCacheEntry e;
    e.cached_tokens        = std::vector<int>(p.facts.ids.begin(), p.facts.ids.begin() + 280);
    e.cache_valid          = true;
    e.gdn_ckpt_valid       = true;
    e.gdn_ckpt_token_count = 256;
    mirror.refresh(1, e);
    const TpQwenPlan l1 = model.plan_lane(1, p, base);
    const TpQwenPlan l0 = model.plan_lane(0, p, base);
    CHECK(l1.lane.has_value() && *l1.lane == 1 && l1.value.reusable_prompt_tokens == planner.for_lane(1, base).value.reusable_prompt_tokens && l1.value.reusable_prompt_tokens > 0, "C3 the lane that holds the chat gives it back (%u tokens)", l1.value.reusable_prompt_tokens);
    CHECK(l0.lane.has_value() && *l0.lane == 0 && l0.value.reusable_prompt_tokens == 0, "C4 the lane that holds nothing gives nothing back");

    ToyPrompt pic = prompt_of(50);
    pic.facts.has_media = true;
    pic.facts.media     = std::make_shared<const starlight::targets::qwen3_6::PreparedPromptData>();
    pic.facts.ledger    = pic.facts.ids;
    bool refused = false;
    try {
        (void)model.plan_base(pic, options_of(10));
    } catch (const RequestError& err) {
        refused = err.kind() == RequestErrorKind::Unavailable && std::string(err.what()).find("does not take pictures") != std::string::npos;
    }
    CHECK(refused, "C5 a start with no way to check pictures refuses them in words (Unavailable)");
    {
        int built = 0;
        auto control = std::make_shared<const starlight::targets::qwen3_6::VisionControl>();
        TpQwenModelHooks pic_hooks;
        pic_hooks.media_control = [&](const starlight::targets::qwen3_6::PreparedPromptData& d) {
            ++built;
            CHECK(&d == pic.facts.media.get(), "C5b the hook is handed the prompt's own pictures");
            return control;
        };
        Model pic_model(planner_of(&mirror), reports, pic_hooks);
        const TpQwenPlan pp = pic_model.plan_base(pic, options_of(10));
        CHECK(built == 1 && pp.media == pic.facts.media && pp.media_control == control && pp.ledger != nullptr && *pp.ledger == pic.facts.ids, "C5c the control the hook built is in the plan, with the pictures and the ledger (hook called %d times)", built);
        (void)pic_model.plan_lane(0, pic, pp);
        CHECK(built == 1, "C5d planning a lane does not build the control again");
        (void)pic_model.plan_base(prompt_of(50), options_of(10));
        CHECK(built == 1, "C5e a text prompt never calls the hook");
        TpQwenModelHooks bad_hooks;
        bad_hooks.media_control = [](const starlight::targets::qwen3_6::PreparedPromptData&) -> std::shared_ptr<const starlight::targets::qwen3_6::VisionControl> { throw std::invalid_argument("vision item has no patch payload"); };
        Model bad_model(planner_of(&mirror), reports, bad_hooks);
        std::string said_by_check;
        try {
            (void)bad_model.plan_base(pic, options_of(10));
        } catch (const std::invalid_argument& err) {
            said_by_check = err.what();
        }
        CHECK(said_by_check == "vision item has no patch payload", "C5f what the host check says reaches the client unchanged ('%s')", said_by_check.c_str());
    }

    TpQwenPlanner whole = planner_of(&mirror);
    whole.kvarn_keeps_whole = true;
    Model model2(whole, reports, hooks);
    ToyPrompt cut = prompt_of(100);
    cut.facts.stable_prefix_tokens = 60;
    const TpQwenPlan cp = model2.plan_base(cut, options_of(10));
    CHECK(said.size() == 1 && said[0] == limit_repair_whole_line() && cp.cache_prefix_tokens == 0, "C6 the cut is dropped on that start and the plain words are said once (%zu lines)", said.size());
    (void)model2.plan_base(cut, options_of(10));
    CHECK(said.size() == 2, "C7 and once for each request");
    ToyPrompt whole_prompt = prompt_of(100);
    whole_prompt.facts.stable_prefix_tokens = 100;
    (void)model2.plan_base(whole_prompt, options_of(10));
    CHECK(said.size() == 2, "C8 a stable prefix that is the whole prompt cuts nothing: nothing said");
    Model model3(planner_of(&mirror), reports, hooks);
    const TpQwenPlan kept = model3.plan_base(cut, options_of(10));
    CHECK(said.size() == 2 && kept.cache_prefix_tokens == 60, "C9 on a start that keeps the cut the cut is kept and nothing is said (cut %u)", kept.cache_prefix_tokens);
    ToyPrompt refused_prompt = prompt_of(5000);
    refused_prompt.facts.stable_prefix_tokens = 60;
    bool refused_long = false;
    try {
        (void)model2.plan_base(refused_prompt, options_of(10));
    } catch (const RequestError&) {
        refused_long = true;
    }
    CHECK(refused_long && said.size() == 2, "C9b a request that is refused says nothing of its cut (%zu lines)", said.size());
    Model quiet(whole, reports, TpQwenModelHooks{});
    (void)quiet.plan_base(cut, options_of(10));
    CHECK(said.size() == 2, "C10 a model with no log hook plans and says nothing");
}

static void test_payload() {
    TpLaneMirror mirror(1);
    TpLaneReports reports(1, 3, SpeculativeBackend::Mtp);
    TpQwenPlanner planner = planner_of(&mirror);
    planner.use_lookup    = true;
    Model model(planner, reports, TpQwenModelHooks{});
    ToyPrompt p = prompt_of(120, 2);
    p.facts.rewrite_frontier   = 90;
    p.facts.stable_prefix_tokens = 100;
    ResolvedExecutionOptions o = options_of(64);
    o.sampling.temperature = 0.7f;
    o.sampling.top_k       = 40;
    o.sampling.seed        = 1234;
    TpQwenPlan base = model.plan_base(p, o);
    TpQwenPlan plan = model.plan_lane(0, p, base);
    const TpRequestConfig expect = build_request_config(TpQwenPlanner::request_facts(plan));
    ToyPrompt moved = p;
    const std::shared_ptr<void> payload = model.begin_payload(std::move(moved), std::move(plan));
    const auto* got = static_cast<const TpRequestConfig*>(payload.get());
    CHECK(got != nullptr && got->prompt_tokens == p.facts.ids && got->max_output_tokens == 64 && got->max_context == expect.max_context && got->mtp_k == 3 && !got->use_lookup && got->prefix_cache, "D1 the card side is handed the request: ids, words, window, speed, no lookup on a speed that guesses words, cache");
    CHECK(got != nullptr && got->sampling.temperature == 0.7f && got->sampling.top_k == 40 && got->sampling.seed == 1234, "D2 with the request's sampling");
    CHECK(got != nullptr && expect.rewrite_checkpoint_frontier.has_value() && *expect.rewrite_checkpoint_frontier == 90 && !got->rewrite_checkpoint_frontier.has_value(), "D3 the multi-chat runner's prefill is plain chunked: no mid-prefill checkpoint frontier (the plan had one: %d)", expect.rewrite_checkpoint_frontier.has_value() ? 1 : 0);
    CHECK(got != nullptr && got->cache_prefix_tokens == expect.cache_prefix_tokens && got->cache_prefix_tokens == 100, "D3b with the chat's cut");
    CHECK(got != nullptr && got->media == nullptr && got->ledger_tokens.empty() && !got->noverify && !got->fakeaccept, "D4 and nothing a text request has no use for");

    ToyPrompt pic = prompt_of(120, 2);
    pic.facts.has_media = true;
    pic.facts.media     = std::make_shared<const starlight::targets::qwen3_6::PreparedPromptData>();
    pic.facts.ledger    = pic.facts.ids;
    for (int c = 30; c < 60; ++c) { pic.facts.ledger[static_cast<std::size_t>(c)] = kMediaLedgerBase + c; }
    auto control = std::make_shared<const starlight::targets::qwen3_6::VisionControl>();
    TpQwenModelHooks pic_hooks;
    pic_hooks.media_control = [&](const starlight::targets::qwen3_6::PreparedPromptData&) { return control; };
    Model pic_model(planner, reports, pic_hooks);
    TpQwenPlan pic_plan = pic_model.plan_lane(0, pic, pic_model.plan_base(pic, o));
    ToyPrompt pic_moved = pic;
    const std::shared_ptr<void> pic_payload = pic_model.begin_payload(std::move(pic_moved), std::move(pic_plan));
    const auto* pg = static_cast<const TpRequestConfig*>(pic_payload.get());
    CHECK(pg != nullptr && pg->media == pic.facts.media && pg->media_control == control && pg->ledger_tokens == pic.facts.ledger && pg->prompt_tokens == pic.facts.ids, "D7 the card side is handed the pictures, their control, the ledger and the real ids");
    CHECK(pg != nullptr && pg->mtp_k == 3 && !pg->use_lookup && !pg->rewrite_checkpoint_frontier.has_value() && request_ledger(*pg) == pic.facts.ledger, "D8 the guessing head stays on, no lookup, no mid-prefill checkpoint, and the chat is kept under its ledger");
}

static void test_payload_plain_speed() {
    TpLaneMirror mirror(1);
    TpLaneReports reports(1, 0, SpeculativeBackend::None);
    TpQwenPlanner planner = planner_of(&mirror);
    planner.mtp_k         = 0;
    planner.use_lookup    = true;
    Model model(planner, reports, TpQwenModelHooks{});
    ToyPrompt p = prompt_of(120, 2);
    p.facts.rewrite_frontier = 90;
    TpQwenPlan plan = model.plan_lane(0, p, model.plan_base(p, options_of(64)));
    ToyPrompt moved = p;
    const std::shared_ptr<void> payload = model.begin_payload(std::move(moved), std::move(plan));
    const auto* got = static_cast<const TpRequestConfig*>(payload.get());
    CHECK(got != nullptr && got->mtp_k == 0 && got->use_lookup, "D5 without guessed words the lookup stays on");
    CHECK(got != nullptr && !got->rewrite_checkpoint_frontier.has_value(), "D6 and the checkpoint frontier is dropped on every speed");
}

static void test_reports_and_memory() {
    TpLaneMirror mirror(2);
    TpLaneReports reports(2, 3, SpeculativeBackend::Mtp);
    int resets = 0;
    TpQwenModelHooks hooks;
    hooks.memory = [] {
        MemorySummary m;
        m.max_context = 777;
        return m;
    };
    hooks.reset_peaks = [&] { ++resets; };
    Model model(planner_of(&mirror), reports, hooks);
    reports.record(1, TpLaneNumbers{2000.0, 4.0, 8, 12, 1});
    CHECK(model.timings(1).prefill_seconds == 2.0 && model.timings(1).decode_seconds == 4.0 && model.timings(0).decode_seconds == 0.0, "E1 the model reports the lane's timings");
    CHECK(model.stats(1).rounds == 8 && model.stats(1).drafted_tokens == 25 && model.stats(1).accepted_tokens == 12 && model.stats(0).rounds == 0, "E2 and the lane's guessing numbers");
    CHECK(model.memory_summary().max_context == 777, "E3 the memory summary is the engine's");
    model.reset_memory_peaks();
    CHECK(resets == 1, "E4 the reset reaches the engine");
    TpQwenModelHooks none;
    Model bare(planner_of(&mirror), reports, none);
    CHECK(bare.memory_summary().max_context == 0, "E5 no hook: an empty summary");
    bare.reset_memory_peaks();
    TpQwenModelHooks thrower;
    thrower.memory      = []() -> MemorySummary { throw std::runtime_error("no"); };
    thrower.reset_peaks = [] { throw std::runtime_error("no"); };
    Model bad(planner_of(&mirror), reports, thrower);
    CHECK(bad.memory_summary().max_context == 0, "E6 a summary that throws is an empty summary, not a crash");
    bad.reset_memory_peaks();
    CHECK(true, "E7 a reset that throws is swallowed");
}

static void test_program() {
    TpLaneMirror mirror(2);
    TpLaneReports reports(2, 3, SpeculativeBackend::Mtp);
    Model model(planner_of(&mirror), reports, TpQwenModelHooks{});
    UnitPort port;
    TpProgramGeometry g;
    g.lanes                   = 2;
    g.pool.text_pool_pages    = 40;
    g.pool.backend_pool_pages = 14;
    g.pool.row_pages          = 40;
    g.page_tokens             = 16;
    TpProgram<ToyPackage, Model> program(model, port, g);
    const ToyPrompt p = prompt_of(300, 5);
    const TpQwenPlan base = program.plan_request_base(p, options_of(20));
    const TpQwenPlan plan = program.plan_request_for_lane(0, p, base);
    CHECK(plan.value.admission.main_kv_pages == 20 && plan.value.admission.backend_kv_pages == 7 && program.can_admit_lane(0, plan) && program.can_admit_lane(1, plan), "F1 the program admits what the pool holds: %u pages of chat, %u of the head",
          plan.value.admission.main_kv_pages, plan.value.admission.backend_kv_pages);
    const ToyPrompt big = prompt_of(1900, 3);
    const TpQwenPlan bp = program.plan_request_for_lane(0, big, program.plan_request_base(big, options_of(100)));
    CHECK(!program.can_admit_lane(0, bp), "F2 a request the pool cannot hold is not admitted");
    CHECK(program.admission_capacity().active_lanes == 2 && program.admission_capacity().main_kv_pages == 40, "F3 the capacity the executor reads is the pool's");
    reports.record(0, TpLaneNumbers{1000.0, 2.0, 3, 4, 0});
    CHECK(program.generation_timings_lane(0).prefill_seconds == 1.0 && program.speculative_stats_lane(0).accepted_tokens == 4, "F4 the program's reports are the model's");
}

int main() {
    test_facts();
    test_repair_line();
    test_plans();
    test_payload();
    test_payload_plain_speed();
    test_reports_and_memory();
    test_program();
    std::printf("tp_qwen_model: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
