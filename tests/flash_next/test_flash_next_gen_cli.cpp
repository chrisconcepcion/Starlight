#include <algorithm>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "gen_cli.h"

using namespace starlight::flash_next;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

struct Parsed {
    GenCliExtras x;
    std::vector<std::string> left;
    int next_calls = 0;
};
Parsed parse_all(const std::vector<std::string>& argv) {
    Parsed p;
    for (std::size_t i = 0; i < argv.size(); ++i) {
        auto next = [&]() -> const char* {
            ++p.next_calls;
            return argv.at(++i).c_str();
        };
        if (!p.x.parse(argv[i], next)) {
            p.left.push_back(argv[i]);
            if (i + 1 < argv.size() && argv[i].rfind("--", 0) == 0 && argv[i + 1].rfind("--", 0) != 0) p.left.push_back(argv[++i]);
        }
    }
    return p;
}

struct LoopResult {
    std::vector<int> ids;
    std::string stopped_by;
};
LoopResult toy_loop(int n_new, int min_new, int wants_stop_at) {
    const std::vector<int> stops = {7, 9};
    const StopPolicy pol{min_new};
    int generated = 0;
    auto valid = make_valid([](int id) { return id != 5; }, stops, pol, generated);
    std::mt19937_64 rng{1};
    bool seeded = false;
    SamplerOptions so;
    LoopResult r;
    while (generated < n_new) {
        std::vector<float> lg(16, 0.f);
        lg[3] = 1.f;
        lg[5] = 9.f;
        if (generated >= wants_stop_at) lg[7] = 8.f;
        const int id = sample_next(lg, 16, valid, so, rng, seeded);
        if (id < 0) {
            r.stopped_by = "no-valid-token";
            break;
        }
        r.ids.push_back(id);
        ++generated;
        if (std::find(stops.begin(), stops.end(), id) != stops.end()) {
            r.stopped_by = "stop-token";
            break;
        }
        if (generated >= n_new) {
            r.stopped_by = "n";
            break;
        }
    }
    return r;
}

}

int main() {
    {
        Parsed p = parse_all({"--gguf", "m.gguf", "--prompt-file", "/tmp/p.txt", "--n", "192", "--min-new", "192", "--greedy", "--print-token-ids", "--cold-only", "--presence-penalty", "1.5", "--max-ctx", "2048"});
        check("parse: every new flag is consumed and sets its field",
              p.x.prompt_file == "/tmp/p.txt" && p.x.min_new == 192 && p.x.greedy && p.x.print_token_ids && p.x.cold_only && p.x.presence_penalty == 1.5f);
        check("parse: the existing flags (--gguf --n --max-ctx and their values) are NOT consumed: they fall through to main's own chain",
              p.left == std::vector<std::string>({"--gguf", "m.gguf", "--n", "192", "--max-ctx", "2048"}));
        check("parse: a value is pulled exactly once per value flag (3), never for boolean flags", p.next_calls == 3);
        Parsed q = parse_all({"--gguf", "m.gguf", "--prompt", "hi"});
        check("parse: with none of the new flags the defaults are inert (no min-new, no greedy flag, no penalty, no file)",
              q.x.prompt_file.empty() && q.x.min_new == 0 && !q.x.greedy && !q.x.print_token_ids && !q.x.cold_only && q.x.presence_penalty == 0.f);
    }

    {
        GenCliExtras g;
        g.greedy = true;
        SamplerOptions hot;
        hot.temperature = 0.7f;
        check("validate: --greedy together with --temp 0.7 is refused and the message names both", g.validate(hot, 192, 0).find("--greedy") != std::string::npos && g.validate(hot, 192, 0).find("--temp 0.7") != std::string::npos);
        GenCliExtras gp = g;
        gp.presence_penalty = 1.5f;
        check("validate: --greedy together with --presence-penalty is refused (penalties are skipped under greedy: the run would not be what was asked)", !gp.validate(SamplerOptions{}, 192, 0).empty());
        check("validate: --greedy alone, --temp alone and a plain greedy default are all coherent", g.validate(SamplerOptions{}, 192, 0).empty() && GenCliExtras{}.validate(hot, 192, 0).empty() && GenCliExtras{}.validate(SamplerOptions{}, 64, 1).empty());
        GenCliExtras m;
        m.min_new = 192;
        GenCliExtras neg;
        neg.min_new = -1;
        check("validate: --min-new == --n is coherent, --min-new > --n is refused (the window could never be satisfied), negative is refused",
              m.validate(SamplerOptions{}, 192, 0).empty() && !m.validate(SamplerOptions{}, 191, 0).empty() && !neg.validate(SamplerOptions{}, 5, 0).empty());
        GenCliExtras f;
        f.prompt_file = "/tmp/p.txt";
        check("validate: --prompt-file alone is coherent; together with --prompt/--chat/--ids it is refused (one prompt source)", f.validate(SamplerOptions{}, 5, 0).empty() && !f.validate(SamplerOptions{}, 5, 1).empty());
        SamplerOptions a = g.apply(hot);
        GenCliExtras pp;
        pp.presence_penalty = 1.5f;
        check("apply: --greedy forces temperature 0; the presence penalty is carried into the options; without --greedy the temperature is untouched",
              a.temperature == 0.f && pp.apply(hot).temperature == 0.7f && pp.apply(hot).presence_penalty == 1.5f);
    }

    {
        const std::string path = "/tmp/flash_gen_cli_test_" + std::to_string(::getpid()) + ".bin";
        std::string big;
        std::mt19937 g{7};
        for (int i = 0; i < 300000; ++i) big.push_back(static_cast<char>(g() & 0xFF));
        big += "\nQuestion: how many?\n";
        {
            std::ofstream o(path, std::ios::binary);
            o << big;
        }
        std::string got, err;
        const bool ok = read_whole_file(path, got, &err);
        check("prompt file: " + std::to_string(big.size()) + " bytes (more than twice the 131072-byte argv cap) round-trip byte for byte, binary-safe", ok && got == big);
        {
            std::ofstream o(path, std::ios::binary);
            o << "abc\n";
        }
        std::string nl;
        check("prompt file: a trailing newline is preserved (the prompt is the file's exact bytes)", read_whole_file(path, nl) && nl == "abc\n");
        {
            std::ofstream o(path, std::ios::binary);
            o << "abc";
        }
        std::string nonl;
        check("prompt file: no newline is added to a file that has none", read_whole_file(path, nonl) && nonl == "abc");
        std::remove(path.c_str());
        std::string none, why;
        check("prompt file: a missing file is reported by path, not read as an empty prompt", !read_whole_file("/nonexistent/dir/prompt.txt", none, &why) && why.find("/nonexistent/dir/prompt.txt") != std::string::npos);
    }

    {
        const LoopResult free_run = toy_loop(192, 0, 5);
        check("baseline: WITHOUT --min-new a model that wants to stop at step 5 ends the run at 6 tokens, 'stop-token' (the window is not guaranteed)",
              free_run.ids.size() == 6 && free_run.stopped_by == "stop-token" && free_run.ids.back() == 7);
        const LoopResult pinned = toy_loop(192, 192, 5);
        bool no_stop = true;
        for (int id : pinned.ids) no_stop = no_stop && id != 7 && id != 9 && id != 5;
        check("--min-new 192 --n 192: exactly 192 tokens even though the model wants to stop from step 5, none of them a stop id or an invalid token, stopped_by 'n'",
              pinned.ids.size() == 192 && no_stop && pinned.stopped_by == "n");
        const LoopResult after = toy_loop(20, 10, 5);
        check("--min-new 10 --n 20: the stop is allowed from the 11th token on (the model may then end the run naturally): 11 tokens, last is the stop id",
              after.ids.size() == 11 && after.ids.back() == 7 && after.stopped_by == "stop-token");
        const LoopResult none = toy_loop(192, 192, 100000);
        check("--min-new 192 when the model never wants to stop: still exactly 192, 'n'", none.ids.size() == 192 && none.stopped_by == "n");
        const std::vector<int> stops = {7, 9};
        const StopPolicy pol{10};
        int generated = 9;
        auto valid = make_valid([](int id) { return id != 5; }, stops, pol, generated);
        const bool masked = !valid(7) && !valid(9) && valid(3) && !valid(5);
        generated = 10;
        const bool open = valid(7) && valid(9) && valid(3) && !valid(5);
        check("make_valid: one filter object follows the live token count (stop ids masked at 9 tokens, allowed at 10) and never re-enables an invalid token", masked && open);
        check("StopPolicy label: 'suppress-until-192' for min-new 192, 'none' for 0", StopPolicy{192}.label() == "suppress-until-192" && StopPolicy{0}.label() == "none");
    }

    {
        TokenCounts c(8);
        c.add(3);
        c.add(3);
        c.add(-1);
        c.add(8);
        c.add(99);
        check("TokenCounts: counts occurrences, ignores ids outside the vocabulary", c.v[3] == 2 && std::count(c.v.begin(), c.v.end(), 0) == 7);
        std::vector<float> lg(8, 0.f);
        lg[2] = 5.0f;
        lg[3] = 5.5f;
        std::mt19937_64 rng{1};
        bool seeded = false;
        SamplerOptions so;
        so.temperature = 1.f;
        so.top_k = 1;
        so.top_p = 1.f;
        so.presence_penalty = 1.0f;
        TokenCounts none(8);
        so.counts = &none.v;
        const int before = sample_next(lg, 8, [](int) { return true; }, so, rng, seeded);
        so.counts = &c.v;
        const int after = sample_next(lg, 8, [](int) { return true; }, so, rng, seeded);
        check("presence wiring: with token 3 already generated, a penalty of 1.0 moves the choice from 3 (5.5) to 2 (5.0)", before == 3 && after == 2);
    }

    {
        SamplerOptions so;
        so.temperature = 0.f;
        so.top_k = 20;
        so.top_p = 0.8f;
        so.presence_penalty = 1.5f;
        so.seed = 41;
        check("summary sampling: a greedy run states only what acted (no top-k/top-p/presence/seed of a run that never sampled)", summary_sampling(so) == "summary sampling mode=greedy temperature=0");
        SamplerOptions th;
        th.temperature = 1.0f;
        th.top_k = 20;
        th.top_p = 0.95f;
        th.presence_penalty = 0.f;
        th.seed = 41;
        SamplerOptions in;
        in.temperature = 0.7f;
        in.top_k = 20;
        in.top_p = 0.80f;
        in.presence_penalty = 1.5f;
        in.seed = 42;
        check("summary sampling: the thinking and instruct configurations are echoed exactly as applied",
              summary_sampling(th) == "summary sampling mode=sampled temperature=1 top_k=20 top_p=0.95 presence_penalty=0 seed=41" &&
                  summary_sampling(in) == "summary sampling mode=sampled temperature=0.7 top_k=20 top_p=0.8 presence_penalty=1.5 seed=42");
        check("summary stop: states the EOS policy, the window and what ended the run",
              summary_stop(StopPolicy{192}, 192, 192, "n") == "summary stop eos_policy=suppress-until-192 min_new=192 n_requested=192 generated=192 stopped_by=n" &&
                  summary_stop(StopPolicy{0}, 64, 6, "stop-token") == "summary stop eos_policy=none min_new=0 n_requested=64 generated=6 stopped_by=stop-token");
        check("summary token_ids: comma-separated generated ids (the harness hashes them itself)", summary_ids({5, 6, 7}) == "summary token_ids 5,6,7" && summary_ids({}) == "summary token_ids ");
    }

    {
        check("score_first_position: --score-from 1 (the default) scores every position (first = 0)", score_first_position(1, 10075) == 0 && score_first_position(1, 1) == 0);
        check("score_first_position: --score-from 9997 over a 10075-token sequence feeds 9996 tokens WITHOUT logits and keeps the logits of only the last 79",
              score_first_position(9997, 10075) == 9996 && 10075 - score_first_position(9997, 10075) == 79);
        check("score_first_position: --score-from 0 or negative means every position; beyond the end clamps to the last position (one scored feed, never an empty one)",
              score_first_position(0, 100) == 0 && score_first_position(-5, 100) == 0 && score_first_position(500, 100) == 99 && score_first_position(100, 100) == 99 && score_first_position(99, 100) == 98);
    }

    std::printf("result: %s\n", failures ? (std::to_string(failures) + " failed").c_str() : "all cells passed");
    return failures ? 1 : 0;
}
