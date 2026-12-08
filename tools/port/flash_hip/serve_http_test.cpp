#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "serve_httplib.h"
#include "nlohmann/json.hpp"
#include "serve_http.h"

using json = nlohmann::json;
using namespace starlight::flash_next::serve;

static int g_bad = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++g_bad;                                                        \
            std::printf("  FAIL line %d: %s  ", __LINE__, #cond);           \
            std::printf(__VA_ARGS__);                                       \
            std::printf("\n");                                              \
        }                                                                   \
    } while (0)

static std::atomic<bool> g_slow_saw_cancel{false};

static void engine_loop(JobQueue& q) {
    for (;;) {
        auto job = q.pop();
        if (!job) return;
        const std::string& p = job->prompt_text;
        auto tok = [&](const std::string& s) {
            job->push_text(s);
            job->flush();
        };
        Usage u;
        u.prompt_tokens = 11;
        u.cached_tokens = p.find("[cached]") != std::string::npos ? 8 : 0;
        u.prefill_ms = 5;
        u.decode_ms = 100;
        if (p.find("[fail]") != std::string::npos) {
            job->fail(500, "scripted engine failure");
        } else if (p.find("[think]") != std::string::npos) {
            for (const char* t : {"Let me ", "think", ".\n</th", "ink>\n\n", "Hello", " wor", "ld"}) tok(t);
            u.completion_tokens = 7;
            job->finish(u);
        } else if (p.find("[plain]") != std::string::npos) {
            for (const char* t : {"Plain ", "answer"}) tok(t);
            u.completion_tokens = 2;
            job->finish(u);
        } else if (p.find("[utf8]") != std::string::npos) {
            tok("a\xE2\x82");
            tok("\xAC");
            tok("b\xF0\x9F");
            u.completion_tokens = 3;
            job->finish(u);
        } else if (p.find("[stop]") != std::string::npos) {
            for (const char* t : {"abc", "E", "ND def"}) {
                tok(t);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            u.completion_tokens = 3;
            u.finish = "length";
            job->finish(u);
        } else if (p.find("[slow]") != std::string::npos) {
            for (int i = 0; i < 400 && !job->cancelled.load(); ++i) {
                tok("x");
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (job->cancelled.load()) g_slow_saw_cancel = true;
            u.finish = "cancelled";
            job->finish(u);
        } else {
            tok("?");
            job->finish(u);
        }
    }
}

static json body_of(const std::string& marker, bool stream = false, json extra = json::object()) {
    json b = {{"model", "m"}, {"messages", json::array({{{"role", "system"}, {"content", "be brief"}}, {{"role", "user"}, {"content", marker}}})}, {"stream", stream}};
    for (auto& [k, v] : extra.items()) b[k] = v;
    return b;
}

struct Sse {
    std::string reasoning, content, finish;
    json usage;
    bool done = false;
    int chunks = 0;
};

static Sse read_sse(httplib::Client& cli, const json& body, bool abort_after_first = false) {
    Sse s;
    std::string buf;
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/chat/completions";
    req.headers.emplace("Content-Type", "application/json");
    req.body = body.dump();
    req.content_receiver = [&](const char* d, size_t n, uint64_t, uint64_t) {
        buf.append(d, n);
        for (std::size_t p; (p = buf.find("\n\n")) != std::string::npos;) {
            std::string ev = buf.substr(0, p);
            buf.erase(0, p + 2);
            if (ev.rfind("data: ", 0) != 0) continue;
            ev = ev.substr(6);
            if (ev == "[DONE]") {
                s.done = true;
                continue;
            }
            json j = json::parse(ev);
            ++s.chunks;
            if (j.contains("usage") && !j["usage"].is_null()) s.usage = j["usage"];
            if (j["choices"].empty()) continue;
            const auto& ch = j["choices"][0];
            if (ch.contains("finish_reason") && !ch["finish_reason"].is_null()) s.finish = ch["finish_reason"];
            const auto& d2 = ch["delta"];
            if (d2.contains("reasoning_content")) s.reasoning += d2["reasoning_content"].get<std::string>();
            if (d2.contains("content")) s.content += d2["content"].get<std::string>();
            if (abort_after_first && s.chunks >= 2) return false;
        }
        return true;
    };
    auto res = cli.send(req);
    (void)res;
    return s;
}

struct Seen {
    std::vector<starlight::flash_next::chat::Msg> msgs;
    bool thinking = false, preserve = false;
    std::string effort;
};
static std::mutex g_seen_mu;
static Seen g_seen;
static Seen seen() {
    std::lock_guard<std::mutex> lk(g_seen_mu);
    return g_seen;
}

int main() {
    JobQueue q;
    HttpConfig cfg;
    cfg.port = 18931;
    cfg.model_id = "test-model";
    cfg.max_ctx = 4096;
    cfg.render = [](const std::vector<starlight::flash_next::chat::Msg>& msgs, bool thinking, const std::string& effort, bool preserve) {
        (void)starlight::flash_next::chat::render(msgs, thinking, effort, preserve);
        {
            std::lock_guard<std::mutex> lk(g_seen_mu);
            g_seen = {msgs, thinking, preserve, effort};
        }
        std::string s;
        for (const auto& m : msgs) s += m.content + "|";
        return s + (thinking ? "<think>" : "<nothink>");
    };
    HttpServer srv(cfg, q);
    if (!srv.start()) {
        std::printf("cannot listen on %d\n", cfg.port);
        return 2;
    }
    std::thread eng(engine_loop, std::ref(q));
    httplib::Client cli("127.0.0.1", cfg.port);
    cli.set_read_timeout(20, 0);

    std::printf("GET /v1/models\n");
    {
        auto r = cli.Get("/v1/models");
        CHECK(r && r->status == 200, "status");
        if (r) {
            json j = json::parse(r->body);
            CHECK(j["data"][0]["id"] == "test-model", "id");
            CHECK(j["data"][0]["max_model_len"] == 4096, "max_model_len");
        }
    }
    std::printf("blocking, reasoning split across tokens\n");
    {
        auto r = cli.Post("/v1/chat/completions", body_of("[think]").dump(), "application/json");
        CHECK(r && r->status == 200, "status %d", r ? r->status : -1);
        if (r && r->status == 200) {
            json j = json::parse(r->body);
            const auto& m = j["choices"][0]["message"];
            CHECK(m["reasoning_content"] == "Let me think.\n", "reasoning '%s'", m["reasoning_content"].dump().c_str());
            CHECK(m["content"] == "Hello world", "content '%s'", m["content"].dump().c_str());
            CHECK(j["choices"][0]["finish_reason"] == "stop", "finish");
            CHECK(j["usage"]["prompt_tokens"] == 11 && j["usage"]["completion_tokens"] == 7 && j["usage"]["total_tokens"] == 18, "usage %s", j["usage"].dump().c_str());
            CHECK(j["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, "cached");
            CHECK(j["usage"].contains("x_starlight"), "x_starlight");
        }
    }
    std::printf("streaming, usage chunk, [DONE], cached_tokens\n");
    {
        Sse s = read_sse(cli, body_of("[think][cached]", true, {{"stream_options", {{"include_usage", true}}}}));
        CHECK(s.reasoning == "Let me think.\n", "reasoning '%s'", s.reasoning.c_str());
        CHECK(s.content == "Hello world", "content '%s'", s.content.c_str());
        CHECK(s.finish == "stop", "finish %s", s.finish.c_str());
        CHECK(s.done, "[DONE]");
        CHECK(!s.usage.is_null() && s.usage["prompt_tokens_details"]["cached_tokens"] == 8 && s.usage["completion_tokens"] == 7, "usage %s", s.usage.dump().c_str());
    }
    std::printf("streaming without include_usage carries no usage; enable_thinking=false has no reasoning\n");
    {
        Sse s = read_sse(cli, body_of("[plain]", true, {{"chat_template_kwargs", {{"enable_thinking", false}}}}));
        CHECK(s.usage.is_null(), "usage present");
        CHECK(s.reasoning.empty() && s.content == "Plain answer", "reasoning '%s' content '%s'", s.reasoning.c_str(), s.content.c_str());
        CHECK(s.done, "[DONE]");
    }
    std::printf("UTF-8 across tokens\n");
    {
        Sse s = read_sse(cli, body_of("[utf8]", true, {{"chat_template_kwargs", {{"enable_thinking", false}}}}));
        CHECK(s.content == "a\xE2\x82\xAC" "b\xEF\xBF\xBD", "content bytes differ (%zu bytes)", s.content.size());
        auto r = cli.Post("/v1/chat/completions", body_of("[utf8]", false, {{"chat_template_kwargs", {{"enable_thinking", false}}}}).dump(), "application/json");
        CHECK(r && r->status == 200 && json::parse(r->body)["choices"][0]["message"]["content"] == "a\xE2\x82\xAC" "b\xEF\xBF\xBD", "blocking utf8");
    }
    std::printf("stop string across tokens\n");
    {
        Sse s = read_sse(cli, body_of("[stop]", true, {{"stop", json::array({"END"})}, {"chat_template_kwargs", {{"enable_thinking", false}}}}));
        CHECK(s.content == "abc", "content '%s'", s.content.c_str());
        CHECK(s.finish == "stop", "finish %s", s.finish.c_str());
        auto r = cli.Post("/v1/chat/completions", body_of("[stop]", false, {{"stop", "END"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}).dump(), "application/json");
        CHECK(r && r->status == 200 && json::parse(r->body)["choices"][0]["message"]["content"] == "abc", "blocking stop");
        auto r2 = cli.Post("/v1/chat/completions", body_of("[stop]", false, {{"chat_template_kwargs", {{"enable_thinking", false}}}}).dump(), "application/json");
        CHECK(r2 && r2->status == 200 && json::parse(r2->body)["choices"][0]["message"]["content"] == "abcEND def", "without the stop string everything is content");
    }
    std::printf("refusals\n");
    {
        auto r = cli.Post("/v1/chat/completions", json{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})}, {"tools", json::array({{{"type", "function"}}})}}.dump(), "application/json");
        CHECK(r && r->status == 400, "tools -> %d", r ? r->status : -1);
        auto r2 = cli.Post("/v1/chat/completions", json{{"model", "m"}}.dump(), "application/json");
        CHECK(r2 && r2->status == 400, "no messages -> %d", r2 ? r2->status : -1);
        auto r3 = cli.Post("/v1/chat/completions", "not json", "application/json");
        CHECK(r3 && r3->status == 400, "bad json -> %d", r3 ? r3->status : -1);
        auto r4 = cli.Post("/v1/chat/completions", body_of("[fail]").dump(), "application/json");
        CHECK(r4 && r4->status == 500 && json::parse(r4->body)["error"]["message"] == "scripted engine failure", "engine failure -> %d", r4 ? r4->status : -1);
        Sse s = read_sse(cli, body_of("[fail]", true));
        CHECK(s.chunks >= 1 && s.done, "an engine failure inside a stream still ends it");
    }
    std::printf("template switches reach the renderer (top level or chat_template_kwargs; kwargs win); the template's own errors are 400s\n");
    {
        auto post = [&](json body) { return cli.Post("/v1/chat/completions", body.dump(), "application/json"); };
        auto base = [&](json extra) {
            json b = body_of("[plain]", false, extra);
            return b;
        };
        auto r = post(base({{"reasoning_effort", "high"}}));
        CHECK(r && r->status == 200 && seen().effort == "high" && seen().thinking && seen().preserve, "effort high: status %d seen '%s'", r ? r->status : -1, seen().effort.c_str());
        r = post(base({{"reasoning_effort", "high"}, {"chat_template_kwargs", {{"reasoning_effort", "low"}}}}));
        CHECK(r && r->status == 200 && seen().effort == "low", "kwargs win: seen '%s'", seen().effort.c_str());
        r = post(base({{"reasoning_effort", "none"}}));
        CHECK(r && r->status == 200 && !seen().thinking && seen().effort.empty(), "effort none = thinking off");
        r = post(base({{"chat_template_kwargs", {{"preserve_thinking", false}}}}));
        CHECK(r && r->status == 200 && !seen().preserve && seen().thinking && seen().effort.empty(), "preserve_thinking false; absent effort stays absent (the template's default is applied by the template)");
        r = post(base({{"reasoning_effort", nullptr}}));
        CHECK(r && r->status == 200 && seen().effort.empty(), "reasoning_effort null = absent");
        r = post(base({{"reasoning_effort", "bogus"}}));
        CHECK(r && r->status == 400 && json::parse(r->body)["error"]["message"].get<std::string>().find("Unexpected reasoning effort bogus") == 0, "bogus effort -> %d", r ? r->status : -1);
        r = post(base({{"reasoning_effort", 3}}));
        CHECK(r && r->status == 400, "non-string effort -> %d", r ? r->status : -1);
        json conv = {{"model", "m"}, {"max_tokens", 8}, {"messages", json::array({{{"role", "system"}, {"content", " be brief "}},
                                                                                     {{"role", "user"}, {"content", "q1"}},
                                                                                     {{"role", "assistant"}, {"content", "a1"}, {"reasoning_content", "r1"}},
                                                                                     {{"role", "user"}, {"content", "[plain]"}}})}};
        r = post(conv);
        const Seen sn = seen();
        CHECK(r && r->status == 200 && sn.msgs.size() == 4 && sn.msgs[2].role == "assistant" && sn.msgs[2].reasoning == "r1" && sn.msgs[2].content == "a1", "reasoning_content reaches the template (msgs %zu)", sn.msgs.size());
        conv["messages"].push_back({{"role", "system"}, {"content", "late"}});
        r = post(conv);
        CHECK(r && r->status == 400 && json::parse(r->body)["error"]["message"] == "System message must be at the beginning.", "late system message -> %d", r ? r->status : -1);
    }
    std::printf("sampling fields the engine does not implement are refused, their no-op values accepted\n");
    {
        auto post = [&](json extra) { return cli.Post("/v1/chat/completions", body_of("[plain]", false, extra).dump(), "application/json"); };
        for (auto bad : {json{{"min_p", 0.05}}, json{{"repetition_penalty", 1.1}}, json{{"repeat_penalty", 1.1}}, json{{"frequency_penalty", 0.5}}}) {
            auto r = post(bad);
            CHECK(r && r->status == 400, "%s -> %d", bad.dump().c_str(), r ? r->status : -1);
        }
        for (auto ok : {json{{"min_p", 0.0}}, json{{"repetition_penalty", 1.0}}, json{{"frequency_penalty", 0}}, json{{"presence_penalty", 0.0}}}) {
            auto r = post(ok);
            CHECK(r && r->status == 200, "%s -> %d", ok.dump().c_str(), r ? r->status : -1);
        }
    }
    std::printf("client disconnect cancels the job\n");
    {
        g_slow_saw_cancel = false;
        read_sse(cli, body_of("[slow]", true, {{"chat_template_kwargs", {{"enable_thinking", false}}}}), true);
        for (int i = 0; i < 100 && !g_slow_saw_cancel; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(g_slow_saw_cancel.load(), "the engine never saw Job::cancelled");
    }
    q.close();
    eng.join();
    srv.stop();
    std::printf(g_bad ? "FAILED (%d)\n" : "OK\n", g_bad);
    return g_bad ? 1 : 0;
}
