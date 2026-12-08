#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "serve_httplib.h"
#include "nlohmann/json.hpp"
#include "serve_http.h"

using json = nlohmann::ordered_json;
using namespace starlight::flash_next::serve;

static int g_fail = 0, g_n = 0;
#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        ++g_n;                                                                                     \
        if (!(cond)) {                                                                             \
            ++g_fail;                                                                              \
            std::printf("FAIL  line %d: %s\n", __LINE__, #cond);                                   \
            std::printf("      " __VA_ARGS__);                                                     \
            std::printf("\n");                                                                     \
        }                                                                                          \
    } while (0)

static std::mutex g_m;
static std::string g_prompt;
static std::vector<std::string> g_script;
static std::string g_finish = "stop";

static void engine(JobQueue& q) {
    while (auto job = q.pop()) {
        std::vector<std::string> pieces;
        std::string fin;
        {
            std::lock_guard<std::mutex> lk(g_m);
            g_prompt = job->prompt_text;
            pieces = g_script;
            fin = g_finish;
        }
        for (const auto& p : pieces) {
            job->push_text(p);
            job->flush();
        }
        Usage u;
        u.prompt_tokens = 10;
        u.completion_tokens = static_cast<int>(pieces.size());
        u.finish = fin;
        job->finish(u);
    }
}

static void script(std::vector<std::string> pieces, const std::string& finish = "stop") {
    std::lock_guard<std::mutex> lk(g_m);
    g_script = std::move(pieces);
    g_finish = finish;
}

static std::string last_prompt() {
    std::lock_guard<std::mutex> lk(g_m);
    return g_prompt;
}

static std::vector<std::string> chars_of(const std::string& s) {
    std::vector<std::string> v;
    for (std::size_t i = 0; i < s.size();) {
        std::size_t n = 1;
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0xF0) n = 4; else if (c >= 0xE0) n = 3; else if (c >= 0xC0) n = 2;
        v.push_back(s.substr(i, n));
        i += n;
    }
    return v;
}

static int g_port = 0;

struct Reply {
    int status = 0;
    std::string body;
};

static Reply post(const json& req) {
    httplib::Client cli("127.0.0.1", g_port);
    cli.set_read_timeout(30, 0);
    auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    Reply out;
    if (r) {
        out.status = r->status;
        out.body = r->body;
    }
    return out;
}

struct Streamed {
    int status = 0;
    std::string content, reasoning, finish;
    json calls = json::array();
    bool done = false, usage_chunk = false;
    int chunks = 0;
};

static Streamed post_stream(json req) {
    req["stream"] = true;
    req["stream_options"] = {{"include_usage", true}};
    Reply r = post(req);
    Streamed s;
    s.status = r.status;
    std::size_t pos = 0;
    while (pos < r.body.size()) {
        std::size_t e = r.body.find("\n\n", pos);
        if (e == std::string::npos) e = r.body.size();
        std::string line = r.body.substr(pos, e - pos);
        pos = e + 2;
        if (line.rfind("data: ", 0) != 0) continue;
        std::string data = line.substr(6);
        if (data == "[DONE]") {
            s.done = true;
            continue;
        }
        json j = json::parse(data);
        ++s.chunks;
        if (j.contains("usage") && j["choices"].empty()) {
            s.usage_chunk = true;
            continue;
        }
        const json& ch = j["choices"][0];
        const json& d = ch["delta"];
        if (d.contains("content") && d["content"].is_string()) s.content += d["content"].get<std::string>();
        if (d.contains("reasoning_content")) s.reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("tool_calls"))
            for (const auto& c : d["tool_calls"]) s.calls.push_back(c);
        if (!ch["finish_reason"].is_null()) s.finish = ch["finish_reason"].get<std::string>();
    }
    return s;
}

static const char* kWeather = R"({"type":"function","function":{"name":"get_weather","description":"Get the weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"verbose":{"type":"boolean"}},"required":["city"]}}})";
static const char* kBash = R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})";

static json chat(json extra = json::object(), const std::string& user = "Weather in Paris?") {
    json r = {{"model", "qwen3.8-flash-next"}, {"messages", json::array({{{"role", "user"}, {"content", user}}})}, {"max_tokens", 256}};
    for (auto it = extra.begin(); it != extra.end(); ++it) r[it.key()] = it.value();
    return r;
}

static const std::string kCall = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n</function>\n</tool_call>";
static const std::string kThink = "The user wants the weather; I should call the tool.\n</think>\n\n";

int main() {
    JobQueue q;
    HttpConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 18200 + static_cast<int>(::getpid() % 700);
    g_port = cfg.port;
    HttpServer srv(cfg, q);
    if (!srv.start()) {
        std::printf("cannot listen on %d\n", cfg.port);
        return 2;
    }
    std::thread eng([&] { engine(q); });

    const json tools = json::array({json::parse(kWeather), json::parse(kBash)});

    try {

    {
        script({kThink + "Let me check.\n\n" + kCall});
        Reply r = post(chat({{"tools", tools}}));
        CHECK(r.status == 200, "status %d body %s", r.status, r.body.c_str());
        json j = r.status == 200 ? json::parse(r.body) : json::object();
        if (j.contains("choices")) {
            const json& m = j["choices"][0]["message"];
            CHECK(j["choices"][0]["finish_reason"] == "tool_calls", "%s", j["choices"][0]["finish_reason"].dump().c_str());
            CHECK(m["content"] == "Let me check.", "content=%s", m["content"].dump().c_str());
            CHECK(m.contains("reasoning_content") && m["reasoning_content"].get<std::string>().find("call the tool") != std::string::npos);
            CHECK(m["tool_calls"].size() == 1);
            if (m["tool_calls"].size() == 1) {
                const json& c = m["tool_calls"][0];
                CHECK(c["type"] == "function" && c["function"]["name"] == "get_weather" && c["id"].get<std::string>().rfind("call_", 0) == 0);
                CHECK(json::parse(c["function"]["arguments"].get<std::string>()) == json::parse(R"({"city":"Paris","days":3,"verbose":true})"), "arguments=%s", c["function"]["arguments"].dump().c_str());
                CHECK(c["function"]["arguments"].get<std::string>() == R"({"city":"Paris","days":3,"verbose":true})", "the model's argument order is kept: %s", c["function"]["arguments"].dump().c_str());
            }
        }
        const std::string p = last_prompt();
        CHECK(p.find("# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather.\", \"parameters\": {\"type\": \"object\"") != std::string::npos, "prompt: %.300s", p.c_str());
        CHECK(p.find("\n{\"type\": \"function\", \"function\": {\"name\": \"bash\"") != std::string::npos);
        CHECK(p.find("</IMPORTANT><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n") != std::string::npos);
    }

    {
        script({kThink + "Let me check.\n\n" + kCall});
        Streamed s = post_stream(chat({{"tools", tools}}));
        CHECK(s.status == 200 && s.done && s.usage_chunk, "status %d done %d usage %d", s.status, s.done, s.usage_chunk);
        CHECK(s.content == "Let me check." && s.finish == "tool_calls", "content='%s' finish=%s", s.content.c_str(), s.finish.c_str());
        CHECK(s.reasoning.find("call the tool") != std::string::npos);
        CHECK(s.calls.size() == 1 && s.calls[0]["index"] == 0 && s.calls[0]["function"]["name"] == "get_weather" && s.calls[0]["type"] == "function");
        if (s.calls.size() == 1) CHECK(json::parse(s.calls[0]["function"]["arguments"].get<std::string>()) == json::parse(R"({"city":"Paris","days":3,"verbose":true})"));
    }

    {
        script(chars_of(kThink + "Let me check.\n\n" + kCall + "\n"));
        Streamed s = post_stream(chat({{"tools", tools}}));
        CHECK(s.content == "Let me check." && s.finish == "tool_calls" && s.calls.size() == 1, "content='%s' calls=%zu", s.content.c_str(), s.calls.size());
        CHECK(s.content.find('<') == std::string::npos);
    }

    {
        const std::string two = kCall + "\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";
        script(chars_of(kThink + two));
        Streamed s = post_stream(chat({{"tools", tools}}));
        CHECK(s.calls.size() == 2 && s.calls[1]["index"] == 1 && s.calls[1]["function"]["name"] == "bash" && s.calls[0]["id"] != s.calls[1]["id"] && s.content.empty() && s.finish == "tool_calls", "calls=%zu content='%s'", s.calls.size(), s.content.c_str());
        script({kThink + two});
        Reply r = post(chat({{"tools", tools}}));
        json j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["tool_calls"].size() == 2 && j["choices"][0]["message"]["content"].is_null());
        script({kThink + two});
        Reply r1 = post(chat({{"tools", tools}, {"parallel_tool_calls", false}}));
        json j1 = json::parse(r1.body);
        CHECK(j1["choices"][0]["message"]["tool_calls"].size() == 1 && j1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather");
        script(chars_of(kThink + two));
        Streamed s1 = post_stream(chat({{"tools", tools}, {"parallel_tool_calls", false}}));
        CHECK(s1.calls.size() == 1 && s1.finish == "tool_calls");
    }

    {
        script({kThink + "It is sunny.\n"});
        Reply r = post(chat({{"tools", tools}}));
        json j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["content"] == "It is sunny.\n" && !j["choices"][0]["message"].contains("tool_calls") && j["choices"][0]["finish_reason"] == "stop", "%s", r.body.c_str());
        script(chars_of(kThink + "It is sunny.\n"));
        Streamed s = post_stream(chat({{"tools", tools}}));
        CHECK(s.content == "It is sunny.\n" && s.finish == "stop" && s.calls.empty(), "content='%s' finish=%s", s.content.c_str(), s.finish.c_str());
    }

    {
        script({kThink + "Here: " + kCall});
        Reply r = post(chat());
        json j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["content"] == "Here: " + kCall && !j["choices"][0]["message"].contains("tool_calls") && j["choices"][0]["finish_reason"] == "stop");
        CHECK(last_prompt().find("# Tools") == std::string::npos);
        script(chars_of(kThink + "Here: " + kCall));
        Streamed s = post_stream(chat());
        CHECK(s.content == "Here: " + kCall && s.calls.empty() && s.finish == "stop");
    }

    {
        script({kThink + "text " + kCall});
        Reply r = post(chat({{"tools", tools}, {"tool_choice", "none"}}));
        json j = json::parse(r.body);
        CHECK(r.status == 200 && last_prompt().find("# Tools") == std::string::npos && !j["choices"][0]["message"].contains("tool_calls"), "tool_choice none: tools stay out of the prompt");
        Reply a = post(chat({{"tools", tools}, {"tool_choice", "auto"}}));
        CHECK(a.status == 200 && last_prompt().find("# Tools") != std::string::npos);
        Reply req = post(chat({{"tools", tools}, {"tool_choice", "required"}}));
        CHECK(req.status == 400 && req.body.find("tool_choice 'required' is not supported") != std::string::npos, "%d %s", req.status, req.body.c_str());
        Reply fn = post(chat({{"tools", tools}, {"tool_choice", {{"type", "function"}, {"function", {{"name", "bash"}}}}}}));
        CHECK(fn.status == 400 && fn.body.find("tool_choice") != std::string::npos, "%d %s", fn.status, fn.body.c_str());
    }

    {
        Reply a = post(chat({{"tools", json::array({{{"type", "function"}}})}}));
        CHECK(a.status == 400 && a.body.find("tools[0]") != std::string::npos, "%d %s", a.status, a.body.c_str());
        Reply b = post(chat({{"tools", "not an array"}}));
        CHECK(b.status == 400 && b.body.find("'tools' must be an array") != std::string::npos, "%d %s", b.status, b.body.c_str());
        Reply c = post(chat({{"tools", json::array()}}));
        CHECK(c.status == 200 && last_prompt().find("# Tools") == std::string::npos, "an empty tools list is the same as none");
    }

    {
        json msgs = json::array({{{"role", "system"}, {"content", "You are an agent."}},
                                 {{"role", "user"}, {"content", "Weather in Paris?"}},
                                 {{"role", "assistant"}, {"content", nullptr}, {"reasoning_content", "need the weather"},
                                  {"tool_calls", json::array({{{"id", "call_1"}, {"type", "function"}, {"function", {{"name", "get_weather"}, {"arguments", "{\"city\": \"Paris\", \"days\": 3, \"verbose\": true, \"tags\": [\"a\", \"b\"]}"}}}}})}},
                                 {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", json::array({{{"type", "text"}, {"text", "sunny, 21 C"}}})}}});
        script({kThink + "It is sunny and 21 C."});
        Reply r = post(chat({{"messages", msgs}, {"tools", tools}}));
        CHECK(r.status == 200, "%d %s", r.status, r.body.c_str());
        const std::string p = last_prompt();
        const std::string want_tail = "<|im_start|>assistant\n<think>\nneed the weather\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny, 21 C\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n";
        CHECK(p.size() >= want_tail.size() && p.compare(p.size() - want_tail.size(), want_tail.size(), want_tail) == 0, "prompt tail: %s", p.substr(p.size() > 500 ? p.size() - 500 : 0).c_str());
        CHECK(p.find("\n\nYou are an agent.<|im_end|>") != std::string::npos, "the system text follows the tool block");
        json j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["content"] == "It is sunny and 21 C." && j["choices"][0]["finish_reason"] == "stop");
        json msgs2 = msgs;
        msgs2[2]["tool_calls"][0]["function"]["arguments"] = json::parse(R"({"city":"Rome"})");
        Reply r2 = post(chat({{"messages", msgs2}, {"tools", tools}}));
        CHECK(r2.status == 200 && last_prompt().find("<parameter=city>\nRome\n</parameter>") != std::string::npos, "%d", r2.status);
        json msgs3 = msgs;
        msgs3[2]["tool_calls"][0]["function"]["arguments"] = "{oops";
        Reply r3 = post(chat({{"messages", msgs3}, {"tools", tools}}));
        CHECK(r3.status == 400 && r3.body.find("not valid JSON") != std::string::npos, "%d %s", r3.status, r3.body.c_str());
        json msgs4 = msgs;
        msgs4[2]["tool_calls"][0]["function"].erase("name");
        Reply r4 = post(chat({{"messages", msgs4}, {"tools", tools}}));
        CHECK(r4.status == 400 && r4.body.find("missing a function name") != std::string::npos, "%d %s", r4.status, r4.body.c_str());
        Reply r5 = post(chat({{"messages", msgs}}));
        CHECK(r5.status == 200 && last_prompt().find("# Tools") == std::string::npos && last_prompt().find("<tool_response>\nsunny, 21 C\n</tool_response>") != std::string::npos);
    }

    {
        const std::string cut = "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        script({kThink + cut}, "length");
        Reply r = post(chat({{"tools", tools}}));
        json j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["content"] == cut && !j["choices"][0]["message"].contains("tool_calls") && j["choices"][0]["finish_reason"] == "length", "%s", r.body.c_str());
        script(chars_of(kThink + cut), "length");
        Streamed s = post_stream(chat({{"tools", tools}}));
        CHECK(s.content == cut && s.calls.empty() && s.finish == "length", "content='%s' finish=%s", s.content.c_str(), s.finish.c_str());
    }

    {
        script({"<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"});
        Reply r = post(chat({{"tools", tools}, {"enable_thinking", false}}));
        json j = json::parse(r.body);
        CHECK(r.status == 200 && j["choices"][0]["message"]["tool_calls"].size() == 1 && last_prompt().find("<think>\n\n</think>\n\n") != std::string::npos, "%s", r.body.c_str());
    }

    {
        script(chars_of(kThink + "Hello there.\n"));
        Reply r = post(chat());
        json j = json::parse(r.body);
        CHECK(j["choices"][0]["message"]["content"] == "Hello there.\n" && j["choices"][0]["finish_reason"] == "stop" && j["choices"][0]["message"]["reasoning_content"].get<std::string>().find("call the tool") != std::string::npos);
        Streamed s = post_stream(chat());
        CHECK(s.content == "Hello there.\n" && s.finish == "stop" && s.done && s.usage_chunk);
    }

    {
        const json files = json::array({json::parse(R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"}}}}})")});
        const std::string body = "{\"name\": \"x\", \"n\": 1}\n\n  indented\n";
        const std::string quoted = "docs: <tool_call>\n<function=write>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call> end";
        const std::string wr = "<tool_call>\n<function=write>\n<parameter=path>\nnotes.json\n</parameter>\n<parameter=content>\n" + body + "\n</parameter>\n<parameter=mode>\n420\n</parameter>\n</function>\n</tool_call>";
        script({kThink + wr});
        json j = json::parse(post(chat({{"tools", files}})).body);
        const json& c0 = j["choices"][0]["message"]["tool_calls"][0];
        const json a0 = json::parse(c0["function"]["arguments"].get<std::string>());
        CHECK(a0["path"] == "notes.json" && a0["content"] == body && a0["mode"] == 420 && a0["mode"].is_number_integer(), "arguments=%s", c0["function"]["arguments"].dump().c_str());
        script(chars_of(kThink + wr));
        Streamed s1 = post_stream(chat({{"tools", files}}));
        CHECK(s1.calls.size() == 1 && json::parse(s1.calls[0]["function"]["arguments"].get<std::string>())["content"] == body, "streamed: the same text");
        script({kThink + "<tool_call>\n<function=write>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\n" + quoted + "\n</parameter>\n</function>\n</tool_call>"});
        json j2 = json::parse(post(chat({{"tools", files}})).body);
        CHECK(j2["choices"][0]["message"]["tool_calls"].size() == 1 && json::parse(j2["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>())["content"] == quoted, "%s", j2.dump().c_str());
        const std::string ghost = "<tool_call>\n<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>";
        script({kThink + ghost});
        json j3 = json::parse(post(chat({{"tools", files}})).body);
        CHECK(!j3["choices"][0]["message"].contains("tool_calls") && j3["choices"][0]["message"]["content"] == ghost && j3["choices"][0]["finish_reason"] == "stop", "%s", j3.dump().c_str());
        script({kThink + wr + "\n</tool_call>"});
        json j4 = json::parse(post(chat({{"tools", files}})).body);
        CHECK(j4["choices"][0]["message"]["tool_calls"].size() == 1 && j4["choices"][0]["finish_reason"] == "tool_calls", "%s", j4.dump().c_str());
        script({kThink + "<tool_call>\n<function=write>\n<parameter=content>\nab\xff\xfe" "cd\n</parameter>\n</function>\n</tool_call>"});
        Reply r5 = post(chat({{"tools", files}}));
        CHECK(r5.status == 200 && r5.body.find("tool_calls") != std::string::npos, "%d %s", r5.status, r5.body.c_str());
    }

    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    q.close();
    eng.join();
    srv.stop();
    std::printf("%s (%d checks, %d failed)\n", g_fail ? "FAILED" : "OK", g_n, g_fail);
    return g_fail ? 1 : 0;
}
