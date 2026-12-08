#include <poll.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"
#include "serve_http.h"
#include "serve_job.h"

using namespace starlight::flash_next::serve;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

int g_fail = 0;
void report(bool ok, const char* name, const std::string& detail) {
    std::printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

struct Script {
    std::string head;
    std::function<std::string(std::size_t)> piece;
    std::size_t cap = 300000;
    std::string tail;
    int pause_us = 1000;
};

struct EngineState {
    std::atomic<long> generated{0};
    std::atomic<long> cancelled_at{-1};
    std::atomic<int> jobs_done{0};
    std::mutex m;
    Script script;
};

void play(Job& job, EngineState& st, const Script& s) {
    st.generated = 0;
    st.cancelled_at = -1;
    job.push_text(s.head);
    job.flush();
    long sent = 0;
    std::size_t i = 0;
    while (sent < static_cast<long>(s.cap)) {
        if (job.cancelled.load()) {
            st.cancelled_at = sent;
            break;
        }
        const std::string p = s.piece(i++);
        job.push_text(p);
        job.flush();
        sent += static_cast<long>(p.size());
        st.generated = sent;
        std::this_thread::sleep_for(std::chrono::microseconds(s.pause_us));
    }
    if (st.cancelled_at.load() < 0 && !s.tail.empty()) {
        job.push_text(s.tail);
        job.flush();
    }
    Usage u;
    u.completion_tokens = static_cast<int>(i);
    u.finish = st.cancelled_at.load() >= 0 ? "cancelled" : "stop";
    job.finish(u);
}

struct Reply {
    std::string status_line;
    std::string content, reasoning;
    int tool_call_deltas = 0;
    std::string tool_name, tool_args, finish_reason;
    bool got_done = false, cut = false, timed_out = false, first_content_seen = false;
    double first_content_ms = -1, cut_ms = -1;
    std::size_t content_at_cut = 0;
};

int connect_to(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

std::string post_text(const std::string& body) {
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

void absorb_event(const std::string& line, Reply& r, Clock::time_point t0) {
    if (line.rfind("data: ", 0) != 0) return;
    const std::string payload = line.substr(6);
    if (payload == "[DONE]") {
        r.got_done = true;
        return;
    }
    json j;
    try {
        j = json::parse(payload);
    } catch (...) {
        return;
    }
    if (!j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) return;
    const json& ch = j["choices"][0];
    if (ch.contains("finish_reason") && ch["finish_reason"].is_string()) r.finish_reason = ch["finish_reason"].get<std::string>();
    if (!ch.contains("delta") || !ch["delta"].is_object()) return;
    const json& d = ch["delta"];
    if (d.contains("content") && d["content"].is_string()) {
        const std::string c = d["content"].get<std::string>();
        if (!c.empty()) {
            if (!r.first_content_seen) {
                r.first_content_seen = true;
                r.first_content_ms = ms_since(t0);
            }
            r.content += c;
        }
    }
    if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) r.reasoning += d["reasoning_content"].get<std::string>();
    if (d.contains("tool_calls") && d["tool_calls"].is_array())
        for (const auto& tc : d["tool_calls"]) {
            ++r.tool_call_deltas;
            if (tc.contains("function") && tc["function"].is_object()) {
                const json& f = tc["function"];
                if (f.contains("name") && f["name"].is_string()) r.tool_name = f["name"].get<std::string>();
                if (f.contains("arguments") && f["arguments"].is_string()) r.tool_args += f["arguments"].get<std::string>();
            }
        }
}

Reply stream_request(int port, const std::string& body, const std::function<bool(Reply&)>& keep_going, int max_ms) {
    Reply r;
    const auto t0 = Clock::now();
    int fd = connect_to(port);
    if (fd < 0) {
        r.status_line = "connect failed";
        return r;
    }
    const std::string req = post_text(body);
    if (::send(fd, req.data(), req.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(req.size())) {
        ::close(fd);
        r.status_line = "send failed";
        return r;
    }
    std::string raw, sse;
    bool headers_done = false;
    std::size_t pos = 0;
    for (;;) {
        if (ms_since(t0) > max_ms) {
            r.timed_out = true;
            break;
        }
        pollfd p{fd, POLLIN, 0};
        const int pr = ::poll(&p, 1, 100);
        if (pr < 0) break;
        if (pr == 0) continue;
        char buf[65536];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
        if (!headers_done) {
            const std::size_t he = raw.find("\r\n\r\n");
            if (he == std::string::npos) continue;
            r.status_line = raw.substr(0, raw.find("\r\n"));
            pos = he + 4;
            headers_done = true;
        }
        bool end = false;
        for (;;) {
            const std::size_t le = raw.find("\r\n", pos);
            if (le == std::string::npos) break;
            const std::size_t len = std::strtoul(raw.substr(pos, le - pos).c_str(), nullptr, 16);
            if (len == 0) {
                end = true;
                break;
            }
            if (raw.size() < le + 2 + len + 2) break;
            sse.append(raw, le + 2, len);
            pos = le + 2 + len + 2;
            for (;;) {
                const std::size_t ee = sse.find("\n\n");
                if (ee == std::string::npos) break;
                const std::string ev = sse.substr(0, ee);
                sse.erase(0, ee + 2);
                absorb_event(ev, r, t0);
                if (!keep_going(r)) {
                    r.cut = true;
                    r.cut_ms = ms_since(t0);
                    r.content_at_cut = r.content.size();
                    ::shutdown(fd, SHUT_RDWR);
                    ::close(fd);
                    return r;
                }
            }
        }
        if (end) break;
    }
    ::close(fd);
    return r;
}

void hang_up_after(int port, const std::string& body, int after_ms) {
    int fd = connect_to(port);
    if (fd < 0) return;
    const std::string req = post_text(body);
    ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
    std::this_thread::sleep_for(std::chrono::milliseconds(after_ms));
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
}

bool client_sees_loop(const std::string& s, std::size_t win = 600, std::size_t maxp = 400) {
    if (s.size() < win) return false;
    const std::size_t L = s.size();
    for (std::size_t per = 1; per <= maxp && per * 6 <= win; ++per) {
        bool ok = true;
        for (std::size_t i = L - win; i + per < L; ++i)
            if (s[i] != s[i + per]) {
                ok = false;
                break;
            }
        if (ok) return true;
    }
    return false;
}

std::string varied(std::size_t& state, std::size_t n) {
    static const char* words[] = {"alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango"};
    std::string out;
    while (out.size() < n) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        out += words[(state >> 33) % 20];
        out += ((state >> 20) & 7) == 0 ? "\n" : " ";
        out += std::to_string((state >> 40) % 1000);
        out += ' ';
    }
    out.resize(n);
    return out;
}

int free_port() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a));
    socklen_t len = sizeof(a);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
    const int port = ntohs(a.sin_port);
    ::close(fd);
    return port;
}

std::string request_body(bool stream) {
    json tool = {{"type", "function"},
                 {"function", {{"name", "write"}, {"description", "write a file"}, {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}, {"content", {{"type", "string"}}}}}, {"required", json::array({"content"})}}}}}};
    json body = {{"model", "test"}, {"stream", stream}, {"max_tokens", 100000}, {"messages", json::array({{{"role", "user"}, {"content", "write the file"}}})}, {"tools", json::array({tool})},
                 {"chat_template_kwargs", {{"enable_thinking", false}}}};
    return body.dump();
}

const char* kHead = "Writing now.\n<tool_call>\n<function=write>\n<parameter=content>\n";
const char* kCallEnd = "\n</parameter>\n</function>\n</tool_call>";

}

int main() {
    JobQueue queue;
    HttpConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = free_port();
    HttpServer server(cfg, queue);
    if (!server.start()) {
        std::printf("FAIL setup: the server could not bind port %d\n", cfg.port);
        return 2;
    }
    EngineState st;
    std::thread engine([&] {
        for (;;) {
            std::shared_ptr<Job> job = queue.pop();
            if (!job) return;
            Script s;
            {
                std::lock_guard<std::mutex> lk(st.m);
                s = st.script;
            }
            play(*job, st, s);
            ++st.jobs_done;
        }
    });
    auto set_script = [&](Script s) {
        std::lock_guard<std::mutex> lk(st.m);
        st.script = std::move(s);
    };
    auto wait_engine_done = [&](int target, int max_ms) {
        const auto t0 = Clock::now();
        while (st.jobs_done.load() < target && ms_since(t0) < max_ms) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return st.jobs_done.load() >= target;
    };
    int jobs = 0;
    char buf[400];

    {
        Script s;
        s.head = kHead;
        s.piece = [](std::size_t) {
            std::string unit = "\\x80", out;
            for (int k = 0; k < 16; ++k) out += unit;
            return out;
        };
        s.cap = 300000;
        set_script(s);
        Reply r = stream_request(cfg.port, request_body(true), [&](Reply& rr) { return !client_sees_loop(rr.content); }, 20000);
        ++jobs;
        const bool done = wait_engine_done(jobs, 20000);
        const long at = st.cancelled_at.load(), gen = st.generated.load();
        std::snprintf(buf, sizeof(buf), "client cut=%d after %.0f ms with %zu content bytes; engine posted %ld of %zu bytes before it saw the cancel (cancelled_at=%ld); engine finished=%d", r.cut ? 1 : 0, r.cut_ms, r.content_at_cut, gen, s.cap, at, done ? 1 : 0);
        report(r.cut && at >= 0 && at <= 16384, "T1 loop in a held tool call is seen by the client and the cut stops the engine within 16 KB", buf);
    }

    {
        Script s;
        s.head = kHead;
        auto rng = std::make_shared<std::size_t>(12345);
        s.piece = [rng](std::size_t) { return varied(*rng, 64); };
        s.cap = 30000;
        s.tail = kCallEnd;
        set_script(s);
        Reply r = stream_request(cfg.port, request_body(true), [](Reply&) { return true; }, 20000);
        ++jobs;
        wait_engine_done(jobs, 20000);
        std::string arg_content;
        try {
            arg_content = json::parse(r.tool_args)["content"].get<std::string>();
        } catch (...) {
        }
        std::string head_text = r.content;
        while (!head_text.empty() && (head_text.back() == '\n' || head_text.back() == ' ')) head_text.pop_back();
        std::snprintf(buf, sizeof(buf), "content before the call %zu bytes (\"%s\"), tool_call deltas %d, name %s, argument bytes %zu, finish %s, done %d", r.content.size(), head_text.substr(0, 40).c_str(), r.tool_call_deltas, r.tool_name.c_str(),
                      arg_content.size(), r.finish_reason.c_str(), r.got_done ? 1 : 0);
        report(head_text == "Writing now." && r.tool_call_deltas == 1 && r.tool_name == "write" && arg_content.size() >= 29000 && r.finish_reason == "tool_calls" && r.got_done, "T2 an ordinary long tool call is held and arrives once, whole", buf);
    }

    {
        Script s;
        s.head = kHead;
        s.piece = [](std::size_t) { return std::string("0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00\n"); };
        s.cap = 20000;
        s.tail = kCallEnd;
        set_script(s);
        Reply r = stream_request(cfg.port, request_body(true), [](Reply&) { return true; }, 20000);
        ++jobs;
        wait_engine_done(jobs, 20000);
        std::string arg_content;
        try {
            arg_content = json::parse(r.tool_args)["content"].get<std::string>();
        } catch (...) {
        }
        std::snprintf(buf, sizeof(buf), "content streamed %zu bytes, tool_call deltas %d, argument bytes %zu, finish %s", r.content.size(), r.tool_call_deltas, arg_content.size(), r.finish_reason.c_str());
        report(r.tool_call_deltas == 1 && r.tool_name == "write" && arg_content.size() >= 19000 && r.finish_reason == "tool_calls" && r.got_done, "T3 a long repeating call still ends as one structured call, arguments intact", buf);
    }

    {
        Script s;
        s.head = kHead;
        auto rng = std::make_shared<std::size_t>(777);
        s.piece = [rng](std::size_t) { return varied(*rng, 64); };
        s.cap = 300000;
        set_script(s);
        Reply r = stream_request(cfg.port, request_body(true), [](Reply& rr) {
            if (rr.first_content_seen) std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return !rr.first_content_seen;
        }, 20000);
        ++jobs;
        const bool done = wait_engine_done(jobs, 20000);
        const long at = st.cancelled_at.load(), gen = st.generated.load();
        std::snprintf(buf, sizeof(buf), "client gone after %.0f ms; engine posted %ld of %zu bytes; cancelled_at=%ld; engine finished=%d", r.cut_ms, gen, s.cap, at, done ? 1 : 0);
        report(r.cut && at >= 0 && at <= 150000, "T4 a client gone during a held tool call is noticed (engine stops within half of its cap)", buf);
    }

    {
        Script s;
        s.head = "Here is the answer. ";
        auto rng = std::make_shared<std::size_t>(4242);
        s.piece = [rng](std::size_t) { return varied(*rng, 64); };
        s.cap = 300000;
        set_script(s);
        hang_up_after(cfg.port, request_body(false), 300);
        ++jobs;
        const bool done = wait_engine_done(jobs, 20000);
        const long at = st.cancelled_at.load(), gen = st.generated.load();
        std::snprintf(buf, sizeof(buf), "client gone after 300 ms; engine posted %ld of %zu bytes; cancelled_at=%ld; engine finished=%d", gen, s.cap, at, done ? 1 : 0);
        report(at >= 0 && at <= 150000, "T5 a client gone during a blocking request is noticed (engine stops within half of its cap)", buf);
    }

    queue.close();
    engine.join();
    server.stop();
    std::printf("%s: %d cell(s) failed\n", g_fail == 0 ? "ALL PASS" : "NOT GREEN", g_fail);
    return g_fail == 0 ? 0 : 1;
}
