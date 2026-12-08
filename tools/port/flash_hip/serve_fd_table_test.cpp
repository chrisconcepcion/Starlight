#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "serve_http.h"

using namespace starlight::flash_next::serve;

static int free_port() {
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    ::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a);
    socklen_t n = sizeof a;
    ::getsockname(s, reinterpret_cast<sockaddr*>(&a), &n);
    ::close(s);
    return ntohs(a.sin_port);
}

static int connect_to(int port) {
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    timeval tv{20, 0};
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(static_cast<uint16_t>(port));
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
        ::close(s);
        return -1;
    }
    return s;
}

static std::string exchange(int s, const std::string& request) {
    if (s < 0) return "";
    ::send(s, request.data(), request.size(), MSG_NOSIGNAL);
    std::string out;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(s, buf, sizeof buf, 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(s);
    return out;
}

static const std::string kGet = "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";

static std::string kChat() {
    const std::string body = R"({"model":"m","messages":[{"role":"user","content":"[plain]"}],"stream":false})";
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

static bool answered(const std::string& r) { return r.rfind("HTTP/1.1 200", 0) == 0; }

static void engine_loop(JobQueue& q) {
    while (auto job = q.pop()) {
        job->push_text("Plain answer");
        job->flush();
        Usage u;
        u.prompt_tokens = 11;
        u.completion_tokens = 2;
        job->finish(u);
    }
}

int main() {
    rlimit rl{};
    ::getrlimit(RLIMIT_NOFILE, &rl);
    rl.rlim_cur = std::min<rlim_t>(rl.rlim_max, 8192);
    ::setrlimit(RLIMIT_NOFILE, &rl);
    if (rl.rlim_cur < 1400) {
        std::printf("cannot raise the file limit above 1,400 (hard limit %llu): this cell cannot run here\n", static_cast<unsigned long long>(rl.rlim_max));
        return 77;
    }

    JobQueue q;
    HttpConfig cfg;
    cfg.port = free_port();
    cfg.model_id = "test-model";
    cfg.max_ctx = 4096;
    HttpServer srv(cfg, q);
    if (!srv.start()) {
        std::printf("cannot listen on %d\n", cfg.port);
        return 2;
    }
    std::thread eng(engine_loop, std::ref(q));

    {
        std::string r = exchange(connect_to(cfg.port), kGet);
        if (!answered(r)) {
            std::printf("CONTROL FAILED: the front did not answer on an almost empty file table: '%.60s'\n", r.c_str());
            q.close(); eng.join(); srv.stop();
            return 2;
        }
    }

    std::vector<int> burnt;
    for (;;) {
        int fd = ::dup(0);
        if (fd < 0) { std::printf("dup failed after %zu\n", burnt.size()); return 2; }
        if (fd >= 1100) { ::close(fd); break; }
        burnt.push_back(fd);
    }
    std::printf("file table filled: %zu files burnt, the lowest free number is now 1100 or more\n", burnt.size());

    int closed = 0;
    std::string pattern;
    for (int i = 0; i < 12; ++i) {
        bool ok = answered(exchange(connect_to(cfg.port), kGet));
        pattern += ok ? 'o' : 'E';
        closed += !ok;
    }
    std::printf("12 one after another:  %s   (o = answered, E = closed at once with no answer)\n", pattern.c_str());

    std::vector<int> conns;
    for (int i = 0; i < 6; ++i) conns.push_back(connect_to(cfg.port));
    std::string many;
    int closed_many = 0;
    for (int s : conns) {
        bool ok = answered(exchange(s, kGet));
        many += ok ? 'o' : 'E';
        closed_many += !ok;
    }
    std::printf("6 held open at once:   %s\n", many.c_str());

    std::string chat = exchange(connect_to(cfg.port), kChat());
    const bool chat_ok = answered(chat) && chat.find("Plain answer") != std::string::npos;
    std::printf("one chat:              %s\n", chat_ok ? "answered" : "closed at once or wrong");

    for (int fd : burnt) ::close(fd);
    q.close();
    eng.join();
    srv.stop();

    if (closed || closed_many || !chat_ok) {
        std::printf("RED: %d of 12 and %d of 6 connections were closed with no answer%s (the front cannot serve a connection whose file number is 1024 or more)\n", closed, closed_many, chat_ok ? "" : ", and the chat got none");
        return 1;
    }
    std::printf("GREEN: every connection was answered with the file table full\n");
    return 0;
}
