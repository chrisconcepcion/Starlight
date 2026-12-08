#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "serve_httplib.h"
#include "nlohmann/json.hpp"
#include "serve_http.h"
#include "vision_client.h"

using json = nlohmann::ordered_json;
using namespace starlight::flash_next::serve;

static int g_fail = 0, g_n = 0;
#define CHECK(cond, ...)                                           \
    do {                                                           \
        ++g_n;                                                     \
        if (!(cond)) {                                             \
            ++g_fail;                                              \
            std::printf("FAIL  line %d: %s\n", __LINE__, #cond);   \
            std::printf("      " __VA_ARGS__);                     \
            std::printf("\n");                                     \
        }                                                          \
    } while (0)

static std::string capture_stderr(const std::function<void()>& f) {
    char path[] = "/tmp/vc_stderr_XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) {
        f();
        return std::string();
    }
    std::fflush(stderr);
    const int saved = ::dup(2);
    ::dup2(fd, 2);
    f();
    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    ::close(fd);
    std::ifstream in(path);
    std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ::unlink(path);
    return all;
}

static std::mutex g_m;
static std::string g_prompt;
static std::vector<std::shared_ptr<const ImageEmb>> g_images;

static void engine(JobQueue& q) {
    while (auto job = q.pop()) {
        {
            std::lock_guard<std::mutex> lk(g_m);
            g_prompt = job->prompt_text;
            g_images = job->images;
        }
        job->push_text("ok");
        job->flush();
        Usage u;
        u.prompt_tokens = 10;
        u.completion_tokens = 1;
        job->finish(u);
    }
}

static std::atomic<int> g_encodes{0};
static bool fake_encode(const std::string& bytes, std::shared_ptr<const ImageEmb>& out, std::string& err) {
    ++g_encodes;
    int nx = 0, ny = 0;
    if (std::sscanf(bytes.c_str(), "GRID %dx%d", &nx, &ny) != 2 || nx < 1 || ny < 1) {
        err = "not a picture the stand-in knows";
        return false;
    }
    auto e = std::make_shared<ImageEmb>();
    e->n = nx * ny;
    e->nx = nx;
    e->ny = ny;
    e->n_embd = 4;
    e->rows.resize(static_cast<std::size_t>(e->n) * 4);
    for (int i = 0; i < e->n; ++i)
        for (int k = 0; k < 4; ++k) e->rows[static_cast<std::size_t>(i) * 4 + k] = static_cast<float>(i) + static_cast<float>(k) / 100.f;
    e->key = std::hash<std::string>{}(bytes);
    out = e;
    return true;
}

static std::string b64(const std::string& in) {
    static const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    unsigned v = 0;
    int bits = 0;
    for (unsigned char c : in) {
        v = (v << 8) | c;
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out += a[(v >> bits) & 63];
        }
    }
    if (bits) out += a[(v << (6 - bits)) & 63];
    while (out.size() % 4) out += '=';
    return out;
}
static json picture(const std::string& bytes) { return {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + b64(bytes)}}}}; }
static json text(const std::string& t) { return {{"type", "text"}, {"text", t}}; }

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
static std::string last_prompt() {
    std::lock_guard<std::mutex> lk(g_m);
    return g_prompt;
}
static std::string error_of(const Reply& r) {
    try {
        return json::parse(r.body)["error"]["message"].get<std::string>();
    } catch (...) {
        return "";
    }
}
static std::string pads(int n) {
    std::string s = "<|vision_start|>";
    for (int i = 0; i < n; ++i) s += "<|image_pad|>";
    return s + "<|vision_end|>";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: serve_vision_test GOLDEN.json [fake_vision_helper.py]\n");
        return 2;
    }
    std::string helper = argc > 2 ? argv[2] : "tools/port/flash_hip/fake_vision_helper.py";

    JobQueue q;
    HttpConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 18900 + static_cast<int>(::getpid() % 700);
    cfg.encode_image = fake_encode;
    cfg.max_images = 3;
    g_port = cfg.port;
    HttpServer srv(cfg, q);
    if (!srv.start()) {
        std::printf("cannot listen on %d\n", cfg.port);
        return 2;
    }
    std::thread eng([&] { engine(q); });

    try {
        {
            std::ifstream f(argv[1]);
            const json cases = json::parse(f);
            int n_pic = 0;
            for (const auto& c : cases) {
                if (!c.value("http_only", false)) continue;
                ++n_pic;
                json req = {{"model", "m"}, {"messages", c["openai_messages"]}, {"max_tokens", 4}, {"enable_thinking", c["thinking"]}};
                if (!c["effort"].get<std::string>().empty()) req["reasoning_effort"] = c["effort"];
                if (c.contains("tools")) req["tools"] = c["tools"];
                const std::string name = c["name"].get<std::string>();
                Reply r = post(req);
                if (c.contains("error")) {
                    CHECK(r.status == 400 && error_of(r).find(c["error"].get<std::string>()) != std::string::npos, "%s: status %d, message '%s' (the template raises '%s')", name.c_str(), r.status, error_of(r).c_str(), c["error"].get<std::string>().c_str());
                } else {
                    CHECK(r.status == 200, "%s: status %d body %.200s", name.c_str(), r.status, r.body.c_str());
                    const std::string want = c["expect"].get<std::string>();
                    const std::string got = last_prompt();
                    CHECK(r.status == 200 && got == want, "%s:\n  template: %.400s\n  server:   %.400s", name.c_str(), want.c_str(), got.c_str());
                }
            }
            CHECK(n_pic >= 8, "the golden file carries the picture cases (%d found)", n_pic);
        }

        {
            const int enc0 = g_encodes.load();
            json req = {{"model", "m"}, {"max_tokens", 4}, {"enable_thinking", false},
                        {"messages", json::array({{{"role", "user"}, {"content", json::array({text("first:"), picture("GRID 3x2 one"), text(" second:"), picture("GRID 2x5 two")})}}})}};
            Reply r = post(req);
            CHECK(r.status == 200, "status %d %s", r.status, r.body.c_str());
            const std::string p = last_prompt();
            CHECK(p.find("first:" + pads(6) + " second:" + pads(10) + "<|im_end|>") != std::string::npos, "prompt: %.300s", p.c_str());
            std::lock_guard<std::mutex> lk(g_m);
            CHECK(g_images.size() == 2 && g_images[0]->n == 6 && g_images[0]->nx == 3 && g_images[0]->ny == 2 && g_images[1]->n == 10 && g_images[1]->nx == 2 && g_images[1]->ny == 5, "images %zu", g_images.size());
            CHECK(g_encodes.load() - enc0 == 2, "two pictures, two encoder calls (%d)", g_encodes.load() - enc0);
        }

        {
            json req = {{"model", "m"}, {"max_tokens", 4}, {"stream", true}, {"messages", json::array({{{"role", "user"}, {"content", json::array({picture("GRID 1x1 s"), text("hi")})}}})}};
            Reply r = post(req);
            CHECK(r.status == 200 && r.body.find("[DONE]") != std::string::npos && r.body.find("\"ok\"") != std::string::npos, "status %d", r.status);
        }

        {
            auto one = [&](const json& content, const char* role = "user") {
                json req = {{"model", "m"}, {"max_tokens", 4}, {"messages", json::array({{{"role", role}, {"content", content}}, {{"role", "user"}, {"content", "hi"}}})}};
                return post(req);
            };
            Reply r = one(json::array({{{"type", "image_url"}, {"image_url", {{"url", "https://example.com/a.png"}}}}}));
            CHECK(r.status == 400 && error_of(r).find("inline") != std::string::npos, "a link: %d '%s'", r.status, error_of(r).c_str());
            r = one(json::array({{{"type", "image_url"}, {"image_url", {{"url", "data:image/png,rawbytes"}}}}}));
            CHECK(r.status == 400 && error_of(r).find("base64") != std::string::npos, "not base64: %d '%s'", r.status, error_of(r).c_str());
            r = one(json::array({{{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,@@@@"}}}}}));
            CHECK(r.status == 400 && error_of(r).find("not valid") != std::string::npos, "bad base64: %d '%s'", r.status, error_of(r).c_str());
            r = one(json::array({picture("GARBAGE")}));
            CHECK(r.status == 400 && error_of(r).find("could not be read") != std::string::npos && error_of(r).find("stand-in") != std::string::npos, "encoder refuses: %d '%s'", r.status, error_of(r).c_str());
            r = one(json::array({{{"type", "image_url"}}}));
            CHECK(r.status == 400, "no url: %d", r.status);
            r = one(json::array({picture("GRID 1x1 a"), picture("GRID 1x1 b"), picture("GRID 1x1 c"), picture("GRID 1x1 d")}));
            CHECK(r.status == 400 && error_of(r).find("too many") != std::string::npos, "four pictures with a limit of three: %d '%s'", r.status, error_of(r).c_str());
            r = one(json::array({{{"type", "video"}, {"video", "x"}}}));
            CHECK(r.status == 400, "video: %d", r.status);
            r = one(json::array({picture("GRID 1x1 a")}), "system");
            CHECK(r.status == 400 && error_of(r) == "System message cannot contain images.", "system picture: %d '%s'", r.status, error_of(r).c_str());
        }

        {
            json req = {{"model", "m"}, {"max_tokens", 4}, {"enable_thinking", false}, {"messages", json::array({{{"role", "user"}, {"content", "just text"}}})}};
            Reply r = post(req);
            CHECK(r.status == 200 && last_prompt() == "<|im_start|>user\njust text<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "prompt %.200s", last_prompt().c_str());
            std::lock_guard<std::mutex> lk(g_m);
            CHECK(g_images.empty(), "no pictures on a text request");
        }
        {
            JobQueue q2;
            HttpConfig c2;
            c2.host = "127.0.0.1";
            c2.port = cfg.port + 1;
            HttpServer s2(c2, q2);
            CHECK(s2.start(), "second server");
            httplib::Client cli("127.0.0.1", c2.port);
            json req = {{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", json::array({picture("GRID 1x1 a")})}}})}};
            auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            CHECK(r && r->status == 400 && r->body.find("vision-mmproj") != std::string::npos, "no encoder: %d %s", r ? r->status : 0, r ? r->body.c_str() : "");
            s2.stop();
        }

        {
            char logp[] = "/tmp/fake_vision_log_XXXXXX";
            int lfd = ::mkstemp(logp);
            if (lfd >= 0) ::close(lfd);
            ::setenv("FAKE_VISION_LOG", logp, 1);
            auto encodes_logged = [&] {
                std::ifstream f(logp);
                int n = 0;
                std::string l;
                while (std::getline(f, l)) ++n;
                return n;
            };
            VisionClient::Options o;
            o.helper = helper;
            o.mmproj = helper;
            o.ready_timeout_s = 20;
            o.encode_timeout_s = 20;
            o.cache_bytes = 4096;
            VisionClient vc(o);
            std::string err;
            CHECK(vc.start(err), "start: %s", err.c_str());
            CHECK(vc.n_embd() == 8, "n_embd %d", vc.n_embd());

            std::shared_ptr<const ImageEmb> a, a2, b;
            CHECK(vc.encode("GRID 3x2 alpha", a, err) && a && a->n == 6 && a->nx == 3 && a->ny == 2 && a->n_embd == 8, "encode: %s", err.c_str());
            if (a) {
                CHECK(std::fabs(a->rows[5 * 8 + 3] - 5.03f) < 1e-5f && std::fabs(a->rows[0] - 0.f) < 1e-6f, "the rows arrive intact (%f)", a->rows[5 * 8 + 3]);
                CHECK(a->key != 0, "key");
            }
            CHECK(vc.encode("GRID 3x2 alpha", a2, err) && a2 == a, "the same picture again is the cached object");
            CHECK(encodes_logged() == 1, "one real encode for two asks (%d)", encodes_logged());
            CHECK(vc.encode("GRID 2x2 beta", b, err) && b && b->n == 4 && b != a, "another picture: %s", err.c_str());
            CHECK(encodes_logged() == 2, "two real encodes (%d)", encodes_logged());

            std::shared_ptr<const ImageEmb> bad;
            CHECK(!vc.encode("BAD picture", bad, err) && err.find("could not be decoded") != std::string::npos, "the encoder's refusal comes back as it is: '%s'", err.c_str());
            std::shared_ptr<const ImageEmb> c;
            CHECK(vc.encode("GRID 1x3 gamma", c, err) && c && c->n == 3, "and the encoder still answers afterwards: %s", err.c_str());

            std::shared_ptr<const ImageEmb> d;
            CHECK(!vc.encode("DIE now", d, err), "a picture that kills the encoder is an error");
            std::shared_ptr<const ImageEmb> e;
            CHECK(vc.encode("GRID 2x3 delta", e, err) && e && e->n == 6, "the next picture works (a new encoder was started): %s", err.c_str());

            std::shared_ptr<const ImageEmb> f;
            CHECK(!vc.encode("GRID 9x9 CUT", f, err), "a cut-off answer is an error (%s)", err.c_str());
            std::shared_ptr<const ImageEmb> g;
            CHECK(vc.encode("GRID 2x1 eps", g, err) && g && g->n == 2, "recovered again: %s", err.c_str());

            std::shared_ptr<const ImageEmb> h;
            for (int i = 0; i < 10; ++i) {
                const std::string name = "GRID 4x4 fill" + std::to_string(i);
                CHECK(vc.encode(name, h, err), "fill %d: %s", i, err.c_str());
            }
            const int before = encodes_logged();
            std::shared_ptr<const ImageEmb> again;
            CHECK(vc.encode("GRID 4x4 fill9", again, err) && encodes_logged() == before, "the newest picture is still cached");
            CHECK(vc.encode("GRID 3x2 alpha", again, err) && encodes_logged() == before + 1, "the oldest one was dropped and is encoded again");

            vc.stop();
            std::shared_ptr<const ImageEmb> after;
            CHECK(vc.encode("GRID 1x1 after-stop", after, err) && after, "after stop() the next picture starts a new encoder: %s", err.c_str());
            VisionClient::Options missing = o;
            missing.helper = "/nonexistent/flash_vision_cpu";
            VisionClient vm(missing);
            CHECK(!vm.start(err) && err.find("missing") != std::string::npos, "a missing program is reported: '%s'", err.c_str());
            ::unlink(logp);
        }

        {
            char logp[] = "/tmp/fake_vision_chip_XXXXXX";
            int lfd = ::mkstemp(logp);
            if (lfd >= 0) ::close(lfd);
            ::setenv("FAKE_VISION_LOG", logp, 1);
            auto lines_of = [&](const std::string& path) {
                std::ifstream f(path);
                int n = 0;
                std::string l;
                while (std::getline(f, l)) ++n;
                return n;
            };
            auto encodes_logged = [&] { return lines_of(logp); };
            auto pre_logged = [&] { return lines_of(std::string(logp) + ".pre"); };
            ::unlink((std::string(logp) + ".pre").c_str());

            std::atomic<int> chip_calls{0};
            std::string chip_mode = "ok";
            int seen_nx = 0, seen_ny = 0, seen_H = 0, seen_W = 0;
            bool pixels_ok = true;
            auto chip = [&](const VisionClient::Decoded& d, std::shared_ptr<ImageEmb>& out, std::string& why) {
                ++chip_calls;
                seen_nx = d.nx;
                seen_ny = d.ny;
                seen_H = d.H;
                seen_W = d.W;
                if (d.img.size() != static_cast<std::size_t>(3) * static_cast<std::size_t>(d.H) * static_cast<std::size_t>(d.W)) pixels_ok = false;
                for (std::size_t k = 0; k < d.img.size() && k < 4000; ++k)
                    if (std::fabs(d.img[k] - static_cast<float>((k * 7) % 251) / 251.f) > 1e-6f) pixels_ok = false;
                if (chip_mode == "skip") {
                    why = "test: skipped";
                    return VisionClient::ChipResult::Skipped;
                }
                if (chip_mode == "fail") {
                    why = "test: failed";
                    return VisionClient::ChipResult::Failed;
                }
                auto e = std::make_shared<ImageEmb>();
                e->n = d.nx * d.ny;
                e->nx = d.nx;
                e->ny = d.ny;
                e->n_embd = 8;
                e->rows.resize(static_cast<std::size_t>(e->n) * 8);
                for (int i = 0; i < e->n; ++i)
                    for (int k = 0; k < 8; ++k) {
                        float v = 42.f;
                        if (chip_mode == "exact") v = static_cast<float>(i) + static_cast<float>(k) / 100.f;
                        if (chip_mode == "wrong") v = (k % 2) ? 1.f : -1.f;
                        e->rows[static_cast<std::size_t>(i) * 8 + k] = v;
                    }
                e->encode_ms = 12.5;
                out = e;
                return VisionClient::ChipResult::Ok;
            };
            std::string err;

            {
                VisionClient::Options o;
                o.helper = helper;
                o.mmproj = helper;
                o.ready_timeout_s = 20;
                o.encode_timeout_s = 20;
                VisionClient vc(o);
                vc.set_chip(chip, false);
                std::shared_ptr<const ImageEmb> a;
                const int c0 = chip_calls.load();
                std::string log = capture_stderr([&] { CHECK(vc.encode("GRID 3x2 nopre", a, err) && a && a->n == 6, "no PRE verb, the CPU reader answers: %s", err.c_str()); });
                CHECK(chip_calls.load() == c0, "the chip encoder was not asked (%d)", chip_calls.load() - c0);
                CHECK(a && std::fabs(a->rows[5 * 8 + 3] - 5.03f) < 1e-5f, "and the rows are the CPU reader's");
                CHECK(encodes_logged() == 1 && pre_logged() == 0, "one real encode, no PRE (%d, %d)", encodes_logged(), pre_logged());
                CHECK(vc.chip_active(), "the chips are not switched off by a helper that has no PRE verb");
                CHECK(log.find("no PRE verb") == std::string::npos && log.find("did not hand over") == std::string::npos, "the client neither complains nor even tries PRE when --pre was not asked for: %s", log.c_str());
            }
            ::unlink(logp);
            ::unlink((std::string(logp) + ".pre").c_str());

            VisionClient::Options o;
            o.helper = helper;
            o.mmproj = helper;
            o.ready_timeout_s = 20;
            o.encode_timeout_s = 20;
            o.pre = true;
            VisionClient vc(o);
            std::string slog = capture_stderr([&] { CHECK(vc.start(err), "start with --pre: %s", err.c_str()); });
            CHECK(slog.find("PRE for the chip reader") != std::string::npos, "the READY line's PRE is reported: %s", slog.c_str());
            vc.set_chip(chip, false);

            std::shared_ptr<const ImageEmb> a, a2;
            slog = capture_stderr([&] { CHECK(vc.encode("GRID 3x2 chip-a", a, err) && a && a->n == 6 && a->nx == 3 && a->ny == 2 && a->n_embd == 8, "chip answer: %s", err.c_str()); });
            CHECK(chip_calls.load() == 1 && seen_nx == 3 && seen_ny == 2 && seen_H == 64 && seen_W == 96, "the chip encoder got the decoded picture (%d x %d, %d x %d, %d calls)", seen_nx, seen_ny, seen_W, seen_H, chip_calls.load());
            CHECK(pixels_ok, "and its pixels are the helper's, in order");
            CHECK(a && std::fabs(a->rows[5 * 8 + 3] - 42.f) < 1e-5f && a->key != 0, "the rows are the chips' (and the picture has its key)");
            CHECK(encodes_logged() == 0 && pre_logged() == 1, "the CPU reader read nothing, the helper decoded once (%d, %d)", encodes_logged(), pre_logged());
            CHECK(slog.find("picture read on the chips: 3 x 2 rows") != std::string::npos, "the log names the picture: %s", slog.c_str());
            CHECK(vc.encode("GRID 3x2 chip-a", a2, err) && a2 == a && chip_calls.load() == 1 && pre_logged() == 1, "the same picture again is the cached object: no second call (%d)", chip_calls.load());

            chip_mode = "skip";
            std::shared_ptr<const ImageEmb> b;
            slog = capture_stderr([&] { CHECK(vc.encode("GRID 2x2 chip-b", b, err) && b && b->n == 4, "skipped: %s", err.c_str()); });
            CHECK(chip_calls.load() == 2 && encodes_logged() == 1, "asked once more, the CPU reader read it (%d, %d)", chip_calls.load(), encodes_logged());
            CHECK(b && std::fabs(b->rows[3 * 8 + 1] - 3.01f) < 1e-5f, "the rows are the CPU reader's");
            CHECK(slog.find("did not take this picture (test: skipped)") != std::string::npos, "the log says why: %s", slog.c_str());
            CHECK(vc.chip_active(), "a skipped picture leaves the chips on");

            chip_mode = "fail";
            std::shared_ptr<const ImageEmb> c;
            slog = capture_stderr([&] { CHECK(vc.encode("GRID 1x3 chip-c", c, err) && c && c->n == 3, "failed: %s", err.c_str()); });
            CHECK(chip_calls.load() == 3 && encodes_logged() == 2, "(%d, %d)", chip_calls.load(), encodes_logged());
            CHECK(slog.find("FAILED (test: failed)") != std::string::npos && slog.find("OFF for the rest of this run") != std::string::npos, "the log says the chips are off: %s", slog.c_str());
            CHECK(!vc.chip_active(), "chip_active() is false after a failure");
            chip_mode = "ok";
            std::shared_ptr<const ImageEmb> d;
            CHECK(vc.encode("GRID 2x1 chip-d", d, err) && d && chip_calls.load() == 3 && encodes_logged() == 3, "the next picture does not even ask the chips (%d calls)", chip_calls.load());

            vc.set_chip(chip, true);
            chip_mode = "exact";
            std::shared_ptr<const ImageEmb> e;
            const int enc0 = encodes_logged(), c0 = chip_calls.load();
            slog = capture_stderr([&] { CHECK(vc.encode("GRID 3x2 chip-e", e, err) && e && e->n == 6, "compare, exact: %s", err.c_str()); });
            CHECK(chip_calls.load() == c0 + 1 && encodes_logged() == enc0 + 1, "both readers read the picture (%d, %d)", chip_calls.load() - c0, encodes_logged() - enc0);
            CHECK(slog.find("chip picture check: 6 rows") != std::string::npos && slog.find("relative L2 0.0000") != std::string::npos && slog.find("rows under cosine 0.99: 0") != std::string::npos, "an exact answer is reported as exact: %s", slog.c_str());
            chip_mode = "wrong";
            std::shared_ptr<const ImageEmb> f;
            slog = capture_stderr([&] { CHECK(vc.encode("GRID 3x2 chip-f", f, err) && f && f->n == 6, "compare, wrong: %s", err.c_str()); });
            CHECK(slog.find("chip picture check: 6 rows") != std::string::npos && slog.find("rows under cosine 0.99: 6") != std::string::npos, "a wrong answer is reported as wrong: %s", slog.c_str());
            CHECK(f && std::fabs(f->rows[0] - (-1.f)) < 1e-6f, "(the answer that goes on is the chips', as asked)");
            vc.set_chip(chip, false);

            chip_mode = "ok";
            std::shared_ptr<const ImageEmb> bad;
            const int c1 = chip_calls.load();
            slog = capture_stderr([&] { CHECK(!vc.encode("BAD picture", bad, err) && err.find("could not be decoded") != std::string::npos, "the refusal comes back as it is: '%s'", err.c_str()); });
            CHECK(chip_calls.load() == c1, "the chip encoder was not asked for a picture that cannot be decoded");
            std::shared_ptr<const ImageEmb> g;
            CHECK(vc.encode("GRID 2x2 chip-g", g, err) && g && chip_calls.load() == c1 + 1, "and the next picture goes to the chips again: %s", err.c_str());

            std::shared_ptr<const ImageEmb> h;
            const int c2 = chip_calls.load();
            slog = capture_stderr([&] { CHECK(vc.encode("GRID 2x2 LIES", h, err) && h && h->n == 4, "out of step: %s", err.c_str()); });
            CHECK(chip_calls.load() == c2 && slog.find("not understood") != std::string::npos, "the chip encoder was not asked and the log says why: %s", slog.c_str());
            CHECK(slog.find("image encoder ready") != std::string::npos, "the helper was started afresh (its stream cannot be trusted after a lie): %s", slog.c_str());
            std::shared_ptr<const ImageEmb> i2;
            CHECK(vc.encode("GRID 1x2 after-lies", i2, err) && i2 && chip_calls.load() == c2 + 1, "a fresh helper answers PRE again: %s", err.c_str());

            std::shared_ptr<const ImageEmb> j;
            const int c3 = chip_calls.load();
            slog = capture_stderr([&] { CHECK(!vc.encode("DIE now", j, err), "a picture that kills the helper is an error on both paths"); });
            CHECK(chip_calls.load() == c3, "(the chip encoder was not asked)");
            std::shared_ptr<const ImageEmb> k;
            CHECK(vc.encode("GRID 2x3 after-die", k, err) && k && k->n == 6 && chip_calls.load() == c3 + 1, "after a crash the chips are asked again: %s", err.c_str());
            std::shared_ptr<const ImageEmb> l;
            slog = capture_stderr([&] { CHECK(!vc.encode("GRID 9x9 CUT", l, err), "a cut-off answer is an error on both paths (the fake cuts its ENC answer too): %s", err.c_str()); });
            CHECK(slog.find("decoded picture was cut short") != std::string::npos, "the log says the PRE answer was cut: %s", slog.c_str());
            std::shared_ptr<const ImageEmb> m2;
            CHECK(vc.encode("GRID 2x2 after-cut", m2, err) && m2 && vc.chip_active(), "and the chips stay on: %s", err.c_str());

            vc.stop();
            ::unlink(logp);
            ::unlink((std::string(logp) + ".pre").c_str());
        }
    } catch (const std::exception& e) {
        ++g_fail;
        std::printf("EXCEPTION: %s\n", e.what());
    }

    q.close();
    eng.join();
    srv.stop();
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "OK", g_n, g_fail);
    return g_fail ? 1 : 0;
}
