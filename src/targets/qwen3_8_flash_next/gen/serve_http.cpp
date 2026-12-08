#include "serve_http.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <random>
#include <thread>

#include <dirent.h>

#include "serve_httplib.h"
#include "nlohmann/json.hpp"
#include "serve/api_keys.h"
#include "targets/qwen3_6/impl/frontend/tool_call_parser.h"
#include "tool_calls.h"
#include "tool_loop_guard.h"

namespace starlight::flash_next::serve {
namespace {

using json = nlohmann::json;
namespace fi = starlight::targets::qwen3_6::frontend_internal;

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

int open_files() {
    int n = 0;
    if (DIR* d = ::opendir("/proc/self/fd")) {
        while (::readdir(d) != nullptr) ++n;
        ::closedir(d);
        n -= 3;
    }
    return n;
}

std::string new_id() {
    static std::mutex m;
    static std::mt19937_64 rng{std::random_device{}()};
    std::lock_guard<std::mutex> lk(m);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%016llx%08x", static_cast<unsigned long long>(rng()), static_cast<unsigned>(rng()));
    return buf;
}

long unix_now() { return static_cast<long>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count()); }

std::string error_body(const std::string& message, const char* type = "invalid_request_error") {
    json j = {{"error", {{"message", message}, {"type", type}, {"param", nullptr}, {"code", nullptr}}}};
    return dump(j);
}

void send_error(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    res.set_content(error_body(message, status >= 500 ? "server_error" : "invalid_request_error"), "application/json");
}

bool base64_decode(const std::string& in, std::string& out) {
    static const std::array<signed char, 256> tbl = [] {
        std::array<signed char, 256> t;
        t.fill(-1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(a[i])] = static_cast<signed char>(i);
        t[static_cast<unsigned char>('-')] = 62;
        t[static_cast<unsigned char>('_')] = 63;
        return t;
    }();
    out.clear();
    out.reserve(in.size() / 4 * 3 + 3);
    unsigned acc = 0;
    int bits = 0;
    for (const char ch : in) {
        if (ch == '=' || ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t') continue;
        const int v = tbl[static_cast<unsigned char>(ch)];
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<unsigned>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return !out.empty();
}

struct ImageCtx {
    const ImageEncoder* encode = nullptr;
    std::vector<std::shared_ptr<const ImageEmb>>* out = nullptr;
    int max_images = 8;
    bool allowed = true;
};

bool image_part(const json& p, std::string& text, std::string& err, ImageCtx* ic) {
    if (!ic || !ic->allowed) {
        err = "System message cannot contain images.";
        return false;
    }
    if (!ic->encode || !*ic->encode) {
        err = "this server was started without picture support (no image file for the model: --vision-mmproj)";
        return false;
    }
    std::string url;
    const json* u = nullptr;
    if (p.contains("image_url")) u = &p["image_url"];
    else if (p.contains("image")) u = &p["image"];
    if (u && u->is_string()) url = u->get<std::string>();
    else if (u && u->is_object() && u->contains("url") && (*u)["url"].is_string()) url = (*u)["url"].get<std::string>();
    if (url.empty()) {
        err = "an image part needs image_url.url";
        return false;
    }
    if (url.compare(0, 5, "data:") != 0) {
        err = "only pictures sent inline are supported (a base64 data: URL); links to other servers are not fetched";
        return false;
    }
    const std::size_t comma = url.find(',');
    if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos) {
        err = "the picture must be a base64 data: URL (data:image/png;base64,...)";
        return false;
    }
    if (static_cast<int>(ic->out->size()) >= ic->max_images) {
        err = "too many pictures in one request (at most " + std::to_string(ic->max_images) + ")";
        return false;
    }
    std::string bytes;
    if (!base64_decode(url.substr(comma + 1), bytes)) {
        err = "the picture's base64 data is not valid";
        return false;
    }
    std::shared_ptr<const ImageEmb> emb;
    std::string e;
    if (!(*ic->encode)(bytes, emb, e) || !emb) {
        err = "the picture could not be read: " + (e.empty() ? std::string("unknown error") : e);
        return false;
    }
    text += kVisionStart;
    for (int i = 0; i < emb->n; ++i) text += kImagePad;
    text += kVisionEnd;
    ic->out->push_back(std::move(emb));
    return true;
}

bool content_text(const json& c, std::string& out, std::string& err, ImageCtx* ic = nullptr) {
    out.clear();
    if (c.is_null()) return true;
    if (c.is_string()) {
        out = c.get<std::string>();
        return true;
    }
    if (c.is_array()) {
        for (const auto& p : c) {
            if (p.is_string()) {
                out += p.get<std::string>();
            } else if (p.is_object()) {
                const std::string t = p.value("type", std::string());
                if (t == "text" || t == "input_text") out += p.value("text", std::string());
                else if (t == "image_url" || t == "input_image" || t == "image") {
                    if (!image_part(p, out, err, ic)) return false;
                } else {
                    err = "unsupported content part type '" + t + "' (text and pictures only)";
                    return false;
                }
            }
        }
        return true;
    }
    err = "message content must be a string or an array of text parts";
    return false;
}

class Splitter {
public:
    explicit Splitter(bool thinking) : in_reasoning_(thinking) {}
    std::vector<std::pair<bool, std::string>> feed(const std::string& t, bool final) {
        static const std::string tag = "</think>";
        std::vector<std::pair<bool, std::string>> out;
        std::string buf = carry_ + t;
        carry_.clear();
        while (!buf.empty()) {
            if (in_reasoning_) {
                const std::size_t p = buf.find(tag);
                if (p != std::string::npos) {
                    if (p > 0) out.emplace_back(true, buf.substr(0, p));
                    buf.erase(0, p + tag.size());
                    in_reasoning_ = false;
                    strip_nl_ = 2;
                    continue;
                }
                std::size_t hold = 0;
                if (!final)
                    for (std::size_t k = std::min<std::size_t>(tag.size() - 1, buf.size()); k >= 1; --k)
                        if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) {
                            hold = k;
                            break;
                        }
                if (buf.size() > hold) out.emplace_back(true, buf.substr(0, buf.size() - hold));
                carry_ = buf.substr(buf.size() - hold);
                buf.clear();
            } else {
                while (strip_nl_ > 0 && !buf.empty() && buf[0] == '\n') {
                    buf.erase(0, 1);
                    --strip_nl_;
                }
                if (!buf.empty()) {
                    strip_nl_ = 0;
                    out.emplace_back(false, buf);
                    buf.clear();
                }
            }
        }
        return out;
    }

private:
    bool in_reasoning_;
    int strip_nl_ = 0;
    std::string carry_;
};

class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto& s : stops_) max_ = std::max(max_, s.size());
    }
    bool active() const { return !stops_.empty(); }
    std::string feed(const std::string& t, bool final, bool& stopped) {
        if (stops_.empty()) return t;
        held_ += t;
        std::size_t best = std::string::npos;
        for (const auto& s : stops_) {
            if (s.empty()) continue;
            const std::size_t p = held_.find(s);
            if (p < best) best = p;
        }
        if (best != std::string::npos) {
            stopped = true;
            std::string out = held_.substr(0, best);
            held_.clear();
            return out;
        }
        const std::size_t keep = final ? 0 : std::min(held_.size(), max_ > 0 ? max_ - 1 : 0);
        std::string out = held_.substr(0, held_.size() - keep);
        held_.erase(0, held_.size() - keep);
        return out;
    }

private:
    std::vector<std::string> stops_;
    std::size_t max_ = 0;
    std::string held_;
};

json usage_json(const Usage& u) {
    json j = {{"prompt_tokens", u.prompt_tokens},
              {"completion_tokens", u.completion_tokens},
              {"total_tokens", u.prompt_tokens + u.completion_tokens},
              {"prompt_tokens_details", {{"cached_tokens", u.cached_tokens}}}};
    j["x_starlight"] = {{"prefill_ms", u.prefill_ms},
                     {"decode_ms", u.decode_ms},
                     {"decode_tok_s", u.decode_ms > 0 ? 1000.0 * std::max(0, u.completion_tokens - 1) / u.decode_ms : 0.0},
                     {"spec_proposed", u.spec_proposed},
                     {"spec_accepted", u.spec_accepted}};
    return j;
}

std::string sse(const json& j) { return "data: " + dump(j) + "\n\n"; }

json chunk(const std::string& id, long created, const std::string& model, const json& delta, const char* finish) {
    json choice = {{"index", 0}, {"delta", delta}, {"finish_reason", finish ? json(finish) : json(nullptr)}};
    return {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model}, {"choices", json::array({choice})}};
}

const char* finish_reason(const Usage& u, bool stop_string, bool tool_calls = false) {
    if (tool_calls) return "tool_calls";
    if (stop_string) return "stop";
    return u.finish == "stop" ? "stop" : "length";
}

std::string sanitize_utf8(const std::string& s) {
    const std::size_t n = s.size();
    std::string out;
    bool dirty = false;
    std::size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const std::size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        bool ok = len != 0 && i + len <= n;
        for (std::size_t k = 1; ok && k < len; ++k) ok = (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
        if (ok && len == 3) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            ok = !(c == 0xE0 && c1 < 0xA0) && !(c == 0xED && c1 >= 0xA0);
        }
        if (ok && len == 4) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            ok = !(c == 0xF0 && c1 < 0x90) && !(c == 0xF4 && c1 >= 0x90);
        }
        if (ok) {
            if (dirty) out.append(s, i, len);
            i += len;
        } else {
            if (!dirty) {
                out.assign(s, 0, i);
                dirty = true;
            }
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return dirty ? out : s;
}

struct ToolCtx {
    bool enabled = false;
    std::shared_ptr<const fi::ToolCallOutputContract> contract;
    std::size_t count = 0;
    int max_calls = 0;
};

constexpr std::size_t kMaxToolName = 256;

std::size_t tool_loop_span() {
    static const std::size_t span = [] {
        const char* e = std::getenv("STARLIGHT_FN_TOOL_LOOP_CHARS");
        if (!e || !e[0]) return static_cast<std::size_t>(4096);
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (end == e || n < 0) return static_cast<std::size_t>(4096);
        if (n == 0) return static_cast<std::size_t>(0);
        return static_cast<std::size_t>(n < 256 ? 256 : n);
    }();
    return span;
}

json call_json(const starlight::GeneratedToolCall& c, int index = -1) {
    json fn = {{"name", c.name}, {"arguments", c.arguments_json}};
    json j = {{"id", tools::new_call_id()}, {"type", "function"}, {"function", fn}};
    if (index >= 0) j["index"] = index;
    return j;
}

}

struct HttpServer::Impl {
    HttpConfig cfg;
    JobQueue& queue;
    starlight::serve::ApiKeyManager key_mgr;
    httplib::Server svr;
    std::thread th;
    std::atomic<bool> running{false};
    Impl(HttpConfig c, JobQueue& q)
        : cfg(std::move(c)),
          queue(q),
          key_mgr(starlight::serve::ApiKeyManager::Config{
              cfg.api_keys_file,
              cfg.admin_key,
              !cfg.api_keys_file.empty() || !cfg.admin_key.empty(),
          }) {
        if (key_mgr.enabled() && !cfg.api_key.empty()) {
            starlight::serve::ApiKeyRecord root;
            root.key = cfg.api_key;
            root.user = "owner";
            root.pool_tokens = (1ULL << 40);
            root.max_context = 0;
            key_mgr.insert(std::move(root));
        }
        svr.set_socket_options([](socket_t sock) {
            int opt = 1;
            ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&opt), sizeof(opt));
        });
    }

    std::shared_ptr<Job> make_job(const json& body, const std::string& raw_body, bool& stream, bool& include_usage, std::vector<std::string>& stops, ToolCtx& tc, std::string& err, int& status) {
        status = 400;
        if (!body.is_object()) {
            err = "request body must be a JSON object";
            return nullptr;
        }
        if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
            err = "'messages' must be a non-empty array";
            return nullptr;
        }
        std::vector<std::string> tool_lines;
        tc = ToolCtx{};
        std::string tool_choice = "auto";
        if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
            if (!body["tool_choice"].is_string()) {
                err = "tool_choice must be \"auto\" or \"none\" (forcing a named function is not supported)";
                return nullptr;
            }
            tool_choice = body["tool_choice"].get<std::string>();
            if (tool_choice != "auto" && tool_choice != "none") {
                err = "tool_choice '" + tool_choice + "' is not supported (auto or none; forcing a call is not possible here)";
                return nullptr;
            }
        }
        if (body.contains("tools") && !body["tools"].is_null()) {
            if (!body["tools"].is_array()) {
                err = "'tools' must be an array";
                return nullptr;
            }
            if (!body["tools"].empty() && tool_choice != "none") {
                tools::ojson ob;
                try {
                    ob = tools::ojson::parse(raw_body);
                } catch (const std::exception& e) {
                    err = std::string("invalid JSON: ") + e.what();
                    return nullptr;
                }
                std::vector<std::string> contract_jsons;
                for (std::size_t i = 0; i < ob["tools"].size(); ++i) {
                    const tools::ojson& t = ob["tools"][i];
                    if (!t.is_object() || t.value("type", std::string()) != "function" || !t.contains("function") || !t["function"].is_object() || !t["function"].contains("name") || !t["function"]["name"].is_string() ||
                        t["function"]["name"].get<std::string>().empty()) {
                        err = "tools[" + std::to_string(i) + "] must be {\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": ...}}";
                        return nullptr;
                    }
                    contract_jsons.push_back(t.dump(-1, ' ', false, tools::ojson::error_handler_t::replace));
                    tool_lines.push_back(tools::py_dumps(t));
                }
                tc.enabled = true;
                tc.count = contract_jsons.size();
                tc.contract = fi::build_tool_call_output_contract(contract_jsons, true);
                if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean() && !body["parallel_tool_calls"].get<bool>()) tc.max_calls = 1;
            }
        }
        if (body.value("n", 1) != 1) {
            err = "only n = 1 is supported";
            return nullptr;
        }
        if (body.value("logprobs", false)) {
            err = "logprobs are not supported";
            return nullptr;
        }
        if (body.contains("response_format") && body["response_format"].is_object() && body["response_format"].value("type", std::string("text")) != "text") {
            err = "only response_format 'text' is supported";
            return nullptr;
        }
        std::vector<chat::Msg> msgs;
        std::vector<std::shared_ptr<const ImageEmb>> images;
        bool have_user = false;
        for (const auto& m : body["messages"]) {
            if (!m.is_object()) {
                err = "every message must be an object";
                return nullptr;
            }
            const std::string role = m.value("role", std::string());
            std::vector<chat::ToolCall> calls;
            if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
                if (!m["tool_calls"].is_array() || (role != "assistant" && !m["tool_calls"].empty())) {
                    err = "tool_calls belong on assistant messages, as an array";
                    return nullptr;
                }
                for (const auto& c : m["tool_calls"]) {
                    const json* fn = c.is_object() && c.contains("function") && c["function"].is_object() ? &c["function"] : (c.is_object() ? &c : nullptr);
                    if (!fn || !fn->contains("name") || !(*fn)["name"].is_string() || (*fn)["name"].get<std::string>().empty()) {
                        err = "Tool call is missing a function name.";
                        return nullptr;
                    }
                    chat::ToolCall tcall;
                    tcall.name = (*fn)["name"].get<std::string>();
                    try {
                        tools::ojson a = nullptr;
                        if (fn->contains("arguments")) a = (*fn)["arguments"].is_string() ? tools::ojson((*fn)["arguments"].get<std::string>()) : tools::ojson::parse((*fn)["arguments"].dump());
                        tcall.args = tools::tool_args(a, tcall.name);
                    } catch (const std::invalid_argument& e) {
                        err = e.what();
                        return nullptr;
                    }
                    calls.push_back(std::move(tcall));
                }
            }
            std::string text, cerr;
            ImageCtx ictx{&cfg.encode_image, &images, cfg.max_images, role != "system" && role != "developer"};
            if (!content_text(m.contains("content") ? m["content"] : json(nullptr), text, cerr, &ictx)) {
                err = cerr;
                return nullptr;
            }
            if (role != "system" && role != "developer" && role != "user" && role != "assistant" && role != "tool") {
                err = "unsupported role '" + role + "'";
                return nullptr;
            }
            chat::Msg cm;
            cm.role = role;
            cm.content = std::move(text);
            cm.tool_calls = std::move(calls);
            if (role == "assistant" && m.contains("reasoning_content") && m["reasoning_content"].is_string()) cm.reasoning = m["reasoning_content"].get<std::string>();
            have_user = have_user || role == "user";
            msgs.push_back(std::move(cm));
        }
        if (!have_user) {
            err = "no user message";
            return nullptr;
        }
        for (const char* k : {"min_p", "frequency_penalty"})
            if (body.contains(k) && body[k].is_number() && body[k].get<double>() != 0.0) {
                err = std::string(k) + " is not supported (only 0)";
                return nullptr;
            }
        for (const char* k : {"repetition_penalty", "repeat_penalty"})
            if (body.contains(k) && body[k].is_number() && body[k].get<double>() != 1.0) {
                err = std::string(k) + " is not supported (only 1.0)";
                return nullptr;
            }
        auto knob = [&](const char* name) -> const json* {
            if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() && body["chat_template_kwargs"].contains(name) && !body["chat_template_kwargs"][name].is_null()) return &body["chat_template_kwargs"][name];
            if (body.contains(name) && !body[name].is_null()) return &body[name];
            return nullptr;
        };
        bool thinking = true;
        std::string effort;
        if (const json* e = knob("enable_thinking")) {
            if (!e->is_boolean()) {
                err = "enable_thinking must be a boolean";
                return nullptr;
            }
            thinking = e->get<bool>();
        }
        if (const json* e = knob("reasoning_effort")) {
            if (!e->is_string()) {
                err = "reasoning_effort must be a string";
                return nullptr;
            }
            effort = e->get<std::string>();
            if (effort == "none") {
                thinking = false;
                effort.clear();
            }
        }
        bool preserve = true;
        if (const json* e = knob("preserve_thinking")) {
            if (!e->is_boolean()) {
                err = "preserve_thinking must be a boolean";
                return nullptr;
            }
            preserve = e->get<bool>();
        }

        auto job = std::make_shared<Job>();
        job->thinking = thinking;
        job->images = std::move(images);
        try {
            job->prompt_text = cfg.render(msgs, tool_lines, thinking, effort, preserve);
        } catch (const std::invalid_argument& e) {
            err = e.what();
            return nullptr;
        }
        int mt = cfg.default_max_tokens;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) mt = body["max_completion_tokens"].get<int>();
        else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) mt = body["max_tokens"].get<int>();
        if (mt < 1) {
            err = "max_tokens must be at least 1";
            return nullptr;
        }
        job->max_tokens = mt;
        if (body.contains("temperature") && body["temperature"].is_number()) job->temperature = static_cast<float>(body["temperature"].get<double>());
        if (body.contains("top_p") && body["top_p"].is_number()) job->top_p = static_cast<float>(body["top_p"].get<double>());
        if (body.contains("top_k") && body["top_k"].is_number_integer()) job->top_k = body["top_k"].get<int>();
        if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) job->presence_penalty = static_cast<float>(body["presence_penalty"].get<double>());
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            job->seed = static_cast<std::uint64_t>(body["seed"].get<long long>());
            job->seed_set = true;
        }
        if (body.contains("starlight_gate") && body["starlight_gate"].is_number_integer()) job->gate_mode = body["starlight_gate"].get<int>();
        if (body.contains("starlight_depth") && body["starlight_depth"].is_number_integer()) job->depth_fixed = body["starlight_depth"].get<int>();
        if (body.contains("starlight_copy") && body["starlight_copy"].is_number_integer()) job->copy_min = body["starlight_copy"].get<int>();
        if (body.contains("starlight_copy_k") && body["starlight_copy_k"].is_number_integer()) job->copy_k = body["starlight_copy_k"].get<int>();
        if (body.contains("starlight_dtau") && body["starlight_dtau"].is_number_integer()) job->dtau_pct = body["starlight_dtau"].get<int>();
        if (body.contains("starlight_pf") && body["starlight_pf"].is_number_integer()) job->pf_depth = body["starlight_pf"].get<int>();
        if (body.contains("starlight_pfn") && body["starlight_pfn"].is_number_integer()) job->pf_n = body["starlight_pfn"].get<int>();
        stream = body.value("stream", false);
        include_usage = body.contains("stream_options") && body["stream_options"].is_object() && body["stream_options"].value("include_usage", false);
        stops.clear();
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array())
                for (const auto& s : body["stop"])
                    if (s.is_string()) stops.push_back(s.get<std::string>());
        }
        return job;
    }

    static constexpr int kDisconnectPollMs = 50;
    static void watch_client(Job& job, const std::string& id, const std::function<bool()>& alive) {
        static const bool on = [] {
            const char* e = std::getenv("STARLIGHT_FN_DISCONNECT_POLL");
            return !(e && e[0] == '0');
        }();
        if (!on || !alive || job.cancelled.load()) return;
        if (alive()) return;
        if (!job.cancelled.exchange(true)) {
            std::fprintf(stderr, "serve: the client of request %s has gone away: cancelling\n", id.c_str());
        }
    }

    void handle_chat(const httplib::Request& req, httplib::Response& res) {
        const std::string presented_key = extract_api_key(req);
        starlight::serve::ApiKeyRecord key_rec;
        if (key_mgr.enabled()) {
            const auto auth = key_mgr.authenticate(presented_key, key_rec);
            if (auth != starlight::serve::ApiKeyManager::Auth::Ok) {
                send_error(res, 401, auth == starlight::serve::ApiKeyManager::Auth::Revoked ? "API key revoked" : "invalid or missing API key");
                return;
            }
        }
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("invalid JSON: ") + e.what());
            return;
        }
        bool stream = false, include_usage = false;
        std::vector<std::string> stops;
        std::string err;
        int status = 400;
        ToolCtx tc;
        std::shared_ptr<Job> job;
        try {
            job = make_job(body, req.body, stream, include_usage, stops, tc, err, status);
        } catch (const std::exception& e) {
            err = std::string("bad request field: ") + e.what();
        }
        if (!job) {
            send_error(res, status, err);
            return;
        }
        job->api_key = presented_key;
        std::shared_ptr<starlight::serve::ApiKeyManager::Lease> key_lease;
        if (key_mgr.enabled()) {
            const std::uint64_t est_tokens = static_cast<std::uint64_t>(job->prompt_text.size() / 4 + 16 + std::max(0, job->max_tokens));
            if (key_rec.max_context > 0 && est_tokens > key_rec.max_context) {
                send_error(res, 400, "request exceeds this key's max_context");
                return;
            }
            auto acq = key_mgr.try_acquire(presented_key, est_tokens);
            if (!acq.lease) {
                send_error(res, acq.too_large ? 400 : 429, acq.error.empty() ? "key pool full" : acq.error);
                return;
            }
            key_lease = std::make_shared<starlight::serve::ApiKeyManager::Lease>(std::move(*acq.lease));
        }
        const std::string id = new_id();
        const long created = unix_now();
        const std::string model = cfg.model_id;
        std::fprintf(stderr, "serve: %s request %s: %zu prompt chars, max_tokens %d, temperature %.2f top_p %.2f top_k %d, thinking %d (%zu queued ahead), %d open files\n", stream ? "streaming" : "blocking", id.c_str(), job->prompt_text.size(),
                     job->max_tokens, job->temperature, job->top_p, job->top_k, job->thinking ? 1 : 0, queue.size(), open_files());
        if (tc.enabled) std::fprintf(stderr, "serve: request %s carries %zu tool(s)%s\n", id.c_str(), tc.count, tc.max_calls == 1 ? " (one call at most)" : "");
        if (!job->images.empty()) {
            std::size_t rows = 0;
            for (const auto& im : job->images) rows += static_cast<std::size_t>(im->n);
            std::fprintf(stderr, "serve: request %s carries %zu picture(s), %zu image rows\n", id.c_str(), job->images.size(), rows);
        }
        queue.push(job);

        if (!stream) {
            std::string reasoning, content;
            Splitter split(job->thinking);
            StopFilter sf(stops);
            bool stopped = false;
            Event ev;
            auto last_look = std::chrono::steady_clock::now();
            for (;;) {
                const Job::Wait w = job->wait_event_for(ev, kDisconnectPollMs);
                if (w == Job::Wait::Timeout) {
                    watch_client(*job, id, req.is_connection_alive);
                    last_look = std::chrono::steady_clock::now();
                    continue;
                }
                if (w == Job::Wait::End) break;
                for (auto& [is_r, t] : split.feed(ev.text, false)) {
                    if (is_r) reasoning += t;
                    else if (!stopped) content += sf.feed(t, false, stopped);
                }
                if (stopped) job->cancelled = true;
                if (std::chrono::steady_clock::now() - last_look >= std::chrono::milliseconds(kDisconnectPollMs)) {
                    watch_client(*job, id, req.is_connection_alive);
                    last_look = std::chrono::steady_clock::now();
                }
            }
            if (ev.kind == Event::Error) {
                send_error(res, ev.status, ev.text);
                return;
            }
            for (auto& [is_r, t] : split.feed("", true)) {
                if (is_r) reasoning += t;
                else if (!stopped) content += sf.feed(t, false, stopped);
            }
            if (!stopped) content += sf.feed("", true, stopped);
            json calls = json::array();
            if (tc.enabled) {
                try {
                    fi::ToolCallOutputDecoder dec(tc.contract, kMaxToolName, true);
                    std::string visible = dec.feed(sanitize_utf8(content));
                    fi::ToolCallOutputDecoder::Terminal term = dec.finish();
                    content = visible + term.content;
                    for (const auto& c : term.tool_calls) {
                        if (tc.max_calls > 0 && calls.size() >= static_cast<std::size_t>(tc.max_calls)) break;
                        calls.push_back(call_json(c));
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "serve: request %s: tool-call reader failed (%s); the answer is returned as text\n", id.c_str(), e.what());
                    calls = json::array();
                }
            }
            json msg = {{"role", "assistant"}, {"content", (calls.empty() || !content.empty()) ? json(content) : json(nullptr)}};
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            if (!calls.empty()) msg["tool_calls"] = calls;
            json choice = {{"index", 0}, {"message", msg}, {"finish_reason", finish_reason(ev.usage, stopped, !calls.empty())}};
            json out = {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", model}, {"choices", json::array({choice})}, {"usage", usage_json(ev.usage)}};
            res.set_content(dump(out), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        auto split = std::make_shared<Splitter>(job->thinking);
        auto sf = std::make_shared<StopFilter>(stops);
        std::shared_ptr<fi::ToolCallOutputDecoder> tp = tc.enabled ? std::make_shared<fi::ToolCallOutputDecoder>(tc.contract, kMaxToolName, true) : nullptr;
        const int max_calls = tc.max_calls;
        std::shared_ptr<ToolLoopGuard> lg = (tp && tool_loop_span() > 0) ? std::make_shared<ToolLoopGuard>(tool_loop_span()) : nullptr;
        res.set_chunked_content_provider("text/event-stream", [job, key_lease, id, created, model, include_usage, split, sf, tp, lg, max_calls, conn_alive = req.is_connection_alive](std::size_t, httplib::DataSink& sink) -> bool {
            auto put = [&](const std::string& s) {
                if (!sink.write(s.data(), s.size())) {
                    if (!job->cancelled.exchange(true)) {
                        std::fprintf(stderr, "serve: the client of request %s has gone away: cancelling\n", id.c_str());
                    }
                    return false;
                }
                return true;
            };
            if (!put(sse(chunk(id, created, model, json{{"role", "assistant"}, {"content", ""}}, nullptr)))) {
                sink.done();
                return false;
            }
            bool stopped = false, alive = true;
            int ncalls = 0;
            auto answer_text = [&](const std::string& text) {
                if (text.empty() || !alive) return;
                std::string visible = text;
                if (tp) {
                    const std::string clean = sanitize_utf8(text);
                    try {
                        visible = tp->feed(clean);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "serve: request %s: tool-call reader failed (%s)\n", id.c_str(), e.what());
                        visible = text;
                    }
                    if (lg && lg->on()) {
                        if (lg->released()) {
                            visible = clean;
                        } else {
                            const std::string out = lg->feed(clean, visible);
                            if (!out.empty()) {
                                std::fprintf(stderr, "serve: request %s: the tool call being held has been repeating a %zu-byte stretch for %zu bytes: released as it stands, the rest goes out as it is written\n", id.c_str(), lg->period(),
                                             static_cast<std::size_t>(tool_loop_span()));
                                visible += out;
                            }
                        }
                    }
                }
                if (!visible.empty() && !put(sse(chunk(id, created, model, json{{"content", visible}}, nullptr)))) alive = false;
            };
            auto emit = [&](const std::vector<std::pair<bool, std::string>>& parts) {
                for (const auto& [is_r, t] : parts) {
                    std::string text = t;
                    if (!is_r && !stopped) text = sf->feed(t, false, stopped);
                    else if (!is_r && stopped) text.clear();
                    if (text.empty()) continue;
                    if (is_r) {
                        if (alive && !put(sse(chunk(id, created, model, json{{"reasoning_content", text}}, nullptr)))) alive = false;
                    } else answer_text(text);
                }
                if (stopped) job->cancelled = true;
            };
            Event ev;
            auto last_look = std::chrono::steady_clock::now();
            for (;;) {
                const Job::Wait w = job->wait_event_for(ev, kDisconnectPollMs);
                if (w == Job::Wait::Timeout) {
                    watch_client(*job, id, conn_alive);
                    last_look = std::chrono::steady_clock::now();
                    continue;
                }
                if (w == Job::Wait::End) break;
                emit(split->feed(ev.text, false));
                if (std::chrono::steady_clock::now() - last_look >= std::chrono::milliseconds(kDisconnectPollMs)) {
                    watch_client(*job, id, conn_alive);
                    last_look = std::chrono::steady_clock::now();
                }
            }
            if (ev.kind == Event::Error) {
                if (alive) put(sse(json::parse(error_body(ev.text, ev.status >= 500 ? "server_error" : "invalid_request_error"))));
            } else {
                emit(split->feed("", true));
                if (!stopped) {
                    const std::string tail = sf->feed("", true, stopped);
                    if (!tail.empty()) answer_text(tail);
                }
                if (tp) {
                    try {
                        fi::ToolCallOutputDecoder::Terminal term = tp->finish();
                        const bool released = lg && lg->released();
                        if (!released && !term.content.empty() && alive && !put(sse(chunk(id, created, model, json{{"content", term.content}}, nullptr)))) alive = false;
                        for (const auto& c : term.tool_calls) {
                            if (!alive || (max_calls > 0 && ncalls >= max_calls)) break;
                            json delta = {{"tool_calls", json::array({call_json(c, ncalls)})}};
                            ++ncalls;
                            if (!put(sse(chunk(id, created, model, delta, nullptr)))) alive = false;
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "serve: request %s: tool-call reader failed at the end (%s)\n", id.c_str(), e.what());
                    }
                }
                if (alive) put(sse(chunk(id, created, model, json::object(), finish_reason(ev.usage, stopped, ncalls > 0))));
                if (alive && include_usage) {
                    json u = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model}, {"choices", json::array()}, {"usage", usage_json(ev.usage)}};
                    put(sse(u));
                }
            }
            if (alive) put("data: [DONE]\n\n");
            sink.done();
            return true;
        });
    }
};

HttpServer::HttpServer(HttpConfig cfg, JobQueue& queue) : impl_(std::make_unique<Impl>(std::move(cfg), queue)) {}
HttpServer::~HttpServer() { stop(); }

bool HttpServer::start() {
    Impl& s = *impl_;
    s.svr.set_payload_max_length(static_cast<std::size_t>(512) << 20);
    s.svr.set_read_timeout(600, 0);
    s.svr.set_write_timeout(600, 0);
    s.svr.set_keep_alive_max_count(1000);
    s.svr.new_task_queue = [] { return new httplib::ThreadPool(16); };
    s.svr.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    s.svr.Get("/v1/models", [&s](const httplib::Request&, httplib::Response& res) {
        json m = {{"id", s.cfg.model_id}, {"object", "model"}, {"created", unix_now()}, {"owned_by", "starlight"}, {"max_model_len", s.cfg.max_ctx}};
        res.set_content(dump({{"object", "list"}, {"data", json::array({m})}}), "application/json");
    });
    s.svr.Get("/v1/admin/keys", [&s](const httplib::Request& req, httplib::Response& res) {
        if (!s.key_mgr.enabled()) {
            send_error(res, 404, "API key manager not enabled");
            return;
        }
        if (extract_api_key(req) != s.key_mgr.admin_key()) {
            send_error(res, 401, "invalid admin key");
            return;
        }
        json arr = json::array();
        for (const auto& ku : s.key_mgr.list()) {
            arr.push_back({
                {"key", ku.record.key},
                {"user", ku.record.user},
                {"pool_tokens", ku.record.pool_tokens},
                {"max_context", ku.record.max_context},
                {"revoked", ku.record.revoked},
                {"in_flight_tokens", ku.in_flight_tokens},
            });
        }
        res.set_content(dump({{"keys", arr}}), "application/json");
    });
    s.svr.Post("/v1/chat/completions", [&s](const httplib::Request& req, httplib::Response& res) { s.handle_chat(req, res); });
    s.svr.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
        std::string what = "internal error";
        try {
            if (ep) std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
        }
        res.status = 500;
        res.set_content(error_body(what, "server_error"), "application/json");
    });
    if (!s.svr.bind_to_port(s.cfg.host, s.cfg.port)) return false;
    s.running = true;
    s.th = std::thread([&s] { s.svr.listen_after_bind(); });
    return true;
}

void HttpServer::stop() {
    if (!impl_ || !impl_->running.exchange(false)) return;
    impl_->svr.stop();
    if (impl_->th.joinable()) impl_->th.join();
}

}
