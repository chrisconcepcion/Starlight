#include "serve/api_keys.h"

#include "serve/serve_options.h"

#include <httplib.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace starlight::serve {

namespace {
std::string generate_key();
}

std::string generate_api_key_secret() {
    return generate_key();
}

namespace {

std::int64_t now_unix() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string generate_key() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(7 + 64);
    out += "starlight_";
    for (int i = 0; i < 64; ++i) {
        out.push_back(kHex[rng() & 0xF]);
    }
    return out;
}

nlohmann::json record_to_json(const ApiKeyRecord& r) {
    nlohmann::json j{{"key", r.key},
                     {"user", r.user},
                     {"pool_tokens", r.pool_tokens},
                     {"max_context", r.max_context},
                     {"created_at", r.created_at},
                     {"revoked", r.revoked}};
    return j;
}

}

ApiKeyManager::ApiKeyManager(Config config) : config_(std::move(config)) {
    if (!config_.enabled) {
        return;
    }
    if (config_.keys_file.empty()) {
        throw std::invalid_argument(
            "api key enforcement requires --api-keys-file (the file is also the "
            "persistence for dynamically issued keys)");
    }
    std::ifstream in(config_.keys_file);
    if (in) {
        nlohmann::json j;
        try {
            in >> j;
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("api keys file is not valid JSON: ") +
                                        e.what());
        }
        if (j.is_array()) {
            std::unique_lock lock(mu_);
            for (const auto& e : j) {
                auto state = std::make_shared<KeyState>();
                state->record.key         = e.value("key", std::string());
                state->record.user        = e.value("user", std::string());
                state->record.pool_tokens = e.value("pool_tokens", std::uint64_t{0});
                state->record.max_context = e.value("max_context", std::uint64_t{0});
                state->record.created_at  = e.value("created_at", now_unix());
                state->record.revoked     = e.value("revoked", false);
                if (!state->record.key.empty()) {
                    keys_[state->record.key] = std::move(state);
                }
            }
        }
    }
    if (config_.admin_key.empty()) {
        config_.admin_key = generate_key();
        std::fprintf(stderr,
                     "[api-keys] generated admin key (issue keys via "
                     "POST /v1/admin/keys): %s\n",
                     config_.admin_key.c_str());
        std::fflush(stderr);
    }
}

ApiKeyManager::Auth ApiKeyManager::authenticate(const std::string& presented,
                                                ApiKeyRecord& out) const {
    if (presented.empty()) {
        return Auth::Unauthorized;
    }
    std::shared_lock lock(mu_);
    auto it = keys_.find(presented);
    if (it == keys_.end()) {
        return Auth::Unauthorized;
    }
    if (it->second->record.revoked) {
        return Auth::Revoked;
    }
    out = it->second->record;
    return Auth::Ok;
}

ApiKeyManager::Lease::Lease(ApiKeyManager* owner, const std::string& key,
                            std::uint64_t tokens) noexcept
    : owner_(owner), key_(key), tokens_(tokens) {
}

ApiKeyManager::Lease::Lease(Lease&& other) noexcept
    : owner_(other.owner_), key_(std::move(other.key_)), tokens_(other.tokens_) {
    other.owner_ = nullptr;
    other.tokens_ = 0;
}

ApiKeyManager::Lease::~Lease() {
    if (owner_ == nullptr) {
        return;
    }
    std::unique_lock lock(owner_->mu_);
    auto it = owner_->keys_.find(key_);
    if (it != owner_->keys_.end()) {
        it->second->in_flight -= std::min(tokens_, it->second->in_flight);
    }
}

ApiKeyManager::AcquireResult ApiKeyManager::try_acquire(const std::string& key,
                                                        std::uint64_t tokens) {
    AcquireResult result;
    std::unique_lock lock(mu_);
    auto it = keys_.find(key);
    if (it == keys_.end()) {
        result.error = "unknown key";
        return result;
    }
    KeyState& state = *it->second;
    if (state.record.revoked) {
        result.error = "key revoked";
        return result;
    }
    if (tokens > state.record.pool_tokens) {
        result.too_large = true;
        result.error = "request needs " + std::to_string(tokens) +
                       " tokens (prompt + max_tokens); key pool is " +
                       std::to_string(state.record.pool_tokens);
        return result;
    }
    if (state.in_flight + tokens > state.record.pool_tokens) {
        result.error = "key pool exhausted: in-flight " +
                       std::to_string(state.in_flight) + " + request " +
                       std::to_string(tokens) + " > pool " +
                       std::to_string(state.record.pool_tokens);
        return result;
    }
    state.in_flight += tokens;
    result.lease.emplace(this, key, tokens);
    return result;
}

void ApiKeyManager::insert(ApiKeyRecord rec) {
    std::unique_lock lock(mu_);
    auto state = std::make_shared<KeyState>(KeyState{std::move(rec), 0});
    std::string key = state->record.key;
    keys_[std::move(key)] = std::move(state);
    persist_locked(lock);
}

ApiKeyRecord ApiKeyManager::create(const std::string& user,
                                   std::uint64_t pool_tokens,
                                   std::uint64_t max_context) {
    ApiKeyRecord rec;
    rec.key         = generate_key();
    rec.user        = user;
    rec.pool_tokens = pool_tokens;
    rec.max_context = max_context;
    rec.created_at  = now_unix();
    {
        std::unique_lock lock(mu_);
        keys_[rec.key] = std::make_shared<KeyState>(KeyState{rec, 0});
        persist_locked(lock);
    }
    return rec;
}

bool ApiKeyManager::revoke(const std::string& key) {
    std::unique_lock lock(mu_);
    auto it = keys_.find(key);
    if (it == keys_.end() || it->second->record.revoked) {
        return false;
    }
    it->second->record.revoked = true;
    persist_locked(lock);
    return true;
}

std::vector<ApiKeyManager::KeyUsage> ApiKeyManager::list() const {
    std::shared_lock lock(mu_);
    std::vector<KeyUsage> out;
    out.reserve(keys_.size());
    for (const auto& [k, state] : keys_) {
        out.push_back(KeyUsage{state->record, state->in_flight});
    }
    std::sort(out.begin(), out.end(),
              [](const KeyUsage& a, const KeyUsage& b) { return a.record.user < b.record.user; });
    return out;
}

void ApiKeyManager::persist_locked(
    const std::unique_lock<std::shared_mutex>& ) {
    if (config_.keys_file.empty()) {
        return;
    }
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& [k, state] : keys_) {
        arr.push_back(record_to_json(state->record));
    }
    const std::string tmp = config_.keys_file + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        f << arr.dump(2) << "\n";
    }
    std::rename(tmp.c_str(), config_.keys_file.c_str());
}

}

std::string extract_api_key(const httplib::Request& req) {
    auto trim = [](std::string s) {
        while (!s.empty() && s.front() == ' ') { s.erase(s.begin()); }
        while (!s.empty() && s.back() == ' ') { s.pop_back(); }
        return s;
    };
    if (req.has_header("x-api-key")) {
        std::string k = trim(req.get_header_value("x-api-key"));
        if (!k.empty()) {
            return k;
        }
    }
    if (req.has_header("authorization")) {
        std::string a = trim(req.get_header_value("authorization"));
        const std::string prefix = "Bearer ";
        if (a.rfind(prefix, 0) == 0) {
            return trim(a.substr(prefix.size()));
        }
    }
    return {};
}

std::string api_key_id(const std::string& key) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    static const char* kHex = "0123456789abcdef";
    std::string out(12, '0');
    for (int i = 0; i < 12; ++i) {
        out[11 - i] = kHex[(h >> (4 * i)) & 0xF];
    }
    return out;
}
