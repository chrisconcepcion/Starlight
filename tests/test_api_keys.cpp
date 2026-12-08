#include "serve/api_keys.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace starlight::serve;

int failures = 0;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    failures += 1;
    return 1;
}

template <typename F>
bool throws_invalid_argument(F&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

std::string read_all(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    std::string text;
    if (input) {
        std::vector<char> buffer((std::istreambuf_iterator<char>(input)),
                                 std::istreambuf_iterator<char>());
        text.assign(buffer.begin(), buffer.end());
    }
    return text;
}

std::unique_ptr<ApiKeyManager> make_manager(const std::string& keys_file = std::string()) {
    const std::string path =
        keys_file.empty() ? "/tmp/starlight_api_keys_test_scratch.json" : keys_file;
    ApiKeyManager::Config config{path, std::string("admin-test-key"), true};
    return std::make_unique<ApiKeyManager>(std::move(config));
}

int test_secret_format() {
    auto mgr   = make_manager();
    const ApiKeyRecord a = mgr->create("alice", 1000, 0);
    const ApiKeyRecord b = mgr->create("bob", 1000, 0);
    const std::string prefix = "starlight_";
    failures += check(a.key.size() == prefix.size() + 64, "secret is 'starlight_' + 64 hex");
    failures += check(a.key.substr(0, prefix.size()) == prefix, "secret prefix");
    const bool hex_ok =
        std::all_of(a.key.begin() + prefix.size(), a.key.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
    failures += check(hex_ok, "secret body is lowercase hex");
    failures += check(a.key != b.key, "secrets are unique");
    failures += check(api_key_id(a.key).size() == 12, "derived id is 12 hex chars");
    failures += check(api_key_id(a.key) == api_key_id(a.key), "derived id is stable");
    failures += check(api_key_id(a.key) != api_key_id(b.key), "distinct keys -> distinct ids");
    return 0;
}

int test_create_authenticate_reject() {
    auto mgr = make_manager();
    const ApiKeyRecord created = mgr->create("alice", 1000, 0);
    failures += check(created.user == "alice", "record carries the user/name");

    ApiKeyRecord out;
    failures += check(mgr->authenticate(created.key, out) == ApiKeyManager::Auth::Ok,
                      "issued key authenticates");
    failures += check(out.user == "alice", "authenticate returns the record");
    failures += check(mgr->authenticate("starlight_" + std::string(64, '0'), out) != ApiKeyManager::Auth::Ok,
                      "wrong key rejected");
    failures += check(mgr->authenticate("", out) != ApiKeyManager::Auth::Ok, "empty key rejected");
    failures += check(mgr->authenticate(created.key.substr(0, 20), out) != ApiKeyManager::Auth::Ok,
                      "prefix of a key is not the key");

    const ApiKeyRecord second = mgr->create("alice", 1000, 0);
    failures += check(mgr->authenticate(second.key, out) == ApiKeyManager::Auth::Ok,
                      "second key for the same user label works");
    return 0;
}

int test_insert_then_authenticate() {
    auto mgr = make_manager();
    ApiKeyRecord root;
    root.key         = "master_key_secret_xyz";
    root.user        = "root";
    root.pool_tokens = ~0ULL / 2;
    mgr->insert(root);
    ApiKeyRecord out;
    failures += check(mgr->authenticate("master_key_secret_xyz", out) ==
                          ApiKeyManager::Auth::Ok,
                      "inserted key authenticates (find hits the real key)");
    failures += check(out.user == "root", "inserted record round-trips");
    failures += check(mgr->authenticate("", out) != ApiKeyManager::Auth::Ok,
                      "the empty key is NOT a valid credential");
    return 0;
}

int test_revoke_tombstone() {
    auto mgr = make_manager();
    const ApiKeyRecord created = mgr->create("bob", 1000, 0);
    const std::string secret = created.key;
    failures += check(mgr->revoke(secret), "revoke of a live key succeeds");
    ApiKeyRecord out;
    failures += check(mgr->authenticate(secret, out) == ApiKeyManager::Auth::Revoked,
                      "revoked key authenticates as Revoked (not Unauthorized)");
    failures += check(!mgr->revoke(secret), "re-revoke reports not-revoked (no revival path)");
    failures += check(!mgr->revoke("starlight_" + std::string(64, 'f')),
                      "revoke of unknown key reports failure");
    bool kept = false;
    bool history = false;
    for (const auto& usage : mgr->list()) {
        if (usage.record.key == secret) {
            kept = usage.record.revoked;
            history = usage.record.user == "bob";
        }
    }
    failures += check(kept, "revocation is a tombstone (record kept)");
    failures += check(history, "tombstone preserves history (authenticate(Revoked) writes no out)");
    return 0;
}

int test_pool_accounting() {
    auto mgr = make_manager();
    const ApiKeyRecord carol = mgr->create("carol", 100, 0);
    auto first = mgr->try_acquire(carol.key, 60);
    failures += check(first.lease.has_value(), "acquire within pool succeeds");
    auto second = mgr->try_acquire(carol.key, 60);
    failures += check(!second.lease.has_value(), "acquire past in-flight pool refuses");
    failures += check(!second.too_large, "refusal is transient (in-flight), not too_large");
    auto oversized = mgr->try_acquire(carol.key, 200);
    failures += check(!oversized.lease.has_value() && oversized.too_large,
                      "request larger than the whole pool is too_large");
    { auto mid = mgr->try_acquire(carol.key, 40);
      failures += check(mid.lease.has_value(), "remaining pool acquires"); }
    first.lease.reset();
    auto again = mgr->try_acquire(carol.key, 60);
    failures += check(again.lease.has_value(), "release frees pool for the next request");

    auto unknown = mgr->try_acquire("starlight_" + std::string(64, 'e'), 1);
    failures += check(!unknown.lease.has_value() && unknown.error == "unknown key",
                      "unknown key refused");
    auto zero_pool = mgr->create("zero", 0, 0);
    auto nothing = mgr->try_acquire(zero_pool.key, 1);
    failures += check(!nothing.lease.has_value() && nothing.too_large,
                      "zero pool admits nothing (dashboard default is unbounded)");
    return 0;
}

int test_persistence_roundtrip() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "starlight_api_keys_test";
    const std::string path = (dir / "keys.json").string();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    std::string alice_key, bob_key;
    {
        auto mgr = make_manager(path);
        failures += check(mgr->list().empty(), "missing file loads empty (not an error)");
        alice_key = mgr->create("alice", 500, 4096).key;
        bob_key   = mgr->create("bob", 500, 0).key;
        mgr->revoke(bob_key);
        failures += check(std::filesystem::exists(path), "file written on first issuance");
        const std::string on_disk = read_all(path);
        failures += check(on_disk.find(alice_key) != std::string::npos,
                          "key persisted (plaintext, manager contract)");
        failures += check(on_disk.find("alice") != std::string::npos,
                          "user label persisted");
    }

    {
        auto mgr = make_manager(path);
        failures += check(mgr->list().size() == 2, "reload sees both records");
        ApiKeyRecord out;
        failures += check(mgr->authenticate(alice_key, out) == ApiKeyManager::Auth::Ok,
                          "reloaded key authenticates");
        failures += check(out.max_context == 4096, "per-key max_context round-trips");
        bool saw_alice = false;
        bool saw_bob_revoked = false;
        for (const auto& usage : mgr->list()) {
            if (usage.record.user == "alice") { saw_alice = usage.record.pool_tokens == 500; }
            if (usage.record.user == "bob") { saw_bob_revoked = usage.record.revoked; }
        }
        failures += check(saw_alice, "pool_tokens round-trips");
        failures += check(saw_bob_revoked, "revoked flag round-trips");
    }

    std::filesystem::remove_all(dir);
    return 0;
}

int test_corrupt_file_fails_loud() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "starlight_api_keys_corrupt";
    const std::string path = (dir / "keys.json").string();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const std::vector<std::string> bad = {
        "{not json",
    };
    const std::vector<std::string> lenient = {
        "[]",
        "{\"object\": \"not an array\"}",
    };
    for (const std::string& text : lenient) {
        { std::ofstream output(path, std::ios::binary);
          output << text; }
        bool threw = false;
        try {
            (void)make_manager(path);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        failures += check(!threw, "parseable file loads (lenient): " + text.substr(0, 30));
    }
    for (const std::string& text : bad) {
        { std::ofstream output(path, std::ios::binary);
          output << text; }
        bool threw = false;
        try {
            (void)make_manager(path);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        failures += check(threw, "corrupt store fails loud: " + text.substr(0, 40));
    }
    std::filesystem::remove_all(dir);
    return 0;
}

int test_admin_key_generation() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "starlight_api_keys_admgen";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    ApiKeyManager::Config config{(dir / "keys.json").string(), std::string(), true};
    ApiKeyManager mgr(std::move(config));
    failures += check(!mgr.admin_key().empty(), "admin key generated when unset");
    failures += check(mgr.admin_key().rfind("starlight_", 0) == 0,
                      "generated admin key carries the operator format");
    ApiKeyRecord out;
    failures += check(mgr.authenticate(mgr.admin_key(), out) != ApiKeyManager::Auth::Ok,
                      "admin credential is not a user key (separate namespace)");
    std::filesystem::remove_all(dir);
    return 0;
}

int test_concurrent_leases() {
    auto mgr = make_manager();
    const ApiKeyRecord dave = mgr->create("dave", 4000, 0);
    constexpr int threads = 4;
    constexpr int per_thread = 500;
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&mgr, key = dave.key] {
            for (int i = 0; i < per_thread; ++i) {
                auto acquired = mgr->try_acquire(key, 1);
                if (!acquired.lease.has_value()) {
                    std::cerr << "FAIL: concurrent acquire within pool refused\n";
                    failures += 1;
                    return;
                }
            }
        });
    }
    for (auto& worker : workers) { worker.join(); }
    const auto usage = mgr->list().front();
    failures += check(usage.in_flight_tokens == 0,
                      "concurrent leases release cleanly (no tokens leaked)");
    return 0;
}

int test_extract_api_key() {
    httplib::Request req;
    failures += check(extract_api_key(req).empty(), "no headers -> empty");

    httplib::Request bearer;
    bearer.set_header("Authorization", "Bearer secret_one");
    failures += check(extract_api_key(bearer) == "secret_one", "Bearer form extracted");

    httplib::Request lower;
    lower.set_header("Authorization", "bearer secret_one");
    failures += check(extract_api_key(lower).empty(), "lowercase scheme rejected");

    httplib::Request nospace;
    nospace.set_header("Authorization", "Bearersecret_one");
    failures += check(extract_api_key(nospace).empty(), "'Bearer' without space rejected");

    httplib::Request both;
    both.set_header("Authorization", "Bearer secret_one");
    both.set_header("x-api-key", "secret_two");
    failures += check(extract_api_key(both) == "secret_two", "x-api-key wins (unambiguous)");

    httplib::Request xonly;
    xonly.set_header("x-api-key", "secret_two");
    failures += check(extract_api_key(xonly) == "secret_two", "x-api-key alone extracted");

    httplib::Request empty_x;
    empty_x.set_header("x-api-key", "");
    empty_x.set_header("Authorization", "Bearer secret_one");
    failures += check(extract_api_key(empty_x) == "secret_one",
                      "empty x-api-key falls through to Bearer");
    return 0;
}

}

int main() {
    test_secret_format();
    test_create_authenticate_reject();
    test_insert_then_authenticate();
    test_revoke_tombstone();
    test_pool_accounting();
    test_persistence_roundtrip();
    test_corrupt_file_fails_loud();
    test_admin_key_generation();
    test_concurrent_leases();
    test_extract_api_key();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures;
}
