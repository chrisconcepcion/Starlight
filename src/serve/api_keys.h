#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace httplib {
struct Request;
}

namespace starlight::serve {

[[nodiscard]] std::string generate_api_key_secret();

struct ApiKeyRecord {
    std::string key;
    std::string user;
    std::uint64_t pool_tokens = 0;
    std::uint64_t max_context = 0;
    std::int64_t created_at   = 0;
    bool revoked              = false;
};

class ApiKeyManager {
  public:
    struct Config {
        std::string keys_file;
        std::string admin_key;
        bool enabled           = false;
    };

    explicit ApiKeyManager(Config config);

    [[nodiscard]] bool enabled() const noexcept { return config_.enabled; }
    [[nodiscard]] const std::string& admin_key() const noexcept { return config_.admin_key; }

    enum class Auth { Ok, Unauthorized, Revoked };
    [[nodiscard]] Auth authenticate(const std::string& presented,
                                    ApiKeyRecord& out) const;

    class Lease {
      public:
        Lease() noexcept = default;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&&)      = delete;
        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease();
        [[nodiscard]] explicit operator bool() const noexcept { return owner_ != nullptr; }

      public:
        Lease(class ApiKeyManager* owner, const std::string& key,
              std::uint64_t tokens) noexcept;

      private:
        ApiKeyManager* owner_ = nullptr;
        std::string key_;
        std::uint64_t tokens_ = 0;
    };

    struct AcquireResult {
        std::optional<Lease> lease;
        std::string error;
        bool too_large = false;
    };

    [[nodiscard]] AcquireResult try_acquire(const std::string& key,
                                            std::uint64_t tokens);

    void insert(ApiKeyRecord rec);

    [[nodiscard]] ApiKeyRecord create(const std::string& user,
                                      std::uint64_t pool_tokens,
                                      std::uint64_t max_context);
    bool revoke(const std::string& key);

    struct KeyUsage {
        ApiKeyRecord record;
        std::uint64_t in_flight_tokens = 0;
    };
    [[nodiscard]] std::vector<KeyUsage> list() const;

  private:
    struct KeyState {
        ApiKeyRecord record;
        std::uint64_t in_flight = 0;
    };
    void persist_locked(const std::unique_lock<std::shared_mutex>& proof);
    [[nodiscard]] std::shared_ptr<KeyState> find_locked(const std::string& key) const;

    Config config_;
    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<KeyState>> keys_;
};

}

[[nodiscard]] std::string extract_api_key(const httplib::Request& req);


[[nodiscard]] std::string api_key_id(const std::string& key);
