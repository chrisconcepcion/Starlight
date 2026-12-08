#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace starlight::flash_next {

struct VictimL2 {
    static constexpr std::uint32_t kFree = 0xffffffffu;
    static constexpr std::uint32_t kRetired = 0xfffffffdu;

    int n = 0;
    int head = -1;
    int tail = -1;
    std::vector<std::uint32_t> key;
    std::vector<int> prev;
    std::vector<int> next;
    std::vector<std::uint8_t> retired;
    std::vector<std::uint8_t> held;
    std::vector<std::uint64_t> epoch;
    std::vector<int> free_list;
    std::unordered_map<std::uint32_t, int> where;

    void init(int count) {
        n = count;
        head = tail = -1;
        key.assign(static_cast<std::size_t>(count), kRetired);
        prev.assign(static_cast<std::size_t>(count), -1);
        next.assign(static_cast<std::size_t>(count), -1);
        retired.assign(static_cast<std::size_t>(count), 1);
        held.assign(static_cast<std::size_t>(count), 0);
        epoch.assign(static_cast<std::size_t>(count), 0ULL);
        free_list.clear();
        where.clear();
        where.reserve(static_cast<std::size_t>(count) * 2);
    }

    void unlink(int s) {
        const int p = prev[static_cast<std::size_t>(s)];
        const int nx = next[static_cast<std::size_t>(s)];
        if (p >= 0) next[static_cast<std::size_t>(p)] = nx;
        else head = nx;
        if (nx >= 0) prev[static_cast<std::size_t>(nx)] = p;
        else tail = p;
        prev[static_cast<std::size_t>(s)] = -1;
        next[static_cast<std::size_t>(s)] = -1;
    }

    void push_front(int s) {
        prev[static_cast<std::size_t>(s)] = -1;
        next[static_cast<std::size_t>(s)] = head;
        if (head >= 0) prev[static_cast<std::size_t>(head)] = s;
        head = s;
        if (tail < 0) tail = s;
    }

    void touch(int s) {
        if (head == s) return;
        unlink(s);
        push_front(s);
    }

    void activate(int s) {
        if (s < 0 || s >= n || !retired[static_cast<std::size_t>(s)]) return;
        retired[static_cast<std::size_t>(s)] = 0;
        held[static_cast<std::size_t>(s)] = 0;
        epoch[static_cast<std::size_t>(s)] = 0ULL;
        key[static_cast<std::size_t>(s)] = kFree;
        prev[static_cast<std::size_t>(s)] = next[static_cast<std::size_t>(s)] = -1;
        free_list.push_back(s);
    }

    bool retire(int s) {
        if (s < 0 || s >= n || retired[static_cast<std::size_t>(s)]) return false;
        const std::uint32_t k = key[static_cast<std::size_t>(s)];
        bool live = false;
        if (k < kRetired) {
            live = true;
            where.erase(k);
            unlink(s);
        } else if (!held[static_cast<std::size_t>(s)]) {
            free_list.erase(std::remove(free_list.begin(), free_list.end(), s), free_list.end());
        }
        key[static_cast<std::size_t>(s)] = kRetired;
        retired[static_cast<std::size_t>(s)] = 1;
        held[static_cast<std::size_t>(s)] = 0;
        epoch[static_cast<std::size_t>(s)] = 0ULL;
        return live;
    }

    void flush() {
        head = tail = -1;
        where.clear();
        free_list.clear();
        for (int s = 0; s < n; ++s) {
            prev[static_cast<std::size_t>(s)] = next[static_cast<std::size_t>(s)] = -1;
            held[static_cast<std::size_t>(s)] = 0;
            epoch[static_cast<std::size_t>(s)] = 0ULL;
            if (!retired[static_cast<std::size_t>(s)]) {
                key[static_cast<std::size_t>(s)] = kFree;
                free_list.push_back(s);
            } else {
                key[static_cast<std::size_t>(s)] = kRetired;
            }
        }
    }

    int claim_hit(std::uint32_t k) {
        auto it = where.find(k);
        if (it == where.end()) return -1;
        const int s = it->second;
        if (retired[static_cast<std::size_t>(s)] || held[static_cast<std::size_t>(s)]) return -1;
        where.erase(it);
        unlink(s);
        key[static_cast<std::size_t>(s)] = kFree;
        held[static_cast<std::size_t>(s)] = 1;
        return s;
    }

    void release_hit(int s) {
        if (s < 0 || s >= n) return;
        held[static_cast<std::size_t>(s)] = 0;
        if (retired[static_cast<std::size_t>(s)]) return;
        key[static_cast<std::size_t>(s)] = kFree;
        prev[static_cast<std::size_t>(s)] = next[static_cast<std::size_t>(s)] = -1;
        free_list.push_back(s);
    }

    int use_hit(std::uint32_t k, std::uint64_t call = 0) {
        auto it = where.find(k);
        if (it == where.end()) return -1;
        const int s = it->second;
        if (retired[static_cast<std::size_t>(s)]) return -1;
        touch(s);
        held[static_cast<std::size_t>(s)] = 1;
        if (call > epoch[static_cast<std::size_t>(s)]) epoch[static_cast<std::size_t>(s)] = call;
        return s;
    }

    void release_use(int s) {
        if (s < 0 || s >= n) return;
        held[static_cast<std::size_t>(s)] = 0;
    }

    int alloc_save(std::uint32_t k, std::uint64_t call = 0, std::uint64_t min_age = 0) {
        auto it = where.find(k);
        if (it != where.end()) {
            const int s = it->second;
            touch(s);
            if (call > epoch[static_cast<std::size_t>(s)]) epoch[static_cast<std::size_t>(s)] = call;
            return -1;
        }
        int s = -1;
        while (!free_list.empty()) {
            const int cand = free_list.back();
            free_list.pop_back();
            if (!retired[static_cast<std::size_t>(cand)] && !held[static_cast<std::size_t>(cand)]) {
                s = cand;
                break;
            }
        }
        if (s < 0) {
            for (int cand = tail; cand >= 0; cand = prev[static_cast<std::size_t>(cand)]) {
                const bool age_ok = (min_age == 0ULL) || (call >= epoch[static_cast<std::size_t>(cand)] + min_age);
                if (!retired[static_cast<std::size_t>(cand)] && !held[static_cast<std::size_t>(cand)] && age_ok) {
                    s = cand;
                    break;
                }
            }
            if (s < 0) return -1;
            where.erase(key[static_cast<std::size_t>(s)]);
            unlink(s);
        }
        key[static_cast<std::size_t>(s)] = k;
        where[k] = s;
        epoch[static_cast<std::size_t>(s)] = call;
        push_front(s);
        return s;
    }
};

inline constexpr bool kv_slots_default_enabled(bool kv_is_q4, int , bool ) noexcept {
    return kv_is_q4;
}

inline bool kv_slots_enabled(bool kv_is_q4, int num_lanes, bool car_on, const char* env_kv_slots) noexcept {
    if (env_kv_slots != nullptr && env_kv_slots[0] != '\0') {
        return env_kv_slots[0] != '0';
    }
    return kv_slots_default_enabled(kv_is_q4, num_lanes, car_on);
}

inline bool kv_slots_should_retire_for_concurrent(bool car_on,
                                                  int active_lanes,
                                                  const char* env_kv_slots) noexcept {
    if (env_kv_slots != nullptr && env_kv_slots[0] != '\0' && env_kv_slots[0] != '0') {
        return false;
    }
    return car_on && active_lanes > 1;
}

inline bool kv_slots_should_rearm_after_idle(bool car_on,
                                             int active_lanes,
                                             double single_elapsed_s,
                                             double cooldown_s,
                                             const char* env_kv_slots) noexcept {
    if (env_kv_slots != nullptr && env_kv_slots[0] == '0') {
        return false;
    }
    return car_on && active_lanes <= 1 && single_elapsed_s >= std::max(0.0, cooldown_s);
}

inline constexpr bool idle_lane_should_evict(bool busy,
                                             bool ever_finished,
                                             std::uint32_t retained_tokens,
                                             double idle_elapsed_s,
                                             int ttl_s) noexcept {
    return ttl_s > 0 && !busy && ever_finished && retained_tokens > 0U && idle_elapsed_s >= static_cast<double>(ttl_s);
}

inline double kv_rearm_cooldown_seconds(const char* env_cooldown) noexcept {
    if (env_cooldown != nullptr && env_cooldown[0] != '\0') {
        const double v = std::atof(env_cooldown);
        return v >= 0.0 ? v : 0.0;
    }
    return 30.0;
}

}
