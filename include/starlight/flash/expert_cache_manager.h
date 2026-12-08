#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>

namespace starlight::flash {

struct ExpertId {
    int32_t layer;
    int32_t expert;

    bool operator==(const ExpertId& o) const {
        return layer == o.layer && expert == o.expert;
    }
};

struct ExpertIdHash {
    std::size_t operator()(const ExpertId& id) const {
        return (static_cast<std::size_t>(id.layer) << 16) ^ static_cast<std::size_t>(id.expert);
    }
};

enum class ExpertLocation {
    HOST_RAM,
    PRIMARY_GPU,
    PEER_GPU,
    SSD_STORAGE
};

struct ExpertCacheSlot {
    int32_t slot_id;
    ExpertId current_expert{-1, -1};
    uint64_t last_accessed_seq = 0;
    uint32_t access_frequency = 0;
    bool is_locked = false;
};

class DisjointExpertCacheManager {
public:
    DisjointExpertCacheManager(int n_layers, int n_experts, int primary_slots, int peer_slots, bool enable_disjoint = true);
    ~DisjointExpertCacheManager() = default;

    ExpertLocation query_location(int32_t layer, int32_t expert) const;

    void record_access(int32_t layer, int32_t expert, uint64_t seq_id);

    void adapt_caches(uint64_t seq_id);

    int primary_capacity() const { return primary_slots_; }
    int peer_capacity() const { return peer_slots_; }
    bool is_disjoint_enabled() const { return enable_disjoint_; }

    size_t primary_resident_count() const { return primary_map_.size(); }
    size_t peer_resident_count() const { return peer_map_.size(); }

private:
    int n_layers_;
    int n_experts_;
    int primary_slots_;
    int peer_slots_;
    bool enable_disjoint_;

    std::vector<ExpertCacheSlot> primary_cache_;
    std::vector<ExpertCacheSlot> peer_cache_;

    std::unordered_map<ExpertId, int32_t, ExpertIdHash> primary_map_;
    std::unordered_map<ExpertId, int32_t, ExpertIdHash> peer_map_;

    std::vector<uint32_t> access_counts_;
};

}
