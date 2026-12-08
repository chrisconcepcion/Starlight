#include "starlight/flash/expert_cache_manager.h"

#include <algorithm>

namespace starlight::flash {

DisjointExpertCacheManager::DisjointExpertCacheManager(int n_layers, int n_experts, int primary_slots, int peer_slots, bool enable_disjoint)
    : n_layers_(n_layers),
      n_experts_(n_experts),
      primary_slots_(primary_slots),
      peer_slots_(peer_slots),
      enable_disjoint_(enable_disjoint) {
    
    primary_cache_.resize(primary_slots_);
    for (int i = 0; i < primary_slots_; ++i) {
        primary_cache_[i].slot_id = i;
    }

    if (peer_slots_ > 0) {
        peer_cache_.resize(peer_slots_);
        for (int i = 0; i < peer_slots_; ++i) {
            peer_cache_[i].slot_id = i;
        }
    }

    access_counts_.assign(n_layers_ * n_experts_, 0);
}

ExpertLocation DisjointExpertCacheManager::query_location(int32_t layer, int32_t expert) const {
    ExpertId id{layer, expert};
    if (primary_map_.find(id) != primary_map_.end()) {
        return ExpertLocation::PRIMARY_GPU;
    }
    if (peer_map_.find(id) != peer_map_.end()) {
        return ExpertLocation::PEER_GPU;
    }
    return ExpertLocation::HOST_RAM;
}

void DisjointExpertCacheManager::record_access(int32_t layer, int32_t expert, uint64_t seq_id) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) {
        return;
    }
    ExpertId id{layer, expert};
    size_t idx = static_cast<size_t>(layer) * n_experts_ + expert;
    access_counts_[idx]++;

    auto pit = primary_map_.find(id);
    if (pit != primary_map_.end()) {
        primary_cache_[pit->second].last_accessed_seq = seq_id;
        primary_cache_[pit->second].access_frequency++;
        return;
    }

    auto rit = peer_map_.find(id);
    if (rit != peer_map_.end()) {
        peer_cache_[rit->second].last_accessed_seq = seq_id;
        peer_cache_[rit->second].access_frequency++;
        return;
    }
}

void DisjointExpertCacheManager::adapt_caches(uint64_t seq_id) {
    std::vector<std::pair<ExpertId, uint32_t>> candidates;
    candidates.reserve(n_layers_ * n_experts_);
    
    for (int32_t l = 0; l < n_layers_; ++l) {
        for (int32_t e = 0; e < n_experts_; ++e) {
            uint32_t cnt = access_counts_[l * n_experts_ + e];
            if (cnt > 0) {
                candidates.push_back({{l, e}, cnt});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    size_t cand_idx = 0;
    for (int s = 0; s < primary_slots_ && cand_idx < candidates.size(); ++s, ++cand_idx) {
        ExpertId cand = candidates[cand_idx].first;
        if (primary_cache_[s].current_expert.layer != -1) {
            primary_map_.erase(primary_cache_[s].current_expert);
        }
        primary_cache_[s].current_expert = cand;
        primary_cache_[s].access_frequency = candidates[cand_idx].second;
        primary_cache_[s].last_accessed_seq = seq_id;
        primary_map_[cand] = s;
    }

    for (int s = 0; s < peer_slots_ && cand_idx < candidates.size(); ++s) {
        while (cand_idx < candidates.size()) {
            ExpertId cand = candidates[cand_idx].first;
            cand_idx++;

            if (enable_disjoint_ && primary_map_.find(cand) != primary_map_.end()) {
                continue;
            }

            if (peer_cache_[s].current_expert.layer != -1) {
                peer_map_.erase(peer_cache_[s].current_expert);
            }
            peer_cache_[s].current_expert = cand;
            peer_cache_[s].access_frequency = candidates[cand_idx - 1].second;
            peer_cache_[s].last_accessed_seq = seq_id;
            peer_map_[cand] = s;
            break;
        }
    }
}

}
