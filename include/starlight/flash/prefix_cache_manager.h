#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <memory>

namespace starlight::flash {

struct PrefixBlock {
    uint32_t block_id;
    std::vector<int32_t> token_ids;
    uint64_t hash = 0;
    
    uint64_t kv_offset_bytes = 0;
    uint32_t num_tokens = 0;
    
    uint64_t last_used_seq = 0;
    uint32_t ref_count = 0;
};

struct PrefixNode {
    int32_t token_id;
    std::weak_ptr<PrefixNode> parent;
    std::unordered_map<int32_t, std::shared_ptr<PrefixNode>> children;
    std::shared_ptr<PrefixBlock> block;
};

class FlashPrefixCacheManager {
public:
    FlashPrefixCacheManager(uint32_t max_context_tokens, uint32_t block_size = 64);
    ~FlashPrefixCacheManager() = default;

    std::pair<size_t, std::vector<std::shared_ptr<PrefixBlock>>> match_prefix(const std::vector<int32_t>& tokens);

    void insert_tokens(const std::vector<int32_t>& tokens, uint64_t current_seq);

    void evict_if_needed(size_t needed_tokens);

    size_t total_cached_tokens() const { return cached_tokens_; }
    size_t max_capacity_tokens() const { return max_context_tokens_; }

private:
    uint32_t max_context_tokens_;
    uint32_t block_size_;
    size_t cached_tokens_ = 0;

    std::shared_ptr<PrefixNode> root_;
    std::vector<std::shared_ptr<PrefixBlock>> active_blocks_;

    uint64_t compute_block_hash(const int32_t* tokens, size_t count);
};

}
