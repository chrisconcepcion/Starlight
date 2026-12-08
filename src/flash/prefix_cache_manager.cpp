#include "starlight/flash/prefix_cache_manager.h"

#include <algorithm>

namespace starlight::flash {

FlashPrefixCacheManager::FlashPrefixCacheManager(uint32_t max_context_tokens, uint32_t block_size)
    : max_context_tokens_(max_context_tokens),
      block_size_(block_size) {
    root_ = std::make_shared<PrefixNode>();
    root_->token_id = -1;
}

uint64_t FlashPrefixCacheManager::compute_block_hash(const int32_t* tokens, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(tokens[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::pair<size_t, std::vector<std::shared_ptr<PrefixBlock>>> FlashPrefixCacheManager::match_prefix(const std::vector<int32_t>& tokens) {
    std::vector<std::shared_ptr<PrefixBlock>> matched_blocks;
    size_t matched_tokens = 0;

    auto curr = root_;
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto it = curr->children.find(tokens[i]);
        if (it == curr->children.end()) {
            break;
        }
        curr = it->second;
        if (curr->block != nullptr) {
            matched_blocks.push_back(curr->block);
            matched_tokens += curr->block->num_tokens;
        }
    }

    return {matched_tokens, matched_blocks};
}

void FlashPrefixCacheManager::evict_if_needed(size_t needed_tokens) {
    while (cached_tokens_ + needed_tokens > max_context_tokens_ && !active_blocks_.empty()) {
        auto lru_it = active_blocks_.end();
        uint64_t oldest_seq = UINT64_MAX;

        for (auto it = active_blocks_.begin(); it != active_blocks_.end(); ++it) {
            if ((*it)->ref_count == 0 && (*it)->last_used_seq < oldest_seq) {
                oldest_seq = (*it)->last_used_seq;
                lru_it = it;
            }
        }

        if (lru_it == active_blocks_.end()) {
            break;
        }

        cached_tokens_ -= (*lru_it)->num_tokens;
        active_blocks_.erase(lru_it);
    }
}

void FlashPrefixCacheManager::insert_tokens(const std::vector<int32_t>& tokens, uint64_t current_seq) {
    if (tokens.empty()) return;

    evict_if_needed(tokens.size());

    auto curr = root_;
    size_t pos = 0;
    while (pos < tokens.size()) {
        size_t chunk_len = std::min(static_cast<size_t>(block_size_), tokens.size() - pos);
        
        for (size_t i = 0; i < chunk_len; ++i) {
            int32_t tok = tokens[pos + i];
            if (curr->children.find(tok) == curr->children.end()) {
                auto node = std::make_shared<PrefixNode>();
                node->token_id = tok;
                node->parent = curr;
                curr->children[tok] = node;
            }
            curr = curr->children[tok];
        }

        if (curr->block == nullptr) {
            auto blk = std::make_shared<PrefixBlock>();
            blk->block_id = static_cast<uint32_t>(active_blocks_.size());
            blk->num_tokens = static_cast<uint32_t>(chunk_len);
            blk->token_ids.assign(tokens.begin() + pos, tokens.begin() + pos + chunk_len);
            blk->hash = compute_block_hash(&tokens[pos], chunk_len);
            blk->last_used_seq = current_seq;
            curr->block = blk;
            active_blocks_.push_back(blk);
            cached_tokens_ += chunk_len;
        } else {
            curr->block->last_used_seq = current_seq;
        }

        pos += chunk_len;
    }
}

}
