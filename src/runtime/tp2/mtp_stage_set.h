#pragma once

#include "core/arena.h"
#include "core/dtype.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "runtime/tp2/tp2_staging_recipe.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

inline constexpr int kMtpCkptWinCols = 64;

struct MtpStageSet {
    Tensor ph_plane;
    Tensor win_buf;
    Tensor pass_ids;
    Tensor pass_pos;
    Tensor last_mh;
};

template <class Arena>
[[nodiscard]] MtpStageSet alloc_mtp_stage_set(Arena& arena, std::uint32_t chunk) {
    const int cols = kMtpCkptWinCols + static_cast<int>(chunk);
    MtpStageSet s;
    s.ph_plane = arena.alloc(DType::BF16, {5120, cols});
    s.win_buf  = arena.alloc(DType::BF16, {5120, kMtpCkptWinCols});
    s.pass_ids = arena.alloc(DType::I32, {cols});
    s.pass_pos = arena.alloc(DType::I32, {cols});
    s.last_mh  = arena.alloc(DType::BF16, {5120, 1});
    return s;
}

[[nodiscard]] inline std::size_t mtp_stage_set_bytes(std::uint32_t chunk) {
    WorkspaceLayoutBuilder dry;
    (void)alloc_mtp_stage_set(dry, chunk);
    return dry.peak_bytes(256);
}

struct MtpPassPiece {
    int off;
    int len;
};

[[nodiscard]] inline std::vector<MtpPassPiece> plan_mtp_pass_pieces(int n, int chunk_limit) {
    std::vector<MtpPassPiece> out;
    if (n <= 0) { return out; }
    const int step = chunk_limit >= 64 ? (chunk_limit / 64) * 64 : 64;
    if (n <= chunk_limit) {
        out.push_back({0, n});
        return out;
    }
    for (int off = 0; off < n; off += step) {
        out.push_back({off, n - off < step ? n - off : step});
    }
    return out;
}

[[nodiscard]] inline bool mtp_stage_set_fits(std::size_t need, std::size_t used,
                                             std::size_t capacity) noexcept {
    constexpr std::size_t kPad = 255;
    return used <= capacity && need + kPad <= capacity - used;
}

[[nodiscard]] constexpr int tp2_longest_prompt_tokens(int max_context, int kv_capacity, int pool_chat_tokens = 0) noexcept {
    int m = max_context > kv_capacity ? max_context : kv_capacity;
    m     = m > pool_chat_tokens ? m : pool_chat_tokens;
    return m > 1 ? m : 1;
}

struct Tp2StagingShape {
    int lanes = 1;
    int vocab_shard_rows = 0;
    int verify_width = 4;
    int prefill_chunk = 512;
    int max_context = 0;
    int world = 2;
    bool batched_mtp = false;
    bool batched_dflash = false;
    int verify_capacity = 0;
    bool vision = false;
    int boot_k_buf = 0;
    std::size_t selector_workspace_bytes = 0;
};

[[nodiscard]] inline std::size_t tp2_staging_arena_bytes(const Tp2StagingShape& s) {
    constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    constexpr std::size_t kBase = 48ULL * kMiB;
    constexpr std::size_t kFixed = 3ULL * kMiB;
    constexpr std::size_t kRestPerLane = 2ULL * kMiB;
    constexpr std::size_t kPromptBytesPerToken = 8ULL;
    if (s.batched_dflash && s.lanes > 0 && s.vocab_shard_rows > 0 && s.verify_width > 1 && s.world > 0) {
        const Tp2StageProfile p{.lanes=s.lanes, .rows=s.vocab_shard_rows,
            .proposal_rows=s.vocab_shard_rows, .k=s.verify_width-1,
            .k_buf=s.boot_k_buf > 0 ? s.boot_k_buf : s.verify_width-1,
            .width=s.verify_width, .capacity_width=std::max(s.verify_width,s.verify_capacity),
            .world=s.world, .vision=s.vision,
            .selector_workspace_bytes=s.selector_workspace_bytes};
        return std::max(kBase, tp2_dflash_staging_demand_bytes(p));
    }
    if (!s.batched_mtp || s.lanes <= 0 || s.vocab_shard_rows <= 0 || s.verify_width <= 0 || s.prefill_chunk <= 0 || s.world <= 0) {
        return kBase;
    }
    const std::size_t plane  = 2ULL * 5120ULL * static_cast<std::size_t>(s.prefill_chunk);
    const std::size_t verify = 2ULL * static_cast<std::size_t>(s.vocab_shard_rows) * static_cast<std::size_t>(s.verify_width) *
                               (1ULL + 2ULL * static_cast<std::size_t>(s.world));
    const std::size_t prompt = kPromptBytesPerToken * static_cast<std::size_t>(s.max_context > 0 ? s.max_context : 0);
    const std::size_t need   = kFixed + static_cast<std::size_t>(s.lanes) * (plane + verify + prompt + kRestPerLane);
    const std::size_t rounded = (need + kMiB - 1) / kMiB * kMiB;
    return rounded > kBase ? rounded : kBase;
}

}
