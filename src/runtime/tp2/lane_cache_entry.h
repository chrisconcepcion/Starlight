#pragma once

#include "core/tensor.h"
#include "starlight/ops/kvarn_workspace.h"
#include "runtime/tp2/dflash2_window_carry.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline std::uint64_t lane_use_tick() {
    static std::atomic<std::uint64_t> tick{0};
    return tick.fetch_add(1, std::memory_order_relaxed) + 1;
}

struct LaneCacheEntry {
    int cache_slot = 0;
    std::vector<Tensor> gdn_ckpt_conv;
    std::vector<Tensor> gdn_ckpt_rec;
    void*       gdn_ckpt_slab       = nullptr;
    std::size_t gdn_ckpt_slab_bytes = 0;
    std::int64_t gdn_ckpt_token_count = -1;
    bool gdn_ckpt_valid               = false;
    Dflash2WindowCarry d2_window_carry;
    std::vector<int> cached_tokens;
    int cached_t0_token = 0;
    bool cache_valid = false;
    std::uint64_t last_used = 0;
    starlight::ops::KvarnPrefixSnapshot kvarn_prefix_snap;
    bool snap_has_mtp = false;
    std::uint64_t gdn_park_hash         = 0;
    bool          gdn_park_hash_valid   = false;
    std::uint64_t snap_capture_hash       = 0;
    bool          snap_capture_hash_valid = false;
    std::vector<Tensor> mtp_ckpt_k;
    std::vector<Tensor> mtp_ckpt_v;
    std::vector<Tensor> mtp_ckpt_kscale;
    std::vector<Tensor> mtp_ckpt_vscale;
    std::vector<Tensor> mtp_ckpt_kvarn_scales;
    int          mtp_ckpt_kvarn_heads = 0;
    std::size_t  mtp_ckpt_kvarn_chunk = 0;
    std::size_t mtp_ckpt_pgbytes[4] = {0, 0, 0, 0};
    int  mtp_ckpt_cap_pages = 0;
    bool mtp_ckpt_in_arena = false;
    int  mtp_ckpt_pages  = 0;
    int  mtp_ckpt_tokens = 0;
    bool mtp_ckpt_valid  = false;
    Tensor mtp_ckpt_hid;
    int    mtp_ckpt_hid_tokens   = -1;
    bool   mtp_ckpt_hid_valid    = false;
    bool   mtp_ckpt_seed_valid   = false;
};

}
