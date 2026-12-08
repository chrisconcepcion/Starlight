#pragma once

#include "core/host_kv_arena.h"

#include "core/tensor.h"
#include "runtime/tp2/dflash2_window_carry.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

struct HostKVParkedSlotImage {
    HostKVArena::HostKVPageRunAllocation allocation;
    std::size_t bytes = 0;

    std::vector<int> ledger;
    int t0_token                = 0;
    std::int64_t gdn_token_count = -1;
    std::int32_t committed_pages = 0;
    std::int32_t mtp_committed_pages = 0;
    std::vector<std::int32_t> text_committed;
    std::vector<std::int32_t> text_tails;
    std::vector<std::int32_t> text_pages;
    std::int32_t mtp_tail = 0;
    std::int32_t mtp_page = -1;
    bool snap_valid             = false;
    std::int32_t snap_token_count = 0;
    std::vector<std::int32_t> snap_text_tails;
    std::vector<std::int32_t> snap_text_pages;
    std::int32_t snap_mtp_tail  = 0;
    std::int32_t snap_mtp_page  = -1;
    std::int32_t snap_d0        = 0;
    bool mtp_ckpt_present                = false;
    std::int32_t mtp_ckpt_pages          = 0;
    std::int32_t mtp_ckpt_tokens         = 0;
    std::size_t mtp_ckpt_pgbytes[4]      = {0, 0, 0, 0};
    std::int32_t mtp_ckpt_kvarn_heads    = 0;
    std::size_t mtp_ckpt_kvarn_chunk     = 0;
    std::int32_t mtp_ckpt_hid_tokens     = -1;
    bool mtp_ckpt_hid_valid              = false;
    bool mtp_ckpt_seed_valid             = false;
    Dflash2WindowCarry d2_carry;
    std::uint32_t mapped_pages  = 0;
    std::uint32_t execution_frontier = 0;
    bool checkpoint_valid            = false;
    std::uint32_t checkpoint_frontier = 0;
    bool pinned = false;
    bool lane_image = false;
    std::size_t paged_bytes     = 0;
    std::size_t paged_plans     = 0;
    int pool_dtype              = 0;
    std::uint64_t tag           = 0;

    struct Component {
        int kind = 0;
        std::size_t offset = 0;
        std::size_t bytes = 0;
        std::vector<int64_t> shape;
    };
    enum ComponentKind : int {
        LinearConv = 0,
        LinearRecurrent,
        PagedCommittedK,
        PagedCommittedV,
        PagedCommittedScales,
        KvarnTileK,
        KvarnTileV,
        PagedMtpCommittedK, PagedMtpCommittedV, PagedMtpCommittedScales,
        KvarnMtpTileK, KvarnMtpTileV,
        GdnCkptConv,
        GdnCkptRec,
        SnapTextK,
        SnapTextV,
        SnapArHidden,
        SnapMtpK, SnapMtpV,
        MtpCkptK, MtpCkptV,
        MtpCkptKScale, MtpCkptVScale,
        MtpCkptKvarnScales,
        MtpCkptHid,
        Count
    };
    std::vector<Component> components;

    bool valid() const noexcept { return allocation.valid() && bytes > 0; }
};

struct TpRankState;
struct LaneCacheEntry;

void ensure_mtp_park_buffers(LaneCacheEntry& entry, int pages, const std::size_t (&pgb)[4]);
void ensure_mtp_park_kvarn_scales(LaneCacheEntry& entry, int pages, int heads, std::size_t chunk);
void ensure_mtp_ckpt_hid(LaneCacheEntry& entry);

[[nodiscard]] std::size_t capture_lane_image(TpRankState& st, HostKVArena& arena, cudaStream_t stream, std::uint64_t tag, int lane,
                                             HostKVParkedSlotImage& out, bool require_drafter = false);
void restore_lane_image(TpRankState& st, HostKVArena& arena, cudaStream_t stream, int lane, HostKVParkedSlotImage& image);

struct HostKvSnapshot {
    std::uint64_t occupied_bytes = 0;
    std::uint64_t capacity_bytes = 0;
    std::uint32_t entries        = 0;
    std::uint32_t max_entries    = 0;
    std::uint64_t parks            = 0;
    std::uint64_t restores         = 0;
    std::uint64_t evictions        = 0;
    std::uint64_t restore_failures = 0;
};
[[nodiscard]] HostKvSnapshot host_kv_snapshot();

}
