#include "runtime/tp2/tp2_backend.h"
#include "runtime/tp2/batched_round_prep.h"
#include "runtime/tp2/draft_vocab_slicing.h"
#include "runtime/tp2/host_kv_layout.h"
#include "runtime/tp2/host_kv_mtp_ckpt.h"
#include "runtime/tp2/host_kv_parked.h"
#include "runtime/tp2/host_kv_step.h"
#include "runtime/tp2/host_kv_entitlement.h"
#include "runtime/tp2/join_policy.h"
#include "runtime/tp2/lane_token_counts.h"
#include "runtime/tp2/mb_prefix_cache.h"
#include "runtime/tp2/cache_cut.h"
#include "runtime/tp2/mtp_stage_set.h"
#include "runtime/tp2/pool_geometry.h"
#include "runtime/tp2/lane_pool_plan.h"
#include "runtime/tp2/ckpt_arena.h"
#include "runtime/tp2/session_progress.h"
#include "runtime/tp2/read_poll.h"
#include "runtime/tp2/tp2_rounds.h"
#include "product/engine_admission.h"
#include "runtime/tp2/tp2_pos_hist.h"
#include <cstdlib>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <cstdint>
#include <cstdarg>
#include "runtime/tp2/mtp_adaptive.h"
#include "runtime/tp2/mtp_confidence_break.h"
#include "runtime/tp2/mtp_ngram_seed.h"
#include "core/vram_trace.h"
#include "ops/common/iq_verify_scope.h"

namespace {

static const bool mc31_branch_arm = getenv("STARLIGHT_MC31") != nullptr;

using starlight::HostKVArena;
using starlight::runtime::tp2::HostKVParkedSlotImage;
using starlight::runtime::tp2::TpRankState;
using starlight::runtime::tp2::capture_lane_image;
using starlight::runtime::tp2::restore_lane_image;

struct HostKvEntryRef {
    std::size_t entry_index = static_cast<std::size_t>(-1);
    std::size_t match = 0;
};

struct HostKvNet {
    std::unique_ptr<HostKVArena> arena;
    std::vector<HostKVParkedSlotImage> entries;
    std::uint64_t mib = 0;
    std::size_t max_entries = 8;
    std::uint32_t min_pages = 1;
    std::uint64_t next_tag = 1;
    bool tried = false;
    std::atomic<std::uint64_t> occ_bytes{0};
    std::atomic<std::uint32_t> n_entries{0};
    std::atomic<std::uint64_t> parks{0};
    std::atomic<std::uint64_t> restores{0};
    std::atomic<std::uint64_t> evictions{0};
    std::atomic<std::uint64_t> restore_failures{0};

    bool ready() const { return arena != nullptr; }

    void sync_counters() {
        occ_bytes.store(arena ? arena->occupied() : 0, std::memory_order_relaxed);
        n_entries.store(static_cast<std::uint32_t>(entries.size()), std::memory_order_relaxed);
    }

    void ensure(std::uint64_t mib_, std::size_t slots, std::uint32_t min_pages_, int rank = -1) {
        if (tried) { return; }
        tried = true;
        mib = mib_;
        max_entries = slots == 0 ? 1 : slots;
        min_pages = min_pages_ == 0 ? 1 : min_pages_;
        if (mib > 0) {
            const std::size_t bytes = static_cast<std::size_t>(mib) * 1024ULL * 1024ULL;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                const char* pin_env = std::getenv("STARLIGHT_HOST_KV_PIN");
                if (pin_env != nullptr && pin_env[0] == '0') {
                    arena = std::make_unique<HostKVArena>(HostKVArena::make_pageable(bytes));
                } else {
                    try {
                        arena = std::make_unique<HostKVArena>(HostKVArena::make_pinned(bytes));
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[host-kv] arena of %llu MiB on rank %d could not be page-locked (%s): ordinary memory instead (a chat saved in it can be swapped out)\n",
                                     static_cast<unsigned long long>(mib), rank, e.what());
                        (void)cudaGetLastError();
                        arena = std::make_unique<HostKVArena>(HostKVArena::make_pageable(bytes));
                    }
                }
                std::fprintf(stderr, "[host-kv] arena of %llu MiB on rank %d: %s (%.0f ms)\n", static_cast<unsigned long long>(mib), rank, arena->pinned() ? "page-locked" : "ordinary memory",
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            } catch (const std::exception& e) {
                std::fprintf(stderr,
                             "[host-kv] arena alloc failed (%s); safety net disabled\n", e.what());
                arena.reset();
            }
        }
    }

    static std::size_t match_len(const std::vector<int>& prompt, const std::vector<int>& ledger) {
        return starlight::runtime::tp2::host_kv_match_len(prompt, ledger);
    }

    HostKvEntryRef find_best_lane(const std::vector<int>& prompt, bool need_drafter = false) const {
        HostKvEntryRef best;
        const std::size_t min_tokens = static_cast<std::size_t>(min_pages) * 64;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!entries[i].valid() || entries[i].pinned || !entries[i].lane_image) { continue; }
            if (!starlight::runtime::tp2::host_kv_lane_image_usable(need_drafter, entries[i].mtp_ckpt_present)) { continue; }
            const std::size_t m = starlight::runtime::tp2::host_kv_lane_image_match(prompt, entries[i].ledger);
            if (m >= min_tokens && m > best.match) {
                best = {i, m};
            }
        }
        return best;
    }

    bool holds_lane_checkpoint(const std::vector<int>& lane_ledger, std::int64_t ckpt_tokens, bool need_drafter = false) const {
        if (ckpt_tokens <= 0) { return false; }
        for (const auto& e : entries) {
            if (!e.valid() || !e.lane_image || e.ledger.size() < static_cast<std::size_t>(ckpt_tokens)) { continue; }
            if (!starlight::runtime::tp2::host_kv_lane_image_usable(need_drafter, e.mtp_ckpt_present)) { continue; }
            if (match_len(lane_ledger, e.ledger) >= static_cast<std::size_t>(ckpt_tokens)) { return true; }
        }
        return false;
    }

    void drop_entry(std::size_t index) {
        arena->free_pages(entries[index].allocation);
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(index));
        sync_counters();
    }

    void park(TpRankState& st, cudaStream_t s, int rank, std::uint64_t keep_tag, bool drop_superseded, int lane_slot, bool require_drafter) {
        if (!ready()) { return; }
        const std::size_t park_lane = static_cast<std::size_t>(lane_slot);
        if (require_drafter &&
            (park_lane >= st.lane_cache.size() ||
             !starlight::runtime::tp2::host_kv_lane_savable(true, starlight::runtime::tp2::mtp_ckpt_sel_for_lane_image(st.lane_cache[park_lane]).present))) {
            return;
        }
        const auto capture = [&](HostKVParkedSlotImage& out_img) {
            return capture_lane_image(st, *arena, s, next_tag++, lane_slot, out_img, require_drafter);
        };
        struct KeepInArena {
            HostKVArena* arena = nullptr;
            HostKVArena::HostKVPageRunAllocation allocation;
            bool held = false;
            ~KeepInArena() { if (held) { arena->unpin_allocation(allocation); } }
        } kept;
        if (keep_tag != 0) {
            for (const auto& e : entries) {
                if (e.tag == keep_tag && e.allocation.valid() && !e.pinned) {
                    kept.arena = arena.get();
                    kept.allocation = e.allocation;
                    arena->pin_allocation(kept.allocation);
                    kept.held = true;
                    break;
                }
            }
        }
        if (drop_superseded) {
            const std::vector<int>& lane_ledger = st.lane_cache[park_lane].cached_tokens;
            for (std::size_t i = entries.size(); i-- > 0;) {
                if (entries[i].allocation.valid() && !entries[i].pinned && entries[i].tag != keep_tag &&
                    starlight::runtime::tp2::host_kv_superseded(lane_ledger, entries[i].ledger)) {
                    std::fprintf(stderr,
                                 "[host-kv] dropped entry %llu on rank %d: the chat parked now is the same chat further on (ledger %zu tokens, now %zu)\n",
                                 static_cast<unsigned long long>(entries[i].tag), rank, entries[i].ledger.size(), lane_ledger.size());
                    drop_entry(i);
                }
            }
        }
        while (entries.size() >= max_entries) {
            std::vector<starlight::runtime::tp2::HostKvSlotView> views;
            views.reserve(entries.size());
            for (const auto& e : entries) { views.push_back({e.tag, e.allocation.valid(), e.pinned}); }
            const std::size_t victim = starlight::runtime::tp2::host_kv_slot_victim(views, keep_tag);
            if (victim == static_cast<std::size_t>(-1)) { return; }
            std::fprintf(stderr,
                         "[host-kv] slot-cap evicted entry %llu on rank %d (ledger %zu tokens)\n",
                         static_cast<unsigned long long>(entries[victim].tag), rank,
                         entries[victim].ledger.size());
            drop_entry(victim);
        }
        static const bool pfx_timing = getenv("STARLIGHT_PFX_TIMING") != nullptr;
        const auto pfx_t0 = std::chrono::steady_clock::now();
        HostKVParkedSlotImage img;
        try {
            if (capture(img) == HostKVArena::npos) {
                if (img.bytes == 0) {
                    if (rank == 0) {
                        std::fprintf(stderr, "[host-kv] park skipped: %s\n", starlight::runtime::tp2::host_kv_capture_refused_text());
                    }
                    return;
                }
                std::vector<starlight::runtime::tp2::HostKvEntitlementEntry> room_views;
                room_views.reserve(entries.size());
                for (const auto& e : entries) { room_views.push_back({e.tag, e.allocation.valid(), e.pinned, e.bytes}); }
                const starlight::runtime::tp2::HostKvRoom room = starlight::runtime::tp2::host_kv_room_for_image(room_views, keep_tag, arena->free_bytes(), img.bytes);
                if (!room.fits) {
                    std::fprintf(stderr,
                                 "[host-kv] park skipped on rank %d: image %zu MiB exceeds arena "
                                 "%zu MiB even after evicting all unpinned (%zu MiB reclaimable)\n",
                                 rank, img.bytes >> 20, static_cast<std::size_t>(mib),
                                 room.reclaimable >> 20);
                    return;
                }
                const auto evicted = arena->evict_for(img.bytes);
                for (const auto tag : evicted) {
                    for (std::size_t i = 0; i < entries.size(); ++i) {
                        if (entries[i].tag == tag) {
                            std::fprintf(stderr,
                                         "[host-kv] evicted entry %llu on rank %d for arena pressure (%zu MiB)\n",
                                         static_cast<unsigned long long>(tag), rank,
                                         entries[i].bytes >> 20);
                            starlight::runtime::tp2::host_kv_free_unfreed_runs(*arena, entries[i].allocation);
                            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
                            evictions.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
                if (!evicted.empty()) { sync_counters(); }
                if (capture(img) == HostKVArena::npos) {
                    std::fprintf(stderr,
                                 "[host-kv] park skipped on rank %d: image %zu MiB exceeds "
                                 "arena %zu MiB\n", rank, img.bytes >> 20,
                                 static_cast<std::size_t>(mib));
                    return;
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[host-kv] park failed on rank %d: %s\n", rank, e.what());
            return;
        }
        const std::uint64_t pushed_tag = img.tag;
        entries.push_back(std::move(img));
        sync_counters();
        parks.fetch_add(1, std::memory_order_relaxed);
        if (getenv("STARLIGHT_HKV_GUARD") && !entries.back().allocation.runs.empty()) {
            const std::uintptr_t conv_start = reinterpret_cast<std::uintptr_t>(
                arena->byte_view(entries.back().allocation, 0));
            const std::uintptr_t page_size = 4096;
            const std::uintptr_t page_start = conv_start & ~(page_size - 1);
            if (mprotect(reinterpret_cast<void*>(page_start), page_size, PROT_READ) == 0) {
                std::fprintf(stderr,
                             "[HKV-FENCE] rank=%d fenced %p..%p (entry %llu conv page, "
                             "PROT_READ — wild writer will SIGSEGV)\n",
                             rank, reinterpret_cast<void*>(page_start),
                             reinterpret_cast<void*>(page_start + page_size),
                             static_cast<unsigned long long>(entries.back().tag));
            } else {
                std::fprintf(stderr, "[HKV-FENCE] rank=%d mprotect failed: %s\n",
                             rank, std::strerror(errno));
            }
        }
        if (getenv("STARLIGHT_HKV_GUARD")) {
            for (std::size_t i = 0; i < entries.size(); ++i) {
                for (const auto& c : entries[i].components) {
                    if (c.kind != HostKVParkedSlotImage::LinearConv || c.bytes == 0) { continue; }
                    const unsigned char* p = reinterpret_cast<const unsigned char*>(
                        arena->byte_view(entries[i].allocation, c.offset));
                    for (std::size_t b = 0; b < c.bytes && b < 4096; ++b) {
                        if (p[b] != 0xC5) {
                            std::fprintf(stderr,
                                         "[HKV-GUARD] CORRUPT: rank=%d entry=%llu conv coff=%zu "
                                         "byte[%zu]=%02x (expect C5) — corruption landed between "
                                         "this entry's park and the current park\n",
                                         rank, static_cast<unsigned long long>(entries[i].tag),
                                         c.offset, b, p[b]);
                            for (const auto& cc : entries[i].components) {
                                if (cc.kind == HostKVParkedSlotImage::LinearConv) {
                                    std::fprintf(stderr, "[HKV-GUARD]   conv coff=%zu\n", cc.offset);
                                }
                            }
                            std::fflush(stderr);
                            std::abort();
                        }
                    }
                }
            }
        }
        std::fprintf(stderr,
                     "[host-kv] parked entry %llu on rank %d (%zu entries, ledger %zu tokens, "
                     "%zu MiB, %zu committed pages, paged %zu plans %zu MiB dtype %d)\n",
                     static_cast<unsigned long long>(entries.back().tag), rank,
                     entries.size(), entries.back().ledger.size(),
                     entries.back().bytes >> 20,
                     static_cast<std::size_t>(entries.back().committed_pages),
                     entries.back().paged_bytes >> 20,
                     entries.back().paged_plans,
                     entries.back().pool_dtype);
        if (pfx_timing) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - pfx_t0).count();
            std::fprintf(stderr,
                         "[host-kv] park timing on rank %d: %zu MiB device->host in %.2f ms (%.1f GB/s), "
                         "ledger %zu tokens\n",
                         rank, entries.back().bytes >> 20, ms,
                         ms > 0.0 ? static_cast<double>(entries.back().bytes) / (ms * 1.0e6) : 0.0,
                         entries.back().ledger.size());
        }
        if (getenv("STARLIGHT_HKV_DBG")) {
            auto fnv = [](const unsigned char* p, std::size_t n) {
                unsigned long long h = 1469598103934665603ull;
                for (std::size_t i = 0; i < n; ++i) { h = (h ^ p[i]) * 1099511628211ull; }
                return h;
            };
            const auto& e = entries.back();
            for (const auto& c : e.components) {
                using K = HostKVParkedSlotImage::ComponentKind;
                if (c.kind == K::LinearConv || c.kind == K::LinearRecurrent ||
                    c.kind == K::PagedCommittedK || c.kind == K::PagedCommittedV) {
                    std::fprintf(stderr,
                                 "[HKV-ARENA] rank=%d tag=%llu extoff=%zu kind=%d coff=%zu h=%016llx\n",
                                 rank, static_cast<unsigned long long>(e.tag),
                                 e.allocation.runs.empty() ? 0 : e.allocation.runs.front().offset,
                                 c.kind, c.offset,
                                 fnv(reinterpret_cast<const unsigned char*>(
                                         arena->byte_view(e.allocation, c.offset)) + 0,
                                     (c.bytes < 4096 ? c.bytes : 4096)));
                }
            }
            std::fflush(stderr);
        }
        (void)pushed_tag;
    }

    void restore(std::size_t index, TpRankState& st, cudaStream_t s, int rank, int lane_slot) {
        std::fprintf(stderr,
                     "[host-kv] restoring entry %llu on rank %d (ledger %zu tokens, alloc runs %zu)\n",
                     static_cast<unsigned long long>(entries[index].tag), rank,
                     entries[index].ledger.size(), entries[index].allocation.runs.size());
        entries[index].pinned = true;
        static const bool pfx_timing = getenv("STARLIGHT_PFX_TIMING") != nullptr;
        const auto pfx_t0 = std::chrono::steady_clock::now();
        try {
            restore_lane_image(st, *arena, s, lane_slot, entries[index]);
        } catch (...) {
            entries[index].pinned = false;
            restore_failures.fetch_add(1, std::memory_order_relaxed);
            throw;
        }
        entries[index].pinned = false;
        if (pfx_timing) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - pfx_t0).count();
            std::fprintf(stderr,
                         "[host-kv] restore timing on rank %d: %zu MiB host->device in %.2f ms (%.1f GB/s), "
                         "ledger %zu tokens\n",
                         rank, entries[index].bytes >> 20, ms,
                         ms > 0.0 ? static_cast<double>(entries[index].bytes) / (ms * 1.0e6) : 0.0,
                         entries[index].ledger.size());
        }
        restores.fetch_add(1, std::memory_order_relaxed);
        HostKVParkedSlotImage refreshed = std::move(entries[index]);
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(index));
        entries.push_back(std::move(refreshed));
        sync_counters();
        std::fprintf(stderr, "[host-kv] restored entry on rank %d (%zu entries remain)\n",
                     rank, entries.size());
    }
};

HostKvNet& host_kv_net(int rank) {
    static HostKvNet nets[starlight::kMaximumConcurrency];
    return nets[rank % starlight::kMaximumConcurrency];
}

}

starlight::runtime::tp2::HostKvSnapshot starlight::runtime::tp2::host_kv_snapshot() {
    using namespace starlight::runtime::tp2;
    HostKvSnapshot s;
    for (int r = 0; r < static_cast<int>(starlight::kMaximumConcurrency); ++r) {
        const HostKvNet& net = host_kv_net(r);
        s.occupied_bytes += net.occ_bytes.load(std::memory_order_relaxed);
        s.entries += net.n_entries.load(std::memory_order_relaxed);
        s.parks += net.parks.load(std::memory_order_relaxed);
        s.restores += net.restores.load(std::memory_order_relaxed);
        s.evictions += net.evictions.load(std::memory_order_relaxed);
        s.restore_failures += net.restore_failures.load(std::memory_order_relaxed);
        if (net.ready()) {
            s.capacity_bytes += net.mib * 1024ULL * 1024ULL;
            s.max_entries += static_cast<std::uint32_t>(net.max_entries);
        }
    }
    return s;
}


#include "core/dtype.h"
#include "core/nvtx.h"
#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "core/multi_gpu/tp_kernel.h"
#include "core/multi_gpu/one_shot_allreduce.h"
#include "core/multi_gpu/one_shot_argmax.h"
#include "core/multi_gpu/r1_argmax.h"
#include "core/multi_gpu/weight_shard.h"
#include "starlight/ops/argmax.h"
#include "ops/launcher/argmax.h"
#include "ops/launcher/mtp_input_affine.h"
#include "starlight/ops/mtp_round.h"
#include "starlight/ops/sampling.h"
#include "starlight/ops/speculative_round.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/w8/w8_launch.h"
#include "ops/shape/tier_shape_table.h"
#include "targets/qwen3_6_27b/impl/load/tp_load.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_bind.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_sidecar.h"
#include "runtime/tp2/dflash2_idspace.h"
#include "runtime/tp2/dflash2_round.h"
#include "runtime/tp2/dflash2_window_carry.h"
#include "ops/common/small_t_mma_band.h"
#include "runtime/tp2/dflash2_2biv_v4.h"
#include "runtime/tp2/dflash2_context_append.cuh"
#include "runtime/tp2/dflash2_host_lookup.h"
#include "runtime/tp2/round_span.h"

#define STARLIGHT_QWEN36_VARIANT ::starlight::targets::qwen3_6_27b::detail::Variant
#define STARLIGHT_QWEN36_RUNTIME_NS qwen3_6_27b_runtime
#include "targets/qwen3_6/impl/runtime/instantiate.h"

#include <barrier>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <thread>
#include <vector>

namespace starlight::runtime::tp2 {

using namespace starlight::targets::qwen3_6_27b::detail;
using starlight::artifact::MaterializedArtifact;
using starlight::artifact::PayloadSpan;
using starlight::multi_gpu::row_split_geometry;
using Envelope = starlight::ops::GqaExecutionEnvelope;
using starlight::ops::SamplingConfig;
namespace runtime = starlight::targets::qwen3_6::detail::qwen3_6_27b_runtime;

static_assert(starlight::multi_gpu::OneShotArgmax::kMaxTokens >=
                  static_cast<std::size_t>(starlight::ops::dflash2::kDFlash2MaxLanes) * static_cast<std::size_t>(starlight::ops::dflash2::kDFlash2MaxBlock),
              "OneShotArgmax::kMaxTokens must cover kDFlash2MaxLanes x kDFlash2MaxBlock columns (one batched DFlash2 verify argmax)");

namespace {
std::atomic<int> g_mb_phase_dispatch{0};
[[maybe_unused]] int mb_phase_next_dispatch() {
    return getenv("STARLIGHT_MB_PHASEGATE") ? g_mb_phase_dispatch.fetch_add(1) + 1 : 0;
}
void mb_phase_dump(const char* dir, const char* phase, int dispatch, int round, int lane,
                   std::uint64_t prompt_sha, const std::vector<int>& payload) {
    char path[1024];
    std::snprintf(path, sizeof(path), "%s/%s_d%02u_r%04d_l%02d_s%016llx.bin", dir, phase, dispatch,
                  round, lane, (unsigned long long)prompt_sha);
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "[C-DUMP] REFUSED-WRITE %s: %s (%s)\n", path, std::strerror(errno), phase); return; }
    const std::uint32_t magic = 0x3150424du;
    const std::uint32_t ver   = 0;
    const std::uint32_t cnt   = static_cast<std::uint32_t>(payload.size());
    std::fwrite(&magic, 4, 1, f);
    std::fwrite(&ver, 4, 1, f);
    std::fwrite(&prompt_sha, 8, 1, f);
    std::fwrite(&cnt, 4, 1, f);
    if (!payload.empty()) { std::fwrite(payload.data(), 4, payload.size(), f); }
    std::fclose(f);
}
std::uint64_t mb_prompt_sha(const std::vector<int>& toks) {
    std::uint64_t h = 1469598103934665603ull;
    for (int t : toks) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(t));
        h *= 1099511628211ull;
    }
    return h;
}

[[maybe_unused]] long mb_dump_skew_us() {
    static const long us = [] {
        const char* v = std::getenv("STARLIGHT_MB_DUMP_SKEW_US");
        return v != nullptr ? std::atol(v) : 0L;
    }();
    return us;
}
[[maybe_unused]] void mb_dump_skew_sleep(long multiple) {
    const long us = mb_dump_skew_us();
    if (us > 0) { std::this_thread::sleep_for(std::chrono::microseconds(us * multiple)); }
}

struct ArenaPeakReport {
    TpRankState& s;
    int rank;
    const char* what;
    bool on = std::getenv("STARLIGHT_ARENA_PEAKS") != nullptr;
    ~ArenaPeakReport() {
        if (!on) { return; }
        constexpr double kMiB = 1024.0 * 1024.0;
        std::fprintf(stderr,
                     "[rank %d] ARENA(%s) staging used=%.2f peak=%.2f cap=%.2f | work used=%.2f "
                     "peak=%.2f cap=%.2f | persistent used=%.2f peak=%.2f cap=%.2f (MiB)\n",
                     rank, what, s.staging.used() / kMiB, s.staging.peak_used() / kMiB,
                     s.staging.capacity() / kMiB, s.work.used() / kMiB, s.work.peak_used() / kMiB,
                     s.work.capacity() / kMiB, s.persistent.used() / kMiB,
                     s.persistent.peak_used() / kMiB, s.persistent.capacity() / kMiB);
    }
};
}

TpRankState::TpRankState(DeviceContext& c, std::size_t ws, std::size_t staging_bytes)
    : ctx(c), work(ws), persistent(256ULL * 1024 * 1024), staging(staging_bytes) {}

TpRankState::~TpRankState() = default;

static void mtp_gather_pages(LaneCacheEntry& entry, const PagedKVLayerView& lv, int pages,
                             const std::vector<std::int32_t>& bt, bool to_buf,
                             cudaStream_t s);

struct MtpKvarnScaleGeom {
    std::size_t elem = 2, stride = 1152, tile = 2304;
    std::int64_t n_layers = 1;
    [[nodiscard]] std::size_t src(int heads, int h, std::int32_t phys) const {
        return starlight::runtime::tp2::host_kv_scale_tile_src(elem, stride, n_layers, heads, 0, h, phys);
    }
};
static MtpKvarnScaleGeom mtp_kvarn_scale_geom(const Tensor& sc) {
    MtpKvarnScaleGeom g;
    const bool fp8 = sc.dtype == DType::U8;
    g.elem = fp8 ? 1u : 2u;
    g.stride = fp8 ? 972u : 1152u;
    g.tile = starlight::runtime::tp2::host_kv_scale_tile_bytes(fp8);
    g.n_layers = sc.ne[0];
    return g;
}

static std::size_t mtp_ckpt_hid_bytes() {
    return static_cast<std::size_t>(5120) * (kMtpCkptWinCols + 1) * 2;
}
struct GdnCkptSlabGeometry {
    std::size_t conv_stride = 0;
    std::size_t per_layer   = 0;
    std::size_t total       = 0;
};
static GdnCkptSlabGeometry gdn_ckpt_slab_geometry(const starlight::LinearAttentionStatePoolSpec& sp) {
    const std::size_t conv_b = static_cast<std::size_t>(sp.conv_channels) *
                               sp.conv_width * dtype_size(sp.conv_dtype);
    const std::size_t rec_b  = static_cast<std::size_t>(sp.key_head_dim) *
                               sp.value_head_dim * sp.value_heads *
                               dtype_size(sp.recurrent_dtype);
    constexpr std::size_t kAlign = 256;
    const auto up = [](std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; };
    GdnCkptSlabGeometry g;
    g.conv_stride = up(conv_b);
    g.per_layer   = g.conv_stride + up(rec_b);
    g.total       = g.per_layer * sp.layers;
    return g;
}

void ensure_mtp_ckpt_hid(LaneCacheEntry& entry) {
    if (entry.mtp_ckpt_hid.data != nullptr) { return; }
    const std::size_t bytes = mtp_ckpt_hid_bytes();
    void* m = nullptr;
    CUDA_CHECK(cudaMalloc(&m, bytes));
    starlight::vram_trace_site("tp2.mtp_ckpt.hid", bytes);
    entry.mtp_ckpt_hid = Tensor(m, DType::BF16, {5120, kMtpCkptWinCols + 1});
}

static void alloc_gdn_ckpt(LaneCacheEntry& entry, const starlight::LinearAttentionStatePool& gdn) {
    if (entry.gdn_ckpt_conv.size() == gdn.layer_count()) { return; }
    const auto& sp = gdn.spec;
    const GdnCkptSlabGeometry geom = gdn_ckpt_slab_geometry(sp);
    const std::size_t conv_stride = geom.conv_stride;
    const std::size_t per_layer   = geom.per_layer;
    const std::size_t total       = geom.total;
    void* slab = nullptr;
    CUDA_CHECK(cudaMalloc(&slab, total));
    starlight::vram_trace_site("tp2.gdn_ckpt.slab", total);
    entry.gdn_ckpt_slab       = slab;
    entry.gdn_ckpt_slab_bytes = total;
    auto* base = static_cast<unsigned char*>(slab);
    entry.gdn_ckpt_conv.reserve(gdn.layer_count());
    entry.gdn_ckpt_rec.reserve(gdn.layer_count());
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        unsigned char* at = base + static_cast<std::size_t>(layer) * per_layer;
        entry.gdn_ckpt_conv.emplace_back(
            Tensor(at, sp.conv_dtype,
                   {static_cast<std::int32_t>(sp.conv_channels),
                    static_cast<std::int32_t>(sp.conv_width)}));
        entry.gdn_ckpt_rec.emplace_back(
            Tensor(at + conv_stride, sp.recurrent_dtype,
                   {static_cast<std::int32_t>(sp.key_head_dim),
                    static_cast<std::int32_t>(sp.value_head_dim),
                    static_cast<std::int32_t>(sp.value_heads)}));
    }
}

static void dbg_dump_gdn_state(const char* tag, const starlight::LinearAttentionStatePool& gdn,
                               std::int32_t slot, std::int64_t consumed, cudaStream_t s,
                               int rank = -1) {
    constexpr std::size_t kSubBytes = 16384;
    auto fnv = [](const void* data, std::size_t bytes, std::uint64_t h) -> std::uint64_t {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            h ^= p[i];
            h *= 0x100000001b3ULL;
        }
        return h;
    };
    std::uint64_t rec   = 0xcbf29ce484222325ULL;
    std::uint64_t conv  = 0xcbf29ce484222325ULL;
    std::vector<std::uint8_t> buf;
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        const Tensor r = gdn.recurrent_slot(layer, slot);
        const Tensor c = gdn.conv_slot(layer, slot);
        const std::size_t rn = std::min<std::size_t>(r.bytes(), kSubBytes);
        const std::size_t cn = std::min<std::size_t>(c.bytes(), kSubBytes);
        buf.resize(std::max(rn, cn));
        if (rn > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), r.data, rn, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            rec = fnv(buf.data(), rn, rec);
        }
        if (cn > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), c.data, cn, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            conv = fnv(buf.data(), cn, conv);
        }
    }
    std::printf("[DBG-GDN] %s r%d slot=%d consumed=%lld rec=%016llx conv=%016llx layers=%u\n", tag,
                rank, static_cast<int>(slot), static_cast<long long>(consumed),
                static_cast<unsigned long long>(rec), static_cast<unsigned long long>(conv),
                gdn.layer_count());
    std::fflush(stdout);
}

static void dbg_dump_gdn_per_layer(const char* tag,
                                   const starlight::LinearAttentionStatePool& gdn, std::int32_t slot,
                                   cudaStream_t s) {
    constexpr std::size_t kSubBytes = 65536;
    std::size_t sub = kSubBytes;
    if (const char* e = getenv("STARLIGHT_D21_FULLBYTES")) {
        const long v = std::atol(e);
        if (v > 0) sub = static_cast<std::size_t>(v);
    }
    auto fnv = [](const void* data, std::size_t bytes, std::uint64_t h) -> std::uint64_t {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 0x100000001b3ULL; }
        return h;
    };
    std::vector<std::uint8_t> buf;
    std::printf("[DBG-LAY] %s slot=%d\n", tag, static_cast<int>(slot));
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        const Tensor r = gdn.recurrent_slot(layer, slot);
        const Tensor c = gdn.conv_slot(layer, slot);
        std::uint64_t rh = 0xcbf29ce484222325ULL, ch = 0xcbf29ce484222325ULL;
        const std::size_t rn = std::min<std::size_t>(r.bytes(), sub);
        const std::size_t cn = std::min<std::size_t>(c.bytes(), sub);
        buf.resize(std::max(rn, cn));
        if (rn > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), r.data, rn, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            rh = fnv(buf.data(), rn, rh);
        }
        if (cn > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), c.data, cn, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            ch = fnv(buf.data(), cn, ch);
        }
        std::printf("  [DBG-LAY] L%02u rec=%016llx conv=%016llx\n", layer,
                    static_cast<unsigned long long>(rh), static_cast<unsigned long long>(ch));
    }
    std::fflush(stdout);
}

namespace {

struct PhaseTimer {
    enum Phase { START = 0, VERIFY = 1, ACCEPT = 2, REBASE = 3, PREP = 4, ALIGN = 5, SELECT = 6, PROPOSE = 7, AR = 8, NUM_PHASES = 9 };

    struct RoundRec {
        cudaEvent_t ev[NUM_PHASES] = {};
    };

    std::vector<RoundRec> records;
    int max_rounds = 0;
    int current_round = 0;

    void init(int max_r = 1024) {
        max_rounds = max_r;
        records.resize(max_rounds);
        for (int r = 0; r < max_rounds; ++r) {
            for (int p = 0; p < NUM_PHASES; ++p) {
                cudaEventCreate(&records[r].ev[p]);
            }
        }
        current_round = 0;
    }

    ~PhaseTimer() {
        for (int r = 0; r < max_rounds; ++r) {
            for (int p = 0; p < NUM_PHASES; ++p) {
                if (records[r].ev[p]) cudaEventDestroy(records[r].ev[p]);
            }
        }
    }

    void record_start(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[START], s); }
    void record_verify(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[VERIFY], s); }
    void record_accept(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[ACCEPT], s); }
    void record_rebase(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[REBASE], s); }
    void record_prep(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[PREP], s); }
    void record_align(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[ALIGN], s); }
    void record_select(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[SELECT], s); }
    void record_propose(int r, cudaStream_t s) { if (r < max_rounds) cudaEventRecord(records[r].ev[PROPOSE], s); }
    void record_ar(int r, cudaStream_t s) {
        if (r < max_rounds) {
            cudaEventRecord(records[r].ev[AR], s);
            current_round = r + 1;
        }
    }

    void print() const {
        if (current_round == 0) return;
        double ms_verify = 0, ms_accept = 0, ms_rebase = 0, ms_prep = 0;
        double ms_align = 0, ms_select = 0, ms_propose = 0, ms_ar = 0;
        for (int r = 0; r < current_round; ++r) {
            float dt = 0;
            cudaEventElapsedTime(&dt, records[r].ev[START], records[r].ev[VERIFY]);   ms_verify += dt;
            cudaEventElapsedTime(&dt, records[r].ev[VERIFY], records[r].ev[ACCEPT]);  ms_accept += dt;
            cudaEventElapsedTime(&dt, records[r].ev[ACCEPT], records[r].ev[REBASE]);  ms_rebase += dt;
            cudaEventElapsedTime(&dt, records[r].ev[REBASE], records[r].ev[PREP]);    ms_prep += dt;
            cudaEventElapsedTime(&dt, records[r].ev[PREP], records[r].ev[ALIGN]);     ms_align += dt;
            cudaEventElapsedTime(&dt, records[r].ev[ALIGN], records[r].ev[SELECT]);   ms_select += dt;
            cudaEventElapsedTime(&dt, records[r].ev[SELECT], records[r].ev[PROPOSE]); ms_propose += dt;
            cudaEventElapsedTime(&dt, records[r].ev[PROPOSE], records[r].ev[AR]);     ms_ar += dt;
        }
        int count = current_round;
        double total = ms_verify + ms_accept + ms_rebase + ms_prep + ms_align + ms_select + ms_propose + ms_ar;
        std::printf("\n=== B1 Phase Breakdown (Mean over %d rounds, total = %.2f ms/round) ===\n",
                    count, total / count);
        std::printf("  1. Target Verify (T=k+1):     %6.2f ms (%4.1f%%)\n", ms_verify / count, 100.0 * ms_verify / total);
        std::printf("  2. Accept & D2H Sync:         %6.2f ms (%4.1f%%)\n", ms_accept / count, 100.0 * ms_accept / total);
        std::printf("  3. GDN State Rebase:          %6.2f ms (%4.1f%%)\n", ms_rebase / count, 100.0 * ms_rebase / total);
        std::printf("  4. Prepare Next Round:        %6.2f ms (%4.1f%%)\n", ms_prep / count, 100.0 * ms_prep / total);
        std::printf("  5. MTP Alignment Forward:     %6.2f ms (%4.1f%%)\n", ms_align / count, 100.0 * ms_align / total);
        std::printf("  6. Select Accepted Hidden:    %6.2f ms (%4.1f%%)\n", ms_select / count, 100.0 * ms_select / total);
        std::printf("  7. MTP Propose (d0):          %6.2f ms (%4.1f%%)\n", ms_propose / count, 100.0 * ms_propose / total);
        std::printf("  8. AR Draft Chain (d1..d_k):  %6.2f ms (%4.1f%%)\n", ms_ar / count, 100.0 * ms_ar / total);
        std::printf("=================================================================================\n\n");
        std::fflush(stdout);
    }
};

int tp2_effective_k_buf(const TpBackendOptions& o) {
    const bool mtp = o.mtp_k > 0;
    const int  k   = mtp ? o.mtp_k : 0;
    int k_buf = k;
    if (mtp && o.mtp_adaptive) {
        k_buf = std::max<int>(k_buf, static_cast<int>(o.mtp_draft_max));
    }
    if (mtp && o.mtp_ngram_mod) {
        k_buf = std::max<int>(k_buf, static_cast<int>(o.ngram_mod_n_max));
    }
    constexpr int kD21MaxDraftDepth = 7;
    k_buf = std::min(k_buf, kD21MaxDraftDepth);
    return k_buf;
}

int tp2_d2_ext_extra(const TpBackendOptions& o) {
    if (o.speculative_backend != starlight::SpeculativeBackend::DFlash2 || o.mtp_k <= 0) { return 0; }
    const auto cfg = runtime::schedule::dflash2_stack_extension_tp2();
    if (cfg.min_match == 0 || cfg.max_extra == 0) { return 0; }
    const int room = static_cast<int>(starlight::targets::qwen3_6::kDFlashDecodeMaximumDrafts) - o.mtp_k;
    return std::max(0, std::min<int>(static_cast<int>(cfg.max_extra), room));
}

int tp2_d2_mb_ext_rows(const TpBackendOptions& o, int lanes) {
    if (lanes < 1 || o.d2_mb_band_cols <= 0) { return 0; }
    const bool int4 = o.kv_cache == starlight::KvCacheStorage::Int4Group64;
    if (!int4 && lanes > 1) { return 0; }
    const int ext = tp2_d2_ext_extra(o);
    if (ext <= 0) { return 0; }
    const int share = o.d2_mb_band_cols / lanes;
    return std::max(0, std::min(ext, share - (o.mtp_k + 1)));
}

int tp2_d2_round_ext_cap(const TpBackendOptions& o, int live) {
    if (live < 1 || o.d2_mb_band_cols <= 0) { return 0; }
    if (live > 1 && o.kv_cache != starlight::KvCacheStorage::Int4Group64) { return 0; }
    return std::max(0, o.d2_mb_band_cols / live - (o.mtp_k + 1));
}

int tp2_d2_mb_ring_stride(const TpBackendOptions& o, int lanes, int k_buf) {
    return k_buf + 1 + tp2_d2_mb_ext_rows(o, lanes);
}

int tp2_cache_slot(const TpBackendOptions& o, int lanes, int k_buf) {
    const bool mtp = o.mtp_k > 0;
    if (!mtp) { return 1; }
    const int base = 2 * k_buf + 1;
    const int ext  = tp2_d2_ext_extra(o);
    return ext > 0 ? std::max(base, lanes + k_buf + 1 + ext) : base;
}

int tp2_lane_cap_tokens(const TpBackendOptions& o, int k_buf) {
    return std::max(o.max_context, o.kv_capacity) + k_buf + 4;
}

std::uint32_t tp2_pages_per_lane(int cap) {
    return 1U + static_cast<std::uint32_t>(cap - 1) / static_cast<std::uint32_t>(starlight::kPagedKVPageSize);
}

static starlight::runtime::tp2::Tp2PoolGeometry tp2_options_pool_geometry(const TpBackendOptions& o) {
    const int k_buf = tp2_effective_k_buf(o);
    return starlight::runtime::tp2::tp2_pool_geometry(std::max(o.max_context, o.kv_capacity), k_buf + 4, std::max(1, o.max_concurrency), o.kv_pool_shared);
}

static PagedKVAllocation& lane_pool_alloc(TpRankState& st, std::size_t b) { return b == 0 ? st.kv_alloc : st.lane_allocs[b - 1]; }
static PagedKVAllocation& lane_pool_mtp_alloc(TpRankState& st, std::size_t b) { return b == 0 ? st.mtp_kv_alloc : st.mtp_lane_allocs[b - 1]; }

static void mtp_arena_alias(TpRankState& st, std::span<const std::uint32_t> offset, std::span<const std::uint32_t> caps) {
    const TpRankState::MtpCkptArena& a = st.mtp_arena;
    for (std::size_t i = 0; i < static_cast<std::size_t>(st.lanes); ++i) {
        LaneCacheEntry& e = st.lane_cache[i];
        const auto slice = [&](int t, DType dt, std::size_t elem) {
            const std::size_t bytes = std::max<std::size_t>(static_cast<std::size_t>(caps[i]) * a.page_bytes[t], elem);
            return Tensor(static_cast<std::byte*>(a.plane[t]) + static_cast<std::size_t>(offset[i]) * a.page_bytes[t], dt, {static_cast<std::int32_t>(bytes / elem)});
        };
        e.mtp_ckpt_k.clear(); e.mtp_ckpt_v.clear(); e.mtp_ckpt_kscale.clear(); e.mtp_ckpt_vscale.clear(); e.mtp_ckpt_kvarn_scales.clear();
        if (a.page_bytes[0] != 0) { e.mtp_ckpt_k.emplace_back(slice(0, DType::BF16, 2)); }
        if (a.page_bytes[1] != 0) { e.mtp_ckpt_v.emplace_back(slice(1, DType::BF16, 2)); }
        if (a.page_bytes[2] != 0) { e.mtp_ckpt_kscale.emplace_back(slice(2, DType::BF16, 2)); }
        if (a.page_bytes[3] != 0) { e.mtp_ckpt_vscale.emplace_back(slice(3, DType::BF16, 2)); }
        if (a.page_bytes[4] != 0) { e.mtp_ckpt_kvarn_scales.emplace_back(slice(4, DType::FP32, 4)); }
        e.mtp_ckpt_kvarn_heads = a.kvarn_heads;
        e.mtp_ckpt_kvarn_chunk = a.kvarn_chunk;
        for (int t = 0; t < 4; ++t) { e.mtp_ckpt_pgbytes[t] = a.page_bytes[t]; }
        e.mtp_ckpt_cap_pages = static_cast<int>(caps[i]);
        e.mtp_ckpt_in_arena  = true;
    }
}

static void mtp_arena_boot(TpRankState& st, int rank, const std::size_t (&pgb)[4], int kvarn_heads, std::size_t kvarn_chunk) {
    TpRankState::MtpCkptArena& a = st.mtp_arena;
    a.on          = true;
    a.pages       = st.pool_pages;
    a.stage_pages = 32;
    for (int t = 0; t < 4; ++t) { a.page_bytes[t] = pgb[t]; }
    a.kvarn_heads    = kvarn_chunk != 0 ? kvarn_heads : 0;
    a.kvarn_chunk    = kvarn_chunk;
    a.page_bytes[4]  = kvarn_chunk * static_cast<std::size_t>(a.kvarn_heads);
    std::size_t total = 0;
    for (int t = 0; t < 5; ++t) {
        if (a.page_bytes[t] == 0) { continue; }
        const std::size_t bytes = a.page_bytes[t] * static_cast<std::size_t>(a.pages);
        CUDA_CHECK(cudaMalloc(&a.plane[t], bytes));
        starlight::vram_trace_site(t < 2 ? "tp2.mtp_ckpt.kv" : (t < 4 ? "tp2.mtp_ckpt.scales" : "tp2.mtp_ckpt.kvarn_scales"), bytes);
        const std::size_t sbytes = a.page_bytes[t] * static_cast<std::size_t>(a.stage_pages);
        CUDA_CHECK(cudaMalloc(&a.stage[t], sbytes));
        starlight::vram_trace_site("tp2.mtp_ckpt.stage", sbytes);
        total += bytes + sbytes;
    }
    const std::vector<std::uint32_t> none(static_cast<std::size_t>(st.lanes), 0U);
    mtp_arena_alias(st, none, none);
    std::printf("[rank %d] prefix drafter-KV checkpoint arena: %.1f MiB (the pool's %u pages, shared by %d lane(s)), allocated at boot\n", rank, static_cast<double>(total) / (1024.0 * 1024.0), a.pages, st.lanes);
}

static void mtp_arena_relayout(TpRankState& st, cudaStream_t s, int rank) {
    TpRankState::MtpCkptArena& a = st.mtp_arena;
    if (!a.on) { return; }
    const std::size_t S = static_cast<std::size_t>(st.lanes);
    std::vector<std::uint32_t> caps(S, 0U);
    std::vector<starlight::runtime::tp2::CkptLaneNow> now(S);
    for (std::size_t i = 0; i < S; ++i) {
        const LaneCacheEntry& e = st.lane_cache[i];
        caps[i] = lane_pool_alloc(st, i).page_entitlement();
        now[i]  = {static_cast<std::uint32_t>(std::max(0, e.mtp_ckpt_cap_pages)), static_cast<std::uint32_t>(std::max(0, e.mtp_ckpt_pages)), e.mtp_ckpt_valid};
    }
    const starlight::runtime::tp2::CkptClamp clamp = starlight::runtime::tp2::ckpt_clamp_shares(now, caps);
    for (std::size_t i = 0; i < S; ++i) {
        if (((clamp.dropped_mask >> i) & 1U) == 0U) { continue; }
        LaneCacheEntry& e = st.lane_cache[i];
        if (rank == 0) { std::fprintf(stderr, "[pool] lane %zu's saved drafter pages (%u pages) are dropped: the lane holds %u pages now\n", i, now[i].saved_pages, caps[i]); }
        e.mtp_ckpt_valid      = false;
        e.mtp_ckpt_hid_valid  = false;
        e.mtp_ckpt_seed_valid = false;
    }
    const std::vector<starlight::runtime::tp2::CkptShare>& shares = clamp.share;
    const starlight::runtime::tp2::CkptLayout lay = starlight::runtime::tp2::ckpt_relayout_plan(shares, caps, a.pages);
    if (!lay.ok) { throw std::runtime_error("the saved drafter pages cannot be laid out in the arena: " + lay.why); }
    std::size_t moved = 0;
    for (const starlight::runtime::tp2::CkptMove& m : lay.moves) {
        moved += m.pages;
        for (int t = 0; t < 5; ++t) {
            if (a.plane[t] == nullptr) { continue; }
            std::byte* base         = static_cast<std::byte*>(a.plane[t]);
            const std::size_t pb    = a.page_bytes[t];
            starlight::runtime::tp2::ckpt_run_move(m, a.stage_pages, [&](std::uint32_t from, std::uint32_t to, std::uint32_t n) {
                CUDA_CHECK(cudaMemcpyAsync(a.stage[t], base + static_cast<std::size_t>(from) * pb, static_cast<std::size_t>(n) * pb, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(base + static_cast<std::size_t>(to) * pb, a.stage[t], static_cast<std::size_t>(n) * pb, cudaMemcpyDeviceToDevice, s));
            });
        }
    }
    mtp_arena_alias(st, lay.offset, caps);
    if (rank == 0 && moved != 0) {
        std::fprintf(stderr, "[pool] the saved drafter pages of %zu page(s) moved with their lanes' shares of the arena (%zu move(s))\n", moved, lay.moves.size());
    }
}

DecoderStateSpec tp2_decoder_state_spec(const TpBackendOptions& o, int tp_w, int lanes, int cap) {
    const bool mtp        = o.mtp_k > 0;
    const bool mtp_round  = mtp && o.speculative_backend != starlight::SpeculativeBackend::DFlash2;
    const int  k_buf      = tp2_effective_k_buf(o);
    const int  cache_slot = tp2_cache_slot(o, lanes, k_buf);
    const int pool_slack   = k_buf + 4;
    const starlight::runtime::tp2::Tp2PoolGeometry pool_geom =
        starlight::runtime::tp2::tp2_pool_geometry(cap - pool_slack, pool_slack, lanes, o.kv_pool_shared);
    const std::uint32_t pages = pool_geom.pool_pages;
    const std::uint32_t row_capacity_tokens = pool_geom.shared ? pool_geom.chat_tokens_max + static_cast<std::uint32_t>(pool_slack) : static_cast<std::uint32_t>(cap);
    const bool is_i8_kv    = o.kv_cache == starlight::KvCacheStorage::Int8Group64;
    const bool is_kvarn_kv = starlight::is_kvarn_storage(o.kv_cache);
    const auto kvarn_tier  = starlight::kvarn_tier_widths(o.kv_cache);
    const bool is_i4_kv    = o.kv_cache == starlight::KvCacheStorage::Int4Group64;
    const bool is_nvfp4_kv = o.kv_cache == starlight::KvCacheStorage::Nvfp4Group16;
    if (10240 % tp_w != 0 || 48 % tp_w != 0) {
        throw std::invalid_argument("decoder_spec: GDN state dims (10240 conv, 48 v-heads)"
                                    " not divisible by world=" + std::to_string(tp_w));
    }
    const auto* head_geom = starlight::ops::shape_table::head_geom_for_config(24, 4, tp_w);
    if (head_geom == nullptr) {
        throw std::invalid_argument("decoder_spec: kv_heads 4 (with Q 24) is not served at "
                                    "world=" + std::to_string(tp_w) +
                                    " by tier_shape_table — refuse at PRODUCE time");
    }
    return DecoderStateSpec{
        .full_attention_layers = 16,
        .mtp_layers            = mtp_round ? std::uint32_t(1) : std::uint32_t(0),
        .capacity              = row_capacity_tokens,
        .kv_heads              = head_geom->kv_local,
        .mtp_kv_heads          = head_geom->kv_local,
        .attention_head_dim    = 256,
        .kv_dtype              = is_i8_kv   ? DType::I8
                           : is_kvarn_kv ? DType::KVARN_K4V2
                           : is_i4_kv    ? DType::I4
                           : is_nvfp4_kv ? DType::NVFP4_G16
                                         : DType::BF16,
        .kv_quant_group        = (is_i8_kv || is_kvarn_kv || is_i4_kv) ? 64
                                 : is_nvfp4_kv                          ? 16
                                                                        : 0,
        .kvarn_k_bits          = is_kvarn_kv
                                     ? (o.kvarn_k_bits > 0 ? o.kvarn_k_bits : kvarn_tier->k_bits)
                                     : 4,
        .kvarn_v_bits          = is_kvarn_kv
                                     ? (o.kvarn_v_bits > 0 ? o.kvarn_v_bits : kvarn_tier->v_bits)
                                     : 2,
        .enable_mtp            = mtp_round,
        .kv_table_rows         = lanes,
        .text_physical_page_groups = pages,
        .mtp_physical_page_groups  = mtp_round ? pages : 0,
        .linear_attention = LinearAttentionStatePoolSpec{
            .layers         = 48,
            .conv_channels  = 10240 / tp_w,
            .conv_width     = 3,
            .value_heads    = 48 / tp_w,
            .value_head_dim = 128,
            .key_head_dim   = 128,
            .slot_count     = std::max({2 * lanes + cache_slot,
                                        static_cast<std::int32_t>(lanes) * (k_buf + 2),
                                        static_cast<std::int32_t>(lanes) +
                                            static_cast<std::int32_t>(lanes) * tp2_d2_mb_ring_stride(o, lanes, k_buf)}),
            .conv_dtype     = DType::BF16,
            .recurrent_dtype = DType::FP32,
        },
    };
}

std::unique_ptr<TpRankState> make_rank(const TpBackendOptions& o, DeviceContext& ctx,
                                       const Reader& reader,
                                       const BindingPlan& bindings,
                                       std::span<const starlight::artifact::HostMappedMaterialization> host_mapped,
                                       starlight::multi_gpu::TpGroup& group, int rank,
                                       std::size_t& vram_out) {
    const bool mtp = o.mtp_k > 0;
    const int k    = mtp ? o.mtp_k : 0;
    const int tp_w = static_cast<int>(group.size());
    const int head_rows  = bindings.vocab_domain.rows;
    if (head_rows % tp_w != 0) {
        throw std::invalid_argument("make_rank: LM-head rows " + std::to_string(head_rows) +
                                    " not divisible by world=" + std::to_string(tp_w) +
                                    " — shard rows would truncate");
    }
    const bool mtp_round = mtp && o.speculative_backend != starlight::SpeculativeBackend::DFlash2;
    int k_buf = tp2_effective_k_buf(o);
    cudaSetDevice(ctx.device);
    std::printf("[rank %d] materializing %s sharded model (TP%d, MTP k=%d) on device %d\n", rank,
                mtp ? "FULL" : "text-only (mtp/ filtered)", tp_w, k, ctx.device);
    MaterializedArtifact mat = materialize_tp(reader, rank, tp_w, ctx, nullptr,
                                              TpBackend::materializes_mtp_weights(o), host_mapped);
    vram_out = mat.stats().device_capacity_bytes;
    std::printf("[rank %d] materialized: %zu MB device (capacity)\n", rank,
                vram_out / (1024 * 1024));
    if (mat.stats().host_mapped_bytes > 0) {
        std::printf("[rank %d] vision tower: %llu MiB host-mapped (zero VRAM, zero-copy device alias)\n",
                    rank, static_cast<unsigned long long>(mat.stats().host_mapped_bytes / (1024 * 1024)));
    }

    const std::size_t staging_bytes = tp2_staging_arena_bytes(Tp2StagingShape{
        std::max(1, o.max_concurrency), head_rows / tp_w, k + 1,
        static_cast<int>(std::min<std::uint32_t>(o.prefill_chunk, static_cast<std::uint32_t>(std::max(1, o.max_context)))),
        tp2_longest_prompt_tokens(o.max_context, o.kv_capacity, tp2_options_pool_geometry(o).shared ? static_cast<int>(tp2_options_pool_geometry(o).chat_tokens_max) : 0),
        tp_w, o.mtp_k > 0 && o.dflash2_sidecar.empty(),
        o.speculative_backend == starlight::SpeculativeBackend::DFlash2,
        tp2_d2_mb_ring_stride(o, std::max(1,o.max_concurrency), k_buf), o.vision, k_buf,
        o.speculative_backend == starlight::SpeculativeBackend::DFlash2
            ? starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(head_rows,
                starlight::targets::qwen3_6_27b::detail::DFlash2Config::block_size*std::max(1,o.max_concurrency))
            : 0});
    auto state = std::make_unique<TpRankState>(ctx, o.workspace_bytes, staging_bytes);
    state->model = std::make_unique<LoadedModelData>(
        bindings, std::move(mat), StageSpec{0, 64, true, true}, tp_w);
    if (o.vision) {
        state->vision_out = starlight::DeviceBuffer(
            runtime::schedule::VisionContext::output_transient_bytes(o.vision_max_tokens));
        std::printf("[rank %d] vision encoder output buffer: %zu KiB (for %u merged tokens)\n", rank,
                    state->vision_out.bytes / 1024, static_cast<unsigned>(o.vision_max_tokens));
    }
    state->tokenizer_json         = state->model->frontend.tokenizer_json;
    state->tokenizer_config_json  = state->model->frontend.tokenizer_config_json;
    state->chat_template_jinja    = state->model->frontend.chat_template_jinja;
    state->generation_config_json = state->model->frontend.generation_config_json;

    const int lanes = std::max(1, o.max_concurrency);
    const int cap = tp2_lane_cap_tokens(o, k_buf);
    const std::uint32_t pages_per_lane = tp2_pages_per_lane(cap);
    const starlight::runtime::tp2::Tp2PoolGeometry pool_geom =
        starlight::runtime::tp2::tp2_pool_geometry(cap - (k_buf + 4), k_buf + 4, lanes, o.kv_pool_shared);
    const std::uint32_t pages = pool_geom.pool_pages;
    const bool is_kvarn_kv = starlight::is_kvarn_storage(o.kv_cache);
    const int cache_slot = tp2_cache_slot(o, lanes, k_buf);
    state->lane_cache.assign(static_cast<std::size_t>(lanes), LaneCacheEntry{});
    state->lane_cache[0].cache_slot = cache_slot;
    state->lanes      = lanes;
    state->pages_per_lane = pages_per_lane;
    state->pool_shared      = pool_geom.shared;
    state->pool_pages       = pool_geom.pool_pages;
    state->pool_row_pages   = pool_geom.row_pages;
    state->pool_slack_tokens = static_cast<std::uint32_t>(k_buf + 4);
    auto decoder_spec = [&]() { return tp2_decoder_state_spec(o, tp_w, lanes, cap); };
    {
        LayoutBuilder dry;
        const auto dry_dec = plan_decoder_state(dry, decoder_spec());
        const std::size_t dec_bytes = dry.finish(256);

        LayoutBuilder dry_round;
        auto dry_round_layout = begin_round_state_layout(
            dry_round, RoundStateSpec{.hidden = 5120, .output_rows = head_rows, .batch_capacity = 1,
                                      .draft_window = static_cast<std::uint32_t>(mtp_round ? k : 0),
                                      .enable_mtp = mtp_round,
                                      .enable_dflash = false});
        complete_round_state_layout(dry_round, dry_round_layout);
        const std::size_t round_bytes = dry_round.finish(256);
        const int prefill_cols = std::max(1, std::min(static_cast<int>(o.prefill_chunk), o.max_context));
        const std::size_t prefill_dummy_bytes = static_cast<std::size_t>(prefill_cols) * 5120 * 2;
        std::size_t kvarn_stage_bytes = 0;
        if (is_kvarn_kv) {
            const std::int32_t stage_pages = 0;
            (void)pages;
            kvarn_stage_bytes = starlight::ops::kvarn_staged_bytes(16, 2, stage_pages, mtp_round) +
                                starlight::ops::kvarn_prefix_snapshot_bytes(16, 2, mtp_round);
        }
        state->persistent = WorkspaceArena(dec_bytes + round_bytes +
                                           prefill_dummy_bytes + 160U * 1024 * 1024 + kvarn_stage_bytes);
    }

    LayoutBuilder builder;
    const auto dec = plan_decoder_state(builder, decoder_spec());
    const DeviceSpan state_span = state->persistent.alloc_bytes(builder.finish(256), 256);
    state->decoder_state_span = state_span;
    state->decoder = std::make_unique<DecoderState>(state_span, dec);
    CUDA_CHECK(cudaMemsetAsync(state_span.data, 0, state_span.bytes, ctx.stream));
    std::printf("[rank %d] decoder state: %zu MB, %u kv pages (cap %d)\n", rank,
                state_span.bytes / (1024 * 1024), pages, cap);

    const int prefill_cols = std::max(1, std::min(static_cast<int>(o.prefill_chunk), o.max_context));
    if (o.prefix_cache) {
        std::size_t ckpt_mib = 0;
        for (auto& lane_entry : state->lane_cache) {
            alloc_gdn_ckpt(lane_entry, state->decoder->linear_attention);
            if (mtp_round) { ensure_mtp_ckpt_hid(lane_entry); }
        }
        for (const Tensor& t : state->lane_cache[0].gdn_ckpt_conv) { ckpt_mib += t.bytes(); }
        for (const Tensor& t : state->lane_cache[0].gdn_ckpt_rec) { ckpt_mib += t.bytes(); }
        std::printf("[rank %d] prefix GDN checkpoint buffer: %.1f MiB x %d lane(s), allocated at boot\n", rank,
                    static_cast<double>(ckpt_mib) / (1024.0 * 1024.0), lanes);
    } else {
        std::printf("[rank %d] prefix GDN checkpoint buffer: 0.0 MiB (prefix cache not resident)\n", rank);
    }
    state->rewrite_checkpoint_hidden = state->persistent.alloc(DType::BF16, {5120, 1});

    auto& pool = state->decoder->text_kv.pool();
    state->lanes = lanes;
    state->pages_per_lane = pages_per_lane;
    const std::uint32_t boot_lane_pages = state->pool_shared ? 0U : pages_per_lane;
    const auto boot_lane_alloc = [&]() {
        PagedKVAllocation a = pool.reserve(state->pool_shared ? state->pool_row_pages : boot_lane_pages);
        if (state->pool_shared) { a.set_page_entitlement(0U); }
        return a;
    };
    state->kv_alloc = boot_lane_alloc();
    state->kv_alloc.bind_row(0, ctx.stream);
    state->kv_alloc.materialize_pages(boot_lane_pages, ctx.stream);
    state->kv_view = state->decoder->text_kv.execution_view(state->kv_alloc);
    if (lanes > 1) {
        for (int b = 1; b < lanes; ++b) {
            state->lane_allocs.emplace_back(boot_lane_alloc());
            state->lane_allocs.back().bind_row(b, ctx.stream);
            state->lane_allocs.back().materialize_pages(boot_lane_pages, ctx.stream);
            state->lane_views.emplace_back(state->decoder->text_kv.execution_view(state->lane_allocs.back()));
        }
    }

    if (mtp_round) {
        auto& mtp_pool = state->decoder->mtp_cache()->pool();
        state->mtp_pool_shared = state->pool_shared;
        const auto boot_mtp_alloc = [&]() {
            PagedKVAllocation a = mtp_pool.reserve(state->pool_shared ? state->pool_row_pages : pages_per_lane);
            if (state->pool_shared) { a.set_page_entitlement(0U); }
            return a;
        };
        state->mtp_kv_alloc = boot_mtp_alloc();
        state->mtp_kv_alloc.bind_row(0, ctx.stream);
        state->mtp_kv_alloc.materialize_pages(boot_lane_pages, ctx.stream);
        state->mtp_view = state->decoder->mtp_cache()->execution_view(state->mtp_kv_alloc);
        if (lanes > 1) {
            for (int b = 1; b < lanes; ++b) {
                state->mtp_lane_allocs.emplace_back(boot_mtp_alloc());
                state->mtp_lane_allocs.back().bind_row(b, ctx.stream);
                state->mtp_lane_allocs.back().materialize_pages(boot_lane_pages, ctx.stream);
                state->mtp_lane_views.emplace_back(
                    state->decoder->mtp_cache()->execution_view(state->mtp_lane_allocs.back()));
            }
        }
        if (o.prefix_cache && state->mtp_pool_shared) {
            const PagedKVLayerView park_mlv = state->mtp_view.layer_view(0);
            if (park_mlv.k_pages.data != nullptr && park_mlv.v_pages.data != nullptr) {
                const std::size_t park_pgb[4] = {
                    static_cast<std::size_t>(park_mlv.k_pages.nb[3]),
                    static_cast<std::size_t>(park_mlv.v_pages.nb[3]),
                    park_mlv.k_scale_pages.data != nullptr ? static_cast<std::size_t>(park_mlv.k_scale_pages.nb[3]) : 0,
                    park_mlv.v_scale_pages.data != nullptr ? static_cast<std::size_t>(park_mlv.v_scale_pages.nb[3]) : 0};
                const std::size_t kv_chunk = park_mlv.kvarn_scale_pages.data != nullptr ? mtp_kvarn_scale_geom(park_mlv.kvarn_scale_pages).tile : 0;
                mtp_arena_boot(*state, rank, park_pgb, park_mlv.kvarn_scale_pages.data != nullptr ? park_mlv.num_kv_heads : 0, kv_chunk);
            }
        } else if (o.prefix_cache) {
            std::size_t park_bytes = 0;
            for (int b = 0; b < lanes; ++b) {
                const PagedKVCacheView& park_mv =
                    (b == 0) ? state->mtp_view : state->mtp_lane_views[static_cast<std::size_t>(b - 1)];
                const PagedKVLayerView park_mlv = park_mv.layer_view(0);
                if (park_mlv.k_pages.data == nullptr || park_mlv.v_pages.data == nullptr) { continue; }
                const std::size_t park_pgb[4] = {
                    static_cast<std::size_t>(park_mlv.k_pages.nb[3]),
                    static_cast<std::size_t>(park_mlv.v_pages.nb[3]),
                    park_mlv.k_scale_pages.data != nullptr ? static_cast<std::size_t>(park_mlv.k_scale_pages.nb[3]) : 0,
                    park_mlv.v_scale_pages.data != nullptr ? static_cast<std::size_t>(park_mlv.v_scale_pages.nb[3]) : 0};
                LaneCacheEntry& park_entry = state->lane_cache[static_cast<std::size_t>(b)];
                ensure_mtp_park_buffers(park_entry, static_cast<int>(pages_per_lane), park_pgb);
                for (int t = 0; t < 4; ++t) { park_bytes += park_pgb[t] * static_cast<std::size_t>(pages_per_lane); }
                if (park_mlv.kvarn_scale_pages.data != nullptr) {
                    const std::size_t kv_chunk = mtp_kvarn_scale_geom(park_mlv.kvarn_scale_pages).tile;
                    ensure_mtp_park_kvarn_scales(park_entry, static_cast<int>(pages_per_lane),
                                                 park_mlv.num_kv_heads, kv_chunk);
                    park_bytes += kv_chunk * static_cast<std::size_t>(park_mlv.num_kv_heads) *
                                  static_cast<std::size_t>(pages_per_lane);
                }
            }
            std::printf("[rank %d] prefix drafter-KV checkpoint buffers: %.1f MiB (%d lane(s) x %u pages), allocated at boot\n",
                        rank, static_cast<double>(park_bytes) / (1024.0 * 1024.0), lanes, pages_per_lane);
        }
    }

    LayoutBuilder round_builder;
    auto round_layout = begin_round_state_layout(
        round_builder,
        RoundStateSpec{.hidden = 5120, .output_rows = head_rows, .batch_capacity = 1,
                       .draft_window = static_cast<std::uint32_t>(mtp_round ? 3 : 0), .enable_mtp = mtp_round,
                       .enable_dflash = false});
    complete_round_state_layout(round_builder, round_layout);
    const DeviceSpan round_span = state->persistent.alloc_bytes(round_builder.finish(256), 256);
    CUDA_CHECK(cudaMemset(round_span.data, 0, round_span.bytes));
    state->round = std::make_unique<RoundState>(round_span, round_layout);
    {
        const int zero = 0;
        CUDA_CHECK(cudaMemcpy(state->round->text_kv_table_row.data, &zero, sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(state->round->backend_kv_table_row.data, &zero, sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    state->prefill_dummy = state->persistent.alloc(DType::BF16, {5120, prefill_cols});

    const PagedKVCache* mtp_kv_ptr = mtp_round ? state->decoder->mtp_cache() : nullptr;
    state->text = std::make_unique<runtime::schedule::TextContext>(
        ctx, state->model->runtime, state->work, state->kv_view,
        state->decoder->linear_attention, *state->round, state->prefill_dummy,
        static_cast<std::uint32_t>(std::min(static_cast<int>(o.prefill_chunk), o.max_context)), 0,
        state->mtp_view, &state->decoder->text_kv,
        mtp_kv_ptr, 0, 64);
    state->text->set_tp(&group, rank, tp_w);
    if (is_kvarn_kv) {
        {
            std::printf("[rank %d] kvarn batched workspace bind (lanes=%d)\n", rank, lanes);
            state->kvarn_lane_ws = std::make_unique<ops::KvarnSequenceWorkspace[]>(lanes);
            state->kvarn_tail_elems = ops::kvarn_bind_batched_workspace(
                state->kvarn_lane_ws.get(), state->persistent, 16, 2,
                lanes, mtp_round);
            state->text->set_kvarn_batched_workspaces(state->kvarn_lane_ws.get(), lanes,
                                                      state->kvarn_tail_elems);
            state->kvarn_lpp_dev = static_cast<std::int32_t*>(
                state->persistent.alloc(DType::I32, {4 * lanes}).data);
            state->kvarn_mtp_lpp_dev = state->kvarn_lpp_dev + lanes;
            state->kvarn_tailcnt_dev = state->kvarn_lpp_dev + 2 * lanes;
            state->kvarn_mtp_tailcnt_dev = state->kvarn_lpp_dev + 3 * lanes;
            state->text->set_kvarn_lane_packed_pages_dev(state->kvarn_lpp_dev);
            state->text->set_kvarn_mtp_lane_packed_pages_dev(state->kvarn_mtp_lpp_dev);
            state->text->set_kvarn_lane_tail_counts_dev(state->kvarn_tailcnt_dev);
            state->text->set_kvarn_mtp_lane_tail_counts_dev(state->kvarn_mtp_tailcnt_dev);
        }
        if (lanes > 1) {
            const std::size_t snap_bytes =
                ops::kvarn_prefix_snapshot_bytes(16, 2, mtp_round);
            state->kvarn_snap_backing = DeviceBuffer(snap_bytes * static_cast<std::size_t>(lanes));
            starlight::vram_trace_site("tp2.kvarn_prefix_snap.per_lane",
                                    state->kvarn_snap_backing.bytes);
            state->kvarn_snap_arena = std::make_unique<DeviceArena>(DeviceSpan{
                state->kvarn_snap_backing.p, state->kvarn_snap_backing.bytes});
            for (int c = 0; c < lanes; ++c) {
                ops::kvarn_bind_prefix_snapshot(state->lane_cache[static_cast<std::size_t>(c)].kvarn_prefix_snap,
                                                *state->kvarn_snap_arena, 16, 2, mtp_round);
            }
        }
        starlight::ops::kvarn_bind_sequence_workspace(state->kvarn_ws, state->persistent,
                                                   16, 2, mtp_round);
        const std::int32_t stage_pages = 0;
        (void)pages;
        starlight::ops::kvarn_bind_staged_shadow(state->kvarn_ws, state->persistent, 16, 2,
                                              stage_pages, mtp_round);
        starlight::ops::kvarn_bind_prefix_snapshot(state->lane_cache[0].kvarn_prefix_snap, state->persistent, 16, 2,
                                                mtp_round);
        state->text->set_kvarn_workspaces(&state->kvarn_ws, mtp_round ? &state->kvarn_ws : nullptr);
        std::printf("[rank %d] kvarn staged shadow: %d pages (%.0f MiB)\n", rank, stage_pages,
                    static_cast<double>(starlight::ops::kvarn_staged_bytes(16, 2, stage_pages,
                                                                        mtp_round)) /
                        (1024.0 * 1024.0));
    }
    std::printf("[rank %d] TextContext ready (full 64 layers, TP rank %d, MTP %s)\n", rank, rank,
                mtp_round ? "on" : "off");

    if (mtp && !o.draft_vocab.empty()) {
        std::ifstream f(o.draft_vocab);
        if (!f.is_open()) {
            f.open("../" + o.draft_vocab);
        }
        if (!f.is_open()) {
            f.open("/tmp/starlight/" + o.draft_vocab);
        }
        if (f.is_open()) {
            nlohmann::json j;
            f >> j;
            state->draft_vocab_ids = j.get<std::vector<int>>();
            if (rank == 0) {
                std::printf("loaded %zu draft vocabulary IDs from %s\n",
                            state->draft_vocab_ids.size(), o.draft_vocab.c_str());
            }
        } else {
            if (rank == 0) {
                std::cerr << "warning: could not open draft vocab file: " << o.draft_vocab
                          << ", falling back to full lm_head\n";
            }
        }
    }

    const bool draft_slice_format_ok = draft_slicing_applicable(bindings.output_head.format);
    if (!state->draft_vocab_ids.empty() && !draft_slice_format_ok) {
        if (rank == 0) {
            std::printf("[rank 0] draft vocab file loaded but output_head is %.*s — ignoring it "
                        "(draft-head slicing needs the W8G32 full-vocab head); serving the "
                        "artifact draft_head / full lm_head fallback\n",
                        static_cast<int>(artifact::format_name(bindings.output_head.format).size()),
                        artifact::format_name(bindings.output_head.format).data());
        }
        enforce_draft_slicing_fallback(bindings.output_head.format, state->draft_vocab_ids);
    }
    if (!state->draft_vocab_ids.empty()) {
        const int n_draft_total = static_cast<int>(state->draft_vocab_ids.size());
        const int n_draft_local = n_draft_total / tp_w;

        try {
            const PayloadSpan payload = reader.payload("text/output_head");
            const auto src_geom = row_split_geometry(head_rows, 5120, 32, 32, 0);

            if (o.draft_head_quant == "q4") {
                const auto dst_geom = row_split_geometry(n_draft_local, 5120, 64, 32, 0);
                const DeviceSpan draft_span = state->persistent.alloc_bytes(dst_geom.encoded_bytes, 256);

                std::vector<std::uint8_t> host_sliced(dst_geom.encoded_bytes, 0);
                unsigned char* dst_base = host_sliced.data();
                const unsigned char* src_base = reinterpret_cast<const unsigned char*>(payload.data.data());

                for (int i = 0; i < n_draft_local; ++i) {
                    const int src_row = state->draft_vocab_ids[static_cast<std::size_t>(rank * n_draft_local + i)];
                    const std::uint64_t src_low_off = static_cast<std::uint64_t>(src_row) * src_geom.groups_per_row * src_geom.low_bpg;
                    const std::uint64_t src_scale_off = src_geom.scale_plane_offset + static_cast<std::uint64_t>(src_row) * src_geom.groups_per_row * 2;

                    const auto* src_codes = reinterpret_cast<const std::int8_t*>(src_base + src_low_off);
                    const auto* src_scales = reinterpret_cast<const __half*>(src_base + src_scale_off);

                    float row_f[5120];
                    for (int j = 0; j < 5120; ++j) {
                        float s = __half2float(src_scales[j / 32]);
                        row_f[j] = static_cast<float>(src_codes[j]) * s;
                    }

                    const std::uint64_t dst_low_off = static_cast<std::uint64_t>(i) * dst_geom.groups_per_row * dst_geom.low_bpg;
                    const std::uint64_t dst_scale_off = dst_geom.scale_plane_offset + static_cast<std::uint64_t>(i) * dst_geom.groups_per_row * 2;

                    auto* dst_codes = reinterpret_cast<std::uint8_t*>(dst_base + dst_low_off);
                    auto* dst_scales = reinterpret_cast<__half*>(dst_base + dst_scale_off);

                    for (int g = 0; g < 80; ++g) {
                        const float* g_vals = &row_f[g * 64];
                        float max_val = 0.0f;
                        for (int j = 0; j < 64; ++j) {
                            float a = std::fabs(g_vals[j]);
                            if (a > max_val) max_val = a;
                        }
                        float scale = std::max(max_val / 7.0f, 1e-10f);
                        dst_scales[g] = __float2half(scale);
                        float inv_scale = 1.0f / scale;

                        for (int j = 0; j < 32; ++j) {
                            int q0 = std::clamp(static_cast<int>(std::round(g_vals[2 * j] * inv_scale)), -8, 7);
                            int q1 = std::clamp(static_cast<int>(std::round(g_vals[2 * j + 1] * inv_scale)), -8, 7);
                            dst_codes[g * 32 + j] = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                        }
                    }
                }

                CUDA_CHECK(cudaMemcpyAsync(draft_span.data, host_sliced.data(), dst_geom.encoded_bytes,
                                           cudaMemcpyHostToDevice, ctx.stream));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

                state->draft_head.payload         = draft_span.data;
                state->draft_head.payload_bytes   = dst_geom.encoded_bytes;
                state->draft_head.qtype           = starlight::QType::Q4G64_F16S;
                state->draft_head.group_size      = 64;
                state->draft_head.shape[0]        = n_draft_local;
                state->draft_head.shape[1]        = 5120;
                state->draft_head.padded_shape[0] = n_draft_local;
                state->draft_head.padded_shape[1] = 5120;
                state->draft_head.ndim            = 2;
                state->draft_head.qdata           = draft_span.data;
                state->draft_head.scales          = static_cast<char*>(draft_span.data) + dst_geom.scale_plane_offset;
                state->draft_head.n               = n_draft_local;
                state->draft_head.k               = 5120;
                state->draft_head.group           = 64;
                state->draft_head.layout          = starlight::QuantLayout::RowSplit;
                state->has_draft_head             = true;
                std::printf("[rank %d] draft output head ready (Q4G64, %d rows, %zu MB)\n", rank, n_draft_local,
                            dst_geom.encoded_bytes / (1024 * 1024));
            } else {
                const auto dst_geom = row_split_geometry(n_draft_local, 5120, 32, 32, 0);
                const DeviceSpan draft_span = state->persistent.alloc_bytes(dst_geom.encoded_bytes, 256);

                std::vector<std::uint8_t> host_sliced(dst_geom.encoded_bytes, 0);
                const char* dh_override = getenv("STARLIGHT_DRAFT_HEAD_FILE");
                if (dh_override != nullptr && dh_override[0] != '\0') {
                    FILE* f = std::fopen(dh_override, "rb");
                    if (f == nullptr) {
                        throw std::runtime_error(std::string("STARLIGHT_DRAFT_HEAD_FILE: cannot open ") +
                                                 dh_override);
                    }
                    if (std::fseek(f, static_cast<long>(rank) * static_cast<long>(dst_geom.encoded_bytes),
                                   SEEK_SET) != 0) {
                        std::fclose(f);
                        throw std::runtime_error("STARLIGHT_DRAFT_HEAD_FILE: seek failed");
                    }
                    const size_t got = std::fread(host_sliced.data(), 1, host_sliced.size(), f);
                    std::fclose(f);
                    if (got != host_sliced.size()) {
                        throw std::runtime_error("STARLIGHT_DRAFT_HEAD_FILE: short read (" +
                                                 std::to_string(got) + " of " +
                                                 std::to_string(host_sliced.size()) + " bytes)");
                    }
                    std::printf("[rank %d] draft output head OVERRIDE from %s (%zu bytes, draft-local rows)\n",
                                rank, dh_override, got);
                } else {
                unsigned char* dst_base = host_sliced.data();
                const unsigned char* src_base = reinterpret_cast<const unsigned char*>(payload.data.data());

                const std::uint64_t row_low_bytes   = dst_geom.groups_per_row * dst_geom.low_bpg;
                const std::uint64_t row_scale_bytes = dst_geom.groups_per_row * 2;

                for (int i = 0; i < n_draft_local; ++i) {
                    const int src_row = state->draft_vocab_ids[static_cast<std::size_t>(rank * n_draft_local + i)];
                    const std::uint64_t src_low_off = static_cast<std::uint64_t>(src_row) * src_geom.groups_per_row * src_geom.low_bpg;
                    const std::uint64_t dst_low_off = static_cast<std::uint64_t>(i) * dst_geom.groups_per_row * dst_geom.low_bpg;
                    std::memcpy(dst_base + dst_low_off, src_base + src_low_off, row_low_bytes);

                    const std::uint64_t src_scale_off = src_geom.scale_plane_offset + static_cast<std::uint64_t>(src_row) * src_geom.groups_per_row * 2;
                    const std::uint64_t dst_scale_off = dst_geom.scale_plane_offset + static_cast<std::uint64_t>(i) * dst_geom.groups_per_row * 2;
                    std::memcpy(dst_base + dst_scale_off, src_base + src_scale_off, row_scale_bytes);
                }
                }

                CUDA_CHECK(cudaMemcpyAsync(draft_span.data, host_sliced.data(), dst_geom.encoded_bytes,
                                           cudaMemcpyHostToDevice, ctx.stream));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

                state->draft_head.payload         = draft_span.data;
                state->draft_head.payload_bytes   = dst_geom.encoded_bytes;
                state->draft_head.qtype           = starlight::QType::W8G32_F16S;
                state->draft_head.group_size      = 32;
                state->draft_head.shape[0]        = n_draft_local;
                state->draft_head.shape[1]        = 5120;
                state->draft_head.padded_shape[0] = n_draft_local;
                state->draft_head.padded_shape[1] = 5120;
                state->draft_head.ndim            = 2;
                state->draft_head.qdata           = draft_span.data;
                state->draft_head.scales          = static_cast<char*>(draft_span.data) + dst_geom.scale_plane_offset;
                state->draft_head.n               = n_draft_local;
                state->draft_head.k               = 5120;
                state->draft_head.group           = 32;
                state->draft_head.layout          = starlight::QuantLayout::RowSplit;
                state->has_draft_head             = true;
                std::printf("[rank %d] draft output head ready (W8G32, %d rows, %zu MB)\n", rank, n_draft_local,
                            dst_geom.encoded_bytes / (1024 * 1024));
            }
        } catch (const std::exception& e) {
            std::cerr << "[rank " << rank << "] failed to load draft output head: " << e.what() << "\n";
        }
    }

    if (!state->draft_vocab_ids.empty()) {
        state->dev_draft_vocab = state->persistent.alloc(DType::I32, {static_cast<int>(state->draft_vocab_ids.size())});
        CUDA_CHECK(cudaMemcpyAsync(state->dev_draft_vocab.data, state->draft_vocab_ids.data(),
                                   state->draft_vocab_ids.size() * sizeof(int), cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        state->dev_draft_vocab_ptr = static_cast<const int*>(state->dev_draft_vocab.data);
    }

    const int n_vocab = head_rows / tp_w;
    const int n_prop_vocab = state->has_draft_head ? (static_cast<int>(state->draft_vocab_ids.size()) / tp_w) : n_vocab;
    const Tp2StageProfile boot_staging_profile{.lanes=lanes, .rows=n_vocab, .proposal_rows=n_prop_vocab,
        .k=k, .k_buf=k_buf, .width=k+1, .capacity_width=k+1, .world=tp_w, .vision=o.vision};
    state->ids       = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_ids, boot_staging_profile);
    state->cpos      = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_cpos, boot_staging_profile);
    state->rpos      = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_rpos, boot_staging_profile);
    state->kvr       = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_kvr, boot_staging_profile);
    state->slt       = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_slt, boot_staging_profile);
    state->hidden    = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_hidden, boot_staging_profile);
    state->logits    = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_logits, boot_staging_profile);
    state->full_logits = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_full_logits, boot_staging_profile);
    state->token     = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_token, boot_staging_profile);
    state->local_val = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_local_val, boot_staging_profile);
    state->local_tok = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_local_tok, boot_staging_profile);

    state->anchor          = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_anchor, boot_staging_profile);
    state->base_pos        = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_base_pos, boot_staging_profile);
    state->ar_pos          = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_ar_pos, boot_staging_profile);
    state->extents         = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_extents, boot_staging_profile);
    state->lengths         = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_lengths, boot_staging_profile);
    state->licensed_counts = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_licensed_counts, boot_staging_profile);
    state->accepted        = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_accepted, boot_staging_profile);
    state->valid_v         = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_valid_v, boot_staging_profile);
    state->kv_rows_v       = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_kv_rows_v, boot_staging_profile);
    state->state_slots     = state->persistent.alloc(DType::I32, {2});

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&state->sample_cfg), sizeof(SamplingConfig)));
    starlight::vram_trace_site("tp2.sample_cfg", sizeof(SamplingConfig));
    {
        SamplingConfig greedy;
        CUDA_CHECK(cudaMemcpy(state->sample_cfg, &greedy, sizeof(SamplingConfig),
                              cudaMemcpyHostToDevice));
    }
    state->accept_ws_bytes =
        k_buf > 0 ? starlight::ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(head_rows, k_buf, k_buf,
                                                                                        1, 1)
              : 0;

    {
        const std::int32_t max_lanes = static_cast<std::int32_t>(std::max(1, state->lanes));
        const std::size_t batched_accept_need =
            k_buf > 0 ? starlight::ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                            head_rows, k_buf, k_buf, 1, max_lanes)
                      : 0;
        const std::size_t sampling_need =
            starlight::ops::sampling_workspace_capacity_bytes(head_rows, 1, max_lanes) +
            state->accept_ws_bytes + batched_accept_need;
        if (state->work.capacity() < sampling_need) {
            throw std::invalid_argument(
                "tp2: workspace_bytes too small for the batched sampling profile "
                "(sampling_workspace_capacity_bytes at max_concurrency + speculative "
                "accept capacity)");
        }
    }

    int ext    = k_buf;
    int valid  = k_buf + 1;
    int zero   = 0;
    int zero_pair[2] = {0, 0};
    int one    = 1;
    CUDA_CHECK(cudaMemcpyAsync(state->extents.data, &ext, sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(state->valid_v.data, &valid, sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(state->kv_rows_v.data, &zero, sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(state->state_slots.data, zero_pair, sizeof(int) * 2,
                               cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(state->kvr.data, &zero, sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(state->slt.data, &zero, sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(state->lengths.data, &one, sizeof(int), cudaMemcpyHostToDevice,
                               ctx.stream));
    if (mtp) {
        state->ar_hidden  = state->persistent.alloc(DType::BF16, {5120, 1});
        state->mtp_logits = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_mtp_logits, boot_staging_profile);
        CUDA_CHECK(cudaMemset(state->mtp_logits.data, 0, state->mtp_logits.bytes()));
        state->drafts1    = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_drafts1, boot_staging_profile);
        state->d0         = state->drafts1.slice(0, 0, 1);
        if (k_buf > 1) {
            state->ar_drafts.resize(k_buf - 1);
            state->ar_mhs.resize(k_buf - 1);
            for (int i = 1; i < k_buf; ++i) {
                state->ar_drafts[i - 1] = state->drafts1.slice(0, i, 1);
                state->ar_mhs[i - 1]    = state->persistent.alloc(DType::BF16, {5120, 1});
            }
        }
        state->verify_ids      = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_verify_ids, boot_staging_profile);
        state->verify_pos      = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_verify_pos, boot_staging_profile);
        state->verify_rope     = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_verify_rope, boot_staging_profile);
        state->verify_hidden   = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_verify_hidden, boot_staging_profile);
        state->verify_logits   = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_verify_logits, boot_staging_profile);
        state->verify_logits_full = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_verify_logits_full, boot_staging_profile);
        state->target_tokens   = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_target_tokens, boot_staging_profile);
        state->licensed        = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_licensed, boot_staging_profile);
        state->alignment_ids   = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_alignment_ids, boot_staging_profile);
        state->alignment_hidden = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_alignment_hidden, boot_staging_profile);
        state->next_extents    = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_next_extents, boot_staging_profile);
        state->remaining_budgets = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_remaining_budgets, boot_staging_profile);
        state->updated_frontiers = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_updated_frontiers, boot_staging_profile);
        state->rope_deltas     = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_rope_deltas, boot_staging_profile);
        state->proposal_logits = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_proposal_logits, boot_staging_profile);
        CUDA_CHECK(cudaMemset(state->proposal_logits.data, 0, state->proposal_logits.bytes()));

        const int steps = std::max(k_buf - 1, 1);
        state->ar_positions      = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_ar_positions, boot_staging_profile);
        state->ar_rope_positions = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_ar_rope_positions, boot_staging_profile);
        state->ar_valid_columns  = tp2_stage_tensor(state->staging, Tp2StageBuffer::boot_ar_valid_columns, boot_staging_profile);

        int budget = 8192;
        CUDA_CHECK(cudaMemcpyAsync(state->rope_deltas.data, &zero, sizeof(int),
                                   cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(state->remaining_budgets.data, &budget, sizeof(int),
                                   cudaMemcpyHostToDevice, ctx.stream));
    }
    return state;
}

}

void TpBackend::launch_draft_head(const TpRankState& st, const Tensor& hid, Tensor& logits, cudaStream_t s) {
    if (const char* e = getenv("STARLIGHT_DRAFT_DBG")) {
        if (e[0] == '1' || e[0] == '2') {
            std::fprintf(stderr,
                         "[DDBG] rank=%d hid ne={%lld,%lld} data=%p logits ne={%lld,%lld}\n",
                         st.ctx.device == 0 ? 0 : 1,
                         static_cast<long long>(hid.ne[0]), static_cast<long long>(hid.ne[1]),
                         hid.data,
                         static_cast<long long>(logits.ne[0]), static_cast<long long>(logits.ne[1]));
            if (e[0] == '2') { std::fflush(stderr); }
        }
    }
    if (st.has_draft_head) {
        if (st.draft_head.qtype == starlight::QType::W8G32_F16S) {
            starlight::ops::detail::launch_w8_simt_r8_c4(hid, st.draft_head, logits, s);
        } else if (st.draft_head.qtype == starlight::QType::Q4G64_F16S) {
            starlight::ops::detail::launch_q4_simt_r8_c4(hid, st.draft_head, logits, s);
        } else {
            starlight::ops::linear(hid, st.draft_head, logits, s);
        }
    } else {
        starlight::ops::linear(hid, *st.text->lm_head(), logits, s);
    }
}

std::size_t TpBackend::planned_decoder_state_bytes(const TpBackendOptions& options, int world,
                                                   int lanes, int cap_tokens) {
    LayoutBuilder dry;
    (void)plan_decoder_state(dry, tp2_decoder_state_spec(options, world, std::max(1, lanes), cap_tokens));
    return dry.finish(256);
}

std::uint64_t TpBackend::planned_lane_state_bytes(const TpBackendOptions& options, int world,
                                                  int lanes) {
    if (lanes <= 1) { return 0; }
    constexpr int kCapLo = 2048;
    constexpr int kCapHi = 4096;
    static_assert(kCapLo % starlight::kPagedKVPageSize == 0 && kCapHi % starlight::kPagedKVPageSize == 0,
                  "plan caps must be whole pages");
    const std::uint64_t one_lo  = planned_decoder_state_bytes(options, world, 1, kCapLo);
    const std::uint64_t one_hi  = planned_decoder_state_bytes(options, world, 1, kCapHi);
    const std::uint64_t many_hi = planned_decoder_state_bytes(options, world, lanes, kCapHi);
    const std::uint64_t one_lane_kv = (one_hi - one_lo) * kCapHi / (kCapHi - kCapLo);
    const std::uint64_t grown       = many_hi - one_hi;
    const std::uint64_t kv_part     = static_cast<std::uint64_t>(lanes - 1) * one_lane_kv;
    return grown > kv_part ? grown - kv_part : 0;
}

std::uint64_t TpBackend::planned_base_state_excess_bytes(const TpBackendOptions& options, int world,
                                                         std::uint64_t base_charged_bytes) {
    constexpr int kCapLo = 2048;
    constexpr int kCapHi = 4096;
    static_assert(kCapLo % starlight::kPagedKVPageSize == 0 && kCapHi % starlight::kPagedKVPageSize == 0,
                  "plan caps must be whole pages");
    const std::uint64_t one_lo      = planned_decoder_state_bytes(options, world, 1, kCapLo);
    const std::uint64_t one_hi      = planned_decoder_state_bytes(options, world, 1, kCapHi);
    const std::uint64_t one_lane_kv = (one_hi - one_lo) * kCapHi / (kCapHi - kCapLo);
    const std::uint64_t non_kv      = one_hi > one_lane_kv ? one_hi - one_lane_kv : 0;
    return non_kv > base_charged_bytes ? non_kv - base_charged_bytes : 0;
}

TpBackend::PlannedBootCache TpBackend::planned_boot_cache(const TpBackendOptions& options, int world) {
    PlannedBootCache out;
    if (!options.prefix_cache) { return out; }
    const auto granule_up = [&out](std::uint64_t v) {
        return (v + out.granule_bytes - 1) / out.granule_bytes * out.granule_bytes;
    };
    constexpr int kCapLo = 2048;
    constexpr int kCapHi = 4096;
    static_assert(kCapLo % starlight::kPagedKVPageSize == 0 && kCapHi % starlight::kPagedKVPageSize == 0,
                  "plan caps must be whole pages");
    const DecoderStateSpec spec_hi = tp2_decoder_state_spec(options, world, 1, kCapHi);
    out.gdn_slab_bytes = granule_up(gdn_ckpt_slab_geometry(spec_hi.linear_attention).total);
    if (!spec_hi.enable_mtp) { return out; }
    out.sidecar_bytes = granule_up(mtp_ckpt_hid_bytes());
    const auto mtp_park_bytes = [&](int cap, std::uint64_t& tensors) {
        LayoutBuilder dry;
        const DecoderStateLayout lay = plan_decoder_state(dry, tp2_decoder_state_spec(options, world, 1, cap));
        if (!lay.mtp_kv) { tensors = 0; return std::uint64_t{0}; }
        tensors = lay.mtp_kv->pool.planes.size() + (lay.mtp_kv->kvarn_scales ? 1 : 0);
        return static_cast<std::uint64_t>(lay.mtp_kv->pool.payload_bytes()) +
               (lay.mtp_kv->kvarn_scales ? static_cast<std::uint64_t>(lay.mtp_kv->kvarn_scales->region.bytes)
                                         : std::uint64_t{0});
    };
    std::uint64_t tensors_lo = 0, tensors_hi = 0;
    const std::uint64_t park_lo = mtp_park_bytes(kCapLo, tensors_lo);
    const std::uint64_t park_hi = mtp_park_bytes(kCapHi, tensors_hi);
    out.park_bytes_per_token = park_hi > park_lo ? (park_hi - park_lo) / (kCapHi - kCapLo) : 0;
    out.park_tensors         = tensors_hi;
    return out;
}

void TpBackend::validate_media_request(const PreparedPromptData& prompt,
                                        const VisionControl& control) const {
    if (!options_.vision) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!prompt.has_media() || control.items.empty() ||
        control.items.size() != prompt.vision_items.size() ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("media request carries inconsistent Vision items");
    }
    const std::size_t tokens = prompt.token_ids.size();
    if (tokens == 0 || prompt.positions.size() != 3 * tokens || prompt.token_types.size() != tokens) {
        throw std::invalid_argument("multimodal positions must have shape [3,T]");
    }
    const std::size_t work_capacity = ranks_.front()->work.capacity();
    std::uint32_t previous_end      = 0;
    for (std::size_t i = 0; i < control.items.size(); ++i) {
        const auto& item = control.items[i];
        if (item.scatter_indices.empty()) {
            throw std::invalid_argument("vision item has no Text consumer columns");
        }
        if (!prompt.media_payloads[i]) {
            throw std::invalid_argument("vision item has no patch payload");
        }
        const auto first = static_cast<std::uint32_t>(item.scatter_indices.front());
        const auto last  = static_cast<std::uint32_t>(item.scatter_indices.back());
        if (first < previous_end) {
            throw std::invalid_argument("vision item consumer spans overlap");
        }
        if (static_cast<std::size_t>(last) + 1 > tokens) {
            throw std::invalid_argument("vision item consumer span exceeds prompt");
        }
        if (item.merged_count > options_.vision_max_tokens) {
            throw starlight::RequestError(
                starlight::RequestErrorKind::MediaBudgetExceeded,
                "a picture needs " + std::to_string(item.merged_count) +
                    " vision tokens; this server accepts at most " +
                    std::to_string(options_.vision_max_tokens) + " per item");
        }
        if (runtime::schedule::VisionContext::workspace_bytes(item) > work_capacity) {
            throw starlight::RequestError(
                starlight::RequestErrorKind::MediaBudgetExceeded,
                "a picture exceeds the vision workspace of this server (" +
                    std::to_string(work_capacity / (1024U * 1024U)) + " MiB per rank)");
        }
        previous_end = last + 1;
    }
}

static int d2_mb_band_cols_for_profile(WeightsProfile profile) {
    switch (profile) {
    case WeightsProfile::Qwen36Nvfp4:
    case WeightsProfile::Qwen38Nvfp4:
        return starlight::ops::dflash2_batch_verify_band_max_t();
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return starlight::ops::small_t_mma_max_t();
    }
    return 0;
}

int TpBackend::dflash2_mb_band_cols(const std::string& artifact_path) {
    try {
        const Reader reader(artifact_path);
        return d2_mb_band_cols_for_profile(starlight::targets::qwen3_6_27b::Package::resolve_weights(reader.identity()));
    } catch (const std::exception&) {
        return 0;
    }
}

std::unique_ptr<TpBackend> TpBackend::create(const std::string& artifact_path,
                                             TpBackendOptions options) {
    std::unique_ptr<DFlash2Sidecar> d2_sidecar;
    if (options.speculative_backend == SpeculativeBackend::DFlash2) {
        if (options.dflash2_sidecar.empty()) {
            throw std::invalid_argument(
                "DFlash2 backend: no sidecar path. The serve/cli gate "
                "3035b914 is the front door; this is the backend-level twin, so a "
                "hand-built TpBackendOptions cannot start an unbound drafter.");
        }
        d2_sidecar = std::make_unique<DFlash2Sidecar>(options.dflash2_sidecar);
    }

    auto reader = std::make_unique<Reader>(artifact_path);
    auto binder = std::make_unique<starlight::artifact::Binder>(*reader);
    const WeightsProfile profile = starlight::targets::qwen3_6_27b::Package::resolve_weights(reader->identity());
    if (options.speculative_backend == SpeculativeBackend::DFlash2 && options.d2_mb_band_cols == 0) {
        options.d2_mb_band_cols = d2_mb_band_cols_for_profile(profile);
    }
    const bool allow_nvfp4_tp2 = std::getenv("STARLIGHT_ALLOW_NVFP4_TP2") != nullptr;
    const bool groupwise_ok =
        profile == WeightsProfile::Qwen36GroupwiseInt || profile == WeightsProfile::Qwen38GroupwiseInt;
    const bool nvfp4_ok = allow_nvfp4_tp2 &&
        (profile == WeightsProfile::Qwen36Nvfp4 || profile == WeightsProfile::Qwen38Nvfp4);
    if (!groupwise_ok && !nvfp4_ok) {
        throw std::runtime_error(allow_nvfp4_tp2
            ? "TpBackend: unexpected profile for NVFP4-weights validation"
            : "TpBackend: expected Qwen3.6-27B or Qwen3.8-27B groupwise-int artifact "
              "(NVFP4-weights TP2 loading is validation-gated via STARLIGHT_ALLOW_NVFP4_TP2=1)");
    }

    const auto load_plan = bind_artifact(
        *binder, profile,
        StartupFeatures{.vision = options.vision,
                        .speculative = (options.mtp_k > 0 &&
                                        options.speculative_backend != SpeculativeBackend::DFlash2)
                                           ? SpeculativeBackend::Mtp
                                           : SpeculativeBackend::None,
                        .proposal_head = ProposalHead::Full});
    const BindingPlan& bindings = load_plan.bindings;
    if (d2_sidecar) { d2_sidecar->require_vocab_space(bindings.vocab_domain.rows); }
    std::printf("artifact: %zu objects, %zu MB device total\n",
                static_cast<std::size_t>(load_plan.materialization.object_count),
                load_plan.materialization.device_capacity_bytes / (1024 * 1024));
    for (const auto& row : load_plan.consumed_provenance) {
        std::printf("[tp2] load: provenance %s (R4-32(a) consumed-with-verdict)\n",
                    row.c_str());
    }

    const int backend_world = static_cast<int>(options.devices.size());
    if (backend_world < 2) {
        static const bool allow_w1 = [] {
            const char* v = std::getenv("STARLIGHT_TP_ALLOW_WORLD1");
            return v != nullptr && v[0] == '1';
        }();
        if (!allow_w1 || backend_world < 1) {
            throw std::runtime_error(
                "TpBackend: world=" + std::to_string(backend_world) + " has no peer rank to reduce "
                "with; TP requires >=2 devices. Refusing before any device work — capability, not capacity.");
        }
    }
    auto group = std::make_unique<starlight::multi_gpu::TpGroup>(
        starlight::multi_gpu::TpGroupOptions{.devices = options.devices});
    std::vector<std::unique_ptr<TpRankState>> ranks;
    std::vector<std::size_t> rank_vrams(backend_world, 0);
    ranks.reserve(backend_world);
    for (int r = 0; r < backend_world; ++r) {
        ranks.push_back(make_rank(options, group->ctx(r), *reader, bindings,
                                  load_plan.materialization.host_mapped_objects, *group, r,
                                  rank_vrams[r]));
    }
    TpRankState* const rank0_raw = ranks.empty() ? nullptr : ranks[0].get();
    const std::size_t vram0 = rank_vrams[0];
    (void)rank_vrams;

    if (d2_sidecar) {
        for (int r = 0; r < backend_world; ++r) {
            TpRankState& st = *ranks[static_cast<std::size_t>(r)];
            cudaSetDevice(st.ctx.device);
            const std::uint64_t row_bytes   = d2_sidecar->total_row_bytes();
            const std::uint64_t align_slack =
                256ULL * static_cast<std::uint64_t>(d2_sidecar->tensors().size());
            const std::size_t bytes = static_cast<std::size_t>(row_bytes + align_slack);
            st.dflash2_weight_backing = starlight::DeviceBuffer(bytes);
            cudaPointerAttributes d2_attr{};
            CUDA_CHECK(cudaPointerGetAttributes(&d2_attr, st.dflash2_weight_backing.p));
            if (d2_attr.device != st.ctx.device) {
                throw std::logic_error(
                    "DFlash2 2b-i: rank " + std::to_string(r) + "'s weight backing landed on " +
                    std::to_string(d2_attr.device) + " but the rank is on " +
                    std::to_string(st.ctx.device) + " — the device-current call before the "
                    "allocation is not doing what the comment claims");
            }
            st.dflash2_weight_arena   = std::make_unique<DeviceArena>(
                DeviceSpan{st.dflash2_weight_backing.p, st.dflash2_weight_backing.bytes});
            bind_dflash2_modelview(*d2_sidecar, st.model->runtime, *st.dflash2_weight_arena);
            std::printf("[rank %d] dflash2 weights: %zu MiB rows bound on device %d "
                        "(arena %zu/%zu B, %zu rows)\n",
                        r, static_cast<std::size_t>(row_bytes >> 20), st.ctx.device,
                        st.dflash2_weight_arena->used(), st.dflash2_weight_arena->capacity(),
                        d2_sidecar->tensors().size());
            std::fflush(stdout);
        }
        d2_sidecar.reset();
    }

    std::string model_id = reader->identity().model_id;
    FrontendResources frontend_res = rank0_raw->model->frontend;

    auto plan_copy = std::make_unique<BindingPlan>(bindings);

    std::shared_ptr<MtpNgramMod> ngram_pool;
    if (options.mtp_ngram_mod) {
        ngram_pool = std::make_shared<MtpNgramMod>(24, 4194304);
        if (!options.ngram_mod_seed.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::size_t replayed = starlight::runtime::tp2::load_ngram_seed(
                *ngram_pool, options.ngram_mod_seed, bindings.vocab_domain.valid);
            const auto t1 = std::chrono::steady_clock::now();
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::printf(
                "[ngram-seed] loaded %zu tokens from %s in %lld ms; pool used=%zu/%zu "
                "(%zu B, n=%zu)\n",
                replayed, options.ngram_mod_seed.c_str(), static_cast<long long>(ms),
                ngram_pool->get_used(), ngram_pool->size(), ngram_pool->size_bytes(),
                ngram_pool->get_n());
        }
    }

    reader.reset();

    std::vector<int>* draft_vocab_ptr = rank0_raw ? &rank0_raw->draft_vocab_ids : nullptr;
    auto backend = std::unique_ptr<TpBackend>(new TpBackend(
        options, std::move(group),
        nullptr, std::move(plan_copy), std::move(ranks),
        std::move(model_id), std::move(frontend_res), vram0, std::move(ngram_pool)));
    if (const char* vdir = std::getenv("STARLIGHT_VOCAB_COUNT_DIR")) {
        if (vdir[0] != '\0' && draft_vocab_ptr && !draft_vocab_ptr->empty()) {
            backend->vocab_counter.init(bindings.vocab_domain.rows, draft_vocab_ptr, vdir);
        }
    }
    return backend;
}

TpBackend::TpBackend(TpBackendOptions options,
                     std::unique_ptr<starlight::multi_gpu::TpGroup> group,
                     std::unique_ptr<Reader> reader,
                     std::unique_ptr<BindingPlan> plan,
                     std::vector<std::unique_ptr<TpRankState>> ranks,
                     std::string model_id,
                     FrontendResources frontend_resources,
                     std::size_t vram_bytes,
                     std::shared_ptr<MtpNgramMod> ngram_pool)
    : options_(std::move(options)),
      group_(std::move(group)),
      reader_(std::move(reader)),
      plan_(std::move(plan)),
      ranks_(std::move(ranks)),
      model_id_(std::move(model_id)),
      frontend_resources_(std::move(frontend_resources)),
      vram_capacity_bytes_(vram_bytes),
      ngram_mod_pool_(std::move(ngram_pool)) {}

TpBackend::~TpBackend() {
    vocab_counter.flush("shutdown");
    auto free_rank = [](TpRankState& st) {
        if (st.sample_cfg) {
            cudaFree(st.sample_cfg);
            st.sample_cfg = nullptr;
        }
        for (auto& entry : st.lane_cache) {
            if (entry.gdn_ckpt_slab != nullptr) {
                cudaFree(entry.gdn_ckpt_slab);
                entry.gdn_ckpt_slab       = nullptr;
                entry.gdn_ckpt_slab_bytes = 0;
            } else {
                for (Tensor& t : entry.gdn_ckpt_conv) { if (t.data != nullptr) { cudaFree(t.data); } }
                for (Tensor& t : entry.gdn_ckpt_rec) { if (t.data != nullptr) { cudaFree(t.data); } }
            }
            entry.gdn_ckpt_conv.clear();
            entry.gdn_ckpt_rec.clear();
        }
        for (int t = 0; t < 5; ++t) {
            if (st.mtp_arena.plane[t] != nullptr) { cudaFree(st.mtp_arena.plane[t]); st.mtp_arena.plane[t] = nullptr; }
            if (st.mtp_arena.stage[t] != nullptr) { cudaFree(st.mtp_arena.stage[t]); st.mtp_arena.stage[t] = nullptr; }
        }
        st.mtp_arena.on = false;
    };
    for (auto& st : ranks_) {
        if (st) { free_rank(*st); }
    }
}

std::size_t TpBackend::vram_per_rank_bytes() const noexcept {
    return vram_capacity_bytes_;
}

starlight::runtime::tp2::Tp2PoolGeometry TpBackend::pool_geometry() const noexcept {
    return tp2_options_pool_geometry(options_);
}

std::uint32_t TpBackend::request_pool_pages(std::size_t prompt_tokens, int max_output_tokens, int max_context) const noexcept {
    const starlight::runtime::tp2::Tp2PoolGeometry g = pool_geometry();
    return starlight::runtime::tp2::tp2_request_pages(static_cast<std::uint32_t>(prompt_tokens), max_output_tokens > 0 ? static_cast<std::uint32_t>(max_output_tokens) : 0U,
                                                      max_context > 0 ? static_cast<std::uint32_t>(max_context) : 0U, g.slack_tokens, g.row_pages);
}

int TpBackend::prefix_context_tokens() const noexcept {
    const starlight::runtime::tp2::Tp2PoolGeometry g = pool_geometry();
    return g.shared ? static_cast<int>(g.chat_tokens_max) : options_.max_context;
}

std::uint32_t TpBackend::kv_capacity_tokens() const noexcept {
    return pool_geometry().chat_tokens_max;
}

static bool mb_slotdbg();
static std::uint64_t pg_gdn_entry_hash(const LaneCacheEntry& e, cudaStream_t s);
static std::uint64_t pg_gdn_slot_hash(const starlight::LinearAttentionStatePool& gdn,
                                      std::int32_t slot, cudaStream_t s,
                                      std::size_t sub_bytes);
static std::uint64_t pg_snap_payload_hash(const starlight::ops::KvarnPrefixSnapshot& snap,
                                          cudaStream_t s);

template <class Fill>
static void upload_penalty_counts(std::int32_t* dst, cudaStream_t s, Fill&& fill) {
    std::vector<std::int32_t> dense;
    fill([&](int word, int times) {
        if (dense.empty()) { dense.assign(248320, 0); }
        dense[static_cast<std::size_t>(word)] = times;
    });
    if (!dense.empty()) { CUDA_CHECK(cudaMemcpyAsync(dst, dense.data(), dense.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, s)); }
}

static void arm_first_token_sampling(TpRankState& st, const decltype(TpRequestConfig::sampling)& sampling, cudaStream_t s) {
    starlight::ops::SamplingConfig host_cfg;
    host_cfg.temperature       = sampling.temperature;
    host_cfg.top_k             = sampling.top_k;
    host_cfg.top_p             = sampling.top_p;
    host_cfg.min_p             = sampling.min_p;
    host_cfg.presence_penalty  = sampling.presence_penalty;
    host_cfg.frequency_penalty = sampling.frequency_penalty;
    host_cfg.seed              = sampling.seed;
    host_cfg.token_counts      = nullptr;
    CUDA_CHECK(cudaMemcpyAsync(st.sample_cfg, &host_cfg, sizeof(starlight::ops::SamplingConfig), cudaMemcpyHostToDevice, s));
    st.text->set_sampling(st.sample_cfg);
    st.text->set_prefill_sampled(sampling.temperature > 0.0f);
}

static void tp2_build_media_session(TpRankState& st, const TpRequestConfig& req,
                                    std::optional<PreparedPromptData>& prompt,
                                    runtime::VisionPrefillPlan& plan,
                                    std::unique_ptr<runtime::schedule::VisionPrefillSession>& vision) {
    if (st.vision_out.p == nullptr) {
        throw std::logic_error("tp2 media request reached a rank booted without --vision");
    }
    prompt.emplace(*req.media);
    plan.control      = req.media_control;
    const auto& items = req.media_control->items;
    for (std::size_t i = 0; i < items.size(); ++i) {
        plan.uses.push_back(runtime::VisionUseSpan{
            static_cast<std::uint32_t>(items[i].scatter_indices.front()),
            static_cast<std::uint32_t>(items[i].scatter_indices.back()) + 1U,
            static_cast<std::uint32_t>(i)});
    }
    vision = std::make_unique<runtime::schedule::VisionPrefillSession>(
        st.ctx, st.model->runtime, st.work, *prompt, plan,
        starlight::runtime::TransientRegion{static_cast<std::byte*>(st.vision_out.p),
                                         st.vision_out.bytes, 256});
}

[[nodiscard]] static bool d2_host_kv_env_enabled();

static std::uint32_t lane_pool_request_pages(const TpBackend& backend, const TpRequestConfig& req) {
    return backend.request_pool_pages(req.prompt_tokens.size(), req.max_output_tokens, req.max_context);
}

static void lane_pool_park_victim(TpBackend& backend, TpRankState& st, cudaStream_t s, int rank, std::size_t v, bool mtp_run) {
    if (backend.options().host_kv_mib == 0 || !d2_host_kv_env_enabled() || v >= st.lane_cache.size()) { return; }
    HostKvNet& net = host_kv_net(rank);
    net.ensure(backend.options().host_kv_mib, backend.options().host_state_slots, backend.options().host_kv_min_pages, rank);
    if (!net.ready()) { return; }
    const LaneCacheEntry& e = st.lane_cache[v];
    const std::size_t min_tokens = static_cast<std::size_t>(net.min_pages) * 64;
    if (!e.cache_valid || !host_kv_lane_parkable(e.gdn_ckpt_valid, e.gdn_ckpt_token_count, e.cached_tokens.size(), min_tokens)) { return; }
    if (net.holds_lane_checkpoint(e.cached_tokens, e.gdn_ckpt_token_count, mtp_run)) { return; }
    const std::size_t before = net.entries.size();
    net.park(st, s, rank, 0, true, static_cast<int>(v), mtp_run);
    if (rank == 0) {
        std::fprintf(stderr, "[pool] lane %zu's chat (%zu tokens up to its checkpoint) went to the RAM copy before its pages are given to another chat (%zu saved chats)\n", v,
                     static_cast<std::size_t>(e.gdn_ckpt_token_count), net.entries.size() >= before ? net.entries.size() : before);
    }
}

[[nodiscard]] static bool lane_pool_take_begin(TpBackend& backend, TpRankState& st, cudaStream_t s, int rank, std::size_t lane, std::uint32_t want_pages,
                                               const std::vector<starlight::runtime::tp2::LaneKind>& kinds, const std::vector<std::uint32_t>& carry_cap, bool mtp_run, std::string* why) {
    using namespace starlight::runtime::tp2;
    if (!st.pool_shared) { return true; }
    const std::size_t S = static_cast<std::size_t>(st.lanes);
    if (lane >= S || kinds.size() < S || carry_cap.size() < S || S > kLanePoolMaxLanes) {
        if (why) { *why = "the lane plan was given a lane it does not hold"; }
        return false;
    }
    std::array<LanePoolLane, kLanePoolMaxLanes> in{};
    for (std::size_t i = 0; i < S; ++i) {
        const LaneCacheEntry& e = st.lane_cache[i];
        LanePoolLane& l = in[i];
        l.kind            = i == lane ? LaneKind::Running : kinds[i];
        l.held_text       = lane_pool_alloc(st, i).page_entitlement();
        l.held_backend    = st.mtp_pool_shared ? lane_pool_mtp_alloc(st, i).page_entitlement() : 0U;
        const std::size_t ledger = e.cache_valid ? e.cached_tokens.size() : 0;
        l.retained_tokens = static_cast<std::uint32_t>(ledger);
        l.retained_text   = starlight::runtime::kv_pages_for_tokens(static_cast<std::uint32_t>(ledger));
        if (kinds[i] == LaneKind::Assigned && l.retained_text > carry_cap[i]) { l.retained_text = carry_cap[i]; }
        l.last_used       = e.last_used;
    }
    const LanePoolGeometry geo{.text_pool_pages = st.pool_pages, .backend_pool_pages = st.mtp_pool_shared ? st.pool_pages : 0U, .row_pages = st.pool_row_pages};
    const std::uint32_t want_eff = std::max(want_pages, in[lane].held_text);
    const LanePoolPlan plan = lane_pool_plan_take(geo, std::span<const LanePoolLane>(in.data(), S), lane, KvLanePages{want_eff, st.mtp_pool_shared ? want_eff : 0U});
    if (plan.verdict != KvAdmission::Admit && plan.verdict != KvAdmission::AdmitAfterEviction) {
        if (why) {
            *why = std::string("lane ") + std::to_string(lane) + " needs " + std::to_string(plan.numbers.want_pages) + " pages of the pool's " + std::to_string(plan.numbers.pool_pages) + " (a chat holds at most " +
                   std::to_string(plan.numbers.row_pages) + "); " + std::to_string(plan.numbers.free_pages) + " are free and " + std::to_string(plan.numbers.reclaimable_pages) + " more are held by chats nobody writes: " +
                   (plan.verdict == KvAdmission::Wait ? "the chats that write hold the rest" : "more than the pool owns");
        }
        return false;
    }
    for (std::size_t v = 0; v < S; ++v) {
        if (((plan.evict_mask >> v) & 1U) == 0U) { continue; }
        lane_pool_park_victim(backend, st, s, rank, v, mtp_run);
        LaneCacheEntry& e = st.lane_cache[v];
        if (rank == 0) {
            std::fprintf(stderr, "[pool] lane %zu gave up the chat it retained (%zu tokens, %u pages) so that lane %zu can take %u pages (the pool owns %u)\n", v, e.cache_valid ? e.cached_tokens.size() : std::size_t{0},
                         in[v].held_text, lane, want_eff, st.pool_pages);
        }
        e.cache_valid             = false;
        e.kvarn_prefix_snap.valid = false;
    }
    for (std::size_t i = 0; i < S; ++i) {
        PagedKVAllocation& a = lane_pool_alloc(st, i);
        const std::uint32_t target = plan.target[i].text;
        if (target < a.page_entitlement()) {
            a.trim_pages(target);
            a.set_page_entitlement(target);
        }
    }
    for (std::size_t i = 0; i < S; ++i) {
        PagedKVAllocation& a = lane_pool_alloc(st, i);
        const std::uint32_t target = plan.target[i].text;
        if (target > a.page_entitlement()) {
            a.set_page_entitlement(target);
            a.materialize_pages(target, s);
        }
    }
    if (st.mtp_pool_shared) {
        for (std::size_t i = 0; i < S; ++i) {
            PagedKVAllocation& a = lane_pool_mtp_alloc(st, i);
            const std::uint32_t target = plan.target[i].backend;
            if (target < a.page_entitlement()) {
                a.trim_pages(std::min(target, a.mapped_page_count()));
                a.set_page_entitlement(target);
            }
        }
        for (std::size_t i = 0; i < S; ++i) {
            PagedKVAllocation& a = lane_pool_mtp_alloc(st, i);
            const std::uint32_t target = plan.target[i].backend;
            if (target > a.page_entitlement()) {
                a.set_page_entitlement(target);
                a.materialize_pages(target, s);
            }
        }
        mtp_arena_relayout(st, s, rank);
    }
    if (rank == 0 && want_eff > in[lane].held_text) {
        std::fprintf(stderr, "[pool] lane %zu took %u pages (had %u); the pool owns %u\n", lane, want_eff, in[lane].held_text, st.pool_pages);
    }
    return true;
}

static void lane_pool_take_end(TpRankState& st, cudaStream_t s, int rank, std::size_t lane, std::uint32_t want_pages) {
    if (!st.pool_shared || lane >= static_cast<std::size_t>(st.lanes)) { return; }
    PagedKVAllocation& a = lane_pool_alloc(st, lane);
    if (a.page_entitlement() > want_pages) {
        a.trim_pages(std::min(want_pages, a.mapped_page_count()));
        a.set_page_entitlement(want_pages);
        if (st.mtp_pool_shared) {
            PagedKVAllocation& m = lane_pool_mtp_alloc(st, lane);
            if (m.page_entitlement() > want_pages) {
                m.trim_pages(std::min(want_pages, m.mapped_page_count()));
                m.set_page_entitlement(want_pages);
            }
        }
        mtp_arena_relayout(st, s, rank);
    }
}



static bool pg_enabled() {
    static const bool on = (std::getenv("STARLIGHT_D2_PHASEGATE") != nullptr);
    return on;
}
static std::uint64_t pg_fnv(const void* data, std::size_t bytes,
                            std::uint64_t h = 0xcbf29ce484222325ULL) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 0x100000001b3ULL; }
    return h;
}
static void pg_emitf(int step, const char* phase, int rank, std::uint64_t h,
                     const char* fmt, ...) __attribute__((format(printf, 5, 6)));
static void pg_emitf(int step, const char* phase, int rank, std::uint64_t h,
                     const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "PG step=%d phase=%s rank=%d h=%016llx extra=%s\n",
                 step, phase, rank, static_cast<unsigned long long>(h), buf);
    std::fflush(stderr);
}

[[maybe_unused]] static bool mb_slotdbg() { return getenv("STARLIGHT_MB_SLOTDBG") != nullptr; }

static std::string slotdbg_pages(const PagedKVCacheView& view, std::uint32_t layers,
                                 const PagedKVCacheView* mtp, int K, cudaStream_t s,
                                 std::string* guard) {
    char hex[32];
    std::string out;
    if (K <= 0 || layers == 0 || !view.valid()) { return "n/a"; }
    const PagedKVLayerView lv0 = view.layer_view(0);
    std::vector<std::int32_t> bt(static_cast<std::size_t>(K), -1);
    if (lv0.host_block_table != nullptr) {
        for (int p = 0; p < K; ++p) { bt[static_cast<std::size_t>(p)] = lv0.host_block_table[p]; }
    } else {
        const std::size_t n = static_cast<std::size_t>(K) * sizeof(std::int32_t);
        if (static_cast<std::size_t>(lv0.block_table.ne[0]) < static_cast<std::size_t>(K)) {
            *guard = "block-table extent < K";
            return "?";
        }
        CUDA_CHECK(cudaMemcpyAsync(bt.data(), lv0.block_table.data, n, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    std::vector<std::int32_t> sel;
    static const char* const pages_all = getenv("STARLIGHT_MB_PAGES_ALL");
    static const bool all_layers = pages_all != nullptr;
    static const bool fold_codes  = pages_all == nullptr || pages_all[0] != '3';
    static const bool fold_scales = pages_all == nullptr || pages_all[0] != '2';
    if (all_layers) {
        for (std::uint32_t l = 0; l < layers; ++l) { sel.push_back(static_cast<std::int32_t>(l)); }
    } else {
        sel.push_back(0);
        if (layers > 2) { sel.push_back(static_cast<std::int32_t>(layers / 2) - 1);
                          sel.push_back(static_cast<std::int32_t>(layers / 2)); }
        if (layers > 1) { sel.push_back(static_cast<std::int32_t>(layers) - 1); }
    }
    std::vector<std::uint8_t> buf;
    auto fold_plane_page = [&](const Tensor& plane, std::int32_t phys, std::uint64_t& h) {
        if (plane.data == nullptr || plane.ne[3] == 0) { return; }
        if (phys < 0 || phys >= plane.ne[3]) { h ^= 0xBADC0FFEULL; return; }
        const std::size_t n = static_cast<std::size_t>(plane.nb[3]);
        buf.resize(n);
        CUDA_CHECK(cudaMemcpyAsync(buf.data(),
                                   static_cast<const unsigned char*>(plane.data) +
                                       static_cast<std::size_t>(phys) * n,
                                   n, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        h = pg_fnv(buf.data(), n, h);
    };
    auto fold_scale_page = [&](const Tensor& sc, std::uint32_t L, std::int32_t phys,
                               std::uint32_t heads, std::uint64_t& h) {
        if (sc.data == nullptr || phys < 0) { return; }
        const MtpKvarnScaleGeom geom = mtp_kvarn_scale_geom(sc);
        for (std::uint32_t hd = 0; hd < heads; ++hd) {
            buf.resize(geom.tile);
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), static_cast<const unsigned char*>(sc.data) + starlight::runtime::tp2::host_kv_scale_tile_src(geom.elem, geom.stride, sc.ne[0], static_cast<std::int32_t>(heads), static_cast<std::int32_t>(L), static_cast<std::int32_t>(hd), phys),
                                       geom.tile, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            h = pg_fnv(buf.data(), geom.tile, h);
        }
    };
    for (int p = 0; p < K; ++p) {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        const std::int32_t phys = bt[static_cast<std::size_t>(p)];
        for (const std::int32_t Li : sel) {
            const PagedKVLayerView lv = view.layer_view(static_cast<std::uint32_t>(Li));
            if (fold_codes) {
                fold_plane_page(lv.k_pages, phys, h);
                fold_plane_page(lv.v_pages, phys, h);
            }
            if ((Li == 0 || all_layers) && fold_scales) {
                fold_scale_page(lv.kvarn_scale_pages, static_cast<std::uint32_t>(Li), phys, lv.num_kv_heads, h);
            }
        }
        if (mtp != nullptr && mtp->valid() && !all_layers) {
            const PagedKVLayerView mlv = mtp->layer_view(0);
            fold_plane_page(mlv.k_pages, phys, h);
            fold_plane_page(mlv.v_pages, phys, h);
        }
        std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
        if (p) { out += ':'; }
        out += hex;
    }
    return out;
}
static std::uint64_t pg_gdn_slot_hash(const starlight::LinearAttentionStatePool& gdn,
                                      std::int32_t slot, cudaStream_t s,
                                      std::size_t sub_bytes = 16384) {
    const std::size_t kSubBytes = sub_bytes;
    std::uint64_t h = 0xcbf29ce484222325ULL;
    std::vector<std::uint8_t> buf;
    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
        const Tensor r = gdn.recurrent_slot(layer, slot);
        const Tensor c = gdn.conv_slot(layer, slot);
        for (const Tensor* t : {&r, &c}) {
            const std::size_t n = std::min<std::size_t>(t->bytes(), kSubBytes);
            if (n == 0) { continue; }
            buf.resize(n);
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), t->data, n, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            h = pg_fnv(buf.data(), n, h);
        }
    }
    return h;
}

static std::uint64_t pg_gdn_entry_hash(const LaneCacheEntry& e, cudaStream_t s) {
    const std::size_t kSubBytes = mb_slotdbg() ? std::size_t(-1) : std::size_t(16384);
    std::uint64_t h = 0xcbf29ce484222325ULL;
    std::vector<std::uint8_t> buf;
    for (std::size_t layer = 0; layer < e.gdn_ckpt_rec.size(); ++layer) {
        const Tensor& r = e.gdn_ckpt_rec[layer];
        const Tensor& c = e.gdn_ckpt_conv[layer];
        for (const Tensor* t : {&r, &c}) {
            const std::size_t n = std::min<std::size_t>(t->bytes(), kSubBytes);
            if (n == 0) { continue; }
            buf.resize(n);
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), t->data, n, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            h = pg_fnv(buf.data(), n, h);
        }
    }
    return h;
}

static std::uint64_t pg_snap_payload_hash(const starlight::ops::KvarnPrefixSnapshot& snap,
                                          cudaStream_t s) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    if (!snap.valid) { return h; }
    std::vector<std::uint8_t> buf;
    auto fold = [&](const Tensor& t) {
        if (t.data == nullptr) { return; }
        const std::size_t n = t.bytes();
        if (n == 0) { return; }
        buf.resize(n);
        CUDA_CHECK(cudaMemcpyAsync(buf.data(), t.data, n, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        h = pg_fnv(buf.data(), n, h);
    };
    for (const Tensor& t : snap.text_k) { fold(t); }
    for (const Tensor& t : snap.text_v) { fold(t); }
    fold(snap.mtp_k);
    fold(snap.mtp_v);
    fold(snap.ar_hidden);
    h = pg_fnv(&snap.token_count, sizeof(snap.token_count), h);
    for (const std::int32_t v : snap.text_tail) { h = pg_fnv(&v, sizeof(v), h); }
    for (const std::int32_t v : snap.text_page) { h = pg_fnv(&v, sizeof(v), h); }
    h = pg_fnv(&snap.mtp_tail, sizeof(snap.mtp_tail), h);
    h = pg_fnv(&snap.mtp_page, sizeof(snap.mtp_page), h);
    h = pg_fnv(&snap.d0, sizeof(snap.d0), h);
    return h;
}

struct D2DraftSample {
    float tau                = 0.0f;
    float top_p              = 1.0f;
    unsigned long long seed  = 0;
    int pos_base             = 0;
};

static constexpr float kD2StochDefaultScaleTp2 = 1.0f;
static float d2_stoch_scale_tp2() {
    static const float value = [] {
        float s = kD2StochDefaultScaleTp2;
        const char* e = std::getenv("STARLIGHT_D2_STOCH_TAU");
        const bool from_env = e != nullptr && e[0] != '\0';
        if (from_env) {
            char* end = nullptr;
            const float v = std::strtof(e, &end);
            if (end != e) {
                s = v > 0.0f ? v : 0.0f;
            } else {
                std::fprintf(stderr, "[d2-stoch] STARLIGHT_D2_STOCH_TAU='%s' is not a number: keeping the default s=%g\n", e, static_cast<double>(s));
            }
        }
        std::fprintf(stderr, "[d2-stoch] TP2 stochastic drafting %s (s=%g, %s)\n", s > 0.0f ? "ON" : "OFF",
                     static_cast<double>(s), from_env ? "from STARLIGHT_D2_STOCH_TAU" : "default");
        return s;
    }();
    return value;
}

static bool d2_catchup_env_enabled() {
    static const bool value = [] {
        const char* v = std::getenv("STARLIGHT_D2_CATCHUP");
        return v == nullptr || v[0] != '0';
    }();
    return value;
}

template <typename LaneVec>
static void run_dflash2_chain(TpRankState& st, TpBackend& backend, int rank, cudaStream_t s,
                              starlight::DeviceArena& chain_arena,
                              int N, int T, int k, LaneVec& lanes,
                              const std::vector<int>& chain_anchors,
                              const std::vector<int>& chain_front,
                              const std::vector<int>& chain_pos,
                              const std::vector<int>& chain_lo,
                              const std::vector<int>& chain_hi,
                              bool verbose, DFlash2SelectResult& chain_out,
                              int pg_step = -1,
                              const D2DraftSample* d2_sample = nullptr,
                              int lane_lo = 0);

static bool d2_probe_mask_row_finite(const Weight& table, int vocab_rows, cudaStream_t s) {
    using D2Cfg = starlight::targets::qwen3_6_27b::detail::DFlash2Config;
    const std::int32_t hidden  = static_cast<std::int32_t>(table.k > 0 ? table.k : 5120);
    const std::int32_t rows    = vocab_rows;
    const std::int32_t mask_id = starlight::runtime::tp2::dflash2_effective_mask_id(rows, D2Cfg::mask_token_id);
    if (mask_id < 0 || mask_id >= rows) { return false; }
    void* row_dev = nullptr;
    void* id_dev  = nullptr;
    bool finite   = false;
    if (cudaMalloc(&row_dev, static_cast<std::size_t>(hidden) * 2) == cudaSuccess &&
        cudaMalloc(&id_dev, 4) == cudaSuccess) {
        Tensor ids(id_dev, DType::I32, {1});
        Tensor row(row_dev, DType::BF16, {hidden, 1});
        CUDA_CHECK(cudaMemcpyAsync(id_dev, &mask_id, 4, cudaMemcpyHostToDevice, s));
        ops::embedding(ids, table, row, s);
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(hidden));
        CUDA_CHECK(cudaMemcpyAsync(bits.data(), row_dev, bits.size() * 2,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::size_t nonzero = 0;
        finite              = true;
        for (const std::uint16_t v : bits) {
            if ((v & 0x7F80) == 0x7F80) { finite = false; break; }
            nonzero += (v != 0U) ? 1U : 0U;
        }
        if (nonzero == 0) { finite = false; }
    }
    if (row_dev != nullptr) { cudaFree(row_dev); }
    if (id_dev != nullptr) { cudaFree(id_dev); }
    return finite;
}

[[nodiscard]] static bool d2_host_kv_env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STARLIGHT_D2_HOST_KV");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}


template <typename LaneVec>
static void run_dflash2_chain(TpRankState& st, TpBackend& backend, int rank, cudaStream_t s,
                              starlight::DeviceArena& chain_arena, int N, int T, int k, LaneVec& lanes,
                                          const std::vector<int>& chain_anchors,
                                         const std::vector<int>& chain_front,
                                         const std::vector<int>& chain_pos,
                                         const std::vector<int>& chain_lo,
                                         const std::vector<int>& chain_hi,
                                         bool verbose,
                                         DFlash2SelectResult& chain_out,
                                         int pg_step,
                                         const D2DraftSample* d2_sample,
                                         int lane_lo) {
                using D2Cfg = starlight::targets::qwen3_6_27b::detail::DFlash2Config;
                const int d2_N = static_cast<int>(N);
                const int d2_T = T;
                if (d2_sample != nullptr) { d2_sample += lane_lo; }
                const starlight::ops::detail::Q4DrafterBandScope d2_q4_band_scope;
                static thread_local int dflash2_chain_seq = 0;
                const bool dflash2_first_chain = dflash2_chain_seq++ == 0;
                const int d2_k = k;
                const auto* d2w = st.model->runtime.dflash2
                                      ? &*st.model->runtime.dflash2
                                      : nullptr;
                if (d2w == nullptr) {
                    throw std::logic_error(
                        "DFlash2 2b-ii: model.dflash2 is not bound — 2b-i's backend-init "
                        "bind did not run for this rank");
                }
                auto chain_scope = chain_arena.scope();
                const int nv_l = static_cast<int>(st.logits.ne[0]);
                const int d2_cols = D2Cfg::block_size * d2_N;

                Tensor d2_fused = chain_arena.alloc(DType::BF16,
                                                   {D2Cfg::hidden, d2_T * d2_N});
                const char* fd = dflash2_first_chain ? getenv("STARLIGHT_DFLASH2_FUSEDUMP") : nullptr;
                if (fd != nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    std::vector<std::uint16_t> tp(D2Cfg::feature_rows * d2_T * d2_N);
                    CUDA_CHECK(cudaMemcpy(tp.data(), st.dflash2->pending_features.data,
                                          tp.size() * 2, cudaMemcpyDeviceToHost));
                    std::string tfp = std::string(fd) + ".r" + std::to_string(rank) + ".taps";
                    if (std::FILE* f = std::fopen(tfp.c_str(), "wb")) {
                        std::fwrite(tp.data(), 2, tp.size(), f);
                        std::fclose(f);
                    }
                    std::vector<std::uint16_t> fcb(d2w->fc.payload_bytes / 2);
                    CUDA_CHECK(cudaMemcpy(fcb.data(), d2w->fc.payload, fcb.size() * 2,
                                          cudaMemcpyDeviceToHost));
                    std::string ffp = std::string(fd) + ".r" + std::to_string(rank) + ".fc";
                    if (std::FILE* f = std::fopen(ffp.c_str(), "wb")) {
                        std::fwrite(fcb.data(), 2, fcb.size(), f);
                        std::fclose(f);
                    }
                }
                static const bool d2_chain_split = std::getenv("STARLIGHT_D2TIMING") != nullptr;
                cudaEvent_t cs_ev0 = nullptr, cs_ev1 = nullptr, cs_ev2 = nullptr,
                            cs_ev3 = nullptr, cs_ev4 = nullptr;
                if (d2_chain_split) {
                    cudaEventCreate(&cs_ev0); cudaEventCreate(&cs_ev1);
                    cudaEventCreate(&cs_ev2); cudaEventCreate(&cs_ev3);
                    cudaEventCreate(&cs_ev4);
                    cudaEventRecord(cs_ev0, s);
                }
                const Tensor& d2_plane_state = st.dflash2->pending_features;
                const bool d2_narrow = d2_T < d2_plane_state.ne[1];
                const Tensor d2_plane = d2_narrow ? Tensor(static_cast<std::byte*>(d2_plane_state.data) +
                                                               static_cast<std::size_t>(lane_lo) * static_cast<std::size_t>(d2_plane_state.ne[0]) * static_cast<std::size_t>(d2_T) * dtype_size(d2_plane_state.dtype),
                                                           d2_plane_state.dtype, {d2_plane_state.ne[0], d2_T, d2_N})
                                                  : ((lane_lo == 0 && d2_N == d2_plane_state.ne[2]) ? d2_plane_state : d2_plane_state.slice(2, lane_lo, d2_N));
                const Tensor d2_pending_in = d2_plane;
                runtime::schedule::dflash2_fuse_features<
                    starlight::targets::qwen3_6_27b::detail::Variant>(
                    d2_pending_in, d2w->fc, d2w->enc_output_norm, d2_fused, s);
                if (d2_chain_split) { cudaEventRecord(cs_ev1, s); }
                if (dflash2_first_chain) { CUDA_CHECK(cudaStreamSynchronize(s)); }
                if (dflash2_first_chain && getenv("STARLIGHT_DFLASH2_STAGEDRAW") != nullptr) {
                    const std::size_t lane_elems =
                        static_cast<std::size_t>(D2Cfg::feature_rows) * static_cast<std::size_t>(d2_T);
                    std::vector<std::uint16_t> pf(lane_elems * d2_N);
                    CUDA_CHECK(cudaMemcpy(pf.data(), st.dflash2->pending_features.data,
                                          pf.size() * 2, cudaMemcpyDeviceToHost));
                    for (int b = 0; b < d2_N; ++b) {
                        std::uint64_t h = 1469598103934665603ull;
                        std::size_t nonfinite = 0;
                        for (std::size_t e = 0; e < lane_elems; ++e) {
                            const std::uint16_t v = pf[b * lane_elems + e];
                            h ^= v; h *= 1099511628211ull;
                            if ((v & 0x7F80) == 0x7F80) { ++nonfinite; }
                        }
                        std::fprintf(stderr,
                                     "[PFHASH] rank=%d lane=%d pfhash=%016llx nonfinite=%zu/%zu\n",
                                     rank, b, (unsigned long long)h, nonfinite, lane_elems);
                    }
                    std::fflush(stderr);
                }
                if (pg_step == 0 && pg_enabled()) {
                    const std::size_t fb =
                        static_cast<std::size_t>(D2Cfg::hidden) * d2_T * d2_N * 2;
                    std::vector<std::uint16_t> fh(fb / 2);
                    CUDA_CHECK(cudaMemcpy(fh.data(), d2_fused.data, fb,
                                          cudaMemcpyDeviceToHost));
                    pg_emitf(0, "P1_SEED_FUSE", rank, pg_fnv(fh.data(), fb),
                             "kind=fused cols=%d", d2_T * d2_N);
                }
                if (dflash2_first_chain && getenv("STARLIGHT_DFLASH2_STAGEDRAW") != nullptr) {
                    std::vector<std::uint16_t> fs(D2Cfg::hidden * d2_T * d2_N);
                    CUDA_CHECK(cudaMemcpy(fs.data(), d2_fused.data, fs.size() * 2,
                                          cudaMemcpyDeviceToHost));
                    const std::string fp = std::string(getenv("STARLIGHT_DFLASH2_STAGEDRAW")) +
                                           ".r" + std::to_string(rank) + ".fused";
                    if (std::FILE* f = std::fopen(fp.c_str(), "wb")) {
                        std::fwrite(fs.data(), 2, fs.size(), f);
                        std::fclose(f);
                    }
                }
                bool lattice_equal = false;
                bool lattice_witnessed = false;
                if (verbose) {
                    const std::size_t fused_elems = static_cast<std::size_t>(D2Cfg::hidden) *
                                                    static_cast<std::size_t>(d2_T * d2_N);
                    std::vector<std::uint16_t> fz(fused_elems);
                    CUDA_CHECK(cudaMemcpy(fz.data(), d2_fused.data,
                                          fz.size() * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToHost));
                    int zero_fused = 0;
                    std::uint64_t lane_hash[8] = {0};
                    for (int b = 0; b < d2_N && b < 8; ++b) {
                        std::uint64_t h = 1469598103934665603ull;
                        std::size_t nonzero = 0;
                        for (int t = 0; t < d2_T; ++t) {
                            const std::size_t col = static_cast<std::size_t>(b) * d2_T + t;
                            for (int r = 0; r < D2Cfg::hidden; ++r) {
                                const std::uint16_t v = fz[static_cast<std::size_t>(r) *
                                                                static_cast<std::size_t>(d2_T * d2_N) +
                                                            col];
                                nonzero += (v != 0U) ? 1U : 0U;
                                h ^= v;
                                h *= 1099511628211ull;
                            }
                        }
                        lane_hash[b] = h;
                        if (nonzero == 0) { ++zero_fused; }
                        std::printf("[rank %d] dflash2 fused lane=%d nonzero=%zu/%zu hash=%016llx\n",
                                    rank, b, nonzero,
                                    static_cast<std::size_t>(D2Cfg::hidden) * d2_T,
                                    static_cast<unsigned long long>(h));
                    }
                    std::fflush(stdout);
                    if (zero_fused != 0) {
                        throw std::logic_error(
                            "DFlash2 2b-ii: fused stream has " + std::to_string(zero_fused) +
                            " all-zero lane columns — the fuse ran but produced nothing "
                            "(evidence gate)");
                    }
                    if (d2_N >= 2) {
                        lattice_witnessed = true;
                        lattice_equal = (lane_hash[0] == lane_hash[1]);
                    }
                    if (d2_N >= 2 && lane_hash[0] == lane_hash[1]) {
                        const std::size_t TN = static_cast<std::size_t>(d2_T) * d2_N;
                        std::uint64_t hb[2] = {1469598103934665603ull, 1469598103934665603ull};
                        for (int b = 0; b < 2; ++b) {
                            for (int t = 0; t < d2_T; ++t) {
                                const std::size_t col = static_cast<std::size_t>(b) * d2_T + t;
                                for (int r = 0; r < D2Cfg::hidden; ++r) {
                                    const std::uint64_t v = fz[static_cast<std::size_t>(r) * TN + col];
                                    hb[b] ^= v; hb[b] *= 1099511628211ull;
                                }
                            }
                        }
                        std::printf("[D2FUSEDIAG] rank%d interpA h0=%016llx h1=%016llx (EQUAL) | interpB h0=%016llx h1=%016llx -> %s\n",
                                    rank,
                                    static_cast<unsigned long long>(lane_hash[0]),
                                    static_cast<unsigned long long>(lane_hash[1]),
                                    static_cast<unsigned long long>(hb[0]),
                                    static_cast<unsigned long long>(hb[1]),
                                    hb[0] != hb[1] ? "LAYOUT-ONLY (lane-distinct under interpB; indexing fix)"
                                                   : "LANE-BLIND-BOTH (staging assembly is the bug)");
                        std::fflush(stdout);
                        if (const char* fd2 = getenv("STARLIGHT_DFLASH2_FUSEDUMP")) {
                            const std::string fp = std::string(fd2) + ".r" + std::to_string(rank) + ".fused";
                            if (std::FILE* f = std::fopen(fp.c_str(), "wb")) {
                                std::fwrite(fz.data(), sizeof(std::uint16_t), fz.size(), f);
                                std::fclose(f);
                            }
                        }
                        throw std::logic_error(
                            "DFlash2 2b-ii: lanes 0 and 1 fused to the SAME hash, but the "
                            "input taps differ per lane (2a) — the fuse is lane-blind "
                            "(; see [D2FUSEDIAG] line for the layout discriminant)");
                    }
                }

                Tensor d2_front_t = chain_arena.alloc(DType::I32, {d2_N});
                Tensor d2_lo_t    = chain_arena.alloc(DType::I32, {d2_N});
                Tensor d2_hi_t    = chain_arena.alloc(DType::I32, {d2_N});
                Tensor d2_pos_t   = chain_arena.alloc(DType::I32, {d2_cols});
                const auto up_i32 = [&](Tensor& d, const std::vector<int>& h) {
                    CUDA_CHECK(cudaMemcpy(d.data, h.data(), h.size() * sizeof(int),
                                          cudaMemcpyHostToDevice));
                };
                up_i32(d2_front_t, chain_front);
                up_i32(d2_pos_t, chain_pos);
                up_i32(d2_lo_t, chain_lo);
                up_i32(d2_hi_t, chain_hi);
                std::array<DFlash2PoolView, D2Cfg::block_count> d2_pools{};
                for (int l = 0; l < D2Cfg::block_count; ++l) {
                    const auto lv = st.dflash2->local_layer(static_cast<std::uint32_t>(l));
                    const bool d2_windowed = lane_lo != 0 || d2_N != lv.lane_capacity;
                    d2_pools[static_cast<std::size_t>(l)].k             = d2_windowed ? lv.k.slice(3, lane_lo, d2_N) : lv.k;
                    d2_pools[static_cast<std::size_t>(l)].v             = d2_windowed ? lv.v.slice(3, lane_lo, d2_N) : lv.v;
                    d2_pools[static_cast<std::size_t>(l)].capacity      = static_cast<int>(lv.capacity);
                    d2_pools[static_cast<std::size_t>(l)].num_kv_heads  = lv.num_kv_heads;
                    d2_pools[static_cast<std::size_t>(l)].head_dim      = lv.head_dim;
                    d2_pools[static_cast<std::size_t>(l)].lane_capacity = d2_windowed ? d2_N : lv.lane_capacity;
                }
                Tensor d2_anch_ids = chain_arena.alloc(DType::I32, {d2_N});
                up_i32(d2_anch_ids, chain_anchors);
                Tensor d2_anchor_emb = chain_arena.alloc(DType::BF16, {D2Cfg::hidden, d2_N});
                ops::embedding(d2_anch_ids, st.model->runtime.token_embedding,
                               d2_anchor_emb, s);
                Tensor d2_mask_emb;
                if (st.dflash2->mask_row_finite) {
                    Tensor d2_mid = chain_arena.alloc(DType::I32, {1});
                    const int d2_mask = starlight::runtime::tp2::dflash2_effective_mask_id(
                        st.model->runtime.vocab_domain.rows, D2Cfg::mask_token_id);
                    CUDA_CHECK(cudaMemcpyAsync(d2_mid.data, &d2_mask, sizeof(int),
                                               cudaMemcpyHostToDevice, s));
                    d2_mask_emb = chain_arena.alloc(DType::BF16, {D2Cfg::hidden, 1});
                    ops::embedding(d2_mid, st.model->runtime.token_embedding, d2_mask_emb, s);
                } else {
                    d2_mask_emb = d2_anchor_emb.slice(1, 0, 1);
                }
                if (dflash2_first_chain && getenv("STARLIGHT_DFLASH2_STAGEDRAW") != nullptr) {
                    std::vector<std::uint16_t> ms(D2Cfg::hidden);
                    CUDA_CHECK(cudaMemcpyAsync(ms.data(), d2_mask_emb.data, ms.size() * 2,
                                               cudaMemcpyDeviceToHost, s));
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    const std::string mp = std::string(getenv("STARLIGHT_DFLASH2_STAGEDRAW")) +
                                           ".r" + std::to_string(rank) + ".mask";
                    if (std::FILE* f = std::fopen(mp.c_str(), "wb")) {
                        std::fwrite(ms.data(), 2, ms.size(), f);
                        std::fclose(f);
                    }
                }
                Tensor d2_final;
                dflash2_block_stack(DFlash2BlockStackInputs{
                    .pools          = d2_pools.data(),
                    .weights        = *d2w,
                    .fused          = d2_fused,
                    .mask_embedding = d2_mask_emb,
                    .anchor_embedding = d2_anchor_emb,
                    .staging        = chain_arena,
                    .frontier       = static_cast<const std::int32_t*>(d2_front_t.data),
                    .positions      = static_cast<const std::int32_t*>(d2_pos_t.data),
                    .hist_lo        = static_cast<const std::int32_t*>(d2_lo_t.data),
                    .hist_hi        = static_cast<const std::int32_t*>(d2_hi_t.data),
                    .lanes          = d2_N,
                    .rank           = rank,
                    .stream         = s }, d2_final);
                if (d2_chain_split) { cudaEventRecord(cs_ev2, s); }
                if (dflash2_first_chain || verbose) { CUDA_CHECK(cudaStreamSynchronize(s)); }
                if (dflash2_first_chain && getenv("STARLIGHT_DFLASH2_STAGEDRAW") != nullptr) {
                    std::vector<std::uint16_t> ns(D2Cfg::hidden * d2_cols);
                    CUDA_CHECK(cudaMemcpy(ns.data(), d2_final.data, ns.size() * 2,
                                          cudaMemcpyDeviceToHost));
                    const std::string np = std::string(getenv("STARLIGHT_DFLASH2_STAGEDRAW")) +
                                           ".r" + std::to_string(rank) + ".final";
                    if (std::FILE* f = std::fopen(np.c_str(), "wb")) {
                        std::fwrite(ns.data(), 2, ns.size(), f);
                        std::fclose(f);
                    }
                }
                if (verbose) {
                    const std::size_t elems = static_cast<std::size_t>(D2Cfg::hidden) *
                                              static_cast<std::size_t>(d2_cols);
                    std::vector<std::uint16_t> fv(elems);
                    CUDA_CHECK(cudaMemcpy(fv.data(), d2_final.data,
                                          fv.size() * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToHost));
                    int zero_blocks = 0;
                    std::uint64_t blk_hash[8] = {0};
                    for (int b = 0; b < d2_N && b < 8; ++b) {
                        std::uint64_t h = 1469598103934665603ull;
                        std::size_t nonzero = 0;
                        for (int j = 0; j < D2Cfg::block_size; ++j) {
                            const std::size_t col = static_cast<std::size_t>(b) *
                                                        D2Cfg::block_size + j;
                            for (int r = 0; r < D2Cfg::hidden; ++r) {
                                const std::uint16_t v = fv[static_cast<std::size_t>(r) *
                                                                D2Cfg::block_size * d2_N +
                                                            col];
                                nonzero += (v != 0U) ? 1U : 0U;
                                h ^= v;
                                h *= 1099511628211ull;
                            }
                        }
                        blk_hash[b] = h;
                        if (nonzero == 0) { ++zero_blocks; }
                        std::printf("[rank %d] dflash2 block_stack lane=%d nonzero=%zu/%zu "
                                    "hash=%016llx\n", rank, b, nonzero,
                                    static_cast<std::size_t>(D2Cfg::hidden) *
                                        D2Cfg::block_size,
                                    static_cast<unsigned long long>(h));
                    }
                    std::fflush(stdout);
                    if (zero_blocks != 0) {
                        throw std::logic_error(
                            "DFlash2 2b-iii: the block stack produced " +
                            std::to_string(zero_blocks) + " all-zero lane blocks");
                    }
                    if (d2_N >= 2 && blk_hash[0] == blk_hash[1]) {
                        throw std::logic_error(
                            "DFlash2 2b-iii: lanes 0 and 1 produced the SAME block hash "
                            "from lane-distinct fused inputs — the stack is lane-blind");
                    }
                }

                const int d2_nv = nv_l;
                Tensor d2_shard = chain_arena.alloc(DType::BF16, {d2_nv, d2_cols});
                ops::linear(d2_final, *st.text->lm_head(), d2_shard, s);
                Tensor d2_vlog = chain_arena.alloc(DType::BF16, {backend.world() * d2_nv, d2_cols});
                static const bool d2_sync_trace = std::getenv("STARLIGHT_D2_SYNC_TRACE") != nullptr;
                if (d2_sync_trace) { std::fprintf(stderr, "[D2SS-SYNC] r=%d chain entering vocab-allgather cols=%d\n", rank, d2_cols); std::fflush(stderr); }
                Tensor d2_ag_ns = chain_arena.alloc(
                    DType::BF16, {static_cast<std::int64_t>(backend.world()) * d2_nv * d2_cols});
                backend.group().allgather_local_bf16(
                    rank, d2_shard.data,
                    static_cast<std::size_t>(d2_nv) * static_cast<std::size_t>(d2_cols),
                    d2_ag_ns.data,
                    static_cast<std::size_t>(backend.world()) * d2_nv * d2_cols);
                for (int r = 0; r < backend.world(); ++r) {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        static_cast<char*>(d2_vlog.data) +
                            static_cast<std::int64_t>(r) * d2_nv * sizeof(__nv_bfloat16),
                        static_cast<std::size_t>(backend.world()) * d2_nv *
                            sizeof(__nv_bfloat16),
                        static_cast<char*>(d2_ag_ns.data) +
                            static_cast<std::int64_t>(r) * d2_nv * d2_cols *
                                sizeof(__nv_bfloat16),
                        d2_nv * sizeof(__nv_bfloat16),
                        d2_nv * sizeof(__nv_bfloat16), d2_cols,
                        cudaMemcpyDeviceToDevice, s));
                }
                if (d2_chain_split) { cudaEventRecord(cs_ev3, s); }
                if (dflash2_first_chain) {
                    if (const char* ld = getenv("STARLIGHT_DFLASH2_LOGDUMP")) {
                        const std::size_t n_e = static_cast<std::size_t>(backend.world() * d2_nv) *
                                                static_cast<std::size_t>(d2_cols);
                        std::vector<std::uint16_t> lb(n_e);
                        CUDA_CHECK(cudaMemcpyAsync(lb.data(), d2_vlog.data, n_e * 2,
                                                   cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        const std::string lp = std::string(ld) + ".r" +
                                               std::to_string(rank) + ".logits";
                        if (std::FILE* f = std::fopen(lp.c_str(), "wb")) {
                            std::fwrite(lb.data(), 2, n_e, f);
                            std::fclose(f);
                        }
                    }
                }

                Tensor d2_anch = chain_arena.alloc(DType::I32, {d2_N});
                up_i32(d2_anch, chain_anchors);
                std::vector<DFlash2LaneSample> d2_lane_samples;
                if (d2_sample != nullptr) {
                    d2_lane_samples.resize(static_cast<std::size_t>(d2_N));
                    for (int b = 0; b < d2_N; ++b) {
                        d2_lane_samples[static_cast<std::size_t>(b)] = DFlash2LaneSample{
                            d2_sample[b].tau, d2_sample[b].top_p, static_cast<std::uint64_t>(d2_sample[b].seed), d2_sample[b].pos_base, 0u};
                    }
                }
                const bool d2_sel_ok = dflash2_select_candidates(
                    DFlash2SelectInputs{
                        .weights     = *d2w,
                        .logits      = d2_vlog,
                        .final_norm  = d2_final,
                        .staging     = st.staging,
                        .anchors     = static_cast<const std::int32_t*>(d2_anch.data),
                        .lanes       = d2_N,
                        .max_drafts  = d2_k,
                        .stream      = s,
                        .rank        = rank,
                        .lane_samples = d2_sample != nullptr ? d2_lane_samples.data() : nullptr },
                    chain_out);
                if (!d2_sel_ok) {
                    throw std::logic_error(
                        "DFlash2 2b-iv: the selector reported no candidates — the lattice "
                        "is empty, so there is nothing to draft");
                }
                {
                    int bad = 0;
                    for (int b = 0; b < d2_N; ++b) {
                        const int n = chain_out.per_lane[static_cast<std::size_t>(b)];
                        for (int i = 0; i < n; ++i) {
                            const int id = chain_out.drafts[static_cast<std::size_t>(b) *
                                                                 d2_k + i];
                            if (id < 0 || id >= backend.world() * d2_nv) { ++bad; }
                        }
                    }
                    if (bad != 0) {
                        throw std::logic_error(
                            "DFlash2 2b-iv: " + std::to_string(bad) +
                            " draft ids outside the vocab domain — a codebook gather read "
                            "past its rows (blocker G's class)");
                    }
                }
                if (d2_chain_split) {
                    cudaEventRecord(cs_ev4, s);
                    CUDA_CHECK(cudaEventSynchronize(cs_ev4));
                    static thread_local long cs_n = 0;
                    static thread_local double cs_f = 0, cs_s = 0, cs_h = 0, cs_w = 0;
                    float ms = 0;
                    cudaEventElapsedTime(&ms, cs_ev0, cs_ev1); cs_f += ms;
                    cudaEventElapsedTime(&ms, cs_ev1, cs_ev2); cs_s += ms;
                    cudaEventElapsedTime(&ms, cs_ev2, cs_ev3); cs_h += ms;
                    cudaEventElapsedTime(&ms, cs_ev3, cs_ev4); cs_w += ms;
                    cudaEventDestroy(cs_ev0); cudaEventDestroy(cs_ev1);
                    cudaEventDestroy(cs_ev2); cudaEventDestroy(cs_ev3);
                    cudaEventDestroy(cs_ev4);
                    if (++cs_n % 50 == 0) {
                        std::fprintf(stderr,
                            "[D2CHAINSPLIT] n=%ld fuse=%.2f stack=%.2f head+ag=%.2f "
                            "sel+walk=%.2f ms/chain-sum\n",
                            cs_n, cs_f / cs_n, cs_s / cs_n, cs_h / cs_n, cs_w / cs_n);
                        std::fflush(stderr);
                    }
                } else if (cs_ev0 != nullptr) {
                    cudaEventDestroy(cs_ev0); cudaEventDestroy(cs_ev1);
                    cudaEventDestroy(cs_ev2); cudaEventDestroy(cs_ev3);
                    cudaEventDestroy(cs_ev4);
                }
                if (verbose || getenv("STARLIGHT_DFLASH2_TRACE") != nullptr) {
                    for (int b = 0; b < d2_N; ++b) {
                        const int n = chain_out.per_lane[static_cast<std::size_t>(b)];
                        std::string list;
                        for (int i = 0; i < n; ++i) {
                            list += " " + std::to_string(chain_out.drafts[
                                static_cast<std::size_t>(b) * d2_k + i]);
                        }
                        std::printf("[rank %d] dflash2 drafts lane=%d n=%d ids:%s\n", rank, b,
                                    n, list.c_str());
                    }
                    std::fflush(stdout);
                }
                if (verbose) {
                    int empty = 0;
                    for (int b = 0; b < d2_N; ++b) {
                        if (chain_out.per_lane[static_cast<std::size_t>(b)] <= 0) { ++empty; }
                    }
                    if (empty != 0) {
                        throw std::logic_error("DFlash2 2b-iv: " + std::to_string(empty) +
                                               " lanes produced no drafts");
                    }
                    if (d2_N >= 2 && lattice_witnessed) {
                        const std::uint64_t FNV_O = 1469598103934665603ull;
                        const std::uint64_t FNV_P = 1099511628211ull;
                        auto win_hash = [&](int b) {
                            std::uint64_t h = FNV_O;
                            h = (h ^ static_cast<std::uint64_t>(static_cast<unsigned int>(
                                    chain_anchors[static_cast<std::size_t>(b)]))) * FNV_P;
                            for (int j = 0; j < D2Cfg::block_size; ++j) {
                                h = (h ^ static_cast<std::uint64_t>(static_cast<unsigned int>(
                                        chain_pos[static_cast<std::size_t>(b) *
                                                       D2Cfg::block_size + j]))) * FNV_P;
                            }
                            return h;
                        };
                        const std::uint64_t w0 = win_hash(0), w1 = win_hash(1);
                        bool chains_equal = true;
                        const int n0 = chain_out.per_lane[0], n1 = chain_out.per_lane[1];
                        if (n0 != n1) {
                            chains_equal = false;
                        } else {
                            for (int i = 0; i < n0; ++i) {
                                if (chain_out.drafts[static_cast<std::size_t>(i)] !=
                                    chain_out.drafts[static_cast<std::size_t>(d2_k) + i]) {
                                    chains_equal = false;
                                    break;
                                }
                            }
                        }
                        const auto verdict = dflash2_2biv_v4_verdict(
                            w0, w1, lattice_equal, chains_equal);
                        std::printf("[rank %d] [2B-IV-V4] L=%s W0=%016llx W1=%016llx C=%s -> %s\n",
                                    rank, lattice_equal ? "SAME" : "DIFF",
                                    static_cast<unsigned long long>(w0),
                                    static_cast<unsigned long long>(w1),
                                    chains_equal ? "SAME" : "DIFF",
                                    verdict == DFlash2LaneVerdict::Normal ? "Normal"
                                    : verdict == DFlash2LaneVerdict::LegitimateConvergence ? "LegitimateConvergence"
                                    : verdict == DFlash2LaneVerdict::InputCollapse ? "InputCollapse"
                                                                                  : "WalkLaneBlind");
                        std::fflush(stdout);
                        if (verdict == DFlash2LaneVerdict::InputCollapse) {
                            throw std::logic_error(
                                "DFlash2 2b-iv: InputCollapse \u2014 chains equal, lattice "
                                "equal, and BOTH input windows hash identical: the serve "
                                "fed one window to both lanes (doc-167 v4 row 3)");
                        }
                        if (verdict == DFlash2LaneVerdict::WalkLaneBlind) {
                            throw std::logic_error(
                                "DFlash2 2b-iv: WalkLaneBlind \u2014 chains equal with DISTINCT "
                                "input windows and an equal fused stream: the walk read one "
                                "lane's stream twice (doc-167 v4 row 4, the plumbing class)");
                        }
                    }
                }
            }


static bool pc_enabled() {
    static const bool on = (std::getenv("STARLIGHT_MB_PHASEGATE") != nullptr);
    return on;
}
static std::uint64_t pc_hash_ints(const long long* v, std::size_t n) {
    return pg_fnv(v, n * sizeof(long long));
}

static void ensure_gdn_park_buffers(TpRankState& st, LaneCacheEntry& entry) {
    alloc_gdn_ckpt(entry, st.decoder->linear_attention);
}

static void dflash2_lane_host_kv_step(TpBackend& backend, TpRankState& st, cudaStream_t s, int rank, std::size_t b, const std::vector<int>& prompt, int plen, bool mtp_run) {
    if (backend.options().host_kv_mib == 0 || !d2_host_kv_env_enabled()) { return; }
    HostKvNet& net = host_kv_net(rank);
    net.ensure(backend.options().host_kv_mib, backend.options().host_state_slots, backend.options().host_kv_min_pages, rank);
    if (!net.ready()) { return; }
    constexpr std::size_t kNone = static_cast<std::size_t>(-1);
    LaneCacheEntry& entry = st.lane_cache[b];
    const int P = prefix_cache_window(backend.options().prefix_cache_capacity, backend.prefix_context_tokens());
    const LanePrefixResolution own = resolve_lane_prefix(entry, prompt, plen, P, true);
    const std::size_t own_claim = own.prefix_len > 0 ? own.lcp : 0;
    HostKvLaneView lane;
    lane.valid           = entry.cache_valid;
    lane.ledger          = entry.cached_tokens.size();
    lane.match           = own_claim > 0 ? lane.ledger : 0;
    lane.gdn_ckpt_tokens = entry.gdn_ckpt_valid ? entry.gdn_ckpt_token_count : -1;
    const HostKvEntryRef best = net.find_best_lane(prompt, mtp_run);
    const bool better = best.entry_index != kNone && best.match > own_claim;
    const std::size_t min_tokens = static_cast<std::size_t>(net.min_pages) * 64;
    if (host_kv_should_park(lane, better) && host_kv_lane_parkable(entry.gdn_ckpt_valid, entry.gdn_ckpt_token_count, lane.ledger, min_tokens) &&
        !net.holds_lane_checkpoint(entry.cached_tokens, entry.gdn_ckpt_token_count, mtp_run)) {
        const std::size_t before = net.entries.size();
        net.park(st, s, rank, better ? net.entries[best.entry_index].tag : 0, true, static_cast<int>(b), mtp_run);
        if (rank == 0) {
            std::fprintf(stderr, "[host-kv] join: lane %zu's chat (%zu tokens up to its checkpoint) went to the RAM copy before another chat takes the lane (%zu saved chats)\n", b,
                         static_cast<std::size_t>(entry.gdn_ckpt_token_count), net.entries.size() >= before ? net.entries.size() : before);
        }
    }
    const HostKvEntryRef resolved = net.find_best_lane(prompt, mtp_run);
    if (host_kv_should_restore(resolved.entry_index != kNone, resolved.match, own_claim)) {
        try {
            ensure_gdn_park_buffers(st, entry);
            net.restore(resolved.entry_index, st, s, rank, static_cast<int>(b));
            if (rank == 0) {
                std::fprintf(stderr, "[host-kv] join: lane %zu took its chat back from the RAM copy (%zu tokens)\n", b, static_cast<std::size_t>(resolved.match));
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[host-kv] lane restore failed on rank %d: %s\n", rank, e.what());
        }
    }
}

static void mtp_gather_pages(LaneCacheEntry& entry, const PagedKVLayerView& lv, int pages,
                             const std::vector<std::int32_t>& bt, bool to_buf,
                             cudaStream_t s) {
    const std::size_t pgb[4] = {
        static_cast<std::size_t>(lv.k_pages.nb[3]),
        static_cast<std::size_t>(lv.v_pages.nb[3]),
        lv.k_scale_pages.data != nullptr ? static_cast<std::size_t>(lv.k_scale_pages.nb[3]) : 0,
        lv.v_scale_pages.data != nullptr ? static_cast<std::size_t>(lv.v_scale_pages.nb[3]) : 0};
    Tensor* dst[4] = {entry.mtp_ckpt_k.data(), entry.mtp_ckpt_v.data(),
                      entry.mtp_ckpt_kscale.data(), entry.mtp_ckpt_vscale.data()};
    const Tensor* src[4] = {&lv.k_pages, &lv.v_pages, &lv.k_scale_pages, &lv.v_scale_pages};
    for (int p = 0; p < pages; ++p) {
        const std::int32_t phys = bt[static_cast<std::size_t>(p)];
        if (phys < 0) { continue; }
        for (int t = 0; t < 4; ++t) {
            if (pgb[t] == 0 || dst[t] == nullptr || dst[t]->data == nullptr ||
                src[t]->data == nullptr) { continue; }
            unsigned char* d = to_buf
                ? static_cast<unsigned char*>(dst[t]->data) + static_cast<std::size_t>(p) * pgb[t]
                : static_cast<unsigned char*>(src[t]->data) + static_cast<std::size_t>(phys) * pgb[t];
            const unsigned char* u = to_buf
                ? static_cast<const unsigned char*>(src[t]->data) + static_cast<std::size_t>(phys) * pgb[t]
                : static_cast<const unsigned char*>(dst[t]->data) + static_cast<std::size_t>(p) * pgb[t];
            CUDA_CHECK(cudaMemcpyAsync(d, u, pgb[t], cudaMemcpyDeviceToDevice, s));
        }
    }
    if (lv.kvarn_scale_pages.data != nullptr && entry.mtp_ckpt_kvarn_scales.data() != nullptr &&
        entry.mtp_ckpt_kvarn_heads > 0 && entry.mtp_ckpt_kvarn_chunk > 0) {
        const Tensor& sc = lv.kvarn_scale_pages;
        Tensor& buf = entry.mtp_ckpt_kvarn_scales.front();
        const MtpKvarnScaleGeom geom = mtp_kvarn_scale_geom(sc);
        const std::size_t chunk = entry.mtp_ckpt_kvarn_chunk;
        const int heads = entry.mtp_ckpt_kvarn_heads;
        if (chunk != geom.tile || heads != lv.num_kv_heads) {
            throw std::logic_error("mtp_gather_pages: the checkpoint's scale buffers (tile " + std::to_string(chunk) + " bytes, " + std::to_string(heads) + " heads) are not the drafter pool's (tile " +
                                   std::to_string(geom.tile) + " bytes, " + std::to_string(lv.num_kv_heads) + " heads)");
        }
        for (int p = 0; p < pages; ++p) {
            const std::int32_t phys = bt[static_cast<std::size_t>(p)];
            if (phys < 0) { continue; }
            for (int h = 0; h < heads; ++h) {
                const unsigned char* pool_p =
                    static_cast<const unsigned char*>(sc.data) + geom.src(heads, h, phys);
                unsigned char* buf_p =
                    static_cast<unsigned char*>(buf.data) +
                    (static_cast<std::size_t>(p) * heads + static_cast<std::size_t>(h)) * chunk;
                CUDA_CHECK(cudaMemcpyAsync(to_buf ? buf_p : const_cast<unsigned char*>(pool_p),
                                           to_buf ? const_cast<const unsigned char*>(pool_p) : buf_p,
                                           chunk, cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

void ensure_mtp_park_buffers(LaneCacheEntry& entry, int pages,
                             const std::size_t (&pgb)[4]) {
    if (entry.mtp_ckpt_in_arena) {
        const bool fits = entry.mtp_ckpt_cap_pages >= pages && entry.mtp_ckpt_pgbytes[0] == pgb[0] && entry.mtp_ckpt_pgbytes[1] == pgb[1] &&
                          entry.mtp_ckpt_pgbytes[2] == pgb[2] && entry.mtp_ckpt_pgbytes[3] == pgb[3];
        if (!fits) {
            throw std::runtime_error("the saved drafter pages of a lane need " + std::to_string(pages) + " pages and the lane's share of the arena is " + std::to_string(entry.mtp_ckpt_cap_pages) +
                                     " (or the page size differs): the lane's take of the pool was shorter than its chat");
        }
        return;
    }
    const bool sized = entry.mtp_ckpt_cap_pages >= pages &&
                       !entry.mtp_ckpt_k.empty() &&
                       entry.mtp_ckpt_pgbytes[0] == pgb[0] && entry.mtp_ckpt_pgbytes[1] == pgb[1] &&
                       entry.mtp_ckpt_pgbytes[2] == pgb[2] && entry.mtp_ckpt_pgbytes[3] == pgb[3];
    if (sized) { return; }
    entry.mtp_ckpt_cap_pages = 0;
    Tensor* bufs[4] = {entry.mtp_ckpt_k.data(), entry.mtp_ckpt_v.data(),
                       entry.mtp_ckpt_kscale.data(), entry.mtp_ckpt_vscale.data()};
    for (int t = 0; t < 4; ++t) {
        if (bufs[t] != nullptr && bufs[t]->data != nullptr) { CUDA_CHECK(cudaFree(bufs[t]->data)); }
    }
    entry.mtp_ckpt_k.clear(); entry.mtp_ckpt_v.clear();
    entry.mtp_ckpt_kscale.clear(); entry.mtp_ckpt_vscale.clear();
    for (int t = 0; t < 4; ++t) {
        if (pgb[t] == 0) { continue; }
        const std::size_t bytes = pgb[t] * static_cast<std::size_t>(pages);
        void* m = nullptr;
        CUDA_CHECK(cudaMalloc(&m, bytes));
        starlight::vram_trace_site(t < 2 ? "tp2.mtp_ckpt.kv" : "tp2.mtp_ckpt.scales", bytes);
        Tensor ten(m, DType::BF16, {static_cast<std::int32_t>(bytes / 2)});
        switch (t) {
            case 0: entry.mtp_ckpt_k.emplace_back(ten); break;
            case 1: entry.mtp_ckpt_v.emplace_back(ten); break;
            case 2: entry.mtp_ckpt_kscale.emplace_back(ten); break;
            case 3: entry.mtp_ckpt_vscale.emplace_back(ten); break;
        }
    }
    for (int t = 0; t < 4; ++t) { entry.mtp_ckpt_pgbytes[t] = pgb[t]; }
    entry.mtp_ckpt_cap_pages = pages;
}

void ensure_mtp_park_kvarn_scales(LaneCacheEntry& entry, int pages, int heads,
                                  std::size_t chunk) {
    if (entry.mtp_ckpt_in_arena) {
        if (entry.mtp_ckpt_cap_pages < pages || entry.mtp_ckpt_kvarn_heads != heads || entry.mtp_ckpt_kvarn_chunk != chunk || entry.mtp_ckpt_kvarn_scales.empty()) {
            throw std::runtime_error("the saved drafter scales of a lane need " + std::to_string(pages) + " pages and the lane's share of the arena is " + std::to_string(entry.mtp_ckpt_cap_pages) +
                                     " (or the tile differs): the lane's take of the pool was shorter than its chat");
        }
        return;
    }
    const std::size_t need = chunk * static_cast<std::size_t>(heads) *
                             static_cast<std::size_t>(pages);
    if (entry.mtp_ckpt_kvarn_scales.data() != nullptr &&
        entry.mtp_ckpt_kvarn_scales.front().bytes() >= need &&
        entry.mtp_ckpt_kvarn_heads == heads && entry.mtp_ckpt_kvarn_chunk == chunk) {
        return;
    }
    for (auto& old : entry.mtp_ckpt_kvarn_scales) {
        if (old.data != nullptr) { CUDA_CHECK(cudaFree(old.data)); }
    }
    entry.mtp_ckpt_kvarn_scales.clear();
    void* m = nullptr;
    CUDA_CHECK(cudaMalloc(&m, need));
    starlight::vram_trace_site("tp2.mtp_ckpt.kvarn_scales", need);
    entry.mtp_ckpt_kvarn_scales.emplace_back(
        Tensor(m, DType::FP32, {static_cast<std::int32_t>(need / 4)}));
    entry.mtp_ckpt_kvarn_heads  = heads;
    entry.mtp_ckpt_kvarn_chunk  = chunk;
}

static void start_trace(int rank, const char* tag) {
    static const bool on = std::getenv("STARLIGHT_START_TRACE") != nullptr;
    if (!on || rank != 0) { return; }
    const auto now = std::chrono::system_clock::now();
    const auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const auto us  = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1000;
    std::fprintf(stderr, "[START-TRACE] %lld.%03lld %s\n", static_cast<long long>(ms / 1000 % 100000), static_cast<long long>(ms % 1000 * 1000 + us) / 1000LL, tag);
    std::fflush(stderr);
}

std::vector<TpRunStats> run_tp2_requests_batched(
    TpBackend& backend, const std::vector<TpRequestConfig>& requests,
    const std::vector<TokenCallback>& token_cbs, const CancellationView& cancellation,
    bool print_timing, const std::vector<CancellationView>* lane_cancellations, const BatchedRunHooks* hooks) {
    const std::size_t N = requests.size();
    std::vector<TpRunStats> stats(N);
    if (N == 0) { return stats; }
    start_trace(0, "run: entry");

    std::vector<CancellationView> lane_cancel_views;
    if (lane_cancellations != nullptr) { lane_cancel_views = *lane_cancellations; }
    const auto lane_cancel = [&](std::size_t b) -> bool {
        if (lane_cancellations != nullptr && b < lane_cancel_views.size()) {
            return lane_cancel_views[b].requested();
        }
        return cancellation.requested();
    };

    const bool dflash2 =
        backend.options().speculative_backend == starlight::SpeculativeBackend::DFlash2;
    if (dflash2) {
        const starlight::KvCacheStorage d2_kv = backend.options().kv_cache;
        if (!starlight::product::dflash2_two_card_kv_served(d2_kv)) {
            throw std::invalid_argument(starlight::product::kDFlash2KvRefusal);
        }
        if (N < 1u || N > static_cast<std::size_t>(starlight::ops::dflash2::kDFlash2MaxLanes)) {
            throw std::invalid_argument(
                "DFlash2 batched admission: N=" + std::to_string(N) +
                " outside [1," + std::to_string(starlight::ops::dflash2::kDFlash2MaxLanes) + "] domain (kDFlash2MaxLanes) (need lanes in [1," +
                std::to_string(starlight::ops::dflash2::kDFlash2MaxLanes) + "], have=" + std::to_string(N) + ")");
        }
        const int d2_k = requests[0].mtp_k;
        const int d2_T = d2_k + 1;
        if (d2_k < 1 || d2_k > DFlash2Config::block_size - 1) {
            throw std::invalid_argument("DFlash2 drafting window must be in [1,7] (got " +
                                        std::to_string(d2_k) + ")");
        }
        static const bool kAdmitK6K7 =
            getenv("STARLIGHT_DFLASH2_ALLOW_K7") != nullptr &&
            getenv("STARLIGHT_DFLASH2_ALLOW_K7")[0] == '1';
        const int d2_k_served_max = starlight::product::dflash2_served_window_max(d2_kv);
        if (d2_k > d2_k_served_max && !kAdmitK6K7) {
            throw std::invalid_argument(
                "DFLASH2-K-EXCEEDS-ADMITTED-RANGE: k=" + std::to_string(d2_k) +
                " outside admitted [1," + std::to_string(d2_k_served_max) + "] for this KV tier (KVarN TokenTile coverage <= 6); "
                "set STARLIGHT_DFLASH2_ALLOW_K7=1 for the diagnostic seam");
        }
        static const bool kAllowK7 = getenv("STARLIGHT_DFLASH2_ALLOW_K7") != nullptr &&
                                     getenv("STARLIGHT_DFLASH2_ALLOW_K7")[0] == '1';
        if (d2_T > ((kAllowK7 || d2_kv == starlight::KvCacheStorage::Int4Group64) ? 8 : 6)) {
            throw std::invalid_argument(
                "DFlash2 verify width T=" + std::to_string(d2_T) +
                " exceeds the KVarN batched small-T attend domain (TokenTile <= 6): "
                "use --draft-tokens <= 5");
        }
        {
            const int L = static_cast<int>(backend.options().max_concurrency);
            const int need = L + L * d2_T;
            const int d2_kbuf = std::max(d2_k, static_cast<int>(backend.options().mtp_draft_max));
            const int have = std::max(2 * L + 2 * d2_kbuf + 1, L * (d2_kbuf + 2));
            if (N > static_cast<std::size_t>(L) || need > have) {
                throw std::invalid_argument(
                    "DFlash2 batched admission: GDN slot ring capacity exceeded (need=" +
                    std::to_string(need) + " > have=" + std::to_string(have) + ")");
            }
        }
        for (const auto& r : requests) {
            if (r.mtp_k != d2_k || r.use_lookup) {
                throw std::invalid_argument(
                    "DFlash2 batched admission: every lane must carry the same drafting "
                    "window and disable lookup");
            }
        }
    }

    const bool kvarn_batched = starlight::is_kvarn_storage(backend.options().kv_cache);
    const bool pc_resident = backend.options().prefix_cache;
    const bool mb_pc = pc_resident && backend.options().mb_prefix_cache &&
                       getenv("STARLIGHT_MB_PREFIX_DISABLE") == nullptr;

    const bool mtp = !dflash2 && backend.options().mtp_k > 0 && requests[0].mtp_k > 0;
    const bool drafting = mtp || dflash2;
    const int k    = mtp ? backend.options().mtp_k
                         : (dflash2 ? requests[0].mtp_k : 0);
    const int T    = k + 1;
    const std::uint32_t start_free = hooks != nullptr ? hooks->start_free_mask : 0u;
    TpSessionDriver* const session = hooks != nullptr ? hooks->session : nullptr;
    const bool session_mode        = session != nullptr;
    const bool join_armed          = session_mode;
    const bool lane_ram_copy = host_kv_lane_copy_armed(join_armed, mb_pc, backend.options().host_kv_mib, d2_host_kv_env_enabled());
    const bool piece_mode = join_armed && hooks->read_piece_tokens > 0;
    int d2_mb_ext_rows = 0;
    if (dflash2 && k == backend.options().mtp_k) {
        const int cfg_rows = tp2_d2_mb_ext_rows(backend.options(), static_cast<int>(N));
        if (cfg_rows > 0) {
            const int ring_lanes = std::max(1, backend.options().max_concurrency);
            const int pool_slots = static_cast<int>(backend.rank(0).decoder->linear_attention.slot_count());
            d2_mb_ext_rows       = std::min(cfg_rows, std::max(0, (pool_slots - ring_lanes) / static_cast<int>(N) - T));
        }
    }
    const int Tcap = T + d2_mb_ext_rows;
    if (mtp) {
        const int L = static_cast<int>(backend.options().max_concurrency);
        const int need = L + L * T;
        const int have = std::max(2 * L + (mtp ? 2 * k + 1 : 1), L * (k + 2));
        if (N > static_cast<std::size_t>(L) || need > have) {
            throw std::invalid_argument("batched MTP: GDN slot ring capacity exceeded");
        }
        for (const auto& r : requests) {
            if (r.mtp_k == 0 || r.use_lookup) {
                throw std::invalid_argument("batched MTP: every lane must request MTP and disable lookup");
            }
        }
    }

    TpRequestState req_state(0, backend.world());
    std::barrier sync_bar(backend.world());
    std::atomic<bool> should_stop{false};
    struct LaneState {
        const TpRequestConfig* req = nullptr;
        TokenCallback cb;
        std::vector<int> history;
        std::vector<int> generated;
        int cur_anchor = 0;
        int cur_F = 0;
        std::vector<int> drafts;
        std::vector<std::int32_t> q_ids;
        std::vector<float> q_probs;
        int cur_slot = 0;
        int extents = 0;
        bool done = false;
        FinishReason finish = FinishReason::OutputLimit;
        double prefill_ms = 0.0;
        long rounds = 0;
        long accepted = 0;
        long ext_rounds = 0;
        long ext_rows = 0;
        long ext_accepted = 0;
        starlight::runtime::tp2::PosAcceptHistogram pos_hist;
        int prefix_restore_src = 0;
        int prefix_tokens = 0;
        int prefix_demoted = 0;
        bool reported = false;
        std::chrono::steady_clock::time_point t_decode0{};
    };
    std::vector<LaneState> lanes(N);
    for (std::size_t i = 0; i < N; ++i) {
        lanes[i].req = &requests[i];
        lanes[i].cb  = i < token_cbs.size() ? token_cbs[i] : nullptr;
        lanes[i].history = requests[i].prompt_tokens;
        stats[i].prompt_tokens = static_cast<int>(requests[i].prompt_tokens.size());
    }
    std::atomic<std::uint32_t> start_abandoned{0};
    const auto lane_starts_free = [&](std::size_t b) { return (((start_free | start_abandoned.load(std::memory_order_acquire)) >> b) & 1u) != 0u; };
    {
        if (N < 32 && (start_free >> N) != 0u) {
            throw std::invalid_argument("batched run: start_free_mask names a lane that does not exist (N=" + std::to_string(N) + ")");
        }
        std::size_t present = 0;
        for (std::size_t i = 0; i < N; ++i) {
            if (lane_starts_free(i)) {
                lanes[i].done     = true;
                lanes[i].reported = true;
                lanes[i].finish   = FinishReason::Cancelled;
            } else {
                ++present;
            }
        }
        if (present == 0) { throw std::invalid_argument("batched run: every lane starts free, there is nothing to run"); }
    }
    if (start_free != 0u && !dflash2 && !join_armed) {
        throw std::invalid_argument("batched run: free lanes at the start are only served by the DFlash2 rounds and by the MTP rounds of a run that takes chats in (step S2a)");
    }

    auto is_stop_token = [&](const TpRequestConfig& req, int id) {
        for (int s : req.stop_token_ids) { if (id == s) return true; }
        return false;
    };

    std::vector<int> local_generated(N, 0);
    std::vector<std::atomic<int>> active(N);
    for (std::size_t i = 0; i < N; ++i) { active[i].store(lane_starts_free(i) ? 0 : 1, std::memory_order_relaxed); }
    std::atomic<int> read_lane{-1};
    std::atomic<int> sess_kind{0};
    std::atomic<std::uint32_t> sess_lane{0};
    std::atomic<int> sess_flag{0};
    std::atomic<const std::atomic<bool>*> sess_cancel{nullptr};
    std::atomic<int> read_poll_left{0};
    std::atomic<bool> session_failed{false};
    std::exception_ptr session_error;
    std::vector<std::shared_ptr<void>> lane_hold(N);
    std::vector<long long> sess_pieces(N, 0);
    std::vector<std::chrono::steady_clock::time_point> sess_read_began(N);
    using starlight::runtime::tp2::kSessionUnreported;
    std::vector<std::uint32_t> sess_reported(N, kSessionUnreported);
    double decode_seconds_host = 0.0;

    const auto fill_lane_stats = [&](std::size_t i, double decode_s) {
        stats[i].generated_tokens = static_cast<int>(lanes[i].generated.size());
        stats[i].output_tokens = lanes[i].generated;
        stats[i].finish_reason = lanes[i].finish;
        stats[i].prefill_ms    = lanes[i].prefill_ms;
        stats[i].prefill_tps   = (lanes[i].prefill_ms > 0.0)
            ? static_cast<double>(stats[i].prompt_tokens) / (lanes[i].prefill_ms / 1000.0) : 0.0;
        stats[i].decode_seconds = decode_s;
        stats[i].decode_tps     = (decode_s > 0.0)
            ? static_cast<double>(stats[i].generated_tokens) / decode_s : 0.0;
        stats[i].total_seconds  = lanes[i].prefill_ms / 1000.0 + decode_s;
        stats[i].prefix_reuse_path = lanes[i].prefix_restore_src > 0
            ? PrefixReusePath::RestoreLaneCache
            : PrefixReusePath::FullReset;
        stats[i].reused_prompt_tokens = lanes[i].prefix_restore_src > 0
            ? static_cast<std::uint32_t>(std::max(0, lanes[i].prefix_tokens)) : 0U;
        if (drafting && lanes[i].rounds > 0) {
            stats[i].rounds          = static_cast<int>(lanes[i].rounds);
            stats[i].accepted_drafts = lanes[i].accepted;
            stats[i].mean_a_per_round = static_cast<double>(lanes[i].accepted) / lanes[i].rounds;
            const long proposed = lanes[i].rounds * k + lanes[i].ext_rows;
            stats[i].extra_drafted_tokens = lanes[i].ext_rows;
            stats[i].acceptance_rate = proposed > 0
                ? static_cast<double>(lanes[i].accepted) / proposed : 0.0;
            stats[i].tokens_per_round = static_cast<double>(stats[i].generated_tokens) /
                                        static_cast<double>(lanes[i].rounds);
        }
    };
    const auto report_lane = [&](std::size_t b) {
        if (lanes[b].reported || !lanes[b].done) { return; }
        lanes[b].reported = true;
        if (b < backend.rank(0).lane_cache.size()) { backend.rank(0).lane_cache[b].last_used = lane_use_tick(); }
        if (hooks == nullptr || !hooks->lane_done) { return; }
        const double own_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - lanes[b].t_decode0).count();
        fill_lane_stats(b, own_s);
        try {
            hooks->lane_done(b, TpRunStats(stats[b]));
        } catch (...) {
            std::fprintf(stderr, "[tp2] lane_done hook threw for lane %zu (dropped)\n", b);
        }
        if (session_mode && hooks->lane_cache_changed) {
            try {
                hooks->lane_cache_changed(b);
            } catch (...) {
                std::fprintf(stderr, "[tp2] lane_cache_changed hook threw for lane %zu (dropped)\n", b);
            }
        }
    };

    int* tok_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&tok_pinned),
                             static_cast<std::size_t>(N) * sizeof(int), cudaHostAllocDefault));

    auto worker = [&](int rank, TpRankState& st, cudaStream_t s) {
        std::chrono::steady_clock::time_point t_decode_start{};
        starlight::runtime::tp2::RoundSpans mb_round_spans;
        std::atomic<double> mb_verdict_wait_ms{0.0};
        std::atomic<long>   mb_verdict_n{0};
        std::atomic<double> mb_orders_wait_ms{0.0};
        std::atomic<long>   mb_orders_n{0};
        try {
            cudaSetDevice(st.ctx.device);
            auto staging_scope = st.staging.scope();
            auto work_scope    = st.work.scope();
            ArenaPeakReport arena_peak_report{st, rank, "mb"};
            start_trace(rank, "rank: thread started");
            st.text->set_prefill_rewrite_checkpoint_frontier(-1);
            st.text->set_mtp_proposal_extent(0);
            st.text->set_decode_step(0);
            const auto write = [&](Tensor& t, int value) {
                CUDA_CHECK(cudaMemcpyAsync(t.data, &value, sizeof(int), cudaMemcpyHostToDevice, s));
            };

            const int nv_l = static_cast<int>(st.logits.ne[0]);
            const int n_prop_vocab = backend.rank(0).has_draft_head
                ? static_cast<int>(backend.rank(0).draft_vocab_ids.size()) / backend.world()
                : nv_l;
            const Tp2StageProfile batch_staging_profile{.lanes=static_cast<int>(N), .rows=nv_l,
                .proposal_rows=n_prop_vocab, .k=k, .k_buf=k, .width=T, .capacity_width=Tcap,
                .world=backend.world(), .vision=st.vision_out.p != nullptr, .mtp=mtp};
            Tensor mb_seed_hid, mb_d0, mb_arh, mb_arnext, mb_prop;
            Tensor mtp_read_ids, mtp_read_pos, mtp_read_ph, mtp_read_last;
            int mtp_read_cap = 0;
            Tensor mb_vids, mb_vpos, mb_vvc, mb_kvr, mb_slt2, mb_ext, mb_basep, mb_len;
            Tensor mb_vrope, mb_vrope_delta;
            Tensor mb_d2vc, mb_vfull_ns;
            Tensor mb_vhid, mb_vlog, mb_vfull, mb_tgt, mb_drafts, mb_lic, mb_licc, mb_acc;
            Tensor mb_front, mb_remain, mb_alignids, mb_arpos, mb_arrope, mb_arvalid;
            Tensor mb_aligid, mb_anch, mb_vcalign, mb_arh2, mb_tgt_rm, mb_vwin;
            int* acc_pin = nullptr; int* lic_pin = nullptr;
            if (drafting) {
                CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&acc_pin), (N + Tcap * N) * 4,
                                         cudaHostAllocDefault));
                lic_pin = acc_pin + N;
            }
            Tensor mb_rope0, mb_pos_c, mb_rope_c, mb_vc_c;
            Tensor mb_head_in, mb_head_out;
            Tensor mb_ar_ids_w, mb_ar_hid_w, mb_ar_out_w, mb_ar_pos_w, mb_ar_rope_w;
            std::vector<Tensor> mb_arout;
            if (drafting) {
                mb_vhid     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vhid, batch_staging_profile);
                mb_aligid   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_aligid, batch_staging_profile);
                mb_vlog     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vlog, batch_staging_profile);
                mb_vfull    = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vfull, batch_staging_profile);
                mb_vfull_ns = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vfull_ns, batch_staging_profile);
                mb_prop     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_prop, batch_staging_profile);
                mb_seed_hid = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_seed_hid, batch_staging_profile);
                mb_arh      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arh, batch_staging_profile);
                mb_arnext   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arnext, batch_staging_profile);
                mb_arh2     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arh2, batch_staging_profile);
                mb_tgt      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_tgt, batch_staging_profile);
                mb_tgt_rm   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_tgt_rm, batch_staging_profile);
                mb_drafts   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_drafts, batch_staging_profile);
                mb_lic      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_lic, batch_staging_profile);
                mb_licc     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_licc, batch_staging_profile);
                mb_acc      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_acc, batch_staging_profile);
                mb_front    = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_front, batch_staging_profile);
                mb_remain   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_remain, batch_staging_profile);
                mb_alignids = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_alignids, batch_staging_profile);
                mb_arpos    = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arpos, batch_staging_profile);
                mb_arrope   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arrope, batch_staging_profile);
                mb_arvalid  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arvalid, batch_staging_profile);
                mb_vwin     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vwin, batch_staging_profile);
                mb_rope0    = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_rope0, batch_staging_profile);
                mb_pos_c    = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_pos_c, batch_staging_profile);
                mb_rope_c   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_rope_c, batch_staging_profile);
                mb_vc_c     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vc_c, batch_staging_profile);
                mb_anch     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_anch, batch_staging_profile);
                mb_vcalign  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vcalign, batch_staging_profile);
                mb_ar_ids_w  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_ar_ids_w, batch_staging_profile);
                mb_ar_hid_w  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_ar_hid_w, batch_staging_profile);
                mb_ar_out_w  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_ar_out_w, batch_staging_profile);
                mb_ar_pos_w  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_ar_pos_w, batch_staging_profile);
                mb_ar_rope_w = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_ar_rope_w, batch_staging_profile);
                mb_head_in   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_head_in, batch_staging_profile);
                mb_head_out  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_head_out, batch_staging_profile);
                mb_vids     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vids, batch_staging_profile);
                mb_vpos     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vpos, batch_staging_profile);
                if (st.vision_out.p != nullptr) {
                    mb_vrope       = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vrope, batch_staging_profile);
                    mb_vrope_delta = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vrope_delta, batch_staging_profile);
                }
                mb_vvc      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_vvc, batch_staging_profile);
                mb_d2vc     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_d2vc, batch_staging_profile);
                mb_kvr      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_kvr, batch_staging_profile);
                mb_slt2     = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_slt2, batch_staging_profile);
                mb_ext      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_ext, batch_staging_profile);
                mb_basep    = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_basep, batch_staging_profile);
                mb_len      = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_len, batch_staging_profile);
                mb_d0       = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_d0, batch_staging_profile);
                { std::vector<int> z(N, 0);
                  CUDA_CHECK(cudaMemcpy(mb_rope0.data, z.data(), N * 4, cudaMemcpyHostToDevice)); }
                for (int s = 0; s + 1 < k; ++s) {
                    mb_arout.push_back(tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_arout, batch_staging_profile));
                }
                if (mtp && piece_mode) {
                    mtp_read_cap  = tp2_longest_prompt_tokens(backend.options().max_context, backend.options().kv_capacity, backend.pool_geometry().shared ? static_cast<int>(backend.pool_geometry().chat_tokens_max) : 0);
                    mtp_read_ids  = st.staging.alloc(DType::I32, {mtp_read_cap});
                    mtp_read_pos  = st.staging.alloc(DType::I32, {mtp_read_cap});
                    mtp_read_ph   = st.staging.alloc(DType::BF16, {5120, static_cast<int>(st.text->prefill_chunk())});
                    mtp_read_last = st.staging.alloc(DType::BF16, {5120, 1});
                }
            }

            std::vector<int> t0(N, 0);

            using D2CfgB     = starlight::targets::qwen3_6_27b::detail::DFlash2Config;
            using D2VariantB = starlight::targets::qwen3_6_27b::detail::Variant;
            const auto* d2w_b      = (dflash2 && st.model->runtime.dflash2) ? &*st.model->runtime.dflash2 : nullptr;
            const bool d2_catchup_b = dflash2 && d2_catchup_env_enabled() && d2w_b != nullptr;
            const int d2_stage_cols = d2_catchup_b ? static_cast<int>(st.text->prefill_chunk()) : 1;
            std::vector<int> d2_fed_lo(N, -1), d2_fed_cols(N, 0), d2_pool_floor(N, 0);
            const auto ensure_d2_state = [&]() {
                const int d2_T = Tcap;
                const int d2_N = static_cast<int>(N);
                if (st.dflash2 && st.dflash2_width == d2_T && st.dflash2_lanes == d2_N &&
                    st.dflash2->prefill_features.ne[1] == d2_stage_cols) {
                    return;
                }
                runtime::DFlash2PersistentLayout layout;
                starlight::LayoutBuilder lb;
                layout.local = starlight::plan_cyclic_kv_cache(
                    lb, static_cast<std::uint32_t>(D2CfgB::block_count),
                    static_cast<std::uint32_t>(D2CfgB::sliding_window), D2CfgB::heads_kv,
                    D2CfgB::head_dim, d2_N);
                layout.prefill_features  = lb.add_tensor(DType::BF16, {D2CfgB::feature_rows, d2_stage_cols}, 256,
                                                         "dflash2 prefill features");
                layout.prefill_positions = lb.add_tensor(DType::I32, {d2_stage_cols}, 256,
                                                         "dflash2 prefill positions");
                layout.pending_features =
                    lb.add_tensor(DType::BF16, {D2CfgB::feature_rows, d2_T, d2_N}, 256,
                                  "dflash2 pending features");
                const std::size_t bytes = lb.finish(256, "dflash2 persistent");
                st.dflash2.reset();
                st.dflash2_backing = starlight::DeviceBuffer(bytes);
                CUDA_CHECK(cudaMemset(st.dflash2_backing.p, 0, bytes));
                const DeviceSpan span{st.dflash2_backing.p, st.dflash2_backing.bytes};
                st.dflash2 = std::make_unique<runtime::DFlash2PersistentState>(span, layout);
                st.dflash2_width = d2_T;
                st.dflash2_lanes = d2_N;
                st.dflash2->mask_row_finite =
                    d2_probe_mask_row_finite(st.model->runtime.token_embedding, st.model->runtime.vocab_domain.rows, s);
                std::printf("[rank %d] dflash2 state: %zu MiB (pool %dx%d x %d heads x "
                            "%d, T=%d lanes=%d prefill-tap stage %d cols) mask_id=%d mask_row_finite=%d\n", rank, bytes >> 20,
                            D2CfgB::block_count,
                            D2CfgB::sliding_window, D2CfgB::heads_kv, D2CfgB::head_dim, d2_T,
                            d2_N, d2_stage_cols,
                            starlight::runtime::tp2::dflash2_effective_mask_id(st.model->runtime.vocab_domain.rows, D2CfgB::mask_token_id),
                            st.dflash2->mask_row_finite ? 1 : 0);
                std::fflush(stdout);

                if (!st.batched_chain_arena) {
                    st.batched_chain_backing = starlight::DeviceBuffer(64ull << 20);
                    st.batched_chain_arena = std::make_unique<starlight::DeviceArena>(
                        starlight::DeviceSpan{st.batched_chain_backing.p,
                                           st.batched_chain_backing.bytes});
                }
            };
            if (dflash2) { ensure_d2_state(); }
            const auto d2_plane_view = [&](int w) {
                const Tensor& plane = st.dflash2->pending_features;
                return Tensor(plane.data, plane.dtype, {plane.ne[0], w, plane.ne[2]});
            };

            const auto lane_rope_delta = [&](std::size_t b) -> std::int32_t {
                return (b < lanes.size() && lanes[b].req != nullptr && lanes[b].req->media != nullptr) ? lanes[b].req->media->rope_delta : 0;
            };
            const auto lane_rope_positions = [&](const Tensor& base, int width, const std::vector<std::size_t>& lane_of_row, Tensor& storage, Tensor& delta_storage) -> Tensor {
                bool any = false;
                for (const std::size_t b : lane_of_row) { any = any || lane_rope_delta(b) != 0; }
                if (!any || storage.data == nullptr || delta_storage.data == nullptr) { return base; }
                const int rows = static_cast<int>(lane_of_row.size());
                std::vector<int> delta_h(static_cast<std::size_t>(rows), 0);
                for (int r = 0; r < rows; ++r) { delta_h[static_cast<std::size_t>(r)] = lane_rope_delta(lane_of_row[static_cast<std::size_t>(r)]); }
                CUDA_CHECK(cudaMemcpy(delta_storage.data, delta_h.data(), delta_h.size() * 4, cudaMemcpyHostToDevice));
                Tensor out = Tensor(storage.data, DType::I32, {width, rows});
                CUDA_CHECK(cudaMemcpyAsync(out.data, base.data, static_cast<std::size_t>(width) * static_cast<std::size_t>(rows) * 4, cudaMemcpyDeviceToDevice, s));
                for (int r = 0; r < rows; ++r) {
                    if (delta_h[static_cast<std::size_t>(r)] == 0) { continue; }
                    Tensor row = Tensor(static_cast<char*>(out.data) + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) * 4, DType::I32, {width});
                    Tensor dl  = Tensor(static_cast<char*>(delta_storage.data) + static_cast<std::size_t>(r) * 4, DType::I32, {1});
                    ops::offset_i32_positions(row, dl, row, s);
                }
                return out;
            };
            struct LanePrefill {
                int prefix_len = 0;
                bool snap_restore = false;
                bool full_hit = false;
                std::size_t resolved_lcp = 0;
                int d2_carried_lo_b = -1;
                int mtp_keep = 0;
                std::uint32_t cursor = 0;
                std::uint32_t end = 0;
                std::uint32_t chunk_limit = 0;
                bool gdn_parked = false;
                bool ckpt_keep = false;
                std::uint32_t ckpt_start = 0;
                std::uint32_t cache_prefix = 0;
                bool cut_ledger = false;
                int pc_chunks = 0;
                Tensor mtp_ids, mtp_pos, ph_scratch, last_mh;
                int t0_token = 0;
                int d2_feed_from = 0;
                int d2_feed_chunks = 0;
                std::uint32_t d2_chunk_begin = 0;
                std::chrono::steady_clock::time_point t_lane_prefill{};
                double busy_ms = 0.0;
                struct MediaLane {
                    std::optional<PreparedPromptData> prompt;
                    runtime::VisionPrefillPlan plan;
                    std::unique_ptr<runtime::schedule::VisionPrefillSession> vision;
                };
                std::unique_ptr<MediaLane> media;
            };
            std::vector<LanePrefill> lane_prefill(N);
            std::vector<std::uint8_t> pool_taken(static_cast<std::size_t>(std::max<int>(st.lanes, static_cast<int>(N))), 0);
            std::vector<std::uint32_t> pool_want(static_cast<std::size_t>(std::max<int>(st.lanes, static_cast<int>(N))), 0U);
            const auto pool_kinds_of = [&](std::size_t b, std::vector<starlight::runtime::tp2::LaneKind>& kinds, std::vector<std::uint32_t>& caps) {
                using starlight::runtime::tp2::LaneKind;
                const std::size_t S = static_cast<std::size_t>(st.lanes);
                kinds.assign(S, LaneKind::Idle);
                caps.assign(S, 0U);
                for (std::size_t i = 0; i < S; ++i) {
                    if (i == b || i >= N || lanes[i].done || lanes[i].req == nullptr) { continue; }
                    if (pool_taken[i] != 0) {
                        kinds[i] = LaneKind::Running;
                    } else if (join_lane_claim(request_ledger(*lanes[i].req), st.lane_cache, static_cast<int>(i)) > 0) {
                        kinds[i] = LaneKind::Assigned;
                        caps[i]  = lane_pool_request_pages(backend, *lanes[i].req);
                    }
                }
            };
            const auto prefill_begin = [&](std::size_t b, std::uint32_t chunk_cap) {
                LanePrefill& lp = lane_prefill[b];
                start_trace(rank, "prefill_begin: enters");
                lp = LanePrefill{};
                int& prefix_len = lp.prefix_len;
                bool& snap_restore = lp.snap_restore;
                bool& full_hit = lp.full_hit;
                std::size_t& resolved_lcp = lp.resolved_lcp;
                int& d2_carried_lo_b = lp.d2_carried_lo_b;
                const TpRequestConfig& req = *lanes[b].req;
                const int plen = static_cast<int>(req.prompt_tokens.size());
                lp.t_lane_prefill = std::chrono::steady_clock::now();
                if (req.media != nullptr) {
                    lp.media = std::make_unique<LanePrefill::MediaLane>();
                    tp2_build_media_session(st, req, lp.media->prompt, lp.media->plan, lp.media->vision);
                }
                if (st.pool_shared) {
                    std::vector<starlight::runtime::tp2::LaneKind> pool_kinds;
                    std::vector<std::uint32_t> pool_caps;
                    pool_kinds_of(b, pool_kinds, pool_caps);
                    pool_taken[b] = 0;
                    pool_want[b]  = lane_pool_request_pages(backend, req);
                    std::string pool_why;
                    if (!lane_pool_take_begin(backend, st, s, rank, b, pool_want[b], pool_kinds, pool_caps, mtp, &pool_why)) {
                        throw std::runtime_error("the pool of chat memory cannot take this chat: " + pool_why);
                    }
                    pool_taken[b] = 1;
                }
                const PagedKVCacheView& lane_view = (b == 0)
                    ? st.kv_view
                    : st.lane_views[static_cast<std::size_t>(b - 1)];
                st.text->set_kv_view(lane_view);
                if (mtp) {
                    st.text->set_mtp_view(b == 0 ? st.mtp_view
                                                 : st.mtp_lane_views[static_cast<std::size_t>(b - 1)]);
                    if (b == 0) { st.mtp_kv_alloc.publish_mapping(s); }
                    else        { st.mtp_lane_allocs[static_cast<std::size_t>(b - 1)].publish_mapping(s); }
                }
                if (lane_ram_copy && req.prefix_cache) {
                    dflash2_lane_host_kv_step(backend, st, s, rank, b, request_ledger(req), plen, mtp);
                }
                lane_pool_take_end(st, s, rank, b, pool_want[b]);
                auto& entry = st.lane_cache[b];
                {
                    const int P = prefix_cache_window(backend.options().prefix_cache_capacity,
                                                      backend.prefix_context_tokens());
                static const bool mtp_restore_override =
                    getenv("STARLIGHT_MTP_RESTORE_OVERRIDE") != nullptr;
                const auto res = resolve_lane_prefix(entry, request_ledger(req), plen, P,
                                                     (mb_pc && req.prefix_cache) ||
                                                         mtp_restore_override);
                    prefix_len = res.prefix_len;
                    if (mtp && prefix_len > 0 && !mtp_restore_override) {
                        const bool no_ckpt   = !entry.mtp_ckpt_valid;
                        const bool short_ckt = entry.mtp_ckpt_valid &&
                                               entry.mtp_ckpt_tokens < prefix_len;
                        if (getenv("STARLIGHT_MB_MTPHASH") != nullptr) {
                            std::fprintf(stderr,
                                         "[MTPHASH-ADMIT] rank=%d lane=%zu plen=%d prefix_len=%d "
                                         "ckpt_valid=%d ckpt_tok=%d\n",
                                         rank, b, plen, prefix_len, no_ckpt ? 0 : 1,
                                         entry.mtp_ckpt_tokens);
                            std::fflush(stderr);
                        }
                        if (no_ckpt) { prefix_len = 0; }
                        else if (short_ckt) { prefix_len = entry.mtp_ckpt_tokens; }
                    }
                    resolved_lcp = res.lcp;
                    if (pc_enabled()) {
                        const char* src = res.snap_restore ? "SNAP"
                                            : (res.prefix_len > 0 ? "GDNCKPT" : "NONE");
                        long long hv[4] = { (long long)res.prefix_len, (long long)res.lcp,
                                            (long long)entry.cached_tokens.size(), (long long)plen };
                        char tag[64];
                        std::snprintf(tag, sizeof(tag), "PC_LCP:L%zu", b);
                        pg_emitf(plen, tag, rank, pc_hash_ints(hv, 4),
                                 "lane=%zu lcp=%zu source=%s ledger=%zu req=%d",
                                 b, res.lcp, src, entry.cached_tokens.size(), plen);
                    }
                    snap_restore = res.snap_restore && (entry.snap_has_mtp == mtp);
                    if (mb_slotdbg() && res.snap_restore && !snap_restore) {
                        std::fprintf(stderr,
                                     "[SLOTDBG] snap_demoted rank=%d lane=%zu snap_tc=%d "
                                     "park_tc=%lld snap_has_mtp=%d mtp=%d\n",
                                     rank, b, entry.kvarn_prefix_snap.token_count,
                                     (long long)entry.gdn_ckpt_token_count,
                                     entry.snap_has_mtp ? 1 : 0, mtp ? 1 : 0);
                        std::fflush(stderr);
                    }
                    if (prefix_len > 0 && prefix_len == plen &&
                        (req.sampling.temperature > 0.0f || entry.cached_t0_token < 0)) {
                        prefix_len   = 0;
                        snap_restore = false;
                    }
                    if (prefix_len > 0 && prefix_len == plen && mtp && !mtp_full_hit_has_seed(entry, plen)) {
                        prefix_len   = 0;
                        snap_restore = false;
                    }
                    if (kvarn_batched && prefix_len > 0 &&
                        kvarn_unaligned_gdn_only_restore(
                            prefix_len, snap_restore && entry.kvarn_prefix_snap.token_count == prefix_len,
                            kvarn_snapshot_partial(!snap_restore && entry.gdn_ckpt_valid && prefix_len == static_cast<int>(entry.gdn_ckpt_token_count) && entry.snap_has_mtp == mtp,
                                                   entry.kvarn_prefix_snap.valid, entry.kvarn_prefix_snap.token_count, prefix_len))) {
                        if (rank == 0) {
                            std::fprintf(stderr, "[prefix] lane=%zu restore at %d tokens refused: the KVarN cache holds no tile for an unaligned checkpoint, so the chat is read again from its first word\n", b, prefix_len);
                        }
                        prefix_len   = 0;
                        snap_restore = false;
                    }
                    full_hit     = (prefix_len == plen);
                }
                if (prefix_len > 0) {
                    auto& gdn   = st.decoder->linear_attention;
                    for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
                        const Tensor& csrc = entry.gdn_ckpt_conv[layer];
                        const Tensor cdst = gdn.conv_slot(layer, static_cast<std::uint32_t>(b));
                        CUDA_CHECK(cudaMemcpyAsync(cdst.data, csrc.data, csrc.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                        const Tensor& rsrc = entry.gdn_ckpt_rec[layer];
                        const Tensor rdst = gdn.recurrent_slot(layer, static_cast<std::uint32_t>(b));
                        CUDA_CHECK(cudaMemcpyAsync(rdst.data, rsrc.data, rsrc.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                    }
                    if (mb_slotdbg()) {
                        const std::uint64_t eh = pg_gdn_entry_hash(entry, s);
                        const std::uint64_t sh = pg_gdn_slot_hash(
                            st.decoder->linear_attention, static_cast<std::int32_t>(b), s,
                            std::size_t(-1));
                        const char* park_verdict = entry.gdn_park_hash_valid
                            ? (entry.gdn_park_hash == eh ? "MATCH" : "STALE <<<")
                            : "UNKNOWN";
                        std::fprintf(stderr,
                                     "[SLOTDBG] restore rank=%d lane=%zu park_tc=%lld entry_h=%016llx "
                                     "slot_h=%016llx copy_faithful=%s park_h=%016llx park_bytes=%s\n",
                                     rank, b, (long long)entry.gdn_ckpt_token_count,
                                     (unsigned long long)eh, (unsigned long long)sh,
                                     eh == sh ? "YES" : "NO <<<",
                                     (unsigned long long)(entry.gdn_park_hash_valid
                                                              ? entry.gdn_park_hash
                                                              : 0),
                                     park_verdict);
                        std::fflush(stderr);
                        std::string pg_guard;
                        const PagedKVCacheView* mtpv =
                            (b == 0) ? &st.mtp_view
                                     : (b - 1 < st.mtp_lane_views.size() ? &st.mtp_lane_views[b - 1]
                                                                         : nullptr);
                        const std::string pages =
                            slotdbg_pages(lane_view, st.decoder->text_kv.layers(), mtpv,
                                          prefix_len / 64, s, &pg_guard);
                        std::fprintf(stderr,
                                     "[SLOTDBG-PAGES] point=restore disp=%d rank=%d lane=%zu K=%d sha=%016llx "
                                     "pages=%s%s%s\n",
                                     g_mb_phase_dispatch.load() + 1,
                                     rank, b, prefix_len / 64,
                                     (unsigned long long)mb_prompt_sha(req.prompt_tokens),
                                     pages.c_str(),
                                     pg_guard.empty() ? "" : " GUARD:", pg_guard.c_str());
                        std::fflush(stderr);
                    }
                    if (pc_enabled()) {
                        char tag[64];
                        long long hv[2] = { (long long)prefix_len, (long long)b };
                        std::snprintf(tag, sizeof(tag), "PC_RESTORE:L%zu:gdn", b);
                        pg_emitf(plen, tag, rank,
                                 pg_gdn_slot_hash(st.decoder->linear_attention,
                                                  static_cast<std::int32_t>(b), s),
                                 "lane=%zu len=%d per_rank=1", b, prefix_len);
                        std::snprintf(tag, sizeof(tag), "PC_RESTORE:L%zu:tile_reset", b);
                        pg_emitf(plen, tag, rank, pc_hash_ints(hv, 2), "lane=%zu len=%d",
                                 b, prefix_len);
                    }
                    st.text->kvarn_reset_inflight();
                    st.text->kvarn_rewind_text(prefix_len);
                    if (getenv("STARLIGHT_MB_MTPHASH") != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        std::string guard_m;
                        const std::string mp = slotdbg_pages(
                            (b == 0) ? st.mtp_view
                                     : st.mtp_lane_views[static_cast<std::size_t>(b - 1)],
                            1, nullptr, plen / 64, s, &guard_m);
                        std::fprintf(stderr, "[MTPHASH-RESTORE] rank=%d lane=%zu stage=pre_rewind_mtp plen=%d mtp=%s g=%s\n",
                                     rank, b, plen, mp.c_str(), guard_m.c_str());
                        std::fflush(stderr);
                    }
                    if (pc_enabled()) {
                        char tag[64];
                        long long hv[2] = { (long long)prefix_len, (long long)b };
                        std::snprintf(tag, sizeof(tag), "PC_RESTORE:L%zu:rewind_text", b);
                        pg_emitf(plen, tag, rank, pc_hash_ints(hv, 2), "lane=%zu len=%d",
                                 b, prefix_len);
                    }
                    st.text->kvarn_rewind_mtp(prefix_len);
                    if (mtp && entry.mtp_ckpt_valid && entry.mtp_ckpt_pages > 0 &&
                        entry.mtp_ckpt_tokens <= prefix_len) {
                        const PagedKVCacheView& rest_mv =
                            (b == 0) ? st.mtp_view
                                     : st.mtp_lane_views[static_cast<std::size_t>(b - 1)];
                        const PagedKVLayerView rest_mlv = rest_mv.layer_view(0);
                        std::vector<std::int32_t> rest_bt(
                            static_cast<std::size_t>(entry.mtp_ckpt_pages));
                        if (rest_mlv.host_block_table != nullptr) {
                            std::copy(rest_mlv.host_block_table,
                                      rest_mlv.host_block_table + entry.mtp_ckpt_pages,
                                      rest_bt.begin());
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(
                                rest_bt.data(), rest_mlv.block_table.data,
                                rest_bt.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                        }
                        mtp_gather_pages(entry, rest_mlv, entry.mtp_ckpt_pages, rest_bt,
                                         false, s);
                    }
                    if (mtp && getenv("STARLIGHT_MB_MTPHASH") != nullptr) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        std::string guard_p;
                        const std::string mp2 = slotdbg_pages((b == 0) ? st.mtp_view : st.mtp_lane_views[static_cast<std::size_t>(b - 1)], 1, nullptr, prefix_len / 64, s, &guard_p);
                        std::uint64_t tile_p = 0;
                        const auto& mw2 = st.kvarn_ws.mtp;
                        if (mw2.k_tile.data != nullptr) {
                            std::vector<std::uint8_t> tb(mw2.k_tile.bytes() + mw2.v_tile.bytes());
                            CUDA_CHECK(cudaMemcpyAsync(tb.data(), mw2.k_tile.data, mw2.k_tile.bytes(), cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaMemcpyAsync(tb.data() + mw2.k_tile.bytes(), mw2.v_tile.data, mw2.v_tile.bytes(), cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            for (std::uint8_t b2 : tb) { tile_p ^= b2; tile_p *= 1099511628211ULL; }
                        }
                        std::fprintf(stderr, "[MTPHASH-RESTORE] rank=%d lane=%zu stage=post_gather plen=%d mtp=%s ws_tc=%d ws_tp=%d ws_cp=%d tile=%016llx ckpt_pages=%d ckpt_tokens=%d\n", rank, b, plen, mp2.c_str(),
                                     mw2.tail_count, mw2.tile_page, mw2.committed_pages, static_cast<unsigned long long>(tile_p), entry.mtp_ckpt_pages, entry.mtp_ckpt_tokens);
                        {
                            const PagedKVCacheView& dmv = (b == 0) ? st.mtp_view : st.mtp_lane_views[static_cast<std::size_t>(b - 1)];
                            const PagedKVLayerView dl = dmv.layer_view(0);
                            auto hbuf = [&](const Tensor* t, std::size_t n) -> std::uint64_t {
                                if (t == nullptr || t->data == nullptr || n == 0) { return 0; }
                                std::vector<std::uint8_t> hb(n);
                                CUDA_CHECK(cudaMemcpyAsync(hb.data(), t->data, n, cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                std::uint64_t hh = 0xcbf29ce484222325ULL;
                                for (std::uint8_t x : hb) { hh ^= x; hh *= 1099511628211ULL; }
                                return hh;
                            };
                            const int np = entry.mtp_ckpt_pages;
                            const std::uint64_t hk = hbuf(entry.mtp_ckpt_k.data(), static_cast<std::size_t>(np) * entry.mtp_ckpt_pgbytes[0]);
                            const std::uint64_t hv = hbuf(entry.mtp_ckpt_v.data(), static_cast<std::size_t>(np) * entry.mtp_ckpt_pgbytes[1]);
                            const std::uint64_t hs = hbuf(entry.mtp_ckpt_kvarn_scales.data(), static_cast<std::size_t>(np) * entry.mtp_ckpt_kvarn_heads * entry.mtp_ckpt_kvarn_chunk);
                            const std::uint64_t hh2 = entry.mtp_ckpt_hid_valid ? hbuf(&entry.mtp_ckpt_hid, static_cast<std::size_t>(5120) * 2 * (kMtpCkptWinCols + 1)) : 0;
                            std::uint64_t ps = 0xcbf29ce484222325ULL;
                            if (dl.kvarn_scale_pages.data != nullptr) {
                                std::vector<std::int32_t> bt2(static_cast<std::size_t>(np), -1);
                                const PagedKVLayerView dl0 = dl;
                                for (int pp = 0; pp < np; ++pp) { bt2[static_cast<std::size_t>(pp)] = dl0.host_block_table != nullptr ? dl0.host_block_table[pp] : -1; }
                                std::vector<std::uint8_t> tb2(entry.mtp_ckpt_kvarn_chunk);
                                for (int pp = 0; pp < np; ++pp) {
                                    if (bt2[static_cast<std::size_t>(pp)] < 0) { continue; }
                                    for (int hd = 0; hd < entry.mtp_ckpt_kvarn_heads; ++hd) {
                                        CUDA_CHECK(cudaMemcpyAsync(tb2.data(), static_cast<const unsigned char*>(dl.kvarn_scale_pages.data) + mtp_kvarn_scale_geom(dl.kvarn_scale_pages).src(entry.mtp_ckpt_kvarn_heads, hd, bt2[static_cast<std::size_t>(pp)]), tb2.size(), cudaMemcpyDeviceToHost, s));
                                        CUDA_CHECK(cudaStreamSynchronize(s));
                                        for (std::uint8_t x : tb2) { ps ^= x; ps *= 1099511628211ULL; }
                                    }
                                }
                            }
                            std::fprintf(stderr, "[MTPHASH-RESTORE] rank=%d lane=%zu stage=post_gather_buf plen=%d np=%d bufK=%016llx bufV=%016llx bufS=%016llx hid=%016llx poolS=%016llx heads=%d(view %d) chunk=%zu scales=%d hid_valid=%d hid_tokens=%d seed_valid=%d\n", rank, b, plen, np,
                                         static_cast<unsigned long long>(hk), static_cast<unsigned long long>(hv), static_cast<unsigned long long>(hs), static_cast<unsigned long long>(hh2), static_cast<unsigned long long>(ps),
                                         entry.mtp_ckpt_kvarn_heads, dl.num_kv_heads, entry.mtp_ckpt_kvarn_chunk, dl.kvarn_scale_pages.data != nullptr ? 1 : 0, entry.mtp_ckpt_hid_valid ? 1 : 0, entry.mtp_ckpt_hid_tokens, entry.mtp_ckpt_seed_valid ? 1 : 0);
                        }
                        std::fflush(stderr);
                    }
                    if (pc_enabled()) {
                        char tag[64];
                        long long hv[2] = { (long long)prefix_len, (long long)b };
                        std::snprintf(tag, sizeof(tag), "PC_RESTORE:L%zu:rewind_mtp", b);
                        pg_emitf(plen, tag, rank, pc_hash_ints(hv, 2), "lane=%zu len=%d mtp=%d",
                                 b, prefix_len, mtp ? 1 : 0);
                    }
                    if (dflash2 && d2_catchup_b && dflash2_window_carry_enabled()) {
                        const std::uint64_t d2_prefix_hash_b = dflash2_prefix_hash(
                            request_ledger(req).data(), static_cast<std::size_t>(prefix_len));
                        const Dflash2WindowCarry& d2_carry_b = entry.d2_window_carry;
                        if (dflash2_carry_applies(d2_carry_b, prefix_len, plen,
                                                  static_cast<std::int64_t>(D2CfgB::sliding_window), d2_prefix_hash_b) &&
                            d2_carry_b.slab.size() == st.dflash2->local.lane_state_bytes()) {
                            st.dflash2->local.copy_lane_from_host(static_cast<std::int32_t>(b), d2_carry_b.slab.data(),
                                                                  d2_carry_b.slab.size(), s);
                            d2_carried_lo_b = d2_carry_b.lo;
                        } else if (dflash2_full_hit_carry_applies(d2_carry_b, prefix_len, plen, d2_prefix_hash_b) &&
                                   d2_carry_b.slab.size() == st.dflash2->local.lane_state_bytes()) {
                            st.dflash2->local.copy_lane_from_host(static_cast<std::int32_t>(b), d2_carry_b.slab.data(),
                                                                  d2_carry_b.slab.size(), s);
                            d2_carried_lo_b = d2_carry_b.lo;
                        }
                        if (rank == 0 && dflash2_window_trace_level() > 0) {
                            std::fprintf(stderr, "[D2-WINDOW-RESTORE] lane=%zu prefix_len=%d plen=%d has_image=%d frontier=%d lo=%d hash_match=%d slab=%zu lane_state=%zu applied_lo=%d\n", b, prefix_len, plen, d2_carry_b.has_image() ? 1 : 0,
                                         static_cast<int>(d2_carry_b.frontier), static_cast<int>(d2_carry_b.lo), d2_carry_b.prefix_hash == d2_prefix_hash_b ? 1 : 0, d2_carry_b.slab.size(), static_cast<std::size_t>(st.dflash2->local.lane_state_bytes()), d2_carried_lo_b);
                        }
                    }
                    const auto& bsnap = entry.kvarn_prefix_snap;
                    const bool bsnap_exact =
                        snap_restore && bsnap.token_count == prefix_len;
                    const bool bsnap_partial = kvarn_snapshot_partial(
                        !snap_restore && entry.gdn_ckpt_valid && prefix_len == static_cast<int>(entry.gdn_ckpt_token_count) && entry.snap_has_mtp == mtp,
                        bsnap.valid, bsnap.token_count, prefix_len);
                    if (kvarn_batched && (bsnap_exact || bsnap_partial)) {
                        if (mb_slotdbg() && bsnap_exact) {
                            const std::uint64_t sh_now = pg_snap_payload_hash(
                                entry.kvarn_prefix_snap, s);
                            std::fprintf(stderr,
                                         "[SLOTDBG] snap_restore rank=%d lane=%zu tc=%d h=%016llx "
                                         "cap_h=%016llx snap_bytes=%s\n",
                                         rank, b, prefix_len, (unsigned long long)sh_now,
                                         (unsigned long long)(entry.snap_capture_hash_valid
                                                                  ? entry.snap_capture_hash
                                                                  : 0),
                                         entry.snap_capture_hash_valid
                                             ? (entry.snap_capture_hash == sh_now ? "MATCH"
                                                                                  : "STALE <<<")
                                             : "UNKNOWN");
                            std::fflush(stderr);
                        }
                        ops::kvarn_restore_prefix_snapshot(st.kvarn_ws, entry.kvarn_prefix_snap,
                                                           s);
                        if (bsnap_partial) {
                            const std::int32_t keep = prefix_len % 64;
                            for (auto& layer : st.kvarn_ws.text) { layer.tail_count = keep; }
                        }
                        if (pc_enabled()) {
                            char tag[64];
                            long long hv[2] = { (long long)prefix_len, (long long)b };
                            std::snprintf(tag, sizeof(tag), "PC_RESTORE:L%zu:kvarn_tail", b);
                            pg_emitf(plen, tag, rank, pc_hash_ints(hv, 2),
                                     bsnap_partial ? "lane=%zu len=%d gated=gdnckpt_partial_snap"
                                                   : "lane=%zu len=%d gated=aligned_snap",
                                     b, prefix_len);
                        }
                        if (st.kvarn_ws.has_staged) {
                            const int pages_hit = prefix_len / 64;
                            for (std::size_t li = 0; li < st.kvarn_ws.staged_text.size(); ++li) {
                                ops::gqa_kvarn_stage_pages(
                                    st.kvarn_ws, st.kv_view.layer_view(static_cast<std::uint32_t>(li)),
                                    st.kvarn_ws.staged_text[li], static_cast<std::int32_t>(li),
                                    pages_hit, s);
                                const auto& layer = st.kvarn_ws.text[li];
                                if (layer.tail_count > 0 && layer.tile_page >= 0 &&
                                    layer.tile_page < st.kvarn_ws.staged_pages) {
                                    ops::gqa_kvarn_stage_from_tile(
                                        layer, st.kvarn_ws.staged_text[li], layer.tile_page, s);
                                }
                            }
                        }
                    }
                    if (rank == 0) {
                        std::printf("[rank %d] batched lane %zu: prefix hit: %d tok "
                                    "(source=%s, ledger=%zu)\n", rank, b, prefix_len,
                                    snap_restore ? "snap" : "gdnckpt",
                                    entry.cached_tokens.size());
                        lanes[b].prefix_restore_src = snap_restore ? 2 : 1;
                        lanes[b].prefix_tokens = prefix_len;
                    }
                } else {
                    if (rank == 0 && resolved_lcp > 0 && mb_pc && req.prefix_cache) {
                        lanes[b].prefix_demoted = 1;
                    }
                    st.lane_cache[b].cache_valid = false;
                    st.text->kvarn_reset_inflight();
                    if (getenv("STARLIGHT_KVARN_ZERO_TILES") != nullptr) {
                        ops::gqa_kvarn_zero_tiles(st.kvarn_ws, true, s);
                    }
                    st.decoder->linear_attention.zero_slot(static_cast<std::int32_t>(b), s);
                }
                st.text->set_linear_state_slots(static_cast<std::int32_t>(b),
                                                static_cast<std::int32_t>(st.lanes + b));
                if (b == 0) { st.kv_alloc.publish_mapping(s); }
                else       { st.lane_allocs[static_cast<std::size_t>(b - 1)].publish_mapping(s); }
                CUDA_CHECK(cudaStreamSynchronize(s));

                const int mtp_keep = (mtp && prefix_len > 0 &&
                                      (entry.snap_has_mtp || entry.mtp_ckpt_valid))
                                         ? prefix_len
                                         : 0;
                lp.mtp_keep = mtp_keep;
                st.text->set_text_kv_base(static_cast<std::int32_t>(prefix_len));
                lp.cursor = static_cast<std::uint32_t>(prefix_len);
                lp.end = static_cast<std::uint32_t>(plen);
                lp.chunk_limit = chunk_cap > 0 ? std::min(chunk_cap, st.text->prefill_chunk()) : st.text->prefill_chunk();
                const std::uint32_t chunk_limit = lp.chunk_limit;
                lp.ckpt_keep =
                    req.prefix_cache && mb_pc && ckpt_kept_valid(st.lane_cache[b], prefix_len);
                lp.ckpt_start = static_cast<std::uint32_t>(prefix_len);
                lp.cache_prefix = static_cast<std::uint32_t>(req.cache_prefix_tokens);
                lp.cut_ledger = lp.cache_prefix > 0 && lp.cache_prefix < static_cast<std::uint32_t>(plen);
                Tensor& mtp_ids = lp.mtp_ids;
                Tensor& mtp_pos = lp.mtp_pos;
                Tensor& ph_scratch = lp.ph_scratch;
                Tensor& last_mh = lp.last_mh;
                if (mtp) {
                    st.text->set_mtp_view(b == 0 ? st.mtp_view
                                                 : st.mtp_lane_views[static_cast<std::size_t>(b - 1)]);
                    if (b == 0) { st.mtp_kv_alloc.publish_mapping(s); }
                    else        { st.mtp_lane_allocs[static_cast<std::size_t>(b - 1)].publish_mapping(s); }
                    if (getenv("STARLIGHT_KVARN_TRACE") != nullptr && rank == 0) {
                        const auto& alloc = (b == 0) ? st.mtp_kv_alloc
                                                     : st.mtp_lane_allocs[static_cast<std::size_t>(b - 1)];
                        std::fprintf(stderr,
                                     "[KVALLOC-PRE] lane=%d alloc=%p data=%p size=%zu\n",
                                     b, static_cast<const void*>(&alloc),
                                     static_cast<const void*>(alloc.page_ids().data()),
                                     alloc.page_ids().size());
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    if (mtp_read_ids.data != nullptr) {
                        if (plen > mtp_read_cap) {
                            throw std::logic_error("batched MTP: a prompt of " + std::to_string(plen) + " tokens is longer than the read set of the run (" + std::to_string(mtp_read_cap) + ", the larger of --max-context and --kv-capacity: the engine admits no prompt beyond a lane)");
                        }
                        mtp_ids    = Tensor(mtp_read_ids.data, DType::I32, {plen});
                        mtp_pos    = Tensor(mtp_read_pos.data, DType::I32, {plen});
                        ph_scratch = Tensor(mtp_read_ph.data, DType::BF16, {5120, static_cast<int>(chunk_limit)});
                        last_mh    = mtp_read_last;
                    } else {
                        mtp_ids    = st.staging.alloc(DType::I32, {plen});
                        mtp_pos    = st.staging.alloc(DType::I32, {plen});
                        ph_scratch = st.staging.alloc(DType::BF16, {5120, static_cast<int>(chunk_limit)});
                        last_mh    = st.staging.alloc(DType::BF16, {5120, 1});
                    }
                    {
                        std::vector<int> ids_h(plen), pos_h(plen);
                        for (int i = 0; i < plen - 1; ++i) { ids_h[i] = req.prompt_tokens[i + 1]; }
                        ids_h[plen - 1] = 0;
                        for (int i = 0; i < plen; ++i) { pos_h[i] = i; }
                        CUDA_CHECK(cudaMemcpyAsync(mtp_ids.data, ids_h.data(), plen * 4,
                                                   cudaMemcpyHostToDevice, s));
                        CUDA_CHECK(cudaMemcpyAsync(mtp_pos.data, pos_h.data(), plen * 4,
                                                   cudaMemcpyHostToDevice, s));
                    }
                    st.text->set_prefill_hidden_override(&ph_scratch);
                }
                lp.d2_feed_from = std::max(0, plen - static_cast<int>(D2CfgB::sliding_window));
                lp.busy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lp.t_lane_prefill).count();
            };

            const auto prefill_piece = [&](std::size_t b, std::uint32_t budget) -> bool {
                LanePrefill& lp = lane_prefill[b];
                start_trace(rank, "prefill_piece: enters");
                const auto t_piece = std::chrono::steady_clock::now();
                const TpRequestConfig& req = *lanes[b].req;
                const int plen = static_cast<int>(req.prompt_tokens.size());
                std::uint32_t& cursor = lp.cursor;
                const std::uint32_t end = lp.end;
                const std::uint32_t chunk_limit = lp.chunk_limit;
                bool& gdn_parked = lp.gdn_parked;
                const bool ckpt_keep = lp.ckpt_keep;
                const std::uint32_t ckpt_start = lp.ckpt_start;
                const std::uint32_t cache_prefix = lp.cache_prefix;
                const int prefix_len = lp.prefix_len;
                const int d2_carried_lo_b = lp.d2_carried_lo_b;
                int& pc_chunks = lp.pc_chunks;
                Tensor& mtp_ids = lp.mtp_ids;
                Tensor& mtp_pos = lp.mtp_pos;
                Tensor& ph_scratch = lp.ph_scratch;
                Tensor& last_mh = lp.last_mh;
                int& t0_token = lp.t0_token;
                const int mtp_keep = lp.mtp_keep;
                const int d2_feed_from = lp.d2_feed_from;
                int& d2_feed_chunks = lp.d2_feed_chunks;
                std::uint32_t& d2_chunk_begin = lp.d2_chunk_begin;
                const PagedKVCacheView& lane_view = (b == 0)
                    ? st.kv_view
                    : st.lane_views[static_cast<std::size_t>(b - 1)];
                st.text->set_kv_view(lane_view);
                st.text->set_linear_state_slots(static_cast<std::int32_t>(b), static_cast<std::int32_t>(st.lanes + b));
                if (b == 0) { st.kv_alloc.publish_mapping(s); }
                else        { st.lane_allocs[static_cast<std::size_t>(b - 1)].publish_mapping(s); }
                const int prefill_row = static_cast<int>(b);
                CUDA_CHECK(cudaMemcpyAsync(st.round->text_kv_table_row.data, &prefill_row,
                                           sizeof(int), cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.round->backend_kv_table_row.data, &prefill_row,
                                           sizeof(int), cudaMemcpyHostToDevice, s));
                write(st.lengths, plen);
                write(st.accepted, 0);
                arm_first_token_sampling(st, req.sampling, s);
                if (mtp) {
                    st.text->set_mtp_view(b == 0 ? st.mtp_view : st.mtp_lane_views[static_cast<std::size_t>(b - 1)]);
                    if (b == 0) { st.mtp_kv_alloc.publish_mapping(s); }
                    else        { st.mtp_lane_allocs[static_cast<std::size_t>(b - 1)].publish_mapping(s); }
                    st.text->set_prefill_hidden_override(&ph_scratch);
                }
                std::uint32_t budget_left = budget;

                const auto d2_catchup_consume = [&](const Tensor& features, const Tensor& positions,
                                                    bool ) {
                    std::int32_t cols = features.ne[1];
                    if (cols <= 0) { return; }
                    Tensor features_tail  = features;
                    Tensor positions_tail = positions;
                    if (cols > static_cast<std::int32_t>(D2CfgB::sliding_window)) {
                        const std::int32_t drop = cols - static_cast<std::int32_t>(D2CfgB::sliding_window);
                        cols                    = static_cast<std::int32_t>(D2CfgB::sliding_window);
                        features_tail           = features.slice(1, drop, cols);
                        positions_tail          = positions.slice(0, drop, cols);
                    }
                    starlight::DeviceArena& d2_arena = *st.batched_chain_arena;
                    auto d2_scope = d2_arena.scope();
                    Tensor fused = d2_arena.alloc(DType::BF16, {D2CfgB::hidden, cols});
                    runtime::schedule::dflash2_fuse_features<D2VariantB>(
                        features_tail, d2w_b->fc, d2w_b->enc_output_norm, fused, s);
                    Tensor counts_dev = d2_arena.alloc(DType::I32, {1});
                    write(counts_dev, cols);
                    constexpr std::size_t kLaneElems = static_cast<std::size_t>(D2CfgB::head_dim) * D2CfgB::sliding_window * D2CfgB::heads_kv;
                    std::array<DFlash2PoolView, D2CfgB::block_count> d2_pools{};
                    for (int l = 0; l < D2CfgB::block_count; ++l) {
                        const auto lv = st.dflash2->local_layer(static_cast<std::uint32_t>(l));
                        if (lv.k.numel() != static_cast<std::int64_t>(kLaneElems * static_cast<std::size_t>(st.dflash2_lanes)) ||
                            lv.v.numel() != lv.k.numel()) {
                            throw std::logic_error("dflash2 batched catch-up: the pool is not lanes x (head_dim x window x heads_kv) elements -- the lane stride assumption drifted from the append kernel");
                        }
                        auto& pv = d2_pools[static_cast<std::size_t>(l)];
                        pv.k             = lv.k;
                        pv.v             = lv.v;
                        pv.k.data        = static_cast<char*>(lv.k.data) + b * kLaneElems * sizeof(std::uint16_t);
                        pv.v.data        = static_cast<char*>(lv.v.data) + b * kLaneElems * sizeof(std::uint16_t);
                        pv.capacity      = lv.capacity;
                        pv.num_kv_heads  = lv.num_kv_heads;
                        pv.head_dim      = lv.head_dim;
                        pv.lane_capacity = lv.lane_capacity;
                    }
                    dflash2_context_append(DFlash2ContextAppendInputs{
                        .weights        = *d2w_b,
                        .fused          = fused,
                        .positions      = static_cast<const std::int32_t*>(positions_tail.data),
                        .counts_device  = static_cast<const std::int32_t*>(counts_dev.data),
                        .pools          = d2_pools.data(),
                        .committed_cols = cols,
                        .lanes          = 1,
                        .rank           = rank,
                        .staging        = d2_arena,
                        .stream         = s});
                    const int chunk_lo = static_cast<int>(d2_chunk_begin) +
                                         (static_cast<std::int32_t>(features.ne[1]) - cols);
                    if (d2_fed_lo[b] < 0) { d2_fed_lo[b] = chunk_lo; }
                    d2_fed_cols[b] += cols;
                    ++d2_feed_chunks;
                };
                runtime::schedule::DFlashFeatureSink d2_prefill_sink;
                if (d2_catchup_b) {
                    d2_prefill_sink = runtime::schedule::dflash2_prefill_feature_sink<D2VariantB>(*st.dflash2, d2_catchup_consume);
                }
                start_trace(rank, "prefill_piece: chunk loop begins");
                while (cursor < end && budget_left > 0) {
                    std::uint32_t nominal = std::min(chunk_limit, end - cursor);
                    if (lp.media != nullptr && req.prefix_cache && (cursor % 64U) != 0U) { nominal = std::min<std::uint32_t>(nominal, 64U - (cursor % 64U)); }
                    const bool finalize = (cursor + nominal >= end);
                    st.text->set_text_kv_base(static_cast<std::int32_t>(cursor));
                    d2_chunk_begin = cursor;
                    const bool d2_feed = d2_catchup_b && static_cast<int>(cursor + nominal) > d2_feed_from;
                    const auto chunk = lp.media != nullptr
                        ? (d2_feed
                               ? st.text->prefill_chunk(*lp.media->prompt, cursor, nominal, *lp.media->vision, finalize, d2_prefill_sink)
                               : st.text->prefill_chunk(*lp.media->prompt, cursor, nominal, *lp.media->vision, finalize))
                        : (d2_feed
                               ? st.text->prefill_chunk(req.prompt_tokens, cursor, nominal, finalize,
                                                        d2_prefill_sink)
                               : st.text->prefill_chunk(req.prompt_tokens, cursor, nominal, finalize));
                    if (lp.media != nullptr) { lp.media->vision->release_encoded_media_payloads(); }
                    if (chunk.processed_tokens == 0) {
                        throw std::runtime_error("batched prefill made no progress");
                    }
                    ++pc_chunks;
                    static const bool mb_chunk_hash =
                        std::getenv("STARLIGHT_MB_CHUNKHASH") != nullptr;
                    if (mb_chunk_hash) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        const std::uint64_t ch_gh = pg_gdn_slot_hash(
                            st.decoder->linear_attention, static_cast<std::int32_t>(b), s,
                            std::size_t(-1));
                        std::fprintf(stderr,
                                     "[CHUNKHASH] rank=%d lane=%zu chunk#=%d span=[%u,%u) "
                                     "gdn=%016llx\n",
                                     rank, b, pc_chunks, cursor, cursor + chunk.processed_tokens,
                                     (unsigned long long)ch_gh);
                        std::fflush(stderr);
                    }
                    if (mtp) {
                        if (finalize) {
                            CUDA_CHECK(cudaMemcpy(&t0_token, st.round->token.data, sizeof(int),
                                                  cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(mtp_ids.data) + (plen - 1),
                                                       &t0_token, sizeof(int),
                                                       cudaMemcpyHostToDevice, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                        }
                        st.text->kvarn_rewind_mtp(mtp_keep);
                        const std::uint32_t mtp_cols = chunk.processed_tokens;
                        Tensor ids_c =
                            mtp_ids.slice(0, static_cast<int>(cursor), static_cast<int>(mtp_cols));
                        Tensor pos_c =
                            mtp_pos.slice(0, static_cast<int>(cursor), static_cast<int>(mtp_cols));
                        Tensor pc = ph_scratch.slice(1, 0, static_cast<int>(mtp_cols));
                        Tensor pc_aff;
                        if (ops::detail::mtp_input_affine_armed())
                            pc_aff = st.staging.alloc(
                                DType::BF16, {5120, static_cast<std::int32_t>(mtp_cols)});
                        const Tensor& pc_in = ops::detail::mtp_input_affine_apply(pc, pc_aff, s);
                        st.text->mtp_forward_batch(ids_c, pc_in, pos_c,
                                                   Envelope{1, cursor + mtp_cols}, pc, -1, nullptr,
                                                   nullptr);
                        if (finalize) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                last_mh.data,
                                static_cast<const char*>(pc.data) +
                                    static_cast<std::size_t>(mtp_cols - 1) * 5120 * 2,
                                5120 * 2, cudaMemcpyDeviceToDevice, s));
                        }
                    }
                    cursor += chunk.processed_tokens;
                    budget_left -= std::min(budget_left, chunk.processed_tokens);
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    if (!gdn_parked && req.prefix_cache && mb_pc &&
                        cut_ckpt_now(cursor, end, cache_prefix, chunk_limit, ckpt_keep, ckpt_start)) {
                        auto& entry = st.lane_cache[b];
                        auto& gdn   = st.decoder->linear_attention;
                        ensure_gdn_park_buffers(st, entry);
                        for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
                            const Tensor csrc =
                                gdn.conv_slot(layer, static_cast<std::uint32_t>(b));
                            CUDA_CHECK(cudaMemcpyAsync(entry.gdn_ckpt_conv[layer].data, csrc.data,
                                                       csrc.bytes(), cudaMemcpyDeviceToDevice, s));
                            const Tensor rsrc =
                                gdn.recurrent_slot(layer, static_cast<std::uint32_t>(b));
                            CUDA_CHECK(cudaMemcpyAsync(entry.gdn_ckpt_rec[layer].data, rsrc.data,
                                                       rsrc.bytes(), cudaMemcpyDeviceToDevice, s));
                        }
                        entry.gdn_ckpt_token_count = static_cast<int>(cursor);
                        entry.gdn_ckpt_valid       = true;
                        if (dflash2 && d2_catchup_b && dflash2_window_carry_enabled()) {
                            Dflash2WindowCarry& d2_carry_b = entry.d2_window_carry;
                            d2_carry_b.clear();
                            const bool d2_carried_now_b = d2_carried_lo_b >= 0 && d2_fed_cols[b] > 0 && d2_fed_lo[b] == prefix_len;
                            if (d2_fed_cols[b] > 0) {
                                try {
                                    start_trace(rank, "carry: capture begins");
                                    d2_carry_b.slab.resize(st.dflash2->local.lane_state_bytes());
                                    start_trace(rank, "carry: slab resized");
                                    st.dflash2->local.copy_lane_to_host(static_cast<std::int32_t>(b), d2_carry_b.slab.data(),
                                                                        d2_carry_b.slab.size(), s);
                                    start_trace(rank, "carry: copied to host");
                                    d2_carry_b.frontier = static_cast<std::int32_t>(cursor);
                                    d2_carry_b.lo = static_cast<std::int32_t>(dflash2_snapshot_lo(
                                        cursor, D2CfgB::sliding_window,
                                        dflash2_first_valid_column(d2_fed_lo[b], d2_carried_now_b ? d2_carried_lo_b : -1)));
                                    d2_carry_b.prefix_hash = dflash2_prefix_hash(request_ledger(req).data(), cursor);
                                } catch (const std::bad_alloc&) {
                                    d2_carry_b.clear();
                                }
                            }
                        }
                        if (mtp) {
                            const PagedKVCacheView& park_mv =
                                (b == 0) ? st.mtp_view
                                         : st.mtp_lane_views[static_cast<std::size_t>(b - 1)];
                            const PagedKVLayerView park_mlv = park_mv.layer_view(0);
                            const int pages_cap = static_cast<int>(cursor) / 64;
                            if (pages_cap > 0 && park_mlv.k_pages.data != nullptr &&
                                park_mlv.v_pages.data != nullptr) {
                                const std::size_t park_pgb[4] = {
                                    static_cast<std::size_t>(park_mlv.k_pages.nb[3]),
                                    static_cast<std::size_t>(park_mlv.v_pages.nb[3]),
                                    park_mlv.k_scale_pages.data != nullptr
                                        ? static_cast<std::size_t>(park_mlv.k_scale_pages.nb[3]) : 0,
                                    park_mlv.v_scale_pages.data != nullptr
                                        ? static_cast<std::size_t>(park_mlv.v_scale_pages.nb[3]) : 0};
                                ensure_mtp_park_buffers(entry, pages_cap, park_pgb);
                                if (park_mlv.kvarn_scale_pages.data != nullptr) {
                                    ensure_mtp_park_kvarn_scales(
                                        entry, pages_cap, park_mlv.num_kv_heads,
                                        mtp_kvarn_scale_geom(park_mlv.kvarn_scale_pages).tile);
                                }
                                std::vector<std::int32_t> park_bt(
                                    static_cast<std::size_t>(pages_cap));
                                if (park_mlv.host_block_table != nullptr) {
                                    std::copy(park_mlv.host_block_table,
                                              park_mlv.host_block_table + pages_cap,
                                              park_bt.begin());
                                } else {
                                    CUDA_CHECK(cudaMemcpyAsync(
                                        park_bt.data(), park_mlv.block_table.data,
                                        park_bt.size() * sizeof(std::int32_t),
                                        cudaMemcpyDeviceToHost, s));
                                    CUDA_CHECK(cudaStreamSynchronize(s));
                                }
                                mtp_gather_pages(entry, park_mlv, pages_cap, park_bt,
                                                 true, s);
                                entry.mtp_ckpt_pages  = pages_cap;
                                entry.mtp_ckpt_tokens = static_cast<int>(cursor);
                                entry.mtp_ckpt_valid  = true;
                                entry.mtp_ckpt_hid_valid  = false;
                                entry.mtp_ckpt_seed_valid = false;
                            }
                        }
                        if (mb_slotdbg()) {
                            const std::uint64_t ph = pg_gdn_entry_hash(entry, s);
                            entry.gdn_park_hash       = ph;
                            entry.gdn_park_hash_valid = true;
                            const std::uint64_t sh = pg_gdn_slot_hash(
                                gdn, static_cast<std::int32_t>(b), s, std::size_t(-1));
                            std::fprintf(stderr,
                                         "[SLOTDBG] park rank=%d lane=%zu h=%016llx src_h=%016llx "
                                         "capture=%s tc=%d\n",
                                         rank, b, (unsigned long long)ph,
                                         (unsigned long long)sh, ph == sh ? "YES" : "NO <<<",
                                         static_cast<int>(cursor));
                            std::fflush(stderr);
                            std::string pg_guard;
                            const PagedKVCacheView* mtpv =
                                (b == 0) ? &st.mtp_view
                                         : (b - 1 < st.mtp_lane_views.size()
                                                ? &st.mtp_lane_views[b - 1] : nullptr);
                            const std::string pages =
                                slotdbg_pages(lane_view, st.decoder->text_kv.layers(), mtpv,
                                              static_cast<int>(cursor) / 64, s, &pg_guard);
                            std::fprintf(stderr,
                                         "[SLOTDBG-PAGES] point=park disp=%d rank=%d lane=%zu K=%d sha=%016llx "
                                         "pages=%s%s%s\n",
                                         g_mb_phase_dispatch.load() + 1,
                                         rank, b, static_cast<int>(cursor) / 64,
                                         (unsigned long long)mb_prompt_sha(req.prompt_tokens),
                                         pages.c_str(),
                                         pg_guard.empty() ? "" : " GUARD:", pg_guard.c_str());
                            std::fflush(stderr);
                        }
                        gdn_parked = true;
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        if (rank == 0) {
                            std::printf("[rank %d] lane %zu GDN park @%u tok\n", rank, b, cursor);
                        }
                    }
                }
                lp.busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_piece).count();
                if (mtp && cursor < end) {
                    st.text->set_prefill_hidden_override(nullptr);
                }
                start_trace(rank, "prefill_piece: returns");
                return cursor >= end;
            };

            const auto prefill_finish = [&](std::size_t b) {
                LanePrefill& lp = lane_prefill[b];
                start_trace(rank, "prefill: finalize of a lane begins");
                const auto t_finish = std::chrono::steady_clock::now();
                const TpRequestConfig& req = *lanes[b].req;
                const int plen = static_cast<int>(req.prompt_tokens.size());
                auto& entry = st.lane_cache[b];
                lp.media.reset();
                const int prefix_len = lp.prefix_len;
                const bool full_hit = lp.full_hit;
                const int d2_carried_lo_b = lp.d2_carried_lo_b;
                const int d2_feed_chunks = lp.d2_feed_chunks;
                const int pc_chunks = lp.pc_chunks;
                const bool gdn_parked = lp.gdn_parked;
                const bool cut_ledger = lp.cut_ledger;
                const std::uint32_t cache_prefix = lp.cache_prefix;
                const int t0_token = lp.t0_token;
                Tensor& last_mh = lp.last_mh;
                if (mtp) {
                    st.text->set_prefill_hidden_override(nullptr);
                    t0[b] = full_hit ? entry.cached_t0_token : t0_token;
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(&t0[b], st.round->token.data, sizeof(int),
                                               cudaMemcpyDeviceToHost, s));
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                if (dflash2) {
                    const bool d2_carried_b = d2_carried_lo_b >= 0 && d2_fed_cols[b] > 0 && d2_fed_lo[b] == prefix_len;
                    d2_pool_floor[b] = (d2_fed_cols[b] > 0) ? (prefix_len > 0 ? static_cast<int>(dflash2_first_valid_column(d2_fed_lo[b], d2_carried_b ? d2_carried_lo_b : -1)) : 0)
                                                            : static_cast<int>(dflash2_full_hit_pool_floor(entry.d2_window_carry, d2_carried_lo_b >= 0 && prefix_len == plen, plen));
                    if (rank == 0 || dflash2_window_trace_level() >= 3) {
                        const bool d2_window_read = d2_fed_cols[b] > 0 || (d2_carried_lo_b >= 0 && prefix_len == plen);
                        const int d2_first_lo = d2_window_read ? std::max(d2_pool_floor[b], plen - static_cast<int>(D2CfgB::sliding_window)) : 0;
                        dflash2_window_trace(rank == 0 ? "tp2b" : "tp2b-r1", static_cast<int>(b), plen, prefix_len > 0, d2_carried_b, d2_carried_b ? d2_carried_lo_b : -1,
                                             d2_pool_floor[b], d2_first_lo, d2_window_read ? plen : 0, D2CfgB::sliding_window,
                                             &st.dflash2->local, s);
                    }
                    if (rank == 0) {
                        if (d2_fed_cols[b] > 0) {
                            std::fprintf(stderr, "[D2-CATCHUP] fed=[%d,%d) cols=%d chunks=%d plen=%d window=%d lane=%zu\n",
                                         d2_fed_lo[b], plen, d2_fed_cols[b], d2_feed_chunks, plen,
                                         static_cast<int>(D2CfgB::sliding_window), b);
                        } else {
                            std::fprintf(stderr, "[D2-CATCHUP] fed=none plen=%d window=%d enabled=%d lane=%zu\n", plen,
                                         static_cast<int>(D2CfgB::sliding_window), d2_catchup_b ? 1 : 0, b);
                        }
                        std::fflush(stderr);
                    }
                }
                if (pc_enabled()) {
                    char tag[64];
                    long long hv[4] = { (long long)prefix_len, (long long)plen,
                                        (long long)t0[b], (long long)pc_chunks };
                    std::snprintf(tag, sizeof(tag), "PC_TAIL:L%zu", b);
                    pg_emitf(plen, tag, rank, pc_hash_ints(hv, 4),
                             "lane=%zu from=%d to=%d t0=%d chunks=%d", b, prefix_len, plen,
                             t0[b], pc_chunks);
                    std::snprintf(tag, sizeof(tag), "PC_DECODE0:L%zu", b);
                    pg_emitf(plen, tag, rank, pc_hash_ints(hv + 2, 1), "lane=%zu tok=%d round=0",
                             b, t0[b]);
                }
                if (kvarn_batched) {
                    if (mb_slotdbg()) {
                        const auto& tsrc0 = st.kvarn_ws.text[0];
                        const auto& tdst0 = st.kvarn_lane_ws[b].text[0];
                        std::fprintf(stderr,
                            "[SLOTDBG6] point=migrate disp=%d rank=%d lane=%zu src=%d/%d/%d "
                            "dst=%d/%d/%d pc_chunks=%d full_hit=%d prefix_len=%zu plen=%zu\n",
                            g_mb_phase_dispatch.load(), rank, b,
                            (int)tsrc0.committed_pages, (int)tsrc0.tail_count, (int)tsrc0.tile_page,
                            (int)tdst0.committed_pages, (int)tdst0.tail_count, (int)tdst0.tile_page,
                            pc_chunks, full_hit ? 1 : 0, prefix_len,
                            req.prompt_tokens.size());
                    }
                    const std::size_t n_migrate_layers =
                        std::min(st.kvarn_ws.text.size(), st.kvarn_lane_ws[b].text.size());
                    const std::int32_t fin_pages =
                        static_cast<std::int32_t>(req.prompt_tokens.size() / 64);
                    const std::int32_t fin_tail  =
                        static_cast<std::int32_t>(req.prompt_tokens.size() % 64);
                    for (std::size_t l = 0; l < n_migrate_layers; ++l) {
                        const auto& src = st.kvarn_ws.text[l];
                        auto& dst = st.kvarn_lane_ws[b].text[l];
                        CUDA_CHECK(cudaMemcpyAsync(dst.k_tile.data, src.k_tile.data,
                                                   src.k_tile.bytes(), cudaMemcpyDeviceToDevice, s));
                        CUDA_CHECK(cudaMemcpyAsync(dst.v_tile.data, src.v_tile.data,
                                                   src.v_tile.bytes(), cudaMemcpyDeviceToDevice, s));
                        dst.tail_count      = fin_tail;
                        dst.tile_page       = fin_tail > 0 ? fin_pages : -1;
                        dst.committed_pages = fin_pages;
                    }
                }
                if (mtp) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<char*>(mb_seed_hid.data) + static_cast<std::size_t>(b) * 5120 * 2,
                        full_hit ? entry.kvarn_prefix_snap.ar_hidden.data : last_mh.data,
                        5120 * 2, cudaMemcpyDeviceToDevice, s));
                    if (kvarn_batched) {
                        const auto& msrc = st.kvarn_ws.mtp;
                        auto& mdst       = st.kvarn_lane_ws[b].mtp;
                        CUDA_CHECK(cudaMemcpyAsync(mdst.k_tile.data, msrc.k_tile.data,
                                                   msrc.k_tile.bytes(), cudaMemcpyDeviceToDevice, s));
                        CUDA_CHECK(cudaMemcpyAsync(mdst.v_tile.data, msrc.v_tile.data,
                                                   msrc.v_tile.bytes(), cudaMemcpyDeviceToDevice, s));
                        mdst.tail_count      = msrc.tail_count;
                        mdst.tile_page       = msrc.tile_page;
                        mdst.committed_pages = msrc.committed_pages;
                        ops::gqa_kvarn_discard_partial(st.kvarn_ws.mtp);
                        st.kvarn_ws.mtp.committed_pages = 0;
                    }
                }
                if (pc_resident) {
                    auto& entry = st.lane_cache[b];
                    if (!gdn_parked && prefix_len == 0 && cut_ledger) {
                        entry.gdn_ckpt_valid = false;
                        entry.d2_window_carry.clear();
                    }
                    if (!gdn_parked && prefix_len == 0 && !cut_ledger) {
                        auto& gdn = st.decoder->linear_attention;
                        ensure_gdn_park_buffers(st, entry);
                        for (std::uint32_t layer = 0; layer < gdn.layer_count(); ++layer) {
                            const Tensor csrc =
                                gdn.conv_slot(layer, static_cast<std::uint32_t>(b));
                            CUDA_CHECK(cudaMemcpyAsync(entry.gdn_ckpt_conv[layer].data, csrc.data,
                                                       csrc.bytes(), cudaMemcpyDeviceToDevice, s));
                            const Tensor rsrc =
                                gdn.recurrent_slot(layer, static_cast<std::uint32_t>(b));
                            CUDA_CHECK(cudaMemcpyAsync(entry.gdn_ckpt_rec[layer].data, rsrc.data,
                                                       rsrc.bytes(), cudaMemcpyDeviceToDevice, s));
                        }
                        entry.gdn_ckpt_token_count = plen;
                        entry.gdn_ckpt_valid       = true;
                        if (dflash2 && d2_catchup_b && dflash2_window_carry_enabled()) {
                            Dflash2WindowCarry& d2_carry_b = entry.d2_window_carry;
                            d2_carry_b.clear();
                            if (d2_fed_cols[b] > 0) {
                                try {
                                    start_trace(rank, "carry: capture begins");
                                    d2_carry_b.slab.resize(st.dflash2->local.lane_state_bytes());
                                    start_trace(rank, "carry: slab resized");
                                    st.dflash2->local.copy_lane_to_host(static_cast<std::int32_t>(b), d2_carry_b.slab.data(),
                                                                        d2_carry_b.slab.size(), s);
                                    start_trace(rank, "carry: copied to host (finalize)");
                                    d2_carry_b.frontier = plen;
                                    d2_carry_b.lo = static_cast<std::int32_t>(dflash2_snapshot_lo(plen, D2CfgB::sliding_window, d2_fed_lo[b]));
                                    d2_carry_b.prefix_hash = dflash2_prefix_hash(request_ledger(req).data(), static_cast<std::size_t>(plen));
                                } catch (const std::bad_alloc&) {
                                    d2_carry_b.clear();
                                }
                            }
                        }
                        if (mb_slotdbg()) {
                            const std::uint64_t ph = pg_gdn_entry_hash(entry, s);
                            entry.gdn_park_hash       = ph;
                            entry.gdn_park_hash_valid = true;
                            const std::uint64_t sh = pg_gdn_slot_hash(
                                gdn, static_cast<std::int32_t>(b), s, std::size_t(-1));
                            std::fprintf(stderr,
                                         "[SLOTDBG] parkB rank=%d lane=%zu h=%016llx src_h=%016llx "
                                         "capture=%s tc=%d\n",
                                         rank, b, (unsigned long long)ph,
                                         (unsigned long long)sh, ph == sh ? "YES" : "NO <<<",
                                         plen);
                            std::fflush(stderr);
                        }
                    }
                    entry.cached_tokens        = cut_ledger_prefix(request_ledger(req), cache_prefix);
                    entry.cached_t0_token      = (lanes[b].req->sampling.temperature > 0.0f || cut_ledger) ? -1 : t0[b];
                    entry.cache_valid          = true;
                    entry.last_used            = lane_use_tick();
                    entry.snap_has_mtp         = mtp;
                    if (kvarn_batched) {
                        ops::kvarn_capture_prefix_snapshot(
                            entry.kvarn_prefix_snap, st.kvarn_lane_ws[b], plen,
                            mtp ? last_mh : st.ar_hidden, 0, s);
                        if (mb_slotdbg()) {
                            const std::uint64_t sc = pg_snap_payload_hash(
                                entry.kvarn_prefix_snap, s);
                            entry.snap_capture_hash       = sc;
                            entry.snap_capture_hash_valid = true;
                            std::fprintf(stderr,
                                         "[SLOTDBG] snap_capture rank=%d lane=%zu tc=%d h=%016llx\n",
                                         rank, b, plen, (unsigned long long)sc);
                            std::fflush(stderr);
                        }
                    }
                    if (rank == 0) {
                        std::printf("[rank %d] lane %zu prefix captured @%d tok\n", rank, b,
                                    plen);
                    }
                    if (pc_enabled()) {
                        char tag[64];
                        long long hv[4] = { (long long)plen, entry.gdn_ckpt_token_count,
                                            entry.kvarn_prefix_snap.token_count, mtp ? 1 : 0 };
                        std::snprintf(tag, sizeof(tag), "PC_CAPT:L%zu", b);
                        pg_emitf(plen, tag, rank, pc_hash_ints(hv, 4),
                                 "lane=%zu ledger=%d snap_tc=%lld gdn_ckpt=%lld mtp=%d", b, plen,
                                 entry.kvarn_prefix_snap.token_count,
                                 static_cast<long long>(entry.gdn_ckpt_token_count), mtp ? 1 : 0);
                    }
                }
                start_trace(rank, "prefill_finish: ends");
                if (rank == 0) {
                    lanes[b].prefill_ms = lp.busy_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_finish).count();
                }
            };

            const std::uint32_t read_poll_from = read_poll_threshold(std::getenv("STARLIGHT_READ_POLL_TOKENS"));
            const auto prefill_polled = [&](std::size_t b, bool has_flag, const std::atomic<bool>* cancel) -> bool {
                LanePrefill& lp = lane_prefill[b];
                const std::uint32_t to_read = lp.end - std::min(lp.end, lp.cursor);
                if (!read_is_polled(has_flag, to_read, lp.chunk_limit, read_poll_from)) {
                    prefill_piece(b, std::numeric_limits<std::uint32_t>::max());
                    return true;
                }
                if (rank == 0) {
                    std::fprintf(stderr, "[READ-POLL] lane=%zu: %u tokens are read chunk by chunk (chunks of %u) with a look at the request between two chunks (a client that left is not read for to the end)\n", b, to_read, lp.chunk_limit);
                }
                int looks = 0;
                for (;;) {
                    if (prefill_piece(b, lp.chunk_limit)) { return true; }
                    ++looks;
                    if (rank == 0) { read_poll_left.store(cancel != nullptr && cancel->load(std::memory_order_acquire) ? 1 : 0, std::memory_order_release); }
                    sync_bar.arrive_and_wait();
                    const bool left = read_poll_left.load(std::memory_order_acquire) != 0;
                    sync_bar.arrive_and_wait();
                    if (left) {
                        if (rank == 0) {
                            std::fprintf(stderr, "[READ-POLL] lane=%zu: the client left; the read stops after %d looks at %u of %u tokens\n", b, looks, lp.cursor, lp.end);
                        }
                        return false;
                    }
                }
            };
            const auto prefill_lane = [&](std::size_t b, bool has_flag = false, const std::atomic<bool>* cancel = nullptr) -> bool {
                prefill_begin(b, 0);
                if (!prefill_polled(b, has_flag, cancel)) { return false; }
                prefill_finish(b);
                return true;
            };
            const auto session_step = [&](std::size_t j, bool complete) {
                PrefillStepResult r;
                r.summary.prompt_tokens        = static_cast<std::uint32_t>(lanes[j].req->prompt_tokens.size());
                r.summary.reused_prompt_tokens = lanes[j].prefix_restore_src > 0 ? static_cast<std::uint32_t>(std::max(0, lanes[j].prefix_tokens)) : 0U;
                r.summary.prefix_reuse_path    = lanes[j].prefix_restore_src > 0 ? PrefixReusePath::RestoreLaneCache : PrefixReusePath::FullReset;
                r.processed_prompt_tokens = starlight::runtime::tp2::session_step_tokens(sess_reported[j], complete ? r.summary.prompt_tokens : lane_prefill[j].cursor, r.summary.prompt_tokens, r.summary.reused_prompt_tokens);
                r.complete                     = complete;
                if (complete) { r.round.tokens = std::span<const TokenId>(&t0[j], 1); }
                return r;
            };
            std::vector<char> first_word_asked(N, 0);
            std::vector<char> first_word_terminal(N, 0);
            const auto session_first_word_ask = [&](std::size_t j) {
                if (rank != 0 || !session_mode || first_word_asked[j] != 0) { return; }
                bool terminal = true;
                try {
                    terminal = session->first_verdict(static_cast<std::uint32_t>(j), session_step(j, true));
                } catch (...) {
                    session_error = std::current_exception();
                    session_failed.store(true, std::memory_order_release);
                }
                first_word_terminal[j] = terminal ? 1 : 0;
                first_word_asked[j]    = 1;
            };
            const auto session_first_word = [&](std::size_t j) {
                if (rank == 0) {
                    session_first_word_ask(j);
                    sess_flag.store(first_word_terminal[j], std::memory_order_release);
                    first_word_asked[j] = 0;
                }
                sync_bar.arrive_and_wait();
                if (rank == 0) {
                    read_lane.store(-1, std::memory_order_release);
                    if (!session_failed.load(std::memory_order_acquire)) {
                        if (sess_flag.load(std::memory_order_acquire) != 0) {
                            lanes[j].done      = true;
                            lanes[j].finish    = FinishReason::StopToken;
                            lanes[j].t_decode0 = std::chrono::steady_clock::now();
                            active[j].store(0, std::memory_order_release);
                            report_lane(j);
                        } else {
                            active[j].store(1, std::memory_order_release);
                        }
                    }
                }
                sync_bar.arrive_and_wait();
            };
            const auto session_give_up = [&](std::size_t v, bool park) {
                if (v >= st.lane_cache.size()) { return; }
                if (park) { lane_pool_park_victim(backend, st, s, rank, v, mtp); }
                st.lane_cache[v].cache_valid             = false;
                st.lane_cache[v].kvarn_prefix_snap.valid = false;
            };
            if (session_mode && hooks->start_evict_mask != 0u) {
                for (std::size_t v = 0; v < N && v < 32; ++v) {
                    if (((hooks->start_evict_mask >> v) & 1u) != 0u) { session_give_up(v, true); }
                }
            }
            std::uint32_t start_gone = 0;
            for (std::size_t b = 0; b < N && !should_stop.load(); ++b) {
                if (lane_starts_free(b)) { continue; }
                const std::atomic<bool>* const start_flag = session_mode ? hooks->start_cancel : nullptr;
                if (!prefill_lane(b, start_flag != nullptr, start_flag)) { start_gone |= 1u << b; }
            }
            if (rank == 0 && start_gone != 0u) { start_abandoned.fetch_or(start_gone, std::memory_order_release); }
            sync_bar.arrive_and_wait();
            if (rank == 0 && start_gone != 0u) {
                for (std::size_t b = 0; b < N && b < 32; ++b) {
                    if (((start_gone >> b) & 1u) == 0u) { continue; }
                    sess_read_began[b] = lane_prefill[b].t_lane_prefill;
                    read_lane.store(static_cast<int>(b), std::memory_order_release);
                    active[b].store(0, std::memory_order_release);
                    try {
                        UnitReply reply;
                        reply.step = session_step(b, false);
                        session->order_done(std::move(reply));
                    } catch (...) {
                        session_error = std::current_exception();
                        session_failed.store(true, std::memory_order_release);
                    }
                }
            }
            for (std::size_t b = 0; b < N; ++b) { if (!lane_starts_free(b)) { session_first_word_ask(b); } }
            if (rank == 0 && getenv("STARLIGHT_MB_DBG")) {
                std::fprintf(stderr, "[MB-PRE] t0={%d,%d}\n", t0[0], t0.size() > 1 ? t0[1] : 0);
            }
            const auto post_prefill_lane = [&](std::size_t b, bool own_ring_only) {
                lanes[b].cur_anchor = t0[b];
                lanes[b].cur_F      = static_cast<int>(lanes[b].req->prompt_tokens.size()) - 1;
                if (rank == 0) {
                    lanes[b].history.push_back(t0[b]);
                    lanes[b].generated.push_back(t0[b]);
                    local_generated[b] += 1;
                    if (lanes[b].cb) { lanes[b].cb(&t0[b], 1); }
                }
                if (drafting) {
                    lanes[b].cur_F = static_cast<int>(lanes[b].req->prompt_tokens.size());
                    const int plen_b = static_cast<int>(lanes[b].req->prompt_tokens.size());
                    const int budget    = mtp_budget_extent(lanes[b].req->max_output_tokens, 1);
                    const int ctx       = lanes[b].req->max_context - plen_b;
                    int ext = std::min(budget, ctx);
                    lanes[b].extents = std::max(0, std::min(k, ext));
                    lanes[b].cur_slot = 0;
                }
                if (drafting) {
                    auto& gdn_pool = st.decoder->linear_attention;
                    const std::uint32_t ring_first = static_cast<std::uint32_t>(st.lanes) +
                        (own_ring_only ? static_cast<std::uint32_t>(b) * static_cast<std::uint32_t>(Tcap) : 0u);
                    const std::uint32_t ring_slots = own_ring_only
                        ? static_cast<std::uint32_t>(Tcap)
                        : static_cast<std::uint32_t>(N) * static_cast<std::uint32_t>(k + 1);
                    for (std::uint32_t layer = 0; layer < gdn_pool.layer_count(); ++layer) {
                        for (std::uint32_t slot = ring_first;
                             slot < ring_first + ring_slots; ++slot) {
                            const Tensor rc = gdn_pool.conv_slot(layer, slot);
                            CUDA_CHECK(cudaMemsetAsync(rc.data, 0, rc.bytes(), s));
                            const Tensor rr = gdn_pool.recurrent_slot(layer, slot);
                            CUDA_CHECK(cudaMemsetAsync(rr.data, 0, rr.bytes(), s));
                        }
                    }
                }
            };
            for (std::size_t b = 0; b < N; ++b) {
                if (lane_starts_free(b)) { continue; }
                post_prefill_lane(b, false);
            }
            if (mtp && kvarn_batched && getenv("STARLIGHT_MB_MTPHASH") != nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(s));
                for (std::size_t b = 0; b < N; ++b) {
                    const int plen_b =
                        static_cast<int>(lanes[b].req->prompt_tokens.size());
                    const PagedKVCacheView& lv =
                        (b == 0) ? st.kv_view
                                 : st.lane_views[static_cast<std::size_t>(b - 1)];
                    const PagedKVCacheView& mv =
                        (b == 0) ? st.mtp_view
                                 : st.mtp_lane_views[static_cast<std::size_t>(b - 1)];
                    std::string guard_t, guard_m;
                    const std::string tp = slotdbg_pages(lv, st.decoder->text_kv.layers(),
                                                         nullptr, plen_b / 64, s, &guard_t);
                    const std::string mp = slotdbg_pages(mv, 1, nullptr, plen_b / 64, s,
                                                         &guard_m);
                    std::uint64_t ks = 1469598103934665603ULL;
                    {
                        const Tensor& sc = mv.layer_view(0).kvarn_scale_pages;
                        if (sc.data != nullptr) {
                            const int K = plen_b / 64;
                            const int heads = mv.layer_view(0).num_kv_heads;
                            const MtpKvarnScaleGeom kgeom = mtp_kvarn_scale_geom(sc);
                            const PagedKVLayerView kl0 = mv.layer_view(0);
                            std::vector<std::uint8_t> sbuf(kgeom.tile * heads * K);
                            for (int p = 0; p < K; ++p) {
                                const std::int32_t kphys = kl0.host_block_table != nullptr ? kl0.host_block_table[p] : p;
                                if (kphys < 0) { continue; }
                                for (int h = 0; h < heads; ++h) {
                                    CUDA_CHECK(cudaMemcpyAsync(
                                        sbuf.data() + (static_cast<std::size_t>(p) * heads + h) * kgeom.tile,
                                        static_cast<const unsigned char*>(sc.data) + kgeom.src(heads, h, kphys),
                                        kgeom.tile, cudaMemcpyDeviceToHost, s));
                                }
                            }
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            for (std::uint8_t b2 : sbuf) { ks ^= b2; ks *= 1099511628211ULL; }
                        } else {
                            ks = 0;
                        }
                    }
                    std::uint64_t tile_h = 0;
                    std::int32_t r_tc = 0, r_tp = 0, r_cp = 0;
                    {
                        const auto& mw = st.kvarn_lane_ws[b].mtp;
                        r_tc = mw.tail_count; r_tp = mw.tile_page; r_cp = mw.committed_pages;
                        if (mw.k_tile.data != nullptr) {
                            std::vector<std::uint8_t> tbuf(mw.k_tile.bytes() + mw.v_tile.bytes());
                            CUDA_CHECK(cudaMemcpyAsync(tbuf.data(), mw.k_tile.data,
                                                       mw.k_tile.bytes(), cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaMemcpyAsync(tbuf.data() + mw.k_tile.bytes(),
                                                       mw.v_tile.data, mw.v_tile.bytes(),
                                                       cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            for (std::uint8_t b2 : tbuf) { tile_h ^= b2; tile_h *= 1099511628211ULL; }
                        }
                    }
                    std::uint64_t t26 = 0, ttile = 0;
                    {
                        const PagedKVLayerView tlv = lv.layer_view(0);
                        if (tlv.k_pages.data != nullptr) {
                            const std::int32_t phys26 = (tlv.host_block_table != nullptr)
                                ? tlv.host_block_table[26] : -1;
                            if (phys26 >= 0) {
                                std::vector<std::uint8_t> pbuf(tlv.k_pages.nb[3] +
                                                               tlv.v_pages.nb[3]);
                                CUDA_CHECK(cudaMemcpyAsync(pbuf.data(),
                                    static_cast<const unsigned char*>(tlv.k_pages.data) +
                                        static_cast<std::size_t>(phys26) * tlv.k_pages.nb[3],
                                    tlv.k_pages.nb[3], cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaMemcpyAsync(pbuf.data() + tlv.k_pages.nb[3],
                                    static_cast<const unsigned char*>(tlv.v_pages.data) +
                                        static_cast<std::size_t>(phys26) * tlv.v_pages.nb[3],
                                    tlv.v_pages.nb[3], cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                for (std::uint8_t b2 : pbuf) { t26 ^= b2; t26 *= 1099511628211ULL; }
                            }
                        }
                        const auto& tw = st.kvarn_lane_ws[b].text[0];
                        if (tw.k_tile.data != nullptr) {
                            std::vector<std::uint8_t> tbuf(tw.k_tile.bytes() + tw.v_tile.bytes());
                            CUDA_CHECK(cudaMemcpyAsync(tbuf.data(), tw.k_tile.data,
                                                       tw.k_tile.bytes(), cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaMemcpyAsync(tbuf.data() + tw.k_tile.bytes(),
                                                       tw.v_tile.data, tw.v_tile.bytes(),
                                                       cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            for (std::uint8_t b2 : tbuf) { ttile ^= b2; ttile *= 1099511628211ULL; }
                        }
                    }
                    std::uint64_t seed_h = 0;
                    {
                        std::vector<std::uint8_t> sbuf(5120 * 2);
                        CUDA_CHECK(cudaMemcpyAsync(sbuf.data(),
                                                   static_cast<char*>(mb_seed_hid.data) +
                                                       static_cast<std::size_t>(b) * 5120 * 2,
                                                   sbuf.size(), cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        for (std::uint8_t b2 : sbuf) { seed_h ^= b2; seed_h *= 1099511628211ULL; }
                    }
                    std::fprintf(stderr,
                                 "[MTPHASH] rank=%d lane=%zu plen=%d text=%s guard_t=%s "
                                 "mtp=%s guard_m=%s ks=%016llx tile=%016llx "
                                 "tc=%d tp=%d cp=%d t26=%016llx ttile=%016llx seed=%016llx\n",
                                 rank, b, plen_b, tp.c_str(), guard_t.c_str(), mp.c_str(),
                                 guard_m.c_str(), (unsigned long long)ks,
                                 (unsigned long long)tile_h, r_tc, r_tp, r_cp,
                                 (unsigned long long)t26, (unsigned long long)ttile,
                                 (unsigned long long)seed_h);
                    std::fflush(stderr);
                }
            }

            static const bool draft_probe_on = std::getenv("STARLIGHT_MB_DRAFTHASH") != nullptr;
            const auto mtp_draft_probe = [&](const char* what, int step, const Tensor& pl, int rows, const std::vector<int>& pos, const std::vector<std::size_t>& who) {
                if (!draft_probe_on) { return; }
                const int Bc = static_cast<int>(pl.ne[1]);
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<std::uint16_t> h(static_cast<std::size_t>(rows) * static_cast<std::size_t>(Bc));
                CUDA_CHECK(cudaMemcpy(h.data(), pl.data, h.size() * 2u, cudaMemcpyDeviceToHost));
                for (int j = 0; j < Bc; ++j) {
                    std::uint64_t hh = 1469598103934665603ull;
                    for (int i = 0; i < rows; ++i) { hh ^= h[static_cast<std::size_t>(j) * static_cast<std::size_t>(rows) + static_cast<std::size_t>(i)]; hh *= 1099511628211ull; }
                    std::uint64_t chat = 1469598103934665603ull;
                    for (const auto tok : lanes[who[static_cast<std::size_t>(j)]].req->prompt_tokens) { chat ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok)); chat *= 1099511628211ull; }
                    std::fprintf(stderr, "[DRAFTHASH] rank=%d chat=%016llx pos=%d step=%d what=%s hash=%016llx\n", rank, static_cast<unsigned long long>(chat),
                                 pos[static_cast<std::size_t>(j)], step, what, static_cast<unsigned long long>(hh));
                }
            };
            const bool mtp_ar_pad = [] { const char* e = std::getenv("STARLIGHT_MB_AR_PAD"); return e == nullptr || std::string(e) != "0"; }();
            const bool mtp_ar_pad_step = mtp_ar_pad;
            const int mtp_head_cols = std::max(4, static_cast<int>(N));
            const auto mtp_head_fixed = [&](const Tensor& hid, Tensor& prop) {
                if (!mtp_ar_pad) { TpBackend::launch_draft_head(st, hid, prop, s); return; }
                const int Bc = static_cast<int>(hid.ne[1]);
                const std::size_t col_b = 5120u * 2u;
                Tensor hin  = Tensor(mb_head_in.data, DType::BF16, {5120, mtp_head_cols});
                Tensor hout = Tensor(mb_head_out.data, DType::BF16, {n_prop_vocab, mtp_head_cols});
                CUDA_CHECK(cudaMemcpyAsync(hin.data, hid.data, static_cast<std::size_t>(Bc) * col_b, cudaMemcpyDeviceToDevice, s));
                for (int c = Bc; c < mtp_head_cols; ++c) {
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(hin.data) + static_cast<std::size_t>(c) * col_b, hid.data, col_b, cudaMemcpyDeviceToDevice, s));
                }
                TpBackend::launch_draft_head(st, hin, hout, s);
                CUDA_CHECK(cudaMemcpyAsync(prop.data, hout.data, static_cast<std::size_t>(Bc) * static_cast<std::size_t>(n_prop_vocab) * 2u, cudaMemcpyDeviceToDevice, s));
            };
            const auto mtp_ar_forward_fixed = [&](const Tensor& ids, const Tensor& hid_in, const std::vector<int>& ph, const std::vector<int>& rh, const Tensor& vc, const Tensor& kvr, int maxw, Tensor& hid_out) {
                const int Bc = static_cast<int>(ids.ne[0]);
                const std::size_t Wc = static_cast<std::size_t>(T);
                const std::size_t col_b = 5120u * 2u;
                std::vector<int> ph_w(Wc * static_cast<std::size_t>(Bc)), rh_w(Wc * static_cast<std::size_t>(Bc));
                for (int j = 0; j < Bc; ++j) {
                    for (std::size_t c = 0; c < Wc; ++c) { ph_w[static_cast<std::size_t>(j) * Wc + c] = ph[static_cast<std::size_t>(j)]; rh_w[static_cast<std::size_t>(j) * Wc + c] = rh[static_cast<std::size_t>(j)]; }
                }
                Tensor pos_w  = Tensor(mb_ar_pos_w.data,  DType::I32, {T, Bc});
                Tensor rope_w = Tensor(mb_ar_rope_w.data, DType::I32, {T, Bc});
                Tensor ids_w  = Tensor(mb_ar_ids_w.data,  DType::I32, {T, Bc});
                Tensor hin_w  = Tensor(mb_ar_hid_w.data,  DType::BF16, {5120, T, Bc});
                Tensor hout_w = Tensor(mb_ar_out_w.data,  DType::BF16, {5120, T, Bc});
                CUDA_CHECK(cudaMemcpy(pos_w.data, ph_w.data(), ph_w.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(rope_w.data, rh_w.data(), rh_w.size() * 4, cudaMemcpyHostToDevice));
                for (std::size_t c = 0; c < Wc; ++c) {
                    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(ids_w.data) + c * 4u, Wc * 4u, ids.data, 4u, 4u, static_cast<std::size_t>(Bc), cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(hin_w.data) + c * col_b, Wc * col_b, hid_in.data, col_b, col_b, static_cast<std::size_t>(Bc), cudaMemcpyDeviceToDevice, s));
                }
                const std::uint32_t env_w = static_cast<std::uint32_t>(std::max(maxw, T));
                st.text->set_kvarn_batch_host_positions(ph_w.data());
                if (kvarn_batched) { st.text->set_kvarn_mtp_append_width(1); }
                st.text->mtp_forward_decode_batch(ids_w, hin_w, pos_w, rope_w, vc, kvr,
                                                  Envelope{env_w, env_w}, hout_w);
                if (kvarn_batched) { st.text->set_kvarn_mtp_append_width(0); }
                st.text->set_kvarn_batch_host_positions(nullptr);
                CUDA_CHECK(cudaMemcpy2DAsync(hid_out.data, col_b, hout_w.data, Wc * col_b, col_b, static_cast<std::size_t>(Bc), cudaMemcpyDeviceToDevice, s));
            };
            const auto mtp_seed_lanes = [&](const std::vector<std::size_t>& S) {
                const int B = static_cast<int>(S.size());
                const bool every_lane = S.size() == N;
                std::vector<std::int32_t> rows_h(S.size());
                for (std::size_t bi = 0; bi < S.size(); ++bi) { rows_h[bi] = static_cast<std::int32_t>(S[bi]); }
                CUDA_CHECK(cudaMemcpyAsync(mb_kvr.data, rows_h.data(), S.size() * 4,
                                           cudaMemcpyHostToDevice, s));
                using SeedTextCtx = std::remove_reference_t<decltype(*st.text)>;
                struct KvarnSeedBinding {
                    SeedTextCtx& text; bool on;
                    KvarnSeedBinding(SeedTextCtx& t, bool o, const std::int32_t* lane_ids) : text(t), on(o) { if (on) { text.set_kvarn_batch_lane_ids(lane_ids); text.set_kvarn_batched_active(true); } }
                    ~KvarnSeedBinding() { if (on) { text.set_kvarn_batch_lane_ids(nullptr); text.set_kvarn_batched_active(false); } }
                } kvarn_seed_binding(*st.text, kvarn_batched, rows_h.data());
                Tensor kvr_v  = Tensor(mb_kvr.data, DType::I32, {B});
                Tensor prop_v = Tensor(mb_prop.data, DType::BF16, {n_prop_vocab, B});
                Tensor d0_v   = Tensor(mb_d0.data, DType::I32, {B});
                Tensor hid_cur = Tensor(mb_seed_hid.data, DType::BF16, {5120, B});
                if (!every_lane) {
                    for (int bi = 0; bi < B; ++bi) {
                        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(mb_arh.data) + static_cast<std::size_t>(bi) * 5120 * 2,
                                                   static_cast<char*>(mb_seed_hid.data) + S[static_cast<std::size_t>(bi)] * 5120 * 2,
                                                   5120 * 2, cudaMemcpyDeviceToDevice, s));
                    }
                    hid_cur = Tensor(mb_arh.data, DType::BF16, {5120, B});
                }
                mtp_head_fixed(hid_cur, prop_v);
                if (draft_probe_on) {
                    std::vector<int> pos0(S.size());
                    for (std::size_t bi = 0; bi < S.size(); ++bi) { pos0[bi] = static_cast<int>(lanes[S[bi]].req->prompt_tokens.size()); }
                    mtp_draft_probe("sd0_hid", 0, hid_cur, 5120, pos0, S);
                    mtp_draft_probe("sd0_prop", 0, prop_v, n_prop_vocab, pos0, S);
                }
                if (every_lane && getenv("STARLIGHT_DFLASH2_TRACE")) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    const int pv = static_cast<int>(mb_prop.ne[0]);
                    for (int b2 = 0; b2 < N; ++b2) {
                        std::vector<std::uint16_t> pcol(static_cast<std::size_t>(pv));
                        CUDA_CHECK(cudaMemcpy(pcol.data(),
                                              static_cast<char*>(mb_prop.data) +
                                                  static_cast<std::size_t>(b2) * pv * 2,
                                              static_cast<std::size_t>(pv) * 2,
                                              cudaMemcpyDeviceToHost));
                        std::uint64_t h3 = 1469598103934665603ull;
                        for (std::size_t e = 0; e < pcol.size(); ++e) { h3 ^= pcol[e]; h3 *= 1099511628211ull; }
                        int bi = -1; std::uint32_t bu = 0;
                        for (int e = 0; e < pv; ++e) {
                            if (pcol[static_cast<std::size_t>(e)] > bu) { bu = pcol[static_cast<std::size_t>(e)]; bi = e; }
                        }
                        std::fprintf(stderr, "[SEEDPROP] rank=%d col=%d prophash=%016llx local_argmax=%d\n",
                                     rank, b2, (unsigned long long)h3, bi);
                    }
                }
                backend.group().allreduce_argmax(rank, prop_v, d0_v, st.dev_draft_vocab_ptr, s);
                if (every_lane && getenv("STARLIGHT_MB_MTPHASH") != nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    for (std::size_t sb = 0; sb < N; ++sb) {
                        std::uint64_t sh = 1469598103934665603ULL;
                        std::vector<std::uint8_t> sbuf(5120 * 2);
                        CUDA_CHECK(cudaMemcpyAsync(sbuf.data(),
                                                   static_cast<char*>(mb_seed_hid.data) +
                                                       static_cast<std::size_t>(sb) * 5120 * 2,
                                                   sbuf.size(), cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        for (std::uint8_t b2 : sbuf) { sh ^= b2; sh *= 1099511628211ULL; }
                        std::fprintf(stderr, "[MTPHASH-SEED] rank=%d lane=%zu seed=%016llx\n",
                                     rank, sb, (unsigned long long)sh);
                    }
                    std::fflush(stderr);
                }
                if (every_lane && getenv("STARLIGHT_DFLASH2_TRACE") && rank == 0) {
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    for (int b2 = 0; b2 < N; ++b2) {
                        std::vector<std::uint16_t> hcol(5120);
                        CUDA_CHECK(cudaMemcpy(hcol.data(),
                                              static_cast<char*>(mb_seed_hid.data) +
                                                  static_cast<std::size_t>(b2) * 5120 * 2,
                                              5120 * 2, cudaMemcpyDeviceToHost));
                        std::uint64_t h2 = 1469598103934665603ull;
                        for (std::size_t e = 0; e < hcol.size(); ++e) { h2 ^= hcol[e]; h2 *= 1099511628211ull; }
                        std::fprintf(stderr, "[SEEDHID] col=%d seedhash=%016llx\n", b2,
                                     (unsigned long long)h2);
                    }
                    std::vector<int> d0h(static_cast<std::size_t>(N), -9);
                    CUDA_CHECK(cudaMemcpy(d0h.data(), mb_d0.data, N * sizeof(int),
                                          cudaMemcpyDeviceToHost));
                    std::string d0s;
                    for (std::size_t b2 = 0; b2 < N; ++b2) { d0s += " " + std::to_string(d0h[b2]); }
                    std::fprintf(stderr, "[SEEDHID] d0:%s\n", d0s.c_str());
                }
                Tensor ids_cur = d0_v;
                std::vector<Tensor> chain_ids; chain_ids.push_back(d0_v);
                std::vector<int> pos_h(static_cast<std::size_t>(B)), rope_h(static_cast<std::size_t>(B)), vc_h(static_cast<std::size_t>(B));
                bool seed_media = false;
                for (int bi = 0; bi < B; ++bi) { seed_media = seed_media || lane_rope_delta(S[static_cast<std::size_t>(bi)]) != 0; }
                for (int step = 0; step + 1 < k; ++step) {
                    Tensor hid_next_full = (step % 2 == 0) ? mb_arnext : mb_arh;
                    Tensor hid_next = Tensor(hid_next_full.data, DType::BF16, {5120, B});
                    int maxv = 0;
                    for (int bi = 0; bi < B; ++bi) {
                        pos_h[static_cast<std::size_t>(bi)] = static_cast<int>(lanes[S[static_cast<std::size_t>(bi)]].req->prompt_tokens.size()) + step;
                        rope_h[static_cast<std::size_t>(bi)] = pos_h[static_cast<std::size_t>(bi)] + lane_rope_delta(S[static_cast<std::size_t>(bi)]);
                        vc_h[static_cast<std::size_t>(bi)]  = pos_h[static_cast<std::size_t>(bi)] + 1;
                        maxv = std::max(maxv, vc_h[static_cast<std::size_t>(bi)]);
                    }
                    Tensor pos_t = st.staging.alloc(DType::I32, {B});
                    Tensor vc_t  = st.staging.alloc(DType::I32, {B});
                    CUDA_CHECK(cudaMemcpyAsync(pos_t.data, pos_h.data(), static_cast<std::size_t>(B) * 4, cudaMemcpyHostToDevice, s));
                    CUDA_CHECK(cudaMemcpyAsync(vc_t.data, vc_h.data(), static_cast<std::size_t>(B) * 4, cudaMemcpyHostToDevice, s));
                    Tensor rope_t = pos_t;
                    if (seed_media) {
                        rope_t = st.staging.alloc(DType::I32, {B});
                        CUDA_CHECK(cudaMemcpyAsync(rope_t.data, rope_h.data(), static_cast<std::size_t>(B) * 4, cudaMemcpyHostToDevice, s));
                    }
                    st.text->set_kvarn_batch_host_positions(pos_h.data());
                    if (mtp_ar_pad_step) {
                        mtp_ar_forward_fixed(ids_cur, hid_cur, pos_h, rope_h, vc_t, kvr_v, maxv, hid_next);
                    } else {
                    Tensor hid_next3 = hid_next.view({5120, 1, B});
                    st.text->mtp_forward_decode_batch(
                        ids_cur.view({1, B}),
                        hid_cur.view({5120, 1, B}),
                        pos_t.view({1, B}), rope_t.view({1, B}),
                        vc_t, kvr_v,
                        Envelope{static_cast<std::uint32_t>(maxv), static_cast<std::uint32_t>(maxv)},
                        hid_next3);
                    }
                    mtp_head_fixed(hid_next, prop_v);
                    mtp_draft_probe("sar_hid", step + 1, hid_next, 5120, pos_h, S);
                    mtp_draft_probe("sar_prop", step + 1, prop_v, n_prop_vocab, pos_h, S);
                    Tensor ar_v = Tensor(mb_arout[static_cast<std::size_t>(step)].data, DType::I32, {B});
                    backend.group().allreduce_argmax(rank, prop_v, ar_v, st.dev_draft_vocab_ptr, s);
                    chain_ids.push_back(ar_v);
                    hid_cur = hid_next;
                    ids_cur = ar_v;
                }
                st.text->set_kvarn_batch_host_positions(nullptr);
                std::vector<int> dh(static_cast<std::size_t>(k) * static_cast<std::size_t>(B), 0);
                CUDA_CHECK(cudaMemcpyAsync(dh.data(), mb_d0.data, static_cast<std::size_t>(B) * 4, cudaMemcpyDeviceToHost, s));
                for (int step = 0; step + 1 < k; ++step) {
                    CUDA_CHECK(cudaMemcpyAsync(dh.data() + static_cast<std::size_t>(step + 1) * static_cast<std::size_t>(B), mb_arout[static_cast<std::size_t>(step)].data,
                                               static_cast<std::size_t>(B) * 4, cudaMemcpyDeviceToHost, s));
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<int> pack(static_cast<std::size_t>(k) * static_cast<std::size_t>(B), 0);
                for (int j = 0; j < k; ++j)
                    for (int bi = 0; bi < B; ++bi) pack[static_cast<std::size_t>(bi) * static_cast<std::size_t>(k) + static_cast<std::size_t>(j)] = dh[static_cast<std::size_t>(j) * static_cast<std::size_t>(B) + static_cast<std::size_t>(bi)];
                if (every_lane) {
                    CUDA_CHECK(cudaMemcpyAsync(mb_drafts.data, pack.data(), static_cast<std::size_t>(k) * N * 4,
                                               cudaMemcpyHostToDevice, s));
                }
                if (rank == 0) {
                    for (int bi = 0; bi < B; ++bi) {
                        LaneState& ln = lanes[S[static_cast<std::size_t>(bi)]];
                        ln.drafts.assign(static_cast<std::size_t>(k), 0);
                        for (int j = 0; j < k; ++j) ln.drafts[static_cast<std::size_t>(j)] = pack[static_cast<std::size_t>(bi) * static_cast<std::size_t>(k) + static_cast<std::size_t>(j)];
                    }
                }
            };
            if (mtp) {
                std::vector<std::size_t> start_lanes;
                for (std::size_t sb = 0; sb < N; ++sb) { if (!lane_starts_free(sb)) { start_lanes.push_back(sb); } }
                if (!start_lanes.empty()) { mtp_seed_lanes(start_lanes); }
            }

backend.group().reset_one_shot_step(rank);
            CUDA_CHECK(cudaStreamSynchronize(s));
            sync_bar.arrive_and_wait();
            backend.group().reset_one_shot_step(rank);
            CUDA_CHECK(cudaStreamSynchronize(s));
            sync_bar.arrive_and_wait();
            for (std::int32_t sl = 0; sl < st.decoder->linear_attention.slot_count(); ++sl) {
                const bool lane_cur = sl < static_cast<std::int32_t>(N);
                const bool lane_rw  = sl >= static_cast<std::int32_t>(st.lanes) &&
                                      sl < static_cast<std::int32_t>(st.lanes + N);
                const bool d2_ring0 = dflash2 && lane_rw;
                if (!lane_cur && !lane_rw && !d2_ring0) {
                    st.decoder->linear_attention.zero_slot(sl, s);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(s));

            t_decode_start = std::chrono::steady_clock::now();
            start_trace(rank, "decode: t_decode_start");
            if (rank == 0) { for (std::size_t b = 0; b < N; ++b) { lanes[b].t_decode0 = t_decode_start; } }

            Tensor ids_b   = tp2_stage_tensor(st.staging, Tp2StageBuffer::ids_b, batch_staging_profile);
            Tensor cpos_b  = tp2_stage_tensor(st.staging, Tp2StageBuffer::cpos_b, batch_staging_profile);
            Tensor rpos_b  = tp2_stage_tensor(st.staging, Tp2StageBuffer::rpos_b, batch_staging_profile);
            Tensor kvr_b   = tp2_stage_tensor(st.staging, Tp2StageBuffer::kvr_b, batch_staging_profile);
            Tensor slt_b   = tp2_stage_tensor(st.staging, Tp2StageBuffer::slt_b, batch_staging_profile);
            Tensor hid_b   = tp2_stage_tensor(st.staging, Tp2StageBuffer::hid_b, batch_staging_profile);
            Tensor logits_b= tp2_stage_tensor(st.staging, Tp2StageBuffer::logits_b, batch_staging_profile);
            Tensor tok_b   = tp2_stage_tensor(st.staging, Tp2StageBuffer::tok_b, batch_staging_profile);
            Tensor vc_b    = tp2_stage_tensor(st.staging, Tp2StageBuffer::vc_b, batch_staging_profile);
            std::vector<int> kvr_h(N), slt_h(N);

            Tensor mb_sfull = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_sfull, batch_staging_profile);
            Tensor mb_scfg  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_scfg, batch_staging_profile);
            Tensor mb_spos  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_spos, batch_staging_profile);
            Tensor mb_sout  = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_sout, batch_staging_profile);
            std::vector<starlight::ops::SamplingConfig> lane_cfgs_h(N);
            std::int32_t* mb_tc_base = nullptr;
            const auto fill_lane_cfg = [&](std::size_t b) {
                const auto& sp = lanes[b].req->sampling;
                starlight::ops::SamplingConfig& c = lane_cfgs_h[b];
                c.temperature       = sp.temperature;
                c.top_k             = sp.top_k;
                c.top_p             = sp.top_p;
                c.min_p             = sp.min_p;
                c.presence_penalty  = sp.presence_penalty;
                c.frequency_penalty = sp.frequency_penalty;
                c.seed              = sp.seed;
                c.token_counts      = (mb_tc_base != nullptr &&
                                      (sp.presence_penalty != 0.0f ||
                                       sp.frequency_penalty != 0.0f))
                                          ? mb_tc_base + static_cast<std::ptrdiff_t>(b) * 248320
                                          : nullptr;
            };
            const auto seat_lane_counts = [&](std::size_t b) {
                if (mb_tc_base == nullptr) { return; }
                const auto& sp = lanes[b].req->sampling;
                std::int32_t* const slice = mb_tc_base + static_cast<std::ptrdiff_t>(b) * 248320;
                upload_penalty_counts(slice, s, [&](auto&& count_words) {
                    starlight::runtime::tp2::lane_counts_seat(
                        sp.temperature, sp.presence_penalty, sp.frequency_penalty, t0[b],
                        [&]() { CUDA_CHECK(cudaMemsetAsync(slice, 0, static_cast<std::size_t>(248320) * sizeof(std::int32_t), s)); },
                        count_words);
                });
            };
            {
                bool any_penalty = false;
                for (std::size_t b = 0; b < N; ++b) {
                    const auto& sp = lanes[b].req->sampling;
                    any_penalty = any_penalty || starlight::runtime::tp2::lane_has_penalty(sp.presence_penalty, sp.frequency_penalty);
                }
                if (starlight::runtime::tp2::lane_counts_allocated(any_penalty, join_armed)) {
                    Tensor mb_tokcnt =
                        tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_tokcnt, batch_staging_profile);
                    CUDA_CHECK(cudaMemsetAsync(mb_tokcnt.data, 0,
                                               static_cast<std::size_t>(N) * 248320 * 4, s));
                    mb_tc_base = reinterpret_cast<std::int32_t*>(mb_tokcnt.data);
                }
                for (std::size_t b = 0; b < N; ++b) {
                    if (!lane_starts_free(b)) { seat_lane_counts(b); }
                    fill_lane_cfg(b);
                }
                CUDA_CHECK(cudaMemcpyAsync(mb_scfg.data, lane_cfgs_h.data(),
                                           N * sizeof(starlight::ops::SamplingConfig),
                                           cudaMemcpyHostToDevice, s));
            }

            std::vector<D2DraftSample> d2_lane_smp(N);
            std::vector<char> d2_lane_stoch(N, 0);
            bool d2_any_stoch = false;
            Tensor mb_pid{};
            Tensor mb_pprob{};
            std::vector<starlight::runtime::tp2::DFlash2HostLookup> d2_lookup(N);
            const runtime::schedule::StackExtendConfig d2_ext_cfg = runtime::schedule::dflash2_stack_extension_tp2();
            const std::uint32_t d2_ext_ctx_cap                     = runtime::schedule::dflash2_stack_extension_ctx_cap();
            const bool d2_ext_log                                  = runtime::schedule::dflash2_stack_extension_log();
            std::vector<std::vector<int>> d2_hist(N);
            const auto d2_arm_lane = [&](std::size_t b) {
                const float d2_stoch_scale = d2_stoch_scale_tp2();
                const bool d2_noprop_env = std::getenv("STARLIGHT_D2_STOCH_NOPROP") != nullptr;
                const starlight::ops::SamplingConfig& c = lane_cfgs_h[b];
                const bool armed = d2_stoch_scale > 0.0f && c.temperature > 0.0f && c.top_k != 1;
                d2_lane_stoch[b]     = armed ? 1 : 0;
                d2_any_stoch         = d2_any_stoch || armed;
                d2_lane_smp[b].tau   = armed ? d2_stoch_scale * c.temperature : 0.0f;
                d2_lane_smp[b].top_p = c.top_p;
                d2_lane_smp[b].seed  = c.seed;
                if (rank == 0) {
                    std::fprintf(stderr, "[D2-MB-STOCH] lane=%zu armed=%d scale=%.3f tau=%.3f top_p=%.3f seed=%llu noprop_falsifier=%d\n", b, armed ? 1 : 0,
                                 static_cast<double>(d2_stoch_scale), static_cast<double>(d2_lane_smp[b].tau), static_cast<double>(c.top_p),
                                 static_cast<unsigned long long>(c.seed), (armed && d2_noprop_env) ? 1 : 0);
                }
                const auto d2_lk_cfg = starlight::runtime::tp2::DFlash2HostLookup::config_from_env(static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(D2CfgB::sliding_window));
                const auto& pt = lanes[b].req->prompt_tokens;
                d2_lookup[b].begin(d2_lk_cfg, std::span<const int>(pt.data(), pt.size()), t0[b]);
                if (d2_mb_ext_rows > 0) {
                    d2_hist[b].clear();
                    d2_hist[b].reserve(pt.size() + static_cast<std::size_t>(std::clamp(lanes[b].req->max_output_tokens, 0, 65536)) + 32);
                    d2_hist[b].assign(pt.begin(), pt.end());
                    d2_hist[b].push_back(t0[b]);
                }
            };
            if (dflash2) {
                if (rank == 0) {
                    const int d2_cols       = static_cast<int>(N) * T;
                    const int d2_band       = starlight::ops::dflash2_batch_verify_band_max_t();
                    const int d2_chain_cols = static_cast<int>(N) * D2CfgB::block_size;
                    const int d2_chain_band = starlight::ops::detail::q4_drafter_band_switch_on() ? starlight::ops::kSmallTMmaWide24MaxT : starlight::ops::small_t_mma_max_t();
                    std::fprintf(stderr, "[D2-MB-BAND] lanes=%zu block=%d cols=%d small_t_band=%d in_band=%d drafter_cols=%d drafter_band=%d\n", N, T, d2_cols, d2_band,
                                 (d2_cols <= d2_band && d2_chain_cols <= d2_chain_band) ? 1 : 0, d2_chain_cols, d2_chain_band);
                }
                for (std::size_t b = 0; b < N; ++b) {
                    if (lane_starts_free(b)) { continue; }
                    d2_arm_lane(b);
                }
                if (d2_any_stoch || join_armed) {
                    mb_pid   = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_pid, batch_staging_profile);
                    mb_pprob = tp2_stage_tensor(st.staging, Tp2StageBuffer::mb_pprob, batch_staging_profile);
                }
                {
                    const auto d2_lk_cfg = starlight::runtime::tp2::DFlash2HostLookup::config_from_env(static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(D2CfgB::sliding_window));
                    if (rank == 0) {
                        std::fprintf(stderr, "[D2-MB-EXTCFG] lanes=%zu k=%d block=%d rows=%d stride=%d band=%d pool_slots=%d policy=%u:%u ctx_cap=%u kv=%s\n", N, k, T,
                                     d2_mb_ext_rows, Tcap, backend.options().d2_mb_band_cols,
                                     static_cast<int>(st.decoder->linear_attention.slot_count()), d2_ext_cfg.min_match, d2_ext_cfg.max_extra, d2_ext_ctx_cap,
                                     backend.options().kv_cache == starlight::KvCacheStorage::Int4Group64 ? "q4_0" : "other");
                    }
                    if (rank == 0) {
                        std::fprintf(stderr, "[D2-MB-LOOKUP] armed=%d lanes=%zu k=%d min_dist=%u enter=%u stay=%u hot=%u max_match=%u\n", d2_lk_cfg.enabled ? 1 : 0, N, k,
                                     d2_lk_cfg.params.min_dist, d2_lk_cfg.params.enter_match, d2_lk_cfg.params.stay_match, d2_lk_cfg.params.hot_min, d2_lk_cfg.params.max_match);
                    }
                }
            }
            const bool d2_noprop = std::getenv("STARLIGHT_D2_STOCH_NOPROP") != nullptr;
            std::size_t d2_sel_lo = 0, d2_sel_n = N;
            const auto d2_take_lane_rows = [&](LaneState& lane, std::size_t b, const DFlash2SelectResult& sel) {
                if (rank == 0) {
                    lane.q_ids.clear();
                    lane.q_probs.clear();
                }
                if (d2_lane_stoch[b] == 0 || sel.per_lane.empty()) { return; }
                if (b < d2_sel_lo || b >= d2_sel_lo + d2_sel_n) { return; }
                const std::size_t c = b - d2_sel_lo;
                const std::size_t n = static_cast<std::size_t>(k) * starlight::ops::kSpeculativeProposalWidth;
                if (sel.q_ids.size() < (c + 1) * n || sel.q_probs.size() < (c + 1) * n) {
                    throw std::logic_error("D2 stochastic drafting armed (STARLIGHT_D2_STOCH_TAU) on a lane of the multibatch runner but the selector returned no proposal rows");
                }
                if (rank != 0) { return; }
                lane.q_ids.assign(sel.q_ids.begin() + static_cast<std::ptrdiff_t>(c * n), sel.q_ids.begin() + static_cast<std::ptrdiff_t>((c + 1) * n));
                lane.q_probs.assign(sel.q_probs.begin() + static_cast<std::ptrdiff_t>(c * n), sel.q_probs.begin() + static_cast<std::ptrdiff_t>((c + 1) * n));
            };

            st.text->set_kvarn_batched_active(true);
            runtime::schedule::TextContext::BatchedBindingScope binding_scope(
                *st.text, st.kv_view, st.mtp_view);

            Tensor d2_hid{}, d2_log{}, d2_tgt{}, d2_vids{}, d2_vpos{}, d2_vvc{}, d2_win{}, d2_kvr{}, d2_slt2{};
            Tensor d2_vrope{};
            std::vector<char> d2_col_ready(N, 0);
            std::function<void(const std::vector<std::size_t>&)> d2_seed_lanes;
            if (dflash2) {
                const int d2_k = requests[0].mtp_k;
                const int d2_T = d2_k + 1;
                const int d2_N = static_cast<int>(N);

                ensure_d2_state();

                d2_hid  = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_hid, batch_staging_profile);
                d2_log  = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_log, batch_staging_profile);
                d2_tgt  = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_tgt, batch_staging_profile);
                d2_vids = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_vids, batch_staging_profile);
                d2_vpos = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_vpos, batch_staging_profile);
                if (st.vision_out.p != nullptr) { d2_vrope = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_vrope, batch_staging_profile); }
                d2_vvc  = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_vvc, batch_staging_profile);
                d2_win  = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_win, batch_staging_profile);
                d2_kvr  = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_kvr, batch_staging_profile);
                d2_slt2 = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2_slt2, batch_staging_profile);

                d2_seed_lanes = [&](const std::vector<std::size_t>& S) {
                const int d2_k = requests[0].mtp_k;
                const int d2_T = d2_k + 1;
                const int d2_N = static_cast<int>(N);
                const int B    = static_cast<int>(S.size());
                const bool whole_run = S.size() == N;
                using D2Cfg = starlight::targets::qwen3_6_27b::detail::DFlash2Config;

                std::vector<int> h_vids(d2_T * B), h_vpos(d2_T * B), h_vrope(d2_T * B), h_vvc(B), h_win(B);
                std::vector<int> h_rows(B), h_slt2(2 * B);
                bool seed_media = false;
                for (int bi = 0; bi < B; ++bi) { seed_media = seed_media || lane_rope_delta(S[static_cast<std::size_t>(bi)]) != 0; }
                int maxwin = 0;
                const int ring0 = static_cast<int>(st.lanes);
                for (int bi = 0; bi < B; ++bi) {
                    const int b = static_cast<int>(S[static_cast<std::size_t>(bi)]);
                    const int plen = static_cast<int>(lanes[static_cast<std::size_t>(b)].req
                                                          ->prompt_tokens.size());
                    const int anchor = lanes[static_cast<std::size_t>(b)].cur_anchor;
                    const int F      = plen;
                    const int lane_capacity =
                        static_cast<int>(st.pool_shared ? lane_pool_alloc(st, b).page_entitlement() : st.pages_per_lane) * starlight::kPagedKVPageSize;
                    if (F + d2_T > lane_capacity) {
                        throw std::invalid_argument(
                            "DFlash2 tap probe: lane " + std::to_string(b) + " prompt ("
                            + std::to_string(plen) + ") + verify width " + std::to_string(d2_T)
                            + " exceeds its per-lane KV capacity (" + std::to_string(lane_capacity)
                            + " tokens) — the prefill/ring sizing drifted apart");
                    }
                    const int d2_filler =
                        st.dflash2->mask_row_finite
                            ? starlight::runtime::tp2::dflash2_effective_mask_id(st.model->runtime.vocab_domain.rows, D2Cfg::mask_token_id)
                            : anchor;
                    for (int t = 0; t < d2_T; ++t) {
                        h_vids[bi * d2_T + t] = (t == 0) ? anchor : d2_filler;
                        h_vpos[bi * d2_T + t] = F + t;
                        h_vrope[bi * d2_T + t] = F + t + lane_rope_delta(static_cast<std::size_t>(b));
                    }
                    h_vvc[bi]  = d2_T;
                    h_win[bi]  = F + d2_T;
                    h_rows[bi] = b;
                    h_slt2[bi] = b;
                    h_slt2[B + bi] = ring0 + b * Tcap;
                    maxwin = std::max(maxwin, h_win[bi]);
                }
                const auto up_d2 = [&](Tensor& d, const std::vector<int>& h) {
                    CUDA_CHECK(cudaMemcpyAsync(d.data, h.data(), h.size() * 4,
                                               cudaMemcpyHostToDevice, s));
                };
                up_d2(d2_vids, h_vids);
                up_d2(d2_vpos, h_vpos);
                if (seed_media && d2_vrope.data != nullptr) { up_d2(d2_vrope, h_vrope); }
                up_d2(d2_vvc, h_vvc);
                up_d2(d2_win, h_win);
                up_d2(d2_kvr, h_rows);
                up_d2(d2_slt2, h_slt2);

                const bool sv_sub = B != d2_N;
                Tensor sv_ids  = sv_sub ? d2_vids.slice(1, 0, B) : d2_vids;
                Tensor sv_pos  = sv_sub ? d2_vpos.slice(1, 0, B) : d2_vpos;
                Tensor sv_rope = (seed_media && d2_vrope.data != nullptr) ? (sv_sub ? d2_vrope.slice(1, 0, B) : d2_vrope) : sv_pos;
                Tensor sv_vc   = sv_sub ? d2_vvc.slice(0, 0, B) : d2_vvc;
                Tensor sv_win  = sv_sub ? d2_win.slice(0, 0, B) : d2_win;
                Tensor sv_kvr  = sv_sub ? d2_kvr.slice(0, 0, B) : d2_kvr;
                Tensor sv_slt2 = sv_sub ? d2_slt2.slice(0, 0, 2 * B) : d2_slt2;
                Tensor sv_hid  = sv_sub ? d2_hid.slice(2, 0, B) : d2_hid;
                Tensor sv_log  = sv_sub ? d2_log.slice(2, 0, B) : d2_log;
                Tensor sv_tgt  = sv_sub ? d2_tgt.slice(1, 0, B) : d2_tgt;

                st.text->set_kvarn_batch_host_positions(h_vpos.data());
                st.text->set_kvarn_batch_lane_ids(h_rows.data());
                st.text->set_kvarn_batch_valid_columns(&sv_win);
                st.text->set_decode_step(1);

                runtime::schedule::DFlashFeatureSink sink =
                    runtime::schedule::dflash2_batch_feature_sink<
                        starlight::targets::qwen3_6_27b::detail::Variant>(
                        *st.dflash2, sv_kvr, sv_vc, d2_T, B);
                Tensor d2_seed_plane = d2_plane_view(d2_T);
                sink.batch_features  = &d2_seed_plane;
                {
                    const starlight::ops::SmallTBandScope d2_seed_band_scope;
                    const starlight::ops::IqVerifyCanonicalKScope d2_seed_iq_scope;
                    st.text->target_verify_batch(
                        sv_ids, sv_pos, sv_rope, sv_vc, sv_kvr, sv_slt2,
                        Envelope{static_cast<std::uint32_t>(maxwin),
                                 static_cast<std::uint32_t>(maxwin)},
                        sv_hid, sv_log, sv_tgt, sink);
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                st.text->set_kvarn_batch_host_positions(nullptr);
                st.text->set_kvarn_batch_lane_ids(nullptr);
                st.text->set_kvarn_batch_valid_columns(nullptr);
                st.dflash2->sink_written_once = true;
                for (const std::size_t sb : S) { d2_col_ready[sb] = 1; }
                {
                    const Tensor& plane = st.dflash2->pending_features;
                    const std::size_t col_bytes = static_cast<std::size_t>(plane.ne[0]) * sizeof(std::uint16_t);
                    const char* src = static_cast<const char*>(plane.data) + static_cast<std::size_t>(S.front()) * static_cast<std::size_t>(d2_T) * col_bytes;
                    for (int ob = 0; ob < d2_N; ++ob) {
                        if (d2_col_ready[static_cast<std::size_t>(ob)] != 0) { continue; }
                        for (int t = 0; t < d2_T; ++t) {
                            char* dst = static_cast<char*>(plane.data) + (static_cast<std::size_t>(ob) * static_cast<std::size_t>(d2_T) + static_cast<std::size_t>(t)) * col_bytes;
                            CUDA_CHECK(cudaMemcpyAsync(dst, src, col_bytes, cudaMemcpyDeviceToDevice, s));
                        }
                        d2_col_ready[static_cast<std::size_t>(ob)] = 1;
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                }

                const std::size_t tap_elems = static_cast<std::size_t>(D2Cfg::feature_rows) *
                                              static_cast<std::size_t>(d2_T) * d2_N;
                std::vector<std::uint16_t> taps(tap_elems);
                CUDA_CHECK(cudaMemcpy(taps.data(), st.dflash2->pending_features.data,
                                      taps.size() * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToHost));
                if (const char* raw = getenv("STARLIGHT_DFLASH2_TAPDRAW")) {
                    std::string rp = std::string(raw) + ".r" + std::to_string(rank);
                    if (std::FILE* rf = std::fopen(rp.c_str(), "wb")) {
                        std::fwrite(taps.data(), sizeof(std::uint16_t), taps.size(), rf);
                        std::fclose(rf);
                    } else {
                        std::fprintf(stderr, "ERROR: cannot open STARLIGHT_DFLASH2_TAPDRAW '%s'\n",
                                     rp.c_str());
                    }
                }
                std::FILE* tf = nullptr;
                if (const char* path = getenv("STARLIGHT_DFLASH2_TAPDUMP")) {
                    std::string p = std::string(path) + ".r" + std::to_string(rank);
                    tf = std::fopen(p.c_str(), "w");
                    if (!tf) {
                        std::fprintf(stderr, "ERROR: cannot open STARLIGHT_DFLASH2_TAPDUMP '%s'\n",
                                     p.c_str());
                    }
                }
                const std::size_t rows_per_layer = static_cast<std::size_t>(D2Cfg::hidden);
                int zero_lanes = 0;
                for (std::size_t i = 0; i < D2Cfg::target_feature_layers.size(); ++i) {
                    for (const std::size_t sb : S) {
                        const int b = static_cast<int>(sb);
                        std::uint64_t h   = 1469598103934665603ull;
                        std::size_t nonzero = 0;
                        for (int t = 0; t < d2_T; ++t) {
                            const std::size_t col = i * rows_per_layer +
                                                    static_cast<std::size_t>(t) *
                                                        D2Cfg::feature_rows +
                                                    static_cast<std::size_t>(b) *
                                                        D2Cfg::feature_rows * d2_T;
                            for (std::size_t r = 0; r < rows_per_layer; ++r) {
                                const std::uint16_t v = taps[col + r];
                                nonzero += (v != 0U) ? 1U : 0U;
                                h ^= v;
                                h *= 1099511628211ull;
                            }
                        }
                        if (nonzero == 0) { ++zero_lanes; }
                        std::printf("[rank %d] dflash2 taps layer=%d lane=%d nonzero=%zu/%zu "
                                    "hash=%016llx\n", rank, D2Cfg::target_feature_layers[i], b,
                                    nonzero, rows_per_layer * static_cast<std::size_t>(d2_T),
                                    static_cast<unsigned long long>(h));
                        if (tf) {
                            std::fprintf(tf, "rank=%d layer=%d lane=%d nonzero=%zu hash=%016llx\n",
                                         rank, D2Cfg::target_feature_layers[i], b, nonzero,
                                         static_cast<unsigned long long>(h));
                        }
                    }
                }
                std::fflush(stdout);
                if (tf) { std::fclose(tf); }
                if (zero_lanes != 0) {
                    throw std::logic_error(
                        "DFlash2 tap capture produced " + std::to_string(zero_lanes) +
                        " all-zero (layer, lane) columns: the sink is bound but the target "
                        "call did not publish every lane (/DT2)");
                }

                {
                    std::vector<int> c_anch(d2_N), c_front(d2_N),
                        c_pos(D2Cfg::block_size * d2_N), c_lo(d2_N, 0), c_hi(d2_N, 0);
                    std::vector<char> in_seed(static_cast<std::size_t>(d2_N), 0);
                    for (const std::size_t sb : S) { in_seed[sb] = 1; }
                    for (int b = 0; b < d2_N; ++b) {
                        const LaneState& cl = lanes[static_cast<std::size_t>(b)];
                        const bool seeded_now = in_seed[static_cast<std::size_t>(b)] != 0;
                        const int plen = seeded_now ? static_cast<int>(cl.req->prompt_tokens.size()) : cl.cur_F;
                        c_anch[b]  = cl.cur_anchor;
                        c_front[b] = b * d2_T;
                        for (int j = 0; j < D2Cfg::block_size; ++j) {
                            c_pos[b * D2Cfg::block_size + j] = plen + j;
                        }
                        if (!seeded_now) {
                            c_hi[b] = cl.cur_F;
                            c_lo[b] = std::max(d2_pool_floor[static_cast<std::size_t>(b)],
                                               cl.cur_F - static_cast<int>(D2Cfg::sliding_window));
                        } else if (d2_fed_cols[static_cast<std::size_t>(b)] > 0 || d2_pool_floor[static_cast<std::size_t>(b)] < plen) {
                            c_hi[b] = plen;
                            c_lo[b] = std::max(d2_pool_floor[static_cast<std::size_t>(b)],
                                               plen - static_cast<int>(D2Cfg::sliding_window));
                        }
                    }
                    DFlash2SelectResult d2_seed_sel;
                    if (st.dflash2->sink_written_once) {
                        for (const std::size_t b : S) {
                            d2_lane_smp[b].pos_base = static_cast<int>(lanes[b].req->prompt_tokens.size());
                        }
                        run_dflash2_chain(st, backend, rank, s, *st.batched_chain_arena, N, T, k, lanes, c_anch, c_front, c_pos, c_lo, c_hi, whole_run,
                                          d2_seed_sel, -1, d2_any_stoch ? d2_lane_smp.data() : nullptr);
                    } else if (rank == 0) {
                        std::printf("[rank 0] dflash2 seed: sink never written — cold-chain "
                                    "gate skips the seed proposal (zero extents; round 1 "
                                    "self-heals)\n");
                        std::fflush(stdout);
                    }
                    if (rank == 0) {
                        for (const std::size_t sb : S) {
                            const int b = static_cast<int>(sb);
                            LaneState& lane = lanes[static_cast<std::size_t>(b)];
                            lane.drafts.assign(k, 0);
                            const int cnt = std::min(
                                k, d2_seed_sel.per_lane[static_cast<std::size_t>(b)]);
                            for (int i = 0; i < cnt; ++i) {
                                lane.drafts[i] = d2_seed_sel.drafts[
                                    static_cast<std::size_t>(b) * k + i];
                            }
                            lane.extents = std::min(lane.extents, cnt);
                        }
                    }
                    for (const std::size_t b : S) { d2_take_lane_rows(lanes[b], b, d2_seed_sel); }
                    for (const std::size_t sb : S) {
                        const int b = static_cast<int>(sb);
                        const int plen = static_cast<int>(
                            lanes[static_cast<std::size_t>(b)].req->prompt_tokens.size());
                        st.text->kvarn_rewind_lane(static_cast<std::int32_t>(b), plen, false);
                        st.text->kvarn_rewind_lane(static_cast<std::int32_t>(b), plen, true);
                    }
                }
                };

                {
                    std::vector<std::size_t> start_lanes;
                    for (std::size_t sb = 0; sb < N; ++sb) { if (!lane_starts_free(sb)) { start_lanes.push_back(sb); } }
                    start_trace(rank, "d2: seed begins");
                    if (!start_lanes.empty()) { d2_seed_lanes(start_lanes); }
                    start_trace(rank, "d2: seed ended (first drafts made)");
                }

                sync_bar.arrive_and_wait();
            }

            if (dflash2) {
                t_decode_start = std::chrono::steady_clock::now();
                start_trace(rank, "decode: t_decode_start");
                if (rank == 0) { for (std::size_t b = 0; b < N; ++b) { if (!lane_starts_free(b)) { lanes[b].t_decode0 = t_decode_start; } } }
            }

            const bool d2_timing = dflash2 && rank == 0 && getenv("STARLIGHT_D2TIMING") != nullptr;
            std::vector<std::array<cudaEvent_t, 3>> d2ev;
            std::array<cudaEvent_t, 3> d2cur{{nullptr, nullptr, nullptr}};
            long d2_draft_sum = 0;
            const int m0d_batch = mb_phase_next_dispatch();
            const std::size_t d2mb_arena_r0_staging = st.staging.used();
            const std::size_t d2mb_arena_r0_work    = st.work.used();
            const std::size_t d2mb_arena_r0_chain   = st.batched_chain_arena ? st.batched_chain_arena->used() : 0;

            const auto join_seat = [&](std::size_t j) {
                sync_bar.arrive_and_wait();
                session_first_word_ask(j);
                post_prefill_lane(j, true);
                {
                    const auto& jsp = lanes[j].req->sampling;
                    if (starlight::runtime::tp2::lane_has_penalty(jsp.presence_penalty, jsp.frequency_penalty) && mb_tc_base == nullptr) {
                        throw std::invalid_argument("a chat with a presence or frequency penalty joined a run that holds no token counts (a run that takes chats in holds them for every lane)");
                    }
                    seat_lane_counts(j);
                    fill_lane_cfg(j);
                    CUDA_CHECK(cudaMemcpyAsync(mb_scfg.data, lane_cfgs_h.data(), N * sizeof(starlight::ops::SamplingConfig), cudaMemcpyHostToDevice, s));
                }
                if (dflash2) {
                    d2_arm_lane(j);
                    st.text->set_kvarn_batched_active(true);
                    d2_seed_lanes(std::vector<std::size_t>{j});
                } else if (mtp) {
                    mtp_seed_lanes(std::vector<std::size_t>{j});
                    st.text->set_kvarn_batched_active(true);
                } else {
                    st.text->set_kvarn_batched_active(true);
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                if (rank == 0) {
                    lanes[j].t_decode0 = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "[JOIN] lane=%zu joined: prompt=%zu tokens read in %.0f ms, reused=%d tokens, %d lanes now decode\n", j, lanes[j].req->prompt_tokens.size(), lanes[j].prefill_ms,
                                 lanes[j].prefix_tokens, static_cast<int>(std::count_if(active.begin(), active.end(), [](const std::atomic<int>& a) { return a.load() != 0; })) + (active[j].load() == 0 ? 1 : 0));
                }
            };
            const auto join_admit = [&](std::size_t j, bool has_flag, const std::atomic<bool>* cancel) -> bool {
                const auto admit_staging = st.staging.scope();
                st.text->set_kvarn_batched_active(false);
                st.text->set_decode_step(0);
                t0[j]            = 0;
                d2_fed_lo[j]     = -1;
                d2_fed_cols[j]   = 0;
                d2_pool_floor[j] = 0;
                if (!prefill_lane(j, has_flag, cancel)) { return false; }
                join_seat(j);
                return true;
            };

            const auto join_begin = [&](std::size_t j) {
                const auto admit_staging = st.staging.scope();
                st.text->set_kvarn_batched_active(false);
                st.text->set_decode_step(0);
                t0[j]            = 0;
                d2_fed_lo[j]     = -1;
                d2_fed_cols[j]   = 0;
                d2_pool_floor[j] = 0;
                prefill_begin(j, hooks->read_piece_tokens);
                st.text->set_kvarn_batched_active(true);
            };
            const auto join_piece = [&](std::size_t j, std::uint32_t tokens) -> bool {
                const auto admit_staging = st.staging.scope();
                st.text->set_kvarn_batched_active(false);
                st.text->set_decode_step(0);
                const bool done = prefill_piece(j, tokens);
                st.text->set_kvarn_batched_active(true);
                return done;
            };
            const auto join_finish = [&](std::size_t j) {
                const auto admit_staging = st.staging.scope();
                st.text->set_kvarn_batched_active(false);
                prefill_finish(j);
                join_seat(j);
            };
            const auto read_abandon = [&](std::size_t j) {
                lane_prefill[j].media.reset();
                st.lane_cache[j].cache_valid = false;
                st.text->set_kvarn_batched_active(true);
                if (rank == 0) {
                    lanes[j].done      = true;
                    lanes[j].finish    = FinishReason::Cancelled;
                    lanes[j].t_decode0 = std::chrono::steady_clock::now();
                    read_lane.store(-1, std::memory_order_release);
                    std::fprintf(stderr, "[JOIN] lane=%zu read abandoned after %.0f ms of reading (cursor %u of %u): its chat left or the engine is stopping\n", j, lane_prefill[j].busy_ms, lane_prefill[j].cursor, lane_prefill[j].end);
                    report_lane(j);
                }
                sync_bar.arrive_and_wait();
            };
            const auto ledger_tokens = [&](std::size_t b) -> std::uint32_t {
                const auto& ledger = backend.rank(0).lane_cache;
                return b < ledger.size() && ledger[b].cache_valid ? static_cast<std::uint32_t>(ledger[b].cached_tokens.size()) : 0U;
            };
            const auto session_note_abandon = [&](std::size_t j) {
                if (rank != 0 || j >= N) { return; }
                std::printf("[tp2] share: lane %zu read abandoned after %lld pieces over %.0f ms (its chat left or the engine is stopping)\n", j, sess_pieces[j],
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sess_read_began[j]).count());
            };
            const auto session_orders = [&]() -> bool {
                for (;;) {
                    bool any_live = read_lane.load(std::memory_order_acquire) >= 0;
                    for (std::size_t b = 0; b < N; ++b) { any_live = any_live || active[b].load() != 0; }
                    if (!any_live || session_failed.load(std::memory_order_acquire)) { return false; }
                    SessionOrder order;
                    if (rank == 0) {
                        SessionBoundary at;
                        for (std::size_t b = 0; b < N && b < 32; ++b) { (active[b].load() != 0 ? at.live_mask : at.free_mask) |= (1u << b); }
                        at.reading_lane = read_lane.load(std::memory_order_acquire);
                        if (at.reading_lane >= 0 && at.reading_lane < 32) { at.free_mask &= ~(1u << at.reading_lane); }
                        std::string wrong;
                        try {
                            const auto no_t0 = std::chrono::steady_clock::now();
                            order = session->next_order(at);
                            mb_orders_wait_ms.store(mb_orders_wait_ms.load(std::memory_order_relaxed) + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - no_t0).count(), std::memory_order_relaxed);
                            mb_orders_n.fetch_add(1, std::memory_order_relaxed);
                        } catch (...) {
                            session_error = std::current_exception();
                            session_failed.store(true, std::memory_order_release);
                        }
                        if (!session_error) {
                            const std::size_t j = order.lane;
                            const bool reading_it = at.reading_lane >= 0 && static_cast<std::size_t>(at.reading_lane) == j;
                            switch (order.kind) {
                            case SessionOrder::Kind::Round: {
                                std::vector<std::uint32_t> live_now;
                                for (std::size_t b = 0; b < N; ++b) { if (active[b].load() != 0) { live_now.push_back(static_cast<std::uint32_t>(b)); } }
                                if (order.lanes != live_now) {
                                    wrong = "the round was ordered for " + std::to_string(order.lanes.size()) + " lane(s) and " + std::to_string(live_now.size()) + " lane(s) write: a round is always for every lane that writes";
                                } else if (order.budgets.size() != order.lanes.size()) {
                                    wrong = "the round has " + std::to_string(order.budgets.size()) + " budgets for " + std::to_string(order.lanes.size()) + " lanes";
                                } else {
                                    for (std::size_t row = 0; row < order.lanes.size() && wrong.empty(); ++row) {
                                        const std::size_t b = order.lanes[row];
                                        const long long left = static_cast<long long>(lanes[b].req->max_output_tokens) - static_cast<long long>(lanes[b].generated.size());
                                        if (static_cast<long long>(order.budgets[row].generated_tokens_remaining) != left) {
                                            wrong = "lane " + std::to_string(b) + ": the executor's budget is " + std::to_string(order.budgets[row].generated_tokens_remaining) + " more words and the runner's is " + std::to_string(left);
                                        }
                                    }
                                }
                                break;
                            }
                            case SessionOrder::Kind::Begin:
                                if (j >= N || active[j].load() != 0 || reading_it || at.reading_lane >= 0 || order.payload == nullptr) {
                                    wrong = "a chat was ordered into lane " + std::to_string(j) + " that writes, is read, or while another chat is read (or the order carries no request)";
                                }
                                break;
                            case SessionOrder::Kind::Advance:
                                if (!piece_mode || !reading_it) { wrong = "the next piece of lane " + std::to_string(j) + " was ordered and that lane is not being read"; }
                                break;
                            case SessionOrder::Kind::Evict:
                                if (j >= N || active[j].load() != 0 || reading_it) { wrong = "lane " + std::to_string(j) + " was ordered evicted and it writes or is being read"; }
                                break;
                            case SessionOrder::Kind::Abort:
                            case SessionOrder::Kind::Cancel:
                                if (j >= N) { wrong = "an order about lane " + std::to_string(j) + " (this run has " + std::to_string(N) + ")"; }
                                break;
                            case SessionOrder::Kind::Stop: break;
                            }
                            if (!wrong.empty()) {
                                session_error = std::make_exception_ptr(std::logic_error("two-card runner, session: " + wrong));
                                session_failed.store(true, std::memory_order_release);
                            } else {
                                sess_kind.store(static_cast<int>(order.kind), std::memory_order_release);
                                sess_lane.store(static_cast<std::uint32_t>(j), std::memory_order_release);
                                sess_cancel.store(order.kind == SessionOrder::Kind::Begin ? order.cancel : nullptr, std::memory_order_release);
                                sess_flag.store(reading_it ? 1 : 0, std::memory_order_release);
                            }
                        }
                    }
                    sync_bar.arrive_and_wait();
                    if (session_failed.load(std::memory_order_acquire)) { return false; }
                    const auto kind = static_cast<SessionOrder::Kind>(sess_kind.load(std::memory_order_acquire));
                    const std::size_t j = sess_lane.load(std::memory_order_acquire);
                    const bool reading_it = sess_flag.load(std::memory_order_acquire) != 0;
                    if (rank == 0) {
                        char order_tag[64];
                        std::snprintf(order_tag, sizeof(order_tag), "order kind=%d lane=%zu", static_cast<int>(kind), j);
                        start_trace(rank, order_tag);
                    }
                    switch (kind) {
                    case SessionOrder::Kind::Round:
                        return true;
                    case SessionOrder::Kind::Begin: {
                        if (rank == 0) {
                            lane_hold[j]      = order.payload;
                            lanes[j]          = LaneState{};
                            lanes[j].req      = static_cast<const TpRequestConfig*>(order.payload.get());
                            lanes[j].history  = lanes[j].req->prompt_tokens;
                            stats[j]          = TpRunStats{};
                            stats[j].prompt_tokens = static_cast<int>(lanes[j].req->prompt_tokens.size());
                            local_generated[j] = 0;
                            sess_pieces[j]     = 0;
                            sess_reported[j]   = kSessionUnreported;
                            sess_read_began[j] = std::chrono::steady_clock::now();
                            std::printf("[tp2] join: a request that arrived while the run was writing took lane %zu (%zu prompt tokens)\n", j, lanes[j].req->prompt_tokens.size());
                            std::size_t holds = 1;
                            for (std::size_t q = 0; q < N; ++q) { holds += (q != j && active[q].load() != 0) ? 1U : 0U; }
                            std::printf("[tp2] batched decode: dispatched %zu chat(s) into a %zu-lane run (this chat joined the run while the others were written)\n", holds, N);
                            std::fflush(stdout);
                        }
                        sync_bar.arrive_and_wait();
                        if (piece_mode) {
                            join_begin(j);
                            sync_bar.arrive_and_wait();
                            if (rank == 0) {
                                std::printf("[tp2] share: lane %zu reads %u tokens in pieces of %u (the chats that write run between the pieces, equal card time)\n", j,
                                            lane_prefill[j].end - std::min(lane_prefill[j].end, lane_prefill[j].cursor), hooks->read_piece_tokens);
                                std::fflush(stdout);
                                read_lane.store(static_cast<int>(j), std::memory_order_release);
                                try {
                                    UnitReply reply;
                                    reply.step = session_step(j, false);
                                    session->order_done(std::move(reply));
                                } catch (...) {
                                    session_error = std::current_exception();
                                    session_failed.store(true, std::memory_order_release);
                                }
                            }
                            sync_bar.arrive_and_wait();
                            break;
                        }
                        const bool read_ended = join_admit(j, sess_cancel.load(std::memory_order_acquire) != nullptr, order.cancel);
                        sync_bar.arrive_and_wait();
                        if (!read_ended) {
                            if (rank == 0) {
                                read_lane.store(static_cast<int>(j), std::memory_order_release);
                                try {
                                    UnitReply reply;
                                    reply.step = session_step(j, false);
                                    session->order_done(std::move(reply));
                                } catch (...) {
                                    session_error = std::current_exception();
                                    session_failed.store(true, std::memory_order_release);
                                }
                            }
                            sync_bar.arrive_and_wait();
                            break;
                        }
                        session_first_word(j);
                        break;
                    }
                    case SessionOrder::Kind::Advance: {
                        const bool done = join_piece(j, hooks->read_piece_tokens);
                        sync_bar.arrive_and_wait();
                        if (rank == 0) {
                            ++sess_pieces[j];
                            if (done) {
                                std::printf("[tp2] share: lane %zu read in %lld pieces over %.0f ms (the chats that write ran between them)\n", j, sess_pieces[j],
                                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sess_read_began[j]).count());
                                std::fflush(stdout);
                            }
                        }
                        if (!done) {
                            if (rank == 0) {
                                try {
                                    UnitReply reply;
                                    reply.step = session_step(j, false);
                                    session->order_done(std::move(reply));
                                } catch (...) {
                                    session_error = std::current_exception();
                                    session_failed.store(true, std::memory_order_release);
                                }
                            }
                            sync_bar.arrive_and_wait();
                            break;
                        }
                        join_finish(j);
                        sync_bar.arrive_and_wait();
                        session_first_word(j);
                        break;
                    }
                    case SessionOrder::Kind::Evict:
                    case SessionOrder::Kind::Abort:
                    case SessionOrder::Kind::Cancel: {
                        const bool wipe = kind == SessionOrder::Kind::Abort || kind == SessionOrder::Kind::Evict;
                        if (reading_it) {
                            session_note_abandon(j);
                            read_abandon(j);
                        } else {
                            if (rank == 0 && (active[j].load() != 0)) {
                                lanes[j].done   = true;
                                lanes[j].finish = FinishReason::Cancelled;
                                active[j].store(0, std::memory_order_release);
                            }
                            sync_bar.arrive_and_wait();
                        }
                        if (wipe) { session_give_up(j, kind == SessionOrder::Kind::Evict); }
                        if (rank == 0) {
                            report_lane(j);
                            if (wipe && hooks->lane_cache_changed) {
                                try { hooks->lane_cache_changed(j); } catch (...) { std::fprintf(stderr, "[tp2] lane_cache_changed hook threw for lane %zu (dropped)\n", j); }
                            }
                            try {
                                UnitReply reply;
                                reply.lane_tokens.push_back(ledger_tokens(j));
                                session->order_done(std::move(reply));
                            } catch (...) {
                                session_error = std::current_exception();
                                session_failed.store(true, std::memory_order_release);
                            }
                        }
                        sync_bar.arrive_and_wait();
                        break;
                    }
                    case SessionOrder::Kind::Stop: {
                        if (reading_it || read_lane.load(std::memory_order_acquire) >= 0) {
                            session_note_abandon(static_cast<std::size_t>(read_lane.load(std::memory_order_acquire)));
                            read_abandon(static_cast<std::size_t>(read_lane.load(std::memory_order_acquire)));
                        }
                        if (rank == 0) {
                            for (std::size_t b = 0; b < N; ++b) {
                                if (active[b].load() == 0) { continue; }
                                lanes[b].done   = true;
                                lanes[b].finish = FinishReason::Cancelled;
                                active[b].store(0, std::memory_order_release);
                                report_lane(b);
                            }
                        }
                        sync_bar.arrive_and_wait();
                        return false;
                    }
                    }
                }
            };
            const auto session_round_sweep = [&](const std::vector<std::size_t>& live, const std::vector<std::vector<int>>& sess_rows) {
                std::size_t stride = 1;
                for (const auto& row : sess_rows) { stride = std::max(stride, row.size()); }
                std::vector<TokenId> flat(sess_rows.size() * stride, 0);
                std::vector<std::int32_t> counts(sess_rows.size(), 0);
                std::vector<std::uint32_t> lane_ids(sess_rows.size(), 0U);
                for (std::size_t row = 0; row < sess_rows.size(); ++row) {
                    lane_ids[row] = static_cast<std::uint32_t>(live[row]);
                    counts[row]   = static_cast<std::int32_t>(sess_rows[row].size());
                    std::copy(sess_rows[row].begin(), sess_rows[row].end(), flat.begin() + static_cast<std::ptrdiff_t>(row * stride));
                }
                SessionRound round;
                round.lanes = std::span<const std::uint32_t>(lane_ids.data(), lane_ids.size());
                round.words = BatchedGeneratedRound{std::span<const TokenId>(flat.data(), flat.size()), std::span<const std::int32_t>(counts.data(), counts.size()), static_cast<std::uint32_t>(stride)};
                SessionRoundVerdict verdict;
                try {
                    const auto rv_t0 = std::chrono::steady_clock::now();
                    verdict = session->round_verdict(round);
                    mb_verdict_wait_ms.store(mb_verdict_wait_ms.load(std::memory_order_relaxed) +
                                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rv_t0).count(),
                                             std::memory_order_relaxed);
                    mb_verdict_n.fetch_add(1, std::memory_order_relaxed);
                } catch (...) {
                    session_error = std::current_exception();
                }
                if (!session_error) {
                    for (std::size_t row = 0; row < lane_ids.size(); ++row) {
                        const std::size_t b = lane_ids[row];
                        if (verdict.terminal[row] != 0 || verdict.cancelled[row] != 0) {
                            if (!lanes[b].done) {
                                lanes[b].done   = true;
                                lanes[b].finish = verdict.cancelled[row] != 0 ? FinishReason::Cancelled : FinishReason::StopToken;
                            }
                            active[b] = false;
                        } else if (verdict.accepted[row] != static_cast<std::uint32_t>(counts[row])) {
                            session_error = std::make_exception_ptr(std::logic_error("lane " + std::to_string(b) + ": the executor accepted " + std::to_string(verdict.accepted[row]) + " of the " + std::to_string(counts[row]) +
                                                                                      " words of the round and the answer goes on: the runner cannot write on from a shorter answer"));
                        } else if (lanes[b].done) {
                            session_error = std::make_exception_ptr(std::logic_error("lane " + std::to_string(b) + ": the runner ended the answer after " + std::to_string(lanes[b].generated.size()) +
                                                                                      " words (its limit or the window) but the executor's verdict says it goes on"));
                        }
                    }
                }
                for (std::size_t b = 0; b < N; ++b) { report_lane(b); }
                if (session_error) { session_failed.store(true, std::memory_order_release); }
            };

            if (session_mode) {
                for (std::size_t sb = 0; sb < N; ++sb) {
                    if (lane_starts_free(sb)) { continue; }
                    session_first_word(sb);
                }
            }

            for (int step = 1; !should_stop.load(); ++step) {
                bool seq_step_done = false;
                if (session_mode && !session_orders()) { break; }
                std::vector<std::size_t> live;
                const bool force_b1 = getenv("STARLIGHT_MB_FORCE_B1") != nullptr;
                for (std::size_t b = 0; b < N; ++b) {
                    if (active[b] && (!force_b1 || b == 0)) live.push_back(b);
                }
                if (live.empty()) { break; }
                const int B = static_cast<int>(live.size());

                if (drafting) {
                    const auto mb_span_t0 = std::chrono::steady_clock::now();
                    const bool round_timing = rank == 0 && getenv("STARLIGHT_ROUND_TIMING") != nullptr;
                    cudaEvent_t rt_ev0 = nullptr, rt_ev1 = nullptr;
                    std::chrono::steady_clock::time_point rt_w0;
                    if (round_timing) {
                        cudaEventCreate(&rt_ev0); cudaEventCreate(&rt_ev1);
                        cudaEventRecord(rt_ev0, s);
                        rt_w0 = std::chrono::steady_clock::now();
                    }
                    auto round_in = compute_batched_round_inputs(live, lanes);
                    std::vector<int>& anchor_h = round_in.anchor_h;
                    std::vector<int>& F_h      = round_in.F_h;
                    std::vector<int>& ext_h    = round_in.ext_h;
                    std::vector<int>& len_h    = round_in.len_h;
                    std::vector<int>& slot_h   = round_in.slot_h;
                    std::vector<int>& rows_h   = round_in.rows_h;
                    std::vector<int>& genb_h   = round_in.genb_h;
                    if (getenv("STARLIGHT_CANARY_SWAP_BT") && B >= 2) {
                        std::swap(rows_h[0], rows_h[1]);
                    }
                    if (getenv("STARLIGHT_CANARY_UNRANK_M0") && B >= 1) {
                        for (int j = 0; j < B; ++j) { rows_h[static_cast<std::size_t>(j)] = j; }
                    }
                    auto up = [&](Tensor& d, const std::vector<int>& h) {
                        CUDA_CHECK(cudaMemcpy(d.data, h.data(), h.size() * 4,
                                              cudaMemcpyHostToDevice));
                    };
                    up(mb_anch, anchor_h); up(mb_basep, F_h); up(mb_ext, ext_h);
                    up(mb_len, len_h);     up(mb_kvr, rows_h);
                    int Tr = T;
                    int kr = k;
                    std::vector<int> d2_lane_ext(static_cast<std::size_t>(B), 0);
                    {
                        std::vector<int> pack(k * B, 0);
                        for (int j = 0; j < B; ++j)
                            for (int i = 0; i < k; ++i)
                                pack[j * k + i] = lanes[live[j]].drafts[i];
                        std::vector<int> d2_ov(static_cast<std::size_t>(B), 0);
                        if (dflash2) {
                            for (int j = 0; j < B; ++j) {
                                d2_ov[static_cast<std::size_t>(j)] =
                                    d2_lookup[live[static_cast<std::size_t>(j)]].apply(std::span<int>(pack.data() + static_cast<std::ptrdiff_t>(j) * k, static_cast<std::size_t>(k)));
                            }
                        }
                        bool d2_round_sampled = false;
                        for (int j = 0; j < B; ++j) {
                            const starlight::ops::SamplingConfig& dc = lane_cfgs_h[live[static_cast<std::size_t>(j)]];
                            d2_round_sampled                         = d2_round_sampled || (dc.temperature > 0.0f && dc.top_k != 1);
                        }
                        if (dflash2 && d2_mb_ext_rows > 0 && d2_ext_cfg.min_match > 0 && starlight::runtime::tp2::d2_extension_round_allowed(d2_round_sampled, static_cast<int>(N))) {
                            std::vector<std::array<std::int32_t, starlight::targets::qwen3_6::kDFlashDecodeMaximumDrafts>> d2_tail(static_cast<std::size_t>(B));
                            int d2_max_ext = 0;
                            const int d2_round_cap = std::min(d2_mb_ext_rows, tp2_d2_round_ext_cap(backend.options(), B));
                            int d2_room_all = d2_round_cap;
                            for (int j = 0; j < B; ++j) {
                                const std::size_t b = live[static_cast<std::size_t>(j)];
                                const TpRequestConfig& xreq = *lanes[b].req;
                                d2_room_all = std::min(d2_room_all, xreq.max_context - (F_h[j] + T));
                                if (ext_h[j] != k || !runtime::schedule::stack_extension_round_allowed(static_cast<std::uint32_t>(F_h[j]), d2_ext_ctx_cap)) { continue; }
                                const int budget_x = dflash2_budget_extent(xreq.max_output_tokens, genb_h[j]);
                                const int room_x   = std::min(budget_x - k, xreq.max_context - (F_h[j] + T));
                                const std::uint32_t max_extra =
                                    std::min<std::uint32_t>({d2_ext_cfg.max_extra, static_cast<std::uint32_t>(d2_round_cap), static_cast<std::uint32_t>(std::max(0, room_x))});
                                if (max_extra == 0) { continue; }
                                runtime::schedule::StackExtendConfig cfg = d2_ext_cfg;
                                cfg.max_extra                            = max_extra;
                                const runtime::schedule::StackExtendResult r = runtime::schedule::stack_extend(
                                    std::span<const std::int32_t>(d2_hist[b].data(), d2_hist[b].size()),
                                    std::span<const std::int32_t>(pack.data() + static_cast<std::ptrdiff_t>(j) * k, static_cast<std::size_t>(k)), cfg,
                                    std::span<std::int32_t>(d2_tail[static_cast<std::size_t>(j)].data(), max_extra));
                                if (rank == 0 && d2_ext_log) {
                                    std::fprintf(stderr, "[D2-EXT] lane=%zu n=%u match=%u src=%u extent=%d\n", b, r.appended, r.match, r.source, k + static_cast<int>(r.appended));
                                }
                                d2_lane_ext[static_cast<std::size_t>(j)] = static_cast<int>(r.appended);
                                d2_max_ext = std::max(d2_max_ext, static_cast<int>(r.appended));
                            }
                            d2_max_ext = std::min(d2_max_ext, std::max(0, d2_room_all));
                            if (d2_max_ext > 0) {
                                Tr = T + d2_max_ext;
                                kr = Tr - 1;
                                std::vector<int> wide(static_cast<std::size_t>(kr) * static_cast<std::size_t>(B), 0);
                                for (int j = 0; j < B; ++j) {
                                    int& n_ext = d2_lane_ext[static_cast<std::size_t>(j)];
                                    n_ext      = std::min(n_ext, d2_max_ext);
                                    std::copy(pack.begin() + static_cast<std::ptrdiff_t>(j) * k, pack.begin() + static_cast<std::ptrdiff_t>(j + 1) * k,
                                              wide.begin() + static_cast<std::ptrdiff_t>(j) * kr);
                                    for (int i = 0; i < n_ext; ++i) { wide[static_cast<std::size_t>(j) * kr + k + i] = d2_tail[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]; }
                                    if (n_ext > 0) { ext_h[static_cast<std::size_t>(j)] = k + n_ext; }
                                }
                                pack.swap(wide);
                                up(mb_ext, ext_h);
                            } else {
                                std::fill(d2_lane_ext.begin(), d2_lane_ext.end(), 0);
                            }
                        }
                        up(mb_drafts, pack);
                        if (d2_any_stoch) {
                            const std::size_t blk   = static_cast<std::size_t>(k) * starlight::ops::kSpeculativeProposalWidth;
                            const std::size_t blk_r = static_cast<std::size_t>(kr) * starlight::ops::kSpeculativeProposalWidth;
                            std::vector<std::int32_t> pid(blk_r * static_cast<std::size_t>(B), -1);
                            std::vector<float> pprob(blk_r * static_cast<std::size_t>(B), 0.0f);
                            for (int j = 0; j < B; ++j) {
                                const LaneState& pl = lanes[live[static_cast<std::size_t>(j)]];
                                if (pl.q_ids.size() == blk && pl.q_probs.size() == blk) {
                                    std::copy(pl.q_ids.begin(), pl.q_ids.end(), pid.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(j) * blk_r));
                                    std::copy(pl.q_probs.begin(), pl.q_probs.end(), pprob.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(j) * blk_r));
                                    const std::size_t wiped = std::min<std::size_t>(static_cast<std::size_t>(std::max(0, d2_ov[static_cast<std::size_t>(j)])), static_cast<std::size_t>(k));
                                    for (std::size_t i = 0; i < wiped; ++i) {
                                        for (int w = 0; w < starlight::ops::kSpeculativeProposalWidth; ++w) {
                                            const std::size_t at = static_cast<std::size_t>(j) * blk_r + i * starlight::ops::kSpeculativeProposalWidth + static_cast<std::size_t>(w);
                                            pid[at]   = -1;
                                            pprob[at] = 0.0f;
                                        }
                                    }
                                }
                            }
                            CUDA_CHECK(cudaMemcpy(mb_pid.data, pid.data(), pid.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(mb_pprob.data, pprob.data(), pprob.size() * sizeof(float), cudaMemcpyHostToDevice));
                        }
                        if (getenv("STARLIGHT_MB_PACKDBG") && step < 6)
                            for (int j = 0; j < B; ++j)
                                std::fprintf(stderr, "[PACK] rank=%d step=%d j=%d b=%zu ext=%d d=[%d %d %d]\n",
                                             rank, step, j, live[j], ext_h[j],
                                             pack[j * kr + 0], pack[j * kr + 1], pack[j * kr + 2]);
                    }
                    if (d2_timing) {
                        for (int q = 0; q < 3; ++q) cudaEventCreate(&d2cur[q]);
                        cudaEventRecord(d2cur[0], s);
                    }
                    Tensor vids = Tensor(mb_vids.data, DType::I32, {Tr, B});
                    Tensor vpos = Tensor(mb_vpos.data, DType::I32, {Tr, B});
                    ops::speculative_prepare_verify_inputs(
                        Tensor(mb_anch.data, DType::I32, {B}),
                        Tensor(mb_drafts.data, DType::I32, {kr, B}),
                        Tensor(mb_basep.data, DType::I32, {B}),
                        Tensor(mb_ext.data, DType::I32, {B}), vids, vpos, s);
                    Tensor vrope = lane_rope_positions(vpos, Tr, live, mb_vrope, mb_vrope_delta);
                    const int ring0 = static_cast<int>(st.lanes);
                    std::vector<int> first_round_h(static_cast<std::size_t>(B), 0);
                    for (int j = 0; j < B; ++j) { first_round_h[static_cast<std::size_t>(j)] = (step == 1 || lanes[live[static_cast<std::size_t>(j)]].rounds == 0) ? 1 : 0; }
                    auto verify_fills = compute_batched_round_verify_fills(
                        live, lanes, rows_h, F_h, slot_h, step, ring0, Tr, Tcap, &ext_h, &first_round_h);
                    std::vector<int>& vc_h     = verify_fills.vc_h;
                    std::vector<int>& win_h2   = verify_fills.win_h2;
                    std::vector<int>& slt2_h   = verify_fills.slt2_h;
                    std::vector<int>& host_pos = verify_fills.host_pos;
                    if (getenv("STARLIGHT_CANARY_TAIL_COUNT") && B >= 1) {
                        win_h2[0] += 1;
                    }
                    int maxwin = std::max(verify_fills.maxwin, win_h2.empty() ? 0 : win_h2[0]);
                    up(mb_vvc, vc_h);
                    if (getenv("STARLIGHT_MB_PACKDBG") && step <= 6) {
                        for (int j = 0; j < B; ++j) {
                            std::fprintf(stderr,
                                         "[GEOM] step=%d j=%d b=%zu F=%d ext=%d slot=%d rows=%d "
                                         "vc=%d win=%d ringbase=%d committed_slot=%d\n",
                                         step, j, live[static_cast<std::size_t>(j)], F_h[j],
                                         ext_h[j], slot_h[j], rows_h[j], vc_h[j], win_h2[j],
                                         slt2_h[B + j], slt2_h[j]);
                        }
                    }
                    up(mb_vwin, win_h2);
                    up(mb_slt2, slt2_h);
                    if (mb_slotdbg() && step == 1) {
                        auto dh = [&](Tensor& t, std::size_t off, std::size_t words, int* dst) {
                            if (off + words > static_cast<std::size_t>(t.numel())) return false;
                            return cudaMemcpy(dst, static_cast<char*>(t.data) + 4 * off,
                                              4 * words, cudaMemcpyDeviceToHost) == cudaSuccess;
                        };
                        std::vector<int> dvc(B), dwin(B), dsl2(2 * B), dbp(B), dex(B), dan(B);
                        std::vector<int> dvb(static_cast<std::size_t>(Tr) * B,
                                             0), dvr(static_cast<std::size_t>(Tr) * B, 0),
                                         ddr(static_cast<std::size_t>(kr) * B, 0);
                        bool ok = dh(mb_vvc, 0, B, dvc.data()) && dh(mb_vwin, 0, B, dwin.data()) &&
                                  dh(mb_slt2, 0, 2 * B, dsl2.data()) &&
                                  dh(mb_basep, 0, B, dbp.data()) && dh(mb_ext, 0, B, dex.data()) &&
                                  dh(mb_anch, 0, B, dan.data());
                        if (!ok) { std::fill(dvc.begin(), dvc.end(), 0); std::fill(dwin.begin(), dwin.end(), 0);
                                   std::fill(dsl2.begin(), dsl2.end(), 0); std::fill(dbp.begin(), dbp.end(), 0);
                                   std::fill(dex.begin(), dex.end(), 0); std::fill(dan.begin(), dan.end(), 0); }
                        bool okb = ok && dh(mb_vids, 0, static_cast<std::size_t>(Tr) * B, dvb.data()) &&
                                   dh(mb_vpos, 0, static_cast<std::size_t>(Tr) * B, dvr.data()) &&
                                   dh(mb_drafts, 0, static_cast<std::size_t>(kr) * B, ddr.data());
                        const char* gtxt = ok ? (okb ? "" : " GUARD:buf-d2h")
                                              : " GUARD:vec-d2h-or-extent";
                        for (int j = 0; j < B; ++j) {
                            const std::size_t lb2 = live[static_cast<std::size_t>(j)];
                            auto H = [](const int* p, std::size_t n) {
                                return pg_fnv(p, 4 * n);
                            };
                            const int expwin = kvarn_batched
                                ? st.kvarn_lane_ws[lb2].text[0].committed_pages * 64 +
                                      st.kvarn_lane_ws[lb2].text[0].tail_count + Tr
                                : -1;
                            std::fprintf(stderr,
                                "[SLOTDBG6] point=v1 disp=%d rank=%d lane=%zu sha=%016llx "
                                "vc=%d win=%d ring=%d slot=%d basep=%d ext=%d anch=%d expwin=%d "
                                "hvc=%016llx dvc=%016llx hwin=%016llx dwin=%016llx "
                                "hsl=%016llx dsl=%016llx hrng=%016llx drng=%016llx "
                                "hbp=%016llx dbp=%016llx "
                                "hex=%016llx dex=%016llx han=%016llx dan=%016llx%s\n",
                                m0d_batch, rank, lb2,
                                static_cast<unsigned long long>(mb_prompt_sha(
                                    lanes[lb2].req->prompt_tokens)),
                                vc_h[j], win_h2[j], slt2_h[B + j], slt2_h[j], F_h[j], ext_h[j],
                                anchor_h[j], expwin,
                                static_cast<unsigned long long>(H(&vc_h[j], 1)),
                                static_cast<unsigned long long>(H(&dvc[j], 1)),
                                static_cast<unsigned long long>(H(&win_h2[j], 1)),
                                static_cast<unsigned long long>(H(&dwin[j], 1)),
                                static_cast<unsigned long long>(H(&slt2_h[j], 1)),
                                static_cast<unsigned long long>(H(&dsl2[j], 1)),
                                static_cast<unsigned long long>(H(&slt2_h[B + j], 1)),
                                static_cast<unsigned long long>(H(&dsl2[B + j], 1)),
                                static_cast<unsigned long long>(H(&F_h[j], 1)),
                                static_cast<unsigned long long>(H(&dbp[j], 1)),
                                static_cast<unsigned long long>(H(&ext_h[j], 1)),
                                static_cast<unsigned long long>(H(&dex[j], 1)),
                                static_cast<unsigned long long>(H(&anchor_h[j], 1)),
                                static_cast<unsigned long long>(H(&dan[j], 1)),
                                gtxt);
                        }
                        std::fprintf(stderr,
                            "[SLOTDBG6] point=v1buf disp=%d rank=%d sha=%016llx live0=%zu "
                            "dvids=%016llx dvpos=%016llx ddrafts=%016llx%s\n",
                            m0d_batch, rank,
                            static_cast<unsigned long long>(mb_prompt_sha(
                                lanes[live[0]].req->prompt_tokens)),
                            static_cast<std::size_t>(live[0]),
                            static_cast<unsigned long long>(pg_fnv(dvb.data(), 4 * dvb.size())),
                            static_cast<unsigned long long>(pg_fnv(dvr.data(), 4 * dvr.size())),
                            static_cast<unsigned long long>(pg_fnv(ddr.data(), 4 * ddr.size())),
                            okb ? "" : " GUARD:buf-d2h");
                    }

                    if (getenv("STARLIGHT_MB_INVASERT")) {
                        for (int j = 0; j < B; ++j) {
                            const std::size_t b = live[static_cast<std::size_t>(j)];
                            const int expected_ring_base = ring0 + static_cast<int>(b) * Tcap;
                            if (slt2_h[B + j] != expected_ring_base) {
                                std::fprintf(stderr,
                                    "TEST=T1.2 INV=5 round=%d layer=0 lane=%zu expected=%d actual=%d [ring base]\n",
                                    step, b, expected_ring_base, slt2_h[B + j]);
                                                std::fflush(stderr);
                                std::abort();
                            }
                            if (kvarn_batched) {
                                const auto& mt3 =
                                    st.kvarn_lane_ws[b].text[0];
                                const int expected_win =
                                    mt3.committed_pages * 64 + mt3.tail_count + Tr;
                                if (win_h2[j] != expected_win) {
                                    std::fprintf(stderr,
                                        "TEST=T1.2 INV=3 round=%d layer=0 lane=%zu expected=%d actual=%d [window != packed*64+tail]\n",
                                        step, b, expected_win, win_h2[j]);
                                                    std::fflush(stderr);
                                    std::abort();
                                }
                            }
                            if (rows_h[j] != static_cast<int>(b)) {
                                std::fprintf(stderr,
                                    "TEST=T1.2 INV=9 round=%d layer=0 lane=%zu expected=%zu actual=%d [table row]\n",
                                    step, b, b, rows_h[j]);
                                                std::fflush(stderr);
                                std::abort();
                            }
                            for (int i = 0; i < k; ++i) {
                                const int draft_tok = lanes[b].drafts[i];
                                const auto& dvid = st.draft_vocab_ids;
                                const bool in_domain = dflash2
                                    ? (draft_tok >= 0 && draft_tok < 248320)
                                    : (!dvid.empty()
                                           ? std::binary_search(dvid.begin(), dvid.end(),
                                                                draft_tok)
                                           : (draft_tok >= 0 && draft_tok < 248320));
                                if (!in_domain) {
                                    std::fprintf(stderr,
                                        "TEST=T1.2 INV=7 round=%d layer=0 lane=%zu expected=draft_vocab member actual=%d [draft out of range]\n",
                                        step, b, draft_tok);
                                                    std::fflush(stderr);
                                    std::abort();
                                }
                            }
                        }
                    }

                    if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                        FILE* hf = std::fopen(hfile, "a");
                        if (hf) {
                            for (int j = 0; j < B; ++j) {
                                const std::size_t lb = live[static_cast<std::size_t>(j)];
                                std::uint64_t h_pack = 1469598103934665603ull;
                                h_pack ^= static_cast<std::uint64_t>(win_h2[j]); h_pack *= 1099511628211ull;
                                h_pack ^= static_cast<std::uint64_t>(slt2_h[j]); h_pack *= 1099511628211ull;
                                h_pack ^= static_cast<std::uint64_t>(slt2_h[B + j]); h_pack *= 1099511628211ull;
                                for (int t = 0; t < k; ++t) {
                                    h_pack ^= static_cast<std::uint64_t>(lanes[lb].drafts[t]);
                                    h_pack *= 1099511628211ull;
                                }
                                std::fprintf(hf, "round=%d point=B1_pack lane=%zu hash=%016llx win=%d slt=%d ringbase=%d drafts=%d,%d,%d anchor=%d F=%d slot=%d\n",
                                             step, lb, (unsigned long long)h_pack, win_h2[j],
                                             slt2_h[j], slt2_h[B + j], lanes[lb].drafts[0],
                                             k > 1 ? lanes[lb].drafts[1] : 0,
                                             k > 2 ? lanes[lb].drafts[2] : 0,
                                             lanes[lb].cur_anchor, lanes[lb].cur_F,
                                             lanes[lb].cur_slot);
                            }
                            std::fclose(hf);
                        }
                    }
                    if (getenv("STARLIGHT_D2_GDNHASH") && step <= 4 && B >= 1) {
                        dbg_dump_gdn_state("d2mb-l0-committed", st.decoder->linear_attention,
                                           slt2_h[0], F_h[0], s, rank);
                        dbg_dump_gdn_state("d2mb-l0-ring", st.decoder->linear_attention,
                                           slt2_h[B], F_h[0], s, rank);
                    }
                    if (getenv("STARLIGHT_MB_RINGDBG") && rank == 0 && step >= 70) {
                        for (int j = 0; j < B; ++j) {
                            const std::size_t lb = live[static_cast<std::size_t>(j)];
                            char tg[48];
                            std::snprintf(tg, sizeof(tg), "mbg-r%d-l%d-cur", step, (int)lb);
                            dbg_dump_gdn_state(tg, st.decoder->linear_attention, slt2_h[j],
                                               F_h[j], s, rank);
                            std::snprintf(tg, sizeof(tg), "mbg-r%d-l%d-base", step, (int)lb);
                            dbg_dump_gdn_state(tg, st.decoder->linear_attention, slt2_h[B + j],
                                               F_h[j], s, rank);
                        }
                    }
                    if (const char* ply = getenv("STARLIGHT_MB_RINGDBG_LAYERS")) {
                        if (rank == 0 && step == std::atoi(ply)) {
                            for (int j = 0; j < B; ++j) {
                                const std::size_t lb = live[static_cast<std::size_t>(j)];
                                char tg[64];
                                for (int tk = 0; tk < Tr; ++tk) {
                                    std::snprintf(tg, sizeof(tg), "r%d-l%u-ring%d", step,
                                                  (unsigned)lb, tk);
                                    dbg_dump_gdn_per_layer(tg, st.decoder->linear_attention,
                                                           slt2_h[B + j] + tk, s);
                                }
                            }
                        }
                    }
                    Tensor mb_vwin_b = Tensor(mb_vwin.data, DType::I32, {B});
                    st.text->set_kvarn_batch_host_positions(host_pos.data());
                    st.text->set_kvarn_batch_lane_ids(rows_h.data());
                    st.text->set_kvarn_batch_valid_columns(&mb_vwin_b);
                    st.text->set_decode_step(step);
                    if (const char* gdir = getenv("STARLIGHT_MB_PHASEGATE")) if (rank == 0) {
                        std::vector<int> vids_h(Tr * B), vpos_h(Tr * B);
                        CUDA_CHECK(cudaMemcpyAsync(vids_h.data(), mb_vids.data, Tr * B * 4,
                                                   cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaMemcpyAsync(vpos_h.data(), mb_vpos.data, Tr * B * 4,
                                                   cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        for (int j = 0; j < B; ++j) {
                            const std::size_t lb = live[static_cast<std::size_t>(j)];
                            const std::uint64_t sha = mb_prompt_sha(lanes[lb].req->prompt_tokens);
                            std::vector<int> pl;
                            pl.insert(pl.end(), vids_h.begin() + j * Tr, vids_h.begin() + (j + 1) * Tr);
                            pl.insert(pl.end(), vpos_h.begin() + j * Tr, vpos_h.begin() + (j + 1) * Tr);
                            const auto& dr = lanes[lb].drafts;
                            pl.insert(pl.end(), dr.begin(), dr.end());
                            pl.push_back(F_h[j]); pl.push_back(ext_h[j]);
                            pl.push_back(slot_h[j]); pl.push_back(static_cast<int>(lanes[lb].cur_anchor));
                            mb_phase_dump(gdir, "B1", m0d_batch, step, static_cast<int>(lb), sha, pl);
                        }
                    }
                    if (mb_slotdbg() && kvarn_batched && step <= 4 && rank == 0) {
                        for (int j = 0; j < B; ++j) {
                            const std::size_t lb = live[static_cast<std::size_t>(j)];
                            const PagedKVCacheView& vv =
                                (lb == 0) ? st.kv_view
                                          : st.lane_views[static_cast<std::size_t>(lb - 1)];
                            const PagedKVCacheView* mtpv =
                                (lb == 0) ? &st.mtp_view
                                          : (lb - 1 < st.mtp_lane_views.size()
                                                 ? &st.mtp_lane_views[lb - 1] : nullptr);
                            auto& ws = kvarn_batched ? st.kvarn_lane_ws[lb] : st.kvarn_ws;
                            const int K = static_cast<int>(ws.text[0].committed_pages);
                            std::string pg_guard;
                            const std::string pages = slotdbg_pages(
                                vv, st.decoder->text_kv.layers(), mtpv, K, s, &pg_guard);
                            std::uint64_t th = 0xcbf29ce484222325ULL;
                            {
                                const std::size_t kb = ws.text[0].k_tile.bytes();
                                const std::size_t vb = ws.text[0].v_tile.bytes();
                                std::vector<std::uint8_t> tb(kb + vb);
                                CUDA_CHECK(cudaMemcpyAsync(tb.data(), ws.text[0].k_tile.data, kb,
                                                           cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaMemcpyAsync(tb.data() + kb, ws.text[0].v_tile.data,
                                                           vb, cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                th = pg_fnv(tb.data(), kb, th);
                                th = pg_fnv(tb.data() + kb, vb, th);
                            }
                            std::fprintf(stderr,
                                         "[SLOTDBG-PAGES] point=preverify disp=%d rank=%d lane=%zu K=%d "
                                         "sha=%016llx pages=%s tail=%016llx(tc=%d,tp=%d)%s%s\n",
                                         g_mb_phase_dispatch.load(),
                                         rank, lb, K,
                                         (unsigned long long)mb_prompt_sha(
                                             lanes[lb].req->prompt_tokens),
                                         pages.c_str(), (unsigned long long)th,
                                         ws.text[0].tail_count, ws.text[0].tile_page,
                                         pg_guard.empty() ? "" : " GUARD:", pg_guard.c_str());
                            std::fflush(stderr);
                        }
                    }
                    Tensor v_kvr   = Tensor(mb_kvr.data, DType::I32, {B});
                    Tensor v_slt2  = Tensor(mb_slt2.data, DType::I32, {2 * B});
                    Tensor v_vhid  = Tensor(mb_vhid.data, DType::BF16, {5120, Tr, B});
                    Tensor v_vlog  = Tensor(mb_vlog.data, DType::BF16, {nv_l, Tr, B});
                    Tensor v_tgt   = Tensor(mb_tgt.data, DType::I32, {Tr, B});
                    Tensor v_tgt1  = Tensor(mb_tgt.data, DType::I32, {Tr * B});
                    Tensor v_vlog1 = Tensor(mb_vlog.data, DType::BF16, {nv_l, Tr * B});
                    Tensor v_full  = Tensor(mb_vfull.data, DType::BF16, {backend.world() * nv_l, Tr, B});
                    Tensor v_drafts = Tensor(mb_drafts.data, DType::I32, {kr, B});
                    Tensor v_ext   = Tensor(mb_ext.data, DType::I32, {B});
                    Tensor v_len   = Tensor(mb_len.data, DType::I32, {B});
                    Tensor v_anch  = Tensor(mb_anch.data, DType::I32, {B});
                    Tensor v_lic   = Tensor(mb_lic.data, DType::I32, {Tr, B});
                    Tensor v_licc  = Tensor(mb_licc.data, DType::I32, {B});
                    Tensor v_acc   = Tensor(mb_acc.data, DType::I32, {B});
                    Tensor v_vvc = Tensor(mb_vvc.data, DType::I32, {B});
                    if (dflash2) {
                        const std::vector<int> d2vc_h(static_cast<std::size_t>(B), Tr);
                        up(mb_d2vc, d2vc_h);
                        Tensor v_d2vc = Tensor(mb_d2vc.data, DType::I32, {B});
                        runtime::schedule::DFlashFeatureSink d2r_sink =
                            runtime::schedule::dflash2_batch_feature_sink<
                                starlight::targets::qwen3_6_27b::detail::Variant>(
                                *st.dflash2, v_kvr, v_d2vc, Tr, B);
                        Tensor d2_round_plane = d2_plane_view(Tr);
                        d2r_sink.batch_features = &d2_round_plane;
                        const starlight::ops::SmallTBandScope d2_verify_band_scope;
                        const starlight::ops::IqVerifyCanonicalKScope d2_verify_iq_scope;
                        Envelope d2_verify_env{static_cast<std::uint32_t>(maxwin), static_cast<std::uint32_t>(maxwin)};
                        d2_verify_env.chunk_wide_verify = (B == 1) && Tr > T && runtime::schedule::dflash2_wide_gqa_chunk();
                        st.text->target_verify_batch(
                            vids, vpos, vrope, v_vvc, v_kvr, v_slt2,
                            d2_verify_env,
                            v_vhid, v_vlog, v_tgt, d2r_sink);
                        st.dflash2->sink_written_once = true;
                    } else {
                        st.text->target_verify_batch(
                            vids, vpos, vrope, v_vvc, v_kvr, v_slt2,
                            Envelope{static_cast<std::uint32_t>(maxwin),
                                     static_cast<std::uint32_t>(maxwin)},
                            v_vhid, v_vlog, v_tgt);
                    }
                    if (getenv("STARLIGHT_DFLASH2_TRACE") && rank == 0 && step <= 8) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        const std::size_t col_elems = static_cast<std::size_t>(nv_l) * Tr;
                        std::vector<std::uint16_t> bits(col_elems);
                        for (int j = 0; j < B; ++j) {
                            CUDA_CHECK(cudaMemcpyAsync(bits.data(),
                                        static_cast<char*>(v_vlog.data) +
                                            static_cast<std::int64_t>(j) * col_elems * 2,
                                        bits.size() * 2, cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            std::uint64_t h = 1469598103934665603ull;
                            for (std::size_t e = 0; e < bits.size(); ++e) {
                                h ^= bits[e]; h *= 1099511628211ull;
                            }
                            std::fprintf(stderr, "[PRECOL-H] step=%d j=%d b=%zu shardlog_hash=%016llx\n",
                                         step, j, live[static_cast<std::size_t>(j)],
                                         (unsigned long long)h);
                        }
                    }
                    backend.group().allreduce_argmax(rank, v_vlog1, v_tgt1, nullptr, s);
                    if (getenv("STARLIGHT_DFLASH2_TRACE") && rank == 0 && step <= 8) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        std::vector<int> tgt_h(static_cast<std::size_t>(Tr) * B, -7);
                        CUDA_CHECK(cudaMemcpy(tgt_h.data(), v_tgt1.data,
                                              tgt_h.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        for (int j = 0; j < B; ++j) {
                            std::string s2;
                            for (int t = 0; t < Tr; ++t) {
                                s2 += " " + std::to_string(tgt_h[static_cast<std::size_t>(j) * Tr + t]);
                            }
                            std::fprintf(stderr, "[POSTCOL-T] step=%d j=%d b=%zu tgt_col:%s\n",
                                         step, j, live[static_cast<std::size_t>(j)], s2.c_str());
                        }
                    }
                    Tensor v_full_ns = Tensor(mb_vfull_ns.data, DType::BF16,
                                              {static_cast<std::int64_t>(backend.world()) *
                                               nv_l * Tr * B});
                    backend.group().allgather_local_bf16(
                        rank, mb_vlog.data,
                        static_cast<std::size_t>(nv_l) * static_cast<std::size_t>(Tr) * B,
                        v_full_ns.data,
                        static_cast<std::size_t>(backend.world()) * nv_l * Tr * B);
                    for (int r = 0; r < backend.world(); ++r) {
                        CUDA_CHECK(cudaMemcpy2DAsync(
                            static_cast<char*>(mb_vfull.data) +
                                static_cast<std::int64_t>(r) * nv_l * 2,
                            static_cast<std::size_t>(backend.world()) * nv_l * 2,
                            static_cast<char*>(v_full_ns.data) +
                                static_cast<std::int64_t>(r) * nv_l * Tr * B * 2,
                            static_cast<std::size_t>(nv_l) * 2,
                            static_cast<std::size_t>(nv_l) * 2,
                            static_cast<std::size_t>(Tr) * B,
                            cudaMemcpyDeviceToDevice, s));
                    }
                    if (getenv("STARLIGHT_DFLASH2_TRACE") && rank == 0 && step <= 8) {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        const std::size_t col_w = static_cast<std::size_t>(backend.world()) * nv_l;
                        std::vector<std::uint16_t> full(col_w * static_cast<std::size_t>(Tr) * B);
                        for (int c = 0; c < Tr * B; ++c) {
                            CUDA_CHECK(cudaMemcpy(full.data() + static_cast<std::size_t>(c) * col_w,
                                                  static_cast<char*>(mb_vfull.data) +
                                                      static_cast<std::int64_t>(c) * col_w * 2,
                                                  col_w * 2, cudaMemcpyDeviceToHost));
                        }
                        auto col_argmax = [&](int c) {
                            int bi = -1; float bv = -1e30f;
                            for (std::size_t i = 0; i < col_w; ++i) {
                                std::uint32_t u = static_cast<std::uint32_t>(
                                    full[static_cast<std::size_t>(c) * col_w + i]) << 16;
                                float v; std::memcpy(&v, &u, sizeof(float));
                                if (v > bv) { bv = v; bi = static_cast<int>(i); }
                            }
                            return bi;
                        };
                        std::string ids;
                        for (int t = 0; t < Tr; ++t) { ids += " " + std::to_string(col_argmax(t)); }
                        std::fprintf(stderr, "[D2SS-BATCHED] step=%d lane0 GLOBAL argmax ids:%s\n", step, ids.c_str());
                        for (int j = 0; j < B; ++j) {
                            std::string jids;
                            for (int t = 0; t < Tr; ++t) {
                                jids += " " + std::to_string(col_argmax(j * Tr + t));
                            }
                            std::fprintf(stderr, "[D2SS-BATCHED] step=%d ALL j=%d b=%zu GLOBAL argmax:%s\n",
                                         step, j, live[static_cast<std::size_t>(j)], jids.c_str());
                        }
                    }
                    if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                        FILE* hf = std::fopen(hfile, "a");
                        if (hf) {
                            const std::size_t col_bytes = static_cast<std::size_t>(backend.world()) * nv_l * 2;
                            std::vector<std::uint16_t> bits(backend.world() * nv_l);
                            for (int col = 0; col < Tr * B; ++col) {
                                CUDA_CHECK(cudaMemcpyAsync(bits.data(),
                                            static_cast<char*>(mb_vfull.data) +
                                                static_cast<std::int64_t>(col) * col_bytes,
                                            bits.size() * 2, cudaMemcpyDeviceToHost, s));
                                            CUDA_CHECK(cudaStreamSynchronize(s));
                                std::uint64_t h = 1469598103934665603ull;
                                for (std::size_t e = 0; e < bits.size(); ++e) {
                                    h ^= bits[e]; h *= 1099511628211ull;
                                }
                                const std::size_t lb = live[static_cast<std::size_t>(col / Tr)];
                                std::fprintf(hf,
                                             "round=%d point=B2_verify lane=%zu col=%d hash=%016llx\n",
                                             step, lb, col, (unsigned long long)h);
                            }
                            std::fclose(hf);
                        }
                    }
                    {
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        std::vector<int> tmp(Tr * B);
                        CUDA_CHECK(cudaMemcpy(tmp.data(), mb_tgt.data, Tr * B * 4, cudaMemcpyDeviceToHost));
                        std::vector<int> rm(Tr * B);
                        for (int j = 0; j < B; ++j)
                            for (int t = 0; t < Tr; ++t) rm[j * Tr + t] = tmp[t + j * Tr];
                        up(mb_tgt_rm, rm);
                        if (getenv("STARLIGHT_MB_LICDBG") && rank == 0 && step <= 3) {
                            auto bf16_to_f32 = [](std::uint16_t b) {
                                const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
                                float f; std::memcpy(&f, &u, sizeof(f)); return f;
                            };
                            std::vector<std::uint16_t> lf(static_cast<std::size_t>(backend.world()) * nv_l);
                            for (int col = 0; col < Tr * B; ++col) {
                                CUDA_CHECK(cudaMemcpy(lf.data(),
                                            static_cast<char*>(mb_vfull.data)
                                                + static_cast<std::int64_t>(col) * backend.world() * nv_l * 2,
                                            static_cast<std::size_t>(backend.world()) * nv_l * 2,
                                            cudaMemcpyDeviceToHost));
                                int bi = -1; float bv = -1e30f;
                                for (int i = 0; i < backend.world() * nv_l; ++i) {
                                    const float v = bf16_to_f32(lf[static_cast<std::size_t>(i)]);
                                    if (v > bv) { bv = v; bi = i; }
                                }
                                std::fprintf(stderr,
                                    "[ARGB] step=%d col=%d lane=%d t=%d argmax_out=%d "
                                    "host_argmax=%d (%.4f) %s\n",
                                    step, col, col / Tr, col % Tr, tmp[col], bi, bv,
                                    (tmp[col] == bi ? "MATCH" : "*** MISMATCH ***"));
                            }
                        }
                    }
                    {
                        std::vector<starlight::ops::SamplingConfig> vcfg_h(static_cast<std::size_t>(B));
                        for (int j = 0; j < B; ++j) {
                            vcfg_h[static_cast<std::size_t>(j)] =
                                lane_cfgs_h[live[static_cast<std::size_t>(j)]];
                        }
                        CUDA_CHECK(cudaMemcpyAsync(mb_scfg.data, vcfg_h.data(),
                                                   static_cast<std::size_t>(B) *
                                                       sizeof(starlight::ops::SamplingConfig),
                                                   cudaMemcpyHostToDevice, s));
                    }
                    starlight::ops::SpeculativeProposal d2_proposal{};
                    Tensor v_pid, v_pprob;
                    if (d2_any_stoch && !d2_noprop) {
                        v_pid             = Tensor(mb_pid.data, DType::I32, {starlight::ops::kSpeculativeProposalWidth, kr, B});
                        v_pprob           = Tensor(mb_pprob.data, DType::FP32, {starlight::ops::kSpeculativeProposalWidth, kr, B});
                        d2_proposal.ids   = &v_pid;
                        d2_proposal.probs = &v_pprob;
                    }
                    ops::speculative_accept_greedy_drafts(
                        Tensor(mb_tgt_rm.data, DType::I32, {Tr, B}), v_full, v_drafts, v_ext, v_len,
                        v_anch, v_lic, v_licc, v_acc,
                        backend.world() * nv_l,
                        reinterpret_cast<const starlight::ops::SamplingConfig*>(mb_scfg.data),
                        st.work, s, (d2_any_stoch && !d2_noprop) ? &d2_proposal : nullptr);
                    CUDA_CHECK(cudaMemcpyAsync(acc_pin, mb_acc.data, B * 4,
                                               cudaMemcpyDeviceToHost, s));
                    CUDA_CHECK(cudaMemcpyAsync(lic_pin, mb_lic.data, Tr * B * 4,
                                               cudaMemcpyDeviceToHost, s));
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    std::vector<int> acc_h(acc_pin, acc_pin + B);
                    std::vector<int> lic_h(lic_pin, lic_pin + Tr * B);
                    if (rank == 0 && B >= 2) {
                        std::int64_t licensed = 0;
                        for (int j = 0; j < B; ++j) { licensed += static_cast<std::int64_t>(acc_h[static_cast<std::size_t>(j)]) + 1; }
                        mb_round_spans.note(static_cast<std::size_t>(B), mb_span_t0, std::chrono::steady_clock::now(), licensed);
                    }
                    if (round_timing) {
                        cudaEventRecord(rt_ev1, s);
                        CUDA_CHECK(cudaEventSynchronize(rt_ev1));
                        const auto rt_w1 = std::chrono::steady_clock::now();
                        float gpu_ms = 0; cudaEventElapsedTime(&gpu_ms, rt_ev0, rt_ev1);
                        const double wall_ms =
                            std::chrono::duration<double, std::milli>(rt_w1 - rt_w0).count();
                        static long rt_n = 0; static double rt_gpu = 0, rt_wall = 0;
                        static std::chrono::steady_clock::time_point rt_prev_start{};
                        static double rt_period = 0; static long rt_period_n = 0, rt_words = 0;
                        if (rt_prev_start.time_since_epoch().count() != 0) {
                            const double gap_ms = std::chrono::duration<double, std::milli>(mb_span_t0 - rt_prev_start).count();
                            if (gap_ms < 200.0) { rt_period += gap_ms; ++rt_period_n; }
                        }
                        rt_prev_start = mb_span_t0;
                        for (int j = 0; j < B; ++j) { rt_words += static_cast<long>(acc_h[static_cast<std::size_t>(j)]) + 1; }
                        ++rt_n; rt_gpu += gpu_ms; rt_wall += wall_ms;
                        if (rt_n % 100 == 0) {
                            std::fprintf(stderr,
                                "[ROUNDTIM] n=%ld gpu=%.2fms/round wall=%.2fms/round "
                                "launchgap=%.1f%% (gpu busy share) period=%.2fms words/round=%.3f verdict_wait=%.3fms/round\n",
                                rt_n, rt_gpu / rt_n, rt_wall / rt_n,
                                100.0 * rt_gpu / rt_wall, rt_period_n ? rt_period / rt_period_n : -1.0,
                                static_cast<double>(rt_words) / rt_n,
                                mb_verdict_n.load() ? mb_verdict_wait_ms.load() / static_cast<double>(mb_verdict_n.load()) : -1.0);
                            std::fflush(stderr);
                        }
                        cudaEventDestroy(rt_ev0); cudaEventDestroy(rt_ev1);
                    }
                    if (getenv("STARLIGHT_MB_LICDBG") && rank == 0 && step <= 8) {
                        for (int j = 0; j < B; ++j) {
                            std::fprintf(stderr, "[LICDBG] step=%d j=%d b=%zu acc=%d lic=[%d %d %d %d]\n",
                                         step, j, live[static_cast<std::size_t>(j)], acc_h[j],
                                         lic_h[static_cast<std::size_t>(j) * Tr + 0],
                                         lic_h[static_cast<std::size_t>(j) * Tr + 1],
                                         lic_h[static_cast<std::size_t>(j) * Tr + 2],
                                         lic_h[static_cast<std::size_t>(j) * Tr + 3]);
                        }
                    }
                    if (getenv("STARLIGHT_MB_SERVE_MUTATE") && B > 1) {
                        lic_h[static_cast<std::size_t>(Tr) + 0] ^= 0x2A;
                    }

                    if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                        FILE* hf = std::fopen(hfile, "a");
                        if (hf) {
                            for (int j = 0; j < B; ++j) {
                                const std::size_t lb = live[static_cast<std::size_t>(j)];
                                std::uint64_t h_acc = 1469598103934665603ull;
                                h_acc ^= static_cast<std::uint64_t>(acc_h[j]); h_acc *= 1099511628211ull;
                                for (int t = 0; t < Tr; ++t) {
                                    h_acc ^= static_cast<std::uint64_t>(lic_h[j * Tr + t]);
                                    h_acc *= 1099511628211ull;
                                }
                                std::fprintf(hf, "round=%d point=B4_accept lane=%zu hash=%016llx\n",
                                             step, lb, (unsigned long long)h_acc);
                            }
                            std::fclose(hf);
                        }
                    }

                    const bool allow_phase_dump = (rank == 0) || (getenv("STARLIGHT_CANARY_UNRANK_M0") != nullptr);
                    if (const char* gdir = getenv("STARLIGHT_MB_PHASEGATE")) if (allow_phase_dump) {
                        for (int j = 0; j < B; ++j) {
                            const std::size_t lb = live[static_cast<std::size_t>(j)];
                            const std::uint64_t sha = mb_prompt_sha(lanes[lb].req->prompt_tokens);
                            std::vector<int> pl;
                            pl.push_back(acc_h[j]);
                            pl.insert(pl.end(), lic_h.begin() + j * Tr, lic_h.begin() + (j + 1) * Tr);
                            if (step == 1) {
                                pl.push_back(lanes[lb].prefix_tokens);
                                pl.push_back(lanes[lb].prefix_restore_src);
                                pl.push_back(static_cast<int>(lanes[lb].req->prompt_tokens.size()));
                            }
                            mb_phase_dump(gdir, "B4", m0d_batch, step, static_cast<int>(lb), sha, pl);
                        }
                    }
                    std::vector<int> next_ext(B);
                    std::vector<std::vector<int>> sess_rows;
                    if (session_mode && rank == 0) { sess_rows.assign(static_cast<std::size_t>(B), std::vector<int>{}); }
                    for (int j = 0; j < B; ++j) {
                            const std::size_t b = live[static_cast<std::size_t>(j)];
                            LaneState& lane = lanes[b];
                            const TpRequestConfig& req = *lane.req;
                            const int a = acc_h[j];
                            int out_count = a + 1;
                            if (rank == 0) {
                                lane.rounds   += 1;
                                lane.accepted += a;
                                lane.pos_hist.add(a);
                                if (d2_lane_ext[static_cast<std::size_t>(j)] > 0) {
                                    lane.ext_rounds += 1;
                                    lane.ext_rows   += d2_lane_ext[static_cast<std::size_t>(j)];
                                    if (a > k) { lane.ext_accepted += a - k; }
                                }
                            }
                            const int gen_before = genb_h[j];
                            const int room = req.max_output_tokens - gen_before;
                            if (out_count > room) out_count = room;
                            bool hit_stop = false;
                            std::vector<int> toks;
                            toks.reserve(out_count);
                            for (int i = 0; i < out_count; ++i) {
                                const int tk = lic_h[j * Tr + i];
                                toks.push_back(tk);
                                if (is_stop_token(req, tk)) { hit_stop = true; break; }
                            }
                            if (rank == 0) {
                                for (int tk : toks) { lane.generated.push_back(tk); lane.history.push_back(tk); }
                                local_generated[b] += static_cast<int>(toks.size());
                                if (!toks.empty() && lane.cb) { lane.cb(toks.data(), static_cast<int>(toks.size())); }
                                if (session_mode) { sess_rows[static_cast<std::size_t>(j)] = toks; }
                            }
                            if (dflash2) {
                                d2_lookup[b].commit(std::span<const int>(lic_h.data() + static_cast<std::ptrdiff_t>(j) * Tr, static_cast<std::size_t>(a) + 1), a);
                                if (d2_mb_ext_rows > 0) {
                                    d2_hist[b].insert(d2_hist[b].end(), lic_h.begin() + static_cast<std::ptrdiff_t>(j) * Tr, lic_h.begin() + static_cast<std::ptrdiff_t>(j) * Tr + a + 1);
                                }
                            }
                            lane.cur_F     = F_h[j] + a + 1;
                            lane.cur_anchor = lic_h[j * Tr + a];
                            lane.cur_slot   = a;
                            const int gen_after = gen_before + static_cast<int>(toks.size());
                            const int budget = dflash2 ? dflash2_budget_extent(req.max_output_tokens, gen_after)
                                                       : mtp_budget_extent(req.max_output_tokens, gen_after);
                            const int ctx    = req.max_context - lane.cur_F - 1;
                            next_ext[j]      = std::max(0, std::min({k, budget, ctx}));
                            lane.extents     = next_ext[j];

                            if (getenv("STARLIGHT_MB_INVASERT")) {
                                if (lane.cur_F < 0 || lane.cur_anchor < 0) {
                                    std::fprintf(stderr,
                                        "TEST=T1.2 INV=2 round=%d layer=0 lane=%zu expected=>=0 actual=cur_F=%d,cur_anchor=%d\n",
                                        step, b, lane.cur_F, lane.cur_anchor);
                                                    std::fflush(stderr);
                                    std::abort();
                                }
                                if (next_ext[j] < 0 || next_ext[j] > k) {
                                    std::fprintf(stderr,
                                        "TEST=T1.2 INV=7 round=%d layer=0 lane=%zu expected=[0..%d] actual=%d [next_ext]\n",
                                        step, b, k, next_ext[j]);
                                                    std::fflush(stderr);
                                    std::abort();
                                }
                            }

                            const bool done = hit_stop || (gen_after >= req.max_output_tokens) ||
                                              (lane.cur_F + k + 1 >= req.max_context);
                            if (done) {
                                lane.done   = true;
                                lane.finish = hit_stop ? FinishReason::StopToken
                                                       : FinishReason::OutputLimit;
                                active[b] = false;
                                if (dflash2 && rank == 0) {
                                    std::fprintf(stderr, "[D2-MB-LOOKUP] lane=%zu prompt=%zu enabled=%d hits=%llu rounds=%llu overridden_tokens=%llu ledger=%zu%s\n", b, req.prompt_tokens.size(),
                                                 d2_lookup[b].enabled() ? 1 : 0, static_cast<unsigned long long>(d2_lookup[b].hits()), static_cast<unsigned long long>(d2_lookup[b].rounds()),
                                                 static_cast<unsigned long long>(d2_lookup[b].overridden()), d2_lookup[b].ledger_size(), d2_lookup[b].trace_text().c_str());
                                    std::fprintf(stderr, "[D2-MB-EXT] lane=%zu prompt=%zu lanes=%zu cap=%d band=%d policy=%u:%u rounds=%ld extended=%ld extra_rows=%ld extra_accepted=%ld\n", b,
                                                 req.prompt_tokens.size(), N, d2_mb_ext_rows, backend.options().d2_mb_band_cols, d2_ext_cfg.min_match, d2_ext_cfg.max_extra,
                                                 lane.rounds, lane.ext_rounds, lane.ext_rows, lane.ext_accepted);
                                }
                            }
                        if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                            FILE* hf = std::fopen(hfile, "a");
                            if (hf) {
                                std::uint64_t h_st = 1469598103934665603ull;
                                h_st ^= static_cast<std::uint64_t>(lane.cur_F); h_st *= 1099511628211ull;
                                h_st ^= static_cast<std::uint64_t>(lane.cur_anchor); h_st *= 1099511628211ull;
                                h_st ^= static_cast<std::uint64_t>(lane.generated.size()); h_st *= 1099511628211ull;
                                h_st ^= static_cast<std::uint64_t>(next_ext[j]); h_st *= 1099511628211ull;
                                std::fprintf(hf, "round=%d point=B5_state lane=%zu hash=%016llx\n",
                                             step, b, (unsigned long long)h_st);
                                std::fclose(hf);
                            }
                        }
                        if (const char* gdir = getenv("STARLIGHT_MB_PHASEGATE")) if (allow_phase_dump) {
                            const std::uint64_t sha = mb_prompt_sha(lane.req->prompt_tokens);
                            std::vector<int> pl5;
                            pl5.push_back(lane.cur_F); pl5.push_back(lane.cur_anchor);
                            pl5.push_back(lane.cur_slot);
                            pl5.push_back(static_cast<int>(lane.generated.size()));
                            pl5.push_back(next_ext[j]);
                            pl5.push_back(active[b] ? 1 : 0);
                            mb_phase_dump(gdir, "B5", m0d_batch, step, static_cast<int>(b), sha, pl5);
                        }
                        st.text->kvarn_rewind_lane(static_cast<std::int32_t>(b), lane.cur_F, false);
                        st.text->kvarn_rewind_lane(static_cast<std::int32_t>(b), lane.cur_F, true);
                        if (kvarn_batched && getenv("STARLIGHT_MB_POOLTRACE") && rank == 0) {
                            const auto& mt = st.kvarn_lane_ws[b].mtp;
                            const auto& mx = st.kvarn_lane_ws[b].text[0];
                            std::printf("[POOL] r=%d lane=%zu cur_F=%-4d | mtp fr=%-4d (c=%d t=%d "
                                        "tp=%d) | txt0 fr=%-4d | ext=%d a=%d\n",
                                        step, b, lane.cur_F,
                                        mt.committed_pages * 64 + mt.tail_count,
                                        mt.committed_pages, mt.tail_count, mt.tile_page,
                                        mx.committed_pages * 64 + mx.tail_count,
                                        lanes[b].extents, acc_h[j]);
                        }
                        if (getenv("STARLIGHT_MB_RINGDBG") && rank == 0 && step >= 70) {
                            for (int tk = 0; tk < Tr; ++tk) {
                                char tg[48];
                                std::snprintf(tg, sizeof(tg), "mbgW-r%d-l%d-t%d", step, (int)b, tk);
                                dbg_dump_gdn_state(tg, st.decoder->linear_attention,
                                                   slt2_h[B + j] + tk, lane.cur_F, s, rank);
                            }
                        }
                        if (getenv("STARLIGHT_D21_DBG") && b == 0 && rank == 0 && step <= 2) {
                            for (int sl = 0; sl < 11; ++sl) {
                                char tg[32]; std::snprintf(tg, sizeof(tg), "mb-slot%d", sl);
                                dbg_dump_gdn_state(tg, st.decoder->linear_attention, sl,
                                                   lane.cur_F, s, rank);
                            }
                        }
                    }
                    sync_bar.arrive_and_wait();
                    if (rank == 0 && session_mode) {
                        session_round_sweep(live, sess_rows);
                    } else if (rank == 0) {
                        for (std::size_t b = 0; b < N; ++b) {
                            if (!active[b] || lanes[b].done) { continue; }
                            if (!lane_cancel(b)) { continue; }
                            lanes[b].done   = true;
                            lanes[b].finish = FinishReason::Cancelled;
                            active[b]       = false;
                        }
                        for (std::size_t b = 0; b < N; ++b) { report_lane(b); }
                    }
                    sync_bar.arrive_and_wait();
                    bool any_active = false;
                    for (std::size_t b = 0; b < N; ++b) any_active |= active[b];
                    if (read_lane.load(std::memory_order_acquire) >= 0) { any_active = true; }
                    if (!any_active) { should_stop.store(true); }
                    if (session_failed.load(std::memory_order_acquire)) { should_stop.store(true); }
                    if (dflash2) {
                        using D2Cfg = starlight::targets::qwen3_6_27b::detail::DFlash2Config;
                        const int d2_N = static_cast<int>(N);
                        {
                            auto* d2wh = st.model->runtime.dflash2
                                              ? &*st.model->runtime.dflash2 : nullptr;
                            if (d2wh == nullptr) {
                                throw std::logic_error(
                                    "FIX-D hook: model.dflash2 unbound at accept (2b-i drift)");
                            }
                            auto hook_scope = st.staging.scope();
                            const int hook_lo   = static_cast<int>(live.front());
                            const int hook_nw   = static_cast<int>(live.back()) - hook_lo + 1;
                            const int hook_cols = Tr * hook_nw;
                            auto hook_staging_profile = batch_staging_profile;
                            hook_staging_profile.hook_lanes = hook_nw;
                            hook_staging_profile.hook_columns = hook_cols;
                            const starlight::ops::detail::Q4DrafterBandScope d2_hook_band_scope;
                            Tensor d2h_fused = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2h_fused, hook_staging_profile);
                            const Tensor d2h_plane_all = d2_plane_view(Tr);
                            const Tensor d2h_plane = (hook_lo == 0 && hook_nw == d2_N)
                                                         ? d2h_plane_all
                                                         : Tensor(static_cast<std::byte*>(d2h_plane_all.data) + static_cast<std::size_t>(hook_lo) * static_cast<std::size_t>(d2h_plane_all.ne[0]) *
                                                                      static_cast<std::size_t>(Tr) * dtype_size(d2h_plane_all.dtype),
                                                                  d2h_plane_all.dtype, {d2h_plane_all.ne[0], Tr, hook_nw});
                            runtime::schedule::dflash2_fuse_features<
                                starlight::targets::qwen3_6_27b::detail::Variant>(
                                d2h_plane, d2wh->fc,
                                d2wh->enc_output_norm, d2h_fused, s);
                            Tensor d2h_cnt = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2h_cnt, hook_staging_profile);
                            Tensor d2h_pos = tp2_stage_tensor(st.staging, Tp2StageBuffer::d2h_pos, hook_staging_profile);
                            std::vector<int> hc(hook_nw, 0), hp(hook_cols, 0);
                            const std::vector<int> acc_now(acc_pin, acc_pin + B);
                            for (int j = 0; j < B; ++j) {
                                const std::size_t b = live[static_cast<std::size_t>(j)];
                                const std::size_t c = b - static_cast<std::size_t>(hook_lo);
                                const int Fr = static_cast<int>(
                                    lanes[b].cur_F) - (acc_now[j] + 1);
                                hc[c] = acc_now[j] + 1;
                                for (int t = 0; t < Tr; ++t) hp[c * Tr + t] = Fr + t;
                            }
                            CUDA_CHECK(cudaMemcpyAsync(d2h_cnt.data, hc.data(), hook_nw * 4,
                                                       cudaMemcpyHostToDevice, s));
                            CUDA_CHECK(cudaMemcpyAsync(d2h_pos.data, hp.data(),
                                                       hook_cols * 4,
                                                       cudaMemcpyHostToDevice, s));
                            std::array<DFlash2PoolView, D2Cfg::block_count> d2h_pools{};
                            for (int l = 0; l < D2Cfg::block_count; ++l) {
                                const auto lv = st.dflash2->local_layer(
                                                    static_cast<std::uint32_t>(l));
                                const bool hook_windowed = hook_lo != 0 || hook_nw != static_cast<int>(lv.lane_capacity);
                                d2h_pools[static_cast<std::size_t>(l)].k            = hook_windowed ? lv.k.slice(3, hook_lo, hook_nw) : lv.k;
                                d2h_pools[static_cast<std::size_t>(l)].v            = hook_windowed ? lv.v.slice(3, hook_lo, hook_nw) : lv.v;
                                d2h_pools[static_cast<std::size_t>(l)].capacity     = lv.capacity;
                                d2h_pools[static_cast<std::size_t>(l)].num_kv_heads = lv.num_kv_heads;
                                d2h_pools[static_cast<std::size_t>(l)].head_dim     = lv.head_dim;
                                d2h_pools[static_cast<std::size_t>(l)].lane_capacity = hook_windowed ? hook_nw : lv.lane_capacity;
                            }
                            dflash2_context_append(DFlash2ContextAppendInputs{
                                .weights        = *d2wh,
                                .fused          = d2h_fused,
                                .positions      = static_cast<const std::int32_t*>(d2h_pos.data),
                                .counts_device  = static_cast<const std::int32_t*>(d2h_cnt.data),
                                .pools          = d2h_pools.data(),
                                .committed_cols = hook_cols,
                                .lanes          = hook_nw,
                                .rank           = rank,
                                .staging        = st.staging,
                                .stream         = s });
                            CUDA_CHECK(cudaStreamSynchronize(s));
                        }
                        const bool d2_window_ok = Tr <= st.dflash2->pending_features.ne[1];
                        const int d2_lo_all = d2_window_ok ? static_cast<int>(live.front()) : 0;
                        const int d2_nw_all = d2_window_ok ? static_cast<int>(live.back()) - d2_lo_all + 1 : d2_N;
                        std::vector<std::pair<int, int>> d2_wins;
                        if (d2_window_ok && d2_any_stoch && d2_nw_all > 2) {
                            for (std::size_t i = 0; i < live.size();) {
                                const int lo = static_cast<int>(live[i]);
                                const bool pair_next = i + 1 < live.size() && static_cast<int>(live[i + 1]) == lo + 1;
                                d2_wins.emplace_back(lo, pair_next ? 2 : 1);
                                i += pair_next ? 2 : 1;
                            }
                        } else {
                            d2_wins.emplace_back(d2_lo_all, d2_nw_all);
                        }
                        const bool d2_multi_win = d2_wins.size() > 1;
                        if (d2_multi_win) {
                            DFlash2SelectResult d2_no_sel{};
                            for (std::size_t b = 0; b < N; ++b) { d2_take_lane_rows(lanes[b], b, d2_no_sel); }
                        }
                        for (std::size_t d2_wi = 0; d2_wi < d2_wins.size(); ++d2_wi) {
                        const int d2_lo = d2_wins[d2_wi].first;
                        const int d2_nw = d2_wins[d2_wi].second;
                        const bool d2_win_first = d2_wi == 0;
                        const bool d2_win_last  = d2_wi + 1 == d2_wins.size();
                        std::vector<int> c_anch(d2_nw), c_front(d2_nw),
                            c_pos(D2Cfg::block_size * d2_nw), c_lo(d2_nw), c_hi(d2_nw);
                        for (int c = 0; c < d2_nw; ++c) {
                            const int b = d2_lo + c;
                            LaneState& lane = lanes[static_cast<std::size_t>(b)];
                            c_anch[c]  = lane.cur_anchor;
                            c_front[c] = c * Tr;
                            c_hi[c] = lane.cur_F;
                            c_lo[c] = std::max(d2_pool_floor[static_cast<std::size_t>(b)],
                                               lane.cur_F - D2Cfg::sliding_window);
                            for (int j = 0; j < D2Cfg::block_size; ++j) {
                                c_pos[c * D2Cfg::block_size + j] = lane.cur_F + j;
                            }
                        }
                        DFlash2SelectResult d2r_sel;
                        if (d2_timing && d2_win_first) cudaEventRecord(d2cur[1], s);
                        if (st.dflash2->sink_written_once) {
                            for (std::size_t b = 0; b < N; ++b) { d2_lane_smp[b].pos_base = lanes[b].cur_F; }
                            run_dflash2_chain(st, backend, rank, s, *st.batched_chain_arena, d2_nw, Tr, k, lanes, c_anch, c_front, c_pos, c_lo, c_hi, false,
                                              d2r_sel, -1, d2_any_stoch ? d2_lane_smp.data() : nullptr, d2_lo);
                        }
                        d2_sel_lo = static_cast<std::size_t>(d2_lo);
                        d2_sel_n  = static_cast<std::size_t>(d2_nw);
                        for (std::size_t b = d2_multi_win ? static_cast<std::size_t>(d2_lo) : 0; b < (d2_multi_win ? static_cast<std::size_t>(d2_lo + d2_nw) : N); ++b) { d2_take_lane_rows(lanes[b], b, d2r_sel); }
                        d2_sel_lo = 0;
                        d2_sel_n  = N;
                        if (d2_timing && d2_win_last) {
                            cudaEventRecord(d2cur[2], s);
                            d2ev.push_back(d2cur);
                            d2cur = {{nullptr, nullptr, nullptr}};
                        }
                        if (rank == 0) {
                            for (int c = 0; c < d2_nw; ++c) {
                                LaneState& lane = lanes[static_cast<std::size_t>(d2_lo + c)];
                                lane.drafts.assign(k, 0);
                                const int cnt = std::min(
                                    k, d2r_sel.per_lane[static_cast<std::size_t>(c)]);
                                if (d2_timing) d2_draft_sum += cnt;
                                for (int i = 0; i < cnt; ++i) {
                                    lane.drafts[i] = d2r_sel.drafts[
                                        static_cast<std::size_t>(c) * k + i];
                                }
                                lane.extents = std::min(lane.extents, cnt);
                            }
                        }
                        }
                    } else {
                        {
                        std::vector<int> front_h(B), remain_h(B);
                        for (int j = 0; j < B; ++j) {
                            const std::size_t b = live[static_cast<std::size_t>(j)];
                            front_h[j]  = lanes[b].cur_F;
                            remain_h[j] = lanes[b].req->max_output_tokens - genb_h[static_cast<std::size_t>(j)];
                        }
                        up(mb_front, front_h); up(mb_remain, remain_h);
                        if (mb_vrope_delta.data != nullptr) {
                            std::vector<int> rope0_h(static_cast<std::size_t>(B), 0);
                            for (int j = 0; j < B; ++j) { rope0_h[static_cast<std::size_t>(j)] = lane_rope_delta(live[static_cast<std::size_t>(j)]); }
                            up(mb_rope0, rope0_h);
                        }
                        const int steps = std::max(1, k - 1);
                        Tensor v_alignids = Tensor(mb_alignids.data, DType::I32, {T, B});
                        Tensor v_arpos = Tensor(mb_arpos.data, DType::I32, {B, steps});
                        Tensor v_arrope = Tensor(mb_arrope.data, DType::I32, {B, steps});
                        Tensor v_arvalid = Tensor(mb_arvalid.data, DType::I32, {B, steps});
                        Tensor v_front = Tensor(mb_front.data, DType::I32, {B});
                        Tensor v_remain = Tensor(mb_remain.data, DType::I32, {B});
                        Tensor v_aligid = Tensor(mb_aligid.data, DType::BF16, {5120, T, B});
                        Tensor v_arh = Tensor(mb_arh.data, DType::BF16, {5120, B});
                        Tensor v_arnext = Tensor(mb_arnext.data, DType::BF16, {5120, B});
                        Tensor v_arh2 = Tensor(mb_arh2.data, DType::BF16, {5120, B});
                        Tensor v_prop = Tensor(mb_prop.data, DType::BF16, {n_prop_vocab, B});
                        Tensor v_d0 = Tensor(mb_d0.data, DType::I32, {B});
                        ops::mtp_prepare_next_round(
                            vids, v_anch, v_acc, v_front, v_remain, v_licc,
                            Tensor(mb_rope0.data, DType::I32, {B}),
                            v_alignids, v_ext, v_arpos, v_arrope, v_arvalid,
                            requests[0].max_context, s);
                        std::vector<int> vc_align_h(B);
                        int maxa = 0;
                        for (int j = 0; j < B; ++j) { vc_align_h[j] = F_h[j] + T; maxa = std::max(maxa, F_h[j] + T); }
                        up(mb_vcalign, vc_align_h);
                        st.text->set_kvarn_batch_host_positions(host_pos.data());
                        if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                            FILE* hf = std::fopen(hfile, "a");
                            if (hf) {
                                std::vector<std::uint16_t> col_in(static_cast<std::size_t>(5120) * T * B);
                                CUDA_CHECK(cudaMemcpyAsync(col_in.data(), v_vhid.data,
                                                      col_in.size() * 2, cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                for (int j = 0; j < B; ++j)
                                    for (int t = 0; t < T; ++t) {
                                        std::uint64_t h = 1469598103934665603ull;
                                        for (int i = 0; i < 5120; ++i) {
                                            h ^= col_in[(static_cast<std::size_t>(t) * B + j) * 5120 + i];
                                            h *= 1099511628211ull;
                                        }
                                        const std::size_t lb = live[static_cast<std::size_t>(j)];
                                        std::fprintf(hf,
                                                     "round=%d point=B2b_alignin lane=%zu t=%d hash=%016llx\n",
                                                     step, lb, t, (unsigned long long)h);
                                    }
                                std::fclose(hf);
                            }
                        }
                        Tensor vvh_aff;
                        if (ops::detail::mtp_input_affine_armed())
                            vvh_aff = st.staging.alloc(
                                DType::BF16, {5120, static_cast<std::int32_t>(T),
                                              static_cast<std::int32_t>(B)});
                        const Tensor& vvh_in =
                            ops::detail::mtp_input_affine_apply(v_vhid, vvh_aff, s);
                        st.text->mtp_forward_decode_batch(
                            v_alignids, vvh_in,
                            vpos, vrope, Tensor(mb_vcalign.data, DType::I32, {B}), v_kvr,
                            Envelope{static_cast<std::uint32_t>(maxa), static_cast<std::uint32_t>(maxa)},
                            v_aligid);
                        if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                            FILE* hf = std::fopen(hfile, "a");
                            if (hf) {
                                std::vector<std::uint16_t> col_out(static_cast<std::size_t>(5120) * T * B);
                                CUDA_CHECK(cudaMemcpyAsync(col_out.data(), v_aligid.data,
                                                      col_out.size() * 2, cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                for (int j = 0; j < B; ++j)
                                    for (int t = 0; t < T; ++t) {
                                        std::uint64_t h = 1469598103934665603ull;
                                        for (int i = 0; i < 5120; ++i) {
                                            h ^= col_out[(static_cast<std::size_t>(t) * B + j) * 5120 + i];
                                            h *= 1099511628211ull;
                                        }
                                        const std::size_t lb = live[static_cast<std::size_t>(j)];
                                        std::fprintf(hf,
                                                     "round=%d point=B2b_alignout lane=%zu t=%d hash=%016llx\n",
                                                     step, lb, t, (unsigned long long)h);
                                    }
                                std::fclose(hf);
                            }
                        }
                        ops::speculative_select_accepted_hidden(v_aligid, v_acc, v_arh, s);
                        mtp_head_fixed(v_arh, v_prop);
                        if (draft_probe_on) {
                            std::vector<int> pos0(static_cast<std::size_t>(B), 0);
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            CUDA_CHECK(cudaMemcpy(pos0.data(), mb_arpos.data, static_cast<std::size_t>(B) * 4u, cudaMemcpyDeviceToHost));
                            mtp_draft_probe("d0_hid", 0, v_arh, 5120, pos0, live);
                            mtp_draft_probe("d0_prop", 0, v_prop, n_prop_vocab, pos0, live);
                        }
                        backend.group().allreduce_argmax(rank, v_prop, v_d0,
                                                         st.dev_draft_vocab_ptr, s);
                        if (const char* hfile = getenv("STARLIGHT_MB_HASHPT")) if (rank == 0) {
                            FILE* hf = std::fopen(hfile, "a");
                            if (hf) {
                                std::vector<std::uint16_t> arh(static_cast<std::size_t>(5120) * B);
                                std::vector<std::uint16_t> prp(static_cast<std::size_t>(n_prop_vocab) * B);
                                CUDA_CHECK(cudaMemcpyAsync(arh.data(), v_arh.data, arh.size() * 2,
                                                      cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                CUDA_CHECK(cudaMemcpyAsync(prp.data(), v_prop.data, prp.size() * 2,
                                                      cudaMemcpyDeviceToHost, s));
                                CUDA_CHECK(cudaStreamSynchronize(s));
                                for (int j = 0; j < B; ++j) {
                                    std::uint64_t ha = 1469598103934665603ull;
                                    for (int i = 0; i < 5120; ++i) {
                                        ha ^= arh[static_cast<std::size_t>(i) * B + j];
                                        ha *= 1099511628211ull;
                                    }
                                    std::uint64_t hp = 1469598103934665603ull;
                                    for (int i = 0; i < n_prop_vocab; ++i) {
                                        hp ^= prp[static_cast<std::size_t>(i) * B + j];
                                        hp *= 1099511628211ull;
                                    }
                                    const std::size_t lb = live[static_cast<std::size_t>(j)];
                                    std::fprintf(hf,
                                                 "round=%d point=B3_draft lane=%zu arh=%016llx prop=%016llx\n",
                                                 step, lb, (unsigned long long)ha,
                                                 (unsigned long long)hp);
                                }
                                std::fclose(hf);
                            }
                        }
                        Tensor hid_cur = v_arh;
                        std::vector<Tensor> chain{v_d0};
                        std::vector<int> ph(B), rh(B), vh(B), win_h(B);
                        for (int sl = 0; sl + 1 < k; ++sl) {
                            if (rank == 0 && sl == 0) { starlight::vram_trace_phase("decode.steady.batched"); }
                            Tensor pos_c  = Tensor(mb_pos_c.data,  DType::I32, {B});
                            Tensor rope_c = Tensor(mb_rope_c.data, DType::I32, {B});
                            Tensor vc_c   = Tensor(mb_vc_c.data,   DType::I32, {B});
                            CUDA_CHECK(cudaMemcpyAsync(pos_c.data,
                                        static_cast<char*>(mb_arpos.data) + sl * B * 4, B * 4,
                                        cudaMemcpyDeviceToDevice, s));
                            CUDA_CHECK(cudaMemcpyAsync(rope_c.data,
                                        static_cast<char*>(mb_arrope.data) + sl * B * 4, B * 4,
                                        cudaMemcpyDeviceToDevice, s));
                            CUDA_CHECK(cudaMemcpyAsync(vc_c.data,
                                        static_cast<char*>(mb_arvalid.data) + sl * B * 4, B * 4,
                                        cudaMemcpyDeviceToDevice, s));
                            CUDA_CHECK(cudaMemcpyAsync(ph.data(), pos_c.data, B * 4, cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaMemcpyAsync(rh.data(), rope_c.data, B * 4, cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaMemcpyAsync(vh.data(), vc_c.data, B * 4, cudaMemcpyDeviceToHost, s));
                            CUDA_CHECK(cudaStreamSynchronize(s));
                            Tensor next_ids = Tensor(mb_arout[sl].data, DType::I32, {B});
                            int maxw2 = 0;
                            for (int j = 0; j < B; ++j) {
                                win_h[j] = vh[j] ? ph[j] + 1 : 0;
                                maxw2 = std::max(maxw2, win_h[j]);
                            }
                            up(pos_c, ph); up(rope_c, rh); up(vc_c, win_h);
                            if (maxw2 == 0) {
                                const std::vector<int> zeros(static_cast<std::size_t>(B), 0);
                                up(next_ids, zeros);
                                chain.push_back(next_ids);
                                continue;
                            }
                            Tensor hid_next = (sl % 2 == 0) ? v_arnext : v_arh2;
                            if (mtp_ar_pad_step) {
                                mtp_ar_forward_fixed(chain.back(), hid_cur, ph, rh, vc_c, v_kvr, maxw2, hid_next);
                            } else {
                            st.text->set_kvarn_batch_host_positions(ph.data());
                            Tensor hid_next3 = hid_next.view({5120, 1, B});
                            st.text->mtp_forward_decode_batch(
                                chain.back().view({1, B}), hid_cur.view({5120, 1, B}),
                                pos_c.view({1, B}), rope_c.view({1, B}), vc_c, v_kvr,
                                Envelope{static_cast<std::uint32_t>(maxw2),
                                         static_cast<std::uint32_t>(maxw2)},
                                hid_next3);
                            }
                            mtp_head_fixed(hid_next, v_prop);
                            mtp_draft_probe("ar_hid", sl + 1, hid_next, 5120, ph, live);
                            mtp_draft_probe("ar_prop", sl + 1, v_prop, n_prop_vocab, ph, live);
                            backend.group().allreduce_argmax(rank, v_prop, next_ids,
                                                             st.dev_draft_vocab_ptr, s);
                            chain.push_back(next_ids);
                            hid_cur = hid_next;
                        }
                        st.text->set_kvarn_batch_host_positions(nullptr);
                        std::vector<std::vector<int>> ch_h(chain.size(), std::vector<int>(B));
                        for (size_t ci = 0; ci < chain.size(); ++ci) {
                            CUDA_CHECK(cudaMemcpyAsync(ch_h[ci].data(), chain[ci].data, B * 4,
                                                       cudaMemcpyDeviceToHost, s));
                        }
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        if (rank == 0) {
                            for (int j = 0; j < B; ++j) {
                                LaneState& lane = lanes[live[j]];
                                lane.drafts.assign(k, 0);
                                for (size_t ci = 0; ci < chain.size() && static_cast<int>(ci) < k; ++ci)
                                    lane.drafts[ci] = ch_h[ci][j];
                            }
                        }
                    }
                    }
                    sync_bar.arrive_and_wait();
                    if (should_stop.load()) { break; }
                    continue;
                }

                std::vector<int> ids_h(B), cpos_h(B), rpos_h(B);
                for (int j = 0; j < B; ++j) {
                    const std::size_t b = live[static_cast<std::size_t>(j)];
                    ids_h[j]  = lanes[b].cur_anchor;
                    cpos_h[j] = lanes[b].cur_F + 1;
                    rpos_h[j] = cpos_h[j] + lane_rope_delta(live[static_cast<std::size_t>(j)]);
                    kvr_h[j] = static_cast<int>(live[j]);
                    slt_h[j] = static_cast<int>(live[j]);
                }
                CUDA_CHECK(cudaMemcpyAsync(ids_b.data,  ids_h.data(),  B * 4, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(cpos_b.data, cpos_h.data(), B * 4, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(rpos_b.data, rpos_h.data(), B * 4, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(kvr_b.data,  kvr_h.data(),  B * 4, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(slt_b.data,  slt_h.data(),  B * 4, cudaMemcpyHostToDevice, s));

                std::int32_t max_pos = 0;
                for (int j = 0; j < B; ++j) max_pos = std::max(max_pos, cpos_h[j]);
                Tensor ids_v = ids_b.slice(0, 0, B);
                Tensor cpos_v = cpos_b.slice(0, 0, B);
                Tensor rpos_v = rpos_b.slice(0, 0, B);
                Tensor kvr_v = kvr_b.slice(0, 0, B);
                Tensor slt_v = slt_b.slice(0, 0, B);
                Tensor hid_v = hid_b.slice(1, 0, B);
                Tensor logits_v = logits_b.slice(1, 0, B);

                st.text->set_kvarn_batch_host_positions(cpos_h.data());
                st.text->set_kvarn_batch_lane_ids(kvr_h.data());
                Tensor vc_v = vc_b.slice(0, 0, B);
                {
                    std::vector<int> vc_h(B);
                    for (int j = 0; j < B; ++j) { vc_h[j] = cpos_h[j] + 1; }
                    CUDA_CHECK(cudaMemcpyAsync(vc_b.data, vc_h.data(), static_cast<std::size_t>(B) * 4,
                                               cudaMemcpyHostToDevice, s));
                    st.text->set_kvarn_batch_valid_columns(&vc_v);
                    st.text->set_decode_step(step);
                }
                if (getenv("STARLIGHT_MB_SEQ_STEP") != nullptr) {
                    for (int j = 0; j < B; ++j) {
                        const std::size_t b = live[static_cast<std::size_t>(j)];
                        Tensor ids_1    = ids_b.slice(0, static_cast<std::int32_t>(j), 1);
                        Tensor cpos_1   = cpos_b.slice(0, static_cast<std::int32_t>(j), 1);
                        Tensor rpos_1   = rpos_b.slice(0, static_cast<std::int32_t>(j), 1);
                        Tensor kvr_1    = kvr_b.slice(0, static_cast<std::int32_t>(j), 1);
                        Tensor slt_1    = slt_b.slice(0, static_cast<std::int32_t>(j), 1);
                        Tensor hid_1    = hid_b.slice(1, static_cast<std::int32_t>(j), 1);
                        Tensor logits_1 = logits_b.slice(1, static_cast<std::int32_t>(j), 1);
                        st.text->set_kv_view(b == 0 ? st.kv_view
                                                    : st.lane_views[b - 1]);
                        st.text->ordinary_decode_batch(ids_1, cpos_1, rpos_1, kvr_1, slt_1,
                                                       Envelope{static_cast<std::uint32_t>(cpos_h[j] + 1),
                                                                static_cast<std::uint32_t>(cpos_h[j] + 1)},
                                                       hid_1, logits_1);
                        Tensor tok_1 = tok_b.slice(0, static_cast<std::int32_t>(j), 1);
                        backend.group().allreduce_argmax(rank, logits_1, tok_1, nullptr, s);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(tok_pinned, tok_b.data, static_cast<std::size_t>(B) * 4,
                                               cudaMemcpyDeviceToHost, s));
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    seq_step_done = true;
                }
                if (!seq_step_done) {
                st.text->ordinary_decode_batch(ids_v, cpos_v, rpos_v, kvr_v, slt_v,
                                               Envelope{static_cast<std::uint32_t>(max_pos + 1),
                                                        static_cast<std::uint32_t>(max_pos + 1)},
                                               hid_v, logits_v);
                Tensor tok_v = tok_b.slice(0, 0, B);
                if (getenv("STARLIGHT_MB_DBG") && rank == 0) {
                    std::fprintf(stderr, "[MB-STEP] step=%d B=%d cpos={%d,%d} anchor={%d,%d} "
                                         "kvr={%d,%d} slt={%d,%d}\n", step, B,
                                 cpos_h[0], B > 1 ? cpos_h[1] : -1,
                                 ids_h[0], B > 1 ? ids_h[1] : -1,
                                 kvr_h[0], B > 1 ? kvr_h[1] : -1,
                                 slt_h[0], B > 1 ? slt_h[1] : -1);
                }
                if (kvarn_batched && getenv("STARLIGHT_MB_DBG") && rank == 0 && step % 16 == 0) {
                    std::int32_t row_dump[2] = {-1, -1};
                    for (int j = 0; j < B && j < 2; ++j) {
                        const Tensor bt_all = st.decoder->text_kv.pool().block_tables();
                        CUDA_CHECK(cudaMemcpyAsync(&row_dump[j],
                            static_cast<const char*>(bt_all.data) +
                                static_cast<std::int64_t>(j) * 65 * sizeof(std::int32_t),
                            sizeof(std::int32_t), cudaMemcpyDeviceToHost, s));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    const auto& t0ws = st.kvarn_lane_ws[0].text[0];
                    const auto& t1ws = st.kvarn_lane_ws[std::min<std::size_t>(1, N - 1)].text[0];
                    std::fprintf(stderr, "[MB-MAP] step=%d row0entry={%d,%d} "
                                         "lane0ws tc=%d cp=%d tp=%d | lane1ws tc=%d cp=%d tp=%d\n",
                                 step, row_dump[0], row_dump[1],
                                 t0ws.tail_count, t0ws.committed_pages, t0ws.tile_page,
                                 t1ws.tail_count, t1ws.committed_pages, t1ws.tile_page);
                }
                backend.group().allreduce_argmax(rank, logits_v, tok_v, nullptr, s);
                CUDA_CHECK(cudaMemcpyAsync(tok_pinned, tok_v.data, static_cast<std::size_t>(B) * 4,
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));

                {
                    std::vector<int> s_rows_h(static_cast<std::size_t>(B));
                    int S = 0;
                    for (int j = 0; j < B; ++j) {
                        const std::size_t b = live[static_cast<std::size_t>(j)];
                        if (lanes[b].req->sampling.temperature > 0.0f) {
                            s_rows_h[static_cast<std::size_t>(S++)] = j;
                        }
                    }
                    if (S > 0) {
                        for (int i = 0; i < S; ++i) {
                            const int j = s_rows_h[static_cast<std::size_t>(i)];
                            backend.group().allgather_local_bf16(
                                rank,
                                static_cast<char*>(logits_v.data) +
                                    static_cast<std::int64_t>(j) * nv_l * 2,
                                static_cast<std::size_t>(nv_l),
                                static_cast<char*>(mb_sfull.data) +
                                    static_cast<std::int64_t>(i) * backend.world() * nv_l * 2,
                                static_cast<std::size_t>(backend.world() * nv_l));
                        }
                        std::vector<starlight::ops::SamplingConfig> scfg_h(
                            static_cast<std::size_t>(S));
                        std::vector<int> spos_h(static_cast<std::size_t>(S));
                        for (int i = 0; i < S; ++i) {
                            const int j = s_rows_h[static_cast<std::size_t>(i)];
                            scfg_h[static_cast<std::size_t>(i)] =
                                lane_cfgs_h[live[static_cast<std::size_t>(j)]];
                            spos_h[static_cast<std::size_t>(i)] = cpos_h[j];
                        }
                        CUDA_CHECK(cudaMemcpyAsync(mb_scfg.data, scfg_h.data(),
                                                   static_cast<std::size_t>(S) *
                                                       sizeof(starlight::ops::SamplingConfig),
                                                   cudaMemcpyHostToDevice, s));
                        CUDA_CHECK(cudaMemcpyAsync(mb_spos.data, spos_h.data(),
                                                   static_cast<std::size_t>(S) * 4,
                                                   cudaMemcpyHostToDevice, s));
                        Tensor s_logits = Tensor(mb_sfull.data, DType::BF16, {backend.world() * nv_l, S});
                        Tensor s_out    = Tensor(mb_sout.data, DType::I32, {S});
                        Tensor s_pos    = Tensor(mb_spos.data, DType::I32, {S});
                        starlight::ops::sample(
                            s_logits, s_out, static_cast<int>(s_logits.ne[0]),
                            reinterpret_cast<const starlight::ops::SamplingConfig*>(mb_scfg.data),
                            s_pos,
                            starlight::ops::kSamplePurposeDecode, st.work, s);
                        std::vector<int> sout_h(static_cast<std::size_t>(S));
                        CUDA_CHECK(cudaMemcpyAsync(sout_h.data(), mb_sout.data,
                                                   static_cast<std::size_t>(S) * 4,
                                                   cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        for (int i = 0; i < S; ++i) {
                            tok_pinned[s_rows_h[static_cast<std::size_t>(i)]] =
                                sout_h[static_cast<std::size_t>(i)];
                        }
                    }
                }

                }
                std::vector<std::size_t> still_live;
                std::vector<std::vector<int>> sess_rows;
                if (session_mode && rank == 0) { sess_rows.assign(static_cast<std::size_t>(B), std::vector<int>{}); }
                for (int j = 0; j < B && rank == 0; ++j) {
                    const std::size_t b = live[static_cast<std::size_t>(j)];
                    LaneState& lane = lanes[b];
                    const int next = tok_pinned[j];
                    lane.cur_anchor = next;
                    lane.cur_F      = cpos_h[j];
                    lane.history.push_back(next);
                    lane.generated.push_back(next);
                    local_generated[b] += 1;
                    const TpRequestConfig& req = *lane.req;
                    if (is_stop_token(req, next) ||
                        static_cast<int>(lane.generated.size()) >= req.max_output_tokens) {
                        lane.done = true;
                        lane.finish = is_stop_token(req, next) ? FinishReason::StopToken
                                                               : FinishReason::OutputLimit;
                        active[b] = false;
                    } else if (!session_mode && lane_cancel(b)) {
                        lane.done   = true;
                        lane.finish = FinishReason::Cancelled;
                        active[b]   = false;
                    } else {
                        still_live.push_back(b);
                    }
                    if (session_mode) { sess_rows[static_cast<std::size_t>(j)].push_back(next); }
                    if (rank == 0 && lane.cb && !session_mode) { lane.cb(&next, 1); }
                }
                if (rank == 0 && session_mode) {
                    session_round_sweep(live, sess_rows);
                } else if (rank == 0) {
                    for (std::size_t b = 0; b < N; ++b) { report_lane(b); }
                }
                bool any_active = false;
                for (std::size_t b = 0; b < N; ++b) any_active |= active[b];
                if (!any_active && !session_mode) { should_stop.store(true); }
                if (session_failed.load(std::memory_order_acquire)) { should_stop.store(true); }
                sync_bar.arrive_and_wait();
                if (should_stop.load()) { break; }
            }
            if (dflash2) {
                long d2mb_rounds = 0;
                for (std::size_t b = 0; b < N; ++b) { d2mb_rounds = std::max<long>(d2mb_rounds, static_cast<long>(lanes[b].rounds)); }
                std::fprintf(stderr,
                             "[D2-MB-ARENA] rank=%d rounds=%ld staging_r0=%zu staging_end=%zu staging_peak=%zu staging_cap=%zu work_r0=%zu work_end=%zu "
                             "chain_r0=%zu chain_end=%zu chain_peak=%zu chain_cap=%zu\n",
                             rank, d2mb_rounds, d2mb_arena_r0_staging, st.staging.used(), st.staging.peak_used(), st.staging.capacity(),
                             d2mb_arena_r0_work, st.work.used(), d2mb_arena_r0_chain,
                             st.batched_chain_arena ? st.batched_chain_arena->used() : static_cast<std::size_t>(0),
                             st.batched_chain_arena ? st.batched_chain_arena->peak_used() : static_cast<std::size_t>(0),
                             st.batched_chain_arena ? st.batched_chain_arena->capacity() : static_cast<std::size_t>(0));
            }
            if (d2_timing && !d2ev.empty()) {
                CUDA_CHECK(cudaStreamSynchronize(s));
                double round_ms = 0, chain_ms = 0; float dt = 0;
                for (auto& e : d2ev) {
                    cudaEventElapsedTime(&dt, e[0], e[2]); round_ms += dt;
                    cudaEventElapsedTime(&dt, e[1], e[2]); chain_ms += dt;
                }
                const int n = static_cast<int>(d2ev.size());
                std::printf("[D2TIMING] rank0 rounds=%d round=%.2f ms chain=%.2f ms (%.1f%%) rest=%.2f ms (%.1f%%) draft-depth=%.2f\n",
                            n, round_ms / n, chain_ms / n, 100.0 * chain_ms / round_ms,
                            (round_ms - chain_ms) / n, 100.0 * (1.0 - chain_ms / round_ms),
                            n ? (double)d2_draft_sum / n : 0.0);
                {
                    long acc = 0, rnds = 0;
                    for (std::size_t b = 0; b < N; ++b) { acc += lanes[b].accepted; rnds += lanes[b].rounds; }
                    std::printf("[D2TIMING] ACCEPT lanes=%zu rounds=%ld proposed=%ld accepted=%ld per-draft-rate=%.3f\n",
                                N, rnds, d2_draft_sum, acc, d2_draft_sum ? (double)acc / (double)d2_draft_sum : -1.0);
                }
                std::fflush(stdout);
                for (auto& e : d2ev) for (auto& ev : e) if (ev) cudaEventDestroy(ev);
            }
        } catch (...) {
            try { throw; } catch (const std::exception& e) {
                std::fprintf(stderr, "[MB-RANK0-ERR] %s\n", e.what());
            } catch (...) { std::fprintf(stderr, "[MB-RANK0-ERR] unknown\n"); }
            should_stop.store(true);
            throw;
        }
        if (rank == 0) {
            decode_seconds_host = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_decode_start).count();
            for (std::size_t b = 0; b < N; ++b) { report_lane(b); }
            if (session_failed.load(std::memory_order_acquire) && session_error) { std::rethrow_exception(session_error); }
            if (getenv("STARLIGHT_MB_LICDBG")) {
                long acc = 0, rnds = 0;
                for (std::size_t b = 0; b < N; ++b) {
                    acc += lanes[b].accepted; rnds += lanes[b].rounds;
                    if (lanes[b].rounds > 0) {
                        std::fprintf(stderr, "[MTP-ACC] lane=%zu accepted=%ld rounds=%ld mean_a=%.3f\n",
                                     b, lanes[b].accepted, lanes[b].rounds,
                                     static_cast<double>(lanes[b].accepted) / lanes[b].rounds);
                    }
                }
                std::fprintf(stderr, "[MTP-ACC] TOTAL accepted=%ld rounds=%ld per-draft-rate=%.3f\n",
                             acc, rnds, rnds ? static_cast<double>(acc) / rnds : -1.0);
                const std::string spans = mb_round_spans.lines();
                if (!spans.empty()) { std::fputs(spans.c_str(), stderr); }
            }
            if (std::getenv("STARLIGHT_HOST_GAP") != nullptr && mb_orders_n.load() > 0) {
                std::fprintf(stderr, "[HOSTGAP] orders=%ld next_order_wait=%.3fms/order verdict_wait=%.3fms/round\n", mb_orders_n.load(), mb_orders_wait_ms.load() / static_cast<double>(mb_orders_n.load()),
                             mb_verdict_n.load() ? mb_verdict_wait_ms.load() / static_cast<double>(mb_verdict_n.load()) : -1.0);
            }
        }
    };

    const int mb_world = backend.world();
    std::vector<std::exception_ptr> mb_err(static_cast<std::size_t>(mb_world));
    std::vector<std::thread> mb_threads;
    mb_threads.reserve(static_cast<std::size_t>(mb_world > 0 ? mb_world - 1 : 0));
    for (int r = 0; r + 1 < mb_world; ++r) {
        mb_threads.emplace_back([&, r] {
            try {
                worker(r, backend.rank(r), backend.ctx(r).stream);
            } catch (...) {
                mb_err[static_cast<std::size_t>(r)] = std::current_exception();
                should_stop.store(true);
            }
        });
    }
    const int mb_inline_rank = mb_world - 1;
    try {
        worker(mb_inline_rank, backend.rank(mb_inline_rank), backend.ctx(mb_inline_rank).stream);
    } catch (...) {
        try { throw; } catch (const std::exception& e) {
            std::fprintf(stderr, "[MB-RANK%d-ERR] %s\n", mb_inline_rank, e.what());
        } catch (...) { std::fprintf(stderr, "[MB-RANK%d-ERR] unknown\n", mb_inline_rank); }
        mb_err[static_cast<std::size_t>(mb_inline_rank)] = std::current_exception();
        should_stop.store(true);
    }
    for (auto& t : mb_threads) {
        if (t.joinable()) { t.join(); }
    }
    for (int r = 0; r < mb_world; ++r) {
        if (mb_err[static_cast<std::size_t>(r)]) { std::rethrow_exception(mb_err[static_cast<std::size_t>(r)]); }
    }

    int hits_pc = 0, demoted_pc = 0, restored_pc = 0;
    for (std::size_t i = 0; i < N; ++i) {
        if (!lanes[i].reported || hooks == nullptr || !hooks->lane_done) { fill_lane_stats(i, decode_seconds_host); }
        hits_pc += (lanes[i].prefix_restore_src > 0) ? 1 : 0;
        demoted_pc += lanes[i].prefix_demoted;
        restored_pc += lanes[i].prefix_tokens;
    }
    {
        starlight::runtime::tp2::PosAcceptHistogram pos_all_pc;
        for (std::size_t i = 0; i < N; ++i) pos_all_pc.merge(lanes[i].pos_hist);
        if (drafting && pos_all_pc.any() && getenv("STARLIGHT_T2_POSHIST") != nullptr)
            pos_all_pc.print("spine=batched", static_cast<int>(k));
    }
    std::printf("[MB-PC-STATS] hits=%d demoted=%d restored_tokens=%d\n", hits_pc, demoted_pc,
                restored_pc);
    std::fflush(stdout);
    return stats;
}

TpRunStats run_tp2_one_request(TpBackend& backend, const TpRequestConfig& req, TokenCallback token_cb, const CancellationView& cancellation, bool print_timing) {
    const std::vector<TpRequestConfig> requests{req};
    const std::vector<TokenCallback> callbacks{token_cb ? std::move(token_cb) : TokenCallback([](const int*, int) {})};
    return run_tp2_requests_batched(backend, requests, callbacks, cancellation, print_timing, nullptr, nullptr).at(0);
}


}
