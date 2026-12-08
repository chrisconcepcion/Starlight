#include "runtime/tp2/host_kv_parked.h"
#include "runtime/tp2/host_kv_layout.h"
#include "runtime/tp2/host_kv_mtp_ckpt.h"
#include "runtime/tp2/host_kv_step.h"

#include "tp2_backend.h"

#include <algorithm>

#include "core/host_kv_arena.h"

#include <cuda_runtime.h>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <cuda_fp16.h>

namespace starlight::runtime::tp2 {

namespace {

constexpr std::int32_t kKvarnG = 64;
constexpr std::int32_t kScaleFloats = 1152;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("host_kv_parked: ") + what + ": " +
                                 cudaGetErrorString(e));
    }
}

const char* kind_name(int kind) {
    using K = HostKVParkedSlotImage::ComponentKind;
    switch (kind) {
        case K::LinearConv: return "LinearConv";
        case K::LinearRecurrent: return "LinearRecurrent";
        case K::PagedCommittedK: return "PagedCommittedK";
        case K::PagedCommittedV: return "PagedCommittedV";
        case K::PagedCommittedScales: return "PagedCommittedScales";
        case K::KvarnTileK: return "KvarnTileK";
        case K::KvarnTileV: return "KvarnTileV";
        case K::PagedMtpCommittedK: return "PagedMtpCommittedK";
        case K::PagedMtpCommittedV: return "PagedMtpCommittedV";
        case K::PagedMtpCommittedScales: return "PagedMtpCommittedScales";
        case K::KvarnMtpTileK: return "KvarnMtpTileK";
        case K::KvarnMtpTileV: return "KvarnMtpTileV";
        case K::GdnCkptConv: return "GdnCkptConv";
        case K::GdnCkptRec: return "GdnCkptRec";
        case K::SnapTextK: return "SnapTextK";
        case K::SnapTextV: return "SnapTextV";
        case K::SnapArHidden: return "SnapArHidden";
        case K::SnapMtpK: return "SnapMtpK";
        case K::SnapMtpV: return "SnapMtpV";
        case K::MtpCkptK: return "MtpCkptK";
        case K::MtpCkptV: return "MtpCkptV";
        case K::MtpCkptKScale: return "MtpCkptKScale";
        case K::MtpCkptVScale: return "MtpCkptVScale";
        case K::MtpCkptKvarnScales: return "MtpCkptKvarnScales";
        case K::MtpCkptHid: return "MtpCkptHid";
        default: return "?";
    }
}

struct PagedLayerPlan {
    int k_kind, v_kind, s_kind;
    std::int32_t layer = 0;
    std::int32_t committed = 0;
    std::int32_t heads = 0;
    std::int32_t kb = 4, vb = 2;
    std::int64_t n_layers = 0;
    bool has_scales = false;
    bool s_fp8 = false;
    bool has_group_scales = false;
    std::size_t k_page_bytes = 0, v_page_bytes = 0, s_page_bytes = 0;
    std::size_t ks_page_bytes = 0, vs_page_bytes = 0;
    Tensor k_plane, v_plane, s_plane;
    Tensor ks_plane, vs_plane;
    const std::int32_t* host_bt = nullptr;

    [[nodiscard]] std::size_t k_bytes() const { return k_page_bytes * static_cast<std::size_t>(committed); }
    [[nodiscard]] std::size_t v_bytes() const { return v_page_bytes * static_cast<std::size_t>(committed); }
    [[nodiscard]] std::size_t s_bytes() const { return s_page_bytes * static_cast<std::size_t>(committed); }
    [[nodiscard]] std::size_t s_tile_bytes() const { return s_page_bytes / static_cast<std::size_t>(heads); }
    [[nodiscard]] std::size_t gs_bytes() const
    {
        return has_group_scales
                   ? (ks_page_bytes + vs_page_bytes) * static_cast<std::size_t>(committed)
                   : 0;
    }
    [[nodiscard]] std::size_t ks_bytes() const
    {
        return has_group_scales ? ks_page_bytes * static_cast<std::size_t>(committed) : 0;
    }
    [[nodiscard]] std::size_t component_count() const
    {
        return 2u + (has_scales ? 1u : 0u) + (has_group_scales ? 1u : 0u);
    }
};

void fill_page_bytes(PagedLayerPlan& p) {
    if (p.has_scales) {
        p.k_page_bytes = static_cast<std::size_t>(p.heads) * 2048u * static_cast<std::size_t>(p.kb);
        p.v_page_bytes = static_cast<std::size_t>(p.heads) * 2048u * static_cast<std::size_t>(p.vb);
        p.s_page_bytes = static_cast<std::size_t>(p.heads) *
            (p.s_fp8 ? 972u : static_cast<std::size_t>(kScaleFloats) * 2u);
    } else {
        if (p.k_plane.data == nullptr || p.v_plane.data == nullptr || p.k_plane.ne[3] == 0) {
            throw std::runtime_error("host_kv_parked: bf16 committed-page capture needs pool planes");
        }
        p.k_page_bytes = static_cast<std::size_t>(p.k_plane.bytes() / p.k_plane.ne[3]);
        p.v_page_bytes = static_cast<std::size_t>(p.v_plane.bytes() / p.v_plane.ne[3]);
        p.s_page_bytes = 0;
        if (p.has_group_scales) {
            if (p.ks_plane.data == nullptr || p.vs_plane.data == nullptr || p.ks_plane.ne[3] == 0) {
                throw std::runtime_error("host_kv_parked: group-scale capture needs the scale planes");
            }
            p.ks_page_bytes = static_cast<std::size_t>(p.ks_plane.bytes() / p.ks_plane.ne[3]);
            p.vs_page_bytes = static_cast<std::size_t>(p.vs_plane.bytes() / p.vs_plane.ne[3]);
        }
    }
}

void validate_paged_view(const PagedLayerPlan& p) {
    if (p.host_bt == nullptr) {
        throw std::runtime_error("host_kv_parked: paged capture needs a host block table");
    }
    if (p.k_plane.data == nullptr || p.v_plane.data == nullptr ||
        (p.has_scales && p.s_plane.data == nullptr)) {
        throw std::runtime_error("host_kv_parked: paged capture needs the pool planes");
    }
    if (p.has_group_scales && (p.ks_plane.data == nullptr || p.vs_plane.data == nullptr)) {
        throw std::runtime_error("host_kv_parked: group-scale capture needs the scale planes");
    }
}

void fill_plan_common(PagedLayerPlan& p, const PagedKVLayerView& view) {
    p.heads = view.num_kv_heads;
    p.kb = view.kvarn_k_bits > 0 ? view.kvarn_k_bits : 4;
    p.vb = view.kvarn_v_bits > 0 ? view.kvarn_v_bits : 2;
    p.has_scales = view.dtype == DType::KVARN_K4V2;
    p.n_layers = p.has_scales ? view.kvarn_scale_pages.ne[0] : 0;
    p.k_plane = view.k_pages;
    p.v_plane = view.v_pages;
    p.s_plane = p.has_scales ? view.kvarn_scale_pages : Tensor();
    p.s_fp8 = p.has_scales && view.kvarn_scale_pages.dtype == DType::U8;
    p.has_group_scales = !p.has_scales && view.k_scale_pages.data != nullptr &&
                         view.v_scale_pages.data != nullptr;
    p.ks_plane = p.has_group_scales ? view.k_scale_pages : Tensor();
    p.vs_plane = p.has_group_scales ? view.v_scale_pages : Tensor();
    p.host_bt = view.host_block_table;
    fill_page_bytes(p);
    validate_paged_view(p);
}

}

namespace {

const PagedKVCacheView& lane_kv_view(TpRankState& st, int lane) {
    if (lane < 0) { throw std::runtime_error("host_kv_parked: lane image of a negative lane"); }
    return lane == 0 ? st.kv_view : st.lane_views.at(static_cast<std::size_t>(lane - 1));
}

void lane_fixed_refs(const LaneCacheEntry& e, const MtpCkptSel& mc, std::vector<FixedRef>& out) {
    for (const auto& t : e.gdn_ckpt_conv) { out.push_back({HostKVParkedSlotImage::GdnCkptConv, t}); }
    for (const auto& t : e.gdn_ckpt_rec) { out.push_back({HostKVParkedSlotImage::GdnCkptRec, t}); }
    append_mtp_ckpt_refs(e, mc, out);
}

template <bool kToHost, typename Walk>
std::size_t lane_scale_run_copy(Walk&& walk, std::uint8_t* dev, std::size_t tile, std::size_t pitch, std::size_t count, cudaStream_t stream) {
    std::size_t pos = 0;
    cudaError_t err = cudaSuccess;
    const std::size_t covered = walk(tile * count, [&](std::byte* host, std::size_t n) {
        char* h = reinterpret_cast<char*>(host);
        host_kv_strided_span(pos, n, tile, pitch, [&](int kind, std::size_t src_off, std::size_t dst_rel, std::size_t bytes, std::size_t rows) {
            cudaError_t r = cudaSuccess;
            if (kind == 1) {
                r = kToHost ? cudaMemcpy2DAsync(h + dst_rel, tile, dev + src_off, pitch, tile, rows, cudaMemcpyDeviceToHost, stream)
                            : cudaMemcpy2DAsync(dev + src_off, pitch, h + dst_rel, tile, tile, rows, cudaMemcpyHostToDevice, stream);
            } else {
                r = kToHost ? cudaMemcpyAsync(h + dst_rel, dev + src_off, bytes, cudaMemcpyDeviceToHost, stream)
                            : cudaMemcpyAsync(dev + src_off, h + dst_rel, bytes, cudaMemcpyHostToDevice, stream);
            }
            if (err == cudaSuccess) { err = r; }
        });
        pos += n;
    });
    check_cuda(err, kToHost ? "lane scale tiles D2H" : "lane scale tiles H2D");
    return covered;
}

void lane_page_plans(TpRankState& st, int lane, std::int32_t pages, std::vector<PagedLayerPlan>& plans) {
    const PagedKVCacheView& view = lane_kv_view(st, lane);
    const std::uint32_t pool_layers = st.decoder->text_kv.layers();
    for (std::uint32_t l = 0; l < pool_layers; ++l) {
        const PagedKVLayerView lv = view.layer_view(l);
        PagedLayerPlan p;
        p.k_kind = HostKVParkedSlotImage::PagedCommittedK;
        p.v_kind = HostKVParkedSlotImage::PagedCommittedV;
        p.s_kind = HostKVParkedSlotImage::PagedCommittedScales;
        p.layer = static_cast<std::int32_t>(l);
        p.committed = pages;
        fill_plan_common(p, lv);
        plans.push_back(std::move(p));
    }
}

}

std::size_t capture_lane_image(TpRankState& st, HostKVArena& arena, cudaStream_t stream, std::uint64_t tag, int lane,
                               HostKVParkedSlotImage& out, bool require_drafter) {
    out = HostKVParkedSlotImage{};
    out.tag = tag;
    out.lane_image = true;
    if (lane < 0 || static_cast<std::size_t>(lane) >= st.lane_cache.size()) { return HostKVArena::npos; }
    const LaneCacheEntry& e = st.lane_cache[static_cast<std::size_t>(lane)];
    if (!e.cache_valid || !host_kv_lane_parkable(e.gdn_ckpt_valid, e.gdn_ckpt_token_count, e.cached_tokens.size(), 64)) { return HostKVArena::npos; }
    if (e.gdn_ckpt_conv.empty() || e.gdn_ckpt_rec.empty() || e.gdn_ckpt_conv.front().data == nullptr || e.gdn_ckpt_rec.front().data == nullptr) { return HostKVArena::npos; }
    const std::int64_t ckpt = e.gdn_ckpt_token_count;
    const std::int32_t pages = static_cast<std::int32_t>(ckpt / kKvarnG);
    if (lane_kv_view(st, lane).layer_view(0).dtype == DType::KVARN_K4V2 && !host_kv_lane_pages_committed(ckpt, e.cached_tokens.size())) { return HostKVArena::npos; }
    std::vector<PagedLayerPlan> plans;
    lane_page_plans(st, lane, pages, plans);
    const MtpCkptSel mc_cap = mtp_ckpt_sel_for_lane_image(e);
    if (!host_kv_lane_savable(require_drafter, mc_cap.present)) { return HostKVArena::npos; }
    std::vector<FixedRef> fixed;
    lane_fixed_refs(e, mc_cap, fixed);
    if (mc_cap.present) {
        out.mtp_ckpt_present     = true;
        out.mtp_ckpt_pages       = mc_cap.pages;
        out.mtp_ckpt_tokens      = e.mtp_ckpt_tokens;
        for (int t = 0; t < 4; ++t) { out.mtp_ckpt_pgbytes[t] = mc_cap.pgb[t]; }
        out.mtp_ckpt_kvarn_heads = mc_cap.kvarn_heads;
        out.mtp_ckpt_kvarn_chunk = mc_cap.kvarn_chunk;
        out.mtp_ckpt_hid_valid   = mc_cap.hid;
        out.mtp_ckpt_hid_tokens  = e.mtp_ckpt_hid_tokens;
        out.mtp_ckpt_seed_valid  = mc_cap.hid && e.mtp_ckpt_seed_valid;
    }

    out.ledger.assign(e.cached_tokens.begin(), e.cached_tokens.begin() + static_cast<std::ptrdiff_t>(ckpt));
    out.t0_token = -1;
    out.gdn_token_count = ckpt;
    out.committed_pages = pages;
    out.execution_frontier = static_cast<std::uint32_t>(ckpt);
    out.mapped_pages = 0;

    std::size_t total = 0;
    const auto add_meta = [&](int kind, std::size_t bytes, std::vector<int64_t> shape) {
        HostKVParkedSlotImage::Component c;
        c.kind = kind;
        c.offset = total;
        c.bytes = bytes;
        c.shape = std::move(shape);
        out.components.push_back(std::move(c));
        total += bytes;
    };
    std::size_t fixed_bytes = 0;
    for (const auto& f : fixed) {
        add_meta(f.kind, f.t.bytes(), {f.t.ne[0], f.t.ne[1], f.t.ne[2], f.t.ne[3]});
        fixed_bytes += f.t.bytes();
    }
    for (const auto& p : plans) {
        add_meta(p.k_kind, p.k_bytes(), {p.committed, p.heads, 2048, p.kb});
        add_meta(p.v_kind, p.v_bytes(), {p.committed, p.heads, 2048, p.vb});
        if (p.has_scales) {
            add_meta(p.s_kind, p.s_bytes(), {p.committed, p.heads, p.s_fp8 ? 972 : kScaleFloats, p.s_fp8 ? 1 : 2});
        }
        if (p.has_group_scales) {
            add_meta(HostKVParkedSlotImage::PagedCommittedScales, p.gs_bytes(), {p.committed, p.heads, 1, 2});
        }
    }
    out.bytes = total;
    out.paged_bytes = total - fixed_bytes;
    out.paged_plans = plans.size();
    out.pool_dtype = static_cast<int>(lane_kv_view(st, lane).layer_view(0).dtype);

    out.allocation = arena.allocate_pages(1, total, tag);
    if (!out.allocation.valid()) { out.allocation = arena.allocate_multi_pages(1, total, tag); }
    if (!out.allocation.valid()) { return HostKVArena::npos; }

    std::size_t done = 0;
    const auto d2h = [&](const HostKVParkedSlotImage::Component& c, std::size_t rel, const void* src, std::size_t bytes) {
        if (!host_kv_copy_in_component(rel, bytes, c.bytes)) {
            throw std::runtime_error(std::string("host_kv_parked: lane capture copy escapes its component (") + kind_name(c.kind) + " rel " + std::to_string(rel) + " + " +
                                     std::to_string(bytes) + " > " + std::to_string(c.bytes) + ")");
        }
        cudaError_t err = cudaSuccess;
        const char* sp = static_cast<const char*>(src);
        const std::size_t covered = arena.for_each_span(out.allocation, c.offset + rel, bytes, [&](void* dst, std::size_t n) {
            const cudaError_t r = cudaMemcpyAsync(dst, sp, n, cudaMemcpyDeviceToHost, stream);
            if (err == cudaSuccess) { err = r; }
            sp += n;
        });
        check_cuda(err, "lane capture D2H");
        if (covered != bytes) { throw std::runtime_error("host_kv_parked: lane capture copy runs past the image allocation"); }
        done += bytes;
    };
    struct AllocGuard {
        HostKVArena& arena;
        HostKVArena::HostKVPageRunAllocation allocation;
        ~AllocGuard() { if (allocation.valid()) { arena.free_pages(allocation); } }
    } alloc_guard{arena, out.allocation};
    try {
        std::size_t ci = 0;
        for (const auto& f : fixed) {
            d2h(out.components[ci], 0, f.t.data, f.t.bytes());
            ++ci;
        }
        for (const auto& p : plans) {
            host_kv_for_each_page_run(p.host_bt, p.committed, [&](const HostKvPageRun& r) {
                if (!host_kv_run_in_pool(r, p.k_plane.ne[3])) {
                    throw std::runtime_error("host_kv_parked: lane capture: physical page run out of range (layer " + std::to_string(p.layer) + " logical " + std::to_string(r.first) + " phys " +
                                             std::to_string(r.phys) + " pages " + std::to_string(r.count) + ")");
                }
                const std::size_t n = static_cast<std::size_t>(r.count);
                const std::size_t phys = static_cast<std::size_t>(r.phys);
                d2h(out.components[ci], host_kv_page_rel(p.k_page_bytes, r.first), static_cast<const std::uint8_t*>(p.k_plane.data) + phys * p.k_page_bytes, n * p.k_page_bytes);
                d2h(out.components[ci + 1], host_kv_page_rel(p.v_page_bytes, r.first), static_cast<const std::uint8_t*>(p.v_plane.data) + phys * p.v_page_bytes, n * p.v_page_bytes);
                if (p.has_scales) {
                    const HostKVParkedSlotImage::Component& sc = out.components[ci + 2];
                    const std::size_t tile = p.s_tile_bytes(), elem = p.s_fp8 ? 1u : 2u, stride = p.s_fp8 ? 972u : static_cast<std::size_t>(kScaleFloats);
                    const std::size_t pitch = host_kv_scale_tile_pitch(elem, stride, p.n_layers, p.heads);
                    for (std::int32_t h = 0; h < p.heads; ++h) {
                        const std::size_t rel = host_kv_lane_scale_tile_rel(tile, p.committed, r.first, h);
                        if (!host_kv_copy_in_component(rel, n * tile, sc.bytes)) {
                            throw std::runtime_error("host_kv_parked: lane capture scale copy escapes its component (layer " + std::to_string(p.layer) + " head " + std::to_string(h) + ")");
                        }
                        std::uint8_t* dev = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(p.s_plane.data)) + host_kv_scale_tile_src(elem, stride, p.n_layers, p.heads, p.layer, h, r.phys);
                        const std::size_t covered = lane_scale_run_copy<true>([&](std::size_t bytes, auto&& f) { return arena.for_each_span(out.allocation, sc.offset + rel, bytes, f); }, dev, tile, pitch, n, stream);
                        if (covered != n * tile) { throw std::runtime_error("host_kv_parked: lane capture scale copy runs past the image allocation"); }
                        done += n * tile;
                    }
                }
                if (p.has_group_scales) {
                    d2h(out.components[ci + 2], host_kv_group_k_rel(p.ks_page_bytes, r.first), static_cast<const std::uint8_t*>(p.ks_plane.data) + phys * p.ks_page_bytes, n * p.ks_page_bytes);
                    d2h(out.components[ci + 2], host_kv_group_v_rel(p.ks_page_bytes, p.vs_page_bytes, p.committed, r.first), static_cast<const std::uint8_t*>(p.vs_plane.data) + phys * p.vs_page_bytes,
                        n * p.vs_page_bytes);
                }
            });
            ci += p.component_count();
        }
        check_cuda(cudaStreamSynchronize(stream), "lane capture sync");
        if (done != total) { throw std::runtime_error("host_kv_parked: lane capture byte count drift"); }
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        out.allocation = HostKVArena::HostKVPageRunAllocation{};
        throw;
    }
    try {
        out.d2_carry = e.d2_window_carry;
    } catch (const std::bad_alloc&) {
        out.d2_carry.clear();
    }
    alloc_guard.allocation = HostKVArena::HostKVPageRunAllocation{};
    return out.allocation.runs.front().offset;
}

void restore_lane_image(TpRankState& st, HostKVArena& arena, cudaStream_t stream, int lane, HostKVParkedSlotImage& image) {
    if (!image.valid() || !image.lane_image) { throw std::runtime_error("host_kv_parked: lane restore of an image that is not a saved lane"); }
    if (lane < 0 || static_cast<std::size_t>(lane) >= st.lane_cache.size()) { throw std::runtime_error("host_kv_parked: lane restore into a lane that does not exist"); }
    LaneCacheEntry& e = st.lane_cache[static_cast<std::size_t>(lane)];

    const MtpCkptSel mc_res = mtp_ckpt_sel_from_image(image);
    if (mc_res.present) {
        e.mtp_ckpt_valid      = false;
        e.mtp_ckpt_hid_valid  = false;
        e.mtp_ckpt_seed_valid = false;
        ensure_mtp_park_buffers(e, mc_res.pages, mc_res.pgb);
        if (mc_res.kvarn_heads > 0 && mc_res.kvarn_chunk > 0) {
            ensure_mtp_park_kvarn_scales(e, mc_res.pages, mc_res.kvarn_heads, mc_res.kvarn_chunk);
        }
        if (mc_res.hid) { ensure_mtp_ckpt_hid(e); }
    }
    std::vector<FixedRef> fixed;
    lane_fixed_refs(e, mc_res, fixed);
    std::vector<PagedLayerPlan> plans;
    lane_page_plans(st, lane, image.committed_pages, plans);
    const std::size_t expected = fixed.size() + std::accumulate(plans.begin(), plans.end(), std::size_t{0}, [](std::size_t acc, const PagedLayerPlan& p) { return acc + p.component_count(); });
    if (image.components.size() != expected) {
        throw std::runtime_error("host_kv_parked: lane restore component count " + std::to_string(image.components.size()) + " != expected " + std::to_string(expected));
    }
    for (std::size_t i = 0; i < fixed.size(); ++i) {
        const auto& c = image.components[i];
        if (c.kind != fixed[i].kind || c.bytes != fixed[i].t.bytes() || fixed[i].t.data == nullptr) {
            throw std::runtime_error(std::string("host_kv_parked: lane restore geometry drift at #") + std::to_string(i) + " (" + kind_name(fixed[i].kind) + ")");
        }
    }
    {
        std::size_t base = fixed.size();
        for (const auto& p : plans) {
            const bool ok = image.components[base].kind == p.k_kind && image.components[base].bytes == p.k_bytes() && image.components[base + 1].kind == p.v_kind &&
                            image.components[base + 1].bytes == p.v_bytes() &&
                            (!p.has_scales || (image.components[base + 2].kind == p.s_kind && image.components[base + 2].bytes == p.s_bytes())) &&
                            (!p.has_group_scales || (image.components[base + 2].kind == HostKVParkedSlotImage::PagedCommittedScales && image.components[base + 2].bytes == p.gs_bytes()));
            if (!ok) { throw std::runtime_error("host_kv_parked: lane restore geometry drift at paged layer " + std::to_string(p.layer)); }
            base += p.component_count();
        }
    }
    e.cache_valid = false;
    e.gdn_ckpt_valid = false;
    e.cached_tokens.clear();
    e.kvarn_prefix_snap.valid = false;
    e.mtp_ckpt_valid = false;
    e.mtp_ckpt_hid_valid = false;
    e.mtp_ckpt_seed_valid = false;

    arena.touch_allocation(image.allocation);
    arena.pin_allocation(image.allocation);
    struct PinGuard {
        HostKVArena& arena;
        const HostKVArena::HostKVPageRunAllocation& allocation;
        ~PinGuard() { arena.unpin_allocation(allocation); }
    } pin_guard{arena, image.allocation};
    std::size_t done = 0;
    const auto h2d = [&](const HostKVParkedSlotImage::Component& c, std::size_t rel, void* dst, std::size_t bytes) {
        if (!host_kv_copy_in_component(rel, bytes, c.bytes)) {
            throw std::runtime_error(std::string("host_kv_parked: lane restore copy escapes its component (") + kind_name(c.kind) + " rel " + std::to_string(rel) + " + " +
                                     std::to_string(bytes) + " > " + std::to_string(c.bytes) + ")");
        }
        cudaError_t err = cudaSuccess;
        char* d = static_cast<char*>(dst);
        const std::size_t covered = arena.for_each_span(image.allocation, c.offset + rel, bytes, [&](const void* src, std::size_t n) {
            const cudaError_t r = cudaMemcpyAsync(d, src, n, cudaMemcpyHostToDevice, stream);
            if (err == cudaSuccess) { err = r; }
            d += n;
        });
        check_cuda(err, "lane restore H2D");
        if (covered != bytes) { throw std::runtime_error("host_kv_parked: lane restore copy runs past the image allocation"); }
        done += bytes;
    };
    try {
        std::size_t ci = 0;
        for (const auto& f : fixed) {
            h2d(image.components[ci], 0, f.t.data, f.t.bytes());
            ++ci;
        }
        for (const auto& p : plans) {
            host_kv_for_each_page_run(p.host_bt, p.committed, [&](const HostKvPageRun& r) {
                if (!host_kv_run_in_pool(r, p.k_plane.ne[3])) {
                    throw std::runtime_error("host_kv_parked: lane restore: physical page run out of range (layer " + std::to_string(p.layer) + " logical " + std::to_string(r.first) + " phys " +
                                             std::to_string(r.phys) + " pages " + std::to_string(r.count) + ")");
                }
                const std::size_t n = static_cast<std::size_t>(r.count);
                const std::size_t phys = static_cast<std::size_t>(r.phys);
                h2d(image.components[ci], host_kv_page_rel(p.k_page_bytes, r.first), static_cast<std::uint8_t*>(p.k_plane.data) + phys * p.k_page_bytes, n * p.k_page_bytes);
                h2d(image.components[ci + 1], host_kv_page_rel(p.v_page_bytes, r.first), static_cast<std::uint8_t*>(p.v_plane.data) + phys * p.v_page_bytes, n * p.v_page_bytes);
                if (p.has_scales) {
                    const HostKVParkedSlotImage::Component& sc = image.components[ci + 2];
                    const std::size_t tile = p.s_tile_bytes(), elem = p.s_fp8 ? 1u : 2u, stride = p.s_fp8 ? 972u : static_cast<std::size_t>(kScaleFloats);
                    const std::size_t pitch = host_kv_scale_tile_pitch(elem, stride, p.n_layers, p.heads);
                    for (std::int32_t h = 0; h < p.heads; ++h) {
                        const std::size_t rel = host_kv_lane_scale_tile_rel(tile, p.committed, r.first, h);
                        if (!host_kv_copy_in_component(rel, n * tile, sc.bytes)) {
                            throw std::runtime_error("host_kv_parked: lane restore scale copy escapes its component (layer " + std::to_string(p.layer) + " head " + std::to_string(h) + ")");
                        }
                        std::uint8_t* dev = static_cast<std::uint8_t*>(p.s_plane.data) + host_kv_scale_tile_src(elem, stride, p.n_layers, p.heads, p.layer, h, r.phys);
                        const std::size_t covered = lane_scale_run_copy<false>([&](std::size_t bytes, auto&& f) { return arena.for_each_span(image.allocation, sc.offset + rel, bytes, f); }, dev, tile, pitch, n, stream);
                        if (covered != n * tile) { throw std::runtime_error("host_kv_parked: lane restore scale copy runs past the image allocation"); }
                        done += n * tile;
                    }
                }
                if (p.has_group_scales) {
                    h2d(image.components[ci + 2], host_kv_group_k_rel(p.ks_page_bytes, r.first), static_cast<std::uint8_t*>(p.ks_plane.data) + phys * p.ks_page_bytes, n * p.ks_page_bytes);
                    h2d(image.components[ci + 2], host_kv_group_v_rel(p.ks_page_bytes, p.vs_page_bytes, p.committed, r.first), static_cast<std::uint8_t*>(p.vs_plane.data) + phys * p.vs_page_bytes,
                        n * p.vs_page_bytes);
                }
            });
            ci += p.component_count();
        }
        check_cuda(cudaStreamSynchronize(stream), "lane restore sync");
    } catch (...) {
        (void)cudaStreamSynchronize(stream);
        throw;
    }
    if (done != image.bytes) { throw std::runtime_error("host_kv_parked: lane restore byte count drift"); }

    e.cached_tokens = image.ledger;
    e.cached_t0_token = -1;
    e.gdn_ckpt_token_count = image.gdn_token_count;
    e.gdn_ckpt_valid = image.gdn_token_count > 0;
    if (mc_res.present) {
        e.mtp_ckpt_pages      = image.mtp_ckpt_pages;
        e.mtp_ckpt_tokens     = image.mtp_ckpt_tokens;
        e.mtp_ckpt_hid_tokens = image.mtp_ckpt_hid_tokens;
        e.mtp_ckpt_hid_valid  = image.mtp_ckpt_hid_valid;
        e.mtp_ckpt_seed_valid = image.mtp_ckpt_seed_valid;
        e.mtp_ckpt_valid      = true;
    }
    try {
        host_kv_restore_carry(image.d2_carry, e.d2_window_carry);
    } catch (const std::bad_alloc&) {
        e.d2_window_carry.clear();
    }
    e.cache_valid = true;
    e.last_used = lane_use_tick();
}

}
