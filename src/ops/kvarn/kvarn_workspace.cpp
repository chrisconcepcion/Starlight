#include "starlight/ops/kvarn_workspace.h"
#include "ops/kvarn/kvarn_workspace_launch.h"

#include "core/device.h"
#include "core/dtype.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::ops {
namespace {

constexpr std::int32_t kD = 256;
constexpr std::int32_t kG = 64;

void require_kv_input(const Tensor& k, const Tensor& v, const Tensor& positions, const char* op) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": k/v must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32");
    }
    if (!k.is_contiguous() || !v.is_contiguous() || !positions.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": k/v/positions must be contiguous");
    }
    if (k.data == nullptr || v.data == nullptr || positions.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": k/v/positions data must be non-null");
    }
    const std::int32_t heads  = k.ne[1];
    const std::int32_t tokens = k.ne[2];
    if (k.ne[0] != kD || v.ne[0] != kD || v.ne[1] != heads || v.ne[2] != tokens) {
        throw std::invalid_argument(std::string(op) + ": k/v must be [256, heads, T]");
    }
    if (positions.ne[0] != tokens || tokens <= 0) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32 [T]");
    }
    if (heads != 2 && heads != 4) {
        throw std::invalid_argument(std::string(op) + ": unsupported KV head count");
    }
}

std::int32_t physical_page_id(const PagedKVLayerView& cache, std::int32_t logical_page,
                              cudaStream_t stream) {
    if (logical_page < 0 || logical_page >= cache.block_table.ne[0]) {
        throw std::invalid_argument("gqa_kvarn_commit: logical page out of block table");
    }
    if (cache.host_block_table != nullptr) {
        const std::int32_t id = cache.host_block_table[logical_page];
        static const bool commit_trace = std::getenv("STARLIGHT_KVARN_COMMIT_TRACE") != nullptr;
        if (commit_trace) {
            std::int32_t dev_id = -2;
            const char* dsrc = static_cast<const char*>(cache.block_table.data) +
                               static_cast<std::size_t>(logical_page) * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(&dev_id, dsrc, sizeof(dev_id),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (dev_id != id) {
                std::fprintf(stderr,
                             "[COMMIT-MIRROR] MISMATCH logical=%d mirror=%d table=%d "
                             "mirror_ptr=%p table_ptr=%p pool_pages=%d\n",
                             logical_page, id, dev_id,
                             (const void*)cache.host_block_table, cache.block_table.data,
                             cache.k_pages.ne[3]);
                std::fflush(stderr);
            }
        }
        if (id < 0 || id >= cache.k_pages.ne[3]) {
            std::string row_head;
            for (int i = 0; i < 5; ++i) {
                row_head += " " + std::to_string(cache.host_block_table[i]);
            }
            throw std::invalid_argument("gqa_kvarn_commit: physical page id is invalid "
                                        "(logical_page=" + std::to_string(logical_page) +
                                        ", id=" + std::to_string(id) +
                                        ", pool_pages=" + std::to_string(cache.k_pages.ne[3]) +
                                        ", block_table_rows=" + std::to_string(cache.block_table.ne[0]) +
                                        ", mirror=" +
                                        std::to_string(reinterpret_cast<std::uintptr_t>(
                                            cache.host_block_table)) +
                                        ", row0-4=[" + row_head + " ]) " +
                                        cache.kvarn_commit_debug(logical_page));
        }
        return id;
    }
    std::int32_t id = -1;
    const char* src = static_cast<const char*>(cache.block_table.data) +
                      static_cast<std::size_t>(logical_page) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(&id, src, sizeof(id), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (id < 0 || id >= cache.k_pages.ne[3]) {
        throw std::invalid_argument("gqa_kvarn_commit: physical page id is invalid");
    }
    return id;
}

bool mb_dbg() { static const bool v = getenv("STARLIGHT_MB_DBG") != nullptr; return v; }

}

void kvarn_bind_sequence_workspace(KvarnSequenceWorkspace& ws, WorkspaceArena& arena,
                                   std::int32_t n_text_layers, std::int32_t kv_heads,
                                   bool with_mtp) {
    if (n_text_layers < 0 || kv_heads <= 0) {
        throw std::invalid_argument("kvarn workspace geometry is invalid");
    }
    ws.text.clear();
    ws.text.resize(static_cast<std::size_t>(n_text_layers));
    for (auto& layer : ws.text) {
        layer.k_tile     = arena.alloc(DType::BF16, {kG, kD, kv_heads});
        layer.v_tile     = arena.alloc(DType::BF16, {kD, kG, kv_heads});
        layer.kv_heads   = kv_heads;
        layer.tail_count      = 0;
        layer.tile_page       = -1;
        layer.committed_pages = 0;
        layer.is_mtp          = false;
    }
    for (auto& layer : ws.text) {
        if (layer.k_tile.data != nullptr) {
            CUDA_CHECK(cudaMemset(layer.k_tile.data, 0, layer.k_tile.bytes()));
            CUDA_CHECK(cudaMemset(layer.v_tile.data, 0, layer.v_tile.bytes()));
        }
    }
    ws.has_mtp = with_mtp;
    if (with_mtp) {
        ws.mtp.k_tile           = arena.alloc(DType::BF16, {kG, kD, kv_heads});
        ws.mtp.v_tile           = arena.alloc(DType::BF16, {kD, kG, kv_heads});
        CUDA_CHECK(cudaMemset(ws.mtp.k_tile.data, 0, ws.mtp.k_tile.bytes()));
        CUDA_CHECK(cudaMemset(ws.mtp.v_tile.data, 0, ws.mtp.v_tile.bytes()));
        ws.mtp.kv_heads         = kv_heads;
        ws.mtp.tail_count       = 0;
        ws.mtp.tile_page        = -1;
        ws.mtp.committed_pages  = 0;
        ws.mtp.is_mtp           = true;
    }
    ws.q_k_scratch   = arena.alloc(DType::U8, {2048 * 8});
    ws.q_v_scratch   = arena.alloc(DType::U8, {2048 * 8});
    ws.scale_scratch = arena.alloc(DType::FP32, {kKvarnHeadsMax * kKvarnScalesPerTile});
    CUDA_CHECK(cudaMemset(ws.scale_scratch.data, 0, ws.scale_scratch.bytes()));
    ws.has_staged    = false;
    ws.staged_pages  = 0;
    ws.staged_text.clear();
    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr) {
        for (std::int32_t l = 0; l < n_text_layers && l < 3; ++l) {
            std::fprintf(stderr, "[TILEPTR-SS] text L%d k=%p v=%p\n", l,
                         (void*)ws.text[static_cast<std::size_t>(l)].k_tile.data,
                         (void*)ws.text[static_cast<std::size_t>(l)].v_tile.data);
        }
        if (with_mtp) {
            std::fprintf(stderr, "[TILEPTR-SS] mtp k=%p v=%p\n",
                         (void*)ws.mtp.k_tile.data, (void*)ws.mtp.v_tile.data);
        }
    }
}

std::int32_t kvarn_bind_batched_workspace(KvarnSequenceWorkspace* ws, WorkspaceArena& arena,
                                          std::int32_t n_text_layers, std::int32_t kv_heads,
                                          std::int32_t batch, bool with_mtp) {
    if (ws == nullptr || batch < 1 || n_text_layers < 0 || kv_heads <= 0) {
        throw std::invalid_argument("kvarn batched workspace geometry is invalid");
    }
    const std::int32_t elems = kG * kD * kv_heads;
    Tensor shared_k_scratch   = arena.alloc(DType::U8, {2048 * 8});
    Tensor shared_v_scratch   = arena.alloc(DType::U8, {2048 * 8});
    Tensor shared_scale_scratch = arena.alloc(DType::FP32, {kKvarnHeadsMax * kKvarnScalesPerTile});
    CUDA_CHECK(cudaMemset(shared_scale_scratch.data, 0, shared_scale_scratch.bytes()));
    for (std::int32_t b = 0; b < batch; ++b) {
        KvarnSequenceWorkspace& w = ws[b];
        w.text.clear();
        w.text.resize(static_cast<std::size_t>(n_text_layers));
        w.q_k_scratch     = shared_k_scratch;
        w.q_v_scratch     = shared_v_scratch;
        w.scale_scratch   = shared_scale_scratch;
        w.has_staged      = false;
        w.staged_pages    = 0;
        w.staged_text.clear();
        w.has_mtp         = with_mtp;
    }
    for (std::int32_t l = 0; l < n_text_layers; ++l) {
        Tensor k_batch = arena.alloc(DType::BF16, {kG, kD, kv_heads, batch});
        Tensor v_batch = arena.alloc(DType::BF16, {kD, kG, kv_heads, batch});
        for (std::int32_t b = 0; b < batch; ++b) {
            KvarnLayerWorkspace& layer = ws[b].text[static_cast<std::size_t>(l)];
            layer.k_tile = Tensor(static_cast<char*>(k_batch.data) + std::size_t(b) * elems * 2,
                                  DType::BF16, {kG, kD, kv_heads});
            layer.v_tile = Tensor(static_cast<char*>(v_batch.data) + std::size_t(b) * elems * 2,
                                  DType::BF16, {kD, kG, kv_heads});
            layer.kv_heads          = kv_heads;
            layer.tail_count        = 0;
            layer.tile_page         = -1;
            layer.committed_pages   = 0;
            layer.is_mtp            = false;
        }
    }
    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr) {
        for (std::int32_t l = 0; l < n_text_layers && l < 3; ++l) {
            std::fprintf(stderr, "[TILEPTR] text L%d k=%p v=%p\n", l,
                         (void*)ws[0].text[static_cast<std::size_t>(l)].k_tile.data,
                         (void*)ws[0].text[static_cast<std::size_t>(l)].v_tile.data);
        }
    }
    if (with_mtp) {
        Tensor mk_batch = arena.alloc(DType::BF16, {kG, kD, kv_heads, batch});
        Tensor mv_batch = arena.alloc(DType::BF16, {kD, kG, kv_heads, batch});
        if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr) {
            std::fprintf(stderr, "[TILEPTR] mtp k=%p v=%p\n",
                         (void*)ws[0].mtp.k_tile.data, (void*)ws[0].mtp.v_tile.data);
        }
        for (std::int32_t b = 0; b < batch; ++b) {
            KvarnLayerWorkspace& m = ws[b].mtp;
            m.k_tile = Tensor(static_cast<char*>(mk_batch.data) + std::size_t(b) * elems * 2,
                              DType::BF16, {kG, kD, kv_heads});
            m.v_tile = Tensor(static_cast<char*>(mv_batch.data) + std::size_t(b) * elems * 2,
                              DType::BF16, {kD, kG, kv_heads});
            m.kv_heads        = kv_heads;
            m.tail_count      = 0;
            m.tile_page       = -1;
            m.committed_pages = 0;
            m.is_mtp          = true;
        }
    }
    return elems;
}

void gqa_kv_append_kvarn_batched(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 KvarnSequenceWorkspace* ws, std::int32_t batch,
                                 PagedKVBatchLayerView cache, std::int32_t layer_index,
                                 std::int32_t* lane_packed_pages_dev, cudaStream_t stream,
                                 const std::int32_t* host_positions, const std::int32_t* lane_ids,
                                 std::int32_t append_width) {
    if (ws == nullptr || batch < 1) {
        throw std::invalid_argument("gqa_kv_append_kvarn_batched: invalid lanes");
    }
    if (k.ne[3] != batch || v.ne[3] != batch || positions.ne[1] != batch) {
        throw std::invalid_argument("gqa_kv_append_kvarn_batched: batch extent mismatch");
    }
    const std::int32_t width = k.ne[2];
    const std::int32_t app_w = (append_width > 0 && append_width < width) ? append_width : width;
    const std::int64_t table_stride = cache.block_tables.ne[0];
    int max_lane = 0;
    if (lane_ids) { for (std::int32_t b = 0; b < batch; ++b) max_lane = std::max(max_lane, (int)lane_ids[b]); }
    std::vector<std::int32_t> packed_host(static_cast<std::size_t>(lane_ids ? max_lane + 1 : batch), 0);
    for (std::int32_t b = 0; b < batch; ++b) {
        const std::int32_t lane = lane_ids ? lane_ids[b] : b;
        const std::int64_t kv_off = static_cast<std::int64_t>(kD) * cache.num_kv_heads * width * b;
        Tensor k_lane(k.data ? static_cast<char*>(k.data) + kv_off * 2 : nullptr, DType::BF16,
                      {kD, cache.num_kv_heads, app_w});
        Tensor v_lane(v.data ? static_cast<char*>(v.data) + kv_off * 2 : nullptr, DType::BF16,
                      {kD, cache.num_kv_heads, app_w});
        Tensor p_lane(positions.data
                          ? static_cast<char*>(positions.data)
                                + static_cast<std::int64_t>(width) * b * sizeof(std::int32_t)
                          : nullptr,
                      DType::I32, {app_w});
        PagedKVLayerView lane_cache;
        lane_cache.k_pages           = cache.k_pages;
        lane_cache.v_pages           = cache.v_pages;
        lane_cache.k_scale_pages     = cache.k_scale_pages;
        lane_cache.v_scale_pages     = cache.v_scale_pages;
        lane_cache.kvarn_scale_pages = cache.kvarn_scale_pages;
        lane_cache.kvarn_k_bits      = cache.kvarn_k_bits;
        lane_cache.kvarn_v_bits      = cache.kvarn_v_bits;
        lane_cache.block_table       = Tensor(
            cache.block_tables.data
                ? static_cast<char*>(cache.block_tables.data)
                      + table_stride * lane * sizeof(std::int32_t)
                : nullptr,
            DType::I32, {static_cast<std::int32_t>(table_stride)});
        lane_cache.head_dim     = cache.head_dim;
        lane_cache.num_kv_heads = cache.num_kv_heads;
        lane_cache.dtype        = cache.dtype;
        lane_cache.quant_group  = cache.quant_group;
        lane_cache.kvarn_layer  = cache.kvarn_layer;
        static thread_local bool bt_dbg_done_ = false;
        if (mb_dbg() && layer_index == 0 && !bt_dbg_done_) {
            std::vector<std::int32_t> row_dbg(static_cast<std::size_t>(table_stride));
            CUDA_CHECK(cudaMemcpyAsync(row_dbg.data(), lane_cache.block_table.data,
                                       row_dbg.size() * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::printf("[BT] rank-step lane=%d row0..3=%d,%d,%d,%d (stride=%lld)\n", b, row_dbg[0],
                        row_dbg[1], row_dbg[2], row_dbg[3], (long long)table_stride);
        }
        KvarnSequenceWorkspace& scratch = ws[lane];
        scratch.dbg_lane_ = lane;
        if (mb_dbg()) {
            std::int32_t r0 = -1;
            CUDA_CHECK(cudaMemcpyAsync(&r0, lane_cache.block_table.data, sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            scratch.dbg_row0_ = r0;
        }
        const int commit_layer = layer_index < 0 ? 0 : layer_index;
        KvarnLayerWorkspace& lw = layer_index < 0 ? scratch.mtp
                                                  : scratch.text[static_cast<std::size_t>(layer_index)];
        gqa_kv_append_kvarn_and_commit(k_lane, v_lane, p_lane, lw,
                                       scratch, lane_cache, commit_layer, stream,
                                       host_positions != nullptr ? host_positions + width * b : nullptr);
        packed_host[static_cast<std::size_t>(lane)] = lw.committed_pages;
    }
    if (lane_packed_pages_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(lane_packed_pages_dev, packed_host.data(),
                                   packed_host.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
}

void kvarn_bind_staged_shadow(KvarnSequenceWorkspace& ws, WorkspaceArena& arena,
                              std::int32_t n_text_layers, std::int32_t kv_heads,
                              std::int32_t stage_pages, bool with_mtp) {
    ws.staged_text.clear();
    ws.has_staged   = false;
    ws.staged_pages = 0;
    if (stage_pages <= 0 || n_text_layers < 0 || kv_heads <= 0) { return; }
    ws.staged_text.resize(static_cast<std::size_t>(n_text_layers));
    for (auto& layer : ws.staged_text) {
        layer.k_pages = arena.alloc(DType::BF16, {kD, kG, kv_heads, stage_pages});
        layer.v_pages = arena.alloc(DType::BF16, {kD, kG, kv_heads, stage_pages});
    }
    if (with_mtp) {
        ws.staged_mtp.k_pages = arena.alloc(DType::BF16, {kD, kG, kv_heads, stage_pages});
        ws.staged_mtp.v_pages = arena.alloc(DType::BF16, {kD, kG, kv_heads, stage_pages});
    }
    ws.stage_scratch.k_tile   = arena.alloc(DType::BF16, {kG, kD, kv_heads});
    ws.stage_scratch.v_tile   = arena.alloc(DType::BF16, {kD, kG, kv_heads});
    ws.stage_scratch.kv_heads = kv_heads;
    ws.stage_scratch.tail_count = 0;
    ws.stage_scratch.tile_page  = -1;
    ws.staged_block_table = arena.alloc(DType::I32, {stage_pages});
    std::vector<std::int32_t> id(static_cast<std::size_t>(stage_pages));
    for (std::int32_t i = 0; i < stage_pages; ++i) { id[static_cast<std::size_t>(i)] = i; }
    CUDA_CHECK(cudaMemcpy(ws.staged_block_table.data, id.data(),
                          static_cast<std::size_t>(stage_pages) * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    ws.staged_pages = stage_pages;
    ws.has_staged   = true;
}

void gqa_kvarn_discard_partial(KvarnLayerWorkspace& workspace) noexcept {
    gqa_kvarn_rewind_tail(workspace, 0);
}

void gqa_kvarn_rewind_tail(KvarnLayerWorkspace& workspace, std::int32_t keep) noexcept {
    if (keep <= 0) {
        workspace.tail_count = 0;
        workspace.tile_page  = -1;
        return;
    }
    if (keep >= workspace.tail_count) { return; }
    workspace.tail_count = keep;
}

void gqa_kvarn_reset_inflight(KvarnSequenceWorkspace& ws, bool reset_mtp) noexcept {
    for (auto& layer : ws.text) {
        gqa_kvarn_discard_partial(layer);
        layer.committed_pages = 0;
    }
    if (reset_mtp && ws.has_mtp) {
        gqa_kvarn_discard_partial(ws.mtp);
        ws.mtp.committed_pages = 0;
    }
}

void gqa_kvarn_zero_tiles(KvarnSequenceWorkspace& ws, bool zero_mtp, cudaStream_t stream) {
    for (auto& layer : ws.text) {
        if (layer.k_tile.data != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(layer.k_tile.data, 0, layer.k_tile.bytes(), stream));
        }
        if (layer.v_tile.data != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(layer.v_tile.data, 0, layer.v_tile.bytes(), stream));
        }
    }
    if (zero_mtp && ws.has_mtp) {
        if (ws.mtp.k_tile.data != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(ws.mtp.k_tile.data, 0, ws.mtp.k_tile.bytes(), stream));
        }
        if (ws.mtp.v_tile.data != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(ws.mtp.v_tile.data, 0, ws.mtp.v_tile.bytes(), stream));
        }
    }
}

void gqa_kvarn_rewind_to_token_count(KvarnSequenceWorkspace& ws, std::int32_t token_count,
                                     bool rewind_mtp) noexcept {
    if (token_count <= 0) {
        if (rewind_mtp) {
            if (ws.has_mtp) {
                gqa_kvarn_discard_partial(ws.mtp);
                ws.mtp.committed_pages = 0;
            }
        } else {
            for (auto& layer : ws.text) {
                gqa_kvarn_discard_partial(layer);
                layer.committed_pages = 0;
            }
        }
        return;
    }
    const std::int32_t page = token_count / kG;
    const std::int32_t slot = token_count % kG;
    auto rewind_layer = [&](KvarnLayerWorkspace& layer) {
        layer.committed_pages = page;
        if (layer.tile_page < 0 || layer.tail_count <= 0) { return; }
        if (layer.tile_page > page || (layer.tile_page == page && slot == 0)) {
            gqa_kvarn_discard_partial(layer);
            return;
        }
        if (layer.tile_page < page) { return; }
        gqa_kvarn_rewind_tail(layer, slot);
    };
    if (!rewind_mtp) {
        for (auto& layer : ws.text) { rewind_layer(layer); }
    }
    if (rewind_mtp && ws.has_mtp) { rewind_layer(ws.mtp); }
}

void gqa_kv_append_kvarn_with_host_pos(const Tensor& k, const Tensor& v, const Tensor& positions,
                                       KvarnLayerWorkspace& workspace, cudaStream_t stream,
                                       const std::int32_t* host_positions) {
    constexpr const char* op = "gqa_kv_append_kvarn";
    require_kv_input(k, v, positions, op);
    if (workspace.kv_heads != k.ne[1] || workspace.k_tile.data == nullptr ||
        workspace.v_tile.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": workspace is unbound or head mismatch");
    }
    const std::int32_t tokens = k.ne[2];
    std::vector<std::int32_t> owned;
    const std::int32_t* host_pos = host_positions;
    if (host_pos == nullptr) {
        owned.resize(static_cast<std::size_t>(tokens));
        CUDA_CHECK(cudaMemcpyAsync(owned.data(), positions.data,
                                   static_cast<std::size_t>(tokens) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        host_pos = owned.data();
    }

    int t = 0;
    while (t < tokens) {
        const std::int32_t pos  = host_pos[static_cast<std::size_t>(t)];
        if (pos < 0) { throw std::invalid_argument(std::string(op) + ": negative position"); }
        const std::int32_t page = pos / kG;
        const std::int32_t slot = pos % kG;
        if (workspace.tail_count == kG) {
            throw std::logic_error(std::string(op) +
                                   ": workspace holds a completed tile; commit before appending");
        }
        if (workspace.tail_count > 0 && workspace.tile_page != page) {
            throw std::logic_error(
                std::string(op) + ": append jumped pages with a partial tile still resident"
                " (pool=" + std::string(workspace.is_mtp ? "mtp" : "text") +
                " pos=" + std::to_string(pos) + " page=" + std::to_string(page) +
                " tile_page=" + std::to_string(workspace.tile_page) +
                " tail_count=" + std::to_string(workspace.tail_count) + ")");
        }
        if (workspace.tail_count == 0 && slot != 0) {
            throw std::invalid_argument(std::string(op) +
                                        ": fresh tile must start at a page boundary");
        }
        if (workspace.tail_count > 0 && slot > workspace.tail_count) {
            throw std::logic_error(
                std::string(op) + ": append left a hole in the tile (pool=" +
                std::string(workspace.is_mtp ? "mtp" : "text") + " pos=" + std::to_string(pos) +
                " page=" + std::to_string(page) + " slot=" + std::to_string(slot) +
                " tail=" + std::to_string(workspace.tail_count) +
                " tile_page=" + std::to_string(workspace.tile_page) +
                " committed=" + std::to_string(workspace.committed_pages) + ")");
        }
        int run = 1;
        while (t + run < tokens) {
            const std::int32_t p2 = host_pos[static_cast<std::size_t>(t + run)];
            if (p2 / kG != page || p2 != pos + run) { break; }
            ++run;
            if (slot + run > kG) { break; }
        }
        if (slot + run > kG) { run = kG - slot; }
        kvarn_scatter_tile_launch(k, v, positions, workspace, t, run, stream);
        workspace.tile_page  = page;
        workspace.tail_count = std::max(workspace.tail_count, slot + run);
        t += run;
    }
}

void gqa_kv_append_kvarn(const Tensor& k, const Tensor& v, const Tensor& positions,
                         KvarnLayerWorkspace& workspace, cudaStream_t stream) {
    gqa_kv_append_kvarn_with_host_pos(k, v, positions, workspace, stream, nullptr);
}

void gqa_kvarn_commit_completed(KvarnLayerWorkspace& workspace, KvarnSequenceWorkspace& scratch,
                                PagedKVLayerView cache, std::int32_t layer_index,
                                cudaStream_t stream) {
    if (workspace.tail_count != kG) { return; }
    if (cache.dtype != DType::KVARN_K4V2) {
        throw std::invalid_argument("gqa_kvarn_commit: cache dtype must be KVARN_K4V2");
    }
    if (layer_index < 0 || cache.kvarn_scale_pages.data == nullptr) {
        throw std::invalid_argument("gqa_kvarn_commit: scale side table is missing");
    }
    if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
        throw std::invalid_argument("gqa_kvarn_commit: code planes must be U8");
    }
    const std::int32_t heads = workspace.kv_heads;
    if (cache.num_kv_heads != heads || cache.head_dim != kD) {
        throw std::invalid_argument("gqa_kvarn_commit: cache geometry mismatch");
    }
    const std::int32_t phys = physical_page_id(cache, workspace.tile_page, stream);
    const std::int32_t n_heads_pages_k = cache.k_pages.ne[2];
    const std::int32_t n_heads_pages_v = cache.v_pages.ne[2];
    if (n_heads_pages_k != heads || n_heads_pages_v != heads) {
        throw std::invalid_argument("gqa_kvarn_commit: packed plane head extent mismatch");
    }

    auto* k_codes = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* v_codes = static_cast<std::uint8_t*>(cache.v_pages.data);
    auto* scales  = static_cast<float*>(scratch.scale_scratch.data);

    const int kb = cache.kvarn_k_bits > 0 ? cache.kvarn_k_bits : 4;
    const int vb = cache.kvarn_v_bits > 0 ? cache.kvarn_v_bits : 2;
    const int kb_bytes = 2048 * kb;
    const int vb_bytes = 2048 * vb;
    static const bool commit_io = std::getenv("STARLIGHT_KVARN_COMMIT_IO") != nullptr;
    static thread_local std::vector<unsigned char> cio_buf;
    auto cio_hash = [&](const void* p, std::size_t n) {
        cio_buf.resize(n);
        CUDA_CHECK(cudaMemcpy(cio_buf.data(), p, n, cudaMemcpyDeviceToHost));
        std::uint64_t h = 1469598103934665603ull;
        for (std::size_t i = 0; i < n; ++i) { h ^= cio_buf[i]; h *= 1099511628211ULL; }
        return h;
    };
    unsigned long long tk_in = 0, tv_in = 0;
    unsigned long long tk_sumbits = 0, tk_sumsq = 0;
    if (commit_io && workspace.k_tile.data != nullptr && workspace.v_tile.data != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        tk_in = cio_hash(workspace.k_tile.data, workspace.k_tile.bytes());
        tv_in = cio_hash(workspace.v_tile.data, workspace.v_tile.bytes());
        cio_buf.resize(workspace.k_tile.bytes());
        CUDA_CHECK(cudaMemcpy(cio_buf.data(), workspace.k_tile.data, workspace.k_tile.bytes(),
                              cudaMemcpyDeviceToHost));
        const auto* u16 = reinterpret_cast<const std::uint16_t*>(cio_buf.data());
        const std::size_t n = workspace.k_tile.bytes() / 2;
        unsigned long long sb = 0, sq = 0;
        for (std::size_t i = 0; i < n; ++i) {
            sb += u16[i];
            sq += static_cast<unsigned long long>(u16[i]) * u16[i];
        }
        tk_sumbits = sb;
        tk_sumsq   = sq;
    }
    kvarn_quantize_heads_launch(workspace.k_tile.data, k_codes + phys * heads * kb_bytes,
                                scales, heads, kb_bytes, kb, stream, workspace.is_mtp);
    kvarn_quantize_vheads_launch(workspace.v_tile.data, v_codes + phys * heads * vb_bytes,
                                 scales, heads, vb_bytes, vb, stream, workspace.is_mtp);
    for (std::int32_t h = 0; h < heads; ++h)
        kvarn_store_scales_launch(cache.kvarn_scale_pages, scales + h * 1152, layer_index, h,
                                  phys, stream);
    if (commit_io) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const unsigned long long ck_out =
            cio_hash(k_codes + phys * heads * kb_bytes,
                     static_cast<std::size_t>(heads) * kb_bytes);
        const unsigned long long cv_out =
            cio_hash(v_codes + phys * heads * vb_bytes,
                     static_cast<std::size_t>(heads) * vb_bytes);
        const unsigned long long sc_out =
            cio_hash(scales, static_cast<std::size_t>(heads) * 1152 * 4);
        const std::uint8_t* pool_base =
            static_cast<const std::uint8_t*>(cache.kvarn_scale_pages.data);
        const std::size_t tile0 =
            static_cast<std::size_t>(layer_index) * 1152 * 2 +
            static_cast<std::size_t>(phys) * 1152 * 32 * 2;
        const unsigned long long pool_h0 = cio_hash(pool_base + tile0, 1152 * 2);
        const unsigned long long pool_h1 =
            cio_hash(pool_base + tile0 +
                         static_cast<std::size_t>(cache.kvarn_scale_pages.ne[0]) * 1152 * 2,
                     1152 * 2);
        std::fprintf(stderr,
                     "[COMMIT-IO] layer=%d logical=%d phys=%d mtp=%d heads=%d dev=%d "
                     "tile=%p scratch=%p pool=%p pool_dev=%d cur_dev=%d "
                     "tk=%016llx tv=%016llx tsb=%016llx tsq=%016llx "
                     "ck=%016llx cv=%016llx sc=%016llx PH0=%016llx PH1=%016llx\n",
                     layer_index, workspace.tile_page, phys, workspace.is_mtp ? 1 : 0, heads,
                     ({
                         int d_ = -1;
                         cudaGetDevice(&d_);
                         d_;
                     }),
                     workspace.k_tile.data, (const void*)scales, (const void*)cache.kvarn_scale_pages.data,
                     ({
                         int pd_ = -2;
                         cudaPointerAttributes pa_{};
                         if (cudaPointerGetAttributes(&pa_, cache.kvarn_scale_pages.data) == cudaSuccess)
                             pd_ = pa_.device;
                         pd_;
                     }),
                     ({
                         int cd_ = -2;
                         cudaGetDevice(&cd_);
                         cd_;
                     }),
                     tk_in, tv_in, tk_sumbits,
                     tk_sumsq, ck_out, cv_out, sc_out, pool_h0, pool_h1);
        std::fflush(stderr);
        static const bool commit_slots = std::getenv("STARLIGHT_KVARN_COMMIT_SLOTS") != nullptr;
        if (commit_slots && workspace.k_tile.data != nullptr) {
            const std::size_t dkvh =
                static_cast<std::size_t>(workspace.kv_heads) * kD;
            cio_buf.resize(workspace.k_tile.bytes());
            CUDA_CHECK(cudaMemcpy(cio_buf.data(), workspace.k_tile.data,
                                  workspace.k_tile.bytes(), cudaMemcpyDeviceToHost));
            std::fprintf(stderr, "[COMMIT-SLOT] layer=%d logical=%d phys=%d dev=%d",
                         layer_index, workspace.tile_page, phys,
                         ({
                             int d_ = -1;
                             cudaGetDevice(&d_);
                             d_;
                         }));
            for (int s = 0; s < kG; ++s) {
                std::uint64_t h = 1469598103934665603ull;
                for (std::size_t j = 0; j < dkvh; ++j) {
                    const unsigned char* e = cio_buf.data() + (s + 64 * j) * 2;
                    h ^= e[0];
                    h *= 1099511628211ull;
                    h ^= e[1];
                    h *= 1099511628211ull;
                }
                std::fprintf(stderr, " %016llx", (unsigned long long)h);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
    }

    if (scratch.has_staged && workspace.tile_page >= 0 &&
        workspace.tile_page < scratch.staged_pages) {
        KvarnStagedLayer& staged =
            workspace.is_mtp ? scratch.staged_mtp
                             : scratch.staged_text[static_cast<std::size_t>(layer_index)];
        kvarn_stage_tile_to_page_launch(workspace, staged, workspace.tile_page, kG, stream);
    }

    workspace.committed_pages = std::max(workspace.committed_pages, workspace.tile_page + 1);
    workspace.tail_count      = 0;
    workspace.tile_page       = -1;
    if (mb_dbg() && layer_index >= 0 && layer_index < 64 &&
        !(scratch.commit_dbg_mask_ & (1ull << layer_index))) {
        scratch.commit_dbg_mask_ |= 1ull << layer_index;
        std::vector<unsigned char> kc(2048 * kb), vc(2048 * vb);
        std::vector<float> sc(1152);
        CUDA_CHECK(cudaMemcpyAsync(kc.data(), k_codes + phys * heads * kb_bytes, kc.size(),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(vc.data(), v_codes + phys * heads * vb_bytes, vc.size(),
                                   cudaMemcpyDeviceToHost, stream));
        const std::int64_t n_layers = cache.kvarn_scale_pages.ne[0];
        const std::int64_t sc_off = 1152 * (layer_index + n_layers * (0 + heads * phys));
        CUDA_CHECK(cudaMemcpyAsync(sc.data(),
                                   static_cast<const __half*>(cache.kvarn_scale_pages.data) + sc_off,
                                   1152 * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        unsigned long long h1 = 1469598103934665603ull, h2 = h1, h3 = h1;
        for (auto x : kc) { h1 = (h1 ^ x) * 1099511628211ull; }
        for (auto x : vc) { h2 = (h2 ^ x) * 1099511628211ull; }
        const auto* sf = reinterpret_cast<const unsigned char*>(sc.data());
        for (std::size_t i = 0; i < 1152 * 4; ++i) { h3 = (h3 ^ sf[i]) * 1099511628211ull; }
        std::printf("[COMMIT] lane=%d row0=%d layer=%d phys=%d codes_k=%016llx codes_v=%016llx scales=%016llx "
                    "kbase=%p lbase=%p\n",
                    scratch.dbg_lane_, scratch.dbg_row0_, layer_index, phys, h1, h2, h3,
                    (void*)cache.k_pages.data, (void*)cache.kvarn_scale_pages.data);
    }

    static const char* kdump_dir = getenv("STARLIGHT_KVARDUMP_DIR");
    if (kdump_dir != nullptr) {
        static const unsigned kdump_max = getenv("STARLIGHT_KVARDUMP_MAX")
                                              ? (unsigned)atoi(getenv("STARLIGHT_KVARDUMP_MAX"))
                                              : 128u;
        static const unsigned kdump_mod = getenv("STARLIGHT_KVARDUMP_MOD")
                                              ? (unsigned)atoi(getenv("STARLIGHT_KVARDUMP_MOD"))
                                              : 40u;
        static const unsigned kdump_page_mod =
            getenv("STARLIGHT_KVARDUMP_PAGE_MOD") ? (unsigned)atoi(getenv("STARLIGHT_KVARDUMP_PAGE_MOD"))
                                               : 1u;
        static unsigned kdump_seq = 0, kdump_count = 0;
        static const int kdump_layer_max =
            getenv("STARLIGHT_KVARDUMP_LAYER_MAX") ? atoi(getenv("STARLIGHT_KVARDUMP_LAYER_MAX")) : -1;
        const unsigned seq = kdump_seq++;
        if (kdump_count < kdump_max && (seq % kdump_mod) == 0 &&
            (kdump_page_mod <= 1 || (phys % kdump_page_mod) == 0) &&
            (kdump_layer_max < 0 || layer_index <= kdump_layer_max)) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/tile_s%u_l%d_p%d_h%d_k%dv%d.bin", kdump_dir,
                          seq, layer_index, phys, heads, kb, vb);
            if (FILE* f = std::fopen(path, "wb")) {
                const std::int64_t n_tile = (std::int64_t)heads * kD * kG;
                const std::int64_t n_kc   = (std::int64_t)heads * 2048 * kb;
                const std::int64_t n_vc   = (std::int64_t)heads * 2048 * vb;
                std::vector<unsigned char> kt((size_t)n_tile * 2), vt((size_t)n_tile * 2);
                std::vector<unsigned char> kc((size_t)n_kc), vc2((size_t)n_vc);
                const std::int64_t n_layers = cache.kvarn_scale_pages.ne[0];
                std::vector<float> sc((size_t)heads * 1152);
                for (std::int32_t h = 0; h < heads; ++h) {
                    const std::int64_t sc_off =
                        1152 * ((std::int64_t)layer_index +
                                n_layers * ((std::int64_t)h + heads * phys));
                    CUDA_CHECK(cudaMemcpyAsync(sc.data() + h * 1152,
                                               static_cast<const __half*>(cache.kvarn_scale_pages.data) +
                                                   sc_off,
                                               1152 * 2, cudaMemcpyDeviceToHost, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(kt.data(), workspace.k_tile.data, (size_t)n_tile * 2,
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(vt.data(), workspace.v_tile.data, (size_t)n_tile * 2,
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(kc.data(), k_codes + phys * heads * kb_bytes,
                                           (size_t)n_kc, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(vc2.data(), v_codes + phys * heads * vb_bytes,
                                           (size_t)n_vc, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::uint32_t hdr[8] = {0x3144564bu, (std::uint32_t)layer_index,
                                        (std::uint32_t)phys,         (std::uint32_t)heads,
                                        (std::uint32_t)kb,           (std::uint32_t)vb,
                                        (std::uint32_t)(workspace.is_mtp ? 1u : 0u), 1152u};
                const bool ok =
                    std::fwrite(hdr, 4, 8, f) == 8 &&
                    std::fwrite(kt.data(), 1, kt.size(), f) == kt.size() &&
                    std::fwrite(vt.data(), 1, vt.size(), f) == vt.size() &&
                    std::fwrite(sc.data(), 4, sc.size(), f) == sc.size() &&
                    std::fwrite(kc.data(), 1, kc.size(), f) == kc.size() &&
                    std::fwrite(vc2.data(), 1, vc2.size(), f) == vc2.size();
                std::fclose(f);
                ++kdump_count;
                std::printf("[KVARDUMP] %s ok=%d layer=%d phys=%d heads=%d kb=%d vb=%d\n", path,
                            (int)ok, layer_index, phys, heads, kb, vb);
            }
        }
    }
}

void gqa_kvarn_hydrate_page(KvarnLayerWorkspace& workspace, KvarnSequenceWorkspace& scratch,
                            PagedKVLayerView cache, std::int32_t layer_index,
                            std::int32_t logical_page, std::int32_t keep_tokens,
                            cudaStream_t stream) {
    if (keep_tokens <= 0 || keep_tokens > kG) {
        throw std::invalid_argument("gqa_kvarn_hydrate: keep_tokens must be in 1..64");
    }
    const std::int32_t phys  = physical_page_id(cache, logical_page, stream);
    const std::int32_t heads = workspace.kv_heads;
    auto* k_codes            = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* v_codes            = static_cast<std::uint8_t*>(cache.v_pages.data);
    auto* scales             = static_cast<float*>(scratch.scale_scratch.data);
    for (std::int32_t h = 0; h < heads; ++h) {
        auto* k_head = static_cast<char*>(workspace.k_tile.data) +
                       static_cast<std::size_t>(h) * static_cast<std::size_t>(kG * kD) * 2u;
        auto* v_head = static_cast<char*>(workspace.v_tile.data) +
                       static_cast<std::size_t>(h) * static_cast<std::size_t>(kD * kG) * 2u;
        const int kb = cache.kvarn_k_bits > 0 ? cache.kvarn_k_bits : 4;
        const int vb = cache.kvarn_v_bits > 0 ? cache.kvarn_v_bits : 2;
        const int kb_bytes = 2048 * kb;
        const int vb_bytes = 2048 * vb;
        const std::uint8_t* k_src =
            k_codes + (static_cast<std::size_t>(h) + static_cast<std::size_t>(phys) * heads) *
                          kb_bytes;
        const std::uint8_t* v_src =
            v_codes + (static_cast<std::size_t>(h) + static_cast<std::size_t>(phys) * heads) *
                          vb_bytes;
        float* hs = scales + static_cast<std::size_t>(h) * 1152;
        kvarn_load_scales_launch(cache.kvarn_scale_pages, hs, layer_index, h, phys, stream);
        float* s_col_k = hs + 0;
        float* zp_k    = hs + 256;
        float* s_row_k = hs + 512;
        float* s_col_v = hs + 576;
        float* zp_v    = hs + 832;
        float* s_row_v = hs + 1088;
        kvarn_dequant_head_k(k_src, s_col_k, zp_k, s_row_k, k_head, stream, kb);
        kvarn_dequant_head_v(v_src, s_row_v, zp_v, s_col_v, v_head, stream, vb);
    }
    workspace.tile_page  = logical_page;
    workspace.tail_count = keep_tokens;
}

void gqa_kvarn_prepare_page_for_append(KvarnLayerWorkspace& workspace, KvarnSequenceWorkspace& scratch,
                                       PagedKVLayerView cache, std::int32_t layer_index,
                                       std::int32_t page, std::int32_t slot, cudaStream_t stream) {
    if (workspace.tail_count == kG) {
        gqa_kvarn_commit_completed(workspace, scratch, cache, layer_index, stream);
    }
    if (workspace.tail_count > 0 && workspace.tile_page > page) {
        gqa_kvarn_discard_partial(workspace);
    }
    if (workspace.tail_count > 0 && workspace.tile_page == page) { return; }
    if (workspace.tail_count > 0 && workspace.tile_page < page) {
        if (workspace.tail_count == kG) {
            gqa_kvarn_commit_completed(workspace, scratch, cache, layer_index, stream);
        } else {
            gqa_kvarn_discard_partial(workspace);
        }
    }
    if (slot == 0) { return; }
    gqa_kvarn_hydrate_page(workspace, scratch, cache, layer_index, page, slot, stream);
}

void gqa_kv_append_kvarn_and_commit(const Tensor& k, const Tensor& v, const Tensor& positions,
                                    KvarnLayerWorkspace& workspace,
                                    KvarnSequenceWorkspace& scratch, PagedKVLayerView cache,
                                    std::int32_t layer_index, cudaStream_t stream,
                                    const std::int32_t* host_positions) {
    const std::int32_t tokens = k.ne[2];
    std::vector<std::int32_t> owned;
    const std::int32_t* host_pos = host_positions;
    if (host_pos == nullptr) {
        owned.resize(static_cast<std::size_t>(tokens));
        CUDA_CHECK(cudaMemcpyAsync(owned.data(), positions.data,
                                   static_cast<std::size_t>(tokens) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        host_pos = owned.data();
    }

    int t = 0;
    while (t < tokens) {
        const std::int32_t pos  = host_pos[static_cast<std::size_t>(t)];
        const std::int32_t page = pos / kG;
        int run                 = 1;
        while (t + run < tokens) {
            const std::int32_t p2 = host_pos[static_cast<std::size_t>(t + run)];
            if (p2 / kG != page) { break; }
            ++run;
        }
        static const bool hostpos_trace = std::getenv("STARLIGHT_KVARN_HOSTPOS") != nullptr;
        if (hostpos_trace) {
            int dev_ = -1;
            cudaGetDevice(&dev_);
            std::fprintf(stderr,
                         "[HOSTPOS] layer=%d t=%d pos=%d page=%d run=%d tail=%d tile_page=%d "
                         "committed=%d mtp=%d dev=%d tid=%lu wsp=%p\n",
                         layer_index, t, pos, page, run, workspace.tail_count,
                         workspace.tile_page, workspace.committed_pages,
                         workspace.is_mtp ? 1 : 0, dev_, (unsigned long)pthread_self(),
                         (const void*)workspace.k_tile.data);
            std::fflush(stderr);
        }
        Tensor k_run = k.slice(2, t, run);
        Tensor v_run = v.slice(2, t, run);
        Tensor p_run = positions.slice(0, t, run);
        gqa_kvarn_prepare_page_for_append(workspace, scratch, cache, layer_index, page, pos % kG,
                                          stream);
        static const bool run_hash_pre = std::getenv("STARLIGHT_KVARN_RUNHASH") != nullptr;
        unsigned long long tile_pre = 0;
        if (run_hash_pre && layer_index <= 1 && page >= 16 && page < 24 &&
            workspace.k_tile.data != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            static thread_local std::vector<unsigned char> rhp_buf;
            rhp_buf.resize(workspace.k_tile.bytes());
            CUDA_CHECK(cudaMemcpy(rhp_buf.data(), workspace.k_tile.data,
                                  workspace.k_tile.bytes(), cudaMemcpyDeviceToHost));
            std::uint64_t h = 1469598103934665603ull;
            for (std::size_t i = 0; i < workspace.k_tile.bytes(); ++i) {
                h ^= rhp_buf[i];
                h *= 1099511628211ULL;
            }
            tile_pre = h;
        }
        gqa_kv_append_kvarn_with_host_pos(k_run, v_run, p_run, workspace, stream,
                                          host_pos + static_cast<std::size_t>(t));
        static const bool run_hash = std::getenv("STARLIGHT_KVARN_RUNHASH") != nullptr;
        if (run_hash && layer_index <= 1 && page >= 16 && page < 24 &&
            workspace.k_tile.data != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            static thread_local std::vector<unsigned char> rh_buf;
            auto rh = [&](const void* p, std::size_t n) {
                rh_buf.resize(n);
                CUDA_CHECK(cudaMemcpy(rh_buf.data(), p, n, cudaMemcpyDeviceToHost));
                std::uint64_t h = 1469598103934665603ull;
                for (std::size_t i = 0; i < n; ++i) {
                    h ^= rh_buf[i];
                    h *= 1099511628211ULL;
                }
                return h;
            };
            const unsigned long long tile_post = rh(workspace.k_tile.data,
                                                    workspace.k_tile.bytes());
            const unsigned long long kh =
                rh(k.data, static_cast<std::size_t>(k.ne[0]) * k.ne[1] * k.ne[2] * 2);
            const unsigned long long ph =
                rh(positions.data, static_cast<std::size_t>(positions.numel()) * 4);
            static const bool run_kdump = std::getenv("STARLIGHT_KVARN_RUNKDUMP") != nullptr;
            if (run_kdump && layer_index <= 1 && (page == 16 || page == 17)) {
                char path[128];
                std::snprintf(path, sizeof(path), "/tmp/runk_k_l%d_p%d_dev%d_seq%llu.bin",
                              layer_index, page,
                              ({
                                  int d_ = -1;
                                  cudaGetDevice(&d_);
                                  d_;
                              }),
                              ({
                                  static std::atomic<unsigned long long> seq2_{1000000};
                                  seq2_.fetch_add(1);
                              }));
                FILE* fp = std::fopen(path, "wb");
                if (fp != nullptr) {
                    const std::size_t kbytes =
                        static_cast<std::size_t>(k.ne[0]) * k.ne[1] * k.ne[2] * 2;
                    rh_buf.resize(kbytes);
                    CUDA_CHECK(cudaMemcpy(rh_buf.data(), k.data, kbytes,
                                          cudaMemcpyDeviceToHost));
                    std::fwrite(rh_buf.data(), 1, kbytes, fp);
                    std::fclose(fp);
                }
            }
            std::fprintf(stderr,
                         "[RUNHASH] layer=%d t=%d pos=%d page=%d run=%d tail=%d dev=%d "
                         "seq=%llu mphys=%d "
                         "k=%016llx posh=%016llx tile_pre=%016llx tile_post=%016llx\n",
                         layer_index, t, pos, page, run, workspace.tail_count,
                         ({
                             int d_ = -1;
                             cudaGetDevice(&d_);
                             d_;
                         }),
                         ({
                             static std::atomic<unsigned long long> seq_{0};
                             seq_.fetch_add(1);
                         }),
                         (cache.host_block_table != nullptr &&
                          workspace.tile_page >= 0)
                             ? cache.host_block_table[workspace.tile_page]
                             : -1,
                         kh, ph, tile_pre, tile_post);
            std::fflush(stderr);
        }
        if (workspace.tail_count == kG) {
            gqa_kvarn_commit_completed(workspace, scratch, cache, layer_index, stream);
        }
        t += run;
    }
}

void gqa_kvarn_stage_from_tile(const KvarnLayerWorkspace& workspace, KvarnStagedLayer& staged,
                               std::int32_t logical_page, cudaStream_t stream) {
    const int n = workspace.tail_count > 0 ? workspace.tail_count : kG;
    kvarn_stage_tile_to_page_launch(workspace, staged, logical_page, n, stream);
}

void gqa_kvarn_stage_from_codes(KvarnSequenceWorkspace& scratch, PagedKVLayerView cache,
                                KvarnStagedLayer& staged, std::int32_t layer_index,
                                std::int32_t logical_page, cudaStream_t stream) {
    if (!scratch.has_staged || logical_page < 0 || logical_page >= scratch.staged_pages) {
        throw std::invalid_argument("gqa_kvarn_stage_from_codes: page out of staged capacity");
    }
    if (scratch.stage_scratch.k_tile.data == nullptr) {
        throw std::logic_error("gqa_kvarn_stage_from_codes: stage_scratch unbound");
    }
    gqa_kvarn_hydrate_page(scratch.stage_scratch, scratch, cache, layer_index, logical_page, kG,
                           stream);
    kvarn_stage_tile_to_page_launch(scratch.stage_scratch, staged, logical_page, kG, stream);
    gqa_kvarn_discard_partial(scratch.stage_scratch);
}

void gqa_kvarn_stage_pages(KvarnSequenceWorkspace& scratch, PagedKVLayerView cache,
                           KvarnStagedLayer& staged, std::int32_t layer_index,
                           std::int32_t page_count, cudaStream_t stream) {
    if (!scratch.has_staged) { return; }
    const std::int32_t n = std::min(page_count, scratch.staged_pages);
    for (std::int32_t p = 0; p < n; ++p) {
        gqa_kvarn_stage_from_codes(scratch, cache, staged, layer_index, p, stream);
    }
}

PagedKVLayerView gqa_kvarn_staged_layer_view(const KvarnSequenceWorkspace& ws,
                                             std::int32_t layer_index) {
    if (!ws.has_staged) {
        throw std::logic_error("gqa_kvarn_staged_layer_view: staged shadow not bound");
    }
    const KvarnStagedLayer* staged = nullptr;
    if (layer_index < 0) {
        staged = &ws.staged_mtp;
    } else {
        if (static_cast<std::size_t>(layer_index) >= ws.staged_text.size()) {
            throw std::out_of_range("gqa_kvarn_staged_layer_view: layer");
        }
        staged = &ws.staged_text[static_cast<std::size_t>(layer_index)];
    }
    return PagedKVLayerView{
        .k_pages           = staged->k_pages,
        .v_pages           = staged->v_pages,
        .k_scale_pages     = Tensor(),
        .v_scale_pages     = Tensor(),
        .kvarn_scale_pages = Tensor(),
        .block_table       = ws.staged_block_table,
        .head_dim          = kD,
        .num_kv_heads      = staged->k_pages.ne[2],
        .dtype             = DType::BF16,
        .quant_group       = 0,
        .kvarn_layer       = 0,
    };
}

void kvarn_bind_prefix_snapshot(KvarnPrefixSnapshot& snap, WorkspaceArena& arena,
                                std::int32_t n_text_layers, std::int32_t kv_heads, bool with_mtp,
                                std::int32_t hidden) {
    snap.valid       = false;
    snap.token_count = 0;
    snap.text_k.clear();
    snap.text_v.clear();
    snap.text_tail.assign(static_cast<std::size_t>(n_text_layers), 0);
    snap.text_page.assign(static_cast<std::size_t>(n_text_layers), -1);
    snap.text_k.resize(static_cast<std::size_t>(n_text_layers));
    snap.text_v.resize(static_cast<std::size_t>(n_text_layers));
    for (std::int32_t i = 0; i < n_text_layers; ++i) {
        snap.text_k[static_cast<std::size_t>(i)] = arena.alloc(DType::BF16, {kG, kD, kv_heads});
        snap.text_v[static_cast<std::size_t>(i)] = arena.alloc(DType::BF16, {kD, kG, kv_heads});
    }
    if (with_mtp) {
        snap.mtp_k = arena.alloc(DType::BF16, {kG, kD, kv_heads});
        snap.mtp_v = arena.alloc(DType::BF16, {kD, kG, kv_heads});
    }
    snap.mtp_tail  = 0;
    snap.mtp_page  = -1;
    snap.ar_hidden = arena.alloc(DType::BF16, {hidden, 1});
    snap.d0        = 0;
}

void kvarn_capture_prefix_snapshot(KvarnPrefixSnapshot& snap, const KvarnSequenceWorkspace& ws,
                                   std::int32_t token_count, const Tensor& ar_hidden,
                                   std::int32_t d0, cudaStream_t stream) {
    if (snap.text_k.empty()) { return; }
    snap.token_count = token_count;
    snap.d0          = d0;
    for (std::size_t i = 0; i < ws.text.size() && i < snap.text_k.size(); ++i) {
        const auto& layer = ws.text[i];
        snap.text_tail[i] = layer.tail_count;
        snap.text_page[i] = layer.tile_page;
        if (layer.k_tile.data != nullptr && snap.text_k[i].data != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(snap.text_k[i].data, layer.k_tile.data, layer.k_tile.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(snap.text_v[i].data, layer.v_tile.data, layer.v_tile.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (ws.has_mtp && snap.mtp_k.data != nullptr) {
        snap.mtp_tail = ws.mtp.tail_count;
        snap.mtp_page = ws.mtp.tile_page;
        CUDA_CHECK(cudaMemcpyAsync(snap.mtp_k.data, ws.mtp.k_tile.data, ws.mtp.k_tile.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(snap.mtp_v.data, ws.mtp.v_tile.data, ws.mtp.v_tile.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (ar_hidden.data != nullptr && snap.ar_hidden.data != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(snap.ar_hidden.data, ar_hidden.data, snap.ar_hidden.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    snap.valid = true;
}

void kvarn_restore_prefix_snapshot(KvarnSequenceWorkspace& ws, const KvarnPrefixSnapshot& snap,
                                   cudaStream_t stream) {
    if (!snap.valid) { return; }
    for (std::size_t i = 0; i < ws.text.size() && i < snap.text_k.size(); ++i) {
        auto& layer = ws.text[i];
        if (snap.text_k[i].data != nullptr && layer.k_tile.data != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(layer.k_tile.data, snap.text_k[i].data, layer.k_tile.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(layer.v_tile.data, snap.text_v[i].data, layer.v_tile.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        layer.tail_count = snap.text_tail[i];
        layer.tile_page  = snap.text_page[i];
        layer.committed_pages =
            snap.token_count > 0 ? snap.token_count / kG : 0;
    }
    if (ws.has_mtp && snap.mtp_k.data != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(ws.mtp.k_tile.data, snap.mtp_k.data, ws.mtp.k_tile.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.mtp.v_tile.data, snap.mtp_v.data, ws.mtp.v_tile.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        ws.mtp.tail_count      = snap.mtp_tail;
        ws.mtp.tile_page       = snap.mtp_page;
        ws.mtp.committed_pages = snap.token_count > 0 ? snap.token_count / kG : 0;
    }
}

}
