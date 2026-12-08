#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/prefill_input_layout.h"
#include "targets/qwen3_6/impl/runtime/text_context.h"
#include "targets/qwen3_6/impl/runtime/workspace_recipe.h"

#include "core/multi_gpu/cal_dump.h"
#include <cstdio>
#include <cstdlib>
#include "core/multi_gpu/tp_group.h"
#include "core/multi_gpu/r1_argmax.h"
#include "core/multi_gpu/tp_kernel.h"
#include "core/nvtx.h"
#include "targets/qwen3_6/impl/runtime/visual_scatter.h"
#include "targets/qwen3_6/impl/runtime/vision_context.h"
#include <starlight/targets/qwen3_6/vision_control.h>
#include "starlight/ops/argmax.h"
#include "starlight/ops/attn_input_proj.h"
#include "starlight/ops/causal_conv1d_silu.h"
#include "starlight/ops/embedding.h"
#include "starlight/ops/gated_delta_net.h"
#include "starlight/ops/gated_rmsnorm.h"
#include "starlight/ops/gdn_gating.h"
#include "starlight/ops/gdn_gating_proj.h"
#include "starlight/ops/gdn_input_proj.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/ops/kvarn_workspace.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/linear_add.h"
#include "starlight/ops/linear_pair.h"
#include "starlight/ops/linear_swiglu.h"
#include "starlight/ops/mtp_pack.h"
#include "starlight/ops/position.h"
#include "ops/launcher/mtp_input_affine.h"
#include "starlight/ops/residual_add.h"
#include "starlight/ops/rmsnorm.h"
#include "starlight/ops/rope.h"
#include "starlight/ops/scatter.h"
#include "starlight/ops/scalar.h"
#include "starlight/ops/sigmoid_mul.h"
#include "starlight/ops/silu_mul.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <atomic>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {
inline FILE* mtp_capture_sink() {
    static FILE* sink = [] {
        const char* p = std::getenv("STARLIGHT_MTP_CAPTURE");
        return p ? std::fopen(p, "ab") : nullptr;
    }();
    return sink;
}
}


namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {
namespace {

void copy_i32(const std::int32_t* source, Tensor& destination, cudaStream_t stream) {
    if (source == nullptr || destination.dtype != DType::I32 || !destination.is_contiguous() ||
        destination.data == nullptr) {
        throw std::invalid_argument("copy_i32: invalid host source or I32 destination");
    }
    CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                               cudaMemcpyHostToDevice, stream));
}

void require_tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                          const char* label) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    int i = 0;
    for (const std::int32_t dim : shape) {
        if (t.ne[i] != dim) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
        ++i;
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

void require_tensor_window(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                           const char* label) {
    if (cols <= 0) { throw std::invalid_argument(std::string(label) + " cols must be positive"); }
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    if (t.ne[0] != rows || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

Tensor matrix_window(Tensor& t, std::int32_t cols) {
    if (cols <= 0) { throw std::invalid_argument("matrix_window cols must be positive"); }
    if (t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("matrix_window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

class ScopedPositions {
public:
    ScopedPositions(const Tensor*& slot, const Tensor& positions) : slot_(slot) {
        slot_ = &positions;
    }

    ScopedPositions(const ScopedPositions&)            = delete;
    ScopedPositions& operator=(const ScopedPositions&) = delete;

    ~ScopedPositions() { slot_ = nullptr; }

private:
    const Tensor*& slot_;
};

class ScopedEnvelope {
public:
    ScopedEnvelope(const ops::GqaExecutionEnvelope*& slot,
                   const ops::GqaExecutionEnvelope& envelope)
        : slot_(slot) {
        slot_ = &envelope;
    }

    ScopedEnvelope(const ScopedEnvelope&)            = delete;
    ScopedEnvelope& operator=(const ScopedEnvelope&) = delete;

    ~ScopedEnvelope() { slot_ = nullptr; }

private:
    const ops::GqaExecutionEnvelope*& slot_;
};

template <class T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), previous_(slot) { slot_ = value; }

    ScopedValue(const ScopedValue&)            = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

    ~ScopedValue() { slot_ = previous_; }

private:
    T& slot_;
    T previous_;
};

}

void DFlashFeatureSink::begin(const Tensor& value) {
    const bool prefill = features != nullptr && positions != nullptr && batch_features == nullptr;
    const bool batch   = batch_features != nullptr && batch_lanes != nullptr &&
                       batch_valid_columns != nullptr && batch_width > 0 && batch_size > 0;
    if ((!prefill && !batch) || layers.empty()) {
        throw std::logic_error("DFlash feature sink is incomplete");
    }
    captured_mask = 0;
    active_tokens = batch ? batch_width * batch_size : value.ne[1];
    if (value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash batch feature source has an invalid width");
    }
}

void DFlashFeatureSink::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const auto it = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const std::size_t index = static_cast<std::size_t>(it - layers.begin());
    Tensor* destination     = batch_features != nullptr ? batch_features : features;
    if (layers.size() > 32 || active_tokens <= 0 || value.dtype != DType::BF16 ||
        destination == nullptr ||
        value.ne[0] * static_cast<std::int32_t>(layers.size()) != destination->ne[0] ||
        value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash feature capture shape is invalid");
    }
    if (batch_features != nullptr) {
        static std::atomic<int> sinkhash_captures{0};
        if (getenv("STARLIGHT_DFLASH2_SINKHASH") != nullptr &&
            sinkhash_captures.fetch_add(1) < 64) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const std::size_t elems = static_cast<std::size_t>(value.numel());
            std::vector<std::uint16_t> bits(elems);
            CUDA_CHECK(cudaMemcpy(bits.data(), value.data, elems * 2,
                                  cudaMemcpyDeviceToHost));
            const std::size_t rows = static_cast<std::size_t>(value.ne[0]);
            const std::size_t cols = static_cast<std::size_t>(value.ne[1]);
            std::uint64_t h = 1469598103934665603ull;
            std::size_t nonfinite = 0;
            std::string per_col;
            for (std::size_t c = 0; c < cols; ++c) {
                std::size_t nf_c = 0;
                for (std::size_t r = 0; r < rows; ++r) {
                    const std::uint16_t v = bits[c * rows + r];
                    h ^= v; h *= 1099511628211ull;
                    if ((v & 0x7F80) == 0x7F80) { ++nonfinite; ++nf_c; }
                }
                per_col += " " + std::to_string(nf_c);
            }
            std::fprintf(stderr,
                         "[D2SINKHASH] layer=%d rows=%zu cols=%zu nonfinite=%zu/%zu "
                         "hash=%016llx per_col:%s\n",
                         layer, rows, cols, nonfinite, elems,
                         static_cast<unsigned long long>(h), per_col.c_str());
            std::fflush(stderr);
        }
        Tensor source = value.view({value.ne[0], batch_width, batch_size});
        Tensor target =
            batch_features->slice(0, static_cast<std::int32_t>(index) * value.ne[0], value.ne[0]);
        ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
        captured_mask |= 1U << index;
        return;
    }
    if (active_tokens > features->ne[1]) {
        throw std::logic_error("DFlash prefill feature capture exceeds its buffer");
    }
    const std::size_t element_bytes = dtype_size(DType::BF16);
    const std::size_t width_bytes   = static_cast<std::size_t>(value.ne[0]) * element_bytes;
    const std::size_t source_pitch  = static_cast<std::size_t>(value.nb[1]);
    const std::size_t target_pitch  = static_cast<std::size_t>(features->nb[1]);
    auto* target                    = static_cast<std::byte*>(features->data) + index * width_bytes;
    CUDA_CHECK(cudaMemcpy2DAsync(target, target_pitch, value.data, source_pitch, width_bytes,
                                 static_cast<std::size_t>(active_tokens), cudaMemcpyDeviceToDevice,
                                 stream));
    captured_mask |= 1U << index;
}

void DFlashFeatureSink::capture_positions(const Tensor& source, cudaStream_t stream) {
    const std::uint32_t complete_mask = layers.size() == 32 ? ~0U : ((1U << layers.size()) - 1U);
    if (captured_mask != complete_mask) {
        throw std::logic_error("DFlash target call did not publish every feature layer");
    }
    if (batch_features != nullptr) {
        if (source.dtype != DType::I32 || source.ne[0] != batch_width ||
            source.ne[1] != batch_size) {
            throw std::logic_error("DFlash batch feature positions are invalid");
        }
        return;
    }
    if (active_tokens <= 0 || source.dtype != DType::I32 || source.ne[0] != active_tokens ||
        positions == nullptr || active_tokens > positions->ne[0]) {
        throw std::logic_error("DFlash feature positions are invalid");
    }
    CUDA_CHECK(cudaMemcpyAsync(positions->data, source.data,
                               static_cast<std::size_t>(active_tokens) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
}

void DFlashFeatureSink::consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint) {
    if (!consume_prefill || tokens != active_tokens) {
        throw std::logic_error("DFlash prefill feature consumer is unavailable");
    }
    Tensor feature_window  = features->slice(1, 0, tokens);
    Tensor position_window = positions->slice(0, 0, tokens);
    consume_prefill(feature_window, position_window, rewrite_checkpoint);
}

void HashTap::begin(const Tensor& value) {
    std::fprintf(stderr, "[VLHASH] begin cols=%d\n", value.ne[1]);
}

void HashTap::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const std::size_t total = static_cast<std::size_t>(value.numel());
    std::vector<std::uint16_t> bits(total);
    CUDA_CHECK(cudaMemcpyAsync(bits.data(), value.data, bits.size() * 2,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::int32_t cols = value.ne[1];
    static const bool nan_tap = std::getenv("STARLIGHT_NAN_TAP") != nullptr;
    if (nan_tap) {
        const std::size_t rows = cols > 0 ? bits.size() / static_cast<std::size_t>(cols) : 0;
        std::size_t bad = 0;
        int first_bad_col = -1;
        for (std::size_t i = 0; i < bits.size(); ++i) {
            if ((bits[i] & 0x7f80u) == 0x7f80u) {
                ++bad;
                if (first_bad_col < 0 && rows > 0) { first_bad_col = static_cast<int>(i / rows); }
            }
        }
        if (bad > 0) {
            std::fprintf(stderr, "[NANTAP] rank=%d layer=%d cols=%d nonfinite=%zu of %zu first_bad_col=%d\n",
                         rank, layer, cols, bad, bits.size(), first_bad_col);
        }
        return;
    }
    for (int c = 0; c < cols; ++c) {
        std::uint64_t h = 1469598103934665603ull;
        for (std::size_t i = 0; i < bits.size() / static_cast<std::size_t>(cols); ++i) {
            h ^= bits[static_cast<std::size_t>(c) * (bits.size() / static_cast<std::size_t>(cols)) + i];
            h *= 1099511628211ull;
        }
        std::fprintf(stderr, "[VLHASH] rank=%d layer=%d col=%d hash=%016llx\n", rank, layer, c,
                     (unsigned long long)h);
    }
}

TextContext::TextContext(DeviceContext& ctx, const LoadedModelData& weights, WorkspaceArena& work,
                         qwen3_6::PagedKVCacheView kv, LinearAttentionStatePool& state,
                         qwen3_6::RoundState& io, Tensor& prefill_hidden,
                         std::uint32_t prefill_chunk, std::uint32_t text_kv_base,
                         qwen3_6::PagedKVCacheView mtp_kv,
                         const qwen3_6::PagedKVCache* batch_text_kv,
                         const qwen3_6::PagedKVCache* batch_mtp_kv, std::int32_t first_layer,
                         std::int32_t last_layer)
    : ctx_(ctx), weights_(weights), work_(work), kv_(kv), mtp_kv_(mtp_kv), state_(state), io_(io),
      prefill_hidden_(prefill_hidden), prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base),
      batch_text_kv_(batch_text_kv), batch_mtp_kv_(batch_mtp_kv), stage_first_layer_(first_layer),
      stage_last_layer_(last_layer == 0 ? kCfg.n_layers : last_layer),
      vocab_rows_(weights.vocab_domain.rows), token_domain_(weights.vocab_domain.valid) {
    if (stage_first_layer_ < 0 || stage_last_layer_ <= stage_first_layer_ ||
        stage_last_layer_ > kCfg.n_layers) {
        throw std::invalid_argument("TextContext pipeline stage layer range is invalid");
    }
    bool have_full = false;
    bool have_gdn  = false;
    for (int layer = stage_first_layer_; layer < stage_last_layer_; ++layer) {
        if (ModelConfig::is_full(layer)) {
            if (!have_full) { full_base_ = static_cast<std::size_t>(ModelConfig::full_idx(layer)); have_full = true; }
        } else if (!have_gdn) {
            gdn_base_  = static_cast<std::size_t>(ModelConfig::gdn_idx(layer));
            have_gdn   = true;
        }
    }
    if (prefill_chunk_ == 0 ||
        prefill_chunk_ > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("TextContext effective prefill chunk must fit positive int32");
    }
    if (mtp_enabled() && !io_.mtp_decode && !io_.mtp) {
        throw std::invalid_argument("MTP TextContext requires MTP round state");
    }
    set_linear_state_slots(0, state_.slot_count() > 1 ? 1 : 0);
    bind();
}

std::int32_t* TextContext::kvarn_publish_pin(std::size_t offset_ints) {
    if (kvarn_pub_pin_ == nullptr) {
        CUDA_CHECK(cudaMallocHost(&kvarn_pub_pin_, 64 * sizeof(std::int32_t)));
    }
    return kvarn_pub_pin_ + offset_ints;
}

TextContext::~TextContext() {
    if (kvarn_pub_pin_ != nullptr) { cudaFreeHost(kvarn_pub_pin_); kvarn_pub_pin_ = nullptr; }
    if (prefill_in_dev_ != nullptr) { cudaFree(prefill_in_dev_); prefill_in_dev_ = nullptr; }
    if (ar_overlap_.partial_dev != nullptr) { cudaFree(ar_overlap_.partial_dev); ar_overlap_.partial_dev = nullptr; }
}

std::int32_t* TextContext::prefill_input_dev(std::size_t slot, std::size_t ints) {
    const auto chunk = static_cast<std::size_t>(prefill_chunk_);
    if (slot >= kPrefillInputSlots) {
        throw std::logic_error("TextContext::prefill_input_dev: slot " + std::to_string(slot) +
                               " does not exist");
    }
    if (ints > prefill_input_slot_capacity_ints(slot, chunk)) {
        throw std::logic_error("TextContext::prefill_input_dev: slot " + std::to_string(slot) +
                               " needs " + std::to_string(ints) + " ints but holds " +
                               std::to_string(prefill_input_slot_capacity_ints(slot, chunk)) +
                               " (prefill chunk " + std::to_string(chunk) + ")");
    }
    if (prefill_in_dev_ == nullptr) {
        CUDA_CHECK(cudaMalloc(&prefill_in_dev_,
                              prefill_input_total_ints(chunk) * sizeof(std::int32_t)));
    }
    return prefill_in_dev_ + prefill_input_slot_offset_ints(slot, chunk);
}

void TextContext::set_linear_state_slots(std::int32_t current_slot,
                                         std::int32_t rewrite_checkpoint_slot) {
    if (current_slot < 0 || current_slot >= state_.slot_count() || rewrite_checkpoint_slot < 0 ||
        rewrite_checkpoint_slot >= state_.slot_count() || current_slot == rewrite_checkpoint_slot) {
        throw std::invalid_argument("TextContext Linear Attention slots are invalid");
    }
    linear_state_current_slot_            = current_slot;
    linear_state_rewrite_checkpoint_slot_ = rewrite_checkpoint_slot;
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("TextContext GDN state action has inconsistent records");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
}

namespace {

Tensor kvarn_positions_1d(const Tensor& positions, std::int32_t tokens) {
    if (positions.dtype != DType::I32 || positions.data == nullptr) {
        throw std::invalid_argument("KVarN positions must be I32");
    }
    if (positions.numel() != tokens) {
        throw std::invalid_argument("KVarN positions must cover T tokens");
    }
    if (positions.ne[0] == tokens && positions.ne[1] == 1 && positions.ne[2] == 1) {
        return positions.view({tokens});
    }
    if (positions.is_contiguous() && positions.ne[0] == tokens) { return positions.view({tokens}); }
    throw std::invalid_argument("KVarN positions must be a contiguous [T] sequence");
}

}

inline void mb_prefill_hash_emit(const char* tag, int base, int run, int fidx, int rank, int T,
                                 const Tensor& t, const void* lane_key, int cp, int tc, int tp,
                                 cudaStream_t stream) {
    static thread_local std::vector<unsigned char> buf;
    buf.resize(t.bytes());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(buf.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
    std::uint64_t h = 1469598103934665603ull;
    for (auto x : buf) { h ^= x; h *= 1099511628211ull; }
    std::fprintf(stderr, "[MB-PH] base=%d run=%d layer=%d rank=%d T=%d %s=%016llx lane=%p cp=%d tc=%d tp=%d\n",
                 base, run, fidx, rank, T, tag, (unsigned long long)h, lane_key, cp, tc, tp);
    std::fflush(stderr);
}

void TextContext::kvarn_attend_text(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const Tensor& positions, int fidx,
                                    ops::GqaExecutionEnvelope envelope, Tensor& out,
                                    cudaStream_t stream) {
    if (kvarn_text_ws_ == nullptr || fidx < 0 ||
        static_cast<std::size_t>(fidx) >= kvarn_text_ws_->text.size()) {
        throw std::logic_error("KVarN text workspace is not bound for this layer");
    }
    if (active_sequence_batch_ > 1) {
        throw std::logic_error("KVarN does not support multi-sequence batched GQA");
    }
    const std::int32_t T = q.ne[2];
    Tensor pos           = kvarn_positions_1d(positions, T);
    auto cache           = kv_.layer_view(static_cast<std::uint32_t>(fidx));
    if (cache.dtype != DType::KVARN_K4V2) {
        throw std::logic_error("KVarN text attend requires KVARN_K4V2 cache");
    }
    auto& layer = kvarn_text_ws_->text[static_cast<std::size_t>(fidx)];
    static const bool ph_enabled = std::getenv("STARLIGHT_MB_PREFILL_HASH") != nullptr;
    static thread_local std::uint32_t ph_last_base = 0xFFFFFFFFu;
    static thread_local int ph_count = 0;
    int ph_run = -1;
    if (ph_enabled && T > 8 && static_cast<std::int32_t>(text_kv_base_) > 0) {
        if (text_kv_base_ != ph_last_base) {
            ph_last_base = text_kv_base_;
            ph_count     = 0;
        }
        const int nl = static_cast<int>(kvarn_text_ws_->text.size());
        ph_run       = nl > 0 ? ph_count / nl : 0;
        ++ph_count;
        mb_prefill_hash_emit("q", static_cast<int>(text_kv_base_), ph_run, fidx, tp_rank_, T, q,
                             cache.block_table.data, layer.committed_pages, layer.tail_count,
                             layer.tile_page, stream);
        mb_prefill_hash_emit("k", static_cast<int>(text_kv_base_), ph_run, fidx, tp_rank_, T, k,
                             cache.block_table.data, layer.committed_pages, layer.tail_count,
                             layer.tile_page, stream);
        mb_prefill_hash_emit("v", static_cast<int>(text_kv_base_), ph_run, fidx, tp_rank_, T, v,
                             cache.block_table.data, layer.committed_pages, layer.tail_count,
                             layer.tile_page, stream);
        std::fprintf(stderr,
                     "[MB-PH-PTR] base=%d run=%d layer=%d rank=%d T=%d k=%p kb=%zu tile=%p tb=%zu "
                     "vld=%p vb=%zu pos=%p pb=%zu\n",
                     static_cast<int>(text_kv_base_), ph_run, fidx, tp_rank_, T, k.data,
                     k.bytes(), layer.k_tile.data, layer.k_tile.bytes(), layer.v_tile.data,
                     layer.v_tile.bytes(), positions.data,
                     static_cast<std::size_t>(positions.numel()) * 4);
        std::fflush(stderr);
        mb_prefill_hash_emit("p", static_cast<int>(text_kv_base_), ph_run, fidx, tp_rank_, T,
                             positions, cache.block_table.data, layer.committed_pages,
                             layer.tail_count, layer.tile_page, stream);
    }
    ops::gqa_kv_append_kvarn_and_commit(k, v, pos, layer, *kvarn_text_ws_, cache, fidx, stream);

    const std::int32_t need_pages =
        layer.tile_page >= 0 ? layer.tile_page + 1 : layer.committed_pages;
    if (kvarn_text_ws_->has_staged && need_pages <= kvarn_text_ws_->staged_pages) {
        if (layer.tail_count > 0 && layer.tile_page >= 0) {
            ops::gqa_kvarn_stage_from_tile(layer,
                                           kvarn_text_ws_->staged_text[static_cast<std::size_t>(fidx)],
                                           layer.tile_page, stream);
        }
        auto staged = ops::gqa_kvarn_staged_layer_view(*kvarn_text_ws_, fidx);
        ops::gqa_attention_cached(q, pos, kAttnScale, staged, envelope, work_, out, stream,
                                  ops::GqaKvarnTail{});
        return;
    }

    ops::GqaKvarnTail tail;
    tail.k_tile       = layer.k_tile.data;
    tail.v_tile       = layer.v_tile.data;
    tail.tail_count   = layer.tail_count;
    tail.packed_pages = layer.tile_page >= 0 ? layer.tile_page : layer.committed_pages;
    if (getenv("STARLIGHT_MB_DBG") && fidx == 0 && !seq_tail_dbg_) {
        seq_tail_dbg_ = true;
        float hk[4] = {0}, hv[4] = {0};
        CUDA_CHECK(cudaMemcpy(hk, layer.k_tile.data, 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv, layer.v_tile.data, 8, cudaMemcpyDeviceToHost));
        std::printf("[SEQ-TAIL] tail_count=%d committed=%d tile_page=%d k0=%.4f,%.4f v0=%.4f,%.4f\n",
                    layer.tail_count, layer.committed_pages, layer.tile_page, hk[0], hk[1], hv[0], hv[1]);
    }
    if (kvarn_text_ws_->has_staged) {
        tail.staged_k     = kvarn_text_ws_->staged_text[static_cast<std::size_t>(fidx)].k_pages.data;
        tail.staged_v     = kvarn_text_ws_->staged_text[static_cast<std::size_t>(fidx)].v_pages.data;
        tail.staged_pages = kvarn_text_ws_->staged_pages;
    }
    static const bool ph_xlite_pre =
        std::getenv("STARLIGHT_MB_PREFILL_XLITE") != nullptr;
    static std::atomic<unsigned long long> xl_seq_pre{0};
    unsigned long long myseq_pre = 0;
    if (ph_xlite_pre && T > 8 && static_cast<std::int32_t>(text_kv_base_) > 0) {
        myseq_pre = xl_seq_pre.fetch_add(1);
        static thread_local std::vector<unsigned char> xl_pre_buf;
        xl_pre_buf.resize(out.bytes());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(xl_pre_buf.data(), out.data, out.bytes(), cudaMemcpyDeviceToHost));
        std::uint64_t h = 1469598103934665603ull;
        for (auto x : xl_pre_buf) { h ^= x; h *= 1099511628211ULL; }
        std::fprintf(stderr, "[MB-PH-XL-PRE] base=%d layer=%d rank=%d T=%d seq=%llu lane=%p out_pre=%016llx\n",
                     static_cast<int>(text_kv_base_), fidx, tp_rank_, T, myseq_pre,
                     cache.block_table.data, (unsigned long long)h);
        std::fflush(stderr);
    }
    ops::gqa_attention_cached(q, pos, kAttnScale, cache, envelope, work_, out, stream, tail);
    if (ph_enabled && T > 8 && static_cast<std::int32_t>(text_kv_base_) > 0) {
        mb_prefill_hash_emit("o", static_cast<int>(text_kv_base_), ph_run, fidx, tp_rank_, T, out,
                             cache.block_table.data, layer.committed_pages, layer.tail_count,
                             layer.tile_page, stream);
    }
    static const bool ph_xlite =
        std::getenv("STARLIGHT_MB_PREFILL_XLITE") != nullptr;
    if (ph_xlite && T > 8 && static_cast<std::int32_t>(text_kv_base_) > 0) {
        static thread_local std::vector<unsigned char> xl_buf;
        static std::atomic<unsigned long long> xl_seq{0};
        const unsigned long long myseq = xl_seq.fetch_add(1);
        auto xl_hash = [&](const void* p, std::size_t n) {
            xl_buf.resize(n);
            CUDA_CHECK(cudaMemcpy(xl_buf.data(), p, n, cudaMemcpyDeviceToHost));
            std::uint64_t h = 1469598103934665603ull;
            for (std::size_t i = 0; i < n; ++i) {
                h ^= xl_buf[i];
                h *= 1099511628211ULL;
            }
            return h;
        };
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const unsigned long long h_out = xl_hash(out.data, out.bytes());
        const unsigned long long h_q   = xl_hash(q.data, q.bytes());
        const int tc = layer.tail_count < 0 ? 0 : (layer.tail_count > 64 ? 64 : layer.tail_count);
        std::uint64_t htk = 1469598103934665603ull, htv = htk;
        {
            xl_buf.resize(layer.k_tile.bytes() > layer.v_tile.bytes() ? layer.k_tile.bytes()
                                                                       : layer.v_tile.bytes());
            CUDA_CHECK(cudaMemcpy(xl_buf.data(), layer.k_tile.data, layer.k_tile.bytes(),
                                  cudaMemcpyDeviceToHost));
            const int D = layer.k_tile.ne[1], H = layer.k_tile.ne[2];
            for (int s = 0; s < tc; ++s) {
                for (int j = 0; j < D * H; ++j) {
                    const auto* e = xl_buf.data() + (s + 64 * j) * 2;
                    htk ^= e[0];
                    htk *= 1099511628211ULL;
                    htk ^= e[1];
                    htk *= 1099511628211ULL;
                }
            }
            CUDA_CHECK(cudaMemcpy(xl_buf.data(), layer.v_tile.data, layer.v_tile.bytes(),
                                  cudaMemcpyDeviceToHost));
            for (int hh = 0; hh < H; ++hh) {
                for (int s = 0; s < tc; ++s) {
                    const auto* seg = xl_buf.data() + (hh * D * 64 + s * D) * 2;
                    for (int d = 0; d < D; ++d) {
                        htv ^= seg[2 * d];
                        htv *= 1099511628211ULL;
                        htv ^= seg[2 * d + 1];
                        htv *= 1099511628211ULL;
                    }
                }
            }
        }
        std::fprintf(stderr,
                     "[MB-PH-XL] base=%d layer=%d rank=%d T=%d seq=%llu lane=%p "
                     "q=%016llx tk=%016llx tv=%016llx out=%016llx cp=%d tc=%d tp=%d\n",
                     static_cast<int>(text_kv_base_), fidx, tp_rank_, T, myseq,
                     cache.block_table.data, h_q, htk, htv, h_out, layer.committed_pages,
                     layer.tail_count, layer.tile_page);
        std::fflush(stderr);
    }
}

struct MbDecodeHashLayerCap {
    void* pinned       = nullptr;
    std::size_t cap    = 0;
    bool valid         = false;
    int step           = -1;
    int layer          = -1;
    int rank           = -1;
    int batch          = 0;
    int T              = 0;
    std::size_t q_bytes = 0, q_off = 0;
    std::size_t o_bytes = 0, o_off = 0;
    std::size_t k_bytes = 0, k_off = 0;
    std::size_t v_bytes = 0, v_off = 0;
    std::size_t tk_bytes = 0, tk_off = 0;
    std::size_t tv_bytes = 0, tv_off = 0;
    std::size_t ints_bytes = 0, ints_off = 0;
    int n_ints_lpp = 0, n_vc = 0, n_rows = 0, n_pos = 0;
    std::size_t lane_stride_q = 0, lane_stride_k = 0;
    int cp_[8] = {0}, tc_[8] = {0}, tp_[8] = {0};
    int tile_D = 256, tile_kvh = 2;
    bool pre_ok = false, out_ok = false;
    bool cm_wanted = false;
    const void* cm_kpages = nullptr;
    const void* cm_vpages = nullptr;
    const void* cm_scales = nullptr;
    const void* cm_btable = nullptr;
    const void* cm_rows   = nullptr;
    int cm_stride = 0, cm_nlayers = 0, cm_kvh = 0, cm_kb = 4, cm_vb = 2, cm_layer = 0;
    int cm_nrows = 0;
    int cm_cp_[8] = {0};
};
struct MbDecodeHashState {
    bool enabled = getenv("STARLIGHT_MB_DECODE_HASH") != nullptr;
    int last_step = -1;
    int req       = 0;
    std::vector<MbDecodeHashLayerCap> layers;
};
inline MbDecodeHashState& mb_decode_hash_state() {
    static thread_local MbDecodeHashState st;
    return st;
}

void TextContext::mb_decode_hash_flush(cudaStream_t stream) {
    MbDecodeHashState& st = mb_decode_hash_state();
    if (!st.enabled) { return; }
    if (decode_step_ == st.last_step) { return; }
    if (st.last_step >= 0) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto fnv = [](const unsigned char* p, std::size_t n) {
            std::uint64_t h = 1469598103934665603ull;
            for (std::size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
            return h;
        };
        for (auto& L : st.layers) {
            if (!L.pre_ok || L.step != st.last_step) { continue; }
            const auto* base = static_cast<const unsigned char*>(L.pinned);
            const int nb     = std::min(L.batch, 8);
            char qb[8][20] = {{0}}, ob[8][20] = {{0}}, kb[8][20] = {{0}}, vb[8][20] = {{0}};
            char tkb[8][20] = {{0}}, tvb[8][20] = {{0}};
            for (int b = 0; b < nb; ++b) {
                std::snprintf(qb[b], 20, "%016llx",
                              (unsigned long long)fnv(base + L.q_off + b * L.lane_stride_q,
                                                       L.lane_stride_q));
                if (L.out_ok) {
                    std::snprintf(ob[b], 20, "%016llx",
                                  (unsigned long long)fnv(base + L.o_off + b * L.lane_stride_q,
                                                           L.lane_stride_q));
                } else {
                    std::snprintf(ob[b], 20, "NOOUT");
                }
                std::snprintf(kb[b], 20, "%016llx",
                              (unsigned long long)fnv(base + L.k_off + b * L.lane_stride_k,
                                                       L.lane_stride_k));
                std::snprintf(vb[b], 20, "%016llx",
                              (unsigned long long)fnv(base + L.v_off + b * L.lane_stride_k,
                                                       L.lane_stride_k));
                const int tc = L.tc_[b] < 0 ? 0 : (L.tc_[b] > 64 ? 64 : L.tc_[b]);
                const std::size_t dkvh = static_cast<std::size_t>(L.tile_D) * L.tile_kvh;
                std::uint64_t hk = 1469598103934665603ull, hv = hk;
                const auto* tkp = base + L.tk_off + b * L.tk_bytes / (nb > 0 ? nb : 1);
                const auto* tvp = base + L.tv_off + b * L.tv_bytes / (nb > 0 ? nb : 1);
                for (int s = 0; s < tc; ++s) {
                    for (std::size_t j = 0; j < dkvh; ++j) {
                        const auto* e = tkp + (s + 64 * j) * 2;
                        hk ^= e[0];
                        hk *= 1099511628211ull;
                        hk ^= e[1];
                        hk *= 1099511628211ull;
                    }
                }
                for (int h = 0; h < L.tile_kvh; ++h) {
                    const auto* hp =
                        tvp + static_cast<std::size_t>(h) * L.tile_D * 64 * 2;
                    for (int s = 0; s < tc; ++s) {
                        const auto* seg = hp + static_cast<std::size_t>(s) * L.tile_D * 2;
                        for (int d = 0; d < L.tile_D; ++d) {
                            hv ^= seg[2 * d];
                            hv *= 1099511628211ull;
                            hv ^= seg[2 * d + 1];
                            hv *= 1099511628211ull;
                        }
                    }
                }
                std::snprintf(tkb[b], 20, "%016llx", (unsigned long long)hk);
                std::snprintf(tvb[b], 20, "%016llx", (unsigned long long)hv);
            }
            char mag[6][48] = {{0}};
            if (nb == 2) {
                auto b2f = [](std::uint16_t u) {
                    std::uint32_t x = static_cast<std::uint32_t>(u) << 16;
                    float f;
                    std::memcpy(&f, &x, 4);
                    return f;
                };
                const struct {
                    std::size_t off;
                    std::size_t stride;
                    char* dst;
                } arrs[4] = {{L.q_off, L.lane_stride_q, mag[0]},
                             {L.o_off, L.lane_stride_q, mag[1]},
                             {L.k_off, L.lane_stride_k, mag[2]},
                             {L.v_off, L.lane_stride_k, mag[3]}};
                for (int a = 0; a < 4; ++a) {
                    if (a == 1 && !L.out_ok) {
                        std::snprintf(arrs[a].dst, 48, "NOOUT");
                        continue;
                    }
                    const auto* p0 =
                        reinterpret_cast<const std::uint16_t*>(base + arrs[a].off);
                    const auto* p1 = reinterpret_cast<const std::uint16_t*>(
                        base + arrs[a].off + arrs[a].stride);
                    const std::size_t n = arrs[a].stride / 2;
                    double dmax = 0;
                    long ndiff = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        if (p0[i] == p1[i]) { continue; }
                        ++ndiff;
                        const float f0 = b2f(p0[i]), f1 = b2f(p1[i]);
                        double d = std::fabs((double)f0 - (double)f1);
                        if (!(d >= 0)) { d = 1e30; }
                        if (d > dmax) { dmax = d; }
                    }
                    std::snprintf(arrs[a].dst, 48, "%.3g/%ld", dmax, ndiff);
                }
                for (int tm = 0; tm < 2; ++tm) {
                    const int tc = L.tc_[0] < 0 ? 0 : (L.tc_[0] > 64 ? 64 : L.tc_[0]);
                    const int tc1 =
                        L.tc_[1] < 0 ? 0 : (L.tc_[1] > 64 ? 64 : L.tc_[1]);
                    const std::size_t dkvh =
                        static_cast<std::size_t>(L.tile_D) * L.tile_kvh;
                    const auto* t0 = base + (tm == 0 ? L.tk_off : L.tv_off);
                    const std::size_t lane_b =
                        (tm == 0 ? L.tk_bytes : L.tv_bytes) / (nb > 0 ? nb : 1);
                    const int tcn = tc < tc1 ? tc : tc1;
                    if (tc != tc1) {
                        std::snprintf(mag[4 + tm], 48, "TCCOUNT%dv%d", tc, tc1);
                        continue;
                    }
                    double dmax = 0;
                    long ndiff  = 0;
                    for (int s = 0; s < tcn; ++s) {
                        for (std::size_t j = 0; j < dkvh; ++j) {
                            std::uint16_t u0, u1;
                            if (tm == 0) {
                                const auto* e0 = t0 + (s + 64 * j) * 2;
                                const auto* e1 = e0 + lane_b;
                                std::memcpy(&u0, e0, 2);
                                std::memcpy(&u1, e1, 2);
                            } else {
                                const auto* e0 =
                                    t0 + (j / L.tile_D) * L.tile_D * 64 * 2 +
                                    static_cast<std::size_t>(s) * L.tile_D * 2 +
                                    (j % L.tile_D) * 2;
                                const auto* e1 = e0 + lane_b;
                                std::memcpy(&u0, e0, 2);
                                std::memcpy(&u1, e1, 2);
                            }
                            if (u0 == u1) { continue; }
                            ++ndiff;
                            double d = std::fabs((double)b2f(u0) - (double)b2f(u1));
                            if (!(d >= 0)) { d = 1e30; }
                            if (d > dmax) { dmax = d; }
                        }
                    }
                    std::snprintf(mag[4 + tm], 48, "%.3g/%ld", dmax, ndiff);
                }
            }
            const auto* ip = reinterpret_cast<const std::int32_t*>(base + L.ints_off);
            char lpp_s[128] = {0}, tdev_s[128] = {0}, vc_s[64] = {0}, rows_s[64] = {0},
                 pos_s[128] = {0};
            int o = 0;
            for (int b = 0; b < L.n_ints_lpp && o < 100; ++b) {
                o += std::snprintf(lpp_s + o, 100 - o, "%s%d", b ? "," : "", ip[b]);
            }
            o = 0;
            for (int b = 0; b < L.n_ints_lpp && o < 100; ++b) {
                o += std::snprintf(tdev_s + o, 100 - o, "%s%d", b ? "," : "",
                                   ip[L.n_ints_lpp + b]);
            }
            o = 0;
            for (int b = 0; b < L.n_vc && o < 50; ++b) {
                o += std::snprintf(vc_s + o, 50 - o, "%s%d", b ? "," : "",
                                   ip[2 * L.n_ints_lpp + b]);
            }
            o = 0;
            for (int b = 0; b < L.n_rows && o < 50; ++b) {
                o += std::snprintf(rows_s + o, 50 - o, "%s%d", b ? "," : "",
                                   ip[2 * L.n_ints_lpp + L.n_vc + b]);
            }
            o = 0;
            for (int b = 0; b < L.n_pos && o < 100; ++b) {
                o += std::snprintf(pos_s + o, 100 - o, "%s%d", b ? "," : "",
                                   ip[2 * L.n_ints_lpp + L.n_vc + L.n_rows + b]);
            }
            std::fprintf(stderr,
                         "[MB-DH] req=%d step=%d layer=%d rank=%d batch=%d T=%d "
                         "q={%s,%s} o={%s,%s} kin={%s,%s} vin={%s,%s} "
                         "tk={%s,%s} tv={%s,%s} dq={%s} do={%s} dk={%s} dv={%s} "
                         "dtk={%s} dtv={%s} cp={%d,%d} tc={%d,%d} tp={%d,%d} "
                         "lpp={%s} tdev={%s} vc={%s} rows={%s} pos={%s}\n",
                         st.req, L.step, L.layer, L.rank, L.batch, L.T, qb[0], qb[1], ob[0],
                         ob[1], kb[0], kb[1], vb[0], vb[1], tkb[0], tkb[1], tvb[0], tvb[1],
                         mag[0], mag[1], mag[2], mag[3], mag[4], mag[5], L.cp_[0], L.cp_[1],
                         L.tc_[0], L.tc_[1], L.tp_[0], L.tp_[1], lpp_s, tdev_s, vc_s, rows_s,
                         pos_s);
        }
        static thread_local std::vector<unsigned char> cm_buf;
        static thread_local std::vector<std::int32_t> cm_ids;
        for (auto& L : st.layers) {
            if (!L.pre_ok || !L.cm_wanted || L.step != st.last_step || L.step > 2) { continue; }
            const int nb = std::min(L.batch, 8);
            std::vector<std::int32_t> rows_h(static_cast<std::size_t>(L.cm_nrows));
            CUDA_CHECK(cudaMemcpy(rows_h.data(), L.cm_rows,
                                  rows_h.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            const std::size_t kb_bytes = static_cast<std::size_t>(2048) * L.cm_kb;
            const std::size_t vb_bytes = static_cast<std::size_t>(2048) * L.cm_vb;
            for (int b = 0; b < nb; ++b) {
                const int row = (b < L.cm_nrows) ? rows_h[static_cast<std::size_t>(b)] : b;
                const int cp =
                    L.cm_cp_[b] < 0 ? 0 : (L.cm_cp_[b] > L.cm_stride ? L.cm_stride : L.cm_cp_[b]);
                if (cp <= 0) { continue; }
                cm_ids.resize(static_cast<std::size_t>(cp));
                CUDA_CHECK(cudaMemcpy(
                    cm_ids.data(),
                    static_cast<const char*>(L.cm_btable) +
                        static_cast<std::int64_t>(row) * L.cm_stride * 4,
                    static_cast<std::size_t>(cp) * 4, cudaMemcpyDeviceToHost));
                for (int p = 0; p < cp; ++p) {
                    const int phys = cm_ids[static_cast<std::size_t>(p)];
                    if (phys < 0) { continue; }
                    std::uint64_t hk = 1469598103934665603ull, hv = hk, hs = hk;
                    for (int h = 0; h < L.cm_kvh; ++h) {
                        const std::size_t k_off =
                            (static_cast<std::size_t>(phys) * L.cm_kvh + h) * kb_bytes;
                        const std::size_t v_off =
                            (static_cast<std::size_t>(phys) * L.cm_kvh + h) * vb_bytes;
                        cm_buf.resize(kb_bytes > vb_bytes ? kb_bytes : vb_bytes);
                        CUDA_CHECK(cudaMemcpy(cm_buf.data(),
                                              static_cast<const char*>(L.cm_kpages) + k_off,
                                              kb_bytes, cudaMemcpyDeviceToHost));
                        for (std::size_t i = 0; i < kb_bytes; ++i) {
                            hk ^= cm_buf[i];
                            hk *= 1099511628211ull;
                        }
                        CUDA_CHECK(cudaMemcpy(cm_buf.data(),
                                              static_cast<const char*>(L.cm_vpages) + v_off,
                                              vb_bytes, cudaMemcpyDeviceToHost));
                        for (std::size_t i = 0; i < vb_bytes; ++i) {
                            hv ^= cm_buf[i];
                            hv *= 1099511628211ull;
                        }
                        const std::int64_t sc_off =
                            1152 * (static_cast<std::int64_t>(L.cm_layer) +
                                    static_cast<std::int64_t>(L.cm_nlayers) *
                                        (h + static_cast<std::int64_t>(L.cm_kvh) * phys));
                        cm_buf.resize(1152 * 2);
                        CUDA_CHECK(cudaMemcpy(cm_buf.data(),
                                              static_cast<const char*>(L.cm_scales) + sc_off * 2,
                                              1152 * 2, cudaMemcpyDeviceToHost));
                        for (std::size_t i = 0; i < 1152 * 2; ++i) {
                            hs ^= cm_buf[i];
                            hs *= 1099511628211ull;
                        }
                    }
                    std::fprintf(stderr,
                                 "[MB-DH-CM] req=%d step=%d layer=%d rank=%d lane=%d page=%d "
                                 "phys=%d ck=%016llx cv=%016llx sc=%016llx\n",
                                 st.req, L.step, L.layer, L.rank, b, p, phys,
                                 (unsigned long long)hk, (unsigned long long)hv,
                                 (unsigned long long)hs);
                }
            }
            L.cm_wanted = false;
        }
        for (auto& L : st.layers) {
            if (L.step == st.last_step) {
                L.pre_ok    = false;
                L.out_ok    = false;
                L.cm_wanted = false;
            }
        }
        std::fflush(stderr);
    }
    if (st.last_step >= 0 && decode_step_ < st.last_step) { ++st.req; }
    st.last_step = decode_step_;
}

void TextContext::mb_decode_hash_capture_pre(const Tensor& q, const Tensor& k,
                                             const Tensor& v, const Tensor& positions,
                                             const Tensor& valid_columns,
                                             const Tensor& kv_table_rows,
                                             const PagedKVBatchLayerView& bcache, int fidx,
                                             int batch, cudaStream_t stream) {
    MbDecodeHashState& st = mb_decode_hash_state();
    if (!st.enabled) { return; }
    const int T = q.ne[2];
    if (T > 8) { return; }
    if (fidx < 0) { return; }
    if (static_cast<std::size_t>(fidx) >= st.layers.size()) { st.layers.resize(fidx + 1); }
    MbDecodeHashLayerCap& L = st.layers[fidx];
    const std::size_t lane_q = static_cast<std::size_t>(q.ne[0]) * q.ne[1] * T * 2;
    const std::size_t full_q = lane_q * batch;
    const std::size_t lane_k = static_cast<std::size_t>(k.ne[0]) * k.ne[1] * T * 2;
    const std::size_t full_k = lane_k * batch;
    std::size_t tk_tot = 0, tv_tot = 0;
    for (int b = 0; b < batch && b < 8; ++b) {
        const auto& t = kvarn_lane_ws_[b].text[static_cast<std::size_t>(fidx)];
        tk_tot += t.k_tile.bytes();
        tv_tot += t.v_tile.bytes();
    }
    const int n_lpp  = kvarn_batch_ > 0 ? kvarn_batch_ : batch;
    const int n_vc   = static_cast<int>(valid_columns.numel());
    const int n_rows = static_cast<int>(kv_table_rows.numel());
    const int n_pos  = static_cast<int>(positions.numel());
    const std::size_t ints_b =
        (static_cast<std::size_t>(2 * n_lpp + n_vc + n_rows + n_pos)) * 4;
    const std::size_t need = full_q + full_q + full_k + full_k + tk_tot + tv_tot + ints_b;
    if (L.cap < need) {
        if (L.pinned != nullptr) { CUDA_CHECK(cudaFreeHost(L.pinned)); }
        CUDA_CHECK(cudaMallocHost(&L.pinned, need));
        L.cap = need;
    }
    auto* dst = static_cast<unsigned char*>(L.pinned);
    L.q_off = 0;
    L.o_off = L.q_off + full_q;
    L.k_off = L.o_off + full_q;
    L.v_off = L.k_off + full_k;
    L.tk_off = L.v_off + full_k;
    L.tv_off = L.tk_off + tk_tot;
    L.ints_off = L.tv_off + tv_tot;
    L.q_bytes = full_q;
    L.o_bytes = full_q;
    L.k_bytes = full_k;
    L.v_bytes = full_k;
    L.tk_bytes = tk_tot;
    L.tv_bytes = tv_tot;
    L.ints_bytes = ints_b;
    L.lane_stride_q = lane_q;
    L.lane_stride_k = lane_k;
    L.n_ints_lpp = n_lpp;
    L.n_vc = n_vc;
    L.n_rows = n_rows;
    L.n_pos = n_pos;
    CUDA_CHECK(cudaMemcpyAsync(dst + L.q_off, q.data, full_q, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(dst + L.k_off, k.data, full_k, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(dst + L.v_off, v.data, full_k, cudaMemcpyDeviceToHost, stream));
    std::size_t tk_o = 0, tv_o = 0;
    for (int b = 0; b < batch && b < 8; ++b) {
        const auto& t = kvarn_lane_ws_[b].text[static_cast<std::size_t>(fidx)];
        CUDA_CHECK(cudaMemcpyAsync(dst + L.tk_off + tk_o, t.k_tile.data, t.k_tile.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        tk_o += t.k_tile.bytes();
        CUDA_CHECK(cudaMemcpyAsync(dst + L.tv_off + tv_o, t.v_tile.data, t.v_tile.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        tv_o += t.v_tile.bytes();
    }
    auto* ip = reinterpret_cast<std::int32_t*>(dst + L.ints_off);
    if (kvarn_lpp_dev_ != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(ip, kvarn_lpp_dev_, static_cast<std::size_t>(n_lpp) * 4,
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (kvarn_lane_tail_dev_ != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(ip + n_lpp, kvarn_lane_tail_dev_,
                                   static_cast<std::size_t>(n_lpp) * 4,
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(ip + 2 * n_lpp, valid_columns.data,
                               static_cast<std::size_t>(n_vc) * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(ip + 2 * n_lpp + n_vc, kv_table_rows.data,
                               static_cast<std::size_t>(n_rows) * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(ip + 2 * n_lpp + n_vc + n_rows, positions.data,
                               static_cast<std::size_t>(n_pos) * 4, cudaMemcpyDeviceToHost,
                               stream));
    for (int b = 0; b < batch && b < 8; ++b) {
        const auto& t = kvarn_lane_ws_[b].text[static_cast<std::size_t>(fidx)];
        L.cp_[b] = t.committed_pages;
        L.tc_[b] = t.tail_count;
        L.tp_[b] = t.tile_page;
        L.cm_cp_[b] = t.committed_pages;
        if (b == 0) {
            L.tile_D   = t.k_tile.ne[1];
            L.tile_kvh = t.k_tile.ne[2];
        }
    }
    L.cm_wanted  = (decode_step_ <= 2);
    L.cm_kpages  = bcache.k_pages.data;
    L.cm_vpages  = bcache.v_pages.data;
    L.cm_scales  = bcache.kvarn_scale_pages.data;
    L.cm_btable  = bcache.block_tables.data;
    L.cm_rows    = kv_table_rows.data;
    L.cm_stride  = bcache.block_tables.ne[0];
    L.cm_nlayers = bcache.kvarn_scale_pages.ne[0];
    L.cm_kvh     = bcache.num_kv_heads;
    L.cm_kb      = bcache.kvarn_k_bits <= 0 ? 4 : bcache.kvarn_k_bits;
    L.cm_vb      = bcache.kvarn_v_bits <= 0 ? 2 : bcache.kvarn_v_bits;
    L.cm_layer   = bcache.kvarn_layer;
    L.cm_nrows   = static_cast<int>(kv_table_rows.numel());
    L.pre_ok = true;
    L.out_ok = false;
    L.step   = decode_step_;
    L.layer  = fidx;
    L.rank   = tp_rank_;
    L.batch  = batch;
    L.T      = T;
}

void TextContext::mb_decode_hash_capture_post(const Tensor& out, int fidx, int batch,
                                              cudaStream_t stream) {
    MbDecodeHashState& st = mb_decode_hash_state();
    if (!st.enabled) { return; }
    if (fidx < 0 || static_cast<std::size_t>(fidx) >= st.layers.size()) { return; }
    MbDecodeHashLayerCap& L = st.layers[fidx];
    if (!L.pre_ok || L.step != decode_step_ || L.layer != fidx || L.batch != batch) { return; }
    if (out.data == nullptr || L.o_bytes == 0) { return; }
    CUDA_CHECK(cudaMemcpyAsync(static_cast<unsigned char*>(L.pinned) + L.o_off, out.data,
                               L.o_bytes, cudaMemcpyDeviceToHost, stream));
    L.out_ok = true;
}

void TextContext::kvarn_attend_text_batched(const Tensor& q, const Tensor& k, const Tensor& v,
                                            const Tensor& positions, const Tensor& valid_columns,
                                            const Tensor& kv_table_rows, int fidx,
                                            ops::GqaExecutionEnvelope envelope, Tensor& out,
                                            cudaStream_t stream) {
    const int batch = q.ne[3];
    mb_decode_hash_flush(stream);
    if (kvarn_lane_ws_ == nullptr || kvarn_batch_ < batch) {
        throw std::logic_error("KVarN batched workspaces are not bound (set_kvarn_batched_workspaces)");
    }
    if (batch_text_kv_ == nullptr) {
        throw std::logic_error("KVarN batched attend requires the batch cache view");
    }
    const auto bcache = batch_text_kv_->batch_layer_view(static_cast<std::uint32_t>(fidx));
    if (bcache.dtype != DType::KVARN_K4V2) {
        throw std::logic_error("KVarN batched attend requires a KVARN_K4V2 cache");
    }
    if (getenv("STARLIGHT_MB_SYNC_ATTEND")) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
    static const bool skip_append = getenv("STARLIGHT_MB_SKIP_APPEND") != nullptr;
    if (!skip_append) {
        validate_batch_lane_ids(batch);
        ops::gqa_kv_append_kvarn_batched(k, v, positions, kvarn_lane_ws_, batch, bcache, fidx,
                                         nullptr, stream,
                                         kvarn_batch_host_pos_, kvarn_batch_lane_ids_);
    }
    const int maxlane = kvarn_batch_;
    std::vector<std::int32_t> packed(static_cast<std::size_t>(maxlane), 0);
    for (int b = 0; b < maxlane; ++b) {
        packed[static_cast<std::size_t>(b)] =
            kvarn_lane_ws_[static_cast<std::size_t>(b)].text[static_cast<std::size_t>(fidx)].committed_pages;
    }
    if (kvarn_lane_packed_pages_dev_ == nullptr) {
        if (kvarn_lpp_own_ == nullptr || kvarn_lpp_bytes_ < static_cast<std::size_t>(maxlane) * 4) {
            kvarn_lpp_own_   = static_cast<std::int32_t*>(
                work_.alloc(DType::I32, {std::max(maxlane, 16)}).data);
            kvarn_lpp_bytes_ = static_cast<std::size_t>(std::max(maxlane, 16)) * 4;
        }
        kvarn_lpp_dev_ = kvarn_lpp_own_;
    } else {
        kvarn_lpp_dev_ = kvarn_lane_packed_pages_dev_;
    }
    if (getenv("STARLIGHT_MB_DBG") && decode_step_ == 1 && fidx == 0) {
        std::fprintf(stderr, "[MB-LPP] scheduler_dev=%p own=%p batch=%d packed0=%d packed1=%d\n",
                     (void*)kvarn_lane_packed_pages_dev_, (void*)kvarn_lpp_own_, batch,
                     packed[0], packed[std::min(1, batch - 1)]);
    }
    if (getenv("STARLIGHT_MB_SYNC_LPP")) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
    {
        std::int32_t* pin = kvarn_publish_pin(0);
        std::memcpy(pin, packed.data(), static_cast<std::size_t>(maxlane) * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpyAsync(kvarn_lpp_dev_, pin,
                                   static_cast<std::size_t>(maxlane) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    std::vector<std::int32_t> tailc(static_cast<std::size_t>(maxlane), 0);
    for (int b = 0; b < maxlane; ++b) {
        tailc[static_cast<std::size_t>(b)] =
            kvarn_lane_ws_[static_cast<std::size_t>(b)].text[static_cast<std::size_t>(fidx)].tail_count;
    }
    if (getenv("STARLIGHT_MB_TAILDBG") && kvarn_batch_host_pos_ != nullptr) {
        const int width = k.ne[2];
        for (int b = 0; b < batch && b < maxlane; ++b) {
            const std::size_t lane = static_cast<std::size_t>(
                kvarn_batch_lane_ids_ != nullptr ? kvarn_batch_lane_ids_[b] : b);
            const int window = kvarn_batch_host_pos_[static_cast<std::size_t>(b) * width +
                                                     (width - 1)] + 1;
            const int pkd = packed[lane];
            int tb = window - pkd * 64;
            tb = tb < 0 ? 0 : (tb > 64 ? 64 : tb);
            if (tb != tailc[lane]) {
                std::fprintf(stderr,
                             "[TAILDBG] MISMATCH step=%d layer=%d lane=%zu window=%d packed=%d "
                             "derived=%d published=%d delta=%d\n",
                             decode_step_, fidx, lane, window, pkd, tb, tailc[lane],
                             tb - tailc[lane]);
            }
        }
    }
    {
        std::int32_t* pin = kvarn_publish_pin(16);
        std::memcpy(pin, tailc.data(), static_cast<std::size_t>(maxlane) * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpyAsync(kvarn_lane_tail_dev_, pin,
                                   static_cast<std::size_t>(maxlane) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }

    if (getenv("STARLIGHT_MB_DBG") && fidx == 0) {
        std::int32_t tc_l[8] = {0}, cp_l[8] = {0}, tp_l[8] = {0};
        for (int b = 0; b < batch && b < 8; ++b) {
            const auto& t = kvarn_lane_ws_[b].text[static_cast<std::size_t>(fidx)];
            tc_l[b] = t.tail_count; cp_l[b] = t.committed_pages; tp_l[b] = t.tile_page;
        }
        std::int32_t lpp_h[8] = {0};
        CUDA_CHECK(cudaMemcpy(lpp_h, kvarn_lpp_dev_,
                              static_cast<std::size_t>(std::min(batch, 8)) * sizeof(std::int32_t),
                              cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "[ATTEND] step=%d layer=%d batch=%d "
                             "tc={%d,%d} cp={%d,%d} tp={%d,%d} lpp={%d,%d} "
                             "tail_k=%p tail_v=%p lppdev=%p btable=%p bt_ne=(%d,%d)\n",
                     decode_step_, fidx, batch, tc_l[0], tc_l[1], cp_l[0], cp_l[1],
                     tp_l[0], tp_l[1], lpp_h[0], lpp_h[1],
                     kvarn_lane_ws_[0].text[static_cast<std::size_t>(fidx)].k_tile.data,
                     kvarn_lane_ws_[0].text[static_cast<std::size_t>(fidx)].v_tile.data,
                     (void*)kvarn_lpp_dev_, (void*)bcache.block_tables.data,
                     bcache.block_tables.ne[0], bcache.block_tables.ne[1]);
    }
    static const int att_read_step = getenv("STARLIGHT_MB_CAPTURE_STEP")
                                         ? atoi(getenv("STARLIGHT_MB_CAPTURE_STEP")) : 16;
    if (getenv("STARLIGHT_MB_DBG") && decode_step_ == att_read_step) {
        const std::int32_t table_stride = static_cast<std::int32_t>(bcache.block_tables.ne[0]);
        for (int b = 0; b < batch; ++b) {
            std::int32_t phys = -1;
            CUDA_CHECK(cudaMemcpy(&phys,
                                  static_cast<const char*>(bcache.block_tables.data) +
                                      static_cast<std::int64_t>(b) * table_stride * 4,
                                  sizeof(phys), cudaMemcpyDeviceToHost));
            const int n_layers = static_cast<std::int32_t>(bcache.kvarn_scale_pages.ne[0]);
            const std::int64_t code_off =
                (static_cast<std::int64_t>(phys) * 2 + 0) * 8192;
            const std::int64_t scale_off =
                1152 * (static_cast<std::int64_t>(fidx) +
                        static_cast<std::int64_t>(n_layers) * (0 + 2 * phys));
            std::vector<unsigned char> kb(8192);
            std::vector<float> sf(1152);
            CUDA_CHECK(cudaMemcpy(kb.data(), static_cast<const char*>(bcache.k_pages.data) + code_off,
                                  8192, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sf.data(), static_cast<const char*>(bcache.kvarn_scale_pages.data) +
                                       scale_off * 2, 1152 * 2, cudaMemcpyDeviceToHost));
            unsigned long long h1 = 1469598103934665603ull, h3 = h1;
            for (auto x : kb) { h1 = (h1 ^ x) * 1099511628211ull; }
            const auto* sb = reinterpret_cast<const unsigned char*>(sf.data());
            for (std::size_t i = 0; i < 1152 * 2; ++i) { h3 = (h3 ^ sb[i]) * 1099511628211ull; }
            std::fprintf(stderr, "[ATT-READ] rank=%d step=%d lane=%d layer=%d phys=%d khash=%016llx "
                                 "shash=%016llx kbase=%p lbase=%p\n",
                         tp_rank_, decode_step_, b, fidx, phys, h1, h3,
                         (void*)bcache.k_pages.data, (void*)bcache.kvarn_scale_pages.data);
        }
    }
    if (getenv("STARLIGHT_MB_DBG") && fidx == 0 && decode_step_ >= 15 && tail_dbg_count_ < 4) {
        ++tail_dbg_count_;
        for (int b = 0; b < batch; ++b) {
            float hk[8] = {0}, hv[8] = {0};
            const auto& t = kvarn_lane_ws_[b].text[static_cast<std::size_t>(fidx)];
            CUDA_CHECK(cudaMemcpy(hk, t.k_tile.data, 8 * sizeof(float) / 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hv, t.v_tile.data, 8 * sizeof(float) / 2, cudaMemcpyDeviceToHost));
            std::int32_t tc = t.tail_count, cp = t.committed_pages, tp2 = t.tile_page;
            std::printf("[MB-TAIL] rank=%d step=%d lane%d tail_count=%d committed=%d tile_page=%d "
                        "packed=%d k_tile_ptr=%p k0=%.4f,%.4f v0=%.4f,%.4f\n",
                        tp_rank_, decode_step_, b, tc, cp, tp2, packed[b],
                        t.k_tile.data, hk[0], hk[1], hv[0], hv[1]);
        }
    }
    static const bool seq_attend = getenv("STARLIGHT_MB_SEQ_ATTEND") != nullptr;
    if (seq_attend) {
        std::vector<std::int32_t> row_h(static_cast<std::size_t>(batch));
        CUDA_CHECK(cudaMemcpy(row_h.data(), kv_table_rows.data,
                              static_cast<std::size_t>(batch) * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int b = 0; b < batch; ++b) {
            const auto& t = kvarn_lane_ws_[static_cast<std::size_t>(b)].text[static_cast<std::size_t>(fidx)];
            ops::GqaKvarnTail lane_tail;
            lane_tail.k_tile       = t.k_tile.data;
            lane_tail.v_tile       = t.v_tile.data;
            lane_tail.tail_count   = t.tail_count;
            lane_tail.packed_pages = t.committed_pages;
            PagedKVLayerView lane_view;
            lane_view.k_pages           = bcache.k_pages;
            lane_view.v_pages           = bcache.v_pages;
            lane_view.kvarn_scale_pages = bcache.kvarn_scale_pages;
            lane_view.block_table       = Tensor(
                static_cast<char*>(bcache.block_tables.data) +
                    static_cast<std::int64_t>(row_h[static_cast<std::size_t>(b)]) *
                        static_cast<std::int64_t>(bcache.block_tables.ne[0]) * 4,
                DType::I32, {static_cast<std::int32_t>(bcache.block_tables.ne[0])});
            lane_view.head_dim     = bcache.head_dim;
            lane_view.num_kv_heads = bcache.num_kv_heads;
            lane_view.dtype        = bcache.dtype;
            lane_view.quant_group  = bcache.quant_group;
            lane_view.kvarn_layer  = bcache.kvarn_layer;
            Tensor q_l(q.data ? static_cast<char*>(q.data) +
                                  static_cast<std::int64_t>(b) * q.ne[0] * q.ne[1] * q.ne[2] * 2
                              : nullptr,
                       DType::BF16, {q.ne[0], q.ne[1], q.ne[2]});
            Tensor p_l(positions.data
                           ? static_cast<char*>(positions.data) +
                                 static_cast<std::int64_t>(b) * positions.ne[0] * 4
                           : nullptr,
                       DType::I32, {positions.ne[0]});
            Tensor o_l = work_.alloc(DType::BF16, {q.ne[0], q.ne[1], q.ne[2]});
            ops::gqa_attention_cached(q_l, p_l, kAttnScale, lane_view, envelope, work_, o_l,
                                      stream, lane_tail);
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<char*>(out.data) +
                    static_cast<std::int64_t>(b) * out.ne[0] * out.ne[1] * out.ne[2] * 2,
                o_l.data, static_cast<std::size_t>(out.ne[0]) * out.ne[1] * out.ne[2] * 2,
                cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    ops::GqaKvarnTail tail;
    tail.k_tile             = kvarn_lane_ws_[0].text[static_cast<std::size_t>(fidx)].k_tile.data;
    tail.v_tile             = kvarn_lane_ws_[0].text[static_cast<std::size_t>(fidx)].v_tile.data;
    tail.packed_pages       = 0;
    tail.tail_count         = 0;
    tail.lane_packed_pages  = kvarn_lpp_dev_;
    tail.lane_tail_counts   = kvarn_lane_tail_dev_;
    tail.tail_batch_elems   = kvarn_tail_elems_;
    tail.lane_table_rows    = kv_table_rows.data;
    tail.lane_valid_columns = valid_columns.data;
    tail.batch_size         = batch;
    static const int capture_step = getenv("STARLIGHT_MB_CAPTURE_STEP")
                                        ? atoi(getenv("STARLIGHT_MB_CAPTURE_STEP")) : 16;
    static std::vector<int> capture_step_list = [] {
        std::vector<int> out;
        if (const char* e = getenv("STARLIGHT_MB_CAPTURE_STEPS")) {
            const char* p = e;
            while (*p != '\0') {
                char* end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) { break; }
                out.push_back(static_cast<int>(v));
                p = (*end == ',') ? end + 1 : end;
            }
        }
        return out;
    }();
    const bool capture_multi = !capture_step_list.empty();
    const bool capture_hit = capture_multi
        ? std::find(capture_step_list.begin(), capture_step_list.end(), decode_step_) !=
              capture_step_list.end()
        : decode_step_ == capture_step;
    if (getenv("STARLIGHT_MB_CAPTURE") != nullptr && fidx == 0 && capture_hit && tp_rank_ == 0) {
        const std::string base_dir = getenv("STARLIGHT_MB_CAPTURE_DIR")
                                        ? getenv("STARLIGHT_MB_CAPTURE_DIR") : "/tmp/mbcap";
        const std::string dir = capture_multi ? base_dir + "/s" + std::to_string(decode_step_)
                                              : base_dir;
        const bool dir_logged = (system(("mkdir -p " + dir).c_str()), true);
        (void)dir_logged;
        static std::vector<int> captured_steps;
        const bool first_capture_here =
            std::find(captured_steps.begin(), captured_steps.end(), decode_step_) ==
            captured_steps.end();
        auto dump = [&](const char* name, const void* p, std::size_t bytes) {
            std::string path = dir + "/" + name;
            FILE* fp = fopen(path.c_str(), "wb");
            if (fp != nullptr) {
                void* h = malloc(bytes);
                CUDA_CHECK(cudaMemcpyAsync(h, p, bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fwrite(h, 1, bytes, fp);
                free(h);
                fclose(fp);
            }
        };
        static bool cap_once = false;
        if (!cap_once || first_capture_here) {
            cap_once = true;
            captured_steps.push_back(decode_step_);
            const auto& l0 = kvarn_lane_ws_[0].text[static_cast<std::size_t>(fidx)];
            dump("q.bin", q.data, static_cast<std::size_t>(q.ne[0]) * q.ne[1] * q.ne[2] * q.ne[3] * 2);
            dump("pos.bin", positions.data, static_cast<std::size_t>(positions.numel()) * 4);
            dump("vc.bin", valid_columns.data, static_cast<std::size_t>(valid_columns.numel()) * 4);
            dump("rows.bin", kv_table_rows.data, static_cast<std::size_t>(kv_table_rows.numel()) * 4);
            dump("kpage0.bin", bcache.k_pages.data, bcache.k_pages.bytes());
            dump("vpage0.bin", bcache.v_pages.data, bcache.v_pages.bytes());
            dump("scales_l0.bin", bcache.kvarn_scale_pages.data,
                 bcache.kvarn_scale_pages.bytes());
            dump("tail_k.bin", l0.k_tile.data, l0.k_tile.bytes() * 2);
            dump("tail_v.bin", l0.v_tile.data, l0.v_tile.bytes() * 2);
            dump("kin.bin", k.data, static_cast<std::size_t>(k.ne[0]) * k.ne[1] * k.ne[2] *
                                        k.ne[3] * 2);
            dump("vin.bin", v.data, static_cast<std::size_t>(v.ne[0]) * v.ne[1] * v.ne[2] *
                                        v.ne[3] * 2);
            dump("bt.bin", bcache.block_tables.data,
                 static_cast<std::size_t>(bcache.block_tables.ne[0]) *
                     static_cast<std::size_t>(bcache.block_tables.ne[1]) * 4);
            dump("lpp.bin", kvarn_lpp_dev_, 8);
            struct { int stride; int phys; int cap; float scale; int layer; int tail_elems; int batch; } scalars = {
                1152 * static_cast<std::int32_t>(bcache.kvarn_scale_pages.ne[0]),
                static_cast<std::int32_t>(bcache.k_pages.ne[3]),
                static_cast<std::int32_t>(envelope.max_visible_keys), kAttnScale,
                static_cast<std::int32_t>(bcache.kvarn_layer),
                static_cast<std::int32_t>(kvarn_tail_elems_), batch};
            dump("scalars.bin", &scalars, sizeof(scalars));
            std::fprintf(stderr, "[MB-CAP] captured kernel inputs to %s (batch=%d window0=%d "
                                 "stride=%d phys=%d cap=%d)\n",
                         dir.c_str(), batch, decode_step_ + 1, scalars.stride, scalars.phys,
                         scalars.cap);
        }
    }
    mb_decode_hash_capture_pre(q, k, v, positions, valid_columns, kv_table_rows, bcache, fidx,
                               batch, stream);
    ops::gqa_attention_cached_batched(q, positions, kAttnScale, valid_columns, kv_table_rows,
                                      bcache, envelope, work_, out, tail, stream);
    mb_decode_hash_capture_post(out, fidx, batch,
                                stream);
}

void TextContext::kvarn_attend_mtp(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& positions, ops::GqaExecutionEnvelope envelope,
                                   Tensor& out, cudaStream_t stream) {
    if (kvarn_mtp_ws_ == nullptr || !kvarn_mtp_ws_->has_mtp) {
        throw std::logic_error("KVarN MTP workspace is not bound");
    }
    if (active_sequence_batch_ > 1) {
        throw std::logic_error("KVarN does not support multi-sequence batched GQA");
    }
    const std::int32_t T = q.ne[2];
    Tensor pos           = kvarn_positions_1d(positions, T);
    auto cache           = mtp_kv_.layer_view(0);
    if (cache.dtype != DType::KVARN_K4V2) {
        throw std::logic_error("KVarN MTP attend requires KVARN_K4V2 cache");
    }
    ops::gqa_kv_append_kvarn_and_commit(k, v, pos, kvarn_mtp_ws_->mtp, *kvarn_mtp_ws_, cache, 0,
                                        stream);
    const auto& layer = kvarn_mtp_ws_->mtp;
    const std::int32_t need_pages =
        layer.tile_page >= 0 ? layer.tile_page + 1 : layer.committed_pages;
    if (kvarn_mtp_ws_->has_staged && need_pages <= kvarn_mtp_ws_->staged_pages) {
        if (layer.tail_count > 0 && layer.tile_page >= 0) {
            ops::gqa_kvarn_stage_from_tile(layer, kvarn_mtp_ws_->staged_mtp, layer.tile_page,
                                          stream);
        }
        auto staged = ops::gqa_kvarn_staged_layer_view(*kvarn_mtp_ws_, -1);
        ops::gqa_attention_cached(q, pos, kAttnScale, staged, envelope, work_, out, stream,
                                  ops::GqaKvarnTail{});
        return;
    }
    ops::GqaKvarnTail tail;
    tail.k_tile       = layer.k_tile.data;
    tail.v_tile       = layer.v_tile.data;
    tail.tail_count   = layer.tail_count;
    tail.packed_pages = layer.tile_page >= 0 ? layer.tile_page : layer.committed_pages;
    if (kvarn_mtp_ws_->has_staged) {
        tail.staged_k     = kvarn_mtp_ws_->staged_mtp.k_pages.data;
        tail.staged_v     = kvarn_mtp_ws_->staged_mtp.v_pages.data;
        tail.staged_pages = kvarn_mtp_ws_->staged_pages;
    }
    ops::gqa_attention_cached(q, pos, kAttnScale, cache, envelope, work_, out, stream, tail);
}

void TextContext::kvarn_attend_mtp_batched(const Tensor& q, const Tensor& k, const Tensor& v,
                                           const Tensor& positions, const Tensor& valid_columns,
                                           const Tensor& kv_table_rows,
                                           ops::GqaExecutionEnvelope envelope, Tensor& out,
                                           cudaStream_t stream) {
    const int batch = q.ne[3];
    if (kvarn_lane_ws_ == nullptr || kvarn_batch_ < batch) {
        throw std::logic_error("KVarN batched workspaces are not bound (set_kvarn_batched_workspaces)");
    }
    if (kvarn_mtp_lpp_dev_ == nullptr || batch_mtp_kv_ == nullptr) {
        throw std::logic_error("batched MTP attend requires the MTP lpp buffer + batch MTP cache");
    }
    const auto bcache = batch_mtp_kv_->batch_layer_view(0);
    if (bcache.dtype != DType::KVARN_K4V2) {
        throw std::logic_error("batched MTP attend requires a KVARN_K4V2 cache");
    }
    validate_batch_lane_ids(batch);
    if (getenv("STARLIGHT_MB_POOLTRACE")) {
        const int width = positions.ne[0];
        std::vector<std::int32_t> vp(static_cast<std::size_t>(width * batch));
        CUDA_CHECK(cudaMemcpy(vp.data(), positions.data, vp.size() * 4, cudaMemcpyDeviceToHost));
        for (int b2 = 0; b2 < batch; ++b2) {
            std::printf("[MTPAPPEND] col=%d lane=%d width=%d pos=[", b2,
                        kvarn_batch_lane_ids_ != nullptr ? kvarn_batch_lane_ids_[b2] : b2, width);
            for (int t2 = 0; t2 < width; ++t2) {
                std::printf("%d%s", vp[static_cast<std::size_t>(b2) * width + t2],
                            t2 + 1 < width ? " " : "]");
            }
            const std::int32_t lane =
                kvarn_batch_lane_ids_ != nullptr ? kvarn_batch_lane_ids_[b2] : b2;
            const auto& mw = kvarn_lane_ws_[static_cast<std::size_t>(lane)].mtp;
            std::printf(" tail=%d committed=%d tile_page=%d\n", mw.tail_count, mw.committed_pages,
                        mw.tile_page);
        }
    }
    ops::gqa_kv_append_kvarn_batched(k, v, positions, kvarn_lane_ws_, batch, bcache,
                                     -1, nullptr, stream,
                                     kvarn_batch_host_pos_, kvarn_batch_lane_ids_,
                                     kvarn_mtp_append_width_);
    const int maxlane = kvarn_batch_;
    std::vector<std::int32_t> packed(static_cast<std::size_t>(maxlane), 0);
    for (int b = 0; b < maxlane; ++b) {
        packed[static_cast<std::size_t>(b)] =
            kvarn_lane_ws_[static_cast<std::size_t>(b)].mtp.committed_pages;
    }
    if (getenv("STARLIGHT_MB_SYNC_LPP")) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
    {
        std::int32_t* pin = kvarn_publish_pin(32);
        std::memcpy(pin, packed.data(), static_cast<std::size_t>(maxlane) * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpyAsync(kvarn_mtp_lpp_dev_, pin,
                                   static_cast<std::size_t>(maxlane) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    std::vector<std::int32_t> mtc(static_cast<std::size_t>(maxlane), 0);
    for (int b = 0; b < maxlane; ++b) {
        mtc[static_cast<std::size_t>(b)] =
            kvarn_lane_ws_[static_cast<std::size_t>(b)].mtp.tail_count;
    }
    {
        std::int32_t* pin = kvarn_publish_pin(48);
        std::memcpy(pin, mtc.data(), static_cast<std::size_t>(maxlane) * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpyAsync(kvarn_mtp_tail_dev_, pin,
                                   static_cast<std::size_t>(maxlane) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    ops::GqaKvarnTail tail;
    tail.k_tile            = kvarn_lane_ws_[0].mtp.k_tile.data;
    tail.v_tile            = kvarn_lane_ws_[0].mtp.v_tile.data;
    tail.packed_pages      = 0;
    tail.tail_count        = 0;
    tail.lane_packed_pages = kvarn_mtp_lpp_dev_;
    tail.lane_tail_counts  = kvarn_mtp_tail_dev_;
    tail.tail_batch_elems  = kvarn_tail_elems_;
    tail.lane_table_rows   = kv_table_rows.data;
    tail.lane_valid_columns = valid_columns.data;
    tail.batch_size        = batch;
    ops::gqa_attention_cached_batched(q, positions, kAttnScale, valid_columns, kv_table_rows,
                                      bcache, envelope, work_, out, tail, stream);
}

void TextContext::bind() {
    using TargetBindings = LoadedModelData;
    using TargetMlp      = MlpWeights;
    const auto bind_mlp  = [](const TargetMlp& source) { return MlpW{&source}; };

    embed_      = &weights_.token_embedding;
    final_norm_ = &weights_.final_norm;
    lm_head_    = &weights_.output_head;
    if (weights_.optimized_proposal) {
        const auto& proposal = *weights_.optimized_proposal;
        set_proposal_head(&proposal.head, static_cast<const std::int32_t*>(proposal.token_ids.data),
                          proposal.head.n);
    }

    if (mtp_enabled()) {
        if (!weights_.mtp) {
            throw std::invalid_argument("MTP state was enabled without materialized MTP weights");
        }
        const auto& source = *weights_.mtp;
        mtp_               = MtpW{&source,
                    &source.input_projection,
                    &source.embedding_norm,
                    &source.hidden_norm,
                    &source.input_norm,
                    &source.query_norm,
                    &source.key_norm,
                    &source.output,
                    &source.post_attention_norm,
                    &source.final_norm};
    }

    for (int layer = stage_first_layer_; layer < stage_last_layer_; ++layer) {
        if (ModelConfig::is_full(layer)) {
            const std::size_t fslot = static_cast<std::size_t>(ModelConfig::full_idx(layer)) - full_base_;
            FullLayerW& out         = full_[fslot];
            const auto& source      = weights_.full_layers[fslot];
            out.input_norm     = &source.input_norm;
            out.projection     = &source.projection;
            out.o_proj         = &source.output;
            out.q_norm         = &source.query_norm;
            out.k_norm         = &source.key_norm;
            out.post_attn_norm = &source.post_attention_norm;
            out.mlp            = bind_mlp(source.post_mixer);
        } else {
            const std::size_t gidx = static_cast<std::size_t>(ModelConfig::gdn_idx(layer)) - gdn_base_;
            GdnLayerW& out         = gdn_[gidx];
            const auto& source     = weights_.gdn_layers[gidx];
            out.input_norm         = &source.input_norm;
            out.projection         = &source.projection;
            out.conv1d             = &source.convolution;
            out.gdn_norm           = &source.norm;
            out.out_proj           = &source.output;
            out.post_attn_norm     = &source.post_attention_norm;
            out.mlp                = bind_mlp(source.post_mixer);
        }
    }
}

const MtpW& TextContext::mtp_weights() const {
    if (!mtp_enabled()) { throw std::runtime_error("MTP draft weights are not enabled"); }
    return mtp_;
}

namespace {
[[noreturn]] void mtp_dbg_abort(const char* where) {
    std::fprintf(stderr, "[MTPDBG] error after %s\n", where);
    std::abort();
}
inline void mtp_dbg(const char* where) {
    if (cudaGetLastError() != cudaSuccess) { mtp_dbg_abort(where); }
}
inline void tpv_probe(const char* op, int idx) {
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "[TPV] %s idx=%d failed\n", op, idx);
        std::abort();
    }
}
}

void TextContext::mtp_forward_stem(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, Tensor& x, Tensor& ah) {
    cudaStream_t s     = ctx_.stream;
    const int T        = ids.ne[0] * ids.ne[1];
    Tensor flat_ids    = ids.view({T});
    Tensor flat_hidden = hidden.view({kCfg.hidden, T});

    auto roots = workspace_recipe::mtp_stem<TextConfig>(work_, T, input_embeddings == nullptr);
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 || input_embeddings->ne[0] != kCfg.hidden ||
            input_embeddings->numel() != static_cast<std::int64_t>(kCfg.hidden) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({kCfg.hidden, T});
    } else {
        emb = roots.embedding;
        ops::embedding(flat_ids, *embed_, emb, s);
    }
    mtp_dbg("stem:emb");

    Tensor e = roots.normalized_embedding;
    Tensor h = roots.normalized_hidden;
    ops::rmsnorm(emb, *mtp_.pre_fc_norm_embedding, kCfg.rms_eps, true, e, s);
    ops::rmsnorm(flat_hidden, *mtp_.pre_fc_norm_hidden, kCfg.rms_eps, true, h, s);

    Tensor fc_in = roots.packed_input;
    ops::mtp_pack_fc_input(e, h, fc_in, s);

    x = roots.residual;
    ops::linear(fc_in, *mtp_.fc, x, s);

    ah = roots.attention_hidden;
    ops::rmsnorm(x, *mtp_.input_norm, kCfg.rms_eps, true, ah, s);
    mtp_dbg("stem:ah");
}

void TextContext::mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                                   const Tensor& rope_positions, ops::GqaExecutionEnvelope envelope,
                                   Tensor& mtp_hidden) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    if (tp_group_ != nullptr && tp_rank_ >= 0) {
        const int world   = tp_world_;
        const int n_q     = kCfg.n_q / world;
        const int n_kv    = kCfg.n_kv / world;
        const int q_loc   = n_q * kCfg.head_dim;
        const int kv_loc  = n_kv * kCfg.head_dim;
        const int qkv_loc = 2 * q_loc + 2 * kv_loc;

        const bool tailhash = [&] {
            const char* e = std::getenv("STARLIGHT_MB_TAILHASH");
            return e != nullptr && std::string(e) != "0" && active_sequence_batch_ != 0;
        }();
        const char* th_path = std::getenv("STARLIGHT_MB_TAILHASH");
        const int th_width = active_sequence_width_;
        const int th_batch  = active_sequence_batch_;
        auto th_dump = [&](const char* point, const void* data, std::int32_t rows) {
            if (!tailhash) { return; }
            const std::size_t elems = static_cast<std::size_t>(rows) * T;
            std::vector<std::uint16_t> bits(elems);
            CUDA_CHECK(cudaMemcpyAsync(bits.data(), data, elems * 2, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            FILE* hf = std::fopen(th_path, "a");
            if (hf == nullptr) { return; }
            for (int c = 0; c < T; ++c) {
                std::uint64_t h = 1469598103934665603ull;
                for (int i = 0; i < rows; ++i) {
                    h ^= bits[static_cast<std::size_t>(c) * rows + i];
                    h *= 1099511628211ull;
                }
                std::fprintf(hf, "point=%s col=%d lane=%d tok=%d hash=%016llx\n", point, c,
                             c / th_width, c % th_width, (unsigned long long)h);
            }
            std::fclose(hf);
        };
        th_dump("TH0_ah", ah.data, kCfg.hidden);

        Tensor qkv = work_.alloc(DType::BF16, {qkv_loc, T});
        Variant::mtp_attention_projection_tp(ah, mtp_.payload->attention, qkv, work_, s);

        Tensor q, k, gate, v;
        if (T > 1) {
            Tensor qb = work_.alloc(DType::BF16, {q_loc, T});
            Tensor kb = work_.alloc(DType::BF16, {kv_loc, T});
            Tensor gb = work_.alloc(DType::BF16, {q_loc, T});
            Tensor vb = work_.alloc(DType::BF16, {kv_loc, T});
            multi_gpu::tp_unpack_qkv_strided(qkv, qb, kb, gb, vb, q_loc, kv_loc, T, s);
            q    = qb.view({kCfg.head_dim, n_q, T});
            k    = kb.view({kCfg.head_dim, n_kv, T});
            gate = gb.view({kCfg.head_dim, n_q, T});
            v    = vb.view({kCfg.head_dim, n_kv, T});
            k    = kb.view({kCfg.head_dim, n_kv, T});
            gate = gb.view({kCfg.head_dim, n_q, T});
            v    = vb.view({kCfg.head_dim, n_kv, T});
        } else {
            q    = qkv.slice(0, 0, q_loc).view({kCfg.head_dim, n_q, 1});
            k    = qkv.slice(0, q_loc, kv_loc).view({kCfg.head_dim, n_kv, 1});
            gate = qkv.slice(0, q_loc + kv_loc, q_loc).view({kCfg.head_dim, n_q, 1});
            v    = qkv.slice(0, 2 * q_loc + kv_loc, kv_loc).view({kCfg.head_dim, n_kv, 1});
        }

        Tensor qn = work_.alloc(DType::BF16, {kCfg.head_dim, n_q, T});
        Tensor kn = work_.alloc(DType::BF16, {kCfg.head_dim, n_kv, T});
        ops::rmsnorm(q, *mtp_.q_norm, kCfg.rms_eps, true, qn, s);
        ops::rmsnorm(k, *mtp_.k_norm, kCfg.rms_eps, true, kn, s);

        Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
        ops::rope(rope_for_op, kCfg.rotary_dim, kCfg.rope_theta, qn, kn, s);
        th_dump("TH1_qn", qn.data, q_loc);
        th_dump("TH1_kn", kn.data, kv_loc);

        Tensor a = work_.alloc(DType::BF16, {q_loc, T});
        Tensor a_v = a.view({kCfg.head_dim, n_q, T});
        if (active_sequence_batch_ != 0) {
            const std::int32_t width = active_sequence_width_;
            Tensor q_batch        = qn.view({kCfg.head_dim, n_q, width, active_sequence_batch_});
            Tensor k_batch        = kn.view({kCfg.head_dim, n_kv, width, active_sequence_batch_});
            Tensor v_batch        = v.view({kCfg.head_dim, n_kv, width, active_sequence_batch_});
            Tensor a_batch        = a_v.view({kCfg.head_dim, n_q, width, active_sequence_batch_});
            Tensor position_batch = positions.view({width, active_sequence_batch_});
            if (active_sequence_batch_ > 1 && kvarn_lane_ws_ == nullptr &&
                kvarn_mtp_ws_ != nullptr && mtp_kv_.valid() &&
                mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
                throw std::logic_error("KVarN batched MTP attend (batch>1) requires lane-tile "
                                       "workspaces (set_kvarn_batched_workspaces)");
            }
            if (kvarn_lane_ws_ != nullptr && (active_sequence_batch_ > 1 || kvarn_batched_active_) &&
                batch_mtp_kv_ != nullptr && mtp_kv_.valid() &&
                mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
                if (active_valid_columns_ == nullptr || active_backend_kv_table_rows_ == nullptr) {
                    throw std::logic_error("batched MTP attend: valid_columns/table_rows not bound");
                }
                kvarn_attend_mtp_batched(q_batch, k_batch, v_batch, position_batch,
                                         *active_valid_columns_, *active_backend_kv_table_rows_,
                                         envelope, a_batch, s);
            } else if (kvarn_mtp_ws_ != nullptr && mtp_kv_.valid() &&
                mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
                kvarn_attend_mtp(qn, kn, v, positions, envelope, a_v, s);
            } else {
                ops::gqa_attention(q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
                                   *active_backend_kv_table_rows_, kAttnScale,
                                   batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch, s);
            }
        } else {
            if (kvarn_mtp_ws_ != nullptr && mtp_kv_.valid() &&
                mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
                kvarn_attend_mtp(qn, kn, v, positions, envelope, a_v, s);
            } else {
                ops::gqa_attention(qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row, kAttnScale,
                                   batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_v, s);
            }
        }
        ops::sigmoid_mul(gate, a_v, s);
        th_dump("TH2_a", a.data, q_loc);

        Tensor o_partial = work_.alloc(DType::BF16, {kCfg.hidden, T});
        multi_gpu::tp_gemv(a, *mtp_.o_proj, o_partial, s, &work_);
        tp_group_->allreduce_local_bf16(tp_rank_, o_partial.data, static_cast<std::size_t>(o_partial.numel()), x.data);
        th_dump("TH3_x_attn", x.data, kCfg.hidden);

        Tensor mh = work_.alloc(DType::BF16, {kCfg.hidden, T});
        ops::rmsnorm(x, *mtp_.post_attn_norm, kCfg.rms_eps, true, mh, s);

        Tensor mlp_partial = work_.alloc(DType::BF16, {kCfg.hidden, T});
        Variant::mtp_post_mixer_tp(mh, mtp_.payload->post_mixer, mlp_partial, work_, s);
        tp_group_->allreduce_local_bf16(tp_rank_, mlp_partial.data, static_cast<std::size_t>(mlp_partial.numel()), x.data);
        th_dump("TH4_x_mlp", x.data, kCfg.hidden);

        Tensor flat_mtp_hidden = mtp_hidden.view({kCfg.hidden, T});
        ops::rmsnorm(x, *mtp_.norm, kCfg.rms_eps, true, flat_mtp_hidden, s);
        return;
    }

    const auto projection = workspace_recipe::mtp_attention_projection<TextConfig>(work_, T);
    Tensor q              = projection.query.view({kCfg.head_dim, kCfg.n_q, T});
    Tensor k              = projection.key.view({kCfg.head_dim, kCfg.n_kv, T});
    Tensor gate           = projection.gate.view({kCfg.head_dim, kCfg.n_q, T});
    Tensor v              = projection.value.view({kCfg.head_dim, kCfg.n_kv, T});
    Tensor q_flat         = q.view({kCfg.q_size, T});
    Tensor gate_flat      = gate.view({kCfg.q_size, T});
    Tensor k_flat         = k.view({kCfg.kv_size, T});
    Tensor v_flat         = v.view({kCfg.kv_size, T});
    Variant::mtp_attention_projection(ah, mtp_.payload->attention, q_flat, gate_flat, k_flat,
                                      v_flat, work_, s);
    mtp_dbg("tail:proj");

    const auto results = workspace_recipe::mtp_attention_results<TextConfig>(work_, T);
    Tensor qn          = results.normalized_query.view({kCfg.head_dim, kCfg.n_q, T});
    Tensor kn          = results.normalized_key.view({kCfg.head_dim, kCfg.n_kv, T});
    ops::rmsnorm(q, *mtp_.q_norm, kCfg.rms_eps, true, qn, s);
    ops::rmsnorm(k, *mtp_.k_norm, kCfg.rms_eps, true, kn, s);
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    ops::rope(rope_for_op, kCfg.rotary_dim, kCfg.rope_theta, qn, kn, s);
    mtp_dbg("tail:rope");

    Tensor a = results.attention.view({kCfg.head_dim, kCfg.n_q, T});
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T ||
            active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
            throw std::logic_error("MTP sequence batch binding is incomplete");
        }
        Tensor q_batch        = qn.view({kCfg.head_dim, kCfg.n_q, width, active_sequence_batch_});
        Tensor k_batch        = kn.view({kCfg.head_dim, kCfg.n_kv, width, active_sequence_batch_});
        Tensor v_batch        = v.view({kCfg.head_dim, kCfg.n_kv, width, active_sequence_batch_});
        Tensor a_batch        = a.view({kCfg.head_dim, kCfg.n_q, width, active_sequence_batch_});
        Tensor position_batch = positions.view({width, active_sequence_batch_});
        if (kvarn_mtp_ws_ != nullptr && mtp_kv_.valid() &&
            mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
            kvarn_attend_mtp(qn, kn, v, positions, envelope, a, s);
        } else {
            ops::gqa_attention(q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
                               *active_backend_kv_table_rows_, kAttnScale,
                               batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch, s);
        }
    } else {
        if (kvarn_mtp_ws_ != nullptr && mtp_kv_.valid() &&
            mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
            kvarn_attend_mtp(qn, kn, v, positions, envelope, a, s);
        } else {
            ops::gqa_attention(qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row, kAttnScale,
                               batch_mtp_kv_->batch_layer_view(0), envelope, work_, a, s);
        }
    }
    mtp_dbg("tail:gqa");
    ops::sigmoid_mul(gate, a, s);
    mtp_dbg("tail:sigmoid");

    const auto post = workspace_recipe::mtp_post_attention<TextConfig>(work_, T);
    Tensor o        = post.output;
    ops::linear(a.view({kCfg.q_size, T}), *mtp_.o_proj, o, s);
    mtp_dbg("tail:oproj");
    ops::residual_add(o, x, s);
    mtp_dbg("tail:residual");

    Tensor mh = post.post_mixer_hidden;
    ops::rmsnorm(x, *mtp_.post_attn_norm, kCfg.rms_eps, true, mh, s);
    mtp_dbg("tail:posrn");

    {
        auto post_mixer_scope = work_.scope();
        Variant::mtp_post_mixer(mh, mtp_.payload->post_mixer, x, work_, s);
    }
    mtp_dbg("tail:postmixer");

    Tensor flat_mtp_hidden = mtp_hidden.view({kCfg.hidden, T});
    ops::rmsnorm(x, *mtp_.norm, kCfg.rms_eps, true, flat_mtp_hidden, s);
    mtp_dbg("tail:final");
}

void TextContext::mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                                   const Tensor& rope_positions, ops::GqaExecutionEnvelope envelope,
                                   Tensor& mtp_hidden, const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    auto scratch_scope = work_.scope();
    Tensor x;
    Tensor ah;
    mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
    mtp_forward_tail(x, ah, positions, rope_positions, envelope, mtp_hidden);
}

void TextContext::mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, const Tensor& positions,
                                    const Tensor& rope_positions,
                                    ops::GqaExecutionEnvelope envelope, bool final_chunk,
                                    Tensor* final_hidden, Tensor* logits, Tensor* draft_token) {
    if (!mtp_kv_.valid()) { throw std::runtime_error("MTP prefill is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP prefill chunk T must be in [1,prefill_chunk]");
    }
    nvtx::ScopedRange mtp_prefill_range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                                        static_cast<std::uint64_t>(T));
    require_tensor_shape(ids, DType::I32, {T}, "MTP prefill ids");
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, T}, "MTP prefill hidden");
    require_tensor_shape(positions, DType::I32, {T}, "MTP prefill positions");
    if (rope_positions.dtype != DType::I32 || rope_positions.ne[0] != T ||
        (rope_positions.ne[1] != 1 && rope_positions.ne[1] != 3) || rope_positions.ne[2] != 1 ||
        rope_positions.ne[3] != 1 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("MTP prefill rope positions must be [T] or [T,3]");
    }
    if (final_chunk) {
        if (final_hidden == nullptr || logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP final prefill outputs are required");
        }
        const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
        require_tensor_shape(*final_hidden, DType::BF16, {kCfg.hidden, 1},
                             "MTP final prefill hidden");
        require_tensor_shape(*logits, DType::BF16, {n_vocab, 1}, "MTP final prefill logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP final prefill draft token");
    }

    cudaStream_t s     = ctx_.stream;
    auto scratch_scope = work_.scope();
    Tensor x_last;
    Tensor ah_last;
    if (final_chunk) {
        x_last  = work_.alloc(DType::BF16, {kCfg.hidden, 1});
        ah_last = work_.alloc(DType::BF16, {kCfg.hidden, 1});
    }

    {
        auto bulk_scope = work_.scope();
        Tensor x;
        Tensor ah;
        mtp_forward_stem(ids, hidden, input_embeddings, x, ah);

        const int n_kv = (tp_group_ != nullptr && tp_rank_ >= 0) ? (kCfg.n_kv / tp_world_) : kCfg.n_kv;
        const int n_q  = (tp_group_ != nullptr && tp_rank_ >= 0) ? (kCfg.n_q / tp_world_) : kCfg.n_q;
        const int kv_size = n_kv * kCfg.head_dim;
        const int q_size  = n_q * kCfg.head_dim;

        Tensor k_flat = work_.alloc(DType::BF16, {kv_size, T});
        Tensor v_flat = work_.alloc(DType::BF16, {kv_size, T});
        Variant::mtp_kv_projection(ah, mtp_.payload->attention, k_flat, v_flat, work_, s);
        Tensor k  = k_flat.view({kCfg.head_dim, n_kv, T});
        Tensor v  = v_flat.view({kCfg.head_dim, n_kv, T});
        Tensor kn = work_.alloc(DType::BF16, {kCfg.head_dim, n_kv, T});
        ops::rmsnorm(k, *mtp_.k_norm, kCfg.rms_eps, true, kn, s);
        ops::rope(rope_positions, kCfg.rotary_dim, kCfg.rope_theta, kn, s);
        if (const char* mv = std::getenv("STARLIGHT_MB_MTPKV")) {
            if (std::string(mv) != "0") {
                std::vector<std::uint16_t> kbits(kn.numel());
                std::vector<std::uint16_t> vbits(v.numel());
                CUDA_CHECK(cudaMemcpyAsync(kbits.data(), kn.data, kbits.size() * 2,
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaMemcpyAsync(vbits.data(), v.data, vbits.size() * 2,
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                auto fnv = [](const void* data, std::size_t bytes) {
                    std::uint64_t h = 1469598103934665603ull;
                    const auto* p = static_cast<const unsigned char*>(data);
                    for (std::size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
                    return h;
                };
                FILE* mf = std::fopen(mv, "a");
                if (mf != nullptr) {
                    std::fprintf(mf, "point=MTPKV kn=%016llx vn=%016llx\n",
                                 (unsigned long long)fnv(kbits.data(), kbits.size() * 2),
                                 (unsigned long long)fnv(vbits.data(), vbits.size() * 2));
                    std::fclose(mf);
                    static int call_idx = 0;
                    char name[512];
                    std::snprintf(name, sizeof(name), "%s/kn_r%d_%03d.bin",
                                  getenv("MTPC_DUMP_DIR") ? getenv("MTPC_DUMP_DIR") : "/tmp",
                                  tp_rank_, call_idx);
                    FILE* rf = std::fopen(name, "wb");
                    if (rf != nullptr) {
                        std::fwrite(kbits.data(), 2, kbits.size(), rf);
                        std::fclose(rf);
                    }
                    ++call_idx;
                }
            }
        }
        if (kvarn_mtp_ws_ != nullptr && mtp_kv_.layer_view(0).dtype == DType::KVARN_K4V2) {
            ops::gqa_kv_append_kvarn_and_commit(kn, v, positions, kvarn_mtp_ws_->mtp, *kvarn_mtp_ws_,
                                                mtp_kv_.layer_view(0), 0, s);
        } else {
            if (const char* av = std::getenv("STARLIGHT_MB_APPENDLOG")) {
                if (std::string(av) != "0") {
                    const auto lv = mtp_kv_.layer_view(0);
                    std::int32_t bt0 = -999, bt1 = -999;
                    std::vector<std::int32_t> head(2);
                    if (lv.block_table.data != nullptr && lv.block_table.numel() >= 2) {
                        CUDA_CHECK(cudaMemcpyAsync(head.data(), lv.block_table.data, 8,
                                                   cudaMemcpyDeviceToHost, s));
                        CUDA_CHECK(cudaStreamSynchronize(s));
                        bt0 = head[0];
                        bt1 = head[1];
                    }
                    FILE* af = std::fopen(av, "a");
                    if (af != nullptr) {
                        std::fprintf(af,
                                     "append T=%d bt_ptr=%p bt[0]=%d bt[1]=%d host_mirror0=%ld\n",
                                     ids.ne[0], (const void*)lv.block_table.data, bt0, bt1,
                                     (long)(lv.host_block_table ? lv.host_block_table[0] : -1));
                        std::fclose(af);
                    }
                }
            }
            ops::gqa_kv_append(kn, v, positions, mtp_kv_.layer_view(0), s);
        }

        if (final_chunk) {
            const std::size_t column_bytes =
                static_cast<std::size_t>(kCfg.hidden) * dtype_size(DType::BF16);
            const auto* x_src = static_cast<const unsigned char*>(x.data) +
                                static_cast<std::size_t>(T - 1) * column_bytes;
            const auto* ah_src = static_cast<const unsigned char*>(ah.data) +
                                 static_cast<std::size_t>(T - 1) * column_bytes;
            CUDA_CHECK(
                cudaMemcpyAsync(x_last.data, x_src, column_bytes, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(
                cudaMemcpyAsync(ah_last.data, ah_src, column_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }

    if (final_chunk) {
        const int n_q  = (tp_group_ != nullptr && tp_rank_ >= 0) ? (kCfg.n_q / tp_world_) : kCfg.n_q;
        const int q_size  = n_q * kCfg.head_dim;
        Tensor q_flat    = work_.alloc(DType::BF16, {q_size, 1});
        Tensor gate_flat = work_.alloc(DType::BF16, {q_size, 1});
        Variant::mtp_q_gate_projection(ah_last, mtp_.payload->attention, q_flat, gate_flat, work_,
                                       s);
        Tensor q    = q_flat.view({kCfg.head_dim, n_q, 1});
        Tensor gate = gate_flat.view({kCfg.head_dim, n_q, 1});
        Tensor qn   = work_.alloc(DType::BF16, {kCfg.head_dim, n_q, 1});
        ops::rmsnorm(q, *mtp_.q_norm, kCfg.rms_eps, true, qn, s);
        Tensor last_position = positions.slice(0, T - 1, 1);
        Tensor last_rope_position;
        if (rope_positions.ne[1] == 1) {
            last_rope_position = rope_positions.slice(0, T - 1, 1);
        } else {
            last_rope_position = work_.alloc(DType::I32, {1, 3});
            for (int axis = 0; axis < 3; ++axis) {
                const auto* src = static_cast<const std::int32_t*>(rope_positions.data) +
                                  static_cast<std::size_t>(axis) * T + (T - 1);
                auto* dst = static_cast<std::int32_t*>(last_rope_position.data) + axis;
                CUDA_CHECK(
                    cudaMemcpyAsync(dst, src, sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
            }
        }
        ops::rope(last_rope_position, kCfg.rotary_dim, kCfg.rope_theta, qn, s);

        Tensor a = work_.alloc(DType::BF16, {kCfg.head_dim, n_q, 1});
        if (kvarn_mtp_ws_ != nullptr && kvarn_mtp_ws_->has_mtp && kvarn_mtp_ws_->has_staged) {
            const auto& layer = kvarn_mtp_ws_->mtp;
            const std::int32_t need =
                layer.tile_page >= 0 ? layer.tile_page + 1 : layer.committed_pages;
            if (need <= kvarn_mtp_ws_->staged_pages) {
                if (layer.tail_count > 0 && layer.tile_page >= 0) {
                    ops::gqa_kvarn_stage_from_tile(layer, kvarn_mtp_ws_->staged_mtp, layer.tile_page,
                                                  s);
                }
                auto staged = ops::gqa_kvarn_staged_layer_view(*kvarn_mtp_ws_, -1);
                ops::gqa_attention_cached(qn, last_position, kAttnScale, staged, envelope, work_, a,
                                          s, ops::GqaKvarnTail{});
            } else {
                ops::GqaKvarnTail mtp_tail;
                mtp_tail.k_tile       = layer.k_tile.data;
                mtp_tail.v_tile       = layer.v_tile.data;
                mtp_tail.tail_count   = layer.tail_count;
                mtp_tail.packed_pages = layer.tile_page >= 0 ? layer.tile_page : layer.committed_pages;
                ops::gqa_attention_cached(qn, last_position, kAttnScale, mtp_kv_.layer_view(0),
                                          envelope, work_, a, s, mtp_tail);
            }
        } else {
            ops::GqaKvarnTail mtp_tail;
            if (kvarn_mtp_ws_ != nullptr && kvarn_mtp_ws_->has_mtp) {
                mtp_tail.k_tile       = kvarn_mtp_ws_->mtp.k_tile.data;
                mtp_tail.v_tile       = kvarn_mtp_ws_->mtp.v_tile.data;
                mtp_tail.tail_count   = kvarn_mtp_ws_->mtp.tail_count;
                mtp_tail.packed_pages = kvarn_mtp_ws_->mtp.tile_page >= 0
                                            ? kvarn_mtp_ws_->mtp.tile_page
                                            : kvarn_mtp_ws_->mtp.committed_pages;
            }
            ops::gqa_attention_cached(qn, last_position, kAttnScale, mtp_kv_.layer_view(0), envelope,
                                      work_, a, s, mtp_tail);
        }
        ops::sigmoid_mul(gate, a, s);

        Tensor o = work_.alloc(DType::BF16, {kCfg.hidden, 1});
        multi_gpu::tp_gemv(a.view({q_size, 1}), *mtp_.o_proj, o, s, &work_);
        if (tp_group_ != nullptr && tp_rank_ >= 0) {
            tp_group_->allreduce_local_bf16(tp_rank_, o.data, static_cast<std::size_t>(o.numel()), x_last.data);
        } else {
            ops::residual_add(o, x_last, s);
        }

        Tensor mh = work_.alloc(DType::BF16, {kCfg.hidden, 1});
        ops::rmsnorm(x_last, *mtp_.post_attn_norm, kCfg.rms_eps, true, mh, s);
        {
            auto post_mixer_scope = work_.scope();
            if (tp_group_ != nullptr && tp_rank_ >= 0) {
                Tensor partial = work_.alloc(DType::BF16, {kCfg.hidden, 1});
                Variant::post_mixer_tp(mh, mtp_.payload->post_mixer, partial, work_, s);
                tp_group_->allreduce_local_bf16(tp_rank_, partial.data,
                                                static_cast<std::size_t>(partial.numel()), x_last.data);
            } else {
                Variant::mtp_post_mixer(mh, mtp_.payload->post_mixer, x_last, work_, s);
            }
        }
        ops::rmsnorm(x_last, *mtp_.norm, kCfg.rms_eps, true, *final_hidden, s);
        proposal_argmax(*final_hidden, *logits, *draft_token);
    }
}

void TextContext::proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens) {
    const int T = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, T}, "proposal hidden");
    require_tensor_shape(proposal_tokens, DType::I32, {T}, "proposal tokens");
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    require_tensor_window(logits, DType::BF16, n_vocab, T, "proposal logits");
    if (proposal_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {proposal_head_n_, T});
        ops::linear(hidden, *proposal_head_, proposal_logits, ctx_.stream);
        if (tp_group_ != nullptr && tp_rank_ >= 0) {
            tp_group_->allreduce_argmax(tp_rank_, proposal_logits, proposal_tokens, nullptr, ctx_.stream);
        } else {
            ops::argmax(proposal_logits, proposal_tokens, proposal_head_n_, ctx_.stream);
            ops::proposal_remap_token_ids(proposal_tokens, proposal_head_ids_, proposal_head_n_,
                                          ctx_.stream);
        }
    } else {
        Tensor output_logits = matrix_window(logits, T);
        ops::linear(hidden, *lm_head_, output_logits, ctx_.stream);
        if (tp_group_ != nullptr && tp_rank_ >= 0) {
            tp_group_->allreduce_argmax(tp_rank_, output_logits, proposal_tokens, nullptr, ctx_.stream);
        } else {
            ops::argmax(output_logits, proposal_tokens, n_vocab, ctx_.stream);
        }
    }
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions, ops::GqaExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token, const Tensor* explicit_rope_positions,
                                    const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP batch T must be in [1,prefill_chunk]");
    }
    require_tensor_shape(ids, DType::I32, {T}, "MTP ids");
    require_tensor_shape(positions, DType::I32, {T}, "MTP positions");
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, T}, "MTP hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {kCfg.hidden, T}, "MTP output hidden");
    if (logits_column >= T) { throw std::invalid_argument("MTP logits column out of range"); }
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    if (logits_column >= 0) {
        if (logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP logits and draft_token outputs are required");
        }
        require_tensor_shape(*logits, DType::BF16, {n_vocab, 1}, "MTP logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP draft token");
    }

    auto position_scope = work_.scope();
    Tensor generated_rope_positions;
    const Tensor* rope_positions = explicit_rope_positions;
    if (rope_positions == nullptr) {
        generated_rope_positions = work_.alloc(DType::I32, {T});
        ops::offset_i32_positions(positions, io_.rope_delta, generated_rope_positions, ctx_.stream);
        rope_positions = &generated_rope_positions;
    } else if (rope_positions->dtype != DType::I32 || rope_positions->ne[0] != T ||
               (rope_positions->ne[1] != 1 && rope_positions->ne[1] != 3) ||
               rope_positions->ne[2] != 1 || rope_positions->ne[3] != 1 ||
               !rope_positions->is_contiguous() || rope_positions->data == nullptr) {
        throw std::invalid_argument("MTP explicit rope positions must be [T] or [T,3]");
    }
    mtp_forward_core(ids, hidden, positions, *rope_positions, envelope, mtp_hidden,
                     input_embeddings);

    if (logits_column >= 0) {
        auto logits_scope = work_.scope();
        Tensor col        = mtp_hidden.slice(1, logits_column, 1);
        proposal_argmax(col, *logits, *draft_token);
    }
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position, ops::GqaExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    require_tensor_shape(token, DType::I32, {1}, "MTP AR token");
    require_tensor_shape(position, DType::I32, {1}, "MTP AR position");
    require_tensor_shape(previous_hidden, DType::BF16, {kCfg.hidden, 1}, "MTP AR previous hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {kCfg.hidden, 1}, "MTP AR output hidden");
    require_tensor_shape(logits, DType::BF16, {n_vocab, 1}, "MTP AR logits");
    require_tensor_shape(draft_token, DType::I32, {1}, "MTP AR draft token");

    auto position_scope  = work_.scope();
    Tensor rope_position = work_.alloc(DType::I32, {1});
    ops::offset_i32_positions(position, io_.rope_delta, rope_position, ctx_.stream);
    mtp_forward_core(token, previous_hidden, position, rope_position, envelope, mtp_hidden,
                     nullptr);
    auto logits_scope = work_.scope();
    proposal_argmax(mtp_hidden, logits, draft_token);
}

void TextContext::ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                        const Tensor& rope_positions, const Tensor& kv_table_rows,
                                        const Tensor& linear_state_slots,
                                        ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                        Tensor& logits) {
    const std::int32_t batch = ids.ne[0];
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("ordinary decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "ordinary decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "ordinary decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "ordinary decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "ordinary decode KV rows");
    require_tensor_shape(linear_state_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention slots");
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, batch}, "ordinary decode hidden");
    require_tensor_shape(logits, DType::BF16, {n_vocab, batch}, "ordinary decode logits");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_gqa_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_slots_, &linear_state_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {kCfg.hidden, batch});
        ops::embedding(ids, *embed_, x, stream);
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        ops::rmsnorm(x, *final_norm_, kCfg.rms_eps, true, hidden, stream);
        ops::linear(hidden, *lm_head_, logits, stream);
    }
    work_.reset();
}

void TextContext::stage_head_decode(const Tensor& ids, const Tensor& cache_positions,
                                    const Tensor& rope_positions, const Tensor& kv_table_rows,
                                    const Tensor& linear_state_slots,
                                    ops::GqaExecutionEnvelope envelope, Tensor& hidden) {
    const std::int32_t batch = ids.ne[0];
    if (stage_first_layer_ != 0) {
        throw std::logic_error("stage_head_decode requires a stage starting at layer 0");
    }
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("stage decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "stage head decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "stage head decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "stage head decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "stage head decode KV rows");
    require_tensor_shape(linear_state_slots, DType::I32, {batch},
                         "stage head decode Linear Attention slots");
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, batch}, "stage head decode hidden");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_gqa_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_slots_, &linear_state_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {kCfg.hidden, batch});
        ops::embedding(ids, *embed_, x, stream);
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        CUDA_CHECK(cudaMemcpyAsync(hidden.data, x.data,
                                   static_cast<std::size_t>(kCfg.hidden) * batch * 2U,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    work_.reset();
}

void TextContext::stage_tail_decode(const Tensor& hidden_in, const Tensor& cache_positions,
                                    const Tensor& rope_positions, const Tensor& kv_table_rows,
                                    const Tensor& linear_state_slots,
                                    ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                    Tensor& logits) {
    const std::int32_t batch = hidden_in.ne[1];
    if (stage_last_layer_ != kCfg.n_layers) {
        throw std::logic_error("stage_tail_decode requires a stage ending at the last layer");
    }
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("stage decode batch size must be in [1,8]");
    }
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    require_tensor_shape(hidden_in, DType::BF16, {kCfg.hidden, batch}, "stage tail decode hidden");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "stage tail decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "stage tail decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "stage tail decode KV rows");
    require_tensor_shape(linear_state_slots, DType::I32, {batch},
                         "stage tail decode Linear Attention slots");
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, batch}, "stage tail decode hidden");
    require_tensor_shape(logits, DType::BF16, {n_vocab, batch}, "stage tail decode logits");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_gqa_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_slots_, &linear_state_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {kCfg.hidden, batch});
        CUDA_CHECK(cudaMemcpyAsync(x.data, hidden_in.data,
                                   static_cast<std::size_t>(kCfg.hidden) * batch * 2U,
                                   cudaMemcpyDeviceToDevice, stream));
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        ops::rmsnorm(x, *final_norm_, kCfg.rms_eps, true, hidden, stream);
        ops::linear(hidden, *lm_head_, logits, stream);
    }
    work_.reset();
}

template <class Tap>
void TextContext::target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           const Tensor& linear_state_slots,
                                           ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                           Tensor& logits, Tensor& target_tokens, Tap& tap) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kDFlashDecodeMaximumWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("target verify batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    require_tensor_shape(ids, DType::I32, {width, batch}, "target verify batch ids");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "target verify batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "target verify batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "target verify batch valid columns");
    if (linear_state_slots.dtype != DType::I32 ||
        (linear_state_slots.numel() != batch && linear_state_slots.numel() != 2 * batch) ||
        !linear_state_slots.is_contiguous() || linear_state_slots.data == nullptr) {
        throw std::invalid_argument("target verify batch Linear Attention slots shape mismatch");
    }
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, width, batch},
                         "target verify batch hidden");
    require_tensor_shape(logits, DType::BF16, {n_vocab, width, batch},
                         "target verify batch logits");
    require_tensor_shape(target_tokens, DType::I32, {width, batch}, "target verify batch tokens");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_gqa_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_slots_, &linear_state_slots);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
        ScopedValue<bool> vlhash_scope_binding(vlhash_batched_verify_scope_, true);

        Tensor x        = work_.alloc(DType::BF16, {kCfg.hidden, columns});
        Tensor flat_ids = ids.view({columns});
        ops::embedding(flat_ids, *embed_, x, stream);
        if constexpr (Tap::enabled) { tap.begin(x); }
        run_layers(x, Phase::Verify, tap);
        if constexpr (requires { tap.capture_positions(cache_positions, stream); }) {
            tap.capture_positions(cache_positions, stream);
        }
        const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
        Tensor flat_hidden = hidden.view({kCfg.hidden, columns});
        Tensor flat_logits = logits.view({n_vocab, columns});
        Tensor flat_tokens = target_tokens.view({columns});
        ops::rmsnorm(x, *final_norm_, kCfg.rms_eps, true, flat_hidden, stream);
        tpv_probe("verify.finalnorm", 0);
        ops::linear(flat_hidden, *lm_head_, flat_logits, stream);
        tpv_probe("verify.lmhead", 0);
        ops::argmax(flat_logits, flat_tokens, n_vocab, stream);
        tpv_probe("verify.argmax", 0);
    }
    work_.reset();
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                                      ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                      Tensor& logits, Tensor& target_tokens) {
    const char* htap_env = std::getenv("STARLIGHT_MB_HASHPT");
    if (htap_env != nullptr && std::string(htap_env) != "0") {
        HashTap htap;
        target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns,
                                 kv_table_rows, linear_state_slots, envelope, hidden, logits,
                                 target_tokens, htap);
        return;
    }
    NullTap tap;
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_slots, envelope, hidden, logits, target_tokens, tap);
}

struct SinkHashTap {
    static constexpr bool enabled = true;
    DFlashFeatureSink* sink       = nullptr;
    HashTap htap;
    int verifies = 0;
    void begin(const Tensor& value) {
        sink->begin(value);
        htap.begin(value);
    }
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
        if (verifies < 2) { htap.capture_layer(layer, value, stream); }
        sink->capture_layer(layer, value, stream);
    }
    void capture_positions(const Tensor& source, cudaStream_t stream) {
        sink->capture_positions(source, stream);
        ++verifies;
    }
};

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                                      ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                      Tensor& logits, Tensor& target_tokens,
                                      DFlashFeatureSink& sink) {
    const char* htap_env = std::getenv("STARLIGHT_MB_HASHPT");
    if (htap_env != nullptr && std::string(htap_env) != "0") {
        SinkHashTap shtap;
        shtap.sink = &sink;
        target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns,
                                 kv_table_rows, linear_state_slots, envelope, hidden, logits,
                                 target_tokens, shtap);
        return;
    }
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_slots, envelope, hidden, logits, target_tokens, sink);
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           ops::GqaExecutionEnvelope envelope, Tensor& mtp_hidden) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kMaximumMtpDraftTokens + 1) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("MTP decode batch shape is outside the supported domain");
    }
    require_tensor_shape(ids, DType::I32, {width, batch}, "MTP decode batch ids");
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, width, batch},
                         "MTP decode batch target hidden");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "MTP decode batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "MTP decode batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "MTP decode batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "MTP decode batch KV rows");
    require_tensor_shape(mtp_hidden, DType::BF16, {kCfg.hidden, width, batch},
                         "MTP decode batch hidden");

    ScopedValue<const Tensor*> backend_binding(active_backend_kv_table_rows_, &kv_table_rows);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    mtp_forward_core(ids, hidden, cache_positions, rope_positions, envelope, mtp_hidden, nullptr);
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens) {
    const std::int32_t batch = hidden.ne[1];
    const int n_vocab = (tp_group_ != nullptr && tp_rank_ >= 0) ? (vocab_rows_ / tp_world_) : vocab_rows_;
    require_tensor_shape(hidden, DType::BF16, {kCfg.hidden, batch}, "MTP proposal batch hidden");
    require_tensor_shape(logits, DType::BF16, {n_vocab, batch}, "MTP proposal batch logits");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP proposal batch tokens");
    proposal_argmax(hidden, logits, draft_tokens);
}

void TextContext::attn_mix(const FullLayerW& w, Tensor& x, int fidx, Phase ph) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    if (active_gqa_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }
    if (tp_group_ != nullptr && tp_rank_ >= 0) {
        attn_mix_tp(w, x, fidx, T, s);
        return;
    }

    const auto projection = workspace_recipe::text_attention_projection<TextConfig>(work_, T);
    Tensor h              = projection.hidden;
    ops::rmsnorm(x, *w.input_norm, kCfg.rms_eps, true, h, s);

    Tensor q         = projection.query.view({kCfg.head_dim, kCfg.n_q, T});
    Tensor gate      = projection.gate.view({kCfg.head_dim, kCfg.n_q, T});
    Tensor k         = projection.key.view({kCfg.head_dim, kCfg.n_kv, T});
    Tensor v         = projection.value.view({kCfg.head_dim, kCfg.n_kv, T});
    Tensor q_flat    = q.view({kCfg.q_size, T});
    Tensor gate_flat = gate.view({kCfg.q_size, T});
    Tensor k_flat    = k.view({kCfg.kv_size, T});
    Tensor v_flat    = v.view({kCfg.kv_size, T});
    Variant::attention_projection(h, *w.projection, q_flat, gate_flat, k_flat, v_flat, ph, work_,
                                  s);

    const auto results = workspace_recipe::text_attention_results<TextConfig>(work_, T);
    Tensor qn          = results.normalized_query.view({kCfg.head_dim, kCfg.n_q, T});
    Tensor kn          = results.normalized_key.view({kCfg.head_dim, kCfg.n_kv, T});
    ops::rmsnorm(q, *w.q_norm, kCfg.rms_eps, true, qn, s);
    ops::rmsnorm(k, *w.k_norm, kCfg.rms_eps, true, kn, s);
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    ops::rope(rope_for_op, kCfg.rotary_dim, kCfg.rope_theta, qn, kn, s);

    Tensor a = results.attention.view({kCfg.head_dim, kCfg.n_q, T});
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("Text sequence batch binding does not match aggregate columns");
        }
        Tensor q_batch        = qn.view({kCfg.head_dim, kCfg.n_q, width, active_sequence_batch_});
        Tensor k_batch        = kn.view({kCfg.head_dim, kCfg.n_kv, width, active_sequence_batch_});
        Tensor v_batch        = v.view({kCfg.head_dim, kCfg.n_kv, width, active_sequence_batch_});
        Tensor a_batch        = a.view({kCfg.head_dim, kCfg.n_q, width, active_sequence_batch_});
        Tensor position_batch = cache_positions.view({width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (active_sequence_batch_ > 1 && kvarn_text_ws_ != nullptr &&
            kvarn_lane_ws_ == nullptr && kv_.valid() &&
            kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2) {
            throw std::logic_error("KVarN batched text attend (batch>1) requires lane-tile "
                                   "workspaces (set_kvarn_batched_workspaces)");
        }
        if (kvarn_lane_ws_ != nullptr && kvarn_text_ws_ != nullptr && kv_.valid() &&
            kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2) {
            kvarn_attend_text_batched(q_batch, k_batch, v_batch, position_batch,
                                      active_valid_columns_ != nullptr
                                          ? *active_valid_columns_
                                          : Tensor{},
                                      kv_table_rows, fidx, *active_gqa_envelope_, a_batch, s);
        } else if (kvarn_text_ws_ != nullptr && kv_.valid() &&
                   kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2) {
            kvarn_attend_text(qn, kn, v, cache_positions, fidx, *active_gqa_envelope_, a, s);
        } else {
            ops::gqa_attention(q_batch, k_batch, v_batch, position_batch, valid, kv_table_rows,
                               kAttnScale, batch_text_kv_->batch_layer_view(fidx),
                               *active_gqa_envelope_, work_, a_batch, s);
        }
    } else {
        if (kvarn_text_ws_ != nullptr && kv_.valid() &&
            kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2) {
            kvarn_attend_text(qn, kn, v, cache_positions, fidx, *active_gqa_envelope_, a, s);
        } else {
            ops::gqa_attention(qn, kn, v, cache_positions, Tensor{}, kv_table_rows, kAttnScale,
                               batch_text_kv_->batch_layer_view(fidx), *active_gqa_envelope_, work_, a,
                               s);
        }
    }
    ops::sigmoid_mul(gate, a, s);

    Variant::attention_output_projection(a.view({kCfg.q_size, T}), *w.o_proj, x, ph, work_, s);
}

void TextContext::attn_mix_tp(const FullLayerW& w, Tensor& x, int fidx, int T, cudaStream_t s) {
    const int world   = tp_world_;
    const int n_q     = kCfg.n_q / world;
    const int n_kv    = kCfg.n_kv / world;
    const int q_loc   = n_q * kCfg.head_dim;
    const int kv_loc  = n_kv * kCfg.head_dim;
    const int qkv_loc = 2 * q_loc + 2 * kv_loc;

    Tensor h = work_.alloc(DType::BF16, {kCfg.hidden, T});
    ops::rmsnorm(x, *w.input_norm, kCfg.rms_eps, true, h, s);

    Tensor qkv = work_.alloc(DType::BF16, {qkv_loc, T});
    Variant::attention_projection_tp(h, *w.projection, qkv, work_, s);

    Tensor q, k, gate, v;
    if (T > 1) {
        Tensor qb = work_.alloc(DType::BF16, {q_loc, T});
        Tensor kb = work_.alloc(DType::BF16, {kv_loc, T});
        Tensor gb = work_.alloc(DType::BF16, {q_loc, T});
        Tensor vb = work_.alloc(DType::BF16, {kv_loc, T});
        multi_gpu::tp_unpack_qkv_strided(qkv, qb, kb, gb, vb, q_loc, kv_loc, T, s);
        q    = qb.view({kCfg.head_dim, n_q, T});
        k    = kb.view({kCfg.head_dim, n_kv, T});
        gate = gb.view({kCfg.head_dim, n_q, T});
        v    = vb.view({kCfg.head_dim, n_kv, T});
        tpv_probe("attn.unpack", fidx);
    } else {
        q    = qkv.slice(0, 0, q_loc).view({kCfg.head_dim, n_q, T});
        k    = qkv.slice(0, q_loc, kv_loc).view({kCfg.head_dim, n_kv, T});
        gate = qkv.slice(0, q_loc + kv_loc, q_loc).view({kCfg.head_dim, n_q, T});
        v    = qkv.slice(0, 2 * q_loc + kv_loc, kv_loc).view({kCfg.head_dim, n_kv, T});
    }

    Tensor qn   = work_.alloc(DType::BF16, {q_loc, T});
    Tensor kn   = work_.alloc(DType::BF16, {kv_loc, T});
    Tensor qn_v = qn.view({kCfg.head_dim, n_q, T});
    Tensor kn_v = kn.view({kCfg.head_dim, n_kv, T});
    ops::rmsnorm(q, *w.q_norm, kCfg.rms_eps, true, qn_v, s);
    ops::rmsnorm(k, *w.k_norm, kCfg.rms_eps, true, kn_v, s);

    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    ops::rope(rope_for_op, kCfg.rotary_dim, kCfg.rope_theta, qn_v, kn_v, s);

    Tensor a    = work_.alloc(DType::BF16, {q_loc, T});
    Tensor a_v  = a.view({kCfg.head_dim, n_q, T});
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    if (std::getenv("STARLIGHT_KVARN_ROUTE_DBG") != nullptr && prefill_hidden_override_ == nullptr) {
        static std::atomic<unsigned> rt_seq{0};
        const unsigned rt_my = rt_seq.fetch_add(1);
        const bool rt_kvarn_ok = kv_.valid() &&
            kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2;
        char rt_arm;
        if (kvarn_lane_ws_ != nullptr && (active_sequence_batch_ > 1 || kvarn_batched_active_) &&
            kvarn_text_ws_ != nullptr && rt_kvarn_ok)
            rt_arm = 'b';
        else if (kvarn_text_ws_ != nullptr && rt_kvarn_ok)
            rt_arm = 's';
        else if (active_sequence_batch_ > 1)
            rt_arm = 'B';
        else
            rt_arm = 'f';
        std::fprintf(stderr,
            "[RTDBG] seq=%u L=%d T=%d bs=%d arm=%c ws=%d kvv=%d dt=%d\n", rt_my, fidx, T,
            (int)active_sequence_batch_, rt_arm, (int)(kvarn_text_ws_ != nullptr),
            (int)kv_.valid(), (int)rt_kvarn_ok);
    }
    if (kvarn_lane_ws_ != nullptr && (active_sequence_batch_ > 1 || kvarn_batched_active_) &&
        kvarn_text_ws_ != nullptr &&
        kv_.valid() && kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2) {
        const std::int32_t width = active_sequence_width_ > 0 ? active_sequence_width_ : 1;
        const std::int32_t batch = active_sequence_batch_;
        if (width * batch != T) {
            throw std::logic_error("KVarN batched attend: T != width*batch");
        }
        Tensor a_b = a_v.view({kCfg.head_dim, n_q, width, batch});
        if (kvarn_batch_valid_columns_ == nullptr) {
            throw std::logic_error(
                "KVarN batched decode: set_kvarn_batch_valid_columns was not bound this step");
        }
        kvarn_attend_text_batched(
            qn_v.view({kCfg.head_dim, n_q, width, batch}),
            kn_v.view({kCfg.head_dim, n_kv, width, batch}),
            v.view({kCfg.head_dim, n_kv, width, batch}),
            cache_positions.view({width, batch}),
            *kvarn_batch_valid_columns_,
            kv_table_rows, fidx, *active_gqa_envelope_, a_b, s);
    } else if (kvarn_text_ws_ != nullptr && kv_.valid() &&
        kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2) {
        kvarn_attend_text(qn_v, kn_v, v, cache_positions, fidx, *active_gqa_envelope_, a_v, s);
    } else if (active_sequence_batch_ > 1) {
        const std::int32_t width = active_sequence_width_ > 0 ? active_sequence_width_ : 1;
        const std::int32_t batch = active_sequence_batch_;
        if (width * batch != T) {
            throw std::logic_error("batched GQA attend: T != width*batch");
        }
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        Tensor q_b = qn_v.view({kCfg.head_dim, n_q, width, batch});
        Tensor k_b = kn_v.view({kCfg.head_dim, n_kv, width, batch});
        Tensor v_b = v.view({kCfg.head_dim, n_kv, width, batch});
        Tensor p_b = cache_positions.view({width, batch});
        Tensor a_b = a.view({kCfg.head_dim, n_q, width, batch});
        ops::gqa_attention(q_b, k_b, v_b, p_b, valid, kv_table_rows, kAttnScale,
                           batch_text_kv_->batch_layer_view(fidx), *active_gqa_envelope_, work_, a_b,
                           s);
    } else {
        ops::gqa_attention(qn_v, kn_v, v, cache_positions, Tensor{}, kv_table_rows, kAttnScale,
                           batch_text_kv_->batch_layer_view(fidx), *active_gqa_envelope_, work_, a_v, s);
    }
    tpv_probe("attn.gqa", fidx);
    if (prefill_hidden_override_ != nullptr && fidx == 0) {
        static const bool cr_on = getenv("STARLIGHT_MB_SLOTDBG") != nullptr;
        if (cr_on) {
            static thread_local int cr_seq = 0;
            const bool kvarn_ok = kv_.valid() &&
                kv_.layer_view(static_cast<std::uint32_t>(fidx)).dtype == DType::KVARN_K4V2;
            char arm;
            if (kvarn_lane_ws_ != nullptr && (active_sequence_batch_ > 1 || kvarn_batched_active_) &&
                kvarn_text_ws_ != nullptr && kvarn_ok)
                arm = 'b';
            else if (kvarn_text_ws_ != nullptr && kvarn_ok)
                arm = 's';
            else if (active_sequence_batch_ > 1)
                arm = 'B';
            else
                arm = 'f';
            const bool has_sh = kvarn_text_ws_ != nullptr && !kvarn_text_ws_->text.empty();
            const int scp = has_sh ? (int)kvarn_text_ws_->text[0].committed_pages : -1;
            const int stc = has_sh ? (int)kvarn_text_ws_->text[0].tail_count : -1;
            const int stp = has_sh ? (int)kvarn_text_ws_->text[0].tile_page : -1;
            std::fprintf(stderr,
                "[SLOTDBG6] point=chunkroute seq=%d tid=%p arm=%c bs=%d T=%d base=%u sh=%d/%d/%d\n",
                ++cr_seq, (const void*)&cr_seq, arm, (int)active_sequence_batch_, T,
                text_kv_base_, scp, stc, stp);
            std::fflush(stderr);
        }
    }
    if (getenv("STARLIGHT_MB_NANPROBE") && fidx == 0 && T > 1 && active_sequence_batch_ > 0) {
        std::vector<std::uint16_t> h((size_t)q_loc * T);
        CUDA_CHECK(cudaMemcpy(h.data(), a.data, h.size() * 2, cudaMemcpyDeviceToHost));
        int nan = 0;
        for (auto x : h) nan += ((x & 0x7F80u) == 0x7F80u && (x & 0x007Fu) != 0);
        std::vector<std::uint16_t> hq((size_t)q_loc * T);
        CUDA_CHECK(cudaMemcpy(hq.data(), qn_v.data, hq.size() * 2, cudaMemcpyDeviceToHost));
        int nanq = 0;
        for (auto x : hq) nanq += ((x & 0x7F80u) == 0x7F80u && (x & 0x007Fu) != 0);
        std::vector<std::uint16_t> hk((size_t)kCfg.head_dim * n_kv * T);
        CUDA_CHECK(cudaMemcpy(hk.data(), kn_v.data, hk.size() * 2, cudaMemcpyDeviceToHost));
        int nank = 0;
        for (auto x : hk) nank += ((x & 0x7F80u) == 0x7F80u && (x & 0x007Fu) != 0);
        std::fprintf(stderr, "[NANPROBE] rank=%d attn0_verify_out nan=%d/%d q_nan=%d k_nan=%d "
                             "batch=%d T=%d\n",
                     tp_rank_, nan, (int)h.size(), nanq, nank, active_sequence_batch_, T);
    }

    ops::sigmoid_mul(gate, a_v, s);

    Tensor partial = tp_partial(T);
    multi_gpu::tp_gemv(a, *w.o_proj, partial, s, &work_);
    ar_hint_mlp_gate_up(w.mlp);
    tp_allreduce_fold(partial, x);
}

void TextContext::gdn_mix_tp(const GdnLayerW& w, Tensor& x, int gidx, Phase ph) {
    cudaStream_t s   = ctx_.stream;
    const int T      = x.ne[1];
    const int world  = tp_world_;
    const int k_loc  = kCfg.gdn_k_heads / world;
    const int v_loc  = kCfg.gdn_v_heads / world;
    const int k_rows = k_loc * kCfg.gdn_k_dim;
    const int v_rows = v_loc * kCfg.gdn_v_dim;
    const int qkv_rows  = 2 * k_rows + v_rows;
    const int qkvz_rows = qkv_rows + v_rows;

    const auto control = workspace_recipe::gdn_control<TextConfig>(work_, T);
    Tensor h    = control.hidden;
    Tensor g    = control.g;
    Tensor beta = control.beta;
    Variant::gdn_norm_control_projection(x, *w.input_norm, kCfg.rms_eps, *w.projection, h, g, beta,
                                         work_, s);
    if (starlight::cal::g_cal_dump) {
        const int glob = 4 * (gidx / 3) + (gidx % 3);
        starlight::cal::g_cal_dump(glob, h.data, static_cast<std::size_t>(h.numel()));
    }
    const int g_off = tp_rank_ * v_loc;
    Tensor g_loc    = g.slice(0, g_off, v_loc);
    Tensor beta_loc = beta.slice(0, g_off, v_loc);

    if (ph == Phase::Verify) {
        const int width = active_sequence_width_;
        const int batch = active_sequence_batch_;
        const Tensor& slots = *active_linear_state_slots_;
        Tensor initial_slots = slots;
        Tensor base_slots    = slots;
        if (slots.numel() == 2 * batch || (batch == 1 && slots.numel() == 2)) {
            initial_slots = slots.slice(0, 0, batch);
            base_slots    = slots.slice(0, batch, batch);
        }
        const Tensor valid  = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};

        Tensor qkv = work_.alloc(DType::BF16, {qkv_rows, T});
        Tensor z   = work_.alloc(DType::BF16, {v_rows, T});
        Variant::gdn_input_projection_tp_verify(h, *w.projection, qkv, z, work_, s);
        tpv_probe("gdn.proj", gidx);

        Tensor qkv3 = qkv.view({qkv_rows, width, batch});
        Tensor qc = work_.alloc(DType::BF16, {k_rows, T});
        Tensor kc = work_.alloc(DType::BF16, {k_rows, T});
        Tensor vc = work_.alloc(DType::BF16, {v_rows, T});
        Tensor conv_states = state_.conv.at(static_cast<std::size_t>(gidx));
        if (batch > 1 && gidx == 0 && getenv("STARLIGHT_MB_DBG") && !gdn_dbg_done_) {
            gdn_dbg_done_ = true;
            std::int32_t islot_h[8] = {0}, bslot_h[8] = {0};
            CUDA_CHECK(cudaMemcpy(islot_h, initial_slots.data,
                                  std::min(batch, 8) * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(bslot_h, base_slots.data,
                                  std::min(batch, 8) * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            std::fprintf(stderr, "[MB-DBG gdn] conv_states=(%d,%d,%d,%d) slot_count=%d "
                                 "initial={%d,%d} base={%d,%d} batch=%d width=%d T=%d\n",
                         conv_states.ne[0], conv_states.ne[1], conv_states.ne[2], conv_states.ne[3],
                         state_.slot_count(), islot_h[0], islot_h[1], bslot_h[0], bslot_h[1],
                         batch, width, T);
        }
        ops::causal_conv1d_silu_snapshot_split3(qkv3, *w.conv1d, conv_states, valid, initial_slots,
                                                base_slots, qc, kc, vc, s);
        tpv_probe("gdn.conv", gidx);
        tpv_probe("gdn.extract", gidx);

        Tensor q4 = qc.view({kCfg.gdn_k_dim, k_loc, width, batch});
        Tensor k4 = kc.view({kCfg.gdn_k_dim, k_loc, width, batch});
        Tensor v4 = vc.view({kCfg.gdn_v_dim, v_loc, width, batch});
        Tensor g_buf = work_.alloc(DType::FP32, {v_loc, T});
        Tensor beta_buf = work_.alloc(DType::FP32, {v_loc, T});
        multi_gpu::tp_unpack_gbeta_strided(g, beta, g_buf, beta_buf, g_off, v_loc,
                                           TextConfig::gdn_value_heads, T, s);
        tpv_probe("gdn.gbeta", gidx);
        Tensor g4 = g_buf.view({v_loc, width, batch});
        Tensor b4 = beta_buf.view({v_loc, width, batch});
        Tensor o4 = work_.alloc(DType::BF16, {kCfg.gdn_v_dim, v_loc, width, batch});
        Tensor rec_states = state_.recurrent.at(static_cast<std::size_t>(gidx));
        static const int qkv_step = []() {
            const char* e = getenv("STARLIGHT_MB_QKVDBG_STEP");
            return e ? std::atoi(e) : -1;
        }();
        if (qkv_step >= 0 && ph == Phase::Verify && decode_step_ == qkv_step && batch > 0) {
            auto hash_t = [&](const char* n, const Tensor& t) {
                std::vector<std::uint8_t> b(t.bytes());
                CUDA_CHECK(cudaMemcpyAsync(b.data(), t.data, t.bytes(),
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::uint64_t ha = 0xcbf29ce484222325ULL;
                for (std::size_t i = 0; i < b.size(); ++i) { ha ^= b[i]; ha *= 0x100000001b3ULL; }
                std::printf("[QKVDBG] step=%d gidx=%d %s bytes=%zu hash=%016llx\n", decode_step_,
                            gidx, n, b.size(), (unsigned long long)ha);
                for (int bb2 = 0; bb2 < 2; ++bb2) {
                    const std::size_t per = b.size() / 2;
                    std::uint64_t hb = 0xcbf29ce484222325ULL;
                    for (std::size_t i = 0; i < per; ++i) { hb ^= b[bb2 * per + i]; hb *= 0x100000001b3ULL; }
                    std::printf("[QKVDBG] step=%d gidx=%d %s b=%d hash=%016llx\n", decode_step_,
                                gidx, n, bb2, (unsigned long long)hb);
                }
            };
            if (gidx == 0) {
                std::vector<int> vh(batch, -1), ih(batch, -1), bh(batch, -1);
                if (valid.data != nullptr) {
                    CUDA_CHECK(cudaMemcpy(vh.data(), valid.data, batch * 4, cudaMemcpyDeviceToHost));
                }
                CUDA_CHECK(cudaMemcpy(ih.data(), initial_slots.data, batch * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(bh.data(), base_slots.data, batch * 4, cudaMemcpyDeviceToHost));
                std::printf("[QKVDBG] step=%d Batch=%d width=%d T=%d valid={%d,%d} init={%d,%d} base={%d,%d}\n",
                            decode_step_, batch, width, T, vh[0], batch > 1 ? vh[1] : -1,
                            ih[0], batch > 1 ? ih[1] : -1, bh[0], batch > 1 ? bh[1] : -1);
            }
            hash_t("q4", q4); hash_t("k4", k4); hash_t("v4", v4);
            hash_t("g4", g4); hash_t("b4", b4);
            std::fflush(stdout);
        }
        ops::gated_delta_net_snapshot(q4, k4, v4, g4, b4, kGdnScale, true,
                                      rec_states, valid, initial_slots, base_slots, o4, s);
        tpv_probe("gdn.delta", gidx);

        Tensor on4 = work_.alloc(DType::BF16, {kCfg.gdn_v_dim, v_loc, width, batch});
        Tensor z4  = z.view({kCfg.gdn_v_dim, v_loc, width, batch});
        ops::gated_rmsnorm(o4, *w.gdn_norm, z4, kCfg.rms_eps, on4, s);
        tpv_probe("gdn.rms", gidx);
        if (getenv("STARLIGHT_MB_NANPROBE") && gidx == 0 && ph == Phase::Verify) {
            std::vector<std::uint16_t> h((size_t)kCfg.gdn_v_dim * v_loc * T);
            CUDA_CHECK(cudaMemcpy(h.data(), on4.data, h.size() * 2, cudaMemcpyDeviceToHost));
            int nan = 0;
            for (auto x : h) nan += ((x & 0x7F80u) == 0x7F80u && (x & 0x007Fu) != 0);
            std::fprintf(stderr, "[NANPROBE] rank=%d gdn0_verify_out nan=%d/%d\n",
                         tp_rank_, nan, (int)h.size());
        }

        Tensor partial = work_.alloc(DType::BF16, {kCfg.hidden, T});
        multi_gpu::tp_gemv(on4.view({v_rows, T}), *w.out_proj, partial, s, &work_);
        tpv_probe("gdn.gemv", gidx);
        ar_hint_mlp_gate_up(w.mlp);
        tp_group_->allreduce_local_bf16(tp_rank_, partial.data,
                                        static_cast<std::size_t>(partial.numel()), x.data);
        tpv_probe("gdn.ar", gidx);
        return;
    }

    Tensor qkv = work_.alloc(DType::BF16, {qkvz_rows, T});
    Variant::gdn_input_projection_tp(h, *w.projection, qkv, work_, s);
    const bool c_planes = ph == Phase::Prefill && gidx == 0 &&
                          std::getenv("STARLIGHT_C_PLANES") != nullptr &&
                          std::getenv("STARLIGHT_C_DUMP") != nullptr;
    if (c_planes) {
        static thread_local bool c_planes_armed = false;
        if (!c_planes_armed) {
            std::fprintf(stderr, "[C-PLANES] armed dir=%s gidx=0 T=%d planes=GP,GS,GW,GR,GG (state-in/out pairs)\n",
                         std::getenv("STARLIGHT_C_DUMP"), T);
            std::fflush(stderr);
            c_planes_armed = true;
        }
        multi_gpu::c_dump_bf16("GP", 0, tp_rank_, qkv.data,
                               static_cast<int>(qkv.bytes() / 2), s);
    }

    Tensor qkv_conv, z;
    if (T == 1) {
        qkv_conv = qkv.slice(0, 0, qkv_rows);
        z        = qkv.slice(0, qkv_rows, v_rows);
    } else {
        qkv_conv = work_.alloc(DType::BF16, {qkv_rows, T});
        z        = work_.alloc(DType::BF16, {v_rows, T});
        multi_gpu::tp_unpack_gdn_qkvz(qkv, qkv_conv, z, qkv_rows, v_rows, T, s);
    }
    Tensor qc = work_.alloc(DType::BF16, {k_rows, T});
    Tensor kc = work_.alloc(DType::BF16, {k_rows, T});
    Tensor vc = work_.alloc(DType::BF16, {v_rows, T});
    Tensor conv_state = state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_current_slot_);
    if (c_planes) {
        multi_gpu::c_dump_bf16("GS", 0, tp_rank_, conv_state.data,
                               static_cast<int>(conv_state.bytes() / 2), s);
    }
    ops::causal_conv1d_silu_split3(qkv_conv, *w.conv1d, conv_state, conv_state, qc, kc, vc, s);
    if (c_planes) {
        multi_gpu::c_dump_bf16("GW", 0, tp_rank_, conv_state.data,
                               static_cast<int>(conv_state.bytes() / 2), s);
    }

    Tensor q_recurrent = qc.view({kCfg.gdn_k_dim, k_loc, T});
    Tensor k_recurrent = kc.view({kCfg.gdn_k_dim, k_loc, T});
    Tensor vv          = vc.view({kCfg.gdn_v_dim, v_loc, T});
    Tensor o           = work_.alloc(DType::BF16, {kCfg.gdn_v_dim, v_loc, T});
    Tensor recurrent_state =
        state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_current_slot_);
    if (c_planes) {
        multi_gpu::c_dump_bf16("GR", 0, tp_rank_, recurrent_state.data,
                               static_cast<int>(recurrent_state.bytes() / 2), s);
    }

    Tensor g_buf, beta_buf;
    Tensor g_in    = g_loc;
    Tensor beta_in = beta_loc;
    if (T > 1) {
        g_buf    = work_.alloc(DType::FP32, {v_loc, T});
        beta_buf = work_.alloc(DType::FP32, {v_loc, T});
        multi_gpu::tp_unpack_gbeta_strided(g, beta, g_buf, beta_buf, g_off, v_loc,
                                           TextConfig::gdn_value_heads, T, s);
        g_in    = g_buf;
        beta_in = beta_buf;
    }
    ops::gated_delta_net(q_recurrent, k_recurrent, vv, g_in, beta_in, kGdnScale,
                         true, work_, recurrent_state, o, s);
    if (c_planes) {
        multi_gpu::c_dump_bf16("GG", 0, tp_rank_, recurrent_state.data,
                               static_cast<int>(recurrent_state.bytes() / 2), s);
    }

    Tensor on = work_.alloc(DType::BF16, {kCfg.gdn_v_dim, v_loc, T});
    Tensor z3 = z.view({kCfg.gdn_v_dim, v_loc, T});
    ops::gated_rmsnorm(o, *w.gdn_norm, z3, kCfg.rms_eps, on, s);

    Tensor partial = tp_partial(T);
    multi_gpu::tp_gemv(on.view({v_rows, T}), *w.out_proj, partial, s, &work_);
    ar_hint_mlp_gate_up(w.mlp);
    tp_allreduce_fold(partial, x);
    (void)ph;
}

void TextContext::gdn_mix(const GdnLayerW& w, Tensor& x, int gidx, Phase ph) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    if (tp_group_ != nullptr && tp_rank_ >= 0) {
        gdn_mix_tp(w, x, gidx, ph);
        return;
    }

    const auto control = workspace_recipe::gdn_control<TextConfig>(work_, T);
    Tensor h           = control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    Variant::gdn_norm_control_projection(x, *w.input_norm, kCfg.rms_eps, *w.projection, h, g, beta,
                                         work_, s);

    const auto projection = workspace_recipe::gdn_projection<TextConfig>(work_, T);
    Tensor z              = projection.output_gate.view({kCfg.gdn_v_dim, kCfg.gdn_v_heads, T});
    Tensor qc             = projection.query;
    Tensor kc             = projection.key;
    Tensor vc             = projection.value;
    if (ph == Phase::Verify) {
        if (active_sequence_batch_ == 0 || active_linear_state_slots_ == nullptr) {
            throw std::logic_error(
                "Verify GDN requires an explicit sequence batch and state slots");
        }
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("GDN sequence batch binding does not match aggregate columns");
        }
        Tensor projection_input = h.view({kCfg.hidden, width, active_sequence_batch_});
        Tensor query_output     = qc.view({kCfg.key_dim, width, active_sequence_batch_});
        Tensor key_output       = kc.view({kCfg.key_dim, width, active_sequence_batch_});
        Tensor value_output     = vc.view({kCfg.value_dim, width, active_sequence_batch_});
        Tensor gate_output      = z.view({kCfg.value_dim, width, active_sequence_batch_});
        Tensor& conv_states     = state_.conv.at(static_cast<std::size_t>(gidx));
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            if (replay_records_ == nullptr) {
                throw std::logic_error("Replay-record GDN has no record storage");
            }
            GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
            if (records.conv.ne[1] > width) { records.conv = records.conv.slice(1, 0, width); }
            Variant::gdn_input_projection_record(projection_input, *w.projection, *w.conv1d,
                                                 conv_states, valid, *active_linear_state_slots_,
                                                 records.conv, query_output, key_output,
                                                 value_output, gate_output, ph, work_, s);
        } else {
            Variant::gdn_input_projection_snapshot(
                projection_input, *w.projection, *w.conv1d, conv_states, valid,
                *active_linear_state_slots_, *active_linear_state_slots_, query_output, key_output,
                value_output, gate_output, ph, work_, s);
        }
    } else {
        const auto conv = workspace_recipe::gdn_prefill_conv<TextConfig>(work_, T);
        Tensor qkv      = conv.projected;
        Variant::gdn_input_projection(h, *w.projection, qkv, z, ph, work_, s);
        Tensor qkv_c = conv.convolved;
        Tensor conv_state =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_current_slot_);
        (void)qkv_c;
        ops::causal_conv1d_silu_split3(qkv, *w.conv1d, conv_state, conv_state, qc, kc, vc, s);
    }

    Tensor q_recurrent = qc.view({kCfg.gdn_k_dim, kCfg.gdn_k_heads, T});
    Tensor k_recurrent = kc.view({kCfg.gdn_k_dim, kCfg.gdn_k_heads, T});

    Tensor vv = vc.view({kCfg.gdn_v_dim, kCfg.gdn_v_heads, T});
    Tensor o  = workspace_recipe::gdn_recurrent_output<TextConfig>(work_, T).view(
        {kCfg.gdn_v_dim, kCfg.gdn_v_heads, T});
    if (ph == Phase::Verify) {
        Tensor& recurrent_states = state_.recurrent.at(static_cast<std::size_t>(gidx));
        const std::int32_t width = active_sequence_width_;
        Tensor q_batch =
            q_recurrent.view({kCfg.gdn_k_dim, kCfg.gdn_k_heads, width, active_sequence_batch_});
        Tensor k_batch =
            k_recurrent.view({kCfg.gdn_k_dim, kCfg.gdn_k_heads, width, active_sequence_batch_});
        Tensor v_batch = vv.view({kCfg.gdn_v_dim, kCfg.gdn_v_heads, width, active_sequence_batch_});
        Tensor g_batch = g.view({kCfg.gdn_v_heads, width, active_sequence_batch_});
        Tensor beta_batch = beta.view({kCfg.gdn_v_heads, width, active_sequence_batch_});
        Tensor out_batch =
            o.view({kCfg.gdn_v_dim, kCfg.gdn_v_heads, width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
            if (records.key.ne[2] > width) {
                records.key   = records.key.slice(2, 0, width);
                records.value = records.value.slice(2, 0, width);
                records.gate  = records.gate.slice(2, 0, width);
            }
            ops::gated_delta_net_replay_record(q_batch, k_batch, v_batch, g_batch, beta_batch,
                                               kGdnScale, recurrent_states, valid,
                                               *active_linear_state_slots_, records.key,
                                               records.value, records.gate, out_batch, s);
        } else {
            ops::gated_delta_net_snapshot(q_batch, k_batch, v_batch, g_batch, beta_batch, kGdnScale,
                                          true, recurrent_states, valid,
                                          *active_linear_state_slots_, *active_linear_state_slots_,
                                          out_batch, s);
        }
    } else {
        Tensor recurrent_state =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_current_slot_);
        ops::gated_delta_net(q_recurrent, k_recurrent, vv, g, beta, kGdnScale,
                             true, work_, recurrent_state, o, s);
    }

    Tensor on = workspace_recipe::gdn_normalized_output<TextConfig>(work_, T).view(
        {kCfg.gdn_v_dim, kCfg.gdn_v_heads, T});
    ops::gated_rmsnorm(o, *w.gdn_norm, z, kCfg.rms_eps, on, s);

    Variant::gdn_output_projection(on.view({kCfg.value_dim, T}), *w.out_proj, x, ph, work_, s);
}

void TextContext::ar_hint_weights(const Weight* const* weights, int count) {
    if (tp_group_ == nullptr || tp_rank_ < 0) { return; }
    multi_gpu::L2PrefetchSegment segs[kArHintWeights];
    int n = 0;
    for (int i = 0; i < count && n < kArHintWeights; ++i) {
        const Weight* w = weights[i];
        if (w == nullptr || w->qdata == nullptr || w->n <= 0 || w->k <= 0) { continue; }
        segs[n++] = {w->qdata, static_cast<std::size_t>(w->n) * static_cast<std::size_t>(w->k) / 2u};
    }
    tp_group_->set_ar_l2_prefetch_hint(tp_rank_, segs, n);
}

template <class V, class Payload>
[[nodiscard]] const Weight* wp10_post_mixer_first(const Payload& p) {
    if constexpr (requires { V::post_mixer_first_weight(p); }) { return V::post_mixer_first_weight(p); }
    else { (void)p; return nullptr; }
}
template <class V, class Payload, class Out>
[[nodiscard]] int wp10_attention_inputs(const Payload& p, Out& out) {
    if constexpr (requires { V::attention_input_weights(p, out); }) { return V::attention_input_weights(p, out); }
    else { (void)p; (void)out; return 0; }
}
template <class V, class Payload, class Out>
[[nodiscard]] int wp10_gdn_inputs(const Payload& p, Out& out) {
    if constexpr (requires { V::gdn_input_weights(p, out); }) { return V::gdn_input_weights(p, out); }
    else { (void)p; (void)out; return 0; }
}

void TextContext::ar_hint_mlp_gate_up(const MlpW& mlp) {
    const Weight* w[1] = {mlp.payload != nullptr ? wp10_post_mixer_first<Variant>(*mlp.payload) : nullptr};
    ar_hint_weights(w, 1);
}

int TextContext::stage_input_weights_of_layer(int layer, const Weight* (&out)[kArHintWeights]) const {
    if (layer < stage_first_layer_ || layer >= stage_last_layer_) { return 0; }
    if (ModelConfig::is_full(layer)) {
        const int fidx = static_cast<int>(static_cast<std::size_t>(ModelConfig::full_idx(layer)) - full_base_);
        const FullLayerW& full = full_.at(static_cast<std::size_t>(fidx));
        return full.projection != nullptr ? wp10_attention_inputs<Variant>(*full.projection, out) : 0;
    }
    const int gidx = static_cast<int>(static_cast<std::size_t>(ModelConfig::gdn_idx(layer)) - gdn_base_);
    const GdnLayerW& gdn = gdn_.at(static_cast<std::size_t>(gidx));
    return gdn.projection != nullptr ? wp10_gdn_inputs<Variant>(*gdn.projection, out) : 0;
}

void TextContext::mlp_tail(const Tensor* post_norm, const MlpW& m, Tensor& x, Phase ph) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    Tensor h       = workspace_recipe::post_mixer_hidden<TextConfig>(work_, T);
    ops::rmsnorm(x, *post_norm, kCfg.rms_eps, true, h, s);

    if (tp_group_ != nullptr && tp_rank_ >= 0) {
        Tensor partial = tp_partial(T);
        static const bool tp2_hilo_ar = std::getenv("STARLIGHT_TP2_HILO_AR") != nullptr;
        if (tp2_hilo_ar) {
            Tensor partial_lo = work_.alloc(DType::BF16, {x.ne[0], T});
            Variant::post_mixer_tp(h, *m.payload, partial, work_, s, &partial_lo);
            tpv_probe("mlp.tp", 0);
            tp_group_->allreduce_local_bf16(tp_rank_, partial.data,
                                            static_cast<std::size_t>(partial.numel()), nullptr);
            tp_group_->allreduce_local_bf16(tp_rank_, partial_lo.data,
                                            static_cast<std::size_t>(partial_lo.numel()),
                                            nullptr);
            ops::residual_add(partial, x, s);
            ops::residual_add(partial_lo, x, s);
            tpv_probe("mlp.ar", 0);
            return;
        }
        Variant::post_mixer_tp(h, *m.payload, partial, work_, s);
        tpv_probe("mlp.tp", 0);
        ar_hint_weights(ar_next_stage_weights_, ar_next_stage_count_);
        tp_allreduce_fold(partial, x);
        tpv_probe("mlp.ar", 0);
        return;
    }

    Variant::post_mixer(h, *m.payload, x, ph, work_, s);
}

template <class Tap>
void TextContext::run_layers(Tensor& x, Phase ph, Tap& tap) {
    const bool prefill = ph == Phase::Prefill;
    const bool vlhash = [&] {
        const char* e = std::getenv("STARLIGHT_MB_HASHPT");
        return e != nullptr && std::string(e) != "0" && ph == Phase::Verify &&
               vlhash_batched_verify_scope_;
    }();
    const int vl_cols = static_cast<int>(x.ne[1]);
    auto vl_dump = [&](int layer) {
        if (!vlhash) { return; }
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(kCfg.hidden) * vl_cols);
        CUDA_CHECK(cudaMemcpyAsync(bits.data(), x.data, bits.size() * 2,
                                   cudaMemcpyDeviceToHost, ctx_.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));
        for (int c = 0; c < vl_cols; ++c) {
            std::uint64_t h = 1469598103934665603ull;
            for (int i = 0; i < kCfg.hidden; ++i) {
                h ^= bits[static_cast<std::size_t>(c) * kCfg.hidden + i];
                h *= 1099511628211ull;
            }
            std::fprintf(stderr, "[VLHASH] rank=%d layer=%d col=%d hash=%016llx\n", tp_rank_, layer, c,
                         (unsigned long long)h);
        }
    };
    const bool c_layers = prefill && std::getenv("STARLIGHT_C_LAYERS") != nullptr &&
                          std::getenv("STARLIGHT_C_DUMP") != nullptr;
    if (c_layers) {
        static thread_local bool c_layers_armed = false;
        if (!c_layers_armed) {
            std::fprintf(stderr, "[C-LDUMP] armed dir=%s layers=%d ranks=%d elems=%d (len=%d, bf16 raw, LE+LA sites)\n",
                         std::getenv("STARLIGHT_C_DUMP"),
                         static_cast<int>(stage_last_layer_ - stage_first_layer_),
                         tp_group_ ? tp_group_->size() : 1,
                         kCfg.hidden * vl_cols, vl_cols);
            std::fflush(stderr);
            c_layers_armed = true;
        }
    }
    auto cl_dump = [&](int layer) {
        if (!c_layers) { return; }
        const int ne = kCfg.hidden * vl_cols;
        if (layer < 0) {
            multi_gpu::c_advance_pass();
            std::fprintf(stderr, "[C-LDUMP] pass=%d len=%d rank=%d req=%08llx (LE+LA site set)\n",
                         multi_gpu::c_pass(), vl_cols,
                         tp_rank_ >= 0 ? tp_rank_ : 0,
                         (unsigned long long)(multi_gpu::get_r1_prompt_tag() & 0xffffffffull));
            std::fflush(stderr);
            multi_gpu::c_dump_bf16("LE", 0, tp_rank_ >= 0 ? tp_rank_ : 0, x.data, ne, ctx_.stream);
        } else {
            multi_gpu::c_dump_bf16("LA", layer, tp_rank_ >= 0 ? tp_rank_ : 0, x.data, ne, ctx_.stream);
        }
    };
    vl_dump(-1);
    cl_dump(-1);
    for (int layer = stage_first_layer_; layer < stage_last_layer_; ++layer) {
        if (ModelConfig::is_full(layer)) {
            const int fidx =
                static_cast<int>(static_cast<std::size_t>(ModelConfig::full_idx(layer)) - full_base_);
            const FullLayerW& full = full_.at(static_cast<std::size_t>(fidx));
            nvtx::ScopedRange layer_range(
                prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull,
                nvtx::Category::Attention, static_cast<std::uint64_t>(layer));
            {
                nvtx::ScopedRange mixer_range(
                    prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention,
                    nvtx::Category::Attention, static_cast<std::uint64_t>(layer));
                auto mixer_scope = work_.scope();
                attn_mix(full, x, fidx, ph);
            }
            {
                nvtx::ScopedRange post_mixer_range(
                    prefill ? nvtx::Name::PrefillPostMixer : nvtx::Name::VerifyPostMixer,
                    nvtx::Category::PostMixer, static_cast<std::uint64_t>(layer));
                auto mlp_scope = work_.scope();
                ar_next_stage_count_ = stage_input_weights_of_layer(layer + 1, ar_next_stage_weights_);
                mlp_tail(full.post_attn_norm, full.mlp, x, ph);
                if constexpr (Tap::enabled) { tap.capture_layer(layer, x, ctx_.stream); }
            }
        } else {
            const int gidx =
                static_cast<int>(static_cast<std::size_t>(ModelConfig::gdn_idx(layer)) - gdn_base_);
            const GdnLayerW& gdn = gdn_.at(static_cast<std::size_t>(gidx));
            nvtx::ScopedRange layer_range(prefill ? nvtx::Name::PrefillLayerGdn
                                                  : nvtx::Name::VerifyLayerGdn,
                                          nvtx::Category::Gdn, static_cast<std::uint64_t>(layer));
            {
                nvtx::ScopedRange mixer_range(
                    prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn, nvtx::Category::Gdn,
                    static_cast<std::uint64_t>(layer));
                auto mixer_scope = work_.scope();
                gdn_mix(gdn, x, gidx, ph);
            }
            {
                nvtx::ScopedRange post_mixer_range(
                    prefill ? nvtx::Name::PrefillPostMixer : nvtx::Name::VerifyPostMixer,
                    nvtx::Category::PostMixer, static_cast<std::uint64_t>(layer));
                auto mlp_scope = work_.scope();
                ar_next_stage_count_ = stage_input_weights_of_layer(layer + 1, ar_next_stage_weights_);
                mlp_tail(gdn.post_attn_norm, gdn.mlp, x, ph);
                if constexpr (Tap::enabled) { tap.capture_layer(layer, x, ctx_.stream); }
            }
        }
        vl_dump(layer);
        cl_dump(layer);
    }
    ar_next_stage_count_ = 0;
    vl_dump(9999);
}

void TextContext::run_layers(Tensor& x, Phase ph) {
    NullTap tap;
    run_layers(x, ph, tap);
}

int TextContext::ar_overlap_group_len(int len) const {
    static const bool enabled = [] {
        const char* e = std::getenv("STARLIGHT_TP2_AR_OVERLAP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool plain_only = std::getenv("STARLIGHT_TP2_HILO_AR") != nullptr ||
                                   (std::getenv("STARLIGHT_C_LAYERS") != nullptr && std::getenv("STARLIGHT_C_DUMP") != nullptr);
    static const int min_len = [] {
        const char* e = std::getenv("STARLIGHT_TP2_AR_OVERLAP_MIN");
        return e != nullptr ? std::max(256, std::atoi(e)) : 256;
    }();
    if (!enabled || plain_only || tp_group_ == nullptr || tp_rank_ < 0 || ar_overlap_.failed || len < min_len) { return 0; }
    const int a = ((len / 2 + 127) / 128) * 128;
    return (len - a >= 128) ? a : 0;
}

Tensor TextContext::tp_partial(int T) {
    if (!ar_overlap_.active) { return work_.alloc(DType::BF16, {kCfg.hidden, T}); }
    const std::size_t plane = ar_overlap_.partial_cap_tokens * static_cast<std::size_t>(kCfg.hidden) * sizeof(std::uint16_t);
    auto* base              = static_cast<unsigned char*>(ar_overlap_.partial_dev) + static_cast<std::size_t>(ar_overlap_.group) * plane;
    return Tensor(base, DType::BF16, {kCfg.hidden, T});
}

void TextContext::tp_allreduce_fold(Tensor& partial, Tensor& x) {
    if (!ar_overlap_.active) {
        tp_group_->allreduce_local_bf16(tp_rank_, partial.data, static_cast<std::size_t>(partial.numel()), x.data);
        return;
    }
    const int g = ar_overlap_.group;
    if (ar_overlap_.pending[g] != nullptr) {
        throw std::logic_error("TextContext: the overlapped all-reduce of this token group is still pending (a phase skipped its wait)");
    }
    ar_overlap_.pending[g] = tp_group_->allreduce_local_bf16_async(tp_rank_, partial.data, static_cast<std::size_t>(partial.numel()), x.data);
}

void TextContext::ar_wait_group(int group) {
    if (ar_overlap_.pending[group] != nullptr) {
        tp_group_->wait_event(tp_rank_, ar_overlap_.pending[group]);
        ar_overlap_.pending[group] = nullptr;
    }
}

bool TextContext::run_layers_grouped(Tensor& x, const Tensor& positions, const Tensor& rope_positions, std::int32_t visible_base) {
    const int len   = static_cast<int>(x.ne[1]);
    const int len_a = ar_overlap_group_len(len);
    if (len_a == 0) { return false; }
    if (ar_overlap_.partial_dev == nullptr) {
        const std::size_t cap = std::max<std::size_t>(static_cast<std::size_t>(prefill_chunk_), static_cast<std::size_t>(len));
        void* p               = nullptr;
        if (cudaMalloc(&p, 2 * cap * static_cast<std::size_t>(kCfg.hidden) * sizeof(std::uint16_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            ar_overlap_.failed = true;
            std::fprintf(stderr, "[ar-overlap] rank=%d: the partial planes did not fit (%zu bytes): overlap off\n", tp_rank_,
                         2 * cap * static_cast<std::size_t>(kCfg.hidden) * sizeof(std::uint16_t));
            return false;
        }
        ar_overlap_.partial_dev        = p;
        ar_overlap_.partial_cap_tokens = cap;
    }
    {
        static thread_local int seen[512];
        static thread_local int n_seen = 0;
        bool known                     = false;
        for (int i = 0; i < n_seen; ++i) { known = known || seen[i] == len; }
        if (!known && n_seen < 512) {
            seen[n_seen++] = len;
            std::fprintf(stderr, "[ar-overlap] rank=%d armed: chunk of %d columns = groups %d | %d, comm stream behind each projection\n", tp_rank_, len, len_a,
                         len - len_a);
        }
    }
    const int len_b = len - len_a;
    struct Group {
        int off, len;
        Tensor x, pos, rope;
        ops::GqaExecutionEnvelope env;
    };
    Group grp[2];
    const int offs[2] = {0, len_a};
    const int lens[2] = {len_a, len_b};
    for (int g = 0; g < 2; ++g) {
        grp[g].off  = offs[g];
        grp[g].len  = lens[g];
        grp[g].x    = x.slice(1, offs[g], lens[g]);
        grp[g].pos  = positions.slice(0, offs[g], lens[g]);
        grp[g].rope = rope_positions.slice(0, offs[g], lens[g]);
        const auto visible = static_cast<std::uint32_t>(visible_base + offs[g] + lens[g]);
        grp[g].env         = ops::GqaExecutionEnvelope{visible, visible};
    }

    const Tensor* saved_cache                       = active_cache_positions_;
    const Tensor* saved_rope                        = active_rope_positions_;
    const ops::GqaExecutionEnvelope* saved_envelope = active_gqa_envelope_;
    const int saved_hint_count                      = ar_next_stage_count_;
    ar_next_stage_count_                            = 0;
    ar_overlap_.pending[0] = ar_overlap_.pending[1] = nullptr;
    ar_overlap_.active                              = true;
    auto leave = [&] {
        ar_overlap_.active   = false;
        active_cache_positions_ = saved_cache;
        active_rope_positions_  = saved_rope;
        active_gqa_envelope_    = saved_envelope;
        ar_next_stage_count_    = saved_hint_count;
    };
    try {
        for (int layer = stage_first_layer_; layer < stage_last_layer_; ++layer) {
            const bool full = ModelConfig::is_full(layer);
            for (int pass = 0; pass < 2; ++pass) {
                for (int g = 0; g < 2; ++g) {
                    ScopedPositions scoped_cache(active_cache_positions_, grp[g].pos);
                    ScopedPositions scoped_rope(active_rope_positions_, grp[g].rope);
                    ScopedEnvelope scoped_envelope(active_gqa_envelope_, grp[g].env);
                    ar_overlap_.group = g;
                    ar_wait_group(g);
                    if (full) {
                        const int fidx = static_cast<int>(static_cast<std::size_t>(ModelConfig::full_idx(layer)) - full_base_);
                        const FullLayerW& fw = full_.at(static_cast<std::size_t>(fidx));
                        if (pass == 0) {
                            nvtx::ScopedRange r(nvtx::Name::PrefillAttention, nvtx::Category::Attention, static_cast<std::uint64_t>(layer));
                            auto scope = work_.scope();
                            attn_mix(fw, grp[g].x, fidx, Phase::Prefill);
                        } else {
                            nvtx::ScopedRange r(nvtx::Name::PrefillPostMixer, nvtx::Category::PostMixer, static_cast<std::uint64_t>(layer));
                            auto scope = work_.scope();
                            mlp_tail(fw.post_attn_norm, fw.mlp, grp[g].x, Phase::Prefill);
                        }
                    } else {
                        const int gidx = static_cast<int>(static_cast<std::size_t>(ModelConfig::gdn_idx(layer)) - gdn_base_);
                        const GdnLayerW& gw = gdn_.at(static_cast<std::size_t>(gidx));
                        if (pass == 0) {
                            nvtx::ScopedRange r(nvtx::Name::PrefillGdn, nvtx::Category::Gdn, static_cast<std::uint64_t>(layer));
                            auto scope = work_.scope();
                            gdn_mix(gw, grp[g].x, gidx, Phase::Prefill);
                        } else {
                            nvtx::ScopedRange r(nvtx::Name::PrefillPostMixer, nvtx::Category::PostMixer, static_cast<std::uint64_t>(layer));
                            auto scope = work_.scope();
                            mlp_tail(gw.post_attn_norm, gw.mlp, grp[g].x, Phase::Prefill);
                        }
                    }
                }
            }
        }
        ar_wait_group(0);
        ar_wait_group(1);
    } catch (...) {
        leave();
        throw;
    }
    leave();
    return true;
}

template <class Tap>
PrefillChunkResult
TextContext::prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                          const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end) {
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(ids.size());
    const int chunk          = static_cast<int>(prefill_chunk_);
    const std::uint32_t base = text_kv_base_;

    if (text_prefill != nullptr) {
        if (multimodal != nullptr || base != text_prefill->begin ||
            text_prefill->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill chunk does not match its full prompt");
        }
    }
    if (multimodal != nullptr) {
        if (base != multimodal->begin ||
            multimodal->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("multimodal prefill suffix does not match its cache base");
        }
        if (multimodal->positions.size() != 3 * multimodal->token_ids.size()) {
            throw std::invalid_argument("multimodal positions must have shape [3,T]");
        }
        if (multimodal->vision == nullptr) {
            throw std::invalid_argument("multimodal prefill requires a Vision session");
        }
        rope_delta_ = multimodal->rope_delta;
    } else {
        rope_delta_ = text_rope_delta_;
    }
    ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);

    if (static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(T) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill absolute position exceeds int32");
    }
    const int base_i = static_cast<int>(base);

    const std::int64_t base64         = static_cast<std::int64_t>(base);
    const std::int64_t checkpoint_abs = prefill_rewrite_checkpoint_frontier_;
    const bool has_rewrite_checkpoint =
        checkpoint_abs > base64 && checkpoint_abs <= base64 + static_cast<std::int64_t>(T);
    const int checkpoint_rel =
        has_rewrite_checkpoint ? static_cast<int>(checkpoint_abs - base64) : -1;
    const std::int32_t rewrite_checkpoint_slot = linear_state_rewrite_checkpoint_slot_;

    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value();
    if (prepare_mtp_prompt &&
        mtp_proposal_extent_ > static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("MTP proposal extent exceeds the configured draft window");
    }
    int t0 = 0;
    for (; t0 < T;) {
        int len = std::min(chunk, T - t0);
        if (checkpoint_rel > 0 && t0 < checkpoint_rel && t0 + len > checkpoint_rel) {
            len = checkpoint_rel - t0;
        }
        work_.reset();

        VisionChunk vision_chunk;
        const std::uint32_t prompt_t0 = base + static_cast<std::uint32_t>(t0);
        if (multimodal != nullptr) {
            if (multimodal->vision == nullptr) {
                throw std::logic_error("multimodal prefill has no Vision session");
            }
            vision_chunk =
                multimodal->vision->prepare_chunk(prompt_t0, static_cast<std::uint32_t>(len));
            len = vision_chunk.length;
        }
        const bool is_last = finalize_at_end && (t0 + len == T);
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(len));

        {
            std::vector<std::int32_t> local_scatter_indices;
            std::int32_t visual_begin = 0;
            if (vision_chunk.control != nullptr) {
                const auto scatter =
                    std::span<const std::int32_t>(vision_chunk.control->scatter_indices);
                const auto begin = std::lower_bound(scatter.begin(), scatter.end(), prompt_t0);
                const auto end   = std::lower_bound(begin, scatter.end(), prompt_t0 + len);
                const auto count = static_cast<std::int32_t>(end - begin);
                visual_begin     = static_cast<std::int32_t>(begin - scatter.begin());
                local_scatter_indices.resize(static_cast<std::size_t>(count));
                for (std::int32_t i = 0; i < count; ++i) {
                    local_scatter_indices[static_cast<std::size_t>(i)] =
                        begin[i] - static_cast<std::int32_t>(prompt_t0);
                }
            }

            const std::int32_t rope_axes = multimodal != nullptr ? 3 : (rope_delta_ != 0 ? 1 : 0);
            const auto roots             = workspace_recipe::text_prefill_roots<TextConfig>(
                work_, len, rope_axes, static_cast<std::int32_t>(local_scatter_indices.size()));
            Tensor ids_device = Tensor(prefill_input_dev(0, static_cast<std::size_t>(len)),
                                       DType::I32, {len});
            Tensor positions  = Tensor(prefill_input_dev(1, static_cast<std::size_t>(len)),
                                       DType::I32, {len});
            copy_i32(ids.data() + t0, ids_device, s);
            ops::fill_i32_positions(positions, base_i + t0, s);

            Tensor rope_positions = positions;
            std::vector<std::int32_t> rope_positions_host;
            if (multimodal != nullptr) {
                const auto rope_ne = prefill_rope_positions_ne(
                    len, static_cast<std::int32_t>(kPrefillInputMaxRopeAxes));
                rope_positions = Tensor(
                    prefill_input_dev(kPrefillInputRopeSlot,
                                      kPrefillInputMaxRopeAxes * static_cast<std::size_t>(len)),
                    DType::I32, {rope_ne[0], rope_ne[1]});
                rope_positions_host.resize(static_cast<std::size_t>(3) * len);
                const std::size_t prompt_tokens = multimodal->token_ids.size();
                for (int axis = 0; axis < 3; ++axis) {
                    const auto* src = multimodal->positions.data() +
                                      static_cast<std::size_t>(axis) * prompt_tokens + prompt_t0;
                    std::copy_n(src, len,
                                rope_positions_host.data() + static_cast<std::size_t>(axis) * len);
                }
                copy_i32(rope_positions_host.data(), rope_positions, s);
            } else if (rope_delta_ != 0) {
                rope_positions = Tensor(
                    prefill_input_dev(kPrefillInputRopeSlot, static_cast<std::size_t>(len)),
                    DType::I32, {len});
                ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
            }
            {
                static const bool rope_witness = std::getenv("STARLIGHT_ROPE_WITNESS") != nullptr;
                if (rope_witness) {
                    const std::int32_t first_rope =
                        multimodal != nullptr ? rope_positions_host[0] : base_i + t0 + rope_delta_;
                    const std::int32_t last_rope = multimodal != nullptr
                                                       ? rope_positions_host[static_cast<std::size_t>(len) - 1]
                                                       : base_i + t0 + len - 1 + rope_delta_;
                    std::fprintf(stderr,
                                 "[ropewit] rank=%d path=%s base=%d t0=%d len=%d rope_delta=%d first=%d last=%d "
                                 "final=%d next=%d\n",
                                 tp_rank_, multimodal != nullptr ? "media" : "text", base_i, t0, len, rope_delta_,
                                 first_rope, last_rope, is_last ? 1 : 0,
                                 is_last ? base_i + T + rope_delta_ : -1);
                    std::fflush(stderr);
                }
            }
            ScopedPositions scoped_cache(active_cache_positions_, positions);
            ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
            const auto visible = static_cast<std::uint32_t>(base_i + t0 + len);
            const ops::GqaExecutionEnvelope chunk_envelope{visible, visible};
            ScopedEnvelope scoped_envelope(active_gqa_envelope_, chunk_envelope);

            Tensor x = roots.residual;
            ops::embedding(ids_device, *embed_, x, s);
            if (!local_scatter_indices.empty()) {
                Tensor indices_device = roots.scatter_indices;
                copy_i32(local_scatter_indices.data(), indices_device, s);
                Tensor embeddings = vision_chunk.embeddings.slice(
                    1, visual_begin, static_cast<std::int32_t>(local_scatter_indices.size()));
                ops::scatter(embeddings, indices_device, x, s);
            }
            if constexpr (Tap::enabled) { tap.begin(x); }
            bool layers_done = false;
            if constexpr (!Tap::enabled) {
                if (multimodal == nullptr) {
                    layers_done = run_layers_grouped(x, positions, rope_positions, base_i + t0);
                }
            }
            if (!layers_done) { run_layers(x, Phase::Prefill, tap); }
            if constexpr (requires { tap.capture_positions(positions, s); }) {
                tap.capture_positions(positions, s);
            }

            Tensor xf = prefill_hidden_override_ != nullptr
                            ? prefill_hidden_override_->slice(1, t0, len)
                            : (prefill_hidden_.data != nullptr
                                   ? prefill_hidden_.slice(1, t0, len)
                                   : work_.alloc(DType::BF16, {kCfg.hidden, len}));
            ops::rmsnorm(x, *final_norm_, kCfg.rms_eps, true, xf, s);

            if (is_last) {
                Tensor last_xf = xf.slice(1, len - 1, 1);
                Tensor logits  = work_.alloc(DType::BF16, {lm_head_->n, 1});
                ops::linear(last_xf, *lm_head_, logits, s);
                ops::set_i32_scalar(io_.pos, base_i + T, s);
                ops::set_i32_scalar(io_.rope_pos, base_i + T + rope_delta_, s);
                if (tp_group_ != nullptr && tp_rank_ >= 0) {
                    if (prefill_sampled_ && sampling_config_ != nullptr) {
                        const int world = tp_group_->size();
                        const std::size_t shard = static_cast<std::size_t>(logits.ne[0]);
                        Tensor full = work_.alloc(DType::BF16, {static_cast<int>(shard * static_cast<std::size_t>(world)), 1});
                        tp_group_->allgather_local_bf16(tp_rank_, logits.data, shard, full.data, shard * static_cast<std::size_t>(world));
                        ops::sample(full, io_.token, token_domain_, sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
                    } else {
                        tp_group_->allreduce_argmax(tp_rank_, logits, io_.token, nullptr, s);
                    }
                    if (getenv("STARLIGHT_C_DUMP") != nullptr) {
                        multi_gpu::c_dump_bf16("PL", 0, tp_rank_, logits.data,
                                               static_cast<int>(logits.ne[0]), s);
                        multi_gpu::c_dump_bf16("PH", 0, tp_rank_, last_xf.data,
                                               static_cast<int>(last_xf.ne[0]), s);
                    }
                } else if (sampling_config_ != nullptr) {
                    ops::sample(logits, io_.token, token_domain_, sampling_config_, io_.pos,
                                ops::kSamplePurposePrefill, work_, s);
                } else {
                    ops::argmax(logits, io_.token, token_domain_, s);
                }
            }

            if (prepare_mtp_prompt) {
                const std::uint32_t alignment_tokens =
                    multimodal != nullptr ? static_cast<std::uint32_t>(multimodal->token_ids.size())
                    : text_prefill != nullptr
                        ? static_cast<std::uint32_t>(text_prefill->token_ids.size())
                        : static_cast<std::uint32_t>(T);
                const std::uint32_t alignment_begin =
                    multimodal != nullptr || text_prefill != nullptr
                        ? prompt_t0
                        : static_cast<std::uint32_t>(t0);
                const qwen3_6::MtpAlignmentWindow mtp_window = qwen3_6::plan_mtp_alignment_window(
                    alignment_tokens, alignment_begin, static_cast<std::uint32_t>(len));
                const std::span<const int> alignment_ids =
                    multimodal != nullptr     ? multimodal->token_ids
                    : text_prefill != nullptr ? text_prefill->token_ids
                                              : ids;
                std::vector<int> mtp_ids_host(static_cast<std::size_t>(len));
                const int prompt_columns =
                    len - static_cast<int>(mtp_window.final_column_uses_generated_token);
                for (int j = 0; j < prompt_columns; ++j) {
                    mtp_ids_host[static_cast<std::size_t>(j)] =
                        alignment_ids[static_cast<std::size_t>(mtp_window.shifted_embedding_begin) +
                                      static_cast<std::size_t>(j)];
                }
                if (mtp_window.final_column_uses_generated_token) {
                    int next_token = 0;
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    CUDA_CHECK(cudaMemcpy(&next_token, io_.token.data, sizeof(next_token),
                                          cudaMemcpyDeviceToHost));
                    mtp_ids_host[static_cast<std::size_t>(len - 1)] = next_token;
                }

                Tensor mtp_ids = work_.alloc(DType::I32, {len});
                copy_i32(mtp_ids_host.data(), mtp_ids, s);
                Tensor mtp_input_embeddings;
                const Tensor* mtp_input_embeddings_ptr = nullptr;
                if (multimodal != nullptr) {
                    mtp_input_embeddings = work_.alloc(DType::BF16, {kCfg.hidden, len});
                    ops::embedding(mtp_ids, *embed_, mtp_input_embeddings, s);
                    if (vision_chunk.control != nullptr) {
                        const qwen3_6::MtpVisualOverlap overlap = qwen3_6::shifted_visual_overlap(
                            vision_chunk.control->scatter_indices, alignment_tokens, mtp_window);
                        if (!overlap.empty()) {
                            Tensor shifted_indices = workspace_recipe::visual_scatter_indices(
                                work_, static_cast<std::int32_t>(overlap.size()));
                            qwen3_6::detail::scatter_shifted_visual_embeddings(
                                mtp_input_embeddings, vision_chunk.embeddings, overlap,
                                shifted_indices, s);
                        }
                    }
                    mtp_input_embeddings_ptr = &mtp_input_embeddings;
                }
                Tensor xf_affine_scratch;
                if (ops::detail::mtp_input_affine_armed())
                    xf_affine_scratch = work_.alloc(DType::BF16, {kCfg.hidden, len});
                const Tensor& xf_bridge =
                    ops::detail::mtp_input_affine_apply(xf, xf_affine_scratch, s);
                if (is_last && mtp_proposal_extent_ != 0) {
                    Tensor logits = matrix_window(io_.logits, 1);
                    Tensor draft0 = io_.mtp->draft_tokens.slice(0, 0, 1);
                    mtp_prefill_chunk(mtp_ids, xf_bridge, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, true, &io_.mtp->ar_hidden,
                                      &logits, &draft0);

                    if (FILE* mtp_cap = mtp_capture_sink()) {
                        static std::vector<char> cap_host(static_cast<std::size_t>(kCfg.hidden) * 2);
                        cudaMemcpyAsync(cap_host.data(), io_.mtp->ar_hidden.data,
                                        cap_host.size(), cudaMemcpyDeviceToHost, s);
                        cudaStreamSynchronize(s);
                        std::fwrite(cap_host.data(), 1, cap_host.size(), mtp_cap);
                        std::fflush(mtp_cap);
                    }

                    Tensor ar_position = io_.mtp->position.slice(0, 0, 1);
                    ops::set_i32_scalar(ar_position, base_i + T, s);
                    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
                        Tensor prev_token     = io_.mtp->draft_tokens.slice(0, i - 1, 1);
                        Tensor next_token     = io_.mtp->draft_tokens.slice(0, i, 1);
                        Tensor next_hidden    = work_.alloc(DType::BF16, {kCfg.hidden, 1});
                        const auto ar_visible = static_cast<std::uint32_t>(base_i + T + i);
                        const ops::GqaExecutionEnvelope ar_envelope{ar_visible, ar_visible};
                        mtp_forward_ar_step(prev_token, io_.mtp->ar_hidden, ar_position,
                                            ar_envelope, next_hidden, logits, next_token);
                        CUDA_CHECK(cudaMemcpyAsync(io_.mtp->ar_hidden.data, next_hidden.data,
                                                   io_.mtp->ar_hidden.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                        ops::increment_i32_scalar(ar_position, s);
                    }
                } else {
                    mtp_prefill_chunk(mtp_ids, xf_bridge, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, false, nullptr, nullptr,
                                      nullptr);
                }

                if (tp_rank_ <= 0) {
                    static FILE* ph_log = [] {
                        const char* p = std::getenv("STARLIGHT_MTP_PH_APPEND");
                        return p ? std::fopen(p, "ab") : nullptr;
                    }();
                    if (ph_log) {
                        const std::int32_t rec = len;
                        std::vector<char> host(sizeof(rec) +
                                               static_cast<size_t>(len) * kCfg.hidden * 2);
                        std::memcpy(host.data(), &rec, sizeof(rec));
                        cudaMemcpyAsync(host.data() + sizeof(rec), xf.data,
                                        static_cast<size_t>(len) * kCfg.hidden * 2,
                                        cudaMemcpyDeviceToHost, s);
                        cudaStreamSynchronize(s);
                        std::fwrite(host.data(), 1, host.size(), ph_log);
                        std::fflush(ph_log);
                    }
                }
            }

            if (checkpoint_rel > 0 && t0 + len == checkpoint_rel &&
                rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {kCfg.hidden, 1}, "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                           checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
        }

        if constexpr (requires { tap.consume_prefill_chunk(len, false); }) {
            work_.reset();
            tap.consume_prefill_chunk(len, checkpoint_rel > 0 && t0 + len == checkpoint_rel);
        }

        if (checkpoint_rel > 0 && t0 + len == checkpoint_rel) {
            state_.copy_slot(linear_state_current_slot_, rewrite_checkpoint_slot, s);
        }

        t0 += len;
        break;
    }

    prefill_rewrite_checkpoint_frontier_ = -1;

    ctx_.synchronize();
    work_.reset();
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                              .finalized        = finalize_at_end && t0 == T};
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    static const bool prefill_htap = std::getenv("STARLIGHT_MB_HASHPT") != nullptr;
    if (prefill_htap) {
        HashTap htap;
        htap.rank = tp_rank_;
        return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr,
                            htap, finalize_at_end);
    }
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_6::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    NullTap tap;
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_6::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, sink,
                        finalize_at_end);
}

}
