#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/targets/qwen3_6/decoder_state.h"

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) {
        std::cout << "[T3 SKIP]: No CUDA devices found (device-gated test).\n";
        return 0;
    }

    std::cout << "[T3] Running batched KVarN validator FP16 scale acceptance test...\n";
    starlight::DeviceContext ctx(0);

    constexpr std::int32_t kHeads = 2;
    constexpr std::int32_t kHeadDim = 256;
    starlight::targets::qwen3_6::DecoderStateSpec spec{
        .full_attention_layers = 1,
        .capacity = 512,
        .kv_heads = kHeads,
        .attention_head_dim = kHeadDim,
        .kv_dtype = starlight::DType::KVARN_K4V2,
        .kv_quant_group = starlight::targets::qwen3_6::kKvQuantGroup,
        .kvarn_k_bits = 4,
        .kvarn_v_bits = 2,
        .kv_table_rows = 1,
        .text_physical_page_groups = 8,
        .linear_attention = {
            .layers         = 1,
            .conv_channels  = 64,
            .conv_width     = 3,
            .value_heads    = 2,
            .value_head_dim = 64,
            .key_head_dim   = 64,
            .slot_count     = 2,
            .conv_dtype     = starlight::DType::BF16,
            .recurrent_dtype = starlight::DType::FP32,
        },
    };

    starlight::LayoutBuilder builder;
    const auto dec_layout = starlight::targets::qwen3_6::plan_decoder_state(builder, spec);
    const std::size_t total_bytes = builder.finish(256);

    starlight::DeviceBuffer backing(total_bytes);
    starlight::targets::qwen3_6::DecoderState state(
        starlight::DeviceSpan{backing.p, backing.bytes}, dec_layout);

    auto batch_view = state.text_kv.batch_layer_view(0);

    if (batch_view.kvarn_scale_pages.data == nullptr) {
        std::cerr << "FAIL [T3]: batch_layer_view(0) has null kvarn_scale_pages!\n";
        return 1;
    }
    if (batch_view.kvarn_scale_pages.dtype != starlight::DType::FP16) {
        std::cerr << "FAIL [T3]: batch_layer_view(0) kvarn_scale_pages dtype is not FP16!\n";
        return 1;
    }
    std::cout << "[T3] Confirmed: PagedKVCache planned kvarn_scale_pages as FP16.\n";

    starlight::DeviceBuffer ws_buf(1024 * 1024);
    starlight::WorkspaceArena ws({ws_buf.p, ws_buf.bytes});

    starlight::DeviceBuffer q_buf(256 * 16 * 1 * 1 * 2);
    starlight::Tensor q(q_buf.p, starlight::DType::BF16, {256, 16, 1, 1});

    starlight::DeviceBuffer pos_buf(1 * 1 * 4);
    starlight::Tensor positions(pos_buf.p, starlight::DType::I32, {1, 1});

    starlight::DeviceBuffer vc_buf(1 * 4);
    starlight::Tensor valid_columns(vc_buf.p, starlight::DType::I32, {1});
    int h_vc[1] = {1};
    cudaMemcpy(valid_columns.data, h_vc, sizeof(h_vc), cudaMemcpyHostToDevice);

    starlight::DeviceBuffer tr_buf(1 * 4);
    starlight::Tensor kv_table_rows(tr_buf.p, starlight::DType::I32, {1});
    int h_tr[1] = {0};
    cudaMemcpy(kv_table_rows.data, h_tr, sizeof(h_tr), cudaMemcpyHostToDevice);

    starlight::DeviceBuffer out_buf(256 * 16 * 1 * 1 * 2);
    starlight::Tensor out(out_buf.p, starlight::DType::BF16, {256, 16, 1, 1});

    starlight::ops::GqaExecutionEnvelope envelope{1, 1};
    starlight::ops::GqaKvarnTail tail{};
    int h_packed[1] = {0};
    tail.lane_packed_pages = h_packed;
    tail.tail_batch_elems = 0;
    tail.batch_size = 1;

    const float attn_scale = 1.0f / 16.0f;

    try {
        starlight::ops::gqa_attention_cached_batched(
            q, positions, attn_scale, valid_columns, kv_table_rows, batch_view,
            envelope, ws, out, tail, nullptr);
        std::cout << "[T3] Positive control: FP16 validator passed smoothly.\n";
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (msg.find("requires kvarn_scale_pages") != std::string::npos) {
            std::cerr << "FAIL [T3]: Regressed! Caught 'requires kvarn_scale_pages' on FP16 cache:\n  "
                      << msg << "\n";
            return 1;
        }
        std::cout << "[T3] Validation passed (caught downstream kernel execution detail: " << msg << ")\n";
    }

    auto bad_batch_view = batch_view;
    bad_batch_view.kvarn_scale_pages.dtype = starlight::DType::FP32;
    bool caught_bad = false;
    try {
        starlight::ops::gqa_attention_cached_batched(
            q, positions, attn_scale, valid_columns, kv_table_rows, bad_batch_view,
            envelope, ws, out, tail, nullptr);
    } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).find("requires kvarn_scale_pages") != std::string::npos) {
            caught_bad = true;
            std::cout << "[T3] Negative control: non-FP16 scale was correctly rejected with 'requires kvarn_scale_pages'.\n";
        }
    }

    if (!caught_bad) {
        std::cerr << "FAIL [T3]: Negative control failed! Non-FP16 scales were not rejected.\n";
        return 1;
    }

    std::cout << "=== [T3] PASS: batched kvarn validator accepts FP16 scales GREEN ===\n";
    return 0;
}
