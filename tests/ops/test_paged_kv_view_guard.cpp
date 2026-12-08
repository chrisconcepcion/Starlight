#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "starlight/targets/qwen3_6/decoder_state.h"

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) {
        std::cout << "[T2 SKIP]: No CUDA devices found (device-gated test).\n";
        return 0;
    }

    std::cout << "[T2] Running layer_view released-allocation guard test...\n";
    starlight::DeviceContext ctx(0);

    starlight::targets::qwen3_6::DecoderStateSpec spec{
        .full_attention_layers = 1,
        .capacity = 512,
        .kv_heads = 1,
        .attention_head_dim = 128,
        .kv_dtype = starlight::DType::BF16,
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

    auto alloc = state.text_kv.pool().reserve(4);
    alloc.materialize_pages(4);
    alloc.bind_row(0);
    alloc.publish_mapping();

    if (!alloc.valid()) {
        std::cerr << "FAIL [T2]: freshly allocated PagedKVAllocation is invalid!\n";
        return 1;
    }

    auto view = state.text_kv.execution_view(alloc);
    if (!view.valid()) {
        std::cerr << "FAIL [T2]: execution view is invalid!\n";
        return 1;
    }

    try {
        auto lv = view.layer_view(0);
        (void)lv;
    } catch (const std::exception& e) {
        std::cerr << "FAIL [T2]: layer_view(0) unexpectedly threw while valid: " << e.what() << "\n";
        return 1;
    }

    alloc.release();
    if (alloc.valid()) {
        std::cerr << "FAIL [T2]: alloc.release() did not invalidate allocation!\n";
        return 1;
    }

    bool caught_expected = false;
    try {
        auto lv = view.layer_view(0);
        (void)lv;
        std::cerr << "FAIL [T2]: layer_view(0) succeeded on released allocation! Expected std::logic_error.\n";
        return 1;
    } catch (const std::logic_error& e) {
        const std::string msg = e.what();
        if (msg.find("outlives its allocation") != std::string::npos) {
            caught_expected = true;
            std::cout << "[T2] Successfully caught expected exception:\n  " << msg << "\n";
        } else {
            std::cerr << "FAIL [T2]: Caught logic_error, but message did not contain 'outlives its allocation':\n  "
                      << msg << "\n";
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL [T2]: Caught unexpected exception type: " << e.what() << "\n";
        return 1;
    }

    if (!caught_expected) {
        std::cerr << "FAIL [T2]: Expected exception was not caught.\n";
        return 1;
    }

    std::cout << "=== [T2] PASS: layer_view released-allocation guard GREEN ===\n";
    return 0;
}
