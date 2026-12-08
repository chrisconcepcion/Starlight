#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include <starlight/targets/qwen3_6/decoder_state.h>
#include "targets/qwen3_6_27b/impl/config.h"

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using starlight::DeviceArena;
using starlight::DeviceContext;
using starlight::DeviceSpan;
using starlight::Tensor;
using starlight::targets::qwen3_6::DecoderState;
using starlight::targets::qwen3_6::DecoderStateBacking;
using starlight::targets::qwen3_6::DecoderStateLayout;
using starlight::targets::qwen3_6::DecoderStateSpec;
using starlight::targets::qwen3_6_27b::detail::TextConfig;

constexpr std::size_t kFullLayers = 16;
constexpr std::size_t kGdnLayers = 48;
constexpr std::size_t kSplit = 32;

void hip_check(hipError_t error, const char* operation) {
    if (error != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(error));
    }
}

int full_logical_layer(std::size_t ordinal) {
    return static_cast<int>(3 + ordinal * 4);
}

int gdn_logical_layer(std::size_t ordinal) {
    int logical = 0;
    std::size_t seen = 0;
    for (; logical < TextConfig::layers; ++logical) {
        const bool full = logical >= 3 && (logical - 3) % 4 == 0;
        if (!full && seen++ == ordinal) { return logical; }
    }
    throw std::out_of_range("GDN logical layer ordinal");
}

int owner_for_logical_layer(int logical_layer) { return logical_layer < static_cast<int>(kSplit) ? 0 : 1; }

struct StateAllocation {
    DeviceArena gpu0;
    DeviceArena gpu1;
    std::array<DeviceSpan, kFullLayers> kv_layers{};
    std::array<DeviceSpan, kGdnLayers> gdn_layers{};
    DeviceSpan kv_metadata;
};

StateAllocation allocate_state(const DecoderStateLayout& layout) {
    std::size_t gpu0_bytes = 0;
    std::size_t gpu1_bytes = 0;
    const auto account = [](std::size_t& total, std::size_t bytes) {
        total = (total + 255U) & ~std::size_t(255U);
        total += bytes;
    };
    for (std::size_t layer = 0; layer < kFullLayers; ++layer) {
        const std::size_t bytes = layout.text_kv.layer_payload_bytes(layer);
        account(owner_for_logical_layer(full_logical_layer(layer)) == 0 ? gpu0_bytes : gpu1_bytes,
                bytes);
    }
    account(gpu0_bytes, layout.text_kv.pool.metadata_bytes());
    for (std::size_t layer = 0; layer < kGdnLayers; ++layer) {
        const std::size_t bytes = layout.linear_attention.layer_payload_bytes(layer);
        account(owner_for_logical_layer(gdn_logical_layer(layer)) == 0 ? gpu0_bytes : gpu1_bytes,
                bytes);
    }

    StateAllocation allocation{DeviceArena(gpu0_bytes, 0), DeviceArena(gpu1_bytes, 1)};
    for (std::size_t layer = 0; layer < kFullLayers; ++layer) {
        const std::size_t bytes = layout.text_kv.layer_payload_bytes(layer);
        DeviceArena& arena = owner_for_logical_layer(full_logical_layer(layer)) == 0
                                  ? allocation.gpu0
                                  : allocation.gpu1;
        allocation.kv_layers[layer] = arena.alloc_bytes(bytes, 256);
    }
    allocation.kv_metadata = allocation.gpu0.alloc_bytes(layout.text_kv.pool.metadata_bytes(), 256);
    for (std::size_t layer = 0; layer < kGdnLayers; ++layer) {
        const std::size_t bytes = layout.linear_attention.layer_payload_bytes(layer);
        DeviceArena& arena = owner_for_logical_layer(gdn_logical_layer(layer)) == 0
                                  ? allocation.gpu0
                                  : allocation.gpu1;
        allocation.gdn_layers[layer] = arena.alloc_bytes(bytes, 256);
    }
    return allocation;
}

void verify_pointer(const char* label, const void* pointer, int expected_device) {
    hipPointerAttribute_t attributes{};
    hip_check(hipPointerGetAttributes(&attributes, pointer), "hipPointerGetAttributes");
    if (attributes.device != expected_device) {
        throw std::runtime_error(std::string(label) + " is on the wrong device");
    }
    std::cout << "PASS " << label << " device=" << attributes.device << '\n';
}

void pattern_roundtrip(const char* label, void* pointer, std::size_t bytes, int device,
                       std::uint8_t pattern) {
    std::vector<std::uint8_t> host(bytes);
    hip_check(hipSetDevice(device), "hipSetDevice pattern");
    hip_check(hipMemset(pointer, pattern, bytes), "hipMemset state pattern");
    hip_check(hipMemcpy(host.data(), pointer, bytes, hipMemcpyDeviceToHost),
              "hipMemcpy state pattern");
    for (std::uint8_t value : host) {
        if (value != pattern) { throw std::runtime_error(std::string(label) + " pattern mismatch"); }
    }
    std::cout << "PASS " << label << " pattern=0x" << std::hex << static_cast<int>(pattern)
              << std::dec << " bytes=" << bytes << '\n';
}

void run_once(DeviceContext& gpu0, DeviceContext& gpu1, bool print_checks) {
    starlight::LayoutBuilder builder;
    const DecoderStateSpec spec{
        .full_attention_layers = static_cast<std::uint32_t>(kFullLayers),
        .mtp_layers = 0,
        .capacity = 64,
        .kv_heads = TextConfig::kv_heads,
        .attention_head_dim = TextConfig::head_dim,
        .kv_dtype = starlight::DType::BF16,
        .kv_quant_group = 0,
        .enable_mtp = false,
        .kv_table_rows = 1,
        .text_physical_page_groups = 1,
        .mtp_physical_page_groups = 0,
        .linear_attention = {
            .layers = static_cast<std::uint32_t>(kGdnLayers),
            .conv_channels = TextConfig::convolution_dim,
            .conv_width = TextConfig::gdn_conv_state_width,
            .value_heads = TextConfig::gdn_value_heads,
            .value_head_dim = TextConfig::gdn_value_head_dim,
            .key_head_dim = TextConfig::gdn_key_head_dim,
            .slot_count = 2,
            .conv_dtype = starlight::DType::BF16,
        },
    };
    const DecoderStateLayout layout = starlight::targets::qwen3_6::plan_decoder_state(builder, spec);
    StateAllocation storage = allocate_state(layout);
    const DecoderStateBacking backing{
        .text_kv_layers = storage.kv_layers,
        .text_kv_metadata = storage.kv_metadata,
        .mtp_kv_layers = {},
        .mtp_kv_metadata = {},
        .linear_attention_layers = storage.gdn_layers,
    };
    DecoderState state(backing, layout);

    const auto& kv = state.text_kv.pool();
    verify_pointer("attention_kv_layer3", kv.plane(0).data, 0);
    verify_pointer("attention_kv_layer31", kv.plane(14).data, 0);
    verify_pointer("attention_kv_layer35", kv.plane(16).data, 1);
    verify_pointer("attention_kv_layer63", kv.plane(30).data, 1);
    verify_pointer("gdn_state_layer0", state.linear_attention.conv[0].data, 0);
    verify_pointer("gdn_state_layer31", state.linear_attention.conv[23].data, 0);
    verify_pointer("gdn_state_layer32", state.linear_attention.conv[24].data, 1);
    verify_pointer("gdn_state_layer63", state.linear_attention.conv[47].data, 1);

    if (print_checks) {
        pattern_roundtrip("gpu0_attention_kv", kv.plane(0).data, 4096, 0, 0x11);
        pattern_roundtrip("gpu1_attention_kv", kv.plane(16).data, 4096, 1, 0xa7);
        pattern_roundtrip("gpu0_gdn", state.linear_attention.conv[0].data, 4096, 0, 0x3c);
        pattern_roundtrip("gpu1_gdn", state.linear_attention.conv[24].data, 4096, 1, 0xd2);
    }

    DeviceArena workspace0(1 << 20, 0);
    DeviceArena workspace1(1 << 20, 1);
    const DeviceSpan w0 = workspace0.alloc_bytes(4096, 256);
    const DeviceSpan w1 = workspace1.alloc_bytes(4096, 256);
    verify_pointer("workspace_gpu0", w0.data, 0);
    verify_pointer("workspace_gpu1", w1.data, 1);
    pattern_roundtrip("workspace_gpu0", w0.data, w0.bytes, 0, 0x5a);
    pattern_roundtrip("workspace_gpu1", w1.data, w1.bytes, 1, 0xc3);
    workspace0.reset();
    workspace1.reset();
    if (workspace0.used() != 0 || workspace1.used() != 0) {
        throw std::runtime_error("workspace reset did not release suballocations");
    }
    std::cout << "PASS independent workspaces resettable\n";

    if (print_checks) {
        std::size_t logical_bytes = layout.text_kv.pool.payload_bytes() +
                                    layout.text_kv.pool.metadata_bytes();
        for (std::size_t layer = 0; layer < kGdnLayers; ++layer) {
            logical_bytes += layout.linear_attention.conv[layer].bytes;
            logical_bytes += layout.linear_attention.recurrent[layer].bytes;
        }
        const std::size_t total_state_bytes = storage.gpu0.used() + storage.gpu1.used();
        if (total_state_bytes > logical_bytes + 256U * (kFullLayers + kGdnLayers + 1U)) {
            throw std::runtime_error("split state allocation duplicates the logical backing");
        }
        std::cout << "PASS state allocation gpu0_bytes=" << storage.gpu0.used()
                  << " gpu1_bytes=" << storage.gpu1.used() << " total="
                  << total_state_bytes << " logical=" << logical_bytes << '\n';
        std::cout << "PASS no duplicated DecoderState backing\n";
    }
    (void)gpu0;
    (void)gpu1;
}

}

int main() {
    try {
        DeviceContext gpu0(0);
        DeviceContext gpu1(1);
        run_once(gpu0, gpu1, true);
        run_once(gpu0, gpu1, false);
        std::cout << "PASS state/workspace rematerialization\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
