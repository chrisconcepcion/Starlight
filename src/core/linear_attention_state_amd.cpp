#include "core/linear_attention_state.h"

#include "core/device.h"

#include <limits>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/gpu_runtime.h"
namespace starlight {
namespace {

constexpr std::size_t kArenaAlign = 256;

void validate_positive(std::int32_t value, const char* message) {
    if (value <= 0) { throw std::invalid_argument(message); }
}

void validate_layer_slot(const LinearAttentionStatePool& pool, std::uint32_t layer,
                         std::int32_t slot, const char* label) {
    if (layer >= pool.layer_count()) {
        throw std::out_of_range(std::string(label) + " layer out of range");
    }
    if (slot < 0 || slot >= pool.slot_count()) {
        throw std::out_of_range(std::string(label) + " slot out of range");
    }
}

void validate_state_tensor(const Tensor& tensor, DType dtype,
                           std::initializer_list<std::int32_t> shape, const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        tensor.bytes() != expected.bytes()) {
        throw std::logic_error(std::string("LinearAttentionStatePool ") + label +
                               " tensor is inconsistent");
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::logic_error(std::string("LinearAttentionStatePool ") + label +
                                   " shape is inconsistent");
        }
    }
}

std::int64_t layer_stride_bytes(const std::vector<Tensor>& tensors, const char* label) {
    if (tensors.empty()) {
        throw std::logic_error(std::string("LinearAttentionStatePool has no ") + label + " layers");
    }
    if (tensors.size() == 1) { return 0; }

    const auto first  = reinterpret_cast<std::uintptr_t>(tensors[0].data);
    const auto second = reinterpret_cast<std::uintptr_t>(tensors[1].data);
    if (second <= first ||
        second - first > static_cast<std::uintptr_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::logic_error(std::string("LinearAttentionStatePool ") + label +
                               " layer stride is invalid");
    }
    const auto stride = static_cast<std::int64_t>(second - first);
    if (static_cast<std::uint64_t>(stride) < tensors.front().bytes()) {
        throw std::logic_error(std::string("LinearAttentionStatePool ") + label +
                               " layers overlap");
    }
    for (std::size_t layer = 2; layer < tensors.size(); ++layer) {
        const auto previous = reinterpret_cast<std::uintptr_t>(tensors[layer - 1].data);
        const auto current  = reinterpret_cast<std::uintptr_t>(tensors[layer].data);
        if (current <= previous || current - previous != static_cast<std::uintptr_t>(stride)) {
            throw std::logic_error(std::string("LinearAttentionStatePool ") + label +
                                   " layer stride is not constant");
        }
    }
    return stride;
}

}

LinearAttentionStatePoolLayout
plan_linear_attention_state_pool(LayoutBuilder& builder, const LinearAttentionStatePoolSpec& spec) {
    if (spec.layers == 0) {
        throw std::invalid_argument("LinearAttentionStatePool layers must be nonzero");
    }
    if (spec.layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("LinearAttentionStatePool layer count exceeds int32");
    }
    validate_positive(spec.conv_channels,
                      "LinearAttentionStatePool conv_channels must be positive");
    validate_positive(spec.conv_width, "LinearAttentionStatePool conv_width must be positive");
    validate_positive(spec.value_heads, "LinearAttentionStatePool value_heads must be positive");
    validate_positive(spec.value_head_dim,
                      "LinearAttentionStatePool value_head_dim must be positive");
    validate_positive(spec.key_head_dim, "LinearAttentionStatePool key_head_dim must be positive");
    validate_positive(spec.slot_count, "LinearAttentionStatePool slot_count must be positive");
    if (spec.conv_dtype != DType::BF16 && spec.conv_dtype != DType::FP32) {
        throw std::invalid_argument("LinearAttentionStatePool conv_dtype must be BF16 or FP32");
    }

    const Tensor conv_shape(nullptr, spec.conv_dtype,
                            {spec.conv_channels, spec.conv_width, spec.slot_count});
    const Tensor recurrent_shape(
        nullptr, DType::FP32,
        {spec.key_head_dim, spec.value_head_dim, spec.value_heads, spec.slot_count});

    LinearAttentionStatePoolLayout layout;
    layout.spec = spec;
    layout.conv.reserve(spec.layers);
    layout.recurrent.reserve(spec.layers);
    for (std::uint32_t layer = 0; layer < spec.layers; ++layer) {
        const std::string prefix = "Linear Attention layer " + std::to_string(layer);
        layout.conv.push_back(builder.add(conv_shape.bytes(), kArenaAlign, prefix + " conv"));
        layout.recurrent.push_back(
            builder.add(recurrent_shape.bytes(), kArenaAlign, prefix + " recurrent"));
    }
    return layout;
}

std::size_t LinearAttentionStatePoolLayout::layer_payload_bytes(std::size_t layer) const {
    if (layer >= conv.size() || layer >= recurrent.size()) {
        throw std::out_of_range("linear attention layer payload is out of range");
    }
    const std::size_t base = std::min(conv[layer].offset, recurrent[layer].offset);
    const std::size_t conv_end = conv[layer].offset + conv[layer].bytes;
    const std::size_t recurrent_end = recurrent[layer].offset + recurrent[layer].bytes;
    return std::max(conv_end, recurrent_end) - base;
}

LinearAttentionStatePool::LinearAttentionStatePool(DeviceSpan backing,
                                                   const LinearAttentionStatePoolLayout& layout)
    : spec(layout.spec) {
    if (layout.conv.empty() || layout.recurrent.size() != layout.conv.size() ||
        layout.conv.size() != spec.layers) {
        throw std::invalid_argument(
            "LinearAttentionStatePool layout layer counts are inconsistent");
    }

    const Tensor conv_shape(nullptr, spec.conv_dtype,
                            {spec.conv_channels, spec.conv_width, spec.slot_count});
    const Tensor recurrent_shape(
        nullptr, DType::FP32,
        {spec.key_head_dim, spec.value_head_dim, spec.value_heads, spec.slot_count});
    conv.reserve(layout.conv.size());
    recurrent.reserve(layout.recurrent.size());
    for (std::size_t layer = 0; layer < layout.conv.size(); ++layer) {
        if (layout.conv[layer].bytes != conv_shape.bytes() ||
            layout.recurrent[layer].bytes != recurrent_shape.bytes()) {
            throw std::logic_error(
                "LinearAttentionStatePool layout tensor byte size is inconsistent");
        }
        conv.emplace_back(layout.conv[layer].bind(backing).data, spec.conv_dtype,
                          std::initializer_list<std::int32_t>{spec.conv_channels, spec.conv_width,
                                                              spec.slot_count});
        recurrent.emplace_back(
            layout.recurrent[layer].bind(backing).data, DType::FP32,
            std::initializer_list<std::int32_t>{spec.key_head_dim, spec.value_head_dim,
                                                spec.value_heads, spec.slot_count});
    }
}

LinearAttentionStatePool::LinearAttentionStatePool(
    std::span<const DeviceSpan> layer_backings, const LinearAttentionStatePoolLayout& layout)
    : spec(layout.spec) {
    if (layout.conv.empty() || layout.recurrent.size() != layout.conv.size() ||
        layout.conv.size() != spec.layers || layer_backings.size() != layout.conv.size()) {
        throw std::invalid_argument("split LinearAttentionStatePool layer counts are inconsistent");
    }

    const Tensor conv_shape(nullptr, spec.conv_dtype,
                            {spec.conv_channels, spec.conv_width, spec.slot_count});
    const Tensor recurrent_shape(
        nullptr, DType::FP32,
        {spec.key_head_dim, spec.value_head_dim, spec.value_heads, spec.slot_count});
    conv.reserve(layout.conv.size());
    recurrent.reserve(layout.recurrent.size());
    for (std::size_t layer = 0; layer < layout.conv.size(); ++layer) {
        if (layout.conv[layer].bytes != conv_shape.bytes() ||
            layout.recurrent[layer].bytes != recurrent_shape.bytes()) {
            throw std::logic_error("split LinearAttentionStatePool tensor byte size is inconsistent");
        }
        const std::size_t base = std::min(layout.conv[layer].offset,
                                          layout.recurrent[layer].offset);
        LayoutRegion conv_region = layout.conv[layer];
        LayoutRegion recurrent_region = layout.recurrent[layer];
        conv_region.offset -= base;
        recurrent_region.offset -= base;
        conv.emplace_back(TensorRegion{conv_region, spec.conv_dtype,
                                       {spec.conv_channels, spec.conv_width, spec.slot_count, 1}}
                              .bind(layer_backings[layer])
                              .data,
                          spec.conv_dtype,
                          std::initializer_list<std::int32_t>{spec.conv_channels, spec.conv_width,
                                                              spec.slot_count});
        recurrent.emplace_back(
            TensorRegion{recurrent_region, DType::FP32,
                         {spec.key_head_dim, spec.value_head_dim, spec.value_heads, spec.slot_count}}
                .bind(layer_backings[layer])
                .data,
            DType::FP32,
            std::initializer_list<std::int32_t>{spec.key_head_dim, spec.value_head_dim,
                                                spec.value_heads, spec.slot_count});
    }
}

std::uint32_t LinearAttentionStatePool::layer_count() const noexcept {
    return static_cast<std::uint32_t>(conv.size());
}

std::int32_t LinearAttentionStatePool::slot_count() const noexcept { return spec.slot_count; }

std::int64_t LinearAttentionStatePool::conv_slot_stride_elements() const noexcept {
    return static_cast<std::int64_t>(spec.conv_channels) *
           static_cast<std::int64_t>(spec.conv_width);
}

std::int64_t LinearAttentionStatePool::recurrent_slot_stride_elements() const noexcept {
    return static_cast<std::int64_t>(spec.key_head_dim) *
           static_cast<std::int64_t>(spec.value_head_dim) *
           static_cast<std::int64_t>(spec.value_heads);
}

LinearAttentionStateAllLayersView LinearAttentionStatePool::all_layers_view() const {
    if (conv.size() != spec.layers || recurrent.size() != spec.layers || conv.empty()) {
        throw std::logic_error("LinearAttentionStatePool layer inventory is inconsistent");
    }
    for (std::size_t layer = 0; layer < conv.size(); ++layer) {
        validate_state_tensor(conv[layer], spec.conv_dtype,
                              {spec.conv_channels, spec.conv_width, spec.slot_count}, "conv");
        validate_state_tensor(
            recurrent[layer], DType::FP32,
            {spec.key_head_dim, spec.value_head_dim, spec.value_heads, spec.slot_count},
            "recurrent");
    }
    return LinearAttentionStateAllLayersView{
        .conv_layer0                  = conv.front(),
        .recurrent_layer0             = recurrent.front(),
        .conv_layer_stride_bytes      = layer_stride_bytes(conv, "conv"),
        .recurrent_layer_stride_bytes = layer_stride_bytes(recurrent, "recurrent"),
        .spec                         = spec,
    };
}

Tensor LinearAttentionStatePool::conv_slot(std::uint32_t layer, std::int32_t slot) const {
    validate_layer_slot(*this, layer, slot, "LinearAttentionStatePool conv_slot");
    return conv.at(layer).slice(2, slot, 1).view({spec.conv_channels, spec.conv_width});
}

Tensor LinearAttentionStatePool::recurrent_slot(std::uint32_t layer, std::int32_t slot) const {
    validate_layer_slot(*this, layer, slot, "LinearAttentionStatePool recurrent_slot");
    return recurrent.at(layer)
        .slice(3, slot, 1)
        .view({spec.key_head_dim, spec.value_head_dim, spec.value_heads});
}

namespace {

class LegacyNullStreamSettle {
public:
    void note(int device) {
        if (device < 0) { return; }
        for (int d : devices_) { if (d == device) { return; } }
        devices_.push_back(device);
    }
    void wait() const {
        for (int d : devices_) {
            STARLIGHT_GPU_CHECK(gpu_set_device(d));
            STARLIGHT_GPU_CHECK(gpu_stream_synchronize(nullptr));
        }
    }
private:
    std::vector<int> devices_;
};

void slot_copy_d2d(const Tensor& source, const Tensor& destination, GpuStream stream,
                   LegacyNullStreamSettle& legacy) {
    const int device = gpu_pointer_device(destination.data);
    if (device >= 0) { STARLIGHT_GPU_CHECK(gpu_set_device(device)); }
    if (stream != nullptr) {
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(destination.data, source.data, source.bytes(),
                                          GpuMemcpyDeviceToDevice, stream));
    } else {
        STARLIGHT_GPU_CHECK(gpu_memcpy(destination.data, source.data, source.bytes(),
                                    GpuMemcpyDeviceToDevice));
        legacy.note(device);
    }
}

void slot_zero(const Tensor& state, GpuStream stream, LegacyNullStreamSettle& legacy) {
    const int device = gpu_pointer_device(state.data);
    if (device >= 0) { STARLIGHT_GPU_CHECK(gpu_set_device(device)); }
    if (stream != nullptr) {
        STARLIGHT_GPU_CHECK(gpu_memset_async(state.data, 0, state.bytes(), stream));
    } else {
        STARLIGHT_GPU_CHECK(gpu_memset(state.data, 0, state.bytes()));
        legacy.note(device);
    }
}

}

void LinearAttentionStatePool::copy_slot(std::int32_t src, std::int32_t dst, GpuStream stream) {
    validate_layer_slot(*this, 0, src, "LinearAttentionStatePool copy_slot source");
    validate_layer_slot(*this, 0, dst, "LinearAttentionStatePool copy_slot destination");
    if (src == dst) { return; }
    const int caller_device = gpu_current_device();
    LegacyNullStreamSettle legacy;
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        slot_copy_d2d(conv_slot(layer, src), conv_slot(layer, dst), stream, legacy);
    }
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        slot_copy_d2d(recurrent_slot(layer, src), recurrent_slot(layer, dst), stream, legacy);
    }
    legacy.wait();
    if (caller_device >= 0) { STARLIGHT_GPU_CHECK(gpu_set_device(caller_device)); }
}

std::size_t LinearAttentionStatePool::slot_image_bytes() const {
    std::size_t total = 0;
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        total += conv_slot(layer, 0).bytes() + recurrent_slot(layer, 0).bytes();
    }
    return total;
}

void LinearAttentionStatePool::copy_slot_to_host(std::int32_t slot, void* host_dst,
                                                 std::size_t host_bytes, GpuStream stream) const {
    validate_layer_slot(*this, 0, slot, "LinearAttentionStatePool copy_slot_to_host");
    if (host_dst == nullptr || host_bytes < slot_image_bytes()) {
        throw std::invalid_argument("LinearAttentionStatePool host image buffer is too small");
    }
    auto* out = static_cast<unsigned char*>(host_dst);
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        const Tensor conv_state = conv_slot(layer, slot);
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(out, conv_state.data, conv_state.bytes(),
                                          GpuMemcpyDeviceToHost, stream));
        out += conv_state.bytes();
        const Tensor recurrent_state = recurrent_slot(layer, slot);
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(out, recurrent_state.data, recurrent_state.bytes(),
                                          GpuMemcpyDeviceToHost, stream));
        out += recurrent_state.bytes();
    }
}

void LinearAttentionStatePool::copy_slot_from_host(std::int32_t slot, const void* host_src,
                                                   std::size_t host_bytes, GpuStream stream) {
    validate_layer_slot(*this, 0, slot, "LinearAttentionStatePool copy_slot_from_host");
    if (host_src == nullptr || host_bytes < slot_image_bytes()) {
        throw std::invalid_argument("LinearAttentionStatePool host image is too small");
    }
    const auto* in = static_cast<const unsigned char*>(host_src);
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        const Tensor conv_state = conv_slot(layer, slot);
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(conv_state.data, in, conv_state.bytes(),
                                          GpuMemcpyHostToDevice, stream));
        in += conv_state.bytes();
        const Tensor recurrent_state = recurrent_slot(layer, slot);
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(recurrent_state.data, in, recurrent_state.bytes(),
                                          GpuMemcpyHostToDevice, stream));
        in += recurrent_state.bytes();
    }
}

void LinearAttentionStatePool::zero_slot(std::int32_t slot, GpuStream stream) {
    validate_layer_slot(*this, 0, slot, "LinearAttentionStatePool zero_slot");
    const int caller_device = gpu_current_device();
    LegacyNullStreamSettle legacy;
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        slot_zero(conv_slot(layer, slot), stream, legacy);
    }
    for (std::uint32_t layer = 0; layer < layer_count(); ++layer) {
        slot_zero(recurrent_slot(layer, slot), stream, legacy);
    }
    legacy.wait();
    if (caller_device >= 0) { STARLIGHT_GPU_CHECK(gpu_set_device(caller_device)); }
}

}
