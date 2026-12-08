#include "core/layout.h"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight {
namespace {

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::size_t checked_add(std::size_t a, std::size_t b, std::string_view label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string(label) + " size overflow");
    }
    return a + b;
}

std::size_t align_up(std::size_t value, std::size_t alignment, std::string_view label) {
    if (!is_power_of_two(alignment)) {
        throw std::invalid_argument(std::string(label) + " alignment must be a power of two");
    }
    const std::size_t mask = alignment - 1;
    return checked_add(value, mask, label) & ~mask;
}

}

DeviceSpan LayoutRegion::bind(DeviceSpan backing) const {
    if (backing.data == nullptr) { throw std::invalid_argument("layout backing is null"); }
    if (!is_power_of_two(alignment)) {
        throw std::logic_error("layout region has an invalid alignment");
    }
    const auto base = reinterpret_cast<std::uintptr_t>(backing.data);
    if ((base + offset) % alignment != 0) {
        throw std::invalid_argument("layout backing does not satisfy region alignment");
    }
    if (offset > backing.bytes || bytes > backing.bytes - offset) {
        throw std::out_of_range("layout region exceeds its backing allocation");
    }
    return DeviceSpan{static_cast<unsigned char*>(backing.data) + offset, bytes};
}

Tensor TensorRegion::bind(DeviceSpan backing) const {
    Tensor expected(nullptr, dtype, {shape[0], shape[1], shape[2], shape[3]});
    if (expected.bytes() != region.bytes) {
        throw std::logic_error("tensor layout has an inconsistent byte size");
    }
    return Tensor(region.bind(backing).data, dtype, {shape[0], shape[1], shape[2], shape[3]});
}

LayoutBuilder::Scope::Scope(LayoutBuilder& builder) noexcept
    : builder_(&builder), saved_cursor_(builder.cursor_) {}

LayoutBuilder::Scope::~Scope() noexcept {
    if (builder_ != nullptr) { builder_->cursor_ = saved_cursor_; }
}

LayoutBuilder::Scope::Scope(Scope&& other) noexcept
    : builder_(other.builder_), saved_cursor_(other.saved_cursor_) {
    other.builder_ = nullptr;
}

LayoutRegion LayoutBuilder::add(std::size_t bytes, std::size_t alignment, std::string_view label) {
    if (bytes == 0) { throw std::invalid_argument(std::string(label) + " must not be empty"); }
    const std::size_t offset = align_up(cursor_, alignment, label);
    cursor_                  = checked_add(offset, bytes, label);
    if (cursor_ > peak_) { peak_ = cursor_; }
    return LayoutRegion{offset, bytes, alignment};
}

TensorRegion LayoutBuilder::add_tensor(DType dtype, std::initializer_list<std::int32_t> shape,
                                       std::size_t alignment, std::string_view label) {
    Tensor tensor(nullptr, dtype, shape);
    TensorRegion out;
    out.region = add(tensor.bytes(), alignment, label);
    out.dtype  = dtype;
    std::copy(shape.begin(), shape.end(), out.shape.begin());
    return out;
}

LayoutBuilder::Scope LayoutBuilder::scope() noexcept { return Scope(*this); }

std::size_t LayoutBuilder::finish(std::size_t alignment, std::string_view label) const {
    return align_up(peak_, alignment, label);
}

WorkspaceLayoutBuilder::Scope::Scope(WorkspaceLayoutBuilder& builder) noexcept
    : builder_(&builder), saved_cursor_(builder.cursor_) {}

WorkspaceLayoutBuilder::Scope::~Scope() noexcept {
    if (builder_ != nullptr) {
        if (builder_->trace_enabled_) {
            builder_->trace_.push_back({TraceRecord::Kind::ScopeExit, builder_->cursor_,
                                        builder_->scope_depth_--});
        }
        builder_->cursor_ = saved_cursor_;
    }
}

WorkspaceLayoutBuilder::Scope::Scope(Scope&& other) noexcept
    : builder_(other.builder_), saved_cursor_(other.saved_cursor_) {
    other.builder_ = nullptr;
}

Tensor WorkspaceLayoutBuilder::alloc(DType dtype, std::initializer_list<std::int32_t> shape,
                                     std::size_t alignment) {
    Tensor tensor(nullptr, dtype, shape);
    cursor_ = align_up(cursor_, alignment, "workspace layout");
    cursor_ = checked_add(cursor_, tensor.bytes(), "workspace layout");
    if (cursor_ > peak_) { peak_ = cursor_; }
    if (trace_enabled_) { trace_.push_back({TraceRecord::Kind::Alloc, cursor_, tensor.bytes()}); }
    return tensor;
}

WorkspaceLayoutBuilder::WorkspaceLayoutBuilder() noexcept {
    if (wsplan_trace_env()) { trace_enabled_ = true; }
}

WorkspaceLayoutBuilder::~WorkspaceLayoutBuilder() {
    if (!trace_enabled_) { return; }
    std::fprintf(stderr, "[wsplan-trace] builder peak=%zu records=%zu\n", peak_, trace_.size());
    for (const auto& r : trace_) {
        const char* kind = r.kind == TraceRecord::Kind::Alloc       ? "ALLOC "
                           : r.kind == TraceRecord::Kind::ScopeEnter ? "SC+   " : "SC-   ";
        std::fprintf(stderr, "[wsplan-trace] %s end=%-12zu size=%-12zu\n", kind, r.offset_bytes,
                     r.size_bytes);
    }
}

DeviceSpan WorkspaceLayoutBuilder::alloc_bytes(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) { return {}; }
    cursor_ = align_up(cursor_, alignment, "workspace layout");
    cursor_ = checked_add(cursor_, bytes, "workspace layout");
    if (cursor_ > peak_) { peak_ = cursor_; }
    if (trace_enabled_) { trace_.push_back({TraceRecord::Kind::Alloc, cursor_, bytes}); }
    return DeviceSpan{nullptr, bytes};
}

void WorkspaceLayoutBuilder::set_trace_enabled(bool enabled) {
    trace_enabled_ = enabled;
    if (!enabled) { trace_.clear(); }
}



WorkspaceLayoutBuilder::Scope WorkspaceLayoutBuilder::scope() noexcept {
    if (trace_enabled_) { trace_.push_back({TraceRecord::Kind::ScopeEnter, cursor_, ++scope_depth_}); }
    return Scope(*this);
}

std::size_t WorkspaceLayoutBuilder::peak_bytes(std::size_t alignment) const {
    return align_up(peak_, alignment, "workspace layout");
}

}
