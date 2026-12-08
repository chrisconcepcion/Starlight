#include "starlight/ops/causal_conv1d_silu.h"

#include "ops/launcher/causal_conv1d.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("causal_conv1d: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

void require_x_shape(const Tensor& x) {
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: x must have shape [C,T]");
    }
    if (x.ne[0] <= 0) { throw std::invalid_argument("causal_conv1d: C must be positive"); }
}

void require_snapshot_x_shape(const Tensor& x) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMaximumWidth = 16;
    const std::int32_t width             = x.ne[1];
    const std::int32_t batch             = x.ne[2];
    if (x.ne[0] <= 0 || width <= 0 || batch <= 0 || batch > kMaximumBatch || x.ne[3] != 1 ||
        (batch > 1 && width > kMaximumWidth)) {
        throw std::invalid_argument("causal_conv1d: unsupported snapshot [C,W,B] shape");
    }
}

void require_weight_shape(const Tensor& weight, std::int32_t C) {
    if (weight.ne[0] != C || weight.ne[1] != 4 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: weight must have shape [C,4]");
    }
}

void require_state_shape(const Tensor& conv_state, std::int32_t C) {
    if (conv_state.ne[0] != C || conv_state.ne[1] != 3 || conv_state.ne[2] != 1 ||
        conv_state.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: conv_state must have shape [C,3]");
    }
}

void require_snapshot_state_shape(const Tensor& conv_states, std::int32_t C, std::int32_t width,
                                  std::int32_t batch) {
    if (conv_states.ne[0] != C || conv_states.ne[1] != 3 || conv_states.ne[2] < width * batch ||
        conv_states.ne[3] != 1) {
        throw std::invalid_argument(
            "causal_conv1d: conv_states must have shape [C,3,S] with S>=B*W");
    }
}

void require_out_shape(const Tensor& x, const Tensor& out) {
    for (int d = 0; d < 4; ++d) {
        if (out.ne[d] != x.ne[d]) {
            throw std::invalid_argument("causal_conv1d: out shape must match x");
        }
    }
}

void require_selector_shape(const Tensor& selector, std::int32_t batch, const char* label) {
    if (selector.ne[0] != batch || selector.ne[1] != 1 || selector.ne[2] != 1 ||
        selector.ne[3] != 1) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " must have shape [B]");
    }
}

std::int64_t validate_common(const Tensor& x, const Tensor& weight, const Tensor& conv_state,
                             const Tensor& out) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || conv_state.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_state/out must be BF16");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_state, "conv_state");
    (void)numel_allow_zero(out, "out");

    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state, x.ne[0]);
    require_out_shape(x, out);
    return n;
}

void require_non_empty_accessible(const Tensor& x, const Tensor& weight, const Tensor& conv_state,
                                  const Tensor& out) {
    if (!x.is_contiguous() || !weight.is_contiguous() || !conv_state.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("causal_conv1d: all tensors must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || conv_state.data == nullptr ||
        out.data == nullptr) {
        throw std::invalid_argument("causal_conv1d: all tensor data pointers must be non-null");
    }
}

void require_metadata_accessible(const Tensor& metadata, const char* label) {
    if (!metadata.is_contiguous()) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label + " must be contiguous");
    }
    if (metadata.data == nullptr) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " data pointer must be non-null");
    }
}

}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                        Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
        conv_state_in.dtype != DType::BF16 || conv_state_out.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_state/out must be BF16");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_state_in, "conv_state_in");
    (void)numel_allow_zero(conv_state_out, "conv_state_out");
    (void)numel_allow_zero(out, "out");

    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state_in, x.ne[0]);
    require_state_shape(conv_state_out, x.ne[0]);
    require_out_shape(x, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_state_in, out);
    if (!conv_state_out.is_contiguous() || conv_state_out.data == nullptr) {
        throw std::invalid_argument(
            "causal_conv1d: conv_state_out must be contiguous and non-null");
    }
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvSequenceMaxTokens) {
        detail::causal_conv1d_sequence_launch(x, weight, conv_state_in, conv_state_out, out,
                                              stream);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    }
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, Tensor& conv_state, Tensor& out,
                        cudaStream_t stream) {
    const std::int64_t n = validate_common(x, weight, conv_state, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_state, out);
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state, conv_state, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state, conv_state, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvSequenceMaxTokens) {
        detail::causal_conv1d_sequence_launch(x, weight, conv_state, conv_state, out, stream);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state, conv_state, out, stream);
    }
}

void causal_conv1d_silu_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, Tensor& out,
                                 cudaStream_t stream) {
    const bool masked = valid_columns.data != nullptr;
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || conv_states.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_states/out must be BF16");
    }
    if (initial_state_slots.dtype != DType::I32 || snapshot_base_slots.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("causal_conv1d: snapshot selectors must be I32");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(weight, "weight");
    (void)numel_allow_zero(conv_states, "conv_states");
    if (masked) { (void)numel_allow_zero(valid_columns, "valid_columns"); }
    (void)numel_allow_zero(initial_state_slots, "initial_state_slots");
    (void)numel_allow_zero(snapshot_base_slots, "snapshot_base_slots");
    (void)numel_allow_zero(out, "out");

    require_snapshot_x_shape(x);
    const std::int32_t batch = x.ne[2];
    require_weight_shape(weight, x.ne[0]);
    require_snapshot_state_shape(conv_states, x.ne[0], x.ne[1], batch);
    if (masked) { require_selector_shape(valid_columns, batch, "valid_columns"); }
    require_selector_shape(initial_state_slots, batch, "initial_state_slots");
    require_selector_shape(snapshot_base_slots, batch, "snapshot_base_slots");
    require_out_shape(x, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_states, out);
    if (masked) { require_metadata_accessible(valid_columns, "valid_columns"); }
    require_metadata_accessible(initial_state_slots, "initial_state_slots");
    require_metadata_accessible(snapshot_base_slots, "snapshot_base_slots");
    detail::causal_conv1d_snapshot_launch(x, weight, conv_states, valid_columns,
                                          initial_state_slots, snapshot_base_slots, out, stream);
}


namespace {
ConvSplit3 make_split3(const Tensor& out_q, const Tensor& out_k, const Tensor& out_v,
                       std::int32_t C) {
    ConvSplit3 sp;
    sp.dst[0]   = static_cast<__nv_bfloat16*>(out_q.data);
    sp.dst[1]   = static_cast<__nv_bfloat16*>(out_k.data);
    sp.dst[2]   = static_cast<__nv_bfloat16*>(out_v.data);
    sp.bound[0] = out_q.ne[0];
    sp.bound[1] = out_q.ne[0] + out_k.ne[0];
    sp.pitch[0] = out_q.ne[0];
    sp.pitch[1] = out_k.ne[0];
    sp.pitch[2] = out_v.ne[0];
    sp.C        = C;
    return sp;
}
bool valid_split(const Tensor& x, const Tensor& out_q, const Tensor& out_k, const Tensor& out_v) {
    const std::int32_t C = x.ne[0];
    const std::int32_t T = (x.ne[2] > 1) ? x.ne[1] * x.ne[2] : x.ne[1];
    return out_q.ne[0] > 0 && out_k.ne[0] > 0 && out_v.ne[0] > 0 &&
           out_q.ne[0] + out_k.ne[0] + out_v.ne[0] == C && out_q.ne[1] == T &&
           out_k.ne[1] == T && out_v.ne[1] == T && out_q.ne[2] == 1 && out_k.ne[2] == 1 &&
           out_v.ne[2] == 1 && out_q.is_contiguous() && out_k.is_contiguous() &&
           out_v.is_contiguous() && out_q.data && out_k.data && out_v.data;
}
}

void causal_conv1d_silu_split3(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                               Tensor& conv_state_out, Tensor& out_q, Tensor& out_k, Tensor& out_v,
                               cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
        conv_state_in.dtype != DType::BF16 || conv_state_out.dtype != DType::BF16 ||
        out_q.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d_split3: tensors must be BF16");
    }
    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state_in, x.ne[0]);
    require_state_shape(conv_state_out, x.ne[0]);
    if (!valid_split(x, out_q, out_k, out_v)) {
        throw std::invalid_argument(
            "causal_conv1d_split3: destinations must be contiguous [C*,T] with rows summing to C");
    }
    if (x.ne[1] == 0) { return; }
    require_non_empty_accessible(x, weight, conv_state_in, out_q);
    ConvSplit3 sp = make_split3(out_q, out_k, out_v, x.ne[0]);
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state_in, conv_state_out, out_q,
                                            stream, sp);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state_in, conv_state_out, out_q,
                                            stream, sp);
    } else if (x.ne[1] <= detail::kCausalConvSequenceMaxTokens) {
        detail::causal_conv1d_sequence_launch(x, weight, conv_state_in, conv_state_out, out_q,
                                              stream, sp);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state_in, conv_state_out, out_q,
                                             stream, sp);
    }
}

void causal_conv1d_silu_snapshot_split3(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                        const Tensor& valid_columns,
                                        const Tensor& initial_state_slots,
                                        const Tensor& snapshot_base_slots, Tensor& out_q,
                                        Tensor& out_k, Tensor& out_v, cudaStream_t stream) {
    const bool masked = valid_columns.data != nullptr;
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
        conv_states.dtype != DType::BF16 || out_q.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d_snapshot_split3: tensors must be BF16");
    }
    const std::int64_t n = numel_allow_zero(x, "x");
    require_snapshot_x_shape(x);
    const std::int32_t batch = x.ne[2];
    require_weight_shape(weight, x.ne[0]);
    require_snapshot_state_shape(conv_states, x.ne[0], x.ne[1], batch);
    if (masked) { require_selector_shape(valid_columns, batch, "valid_columns"); }
    require_selector_shape(initial_state_slots, batch, "initial_state_slots");
    require_selector_shape(snapshot_base_slots, batch, "snapshot_base_slots");
    if (!valid_split(x, out_q, out_k, out_v)) {
        throw std::invalid_argument("causal_conv1d_snapshot_split3: destinations must be "
                                    "contiguous [C*,W*B] with rows summing to C");
    }
    if (n == 0) { return; }
    require_non_empty_accessible(x, weight, conv_states, out_q);
    if (masked) { require_metadata_accessible(valid_columns, "valid_columns"); }
    require_metadata_accessible(initial_state_slots, "initial_state_slots");
    require_metadata_accessible(snapshot_base_slots, "snapshot_base_slots");
    ConvSplit3 sp = make_split3(out_q, out_k, out_v, x.ne[0]);
    Tensor qk_view = out_q;
    detail::causal_conv1d_snapshot_launch(x, weight, conv_states, valid_columns,
                                          initial_state_slots, snapshot_base_slots, qk_view,
                                          stream, sp);
}

}
