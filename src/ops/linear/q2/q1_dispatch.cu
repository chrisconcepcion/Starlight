#include "starlight/ops/linear.h"

#include "core/device.h"
#include "ops/linear/q2/q2_rowsplit_gemv.cuh"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {

namespace {
constexpr int kQ1CarrierK     = 5120;
constexpr int kQ1CarrierNMax  = 17408;

void validate_q1_weight(const Weight& w) {
    if (w.qtype != QType::Q1G64_F16S || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear: weight must be Q1G64_F16S row-split");
    }
    if (w.k % 64 != 0) {
        throw std::invalid_argument("linear: Q1 requires group-aligned K");
    }
}
}

void q1_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    if (policy != LinearPolicy::A16Only) {
        throw std::invalid_argument("Q1 linear admits only A16");
    }
    validate_q1_weight(w);
    const bool aligned = (reinterpret_cast<std::uintptr_t>(x.data) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(out.data) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w.qdata) & 15) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(w.scales) & 15) == 0;
    if (!aligned) {
        throw std::invalid_argument("linear: Q1 requires 16-byte x/out/code/scale alignment");
    }
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    auto* outp         = static_cast<__nv_bfloat16*>(out.data);
    if (w.k != kQ1CarrierK || w.n > kQ1CarrierNMax) {
        throw std::invalid_argument("linear: Q1 dispatch outside the carrier catalog (k=5120, n<=17408)");
    }
    if (x.ne[1] == 1) {
        q1_rowsplit_gemv_launch_rows<kQ1CarrierNMax, kQ1CarrierK>(xp, codes, scales, outp,
                                                                  w.n, stream);
    } else {
        q1_rowsplit_gemm_simt_launch_kernel<kQ1CarrierK, false, false>(
            xp, codes, scales, outp, nullptr, w.n, 0, 0, w.n, 0, 0, x.ne[1], stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

}
