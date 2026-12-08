#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"

#include "ops/linear_swiglu/q3/q3_linear_swiglu_gemm_mma.cuh"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

using GateUpQ3C128Cfg = GemmCfg<64, 128, 64, 64, 16, 2, 1, false, true, false>;

template <class Cfg, bool Full>
void launch_folded(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr int PM = Cfg::BM / 2;
    const int t      = x.ne[1];
    const dim3 grid(static_cast<unsigned>(div_up(out.ne[0], PM)),
                    static_cast<unsigned>(div_up(t, Cfg::BN)));
    q3_linear_swiglu_mma_split_half_pair_kernel<Cfg, Full>
        <<<grid, Cfg::THREADS, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint16_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(out.data), out.ne[0], x.ne[0], t,
            weight.padded_shape[1]);
    CUDA_CHECK(cudaGetLastError());
}

}

void q3_linear_swiglu_mma_split_half_pair_r32_c128_launch(const Tensor& x, const Weight& weight,
                                                          Tensor& out, cudaStream_t stream) {
    if ((weight.n != 34816 && weight.n != 17408) || weight.k != 5120 ||
        weight.padded_shape[1] != 5120 || weight.group_size != 64 || weight.group != 64 ||
        out.ne[0] != weight.n / 2) {
        throw std::invalid_argument(
            "q3 linear_swiglu MMA requires exact fused gate_up [34816|17408,<n/2>,5120] "
            "group-64");
    }
    const bool full = (x.ne[1] % GateUpQ3C128Cfg::BN) == 0;
    for_each_token_slice(x.ne[1], GateUpQ3C128Cfg::BN,
                         [&](std::int32_t offset, std::int32_t count) {
                             const Tensor x_slice = x.slice(1, offset, count);
                             Tensor out_slice     = out.slice(1, offset, count);
                             if (full) {
                                 launch_folded<GateUpQ3C128Cfg, true>(x_slice, weight, out_slice,
                                                                      stream);
                             } else {
                                 launch_folded<GateUpQ3C128Cfg, false>(x_slice, weight, out_slice,
                                                                      stream);
                             }
                         });
}

}
