#include "ops/linear/q5/q5_verify_f8mma.cuh"
#include "ops/linear/q5/q5_launch.h"
#include "ops/linear/q4/q4_verify_stage.cuh"
#include "ops/linear/q4/q4_xf8s_planes.h"
#include "core/arena.h"
#include "core/device.h"

#include <cstdint>

namespace starlight::ops::detail {

void launch_q5_verify_f8mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                            WorkspaceArena* workspace, Xf8sPlanes* round_planes) {
    const std::int32_t rows = out.ne[0];
    const std::int32_t k    = x.ne[0];
    const std::int32_t cols = x.ne[1];
    if (!q5_verify_f8mma_admits_t(cols) || !q4_verify_f8mma_admits_shape(k)) {
        throw std::invalid_argument("q5 verify F8MMA: shape outside the admitted band");
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("q5 verify F8MMA: staging requires the caller workspace");
    }
    Xf8sPlanes local;
    Xf8sPlanes& pl = (round_planes != nullptr) ? *round_planes : local;
    xf8s_ensure_planes(x, workspace, stream, pl);
    const std::uint8_t* e0p = static_cast<const std::uint8_t*>(pl.e0.data);
    const std::uint8_t* e1p = static_cast<const std::uint8_t*>(pl.e1.data);
    const std::uint8_t* xbp = static_cast<const std::uint8_t*>(pl.xb.data);

    const int out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    const std::int32_t padded_groups = w.padded_shape[1] / Q5RowSplitStorage::kGroupK;
    auto launch_tiles = [&](auto W_TAG) {
        constexpr int W = decltype(W_TAG)::value;
        q5_verify_f8mma_kernel<W><<<dim3(static_cast<unsigned>((rows + W * 16 - 1) / (W * 16)), 1u, 1u),
                      W * 32, 0, stream>>>(
            e0p, e1p, xbp, static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.qhigh),
            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            out_ld, rows, k, cols, padded_groups);
    };
    if (rows >= 4096) { launch_tiles(std::integral_constant<int, 4>{}); }
    else if (rows >= 2048) { launch_tiles(std::integral_constant<int, 2>{}); }
    else { launch_tiles(std::integral_constant<int, 1>{}); }
    CUDA_CHECK(cudaGetLastError());
}

}
