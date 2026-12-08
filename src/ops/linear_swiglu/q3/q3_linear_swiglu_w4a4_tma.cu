#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_launch.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_w4a4_plan.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace starlight::ops::detail {
namespace {

constexpr int kRows   = 34816;
constexpr int kKLocal = 5120;
constexpr int kBlockM = 256;

const std::uint8_t* get_or_build_scales4(const Weight& w);

void launch_arm(Q3TmaArm arm, const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                cudaStream_t stream) {
    const std::int32_t rows_local = w.n;
    const std::int32_t i_local    = static_cast<std::int32_t>(out.ne[0]);
    if (w.k != kKLocal || w.padded_shape[1] != kKLocal || w.group_size != 64 ||
        w.group != 64 || rows_local != 2 * i_local ||
        (rows_local != kRows && rows_local != kRows / 2)) {
        throw std::invalid_argument(
            "q3 linear_swiglu w4a4 TMA requires fused gate_up rows==2*out rows, "
            "[34816,17408] (world=1) or [17408,8704] (world=2), k=5120 group-64");
    }
    Weight w_q3 = w;
    w_q3.input_scale_divisor = 1.0F;
    const std::int32_t tokens = static_cast<std::int32_t>(x.ne[1]);
    if (tokens < kBlockM || (tokens % kBlockM) != 0) {
        throw std::invalid_argument(
            "q3 linear_swiglu w4a4 TMA requires a positive M256 full-tile token count");
    }
    auto scope = ws.scope();
    const Nvfp4W4a4Workspace scratch = allocate_nvfp4_w4a4_workspace(ws, tokens, kKLocal);
    launch_nvfp4_w4a4_quantize(x, w_q3, scratch, stream);
    const std::uint8_t* scales4 = (arm == Q3TmaArm::Sfb) ? get_or_build_scales4(w) : nullptr;
    launch_q3_w4a4_tma_swiglu(arm, scratch.codes, scratch.scales,
                              static_cast<const std::uint8_t*>(w.qdata),
                              static_cast<const std::uint8_t*>(w.scales), scales4,
                              static_cast<__nv_bfloat16*>(out.data), tokens, rows_local, i_local,
                              stream);
}

const std::uint8_t* get_or_build_scales4(const Weight& w) {
    static std::unordered_map<const void*, std::uint8_t*> cache;
    auto it = cache.find(w.scales);
    if (it != cache.end()) {
        return it->second;
    }
    const std::size_t rows = static_cast<std::size_t>(w.n);
    const std::size_t groups = 80;
    const std::size_t fp16_bytes = rows * groups * 2;
    const std::size_t e4_bytes = rows * groups;
    std::vector<std::uint8_t> host_fp16(fp16_bytes);
    CUDA_CHECK(cudaMemcpy(host_fp16.data(), w.scales, fp16_bytes, cudaMemcpyDeviceToHost));
    std::vector<std::uint8_t> host_e4(e4_bytes);
    for (std::size_t i = 0; i < rows * groups; ++i) {
        const float sc = __half2float(*reinterpret_cast<const __half*>(&host_fp16[i * 2]));
        host_e4[i] = __nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
    }
    std::uint8_t* device_e4 = nullptr;
    CUDA_CHECK(cudaMalloc(&device_e4, e4_bytes));
    CUDA_CHECK(cudaMemcpy(device_e4, host_e4.data(), e4_bytes, cudaMemcpyHostToDevice));
    cache.emplace(w.scales, device_e4);
    return device_e4;
}

}

void q3_linear_swiglu_w4a4_tma_launch(const Tensor& x, const Weight& w, Tensor& out,
                                      WorkspaceArena& ws, cudaStream_t stream) {
    launch_arm(Q3TmaArm::Builder, x, w, out, ws, stream);
}

void q3_linear_swiglu_w4a4_tma_pexp_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream) {
    launch_arm(Q3TmaArm::Pexp, x, w, out, ws, stream);
}

void q3_linear_swiglu_w4a4_tma_pexp2_launch(const Tensor& x, const Weight& w, Tensor& out,
                                            WorkspaceArena& ws, cudaStream_t stream) {
    launch_arm(Q3TmaArm::Pexp2, x, w, out, ws, stream);
}

void q3_linear_swiglu_w4a4_tma_sfb_launch(const Tensor& x, const Weight& w, Tensor& out,
                                          WorkspaceArena& ws, cudaStream_t stream) {
    launch_arm(Q3TmaArm::Sfb, x, w, out, ws, stream);
}

void q3_linear_swiglu_w4a4_tma_ctag_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream) {
    launch_arm(Q3TmaArm::Ctag, x, w, out, ws, stream);
}

}
