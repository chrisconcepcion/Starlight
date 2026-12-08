#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::flash {

inline constexpr int kRouterKernelMaxM = 32;
inline constexpr int kRouterServedMaxM = 8;
inline constexpr int kRouterDefaultSplit = 2;

struct RouterGemmArgs {
    const std::uint16_t* x = nullptr;
    std::int64_t sx = 0;
    const std::uint16_t* w = nullptr;
    std::int64_t sw = 0;
    void* out = nullptr;
    std::int64_t so = 0;
    int M = 0;
    int E = 0;
    int K = 0;
    int split = kRouterDefaultSplit;
    bool out_bf16 = true;
    int act_cols = 0;
    float hc = 1.0f;
};

int router_gemm(const RouterGemmArgs& a, hipStream_t stream) noexcept;

int router_kernel_max_m() noexcept;

const char* router_status_name(int rc) noexcept;

}
