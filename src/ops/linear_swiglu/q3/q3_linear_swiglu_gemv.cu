#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"

#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/route_print.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/linear/q3/q3_small_t_mma.cuh"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_f8mma.cuh"
#include "ops/linear/q4/q4_xf8s_planes.h"
#include "ops/linear/q4/q4_verify_stage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace starlight::ops::detail {
namespace {

constexpr int kN                 = 34816;
constexpr int kK                 = 5120;
constexpr int kIntermediate      = kN / 2;
constexpr int kGroupK            = Q3RowSplitStorage::kGroupK;
constexpr int kGroups            = kK / kGroupK;
constexpr int kCodeBytesPerGroup = Q3RowSplitStorage::kCodeBytesPerGroup;
constexpr int kWarpsPerBlock     = 4;
constexpr int kBlockThreads      = kWarpsPerBlock * 32;

static_assert(kK % kGroupK == 0);
static_assert(kGroups == 80);
static_assert(kCodeBytesPerGroup == 24);

__global__ void q3_linear_swiglu_gemv_pair_kernel(const __nv_bfloat16* __restrict__ x,
                                                  const std::uint8_t* __restrict__ codes,
                                                  const std::uint16_t* __restrict__ scales,
                                                  __nv_bfloat16* __restrict__ out,
                                                  int intermediate) {
    __shared__ __align__(16) __nv_bfloat16 x_sh[kK];
    constexpr int kXVecs = kK / 8;
    const auto* x_v = reinterpret_cast<const uint4*>(x);
    auto* x_sh_v    = reinterpret_cast<uint4*>(x_sh);
    for (int i = static_cast<int>(threadIdx.x); i < kXVecs; i += static_cast<int>(blockDim.x)) {
        x_sh_v[i] = x_v[i];
    }
    __syncthreads();

    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int out_row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (out_row >= intermediate) { return; }

    const std::uint8_t* gate_codes =
        codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup;
    const std::uint8_t* up_codes =
        codes + static_cast<std::int64_t>(out_row + intermediate) * kGroups * kCodeBytesPerGroup;
    const std::uint16_t* gate_scales = scales + static_cast<std::int64_t>(out_row) * kGroups;
    const std::uint16_t* up_scales   = scales + static_cast<std::int64_t>(out_row + intermediate) * kGroups;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;
#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        const float gate_scale = __half2float(__ushort_as_half(gate_scales[g]));
        const float up_scale   = __half2float(__ushort_as_half(up_scales[g]));
        const std::uint8_t* gc = gate_codes + static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
        const std::uint8_t* uc = up_codes + static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
        const int k0             = g * kGroupK;
        const float gw0 = q3_decode_one(gc, lane, gate_scale);
        const float gw1 = q3_decode_one(gc, lane + 32, gate_scale);
        const float uw0 = q3_decode_one(uc, lane, up_scale);
        const float uw1 = q3_decode_one(uc, lane + 32, up_scale);
        gate_acc        = fmaf(gw0, __bfloat162float(x_sh[k0 + lane]), gate_acc);
        gate_acc        = fmaf(gw1, __bfloat162float(x_sh[k0 + lane + 32]), gate_acc);
        up_acc          = fmaf(uw0, __bfloat162float(x_sh[k0 + lane]), up_acc);
        up_acc          = fmaf(uw1, __bfloat162float(x_sh[k0 + lane + 32]), up_acc);
    }

    gate_acc = starlight::ops::warp_reduce_sum(gate_acc);
    up_acc   = starlight::ops::warp_reduce_sum(up_acc);
    if (lane == 0) { out[out_row] = __float2bfloat16_rn(silu(gate_acc) * up_acc); }
}

}

void q3_linear_swiglu_gemv_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    const int intermediate = static_cast<int>(w.n) / 2;
    if ((w.n != kN && w.n != kN / 2) || w.k != kK || w.padded_shape[1] != kK ||
        w.group_size != kGroupK || w.group != kGroupK || intermediate % kWarpsPerBlock != 0) {
        throw std::invalid_argument(
            "q3 linear_swiglu GEMV requires exact row-split weight [34816|17408,5120] group-64");
    }
    const int grid = intermediate / kWarpsPerBlock;
    q3_linear_swiglu_gemv_pair_kernel<<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint16_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
        intermediate);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

struct Q3SwiGluSmallTGeometry {
    static constexpr int kInputRows    = kK;
    static constexpr int kGroupsPerRow = kGroups;
};

struct Q3SwiGluSmallTRows {
    static constexpr int kOutputRowsPerCta = 8;
    int intermediate;

    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        return output_row0 + (local_row & 7) + (local_row >= 8 ? intermediate : 0);
    }
};

struct Q3SwiGluSmallTEpilogue {
    __nv_bfloat16* out;
    int intermediate;

    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 projected) const {
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * intermediate + row] =
                __float2bfloat16_rn(silu(projected.x) * projected.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * intermediate + row] =
                __float2bfloat16_rn(silu(projected.y) * projected.w);
        }
    }
};

using SmallTLauncher = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <int ActiveCols, class Atom>
void launch_small_t_active_atom(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    constexpr int TileCols =
        ActiveCols <= 8 ? 8 : (ActiveCols <= 16 ? 16 : (ActiveCols <= 24 ? 24 : 32));
    const int intermediate = static_cast<int>(w.n) / 2;
    const int kBlocks      = intermediate / Q3SwiGluSmallTRows::kOutputRowsPerCta;
    const Q3SwiGluSmallTEpilogue epilogue{static_cast<__nv_bfloat16*>(out.data), intermediate};
    q3_small_t_mma_kernel<Q3SwiGluSmallTGeometry, TileCols, ActiveCols, Q3SwiGluSmallTEpilogue,
                          Q3SwiGluSmallTRows, Atom>
        <<<kBlocks, Q3SmallTMmaSchedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            epilogue, Q3SwiGluSmallTRows{intermediate});
    CUDA_CHECK(cudaGetLastError());
}

template <int ActiveCols>
void launch_small_t_active(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_small_t_active_atom<ActiveCols, Q3SmallTAtomBytes>(x, w, out, stream);
}

#if defined(__HIP__)
using Q3SmallTServedAtom = Q3SmallTAtomBytes;
#else
using Q3SmallTServedAtom = Q3SmallTAtomMagic;
#endif
template <int ActiveCols>
void launch_small_t_active_magic(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream) {
    launch_small_t_active_atom<ActiveCols, Q3SmallTServedAtom>(x, w, out, stream);
}

template <std::size_t... Offsets>
constexpr auto make_small_t_launchers(std::index_sequence<Offsets...>) {
    return std::array<SmallTLauncher, sizeof...(Offsets)>{
        &launch_small_t_active<2 + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_small_t_launchers_magic(std::index_sequence<Offsets...>) {
    return std::array<SmallTLauncher, sizeof...(Offsets)>{
        &launch_small_t_active_magic<2 + static_cast<int>(Offsets)>...};
}

constexpr auto kSmallTLaunchers      = make_small_t_launchers(std::make_index_sequence<31>{});
constexpr auto kSmallTLaunchersMagic = make_small_t_launchers_magic(std::make_index_sequence<31>{});

}

bool q3_small_t_atom_magic_switch_on() noexcept {
#if defined(__HIP__)
    return false;
#else
    return starlight::env_flag("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC", true);
#endif
}

void q3_linear_swiglu_small_t_legacy_launch(const Tensor& x, const Weight& w, Tensor& out,
                                            cudaStream_t stream) {
    if ((w.n != kN && w.n != kN / 2) || w.k != kK || w.padded_shape[1] != kK ||
        w.group_size != kGroupK || w.group != kGroupK) {
        throw std::invalid_argument(
            "q3 linear_swiglu small_t requires exact row-split weight [34816|17408,5120] group-64");
    }
    const int cols = static_cast<int>(x.ne[1]);
    if (cols < 2 || cols > 32) {
        throw std::invalid_argument("q3 linear_swiglu small_t: cols outside [2,32]");
    }
    const bool magic = q3_small_t_atom_magic_switch_on();
    starlight::route_print_once("q3 linear_swiglu small_t: ACCEPT decode_atom=%s (STARLIGHT_Q3_SMALL_T_ATOM_MAGIC=%d)",
                             magic ? "magic" : "bytes", magic ? 1 : 0);
    (magic ? kSmallTLaunchersMagic : kSmallTLaunchers)[static_cast<std::size_t>(cols - 2)](
        x, w, out, stream);
}

void q3_linear_swiglu_small_t_launch(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream) {
    if (try_q3_swiglu_small_t_mma(x, w, out, stream)) { return; }
    q3_linear_swiglu_small_t_legacy_launch(x, w, out, stream);
}



__global__ void q3_swiglu_stage_x_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                         std::int32_t t, std::uint8_t* __restrict__ e0,
                                         std::uint8_t* __restrict__ e1,
                                         std::uint8_t* __restrict__ xb,
                                         std::int32_t two_planes) {
    const int task = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = static_cast<int>(k) >> 5;
    const std::int64_t total = static_cast<std::int64_t>(t) * nblk;
    if (task >= total) { return; }
    const int col = task / nblk, b = task % nblk;
    std::uint8_t* d0 = e0 + static_cast<std::int64_t>(col) * k + (b << 5);
    std::uint8_t* d1 = e1 + static_cast<std::int64_t>(col) * k + (b << 5);
    if (col >= t) { return; }
    const __nv_bfloat16* src = x + static_cast<std::int64_t>(col) * k + (b << 5);
    const float v  = __bfloat162float(src[lane]);
    const float av = fabsf(v);
    float amax = av;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if (amax == 0.0f) {
        d0[lane] = 0u;
        if (two_planes) { d1[lane] = 0u; }
        if (lane == 0) { xb[static_cast<std::int64_t>(col) * nblk + b] = 0u; }
        return;
    }
    int e448;
    const float m = std::frexp(amax / 448.0f, &e448);
    const int p = (m == 0.5f) ? e448 - 1 : e448;
    const float sf = std::ldexp(1.0f, p);
    const float u = v / sf;
    const __nv_fp8_e4m3 f0{u};
    d0[lane] = f0.__x;
    if (two_planes) {
        const float e0f = static_cast<float>(f0);
        const float r = u - e0f;
        const __nv_fp8_e4m3 f1{r * 16.0f};
        d1[lane] = f1.__x;
    }
    if (lane == 0) { xb[static_cast<std::int64_t>(col) * nblk + b] = static_cast<std::uint8_t>(p + 127); }
}

void q3_linear_swiglu_f8mma_launch(const Tensor& x, const Weight& w, Tensor& out,
                                   WorkspaceArena& ws, cudaStream_t stream) {
    constexpr int kNLocal  = 34816;
    constexpr int kKLocal  = 5120;
    constexpr int kIOut   = 17408;
    constexpr int kGroupKL = 64;
    constexpr int kW       = 4;
    if (w.n != kNLocal || w.k != kKLocal || w.padded_shape[1] != kKLocal ||
        w.group_size != kGroupKL || w.group != kGroupKL) {
        throw std::invalid_argument(
            "q3 linear_swiglu f8mma requires exact row-split weight [34816,5120] group-64");
    }
    const int cols = static_cast<int>(x.ne[1]);
    if (cols < 128 || (cols % 128) != 0) {
        throw std::invalid_argument("q3 linear_swiglu f8mma: cols must be a multiple of 128");
    }
    static const int f8_mode = [] {
        const char* e = std::getenv("STARLIGHT_Q3_SWIGLU_F8MMA");
        return e ? std::atoi(e) : 0;
    }();
    const bool two_planes = (f8_mode != 2);
    const std::int32_t nblk = kKLocal >> 5;
    Tensor e0p = ws.alloc(DType::U8, {kKLocal, cols});
    Tensor e1p = two_planes ? ws.alloc(DType::U8, {kKLocal, cols}) : e0p;
    Tensor xbp = ws.alloc(DType::U8, {nblk, cols});
    {
        const int tasks = cols * nblk;
        const int thr = 256;
        q3_swiglu_stage_x_kernel<<<(tasks * 32 + thr - 1) / thr, thr, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), kKLocal, cols,
            static_cast<std::uint8_t*>(e0p.data), static_cast<std::uint8_t*>(e1p.data),
            static_cast<std::uint8_t*>(xbp.data), two_planes ? 1 : 0);
    }
    Tensor dbg = ws.alloc(DType::FP32, {256});
    dim3 grid(static_cast<unsigned>(kIOut / 32), static_cast<unsigned>(cols / 128));
    if (two_planes) {
        q3_linear_swiglu_f8mma_kernel<8, 2><<<grid, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(e0p.data), static_cast<const std::uint8_t*>(e1p.data),
            static_cast<const std::uint8_t*>(xbp.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            kIOut, kNLocal, kKLocal, cols, kKLocal / kGroupKL,
            static_cast<float*>(dbg.data));
    } else {
        q3_linear_swiglu_f8mma_kernel<8, 1><<<grid, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(e0p.data), static_cast<const std::uint8_t*>(e1p.data),
            static_cast<const std::uint8_t*>(xbp.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(out.data),
            kIOut, kNLocal, kKLocal, cols, kKLocal / kGroupKL,
            static_cast<float*>(dbg.data));
    }
    CUDA_CHECK(cudaGetLastError());
    if (std::getenv("STARLIGHT_Q3_F8_DBG") != nullptr) {
        float dh[24];
        cudaMemcpy(dh, dbg.data, sizeof(dh), cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "[f8dbg] final acc: %.4g %.4g %.4g %.4g | %.4g %.4g %.4g %.4g\n",
                     dh[0], dh[1], dh[2], dh[3], dh[4], dh[5], dh[6], dh[7]);
        std::printf("[f8dbg] g0 acc: %.4g %.4g %.4g %.4g | %.4g %.4g %.4g %.4g\n",
                    dh[8], dh[9], dh[10], dh[11], dh[12], dh[13], dh[14], dh[15]);
        std::printf("[f8dbg] w0=%.4g w1=%.4g xb0=%d xb1=%d\n", dh[16], dh[17],
                    (int)dh[18], (int)dh[19]);
    }
    cudaMemsetAsync(dbg.data, 0, 1024, stream);
}

}
