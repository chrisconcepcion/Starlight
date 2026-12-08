#include "ops/linear/q3/q3_prmt_decode_atom.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace starlight::ops::detail;

__device__ unsigned int g_red = 0;
__device__ unsigned long long g_checked = 0;

__device__ __forceinline__ void red_witness(int cell, std::uint32_t key0, int key1, int key2,
                                            unsigned got, unsigned want) {
    const unsigned int n = atomicAdd(&g_red, 1u);
    if (n < 200) {
        std::printf("RED cell=%d key0=%#x key1=%d key2=%d got=%#06x want=%#06x\n", cell, key0,
                    key1, key2, got, want);
    }
}

__global__ void cell_a_prmt_semantics() {
    const std::uint32_t a = 0x03020100u;
    const std::uint32_t b = 0x07060504u;
    std::uint32_t d1, d2, d3, d4;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(a), "r"(b), "r"(0x4321u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d2) : "r"(a), "r"(b), "r"(0x76543210u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d3) : "r"(a), "r"(b), "r"(0x00000000u));
    const std::uint32_t a2 = 0x80000001u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d4) : "r"(a2), "r"(b), "r"(0x0000B000u));
    std::printf(
        "CELL-A measured: prmt(a,b,0x4321)=%#010x prmt(a,b,0x76543210)=%#010x "
        "prmt(a,b,0)=%#010x prmt(a2,b,0x0000B000)=%#010x\n",
        d1, d2, d3, d4);
    const bool ok = (d1 == 0x04030201u) && (d2 == 0x03020100u) && (d3 == 0x00000000u) &&
                    (d4 == 0xFF010101u);
    if (!ok) {
        std::printf("RED CELL-A: PRMT semantics differ from the atom's grammar\n");
        atomicAdd(&g_red, 1u);
    } else {
        std::printf("CELL-A GREEN: byte numbering {a=0..3,b=4..7}, nibble0=byte0, "
                    "msb-replicate witnessed\n");
    }
}

__global__ void cell_b_exhaustive() {
    const std::uint32_t stride = gridDim.x * blockDim.x;
    const std::uint16_t scale_bits = 0x3C00u;
    float scale1 = 1.0f;
    for (std::uint32_t tv = blockIdx.x * blockDim.x + threadIdx.x; tv < (1u << 24);
         tv += stride) {
        if (atomicAdd(&g_red, 0u) >= 200u) { return; }
        std::uint8_t scratch[32];
        for (int i = 0; i < 32; ++i) { scratch[i] = 0xA5; }
        scratch[0] = static_cast<std::uint8_t>(tv & 0xFFu);
        scratch[1] = static_cast<std::uint8_t>((tv >> 8) & 0xFFu);
        scratch[2] = static_cast<std::uint8_t>((tv >> 16) & 0xFFu);
        for (int pack = 0; pack < 8; ++pack) {
            for (int i = 0; i < 32; ++i) { scratch[i] = 0xA5; }
            scratch[3 * pack + 0] = static_cast<std::uint8_t>(tv & 0xFFu);
            scratch[3 * pack + 1] = static_cast<std::uint8_t>((tv >> 8) & 0xFFu);
            scratch[3 * pack + 2] = static_cast<std::uint8_t>((tv >> 16) & 0xFFu);
            for (int w = 0; w < 4; ++w) {
                const int lane = (pack << 2) | w;
                const auto got = Q3PrmtDecodeAtom::decode_pair(
                    scratch, reinterpret_cast<const std::uint8_t*>(&scale_bits), 0, lane);
                const int i0 = pack * 8 + 2 * w, i1 = i0 + 1;
                const __nv_bfloat16 e0 =
                    __float2bfloat16_rn(q3_decode_one(scratch, i0, scale1));
                const __nv_bfloat16 e1 =
                    __float2bfloat16_rn(q3_decode_one(scratch, i1, scale1));
                const unsigned gx = __bfloat16_as_ushort(got.x);
                const unsigned gy = __bfloat16_as_ushort(got.y);
                const unsigned ex = __bfloat16_as_ushort(e0);
                const unsigned ey = __bfloat16_as_ushort(e1);
                if (gx != ex || gy != ey) {
                    red_witness(2, tv, pack, lane, (gx != ex) ? gx : gy, (gx != ex) ? ex : ey);
                }
            }
        }
        atomicAdd(&g_checked, 1ull);
    }
}

__global__ void cell_c_random_groups(const std::uint8_t* groups, const std::uint16_t* scales,
                                     int ngroups, unsigned* zero_out) {
    const int stride = gridDim.x * blockDim.x;
    float scale1 = 1.0f;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < ngroups; g += stride) {
        if (atomicAdd(&g_red, 0u) >= 200u) { return; }
        const std::uint8_t* grp = groups + static_cast<std::size_t>(g) * 24;
        const std::uint16_t sb = scales[g];
        const float scale = __half2float(__ushort_as_half(sb));
        const std::int64_t gidx = (g & 1) ? 0 : g;
        const std::uint8_t* base = (g & 1) ? grp : groups;
        for (int lane = 0; lane < 32; ++lane) {
            const auto got = Q3PrmtDecodeAtom::decode_pair(
                base, reinterpret_cast<const std::uint8_t*>(&sb), gidx, lane);
            const int i0 = 2 * lane, i1 = i0 + 1;
            const float r = (g & 1) ? scale : scale1;
            const __nv_bfloat16 e0 = __float2bfloat16_rn(q3_decode_one(grp, i0, r));
            const __nv_bfloat16 e1 = __float2bfloat16_rn(q3_decode_one(grp, i1, r));
            const unsigned gx = __bfloat16_as_ushort(got.x);
            const unsigned gy = __bfloat16_as_ushort(got.y);
            const unsigned ex = __bfloat16_as_ushort(e0);
            const unsigned ey = __bfloat16_as_ushort(e1);
            if (gx != ex || gy != ey) {
                red_witness(3, static_cast<std::uint32_t>(g), lane, sb,
                            (gx != ex) ? gx : gy, (gx != ex) ? ex : ey);
            }
            if (gx == 0) { atomicAdd(zero_out, 1u); }
            if (gy == 0) { atomicAdd(zero_out, 1u); }
        }
        atomicAdd(&g_checked, 1ull);
    }
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s SMs=%d\n", prop.name, prop.multiProcessorCount);
    std::fflush(stdout);

    cell_a_prmt_semantics<<<1, 1>>>();
    cudaDeviceSynchronize();
    std::fflush(stdout);

    {
        unsigned int red0 = 0;
        cudaMemcpyFromSymbol(&red0, g_red, 4);
        cell_b_exhaustive<<<2048, 256>>>();
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED CELL-B: launch/run error %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        unsigned long long checked = 0;
        unsigned int red = 0;
        cudaMemcpyFromSymbol(&checked, g_checked, 8);
        cudaMemcpyFromSymbol(&red, g_red, 4);
        std::printf("CELL-B: triples covered=%llu / 16777216 red=%u (started clean=%u)\n",
                    checked, red, red0);
        if (checked != (1ull << 24) || red != red0) { return 1; }
        std::printf("CELL-B GREEN: 2^24 x 8 packs x 4 lanes x 2 weights BIT-EXACT vs "
                    "q3_decode_one (poison 0xA5 outside every triple, scale=1.0)\n");
        std::fflush(stdout);
    }

    {
        const int ngroups = 65536;
        std::uint32_t lcg = 0x9E3779B9u;
        auto nxt = [&lcg]() {
            lcg = lcg * 1664525u + 1013904223u;
            return lcg;
        };
        std::vector<std::uint8_t> groups(static_cast<std::size_t>(ngroups) * 24 + 8);
        std::vector<std::uint16_t> scales(ngroups);
        for (auto& b : groups) { b = static_cast<std::uint8_t>(nxt() >> 13); }
        for (int g = 0; g < ngroups; ++g) {
            if (g & 1) {
                const float f = 0.001f + 0.999f * static_cast<float>(nxt() % 10000u) / 10000.f;
                scales[g] = __half_as_ushort(__float2half_rn(f));
            } else {
                scales[g] = 0x3C00u;
            }
        }
        std::uint8_t* d_groups = nullptr;
        std::uint16_t* d_scales = nullptr;
        unsigned* d_zero = nullptr;
        cudaMalloc(&d_groups, groups.size());
        cudaMalloc(&d_scales, scales.size() * 2);
        cudaMalloc(&d_zero, 4);
        cudaMemcpy(d_groups, groups.data(), groups.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scales, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(d_zero, 0, 4);
        unsigned long long checked0 = 0;
        unsigned int red0 = 0;
        cudaMemcpyToSymbol(g_checked, &checked0, 8);
        cudaMemcpyFromSymbol(&red0, g_red, 4);
        cell_c_random_groups<<<512, 256>>>(d_groups, d_scales, ngroups, d_zero);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            std::printf("RED CELL-C: launch/run error %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        unsigned long long checked = 0;
        unsigned int red = 0, zeros = 0;
        cudaMemcpyFromSymbol(&checked, g_checked, 8);
        cudaMemcpyFromSymbol(&red, g_red, 4);
        cudaMemcpy(&zeros, d_zero, 4, cudaMemcpyDeviceToHost);
        const std::size_t total = static_cast<std::size_t>(ngroups) * 32 * 2;
        const double zf = static_cast<double>(zeros) / static_cast<double>(total);
        std::printf("CELL-C: groups covered=%llu/%d red=%u (baseline %u) zero-outputs=%zu/%zu "
                    "(%.4f; expected ~1/8: code 4 -> q=0 in BOTH scale halves)\n",
                    checked, ngroups, red, red0, static_cast<std::size_t>(zeros), total, zf);
        cudaFree(d_groups); cudaFree(d_scales); cudaFree(d_zero);
        if (checked != static_cast<unsigned long long>(ngroups) || red != red0) { return 1; }
        std::printf("CELL-C GREEN: 65536 random per-pack groups x 32 lanes BIT-EXACT vs "
                    "q3_decode_one (random fp16 scales + scale=1.0 halves)\n");
        std::fflush(stdout);
    }

    {
        std::uint8_t scratch[32];
        long long red = 0;
        std::uint32_t first_tv = 0;
        int first_pack = 0, first_lane = 0;
        unsigned first_got = 0, first_want = 0;
        for (std::uint32_t tv = 0; tv < (1u << 24) && red < 200; ++tv) {
            for (int pack = 0; pack < 8; ++pack) {
                for (int i = 0; i < 32; ++i) { scratch[i] = 0xA5; }
                scratch[3 * pack + 0] = static_cast<std::uint8_t>(tv & 0xFFu);
                scratch[3 * pack + 1] = static_cast<std::uint8_t>((tv >> 8) & 0xFFu);
                scratch[3 * pack + 2] = static_cast<std::uint8_t>((tv >> 16) & 0xFFu);
                for (int w = 0; w < 4; ++w) {
                    const int lane = (pack << 2) | w;
                    const auto gotp =
                        Q3PrmtDecodeAtom::decode_pair_host(scratch, 0x3C00u, 0, lane);
#if defined(__CUDACC__)
                    const unsigned hx = __bfloat16_as_ushort(gotp.x);
                    const unsigned hy = __bfloat16_as_ushort(gotp.y);
#else
                    const unsigned hx = gotp.x;
                    const unsigned hy = gotp.y;
#endif
                    const int i0 = pack * 8 + 2 * w, i1 = i0 + 1;
                    const float r0 = q3_decode_one(scratch, i0, 1.0f);
                    const float r1 = q3_decode_one(scratch, i1, 1.0f);
                    unsigned ex, ey;
#if defined(__CUDACC__)
                    ex = __bfloat16_as_ushort(__float2bfloat16_rn(r0));
                    ey = __bfloat16_as_ushort(__float2bfloat16_rn(r1));
#else
                    const auto to_bf16 = [](float f) {
                        std::uint32_t bits;
                        std::memcpy(&bits, &f, 4);
                        bits += 0x7FFFu + ((bits >> 16) & 1u);
                        return static_cast<std::uint16_t>(bits >> 16);
                    };
                    ex = to_bf16(r0);
                    ey = to_bf16(r1);
#endif
                    if (hx != ex || hy != ey) {
                        if (red == 0) {
                            first_tv = tv; first_pack = pack; first_lane = lane;
                            first_got = (hx != ex) ? hx : hy;
                            first_want = (hx != ex) ? ex : ey;
                        }
                        ++red;
                    }
                }
            }
        }
        std::printf("CELL-D: CPU exhaustive 2^24 x 8 packs x 4 lanes x 2 weights: red=%lld "
                    "first{tv=%#x pack=%d lane=%d got=%#06x want=%#06x}\n",
                    red, first_tv, first_pack, first_lane, first_got, first_want);
        if (red != 0) { return 1; }
        std::printf("CELL-D GREEN: host twin == q3_decode_one over the full domain\n");
        std::fflush(stdout);
    }

    {
        std::uint8_t scratch[32];
        for (int i = 0; i < 32; ++i) { scratch[i] = 0xA5; }
        scratch[0] = 0x1;
        scratch[1] = 0x2;
        scratch[2] = 0x3;
        const auto gotp = Q3PrmtDecodeAtom::decode_pair_host(scratch, 0x3C00u, 0, 0);
#if defined(__CUDACC__)
        const unsigned gotx = __bfloat16_as_ushort(gotp.x);
#else
        const unsigned gotx = gotp.x;
#endif
        const float wrong = -q3_decode_one(scratch, 0, 1.0f);
        unsigned want, wg;
#if defined(__CUDACC__)
        want = __bfloat16_as_ushort(__float2bfloat16_rn(q3_decode_one(scratch, 0, 1.0f)));
        wg = __bfloat16_as_ushort(__float2bfloat16_rn(wrong));
#else
        const auto to_bf16 = [](float f) {
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            return static_cast<std::uint16_t>(bits >> 16);
        };
        want = to_bf16(q3_decode_one(scratch, 0, 1.0f));
        wg = to_bf16(wrong);
#endif
        const bool canary_ok = (gotx == want) && (wg != want);
        std::printf("CELL-E: canary got=%#06x want=%#06x wrong-map=%#06x -> %s\n", gotx, want,
                    wg, canary_ok ? "GREEN (cells can fail; twin exact)" : "RED");
        if (!canary_ok) { return 1; }
    }

    unsigned int red = 0;
    cudaMemcpyFromSymbol(&red, g_red, 4);
    std::printf("%s bench_q3_prmt_cells (device red total=%u)\n", red == 0 ? "ALL GREEN" : "NUMERICS RED",
                red);
    return red == 0 ? 0 : 1;
}
