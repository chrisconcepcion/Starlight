#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"

#include <cuda_bf16.h>
namespace starlight::ops {
inline constexpr int kKvarnAttnD = 256;
inline constexpr int kKvarnAttnG = 64;
inline constexpr int kKvarnAttnThreads = 256;
inline constexpr int kKvarnKCodeBytes = 256 * 32;
inline constexpr int kKvarnVCodeBytes = 64 * 64;
inline constexpr int kKvarnQBlockGroup = 16;
struct KvarnAttnShared {
    float X[kKvarnAttnD * kKvarnAttnG];
    float scores[kKvarnAttnG];
    float warp_s[8];
    float tile_max;
    float tile_sum;
};
struct KvarnDecodeShared {
    std::uint8_t k_codes[8192];
    std::uint8_t v_codes[4096];
    float X[16384];
    float s_col_k[256]; float zp_k[256]; float s_col_v[256];
    float s_row_k[64]; float zp_v[64]; float s_row_v[64];
    float q_rot[8][256]; float prob[8][64]; float c_bias[8];
    float warp_s[8]; float tile_max; float tile_sum;
};
__global__ void gqa_attention_kvarn_kernel(const __nv_bfloat16*, const std::int32_t*, float,
    const std::uint8_t*, const std::uint8_t*, const float*, const std::int32_t*,
    const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, int, int,
    int, int, int, int);
__global__ void gqa_attention_kvarn_decode_shared_kernel(const __nv_bfloat16*, const std::int32_t*,
    float, const std::uint8_t*, const std::uint8_t*, const float*, const std::int32_t*,
    const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, int, int,
    int, int, int, int);
}


#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <tuple>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;

namespace {
constexpr int kD = kKvarnAttnD;
constexpr int kG = kKvarnAttnG;
constexpr int kQHeads = 12, kKVHeads = 2, kLayer = 0;

#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){printf("CUDA err %s\n",cudaGetErrorString(e)); exit(1);} } while(0)
}

int main() {
    std::mt19937 rng(7);
    const int pages = 1, tail_count = 0;
    const int keys = pages * kG + tail_count;

    DeviceBuffer k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * pages);
    DeviceBuffer v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * pages);
    DeviceBuffer scales(static_cast<std::size_t>(1152) * kKVHeads * pages * sizeof(float));
    DeviceBuffer table(pages * sizeof(std::int32_t));
    DeviceBuffer q(kD * kQHeads * 2);
    DeviceBuffer pos(sizeof(std::int32_t));
    DeviceBuffer tail_k(static_cast<std::size_t>(kG) * kD * kKVHeads * 2);
    DeviceBuffer tail_v(static_cast<std::size_t>(kG) * kD * kKVHeads * 2);
    DeviceBuffer out_a(kD * kQHeads * 2), out_b(kD * kQHeads * 2);

    std::vector<std::uint8_t> kb(k_codes.bytes), vb(v_codes.bytes);
    for (auto& b : kb) b = static_cast<std::uint8_t>(rng());
    for (auto& b : vb) b = static_cast<std::uint8_t>(rng());
    k_codes.copy_from_host(kb.data(), kb.size());
    v_codes.copy_from_host(vb.data(), vb.size());
    std::vector<float> s(scales.bytes / sizeof(float));
    for (auto& f : s) f = 0.25f + static_cast<float>(rng() % 1000u) / 500.0f;
    scales.copy_from_host(s.data(), scales.bytes);
    std::vector<std::int32_t> tb(pages);
    for (int i = 0; i < pages; ++i) tb[i] = i;
    table.copy_from_host(tb.data(), tb.size() * 4);
    std::vector<__nv_bfloat16> qb(kD * kQHeads);
    for (auto& b : qb) b = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
    q.copy_from_host(qb.data(), qb.size() * 2);
    std::int32_t pz = keys - 1;
    pos.copy_from_host(&pz, 4);
    std::vector<__nv_bfloat16> tk(tail_k.bytes / 2), tv(tail_v.bytes / 2);
    for (std::size_t i = 0; i < tk.size(); ++i) {
        tk[i] = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
        tv[i] = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
    }
    tail_k.copy_from_host(tk.data(), tail_k.bytes);
    tail_v.copy_from_host(tv.data(), tail_v.bytes);

    Tensor kv0(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, pages});
    Tensor kv1(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, pages});
    Tensor kv2(scales.p, DType::FP32, {1, kKVHeads, pages, 1152});
    Tensor kv3(table.p, DType::I32, {pages});
    PagedKVLayerView view;
    view.k_pages = kv0; view.v_pages = kv1; view.kvarn_scale_pages = kv2; view.block_table = kv3;
    view.head_dim = kD; view.num_kv_heads = kKVHeads; view.dtype = DType::KVARN_K4V2;
    view.quant_group = kG; view.kvarn_layer = kLayer;

    Tensor tq(q.p, DType::BF16, {kD, kQHeads, 1});
    Tensor tp(pos.p, DType::I32, {1});
    GqaKvarnTail tail;
    tail.k_tile = tail_k.p; tail.v_tile = tail_v.p;
    tail.tail_count = tail_count; tail.packed_pages = pages;
    WorkspaceArena work(64ULL * 1024 * 1024);
    Tensor oa(out_a.p, DType::BF16, {kD, kQHeads, 1});
    Tensor ob(out_b.p, DType::BF16, {kD, kQHeads, 1});
    GqaExecutionEnvelope env{static_cast<std::uint32_t>(keys), static_cast<std::uint32_t>(keys)};

    const float scale = 1.0f / 16.0f;
    constexpr int kThreads = kKvarnAttnThreads;
    const int smem_legacy = static_cast<int>(sizeof(KvarnAttnShared));
    const int smem_shared = static_cast<int>(sizeof(KvarnDecodeShared));
    std::printf("sizes: KvarnAttnShared=%zu KvarnDecodeShared=%zu\n", sizeof(KvarnAttnShared), sizeof(KvarnDecodeShared));
    cudaFuncSetAttribute(gqa_attention_kvarn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_legacy);
    cudaFuncSetAttribute(gqa_attention_kvarn_decode_shared_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_shared);
    

    auto args = [&](const __nv_bfloat16* o) {
        return std::make_tuple(
            static_cast<const __nv_bfloat16*>(tq.data), static_cast<const std::int32_t*>(tp.data),
            scale, static_cast<const std::uint8_t*>(view.k_pages.data),
            static_cast<const std::uint8_t*>(view.v_pages.data),
            static_cast<const float*>(view.kvarn_scale_pages.data),
            static_cast<const std::int32_t*>(view.block_table.data),
            static_cast<const __nv_bfloat16*>(tail.k_tile),
            static_cast<const __nv_bfloat16*>(tail.v_tile), const_cast<__nv_bfloat16*>(o),
            kQHeads, kKVHeads, 1, pages, tail.tail_count, kLayer, 1, kKVHeads, pages, pages);
    };

    {
        auto t = args(reinterpret_cast<__nv_bfloat16*>(out_a.p));
        gqa_attention_kvarn_kernel<<<dim3(kQHeads, 1), kThreads, smem_legacy>>>(
            std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t), std::get<4>(t),
            std::get<5>(t), std::get<6>(t), std::get<7>(t), std::get<8>(t), std::get<9>(t),
            std::get<10>(t), std::get<11>(t), std::get<12>(t), std::get<13>(t), std::get<14>(t),
            std::get<15>(t), std::get<16>(t), std::get<17>(t), std::get<18>(t), std::get<19>(t));
        { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { std::printf("launch failed: %s\n", cudaGetErrorString(e)); return 1; } }
    }
    {
        auto t = args(reinterpret_cast<__nv_bfloat16*>(out_b.p));
        gqa_attention_kvarn_decode_shared_kernel<<<dim3(kKVHeads, 1), kThreads, smem_shared>>>(
            std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t), std::get<4>(t),
            std::get<5>(t), std::get<6>(t), std::get<7>(t), std::get<8>(t), std::get<9>(t),
            std::get<10>(t), std::get<11>(t), std::get<12>(t), std::get<13>(t), std::get<14>(t),
            std::get<15>(t), std::get<16>(t), std::get<17>(t), std::get<18>(t), std::get<19>(t));
        { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { std::printf("launch failed: %s\n", cudaGetErrorString(e)); return 1; } }
    }
    CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> ha(kD * kQHeads), hb(kD * kQHeads), hc1(kD * kQHeads);
    out_a.copy_to_host(ha.data(), ha.size() * 2);
    out_b.copy_to_host(hb.data(), hb.size() * 2);
    int mismatches = 0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < ha.size(); ++i) {
        if (ha[i] != hb[i]) {
            ++mismatches;
            const double df = std::abs(__bfloat162float(ha[i]) - __bfloat162float(hb[i]));
            if (df > max_abs) max_abs = df;
        }
    }
    std::printf("mismatches=%d / %zu  max_abs_diff=%g\n", mismatches, ha.size(), max_abs);

    {
        DeviceBuffer oc3(kD * kQHeads * 2), oc4(kD * kQHeads * 2), oc5(kD * kQHeads * 2);
        Tensor t3(oc3.p, DType::BF16, {kD, kQHeads, 1});
        Tensor t4(oc4.p, DType::BF16, {kD, kQHeads, 1});
        Tensor t5(oc5.p, DType::BF16, {kD, kQHeads, 1});
        WorkspaceArena work2(64ULL * 1024 * 1024);
        GqaKvarnTail t2;
        GqaExecutionEnvelope env{64, 64};
        gqa_attention_cached(tq, tp, scale, view, env, work2, t3, nullptr, t2);
        cudaDeviceSynchronize();
        gqa_attention_cached(tq, tp, scale, view, env, work2, t4, nullptr, t2);
        cudaDeviceSynchronize();
        auto targs = [&](const __nv_bfloat16* o) {
            return std::make_tuple(
                static_cast<const __nv_bfloat16*>(tq.data),
                static_cast<const std::int32_t*>(tp.data), scale,
                static_cast<const std::uint8_t*>(view.k_pages.data),
                static_cast<const std::uint8_t*>(view.v_pages.data),
                static_cast<const float*>(view.kvarn_scale_pages.data),
                static_cast<const std::int32_t*>(view.block_table.data),
                static_cast<const __nv_bfloat16*>(tail.k_tile),
                static_cast<const __nv_bfloat16*>(tail.v_tile),
                const_cast<__nv_bfloat16*>(o),
                kQHeads, kKVHeads, 1, pages, tail_count, kLayer, 1, kKVHeads, pages, pages);
        };
        const int smem_l = static_cast<int>(sizeof(KvarnAttnShared));
        auto tt = targs(reinterpret_cast<__nv_bfloat16*>(oc5.p));
        gqa_attention_kvarn_kernel<<<dim3(kQHeads,1), kThreads, smem_l>>>(
            std::get<0>(tt), std::get<1>(tt), std::get<2>(tt), std::get<3>(tt), std::get<4>(tt),
            std::get<5>(tt), std::get<6>(tt), std::get<7>(tt), std::get<8>(tt), std::get<9>(tt),
            std::get<10>(tt), std::get<11>(tt), std::get<12>(tt), std::get<13>(tt),
            std::get<14>(tt), std::get<15>(tt), std::get<16>(tt), std::get<17>(tt),
            std::get<18>(tt), std::get<19>(tt));
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> h3(kD*kQHeads), h4(kD*kQHeads), h5(kD*kQHeads);
        oc3.copy_to_host(h3.data(), h3.size()*2);
        oc4.copy_to_host(h4.data(), h4.size()*2);
        oc5.copy_to_host(h5.data(), h5.size()*2);
        int det=0, vsl=0; double mad=0;
        for (std::size_t i=0;i<h3.size();++i){
            if(h3[i]!=h4[i]) ++det;
            if(h3[i]!=h5[i]){++vsl; mad=std::max(mad,(double)std::abs(__bfloat162float(h3[i])-__bfloat162float(h5[i])));}
        }
        std::printf("unit-shape: det_mismatch=%d vs_legacy=%d max_abs=%g\n", det, vsl, mad);
        std::printf("sample h3[0..3]=%g %g %g %g | h5[0..3]=%g %g %g %g\n",
            __bfloat162float(h3[0]),__bfloat162float(h3[1]),__bfloat162float(h3[2]),__bfloat162float(h3[3]),
            __bfloat162float(h5[0]),__bfloat162float(h5[1]),__bfloat162float(h5[2]),__bfloat162float(h5[3]));
    }
    return mismatches == 0 ? 0 : 1;
}
