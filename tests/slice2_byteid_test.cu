#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "ops/kernel/gqa_decode_slice2_kernel.cuh"

using namespace starlight::ops;
using namespace starlight::test;
using G = Gqa27Geometry;
using CacheIn = GqaCachedInput;

template <int TokenTile, int WarpsPerCta>
int run_byte_identity() {
    constexpr int D = kGqaHeadDim;
    constexpr int KVHeads = G::KVHeads, QHeads = G::QHeads;
    const int tokens = 1;
    const int splits = 1;
    cudaStream_t s = nullptr;

    std::vector<__nv_bfloat16> q(QHeads * tokens * D, __float2bfloat16(0.01f));
    std::vector<__nv_bfloat16> cache_k(KVHeads * 64 * D, __float2bfloat16(0.02f));
    std::vector<__nv_bfloat16> cache_v(KVHeads * 64 * D, __float2bfloat16(0.03f));
    std::vector<std::int32_t> pos(tokens, 0);
    std::vector<std::int32_t> block_table(64, 0);
    const int logical_capacity = 64 * 64;

    GuardedDeviceBuffer dq(q.size() * sizeof(__nv_bfloat16)),
        dck(cache_k.size() * sizeof(__nv_bfloat16)),
        dcv(cache_v.size() * sizeof(__nv_bfloat16)), dp(pos.size() * sizeof(std::int32_t)),
        dbt(block_table.size() * sizeof(std::int32_t));
    dq.copy_from_host(q.data(), q.size() * sizeof(__nv_bfloat16));
    dck.copy_from_host(cache_k.data(), cache_k.size() * sizeof(__nv_bfloat16));
    dcv.copy_from_host(cache_v.data(), cache_v.size() * sizeof(__nv_bfloat16));
    dp.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
    dbt.copy_from_host(block_table.data(), block_table.size() * sizeof(std::int32_t));

    CacheIn input{};

    const std::size_t acc_n = static_cast<std::size_t>(QHeads) * tokens * splits * D;
    const std::size_t stat_n = static_cast<std::size_t>(QHeads) * tokens * splits;
    std::vector<__nv_bfloat16> acc_ship(acc_n, __float2bfloat16(0.0f)),
        acc_slice(acc_n, __float2bfloat16(0.0f));
    std::vector<float> m_ship(stat_n, 0.0f), m_slice(stat_n, 0.0f), l_ship(stat_n, 0.0f),
        l_slice(stat_n, 0.0f);

    constexpr int kBlock = 32 * WarpsPerCta;
    const dim3 grid(KVHeads, splits, 1);

    gqa_attention_small_t_tc_partial_bf16_kernel<G, TokenTile, WarpsPerCta, false, false, CacheIn>
        <<<grid, kBlock, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(dq.data()), input,
                                 reinterpret_cast<const std::int32_t*>(dp.data()),
                                 reinterpret_cast<__nv_bfloat16*>(dck.data()),
                                 reinterpret_cast<__nv_bfloat16*>(dcv.data()),
                                 reinterpret_cast<const std::int32_t*>(dbt.data()), static_cast<const std::int32_t*>(nullptr),
                                 static_cast<const std::int32_t*>(nullptr),
                                 static_cast<std::int32_t>(block_table.size()), tokens, tokens, 0, logical_capacity,
                                 1.0f, acc_ship.data(), m_ship.data(), l_ship.data());
    gqa_decode_slice2_kernel<G, TokenTile, WarpsPerCta, false, false, CacheIn>
        <<<grid, kBlock, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(dq.data()), input,
                                 reinterpret_cast<const std::int32_t*>(dp.data()),
                                 reinterpret_cast<__nv_bfloat16*>(dck.data()),
                                 reinterpret_cast<__nv_bfloat16*>(dcv.data()),
                                 reinterpret_cast<const std::int32_t*>(dbt.data()), static_cast<const std::int32_t*>(nullptr),
                                 static_cast<const std::int32_t*>(nullptr),
                                 static_cast<std::int32_t>(block_table.size()), tokens, tokens, 0, logical_capacity,
                                 1.0f, acc_slice.data(), m_slice.data(), l_slice.data());
    cudaDeviceSynchronize();

    int bad = 0;
    if (memcmp(acc_ship.data(), acc_slice.data(), acc_n * sizeof(__nv_bfloat16)) != 0) ++bad;
    if (memcmp(m_ship.data(), m_slice.data(), stat_n * sizeof(float)) != 0) ++bad;
    if (memcmp(l_ship.data(), l_slice.data(), stat_n * sizeof(float)) != 0) ++bad;
    if (bad == 0)
        std::printf("[slice2] Gqa27 TokenTile=%d Warps=%d: BYTE-IDENTICAL (partials acc/m/l all match)\n",
                    TokenTile, WarpsPerCta);
    else
        std::printf("[slice2] Gqa27 TokenTile=%d Warps=%d: DIFF %d/3 partials\n", TokenTile, WarpsPerCta, bad);
    return bad;
}

int main() {
    int fail = 0;
    fail += run_byte_identity<1, 1>();
    fail += run_byte_identity<2, 1>();
    fail += run_byte_identity<2, 2>();
    std::printf("starlight_slice2_byteid_test: %s\n", fail == 0 ? "PASS (byte-identical)" : "FAIL");
    return fail;
}
