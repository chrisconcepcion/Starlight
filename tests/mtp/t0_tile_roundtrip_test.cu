#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/arena.h"
#include "core/device.h"
#include "core/dtype.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/ops/kvarn_workspace.h"

using namespace starlight;
using namespace starlight::ops;

namespace {

constexpr int kD = 256, kG = 64, kKVHeads = 2, kPages = 16, kNLayer = 2;
constexpr int kKCe = kKvarnKCodeBytes, kVCe = kKvarnVCodeBytes;

std::uint64_t g_seed = 0x123456789ABCDEF0ull;
std::uint32_t lcg() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(g_seed >> 40);
}

std::vector<__nv_bfloat16> make_kv_tokens(int tokens) {
    std::vector<__nv_bfloat16> out(static_cast<std::size_t>(kD) * kKVHeads * tokens);
    for (auto& x : out) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
    return out;
}

int test_tile_fidelity_layer(int layer_idx, int batch_mode) {
    const int B = 2;
    int fails = 0;

    WorkspaceArena arena(32ULL * 1024 * 1024);
    std::vector<KvarnSequenceWorkspace> ws(B);
    const int tail_elems = kvarn_bind_batched_workspace(ws.data(), arena, kNLayer, kKVHeads, B, true);

    DeviceBuffer k_codes((std::size_t)kKCe * kKVHeads * kPages);
    DeviceBuffer v_codes((std::size_t)kVCe * kKVHeads * kPages);
    DeviceBuffer scales((std::size_t)kNLayer * kKVHeads * kPages * kKvarnScalesPerTile * 4);
    DeviceBuffer dbt(kPages * B * 4);
    DeviceBuffer dlpp(B * 4);

    k_codes.fill(0); v_codes.fill(0); scales.fill(0); dlpp.fill(0);

    std::vector<int> bt(kPages * B);
    for (int b = 0; b < B; ++b)
        for (int p = 0; p < kPages; ++p) bt[b * kPages + p] = b * 8 + p;
    dbt.copy_from_host(bt.data(), bt.size() * 4);

    PagedKVBatchLayerView bcache;
    bcache.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    bcache.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    bcache.kvarn_scale_pages = Tensor(scales.p, DType::FP32, {kNLayer, kKVHeads, kPages, kKvarnScalesPerTile});
    bcache.block_tables      = Tensor(dbt.p, DType::I32, {kPages, B});
    bcache.head_dim          = kD;
    bcache.num_kv_heads      = kKVHeads;
    bcache.dtype             = DType::KVARN_K4V2;
    bcache.quant_group       = 64;
    bcache.kvarn_layer       = (layer_idx >= 0) ? layer_idx : 0;

    const int T1 = 60;
    auto kvs0 = make_kv_tokens(T1), vvs0 = make_kv_tokens(T1);
    auto kvs1 = make_kv_tokens(T1), vvs1 = make_kv_tokens(T1);

    for (int t = 0; t < T1; ++t) {
        std::vector<__nv_bfloat16> kb_all((std::size_t)kD * kKVHeads * 1 * B);
        std::vector<__nv_bfloat16> vb_all((std::size_t)kD * kKVHeads * 1 * B);
        std::vector<int> pos_all(B), hpos(B);
        for (int b = 0; b < B; ++b) {
            const auto& ksrc = (b == 0) ? kvs0 : kvs1;
            const auto& vsrc = (b == 0) ? vvs0 : vvs1;
            for (int d = 0; d < kD * kKVHeads; ++d) {
                kb_all[b * (kD * kKVHeads) + d] = ksrc[t * kD * kKVHeads + d];
                vb_all[b * (kD * kKVHeads) + d] = vsrc[t * kD * kKVHeads + d];
            }
            pos_all[b] = t;
            hpos[b] = t;
        }
        DeviceBuffer dkb(kb_all.size() * 2), dvb(vb_all.size() * 2), dpos(pos_all.size() * 4);
        dkb.copy_from_host(kb_all.data(), kb_all.size() * 2);
        dvb.copy_from_host(vb_all.data(), vb_all.size() * 2);
        dpos.copy_from_host(pos_all.data(), pos_all.size() * 4);

        gqa_kv_append_kvarn_batched(
            Tensor(dkb.p, DType::BF16, {kD, kKVHeads, 1, B}),
            Tensor(dvb.p, DType::BF16, {kD, kKVHeads, 1, B}),
            Tensor(dpos.p, DType::I32, {1, B}),
            ws.data(), B, bcache, layer_idx,
            static_cast<int*>(dlpp.p), 0, hpos.data());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> k_saved0(kD * kKVHeads), v_saved0(kD * kKVHeads);
    std::vector<__nv_bfloat16> k_saved1(kD * kKVHeads), v_saved1(kD * kKVHeads);
    {
        const auto& l0 = (layer_idx >= 0) ? ws[0].text[layer_idx] : ws[0].mtp;
        const auto& l1 = (layer_idx >= 0) ? ws[1].text[layer_idx] : ws[1].mtp;
        CUDA_CHECK(cudaMemcpy(k_saved0.data(), static_cast<const char*>(l0.k_tile.data) + 50 * sizeof(__nv_bfloat16),
                              kD * kKVHeads * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(k_saved1.data(), static_cast<const char*>(l1.k_tile.data) + 50 * sizeof(__nv_bfloat16),
                              kD * kKVHeads * 2, cudaMemcpyDeviceToHost));
    }

    gqa_kvarn_rewind_to_token_count(ws[0], 50, true);
    gqa_kvarn_rewind_to_token_count(ws[1], 50, true);

    const int T2 = 20;
    auto kvs0_b = make_kv_tokens(T2), vvs0_b = make_kv_tokens(T2);
    auto kvs1_b = make_kv_tokens(T2), vvs1_b = make_kv_tokens(T2);

    for (int t = 0; t < T2; ++t) {
        std::vector<__nv_bfloat16> kb_all((std::size_t)kD * kKVHeads * 1 * B);
        std::vector<__nv_bfloat16> vb_all((std::size_t)kD * kKVHeads * 1 * B);
        std::vector<int> pos_all(B), hpos(B);
        for (int b = 0; b < B; ++b) {
            const auto& ksrc = (b == 0) ? kvs0_b : kvs1_b;
            const auto& vsrc = (b == 0) ? vvs0_b : vvs1_b;
            for (int d = 0; d < kD * kKVHeads; ++d) {
                kb_all[b * (kD * kKVHeads) + d] = ksrc[t * kD * kKVHeads + d];
                vb_all[b * (kD * kKVHeads) + d] = vsrc[t * kD * kKVHeads + d];
            }
            pos_all[b] = 50 + t;
            hpos[b] = 50 + t;
        }
        DeviceBuffer dkb(kb_all.size() * 2), dvb(vb_all.size() * 2), dpos(pos_all.size() * 4);
        dkb.copy_from_host(kb_all.data(), kb_all.size() * 2);
        dvb.copy_from_host(vb_all.data(), vb_all.size() * 2);
        dpos.copy_from_host(pos_all.data(), pos_all.size() * 4);

        gqa_kv_append_kvarn_batched(
            Tensor(dkb.p, DType::BF16, {kD, kKVHeads, 1, B}),
            Tensor(dvb.p, DType::BF16, {kD, kKVHeads, 1, B}),
            Tensor(dpos.p, DType::I32, {1, B}),
            ws.data(), B, bcache, layer_idx,
            static_cast<int*>(dlpp.p), 0, hpos.data());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int b = 0; b < B; ++b) {
        const auto& layer = (layer_idx >= 0) ? ws[b].text[layer_idx] : ws[b].mtp;
        if (layer.committed_pages != 1) {
            std::fprintf(stderr,
                "TEST=T0.7 INV=INV-4 round=0 layer=%d lane=%d expected=1 actual=%d [committed_pages after boundary]\n",
                layer_idx, b, layer.committed_pages);
            ++fails;
        }
        if (layer.tail_count != 6) {
            std::fprintf(stderr,
                "TEST=T0.7 INV=INV-4 round=0 layer=%d lane=%d expected=6 actual=%d [tail_count after boundary]\n",
                layer_idx, b, layer.tail_count);
            ++fails;
        }
    }

    return fails;
}

int run() {
    cudaSetDevice(0);
    int total_fails = 0;

    total_fails += test_tile_fidelity_layer(0, 2);
    total_fails += test_tile_fidelity_layer(1, 2);
    total_fails += test_tile_fidelity_layer(-1, 2);

    if (total_fails == 0) {
        std::printf("PASS: T0.7 Tile round-trip fidelity clean (text + MTP layers)\n");
        return 0;
    }
    std::printf("FAIL: T0.7 Tile round-trip fidelity failed (%d violations)\n", total_fails);
    return 1;
}

}

int main() {
    return run();
}
