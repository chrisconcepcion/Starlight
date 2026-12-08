#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>
#include "core/device.h"
#include "starlight/ops/kvarn_workspace.h"
#include "starlight/ops/gqa_attention.h"

using namespace starlight;
using namespace starlight::ops;

namespace {
constexpr int kD = 256, kG = 64, kKVHeads = 2, kPages = 4, kNLayer = 1, kLayer = 0, kBATCH = 2;
constexpr int kTokens = 150;
constexpr int kWidth = 4;

std::uint64_t g_s = 0x2545F4914F6CDD1Dull;
std::uint32_t lcg() {
    g_s = g_s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(g_s >> 40);
}

struct Pool {
    DeviceBuffer k_codes, v_codes, scales, bt;
    PagedKVBatchLayerView view;
    explicit Pool(int lanes)
        : k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages * lanes),
          v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages * lanes),
          scales(static_cast<std::size_t>(kNLayer) * kKVHeads * kPages * lanes * kKvarnScalesPerTile * 2),
          bt(static_cast<std::size_t>(kPages) * lanes * 4) {
        k_codes.fill(0);
        v_codes.fill(0);
        scales.fill(0);
        std::vector<std::int32_t> t(static_cast<std::size_t>(kPages) * lanes);
        for (int b = 0; b < lanes; ++b)
            for (int p = 0; p < kPages; ++p) t[static_cast<std::size_t>(b) * kPages + p] = b * kPages + p;
        bt.copy_from_host(t.data(), t.size() * 4);
        view.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages * lanes});
        view.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages * lanes});
        view.kvarn_scale_pages = Tensor(scales.p, DType::FP16, {kNLayer, kKVHeads, kPages * lanes, kKvarnScalesPerTile});
        view.block_tables      = Tensor(bt.p, DType::I32, {kPages, lanes});
        view.head_dim          = kD;
        view.num_kv_heads      = kKVHeads;
        view.dtype             = DType::KVARN_K4V2;
        view.quant_group       = 64;
        view.kvarn_layer       = kLayer;
    }
};

std::vector<unsigned char> bytes_of(const DeviceBuffer& b, std::size_t n) {
    std::vector<unsigned char> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), b.p, n, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<unsigned char> tile_bytes(const Tensor& t) {
    std::vector<unsigned char> h(static_cast<std::size_t>(t.numel()) * 2u);
    CUDA_CHECK(cudaMemcpy(h.data(), t.data, h.size(), cudaMemcpyDeviceToHost));
    return h;
}

bool run_arm(int cols, int append_width, KvarnSequenceWorkspace* ws, Pool& pool,
             const std::vector<std::vector<__nv_bfloat16>>& kvs, const std::vector<std::vector<__nv_bfloat16>>& vvs,
             std::string& error) {
    try {
        for (int t = 0; t < kTokens; ++t) {
            std::vector<__nv_bfloat16> kb(static_cast<std::size_t>(kD) * kKVHeads * cols * kBATCH), vb(kb.size());
            std::vector<std::int32_t> pos(static_cast<std::size_t>(cols) * kBATCH), hpos(pos.size());
            for (int b = 0; b < kBATCH; ++b) {
                for (int c = 0; c < cols; ++c) {
                    for (int d = 0; d < kD * kKVHeads; ++d) {
                        const std::size_t o = (static_cast<std::size_t>(b) * cols + c) * kD * kKVHeads + d;
                        kb[o] = kvs[b][static_cast<std::size_t>(t) * kD * kKVHeads + d];
                        vb[o] = vvs[b][static_cast<std::size_t>(t) * kD * kKVHeads + d];
                    }
                    pos[static_cast<std::size_t>(b) * cols + c] = t;
                    hpos[static_cast<std::size_t>(b) * cols + c] = t;
                }
            }
            DeviceBuffer dk(kb.size() * 2), dv(vb.size() * 2), dp(pos.size() * 4);
            dk.copy_from_host(kb.data(), kb.size() * 2);
            dv.copy_from_host(vb.data(), vb.size() * 2);
            dp.copy_from_host(pos.data(), pos.size() * 4);
            gqa_kv_append_kvarn_batched(Tensor(dk.p, DType::BF16, {kD, kKVHeads, cols, kBATCH}),
                                        Tensor(dv.p, DType::BF16, {kD, kKVHeads, cols, kBATCH}),
                                        Tensor(dp.p, DType::I32, {cols, kBATCH}), ws, kBATCH, pool.view, kLayer, nullptr, 0,
                                        hpos.data(), nullptr, append_width);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

struct State {
    int committed[kBATCH], tail[kBATCH];
    std::vector<unsigned char> k_tile[kBATCH], v_tile[kBATCH], k_codes, v_codes, scales;
};

State snapshot(KvarnSequenceWorkspace* ws, Pool& pool) {
    State s;
    for (int b = 0; b < kBATCH; ++b) {
        s.committed[b] = ws[b].text[kLayer].committed_pages;
        s.tail[b]      = ws[b].text[kLayer].tail_count;
        s.k_tile[b]    = tile_bytes(ws[b].text[kLayer].k_tile);
        s.v_tile[b]    = tile_bytes(ws[b].text[kLayer].v_tile);
    }
    s.k_codes = bytes_of(pool.k_codes, static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages * kBATCH);
    s.v_codes = bytes_of(pool.v_codes, static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages * kBATCH);
    s.scales  = bytes_of(pool.scales, static_cast<std::size_t>(kNLayer) * kKVHeads * kPages * kBATCH * kKvarnScalesPerTile * 2);
    return s;
}

bool same(const State& a, const State& b) {
    for (int l = 0; l < kBATCH; ++l) {
        if (a.committed[l] != b.committed[l] || a.tail[l] != b.tail[l] || a.k_tile[l] != b.k_tile[l] || a.v_tile[l] != b.v_tile[l]) return false;
    }
    return a.k_codes == b.k_codes && a.v_codes == b.v_codes && a.scales == b.scales;
}

int run() {
    std::vector<std::vector<__nv_bfloat16>> kvs(kBATCH), vvs(kBATCH);
    for (int b = 0; b < kBATCH; ++b) {
        kvs[b].resize(static_cast<std::size_t>(kD) * kKVHeads * kTokens);
        vvs[b].resize(kvs[b].size());
        for (auto& x : kvs[b]) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
        for (auto& x : vvs[b]) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
    }
    auto arm = [&](int cols, int append_width, State* out, std::string* error) {
        Pool pool(kBATCH);
        WorkspaceArena arena(16ULL * 1024 * 1024);
        KvarnSequenceWorkspace ws[kBATCH];
        kvarn_bind_batched_workspace(ws, arena, kNLayer, kKVHeads, kBATCH, false);
        std::string e;
        const bool ok = run_arm(cols, append_width, ws, pool, kvs, vvs, e);
        if (error) *error = e;
        if (ok && out) *out = snapshot(ws, pool);
        return ok;
    };
    State ref, narrow, wide;
    std::string e1, e2, e3;
    const bool ok_ref = arm(1, 0, &ref, &e1);
    const bool ok_narrow = arm(kWidth, 1, &narrow, &e2);
    const bool ok_wide = arm(kWidth, 0, &wide, &e3);
    int fails = 0;
    if (!ok_ref) { std::printf("FAIL: the reference append threw: %s\n", e1.c_str()); ++fails; }
    if (!ok_narrow) { std::printf("FAIL: the append of %d identical columns with append_width=1 threw: %s\n", kWidth, e2.c_str()); ++fails; }
    if (ok_ref && ok_narrow && !same(ref, narrow)) { std::printf("FAIL: %d identical columns with append_width=1 leave another state than one column\n", kWidth); ++fails; }
    if (ok_wide && ok_ref && same(ref, wide)) { std::printf("FAIL: append_width=0 (all columns) left the state of one column: the test does not tell the parameter\n"); ++fails; }
    std::printf("  reference: committed %d/%d tail %d/%d; narrow: committed %d/%d tail %d/%d; wide arm %s\n", ref.committed[0], ref.committed[1], ref.tail[0], ref.tail[1],
                narrow.committed[0], narrow.committed[1], narrow.tail[0], narrow.tail[1], ok_wide ? "ran" : ("refused: " + e3).c_str());
    if (ref.tail[0] != kTokens % kG || ref.committed[0] != kTokens / kG) { std::printf("FAIL: the reference is not %d tokens (committed %d tail %d)\n", kTokens, ref.committed[0], ref.tail[0]); ++fails; }
    std::printf(fails == 0 ? "kvarn_append_width PASS\n" : "kvarn_append_width FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
}

int main() { return run(); }
