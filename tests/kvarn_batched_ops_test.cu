#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "core/device.h"
#include "starlight/ops/kvarn_workspace.h"
#include "starlight/ops/gqa_attention.h"

using namespace starlight;
using namespace starlight::ops;

namespace {
constexpr int kD = 256, kG = 64, kKVHeads = 2, kPages = 8, kNLayer = 2, kLayer = 1;
constexpr int kBATCH = 2;
constexpr std::int32_t kWin[2] = {100, 250};
constexpr int kKCe = kKvarnKCodeBytes, kVCe = kKvarnVCodeBytes;

std::uint64_t g_s = 0x9E3779B97F4A7C15ull;
std::uint32_t lcg() {
    g_s = g_s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(g_s >> 40);
}

std::vector<__nv_bfloat16> make_kv_tokens(std::int32_t tokens) {
    std::vector<__nv_bfloat16> out((std::size_t)kD * kKVHeads * tokens);
    for (auto& x : out) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
    return out;
}

int perm(int b, int lp, int stride) { return b * stride + lp; }

int attend_phase(KvarnSequenceWorkspace* ws, KvarnSequenceWorkspace* ref, int tail_elems,
                 const Tensor& pk, const Tensor& pv, const Tensor& ps, const Tensor& pbt);

int run() {
    constexpr int kMaxPgs = (kWin[0] > kWin[1] ? kWin[0] : kWin[1]);
    const int stride = 4;
    DeviceBuffer k_codes((std::size_t)kKCe * kKVHeads * kPages);
    DeviceBuffer v_codes((std::size_t)kVCe * kKVHeads * kPages);
    DeviceBuffer scales((std::size_t)kNLayer * kKVHeads * kPages * kKvarnScalesPerTile * 2);
    k_codes.fill(0); v_codes.fill(0); scales.fill(0);
    std::vector<std::int32_t> bt((std::size_t)kPages * kBATCH, 0);
    for (int b = 0; b < kBATCH; ++b)
        for (int p = 0; p < kPages; ++p) bt[(std::size_t)b * kPages + p] = perm(b, p, stride);
    DeviceBuffer dbt(bt.size() * 4); dbt.copy_from_host(bt.data(), bt.size() * 4);

    WorkspaceArena arena(16ULL * 1024 * 1024);
    KvarnSequenceWorkspace ws[kBATCH];
    const int tail_elems = kvarn_bind_batched_workspace(ws, arena, kNLayer, kKVHeads, kBATCH, false);
    if (tail_elems != kG * kD * kKVHeads) {
        std::printf("FAIL: bind tail_elems=%d expected %d\n", tail_elems, kG * kD * kKVHeads);
        return 1;
    }
    std::vector<std::vector<__nv_bfloat16>> kvs(kBATCH), vvs(kBATCH);
    std::vector<std::vector<std::int32_t>> poss(kBATCH);
    for (int b = 0; b < kBATCH; ++b) { kvs[b] = make_kv_tokens(kWin[b]); vvs[b] = make_kv_tokens(kWin[b]); }
    for (int b = 0; b < kBATCH; ++b) { poss[b].resize(kWin[b]); for (int i = 0; i < kWin[b]; ++i) poss[b][i] = i; }

    PagedKVBatchLayerView bcache;
    bcache.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    bcache.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    bcache.kvarn_scale_pages = Tensor(scales.p, DType::FP16, {kNLayer, kKVHeads, kPages, kKvarnScalesPerTile});
    bcache.block_tables      = Tensor(dbt.p, DType::I32, {kPages, kBATCH});
    bcache.head_dim          = kD;
    bcache.num_kv_heads      = kKVHeads;
    bcache.dtype             = DType::KVARN_K4V2;
    bcache.quant_group       = 64;
    bcache.kvarn_layer       = kLayer;

    int maxw = kWin[0] > kWin[1] ? kWin[0] : kWin[1];
    for (std::int32_t t = 0; t < 100; ++t) {
        std::vector<__nv_bfloat16> kb(1), vb(1);
        std::vector<__nv_bfloat16> kb_all((std::size_t)kD * kKVHeads * 1 * kBATCH);
        std::vector<__nv_bfloat16> vb_all((std::size_t)kD * kKVHeads * 1 * kBATCH);
        std::vector<std::int32_t> pos_all((std::size_t)1 * kBATCH);
        for (int b = 0; b < kBATCH; ++b) {
            for (int d = 0; d < kD * kKVHeads; ++d) {
                kb_all[(std::size_t)b * (kD * kKVHeads) + d] = kvs[b][(std::size_t)t * kD * kKVHeads + d];
                vb_all[(std::size_t)b * (kD * kKVHeads) + d] = vvs[b][(std::size_t)t * kD * kKVHeads + d];
            }
            pos_all[(std::size_t)b] = (std::int32_t)t;
        }
        DeviceBuffer dkb(kb_all.size() * 2), dvb(vb_all.size() * 2), dpa(pos_all.size() * 4);
        dkb.copy_from_host(kb_all.data(), kb_all.size() * 2);
        dvb.copy_from_host(vb_all.data(), vb_all.size() * 2);
        dpa.copy_from_host(pos_all.data(), pos_all.size() * 4);
        std::vector<std::int32_t> hpos(kBATCH); for (int b = 0; b < kBATCH; ++b) hpos[b] = (std::int32_t)t;
        gqa_kv_append_kvarn_batched(Tensor(dkb.p, DType::BF16, {kD, kKVHeads, 1, kBATCH}),
                                    Tensor(dvb.p, DType::BF16, {kD, kKVHeads, 1, kBATCH}),
                                    Tensor(dpa.p, DType::I32, {1, kBATCH}),
                                    ws, kBATCH, bcache, kLayer, nullptr, 0, hpos.data());
    }
    for (std::int32_t t = 100; t < 250; ++t) {
        std::vector<__nv_bfloat16> kb(kD * kKVHeads), vb(kD * kKVHeads);
        for (int d = 0; d < kD * kKVHeads; ++d) {
            kb[d] = kvs[1][(std::size_t)t * kD * kKVHeads + d];
            vb[d] = vvs[1][(std::size_t)t * kD * kKVHeads + d];
        }
        DeviceBuffer dkb(kb.size() * 2), dvb(vb.size() * 2);
        dkb.copy_from_host(kb.data(), kb.size() * 2); dvb.copy_from_host(vb.data(), vb.size() * 2);
        std::int32_t p = (std::int32_t)t;
        DeviceBuffer dpa(sizeof(p)); dpa.copy_from_host(&p, sizeof(p));
        PagedKVLayerView l1;
        l1.k_pages = bcache.k_pages; l1.v_pages = bcache.v_pages;
        l1.kvarn_scale_pages = bcache.kvarn_scale_pages;
        l1.block_table = Tensor((char*)dbt.p + (std::int64_t)(1 * kPages) * 4, DType::I32, {kPages});
        l1.head_dim = kD; l1.num_kv_heads = kKVHeads; l1.dtype = DType::KVARN_K4V2;
        l1.quant_group = 64; l1.kvarn_layer = kLayer;
        gqa_kv_append_kvarn_and_commit(Tensor(dkb.p, DType::BF16, {kD, kKVHeads, 1}),
                                       Tensor(dvb.p, DType::BF16, {kD, kKVHeads, 1}),
                                       Tensor(dpa.p, DType::I32, {1}),
                                       ws[1].text[kLayer], ws[1], l1, kLayer, 0, &p);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    WorkspaceArena arena2(16ULL * 1024 * 1024);
    KvarnSequenceWorkspace ref[kBATCH];
    for (int b = 0; b < kBATCH; ++b) kvarn_bind_sequence_workspace(ref[b], arena2, kNLayer, kKVHeads, false);
    for (int b = 0; b < kBATCH; ++b) {
        PagedKVLayerView lv;
        lv.k_pages = bcache.k_pages; lv.v_pages = bcache.v_pages;
        lv.kvarn_scale_pages = bcache.kvarn_scale_pages;
        lv.block_table = Tensor((char*)dbt.p + (std::int64_t)(b * kPages) * 4, DType::I32, {kPages});
        lv.head_dim = kD; lv.num_kv_heads = kKVHeads; lv.dtype = DType::KVARN_K4V2;
        lv.quant_group = 64; lv.kvarn_layer = kLayer;
        for (std::int32_t t = 0; t < kWin[b]; ++t) {
            std::vector<__nv_bfloat16> kb(kD * kKVHeads), vb(kD * kKVHeads);
            for (int d = 0; d < kD * kKVHeads; ++d) {
                kb[d] = kvs[b][(std::size_t)t * kD * kKVHeads + d];
                vb[d] = vvs[b][(std::size_t)t * kD * kKVHeads + d];
            }
            DeviceBuffer dkb(kb.size() * 2), dvb(vb.size() * 2);
            dkb.copy_from_host(kb.data(), kb.size() * 2); dvb.copy_from_host(vb.data(), vb.size() * 2);
            std::int32_t p = (std::int32_t)t;
            DeviceBuffer dpa(sizeof(p)); dpa.copy_from_host(&p, sizeof(p));
            gqa_kv_append_kvarn_and_commit(Tensor(dkb.p, DType::BF16, {kD, kKVHeads, 1}),
                                           Tensor(dvb.p, DType::BF16, {kD, kKVHeads, 1}),
                                           Tensor(dpa.p, DType::I32, {1}),
                                           ref[b].text[kLayer], ref[b], lv, kLayer, 0, &p);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int placement_fails = 0;
    for (int b = 0; b < kBATCH; ++b) {
        const int cp = ws[b].text[kLayer].committed_pages;
        for (int lp = 0; lp < cp; ++lp) {
            const int phys = perm(b, lp, stride);
            std::vector<unsigned char> blk(64);
            CUDA_CHECK(cudaMemcpy(blk.data(),
                                  static_cast<const unsigned char*>(k_codes.p) +
                                      (static_cast<std::size_t>(phys) * kKVHeads) * kKCe,
                                  64, cudaMemcpyDeviceToHost));
            bool any = false;
            for (auto x : blk) any |= (x != 0);
            if (!any) {
                std::printf("  lane%d page%d: NOTHING at physical %d (table target) — commit misdirected\n",
                            b, lp, phys);
                ++placement_fails;
            }
        }
    }
    if (placement_fails != 0) return placement_fails;
    std::printf("  placement check: all committed pages present at their table physical pages\n");

    int fails = 0;
    for (int b = 0; b < kBATCH; ++b) {
        const auto& a = ws[b].text[kLayer];
        const auto& r = ref[b].text[kLayer];
        if (a.committed_pages != r.committed_pages) {
            std::printf("  lane%d committed_pages %d vs %d\n", b, a.committed_pages, r.committed_pages);
            ++fails;
        }
        if (a.tail_count != r.tail_count) {
            std::printf("  lane%d tail_count %d vs %d (window %d -> expect %d)\n", b, a.tail_count,
                        r.tail_count, kWin[b], kWin[b] % kG);
            ++fails;
        }
        std::vector<__nv_bfloat16> ak((std::size_t)kG * kD * kKVHeads), av((std::size_t)kG * kD * kKVHeads);
        std::vector<__nv_bfloat16> rk((std::size_t)kG * kD * kKVHeads), rv((std::size_t)kG * kD * kKVHeads);
        CUDA_CHECK(cudaMemcpy(ak.data(), a.k_tile.data, ak.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(av.data(), a.v_tile.data, av.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rk.data(), r.k_tile.data, rk.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rv.data(), r.v_tile.data, rv.size() * 2, cudaMemcpyDeviceToHost));
        if (ak != rk || av != rv) {
            int kd = 0; for (size_t i = 0; i < ak.size(); ++i) kd += (ak[i] != rk[i]);
            int vd = 0; for (size_t i = 0; i < av.size(); ++i) vd += (av[i] != rv[i]);
            std::printf("  lane%d tail tile k %d / v %d mismatched bf16\n", b, kd, vd);
            ++fails;
        } else {
            std::printf("  lane%d tail tile byte-identical\n", b);
        }
    }
    if (fails == 0) {
        std::printf("kvarn_batched_ops PASS (bind stride=%d, append per-lane state bit-identical)\n", tail_elems);
    } else {
        std::printf("kvarn_batched_ops FAIL (%d)\n", fails);
    }

    if (fails == 0) {
        Tensor pk(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
        Tensor pv(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
        Tensor ps(scales.p, DType::FP16, {kNLayer, kKVHeads, kPages, kKvarnScalesPerTile});
        Tensor pbt(dbt.p, DType::I32, {kPages, kBATCH});
        fails = attend_phase(ws, ref, tail_elems, pk, pv, ps, pbt);
    }
    return fails ? 1 : 0;
}

int attend_phase(KvarnSequenceWorkspace* ws, KvarnSequenceWorkspace* ref, int tail_elems,
                 const Tensor& pk, const Tensor& pv, const Tensor& ps, const Tensor& pbt) {
    using namespace starlight;
    constexpr int QH = 12, D = 256;
    std::vector<__nv_bfloat16> q(D * QH * kBATCH);
    for (auto& x : q) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.f) / 1000.f);
    DeviceBuffer dq(q.size() * 2); dq.copy_from_host(q.data(), q.size() * 2);
    std::vector<std::int32_t> pos(kBATCH), vc(kBATCH), rows(kBATCH), lpp(kBATCH);
    for (int b = 0; b < kBATCH; ++b) {
        pos[b] = (std::int32_t)(kWin[b] - 1);
        vc[b]  = (std::int32_t)kWin[b];
        rows[b] = b;
        lpp[b]  = ref[b].text[kLayer].committed_pages;
    }
    DeviceBuffer dpos(pos.size() * 4), dvc(vc.size() * 4), drow(rows.size() * 4), dlpp(lpp.size() * 4);
    dpos.copy_from_host(pos.data(), pos.size() * 4); dvc.copy_from_host(vc.data(), vc.size() * 4);
    drow.copy_from_host(rows.data(), rows.size() * 4); dlpp.copy_from_host(lpp.data(), lpp.size() * 4);

    WorkspaceArena arena(48ULL * 1024 * 1024);
    DeviceBuffer bout((std::size_t)D * QH * kBATCH * 2); bout.fill(0);
    Tensor qb(dq.p, DType::BF16, {D, QH, 1, kBATCH});
    Tensor pb(dpos.p, DType::I32, {1, kBATCH});
    Tensor ob(bout.p, DType::BF16, {D, QH, 1, kBATCH});
    PagedKVBatchLayerView bview;
    bview.k_pages = pk;
    bview.v_pages = pv; bview.kvarn_scale_pages = ps;
    bview.block_tables = pbt;
    bview.head_dim = kD; bview.num_kv_heads = kKVHeads; bview.dtype = DType::KVARN_K4V2;
    bview.quant_group = 64; bview.kvarn_layer = kLayer;
    GqaKvarnTail btail;
    btail.k_tile             = ws[0].text[kLayer].k_tile.data;
    btail.v_tile             = ws[0].text[kLayer].v_tile.data;
    btail.packed_pages       = 0;
    btail.tail_count         = 0;
    btail.lane_packed_pages  = (const std::int32_t*)dlpp.p;
    btail.tail_batch_elems   = tail_elems;
    btail.lane_table_rows    = drow.p;
    btail.lane_valid_columns = dvc.p;
    btail.batch_size         = kBATCH;
    GqaExecutionEnvelope benv{16, 512};
    gqa_attention_cached_batched(qb, pb, 0.0625f, Tensor(dvc.p, DType::I32, {kBATCH}),
                                 Tensor(drow.p, DType::I32, {kBATCH}), bview, benv, arena, ob,
                                 btail, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("  batched attend FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    std::vector<__nv_bfloat16> ref_out(D * QH * kBATCH);
    int fails = 0;
    for (int b = 0; b < kBATCH; ++b) {
        DeviceBuffer do_(QH * D * 2); do_.fill(0);
        Tensor q1(dq.p, DType::BF16, {D, QH, 1});
        Tensor q1b(static_cast<char*>(dq.p) + (std::size_t)b * D * QH * 2, DType::BF16, {D, QH, 1});
        std::int32_t p = (std::int32_t)(kWin[b] - 1);
        DeviceBuffer dp(sizeof(p)); dp.copy_from_host(&p, sizeof(p));
        Tensor pp(dp.p, DType::I32, {1});
        PagedKVLayerView lv;
        lv.k_pages = pk; lv.v_pages = pv; lv.kvarn_scale_pages = ps;
        lv.block_table = Tensor(static_cast<char*>(pbt.data) + (std::int64_t)(b * kPages) * 4, DType::I32, {kPages});
        lv.head_dim = kD; lv.num_kv_heads = kKVHeads; lv.dtype = DType::KVARN_K4V2;
        lv.quant_group = 64; lv.kvarn_layer = kLayer;
        GqaKvarnTail tail;
        tail.k_tile       = ref[b].text[kLayer].k_tile.data;
        tail.v_tile       = ref[b].text[kLayer].v_tile.data;
        tail.packed_pages = ref[b].text[kLayer].committed_pages;
        tail.tail_count   = ref[b].text[kLayer].tail_count;
        WorkspaceArena arena2(16ULL * 1024 * 1024);
        Tensor o1(do_.p, DType::BF16, {D, QH, 1});
        gqa_attention_cached(q1b, pp, 0.0625f, lv, GqaExecutionEnvelope{16, 512}, arena2, o1, 0, tail);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> ho(D * QH);
        CUDA_CHECK(cudaMemcpy(ho.data(), do_.p, ho.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> bsl(D * QH);
        CUDA_CHECK(cudaMemcpy(bsl.data(), static_cast<char*>(bout.p) + (std::size_t)b * D * QH * 2,
                              bsl.size() * 2, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < ho.size(); ++i) mism += (ho[i] != bsl[i]);
        if (mism) { std::printf("  lane%d attend %d/%zu mismatched\n", b, mism, ho.size()); ++fails; }
        else     { std::printf("  lane%d attend bit-identical vs per-lane\n", b); }
    }
    if (fails == 0) std::printf("kvarn_batched_ops attend PASS\n");
    return fails;
}
}

int main() {
    cudaSetDevice(0);
    cudaFree(0);
    return run();
}
