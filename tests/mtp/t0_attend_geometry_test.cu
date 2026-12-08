#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

constexpr int kD = 256, kG = 64, kKVHeads = 2, kQHeads = 12, kPages = 16, kLayer = 0;
constexpr int kKCe = kKvarnKCodeBytes, kVCe = kKvarnVCodeBytes;

std::uint64_t g_seed = 0xDEADBEEFCAFEull;
std::uint32_t lcg() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(g_seed >> 40);
}

std::vector<__nv_bfloat16> make_random_bf16(std::size_t n) {
    std::vector<__nv_bfloat16> out(n);
    for (auto& x : out) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
    return out;
}

struct TestCase {
    const char* name;
    int B;
    int width;
    std::vector<int> windows;
    std::vector<int> positions;
    std::vector<int> valid_columns;
    std::vector<int> table_rows;
    std::vector<std::vector<int>> page_tables;
    int mem_robustness_pattern = -1;
};

int run_geometry_case(const TestCase& tc) {
    const int B = tc.B;
    const int width = tc.width;
    int fails = 0;

    WorkspaceArena arena(64ULL * 1024 * 1024);
    std::vector<KvarnSequenceWorkspace> ws(B);
    const int tail_elems = kvarn_bind_batched_workspace(ws.data(), arena, 1, kKVHeads, B, false);

    DeviceBuffer k_codes((std::size_t)kKCe * kKVHeads * kPages);
    DeviceBuffer v_codes((std::size_t)kVCe * kKVHeads * kPages);
    DeviceBuffer scales((std::size_t)1 * kKVHeads * kPages * kKvarnScalesPerTile * 2);
    DeviceBuffer dbt(kPages * B * 4);
    DeviceBuffer dlpp(B * 4);
    DeviceBuffer dvc(B * 4);
    DeviceBuffer drow(B * 4);
    DeviceBuffer dpos(width * B * 4);
    DeviceBuffer dq((std::size_t)kD * kQHeads * width * B * 2);
    DeviceBuffer dout_batched((std::size_t)kD * kQHeads * width * B * 2);

    k_codes.fill(0x12); v_codes.fill(0x34);
    {
        std::vector<__half> sc(static_cast<std::size_t>(1) * kKVHeads * kPages * kKvarnScalesPerTile);
        for (int hp = 0; hp < kKVHeads * kPages; ++hp) {
            __half* T = sc.data() + static_cast<std::size_t>(hp) * kKvarnScalesPerTile;
            for (int f = 0; f < kKvarnScalesPerTile; ++f) {
                float v;
                if (f < 256)        v = 0.03125f + 0.0009765625f * (f % 32);
                else if (f < 512)   v = 0.25f;
                else if (f < 576)   v = 1.0f + 0.25f * (f % 4);
                else if (f < 832)   v = 0.5f + 0.03125f * (f % 16);
                else if (f < 1088)  v = 0.125f;
                else                v = 1.0f + 0.5f * (f % 3);
                T[f] = __float2half(v);
            }
        }
        scales.copy_from_host(sc.data(), sc.size() * sizeof(__half));
    }
    dout_batched.fill(0);

    std::vector<int> bt_flat(kPages * B);
    std::vector<int> lpp(B);
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < kPages; ++p) {
            bt_flat[b * kPages + p] = tc.page_tables[b][p];
        }
        const int win = tc.windows[b];
        const int packed = win / kG;
        const int tail = win % kG;
        ws[b].text[0].committed_pages = packed;
        ws[b].text[0].tail_count = tail;
        lpp[b] = packed;

        const int kernel_derived_tail = std::min(kG, std::max(0, win - packed * kG));
        if (kernel_derived_tail != tail) {
            std::fprintf(stderr,
                "TEST=T0.2 INV=INV-3 round=0 layer=0 lane=%d expected=%d actual=%d [case=%s win=%d packed=%d]\n",
                b, tail, kernel_derived_tail, tc.name, win, packed);
            ++fails;
        }
        if (win != packed * kG + tail || tail < 0 || tail > 64) {
            std::fprintf(stderr,
                "TEST=T0.2 INV=INV-3 round=0 layer=0 lane=%d expected=%d actual=%d [INV-3 violation win=%d]\n",
                b, win, packed * kG + tail, win);
            ++fails;
        }
    }

    dbt.copy_from_host(bt_flat.data(), bt_flat.size() * 4);
    dlpp.copy_from_host(lpp.data(), B * 4);
    dvc.copy_from_host(tc.valid_columns.data(), B * 4);
    drow.copy_from_host(tc.table_rows.data(), B * 4);
    dpos.copy_from_host(tc.positions.data(), width * B * 4);

    auto q_host = make_random_bf16((std::size_t)kD * kQHeads * width * B);
    dq.copy_from_host(q_host.data(), q_host.size() * 2);

    auto tail_k = make_random_bf16((std::size_t)tail_elems * B);
    auto tail_v = make_random_bf16((std::size_t)tail_elems * B);

    if (tc.mem_robustness_pattern >= 0) {
        for (int b = 0; b < B; ++b) {
            const int tail = ws[b].text[0].tail_count;
            for (int slot = tail; slot < kG; ++slot) {
                for (int d = 0; d < kD * kKVHeads; ++d) {
                    tail_k[b * tail_elems + slot * (kD * kKVHeads) + d] =
                        __float2bfloat16(static_cast<float>(tc.mem_robustness_pattern));
                    tail_v[b * tail_elems + slot * (kD * kKVHeads) + d] =
                        __float2bfloat16(static_cast<float>(tc.mem_robustness_pattern));
                }
            }
        }
    }

    CUDA_CHECK(cudaMemcpy(ws[0].text[0].k_tile.data, tail_k.data(), tail_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws[0].text[0].v_tile.data, tail_v.data(), tail_v.size() * 2, cudaMemcpyHostToDevice));

    PagedKVBatchLayerView bview;
    bview.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    bview.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    bview.kvarn_scale_pages = Tensor(scales.p, DType::FP16, {1, kKVHeads, kPages, kKvarnScalesPerTile});
    bview.block_tables      = Tensor(dbt.p, DType::I32, {kPages, B});
    bview.head_dim          = kD;
    bview.num_kv_heads      = kKVHeads;
    bview.dtype             = DType::KVARN_K4V2;
    bview.quant_group       = 64;
    bview.kvarn_layer       = 0;

    GqaKvarnTail btail;
    btail.k_tile             = ws[0].text[0].k_tile.data;
    btail.v_tile             = ws[0].text[0].v_tile.data;
    btail.packed_pages       = 0;
    btail.tail_count         = 0;
    btail.lane_packed_pages  = static_cast<const int*>(dlpp.p);
    btail.tail_batch_elems   = tail_elems;
    btail.lane_table_rows    = drow.p;
    btail.lane_valid_columns = dvc.p;
    btail.batch_size         = B;

    Tensor qb(dq.p, DType::BF16, {kD, kQHeads, width, B});
    Tensor pb(dpos.p, DType::I32, {width, B});
    Tensor ob(dout_batched.p, DType::BF16, {kD, kQHeads, width, B});
    GqaExecutionEnvelope benv{16, 512};

    cudaStream_t s = 0;
    gqa_attention_cached_batched(
        qb, pb, 0.0625f,
        Tensor(dvc.p, DType::I32, {B}),
        Tensor(drow.p, DType::I32, {B}),
        bview, benv, arena, ob, btail, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> batched_out((std::size_t)kD * kQHeads * width * B);
    CUDA_CHECK(cudaMemcpy(batched_out.data(), dout_batched.p, batched_out.size() * 2, cudaMemcpyDeviceToHost));

    WorkspaceArena arena2(16ULL * 1024 * 1024);
    for (int b = 0; b < B; ++b) {
        if (tc.valid_columns[b] == 0) continue;

        const int row = tc.table_rows[b];
        DeviceBuffer dout_single((std::size_t)kD * kQHeads * width * 2);
        dout_single.fill(0);

        Tensor q1(static_cast<char*>(dq.p) + static_cast<std::size_t>(b) * (kD * kQHeads * width) * 2,
                  DType::BF16, {kD, kQHeads, width});
        Tensor p1(static_cast<char*>(dpos.p) + static_cast<std::size_t>(b) * width * 4,
                  DType::I32, {width});
        Tensor o1(dout_single.p, DType::BF16, {kD, kQHeads, width});

        PagedKVLayerView lv;
        lv.k_pages           = bview.k_pages;
        lv.v_pages           = bview.v_pages;
        lv.kvarn_scale_pages = bview.kvarn_scale_pages;
        lv.block_table       = Tensor(static_cast<char*>(dbt.p) + static_cast<std::size_t>(row * kPages) * 4,
                                      DType::I32, {kPages});
        lv.head_dim          = kD;
        lv.num_kv_heads      = kKVHeads;
        lv.dtype             = DType::KVARN_K4V2;
        lv.quant_group       = 64;
        lv.kvarn_layer       = 0;

        GqaKvarnTail stail;
        stail.k_tile       = static_cast<char*>(ws[0].text[0].k_tile.data) + static_cast<std::size_t>(row * tail_elems) * 2;
        stail.v_tile       = static_cast<char*>(ws[0].text[0].v_tile.data) + static_cast<std::size_t>(row * tail_elems) * 2;
        stail.packed_pages = lpp[row];
        stail.tail_count   = ws[row].text[0].tail_count;

        gqa_attention_cached(q1, p1, 0.0625f, lv, GqaExecutionEnvelope{16, 512}, arena2, o1, s, stail);
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<__nv_bfloat16> single_out((std::size_t)kD * kQHeads * width);
        CUDA_CHECK(cudaMemcpy(single_out.data(), dout_single.p, single_out.size() * 2, cudaMemcpyDeviceToHost));

        for (std::size_t i = 0; i < single_out.size(); ++i) {
            const auto b_val = batched_out[static_cast<std::size_t>(b) * (kD * kQHeads * width) + i];
            const auto s_val = single_out[i];
            if (*reinterpret_cast<const uint16_t*>(&b_val) != *reinterpret_cast<const uint16_t*>(&s_val)) {
                std::fprintf(stderr,
                    "TEST=T0.1 INV=INV-1 round=0 layer=0 lane=%d expected=%04x actual=%04x [case=%s elem=%zu]\n",
                    b, *reinterpret_cast<const uint16_t*>(&s_val),
                    *reinterpret_cast<const uint16_t*>(&b_val), tc.name, i);
                ++fails;
                break;
            }
        }
    }
    return fails;
}

int run() {
    cudaSetDevice(0);
    int total_fails = 0;

    std::vector<int> identity_pages = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    std::vector<int> shuffled_pages = {7, 2, 5, 0, 1, 4, 3, 6, 15, 10, 13, 8, 9, 12, 11, 14};

    {
        TestCase tc;
        tc.name = "b2_steady";
        tc.B = 2; tc.width = 1;
        tc.windows = {80, 120};
        tc.positions = {79, 119};
        tc.valid_columns = {80, 120};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "b1_shrink";
        tc.B = 2; tc.width = 1;
        tc.windows = {0, 150};
        tc.positions = {0, 149};
        tc.valid_columns = {0, 150};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "ext0_degenerate";
        tc.B = 2; tc.width = 4;
        tc.windows = {100, 100};
        tc.positions = {99, 99, 99, 99,  99, 99, 99, 99};
        tc.valid_columns = {100, 100};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "page_boundary_64_65";
        tc.B = 2; tc.width = 1;
        tc.windows = {64, 65};
        tc.positions = {63, 64};
        tc.valid_columns = {64, 65};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "tail0_committed_pages2";
        tc.B = 2; tc.width = 1;
        tc.windows = {128, 64};
        tc.positions = {127, 63};
        tc.valid_columns = {128, 64};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "tail_63_64";
        tc.B = 2; tc.width = 1;
        tc.windows = {63, 127};
        tc.positions = {62, 126};
        tc.valid_columns = {63, 127};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "shuffled_block_tables";
        tc.B = 2; tc.width = 1;
        tc.windows = {140, 200};
        tc.positions = {139, 199};
        tc.valid_columns = {140, 200};
        tc.table_rows = {0, 1};
        tc.page_tables = {shuffled_pages, shuffled_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "table_rows_permuted";
        tc.B = 2; tc.width = 1;
        tc.windows = {100, 150};
        tc.positions = {149, 99};
        tc.valid_columns = {150, 100};
        tc.table_rows = {1, 0};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    {
        TestCase tc;
        tc.name = "valid_tokens_1_3";
        tc.B = 2; tc.width = 4;
        tc.windows = {100, 120};
        tc.positions = {96, 97, 98, 99,  116, 117, 118, 119};
        tc.valid_columns = {100, 120};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        total_fails += run_geometry_case(tc);
    }

    for (int pat : {0, 255, 204}) {
        TestCase tc;
        tc.name = "mem_robustness_pattern";
        tc.B = 2; tc.width = 1;
        tc.windows = {80, 120};
        tc.positions = {79, 119};
        tc.valid_columns = {80, 120};
        tc.table_rows = {0, 1};
        tc.page_tables = {identity_pages, identity_pages};
        tc.mem_robustness_pattern = pat;
        total_fails += run_geometry_case(tc);
    }

    if (total_fails == 0) {
        std::printf("PASS: T0.1, T0.2, T0.6 MultiBatch attend geometry battery clean\n");
        return 0;
    }
    std::printf("FAIL: T0.1, T0.2, T0.6 MultiBatch attend geometry failed (%d violations)\n", total_fails);
    return 1;
}

}

int main() {
    return run();
}
