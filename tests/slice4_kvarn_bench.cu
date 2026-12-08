#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdlib>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "core/arena.h"
#include "core/device.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_decode_slice4_kvarn.cuh"
#include "kvarn_decode_cpu_ref.h"

using namespace starlight::ops;
using G = Gqa27TpGeometry;

namespace {

constexpr int D        = kKvarnAttnD;
constexpr int PageKeys = kKvarnAttnG;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int KCodeBytes = kKvarnKCodeBytes;
constexpr int VCodeBytes = kKvarnVCodeBytes;
constexpr int ScaleFloats = 1152;
constexpr int Warmup   = 10;
constexpr int Reps     = 50;

int default_splits(int window) {
    int target = 480 / G::DecodeSplitScale;
    if (window <= 4096)       target = 64 / G::DecodeSplitScale;
    else if (window <= 8198)  target = 128 / G::DecodeSplitScale;
    else if (window <= 16390) target = 256 / G::DecodeSplitScale;
    int splits = (window + target - 1) / target;
    splits = std::max(splits, 4 * G::DecodeSplitScale);
    return std::min(splits, G::DecodeSplits);
}

std::uint64_t g_s = 0x9E3779B97F4A7C15ull;
std::uint32_t lcg() {
    g_s = g_s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(g_s >> 40);
}

struct Data {
    int num_pages = 0;
    int capacity   = 0;
    std::vector<std::uint8_t> kc, vc;
    std::vector<float> sc;
    std::vector<__half> sc_h;
    std::vector<std::int32_t> bt;
    std::vector<__nv_bfloat16> q;
    std::vector<std::int32_t> pos, trows;
    starlight::DeviceBuffer dkc, dvc, dsc, dbt, dq, dpos, dtrows;
    starlight::DeviceBuffer dac, dm, dl;
};

void make_data(Data& d, int context, bool shuffle_table) {
    constexpr std::int32_t kMaxTokens = 4;
    d.num_pages = context / PageKeys;
    d.capacity  = d.num_pages * PageKeys;
    const std::size_t nk = static_cast<std::size_t>(d.num_pages) * KVHeads * KCodeBytes;
    const std::size_t nv = static_cast<std::size_t>(d.num_pages) * KVHeads * VCodeBytes;
    const std::size_t ns = static_cast<std::size_t>(d.num_pages) * KVHeads * ScaleFloats;
    d.kc.resize(nk);
    d.vc.resize(nv);
    for (auto& x : d.kc) x = static_cast<std::uint8_t>(lcg());
    for (auto& x : d.vc) x = static_cast<std::uint8_t>(lcg());
    d.sc.resize(ns);
    for (auto& x : d.sc) x = 0.5f + static_cast<float>(lcg() % 1000) / 1000.0f;
    d.bt.resize(d.num_pages);
    std::iota(d.bt.begin(), d.bt.end(), 0);
    if (shuffle_table) {
        std::mt19937 rng(12345);
        std::shuffle(d.bt.begin(), d.bt.end(), rng);
    }
    d.q.resize(static_cast<std::size_t>(QHeads) * kMaxTokens * D);
    for (auto& x : d.q) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
    d.pos.assign(kMaxTokens, d.capacity - 1);
    d.trows.assign(1, 0);

    auto upload = [](starlight::DeviceBuffer& db, const void* src, std::size_t bytes) {
        db = starlight::DeviceBuffer(bytes);
        db.copy_from_host(src, bytes);
    };
    upload(d.dkc, d.kc.data(), nk);
    upload(d.dvc, d.vc.data(), nv);
    d.sc_h.resize(ns);
    for (std::size_t i = 0; i < d.sc_h.size(); ++i) d.sc_h[i] = __float2half(d.sc[i]);
    upload(d.dsc, d.sc_h.data(), ns * sizeof(__half));
    upload(d.dbt, d.bt.data(), d.bt.size() * sizeof(std::int32_t));
    upload(d.dq, d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    upload(d.dpos, d.pos.data(), d.pos.size() * sizeof(std::int32_t));
    upload(d.dtrows, d.trows.data(), d.trows.size() * sizeof(std::int32_t));

    const int splits = G::DecodeSplits;
    d.dac = starlight::DeviceBuffer(static_cast<std::size_t>(D) * QHeads * kMaxTokens * splits * 2);
    d.dm  = starlight::DeviceBuffer(static_cast<std::size_t>(QHeads) * kMaxTokens * splits * 4);
    d.dl  = starlight::DeviceBuffer(static_cast<std::size_t>(QHeads) * kMaxTokens * splits * 4);
}

template <int TokenTile, int Wc, int Skip = 0>
float bench_one(Data& d, int splits) {
    auto* fn = (gqa_decode_slice4_kvarn_kernel<G, TokenTile, Wc, false, false, Skip>);
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kKvarnStageSmemBytes);
    auto launch = [&] {
        gqa_decode_slice4_kvarn_kernel<G, TokenTile, Wc, false, false, Skip>
            <<<dim3(KVHeads, splits, 1), Wc * 32, kKvarnStageSmemBytes>>>(
                static_cast<const __nv_bfloat16*>(d.dq.p),
                static_cast<const std::int32_t*>(d.dpos.p),
                static_cast<const std::uint8_t*>(d.dkc.p),
                static_cast<const std::uint8_t*>(d.dvc.p),
                static_cast<const float*>(d.dsc.p),
                static_cast<std::int32_t>(ScaleFloats),
                d.num_pages,
                static_cast<const std::int32_t*>(d.dbt.p),
                nullptr, static_cast<const std::int32_t*>(d.dtrows.p), 1,
                TokenTile,
                d.capacity,
                0,
                d.capacity,
                0.088f,
                nullptr, nullptr,
                d.num_pages,
                0,
                nullptr, nullptr, 0,
                static_cast<__nv_bfloat16*>(d.dac.p), static_cast<float*>(d.dm.p),
                static_cast<float*>(d.dl.p));
    };
    for (int i = 0; i < Warmup; ++i) launch();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < Reps; ++i) launch();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("  FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return -1.f;
    }
    return ms / Reps;
}

const double kBytesPerKey = KCodeBytes + VCodeBytes + ScaleFloats * 4.0;

float bench_skip(Data& d, int splits, int skip, int wc4 = 0, int tt4 = 0) {
#define BK(B) do { \
    if (tt4)      return bench_one<4, 4, B>(d, splits); \
    else if (wc4) return bench_one<1, 4, B>(d, splits); \
    else          return bench_one<1, 2, B>(d, splits); } while (0)
    switch (skip) {
    case 0:   BK(0);
    case 1:   BK(1);
    case 2:   BK(2);
    case 4:   BK(4);
    case 8:   BK(8);
    case 16:  BK(16);
    case 32:  BK(32);
    case 64:  BK(64);
    case 128: BK(128);
    case 255: BK(255);
    default:  return -1.f;
    }
#undef BK
}

void run_case(Data& d, const char* tag) {
    const int splits = default_splits(d.capacity);
    const double bytes = static_cast<double>(d.capacity) * kBytesPerKey * KVHeads;
    for (int t = 0; t < 2; ++t) {
        const float ms = (t == 0) ? bench_one<1, 2>(d, splits) : bench_one<4, 4>(d, splits);
        std::printf("%-14s T=%d splits=%3d : %8.3f ms  %7.1f GB/s  %6.2f ns/key\n",
                    tag, t ? 4 : 1, splits, ms, bytes / (ms * 1e6) / 1e3,
                    ms * 1e6 / (static_cast<double>(d.capacity) * KVHeads));
    }
    {
        const float w2 = bench_one<1, 2>(d, splits);
        const float w4 = bench_one<1, 4>(d, splits);
        std::printf("%-14s Wc sweep T=1: Wc2=%.3f Wc4=%.3f ms\n", tag, w2, w4);
    }
    for (int variant : {0, 1, 2}) {
    const int wc4 = variant >= 1, tt4 = variant == 2;
    const float full = bench_skip(d, splits, 0, wc4, tt4);
    const float loop_only = bench_skip(d, splits, 255, wc4, tt4);
    std::printf("%-14s attribution T=%d Wc%d: full=%.3f ms, loop-only=%.3f ms\n", tag, tt4 ? 4 : 1, wc4?4:2, full, loop_only);
    const struct { int bit; const char* name; } phases[] = {
        {1, "K-dequant"}, {2, "V-dequant"}, {4, "QK-MMA"}, {8, "softmax"},
        {16, "PV-MMA"}, {32, "code-staging"}, {64, "acc-FWHT"}, {128, "writeback"},
    };
    for (const auto& p : phases) {
        const float ms = bench_skip(d, splits, p.bit, wc4, tt4);
        std::printf("  skip %-13s: %8.3f ms  -> phase ~= %6.3f ms (%4.1f%% of full)\n",
                    p.name, ms, full - ms, 100.0 * (full - ms) / full);
    }
    }
}

template <int W>
int batch_test_impl() {
    using namespace starlight;
    constexpr int BATCH = 2;
    int win[BATCH] = {100, 250};
    int pgs[BATCH] = {1, 3};
    int tailc[BATCH] = {36, 58};
    if (tailc[0] < W || tailc[1] < W) {
        std::printf("BATCHTEST W=%d needs tail >= W (BT_SHAPE win:committed)\n", W);
        return 2;
    }
    if (const char* senv = getenv("BT_SHAPE")) {
        int w0 = atoi(senv), c0 = 1, w1 = w0, c1 = 1;
        if (const char* c = strchr(senv, ',')) {
            w1 = atoi(c + 1);
            if (const char* cc = strchr(c + 1, ':')) { c1 = atoi(cc + 1); }
        }
        if (const char* cc = strchr(senv, ':')) { c0 = atoi(cc + 1); }
        win[0] = w0; pgs[0] = c0; tailc[0] = w0 - c0 * 64;
        win[1] = w1; pgs[1] = c1; tailc[1] = w1 - c1 * 64;
    }
    const int max_pages = 8;
    Data d; make_data(d, max_pages * PageKeys, false);
    std::vector<std::int32_t> rows = {0, 4};
    std::vector<std::int32_t> bt(BATCH * max_pages, 0);
    for (int b = 0; b < BATCH; ++b)
        for (int p = 0; p < max_pages; ++p) bt[b * max_pages + p] = rows[b] + p;
    DeviceBuffer dbt2(bt.size() * 4); dbt2.copy_from_host(bt.data(), bt.size() * 4);
    std::int32_t vc[BATCH] = {win[0], win[1]}, tr[BATCH] = {0, 1}, lpp[BATCH] = {pgs[0], pgs[1]};
    std::int32_t ltc[BATCH] = {tailc[0], tailc[1]};
    DeviceBuffer dvc(sizeof(vc)), dtr(sizeof(tr)), dlpp(sizeof(lpp)), dltc(sizeof(ltc));
    dvc.copy_from_host(vc, sizeof(vc)); dtr.copy_from_host(tr, sizeof(tr));
    dlpp.copy_from_host(lpp, sizeof(lpp)); dltc.copy_from_host(ltc, sizeof(ltc));
    const int tile_elems = PageKeys * D * KVHeads;
    std::vector<__nv_bfloat16> tk((size_t)tile_elems * BATCH), tv((size_t)tile_elems * BATCH);
    for (auto& x : tk) x = __float2bfloat16(((float)(lcg() % 2001) - 1000.f) / 1000.f);
    for (auto& x : tv) x = __float2bfloat16(((float)(lcg() % 2001) - 1000.f) / 1000.f);
    DeviceBuffer dtk(tk.size() * 2), dtv(tv.size() * 2);
    dtk.copy_from_host(tk.data(), tk.size() * 2); dtv.copy_from_host(tv.data(), tv.size() * 2);
    std::vector<std::int32_t> pos((size_t)W * BATCH);
    for (int b = 0; b < BATCH; ++b) for (int t = 0; t < W; ++t) pos[b * W + t] = win[b] - W + t;
    DeviceBuffer dpos(pos.size() * 4); dpos.copy_from_host(pos.data(), pos.size() * 4);
    const int splits = default_splits(max_pages * PageKeys);
    DeviceBuffer dq2((size_t)D * QHeads * W * BATCH * 2);
    {
        std::vector<__nv_bfloat16> hq((size_t)D * QHeads * W * BATCH);
        for (auto& x : hq) x = __float2bfloat16(((float)(lcg() % 2001) - 1000.f) / 1000.f);
        dq2.copy_from_host(hq.data(), hq.size() * 2);
    }
    DeviceBuffer dac2((size_t)D * QHeads * W * BATCH * 2);
    auto fnb = (gqa_decode_slice4_kvarn_kernel<G, W, 4, true, true>);
    cudaFuncSetAttribute(fnb, cudaFuncAttributeMaxDynamicSharedMemorySize, kKvarnStageSmemBytes);
    DeviceBuffer bacc((size_t)D * QHeads * W * BATCH * splits * 2), bm((size_t)QHeads * W * BATCH * splits * 4),
                   bl((size_t)QHeads * W * BATCH * splits * 4);
    auto launch_batched = [&] {
        fnb<<<dim3(KVHeads, splits, BATCH), 4 * 32, kKvarnStageSmemBytes>>>(
            (__nv_bfloat16*)dq2.p, (std::int32_t*)dpos.p, (std::uint8_t*)d.dkc.p,
            (std::uint8_t*)d.dvc.p, (float*)d.dsc.p, ScaleFloats, max_pages,
            (std::int32_t*)dbt2.p, (std::int32_t*)dvc.p, (std::int32_t*)dtr.p, max_pages,
            W, W, 0, max_pages * PageKeys, 0.088f, (__nv_bfloat16*)dtk.p, (__nv_bfloat16*)dtv.p,
            0, 0, (std::int32_t*)dlpp.p, (std::int32_t*)dltc.p, tile_elems, (__nv_bfloat16*)bacc.p,
            (float*)bm.p, (float*)bl.p,
            (float*)nullptr, (float*)nullptr, (__nv_bfloat16*)nullptr,
            (std::uint8_t*)nullptr, (__nv_bfloat16*)nullptr, 0, false);
    };
    launch_batched();
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("batched FAIL %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    auto* fnr_b = (gqa_attention_small_t_reduce_output_kernel<G, 64, false, true, true, false>);
    fnr_b<<<dim3(QHeads, 4, W * BATCH), 256>>>((const __nv_bfloat16*)bacc.p, (const float*)bm.p,
        (const float*)bl.p, (const std::int32_t*)dpos.p, (const std::int32_t*)dvc.p, W, W, 0,
        BATCH, splits, (__nv_bfloat16*)dac2.p);
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> out_b((size_t)D * QHeads * W * BATCH);
    dac2.copy_to_host(out_b.data(), out_b.size() * 2);
    std::vector<__nv_bfloat16> out_o(out_b.size());
    for (int b = 0; b < BATCH; ++b) {
        auto* fno = (gqa_decode_slice4_kvarn_kernel<G, W, 4, false, false>);
        cudaFuncSetAttribute(fno, cudaFuncAttributeMaxDynamicSharedMemorySize, kKvarnStageSmemBytes);
        DeviceBuffer oacc((size_t)D * QHeads * W * splits * 2), om((size_t)QHeads * W * splits * 4),
                       ol((size_t)QHeads * W * splits * 4);
        std::int32_t posb[W];
        for (int t = 0; t < W; ++t) posb[t] = win[b] - W + t;
        DeviceBuffer dposb(sizeof(posb)); dposb.copy_from_host(posb, sizeof(posb));
        fno<<<dim3(KVHeads, splits, 1), 4 * 32, kKvarnStageSmemBytes>>>(
            (__nv_bfloat16*)((const __nv_bfloat16*)dq2.p + (size_t)D * QHeads * W * b),
            (std::int32_t*)dposb.p, (std::uint8_t*)d.dkc.p, (std::uint8_t*)d.dvc.p,
            (float*)d.dsc.p, ScaleFloats, max_pages, (std::int32_t*)(bt.data() + b * max_pages),
            nullptr, nullptr, 1, W, W, 0, max_pages * PageKeys, 0.088f,
            (__nv_bfloat16*)((const __nv_bfloat16*)dtk.p + (size_t)tile_elems * b),
            (__nv_bfloat16*)((const __nv_bfloat16*)dtv.p + (size_t)tile_elems * b),
            pgs[b], tailc[b], nullptr, nullptr, 0, (__nv_bfloat16*)oacc.p, (float*)om.p, (float*)ol.p,
            (float*)nullptr, (float*)nullptr, (__nv_bfloat16*)nullptr,
            (std::uint8_t*)nullptr, (__nv_bfloat16*)nullptr, 0, false);
        auto* fnr_o = (gqa_attention_small_t_reduce_output_kernel<G, 64, false, false, false, false>);
        fnr_o<<<dim3(QHeads, 4, W), 256>>>((const __nv_bfloat16*)oacc.p, (const float*)om.p,
            (const float*)ol.p, (const std::int32_t*)dposb.p, nullptr, W, W, 0, 1, splits,
            (__nv_bfloat16*)((__nv_bfloat16*)out_o.data() + (size_t)D * QHeads * W * b));
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("oracle FAIL %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    }
    int diffs = 0; double worst = 0;
    int lane_diffs[BATCH] = {0, 0};
    double lane_worst[BATCH] = {0.0, 0.0};
    const size_t lane_elems = out_b.size() / BATCH;
    for (size_t i = 0; i < out_b.size(); ++i) {
        float x = __bfloat162float(out_b[i]), y = __bfloat162float(out_o[i]);
        if (x != y) {
            ++diffs;
            const int lane = (int)(i / lane_elems);
            ++lane_diffs[lane];
            const double d = std::fabs(x - y);
            worst = worst > d ? worst : d;
            lane_worst[lane] = lane_worst[lane] > d ? lane_worst[lane] : d;
        }
    }
    std::printf("BATCHTEST W=%d batch=%d lanes (win %d/%d, tails %d/%d): %s (%d mismatched of %zu, worst %.3e)\n",
                W, BATCH, win[0], win[1], tailc[0], tailc[1], diffs ? "FAIL" : "PASS", diffs,
                out_b.size(), worst);
    for (int b = 0; b < BATCH; ++b) {
        std::printf("  BATCHTEST lane %d (win %d, packed %d, tail %d): %d mismatched of %zu, worst %.3e\n",
                    b, win[b], pgs[b], tailc[b], lane_diffs[b], lane_elems, lane_worst[b]);
    }
    return diffs ? 1 : 0;
}

int batch_test() {
    const int w = getenv("BT_WIDTH") ? atoi(getenv("BT_WIDTH")) : 1;
    switch (w) {
    case 1: return batch_test_impl<1>();
    case 2: return batch_test_impl<2>();
    case 3: return batch_test_impl<3>();
    case 4: return batch_test_impl<4>();
    case 5: return batch_test_impl<5>();
    case 6: return batch_test_impl<6>();
    default: std::printf("BATCHTEST: unsupported BT_WIDTH %d\n", w); return 2;
    }
}

}

static std::vector<unsigned char> load_file(const char* path) {
    FILE* fp = fopen(path, "rb");
    if (fp == nullptr) { std::printf("replay: missing %s\n", path); exit(2); }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    std::vector<unsigned char> buf(static_cast<std::size_t>(sz));
    if (sz > 0 && fread(buf.data(), 1, buf.size(), fp) != buf.size()) {  }
    fclose(fp);
    return buf;
}

int replay_test(const char* dir) {
    using namespace starlight;
    auto load = [&](const char* name) { return load_file((std::string(dir) + "/" + name).c_str()); };
    auto qb = load("q.bin");       auto posb = load("pos.bin");
    auto vcb = load("vc.bin");     auto rowsb = load("rows.bin");
    auto kp = load("kpage0.bin");  auto vp = load("vpage0.bin");
    auto sc = load("scales_l0.bin"); auto tkb = load("tail_k.bin");
    auto tvb = load("tail_v.bin"); auto btb = load("bt.bin");
    auto lppb = load("lpp.bin");
    struct Scalars { int stride; int phys; int cap; float scale; int layer; int tail_elems; int batch; };
    std::vector<unsigned char> scal = load("scalars.bin");
    Scalars sc_h; std::memcpy(&sc_h, scal.data(), sizeof(sc_h));
    const int stride_h = sc_h.stride, phys_h = sc_h.phys, cap_h = sc_h.cap;
    const float scale_h = sc_h.scale;
    const int tail_elems_h = sc_h.tail_elems;
    constexpr int D = 256, QH = 12, KVH = 2, B = 2, PAGES = 65, TT = 4;
    const int KC = kKvarnKCodeBytes, VC = kKvarnVCodeBytes;
    DeviceBuffer dq(qb.size()); dq.copy_from_host(qb.data(), qb.size());
    DeviceBuffer dpos(posb.size()); dpos.copy_from_host(posb.data(), posb.size());
    DeviceBuffer dvc(vcb.size()); dvc.copy_from_host(vcb.data(), vcb.size());
    DeviceBuffer drow(rowsb.size()); drow.copy_from_host(rowsb.data(), rowsb.size());
    DeviceBuffer dkp(kp.size()); dkp.copy_from_host(kp.data(), kp.size());
    DeviceBuffer dvp(vp.size()); dvp.copy_from_host(vp.data(), vp.size());
    DeviceBuffer dsc(sc.size() * 2);
    {
        const std::size_t nf = sc.size() / sizeof(float);
        std::vector<__half> sch(nf);
        const float* sf = reinterpret_cast<const float*>(sc.data());
        for (std::size_t i = 0; i < nf; ++i) sch[i] = __float2half(sf[i]);
        dsc.copy_from_host(sch.data(), sch.size() * sizeof(__half));
    }
    DeviceBuffer dtk(tkb.size()); dtk.copy_from_host(tkb.data(), tkb.size());
    DeviceBuffer dtv(tvb.size()); dtv.copy_from_host(tvb.data(), tvb.size());
    DeviceBuffer dbt(btb.size()); dbt.copy_from_host(btb.data(), btb.size());
    DeviceBuffer dlpp(lppb.size()); dlpp.copy_from_host(lppb.data(), lppb.size());
    std::vector<std::int32_t> pos_h(posb.size() / 4), vc_h(vcb.size() / 4), lpp_h(lppb.size() / 4);
    std::memcpy(pos_h.data(), posb.data(), posb.size());
    std::memcpy(vc_h.data(), vcb.data(), vcb.size());
    std::memcpy(lpp_h.data(), lppb.data(), lppb.size());
    std::printf("[REPLAY] pos={%d,%d} valid={%d,%d} packed={%d,%d}\n",
                pos_h[0], pos_h[1], vc_h[0], vc_h[1], lpp_h[0], lpp_h[1]);
    const int splits = 8;
    DeviceBuffer bout((std::size_t)D * QH * TT * B * 2); bout.fill(0);
    DeviceBuffer sacc((std::size_t)D * QH * TT * B * splits * 2), sm((std::size_t)QH * TT * B * splits * 4),
                 sl((std::size_t)QH * TT * B * splits * 4);
    auto* fb = (gqa_decode_slice4_kvarn_kernel<G, TT, 4, true, true>);
    cudaFuncSetAttribute(fb, cudaFuncAttributeMaxDynamicSharedMemorySize, kKvarnStageSmemBytes);
    fb<<<dim3(KVH, splits, B), 128, kKvarnStageSmemBytes>>>(
        (__nv_bfloat16*)dq.p, (std::int32_t*)dpos.p, (std::uint8_t*)dkp.p,
        (std::uint8_t*)dvp.p, (float*)dsc.p, stride_h, phys_h, (std::int32_t*)dbt.p,
        (std::int32_t*)dvc.p, (std::int32_t*)drow.p, TT, TT, 0, 0,
        cap_h, scale_h, (__nv_bfloat16*)dtk.p, (__nv_bfloat16*)dtv.p,
        0, 0, (std::int32_t*)dlpp.p, nullptr, tail_elems_h,
        (__nv_bfloat16*)sacc.p, (float*)sm.p, (float*)sl.p,
        (float*)nullptr, (float*)nullptr, (__nv_bfloat16*)nullptr,
        (std::uint8_t*)nullptr, (__nv_bfloat16*)nullptr, 0, false);
    auto* frb = (gqa_attention_small_t_reduce_output_kernel<G, 64, false, true, true, false>);
    frb<<<dim3(QH, 4, TT * B), 256>>>((const __nv_bfloat16*)sacc.p, (const float*)sm.p,
        (const float*)sl.p, (const std::int32_t*)dpos.p, (const std::int32_t*)dvc.p,
        TT, TT, 0, B, splits, (__nv_bfloat16*)bout.p);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> ob((std::size_t)D * QH * TT * B);
    bout.copy_to_host(ob.data(), ob.size() * 2);
    DeviceBuffer o1((std::size_t)D * QH * TT * 2); o1.fill(0);
    DeviceBuffer sacc1((std::size_t)D * QH * TT * splits * 2), sm1((std::size_t)QH * TT * splits * 4),
                 sl1((std::size_t)QH * TT * splits * 4);
    auto* fs = (gqa_decode_slice4_kvarn_kernel<G, TT, 4, false, false>);
    cudaFuncSetAttribute(fs, cudaFuncAttributeMaxDynamicSharedMemorySize, kKvarnStageSmemBytes);
    std::vector<std::int32_t> bt0(PAGES);
    std::memcpy(bt0.data(), btb.data(), PAGES * 4);
    DeviceBuffer dbt0(bt0.size() * 4); dbt0.copy_from_host(bt0.data(), bt0.size() * 4);
    std::vector<std::int32_t> pos0v(TT), vc0v(1);
    for (int t = 0; t < TT; ++t) pos0v[t] = pos_h[t];
    vc0v[0] = vc_h[0];
    DeviceBuffer dpos0(pos0v.size() * 4); dpos0.copy_from_host(pos0v.data(), pos0v.size() * 4);
    DeviceBuffer dvc0(vc0v.size() * 4); dvc0.copy_from_host(vc0v.data(), vc0v.size() * 4);
    std::int32_t row0 = 0;
    DeviceBuffer drow0(sizeof(row0)); drow0.copy_from_host(&row0, sizeof(row0));
    const int window0 = vc_h[0];
    const int tail0 = window0 - lpp_h[0] * 64;
    std::printf("[REPLAY] lane0 pos={%d,%d,%d,%d} window=%d packed=%d tail=%d\n",
                pos0v[0], pos0v[1], pos0v[2], pos0v[3], window0, lpp_h[0], tail0);
    fs<<<dim3(KVH, splits, 1), 128, kKvarnStageSmemBytes>>>(
        (__nv_bfloat16*)dq.p, (std::int32_t*)dpos0.p, (std::uint8_t*)dkp.p,
        (std::uint8_t*)dvp.p, (float*)dsc.p, stride_h, phys_h, (std::int32_t*)dbt0.p,
        (std::int32_t*)dvc0.p, (std::int32_t*)drow0.p, TT, TT, 0, 0,
        cap_h, scale_h, (const __nv_bfloat16*)dtk.p, (const __nv_bfloat16*)dtv.p,
        lpp_h[0], tail0, nullptr, nullptr, 0,
        (__nv_bfloat16*)sacc1.p, (float*)sm1.p, (float*)sl1.p,
        (float*)nullptr, (float*)nullptr, (__nv_bfloat16*)nullptr,
        (std::uint8_t*)nullptr, (__nv_bfloat16*)nullptr, 0, false);
    auto* frs = (gqa_attention_small_t_reduce_output_kernel<G, 64, false, false, false, false>);
    frs<<<dim3(QH, 4, TT), 256>>>((const __nv_bfloat16*)sacc1.p, (const float*)sm1.p,
        (const float*)sl1.p, (const std::int32_t*)dpos0.p, nullptr, TT, TT, 0, 1, splits,
        (__nv_bfloat16*)o1.p);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> o1h((std::size_t)D * QH * TT);
    o1.copy_to_host(o1h.data(), o1h.size() * 2);
    int mism = 0; float worst = 0;
    std::vector<int> per_col(TT, 0);
    for (int t = 0; t < TT; ++t)
      for (int h = 0; h < QH; ++h)
        for (int d = 0; d < D; ++d) {
            std::size_t bi = (std::size_t)d + D * (h + QH * (t));
            std::size_t si = (std::size_t)d + D * (h + QH * (t));
            float x = __bfloat162float(ob[bi]), y = __bfloat162float(o1h[si]);
            if (x != y) { ++mism; per_col[t]++; worst = std::max(worst, std::fabs(x - y)); }
        }
    std::printf("[REPLAY] lane0 TT=4 output: batched vs single-seq on IDENTICAL inputs -> %s "
                "(%d/%zu mismatched, worst %.3e; per-column {%d,%d,%d,%d})\n",
                mism ? "DIFFER (kernel/launch bug)" : "MATCH (service plumbing bug)",
                mism, o1h.size(), worst, per_col[0], per_col[1], per_col[2], per_col[3]);

    {
        namespace kref = starlight::ops::kvarn;
        const int layer0 = 0, kvh0 = 0, n_l = 16, n_h = 2;
        std::vector<float> qf(D);
        for (int d = 0; d < D; ++d) {
            qf[d] = kref::bf16_bits_to_float(reinterpret_cast<std::uint16_t*>(qb.data())[d]);
        }
        std::vector<float> k_tile(kref::kD * kref::kG), v_tile(kref::kD * kref::kG);
        const std::uint8_t* qk = kp.data() + static_cast<std::size_t>(bt0[0]) * 2 * 8192;
        const std::uint8_t* qv = vp.data() + static_cast<std::size_t>(bt0[0]) * 2 * 4096;
        const std::size_t nf = sc.size() / sizeof(float);
        std::vector<float> sc_kernel(nf);
        {
            const float* sf = reinterpret_cast<const float*>(sc.data());
            for (std::size_t i = 0; i < nf; ++i) sc_kernel[i] = __half2float(__float2half(sf[i]));
        }
        const float* scale_table_f = sc_kernel.data();
        kref::dequantize_k_page_cpu(qk, scale_table_f, layer0, kvh0, bt0[0], n_l, n_h, k_tile.data());
        kref::dequantize_v_page_cpu(qv, scale_table_f, layer0, kvh0, bt0[0], n_l, n_h, v_tile.data());
        const float attn_scale = 1.0f / 16.0f;
        float m_i = -1e30f, l_i = 0.0f;
        std::vector<float> acc(D, 0.0f);
        for (int key = 0; key < window0; ++key) {
            const int ti = key - 64;
            float score = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float kd = (key < 64) ? k_tile[static_cast<std::size_t>(d) * kref::kG + key]
                                            : kref::bf16_bits_to_float(
                                                  reinterpret_cast<const std::uint16_t*>(tkb.data())[ti + 64 * d]);
                score += qf[d] * kd;
            }
            score *= attn_scale;
            if (score > m_i) {
                const float rescale = std::exp(m_i - score);
                for (int d = 0; d < D; ++d) { acc[d] *= rescale; }
                l_i *= rescale;
                m_i = score;
            }
            const float p = std::exp(score - m_i);
            l_i += p;
            for (int d = 0; d < D; ++d) {
                const float vd = (key < 64)
                                     ? v_tile[static_cast<std::size_t>(d) * kref::kG + key]
                                     : kref::bf16_bits_to_float(
                                           reinterpret_cast<const std::uint16_t*>(tvb.data())[d + 256 * ti]);
                acc[d] += p * vd;
            }
        }
        std::vector<__nv_bfloat16> cpu_out(D);
        for (int d = 0; d < D; ++d) {
            cpu_out[d] = __float2bfloat16(acc[d] / l_i);
        }
        int cpu_mism = 0;
        float cpu_worst = 0;
        for (int i = 0; i < D; ++i) {
            float x = __bfloat162float(o1h[i]), y = __bfloat162float(cpu_out[i]);
            const float tol = 2e-2f + 2e-2f * std::fabs(y);
            if (std::fabs(x - y) > tol) { ++cpu_mism; cpu_worst = std::max(cpu_worst, std::fabs(x - y)); }
        }
        std::printf("[REPLAY] CPU reference vs single-seq kernel (lane0 head0): %s "
                    "(%d/%d out of tol, worst %.3e)\n",
                    cpu_mism ? "DIFFER" : "MATCH", cpu_mism, D, cpu_worst);
        std::printf("[REPLAY] CPU out[0..7]:");
        for (int d = 0; d < 8; ++d) { std::printf(" %.4f", __bfloat162float(cpu_out[d])); }
        std::printf("\n[REPLAY] GPU  out[0..7]:");
        for (int d = 0; d < 8; ++d) { std::printf(" %.4f", __bfloat162float(o1h[d])); }
        std::printf("\n");
    }
    return mism ? 1 : 0;
}

int main(int argc, char** argv) {
    cudaSetDevice(0);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("[slice4-kvarn-bench] %s sm_%d%d  KVHeads=%d QHeads=%d DS=%d\n", prop.name,
                prop.major, prop.minor, KVHeads, QHeads, G::DecodeSplitScale);

    if (const char* cap = getenv("STARLIGHT_MB_CAPTURE_DIR")) { return replay_test(cap); }
    if (getenv("SELFTEST64") == nullptr || getenv("BATCHTEST") != nullptr) {
        if (int brc = batch_test()) return brc;
    }
    if (const char* sc = getenv("SELFTEST64")) {
        Data d; make_data(d, 64, false);
        const int sp = getenv("SELFTEST_SPLITS") ? atoi(getenv("SELFTEST_SPLITS")) : default_splits(64);
        const float ms = bench_one<1, 4>(d, sp);
        std::vector<__nv_bfloat16> acc(static_cast<std::size_t>(D) * QHeads * 4 * sp);
        d.dac.copy_to_host(acc.data(), acc.size() * 2);
        std::vector<float> mm(static_cast<std::size_t>(QHeads) * 4 * sp);
        d.dm.copy_to_host(mm.data(), mm.size() * 4);
        double nrm = 0; int nz = 0;
        for (auto x : acc) { float f = __bfloat162float(x); nrm += f * f; if (f != 0.f) ++nz; }
        int mpos = 0; for (auto x : mm) if (x > -1e30f) ++mpos;
        std::printf("SELFTEST ctx=64 splits=%d ms=%.4f acc_norm=%.4e nonzero=%d/%zu m_written=%d/%zu\n",
                    sp, ms, std::sqrt(nrm), nz, acc.size(), mpos, mm.size());
        return 0;
    }
    std::vector<int> ctxs;
    for (int i = 1; i < argc; ++i) ctxs.push_back(atoi(argv[i]));
    if (ctxs.empty() && !getenv("SWEEP")) {
        std::printf("correctness PASS. Pass ctx args or SWEEP=1 for the timing sweep.\n");
        return 0;
    }
    if (ctxs.empty()) ctxs = {10048, 40000, 160256};

    for (int ctx : ctxs) {
        Data id, sh;
        make_data(id, ctx, false);
        make_data(sh, ctx, true);
        char tag[64];
        std::snprintf(tag, sizeof tag, "ctx=%d id", ctx);
        run_case(id, tag);
        std::snprintf(tag, sizeof tag, "ctx=%d shfl", ctx);
        run_case(sh, tag);
    }
    return 0;
}
