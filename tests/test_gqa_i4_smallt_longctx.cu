#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/op_tester.h"

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::test;
using G = Gqa27Geometry;

namespace {

constexpr int D        = 256;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int PageKeys = 64;
constexpr int CodeRow  = D / 2;
constexpr int kGroups  = D / 64;
static_assert(G::QHeads == 24 && G::KVHeads == 4, "this cell is the 27B TP1 geometry");
constexpr float kOpScale = 0.0625f;

long env_long(const char* name, long fallback) {
    const char* s = std::getenv(name);
    return (s != nullptr && *s != '\0') ? std::strtol(s, nullptr, 10) : fallback;
}

std::vector<int> env_list(const char* name, std::vector<int> fallback) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') { return fallback; }
    std::vector<int> out;
    for (const char* p = s; *p != '\0';) {
        char* end = nullptr;
        out.push_back(static_cast<int>(std::strtol(p, &end, 10)));
        p = (*end == ',') ? end + 1 : end;
        if (end == p && *end != '\0') { break; }
    }
    return out;
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint32_t next_u32() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 32);
    }
    float next() { return static_cast<float>(next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f; }
};

[[noreturn]] void fault(int window, int tokens, const char* form, const char* what) {
    std::printf("[i4-lc] W=%-7d T=%-3d %-8s FAULT  %s\n", window, tokens, form, what);
    std::printf("i4_smallt_longctx: FAILED (the context is poisoned after a device fault; the cell above is the first)\n");
    std::exit(1);
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device -- skip\n");
        return 77;
    }
    const std::vector<int> windows = env_list("I4_LC_WINDOWS", {1024, 4096, 16384, 65536, 109568, 131072, 135168, 159232});
    const std::vector<int> widths  = env_list("I4_LC_TOKENS", {1, 4, 8, 9, 16, 23, 25, 32});
    const bool masked              = env_long("I4_LC_MASKED", 0) != 0;
    const std::uint64_t seed       = static_cast<std::uint64_t>(env_long("I4_LC_SEED", 20261011));
    const int max_width            = *std::max_element(widths.begin(), widths.end());
    const int max_window           = *std::max_element(windows.begin(), windows.end());

    int pages = (max_window + max_width + PageKeys - 1) / PageKeys + 2;
    while (pages % 977 == 0) { ++pages; }
    std::printf("i4_smallt_longctx: windows=%zu widths=%zu max_window=%d pages=%d masked=%d seed=%llu\n", windows.size(),
                widths.size(), max_window, pages, masked ? 1 : 0, static_cast<unsigned long long>(seed));

    Rng rng(seed);
    const std::size_t code_bytes  = static_cast<std::size_t>(CodeRow) * PageKeys * KVHeads * pages;
    const std::size_t scale_elems = static_cast<std::size_t>(kGroups) * PageKeys * KVHeads * pages;
    {
        std::vector<std::uint8_t> kc(code_bytes), vc(code_bytes);
        for (std::size_t i = 0; i < code_bytes; ++i) {
            kc[i] = static_cast<std::uint8_t>(rng.next_u32());
            vc[i] = static_cast<std::uint8_t>(rng.next_u32());
        }
        std::vector<__half> ks(scale_elems), vs(scale_elems);
        for (std::size_t i = 0; i < scale_elems; ++i) {
            ks[i] = __float2half(0.02f + 0.02f * (rng.next_u32() % 5));
            vs[i] = __float2half(0.02f + 0.02f * (rng.next_u32() % 5));
        }
        DeviceBuffer dck(code_bytes), dcv(code_bytes), dks(scale_elems * 2), dvs(scale_elems * 2);
        dck.copy_from_host(kc.data(), code_bytes);
        dcv.copy_from_host(vc.data(), code_bytes);
        dks.copy_from_host(ks.data(), scale_elems * 2);
        dvs.copy_from_host(vs.data(), scale_elems * 2);

        std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
        for (int p = 0; p < pages; ++p) { table[static_cast<std::size_t>(p)] = static_cast<std::int32_t>((static_cast<long>(p) * 977 + 13) % pages); }
        DeviceBuffer dbt(static_cast<std::size_t>(pages) * 4);
        dbt.copy_from_host(table.data(), static_cast<std::size_t>(pages) * 4);

        PagedKVLayerView view;
        view.k_pages       = Tensor(dck.p, DType::U8, {CodeRow, PageKeys, KVHeads, pages});
        view.v_pages       = Tensor(dcv.p, DType::U8, {CodeRow, PageKeys, KVHeads, pages});
        view.k_scale_pages = Tensor(dks.p, DType::FP16, {kGroups, PageKeys, KVHeads, pages});
        view.v_scale_pages = Tensor(dvs.p, DType::FP16, {kGroups, PageKeys, KVHeads, pages});
        view.block_table   = Tensor(dbt.p, DType::I32, {pages});
        view.num_kv_heads  = KVHeads;
        view.head_dim      = D;
        view.dtype         = DType::I4;
        view.quant_group   = 64;
        PagedKVBatchLayerView bview;
        bview.k_pages       = view.k_pages;
        bview.v_pages       = view.v_pages;
        bview.k_scale_pages = view.k_scale_pages;
        bview.v_scale_pages = view.v_scale_pages;
        bview.block_tables  = Tensor(dbt.p, DType::I32, {pages, 1});
        bview.head_dim      = D;
        bview.num_kv_heads  = KVHeads;
        bview.dtype         = DType::I4;
        bview.quant_group   = 64;

        std::vector<__nv_bfloat16> q(static_cast<std::size_t>(max_width) * QHeads * D);
        std::vector<__nv_bfloat16> in_k(static_cast<std::size_t>(max_width) * KVHeads * D), in_v(in_k.size());
        for (auto& x : q) { x = __float2bfloat16(rng.next() * 0.5f); }
        for (auto& x : in_k) { x = __float2bfloat16(rng.next() * 0.5f); }
        for (auto& x : in_v) { x = __float2bfloat16(rng.next() * 0.5f); }
        DeviceBuffer dq(q.size() * 2), din_k(in_k.size() * 2), din_v(in_v.size() * 2);
        dq.copy_from_host(q.data(), q.size() * 2);
        din_k.copy_from_host(in_k.data(), in_k.size() * 2);
        din_v.copy_from_host(in_v.data(), in_v.size() * 2);
        DeviceBuffer dtr(4);
        const std::int32_t row0 = 0;
        dtr.copy_from_host(&row0, 4);

        int failures = 0, cells = 0;
        for (const int W : windows) {
            for (const int T : widths) {
                if (W < T + 1) { continue; }
                const char* form = masked ? "A1 mask" : "A1";
                std::vector<std::int32_t> pos(static_cast<std::size_t>(T));
                for (int t = 0; t < T; ++t) { pos[static_cast<std::size_t>(t)] = W - T + t; }
                DeviceBuffer dpos(static_cast<std::size_t>(T) * 4);
                dpos.copy_from_host(pos.data(), static_cast<std::size_t>(T) * 4);
                DeviceBuffer dvalid(4);
                const std::int32_t valid_cols = T;
                dvalid.copy_from_host(&valid_cols, 4);

                Tensor tq(dq.p, DType::BF16, {D, QHeads, T});
                Tensor tk(din_k.p, DType::BF16, {D, KVHeads, T});
                Tensor tv(din_v.p, DType::BF16, {D, KVHeads, T});
                Tensor tp(dpos.p, DType::I32, {T});
                Tensor trow(dtr.p, DType::I32, {1});
                Tensor tvalid(dvalid.p, DType::I32, {1});

                const GqaExecutionEnvelope env{static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(W)};
                std::size_t ws_bytes = 0;
                try {
                    ws_bytes = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, env, 1, T, T);
                } catch (const std::exception& e) {
                    std::printf("[i4-lc] W=%-7d T=%-3d %-8s SKIP  (no planned workspace for this shape: %s)\n", W, T, form, e.what());
                    continue;
                }
                GuardedDeviceBuffer wbuf(std::max<std::size_t>(ws_bytes, 256));
                WorkspaceArena work(DeviceSpan{wbuf.data(), wbuf.bytes()});
                GuardedDeviceBuffer dout(static_cast<std::size_t>(T) * QHeads * D * 2);
                dout.fill(0xFF);
                Tensor tout(dout.data(), DType::BF16, {D, QHeads, T});

                try {
                    gqa_attention(tq, tk, tv, tp, masked ? tvalid : Tensor{}, trow, kOpScale, bview, env, work, tout, nullptr);
                    CUDA_CHECK(cudaDeviceSynchronize());
                } catch (const std::exception& e) {
                    fault(W, T, form, e.what());
                }
                if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) { fault(W, T, form, cudaGetErrorString(err)); }
                const int guard_bad = wbuf.verify_guards("workspace") + dout.verify_guards("output");
                std::vector<__nv_bfloat16> got(static_cast<std::size_t>(T) * QHeads * D);
                dout.copy_to_host(got.data(), got.size() * 2);
                std::size_t nonfinite = 0;
                for (const auto& x : got) { nonfinite += !std::isfinite(__bfloat162float(x)); }

                std::vector<__nv_bfloat16> ref(got.size());
                for (int t = 0; t < T; ++t) {
                    const GqaExecutionEnvelope env1{static_cast<std::uint32_t>(W - T + t + 1), static_cast<std::uint32_t>(W - T + t + 1)};
                    const std::size_t ws1 = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, env1, 1, 1, 1);
                    GuardedDeviceBuffer w1(std::max<std::size_t>(ws1, 256));
                    WorkspaceArena work1(DeviceSpan{w1.data(), w1.bytes()});
                    GuardedDeviceBuffer o1(static_cast<std::size_t>(QHeads) * D * 2);
                    o1.fill(0xFF);
                    Tensor tq1(static_cast<std::uint8_t*>(dq.p) + static_cast<std::size_t>(t) * QHeads * D * 2, DType::BF16, {D, QHeads, 1});
                    Tensor tp1(static_cast<std::uint8_t*>(dpos.p) + static_cast<std::size_t>(t) * 4, DType::I32, {1});
                    Tensor to1(o1.data(), DType::BF16, {D, QHeads, 1});
                    try {
                        gqa_attention_cached(tq1, tp1, kOpScale, view, env1, work1, to1, nullptr);
                        CUDA_CHECK(cudaDeviceSynchronize());
                    } catch (const std::exception& e) {
                        fault(W, 1, "A3 ref", e.what());
                    }
                    o1.copy_to_host(ref.data() + static_cast<std::size_t>(t) * QHeads * D, static_cast<std::size_t>(QHeads) * D * 2);
                }
                double worst = 0.0, scale = 0.0;
                for (std::size_t i = 0; i < got.size(); ++i) {
                    const double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
                    worst = std::max(worst, std::fabs(a - b));
                    scale = std::max(scale, std::fabs(b));
                }
                const double tol = 0.01 + 0.03 * scale;
                const bool ok    = guard_bad == 0 && nonfinite == 0 && worst <= tol;
                ++cells;
                failures += ok ? 0 : 1;
                std::printf("[i4-lc] W=%-7d T=%-3d %-8s %s  worst=%.5f tol=%.5f nonfinite=%zu guards=%d ws=%zuB peak=%zuB\n", W, T, form,
                            ok ? "ok   " : "FAIL ", worst, tol, nonfinite, guard_bad, ws_bytes, work.peak_used());
            }
        }
        if (failures == 0) {
            std::printf("i4_smallt_longctx: ALL %d CELLS OK\n", cells);
            return 0;
        }
        std::printf("i4_smallt_longctx: %d of %d CELLS FAILED\n", failures, cells);
        return 1;
    }
}
