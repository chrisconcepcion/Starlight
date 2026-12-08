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
constexpr int KC       = D * PageKeys * 3 / 8;
constexpr int VC       = D * PageKeys * 3 / 8;
constexpr int SFields  = 1152;
constexpr int kRefWidth = 9;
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

[[noreturn]] void fault(int window, int tokens, const char* what) {
    std::printf("[k3v3-lc] W=%-7d T=%-3d FAULT  %s\n", window, tokens, what);
    std::printf("k3v3_smallt_longctx: FAILED (the context is poisoned after a device fault; the cell above is the first)\n");
    std::exit(1);
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device -- skip\n");
        return 77;
    }
    const std::vector<int> windows =
        env_list("K3_LC_WINDOWS", {1024, 4096, 16384, 36864, 65536, 73728, 77824, 98304, 131072, 163840, 196096});
    const std::vector<int> widths = env_list("K3_LC_TOKENS", {1, 4, 8});
    const std::uint64_t seed      = static_cast<std::uint64_t>(env_long("K3_LC_SEED", 20261011));
    const int max_window          = *std::max_element(windows.begin(), windows.end());
    for (const int w : windows) {
        if (w % PageKeys != 0 || w < kRefWidth + 1) {
            std::printf("k3v3_smallt_longctx: window %d must be a multiple of %d and > %d\n", w, PageKeys, kRefWidth);
            return 2;
        }
    }
    for (const int t : widths) {
        if (t < 1 || t > kRefWidth - 1) {
            std::printf("k3v3_smallt_longctx: width %d is outside 1..%d\n", t, kRefWidth - 1);
            return 2;
        }
    }

    int pages = max_window / PageKeys + 2;
    while (pages % 977 == 0) { ++pages; }
    std::printf("k3v3_smallt_longctx: windows=%zu widths=%zu max_window=%d pages=%d seed=%llu\n", windows.size(), widths.size(),
                max_window, pages, static_cast<unsigned long long>(seed));

    Rng rng(seed);
    const std::size_t code_bytes  = static_cast<std::size_t>(KC) * KVHeads * pages;
    const std::size_t scale_elems = static_cast<std::size_t>(SFields) * KVHeads * pages;
    std::vector<std::uint8_t> kc(code_bytes), vc(code_bytes);
    for (std::size_t i = 0; i < code_bytes; ++i) {
        kc[i] = static_cast<std::uint8_t>(rng.next_u32());
        vc[i] = static_cast<std::uint8_t>(rng.next_u32());
    }
    std::vector<__half> sc(scale_elems);
    for (std::size_t tile = 0; tile < static_cast<std::size_t>(KVHeads) * pages; ++tile) {
        __half* T = sc.data() + tile * SFields;
        for (int i = 0; i < SFields; ++i) { T[i] = __float2half(0.0f); }
        for (int d = 0; d < D; ++d) {
            T[d]       = __float2half(0.03f + 0.02f * rng.next());
            T[256 + d] = __float2half(0.6f * rng.next());
            T[576 + d] = __float2half(1.0f + 0.5f * rng.next());
        }
        for (int g = 0; g < PageKeys; ++g) {
            T[512 + g]  = __float2half(1.0f + 0.5f * rng.next());
            T[832 + g]  = __float2half(0.6f * rng.next());
            T[1088 + g] = __float2half(0.05f + 0.03f * rng.next());
        }
    }
    DeviceBuffer dkc(code_bytes), dvc(code_bytes), dsc(scale_elems * 2);
    dkc.copy_from_host(kc.data(), code_bytes);
    dvc.copy_from_host(vc.data(), code_bytes);
    dsc.copy_from_host(sc.data(), scale_elems * 2);
    kc.clear();
    kc.shrink_to_fit();
    vc.clear();
    vc.shrink_to_fit();
    sc.clear();
    sc.shrink_to_fit();

    std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
    for (int p = 0; p < pages; ++p) { table[static_cast<std::size_t>(p)] = static_cast<std::int32_t>((static_cast<long>(p) * 977 + 13) % pages); }
    DeviceBuffer dbt(static_cast<std::size_t>(pages) * 4);
    dbt.copy_from_host(table.data(), static_cast<std::size_t>(pages) * 4);

    PagedKVLayerView view;
    view.k_pages           = Tensor(dkc.p, DType::U8, {KC / PageKeys, PageKeys, KVHeads, pages});
    view.v_pages           = Tensor(dvc.p, DType::U8, {VC / PageKeys, PageKeys, KVHeads, pages});
    view.kvarn_scale_pages = Tensor(dsc.p, DType::FP16, {1, KVHeads, pages, SFields});
    view.block_table       = Tensor(dbt.p, DType::I32, {pages});
    view.head_dim          = D;
    view.num_kv_heads      = KVHeads;
    view.dtype             = DType::KVARN_K4V2;
    view.quant_group       = 64;
    view.kvarn_layer       = 0;
    view.kvarn_k_bits      = 3;
    view.kvarn_v_bits      = 3;

    std::vector<__nv_bfloat16> q(static_cast<std::size_t>(kRefWidth) * QHeads * D);
    for (auto& x : q) { x = __float2bfloat16(rng.next() * 0.5f); }
    DeviceBuffer dq(q.size() * 2);
    dq.copy_from_host(q.data(), q.size() * 2);
    std::vector<__nv_bfloat16> tailv(static_cast<std::size_t>(KVHeads) * PageKeys * D, __float2bfloat16(0.0f));
    DeviceBuffer dtk(tailv.size() * 2), dtv(tailv.size() * 2);
    dtk.copy_from_host(tailv.data(), tailv.size() * 2);
    dtv.copy_from_host(tailv.data(), tailv.size() * 2);

    const auto run_call = [&](int W, int T, std::vector<__nv_bfloat16>& out, int& guard_bad, std::size_t& ws_bytes_used) {
        std::vector<std::int32_t> pos(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) { pos[static_cast<std::size_t>(t)] = W - T + t; }
        DeviceBuffer dpos(static_cast<std::size_t>(T) * 4);
        dpos.copy_from_host(pos.data(), static_cast<std::size_t>(T) * 4);
        Tensor tq(static_cast<std::uint8_t*>(dq.p) + static_cast<std::size_t>(kRefWidth - T) * QHeads * D * 2, DType::BF16, {D, QHeads, T});
        Tensor tp(dpos.p, DType::I32, {T});
        const GqaExecutionEnvelope env{static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(W)};
        std::size_t ws_bytes = 0;
        try {
            ws_bytes = gqa_attention_workspace_capacity_bytes(QHeads, DType::KVARN_K4V2, env, 1, T, T);
        } catch (const std::exception& e) { fault(W, T, e.what()); }
        GuardedDeviceBuffer wbuf(std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena work(DeviceSpan{wbuf.data(), wbuf.bytes()});
        GuardedDeviceBuffer dout(static_cast<std::size_t>(T) * QHeads * D * 2);
        dout.fill(0xFF);
        Tensor tout(dout.data(), DType::BF16, {D, QHeads, T});
        GqaKvarnTail tail;
        tail.k_tile       = dtk.p;
        tail.v_tile       = dtv.p;
        tail.tail_count   = 0;
        tail.packed_pages = W / PageKeys;
        try {
            gqa_attention_cached(tq, tp, kOpScale, view, env, work, tout, nullptr, tail);
            CUDA_CHECK(cudaDeviceSynchronize());
        } catch (const std::exception& e) { fault(W, T, e.what()); }
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) { fault(W, T, cudaGetErrorString(err)); }
        guard_bad     = wbuf.verify_guards("workspace") + dout.verify_guards("output");
        ws_bytes_used = ws_bytes;
        out.resize(static_cast<std::size_t>(T) * QHeads * D);
        dout.copy_to_host(out.data(), out.size() * 2);
    };

    int failures = 0, cells = 0;
    for (const int W : windows) {
        std::vector<__nv_bfloat16> ref9;
        int guard9 = 0;
        std::size_t ws9 = 0;
        run_call(W, kRefWidth, ref9, guard9, ws9);
        std::size_t nonfinite9 = 0;
        for (const auto& x : ref9) { nonfinite9 += !std::isfinite(__bfloat162float(x)); }
        for (const int T : widths) {
            std::vector<__nv_bfloat16> got;
            int guard_bad        = 0;
            std::size_t ws_bytes = 0;
            run_call(W, T, got, guard_bad, ws_bytes);
            std::size_t nonfinite = 0;
            for (const auto& x : got) { nonfinite += !std::isfinite(__bfloat162float(x)); }
            double worst = 0.0, scale = 0.0;
            const std::size_t row_elems = static_cast<std::size_t>(QHeads) * D;
            for (int t = 0; t < T; ++t) {
                const std::size_t a0 = static_cast<std::size_t>(t) * row_elems;
                const std::size_t b0 = static_cast<std::size_t>(kRefWidth - T + t) * row_elems;
                for (std::size_t i = 0; i < row_elems; ++i) {
                    const double a = __bfloat162float(got[a0 + i]), b = __bfloat162float(ref9[b0 + i]);
                    worst = std::max(worst, std::fabs(a - b));
                    scale = std::max(scale, std::fabs(b));
                }
            }
            const double tol = 0.02 + 0.03 * scale;
            const bool ok    = guard_bad == 0 && guard9 == 0 && nonfinite == 0 && nonfinite9 == 0 && worst <= tol;
            ++cells;
            failures += ok ? 0 : 1;
            std::printf("[k3v3-lc] W=%-7d T=%-3d %s  worst=%.5f tol=%.5f nonfinite=%zu/%zu guards=%d/%d ws=%zuB/%zuB\n", W, T,
                        ok ? "ok   " : "FAIL ", worst, tol, nonfinite, nonfinite9, guard_bad, guard9, ws_bytes, ws9);
        }
    }
    if (failures == 0) {
        std::printf("k3v3_smallt_longctx: ALL %d CELLS OK\n", cells);
        return 0;
    }
    std::printf("k3v3_smallt_longctx: %d of %d CELLS FAILED\n", failures, cells);
    return 1;
}
