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
constexpr int kMaxWidth = 16;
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

bool red_arm() {
    static const bool on = [] { const char* v = std::getenv("K3_WIDE_RED"); return v != nullptr && v[0] == '1'; }();
    return on;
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
    std::printf("[k3v3-wide] W=%-7d T=%-3d FAULT  %s\n", window, tokens, what);
    std::printf("k3v3_wide_verify: FAILED (the context is poisoned after a device fault; the cell above is the first)\n");
    std::exit(1);
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device -- skip\n");
        return 77;
    }
    const std::vector<int> windows = env_list("K3_WIDE_WINDOWS", {1031, 4100, 10243, 40005, 73733});
    const std::vector<int> widths  = env_list("K3_WIDE_TOKENS", {9, 10, 12, 15, 16});
    const std::uint64_t seed       = static_cast<std::uint64_t>(env_long("K3_WIDE_SEED", 20261015));
    const int reps                 = static_cast<int>(env_long("K3_WIDE_REPS", 8));
    const bool timing              = env_long("K3_WIDE_TIMING", 1) != 0;
    const int max_window           = *std::max_element(windows.begin(), windows.end());
    for (const int w : windows) {
        if (w < kMaxWidth + 1) {
            std::printf("k3v3_wide_verify: window %d must exceed %d\n", w, kMaxWidth);
            return 2;
        }
    }
    for (const int t : widths) {
        if (t < 9 || t > kMaxWidth) {
            std::printf("k3v3_wide_verify: width %d is outside 9..%d (the wide band; narrower widths are the small-T route's own tests)\n",
                        t, kMaxWidth);
            return 2;
        }
    }

    int pages = max_window / PageKeys + 2;
    while (pages % 977 == 0) { ++pages; }
    std::printf("k3v3_wide_verify: windows=%zu widths=%zu max_window=%d pages=%d reps=%d timing=%d seed=%llu%s\n", windows.size(),
                widths.size(), max_window, pages, reps, timing ? 1 : 0, static_cast<unsigned long long>(seed),
                red_arm() ? "  [RED ARM: chunk_wide_verify cleared on every envelope]" : "");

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

    std::vector<__nv_bfloat16> q(static_cast<std::size_t>(kMaxWidth) * QHeads * D);
    for (auto& x : q) { x = __float2bfloat16(rng.next() * 0.5f); }
    DeviceBuffer dq(q.size() * 2);
    dq.copy_from_host(q.data(), q.size() * 2);
    std::vector<__nv_bfloat16> tailk(static_cast<std::size_t>(KVHeads) * PageKeys * D), tailv(tailk.size());
    for (auto& x : tailk) { x = __float2bfloat16(rng.next() * 0.5f); }
    for (auto& x : tailv) { x = __float2bfloat16(rng.next() * 0.5f); }
    DeviceBuffer dtk(tailk.size() * 2), dtv(tailv.size() * 2);
    dtk.copy_from_host(tailk.data(), tailk.size() * 2);
    dtv.copy_from_host(tailv.data(), tailv.size() * 2);

    struct CallResult {
        std::vector<__nv_bfloat16> rows;
        double us      = 0.0;
        int guard_bad  = 0;
        std::size_t ws = 0;
    };
    const auto run_call = [&](int W, int T, bool wide, int timed_reps) {
        CallResult res;
        std::vector<std::int32_t> pos(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) { pos[static_cast<std::size_t>(t)] = W - T + t; }
        DeviceBuffer dpos(static_cast<std::size_t>(T) * 4);
        dpos.copy_from_host(pos.data(), static_cast<std::size_t>(T) * 4);
        Tensor tq(static_cast<std::uint8_t*>(dq.p) + static_cast<std::size_t>(kMaxWidth - T) * QHeads * D * 2, DType::BF16, {D, QHeads, T});
        Tensor tp(dpos.p, DType::I32, {T});
        GqaExecutionEnvelope env{static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(W)};
        env.chunk_wide_verify = wide && !red_arm();
        try {
            res.ws = gqa_attention_workspace_capacity_bytes(QHeads, DType::KVARN_K4V2, env, 1, T, T);
        } catch (const std::exception& e) { fault(W, T, e.what()); }
        GuardedDeviceBuffer wbuf(std::max<std::size_t>(res.ws, 256));
        WorkspaceArena work(DeviceSpan{wbuf.data(), wbuf.bytes()});
        GuardedDeviceBuffer dout(static_cast<std::size_t>(T) * QHeads * D * 2);
        dout.fill(0xFF);
        Tensor tout(dout.data(), DType::BF16, {D, QHeads, T});
        GqaKvarnTail tail;
        tail.k_tile       = dtk.p;
        tail.v_tile       = dtv.p;
        tail.tail_count   = W % PageKeys;
        tail.packed_pages = W / PageKeys;
        try {
            gqa_attention_cached(tq, tp, kOpScale, view, env, work, tout, nullptr, tail);
            CUDA_CHECK(cudaDeviceSynchronize());
        } catch (const std::exception& e) { fault(W, T, e.what()); }
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) { fault(W, T, cudaGetErrorString(err)); }
        res.guard_bad = wbuf.verify_guards("workspace") + dout.verify_guards("output");
        res.rows.resize(static_cast<std::size_t>(T) * QHeads * D);
        dout.copy_to_host(res.rows.data(), res.rows.size() * 2);
        if (timed_reps > 0) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            for (int i = 0; i < 3; ++i) { gqa_attention_cached(tq, tp, kOpScale, view, env, work, tout, nullptr, tail); }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < timed_reps; ++i) { gqa_attention_cached(tq, tp, kOpScale, view, env, work, tout, nullptr, tail); }
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            res.us = 1000.0 * static_cast<double>(ms) / timed_reps;
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        }
        return res;
    };

    int failures = 0, cells = 0, timed_cells = 0;
    for (const int W : windows) {
        for (const int T : widths) {
            const bool time_it = timing && W >= 10000;
            const CallResult flagged = run_call(W, T, true, time_it ? reps : 0);
            const CallResult plain   = run_call(W, T, false, time_it ? reps : 0);
            std::size_t nonfinite = 0, nonfinite_ref = 0;
            for (const auto& x : flagged.rows) { nonfinite += !std::isfinite(__bfloat162float(x)); }
            for (const auto& x : plain.rows) { nonfinite_ref += !std::isfinite(__bfloat162float(x)); }
            double worst = 0.0, scale = 0.0;
            std::size_t worst_at = 0;
            for (std::size_t i = 0; i < flagged.rows.size(); ++i) {
                const double a = __bfloat162float(flagged.rows[i]), b = __bfloat162float(plain.rows[i]);
                const double d = std::fabs(a - b);
                if (d > worst) { worst = d; worst_at = i; }
                scale = std::max(scale, std::fabs(b));
            }
            const double tol   = 0.02 + 0.03 * scale;
            const bool values  = worst <= tol && nonfinite == 0 && nonfinite_ref == 0 && flagged.guard_bad == 0 && plain.guard_bad == 0;
            const double ratio = time_it && flagged.us > 0.0 ? plain.us / flagged.us : 0.0;
            const bool speed   = !time_it || ratio >= 1.5;
            ++cells;
            timed_cells += time_it ? 1 : 0;
            failures += (values && speed) ? 0 : 1;
            if (time_it) {
                std::printf("[k3v3-wide] W=%-6d T=%-3d %s  values: worst=%.5f (row %zu) tol=%.5f nonfinite=%zu/%zu guards=%d/%d | speed: chunked %.1f us vs materialize %.1f us = %.2fx %s\n",
                            W, T, (values && speed) ? "ok   " : "FAIL ", worst, worst_at / (static_cast<std::size_t>(QHeads) * D), tol,
                            nonfinite, nonfinite_ref, flagged.guard_bad, plain.guard_bad, flagged.us, plain.us, ratio,
                            speed ? "ok" : "TOO SLOW (want >= 1.5x)");
            } else {
                std::printf("[k3v3-wide] W=%-6d T=%-3d %s  values: worst=%.5f (row %zu) tol=%.5f nonfinite=%zu/%zu guards=%d/%d | speed: not timed\n", W, T,
                            values ? "ok   " : "FAIL ", worst, worst_at / (static_cast<std::size_t>(QHeads) * D), tol, nonfinite,
                            nonfinite_ref, flagged.guard_bad, plain.guard_bad);
            }
        }
    }
    if (failures == 0) {
        std::printf("k3v3_wide_verify: ALL %d CELLS OK (%d timed)\n", cells, timed_cells);
        return 0;
    }
    std::printf("k3v3_wide_verify: %d of %d CELLS FAILED%s\n", failures, cells, red_arm() ? "  (RED ARM: expected)" : "");
    return 1;
}
