#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/targets/qwen3_6/decoder_state.h"
#include "ops/launcher/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::targets::qwen3_6;

namespace {

constexpr int kD       = 256;
constexpr int kQHeads  = 12;
constexpr int kKVHeads = 2;
constexpr float kScale = 0.0625f;

struct Tier {
    const char* name;
    DType dtype;
    int quant_group;
    int kvarn_k = 0, kvarn_v = 0;
    double bytes_per_tok;
};

const Tier kTiers[] = {
    {"bf16", DType::BF16, 0, 0, 0, 2048.0},
    {"i4", DType::I4, 64, 0, 0, 544.0},
    {"nvfp4", DType::NVFP4_G16, 16, 0, 0, 576.0},
};

std::uint64_t lcg_state = 0x12345678u;
float frand() {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)(((lcg_state >> 33) & 0xFFFFFFu) / (double)0x1000000) * 6.0f - 3.0f;
}

double event_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return (double)ms;
}

void check_cuda(const char* phase) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAILED at phase %s: %s: %s\n", phase, cudaGetErrorName(e),
                    cudaGetErrorString(e));
        fflush(stdout);
        std::exit(3);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("FAILED at phase %s (latched): %s: %s\n", phase, cudaGetErrorName(e),
                    cudaGetErrorString(e));
        fflush(stdout);
        std::exit(3);
    }
}

struct Ctx {
    LayoutBuilder builder;
    DecoderStateLayout layout;
    DeviceBuffer backing;
    std::unique_ptr<PagedKVCache> cache;
    std::unique_ptr<PagedKVAllocation> alloc;

    Ctx(const Tier& tier, std::uint32_t capacity, std::uint32_t pages)
        : layout(plan_decoder_state(
              builder,
              DecoderStateSpec{.full_attention_layers = 1,
                               .mtp_layers            = 0,
                               .capacity              = capacity,
                               .kv_heads              = kKVHeads,
                               .attention_head_dim    = kD,
                               .kv_dtype              = tier.dtype,
                               .kv_quant_group        = tier.quant_group,
                               .kvarn_k_bits = tier.kvarn_k > 0 ? tier.kvarn_k : 4,
                               .kvarn_v_bits = tier.kvarn_v > 0 ? tier.kvarn_v : 2,
                               .enable_mtp            = false,
                               .kv_table_rows         = 1,
                               .text_physical_page_groups = pages,
                               .linear_attention = {.layers         = 1,
                                                    .conv_channels  = 64,
                                                    .conv_width     = 3,
                                                    .value_heads    = 2,
                                                    .value_head_dim = 64,
                                                    .key_head_dim   = 64,
                                                    .slot_count     = 2,
                                                    .conv_dtype     = DType::BF16,
                                                    .recurrent_dtype = DType::FP32}})),
          backing(builder.finish(256)),
          cache(std::make_unique<PagedKVCache>(DeviceSpan{backing.p, backing.bytes},
                                               layout.text_kv)) {
        alloc = std::make_unique<PagedKVAllocation>(cache->pool().reserve(pages));
        alloc->materialize_pages(pages);
        alloc->bind_row(0);
        alloc->publish_mapping();
    }
};

void fill_history(Ctx& ctx, int n) {
    constexpr int kChunk = 1024;
    PagedKVCacheView view = ctx.cache->execution_view(*ctx.alloc);
    const PagedKVLayerView layer = view.layer_view(0);
    for (int base = 0; base < n; base += kChunk) {
        const int t = std::min(kChunk, n - base);
        std::vector<__nv_bfloat16> kh((std::size_t)t * kKVHeads * kD);
        std::vector<__nv_bfloat16> vh((std::size_t)t * kKVHeads * kD);
        for (auto& v : kh) v = __float2bfloat16(frand());
        for (auto& v : vh) v = __float2bfloat16(frand());
        std::vector<std::int32_t> pos(t);
        for (int i = 0; i < t; ++i) pos[i] = base + i;
        DeviceBuffer dk(kh.size() * 2), dv(vh.size() * 2), dp(pos.size() * 4);
        dk.copy_from_host(kh.data(), kh.size() * 2);
        dv.copy_from_host(vh.data(), vh.size() * 2);
        dp.copy_from_host(pos.data(), pos.size() * 4);
        Tensor tk(dk.p, DType::BF16, {kD, kKVHeads, t, 1});
        Tensor tv(dv.p, DType::BF16, {kD, kKVHeads, t, 1});
        Tensor tp(dp.p, DType::I32, {t, 1, 1, 1});
        detail::gqa_kv_append_launch(tk, tv, tp, layer, nullptr);
    }
    check_cuda("fill");
}

double bench_decode(Ctx& ctx, const Tier& tier, int window, int iters, std::uint32_t capacity) {
    std::vector<__nv_bfloat16> q1((std::size_t)kD * kQHeads, __float2bfloat16(0.5f));
    std::vector<__nv_bfloat16> kv1((std::size_t)kD * kKVHeads, __float2bfloat16(0.25f));
    DeviceBuffer dq(q1.size() * 2), dk(kv1.size() * 2), dv(kv1.size() * 2),
        dpos(sizeof(std::int32_t)), dout(q1.size() * 2), drow(sizeof(std::int32_t));
    dq.copy_from_host(q1.data(), q1.size() * 2);
    dk.copy_from_host(kv1.data(), kv1.size() * 2);
    dv.copy_from_host(kv1.data(), kv1.size() * 2);
    const std::int32_t pos0 = window;
    dpos.copy_from_host(&pos0, sizeof(pos0));
    const std::int32_t row0 = 0;
    drow.copy_from_host(&row0, sizeof(row0));
    Tensor tq(dq.p, DType::BF16, {kD, kQHeads, 1, 1});
    Tensor tk(dk.p, DType::BF16, {kD, kKVHeads, 1, 1});
    Tensor tv(dv.p, DType::BF16, {kD, kKVHeads, 1, 1});
    Tensor tp(dpos.p, DType::I32, {1, 1, 1, 1});
    Tensor trow(drow.p, DType::I32, {1, 1, 1, 1});
    Tensor tout(dout.p, DType::BF16, {kD, kQHeads, 1, 1});
    const GqaExecutionEnvelope envelope{(std::uint32_t)(window + 1), capacity};
    const std::size_t ws_bytes =
        ops::gqa_attention_workspace_capacity_bytes(kQHeads, tier.dtype, envelope, 1, 1, 1);
    DeviceBuffer ws(std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{ws.p, ws.bytes});

    for (int i = 0; i < 5; ++i) {
        ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kScale,
                           ctx.cache->batch_layer_view(0), envelope, workspace, tout, nullptr);
    }
    check_cuda("decode-warmup");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) {
        ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kScale,
                           ctx.cache->batch_layer_view(0), envelope, workspace, tout, nullptr);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    double ms = event_ms(a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    check_cuda("decode-timed");
    return ms * 1000.0 / iters;
}

double bench_prefill_batched(Ctx& ctx, const Tier& tier, int window, int chunk, int iters,
                             std::uint32_t capacity) {
    (void)tier;
    (void)capacity;
    std::vector<__nv_bfloat16> qh((std::size_t)kD * kQHeads * chunk, __float2bfloat16(0.5f));
    std::vector<__nv_bfloat16> kh((std::size_t)kD * kKVHeads * chunk, __float2bfloat16(0.25f));
    std::vector<std::int32_t> pos(chunk);
    for (int i = 0; i < chunk; ++i) pos[i] = window + i;
    DeviceBuffer dq(qh.size() * 2), dk(kh.size() * 2), dv(kh.size() * 2), dp(pos.size() * 4),
        dout(qh.size() * 2), drow(sizeof(std::int32_t));
    dq.copy_from_host(qh.data(), qh.size() * 2);
    dk.copy_from_host(kh.data(), kh.size() * 2);
    dv.copy_from_host(kh.data(), kh.size() * 2);
    dp.copy_from_host(pos.data(), pos.size() * 4);
    const std::int32_t row0 = 0;
    drow.copy_from_host(&row0, sizeof(row0));
    Tensor tq(dq.p, DType::BF16, {kD, kQHeads, chunk, 1});
    Tensor tk(dk.p, DType::BF16, {kD, kKVHeads, chunk, 1});
    Tensor tv(dv.p, DType::BF16, {kD, kKVHeads, chunk, 1});
    Tensor tp(dp.p, DType::I32, {chunk, 1, 1, 1});
    Tensor trow(drow.p, DType::I32, {1, 1, 1, 1});
    Tensor tout(dout.p, DType::BF16, {kD, kQHeads, chunk, 1});

    for (int i = 0; i < 2; ++i) {
        detail::gqa_attention_prompt_launch(tq, tk, tv, tp, Tensor{}, trow, kScale,
                                             ctx.cache->batch_layer_view(0), tout, nullptr);
    }
    check_cuda("prefillB-warmup");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) {
        detail::gqa_attention_prompt_launch(tq, tk, tv, tp, Tensor{}, trow, kScale,
                                             ctx.cache->batch_layer_view(0), tout, nullptr);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    double ms = event_ms(a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    check_cuda("prefillB-timed");
    return ms * 1000.0 / iters;
}

double bench_prefill(Ctx& ctx, const Tier& tier, int window, int chunk, int iters,
                     std::uint32_t capacity) {
    std::vector<__nv_bfloat16> qh((std::size_t)kD * kQHeads * chunk, __float2bfloat16(0.5f));
    std::vector<__nv_bfloat16> kh((std::size_t)kD * kKVHeads * chunk, __float2bfloat16(0.25f));
    std::vector<std::int32_t> pos(chunk);
    for (int i = 0; i < chunk; ++i) pos[i] = window + i;
    DeviceBuffer dq(qh.size() * 2), dk(kh.size() * 2), dv(kh.size() * 2), dp(pos.size() * 4),
        dout(qh.size() * 2), drow(sizeof(std::int32_t));
    dq.copy_from_host(qh.data(), qh.size() * 2);
    dk.copy_from_host(kh.data(), kh.size() * 2);
    dv.copy_from_host(kh.data(), kh.size() * 2);
    dp.copy_from_host(pos.data(), pos.size() * 4);
    const std::int32_t row0 = 0;
    drow.copy_from_host(&row0, sizeof(row0));
    Tensor tq(dq.p, DType::BF16, {kD, kQHeads, chunk, 1});
    Tensor tk(dk.p, DType::BF16, {kD, kKVHeads, chunk, 1});
    Tensor tv(dv.p, DType::BF16, {kD, kKVHeads, chunk, 1});
    Tensor tp(dp.p, DType::I32, {chunk, 1, 1, 1});
    Tensor trow(drow.p, DType::I32, {1, 1, 1, 1});
    Tensor tout(dout.p, DType::BF16, {kD, kQHeads, chunk, 1});
    const GqaExecutionEnvelope envelope{(std::uint32_t)(window + chunk), capacity};
    const std::size_t ws_bytes = ops::gqa_attention_workspace_capacity_bytes(
        kQHeads, tier.dtype, envelope, 1, chunk, chunk);
    DeviceBuffer ws(std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{ws.p, ws.bytes});

    for (int i = 0; i < 2; ++i) {
        ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kScale,
                           ctx.cache->batch_layer_view(0), envelope, workspace, tout, nullptr);
    }
    check_cuda("prefill-warmup");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) {
        ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kScale,
                           ctx.cache->batch_layer_view(0), envelope, workspace, tout, nullptr);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    double ms = event_ms(a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    check_cuda("prefill-timed");
    return ms * 1000.0 / iters;
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        out.push_back(atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return out;
}

}

int main(int argc, char** argv) {
    std::vector<int> decode_ns{8192, 32768, 131072};
    std::vector<int> prefill_ns{8192, 32768};
    std::vector<int> prefillB_ns;
    int chunk = 1024, iters = 60, pre_iters = 10;
    const char* cell_only = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (strncmp(argv[i], "--decode-n=", 11) == 0) decode_ns = parse_list(argv[i] + 11);
        else if (strncmp(argv[i], "--prefill-n=", 12) == 0) prefill_ns = parse_list(argv[i] + 12);
        else if (strncmp(argv[i], "--prefillB-n=", 13) == 0) prefillB_ns = parse_list(argv[i] + 13);
        else if (strncmp(argv[i], "--chunk=", 8) == 0) chunk = atoi(argv[i] + 8);
        else if (strncmp(argv[i], "--iters=", 8) == 0) iters = atoi(argv[i] + 8);
        else if (strncmp(argv[i], "--pre-iters=", 12) == 0) pre_iters = atoi(argv[i] + 12);
        else if (strcmp(argv[i], "--no-decode") == 0) decode_ns.clear();
        else if (strcmp(argv[i], "--no-prefill") == 0) prefill_ns.clear();
        else if (strncmp(argv[i], "--cell=", 7) == 0) cell_only = argv[i] + 7;
        else {
            std::printf("unknown arg %s\n", argv[i]);
            return 2;
        }
    }

    if (cell_only == nullptr) {
        struct Cell {
            std::string tier, mode;
            int n;
        };
        std::vector<Cell> cells;
        for (const Tier& tier : kTiers) {
            for (int n : decode_ns) cells.push_back({tier.name, "decode", n});
            for (int n : prefill_ns) cells.push_back({tier.name, "prefill", n});
            for (int n : prefillB_ns) cells.push_back({tier.name, "prefillB", n});
        }
        std::printf("%-7s %8s %12s %12s %10s\n", "tier", "window", "mode", "us/iter",
                    "GB/s|tok/s");
        fflush(stdout);
        int rc = 0;
        for (const Cell& c : cells) {
            char cell_arg[128];
            snprintf(cell_arg, sizeof(cell_arg), "--cell=%s,%s,%d", c.tier.c_str(),
                     c.mode.c_str(), c.n);
            char chunk_arg[32], iters_arg[32], pre_arg[32];
            snprintf(chunk_arg, sizeof(chunk_arg), "--chunk=%d", chunk);
            snprintf(iters_arg, sizeof(iters_arg), "--iters=%d", iters);
            snprintf(pre_arg, sizeof(pre_arg), "--pre-iters=%d", pre_iters);
            fflush(stdout);
            pid_t pid = fork();
            if (pid < 0) {
                std::printf("fork failed\n");
                return 2;
            }
            if (pid == 0) {
                execl(argv[0], argv[0], cell_arg, chunk_arg, iters_arg, pre_arg,
                      (char*)nullptr);
                _exit(127);
            }
            int status = 0;
            while (waitpid(pid, &status, 0) < 0) {}
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                std::printf("%-7s %8d %12s CHILD-FAILED status=%d\n", c.tier.c_str(), c.n,
                            c.mode.c_str(), WIFEXITED(status) ? WEXITSTATUS(status) : -1);
                fflush(stdout);
                rc = 1;
            }
        }
        return rc;
    }

    char tier_name[32] = {0}, mode[16] = {0};
    int win = 0;
    if (sscanf(cell_only, "%31[^,],%15[^,],%d", tier_name, mode, &win) != 3) {
        std::printf("bad --cell value\n");
        return 2;
    }
    const Tier* tier = nullptr;
    for (const Tier& t : kTiers) {
        if (strcmp(t.name, tier_name) == 0) { tier = &t; break; }
    }
    if (tier == nullptr) {
        std::printf("unknown tier %s\n", tier_name);
        return 2;
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device — skip\n");
        return 77;
    }

    const bool want_decode = strcmp(mode, "decode") == 0;
    const bool want_prefillB = strcmp(mode, "prefillB") == 0;
    if (!want_decode && strcmp(mode, "prefill") != 0 && !want_prefillB) {
        std::printf("unknown mode %s (want decode|prefill|prefillB)\n", mode);
        return 2;
    }
    const int n = win;
    const std::uint32_t cap =
        (std::uint32_t)(n + (want_decode ? 8 : chunk + 8));
    const std::uint32_t pages = (cap + 63) / 64;
    try {
        Ctx ctx(*tier, cap, pages);
        lcg_state = want_decode ? 0x12345678u : 0x9abcdef0u;
        fill_history(ctx, n);
        if (want_decode) {
            double us = bench_decode(ctx, *tier, n, iters, cap);
            double gbs = (double)(n + 1) * tier->bytes_per_tok / us / 1000.0;
            std::printf("%-7s %8d %12s %12.1f %10.1f\n", tier->name, n, "decode", us, gbs);
        } else if (want_prefillB) {
            double us = bench_prefill_batched(ctx, *tier, n, chunk, pre_iters, cap);
            double toks = (double)chunk / us * 1e6;
            std::printf("%-7s %8d %12s %12.1f %10.1f\n", tier->name, n, "prefillB", us, toks);
        } else {
            double us = bench_prefill(ctx, *tier, n, chunk, pre_iters, cap);
            double toks = (double)chunk / us * 1e6;
            std::printf("%-7s %8d %12s %12.1f %10.1f\n", tier->name, n, "prefill", us, toks);
        }
    } catch (const std::exception& e) {
        std::printf("%-7s %8d %12s FAILED: %s\n", tier->name, n, mode, e.what());
        return 1;
    }
    return 0;
}
