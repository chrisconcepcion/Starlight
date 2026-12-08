#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"
#include "starlight/targets/qwen3_6/decoder_state.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::targets::qwen3_6;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr int kD           = 256;
constexpr int kQHeads      = 12;
constexpr int kKVHeads     = 2;
constexpr int kChunk       = 2048;
constexpr float kAttnScale = 0.0625f;

long env_long(const char* name, long fallback) {
    const char* s = std::getenv(name);
    return (s != nullptr && *s != '\0') ? std::strtol(s, nullptr, 10) : fallback;
}

struct Runner {
    LayoutBuilder builder;
    DecoderStateLayout layout;
    DeviceBuffer backing;
    std::unique_ptr<PagedKVCache> cache;
    std::unique_ptr<PagedKVAllocation> alloc;

    explicit Runner(int pages)
        : layout(plan_decoder_state(
              builder,
              DecoderStateSpec{.full_attention_layers = 1,
                               .mtp_layers            = 0,
                               .capacity              = static_cast<std::uint32_t>(pages) * 64u,
                               .kv_heads              = kKVHeads,
                               .attention_head_dim    = kD,
                               .kv_dtype              = DType::NVFP4_G16,
                               .kv_quant_group        = 16,
                               .enable_mtp            = false,
                               .kv_table_rows         = 1,
                               .text_physical_page_groups = static_cast<std::uint32_t>(pages),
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

struct Planes {
    std::vector<std::uint8_t> kc, vc, ks, vs;
    bool operator==(const Planes& o) const { return kc == o.kc && vc == o.vc && ks == o.ks && vs == o.vs; }
};

Planes pull_planes(const PagedKVLayerView& layer, int pages) {
    const std::size_t code_elems  = 128ULL * 64 * kKVHeads * static_cast<std::size_t>(pages);
    const std::size_t scale_elems = 16ULL * 64 * kKVHeads * static_cast<std::size_t>(pages);
    Planes p;
    p.kc.resize(code_elems);
    p.vc.resize(code_elems);
    p.ks.resize(scale_elems);
    p.vs.resize(scale_elems);
    cudaMemcpy(p.kc.data(), layer.k_pages.data, code_elems, cudaMemcpyDeviceToHost);
    cudaMemcpy(p.vc.data(), layer.v_pages.data, code_elems, cudaMemcpyDeviceToHost);
    cudaMemcpy(p.ks.data(), layer.k_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);
    cudaMemcpy(p.vs.data(), layer.v_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);
    return p;
}

std::size_t diff_bytes(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    std::size_t n = 0;
    const std::size_t m = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < m; ++i) { n += (a[i] != b[i]); }
    return n + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device -- skip\n");
        return 77;
    }
    const int tokens = static_cast<int>(env_long("NVFP4_DET_TOKENS", 41098));
    const int reps   = static_cast<int>(env_long("NVFP4_DET_REPS", 24));
    const std::uint32_t seed = static_cast<std::uint32_t>(env_long("NVFP4_DET_SEED", 20261011));
    const int pages  = (tokens + 1 + 4 + 63) / 64 + 1;
    std::printf("nvfp4_attention_determinism: tokens=%d reps=%d pages=%d seed=%u\n", tokens, reps, pages, seed);

    Runner runner(pages);
    PagedKVCache& cache      = *runner.cache;
    PagedKVAllocation& alloc = *runner.alloc;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    const std::size_t kv_row = static_cast<std::size_t>(kKVHeads) * kD;
    std::vector<__nv_bfloat16> k_host(static_cast<std::size_t>(tokens + 8) * kv_row);
    std::vector<__nv_bfloat16> v_host(k_host.size());
    for (std::size_t i = 0; i < k_host.size(); ++i) {
        k_host[i] = __float2bfloat16(dist(rng));
        v_host[i] = __float2bfloat16(dist(rng));
    }
    const std::size_t q_chunk_elems = static_cast<std::size_t>(kD) * kQHeads * kChunk;
    std::vector<__nv_bfloat16> q_host(q_chunk_elems);
    for (auto& v : q_host) { v = __float2bfloat16(dist(rng)); }
    std::vector<std::int32_t> pos_host(static_cast<std::size_t>(tokens + 8));
    for (std::size_t i = 0; i < pos_host.size(); ++i) { pos_host[i] = static_cast<std::int32_t>(i); }

    DeviceBuffer d_k(k_host.size() * 2), d_v(v_host.size() * 2), d_q(q_host.size() * 2), d_pos(pos_host.size() * 4);
    d_k.copy_from_host(k_host.data(), k_host.size() * 2);
    d_v.copy_from_host(v_host.data(), v_host.size() * 2);
    d_q.copy_from_host(q_host.data(), q_host.size() * 2);
    d_pos.copy_from_host(pos_host.data(), pos_host.size() * 4);
    DeviceBuffer d_row(sizeof(std::int32_t));
    const std::int32_t row0 = 0;
    d_row.copy_from_host(&row0, sizeof(row0));
    DeviceBuffer d_out(q_chunk_elems * 2);

    std::size_t ws_bytes = 256;
    for (int c0 = 0; c0 < tokens; c0 += kChunk) {
        const int t = std::min(kChunk, tokens - c0);
        const GqaExecutionEnvelope env{static_cast<std::uint32_t>(c0 + 1), static_cast<std::uint32_t>(c0 + t)};
        ws_bytes = std::max(ws_bytes, ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::NVFP4_G16, env, 1, t, t));
    }
    for (int t : {1, 4}) {
        const GqaExecutionEnvelope env{static_cast<std::uint32_t>(tokens + 1), static_cast<std::uint32_t>(tokens + t)};
        ws_bytes = std::max(ws_bytes, ops::gqa_attention_workspace_capacity_bytes(kQHeads, DType::NVFP4_G16, env, 1, t, t));
    }
    DeviceBuffer ws(ws_bytes);
    WorkspaceArena workspace(DeviceSpan{ws.p, ws.bytes});

    const PagedKVBatchLayerView bview = cache.batch_layer_view(0);
    const std::size_t n_chunks = static_cast<std::size_t>((tokens + kChunk - 1) / kChunk);
    std::vector<std::vector<std::uint16_t>> ref_out(n_chunks);
    Planes ref_planes;

    auto run_chunk = [&](int c0, int t, std::vector<std::uint16_t>& host_out) {
        Tensor tq(d_q.p, DType::BF16, {kD, kQHeads, t, 1});
        Tensor tk(static_cast<std::uint8_t*>(d_k.p) + static_cast<std::size_t>(c0) * kv_row * 2, DType::BF16,
                  {kD, kKVHeads, t, 1});
        Tensor tv(static_cast<std::uint8_t*>(d_v.p) + static_cast<std::size_t>(c0) * kv_row * 2, DType::BF16,
                  {kD, kKVHeads, t, 1});
        Tensor tp(static_cast<std::uint8_t*>(d_pos.p) + static_cast<std::size_t>(c0) * 4, DType::I32, {t, 1, 1, 1});
        Tensor trow(d_row.p, DType::I32, {1, 1, 1, 1});
        Tensor tout(d_out.p, DType::BF16, {kD, kQHeads, t, 1});
        const GqaExecutionEnvelope env{static_cast<std::uint32_t>(c0 + 1), static_cast<std::uint32_t>(c0 + t)};
        workspace.reset();
        ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kAttnScale, bview, env, workspace, tout, nullptr);
        cudaDeviceSynchronize();
        host_out.resize(static_cast<std::size_t>(kD) * kQHeads * t);
        cudaMemcpy(host_out.data(), d_out.p, host_out.size() * 2, cudaMemcpyDeviceToHost);
    };

    int first_bad_rep = -1;
    std::size_t bad_total = 0;
    for (int rep = 0; rep < reps; ++rep) {
        int bad_chunks = 0;
        std::size_t bad_bytes = 0;
        int first_bad_chunk = -1;
        std::vector<std::uint16_t> out;
        for (int c0 = 0, ci = 0; c0 < tokens; c0 += kChunk, ++ci) {
            const int t = std::min(kChunk, tokens - c0);
            run_chunk(c0, t, out);
            if (rep == 0) {
                ref_out[ci] = out;
            } else if (std::memcmp(out.data(), ref_out[ci].data(), out.size() * 2) != 0) {
                std::size_t nd = 0;
                for (std::size_t i = 0; i < out.size(); ++i) { nd += (out[i] != ref_out[ci][i]); }
                if (first_bad_chunk < 0) { first_bad_chunk = ci; }
                ++bad_chunks;
                bad_bytes += nd * 2;
            }
        }
        const Planes planes = pull_planes(cache.execution_view(alloc).layer_view(0), pages);
        std::size_t plane_bad = 0;
        if (rep == 0) {
            ref_planes = planes;
        } else if (!(planes == ref_planes)) {
            plane_bad = diff_bytes(planes.kc, ref_planes.kc) + diff_bytes(planes.vc, ref_planes.vc) +
                        diff_bytes(planes.ks, ref_planes.ks) + diff_bytes(planes.vs, ref_planes.vs);
        }
        if (bad_chunks > 0 || plane_bad > 0) {
            std::printf("DIFF prefill replay %d: %d/%zu chunks differ (first chunk %d, %zu output bytes), cache planes differ in %zu bytes\n",
                        rep, bad_chunks, n_chunks, first_bad_chunk, bad_bytes, plane_bad);
            if (first_bad_rep < 0) { first_bad_rep = rep; }
            ++bad_total;
        }
    }
    std::printf("prefill: %d/%d replays differ from replay 0\n", static_cast<int>(bad_total), reps - 1);
    check(bad_total == 0, "chunked NVFP4 prefill replays are byte-identical (outputs and cache planes)");

    for (int t : {1, 4}) {
        std::vector<std::uint16_t> ref, out;
        int bad = 0;
        for (int rep = 0; rep < reps * 8; ++rep) {
            Tensor tq(d_q.p, DType::BF16, {kD, kQHeads, t, 1});
            Tensor tk(static_cast<std::uint8_t*>(d_k.p) + static_cast<std::size_t>(tokens) * kv_row * 2, DType::BF16,
                      {kD, kKVHeads, t, 1});
            Tensor tv(static_cast<std::uint8_t*>(d_v.p) + static_cast<std::size_t>(tokens) * kv_row * 2, DType::BF16,
                      {kD, kKVHeads, t, 1});
            Tensor tp(static_cast<std::uint8_t*>(d_pos.p) + static_cast<std::size_t>(tokens) * 4, DType::I32, {t, 1, 1, 1});
            Tensor trow(d_row.p, DType::I32, {1, 1, 1, 1});
            Tensor tout(d_out.p, DType::BF16, {kD, kQHeads, t, 1});
            const GqaExecutionEnvelope env{static_cast<std::uint32_t>(tokens + 1), static_cast<std::uint32_t>(tokens + t)};
            workspace.reset();
            ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kAttnScale, bview, env, workspace, tout, nullptr);
            cudaDeviceSynchronize();
            out.resize(static_cast<std::size_t>(kD) * kQHeads * t);
            cudaMemcpy(out.data(), d_out.p, out.size() * 2, cudaMemcpyDeviceToHost);
            if (rep == 0) {
                ref = out;
            } else if (out != ref) {
                ++bad;
            }
        }
        std::printf("decode/verify T=%d: %d/%d replays differ from replay 0\n", t, bad, reps * 8 - 1);
        check(bad == 0, t == 1 ? "NVFP4 decode (T=1) replays are byte-identical" : "NVFP4 verify (T=4) replays are byte-identical");
    }

    check(cudaGetLastError() == cudaSuccess, "no CUDA error");
    if (failures == 0) {
        std::printf("nvfp4_attention_determinism: ALL IDENTICAL\n");
        return 0;
    }
    std::printf("nvfp4_attention_determinism: %d FAILURES\n", failures);
    return 1;
}
