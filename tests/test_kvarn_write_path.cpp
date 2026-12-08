#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/kvarn_workspace.h"
#include "ops/kvarn/kvarn_codec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::ops::kvarn;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr int kD     = 256;
constexpr int kG     = 64;
constexpr int kHeads = 2;
constexpr int kPages = 4;
constexpr int kLayer = 0;

float snr_db(const float* a, const float* b, int n) {
    double sig = 0, noise = 0;
    for (int i = 0; i < n; ++i) {
        sig += double(a[i]) * double(a[i]);
        noise += double(a[i] - b[i]) * double(a[i] - b[i]);
    }
    return static_cast<float>(10.0 * std::log10(sig / (noise + 1e-30)));
}

double cosine(const float* a, const float* b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(na * nb + 1e-30);
}

struct Pool {
    DeviceBuffer k_codes;
    DeviceBuffer v_codes;
    DeviceBuffer scales;
    DeviceBuffer block_table;
    DeviceBuffer k_in;
    DeviceBuffer v_in;
    DeviceBuffer pos;
    WorkspaceArena arena;
    KvarnSequenceWorkspace ws;

    Pool()
        : k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kHeads * kPages),
          v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kHeads * kPages),
          scales(static_cast<std::size_t>(1 * kHeads * kPages * kKvarnScalesPerTile) * 2 ),
          block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t)),
          k_in(static_cast<std::size_t>(kD * kHeads * kG * 2) * 2),
          v_in(static_cast<std::size_t>(kD * kHeads * kG * 2) * 2),
          pos(static_cast<std::size_t>(kG * 2) * sizeof(std::int32_t)),
          arena(8ULL * 1024 * 1024) {
        k_codes.fill(0);
        v_codes.fill(0);
        scales.fill(0);
        std::vector<std::int32_t> table(kPages);
        for (int i = 0; i < kPages; ++i) { table[static_cast<std::size_t>(i)] = i; }
        block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));
        kvarn_bind_sequence_workspace(ws, arena, 1, kHeads, false);
    }

    PagedKVLayerView view() {
        PagedKVLayerView cache;
        cache.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kHeads, kPages});
        cache.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kHeads, kPages});
        cache.kvarn_scale_pages = Tensor(scales.p, DType::FP16, {1, kHeads, kPages, kKvarnScalesPerTile});
        cache.block_table       = Tensor(block_table.p, DType::I32, {kPages});
        cache.head_dim          = kD;
        cache.num_kv_heads      = kHeads;
        cache.dtype             = DType::KVARN_K4V2;
        cache.quant_group       = 64;
        return cache;
    }
};

void random_kv(std::mt19937& rng, int tokens, std::vector<float>& k_f, std::vector<float>& v_f,
               std::vector<__nv_bfloat16>& k_bf, std::vector<__nv_bfloat16>& v_bf) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    const int n = kD * kHeads * tokens;
    k_f.resize(static_cast<std::size_t>(n));
    v_f.resize(static_cast<std::size_t>(n));
    k_bf.resize(static_cast<std::size_t>(n));
    v_bf.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        k_f[static_cast<std::size_t>(i)]  = dist(rng);
        v_f[static_cast<std::size_t>(i)]  = dist(rng);
        k_bf[static_cast<std::size_t>(i)] = __float2bfloat16(k_f[static_cast<std::size_t>(i)]);
        v_bf[static_cast<std::size_t>(i)] = __float2bfloat16(v_f[static_cast<std::size_t>(i)]);
        k_f[static_cast<std::size_t>(i)]  = __bfloat162float(k_bf[static_cast<std::size_t>(i)]);
        v_f[static_cast<std::size_t>(i)]  = __bfloat162float(v_bf[static_cast<std::size_t>(i)]);
    }
}

void gather_k_tile(const std::vector<float>& k_f, int heads, int tokens, int head,
                   int base, std::vector<float>& tile) {
    tile.assign(static_cast<std::size_t>(kD * kG), 0.0f);
    for (int t = 0; t < kG && base + t < tokens; ++t) {
        for (int d = 0; d < kD; ++d) {
            const int src = d + kD * (head + heads * (base + t));
            tile[static_cast<std::size_t>(d * kG + t)] = k_f[static_cast<std::size_t>(src)];
        }
    }
}

void gather_v_tile(const std::vector<float>& v_f, int heads, int tokens, int head,
                   int base, std::vector<float>& tile) {
    tile.assign(static_cast<std::size_t>(kG * kD), 0.0f);
    for (int t = 0; t < kG && base + t < tokens; ++t) {
        for (int d = 0; d < kD; ++d) {
            const int src = d + kD * (head + heads * (base + t));
            tile[static_cast<std::size_t>(t * kD + d)] = v_f[static_cast<std::size_t>(src)];
        }
    }
}

void check_committed_head(Pool& pool, int head, int phys_page, const std::vector<float>& k_orig,
                          const std::vector<float>& v_orig, const char* tag) {
    std::vector<std::uint8_t> qk(kKvarnKCodeBytes);
    std::vector<std::uint8_t> qv(kKvarnVCodeBytes);
    pool.k_codes.copy_to_host(qk.data(), kKvarnKCodeBytes,
                              (static_cast<std::size_t>(head) +
                               static_cast<std::size_t>(phys_page) * kHeads) *
                                  kKvarnKCodeBytes);
    pool.v_codes.copy_to_host(qv.data(), kKvarnVCodeBytes,
                              (static_cast<std::size_t>(head) +
                               static_cast<std::size_t>(phys_page) * kHeads) *
                                  kKvarnVCodeBytes);

    std::vector<__half> scale_host(static_cast<std::size_t>(1 * kHeads * kPages * kKvarnScalesPerTile));
    pool.scales.copy_to_host(scale_host.data(), scale_host.size() * sizeof(__half) );
    auto scale = [&](int field) {
        const int idx = field + kKvarnScalesPerTile * (kLayer + 1 * (head + kHeads * phys_page));
        return __half2float(scale_host[static_cast<std::size_t>(idx)]);
    };

    KvarnKTile kt;
    kt.D = kD;
    kt.G = kG;
    kt.q_packed = qk;
    kt.s_col_K.resize(kD);
    kt.zp_K.resize(kD);
    kt.s_row_K.resize(kG);
    for (int i = 0; i < kD; ++i) {
        kt.s_col_K[static_cast<std::size_t>(i)] = scale(i);
        kt.zp_K[static_cast<std::size_t>(i)]    = scale(256 + i);
    }
    for (int i = 0; i < kG; ++i) { kt.s_row_K[static_cast<std::size_t>(i)] = scale(512 + i); }

    KvarnVTile vt;
    vt.G = kG;
    vt.D = kD;
    vt.q_packed = qv;
    vt.s_col_V.resize(kD);
    vt.zp_V.resize(kG);
    vt.s_row_V.resize(kG);
    for (int i = 0; i < kD; ++i) { vt.s_col_V[static_cast<std::size_t>(i)] = scale(576 + i); }
    for (int i = 0; i < kG; ++i) {
        vt.zp_V[static_cast<std::size_t>(i)]    = scale(832 + i);
        vt.s_row_V[static_cast<std::size_t>(i)] = scale(1088 + i);
    }

    std::vector<float> k_deq(kD * kG);
    std::vector<float> v_deq(kG * kD);
    dequantize_k_tile(kt, k_deq.data());
    dequantize_v_tile(vt, v_deq.data());

    const float k_snr = snr_db(k_orig.data(), k_deq.data(), kD * kG);
    const float v_snr = snr_db(v_orig.data(), v_deq.data(), kG * kD);
    const double k_cos = cosine(k_orig.data(), k_deq.data(), kD * kG);
    const double v_cos = cosine(v_orig.data(), v_deq.data(), kG * kD);
    std::printf("  %s head %d page %d  K SNR=%.2f dB cos=%.4f  V SNR=%.2f dB cos=%.4f\n", tag,
                head, phys_page, k_snr, k_cos, v_snr, v_cos);
    check(k_snr > 20.5f, "K SNR below tile-codec envelope");
    check(k_cos > 0.99, "K cosine below tile-codec envelope");
    check(v_snr > 4.5f, "V SNR below tile-codec envelope");
    check(v_cos > 0.85, "V cosine below tile-codec envelope");
}

void upload_tokens(Pool& pool, const std::vector<__nv_bfloat16>& k_bf,
                   const std::vector<__nv_bfloat16>& v_bf, const std::vector<std::int32_t>& host_pos,
                   int tokens) {
    pool.k_in.copy_from_host(k_bf.data(), static_cast<std::size_t>(kD * kHeads * tokens) * 2);
    pool.v_in.copy_from_host(v_bf.data(), static_cast<std::size_t>(kD * kHeads * tokens) * 2);
    pool.pos.copy_from_host(host_pos.data(), static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
}

void test_full_page_roundtrip(std::mt19937& rng) {
    std::printf("round-trip 64-token commit\n");
    Pool pool;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, kG, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> host_pos(kG);
    for (int i = 0; i < kG; ++i) { host_pos[static_cast<std::size_t>(i)] = i; }
    upload_tokens(pool, k_bf, v_bf, host_pos, kG);
    Tensor k(pool.k_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor v(pool.v_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor p(pool.pos.p, DType::I32, {kG});
    gqa_kv_append_kvarn_and_commit(k, v, p, pool.ws.text[0], pool.ws, pool.view(), kLayer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == 0, "full page should commit and clear tail");
    for (int h = 0; h < kHeads; ++h) {
        std::vector<float> kt, vt;
        gather_k_tile(k_f, kHeads, kG, h, 0, kt);
        gather_v_tile(v_f, kHeads, kG, h, 0, vt);
        check_committed_head(pool, h, 0, kt, vt, "full");
    }
}

void test_split_32_32(std::mt19937& rng) {
    std::printf("boundary 32+32\n");
    Pool pool;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, kG, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> all_pos(kG);
    for (int i = 0; i < kG; ++i) { all_pos[static_cast<std::size_t>(i)] = i; }
    upload_tokens(pool, k_bf, v_bf, all_pos, kG);

    std::vector<std::int32_t> pos1(32);
    for (int i = 0; i < 32; ++i) { pos1[static_cast<std::size_t>(i)] = i; }
    pool.pos.copy_from_host(pos1.data(), 32 * sizeof(std::int32_t));
    Tensor k(pool.k_in.p, DType::BF16, {kD, kHeads, 32});
    Tensor v(pool.v_in.p, DType::BF16, {kD, kHeads, 32});
    Tensor p(pool.pos.p, DType::I32, {32});
    gqa_kv_append_kvarn_and_commit(k, v, p, pool.ws.text[0], pool.ws, pool.view(), kLayer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == 32, "first 32 tokens stay in the workspace");
    check(pool.ws.text[0].tile_page == 0, "partial tile is page 0");

    std::vector<std::uint8_t> before(kKvarnKCodeBytes);
    pool.k_codes.copy_to_host(before.data(), kKvarnKCodeBytes, 0);

    std::vector<std::int32_t> pos2(32);
    for (int i = 0; i < 32; ++i) { pos2[static_cast<std::size_t>(i)] = 32 + i; }
    Tensor k2(static_cast<char*>(pool.k_in.p) + 32 * kD * kHeads * 2, DType::BF16,
              {kD, kHeads, 32});
    Tensor v2(static_cast<char*>(pool.v_in.p) + 32 * kD * kHeads * 2, DType::BF16,
              {kD, kHeads, 32});
    pool.pos.copy_from_host(pos2.data(), 32 * sizeof(std::int32_t));
    Tensor p2(pool.pos.p, DType::I32, {32});
    gqa_kv_append_kvarn_and_commit(k2, v2, p2, pool.ws.text[0], pool.ws, pool.view(), kLayer,
                                  nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == 0, "32+32 should commit exactly one tile");

    std::vector<std::uint8_t> after(kKvarnKCodeBytes);
    pool.k_codes.copy_to_host(after.data(), kKvarnKCodeBytes, 0);
    check(before != after, "commit must write packed K codes for page 0");

    for (int h = 0; h < kHeads; ++h) {
        std::vector<float> kt, vt;
        gather_k_tile(k_f, kHeads, kG, h, 0, kt);
        gather_v_tile(v_f, kHeads, kG, h, 0, vt);
        check_committed_head(pool, h, 0, kt, vt, "split");
    }
}

void test_trim_partial(std::mt19937& rng) {
    std::printf("trim discards partial tile\n");
    Pool pool;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, kG * 2, k_f, v_f, k_bf, v_bf);

    std::vector<std::int32_t> pos(kG * 2);
    for (int i = 0; i < kG * 2; ++i) { pos[static_cast<std::size_t>(i)] = i; }
    upload_tokens(pool, k_bf, v_bf, pos, kG * 2);
    Tensor k(pool.k_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor v(pool.v_in.p, DType::BF16, {kD, kHeads, kG});
    pool.pos.copy_from_host(pos.data(), kG * sizeof(std::int32_t));
    Tensor p(pool.pos.p, DType::I32, {kG});
    gqa_kv_append_kvarn_and_commit(k, v, p, pool.ws.text[0], pool.ws, pool.view(), kLayer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint8_t> packed0(kKvarnKCodeBytes * kHeads);
    pool.k_codes.copy_to_host(packed0.data(), packed0.size(), 0);

    std::vector<std::int32_t> pos_tail(20);
    for (int i = 0; i < 20; ++i) { pos_tail[static_cast<std::size_t>(i)] = kG + i; }
    Tensor k_tail(static_cast<char*>(pool.k_in.p) + kG * kD * kHeads * 2, DType::BF16,
                  {kD, kHeads, 20});
    Tensor v_tail(static_cast<char*>(pool.v_in.p) + kG * kD * kHeads * 2, DType::BF16,
                  {kD, kHeads, 20});
    pool.pos.copy_from_host(pos_tail.data(), 20 * sizeof(std::int32_t));
    Tensor p_tail(pool.pos.p, DType::I32, {20});
    gqa_kv_append_kvarn_and_commit(k_tail, v_tail, p_tail, pool.ws.text[0], pool.ws, pool.view(),
                                  kLayer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == 20, "20 tokens should sit in the tail");

    gqa_kvarn_discard_partial(pool.ws.text[0]);
    check(pool.ws.text[0].tail_count == 0, "trim clears the partial tile");

    std::vector<std::uint8_t> packed1(kKvarnKCodeBytes * kHeads);
    pool.k_codes.copy_to_host(packed1.data(), packed1.size(), 0);
    check(packed0 == packed1, "trim must not rewrite packed page 0");

    std::vector<std::int32_t> pos2(kG);
    for (int i = 0; i < kG; ++i) { pos2[static_cast<std::size_t>(i)] = kG + i; }
    Tensor k2(static_cast<char*>(pool.k_in.p) + kG * kD * kHeads * 2, DType::BF16,
              {kD, kHeads, kG});
    Tensor v2(static_cast<char*>(pool.v_in.p) + kG * kD * kHeads * 2, DType::BF16,
              {kD, kHeads, kG});
    pool.pos.copy_from_host(pos2.data(), kG * sizeof(std::int32_t));
    Tensor p2(pool.pos.p, DType::I32, {kG});
    gqa_kv_append_kvarn_and_commit(k2, v2, p2, pool.ws.text[0], pool.ws, pool.view(), kLayer,
                                  nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == 0, "second full page commits");

    pool.k_codes.copy_to_host(packed1.data(), packed1.size(), 0);
    check(packed0 == packed1, "page 0 packed codes stay identical after later commit");

    for (int h = 0; h < kHeads; ++h) {
        std::vector<float> kt, vt;
        gather_k_tile(k_f, kHeads, kG * 2, h, kG, kt);
        gather_v_tile(v_f, kHeads, kG * 2, h, kG, vt);
        check_committed_head(pool, h, 1, kt, vt, "after-trim");
    }
}

}

void test_stale_workspace_reset(std::mt19937& rng) {
    std::printf("stale workspace reset (request boundary)\n");
    Pool pool;

    const int n_a = kG + kG / 2;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, n_a, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> pos_a(static_cast<std::size_t>(n_a));
    for (int i = 0; i < n_a; ++i) { pos_a[static_cast<std::size_t>(i)] = i; }
    upload_tokens(pool, k_bf, v_bf, pos_a, n_a);
    Tensor k(pool.k_in.p, DType::BF16, {kD, kHeads, n_a});
    Tensor v(pool.v_in.p, DType::BF16, {kD, kHeads, n_a});
    Tensor p(pool.pos.p, DType::I32, {n_a});
    gqa_kv_append_kvarn_and_commit(k, v, p, pool.ws.text[0], pool.ws, pool.view(), kLayer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == kG / 2, "request A leaves a partial page-1 tile");
    check(pool.ws.text[0].tile_page == 1, "partial tile is page 1");

    gqa_kvarn_reset_inflight(pool.ws, true);
    check(pool.ws.text[0].tail_count == 0 && pool.ws.text[0].tile_page < 0,
          "reset clears the stale partial tile");

    std::vector<float> k2_f, v2_f;
    std::vector<__nv_bfloat16> k2_bf, v2_bf;
    random_kv(rng, kG, k2_f, v2_f, k2_bf, v2_bf);
    std::vector<std::int32_t> pos_b(kG);
    for (int i = 0; i < kG; ++i) { pos_b[static_cast<std::size_t>(i)] = i; }
    upload_tokens(pool, k2_bf, v2_bf, pos_b, kG);
    Tensor k2(pool.k_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor v2(pool.v_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor p2(pool.pos.p, DType::I32, {kG});
    gqa_kv_append_kvarn_and_commit(k2, v2, p2, pool.ws.text[0], pool.ws, pool.view(), kLayer,
                                  nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(pool.ws.text[0].tail_count == 0, "request B's page commits cleanly");
    std::vector<float> kt_tile, vt_tile;
    gather_k_tile(k2_f, kHeads, kG, 0, 0, kt_tile);
    gather_v_tile(v2_f, kHeads, kG, 0, 0, vt_tile);
    check_committed_head(pool, 0, 0, kt_tile, vt_tile, "after reset");
}

void test_warmup_all_layers_then_reset(std::mt19937& rng) {
    std::printf("warmup 16 layers + MTP then reset (T16 sequence)\n");
    constexpr int kLayers = 16;
    DeviceBuffer k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kHeads * kPages);
    DeviceBuffer v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kHeads * kPages);
    DeviceBuffer scales(static_cast<std::size_t>(kLayers * kHeads * kPages * kKvarnScalesPerTile) *
                        sizeof(float));
    DeviceBuffer block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    DeviceBuffer k_in(static_cast<std::size_t>(kD * kHeads * (kG + 16)) * 2);
    DeviceBuffer v_in(static_cast<std::size_t>(kD * kHeads * (kG + 16)) * 2);
    DeviceBuffer pos(static_cast<std::size_t>(kG + 16) * sizeof(std::int32_t));
    WorkspaceArena arena(32ULL * 1024 * 1024);
    k_codes.fill(0);
    v_codes.fill(0);
    scales.fill(0);
    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) { table[static_cast<std::size_t>(i)] = i; }
    block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    KvarnSequenceWorkspace ws;
    kvarn_bind_sequence_workspace(ws, arena, kLayers, kHeads, true);

    auto view_for = [&](int layer) {
        PagedKVLayerView cache;
        cache.k_pages = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kHeads, kPages});
        cache.v_pages = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kHeads, kPages});
        cache.kvarn_scale_pages =
            Tensor(scales.p, DType::FP16, {kLayers, kHeads, kPages, kKvarnScalesPerTile});
        cache.block_table  = Tensor(block_table.p, DType::I32, {kPages});
        cache.head_dim     = kD;
        cache.num_kv_heads = kHeads;
        cache.dtype        = DType::KVARN_K4V2;
        cache.quant_group  = 64;
        cache.kvarn_layer  = layer;
        return cache;
    };

    const int n_a = kG + 16;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, n_a, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> pos_a(static_cast<std::size_t>(n_a));
    for (int i = 0; i < n_a; ++i) { pos_a[static_cast<std::size_t>(i)] = i; }
    k_in.copy_from_host(k_bf.data(), static_cast<std::size_t>(kD * kHeads * n_a) * 2);
    v_in.copy_from_host(v_bf.data(), static_cast<std::size_t>(kD * kHeads * n_a) * 2);
    pos.copy_from_host(pos_a.data(), static_cast<std::size_t>(n_a) * sizeof(std::int32_t));
    Tensor k(k_in.p, DType::BF16, {kD, kHeads, n_a});
    Tensor v(v_in.p, DType::BF16, {kD, kHeads, n_a});
    Tensor p(pos.p, DType::I32, {n_a});
    for (int layer = 0; layer < kLayers; ++layer) {
        gqa_kv_append_kvarn_and_commit(k, v, p, ws.text[static_cast<std::size_t>(layer)], ws,
                                       view_for(layer), layer, nullptr);
    }
    gqa_kv_append_kvarn_and_commit(k, v, p, ws.mtp, ws, view_for(0), 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.text[15].tile_page == 1 && ws.text[15].tail_count == 16, "text layer 15 has page-1 tail");
    check(ws.mtp.tile_page == 1 && ws.mtp.tail_count == 16, "MTP has page-1 tail");

    std::vector<std::int32_t> pos0(1, 0);
    pos.copy_from_host(pos0.data(), sizeof(std::int32_t));
    Tensor k1(k_in.p, DType::BF16, {kD, kHeads, 1});
    Tensor v1(v_in.p, DType::BF16, {kD, kHeads, 1});
    Tensor p0(pos.p, DType::I32, {1});
    gqa_kv_append_kvarn_and_commit(k1, v1, p0, ws.text[15], ws, view_for(15), 15, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.text[15].tile_page == 0 && ws.text[15].tail_count == 1,
          "append from 0 drops the page-1 tail and starts page 0");

    gqa_kvarn_reset_inflight(ws, true);
    check(ws.text[15].tail_count == 0 && ws.text[15].tile_page < 0, "reset clears text layer 15");
    check(ws.mtp.tail_count == 0 && ws.mtp.tile_page < 0, "reset clears MTP");
    gqa_kvarn_reset_inflight(ws, true);
    check(ws.text[0].tail_count == 0 && ws.mtp.tail_count == 0, "reset is a no-op when empty");

    const int n_b = kG + 3;
    std::vector<float> k2_f, v2_f;
    std::vector<__nv_bfloat16> k2_bf, v2_bf;
    random_kv(rng, n_b, k2_f, v2_f, k2_bf, v2_bf);
    std::vector<std::int32_t> pos_b(static_cast<std::size_t>(n_b));
    for (int i = 0; i < n_b; ++i) { pos_b[static_cast<std::size_t>(i)] = i; }
    k_in.copy_from_host(k2_bf.data(), static_cast<std::size_t>(kD * kHeads * n_b) * 2);
    v_in.copy_from_host(v2_bf.data(), static_cast<std::size_t>(kD * kHeads * n_b) * 2);
    pos.copy_from_host(pos_b.data(), static_cast<std::size_t>(n_b) * sizeof(std::int32_t));
    Tensor k2(k_in.p, DType::BF16, {kD, kHeads, n_b});
    Tensor v2(v_in.p, DType::BF16, {kD, kHeads, n_b});
    Tensor p2(pos.p, DType::I32, {n_b});
    for (int layer = 0; layer < kLayers; ++layer) {
        gqa_kv_append_kvarn_and_commit(k2, v2, p2, ws.text[static_cast<std::size_t>(layer)], ws,
                                       view_for(layer), layer, nullptr);
    }
    gqa_kv_append_kvarn_and_commit(k2, v2, p2, ws.mtp, ws, view_for(0), 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.text[15].tail_count == 3 && ws.text[15].tile_page == 1,
          "67-token re-prefill commits page 0 and leaves a 3-token tail");
    check(ws.mtp.tail_count == 3, "MTP 67-token re-prefill tail");
}

void test_mtp_redo_preserves_text_tail(std::mt19937& rng) {
    std::printf("MTP second pass from 0 preserves text tail\n");
    DeviceBuffer k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kHeads * kPages);
    DeviceBuffer v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kHeads * kPages);
    DeviceBuffer scales(static_cast<std::size_t>(kHeads * kPages * kKvarnScalesPerTile) * 2 );
    DeviceBuffer block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    DeviceBuffer k_in(static_cast<std::size_t>(kD * kHeads * (kG + 3)) * 2);
    DeviceBuffer v_in(static_cast<std::size_t>(kD * kHeads * (kG + 3)) * 2);
    DeviceBuffer pos(static_cast<std::size_t>(kG + 3) * sizeof(std::int32_t));
    WorkspaceArena arena(32ULL * 1024 * 1024);
    k_codes.fill(0);
    v_codes.fill(0);
    scales.fill(0);
    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) { table[static_cast<std::size_t>(i)] = i; }
    block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    KvarnSequenceWorkspace ws;
    kvarn_bind_sequence_workspace(ws, arena, 1, kHeads, true);
    PagedKVLayerView cache;
    cache.k_pages = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kHeads, kPages});
    cache.v_pages = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kHeads, kPages});
    cache.kvarn_scale_pages =
        Tensor(scales.p, DType::FP16, {1, kHeads, kPages, kKvarnScalesPerTile});
    cache.block_table  = Tensor(block_table.p, DType::I32, {kPages});
    cache.head_dim     = kD;
    cache.num_kv_heads = kHeads;
    cache.dtype        = DType::KVARN_K4V2;
    cache.quant_group  = 64;
    cache.kvarn_layer  = 0;

    const int n = kG + 3;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, n, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) { pos_h[static_cast<std::size_t>(i)] = i; }
    k_in.copy_from_host(k_bf.data(), static_cast<std::size_t>(kD * kHeads * n) * 2);
    v_in.copy_from_host(v_bf.data(), static_cast<std::size_t>(kD * kHeads * n) * 2);
    pos.copy_from_host(pos_h.data(), static_cast<std::size_t>(n) * sizeof(std::int32_t));
    Tensor k(k_in.p, DType::BF16, {kD, kHeads, n});
    Tensor v(v_in.p, DType::BF16, {kD, kHeads, n});
    Tensor p(pos.p, DType::I32, {n});
    gqa_kv_append_kvarn_and_commit(k, v, p, ws.text[0], ws, cache, 0, nullptr);
    gqa_kv_append_kvarn_and_commit(k, v, p, ws.mtp, ws, cache, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.text[0].tile_page == 1 && ws.text[0].tail_count == 3, "text has page-1 tail");
    check(ws.mtp.tile_page == 1 && ws.mtp.tail_count == 3, "mtp has page-1 tail");

    gqa_kv_append_kvarn_and_commit(k, v, p, ws.mtp, ws, cache, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.mtp.tail_count == 3 && ws.mtp.tile_page == 1,
          "second MTP pass from 0 drops the stale tail and rewrites");
    check(ws.text[0].tail_count == 3 && ws.text[0].tile_page == 1, "text tail unchanged by MTP redo");

    gqa_kvarn_rewind_to_token_count(ws, 0, true);
    check(ws.mtp.tail_count == 0 && ws.mtp.tile_page < 0, "mtp rewind(0) clears MTP");
    check(ws.text[0].tail_count == 3 && ws.text[0].tile_page == 1,
          "mtp rewind(0) must not clear the text tail");

    gqa_kv_append_kvarn_and_commit(k, v, p, ws.mtp, ws, cache, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.mtp.tail_count == 3 && ws.mtp.tile_page == 1, "MTP redo from 0 after rewind");
    check(ws.text[0].tail_count == 3, "text tail still intact after MTP redo");
}

void test_hydrate_after_page_cross(std::mt19937& rng) {
    std::printf("hydrate committed page after speculative page-cross\n");
    DeviceBuffer k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kHeads * kPages);
    DeviceBuffer v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kHeads * kPages);
    DeviceBuffer scales(static_cast<std::size_t>(kHeads * kPages * kKvarnScalesPerTile) * 2 );
    DeviceBuffer block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    DeviceBuffer k_in(static_cast<std::size_t>(kD * kHeads * (kG + 4)) * 2);
    DeviceBuffer v_in(static_cast<std::size_t>(kD * kHeads * (kG + 4)) * 2);
    DeviceBuffer pos(static_cast<std::size_t>(kG + 4) * sizeof(std::int32_t));
    WorkspaceArena arena(32ULL * 1024 * 1024);
    k_codes.fill(0);
    v_codes.fill(0);
    scales.fill(0);
    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) { table[static_cast<std::size_t>(i)] = i; }
    block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    KvarnSequenceWorkspace ws;
    kvarn_bind_sequence_workspace(ws, arena, 1, kHeads, true);
    PagedKVLayerView cache;
    cache.k_pages = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kHeads, kPages});
    cache.v_pages = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kHeads, kPages});
    cache.kvarn_scale_pages =
        Tensor(scales.p, DType::FP16, {1, kHeads, kPages, kKvarnScalesPerTile});
    cache.block_table  = Tensor(block_table.p, DType::I32, {kPages});
    cache.head_dim     = kD;
    cache.num_kv_heads = kHeads;
    cache.dtype        = DType::KVARN_K4V2;
    cache.quant_group  = 64;
    cache.kvarn_layer  = 0;

    const int n = kG + 1;
    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, n, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) { pos_h[static_cast<std::size_t>(i)] = i; }
    k_in.copy_from_host(k_bf.data(), static_cast<std::size_t>(kD * kHeads * n) * 2);
    v_in.copy_from_host(v_bf.data(), static_cast<std::size_t>(kD * kHeads * n) * 2);
    pos.copy_from_host(pos_h.data(), static_cast<std::size_t>(n) * sizeof(std::int32_t));
    Tensor k(k_in.p, DType::BF16, {kD, kHeads, n});
    Tensor v(v_in.p, DType::BF16, {kD, kHeads, n});
    Tensor p(pos.p, DType::I32, {n});
    gqa_kv_append_kvarn_and_commit(k, v, p, ws.mtp, ws, cache, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.mtp.tile_page == 1 && ws.mtp.tail_count == 1, "page-cross leaves page-1 tail");

    std::vector<std::int32_t> pos63(1, 63);
    pos.copy_from_host(pos63.data(), sizeof(std::int32_t));
    Tensor k1(k_in.p, DType::BF16, {kD, kHeads, 1});
    Tensor v1(v_in.p, DType::BF16, {kD, kHeads, 1});
    Tensor p63(pos.p, DType::I32, {1});
    gqa_kv_append_kvarn_and_commit(k1, v1, p63, ws.mtp, ws, cache, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(ws.mtp.tail_count == 0 && ws.mtp.tile_page < 0,
          "append at 63 hydrates page 0, fills the last slot, and commits");
}

void test_staged_shadow_bit_exact(std::mt19937& rng) {
    std::printf("staged shadow bit-exact vs hydrate+layout\n");
    WorkspaceArena arena(64ULL << 20);
    KvarnSequenceWorkspace ws;
    kvarn_bind_sequence_workspace(ws, arena, 1, kHeads, false);
    kvarn_bind_staged_shadow(ws, arena, 1, kHeads, kPages, false);
    check(ws.has_staged && ws.staged_pages == kPages, "staged shadow bound");

    DeviceBuffer k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kHeads * kPages);
    DeviceBuffer v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kHeads * kPages);
    DeviceBuffer scales(static_cast<std::size_t>(kHeads * kPages * kKvarnScalesPerTile) * 2 );
    DeviceBuffer block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    DeviceBuffer k_in(static_cast<std::size_t>(kD * kHeads * kG) * 2);
    DeviceBuffer v_in(static_cast<std::size_t>(kD * kHeads * kG) * 2);
    DeviceBuffer pos(static_cast<std::size_t>(kG) * sizeof(std::int32_t));
    k_codes.fill(0);
    v_codes.fill(0);
    scales.fill(0);
    std::vector<std::int32_t> bt(kPages);
    for (int i = 0; i < kPages; ++i) { bt[static_cast<std::size_t>(i)] = i; }
    block_table.copy_from_host(bt.data(), bt.size() * sizeof(std::int32_t));

    PagedKVLayerView cache;
    cache.k_pages = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kHeads, kPages});
    cache.v_pages = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kHeads, kPages});
    cache.kvarn_scale_pages =
        Tensor(scales.p, DType::FP16, {1, kHeads, kPages, kKvarnScalesPerTile});
    cache.block_table  = Tensor(block_table.p, DType::I32, {kPages});
    cache.head_dim     = kD;
    cache.num_kv_heads = kHeads;
    cache.dtype        = DType::KVARN_K4V2;
    cache.quant_group  = 64;
    cache.kvarn_layer  = 0;

    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, kG, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> pos_h(kG);
    for (int i = 0; i < kG; ++i) { pos_h[static_cast<std::size_t>(i)] = i; }
    k_in.copy_from_host(k_bf.data(), static_cast<std::size_t>(kD * kHeads * kG) * 2);
    v_in.copy_from_host(v_bf.data(), static_cast<std::size_t>(kD * kHeads * kG) * 2);
    pos.copy_from_host(pos_h.data(), static_cast<std::size_t>(kG) * sizeof(std::int32_t));
    Tensor k(k_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor v(v_in.p, DType::BF16, {kD, kHeads, kG});
    Tensor p(pos.p, DType::I32, {kG});
    gqa_kv_append_kvarn_and_commit(k, v, p, ws.text[0], ws, cache, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    gqa_kvarn_hydrate_page(ws.stage_scratch, ws, cache, 0, 0, kG, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> tile_k(static_cast<std::size_t>(kG * kD * kHeads));
    std::vector<__nv_bfloat16> tile_v(static_cast<std::size_t>(kD * kG * kHeads));
    CUDA_CHECK(cudaMemcpy(tile_k.data(), ws.stage_scratch.k_tile.data, tile_k.size() * 2,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tile_v.data(), ws.stage_scratch.v_tile.data, tile_v.size() * 2,
                          cudaMemcpyDeviceToHost));

    gqa_kvarn_stage_from_codes(ws, cache, ws.staged_text[0], 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> sk(static_cast<std::size_t>(kD * kG * kHeads));
    std::vector<__nv_bfloat16> sv(static_cast<std::size_t>(kD * kG * kHeads));
    CUDA_CHECK(cudaMemcpy(sk.data(), ws.staged_text[0].k_pages.data, sk.size() * 2,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sv.data(), ws.staged_text[0].v_pages.data, sv.size() * 2,
                          cudaMemcpyDeviceToHost));

    int mism = 0;
    for (int h = 0; h < kHeads; ++h) {
        for (int slot = 0; slot < kG; ++slot) {
            for (int d = 0; d < kD; ++d) {
                const auto tk = tile_k[static_cast<std::size_t>(slot + kG * (d + kD * h))];
                const auto tv = tile_v[static_cast<std::size_t>(d + kD * (slot + kG * h))];
                const auto pk = sk[static_cast<std::size_t>(d + kD * (slot + kG * h))];
                const auto pv = sv[static_cast<std::size_t>(d + kD * (slot + kG * h))];
                if (__bfloat16_as_ushort(tk) != __bfloat16_as_ushort(pk) ||
                    __bfloat16_as_ushort(tv) != __bfloat16_as_ushort(pv)) {
                    ++mism;
                }
            }
        }
    }
    check(mism == 0, "stage_from_codes matches hydrate tile layout conversion");
}

void test_prefix_snapshot_roundtrip(std::mt19937& rng) {
    std::printf("prefix snapshot/restore round-trip (unaligned 130)\n");
    const int n_total = kG * 3;
    const int n_snap  = kG * 2 + 2;

    std::vector<float> k_f, v_f;
    std::vector<__nv_bfloat16> k_bf, v_bf;
    random_kv(rng, n_total, k_f, v_f, k_bf, v_bf);
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(n_total));
    for (int i = 0; i < n_total; ++i) { pos_h[static_cast<std::size_t>(i)] = i; }

    struct Ctx {
        const std::vector<__nv_bfloat16>& k_bf;
        const std::vector<__nv_bfloat16>& v_bf;
        const std::vector<std::int32_t>& pos_h;
        DeviceBuffer k_codes{static_cast<std::size_t>(kKvarnKCodeBytes) * kHeads * kPages};
        DeviceBuffer v_codes{static_cast<std::size_t>(kKvarnVCodeBytes) * kHeads * kPages};
        DeviceBuffer scales{
            static_cast<std::size_t>(1 * kHeads * kPages * kKvarnScalesPerTile) * 2 };
        DeviceBuffer block_table{static_cast<std::size_t>(kPages) * sizeof(std::int32_t)};
        DeviceBuffer k_in{static_cast<std::size_t>(kD * kHeads * n_total) * 2};
        DeviceBuffer v_in{static_cast<std::size_t>(kD * kHeads * n_total) * 2};
        DeviceBuffer pos{static_cast<std::size_t>(n_total) * sizeof(std::int32_t)};
        WorkspaceArena arena{64ULL << 20};
        KvarnSequenceWorkspace ws;

        Ctx(const std::vector<__nv_bfloat16>& kb, const std::vector<__nv_bfloat16>& vb,
            const std::vector<std::int32_t>& ph)
            : k_bf(kb), v_bf(vb), pos_h(ph) {
            k_codes.fill(0);
            v_codes.fill(0);
            scales.fill(0);
            std::vector<std::int32_t> table(kPages);
            for (int i = 0; i < kPages; ++i) { table[static_cast<std::size_t>(i)] = i; }
            block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));
            kvarn_bind_sequence_workspace(ws, arena, 1, kHeads, false);
        }

        PagedKVLayerView view() {
            PagedKVLayerView cache;
            cache.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kHeads, kPages});
            cache.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kHeads, kPages});
            cache.kvarn_scale_pages =
                Tensor(scales.p, DType::FP16, {1, kHeads, kPages, kKvarnScalesPerTile});
            cache.block_table       = Tensor(block_table.p, DType::I32, {kPages});
            cache.head_dim          = kD;
            cache.num_kv_heads      = kHeads;
            cache.dtype             = DType::KVARN_K4V2;
            cache.quant_group       = 64;
            return cache;
        }

        void append(int off, int n) {
            k_in.copy_from_host(k_bf.data() + static_cast<std::size_t>(kD * kHeads * off),
                                static_cast<std::size_t>(kD * kHeads * n) * 2);
            v_in.copy_from_host(v_bf.data() + static_cast<std::size_t>(kD * kHeads * off),
                                static_cast<std::size_t>(kD * kHeads * n) * 2);
            pos.copy_from_host(pos_h.data() + off, static_cast<std::size_t>(n) * sizeof(std::int32_t));
            Tensor k(k_in.p, DType::BF16, {kD, kHeads, n});
            Tensor v(v_in.p, DType::BF16, {kD, kHeads, n});
            Tensor p(pos.p, DType::I32, {n});
            gqa_kv_append_kvarn_and_commit(k, v, p, ws.text[0], ws, view(), kLayer, nullptr);
        }

        std::tuple<std::vector<std::uint8_t>, std::vector<std::uint8_t>, std::vector<float>>
        page2() {
            std::vector<std::uint8_t> qk(static_cast<std::size_t>(kHeads) * kKvarnKCodeBytes);
            std::vector<std::uint8_t> qv(static_cast<std::size_t>(kHeads) * kKvarnVCodeBytes);
            k_codes.copy_to_host(qk.data(), qk.size(),
                                 static_cast<std::size_t>(2 * kHeads) * kKvarnKCodeBytes);
            v_codes.copy_to_host(qv.data(), qv.size(),
                                 static_cast<std::size_t>(2 * kHeads) * kKvarnVCodeBytes);
            std::vector<float> sc(static_cast<std::size_t>(1 * kHeads * kPages * kKvarnScalesPerTile));
            scales.copy_to_host(sc.data(), sc.size() * 2 );
            return {qk, qv, sc};
        }
    };

    Ctx a(k_bf, v_bf, pos_h);
    a.append(0, n_total);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto [ak, av, asc] = a.page2();

    Ctx b(k_bf, v_bf, pos_h);
    b.append(0, n_snap);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(b.ws.text[0].tail_count == 2 && b.ws.text[0].tile_page == 2,
          "130 tokens should leave tail of 2 on page 2");

    KvarnPrefixSnapshot snap;
    kvarn_bind_prefix_snapshot(snap, b.arena, 1, kHeads, false, 8);
    DeviceBuffer ar_src(8 * 2);
    {
        std::vector<__nv_bfloat16> pat(8);
        for (int i = 0; i < 8; ++i) { pat[static_cast<std::size_t>(i)] = __float2bfloat16(float(i) * 0.5f); }
        ar_src.copy_from_host(pat.data(), pat.size() * 2);
    }
    Tensor ar(ar_src.p, DType::BF16, {8});
    kvarn_capture_prefix_snapshot(snap, b.ws, n_snap, ar, 7, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(snap.valid && snap.token_count == n_snap && snap.d0 == 7, "snapshot captured");
    {
        std::vector<__nv_bfloat16> pat(8);
        for (int i = 0; i < 8; ++i) { pat[static_cast<std::size_t>(i)] = __float2bfloat16(float(i) * 0.5f); }
        std::vector<__nv_bfloat16> got(8);
        CUDA_CHECK(cudaMemcpy(got.data(), snap.ar_hidden.data, got.size() * 2,
                              cudaMemcpyDeviceToHost));
        check(pat == got, "snapshot ar_hidden bit-exact");
    }

    gqa_kvarn_rewind_to_token_count(b.ws, n_snap, false);
    kvarn_restore_prefix_snapshot(b.ws, snap, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(b.ws.text[0].tail_count == 2 && b.ws.text[0].tile_page == 2,
          "restore should bring back tail of 2 on page 2");
    check(b.ws.text[0].committed_pages == 2, "restore should set committed_pages = 130/64");

    b.append(n_snap, n_total - n_snap);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto [bk, bv, bsc] = b.page2();

    check(ak == bk, "page-2 K codes bit-exact vs direct-append control");
    check(av == bv, "page-2 V codes bit-exact vs direct-append control");
    check(asc == bsc, "scale table bit-exact vs direct-append control");
}

int main() {
    int n = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n));
    if (n <= 0) {
        std::printf("kvarn_write_path: no GPU, skipping\n");
        return 0;
    }
    std::mt19937 rng(7);
    test_full_page_roundtrip(rng);
    test_split_32_32(rng);
    test_trim_partial(rng);
    test_stale_workspace_reset(rng);
    test_warmup_all_layers_then_reset(rng);
    test_mtp_redo_preserves_text_tail(rng);
    test_hydrate_after_page_cross(rng);
    test_staged_shadow_bit_exact(rng);
    test_prefix_snapshot_roundtrip(rng);
    if (failures == 0) {
        std::printf("kvarn_write_path: all checks passed\n");
        return 0;
    }
    std::printf("kvarn_write_path: %d failures\n", failures);
    return 1;
}
