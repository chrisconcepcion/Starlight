#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/op_tester.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"

#ifndef HAS_SLICE8_K3V3
#if __has_include("ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh")
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"
#define HAS_SLICE8_K3V3 1
#else
#define HAS_SLICE8_K3V3 0
#endif
#endif

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::test;
using G = Gqa27Geometry;

constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int Group    = G::GroupSize;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int NumPages = 8;
constexpr int Capacity = NumPages * PageKeys;

constexpr int KC       = kKvarnAttnD * kKvarnAttnG * 3 / 8;
constexpr int VC       = kKvarnAttnD * kKvarnAttnG * 3 / 8;
constexpr int MaxTail  = PageKeys - 1;
constexpr int SFields  = 1152;

constexpr int NLayers = 3;
constexpr int Layer   = 1;

constexpr float kScale   = 0.25f;
constexpr float kOpScale = 0.0625f;

std::int64_t kcode_base(int phys, int h) { return (std::int64_t)(h + KVHeads * phys) * KC; }
std::int64_t vcode_base(int phys, int h) { return (std::int64_t)(h + KVHeads * phys) * VC; }
std::int64_t scale_idx(int h, int phys, int field) {
    return (std::int64_t)field + (std::int64_t)SFields * (Layer + NLayers * (h + KVHeads * phys));
}
std::int64_t tail_k_idx(int h, int ti, int d) { return ti + PageKeys * (d + D * h); }
std::int64_t tail_v_idx(int h, int ti, int d) { return d + D * (ti + PageKeys * h); }
std::int64_t q_idx(int qh, int d, int tok) { return (std::int64_t)d + (std::int64_t)D * (qh + QHeads * tok); }

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                  (2.0 / 16777216.0) - 1.0);
    }
    std::uint8_t byte() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint8_t>((s >> 33) & 0xFF);
    }
};

void fwht_norm_f(std::vector<float>& a) {
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float u = a[j], v = a[j + len];
                a[j] = u + v;
                a[j + len] = u - v;
            }
        }
    }
    const float norm = 1.0f / std::sqrt((float)D);
    for (auto& x : a) x *= norm;
}

struct Cfg {
    const char* name;
    int tokens;
    int wc;
    int splits;
    int packed_pages;
    int tail_count;
    int first_pos;
};

struct Data {
    std::vector<std::uint8_t> k_codes, v_codes;
    std::vector<float> scales;
    std::vector<__half> scales_h;
    float scl(std::size_t i) const { return __half2float(scales_h[i]); }
    std::vector<__nv_bfloat16> q, tail_k, tail_v;
    std::vector<std::int32_t> block_table, pos;
    std::vector<float> K, V;
};

int perm(int lp) { return (lp * 3 + 1) % NumPages; }
int window_of(const Cfg& c) { return c.first_pos + c.tokens; }

bool env_unavailable(cudaError_t e) {
    return e == cudaErrorMemoryAllocation || e == cudaErrorNoDevice ||
           e == cudaErrorDevicesUnavailable || e == cudaErrorInsufficientDriver ||
           e == cudaErrorInitializationError;
}

inline int unpack3_host(const std::uint8_t* row, int idx, int row_bytes) {
    const int bit = idx * 3;
    const int byte = bit >> 3;
    std::uint32_t window = row[byte];
    if (((bit & 7) + 3) > 8 && byte + 1 < row_bytes) {
        window |= static_cast<std::uint32_t>(row[byte + 1]) << 8;
    }
    return static_cast<int>((window >> (bit & 7)) & 7u);
}

Data build(const Cfg& cfg, bool mutate_k = false) {
    Data d;
    Rng rng(0x5eed1eu + cfg.tokens * 131u + cfg.tail_count * 17u + cfg.packed_pages * 7u);
    d.k_codes.assign((std::size_t)NumPages * KVHeads * KC, 0);
    d.v_codes.assign((std::size_t)NumPages * KVHeads * VC, 0);
    for (auto& b : d.k_codes) b = rng.byte();
    for (auto& b : d.v_codes) b = rng.byte();

    d.scales.assign((std::size_t)SFields * NLayers * KVHeads * NumPages, 0.0f);
    for (int l = 0; l < NLayers; ++l) {
        for (int h = 0; h < KVHeads; ++h) {
            for (int pg = 0; pg < NumPages; ++pg) {
                float* T = d.scales.data() + (std::size_t)SFields * (l + NLayers * (h + KVHeads * pg));
                auto hq = [](float x) { return __half2float(__float2half(x)); };
                for (int d2 = 0; d2 < D; ++d2) {
                    T[d2]       = hq(0.03f + 0.02f * rng.next());
                    T[256 + d2] = hq(0.6f * rng.next());
                    T[576 + d2] = hq(1.0f + 0.5f * rng.next());
                }
                for (int g = 0; g < PageKeys; ++g) {
                    T[512 + g]  = hq(1.0f + 0.5f * rng.next());
                    T[832 + g]  = hq(0.6f * rng.next());
                    T[1088 + g] = hq(0.05f + 0.03f * rng.next());
                }
            }
        }
    }

    d.scales_h.assign(d.scales.begin(), d.scales.end());
    d.q.assign((std::size_t)QHeads * cfg.tokens * D, __float2bfloat16(0.0f));
    for (auto& x : d.q) x = __float2bfloat16(rng.next() * 0.5f);
    d.tail_k.assign((std::size_t)KVHeads * PageKeys * D, __float2bfloat16(0.0f));
    d.tail_v.assign((std::size_t)KVHeads * PageKeys * D, __float2bfloat16(0.0f));
    for (auto& x : d.tail_k) x = __float2bfloat16(rng.next() * 0.5f);
    for (auto& x : d.tail_v) x = __float2bfloat16(rng.next() * 0.5f);
    d.block_table.assign(NumPages, 0);
    for (int lp = 0; lp < NumPages; ++lp) d.block_table[lp] = perm(lp);
    d.pos.assign(cfg.tokens, 0);
    for (int t = 0; t < cfg.tokens; ++t) d.pos[t] = cfg.first_pos + t;

    const int window = window_of(cfg);
    const int key_base = cfg.packed_pages * PageKeys;
    d.K.assign((std::size_t)Capacity * KVHeads * D, 0.0f);
    d.V.assign((std::size_t)Capacity * KVHeads * D, 0.0f);
    for (int key = 0; key < window; ++key) {
        for (int kv_head = 0; kv_head < KVHeads; ++kv_head) {
            std::vector<float> kd(D, 0.0f), vd(D, 0.0f);
            const int ti = key - key_base;
            if (ti >= 0 && ti < cfg.tail_count) {
                for (int dd = 0; dd < D; ++dd) {
                    kd[dd] = __bfloat162float(d.tail_k[tail_k_idx(kv_head, ti, dd)]);
                    vd[dd] = __bfloat162float(d.tail_v[tail_v_idx(kv_head, ti, dd)]);
                }
            } else if (ti < 0) {
                const int lp = key >> kPagedKVPageShift;
                const int off = key & kPagedKVPageMask;
                const int phys = d.block_table[lp];
                const std::uint8_t* kp = d.k_codes.data() + kcode_base(phys, kv_head);
                const std::uint8_t* vp = d.v_codes.data() + vcode_base(phys, kv_head);

                for (int dd = 0; dd < D; ++dd) {
                    int code = unpack3_host(kp + dd * 24, off, 24);
                    if (mutate_k && dd < 16) { code = (code + 4) & 0x07; }
                    kd[dd] = ((float)code * d.scl(scale_idx(kv_head, phys, dd)) +
                              d.scl(scale_idx(kv_head, phys, 256 + dd))) *
                             d.scl(scale_idx(kv_head, phys, 512 + off));
                }
                fwht_norm_f(kd);

                const float s_row = d.scl(scale_idx(kv_head, phys, 1088 + off));
                const float zp    = d.scl(scale_idx(kv_head, phys, 832 + off));
                for (int dd = 0; dd < D; ++dd) {
                    const int code = unpack3_host(vp + (std::size_t)off * 96, dd, 96);
                    vd[dd] = ((float)code * s_row + zp) *
                             d.scl(scale_idx(kv_head, phys, 576 + dd));
                }
                fwht_norm_f(vd);
            } else {
                continue;
            }
            for (int dd = 0; dd < D; ++dd) {
                const std::size_t o = ((std::size_t)key * KVHeads + kv_head) * D + dd;
                d.K[o] = __bfloat162float(__float2bfloat16(kd[dd]));
                d.V[o] = __bfloat162float(__float2bfloat16(vd[dd]));
            }
        }
    }
    return d;
}

std::vector<double> ref_attention(const Cfg& cfg, const Data& d, float op_scale = kScale) {
    std::vector<double> out((std::size_t)QHeads * cfg.tokens * D, 0.0);
    for (int t = 0; t < cfg.tokens; ++t) {
        const int qabs = d.pos[t];
        for (int qh = 0; qh < QHeads; ++qh) {
            const int kv_head = qh / Group;
            std::vector<double> score(qabs + 1, 0.0);
            double mx = -1e300;
            for (int key = 0; key <= qabs; ++key) {
                double s = 0.0;
                const float* kk = d.K.data() + ((std::size_t)key * KVHeads + kv_head) * D;
                const __nv_bfloat16* qq = d.q.data() + q_idx(qh, 0, t);
                for (int dd = 0; dd < D; ++dd) s += (double)__bfloat162float(qq[dd]) * (double)kk[dd];
                score[key] = (double)op_scale * s;
                mx = std::max(mx, score[key]);
            }
            std::vector<double> p(qabs + 1, 0.0);
            double sum = 0.0;
            for (int key = 0; key <= qabs; ++key) {
                p[key] = std::exp(score[key] - mx);
                sum += p[key];
            }
            for (int dd = 0; dd < D; ++dd) {
                double o = 0.0;
                for (int key = 0; key <= qabs; ++key)
                    o += p[key] * (double)d.V[((std::size_t)key * KVHeads + kv_head) * D + dd];
                out[q_idx(qh, dd, t)] = o / sum;
            }
        }
    }
    return out;
}

#if HAS_SLICE8_K3V3
template <int TokenTile, int WarpsPerCta>
int run_case(const Cfg& cfg, bool mutate = false) {
    static_assert(WarpsPerCta * 16 >= TokenTile * Group, "Br must cover row_count");
    if (cfg.tokens != TokenTile || cfg.wc != WarpsPerCta) {
        return 0;
    }
    const int key_base = cfg.packed_pages * PageKeys;
    if (key_base + cfg.tail_count != window_of(cfg) || cfg.tail_count > MaxTail ||
        cfg.packed_pages > NumPages) {
        std::printf("[k3v3] BAD CONFIG %s\n", cfg.name);
        return 1;
    }
    Data d = build(cfg, mutate);

    const int tokens = cfg.tokens, splits = cfg.splits;
    const std::size_t acc_n = (std::size_t)D * QHeads * tokens * splits;
    const std::size_t stat_n = (std::size_t)QHeads * tokens * splits;
    std::vector<__nv_bfloat16> acc(acc_n, __float2bfloat16(0.0f));
    std::vector<float> m(stat_n, 0.0f), l(stat_n, 0.0f);
    std::vector<__nv_bfloat16> out((std::size_t)QHeads * tokens * D, __float2bfloat16(0.0f));

    GuardedDeviceBuffer dq(d.q.size() * sizeof(__nv_bfloat16)),
        dkc(d.k_codes.size()), dvc(d.v_codes.size()), ds(d.scales_h.size() * sizeof(__half)),
        dbt(d.block_table.size() * sizeof(std::int32_t)), dpos(d.pos.size() * sizeof(std::int32_t)),
        dtk(d.tail_k.size() * sizeof(__nv_bfloat16)), dtv(d.tail_v.size() * sizeof(__nv_bfloat16)),
        dacc(acc_n * sizeof(__nv_bfloat16)), dm(stat_n * sizeof(float)),
        dl(stat_n * sizeof(float)), dout(out.size() * sizeof(__nv_bfloat16));
    dq.copy_from_host(d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    dkc.copy_from_host(d.k_codes.data(), d.k_codes.size());
    dvc.copy_from_host(d.v_codes.data(), d.v_codes.size());
    ds.copy_from_host(d.scales_h.data(), d.scales_h.size() * sizeof(__half));
    dbt.copy_from_host(d.block_table.data(), d.block_table.size() * sizeof(std::int32_t));
    dpos.copy_from_host(d.pos.data(), d.pos.size() * sizeof(std::int32_t));
    dtk.copy_from_host(d.tail_k.data(), d.tail_k.size() * sizeof(__nv_bfloat16));
    dtv.copy_from_host(d.tail_v.data(), d.tail_v.size() * sizeof(__nv_bfloat16));
    dacc.copy_from_host(acc.data(), acc_n * sizeof(__nv_bfloat16));
    dm.copy_from_host(m.data(), stat_n * sizeof(float));
    dl.copy_from_host(l.data(), stat_n * sizeof(float));
    dout.copy_from_host(out.data(), out.size() * sizeof(__nv_bfloat16));

    auto* kern = gqa_decode_slice6_kvarn_k5v4_kernel<G, TokenTile, WarpsPerCta, false, false, 0, 3, 3>;
    constexpr int kDynBytes = kKvarnK3V3StageSmemBytes;
    const cudaError_t attr =
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynBytes);
    if (attr != cudaSuccess) {
        std::printf("[k3v3] %s: cudaFuncSetAttribute(%dB) failed: %s\n", cfg.name,
                    kDynBytes, cudaGetErrorString(attr));
        return env_unavailable(attr) ? 2 : 1;
    }
    const dim3 grid(KVHeads, splits, 1);
    const float* scales_layer = reinterpret_cast<const float*>(
        reinterpret_cast<const std::uint8_t*>(ds.data()) + (std::size_t)Layer * SFields * 2);
    kern<<<grid, WarpsPerCta * 32, kDynBytes, 0>>>(
        static_cast<const __nv_bfloat16*>(dq.data()),
        static_cast<const std::int32_t*>(dpos.data()),
        static_cast<const std::uint8_t*>(dkc.data()), static_cast<const std::uint8_t*>(dvc.data()),
        scales_layer, SFields * NLayers, NumPages, static_cast<const std::int32_t*>(dbt.data()),
        static_cast<const std::int32_t*>(nullptr), static_cast<const std::int32_t*>(nullptr),
        NumPages, tokens, tokens, 0, Capacity, kScale,
        static_cast<const __nv_bfloat16*>(dtk.data()),
        static_cast<const __nv_bfloat16*>(dtv.data()), cfg.packed_pages, cfg.tail_count,
        static_cast<const std::int32_t*>(nullptr), static_cast<const std::int32_t*>(nullptr), 0,
        static_cast<__nv_bfloat16*>(dacc.data()), static_cast<float*>(dm.data()),
        static_cast<float*>(dl.data()),
        static_cast<float*>(nullptr), static_cast<float*>(nullptr),
        static_cast<__nv_bfloat16*>(nullptr),
        static_cast<std::uint8_t*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), 0, false);
    {
        cudaError_t e = cudaDeviceSynchronize();
        if (e == cudaSuccess) { e = cudaGetLastError(); }
        if (e != cudaSuccess) {
            std::printf("[k3v3] %s: launch/sync failed: %s\n", cfg.name, cudaGetErrorString(e));
            cudaGetLastError();
            return env_unavailable(e) ? 2 : 1;
        }
    }

    constexpr int kDChunk = 64, kReduceBlock = 256;
    const dim3 rgrid(QHeads, (D + kDChunk - 1) / kDChunk, tokens * 1);
    gqa_attention_small_t_reduce_output_kernel<G, kDChunk, false, false, false, false,
                                               kGqaKvarnSplitPolicy<G, 3, 3>>
        <<<rgrid, kReduceBlock, 0, 0>>>(static_cast<const __nv_bfloat16*>(dacc.data()),
                                       static_cast<const float*>(dm.data()),
                                       static_cast<const float*>(dl.data()),
                                       static_cast<const std::int32_t*>(dpos.data()), nullptr,
                                       tokens, tokens, 0, 1, splits,
                                       static_cast<__nv_bfloat16*>(dout.data()));
    {
        cudaError_t e = cudaDeviceSynchronize();
        if (e == cudaSuccess) { e = cudaGetLastError(); }
        if (e != cudaSuccess) {
            std::printf("[k3v3] %s: reduce failed: %s\n", cfg.name, cudaGetErrorString(e));
            cudaGetLastError();
            return env_unavailable(e) ? 2 : 1;
        }
    }

    dout.copy_to_host(out.data(), out.size() * sizeof(__nv_bfloat16));
    const std::vector<double> ref = ref_attention(cfg, d);
    double max_ref = 0.0, max_err = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int qh = 0; qh < QHeads; ++qh) {
            for (int dd = 0; dd < D; ++dd) {
                const std::size_t i = q_idx(qh, dd, t);
                const double g = __bfloat162float(out[i]), r = ref[i];
                max_ref = std::max(max_ref, std::fabs(r));
                max_err = std::max(max_err, std::fabs(g - r));
            }
        }
    }
    const double tol = 0.01 + 0.008 * max_ref;
    const bool ok = max_err <= tol;
    std::printf("[k3v3] %-28s max_err=%.6g tol=%.6g %s\n",
                cfg.name, max_err, tol, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run(const Cfg& cfg, bool mutate = false) {
    switch (cfg.tokens * 10 + cfg.wc) {
    case 12: return run_case<1, 2>(cfg, mutate);
    case 14: return run_case<1, 4>(cfg, mutate);
    case 24: return run_case<2, 4>(cfg, mutate);
    case 34: return run_case<3, 4>(cfg, mutate);
    case 44: return run_case<4, 4>(cfg, mutate);
    case 54: return run_case<5, 4>(cfg, mutate);
    case 64: return run_case<6, 4>(cfg, mutate);
    case 74: return run_case<7, 4>(cfg, mutate);
    case 84: return run_case<8, 4>(cfg, mutate);
    default: return 1;
    }
}
#else
int run(const Cfg& cfg, bool mutate = false) {
    std::printf("[k3v3] %-28s EXPECTED RED (kernel dispatch pending)\n", cfg.name);
    return 1;
}
#endif

int run_public_case(const Cfg& cfg) {
    const int key_base = cfg.packed_pages * PageKeys;
    if (key_base + cfg.tail_count != window_of(cfg) || cfg.tail_count > MaxTail ||
        cfg.packed_pages > NumPages) {
        std::printf("[k3v3-pub] BAD CONFIG %s\n", cfg.name);
        return 1;
    }
    Data d = build(cfg);
    const int tokens = cfg.tokens;
    const std::size_t out_n = (std::size_t)QHeads * tokens * D;

    GuardedDeviceBuffer dq(d.q.size() * sizeof(__nv_bfloat16)), dkc(d.k_codes.size()),
        dvc(d.v_codes.size()), ds(d.scales.size() * sizeof(__half)),
        dbt(d.block_table.size() * sizeof(std::int32_t)), dpos(d.pos.size() * sizeof(std::int32_t)),
        dtk(d.tail_k.size() * sizeof(__nv_bfloat16)), dtv(d.tail_v.size() * sizeof(__nv_bfloat16)),
        dout(out_n * sizeof(__nv_bfloat16));
    dq.copy_from_host(d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    dkc.copy_from_host(d.k_codes.data(), d.k_codes.size());
    dvc.copy_from_host(d.v_codes.data(), d.v_codes.size());
    {
        std::vector<__half> scales_h(d.scales.size());
        for (std::size_t i = 0; i < scales_h.size(); ++i) { scales_h[i] = __float2half(d.scales[i]); }
        ds.copy_from_host(scales_h.data(), scales_h.size() * sizeof(__half));
    }
    dbt.copy_from_host(d.block_table.data(), d.block_table.size() * sizeof(std::int32_t));
    dpos.copy_from_host(d.pos.data(), d.pos.size() * sizeof(std::int32_t));
    dtk.copy_from_host(d.tail_k.data(), d.tail_k.size() * sizeof(__nv_bfloat16));
    dtv.copy_from_host(d.tail_v.data(), d.tail_v.size() * sizeof(__nv_bfloat16));
    dout.fill(0xFF);

    PagedKVLayerView view;
    view.k_pages           = Tensor(dkc.data(), DType::U8, {KC / PageKeys, PageKeys, KVHeads, NumPages});
    view.v_pages           = Tensor(dvc.data(), DType::U8, {VC / PageKeys, PageKeys, KVHeads, NumPages});
    view.kvarn_scale_pages = Tensor(ds.data(), DType::FP16, {NLayers, KVHeads, NumPages, SFields});
    view.block_table       = Tensor(dbt.data(), DType::I32, {NumPages});
    view.head_dim          = D;
    view.num_kv_heads      = KVHeads;
    view.dtype             = DType::KVARN_K4V2;
    view.quant_group       = 64;
    view.kvarn_layer       = Layer;
    view.kvarn_k_bits      = 3;
    view.kvarn_v_bits      = 3;

    Tensor q(dq.data(), DType::BF16, {D, QHeads, tokens});
    Tensor pos(dpos.data(), DType::I32, {tokens});
    Tensor out(dout.data(), DType::BF16, {D, QHeads, tokens});
    GqaKvarnTail tail;
    tail.k_tile       = dtk.data();
    tail.v_tile       = dtv.data();
    tail.tail_count   = cfg.tail_count;
    tail.packed_pages = cfg.packed_pages;

    const GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(Capacity)};
    const std::size_t ws_bytes =
        gqa_attention_workspace_capacity_bytes(QHeads, DType::KVARN_K4V2, env, 1, tokens, tokens);
    WorkspaceArena work(ws_bytes);
    try {
        gqa_attention_cached(q, pos, kOpScale, view, env, work, out, nullptr, tail);
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::printf("[k3v3-pub] %-34s THROW %s (planned workspace %zu B)\n", cfg.name, e.what(), ws_bytes);
        return 1;
    }
    std::vector<__nv_bfloat16> got(out_n);
    dout.copy_to_host(got.data(), out_n * sizeof(__nv_bfloat16));
    const auto ref = ref_attention(cfg, d, kOpScale);
    double max_err = 0.0, max_ref = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < out_n; ++i) {
        const double g = (double)__bfloat162float(got[i]);
        if (!std::isfinite(g)) { finite = false; }
        max_err = std::max(max_err, std::fabs(g - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double tol = 0.01 + 0.008 * max_ref;
    const bool ok = finite && max_err <= tol;
    std::printf("[k3v3-pub] %-34s max_err=%.6g tol=%.6g ws=%zuB %s\n", cfg.name, max_err, tol, ws_bytes,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

__global__ void unpack3(const std::uint8_t* src, float* out) {
    for (int j = threadIdx.x; j < 8; j += blockDim.x)
        out[j] = kvarn_unpack_code(src, j, 3);
}

int check_known_answer() {
    std::printf("--- K3V3 Known-Answer Anchors (3-bit K & 3-bit V unpack) ---\n");
    const std::uint8_t host3[8] = {0x88, 0xC6, 0xFA, 0, 0, 0, 0, 0};
    const float want3[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    void* d_k3 = nullptr;
    void* d_v3 = nullptr;
    float* o_k3 = nullptr;
    float* o_v3 = nullptr;

    if (cudaMalloc(&d_k3, 8) != cudaSuccess || cudaMalloc(&d_v3, 8) != cudaSuccess ||
        cudaMalloc((void**)&o_k3, 8 * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&o_v3, 8 * sizeof(float)) != cudaSuccess) {
        std::printf("K3V3-KNOWN-ANSWER: SKIP (CUDA allocation failed)\n");
        if (d_k3) cudaFree(d_k3); if (d_v3) cudaFree(d_v3);
        if (o_k3) cudaFree(o_k3); if (o_v3) cudaFree(o_v3);
        return 77;
    }
    cudaMemcpy(d_k3, host3, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v3, host3, 8, cudaMemcpyHostToDevice);

    unpack3<<<1, 32>>>((const std::uint8_t*)d_k3, o_k3);
    unpack3<<<1, 32>>>((const std::uint8_t*)d_v3, o_v3);
    cudaDeviceSynchronize();

    float g_k3[8], g_v3[8];
    cudaMemcpy(g_k3, o_k3, 32, cudaMemcpyDeviceToHost);
    cudaMemcpy(g_v3, o_v3, 32, cudaMemcpyDeviceToHost);

    int bad_k = 0, bad_v = 0;
    std::printf("3-bit K unpack of paper vector 0x88,0xC6,0xFA: ");
    for (int j = 0; j < 8; ++j) { if (g_k3[j] != want3[j]) ++bad_k; }
    std::printf("%s\n", bad_k ? "MISMATCH" : "MATCH");

    std::printf("3-bit V unpack of paper vector 0x88,0xC6,0xFA: ");
    for (int j = 0; j < 8; ++j) { if (g_v3[j] != want3[j]) ++bad_v; }
    std::printf("%s\n", bad_v ? "MISMATCH" : "MATCH");

    cudaFree(d_k3); cudaFree(d_v3); cudaFree(o_k3); cudaFree(o_v3);
    return (bad_k + bad_v) ? 1 : 0;
}

int check_k3v3_sealed_baseline() {
    std::printf("--- <3,3> Sealed Baseline (first seal at first green run) ---\n");
    const std::uint8_t host3[8] = {0x88, 0xC6, 0xFA, 0, 0, 0, 0, 0};
    const float want3[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    void* d3 = nullptr; float* o3 = nullptr;
    if (cudaMalloc(&d3, 8) != cudaSuccess || cudaMalloc((void**)&o3, 32) != cudaSuccess) {
        if (d3) cudaFree(d3); if (o3) cudaFree(o3);
        return 77;
    }
    cudaMemcpy(d3, host3, 8, cudaMemcpyHostToDevice);
    unpack3<<<1, 32>>>((const std::uint8_t*)d3, o3);
    cudaDeviceSynchronize();
    float g3[8];
    cudaMemcpy(g3, o3, 32, cudaMemcpyDeviceToHost);
    int diff3 = 0;
    for (int j = 0; j < 8; ++j) { if (g3[j] != want3[j]) ++diff3; }
    cudaFree(d3); cudaFree(o3);

    std::printf("<3,3> baseline 3-bit known-answer anchor: %s\n", diff3 ? "FAIL" : "MATCH");
    return diff3 ? 1 : 0;
}

int check_public_op_dispatch() {
    std::printf("--- K3V3 Public Op Dispatch Suite (REPO.md Rule 10) ---\n");
#if !HAS_SLICE8_K3V3
    std::printf("[k3v3 public op] EXPECTED RED (k3v3 public op dispatch pending)\n");
    return 1;
#else
    constexpr int kD = D;
    constexpr int kQHeads = QHeads;
    constexpr int kKVHeads = KVHeads;
    constexpr int kPages = 2;
    constexpr int kScalesPerTile = 1152;
    const GqaExecutionEnvelope env{64, 64};

    const int k_row_3 = kD * 3 / 8;
    const int v_row_3 = kD * 3 / 8;
    const int k_row_5 = kD * 5 / 8;
    const int v_row_4 = kD * 4 / 8;
    const int k_row_4 = kD * 4 / 8;
    const int v_row_2 = kD * 2 / 8;

    GuardedDeviceBuffer k_codes(static_cast<std::size_t>(k_row_5) * PageKeys * kKVHeads * kPages);
    GuardedDeviceBuffer v_codes(static_cast<std::size_t>(v_row_4) * PageKeys * kKVHeads * kPages);
    GuardedDeviceBuffer scales(static_cast<std::size_t>(1) * kKVHeads * kPages * kScalesPerTile * sizeof(__half));
    GuardedDeviceBuffer block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    GuardedDeviceBuffer q_buf(static_cast<std::size_t>(kD * kQHeads) * sizeof(__nv_bfloat16));
    GuardedDeviceBuffer pos_buf(sizeof(std::int32_t));
    GuardedDeviceBuffer out_k3v3_buf(static_cast<std::size_t>(kD * kQHeads) * sizeof(__nv_bfloat16));
    GuardedDeviceBuffer out_k5v4_buf(static_cast<std::size_t>(kD * kQHeads) * sizeof(__nv_bfloat16));
    GuardedDeviceBuffer out_k4v4_buf(static_cast<std::size_t>(kD * kQHeads) * sizeof(__nv_bfloat16));
    GuardedDeviceBuffer out_k4v2_buf(static_cast<std::size_t>(kD * kQHeads) * sizeof(__nv_bfloat16));

    std::vector<std::uint8_t> k_host(k_codes.bytes());
    for (std::size_t i = 0; i < k_host.size(); ++i) {
        k_host[i] = static_cast<std::uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    std::vector<std::uint8_t> v_host(v_codes.bytes());
    for (std::size_t i = 0; i < v_host.size(); ++i) {
        v_host[i] = static_cast<std::uint8_t>((i * 73u + 29u) & 0xFFu);
    }
    std::vector<__half> s_host(scales.bytes() / sizeof(__half));
    for (std::size_t i = 0; i < s_host.size(); ++i) {
        s_host[i] = __float2half(0.05f + 0.001f * static_cast<float>(i % 100));
    }
    std::vector<std::int32_t> bt_host(kPages);
    for (int i = 0; i < kPages; ++i) bt_host[i] = i;
    std::vector<__nv_bfloat16> q_host(kD * kQHeads);
    for (std::size_t i = 0; i < q_host.size(); ++i) {
        q_host[i] = __float2bfloat16((static_cast<float>(i % 17) - 8.0f) * 0.1f);
    }
    const std::int32_t host_pos = 63;

    k_codes.copy_from_host(k_host.data(), k_host.size());
    v_codes.copy_from_host(v_host.data(), v_host.size());
    scales.copy_from_host(s_host.data(), scales.bytes());
    block_table.copy_from_host(bt_host.data(), block_table.bytes());
    q_buf.copy_from_host(q_host.data(), q_buf.bytes());
    pos_buf.copy_from_host(&host_pos, sizeof(host_pos));
    out_k3v3_buf.fill(0);
    out_k5v4_buf.fill(0);
    out_k4v4_buf.fill(0);
    out_k4v2_buf.fill(0);

    Tensor q(q_buf.data(), DType::BF16, {kD, kQHeads, 1});
    Tensor pos(pos_buf.data(), DType::I32, {1});
    Tensor out_k3v3(out_k3v3_buf.data(), DType::BF16, {kD, kQHeads, 1});
    Tensor out_k5v4(out_k5v4_buf.data(), DType::BF16, {kD, kQHeads, 1});
    Tensor out_k4v4(out_k4v4_buf.data(), DType::BF16, {kD, kQHeads, 1});
    Tensor out_k4v2(out_k4v2_buf.data(), DType::BF16, {kD, kQHeads, 1});

    PagedKVLayerView view_k3v3;
    view_k3v3.k_pages           = Tensor(k_codes.data(), DType::U8, {k_row_3, PageKeys, kKVHeads, kPages});
    view_k3v3.v_pages           = Tensor(v_codes.data(), DType::U8, {v_row_3, PageKeys, kKVHeads, kPages});
    view_k3v3.kvarn_scale_pages = Tensor(scales.data(), DType::FP16, {1, kKVHeads, kPages, kScalesPerTile});
    view_k3v3.block_table       = Tensor(block_table.data(), DType::I32, {kPages});
    view_k3v3.head_dim          = kD;
    view_k3v3.num_kv_heads      = kKVHeads;
    view_k3v3.dtype             = DType::KVARN_K4V2;
    view_k3v3.quant_group       = 64;
    view_k3v3.kvarn_layer       = 0;
    view_k3v3.kvarn_k_bits      = 3;
    view_k3v3.kvarn_v_bits      = 3;

    PagedKVLayerView view_k5v4 = view_k3v3;
    view_k5v4.k_pages      = Tensor(k_codes.data(), DType::U8, {k_row_5, PageKeys, kKVHeads, kPages});
    view_k5v4.v_pages      = Tensor(v_codes.data(), DType::U8, {v_row_4, PageKeys, kKVHeads, kPages});
    view_k5v4.kvarn_k_bits = 5;
    view_k5v4.kvarn_v_bits = 4;

    PagedKVLayerView view_k4v4 = view_k3v3;
    view_k4v4.k_pages      = Tensor(k_codes.data(), DType::U8, {k_row_4, PageKeys, kKVHeads, kPages});
    view_k4v4.v_pages      = Tensor(v_codes.data(), DType::U8, {v_row_4, PageKeys, kKVHeads, kPages});
    view_k4v4.kvarn_k_bits = 4;
    view_k4v4.kvarn_v_bits = 4;

    PagedKVLayerView view_k4v2 = view_k3v3;
    view_k4v2.k_pages      = Tensor(k_codes.data(), DType::U8, {k_row_4, PageKeys, kKVHeads, kPages});
    view_k4v2.v_pages      = Tensor(v_codes.data(), DType::U8, {v_row_2, PageKeys, kKVHeads, kPages});
    view_k4v2.kvarn_k_bits = 4;
    view_k4v2.kvarn_v_bits = 2;

    WorkspaceArena work(16ULL * 1024 * 1024);

    gqa_attention_cached(q, pos, kOpScale, view_k3v3, env, work, out_k3v3, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    gqa_attention_cached(q, pos, kOpScale, view_k5v4, env, work, out_k5v4, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    gqa_attention_cached(q, pos, kOpScale, view_k4v4, env, work, out_k4v4, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    gqa_attention_cached(q, pos, kOpScale, view_k4v2, env, work, out_k4v2, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_k3v3(kD * kQHeads);
    std::vector<__nv_bfloat16> h_k5v4(kD * kQHeads);
    std::vector<__nv_bfloat16> h_k4v4(kD * kQHeads);
    std::vector<__nv_bfloat16> h_k4v2(kD * kQHeads);
    out_k3v3_buf.copy_to_host(h_k3v3.data(), h_k3v3.size() * sizeof(__nv_bfloat16));
    out_k5v4_buf.copy_to_host(h_k5v4.data(), h_k5v4.size() * sizeof(__nv_bfloat16));
    out_k4v4_buf.copy_to_host(h_k4v4.data(), h_k4v4.size() * sizeof(__nv_bfloat16));
    out_k4v2_buf.copy_to_host(h_k4v2.data(), h_k4v2.size() * sizeof(__nv_bfloat16));

    const auto calc_diff = [](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
        double num = 0, den = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            float fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
            double d = double(fa) - double(fb);
            num += d * d;
            den += double(fb) * double(fb);
        }
        return static_cast<float>(std::sqrt(num / (den + 1e-30)));
    };

    float diff_vs_k5v4 = calc_diff(h_k3v3, h_k5v4);
    float diff_vs_k4v4 = calc_diff(h_k3v3, h_k4v4);
    float diff_vs_k4v2 = calc_diff(h_k3v3, h_k4v2);

    bool all_finite = true;
    for (auto v : h_k3v3) { if (!std::isfinite(__bfloat162float(v))) all_finite = false; }

    std::printf("[k3v3 public op] route_diff(k3v3 vs k5v4)=%.6f %s\n",
                diff_vs_k5v4, (diff_vs_k5v4 > 1e-3f) ? "PASS" : "FAIL");
    std::printf("[k3v3 public op] route_diff(k3v3 vs k4v4)=%.6f %s\n",
                diff_vs_k4v4, (diff_vs_k4v4 > 1e-3f) ? "PASS" : "FAIL");
    std::printf("[k3v3 public op] route_diff(k3v3 vs k4v2)=%.6f %s\n",
                diff_vs_k4v2, (diff_vs_k4v2 > 1e-3f) ? "PASS" : "FAIL");
    std::printf("[k3v3 public op] all_finite=%s\n", all_finite ? "PASS" : "FAIL");

    bool threw_guard = false;
    PagedKVLayerView view_bad = view_k3v3;
    view_bad.kvarn_k_bits = 6;
    view_bad.kvarn_v_bits = 6;
    try {
        gqa_attention_cached(q, pos, kOpScale, view_bad, env, work, out_k3v3, nullptr);
    } catch (const std::invalid_argument&) {
        threw_guard = true;
    }
    std::printf("[k3v3 public op] guard (k6/v6 throws): %s\n", threw_guard ? "PASS" : "FAIL");

    int bad = 0;
    if (diff_vs_k5v4 <= 1e-3f) ++bad;
    if (diff_vs_k4v4 <= 1e-3f) ++bad;
    if (diff_vs_k4v2 <= 1e-3f) ++bad;
    if (!all_finite) ++bad;
    if (!threw_guard) ++bad;

    if (bad > 0) {
        std::printf("[k3v3 public op] FAIL (%d)\n", bad);
        return 1;
    }
    std::printf("[k3v3 public op] PASS\n");
    return 0;
#endif
}

int main(int argc, char** argv) {
    bool run_mutation = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mutate-k") == 0) run_mutation = true;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("starlight_slice8_kvarn_k3v3_test: SKIP (no CUDA device available)\n");
        return 77;
    }

    int ka_rc = check_known_answer();
    if (ka_rc != 0 && ka_rc != 77) {
        std::printf("starlight_slice8_kvarn_k3v3_test: FAIL (known-answer anchor failed)\n");
        return 1;
    }

    int base_rc = check_k3v3_sealed_baseline();
    if (base_rc != 0 && base_rc != 77) {
        std::printf("starlight_slice8_kvarn_k3v3_test: FAIL (<3,3> baseline failed)\n");
        return 1;
    }

    const Cfg kCases[] = {
        {"T1 prompt@0", 1, 2, 1, 0, 1, 0},
        {"T1 decode@40 all-tail", 1, 2, 8, 0, 41, 40},
        {"T1 decode@130 mixed", 1, 2, 8, 2, 3, 130},
        {"T1 decode@130 wc4", 1, 4, 8, 2, 3, 130},
        {"T1 decode@189 tail=62", 1, 2, 8, 2, 62, 189},
        {"T6 prompt@0 all-tail", 6, 4, 1, 0, 6, 0},
        {"T5 verify@10 all-tail", 5, 4, 1, 0, 15, 10},
        {"T5 verify@200 mixed", 5, 4, 8, 3, 13, 200},
        {"T4 verify@100 tail=40", 4, 4, 8, 1, 40, 100},
        {"T3 verify@42 all-tail", 3, 4, 8, 0, 45, 42},
        {"T2 tile-boundary key63/64", 2, 4, 4, 1, 1, 63},
        {"T8 prompt@0 all-tail", 8, 4, 1, 0, 8, 0},
        {"T8 verify@10 all-tail", 8, 4, 1, 0, 18, 10},
        {"T8 verify@200 mixed", 8, 4, 8, 3, 16, 200},
        {"T8 page-boundary @60 (spans 63/64)", 8, 4, 4, 1, 4, 60},
        {"T8 verify@430 deep mixed", 8, 4, 8, 6, 54, 430},
        {"T7 verify@100 mixed", 7, 4, 8, 1, 43, 100},
        {"T7 tail=62 near page full", 7, 4, 8, 2, 62, 183},
        {"T7 verify@5 all-tail", 7, 4, 1, 0, 12, 5},
    };
    std::printf("--- K3V3 Oracle Suite (%d cases, direct kernel) ---\n", (int)(sizeof(kCases) / sizeof(kCases[0])));
    int fail = 0;
    for (const Cfg& c : kCases) {
        if (run(c, run_mutation) == 1) { ++fail; }
    }
    std::printf("--- K3V3 Public-Op Oracle Suite (%d cases, gqa_attention_cached, planned workspace) ---\n",
                (int)(sizeof(kCases) / sizeof(kCases[0])));
    for (const Cfg& c : kCases) {
        if (run_public_case(c) == 1) { ++fail; }
    }

    int disp_rc = check_public_op_dispatch();
    if (disp_rc != 0) {
        ++fail;
    }

    if (fail > 0) {
        std::printf("starlight_slice8_kvarn_k3v3_test: %s (%d failed)\n",
#if !HAS_SLICE8_K3V3
                    "FAIL (EXPECTED RED: kernel dispatch pending)",
#else
                    run_mutation ? "FAIL (deliberate break: --mutate-k)" : "FAIL",
#endif
                    fail);
        return 1;
    }

    std::printf("starlight_slice8_kvarn_k3v3_test: PASS\n");
    return 0;
}
