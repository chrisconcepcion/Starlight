#include <cuda_bf16.h>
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
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::test;
using G = Gqa27Geometry;

namespace {

constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int Group    = G::GroupSize;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int NumPages = 8;
constexpr int Capacity = NumPages * PageKeys;

constexpr int KC       = kKvarnAttnD * kKvarnAttnG * 5 / 8;
constexpr int VC       = kKvarnAttnD * kKvarnAttnG * 4 / 8;
constexpr int KRowBytes = PageKeys * 5 / 8;
constexpr int MaxTail  = PageKeys - 1;
constexpr int SFields  = 1152;

constexpr int NLayers = 3;
constexpr int Layer   = 1;

constexpr float kScale = 0.25f;

std::int64_t kcode_base(int phys, int h) { return (std::int64_t)(h + KVHeads * phys) * KC; }
std::int64_t vcode_base(int phys, int h) { return (std::int64_t)(h + KVHeads * phys) * VC; }
std::int64_t scale_idx(int h, int phys, int field) {
    return (std::int64_t)field + (std::int64_t)SFields * (Layer + NLayers * (h + KVHeads * phys));
}
std::int64_t tail_k_idx(int h, int ti, int d) { return ti + PageKeys * (d + D * h); }
std::int64_t tail_v_idx(int h, int ti, int d) { return d + D * (ti + PageKeys * h); }
std::int64_t q_idx(int qh, int d, int tok) { return (std::int64_t)d + (std::int64_t)D * (qh + QHeads * tok); }

float unpack_code_host(const std::uint8_t* row, int idx, int bits) {
    const int bit  = idx * bits;
    const int byte = bit >> 3;
    const std::uint32_t acc = static_cast<std::uint32_t>(row[byte]) |
                              (static_cast<std::uint32_t>(row[byte + 1]) << 8);
    return static_cast<float>((acc >> (bit & 7)) & ((1u << bits) - 1u));
}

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

Data build(const Cfg& cfg, bool mutate_k = false) {
    Data d;
    Rng rng(0x51eed7eu + cfg.tokens * 131u + cfg.tail_count * 17u + cfg.packed_pages * 7u);
    d.k_codes.assign((std::size_t)NumPages * KVHeads * KC, 0);
    d.v_codes.assign((std::size_t)NumPages * KVHeads * VC, 0);
    for (auto& b : d.k_codes) b = rng.byte();
    for (auto& b : d.v_codes) b = rng.byte();

    d.scales.assign((std::size_t)SFields * NLayers * KVHeads * NumPages, 0.0f);
    for (int l = 0; l < NLayers; ++l) {
        for (int h = 0; h < KVHeads; ++h) {
            for (int pg = 0; pg < NumPages; ++pg) {
                float* T = d.scales.data() + (std::size_t)SFields * (l + NLayers * (h + KVHeads * pg));
                for (int d2 = 0; d2 < D; ++d2) {
                    T[d2]       = 0.03f + 0.02f * rng.next();
                    T[256 + d2] = 0.6f * rng.next();
                    T[576 + d2] = 1.0f + 0.5f * rng.next();
                }
                for (int g = 0; g < PageKeys; ++g) {
                    T[512 + g]  = 1.0f + 0.5f * rng.next();
                    T[832 + g]  = 0.6f * rng.next();
                    T[1088 + g] = 0.05f + 0.03f * rng.next();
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
                    const std::uint8_t* row = kp + (std::size_t)dd * KRowBytes;
                    float code = unpack_code_host(row, off, 5);
                    if (mutate_k && dd < 16) { code = (float)((int(code) + 16) & 0x1F); }
                    kd[dd] = ((code * d.scl(scale_idx(kv_head, phys, dd)) +
                               d.scl(scale_idx(kv_head, phys, 256 + dd))) *
                              d.scl(scale_idx(kv_head, phys, 512 + off)));
                }
                fwht_norm_f(kd);

                const float s_row = d.scl(scale_idx(kv_head, phys, 1088 + off));
                const float zp    = d.scl(scale_idx(kv_head, phys, 832 + off));
                for (int dd = 0; dd < D; dd += 2) {
                    const std::uint8_t byte = vp[(std::size_t)off * (D / 2) + (dd >> 1)];
                    vd[dd]     = ((float)(byte & 0x0Fu) * s_row + zp) *
                                 d.scl(scale_idx(kv_head, phys, 576 + dd));
                    vd[dd + 1] = ((float)((byte >> 4) & 0x0Fu) * s_row + zp) *
                                 d.scl(scale_idx(kv_head, phys, 576 + dd + 1));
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

std::vector<double> ref_attention(const Cfg& cfg, const Data& d) {
    std::vector<double> out((std::size_t)QHeads * cfg.tokens * D, 0.0);
    for (int t = 0; t < cfg.tokens; ++t) {
        const int qabs = d.pos[t];
        for (int qh = 0; qh < QHeads; ++qh) {
            const int kv_head = qh / Group;
            std::vector<double> score(qabs + 1, 0.0);
            double mx = -1e30;
            for (int key = 0; key <= qabs; ++key) {
                double acc = 0.0;
                for (int dd = 0; dd < D; ++dd) {
                    acc += (double)__bfloat162float(d.q[q_idx(qh, dd, t)]) *
                           (double)d.K[((std::size_t)key * KVHeads + kv_head) * D + dd];
                }
                score[key] = acc * kScale;
                mx = std::max(mx, score[key]);
            }
            double sum = 0.0;
            for (auto& s : score) { s = std::exp(s - mx); sum += s; }
            for (int dd = 0; dd < D; ++dd) {
                double acc = 0.0;
                for (int key = 0; key <= qabs; ++key) {
                    acc += score[key] *
                           (double)d.V[((std::size_t)key * KVHeads + kv_head) * D + dd];
                }
                out[q_idx(qh, dd, t)] = acc / sum;
            }
        }
    }
    return out;
}

template <int TokenTile, int WarpsPerCta>
int run_case(const Cfg& cfg, bool mutate = false) {
    constexpr int Br = 16 * WarpsPerCta;
    static_assert(WarpsPerCta * 16 >= TokenTile * Group, "Br must cover row_count");
    if (cfg.tokens != TokenTile || cfg.wc != WarpsPerCta) {
        return 0;
    }
    const int key_base = cfg.packed_pages * PageKeys;
    if (key_base + cfg.tail_count != window_of(cfg) || cfg.tail_count > MaxTail ||
        cfg.packed_pages > NumPages) {
        std::printf("[k5v4] BAD CONFIG %s\n", cfg.name);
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

    auto* kern = gqa_decode_slice6_kvarn_k5v4_kernel<G, TokenTile, WarpsPerCta, false, false>;
    constexpr int kDynBytes = kKvarnK5V4StageSmemBytes;
    const cudaError_t attr =
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynBytes);
    if (attr != cudaSuccess) {
        std::printf("[k5v4] %s: cudaFuncSetAttribute(%dB) failed: %s\n", cfg.name,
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
            std::printf("[k5v4] %s: launch/sync failed: %s\n", cfg.name, cudaGetErrorString(e));
            cudaGetLastError();
            return env_unavailable(e) ? 2 : 1;
        }
    }

    constexpr int kDChunk = 64, kReduceBlock = 256;
    const dim3 rgrid(QHeads, (D + kDChunk - 1) / kDChunk, tokens * 1);
    gqa_attention_small_t_reduce_output_kernel<G, kDChunk, false, false, false, false>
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
            std::printf("[k5v4] %s: reduce failed: %s\n", cfg.name, cudaGetErrorString(e));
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
    std::printf("[k5v4] %-28s max_err=%.6g tol=%.6g %s\n",
                cfg.name, max_err, tol, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run(const Cfg& cfg, bool mutate = false) {
    switch (cfg.tokens * 10 + cfg.wc) {
    case 12: return run_case<1, 2>(cfg, mutate);
    case 24: return run_case<2, 4>(cfg, mutate);
    case 34: return run_case<3, 4>(cfg, mutate);
    case 44: return run_case<4, 4>(cfg, mutate);
    case 54: return run_case<5, 4>(cfg, mutate);
    case 64: return run_case<6, 4>(cfg, mutate);
    default: return 1;
    }
}

}

int main(int argc, char** argv) {
    bool run_mutation = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mutate-k") == 0) run_mutation = true;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("starlight_slice9_kvarn_k5v4_verify_test: SKIP (no CUDA device available)\n");
        return 77;
    }

    std::printf("--- K5V4 slice6 multi-token verify oracle (default <5,4> instantiation) ---\n");
    int fail = 0;
    const auto check = [&](const Cfg& c) {
        const int rc = run(c, run_mutation);
        if (rc == 1) { ++fail; }
    };
    check({"T1 decode@130 mixed", 1, 2, 8, 2, 3, 130});
    check({"T6 prompt@0 all-tail", 6, 4, 1, 0, 6, 0});
    check({"T5 verify@10 all-tail", 5, 4, 1, 0, 15, 10});
    check({"T5 verify@200 mixed", 5, 4, 8, 3, 13, 200});
    check({"T4 verify@100 tail=40", 4, 4, 8, 1, 40, 100});
    check({"T3 verify@42 all-tail", 3, 4, 8, 0, 45, 42});
    check({"T2 tile-boundary key63/64", 2, 4, 4, 1, 1, 63});

    if (fail > 0) {
        std::printf("starlight_slice9_kvarn_k5v4_verify_test: %s (%d failed)\n",
                    run_mutation ? "FAIL (deliberate break: --mutate-k)" : "FAIL", fail);
        return 1;
    }
    std::printf("starlight_slice9_kvarn_k5v4_verify_test: PASS\n");
    return 0;
}
