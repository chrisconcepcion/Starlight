#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_decode_slice3_i8.cuh"
#include "ops/kernel/gqa_decode_slice3_i8_v2.cuh"
#include "ops/kernel/gqa_attention_decode_i8.cuh"

using namespace starlight::ops;
using namespace starlight::test;
using G = Gqa27Geometry;

namespace {

enum class I8Route { kUnified, kShipped };
inline I8Route i8_decode_route() {
    static const I8Route route = [] {
        const char* e = std::getenv("STARLIGHT_I8_DECODE");
        const I8Route r =
            (e != nullptr && std::string(e) == "shipped") ? I8Route::kShipped
                                                         : I8Route::kUnified;
        std::fprintf(stderr, "[i8-decode-route] %s (STARLIGHT_I8_DECODE=%s)\n",
                     r == I8Route::kShipped ? "shipped" : "unified",
                     e ? e : "<unset>");
        return r;
    }();
    return route;
}

constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int NumPages = 8;
constexpr int Capacity = NumPages * PageKeys;

std::int64_t code_off(int page, int kv_head, int d, int off) {
    return 256 * PageKeys * (kv_head + KVHeads * page) + 256 * off + d;
}
std::int64_t scale_off(int page, int kv_head, int grp, int off) {
    return 4 * PageKeys * (kv_head + KVHeads * page) + 4 * off + grp;
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                  (2.0 / 16777216.0) - 1.0);
    }
};

double dequant(std::int8_t code, __half scale) {
    return static_cast<double>(
        __bfloat162float(__float2bfloat16(static_cast<float>(code) * __half2float(scale))));
}

std::int8_t quant_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return 0; }
    int q = static_cast<int>(std::rint(x * inv_scale));
    return static_cast<std::int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
}

struct Cfg {
    const char* name;
    int tokens;
    int batch;
    int splits;
    int wc;
    std::vector<int> pos;
    std::vector<int> table_rows;
    bool append;
    float scale;
};

struct Data {
    std::vector<std::int8_t> cache_k, cache_v;
    std::vector<__half> k_scale, v_scale;
    std::vector<__nv_bfloat16> q;
    std::vector<__nv_bfloat16> in_k, in_v;
    std::vector<std::int32_t> block_tables;
    std::vector<std::int32_t> table_rows;
    int n_table_rows;
};

Data make_data(const Cfg& cfg, std::uint64_t seed) {
    Data d;
    Rng rng(seed);
    d.cache_k.assign(static_cast<std::size_t>(NumPages) * KVHeads * PageKeys * D, 0);
    d.cache_v.assign(static_cast<std::size_t>(NumPages) * KVHeads * PageKeys * D, 0);
    d.k_scale.assign(static_cast<std::size_t>(NumPages) * KVHeads * PageKeys * 4, 0);
    d.v_scale.assign(static_cast<std::size_t>(NumPages) * KVHeads * PageKeys * 4, 0);
    for (int p = 0; p < NumPages; ++p) {
        for (int h = 0; h < KVHeads; ++h) {
            for (int off = 0; off < PageKeys; ++off) {
                for (int g = 0; g < 4; ++g) {
                    float s = 0.1f + 0.02f * static_cast<float>((off * 7 + g * 3 + p * 11) % 5);
                    d.k_scale[scale_off(p, h, g, off)] = __float2half(s);
                    d.v_scale[scale_off(p, h, g, off)] = __float2half(s + 0.05f);
                }
                for (int dd = 0; dd < D; ++dd) {
                    d.cache_k[code_off(p, h, dd, off)] =
                        static_cast<std::int8_t>(static_cast<int>(rng.next() * 60.0f));
                    d.cache_v[code_off(p, h, dd, off)] =
                        static_cast<std::int8_t>(static_cast<int>(rng.next() * 60.0f));
                }
            }
        }
    }
    d.q.assign(static_cast<std::size_t>(cfg.batch) * cfg.tokens * QHeads * D,
               __float2bfloat16(0.0f));
    for (auto& x : d.q) x = __float2bfloat16(rng.next() * 0.5f);
    d.table_rows = cfg.table_rows;
    d.n_table_rows = static_cast<int>(cfg.table_rows.size());
    d.block_tables.assign(static_cast<std::size_t>(d.n_table_rows) * NumPages, 0);
    for (int r = 0; r < d.n_table_rows; ++r) {
        for (int p = 0; p < NumPages; ++p) {
            d.block_tables[r * NumPages + p] = (p + r) % NumPages;
        }
    }
    if (cfg.append) {
        d.in_k.assign(static_cast<std::size_t>(KVHeads) * D * cfg.tokens,
                      __float2bfloat16(0.0f));
        d.in_v.assign(static_cast<std::size_t>(KVHeads) * D * cfg.tokens,
                      __float2bfloat16(0.0f));
        for (auto& x : d.in_k) x = __float2bfloat16(rng.next());
        for (auto& x : d.in_v) x = __float2bfloat16(rng.next());
    }
    return d;
}

std::vector<double> ref_attention(const Cfg& cfg, const Data& d, int b, int t, int q_head,
                                  const std::vector<std::int8_t>* cache_k_override,
                                  const std::vector<__half>* k_scale_override,
                                  const std::vector<std::int8_t>* cache_v_override,
                                  const std::vector<__half>* v_scale_override) {
    const std::int8_t* ck = cache_k_override ? cache_k_override->data() : d.cache_k.data();
    const __half* ks = k_scale_override ? k_scale_override->data() : d.k_scale.data();
    const std::int8_t* cv = cache_v_override ? cache_v_override->data() : d.cache_v.data();
    const __half* vs = v_scale_override ? v_scale_override->data() : d.v_scale.data();
    const int kv_head = q_head / G::GroupSize;
    const int qabs = cfg.pos[b * cfg.tokens + t];
    const std::int32_t* bt = &d.block_tables[cfg.table_rows[b] * NumPages];
    std::vector<double> Kd((qabs + 1) * D), Vd((qabs + 1) * D);
    for (int j = 0; j <= qabs; ++j) {
        int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask;
        int phys = bt[page];
        for (int dd = 0; dd < D; ++dd) {
            int grp = dd / 64;
            Kd[j * D + dd] = dequant(ck[code_off(phys, kv_head, dd, off)],
                                     ks[scale_off(phys, kv_head, grp, off)]);
            Vd[j * D + dd] = dequant(cv[code_off(phys, kv_head, dd, off)],
                                     vs[scale_off(phys, kv_head, grp, off)]);
        }
    }
    std::vector<double> score(qabs + 1);
    double mx = -1e300;
    for (int j = 0; j <= qabs; ++j) {
        double s = 0.0;
        for (int dd = 0; dd < D; ++dd) {
            s += static_cast<double>(__bfloat162float(d.q[(b * cfg.tokens + t) * QHeads * D +
                                                         q_head * D + dd])) *
                 Kd[j * D + dd];
        }
        score[j] = static_cast<double>(cfg.scale) * s;
        mx = std::max(mx, score[j]);
    }
    double sum = 0.0;
    for (int j = 0; j <= qabs; ++j) sum += std::exp(score[j] - mx);
    std::vector<double> out(D, 0.0);
    for (int dd = 0; dd < D; ++dd) {
        double o = 0.0;
        for (int j = 0; j <= qabs; ++j) o += std::exp(score[j] - mx) / sum * Vd[j * D + dd];
        out[dd] = o;
    }
    return out;
}

std::int64_t out_col(int q_head, int d, int column) {
    return d + D * (q_head + QHeads * column);
}

template <int Tokens, int Wc, bool MB, bool Append>
int run_case_impl(const Cfg& cfg) {
    Data d = make_data(cfg, 0xC0FFEEULL);
    std::vector<std::int8_t> ck_after, cv_after;
    std::vector<__half> ks_after, vs_after;

    if constexpr (Append) {
        ck_after = d.cache_k;
        cv_after = d.cache_v;
        ks_after = d.k_scale;
        vs_after = d.v_scale;
        for (int t = 0; t < Tokens; ++t) {
            int position = cfg.pos[t];
            int page = position >> kPagedKVPageShift, off = position & kPagedKVPageMask;
            int phys = d.block_tables[cfg.table_rows[0] * NumPages + page];
            for (int h = 0; h < KVHeads; ++h) {
                for (int g = 0; g < 4; ++g) {
                    float kamax = 0.0f, vamax = 0.0f;
                    for (int dd = g * 64; dd < g * 64 + 64; ++dd) {
                        kamax = std::max(kamax, std::fabs(
                            __bfloat162float(d.in_k[dd + D * (h + KVHeads * t)])));
                        vamax = std::max(vamax, std::fabs(
                            __bfloat162float(d.in_v[dd + D * (h + KVHeads * t)])));
                    }
                    __half ksh = __float2half_rn(kamax > 0.0f ? kamax / 127.0f : 0.0f);
                    __half vsh = __float2half_rn(vamax > 0.0f ? vamax / 127.0f : 0.0f);
                    float ksf = __half2float(ksh), vsf = __half2float(vsh);
                    float kinv = ksf > 0.0f ? 1.0f / ksf : 0.0f;
                    float vinv = vsf > 0.0f ? 1.0f / vsf : 0.0f;
                    ks_after[scale_off(phys, h, g, off)] = ksh;
                    vs_after[scale_off(phys, h, g, off)] = vsh;
                    for (int dd = g * 64; dd < g * 64 + 64; ++dd) {
                        ck_after[code_off(phys, h, dd, off)] =
                            quant_code(__bfloat162float(d.in_k[dd + D * (h + KVHeads * t)]), kinv);
                        cv_after[code_off(phys, h, dd, off)] =
                            quant_code(__bfloat162float(d.in_v[dd + D * (h + KVHeads * t)]), vinv);
                    }
                }
            }
        }
    }

    const std::size_t tokens = Tokens;
    const std::size_t splits = cfg.splits;
    const std::size_t batch  = MB ? 2 : 1;
    std::vector<__nv_bfloat16> acc(static_cast<std::size_t>(batch) * QHeads * tokens * splits * D,
                                   __float2bfloat16(0.0f));
    std::vector<float> m(static_cast<std::size_t>(batch) * QHeads * tokens * splits, 1e30f),
        l(static_cast<std::size_t>(batch) * QHeads * tokens * splits, -1e30f);
    for (auto& a : acc) a = __float2bfloat16(0.03125f);

    const int full_width = Tokens;
    const std::int32_t table_stride = NumPages;
    std::vector<std::int32_t> pos_dev(cfg.pos.begin(), cfg.pos.end());

    GuardedDeviceBuffer dq(d.q.size() * sizeof(__nv_bfloat16)),
        dck(d.cache_k.size() * sizeof(std::int8_t)), dcv(d.cache_v.size() * sizeof(std::int8_t)),
        dks(d.k_scale.size() * sizeof(__half)), dvs(d.v_scale.size() * sizeof(__half)),
        dbt(d.block_tables.size() * sizeof(std::int32_t)),
        dr(d.table_rows.size() * sizeof(std::int32_t)),
        dp(pos_dev.size() * sizeof(std::int32_t)),
        dac(acc.size() * sizeof(__nv_bfloat16)), dm(m.size() * sizeof(float)),
        dl(l.size() * sizeof(float)),
        din_k(0), din_v(0),
        dout(static_cast<std::size_t>(batch) * tokens * QHeads * D * sizeof(__nv_bfloat16));
    if constexpr (Append) {
        din_k = GuardedDeviceBuffer(d.in_k.size() * sizeof(__nv_bfloat16));
        din_v = GuardedDeviceBuffer(d.in_v.size() * sizeof(__nv_bfloat16));
        din_k.copy_from_host(d.in_k.data(), d.in_k.size() * sizeof(__nv_bfloat16));
        din_v.copy_from_host(d.in_v.data(), d.in_v.size() * sizeof(__nv_bfloat16));
    }
    dq.copy_from_host(d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    dck.copy_from_host(d.cache_k.data(), d.cache_k.size() * sizeof(std::int8_t));
    dcv.copy_from_host(d.cache_v.data(), d.cache_v.size() * sizeof(std::int8_t));
    dks.copy_from_host(d.k_scale.data(), d.k_scale.size() * sizeof(__half));
    dvs.copy_from_host(d.v_scale.data(), d.v_scale.size() * sizeof(__half));
    dbt.copy_from_host(d.block_tables.data(), d.block_tables.size() * sizeof(std::int32_t));
    dr.copy_from_host(d.table_rows.data(), d.table_rows.size() * sizeof(std::int32_t));
    dp.copy_from_host(pos_dev.data(), pos_dev.size() * sizeof(std::int32_t));
    dac.copy_from_host(acc.data(), acc.size() * sizeof(__nv_bfloat16));
    dm.copy_from_host(m.data(), m.size() * sizeof(float));
    dl.copy_from_host(l.data(), l.size() * sizeof(float));

    const dim3 grid(KVHeads, splits, batch);
    if (i8_decode_route() == I8Route::kShipped) {
        if constexpr (Append) {
            GqaAppendInput input{static_cast<const __nv_bfloat16*>(din_k.data()),
                                 static_cast<const __nv_bfloat16*>(din_v.data())};
            cudaFuncSetAttribute(
                &gqa_decode_slice3_i8_kernel<G, Tokens, Wc, MB, false, GqaAppendInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kI8UnifiedSmemBytes<Wc * 16, 32, Wc, 64>);
            gqa_decode_slice3_i8_kernel<G, Tokens, Wc, MB, false, GqaAppendInput>
                <<< grid, Wc * 32, (kI8UnifiedSmemBytes<Wc * 16, 32, Wc, 64>)>>>(
                    static_cast<const __nv_bfloat16*>(dq.data()), input,
                    static_cast<const std::int32_t*>(dp.data()),
                    static_cast<std::int8_t*>(dck.data()), static_cast<std::int8_t*>(dcv.data()),
                    static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                    static_cast<const std::int32_t*>(dbt.data()),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(dr.data()), table_stride, tokens, full_width, 0,
                    Capacity, cfg.scale, static_cast<__nv_bfloat16*>(dac.data()),
                    static_cast<float*>(dm.data()), static_cast<float*>(dl.data()));
        } else {
            cudaFuncSetAttribute(
                &gqa_decode_slice3_i8_kernel<G, Tokens, Wc, MB, false, GqaCachedInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kI8UnifiedSmemBytes<Wc * 16, 32, Wc, 64>);
            gqa_decode_slice3_i8_kernel<G, Tokens, Wc, MB, false, GqaCachedInput>
                <<< grid, Wc * 32, (kI8UnifiedSmemBytes<Wc * 16, 32, Wc, 64>)>>>(
                    static_cast<const __nv_bfloat16*>(dq.data()), GqaCachedInput{},
                    static_cast<const std::int32_t*>(dp.data()),
                    static_cast<std::int8_t*>(dck.data()), static_cast<std::int8_t*>(dcv.data()),
                    static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                    static_cast<const std::int32_t*>(dbt.data()),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(dr.data()), table_stride, tokens, full_width, 0,
                    Capacity, cfg.scale, static_cast<__nv_bfloat16*>(dac.data()),
                    static_cast<float*>(dm.data()), static_cast<float*>(dl.data()));
        }
    } else {
        constexpr int CapRows = Tokens * G::GroupSize;
        constexpr int RowTiles = (CapRows + 15) / 16;
        constexpr int V2Warps = (RowTiles == 1) ? 8 : (RowTiles == 2) ? 8 : 12;
        constexpr int kSmem = kI8V2SmemBytes<G, Tokens, 32, 64>;
        if constexpr (Append) {
            GqaAppendInput input{static_cast<const __nv_bfloat16*>(din_k.data()),
                                 static_cast<const __nv_bfloat16*>(din_v.data())};
            cudaFuncSetAttribute(
                &gqa_decode_slice3_i8_v2_kernel<G, Tokens, V2Warps, MB, false, GqaAppendInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
            gqa_decode_slice3_i8_v2_kernel<G, Tokens, V2Warps, MB, false, GqaAppendInput>
                <<< grid, V2Warps * 32, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(dq.data()), input,
                    static_cast<const std::int32_t*>(dp.data()),
                    static_cast<std::int8_t*>(dck.data()), static_cast<std::int8_t*>(dcv.data()),
                    static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                    static_cast<const std::int32_t*>(dbt.data()),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(dr.data()), table_stride, tokens, full_width, 0,
                    Capacity, cfg.scale, static_cast<__nv_bfloat16*>(dac.data()),
                    static_cast<float*>(dm.data()), static_cast<float*>(dl.data()));
        } else {
            cudaFuncSetAttribute(
                &gqa_decode_slice3_i8_v2_kernel<G, Tokens, V2Warps, MB, false, GqaCachedInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
            gqa_decode_slice3_i8_v2_kernel<G, Tokens, V2Warps, MB, false, GqaCachedInput>
                <<< grid, V2Warps * 32, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(dq.data()), GqaCachedInput{},
                    static_cast<const std::int32_t*>(dp.data()),
                    static_cast<std::int8_t*>(dck.data()), static_cast<std::int8_t*>(dcv.data()),
                    static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                    static_cast<const std::int32_t*>(dbt.data()),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(dr.data()), table_stride, tokens, full_width, 0,
                    Capacity, cfg.scale, static_cast<__nv_bfloat16*>(dac.data()),
                    static_cast<float*>(dm.data()), static_cast<float*>(dl.data()));
        }
    }
    auto kerr = cudaGetLastError();
    if (kerr != cudaSuccess) {
        std::printf("[slice3-I8] %s: KERNEL LAUNCH FAIL %s\n", cfg.name,
                    cudaGetErrorString(kerr));
        return 1;
    }

    constexpr int kReduceBlock = 256;
    constexpr int kDChunk = 64;
    const dim3 reduce_grid(QHeads, (D + kDChunk - 1) / kDChunk, full_width * batch);
    gqa_attention_small_t_reduce_output_kernel<G, kDChunk, true, MB, false, false>
        <<< reduce_grid, kReduceBlock, 0>>>(
            static_cast<const __nv_bfloat16*>(dac.data()), static_cast<const float*>(dm.data()),
            static_cast<const float*>(dl.data()), static_cast<const std::int32_t*>(dp.data()),
            static_cast<const std::int32_t*>(nullptr), tokens, full_width, 0,
            static_cast<std::int32_t>(batch), static_cast<std::int32_t>(splits),
            static_cast<__nv_bfloat16*>(dout.data()));
    auto rerr = cudaGetLastError();
    if (rerr != cudaSuccess) {
        std::printf("[slice3-I8] %s: REDUCE LAUNCH FAIL %s\n", cfg.name,
                    cudaGetErrorString(rerr));
        return 1;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("[slice3-I8] %s: DEVICE SYNC FAIL\n", cfg.name);
        return 1;
    }

    if constexpr (Append) {
        std::vector<std::int8_t> ck_got(d.cache_k.size()), cv_got(d.cache_v.size());
        std::vector<__half> ks_got(d.k_scale.size()), vs_got(d.v_scale.size());
        dck.copy_to_host(ck_got.data(), ck_got.size() * sizeof(std::int8_t));
        dcv.copy_to_host(cv_got.data(), cv_got.size() * sizeof(std::int8_t));
        dks.copy_to_host(ks_got.data(), ks_got.size() * sizeof(__half));
        dvs.copy_to_host(vs_got.data(), vs_got.size() * sizeof(__half));
        int bad = 0;
        for (int t = 0; t < Tokens && bad < 8; ++t) {
            int position = cfg.pos[t];
            int page = position >> kPagedKVPageShift, off = position & kPagedKVPageMask;
            int phys = d.block_tables[cfg.table_rows[0] * NumPages + page];
            for (int h = 0; h < KVHeads; ++h) {
                for (int g = 0; g < 4; ++g) {
                    if (ks_got[scale_off(phys, h, g, off)] !=
                            ks_after[scale_off(phys, h, g, off)] ||
                        vs_got[scale_off(phys, h, g, off)] !=
                            vs_after[scale_off(phys, h, g, off)])
                        bad++;
                    for (int dd = g * 64; dd < g * 64 + 64; dd += 4) {
                        if (ck_got[code_off(phys, h, dd, off)] !=
                                ck_after[code_off(phys, h, dd, off)] ||
                            cv_got[code_off(phys, h, dd, off)] !=
                                cv_after[code_off(phys, h, dd, off)])
                            bad++;
                    }
                }
            }
        }
        if (bad > 0) {
            std::printf("[slice3-I8] %s: FAIL — %d cache-write mismatches (fused append)\n",
                        cfg.name, bad);
            return 1;
        }
    }

    std::vector<__nv_bfloat16> got(static_cast<std::size_t>(batch) * tokens * QHeads * D);
    dout.copy_to_host(got.data(), got.size() * sizeof(__nv_bfloat16));

    const __half* vs_use = Append ? vs_after.data() : d.v_scale.data();
    const std::int8_t* cv_use = Append ? cv_after.data() : d.cache_v.data();
    const std::int32_t* bt_use = &d.block_tables[cfg.table_rows[0] * NumPages];
    double maxV = 0.0;
    for (int b2 = 0; b2 < batch; ++b2) {
        const std::int32_t* bt2 = &d.block_tables[cfg.table_rows[b2] * NumPages];
        for (int t2 = 0; t2 < Tokens; ++t2) {
            int qabs2 = cfg.pos[b2 * cfg.tokens + t2];
            for (int j = 0; j <= qabs2; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask;
                int phys = bt2[page];
                for (int h = 0; h < KVHeads; ++h) {
                    for (int dd = 0; dd < D; ++dd) {
                        double v = dequant(cv_use[code_off(phys, h, dd, off)],
                                           vs_use[scale_off(phys, h, dd / 64, off)]);
                        maxV = std::max(maxV, std::fabs(v));
                    }
                }
            }
        }
    }
    (void)bt_use;
    const double tol = 0.01 + 0.017 * maxV;

    int bad = 0;
    double max_err = 0.0;
    for (int b = 0; b < static_cast<int>(batch) && bad < 8; ++b) {
        for (int t = 0; t < Tokens && bad < 8; ++t) {
            for (int hq = 0; hq < QHeads && bad < 8; ++hq) {
                auto ref = ref_attention(cfg, d, b, t, hq,
                                        Append ? &ck_after : nullptr,
                                        Append ? &ks_after : nullptr,
                                        Append ? &cv_after : nullptr,
                                        Append ? &vs_after : nullptr);
                for (int dd = 0; dd < D; ++dd) {
                    float g = __bfloat162float(got[out_col(hq, dd, b * full_width + t)]);
                    double r = ref[dd];
                    double diff = std::fabs(static_cast<double>(g) - r);
                    max_err = std::max(max_err, diff);
                    if (diff > tol) {
                        if (bad < 4) {
                            std::printf(
                                "  [err] %s b=%d t=%d hq=%d d=%d: got=%f ref=%f (pos=%d)\n",
                                cfg.name, b, t, hq, dd, g, r,
                                cfg.pos[b * cfg.tokens + t]);
                        }
                        bad++;
                        break;
                    }
                }
            }
        }
    }
    if (bad > 0) {
        std::printf("[slice3-I8] %s: FAIL — %d output mismatches (max_err=%.6g tol=%.4g)\n",
                    cfg.name, bad, max_err, tol);
        return 1;
    }
    std::printf("[slice3-I8] %s: OK (max_err=%.6g maxV=%.4g tol=%.4g)\n", cfg.name, max_err,
                maxV, tol);
    return 0;
}

#define DISPATCH_CASE(name, tokens, wc, mb, append, ...) \
    fail += run_case_impl<tokens, wc, mb, append>({name, tokens, mb ? 2 : 1, __VA_ARGS__});

int run_case(const Cfg& cfg) {
    if (cfg.batch == 2) {
        if (cfg.tokens == 1 && !cfg.append && cfg.wc == 2) {
            return run_case_impl<1, 2, true, false>(cfg);
        }
        return 2;
    }
    if (cfg.tokens == 1) {
        if (cfg.wc == 2 && !cfg.append) return run_case_impl<1, 2, false, false>(cfg);
        if (cfg.wc == 2 && cfg.append) return run_case_impl<1, 2, false, true>(cfg);
        if (cfg.wc == 4 && !cfg.append) return run_case_impl<1, 4, false, false>(cfg);
    }
    if (cfg.tokens == 5) {
        if (cfg.wc == 4 && !cfg.append) return run_case_impl<5, 4, false, false>(cfg);
    }
    if (cfg.tokens == 6) {
        if (cfg.wc == 4 && !cfg.append) return run_case_impl<6, 4, false, false>(cfg);
    }
    std::printf("[slice3-I8] %s: no dispatch entry\n", cfg.name);
    return 2;
}

int t6_discriminator() {
    Cfg cfg{"T6-pos0-5", 6, 1, 1, 4, {0, 1, 2, 3, 4, 5}, {0}, false, 0.1f};
    Data d = make_data(cfg, 0xC0FFEEULL);
    const std::size_t tokens = 6, splits = 1, batch = 1;
    const int full_width = 6, table_stride = NumPages;
    std::vector<std::int32_t> pos_dev(cfg.pos.begin(), cfg.pos.end());

    std::vector<__nv_bfloat16> acc_m(static_cast<std::size_t>(QHeads) * tokens * splits * D),
        acc_s(static_cast<std::size_t>(QHeads) * tokens * splits * D);
    std::vector<float> m_m(static_cast<std::size_t>(QHeads) * tokens * splits),
        l_m(static_cast<std::size_t>(QHeads) * tokens * splits),
        m_s(m_m.size()), l_s(l_m.size());
    for (auto& a : acc_m) a = __float2bfloat16(0.03125f);
    for (auto& a : acc_s) a = __float2bfloat16(0.03125f);

    GuardedDeviceBuffer dq(d.q.size() * sizeof(__nv_bfloat16)),
        dck(d.cache_k.size() * sizeof(std::int8_t)), dcv(d.cache_v.size() * sizeof(std::int8_t)),
        dks(d.k_scale.size() * sizeof(__half)), dvs(d.v_scale.size() * sizeof(__half)),
        dbt(d.block_tables.size() * sizeof(std::int32_t)),
        dr(d.table_rows.size() * sizeof(std::int32_t)),
        dp(pos_dev.size() * sizeof(std::int32_t)),
        dam(acc_m.size() * sizeof(__nv_bfloat16)), das(acc_s.size() * sizeof(__nv_bfloat16)),
        dmm(m_m.size() * sizeof(float)), dlm(l_m.size() * sizeof(float)),
        dms(m_s.size() * sizeof(float)), dls(l_s.size() * sizeof(float)),
        dout_m(tokens * QHeads * D * sizeof(__nv_bfloat16)),
        dout_s(tokens * QHeads * D * sizeof(__nv_bfloat16));
    dq.copy_from_host(d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    dck.copy_from_host(d.cache_k.data(), d.cache_k.size() * sizeof(std::int8_t));
    dcv.copy_from_host(d.cache_v.data(), d.cache_v.size() * sizeof(std::int8_t));
    dks.copy_from_host(d.k_scale.data(), d.k_scale.size() * sizeof(__half));
    dvs.copy_from_host(d.v_scale.data(), d.v_scale.size() * sizeof(__half));
    dbt.copy_from_host(d.block_tables.data(), d.block_tables.size() * sizeof(std::int32_t));
    dr.copy_from_host(d.table_rows.data(), d.table_rows.size() * sizeof(std::int32_t));
    dp.copy_from_host(pos_dev.data(), pos_dev.size() * sizeof(std::int32_t));
    dam.copy_from_host(acc_m.data(), acc_m.size() * sizeof(__nv_bfloat16));
    das.copy_from_host(acc_s.data(), acc_s.size() * sizeof(__nv_bfloat16));

    const dim3 grid(KVHeads, splits, batch);
    cudaFuncSetAttribute(&gqa_decode_slice3_i8_kernel<G, 6, 4, false, false, GqaCachedInput>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kI8UnifiedSmemBytes<64, 32, 4, 64>);
    gqa_decode_slice3_i8_kernel<G, 6, 4, false, false, GqaCachedInput>
        <<< grid, 4 * 32, (kI8UnifiedSmemBytes<64, 32, 4, 64>)>>>(static_cast<const __nv_bfloat16*>(dq.data()), GqaCachedInput{},
                              static_cast<const std::int32_t*>(dp.data()),
                              static_cast<std::int8_t*>(dck.data()),
                              static_cast<std::int8_t*>(dcv.data()),
                              static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                              static_cast<const std::int32_t*>(dbt.data()),
                              static_cast<const std::int32_t*>(nullptr),
                              static_cast<const std::int32_t*>(dr.data()), table_stride, tokens,
                              full_width, 0, Capacity, cfg.scale,
                              static_cast<__nv_bfloat16*>(dam.data()),
                              static_cast<float*>(dmm.data()), static_cast<float*>(dlm.data()));
    gqa_attention_decode_i8_tiled_kernel<G, 6, 12, 1, 32, false, false, false, GqaCachedInput>
        <<< grid, 12 * 32, 0>>>(static_cast<const __nv_bfloat16*>(dq.data()), GqaCachedInput{},
                               static_cast<const std::int32_t*>(dp.data()),
                               static_cast<std::int8_t*>(dck.data()),
                               static_cast<std::int8_t*>(dcv.data()),
                               static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                               static_cast<const std::int32_t*>(dbt.data()),
                               static_cast<const std::int32_t*>(nullptr),
                               static_cast<const std::int32_t*>(dr.data()), table_stride,
                               full_width, 0, Capacity, cfg.scale,
                               static_cast<__nv_bfloat16*>(das.data()),
                               static_cast<float*>(dms.data()), static_cast<float*>(dls.data()));
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("[t6-disc] launch fail %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const dim3 reduce_grid(QHeads, (D + 63) / 64, full_width);
    gqa_attention_small_t_reduce_output_kernel<G, 64, true, false, false, false>
        <<< reduce_grid, 256, 0>>>(static_cast<const __nv_bfloat16*>(dam.data()),
                                  static_cast<const float*>(dmm.data()),
                                  static_cast<const float*>(dlm.data()),
                                  static_cast<const std::int32_t*>(dp.data()),
                                  static_cast<const std::int32_t*>(nullptr), tokens, full_width, 0,
                                  static_cast<std::int32_t>(batch), static_cast<std::int32_t>(splits),
                                  static_cast<__nv_bfloat16*>(dout_m.data()));
    gqa_attention_small_t_reduce_output_kernel<G, 64, true, false, false, false>
        <<< reduce_grid, 256, 0>>>(static_cast<const __nv_bfloat16*>(das.data()),
                                  static_cast<const float*>(dms.data()),
                                  static_cast<const float*>(dlm.data()),
                                  static_cast<const std::int32_t*>(dp.data()),
                                  static_cast<const std::int32_t*>(nullptr), tokens, full_width, 0,
                                  static_cast<std::int32_t>(batch), static_cast<std::int32_t>(splits),
                                  static_cast<__nv_bfloat16*>(dout_s.data()));
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("[t6-disc] sync fail\n");
        return 1;
    }
    std::vector<__nv_bfloat16> got_m(tokens * QHeads * D), got_s(tokens * QHeads * D);
    dout_m.copy_to_host(got_m.data(), got_m.size() * sizeof(__nv_bfloat16));
    dout_s.copy_to_host(got_s.data(), got_s.size() * sizeof(__nv_bfloat16));

    double em = 0.0, es = 0.0, diff = 0.0;
    int worst_m = -1, worst_s = -1, worst_d = -1;
    for (int t = 0; t < 6; ++t) {
        for (int hq = 0; hq < QHeads; ++hq) {
            auto ref = ref_attention(cfg, d, 0, t, hq, nullptr, nullptr, nullptr, nullptr);
            for (int dd = 0; dd < D; ++dd) {
                float gm = __bfloat162float(got_m[out_col(hq, dd, t)]);
                float gs = __bfloat162float(got_s[out_col(hq, dd, t)]);
                double rm = std::fabs(static_cast<double>(gm) - ref[dd]);
                double rs = std::fabs(static_cast<double>(gs) - ref[dd]);
                double rd = std::fabs(static_cast<double>(gm) - gs);
                if (rm > em) { em = rm; worst_m = t * QHeads * D + hq * D + dd; }
                if (rs > es) { es = rs; worst_s = t * QHeads * D + hq * D + dd; }
                if (rd > diff) { diff = rd; worst_d = t * QHeads * D + hq * D + dd; }
            }
        }
    }
    std::printf("[t6-disc] unified-vs-oracle max_err=%.6g (t=%d hq=%d d=%d)\n", em,
                worst_m / (QHeads * D), (worst_m / D) % QHeads, worst_m % D);
    std::printf("[t6-disc] shipped-vs-oracle max_err=%.6g (t=%d hq=%d d=%d)\n", es,
                worst_s / (QHeads * D), (worst_s / D) % QHeads, worst_s % D);
    std::printf("[t6-disc] unified-vs-shipped max_diff=%.6g (t=%d hq=%d d=%d)\n", diff,
                worst_d / (QHeads * D), (worst_d / D) % QHeads, worst_d % D);
    if (em > es + 1e-3) {
        std::printf("[t6-disc] REGRESSION: unified %.6g > shipped %.6g vs oracle\n", em, es);
        return 1;
    }
    return 0;
}

int v2_discriminator() {
    Cfg cfg{"V2-T1-pos0", 1, 1, 1, 8, {0}, {0}, false, 0.1f};
    Data d = make_data(cfg, 0xC0FFEEULL);
    const std::size_t tokens = 1, splits = 1, batch = 1;
    const int full_width = 1, table_stride = NumPages;
    std::vector<std::int32_t> pos_dev(cfg.pos.begin(), cfg.pos.end());
    std::vector<__nv_bfloat16> acc_a(static_cast<std::size_t>(QHeads) * tokens * splits * D), acc_b(acc_a.size()), acc_c(acc_a.size());
    std::vector<float> m_a(static_cast<std::size_t>(QHeads) * tokens * splits), l_a(m_a.size()),
        m_b(m_a.size()), l_b(m_a.size()), m_c(m_a.size()), l_c(m_a.size());
    for (auto& a : acc_a) a = __float2bfloat16(0.03125f);
    for (auto& a : acc_b) a = __float2bfloat16(0.03125f);
    for (auto& a : acc_c) a = __float2bfloat16(0.03125f);
    GuardedDeviceBuffer dq(d.q.size() * sizeof(__nv_bfloat16)),
        dck(d.cache_k.size() * sizeof(std::int8_t)), dcv(d.cache_v.size() * sizeof(std::int8_t)),
        dks(d.k_scale.size() * sizeof(__half)), dvs(d.v_scale.size() * sizeof(__half)),
        dbt(d.block_tables.size() * sizeof(std::int32_t)),
        dr(d.table_rows.size() * sizeof(std::int32_t)),
        dp(pos_dev.size() * sizeof(std::int32_t)),
        daa(acc_a.size() * sizeof(__nv_bfloat16)), dab(acc_b.size() * sizeof(__nv_bfloat16)),
        dac(acc_c.size() * sizeof(__nv_bfloat16)), dma(m_a.size() * sizeof(float)),
        dla(l_a.size() * sizeof(float)), dmb(m_b.size() * sizeof(float)),
        dlb(l_b.size() * sizeof(float)), dmc(m_c.size() * sizeof(float)),
        dlc(l_c.size() * sizeof(float)), dout_a(tokens * QHeads * D * sizeof(__nv_bfloat16)),
        dout_b(tokens * QHeads * D * sizeof(__nv_bfloat16)),
        dout_c(tokens * QHeads * D * sizeof(__nv_bfloat16));
    dq.copy_from_host(d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    dck.copy_from_host(d.cache_k.data(), d.cache_k.size() * sizeof(std::int8_t));
    dcv.copy_from_host(d.cache_v.data(), d.cache_v.size() * sizeof(std::int8_t));
    dks.copy_from_host(d.k_scale.data(), d.k_scale.size() * sizeof(__half));
    dvs.copy_from_host(d.v_scale.data(), d.v_scale.size() * sizeof(__half));
    dbt.copy_from_host(d.block_tables.data(), d.block_tables.size() * sizeof(std::int32_t));
    dr.copy_from_host(d.table_rows.data(), d.table_rows.size() * sizeof(std::int32_t));
    dp.copy_from_host(pos_dev.data(), pos_dev.size() * sizeof(std::int32_t));
    daa.copy_from_host(acc_a.data(), acc_a.size() * sizeof(__nv_bfloat16));
    dab.copy_from_host(acc_b.data(), acc_b.size() * sizeof(__nv_bfloat16));
    dac.copy_from_host(acc_c.data(), acc_c.size() * sizeof(__nv_bfloat16));

    const dim3 grid(KVHeads, splits, batch);
    gqa_attention_decode_i8_tiled_kernel<G, 1, 8, 2, 32, false, false, false, GqaCachedInput>
        <<< grid, 8 * 32, 0>>>(static_cast<const __nv_bfloat16*>(dq.data()), GqaCachedInput{},
                               static_cast<const std::int32_t*>(dp.data()),
                               static_cast<std::int8_t*>(dck.data()),
                               static_cast<std::int8_t*>(dcv.data()),
                               static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                               static_cast<const std::int32_t*>(dbt.data()),
                               static_cast<const std::int32_t*>(nullptr),
                               static_cast<const std::int32_t*>(dr.data()), table_stride,
                               full_width, 0, Capacity, cfg.scale,
                               static_cast<__nv_bfloat16*>(daa.data()),
                               static_cast<float*>(dma.data()), static_cast<float*>(dla.data()));
    {
        constexpr int kSmem = kI8V2SmemBytes<G, 1, 32, 64>;
        cudaFuncSetAttribute(&gqa_decode_slice3_i8_v2_kernel<G, 1, 8, false, false, GqaCachedInput>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        gqa_decode_slice3_i8_v2_kernel<G, 1, 8, false, false, GqaCachedInput>
            <<< grid, 8 * 32, kSmem>>>(static_cast<const __nv_bfloat16*>(dq.data()),
                                       GqaCachedInput{}, static_cast<const std::int32_t*>(dp.data()),
                                       static_cast<std::int8_t*>(dck.data()),
                                       static_cast<std::int8_t*>(dcv.data()),
                                       static_cast<__half*>(dks.data()),
                                       static_cast<__half*>(dvs.data()),
                                       static_cast<const std::int32_t*>(dbt.data()),
                                       static_cast<const std::int32_t*>(nullptr),
                                       static_cast<const std::int32_t*>(dr.data()), table_stride,
                                       tokens, full_width, 0, Capacity, cfg.scale,
                                       static_cast<__nv_bfloat16*>(dab.data()),
                                       static_cast<float*>(dmb.data()), static_cast<float*>(dlb.data()));
    }
    {
        constexpr int kSmem = kI8UnifiedSmemBytes<32, 32, 2, 64>;
        cudaFuncSetAttribute(&gqa_decode_slice3_i8_kernel<G, 1, 2, false, false, GqaCachedInput>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        gqa_decode_slice3_i8_kernel<G, 1, 2, false, false, GqaCachedInput>
            <<< grid, 2 * 32, kSmem>>>(static_cast<const __nv_bfloat16*>(dq.data()),
                                       GqaCachedInput{}, static_cast<const std::int32_t*>(dp.data()),
                                       static_cast<std::int8_t*>(dck.data()),
                                       static_cast<std::int8_t*>(dcv.data()),
                                       static_cast<__half*>(dks.data()),
                                       static_cast<__half*>(dvs.data()),
                                       static_cast<const std::int32_t*>(dbt.data()),
                                       static_cast<const std::int32_t*>(nullptr),
                                       static_cast<const std::int32_t*>(dr.data()), table_stride,
                                       tokens, full_width, 0, Capacity, cfg.scale,
                                       static_cast<__nv_bfloat16*>(dac.data()),
                                       static_cast<float*>(dmc.data()), static_cast<float*>(dlc.data()));
    }
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("[v2-disc] launch fail %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const dim3 reduce_grid(QHeads, (D + 63) / 64, full_width);
    auto reduce = [&](const GuardedDeviceBuffer& da, const GuardedDeviceBuffer& dm,
                      const GuardedDeviceBuffer& dl, GuardedDeviceBuffer& dout) {
        gqa_attention_small_t_reduce_output_kernel<G, 64, true, false, false, false>
            <<< reduce_grid, 256, 0>>>(static_cast<const __nv_bfloat16*>(da.data()),
                                       static_cast<const float*>(dm.data()),
                                       static_cast<const float*>(dl.data()),
                                       static_cast<const std::int32_t*>(dp.data()),
                                       static_cast<const std::int32_t*>(nullptr), tokens, full_width,
                                       0, static_cast<std::int32_t>(batch),
                                       static_cast<std::int32_t>(splits),
                                       static_cast<__nv_bfloat16*>(dout.data()));
    };
    reduce(daa, dma, dla, dout_a);
    reduce(dab, dmb, dlb, dout_b);
    reduce(dac, dmc, dlc, dout_c);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("[v2-disc] sync fail\n");
        return 1;
    }
    std::vector<__nv_bfloat16> got_a(tokens * QHeads * D), got_b(tokens * QHeads * D), got_c(tokens * QHeads * D);
    dout_a.copy_to_host(got_a.data(), got_a.size() * sizeof(__nv_bfloat16));
    dout_b.copy_to_host(got_b.data(), got_b.size() * sizeof(__nv_bfloat16));
    dout_c.copy_to_host(got_c.data(), got_c.size() * sizeof(__nv_bfloat16));
    double eab = 0.0, eac = 0.0, ebo = 0.0;
    for (int hq = 0; hq < QHeads; ++hq) {
        auto ref = ref_attention(cfg, d, 0, 0, hq, nullptr, nullptr, nullptr, nullptr);
        for (int dd = 0; dd < D; ++dd) {
            float ga = __bfloat162float(got_a[out_col(hq, dd, 0)]);
            float gb = __bfloat162float(got_b[out_col(hq, dd, 0)]);
            float gc = __bfloat162float(got_c[out_col(hq, dd, 0)]);
            eab = std::max(eab, std::fabs(static_cast<double>(ga) - gb));
            eac = std::max(eac, std::fabs(static_cast<double>(gc) - gb));
            ebo = std::max(ebo, std::fabs(static_cast<double>(gb) - ref[dd]));
        }
    }
    std::printf("[v2-disc] v2-vs-shipped max_diff=%.6g | unified-vs-v2 max_diff=%.6g | v2-vs-oracle max_err=%.6g\n",
                eab, eac, ebo);
    if (eab > 0.0) { std::printf("[v2-disc] FAIL: v2 != shipped\n"); return 1; }
    return 0;
}

}

int main() {
    i8_decode_route();
    int fail = 0;
    fail += v2_discriminator();
    fail += t6_discriminator();
    fail += run_case({"T1-pos0", 1, 1, 1, 2, {0}, {0}, false, 0.1f});
    fail += run_case({"T1-pos40-s8", 1, 1, 8, 2, {40}, {0}, false, 0.1f});
    fail += run_case({"T1-pos130-wc4", 1, 1, 8, 4, {130}, {0}, false, 0.1f});
    fail += run_case({"T1-pos130-s8", 1, 1, 8, 2, {130}, {0}, false, 0.1f});
    fail += run_case({"T5-pos10-14", 5, 1, 1, 4, {10, 11, 12, 13, 14}, {0}, false, 0.1f});
    fail += run_case({"T5-pos200-204-s8", 5, 1, 8, 4, {200, 201, 202, 203, 204}, {0}, false,
                     0.1f});
    fail += run_case({"T6-pos0-5", 6, 1, 1, 4, {0, 1, 2, 3, 4, 5}, {0}, false, 0.1f});
    fail += run_case({"APPEND-T1-pos7", 1, 1, 1, 2, {7}, {0}, true, 0.1f});
    fail += run_case({"MB2-T1-pos5-9-s8", 1, 2, 8, 2, {5, 9}, {0, 1}, false, 0.1f});
    std::printf("starlight_slice3_i8_test: %s\n", fail == 0 ? "PASS (oracle match)" : "FAIL");
    return fail;
}
