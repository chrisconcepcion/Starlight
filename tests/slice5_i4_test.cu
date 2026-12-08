#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_decode_slice5_i4.cuh"
#include "core/arena.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::test;
#ifdef I4_ORACLE_GEOMETRY_TP2
using G = Gqa27TpGeometry;
#else
using G = Gqa27Geometry;
#endif

namespace {
constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int NumPages = 8;
constexpr int Capacity = NumPages * PageKeys;
constexpr int CodeRow  = D / 2;

std::int64_t code_byte_off(int page, int kv_head, int d, int off) {
    return (std::int64_t)CodeRow * PageKeys * (kv_head + KVHeads * page) +
           (std::int64_t)CodeRow * off + (d / 2);
}
std::int64_t scale_off(int page, int kv_head, int grp, int off) {
    return 4LL * PageKeys * (kv_head + KVHeads * page) + 4LL * off + grp;
}

std::uint8_t pack_pair(std::int8_t lo, std::int8_t hi) {
    return (std::uint8_t)(((unsigned)(hi) & 0xFu) << 4 | ((unsigned)(lo) & 0xFu));
}
int nib(unsigned b, int idx) { int n = idx == 0 ? (int)(b & 0xFu) : (int)(b >> 4); return (n ^ 8) - 8; }

double deq(std::uint8_t byte, int idx, __half s) {
    return (double)__bfloat162float(__float2bfloat16((float)nib(byte, idx) * __half2float(s)));
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (float)(((s >> 40) & 0xFFFFFF) * (2.0 / 16777216.0) - 1.0);
    }
};

struct Cfg {
    const char* name;
    int tokens, batch, splits, wc;
    std::vector<int> pos;
    std::vector<int> table_rows;
    bool append;
    float scale;
    bool masked = false;
    bool wide = false;
};

struct Data {
    std::vector<std::uint8_t> cache_k, cache_v;
    std::vector<__half> k_scale, v_scale;
    std::vector<__nv_bfloat16> q, in_k, in_v;
    std::vector<std::int32_t> block_tables, table_rows;
};

Data make_data(const Cfg& cfg, std::uint64_t seed) {
    Data d; Rng rng(seed);
    const std::size_t cbytes = (std::size_t)NumPages * KVHeads * PageKeys * CodeRow;
    d.cache_k.assign(cbytes, 0); d.cache_v.assign(cbytes, 0);
    d.k_scale.assign((std::size_t)NumPages * KVHeads * PageKeys * 4, __float2half(0.f));
    d.v_scale.assign((std::size_t)NumPages * KVHeads * PageKeys * 4, __float2half(0.f));
    for (int p = 0; p < NumPages; ++p)
      for (int h = 0; h < KVHeads; ++h)
        for (int off = 0; off < PageKeys; ++off) {
          for (int g = 0; g < 4; ++g) {
            float s = 0.1f + 0.02f * (float)((off * 7 + g * 3 + p * 11) % 5);
            d.k_scale[scale_off(p,h,g,off)] = __float2half(s);
            d.v_scale[scale_off(p,h,g,off)] = __float2half(s + 0.05f);
          }
          for (int dd = 0; dd < D; dd += 2) {
            auto mk = [&]{ int v = (int)std::lround(rng.next()*7.0); v=std::max(-7,std::min(7,v)); return (std::int8_t)v; };
            d.cache_k[code_byte_off(p,h,dd,off)] = pack_pair(mk(), mk());
            d.cache_v[code_byte_off(p,h,dd,off)] = pack_pair(mk(), mk());
          }
        }
    d.q.assign((std::size_t)cfg.batch * cfg.tokens * QHeads * D, __float2bfloat16(0.f));
    for (auto& x : d.q) x = __float2bfloat16(rng.next() * 0.5f);
    d.table_rows = cfg.table_rows;
    const int ntr = (int)cfg.table_rows.size();
    d.block_tables.assign((std::size_t)ntr * NumPages, 0);
    for (int r = 0; r < ntr; ++r)
        for (int p = 0; p < NumPages; ++p) d.block_tables[r*NumPages+p] = (p + r) % NumPages;
    if (cfg.append) {
        d.in_k.assign((std::size_t)KVHeads*D*cfg.tokens*cfg.batch, __float2bfloat16(0.f));
        d.in_v.assign((std::size_t)KVHeads*D*cfg.tokens*cfg.batch, __float2bfloat16(0.f));
        for (auto& x : d.in_k) x = __float2bfloat16(rng.next());
        for (auto& x : d.in_v) x = __float2bfloat16(rng.next());
    }
    return d;
}
}

namespace {
std::vector<double> ref_attention(const Cfg& cfg, const Data& d, const std::vector<std::uint8_t>& ck,
                                  const std::vector<__half>& ks, const std::vector<std::uint8_t>& cv,
                                  const std::vector<__half>& vs, int b, int t, int q_head) {
    const int kv_head = q_head / G::GroupSize;
    const int qabs = cfg.pos[b * cfg.tokens + t];
    const std::int32_t* bt = &d.block_tables[cfg.table_rows[b] * NumPages];
    std::vector<double> score(qabs + 1);
    double mx = -1e300;
    std::vector<double> Kd(D);
    for (int j = 0; j <= qabs; ++j) {
        int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = bt[page];
        double s = 0.0;
        for (int dd = 0; dd < D; ++dd) {
            double kd = deq(ck[code_byte_off(phys, kv_head, dd, off)], dd & 1,
                            ks[scale_off(phys, kv_head, dd / 64, off)]);
            s += (double)__bfloat162float(d.q[((std::size_t)(b * cfg.tokens + t) * QHeads + q_head) * D + dd]) * kd;
        }
        score[j] = (double)cfg.scale * s;
        mx = std::max(mx, score[j]);
    }
    double sum = 0.0;
    for (int j = 0; j <= qabs; ++j) sum += std::exp(score[j] - mx);
    std::vector<double> out(D, 0.0);
    for (int dd = 0; dd < D; ++dd) {
        double o = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = bt[page];
            o += std::exp(score[j] - mx) / sum *
                 deq(cv[code_byte_off(phys, kv_head, dd, off)], dd & 1,
                     vs[scale_off(phys, kv_head, dd / 64, off)]);
        }
        out[dd] = o;
    }
    return out;
}

int append_quant_mismatches(const Cfg& cfg, const Data& d, int tokens, int batch,
                            const std::vector<std::uint8_t>& ck, const std::vector<std::uint8_t>& cv,
                            const std::vector<__half>& ks, const std::vector<__half>& vs) {
    int qbad = 0;
    for (int b = 0; b < batch && qbad < 8; ++b) {
        const std::int32_t* bt = &d.block_tables[cfg.table_rows[b] * NumPages];
        for (int t = 0; t < tokens && qbad < 8; ++t) {
            const int position = cfg.pos[b * tokens + t];
            const int page = position >> kPagedKVPageShift;
            const int off = position & kPagedKVPageMask;
            const int phys = bt[page];
            for (int h = 0; h < KVHeads; ++h) {
                for (int g = 0; g < 4; ++g) {
                    float kamax = 0.f, vamax = 0.f;
                    for (int i = 0; i < 64; ++i) {
                        const int dd = g * 64 + i;
                        const std::size_t src =
                            (((std::size_t)b * tokens + t) * KVHeads + h) * D + dd;
                        kamax = std::max(kamax, std::fabs(__bfloat162float(d.in_k[src])));
                        vamax = std::max(vamax, std::fabs(__bfloat162float(d.in_v[src])));
                    }
                    const __half ksh =
                        __float2half_rn(kamax > 0.f ? kamax / 7.0f : 0.0f);
                    const __half vsh =
                        __float2half_rn(vamax > 0.f ? vamax / 7.0f : 0.0f);
                    if (__half2float(ks[scale_off(phys, h, g, off)]) !=
                            __half2float(ksh) ||
                        __half2float(vs[scale_off(phys, h, g, off)]) !=
                            __half2float(vsh)) {
                        ++qbad;
                    }
                    auto qcode = [](float x, float s) {
                        if (!(s > 0.f)) return (std::int8_t)0;
                        long r = std::lrint((double)x / (double)s);
                        r = std::max(-7L, std::min(7L, r));
                        return (std::int8_t)r;
                    };
                    for (int i = 0; i < 64; i += 2) {
                        const int dd = g * 64 + i;
                        const std::size_t s0 =
                            (((std::size_t)b * tokens + t) * KVHeads + h) * D + dd;
                        const float kinv = __half2float(ksh), vinv = __half2float(vsh);
                        const std::uint8_t kexp = pack_pair(
                            qcode(__bfloat162float(d.in_k[s0]), kinv),
                            qcode(__bfloat162float(d.in_k[s0 + 1]), kinv));
                        const std::uint8_t vexp = pack_pair(
                            qcode(__bfloat162float(d.in_v[s0]), vinv),
                            qcode(__bfloat162float(d.in_v[s0 + 1]), vinv));
                        if (ck[code_byte_off(phys, h, dd, off)] != kexp ||
                            cv[code_byte_off(phys, h, dd, off)] != vexp) {
                            ++qbad;
                        }
                    }
                }
            }
        }
    }
    if (qbad) {
        std::printf("[i4] %-22s FAIL  %d fused-append quantize mismatches vs host ref\n",
                    cfg.name, qbad);
        return 1;
    }
    return 0;
}

template <int Tokens, int Wc, bool MB, bool Append>
int run_case(const Cfg& cfg) {
    Data d = make_data(cfg, 0xC0FFEEULL + Tokens * 7919 + Wc * 131 + (MB ? 17 : 3) + (Append ? 991 : 0));
    const std::size_t batch = MB ? 2 : 1;
    const std::size_t splits = cfg.splits;

    std::vector<__nv_bfloat16> acc(batch * QHeads * Tokens * splits * D, __float2bfloat16(0.03125f));
    std::vector<float> m(batch * QHeads * Tokens * splits, 1e30f),
                       l(batch * QHeads * Tokens * splits, -1e30f);

    GuardedDeviceBuffer dq(d.q.size() * 2), dck(d.cache_k.size()), dcv(d.cache_v.size()),
        dks(d.k_scale.size() * 2), dvs(d.v_scale.size() * 2),
        dbt(d.block_tables.size() * 4), dr(d.table_rows.size() * 4),
        dp(cfg.pos.size() * 4), dac(acc.size() * 2), dm(m.size() * 4), dl(l.size() * 4),
        din_k(Append ? d.in_k.size() * 2 : 0), din_v(Append ? d.in_v.size() * 2 : 0),
        dout(batch * Tokens * QHeads * D * 2);
    dq.copy_from_host(d.q.data(), d.q.size() * 2);
    dck.copy_from_host(d.cache_k.data(), d.cache_k.size());
    dcv.copy_from_host(d.cache_v.data(), d.cache_v.size());
    dks.copy_from_host(d.k_scale.data(), d.k_scale.size() * 2);
    dvs.copy_from_host(d.v_scale.data(), d.v_scale.size() * 2);
    dbt.copy_from_host(d.block_tables.data(), d.block_tables.size() * 4);
    dr.copy_from_host(d.table_rows.data(), d.table_rows.size() * 4);
    dp.copy_from_host(cfg.pos.data(), cfg.pos.size() * 4);
    dac.copy_from_host(acc.data(), acc.size() * 2);
    dm.copy_from_host(m.data(), m.size() * 4);
    dl.copy_from_host(l.data(), l.size() * 4);
    if constexpr (Append) {
        din_k.copy_from_host(d.in_k.data(), d.in_k.size() * 2);
        din_v.copy_from_host(d.in_v.data(), d.in_v.size() * 2);
    }

    const dim3 grid(KVHeads, splits, batch);
    constexpr int kSmem = kI4SmemBytes<G, Tokens, Wc>;
    static_assert(Wc % kI4RowTiles<G, Tokens> == 0, "CTA warps must be a whole number of warps per row tile");
    cudaFuncSetAttribute(
        &gqa_decode_slice5_i4_kernel<G, Tokens, Wc, MB, false,
                                     typename std::conditional<Append, GqaAppendInput,
                                                               GqaCachedInput>::type>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if constexpr (Append) {
        GqaAppendInput input{static_cast<const __nv_bfloat16*>(din_k.data()),
                             static_cast<const __nv_bfloat16*>(din_v.data())};
        gqa_decode_slice5_i4_kernel<G, Tokens, Wc, MB, false, GqaAppendInput>
            <<<grid, Wc * 32, kSmem>>>(static_cast<const __nv_bfloat16*>(dq.data()), input,
                static_cast<const std::int32_t*>(dp.data()),
                static_cast<std::uint8_t*>(dck.data()), static_cast<std::uint8_t*>(dcv.data()),
                static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                static_cast<const std::int32_t*>(dbt.data()), nullptr,
                static_cast<const std::int32_t*>(dr.data()), NumPages, Tokens, Tokens, 0,
                Capacity, cfg.scale, static_cast<__nv_bfloat16*>(dac.data()),
                static_cast<float*>(dm.data()), static_cast<float*>(dl.data()));
    } else {
        gqa_decode_slice5_i4_kernel<G, Tokens, Wc, MB, false, GqaCachedInput>
            <<<grid, Wc * 32, kSmem>>>(static_cast<const __nv_bfloat16*>(dq.data()),
                GqaCachedInput{}, static_cast<const std::int32_t*>(dp.data()),
                static_cast<std::uint8_t*>(dck.data()), static_cast<std::uint8_t*>(dcv.data()),
                static_cast<__half*>(dks.data()), static_cast<__half*>(dvs.data()),
                static_cast<const std::int32_t*>(dbt.data()), nullptr,
                static_cast<const std::int32_t*>(dr.data()), NumPages, Tokens, Tokens, 0,
                Capacity, cfg.scale, static_cast<__nv_bfloat16*>(dac.data()),
                static_cast<float*>(dm.data()), static_cast<float*>(dl.data()));
    }
    auto kerr = cudaGetLastError();
    if (kerr != cudaSuccess) {
        std::printf("[i4] %-22s KERNEL FAIL %s\n", cfg.name, cudaGetErrorString(kerr));
        return 1;
    }
    const dim3 rgrid(QHeads, (D + 63) / 64, Tokens * batch);
    gqa_attention_small_t_reduce_output_kernel<G, 64, false, MB, false, false, kGqaI4SplitPolicy<G>>
        <<<rgrid, 256, 0>>>(static_cast<const __nv_bfloat16*>(dac.data()),
            static_cast<const float*>(dm.data()), static_cast<const float*>(dl.data()),
            static_cast<const std::int32_t*>(dp.data()), nullptr, Tokens, Tokens, 0,
            (std::int32_t)batch, (std::int32_t)splits,
            static_cast<__nv_bfloat16*>(dout.data()));
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("[i4] %-22s SYNC FAIL\n", cfg.name);
        return 1;
    }

    std::vector<std::uint8_t> ck = d.cache_k, cv = d.cache_v;
    std::vector<__half> ks = d.k_scale, vs = d.v_scale;
    if constexpr (Append) {
        ck.assign(d.cache_k.size(), 0); cv.assign(d.cache_v.size(), 0);
        dck.copy_to_host(ck.data(), ck.size());
        dcv.copy_to_host(cv.data(), cv.size());
        ks = d.k_scale; vs = d.v_scale;
        dks.copy_to_host(ks.data(), ks.size() * 2);
        dvs.copy_to_host(vs.data(), vs.size() * 2);
    }
    if constexpr (Append) {
        if (append_quant_mismatches(cfg, d, Tokens, (int)batch, ck, cv, ks, vs) != 0) { return 1; }
    }

    std::vector<__nv_bfloat16> got(dout.bytes() / 2);
    dout.copy_to_host(got.data(), got.size() * 2);

    double maxV = 0.0;
    const std::int32_t* bt0 = &d.block_tables[cfg.table_rows[0] * NumPages];
    for (int t2 = 0; t2 < Tokens; ++t2) {
        int qabs = cfg.pos[t2];
        for (int j = 0; j <= qabs; ++j) {
            int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = bt0[page];
            for (int dd = 0; dd < D; ++dd)
                maxV = std::max(maxV, std::fabs(deq(cv[code_byte_off(phys,0,dd,off)], dd & 1,
                                                    vs[scale_off(phys, 0, dd / 64, off)])));
        }
    }
    const double tol = 0.02 + 0.034 * maxV;
    int bad = 0; double worst = 0.0;
    for (int b = 0; b < (int)batch; ++b)
      for (int t = 0; t < Tokens; ++t)
        for (int qh = 0; qh < QHeads; ++qh) {
            auto ref = ref_attention(cfg, d, ck, ks, cv, vs, b, t, qh);
            for (int dd = 0; dd < D; ++dd) {
                double gv = __bfloat162float(got[(((std::size_t)b * Tokens + t) * QHeads + qh) * D + dd]);
                double diff = std::fabs(gv - ref[dd]);
                worst = std::max(worst, diff);
                if (diff > tol) ++bad;
            }
        }
    if (bad) {
        std::printf("[i4] %-22s FAIL  bad=%d worst=%.5f tol=%.5f (maxV=%.3f)\n", cfg.name, bad,
                    worst, tol, maxV);
        return 1;
    }
    std::printf("[i4] %-22s ok    worst=%.6f tol=%.5f (maxV=%.3f)\n", cfg.name, worst, tol, maxV);
    return 0;
}

constexpr float kOpScale = 0.0625f;

bool wide_red_arm() {
    static const bool on = [] { const char* v = std::getenv("STARLIGHT_WIDE_RED"); return v != nullptr && v[0] == '1'; }();
    return on;
}
GqaExecutionEnvelope wide_env(std::uint32_t lo, std::uint32_t hi, bool wide) {
    GqaExecutionEnvelope e{lo, hi};
    e.chunk_wide_verify = wide && !wide_red_arm();
    return e;
}

int run_public_case(const Cfg& in_cfg) {
    Cfg cfg = in_cfg;
    const int T = cfg.tokens;
    cfg.batch = 1; cfg.table_rows = {0}; cfg.scale = kOpScale;
    Data d = make_data(cfg, 0xFACADEULL + (std::uint64_t)T * 104729 + (cfg.append ? 7 : 3) + (std::uint64_t)cfg.pos[0]);
    d.block_tables.assign(NumPages, 0);
    for (int p = 0; p < NumPages; ++p) { d.block_tables[p] = (p * 3 + 1) % NumPages; }
    const char* what = cfg.append ? (cfg.masked ? "A1 append MASKED" : "A1 append+attend") : "A3 cached";

    GuardedDeviceBuffer dq(d.q.size() * 2), dck(d.cache_k.size()), dcv(d.cache_v.size()),
        dks(d.k_scale.size() * 2), dvs(d.v_scale.size() * 2), dbt(NumPages * 4), dtr(4),
        dp(cfg.pos.size() * 4), din_k(cfg.append ? d.in_k.size() * 2 : 2), din_v(cfg.append ? d.in_v.size() * 2 : 2),
        dout((std::size_t)T * QHeads * D * 2);
    dq.copy_from_host(d.q.data(), d.q.size() * 2);
    dck.copy_from_host(d.cache_k.data(), d.cache_k.size());
    dcv.copy_from_host(d.cache_v.data(), d.cache_v.size());
    dks.copy_from_host(d.k_scale.data(), d.k_scale.size() * 2);
    dvs.copy_from_host(d.v_scale.data(), d.v_scale.size() * 2);
    dbt.copy_from_host(d.block_tables.data(), NumPages * 4);
    const std::int32_t row0 = 0;
    dtr.copy_from_host(&row0, 4);
    GuardedDeviceBuffer dvalid(4);
    const std::int32_t valid_cols = T;
    dvalid.copy_from_host(&valid_cols, 4);
    dp.copy_from_host(cfg.pos.data(), cfg.pos.size() * 4);
    if (cfg.append) {
        din_k.copy_from_host(d.in_k.data(), d.in_k.size() * 2);
        din_v.copy_from_host(d.in_v.data(), d.in_v.size() * 2);
    }
    dout.fill(0xFF);

    PagedKVLayerView view;
    view.k_pages        = Tensor(dck.data(), DType::U8, {CodeRow, PageKeys, KVHeads, NumPages});
    view.v_pages        = Tensor(dcv.data(), DType::U8, {CodeRow, PageKeys, KVHeads, NumPages});
    view.k_scale_pages  = Tensor(dks.data(), DType::FP16, {4, PageKeys, KVHeads, NumPages});
    view.v_scale_pages  = Tensor(dvs.data(), DType::FP16, {4, PageKeys, KVHeads, NumPages});
    view.block_table    = Tensor(dbt.data(), DType::I32, {NumPages});
    view.num_kv_heads   = KVHeads;
    view.head_dim       = D;
    view.dtype          = DType::I4;
    view.quant_group    = 64;
    PagedKVBatchLayerView bview;
    bview.k_pages       = view.k_pages;
    bview.v_pages       = view.v_pages;
    bview.k_scale_pages = view.k_scale_pages;
    bview.v_scale_pages = view.v_scale_pages;
    bview.block_tables  = Tensor(dbt.data(), DType::I32, {NumPages, 1});
    bview.head_dim      = D;
    bview.num_kv_heads  = KVHeads;
    bview.dtype         = DType::I4;
    bview.quant_group   = 64;

    Tensor tq(dq.data(), DType::BF16, {D, QHeads, T});
    Tensor tk(din_k.data(), DType::BF16, {D, KVHeads, T});
    Tensor tv(din_v.data(), DType::BF16, {D, KVHeads, T});
    Tensor tp(dp.data(), DType::I32, {T});
    Tensor trow(dtr.data(), DType::I32, {1});
    Tensor tvalid(dvalid.data(), DType::I32, {1});
    Tensor tout(dout.data(), DType::BF16, {D, QHeads, T});
    const std::uint32_t last_pos = (std::uint32_t)cfg.pos[T - 1];
    const GqaExecutionEnvelope env = wide_env(last_pos + 1, static_cast<std::uint32_t>(Capacity), cfg.wide);
    const std::size_t ws_bytes = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, env, 1, T, T);
    GuardedDeviceBuffer wbuf(std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena work(DeviceSpan{wbuf.data(), wbuf.bytes()});
    try {
        if (cfg.append) {
            gqa_attention(tq, tk, tv, tp, cfg.masked ? tvalid : Tensor{}, trow, kOpScale, bview, env, work, tout,
                          nullptr);
        } else {
            gqa_attention_cached(tq, tp, kOpScale, view, env, work, tout, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::printf("[i4-pub] %-26s %-16s THROW %s (planned workspace %zu B)\n", cfg.name, what, e.what(), ws_bytes);
        return 1;
    }

    std::vector<std::uint8_t> ck = d.cache_k, cv = d.cache_v;
    std::vector<__half> ks = d.k_scale, vs = d.v_scale;
    if (cfg.append) {
        dck.copy_to_host(ck.data(), ck.size());
        dcv.copy_to_host(cv.data(), cv.size());
        dks.copy_to_host(ks.data(), ks.size() * 2);
        dvs.copy_to_host(vs.data(), vs.size() * 2);
        if (append_quant_mismatches(cfg, d, T, 1, ck, cv, ks, vs) != 0) { return 1; }
    } else {
        std::vector<std::uint8_t> ck2(ck.size()), cv2(cv.size());
        dck.copy_to_host(ck2.data(), ck2.size());
        dcv.copy_to_host(cv2.data(), cv2.size());
        if (ck2 != ck || cv2 != cv) {
            std::printf("[i4-pub] %-26s %-16s FAIL  A3 mutated the cache\n", cfg.name, what);
            return 1;
        }
    }
    std::vector<__nv_bfloat16> got((std::size_t)T * QHeads * D);
    dout.copy_to_host(got.data(), got.size() * 2);

    double maxV = 0.0;
    const std::int32_t* bt0 = d.block_tables.data();
    for (int t2 = 0; t2 < T; ++t2) {
        for (int j = 0; j <= cfg.pos[t2]; ++j) {
            const int phys = bt0[j >> kPagedKVPageShift], off = j & kPagedKVPageMask;
            for (int dd = 0; dd < D; ++dd) {
                maxV = std::max(maxV, std::fabs(deq(cv[code_byte_off(phys, 0, dd, off)], dd & 1,
                                                    vs[scale_off(phys, 0, dd / 64, off)])));
            }
        }
    }
    const double tol = 0.02 + 0.034 * maxV;
    int bad = 0, nonfinite = 0; double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int qh = 0; qh < QHeads; ++qh) {
            auto ref = ref_attention(cfg, d, ck, ks, cv, vs, 0, t, qh);
            for (int dd = 0; dd < D; ++dd) {
                const double gv = __bfloat162float(got[((std::size_t)t * QHeads + qh) * D + dd]);
                if (!std::isfinite(gv)) { ++nonfinite; ++bad; continue; }
                const double diff = std::fabs(gv - ref[dd]);
                worst = std::max(worst, diff);
                if (diff > tol) { ++bad; }
            }
        }
    }
    const bool exact_ws = work.peak_used() == ws_bytes;
    if (bad) {
        std::printf("[i4-pub] %-26s %-16s FAIL  bad=%d nonfinite=%d worst=%.5f tol=%.5f ws=%zu peak=%zu\n", cfg.name,
                    what, bad, nonfinite, worst, tol, ws_bytes, work.peak_used());
        return 1;
    }
    std::printf("[i4-pub] %-26s %-16s ok    worst=%.6f tol=%.5f ws=%zuB peak=%zuB%s\n", cfg.name, what, worst, tol,
                ws_bytes, work.peak_used(), exact_ws ? "" : " (planner over-counts)");
    return 0;
}
int route_table_cell() {
    using detail::GqaAttentionRoute;
    using detail::gqa_attention_resolve_route;
    int bad = 0, cases = 0;
    const GqaExecutionEnvelope envs[] = {{9u, 512u}, {9u, 4096u}, {9u, 262144u}};
    for (const GqaExecutionEnvelope& env : envs) {
        for (int w = 1; w <= 8; ++w) {
            const GqaAttentionRoute r = gqa_attention_resolve_route(QHeads, w, 1, DType::I4, env);
            ++cases;
            if (r != GqaAttentionRoute::SmallT) {
                ++bad;
                std::printf("[i4-route] FAIL q_heads=%d I4 width=%d window<=%u resolves to %s (want small_t)\n", QHeads, w,
                            env.max_visible_keys, detail::gqa_attention_route_name(r));
            }
        }
    }
    int pins = 0;
    const GqaExecutionEnvelope pin_env{9u, 262144u};
    if (gqa_attention_resolve_route(Gqa27Tp4Geometry::QHeads, 8, 1, DType::I4, pin_env) == GqaAttentionRoute::SmallT) { ++bad; }
    else { ++pins; }
    if (gqa_attention_resolve_route(QHeads, 8, 1, DType::BF16, pin_env) == GqaAttentionRoute::SmallT) { ++bad; }
    else { ++pins; }
    if (cases != 24 || pins != 2) {
        std::printf("[i4-route] FAIL case counters: %d table cases (want 24), %d non-vacuity pins (want 2)\n", cases, pins);
        return 1;
    }
    std::printf("[i4-route] %s  q_heads=%d: %d width x window cells resolve to small_t, %d non-vacuity pins hold\n",
                bad ? "FAIL" : "ok  ", QHeads, cases, pins);
    return bad ? 1 : 0;
}

int wide_route_cell() {
    using detail::GqaAttentionRoute;
    using detail::gqa_attention_resolve_route;
    int bad = 0, cases = 0, pins = 0;
    const std::uint32_t windows[] = {512u, 4096u, 262144u};
    for (const std::uint32_t win : windows) {
        for (int w = 9; w <= 16; ++w) {
            const GqaAttentionRoute got = gqa_attention_resolve_route(QHeads, w, 1, DType::I4, wide_env(9u, win, true));
            ++cases;
            if (got != GqaAttentionRoute::ChunkedSmallT) {
                ++bad;
                std::printf("[i4-wide-route] FAIL q_heads=%d I4 width=%d window<=%u flagged resolves to %s (want chunked_small_t)\n",
                            QHeads, w, win, detail::gqa_attention_route_name(got));
            }
            if (gqa_attention_resolve_route(QHeads, w, 1, DType::I4, GqaExecutionEnvelope{9u, win}) == GqaAttentionRoute::Prompt) {
                ++pins;
            } else {
                ++bad;
                std::printf("[i4-wide-route] FAIL pin: q_heads=%d I4 width=%d unflagged no longer resolves to prompt (the cell would be vacuous)\n",
                            QHeads, w);
            }
        }
        for (int w = 1; w <= 8; ++w) {
            const GqaAttentionRoute with = gqa_attention_resolve_route(QHeads, w, 1, DType::I4, wide_env(9u, win, true));
            const GqaAttentionRoute without = gqa_attention_resolve_route(QHeads, w, 1, DType::I4, GqaExecutionEnvelope{9u, win});
            ++cases;
            if (with != without || with != GqaAttentionRoute::SmallT) {
                ++bad;
                std::printf("[i4-wide-route] FAIL width=%d window<=%u: flag changed an in-catalog route (%s vs %s)\n", w, win,
                            detail::gqa_attention_route_name(with), detail::gqa_attention_route_name(without));
            }
        }
        for (const int w : {17, 24, 32, 256}) {
            const GqaAttentionRoute got = gqa_attention_resolve_route(QHeads, w, 1, DType::I4, wide_env(9u, win, true));
            ++cases;
            if (got != GqaAttentionRoute::Prompt) {
                ++bad;
                std::printf("[i4-wide-route] FAIL width=%d window<=%u: flagged resolves to %s (want prompt)\n", w, win,
                            detail::gqa_attention_route_name(got));
            }
        }
        for (int w = 9; w <= 16; ++w) {
            const GqaAttentionRoute with = gqa_attention_resolve_route(QHeads, w, 2, DType::I4, wide_env(9u, win, true));
            const GqaAttentionRoute without = gqa_attention_resolve_route(QHeads, w, 2, DType::I4, GqaExecutionEnvelope{9u, win});
            ++cases;
            if (with != without || with != GqaAttentionRoute::ChunkedSmallT) {
                ++bad;
                std::printf("[i4-wide-route] FAIL batch=2 width=%d window<=%u: %s vs %s\n", w, win,
                            detail::gqa_attention_route_name(with), detail::gqa_attention_route_name(without));
            }
        }
    }
    for (int w = 9; w <= 16; ++w) {
        ++cases;
        if (gqa_attention_resolve_route(QHeads, w, 1, DType::BF16, wide_env(9u, 4096u, true)) != GqaAttentionRoute::ChunkedSmallT) { ++bad; }
    }
    if (cases != 92 || pins != 24) {
        std::printf("[i4-wide-route] FAIL case counters: %d cases (want 92), %d pins (want 24)\n", cases, pins);
        return 1;
    }
    const GqaExecutionEnvelope flagged = wide_env(9u, static_cast<std::uint32_t>(Capacity), true);
    const GqaExecutionEnvelope plain{9u, static_cast<std::uint32_t>(Capacity)};
    const std::size_t ws_wide = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, flagged, 1, 16, 16);
    const std::size_t ws_nom  = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, plain, 1, 8, 8);
    const std::size_t ws_roll = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, plain, 1, 16, 16);
    if (!wide_red_arm() && (ws_wide == 0 || ws_wide < ws_nom)) {
        ++bad;
        std::printf("[i4-wide-route] FAIL workspace: flagged 16-wide plan %zu B, nominal 8-wide %zu B\n", ws_wide, ws_nom);
    }
    std::printf("[i4-wide-route] %s  q_heads=%d: %d cells, %d non-vacuity pins; workspace flagged16=%zu nominal8=%zu rollback16=%zu B%s\n",
                bad ? "FAIL" : "ok  ", QHeads, cases, pins, ws_wide, ws_nom, ws_roll, wide_red_arm() ? "  (RED ARM: flag cleared)" : "");
    return bad ? 1 : 0;
}
}

int main() {
    int fail = route_table_cell();
    fail += wide_route_cell();
    if (std::getenv("I4_ROUTE_ONLY") != nullptr) { return fail ? 1 : 0; }
    std::printf("=== int4 (q4_0) decode-slice oracle: %d cases ===\n", 30);
    fail += run_case<1, 2, false, false>({"T1-pos0",       1, 1, 1, 2, {0}, {0}, false, 0.1f});
    fail += run_case<1, 2, false, false>({"T1-pos40-s8",   1, 1, 8, 2, {40}, {0}, false, 0.1f});
    fail += run_case<1, 2, false, false>({"T1-pos130-s8",  1, 1, 8, 2, {130}, {0}, false, 0.1f});
    fail += run_case<1, 4, false, false>({"T1-pos130-wc4", 1, 1, 8, 4, {130}, {0}, false, 0.1f});
    fail += run_case<5, 4, false, false>({"T5-pos10-14",   5, 1, 1, 4, {10,11,12,13,14}, {0}, false, 0.1f});
    fail += run_case<5, 4, false, false>({"T5-pos200-204", 5, 1, 8, 4, {200,201,202,203,204}, {0}, false, 0.1f});
    fail += run_case<6, 6, false, false>({"T6-pos0-5",     6, 1, 1, 6, {0,1,2,3,4,5}, {0}, false, 0.1f});
    fail += run_case<1, 2, false, true > ({"APPEND-T1-pos7",1, 1, 1, 2, {7}, {0}, true, 0.1f});
    fail += run_case<1, 2, true,  false>({"MB2-T1",        1, 2, 8, 2, {5,9}, {0,1}, false, 0.1f});
    fail += run_case<7, 6, false, false>({"T7-pos60-66 page-cross", 7, 1, 8, 6, {60,61,62,63,64,65,66}, {0}, false, 0.1f});
    fail += run_case<8, 6, false, false>({"T8-pos0-7",       8, 1, 1, 6, {0,1,2,3,4,5,6,7}, {0}, false, 0.1f});
    fail += run_case<8, 6, false, false>({"T8-pos10-17",     8, 1, 1, 6, {10,11,12,13,14,15,16,17}, {0}, false, 0.1f});
    fail += run_case<8, 6, false, false>({"T8-pos200-207-s8", 8, 1, 8, 6, {200,201,202,203,204,205,206,207}, {0}, false, 0.1f});
    fail += run_case<8, 6, false, false>({"T8-pos60-67 cross-s4", 8, 1, 4, 6, {60,61,62,63,64,65,66,67}, {0}, false, 0.1f});
    fail += run_case<8, 6, false, false>({"T8-pos440-447 deep-s8", 8, 1, 8, 6, {440,441,442,443,444,445,446,447}, {0}, false, 0.1f});
    fail += run_case<8, 6, false, true>({"APPEND-T8-pos60 cross-s1", 8, 1, 1, 6, {60,61,62,63,64,65,66,67}, {0}, true, 0.1f});
    fail += run_case<8, 6, false, true>({"APPEND-T8-pos200-s8", 8, 1, 8, 6, {200,201,202,203,204,205,206,207}, {0}, true, 0.1f});
    fail += run_case<7, 6, false, true>({"APPEND-T7-pos126-s4", 7, 1, 4, 6, {126,127,128,129,130,131,132}, {0}, true, 0.1f});

    fail += run_case<4, 2, false, false>({"PAIR-T4-wpm1",    4, 1, 4, 2, {100,101,102,103}, {0}, false, 0.1f});
    fail += run_case<4, 4, false, false>({"PAIR-T4-wpm2",    4, 1, 4, 4, {100,101,102,103}, {0}, false, 0.1f});
    fail += run_case<4, 8, false, false>({"PAIR-T4-wpm4",    4, 1, 4, 8, {100,101,102,103}, {0}, false, 0.1f});
    fail += run_case<2, 4, false, false>({"PAIR-T2-wpm4",    2, 1, 4, 4, {62,63}, {0}, false, 0.1f});
    fail += run_case<2, 2, false, false>({"PAIR-T2-wpm2",    2, 1, 4, 2, {62,63}, {0}, false, 0.1f});
    fail += run_case<1, 1, false, false>({"PAIR-T1-wpm1",    1, 1, 4, 1, {200}, {0}, false, 0.1f});
    fail += run_case<3, 4, false, false>({"PAIR-T3-wpm2",    3, 1, 4, 4, {126,127,128}, {0}, false, 0.1f});
    fail += run_case<6, 3, false, false>({"PAIR-T6-wpm1",    6, 1, 4, 3, {120,121,122,123,124,125}, {0}, false, 0.1f});
    fail += run_case<4, 4, false, true >({"PAIR-APPEND-T4",  4, 1, 4, 4, {126,127,128,129}, {0}, true, 0.1f});
    fail += run_case<6, 6, false, true >({"PAIR-APPEND-T6",  6, 1, 4, 6, {60,61,62,63,64,65}, {0}, true, 0.1f});
    fail += run_case<4, 4, true,  false>({"PAIR-MB2-T4",     4, 2, 4, 4, {100,101,102,103, 70,71,72,73}, {0,1}, false, 0.1f});
    fail += run_case<6, 6, true,  false>({"PAIR-MB2-T6",     6, 2, 4, 6, {60,61,62,63,64,65, 126,127,128,129,130,131}, {0,1}, false, 0.1f});

    struct Pub { const char* name; int tokens; int first_pos; bool append; };
    const Pub pubs[] = {
        {"T1-pos130",            1, 130, false}, {"T1-pos7",            1,   7, true },
        {"T2-pos63 page-cross",  2,  63, false}, {"T2-pos63 page-cross", 2,  63, true },
        {"T3-pos42",             3,  42, false}, {"T4-pos100",          4, 100, false},
        {"T5-pos10",             5,  10, false}, {"T5-pos10",           5,  10, true },
        {"T6-pos126 page-cross", 6, 126, false}, {"T6-pos126 page-cross", 6, 126, true },
        {"T7-pos60 page-cross",  7,  60, false}, {"T7-pos126 page-cross", 7, 126, true },
        {"T8-pos0",              8,   0, false}, {"T8-pos0",            8,   0, true },
        {"T8-pos60 page-cross",  8,  60, false}, {"T8-pos60 page-cross", 8,  60, true },
        {"T8-pos200",            8, 200, false}, {"T8-pos200",          8, 200, true },
        {"T8-pos440 deep",       8, 440, false}, {"T8-pos440 deep",     8, 440, true },
    };
    std::printf("=== int4 (q4_0) PUBLIC-OP route oracle: %d cases (gqa_attention / gqa_attention_cached) ===\n",
                (int)(sizeof(pubs) / sizeof(pubs[0])));
    for (const Pub& pc : pubs) {
        Cfg c{pc.name, pc.tokens, 1, 1, 4, {}, {0}, pc.append, kOpScale};
        for (int t = 0; t < pc.tokens; ++t) { c.pos.push_back(pc.first_pos + t); }
        fail += run_public_case(c);
        if (pc.append) {
            c.masked = true;
            fail += run_public_case(c);
        }
    }

    struct WidePub { const char* name; int tokens; int first_pos; bool append; bool wide; };
    const WidePub wpubs[] = {
        {"W9-pos0 pool-start",     9,   0, false, true }, {"W9-pos0 pool-start",     9,   0, true,  true },
        {"W10-pos60 page-cross",  10,  60, false, true }, {"W10-pos60 page-cross",  10,  60, true,  true },
        {"W12-pos126 page-cross", 12, 126, false, true }, {"W12-pos126 page-cross", 12, 126, true,  true },
        {"W13-pos52 chunk-split", 13,  52, false, true }, {"W13-pos52 chunk-split", 13,  52, true,  true },
        {"W16-pos0",              16,   0, false, true }, {"W16-pos0",              16,   0, true,  true },
        {"W16-pos60 page-cross",  16,  60, false, true }, {"W16-pos60 page-cross",  16,  60, true,  true },
        {"W16-pos120 page-cross", 16, 120, false, true }, {"W16-pos120 page-cross", 16, 120, true,  true },
        {"W16-pos200",            16, 200, false, true }, {"W16-pos200",            16, 200, true,  true },
        {"W16-pos440 deep",       16, 440, false, true }, {"W16-pos440 deep",       16, 440, true,  true },
        {"W9-pos60 ROLLBACK",      9,  60, false, false }, {"W9-pos60 ROLLBACK",     9,  60, true,  false },
        {"W16-pos200 ROLLBACK",   16, 200, false, false }, {"W16-pos200 ROLLBACK",  16, 200, true,  false },
    };
    std::printf("=== int4 (q4_0) WIDE-VERIFY public-op oracle: %d cases (chunk_wide_verify flagged + rollback control)%s ===\n",
                (int)(sizeof(wpubs) / sizeof(wpubs[0])), wide_red_arm() ? "  [RED ARM: flag cleared]" : "");
    for (const WidePub& pc : wpubs) {
        Cfg c{pc.name, pc.tokens, 1, 1, 4, {}, {0}, pc.append, kOpScale};
        c.wide = pc.wide;
        for (int t = 0; t < pc.tokens; ++t) { c.pos.push_back(pc.first_pos + t); }
        fail += run_public_case(c);
        if (pc.append) {
            c.masked = true;
            fail += run_public_case(c);
        }
    }
    std::printf("=== %s (%d failed) ===\n", fail ? "FAIL" : "ALL PASS", fail);
    return fail ? 1 : 0;
}
