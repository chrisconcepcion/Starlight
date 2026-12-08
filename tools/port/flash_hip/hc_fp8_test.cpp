#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "artifact/gguf_reader.h"
#include "hc_fp8.h"
#include "bench_flush.h"
#include "kernels.h"

namespace nf = starlight::flash_next;

#define CK(x)                                                                                      \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> static T* upload(const void* host, std::size_t n) {
    T* d = dalloc<T>(n);
    CK(hipMemcpy(d, host, n * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

static const int D = 2560, S = 4 * D, R = 320;
static const float kEps = 1e-6f;
static void* g_flush = nullptr;
static const std::size_t kFlushBytes = std::size_t(256) << 20;

template <class F> static double time_cold(hipStream_t st, int reps, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(st);
        CK(hipEventRecord(e0, st));
        fn(i);
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(double(ms) * 1000.0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static float e4m3_ref(unsigned c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

struct HostSet {
    std::vector<std::uint16_t> wd, wu, wi;
    std::vector<std::uint8_t> qd, sd, qu, su;
    std::vector<float> norm;
};
struct DevSet {
    std::uint16_t *wd, *wu, *wi;
    std::uint8_t *qd, *sd, *qu, *su;
    float* norm;
};

static std::vector<float> decode_fp8(const std::vector<std::uint8_t>& q, const std::vector<std::uint8_t>& sc, int n_out, int n_in) {
    std::vector<float> w(std::size_t(n_out) * n_in);
    for (int r = 0; r < n_out; ++r)
        for (int i = 0; i < n_in; ++i) w[std::size_t(r) * n_in + i] = e4m3_ref(q[std::size_t(r) * n_in + i]) * std::ldexp(1.0f, int(sc[std::size_t(r) * (n_in / 32) + i / 32]) - 127);
    return w;
}
static std::vector<float> decode_bf16(const std::vector<std::uint16_t>& b) {
    std::vector<float> w(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
        std::uint32_t u = std::uint32_t(b[i]) << 16;
        std::memcpy(&w[i], &u, 4);
    }
    return w;
}

static void reference(const std::vector<float>& wd, const std::vector<float>& wu, const std::vector<float>& wi, const std::vector<float>& norm, const std::vector<float>& x,
                      float alpha_d, float alpha_i, std::vector<double>& mixed, std::vector<double>& inj) {
    std::vector<double> n(S);
    for (int g = 0; g < 4; ++g) {
        double ss = 0;
        for (int c = 0; c < D; ++c) ss += double(x[g * D + c]) * x[g * D + c];
        const double inv = 1.0 / std::sqrt(ss / D + kEps);
        for (int c = 0; c < D; ++c) n[g * D + c] = double(x[g * D + c]) * float(inv) * norm[g * D + c];
    }
    std::vector<double> a(R);
    for (int r = 0; r < R; ++r) {
        double t = 0;
        for (int i = 0; i < S; ++i) t += double(wd[std::size_t(r) * S + i]) * n[i];
        t *= alpha_d;
        a[r] = t / (1.0 + std::exp(-t));
    }
    mixed.assign(D, 0.0);
    for (int s = 0; s < 4; ++s)
        for (int c = 0; c < D; ++c) {
            double t = 0;
            for (int k = 0; k < R; ++k) t += double(wu[std::size_t(s * D + c) * R + k]) * a[k];
            mixed[c] += 0.25 * (1.0 / (1.0 + std::exp(-t))) * n[s * D + c];
        }
    inj.assign(4, 0.0);
    for (int s = 0; s < 4; ++s) {
        double t = 0;
        for (int i = 0; i < S; ++i) t += double(wi[std::size_t(s) * S + i]) * n[i];
        t *= alpha_i;
        inj[s] = 2.0 / (1.0 + std::exp(-t));
    }
}

static double max_rel(const std::vector<double>& ref, const std::vector<float>& got) {
    double mx = 0, scale = 0;
    for (double v : ref) scale = std::max(scale, std::fabs(v));
    for (std::size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, std::fabs(ref[i] - got[i]));
    return mx / std::max(scale, 1e-30);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s GGUF_SHARD1 OVERLAY_FP8.gguf [--reps R] [--sets N]\n", argv[0]);
        return 2;
    }
    int reps = 30, nsets = 96;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--reps") reps = std::atoi(argv[i + 1]);
        else if (a == "--sets") nsets = std::atoi(argv[i + 1]);
    }
    hipStream_t st;
    CK(hipStreamCreate(&st));
    g_flush = dalloc<char>(kFlushBytes);
    bench_flush_init();
    bool ok = true;
    auto verdict = [&](const char* name, bool pass, const char* detail) {
        std::printf("  %s %s %s\n", pass ? "GREEN" : "RED  ", name, detail);
        ok = ok && pass;
    };
    char buf[256];

    {
        float* d = dalloc<float>(256);
        nf::k::fp8_decode_table(d, st);
        CK(hipStreamSynchronize(st));
        std::vector<float> h(256);
        CK(hipMemcpy(h.data(), d, 256 * sizeof(float), hipMemcpyDeviceToHost));
        int bad = 0;
        for (unsigned c = 0; c < 256; ++c) {
            if ((c & 0x7f) == 0x7f) continue;
            if (h[c] != e4m3_ref(c)) {
                if (bad < 4) std::printf("    code 0x%02x: device %g, OCP E4M3 %g\n", c, h[c], e4m3_ref(c));
                ++bad;
            }
        }
        std::snprintf(buf, sizeof buf, "(%d of 254 codes differ)", bad);
        verdict("decode: v_cvt_pk_f32_fp8 == OCP E4M3 on all codes", bad == 0, buf);
        CK(hipFree(d));
    }

    auto base = starlight::artifact::GgufModel::open_split(argv[1]);
    auto ovl = starlight::artifact::GgufModel::open({std::filesystem::path(argv[2])});
    auto need = [&](const starlight::artifact::GgufModel& m, const std::string& n) -> const starlight::artifact::GgufTensorInfo& {
        const auto* t = m.find(n);
        if (!t || !t->available) {
            std::fprintf(stderr, "missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return *t;
    };
    auto bytes_of = [](const starlight::artifact::GgufTensorInfo& t) { return std::vector<std::uint8_t>(t.data, t.data + t.nbytes); };
    std::vector<HostSet> hs;
    std::vector<DevSet> ds;
    const int layers = std::min(nsets / 2, 48);
    std::vector<std::string> pres;
    for (int l = 0; l < layers; ++l) {
        pres.push_back("blk." + std::to_string(l) + ".hc_attn");
        pres.push_back("blk." + std::to_string(l) + ".hc_ffn");
    }
    pres.push_back("output_hc");
    for (const std::string& pre : pres) {
        const bool has_inj = pre != "output_hc";
        HostSet h;
        auto cp16 = [&](const starlight::artifact::GgufTensorInfo& t) {
            std::vector<std::uint16_t> v(t.nbytes / 2);
            std::memcpy(v.data(), t.data, t.nbytes);
            return v;
        };
        h.wd = cp16(need(base, pre + "_down.weight"));
        h.wu = cp16(need(base, pre + "_up.weight"));
        if (has_inj) h.wi = cp16(need(base, pre + "_inject.weight"));
        h.qd = bytes_of(need(ovl, pre + "_down.weight"));
        h.sd = bytes_of(need(ovl, pre + "_down.weight.scale"));
        h.qu = bytes_of(need(ovl, pre + "_up.weight"));
        h.su = bytes_of(need(ovl, pre + "_up.weight.scale"));
        const auto& nt = need(base, pre + "_norm.weight");
        h.norm.resize(nt.nbytes / 4);
        std::memcpy(h.norm.data(), nt.data, nt.nbytes);
        DevSet d{};
        d.wd = upload<std::uint16_t>(h.wd.data(), h.wd.size());
        d.wu = upload<std::uint16_t>(h.wu.data(), h.wu.size());
        d.wi = h.wi.empty() ? nullptr : upload<std::uint16_t>(h.wi.data(), h.wi.size());
        d.qd = upload<std::uint8_t>(h.qd.data(), h.qd.size());
        d.sd = upload<std::uint8_t>(h.sd.data(), h.sd.size());
        d.qu = upload<std::uint8_t>(h.qu.data(), h.qu.size());
        d.su = upload<std::uint8_t>(h.su.data(), h.su.size());
        d.norm = upload<float>(h.norm.data(), h.norm.size());
        hs.push_back(std::move(h));
        ds.push_back(d);
    }
    const int nset = int(hs.size());
    std::printf("loaded %d pre-mix sets (BF16 %.0f MB + MXFP8 %.0f MB on the device)\n", nset, nset * (2.0 * S * R * 2) / 1e6, nset * (2.0 * S * R * 33 / 32) / 1e6);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(S);
    for (auto& v : x) v = nd(rng);
    float* dx = upload<float>(x.data(), S);
    float *dmixed = dalloc<float>(D), *dinj = dalloc<float>(4), *da = dalloc<float>(R), *dinv = dalloc<float>(4);
    const float alpha_d = 0.25f, alpha_i = 0.25f;

    {
        double worst8 = 0, worst16 = 0, worstinj8 = 0, worstinj16 = 0;
        int checked = 0;
        for (int i = 0; i < nset && checked < 6; i += std::max(1, nset / 6), ++checked) {
            if (ds[i].wi == nullptr) continue;
            const HostSet& h = hs[i];
            std::vector<double> rm8, ri8, rm16, ri16;
            reference(decode_fp8(h.qd, h.sd, R, S), decode_fp8(h.qu, h.su, S, R), decode_bf16(h.wi), h.norm, x, alpha_d, alpha_i, rm8, ri8);
            reference(decode_bf16(h.wd), decode_bf16(h.wu), decode_bf16(h.wi), h.norm, x, alpha_d, alpha_i, rm16, ri16);
            std::vector<float> m(D), inj(4);
            if (!nf::k::hc_pre_fused_fp8(ds[i].qd, ds[i].sd, ds[i].qu, ds[i].su, ds[i].wi, ds[i].norm, dx, dmixed, dinj, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st)) {
                std::printf("hc_pre_fused_fp8 refused the shape\n");
                return 1;
            }
            CK(hipStreamSynchronize(st));
            CK(hipMemcpy(m.data(), dmixed, D * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(inj.data(), dinj, 16, hipMemcpyDeviceToHost));
            worst8 = std::max(worst8, max_rel(rm8, m));
            worstinj8 = std::max(worstinj8, max_rel(ri8, inj));
            nf::k::hc_pre_fused(ds[i].wd, ds[i].wu, ds[i].wi, ds[i].norm, dx, dmixed, dinj, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st);
            CK(hipStreamSynchronize(st));
            CK(hipMemcpy(m.data(), dmixed, D * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(inj.data(), dinj, 16, hipMemcpyDeviceToHost));
            worst16 = std::max(worst16, max_rel(rm16, m));
            worstinj16 = std::max(worstinj16, max_rel(ri16, inj));
        }
        std::snprintf(buf, sizeof buf, "(fp8 mixed %.2e inj %.2e | bf16 yardstick mixed %.2e inj %.2e; max |err| / max |ref|)", worst8, worstinj8, worst16, worstinj16);
        verdict("fused: hc_pre_fused_fp8 vs the double-precision reference", worst8 < 1e-4 && worstinj8 < 1e-4, buf);
    }

    {
        std::vector<float> xs(std::size_t(8) * S);
        for (auto& v : xs) v = nd(rng);
        float* dxs = upload<float>(xs.data(), xs.size());
        float *dm8 = dalloc<float>(std::size_t(8) * D), *di8 = dalloc<float>(std::size_t(8) * 4), *da8 = dalloc<float>(std::size_t(8) * R), *dv8 = dalloc<float>(std::size_t(8) * 4);
        float *dm1 = dalloc<float>(D), *di1 = dalloc<float>(4);
        std::size_t rows_bad8 = 0, rows_bad16 = 0, rows_total = 0;
        for (int set = 0; set < nset; set += std::max(1, nset / 8)) {
            if (ds[set].wi == nullptr) continue;
            for (int T : {2, 3, 5, 8}) {
                for (int fmt = 0; fmt < 2; ++fmt) {
                    if (fmt == 0) nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs, dm8, di8, da8, dv8, T, D, R, kEps, alpha_d, alpha_i, st);
                    else nf::k::hc_pre_fused(ds[set].wd, ds[set].wu, ds[set].wi, ds[set].norm, dxs, dm8, di8, da8, dv8, T, D, R, kEps, alpha_d, alpha_i, st);
                    CK(hipStreamSynchronize(st));
                    std::vector<float> m8(std::size_t(T) * D), i8(std::size_t(T) * 4);
                    CK(hipMemcpy(m8.data(), dm8, m8.size() * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(i8.data(), di8, i8.size() * 4, hipMemcpyDeviceToHost));
                    for (int t = 0; t < T; ++t) {
                        if (fmt == 0) nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs + std::size_t(t) * S, dm1, di1, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st);
                        else nf::k::hc_pre_fused(ds[set].wd, ds[set].wu, ds[set].wi, ds[set].norm, dxs + std::size_t(t) * S, dm1, di1, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st);
                        CK(hipStreamSynchronize(st));
                        std::vector<float> m1(D), i1(4);
                        CK(hipMemcpy(m1.data(), dm1, std::size_t(D) * 4, hipMemcpyDeviceToHost));
                        CK(hipMemcpy(i1.data(), di1, 16, hipMemcpyDeviceToHost));
                        const bool same = std::memcmp(m1.data(), m8.data() + std::size_t(t) * D, std::size_t(D) * 4) == 0 && std::memcmp(i1.data(), i8.data() + std::size_t(t) * 4, 16) == 0;
                        if (fmt == 0) { rows_bad8 += !same; ++rows_total; } else rows_bad16 += !same;
                    }
                }
            }
        }
        std::snprintf(buf, sizeof buf, "(%zu rows compared: MXFP8 %zu differ, BF16 %zu differ)", rows_total, rows_bad8, rows_bad16);
        verdict("rows: T = 2..8 rows are bit-identical to the one-row calls", rows_bad8 == 0 && rows_bad16 == 0, buf);
        CK(hipFree(dxs)); CK(hipFree(dm8)); CK(hipFree(di8)); CK(hipFree(da8)); CK(hipFree(dv8)); CK(hipFree(dm1)); CK(hipFree(di1));
    }

    {
        std::vector<float> xs(std::size_t(8) * S);
        for (auto& v : xs) v = nd(rng);
        float* dxs = upload<float>(xs.data(), xs.size());
        const std::size_t qbytes = std::size_t(8) * (D / 32) * 36;
        float *dmr = dalloc<float>(std::size_t(8) * D), *dmq = dalloc<float>(std::size_t(8) * D), *dir = dalloc<float>(32), *diq = dalloc<float>(32);
        float *da8 = dalloc<float>(std::size_t(8) * R), *dv8 = dalloc<float>(std::size_t(8) * 4);
        void *dqr = dalloc<char>(qbytes), *dqq = dalloc<char>(qbytes);
        std::size_t cells = 0, bad_mixed = 0, bad_codes = 0;
        for (int set = 0; set < nset; set += std::max(1, nset / 16)) {
            for (int T : {1, 2, 3, 5, 8}) {
                CK(hipMemset(dqr, 0, qbytes));
                CK(hipMemset(dqq, 0, qbytes));
                nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs, dmr, ds[set].wi ? dir : nullptr, da8, dv8, T, D, R, kEps, alpha_d, alpha_i, st);
                nf::k::quantize_q8_1(dmr, dqr, T * D, st);
                const bool ran = nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs, dmq, ds[set].wi ? diq : nullptr, da8, dv8, T, D, R, kEps, alpha_d, alpha_i,
                                                         st, dqq);
                CK(hipStreamSynchronize(st));
                if (!ran) { ++bad_mixed; continue; }
                std::vector<float> mr(std::size_t(T) * D), mq(std::size_t(T) * D);
                std::vector<char> cr(qbytes), cq(qbytes);
                CK(hipMemcpy(mr.data(), dmr, mr.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(mq.data(), dmq, mq.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(cr.data(), dqr, qbytes, hipMemcpyDeviceToHost));
                CK(hipMemcpy(cq.data(), dqq, qbytes, hipMemcpyDeviceToHost));
                const std::size_t used = std::size_t(T) * (D / 32) * 36;
                bad_mixed += std::memcmp(mr.data(), mq.data(), mr.size() * 4) != 0;
                bad_codes += std::memcmp(cr.data(), cq.data(), used) != 0;
                ++cells;
            }
        }
        std::snprintf(buf, sizeof buf, "(%zu (set, T) cells: mixed differs in %zu, codes differ in %zu)", cells, bad_mixed, bad_codes);
        verdict("q8: hc_up_fp8_q8_k == hc_up_fp8_k + quantize_q8_1 (bits)", cells > 0 && bad_mixed == 0 && bad_codes == 0, buf);
        CK(hipFree(dxs)); CK(hipFree(dmr)); CK(hipFree(dmq)); CK(hipFree(dir)); CK(hipFree(diq)); CK(hipFree(da8)); CK(hipFree(dv8)); CK(hipFree(dqr)); CK(hipFree(dqq));
    }

    {
        const std::size_t S8 = std::size_t(8) * S;
        std::vector<float> xs(S8);
        for (auto& v : xs) v = nd(rng);
        float* dxs = upload<float>(xs.data(), xs.size());
        float *dm0 = dalloc<float>(std::size_t(8) * D), *dm1 = dalloc<float>(std::size_t(8) * D), *di0 = dalloc<float>(32), *di1 = dalloc<float>(32);
        float *da0 = dalloc<float>(std::size_t(8) * R), *da1 = dalloc<float>(std::size_t(8) * R), *dv0 = dalloc<float>(std::size_t(8) * 4), *dv1 = dalloc<float>(std::size_t(8) * 4);
        std::size_t cells = 0, bad = 0;
        for (int set = 0; set < nset; set += std::max(1, nset / 16)) {
            for (int T : {1, 4, 8}) {
                for (int use_q8 = 0; use_q8 < 2; ++use_q8) {
                    void *dq0 = dalloc<char>(std::size_t(8) * (D / 32) * 36), *dq1 = dalloc<char>(std::size_t(8) * (D / 32) * 36);
                    CK(hipMemset(dq0, 0, std::size_t(8) * (D / 32) * 36));
                    CK(hipMemset(dq1, 0, std::size_t(8) * (D / 32) * 36));
                    const bool a = nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs, dm0, ds[set].wi ? di0 : nullptr, da0, dv0, T, D, R, kEps, alpha_d, alpha_i, st,
                                                           use_q8 ? dq0 : nullptr, 3);
                    const bool b1 = nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs, dm1, ds[set].wi ? di1 : nullptr, da1, dv1, T, D, R, kEps, alpha_d, alpha_i, st,
                                                            use_q8 ? dq1 : nullptr, 1);
                    const bool b2 = nf::k::hc_pre_fused_fp8(ds[set].qd, ds[set].sd, ds[set].qu, ds[set].su, ds[set].wi, ds[set].norm, dxs, dm1, ds[set].wi ? di1 : nullptr, da1, dv1, T, D, R, kEps, alpha_d, alpha_i, st,
                                                            use_q8 ? dq1 : nullptr, 2);
                    CK(hipStreamSynchronize(st));
                    std::vector<float> m0(std::size_t(T) * D), m1(std::size_t(T) * D);
                    std::vector<char> c0(std::size_t(8) * (D / 32) * 36), c1(c0.size());
                    CK(hipMemcpy(m0.data(), dm0, m0.size() * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(m1.data(), dm1, m1.size() * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(c0.data(), dq0, c0.size(), hipMemcpyDeviceToHost));
                    CK(hipMemcpy(c1.data(), dq1, c1.size(), hipMemcpyDeviceToHost));
                    const std::size_t used = std::size_t(T) * (D / 32) * 36;
                    bad += !(a && b1 && b2) || std::memcmp(m0.data(), m1.data(), m0.size() * 4) != 0 || (use_q8 && std::memcmp(c0.data(), c1.data(), used) != 0);
                    ++cells;
                    CK(hipFree(dq0)); CK(hipFree(dq1));
                }
            }
        }
        std::snprintf(buf, sizeof buf, "(%zu (set, T, q8) cells, %zu differ)", cells, bad);
        verdict("part: down launch + up launch == one call (bits)", cells > 0 && bad == 0, buf);
        CK(hipFree(dxs)); CK(hipFree(dm0)); CK(hipFree(dm1)); CK(hipFree(di0)); CK(hipFree(di1)); CK(hipFree(da0)); CK(hipFree(da1)); CK(hipFree(dv0)); CK(hipFree(dv1));
    }

    {
        const HostSet& h = hs[0];
        const std::vector<float> wdn = decode_fp8(h.qd, h.sd, R, S), wup = decode_fp8(h.qu, h.su, S, R);
        double worst = 0;
        float* dy = dalloc<float>(std::size_t(8) * S);
        std::vector<float> xs(std::size_t(8) * S);
        for (auto& v : xs) v = nd(rng);
        float* dxs = upload<float>(xs.data(), xs.size());
        for (int T = 1; T <= 8; ++T) {
            for (int which = 0; which < 2; ++which) {
                const int n_in = which == 0 ? S : R, n_out = which == 0 ? R : S;
                const std::vector<float>& w = which == 0 ? wdn : wup;
                nf::k::gemv_fp8blk(which == 0 ? ds[0].qd : ds[0].qu, which == 0 ? ds[0].sd : ds[0].su, dxs, dy, n_in, n_out, T, 1.f, nf::k::Act::None, st);
                CK(hipStreamSynchronize(st));
                std::vector<float> y(std::size_t(T) * n_out);
                CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
                std::vector<double> ref(y.size());
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < n_out; ++r) {
                        double a = 0;
                        for (int i = 0; i < n_in; ++i) a += double(w[std::size_t(r) * n_in + i]) * xs[std::size_t(t) * n_in + i];
                        ref[std::size_t(t) * n_out + r] = a;
                    }
                worst = std::max(worst, max_rel(ref, y));
            }
        }
        std::snprintf(buf, sizeof buf, "(worst %.2e over T = 1..8, down and up shapes)", worst);
        verdict("gemv: gemv_fp8blk vs the double-precision reference", worst < 1e-4, buf);
        CK(hipFree(dy));
        CK(hipFree(dxs));

        std::uint16_t* dq = dalloc<std::uint16_t>(std::size_t(R) * S);
        nf::k::dequant_fp8blk_to_bf16(ds[0].qd, ds[0].sd, dq, R, S, st);
        CK(hipStreamSynchronize(st));
        std::vector<std::uint16_t> got(std::size_t(R) * S);
        CK(hipMemcpy(got.data(), dq, got.size() * 2, hipMemcpyDeviceToHost));
        std::size_t bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            std::uint32_t u = std::uint32_t(got[i]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            bad += f != wdn[i];
        }
        std::snprintf(buf, sizeof buf, "(%zu of %zu differ)", bad, got.size());
        verdict("deq: dequant_fp8blk_to_bf16 is exact", bad == 0, buf);
        CK(hipFree(dq));
    }

    {
        const double t16 = time_cold(st, reps, [&](int i) {
            const DevSet& d = ds[i % nset];
            if (d.wi) nf::k::hc_pre_fused(d.wd, d.wu, d.wi, d.norm, dx, dmixed, dinj, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st);
            else nf::k::hc_pre_fused(d.wd, d.wu, nullptr, d.norm, dx, dmixed, nullptr, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st);
        });
        const double t8 = time_cold(st, reps, [&](int i) {
            const DevSet& d = ds[i % nset];
            nf::k::hc_pre_fused_fp8(d.qd, d.sd, d.qu, d.su, d.wi, d.norm, dx, dmixed, d.wi ? dinj : nullptr, da, dinv, 1, D, R, kEps, alpha_d, alpha_i, st);
        });
        const double bytes16 = 2.0 * S * R * 2, bytes8 = 2.0 * S * R * 33 / 32;
        std::printf("  timing (cold, down+up pair, median of %d): bf16 %.1f us (%.0f GB/s)   fp8 %.1f us (%.0f GB/s)   -> %.2fx\n", reps, t16, bytes16 / t16 / 1e3, t8, bytes8 / t8 / 1e3, t16 / t8);
    }
    std::printf("%s\n", ok ? "HC_FP8_TEST PASS" : "HC_FP8_TEST FAIL");
    return ok ? 0 : 1;
}
