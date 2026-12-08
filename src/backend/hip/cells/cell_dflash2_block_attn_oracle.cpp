#include "cell_common.h"
#include "ops/dflash2/dflash2_attention.cuh"
#include "ops/dflash2/dflash2_block_ref.h"

#include <algorithm>
#include <cmath>

using namespace cell;
using namespace starlight::ops::dflash2;

namespace {

__nv_bfloat16 to_nv(std::uint16_t b) { __nv_bfloat16 v; std::memcpy(&v, &b, 2); return v; }

std::vector<double> represent(const std::vector<double>& in) {
    std::vector<double> o(in.size());
    for (size_t i = 0; i < in.size(); ++i) { o[i] = bf16_to_f32(f32_to_bf16(static_cast<float>(in[i]))); }
    return o;
}
std::vector<std::uint16_t> to_bits(const std::vector<double>& v) {
    std::vector<std::uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) { o[i] = f32_to_bf16(static_cast<float>(v[i])); }
    return o;
}

struct Fixture {
    int T, L;
    std::vector<int> pos;
    std::vector<double> q, kb, vb, hk, hv;
    std::vector<int> lo, hi;
};

Fixture make(int T, int L, std::uint64_t seed) {
    constexpr int HD = kDFlash2HeadDim, HQ = kDFlash2HeadsQ, KV = kDFlash2HeadsKV, W = kDFlash2Window;
    Fixture f; f.T = T; f.L = L;
    const int cols = T * L;
    f.pos.resize(cols);
    const long long blockpos[2] = {2048, 100};
    for (int l = 0; l < L; ++l) for (int t = 0; t < T; ++t) f.pos[l * T + t] = int(blockpos[l]) + t;
    f.q.resize(size_t(HD) * HQ * cols); f.kb.resize(size_t(HD) * KV * cols); f.vb.resize(f.kb.size());
    f.hk.assign(size_t(HD) * W * KV * L, 0.0); f.hv = f.hk;
    Rng r(seed);
    for (auto& v : f.q) v = r.pm1();
    for (auto& v : f.kb) v = r.pm1();
    for (auto& v : f.vb) v = r.pm1();
    const long long pop_lo[2] = {0, 50}, pop_hi[2] = {100, 130};
    for (int l = 0; l < L; ++l)
        for (long long pa = pop_lo[l]; pa < pop_hi[l]; ++pa)
            for (int h = 0; h < KV; ++h)
                for (int d = 0; d < HD; ++d) {
                    const size_t off = size_t(d) + size_t(HD) * (size_t(pa % W) + size_t(W) * (h + KV * l));
                    Rng r2(0x9e37ull + 7919ull * (pa + 1) + 31ull * h + d);
                    f.hk[off] = r2.pm1(); f.hv[off] = r2.pm1();
                }
    f.q = represent(f.q); f.kb = represent(f.kb); f.vb = represent(f.vb);
    f.hk = represent(f.hk); f.hv = represent(f.hv);
    f.lo = {0, 0}; f.hi = {100, 100};
    return f;
}

std::vector<double> oracle(const Fixture& f, std::vector<int> lo, std::vector<int> hi) {
    dflash2_ref::AttnHistory h; h.k = f.hk; h.v = f.hv;
    h.lo.assign(lo.begin(), lo.end()); h.hi.assign(hi.begin(), hi.end());
    return dflash2_ref::block_attention(f.q, f.kb, f.vb, h, f.pos, kDFlash2HeadDim, kDFlash2HeadsQ,
                                        kDFlash2HeadsKV, f.T, f.L, kDFlash2Window, 0.08838834764831844055);
}

std::vector<float> device(const Fixture& f) {
    constexpr int HD = kDFlash2HeadDim, HQ = kDFlash2HeadsQ;
    const int cols = f.T * f.L;
    auto up = [](const std::vector<double>& v) {
        auto bits = to_bits(v);
        std::vector<__nv_bfloat16> n(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) n[i] = to_nv(bits[i]);
        return dev_upload(n);
    };
    auto *dq = up(f.q), *dkb = up(f.kb), *dvb = up(f.vb), *dhk = up(f.hk), *dhv = up(f.hv);
    auto *dpos = dev_upload(f.pos), *dlo = dev_upload(f.lo), *dhi = dev_upload(f.hi);
    __nv_bfloat16* dout = nullptr;
    CELL_HIP(hipMalloc(&dout, size_t(HD) * HQ * cols * 2));
    CELL_HIP(hipMemset(dout, 0, size_t(HD) * HQ * cols * 2));
    launch_block_attention(dq, dkb, dvb, dhk, dhv, dpos, dlo, dhi, 0.08838834764831844055f, dout, f.T, f.L, 0);
    CELL_HIP(hipDeviceSynchronize());
    auto raw = dev_download(reinterpret_cast<const std::uint16_t*>(dout), size_t(HD) * HQ * cols);
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) out[i] = bf16_to_f32(raw[i]);
    dfree(dq); dfree(dkb); dfree(dvb); dfree(dhk); dfree(dhv); dfree(dpos); dfree(dlo); dfree(dhi); dfree(dout);
    return out;
}

double max_err(const std::vector<float>& dev, const std::vector<double>& ora, double& scale) {
    double mx = 0.0; scale = 0.0;
    for (size_t i = 0; i < ora.size(); ++i) {
        mx = std::max(mx, std::fabs(double(dev[i]) - ora[i]));
        scale = std::max(scale, std::fabs(ora[i]));
    }
    return mx;
}

constexpr double kTol = 8.0e-3;

}

int main() {
    {
        Fixture f = make(6, 2, 0x0a77e11ull);
        auto ora = oracle(f, f.lo, f.hi);
        auto dev = device(f);
        double sc; double mx = max_err(dev, ora, sc);
        std::printf("  window-edge fixture: max|err|=%.3e (tol %.3e)\n", mx, kTol * sc);
        check(mx < kTol * sc + 1e-6, "A: device matches FP64 oracle at the window edge (T=6, lanes=2)");
        auto dev2 = device(f);
        check(diff_count(dev, dev2) == 0, "B: two launches bit-identical (split-CTA determinism)");
        auto mut = oracle(f, {2, 0}, f.hi);
        double sc2; double mx2 = max_err(dev, mut, sc2);
        std::printf("  mutated oracle (edge key dropped): max|err|=%.3e (tol %.3e)\n", mx2, kTol * sc2);
        check(mx2 >= kTol * sc2 + 1e-6, "WITNESS: dropping the window-edge key makes the comparator FAIL (fixture is edge-sensitive)");
    }
    for (int L : {1, 2}) {
        for (int T = 1; T <= 8; ++T) {
            Fixture f = make(T, L, 0xc0ffeeull + 17 * T + L);
            if (L == 1) { f.lo = {0}; f.hi = {100}; }
            auto ora = oracle(f, f.lo, f.hi);
            auto dev = device(f);
            double sc; double mx = max_err(dev, ora, sc);
            char msg[96];
            std::snprintf(msg, sizeof msg, "C: T=%d lanes=%d matches oracle (max|err| %.2e, tol %.2e)", T, L, mx, kTol * sc);
            check(mx < kTol * sc + 1e-6, msg);
        }
    }
    return finish();
}
