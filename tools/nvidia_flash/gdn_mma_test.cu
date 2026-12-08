#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "gdn_mma.h"
#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "%s:%d: %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            return 2;                                                                         \
        }                                                                                     \
    } while (0)

static uint16_t h_bits(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}
static float h_val(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

int main(int argc, char** argv) {
    int T = 512, modulo = 1, iters = 20, stride = 1, fault = 0, prof = 0;
    unsigned seed = 1;
    double gscale = 1.0, max_l2 = 0.01;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() { return i + 1 < argc ? argv[++i] : (const char*) "0"; };
        if (a == "--T") T = std::atoi(val());
        else if (a == "--modulo") modulo = std::atoi(val());
        else if (a == "--seed") seed = (unsigned) std::atoi(val());
        else if (a == "--gscale") gscale = std::atof(val());
        else if (a == "--iters") iters = std::atoi(val());
        else if (a == "--stride") stride = std::max(1, std::atoi(val()));
        else if (a == "--max-l2") max_l2 = std::atof(val());
        else if (a == "--fault") fault = std::atoi(val());
        else if (a == "--prof") prof = std::atoi(val());
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const int Hk = 16, Hv = 48, DK = 128, grp = Hv / Hk;
    const float scale = 0.08838834764831845f;
    const std::size_t Tn = T;
    auto unit_of = [&](int h) { return modulo ? (h % Hk) * grp + h / Hk : h; };
    auto ours_of = [&](int hr) { return modulo ? (hr % grp) * Hk + hr / grp : hr; };

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<uint16_t> qh(Tn * Hk * DK), kh(Tn * Hk * DK), vh(Tn * Hv * DK);
    std::vector<float> qf(qh.size()), kf(kh.size()), vf(vh.size());
    for (std::size_t r = 0; r < Tn * Hk; ++r) {
        double a[128], b[128], na = 0, nb = 0;
        for (int i = 0; i < DK; ++i) a[i] = nd(rng), b[i] = nd(rng), na += a[i] * a[i], nb += b[i] * b[i];
        for (int i = 0; i < DK; ++i) {
            qh[r * DK + i] = h_bits((float) (a[i] / std::sqrt(na + 1e-6)));
            kh[r * DK + i] = h_bits((float) (b[i] / std::sqrt(nb + 1e-6)));
            qf[r * DK + i] = h_val(qh[r * DK + i]);
            kf[r * DK + i] = h_val(kh[r * DK + i]);
        }
    }
    for (std::size_t i = 0; i < vh.size(); ++i) {
        vh[i] = h_bits((float) nd(rng));
        vf[i] = h_val(vh[i]);
    }
    std::vector<float> gtok(Tn * Hv), beta(Tn * Hv), G(Tn * Hv);
    for (std::size_t t = 0; t < Tn; ++t)
        for (int hr = 0; hr < Hv; ++hr) {
            const double g = -gscale * std::exp(0.7 * nd(rng) - 2.5) * (1.0 + (hr % 5));
            gtok[t * Hv + hr] = (float) g;
            beta[t * Hv + hr] = (float) (1.0 / (1.0 + std::exp(-nd(rng))));
        }
    for (int hr = 0; hr < Hv; ++hr) {
        double run = 0;
        for (std::size_t t = 0; t < Tn; ++t) {
            if (t % 64 == 0) run = 0;
            run += (double) gtok[t * Hv + hr];
            G[t * Hv + hr] = (float) run;
        }
    }
    std::vector<float> S0(std::size_t(Hv) * DK * DK);
    for (auto& x : S0) x = (float) (0.05 * nd(rng));

    std::vector<float> o_ref(Tn * Hv * DK, 0.f), S_ref(S0.size());
    std::vector<char> done_head(Hv, 0);
    {
        const int nth = std::max(1u, std::thread::hardware_concurrency());
        auto work = [&](int id) {
            std::vector<double> S(std::size_t(DK) * DK), kS(DK), u(DK);
            for (int hr = id; hr < Hv; hr += nth) {
                if (hr % stride) continue;
                const int h = ours_of(hr), hk = hr / grp;
                for (std::size_t i = 0; i < S.size(); ++i) S[i] = S0[(std::size_t) h * DK * DK + i];
                for (std::size_t t = 0; t < Tn; ++t) {
                    const double Gp = (t % 64 == 0) ? 0.0 : (double) G[(t - 1) * Hv + hr];
                    const double dec = std::exp((double) G[t * Hv + hr] - Gp), bt = beta[t * Hv + hr];
                    const float* kk = &kf[(t * Hk + hk) * DK];
                    const float* qq = &qf[(t * Hk + hk) * DK];
                    const float* vv = &vf[(t * Hv + hr) * DK];
                    for (int v = 0; v < DK; ++v) kS[v] = 0;
                    for (int d = 0; d < DK; ++d) {
                        double* row = &S[(std::size_t) d * DK];
                        for (int v = 0; v < DK; ++v) {
                            row[v] *= dec;
                            kS[v] += row[v] * kk[d];
                        }
                    }
                    for (int v = 0; v < DK; ++v) u[v] = bt * (vv[v] - kS[v]);
                    double o[128];
                    for (int v = 0; v < DK; ++v) o[v] = 0;
                    for (int d = 0; d < DK; ++d) {
                        double* row = &S[(std::size_t) d * DK];
                        for (int v = 0; v < DK; ++v) {
                            row[v] += kk[d] * u[v];
                            o[v] += row[v] * (double) qq[d] * scale;
                        }
                    }
                    for (int v = 0; v < DK; ++v) o_ref[(t * Hv + hr) * DK + v] = (float) o[v];
                }
                for (std::size_t i = 0; i < S.size(); ++i) S_ref[(std::size_t) h * DK * DK + i] = (float) S[i];
                done_head[hr] = 1;
            }
        };
        std::vector<std::thread> th;
        for (int i = 0; i < nth; ++i) th.emplace_back(work, i);
        for (auto& t : th) t.join();
    }

    const int Cq = (2 * Hk + Hv) * DK;
    std::vector<float> qkv_w(Tn * Cq), g_w(Tn * Hv), b_w(Tn * Hv);
    for (std::size_t t = 0; t < Tn; ++t) {
        for (int hk = 0; hk < Hk; ++hk)
            for (int d = 0; d < DK; ++d) {
                qkv_w[t * Cq + (std::size_t) hk * DK + d] = qf[(t * Hk + hk) * DK + d] * scale;
                qkv_w[t * Cq + (std::size_t) (Hk + hk) * DK + d] = kf[(t * Hk + hk) * DK + d];
            }
        for (int h = 0; h < Hv; ++h) {
            const int hr = unit_of(h);
            for (int d = 0; d < DK; ++d) qkv_w[t * Cq + (std::size_t) (2 * Hk + h) * DK + d] = vf[(t * Hv + hr) * DK + d];
            g_w[t * Hv + h] = gtok[t * Hv + hr];
            b_w[t * Hv + h] = beta[t * Hv + hr];
        }
    }

    void *d_qkvconv = nullptr, *d_gout = nullptr, *d_gy = nullptr;
    const std::size_t nb_qkv = k::gdn_mma_bytes_qkv_conv(T, Hk, Hv), nb_gout = k::gdn_mma_bytes_gout(T, Hv), nb_gy = k::gdn_mma_bytes_gy(T, Hv);
    CK(cudaMalloc(&d_qkvconv, nb_qkv));
    CK(cudaMalloc(&d_gout, nb_gout));
    CK(cudaMalloc(&d_gy, nb_gy));
    k::GdnMmaWs ws;
    if (!k::gdn_mma_carve(ws, d_qkvconv, nb_qkv, d_gout, nb_gout, d_gy, nb_gy, T, Hk, Hv)) {
        std::fprintf(stderr, "carve failed\n");
        return 2;
    }
    float *d_G, *d_beta, *d_S, *d_Sw, *d_qkvw, *d_gw, *d_bw, *d_ow;
    unsigned* d_stats;
    CK(cudaMalloc(&d_G, G.size() * 4));
    CK(cudaMalloc(&d_beta, beta.size() * 4));
    CK(cudaMalloc(&d_S, S0.size() * 4));
    CK(cudaMalloc(&d_Sw, S0.size() * 4));
    CK(cudaMalloc(&d_qkvw, qkv_w.size() * 4));
    CK(cudaMalloc(&d_gw, g_w.size() * 4));
    CK(cudaMalloc(&d_bw, b_w.size() * 4));
    CK(cudaMalloc(&d_ow, Tn * Hv * DK * 4));
    CK(cudaMalloc(&d_stats, 8 * sizeof(unsigned)));
    CK(cudaMemcpy(ws.qh, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.kh, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws.vh, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_G, G.data(), G.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_beta, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_S, S0.data(), S0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Sw, S0.data(), S0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qkvw, qkv_w.data(), qkv_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gw, g_w.data(), g_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bw, b_w.data(), b_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_stats, 0, 8 * sizeof(unsigned)));
    cudaStream_t s = nullptr;

    k::gdn_mma_pre(ws, d_G, d_beta, T, Hk, Hv, d_stats, s);
    k::gdn_mma_scan(ws, d_G, d_S, T, Hk, Hv, modulo != 0, d_stats, s, fault);
    k::gdn_step(d_Sw, d_qkvw, d_gw, d_bw, d_ow, T, Hk, Hv, modulo != 0, s);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> o_m(Tn * Hv * DK);
    std::vector<float> S_m(S0.size()), S_w(S0.size()), o_w(Tn * Hv * DK);
    unsigned st[8];
    CK(cudaMemcpy(o_m.data(), ws.o, o_m.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(S_m.data(), d_S, S_m.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(S_w.data(), d_Sw, S_w.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_w.data(), d_ow, o_w.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(st, d_stats, sizeof st, cudaMemcpyDeviceToHost));

    double d2 = 0, r2 = 0, dmax = 0, sd2 = 0, sr2 = 0, wd2 = 0, wsd2 = 0, md2 = 0, msd2 = 0;
    std::size_t nonfinite = 0;
    for (int hr = 0; hr < Hv; ++hr) {
        if (!done_head[hr]) continue;
        const int h = ours_of(hr);
        for (std::size_t t = 0; t < Tn; ++t)
            for (int v = 0; v < DK; ++v) {
                const double ref = o_ref[(t * Hv + hr) * DK + v], m = h_val(o_m[(t * Hv + hr) * DK + v]), w = o_w[(t * Hv + h) * DK + v];
                if (!std::isfinite(m)) ++nonfinite;
                d2 += (m - ref) * (m - ref), r2 += ref * ref, dmax = std::max(dmax, std::fabs(m - ref));
                wd2 += (w - ref) * (w - ref);
                md2 += (m - w) * (m - w);
            }
        for (std::size_t i = 0; i < (std::size_t) DK * DK; ++i) {
            const double ref = S_ref[(std::size_t) h * DK * DK + i], m = S_m[(std::size_t) h * DK * DK + i], w = S_w[(std::size_t) h * DK * DK + i];
            if (!std::isfinite(m)) ++nonfinite;
            sd2 += (m - ref) * (m - ref), sr2 += ref * ref;
            wsd2 += (w - ref) * (w - ref);
            msd2 += (m - w) * (m - w);
        }
    }
    const double l2o = std::sqrt(d2 / std::max(r2, 1e-30)), l2s = std::sqrt(sd2 / std::max(sr2, 1e-30));
    std::printf("T=%d modulo=%d heads checked %d of %d  rms(o ref) %.4e  rms(S ref) %.4e\n", T, modulo, (int) std::count(done_head.begin(), done_head.end(), 1), Hv, std::sqrt(r2 / (double) (Tn * DK * (Hv / stride))),
                std::sqrt(sr2 / ((double) DK * DK * (Hv / stride))));
    std::printf("mine  vs fp64 oracle: o rel-L2 %.3e (max abs %.3e)  state rel-L2 %.3e  non-finite %zu\n", l2o, dmax, l2s, nonfinite);
    std::printf("walk  vs fp64 oracle: o rel-L2 %.3e  state rel-L2 %.3e   (the f32 sequential kernel itself)\n", std::sqrt(wd2 / std::max(r2, 1e-30)), std::sqrt(wsd2 / std::max(sr2, 1e-30)));
    std::printf("mine  vs walk       : o rel-L2 %.3e  state rel-L2 %.3e\n", std::sqrt(md2 / std::max(r2, 1e-30)), std::sqrt(msd2 / std::max(sr2, 1e-30)));
    auto fl = [](unsigned b) { float f; std::memcpy(&f, &b, 4); return f; };
    std::printf("largest |x|: S %.4g  V' %.4g  O %.4g  w %.4g  u %.4g  sA %.4g   (fp16 max 65504)\n", fl(st[0]), fl(st[1]), fl(st[2]), fl(st[4]), fl(st[5]), fl(st[6]));

    bool prep_ok = true, norm_ok = true;
    uint16_t *d_qkv16 = nullptr, *d_pq = nullptr, *d_pk = nullptr, *d_pv = nullptr, *d_z16 = nullptr, *d_xr = nullptr, *d_xm = nullptr, *d_on = nullptr;
    float *d_cw = nullptr, *d_cs1 = nullptr, *d_cs2 = nullptr, *d_cref = nullptr, *d_gof = nullptr, *d_nw = nullptr;
    {
        std::vector<uint16_t> qkv16(Tn * Cq);
        for (auto& x : qkv16) x = h_bits((float) (1.5 * nd(rng)));
        std::vector<float> cwv((std::size_t) Cq * 4), cs0((std::size_t) Cq * 3);
        for (auto& x : cwv) x = (float) (0.5 * nd(rng));
        for (auto& x : cs0) x = (float) nd(rng);
        CK(cudaMalloc(&d_qkv16, qkv16.size() * 2));
        CK(cudaMalloc(&d_pq, Tn * Hk * DK * 2));
        CK(cudaMalloc(&d_pk, Tn * Hk * DK * 2));
        CK(cudaMalloc(&d_pv, Tn * Hv * DK * 2));
        CK(cudaMalloc(&d_cw, cwv.size() * 4));
        CK(cudaMalloc(&d_cs1, cs0.size() * 4));
        CK(cudaMalloc(&d_cs2, cs0.size() * 4));
        CK(cudaMalloc(&d_cref, Tn * Cq * 4));
        CK(cudaMemcpy(d_qkv16, qkv16.data(), qkv16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cw, cwv.data(), cwv.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cs1, cs0.data(), cs0.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cs2, cs0.data(), cs0.size() * 4, cudaMemcpyHostToDevice));
        k::gdn_conv_l2_rows_h(d_qkv16, d_cw, d_cs1, d_cref, T, Hk, Hv, nullptr, s);
        k::gdn_mma_prep(d_qkv16, d_cw, d_cs2, d_pq, d_pk, d_pv, T, Hk, Hv, modulo != 0, nullptr, s);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> pq(Tn * Hk * DK), pk(Tn * Hk * DK), pv(Tn * Hv * DK);
        std::vector<float> cref(Tn * Cq), c1(cs0.size()), c2(cs0.size());
        CK(cudaMemcpy(pq.data(), d_pq, pq.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pk.data(), d_pk, pk.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pv.data(), d_pv, pv.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cref.data(), d_cref, cref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c1.data(), d_cs1, c1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c2.data(), d_cs2, c2.size() * 4, cudaMemcpyDeviceToHost));
        double e2[3] = {0, 0, 0}, r2[3] = {0, 0, 0};
        for (std::size_t t = 0; t < Tn; ++t) {
            for (int hk = 0; hk < Hk; ++hk)
                for (int d = 0; d < DK; ++d) {
                    const double rq = cref[t * Cq + (std::size_t) hk * DK + d], mq = (double) h_val(pq[(t * Hk + hk) * DK + d]) * scale;
                    const double rk = cref[t * Cq + (std::size_t) (Hk + hk) * DK + d], mk = h_val(pk[(t * Hk + hk) * DK + d]);
                    e2[0] += (mq - rq) * (mq - rq), r2[0] += rq * rq, e2[1] += (mk - rk) * (mk - rk), r2[1] += rk * rk;
                }
            for (int h = 0; h < Hv; ++h)
                for (int d = 0; d < DK; ++d) {
                    const double rv = cref[t * Cq + (std::size_t) (2 * Hk + h) * DK + d], mv = h_val(pv[(t * Hv + unit_of(h)) * DK + d]);
                    e2[2] += (mv - rv) * (mv - rv), r2[2] += rv * rv;
                }
        }
        const bool st_eq = std::memcmp(c1.data(), c2.data(), c1.size() * 4) == 0;
        const double lq = std::sqrt(e2[0] / r2[0]), lk = std::sqrt(e2[1] / r2[1]), lv = std::sqrt(e2[2] / r2[2]);
        prep_ok = lq <= 1e-3 && lk <= 1e-3 && lv <= 1e-3 && st_eq;
        std::printf("prep  vs gdn_conv_l2_rows_h: q rel-L2 %.3e  k %.3e  v %.3e (fp16 rounding is ~3e-4)  conv state %s\n", lq, lk, lv, st_eq ? "bit-identical" : "DIFFERS");

        std::vector<uint16_t> z16(Tn * Hv * DK);
        for (auto& x : z16) x = h_bits((float) (1.5 * nd(rng)));
        std::vector<float> nwv(DK), gof(Tn * Hv * DK);
        for (auto& x : nwv) x = (float) (1.0 + 0.3 * nd(rng));
        for (std::size_t t = 0; t < Tn; ++t)
            for (int h = 0; h < Hv; ++h)
                for (int d = 0; d < DK; ++d) gof[(t * Hv + h) * DK + d] = h_val(o_m[(t * Hv + unit_of(h)) * DK + d]);
        CK(cudaMalloc(&d_z16, z16.size() * 2));
        CK(cudaMalloc(&d_xr, z16.size() * 2));
        CK(cudaMalloc(&d_xm, z16.size() * 2));
        CK(cudaMalloc(&d_on, o_m.size() * 2));
        CK(cudaMalloc(&d_gof, gof.size() * 4));
        CK(cudaMalloc(&d_nw, DK * 4));
        CK(cudaMemcpy(d_z16, z16.data(), z16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_on, o_m.data(), o_m.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gof, gof.data(), gof.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw, nwv.data(), DK * 4, cudaMemcpyHostToDevice));
        k::gdn_out_norm_x16(d_gof, d_z16, d_nw, d_xr, T, Hv, 1e-6f, nullptr, s);
        k::gdn_mma_out_norm_x16(d_on, d_z16, d_nw, d_xm, T, Hk, Hv, 1e-6f, modulo != 0, nullptr, s);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> xr(z16.size()), xm(z16.size());
        CK(cudaMemcpy(xr.data(), d_xr, xr.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xm.data(), d_xm, xm.size() * 2, cudaMemcpyDeviceToHost));
        std::size_t ndiff = 0;
        double dmax2 = 0;
        for (std::size_t i = 0; i < xr.size(); ++i)
            if (xr[i] != xm[i]) {
                ++ndiff;
                dmax2 = std::max(dmax2, (double) std::fabs(h_val(xr[i]) - h_val(xm[i])));
            }
        norm_ok = (double) ndiff <= 1e-4 * (double) xr.size();
        std::printf("norm  vs gdn_out_norm_x16  : %zu of %zu fp16 outputs differ (a bf16 rounding flip from the reduction order), largest difference %.3e\n", ndiff, xr.size(), dmax2);
    }

    if (iters > 0) {
        cudaEvent_t ev[9];
        for (auto& e : ev) CK(cudaEventCreate(&e));
        double tm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int it = -3; it < iters; ++it) {
            CK(cudaEventRecord(ev[0], s));
            k::gdn_mma_pre(ws, d_G, d_beta, T, Hk, Hv, nullptr, s);
            CK(cudaEventRecord(ev[1], s));
            k::gdn_mma_scan(ws, d_G, d_S, T, Hk, Hv, modulo != 0, nullptr, s, 0);
            CK(cudaEventRecord(ev[2], s));
            k::gdn_step(d_Sw, d_qkvw, d_gw, d_bw, d_ow, T, Hk, Hv, modulo != 0, s);
            CK(cudaEventRecord(ev[3], s));
            k::gdn_mma_prep(d_qkv16, d_cw, d_cs2, d_pq, d_pk, d_pv, T, Hk, Hv, modulo != 0, nullptr, s);
            CK(cudaEventRecord(ev[4], s));
            k::gdn_conv_l2_rows_h(d_qkv16, d_cw, d_cs1, d_cref, T, Hk, Hv, nullptr, s);
            CK(cudaEventRecord(ev[5], s));
            k::gdn_mma_out_norm_x16(d_on, d_z16, d_nw, d_xm, T, Hk, Hv, 1e-6f, modulo != 0, nullptr, s);
            CK(cudaEventRecord(ev[6], s));
            k::gdn_out_norm_x16(d_gof, d_z16, d_nw, d_xr, T, Hv, 1e-6f, nullptr, s);
            CK(cudaEventRecord(ev[7], s));
            CK(cudaEventSynchronize(ev[7]));
            float a[7];
            for (int i = 0; i < 7; ++i) CK(cudaEventElapsedTime(&a[i], ev[i], ev[i + 1]));
            if (it >= 0)
                for (int i = 0; i < 7; ++i) tm[i] += a[i];
        }
        const double u = 1e3 / iters;
        std::printf("time per call (T=%d): pre %.1f us  scan %.1f us  (pre + scan %.1f us)   walk gdn_step4_k %.1f us\n", T, u * tm[0], u * tm[1], u * (tm[0] + tm[1]), u * tm[2]);
        std::printf("                      prep %.1f us (gdn_conv_l2_rows_h %.1f us)   out-norm %.1f us (gdn_out_norm_x16 %.1f us)\n", u * tm[3], u * tm[4], u * tm[5], u * tm[6]);
    }
    if (prof) {
        const int nch = (T + 63) / 64;
        const std::size_t n = (std::size_t) nch * Hv * 4 * 8;
        long long* d_prof;
        CK(cudaMalloc(&d_prof, n * 8));
        CK(cudaMemset(d_prof, 0, n * 8));
        k::gdn_mma_pre(ws, d_G, d_beta, T, Hk, Hv, nullptr, s, d_prof);
        k::gdn_mma_pre(ws, d_G, d_beta, T, Hk, Hv, nullptr, s, d_prof);
        CK(cudaDeviceSynchronize());
        std::vector<long long> hp(n);
        CK(cudaMemcpy(hp.data(), d_prof, n * 8, cudaMemcpyDeviceToHost));
        double ph[7] = {0, 0, 0, 0, 0, 0, 0}, ph_w3[7] = {0, 0, 0, 0, 0, 0, 0};
        std::size_t cnt = 0;
        for (std::size_t cta = 0; cta < (std::size_t) nch * Hv; ++cta)
            for (int w = 0; w < 4; ++w) {
                const long long* p = &hp[(cta * 4 + w) * 8];
                for (int i = 0; i < 7; ++i) {
                    ph[i] += (double) (p[i + 1] - p[i]);
                    if (w == 3) ph_w3[i] += (double) (p[i + 1] - p[i]);
                }
                ++cnt;
            }
        const char* nm[7] = {"load+sync", "G/P mma", "M/sA epilogue", "substitution", "w phase", "As/V sync", "u phase"};
        std::printf("pre kernel phases, mean clock cycles per warp (all warps | warp 3), %zu warps:\n", cnt);
        for (int i = 0; i < 7; ++i) std::printf("  %-14s %8.0f | %8.0f\n", nm[i], ph[i] / (double) cnt, ph_w3[i] / ((double) cnt / 4));
    }
    const bool green = l2o <= max_l2 && l2s <= max_l2 && nonfinite == 0 && prep_ok && norm_ok;
    std::printf("gdn_mma_test: %s (max-l2 %.3g)\n", green ? "GREEN" : "RED", max_l2);
    return green ? 0 : 1;
}
