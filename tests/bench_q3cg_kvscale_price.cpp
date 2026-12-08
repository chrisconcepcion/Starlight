#include "ops/kvarn/kvarn_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace starlight::ops::kvarn;

namespace {

constexpr int kD = 256, kG = 64;

struct Dump {
    std::string path;
    int layer = 0, phys = 0, heads = 0, kb = 4, vb = 2, is_mtp = 0;
    std::vector<float> k_tile;
    std::vector<float> s_col, zp, s_row;
    std::vector<std::uint8_t> kq;
};

float bf16_to_f32(std::uint16_t v) {
    std::uint32_t u = std::uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint8_t get_code(const std::uint8_t* row, int j, int bits) {
    int bit = j * bits;
    std::uint32_t acc = row[bit / 8] | (row[bit / 8 + 1] << 8) | (row[bit / 8 + 2] << 16);
    return (acc >> (bit % 8)) & ((1u << bits) - 1u);
}

bool load_dump(const std::string& path, Dump& d) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::uint32_t hdr[8];
    if (std::fread(hdr, 4, 8, f) != 8 || hdr[0] != 0x3144564bu) { std::fclose(f); return false; }
    d.layer = (int)hdr[1]; d.phys = (int)hdr[2]; d.heads = (int)hdr[3];
    d.kb = (int)hdr[4]; d.vb = (int)hdr[5]; d.is_mtp = (int)hdr[6];
    const std::int64_t n_tile = (std::int64_t)d.heads * kD * kG;
    const std::int64_t n_kc = (std::int64_t)d.heads * 2048 * d.kb;
    std::vector<unsigned char> kt(n_tile * 2), kc(n_kc);
    std::vector<float> sc((std::size_t)d.heads * 1152);
    bool ok = std::fread(kt.data(), 1, kt.size(), f) == kt.size();
    ok = ok && std::fseek(f, (long)(n_tile * 2), SEEK_CUR) == 0;
    ok = ok && std::fread(sc.data(), 4, sc.size(), f) == sc.size();
    ok = ok && std::fread(kc.data(), 1, kc.size(), f) == kc.size();
    std::fclose(f);
    if (!ok) return false;
    d.k_tile.resize(n_tile);
    for (std::int64_t i = 0; i < n_tile; ++i)
        d.k_tile[i] = bf16_to_f32(kt[2 * i] | (std::uint16_t(kt[2 * i + 1]) << 8));
    d.s_col.assign(d.heads * kD, 0); d.zp.assign(d.heads * kD, 0); d.s_row.assign(d.heads * kG, 0);
    for (int h = 0; h < d.heads; ++h) {
        const float* T = sc.data() + h * 1152;
        for (int i = 0; i < kD; ++i) { d.s_col[h * kD + i] = T[i]; d.zp[h * kD + i] = T[kD + i]; }
        for (int j = 0; j < kG; ++j) d.s_row[h * kG + j] = T[512 + j];
    }
    d.kq.assign((std::size_t)d.heads * kD * kG, 0);
    const int row_bytes = (kG * d.kb + 7) / 8;
    for (int h = 0; h < d.heads; ++h) {
        const std::uint8_t* base = kc.data() + (std::size_t)h * kD * row_bytes;
        for (int i = 0; i < kD; ++i)
            for (int j = 0; j < kG; ++j)
                d.kq[((std::size_t)h * kD + i) * kG + j] = get_code(base + i * row_bytes, j, d.kb);
    }
    d.path = path;
    return true;
}

void dequant_served(const Dump& d, int h, std::vector<float>& out) {
    out.resize(kD * kG);
    for (int i = 0; i < kD; ++i)
        for (int j = 0; j < kG; ++j)
            out[i * kG + j] = (float(d.kq[((size_t)h * kD + i) * kG + j]) * d.s_col[h * kD + i] +
                               d.zp[h * kD + i]) * d.s_row[h * kG + j];
}

void mirror_adaptive(const float* tile, int iters, int bits,
                     std::vector<std::uint8_t>& q, std::vector<float>& s_col,
                     std::vector<float>& zp, std::vector<float>& s_row) {
    std::vector<float> X(kD * kG);
    for (int j = 0; j < kG; ++j) {
        std::vector<float> col(kD);
        for (int i = 0; i < kD; ++i) col[i] = tile[i * kG + j];
        fwht(col.data(), kD);
        for (int i = 0; i < kD; ++i) X[i * kG + j] = col[i];
    }
    std::vector<float> B(kD * kG), r_log(kD), c_log(kG);
    sinkhorn_balance_log(X.data(), kD, kG, B.data(), r_log.data(), c_log.data(), iters);
    const int kMaxCode = (1 << bits) - 1;
    q.resize(kD * kG); s_col.resize(kD); zp.resize(kD); s_row.resize(kG);
    for (int i = 0; i < kD; ++i) {
        float lo = B[i * kG + 0], hi = B[i * kG + 0];
        for (int j = 1; j < kG; ++j) { lo = std::min(lo, B[i * kG + j]); hi = std::max(hi, B[i * kG + j]); }
        const float scale = (hi > lo) ? ((hi - lo) / kMaxCode) : 1e-6f;
        const float z = lo;
        const float en = std::exp(-r_log[i]);
        s_col[i] = scale * en; zp[i] = z * en;
        for (int j = 0; j < kG; ++j) {
            const float qf = std::round((B[i * kG + j] - z) / scale);
            q[i * kG + j] = (std::uint8_t)std::clamp((int)qf, 0, kMaxCode);
        }
    }
    for (int j = 0; j < kG; ++j) s_row[j] = std::exp(-c_log[j]);
}

struct StaticTable { std::vector<float> s, z; };

StaticTable calib_static(const std::vector<const float*>& tiles, int bits) {
    StaticTable t;
    t.s.assign(kD, 0); t.z.assign(kD, 0);
    std::vector<float> lo(kD, 1e30f), hi(kD, -1e30f), col(kD);
    for (const auto* tile : tiles) {
        for (int j = 0; j < kG; ++j) {
            for (int i = 0; i < kD; ++i) col[i] = tile[i * kG + j];
            fwht(col.data(), kD);
            for (int i = 0; i < kD; ++i) {
                lo[i] = std::min(lo[i], col[i]);
                hi[i] = std::max(hi[i], col[i]);
            }
        }
    }
    const int kMaxCode = (1 << bits) - 1;
    for (int i = 0; i < kD; ++i) {
        t.s[i] = (hi[i] > lo[i]) ? ((hi[i] - lo[i]) / kMaxCode) : 1e-6f;
        t.z[i] = lo[i];
    }
    return t;
}

void quant_static(const float* tile, const StaticTable& t, int bits,
                  std::vector<float>& out) {
    const int kMaxCode = (1 << bits) - 1;
    std::vector<float> X(kD * kG);
    for (int j = 0; j < kG; ++j) {
        std::vector<float> col(kD);
        for (int i = 0; i < kD; ++i) col[i] = tile[i * kG + j];
        fwht(col.data(), kD);
        for (int i = 0; i < kD; ++i) X[i * kG + j] = col[i];
    }
    out.resize(kD * kG + 1);
    long long clipped = 0;
    for (int i = 0; i < kD; ++i)
        for (int j = 0; j < kG; ++j) {
            float qf = std::round((X[i * kG + j] - t.z[i]) / t.s[i]);
            if (qf < 0 || qf > kMaxCode) ++clipped;
            const int q = std::clamp((int)qf, 0, kMaxCode);
            out[i * kG + j] = q * t.s[i] + t.z[i];
        }
    out[kD * kG] = (float)clipped;
}

double snr_db(const std::vector<float>& ref, const std::vector<float>& x) {
    double sig = 0, noise = 0;
    const size_t n = kD * kG;
    for (size_t i = 0; i < n; ++i) {
        sig += double(ref[i]) * ref[i];
        const double e = ref[i] - x[i];
        noise += e * e;
    }
    if (noise <= 0) return 99.0;
    return 10.0 * std::log10(sig / noise);
}

struct Fid { double flips = 0, kl = 0, dlog_p50 = 0, dlog_p99 = 0; };

Fid fidelity(const std::vector<float>& ref, const std::vector<float>& var, double qnorm,
             std::mt19937_64& rng) {
    constexpr int NQ = 16;
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<double> flips, kls, dlog;
    std::vector<float> q(kD);
    for (int r = 0; r < NQ; ++r) {
        double n2 = 0;
        for (auto& x : q) { x = g(rng); n2 += double(x) * x; }
        const double s = qnorm / std::sqrt(n2);
        double lr[kG], lv[kG];
        double pr[kG], pv[kG];
        double mr = -1e30, mv = -1e30, zr = 0, zv = 0;
        int a_ref = 0;
        for (int j = 0; j < kG; ++j) {
            double sr = 0, sv = 0;
            for (int i = 0; i < kD; ++i) { sr += double(q[i]) * ref[i * kG + j]; sv += double(q[i]) * var[i * kG + j]; }
            lr[j] = sr; lv[j] = sv;
            if (sr > mr) { mr = sr; a_ref = j; }
            mv = std::max(mv, sv);
        }
        for (int j = 0; j < kG; ++j) { pr[j] = std::exp(lr[j] - mr); zr += pr[j]; pv[j] = std::exp(lv[j] - mv); zv += pv[j]; }
        int a_var = 0;
        for (int j = 0; j < kG; ++j) { pr[j] /= zr; pv[j] /= zv; if (lv[j] > lv[a_var]) a_var = j; }
        double kl = 0;
        for (int j = 0; j < kG; ++j)
            if (pr[j] > 1e-12) kl += pr[j] * std::log(pr[j] / std::max(pv[j], 1e-300));
        std::vector<int> idx(kG);
        for (int j = 0; j < kG; ++j) idx[j] = j;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return pr[a] > pr[b]; });
        for (int t = 0; t < 16; ++t) dlog.push_back(std::abs(lr[idx[t]] - lv[idx[t]]));
        kls.push_back(kl);
        flips.push_back(a_var == a_ref ? 0.0 : 1.0);
    }
    Fid f;
    for (auto v : flips) f.flips += v;
    for (auto v : kls) f.kl += v;
    f.flips /= flips.size(); f.kl /= kls.size();
    std::sort(dlog.begin(), dlog.end());
    f.dlog_p50 = dlog[dlog.size() / 2];
    f.dlog_p99 = dlog[(dlog.size() * 99) / 100];
    return f;
}

}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s DUMP_DIR [kcalib=3]\n", argv[0]); return 2; }
    int kcalib = argc > 2 ? std::atoi(argv[2]) : 3;
    const int iters = getenv("KSINKHORN_ITERS") ? atoi(getenv("KSINKHORN_ITERS")) : 4;
    std::printf("kvscale_price: dir=%s kcalib=%d sinkhorn_iters=%d (served default 4)\n",
                argv[1], kcalib, iters);

    std::vector<Dump> dumps;
    std::vector<std::string> files;
    for (auto& p : std::filesystem::directory_iterator(argv[1]))
        if (p.path().filename().string().rfind("tile_", 0) == 0) files.push_back(p.path().string());
    std::sort(files.begin(), files.end());
    for (auto& f : files) {
        Dump d;
        if (load_dump(f, d)) dumps.push_back(std::move(d));
    }
    std::printf("loaded %zu dumps\n", dumps.size());
    if (dumps.empty()) return 2;

    std::map<std::pair<int, int>, std::vector<const Dump*>> groups;
    for (const auto& d : dumps)
        if (!d.is_mtp) groups[{d.layer, 0}].push_back(&d);

    long long tot_codes = 0, bad_codes = 0;
    double max_scol_rel = 0, max_srow_rel = 0;
    struct Agg { double snr_adapt = 0, snr_stat = 0, clip_stat = 0; long long n = 0;
                 Fid fa{}, fs{}; double srow_spread = 0; };
    std::map<std::pair<int, int>, Agg> per_layer;
    long long n_tiles = 0;

    for (auto& [key, list] : groups) {
        const int layer = key.first;
        for (int h = 0; h < list[0]->heads; ++h) {
            std::vector<const float*> calib;
            const int ncal = kcalib > 0 ? std::min(kcalib, (int)list.size()) : (int)list.size();
            for (int c = 0; c < ncal; ++c)
                calib.push_back(list[c]->k_tile.data() + (std::size_t)h * kD * kG);
            if (kcalib > 0 && (int)list.size() <= kcalib) continue;
            StaticTable st = calib_static(calib, list[0]->kb);
            for (int t = 0; t < (int)list.size(); ++t) {
                const Dump& d = *list[t];
                const float* tile = &d.k_tile[(std::size_t)h * kD * kG];
                std::vector<std::uint8_t> mq; std::vector<float> ms, mz, mr;
                mirror_adaptive(tile, iters, d.kb, mq, ms, mz, mr);
                for (int i = 0; i < kD * kG; ++i) {
                    ++tot_codes;
                    if (mq[i] != d.kq[(size_t)h * kD * kG + i]) ++bad_codes;
                }
                for (int i = 0; i < kD; ++i) {
                    max_scol_rel = std::max(max_scol_rel,
                                            std::abs(ms[i] - d.s_col[h * kD + i]) / (std::abs(d.s_col[h * kD + i]) + 1e-30));
                    if (t == 0) max_srow_rel = std::max(max_srow_rel,
                                            std::abs(mr[i % kG] - d.s_row[h * kG + i % kG]) / (std::abs(d.s_row[h * kG + i % kG]) + 1e-30));
                }
                std::vector<float> X(kD * kG);
                for (int j = 0; j < kG; ++j) {
                    std::vector<float> col(kD);
                    for (int i = 0; i < kD; ++i) col[i] = tile[i * kG + j];
                    fwht(col.data(), kD);
                    for (int i = 0; i < kD; ++i) X[i * kG + j] = col[i];
                }
                std::vector<float> adapt, stat;
                dequant_served(d, h, adapt);
                quant_static(tile, st, d.kb, stat);
                const double clip_frac = stat[kD * kG] / (kD * kG);
                const double s_a = snr_db(X, adapt), s_s = snr_db(X, stat);
                Agg& A = per_layer[{layer, h}];
                A.snr_adapt += s_a; A.snr_stat += s_s; A.clip_stat += clip_frac; ++A.n;
                std::mt19937_64 rng(0x9e3779b97f4a7c15ull ^ (std::uint64_t)layer * 1315423911u ^ h);
                for (double qn : {8.0, 16.0, 32.0}) {
                    Fid fa = fidelity(X, adapt, qn, rng);
                    Fid fs = fidelity(X, stat, qn, rng);
                    if (qn == 16.0) {
                        A.fa.flips += fa.flips; A.fa.kl += fa.kl;
                        A.fa.dlog_p50 = std::max(A.fa.dlog_p50, fa.dlog_p50);
                        A.fa.dlog_p99 = std::max(A.fa.dlog_p99, fa.dlog_p99);
                        A.fs.flips += fs.flips; A.fs.kl += fs.kl;
                        A.fs.dlog_p50 = std::max(A.fs.dlog_p50, fs.dlog_p50);
                        A.fs.dlog_p99 = std::max(A.fs.dlog_p99, fs.dlog_p99);
                    }
                }
                double smin = 1e30, smax = 0;
                for (int j = 0; j < kG; ++j) {
                    const double v = d.s_row[h * kG + j];
                    smin = std::min(smin, v); smax = std::max(smax, v);
                }
                A.srow_spread += (smax / smin);
                ++n_tiles;
            }
        }
    }


    if (argc > 3 && std::string(argv[3]) == "amort") {
        std::printf("\n== AMORTIZED-GROUP pricing (N=%d pages/table; <=0 means ALL=oracle static) ==\n", kcalib);
        std::map<std::pair<int, int>, const Dump*> bypage;
        for (const auto& d : dumps)
            if (!d.is_mtp) bypage[{d.layer, d.phys}] = &d;
        std::map<int, std::vector<const Dump*>> bylayer;
        for (auto& [k, d] : bypage) bylayer[k.first].push_back(d);
        for (auto& [l, v] : bylayer)
            std::sort(v.begin(), v.end(), [](const Dump* a, const Dump* b) { return a->phys < b->phys; });
        const int N = kcalib > 0 ? kcalib : 1 << 20;
        std::printf("%6s %4s %9s %9s %8s | %22s\n", "layer", "h", "SNR_N", "SNR_srv", "clip%", "static-N fid qn=16");
        double gs = 0, ga = 0, gc = 0, fs_fl = 0, fa_fl = 0, fs_kl = 0;
        long long rows = 0, ntiles = 0;
        for (auto& [layer, pages] : bylayer) {
            for (int h = 0; h < pages[0]->heads; ++h) {
                for (size_t g0 = 0; g0 < pages.size(); g0 += N) {
                    const size_t g1 = std::min(g0 + N, pages.size());
                    std::vector<const float*> grp;
                    for (size_t t = g0; t < g1; ++t)
                        grp.push_back(pages[t]->k_tile.data() + (size_t)h * kD * kG);
                    StaticTable st = calib_static(grp, pages[0]->kb);
                    double snr_a = 0, snr_s = 0, clip = 0, f_s = 0, f_a = 0, kl_s = 0, p99_s = 0;
                    long long n = 0;
                    for (size_t t = g0; t < g1; ++t) {
                        const Dump& d = *pages[t];
                        const float* tile = d.k_tile.data() + (size_t)h * kD * kG;
                        std::vector<float> X(kD * kG), col(kD);
                        for (int j = 0; j < kG; ++j) {
                            for (int i = 0; i < kD; ++i) col[i] = tile[i * kG + j];
                            fwht(col.data(), kD);
                            for (int i = 0; i < kD; ++i) X[i * kG + j] = col[i];
                        }
                        std::vector<float> adapt, stat;
                        dequant_served(d, h, adapt);
                        quant_static(tile, st, d.kb, stat);
                        snr_a += snr_db(X, adapt); snr_s += snr_db(X, stat);
                        clip += stat[kD * kG] / (kD * kG);
                        std::mt19937_64 rng(0x9e3779b97f4a7c15ull ^ (std::uint64_t)layer * 1315423911u ^ h);
                        Fid fa = fidelity(X, adapt, 16.0, rng);
                        Fid fs = fidelity(X, stat, 16.0, rng);
                        f_s += fs.flips; f_a += fa.flips; kl_s += fs.kl; p99_s += fs.dlog_p99;
                        ++n; ++ntiles;
                    }
                    if (layer == 0 && h == 0 && g0 < (size_t)N * 2)
                        std::printf("%6d %4d %9.2f %9.2f %8.3f | flip %.3f kl %.2e p99 %.2f (grp %zu-%zu)\n",
                                    layer, h, snr_s / n, snr_a / n, 100.0 * clip / n, f_s / n, kl_s / n,
                                    p99_s / n, g0, g1 - 1);
                    gs += snr_s / n; ga += snr_a / n; gc += 100.0 * clip / n;
                    fs_fl += f_s / n; fa_fl += f_a / n; fs_kl += kl_s / n;
                    ++rows;
                }
            }
        }
        std::printf("\nAMORT MEAN over %lld groups, %lld tiles (N=%d):\n", rows, ntiles, kcalib);
        std::printf("  SNR: group-static %.2f dB  served %.2f dB (delta %+.2f dB)  clip %.3f%%\n",
                    gs / rows, ga / rows, gs / rows - ga / rows, gc / rows);
        std::printf("  FID@qn16: top1-flip group-static %.3f  served-adaptive %.3f (excess %+.3f)  KL %.3e\n",
                    fs_fl / rows, fa_fl / rows, (fs_fl - fa_fl) / rows, fs_kl / rows);
        std::printf("  fold amortization: A-side fold+quant runs once per %d tiles instead of per tile\n", kcalib > 0 ? kcalib : 999);
        return 0;
    }

    std::printf("\n== GATE 0: host mirror vs served codes (real activations) ==\n");
    std::printf("code mismatches: %lld / %lld (%.4f%%)  max s_col rel err %.3e  max s_row rel err %.3e\n",
                bad_codes, tot_codes, 100.0 * bad_codes / (tot_codes ? tot_codes : 1), max_scol_rel, max_srow_rel);

    std::printf("\n== K-side pricing: served adaptive-K4 vs STATIC-K4 (per-(layer,head,channel) calib %d) ==\n", kcalib);
    std::printf("%6s %4s %9s %9s %8s | %22s | %22s | %9s\n", "layer", "h", "SNR_adapt", "SNR_stat", "clip%", "adapt fid qn=16", "static fid qn=16", "srow spr");
    double ga = 0, gs = 0, gc = 0, fa_fl = 0, fs_fl = 0, fa_kl = 0, fs_kl = 0, spr = 0;
    long long rows = 0;
    for (auto& [key, A] : per_layer) {
        if (!A.n) continue;
        const double na = A.fa.flips / A.n, ns = A.fs.flips / A.n;
        std::printf("%6d %4d %9.2f %9.2f %8.3f | flip %.3f kl %.2e p99 %.2f | flip %.3f kl %.2e p99 %.2f | %7.2f\n",
                    key.first, key.second, A.snr_adapt / A.n, A.snr_stat / A.n, 100.0 * A.clip_stat / A.n,
                    na, A.fa.kl / A.n, A.fa.dlog_p99, ns, A.fs.kl / A.n, A.fs.dlog_p99, A.srow_spread / A.n);
        ga += A.snr_adapt / A.n; gs += A.snr_stat / A.n; gc += 100.0 * A.clip_stat / A.n;
        fa_fl += na; fs_fl += ns; fa_kl += A.fa.kl / A.n; fs_kl += A.fs.kl / A.n;
        spr += A.srow_spread / A.n;
        ++rows;
    }
    if (rows) {
        std::printf("\nMEAN over %lld (layer,head) rows, %lld tiles:\n", rows, n_tiles);
        std::printf("  SNR: adaptive %.2f dB  static %.2f dB  (delta %+.2f dB)  static clip %.3f%%\n",
                    ga / rows, gs / rows, gs / rows - ga / rows, gc / rows);
        std::printf("  FID@qn16: top1-flip adaptive %.3f  static %.3f (excess %+.3f)   KL adaptive %.3e static %.3e\n",
                    fa_fl / rows, fs_fl / rows, (fs_fl - fa_fl) / rows, fa_kl / rows, fs_kl / rows);
        std::printf("  served per-token scale spread mean %.2f (static law sets this to 1)\n", spr / rows);
    }
    return 0;
}
