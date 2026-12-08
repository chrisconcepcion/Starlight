#include "kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace k = starlight::flash_next::k;

constexpr int H = 24, KV = 2, HD = 256, G = 12;
constexpr int MAXN = 122880 + 16;

#define CK(x)                                                                                                                    \
    do {                                                                                                                         \
        cudaError_t e_ = (x);                                                                                                    \
        if (e_ != cudaSuccess) {                                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                       \
            std::exit(3);                                                                                                        \
        }                                                                                                                        \
    } while (0)

static inline uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline float nrm(uint64_t id, uint64_t i) {
    const uint64_t a = mix(id * 0x100000001b3ULL + (i >> 1));
    const double u1 = ((a >> 32) + 1.0) / 4294967297.0, u2 = (double) (a & 0xffffffffULL) / 4294967296.0;
    const double r = std::sqrt(-2.0 * std::log(u1)), th = 6.283185307179586 * u2;
    return (float) ((i & 1) ? r * std::sin(th) : r * std::cos(th));
}

struct Patch {
    int kvh, pos, tok, head;
    float scale;
};
struct Case {
    std::string name;
    int T, n_max;
    std::vector<Patch> patches;
};

struct Data {
    std::vector<float> q, qg, hk, hv;
    std::vector<float> hk_deq, hv_deq;
    std::vector<uint8_t> hk_q, hv_q;
    std::vector<uint16_t> hk_s, hv_s;
    float *dq = nullptr, *dqg = nullptr, *dk = nullptr, *dv = nullptr, *dod = nullptr, *dos = nullptr, *dws = nullptr;
    void *dkq = nullptr, *dvq = nullptr, *dks = nullptr, *dvs = nullptr;
    const float* Kref = nullptr;
    const float* Vref = nullptr;
    int dtype = 0;
    bool q_scale_fault = false;
};

static void host_quant_row(const float* x, int dtype, uint8_t* data, uint16_t* sc, float* deq, bool scale_fault) {
    if (dtype == k::kKvF16) {
        for (int i = 0; i < HD; ++i) {
            const __half h = __float2half(x[i]);
            std::memcpy(data + 2 * i, &h, 2);
            deq[i] = __half2float(h);
        }
        return;
    }
    const int qmax = dtype == k::kKvQ8 ? 127 : 7;
    float dds[8];
    for (int b = 0; b < 8; ++b) {
        float amax = 0.f;
        for (int e = 0; e < 32; ++e) amax = std::max(amax, std::fabs(x[32 * b + e]));
        const __half dh = __float2half(amax / (float) qmax);
        std::memcpy(&sc[b], &dh, 2);
        dds[b] = __half2float(dh);
    }
    if (dtype == k::kKvQ4) std::memset(data, 0, HD / 2);
    for (int b = 0; b < 8; ++b)
        for (int e = 0; e < 32; ++e) {
            const int i = 32 * b + e;
            int q = dds[b] > 0.f ? (int) std::nearbyintf(x[i] / dds[b]) : 0;
            q = std::max(-qmax, std::min(qmax, q));
            deq[i] = (float) q * (scale_fault ? dds[(b + 1) & 7] : dds[b]);
            if (dtype == k::kKvQ8) data[i] = (uint8_t)(int8_t) q;
            else if ((i & 1) == 0) data[i >> 1] = (uint8_t)(q + 8);
            else data[i >> 1] |= (uint8_t)((q + 8) << 4);
        }
}

static double ref_row(const Data& D, int t, int h, int n, bool kv_map_fault, bool no_scale, std::vector<double>& out) {
    const int kvh = kv_map_fault ? (h % KV) : (h / G);
    const float* qh = &D.q[((size_t) t * H + h) * HD];
    const float* Kb = D.Kref + (size_t) kvh * MAXN * HD;
    const float* Vb = D.Vref + (size_t) kvh * MAXN * HD;
    std::vector<double> s((size_t) n);
    double mx = -1e300;
    for (int j = 0; j < n; ++j) {
        double a = 0;
        for (int d = 0; d < HD; ++d) a += (double) qh[d] * (double) Kb[(size_t) j * HD + d];
        a *= no_scale ? 1.0 : 0.0625;
        s[(size_t) j] = a;
        mx = std::max(mx, a);
    }
    double den = 0;
    for (int j = 0; j < n; ++j) {
        s[(size_t) j] = std::exp(s[(size_t) j] - mx);
        den += s[(size_t) j];
    }
    out.assign(HD, 0.0);
    for (int j = 0; j < n; ++j) {
        const double p = s[(size_t) j];
        const float* vr = Vb + (size_t) j * HD;
        for (int d = 0; d < HD; ++d) out[(size_t) d] += p * (double) vr[d];
    }
    const float* gate = &D.qg[((size_t) t * H + h) * 2 * HD + HD];
    for (int d = 0; d < HD; ++d) out[(size_t) d] = out[(size_t) d] / den * (1.0 / (1.0 + std::exp(-(double) gate[d])));
    return den;
}

static double rel_err(const float* got, const std::vector<double>& ref) {
    double mx = 0, e = 0;
    for (int d = 0; d < HD; ++d) {
        mx = std::max(mx, std::fabs(ref[(size_t) d]));
        e = std::max(e, std::fabs((double) got[d] - ref[(size_t) d]));
    }
    return e / std::max(mx, 1e-30);
}

static double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    bool bench = false;
    std::string fal, kvd = "f32";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) bench = true;
        else if (!std::strcmp(argv[i], "--falsify") && i + 1 < argc) fal = argv[++i];
        else if (!std::strcmp(argv[i], "--kv-dtype") && i + 1 < argc) kvd = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--bench] [--kv-dtype f32|f16|q8|q4] [--falsify kv_map|drop_tail|no_scale|q_scale|q_bytes]\n", argv[0]);
            return 2;
        }
    }
    const int dtype = kvd == "f32" ? k::kKvF32 : kvd == "f16" ? k::kKvF16 : kvd == "q8" ? k::kKvQ8 : kvd == "q4" ? k::kKvQ4 : -1;
    if (dtype < 0) {
        std::fprintf(stderr, "unknown --kv-dtype %s (f32|f16|q8|q4)\n", kvd.c_str());
        return 2;
    }
    if (!fal.empty() && fal != "kv_map" && fal != "drop_tail" && fal != "no_scale" && fal != "q_scale" && fal != "q_bytes") {
        std::fprintf(stderr, "unknown falsifier %s\n", fal.c_str());
        return 2;
    }
    if (fal == "q_scale" && dtype != k::kKvQ8 && dtype != k::kKvQ4) {
        std::fprintf(stderr, "--falsify q_scale needs --kv-dtype q8 or q4 (the formats with block scales)\n");
        return 2;
    }
    if (fal == "q_bytes" && dtype == k::kKvF32) {
        std::fprintf(stderr, "--falsify q_bytes needs --kv-dtype f16, q8 or q4 (the f32 cache is not re-encoded: there are no stored bytes to compare)\n");
        return 2;
    }
    const bool f_kv = fal == "kv_map", f_tail = fal == "drop_tail", f_scale = fal == "no_scale", f_qscale = fal == "q_scale", f_qbytes = fal == "q_bytes";
    const bool quantised = dtype != k::kKvF32;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s %s  max_ctx(cache stride) %d  H %d KV %d hd %d  split cap %d  kv_dtype %s  falsifier %s\n", prop.name, prop.gcnArchName, MAXN, H, KV, HD,
                k::qsa_split_cap(MAXN), kvd.c_str(), fal.empty() ? "none" : fal.c_str());

    Data D;
    D.q.resize((size_t) 8 * H * HD);
    D.qg.resize((size_t) 8 * H * 2 * HD);
    for (size_t i = 0; i < D.q.size(); ++i) D.q[i] = nrm(1, i);
    for (size_t i = 0; i < D.qg.size(); ++i) D.qg[i] = nrm(2, i);
    D.hk.resize((size_t) KV * MAXN * HD);
    D.hv.resize((size_t) KV * MAXN * HD);
    for (size_t i = 0; i < D.hk.size(); ++i) D.hk[i] = nrm(3, i);
    for (size_t i = 0; i < D.hv.size(); ++i) D.hv[i] = nrm(4, i);
    CK(cudaMalloc(&D.dq, D.q.size() * 4));
    CK(cudaMalloc(&D.dqg, D.qg.size() * 4));
    CK(cudaMalloc(&D.dk, D.hk.size() * 4));
    CK(cudaMalloc(&D.dv, D.hv.size() * 4));
    CK(cudaMalloc(&D.dod, (size_t) 8 * H * HD * 4));
    CK(cudaMalloc(&D.dos, (size_t) 8 * H * HD * 4));
    CK(cudaMalloc(&D.dws, k::qsa_split_ws_bytes(H, HD, MAXN)));
    CK(cudaMemcpy(D.dq, D.q.data(), D.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.dqg, D.qg.data(), D.qg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.dk, D.hk.data(), D.hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.dv, D.hv.data(), D.hv.size() * 4, cudaMemcpyHostToDevice));
    D.dtype = dtype;
    D.q_scale_fault = f_qscale;
    D.Kref = D.hk.data();
    D.Vref = D.hv.data();
    const size_t RB = k::kv_row_bytes(dtype, HD), SB = k::kv_scale_row_bytes(dtype, HD);
    const size_t ROWS = (size_t) KV * MAXN;
    float* drow = nullptr;
    int quant_bad = 0;
    if (quantised) {
        CK(cudaMalloc(&D.dkq, ROWS * RB));
        CK(cudaMalloc(&D.dvq, ROWS * RB));
        if (SB) {
            CK(cudaMalloc(&D.dks, ROWS * SB));
            CK(cudaMalloc(&D.dvs, ROWS * SB));
        }
        CK(cudaMalloc(&drow, HD * 4));
        k::kv_quantize_rows(D.dk, D.dkq, D.dks, (int) ROWS, dtype, nullptr);
        k::kv_quantize_rows(D.dv, D.dvq, D.dvs, (int) ROWS, dtype, nullptr);
        CK(cudaDeviceSynchronize());
        D.hk_deq.resize(D.hk.size());
        D.hv_deq.resize(D.hv.size());
        D.hk_q.resize(ROWS * RB);
        D.hv_q.resize(ROWS * RB);
        D.hk_s.resize(ROWS * 8);
        D.hv_s.resize(ROWS * 8);
        for (size_t r = 0; r < ROWS; ++r) {
            host_quant_row(&D.hk[r * HD], dtype, &D.hk_q[r * RB], &D.hk_s[r * 8], &D.hk_deq[r * HD], f_qscale);
            host_quant_row(&D.hv[r * HD], dtype, &D.hv_q[r * RB], &D.hv_s[r * 8], &D.hv_deq[r * HD], f_qscale);
        }
        D.Kref = D.hk_deq.data();
        D.Vref = D.hv_deq.data();
        if (f_qbytes) D.hv_q[(ROWS - 1) * RB] ^= 1;
        std::vector<uint8_t> gq(ROWS * RB);
        std::vector<uint16_t> gs(ROWS * 8);
        size_t mism = 0, first = (size_t) -1;
        for (int plane = 0; plane < 2; ++plane) {
            CK(cudaMemcpy(gq.data(), plane ? D.dvq : D.dkq, gq.size(), cudaMemcpyDeviceToHost));
            const std::vector<uint8_t>& hq = plane ? D.hv_q : D.hk_q;
            for (size_t r = 0; r < ROWS; ++r)
                if (std::memcmp(&gq[r * RB], &hq[r * RB], RB) != 0) {
                    ++mism;
                    if (first == (size_t) -1) first = r;
                }
            if (SB) {
                CK(cudaMemcpy(gs.data(), plane ? D.dvs : D.dks, gs.size() * 2, cudaMemcpyDeviceToHost));
                const std::vector<uint16_t>& hs = plane ? D.hv_s : D.hk_s;
                for (size_t r = 0; r < ROWS; ++r)
                    if (std::memcmp(&gs[r * 8], &hs[r * 8], 16) != 0) {
                        ++mism;
                        if (first == (size_t) -1) first = r;
                    }
            }
        }
        quant_bad = mism ? 1 : 0;
        std::printf("QUANT kv_dtype=%s rows=%zu row_bytes=%zu scale_row_bytes=%zu mismatched_rows=%zu first_bad_row=%lld bytes_equal=%d\n", kvd.c_str(), ROWS * 2, RB, SB, mism,
                    mism ? (long long) first : -1LL, mism ? 0 : 1);
        std::fflush(stdout);
    }
    auto sync_k_row = [&](int kvh, int pos) {
        const size_t r = (size_t) kvh * MAXN + pos;
        CK(cudaMemcpy(D.dk + r * HD, &D.hk[r * HD], HD * 4, cudaMemcpyHostToDevice));
        if (!quantised) return;
        host_quant_row(&D.hk[r * HD], dtype, &D.hk_q[r * RB], &D.hk_s[r * 8], &D.hk_deq[r * HD], f_qscale);
        CK(cudaMemcpy(drow, &D.hk[r * HD], HD * 4, cudaMemcpyHostToDevice));
        k::kv_quantize_rows(drow, (char*) D.dkq + r * RB, SB ? (char*) D.dks + r * SB : nullptr, 1, dtype, nullptr);
        CK(cudaDeviceSynchronize());
    };

    std::vector<Case> cases;
    for (int n : {1, 2, 3, 31, 32, 33, 96, 127, 128, 129, 191, 192, 255, 256, 257, 1000, 4096, 10000, 16120, 20000, 50000, 98304, 122880})
        cases.push_back({"decode_n" + std::to_string(n), 1, n, {}});
    for (int n : {8, 9, 40, 129, 1030, 10000, 16120, 40000, 122880}) cases.push_back({"tile8_n" + std::to_string(n), 8, n, {}});
    cases.push_back({"tile3_n257", 3, 257, {}});
    cases.push_back({"tile5_n10000", 5, 10000, {}});
    cases.push_back({"spike_last_decode_n10000", 1, 10000, {{0, 9999, 0, 3, 2.f}}});
    cases.push_back({"spike_first_decode_n10000", 1, 10000, {{0, 0, 0, 3, 2.f}}});
    cases.push_back({"spike_last_decode_n20000", 1, 20000, {{0, 19999, 0, 3, 2.f}}});
    cases.push_back({"spike_tail_tile8_n10000", 8, 10000, {{1, 9999, 7, 15, 2.f}}});

    const double TOL_REF = 3.0e-6, TOL_DENSE = 2.0e-5;
    int n_pass = 0, n_fail = 0;
    for (const Case& c : cases) {
        for (const Patch& p : c.patches) {
            for (int d = 0; d < HD; ++d) D.hk[((size_t) p.kvh * MAXN + p.pos) * HD + d] = p.scale * D.q[((size_t) p.tok * H + p.head) * HD + d];
            sync_k_row(p.kvh, p.pos);
        }
        const int pos0 = c.n_max - c.T;
        const int chunk = k::qsa_split_chunk(c.n_max);
        const int nsplit = (c.n_max + chunk - 1) / chunk;
        const bool dense_ok = !quantised && c.n_max <= 16120;
        CK(cudaMemset(D.dos, 0xff, (size_t) 8 * H * HD * 4));
        CK(cudaMemset(D.dod, 0xff, (size_t) 8 * H * HD * 4));
        if (quantised) k::qsa_attn_split(D.dq, D.dqg, D.dkq, D.dvq, D.dks, D.dvs, dtype, D.dos, D.dws, c.T, pos0, H, KV, HD, MAXN, f_tail ? 1 : 0, nullptr);
        else k::qsa_attn_split(D.dq, D.dqg, D.dk, D.dv, nullptr, nullptr, k::kKvF32, D.dos, D.dws, c.T, pos0, H, KV, HD, MAXN, f_tail ? 1 : 0, nullptr);
        if (dense_ok) k::qsa_attn(D.dq, D.dqg, D.dk, D.dv, D.dod, c.T, pos0, H, KV, HD, MAXN, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> os((size_t) c.T * H * HD), od((size_t) c.T * H * HD);
        CK(cudaMemcpy(os.data(), D.dos, os.size() * 4, cudaMemcpyDeviceToHost));
        if (dense_ok) CK(cudaMemcpy(od.data(), D.dod, od.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<std::pair<int, int>> rows;
        for (int t : {0, c.T - 1})
            for (int h : {0, 3, 11, 12, 15, 23}) rows.push_back({t, h});
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        double e_split = 0, e_dense = 0, e_quant = 0;
        std::vector<double> ref;
        for (auto [t, h] : rows) {
            ref_row(D, t, h, pos0 + t + 1, f_kv, f_scale, ref);
            e_split = std::max(e_split, rel_err(&os[((size_t) t * H + h) * HD], ref));
            if (dense_ok) e_dense = std::max(e_dense, rel_err(&od[((size_t) t * H + h) * HD], ref));
        }
        if (quantised) {
            const float *k_keep = D.Kref, *v_keep = D.Vref;
            D.Kref = D.hk.data();
            D.Vref = D.hv.data();
            for (auto [t, h] : rows) {
                ref_row(D, t, h, pos0 + t + 1, f_kv, f_scale, ref);
                e_quant = std::max(e_quant, rel_err(&os[((size_t) t * H + h) * HD], ref));
            }
            D.Kref = k_keep;
            D.Vref = v_keep;
        }
        double e_sd = 0;
        if (dense_ok) {
            for (int t = 0; t < c.T; ++t)
                for (int h = 0; h < H; ++h) {
                    double mx = 0, e = 0;
                    for (int d = 0; d < HD; ++d) {
                        const double a = od[((size_t) t * H + h) * HD + d], b = os[((size_t) t * H + h) * HD + d];
                        mx = std::max(mx, std::fabs(a));
                        e = std::max(e, std::fabs(a - b));
                    }
                    e_sd = std::max(e_sd, e / std::max(mx, 1e-30));
                }
        }
        const bool finite = std::all_of(os.begin(), os.end(), [](float v) { return std::isfinite(v); });
        const bool ok = finite && e_split <= TOL_REF && (!dense_ok || e_sd <= TOL_DENSE) && !quant_bad;
        (ok ? n_pass : n_fail)++;
        char sd_s[32], sr_s[32], dr_s[32];
        std::snprintf(sr_s, sizeof sr_s, "%.3e", e_split);
        std::snprintf(dr_s, sizeof dr_s, dense_ok ? "%.3e" : "NA", e_dense);
        std::snprintf(sd_s, sizeof sd_s, dense_ok ? "%.3e" : "NA", e_sd);
        std::printf("CASE %s T=%d n_max=%d chunk=%d nsplit=%d rows=%zu split_vs_ref=%s dense_vs_ref=%s split_vs_dense=%s finite=%d verdict=%s\n", c.name.c_str(), c.T, c.n_max,
                    chunk, nsplit, rows.size(), sr_s, dr_s, sd_s, finite ? 1 : 0, ok ? "PASS" : "FAIL");
        if (quantised) std::printf("QCASE %s quant_vs_f32=%.3e\n", c.name.c_str(), e_quant);
        std::fflush(stdout);
        for (const Patch& p : c.patches) {
            for (int d = 0; d < HD; ++d) D.hk[((size_t) p.kvh * MAXN + p.pos) * HD + d] = nrm(3, ((size_t) p.kvh * MAXN + p.pos) * HD + d);
            sync_k_row(p.kvh, p.pos);
        }
    }
    std::printf("SUMMARY cases=%zu pass=%d fail=%d falsifier=%s\n", cases.size(), n_pass, n_fail, fal.empty() ? "none" : fal.c_str());

    if (bench) {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        auto time_it = [&](auto&& launch) {
            for (int w = 0; w < 3; ++w) launch();
            CK(cudaDeviceSynchronize());
            std::vector<double> us;
            for (int r = 0; r < 15; ++r) {
                CK(cudaEventRecord(e0, nullptr));
                launch();
                CK(cudaEventRecord(e1, nullptr));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us.push_back(ms * 1000.0);
            }
            return median_us(us);
        };
        for (int T : {1, 8})
            for (int n : {64, 128, 256, 512, 750, 1000, 2000, 4096, 10000, 16120, 20000, 50000, 122880}) {
                if (n < T) continue;
                const int pos0 = n - T;
                const double us_s = time_it([&] {
                    if (quantised) k::qsa_attn_split(D.dq, D.dqg, D.dkq, D.dvq, D.dks, D.dvs, dtype, D.dos, D.dws, T, pos0, H, KV, HD, MAXN, 0, nullptr);
                    else k::qsa_attn_split(D.dq, D.dqg, D.dk, D.dv, nullptr, nullptr, k::kKvF32, D.dos, D.dws, T, pos0, H, KV, HD, MAXN, 0, nullptr);
                });
                double us_d = -1;
                if (!quantised && n <= 16120) us_d = time_it([&] { k::qsa_attn(D.dq, D.dqg, D.dk, D.dv, D.dod, T, pos0, H, KV, HD, MAXN, nullptr); });
                const double mb = 2.0 * KV * n * (double) (RB + SB) / 1e6;
                char dus[32];
                std::snprintf(dus, sizeof dus, us_d < 0 ? "NA" : "%.1f", us_d);
                std::printf("BENCH T=%d n=%d chunk=%d split_us=%.1f dense_us=%s unique_kv_MB=%.1f split_GBps_unique=%.0f\n", T, n, k::qsa_split_chunk(n), us_s, dus, mb,
                            mb / us_s * 1000.0);
            }
    }
    return n_fail == 0 ? 0 : 1;
}
