#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "hc_fp8.h"
#include "bench_flush.h"

namespace nf = starlight::flash_next;
#define CK(x)                                                                                               \
    do {                                                                                                    \
        hipError_t e_ = (x);                                                                                \
        if (e_ != hipSuccess) {                                                                             \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__);     \
            std::exit(2);                                                                                   \
        }                                                                                                   \
    } while (0)

static const int D = 2560, S = 4 * D, R = 320, kSets = 8, kMaxT = 8;
static const float kEps = 1e-6f;
static void* g_flush = nullptr;
static const std::size_t kFlushBytes = std::size_t(256) << 20;

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> static T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}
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

struct Set {
    std::uint8_t *qd, *sd, *qu, *su;
    std::uint16_t* wi;
    float* norm;
};

int main(int argc, char** argv) {
    int reps = 40;
    double floor_down = 0, floor_upq8 = 0, floor_up = 0;
    double floor_cm2 = 0, floor_cm4 = 0;
    int expect_d3 = -1;
    std::uint64_t golden = 0;
    bool have_golden = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--floor-down-us" && i + 1 < argc) floor_down = std::atof(argv[++i]);
        else if (a == "--floor-upq8-us" && i + 1 < argc) floor_upq8 = std::atof(argv[++i]);
        else if (a == "--floor-up-us" && i + 1 < argc) floor_up = std::atof(argv[++i]);
        else if (a == "--floor-cm2-us" && i + 1 < argc) floor_cm2 = std::atof(argv[++i]);
        else if (a == "--floor-cm4-us" && i + 1 < argc) floor_cm4 = std::atof(argv[++i]);
        else if (a == "--expect-default-down3" && i + 1 < argc) expect_d3 = std::atoi(argv[++i]);
        else if (a == "--golden" && i + 1 < argc) { golden = std::strtoull(argv[++i], nullptr, 16); have_golden = true; }
        else if (a[0] != '-') reps = std::atoi(a.c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    double t1_down = 0, t1_upq8 = 0, t1_up = 0;
    hipStream_t st;
    CK(hipStreamCreate(&st));
    CK(hipMalloc(&g_flush, kFlushBytes));
    bench_flush_init();
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) {
            c = std::uint8_t(rng() & 0xff);
            if ((c & 0x7f) == 0x7f) c &= 0xbf;
        }
        return v;
    };
    auto scales = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) c = std::uint8_t(112 + rng() % 24);
        return v;
    };
    std::vector<Set> sets(kSets);
    for (auto& s : sets) {
        s.qd = upload(codes(std::size_t(R) * S));
        s.sd = upload(scales(std::size_t(R) * S / 32));
        s.qu = upload(codes(std::size_t(S) * R));
        s.su = upload(scales(std::size_t(S) * R / 32));
        std::vector<std::uint16_t> wi(std::size_t(4) * S);
        for (auto& w : wi) w = std::uint16_t((std::uint32_t(0x3c00 + (rng() % 0x300)) | ((rng() & 1) << 15)));
        s.wi = upload(wi);
        std::vector<float> nm(S);
        for (auto& v : nm) v = 0.5f + std::abs(nd(rng));
        s.norm = upload(nm);
    }
    std::vector<float> x(std::size_t(kMaxT) * S);
    for (auto& v : x) v = nd(rng);
    float* dx = upload(x);
    float *dm[2], *di[2], *da[2], *dv[2];
    void* dq[2];
    for (int k = 0; k < 2; ++k) {
        dm[k] = dalloc<float>(std::size_t(kMaxT) * D);
        di[k] = dalloc<float>(std::size_t(kMaxT) * 4);
        da[k] = dalloc<float>(std::size_t(kMaxT) * R);
        dv[k] = dalloc<float>(std::size_t(kMaxT) * 4);
        dq[k] = dalloc<std::uint8_t>(std::size_t(kMaxT) * (D / 32) * 36);
    }
    const float alpha_d = 0.25f, alpha_i = 0.25f;

    bool ok = true;
    std::uint64_t bits_fnv = 1469598103934665603ull;
    std::uint64_t part_fnv[5] = {1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull};
    int part_idx = 0;
    auto fnv_bytes = [&](const void* dev, std::size_t n) {
        std::vector<std::uint8_t> h(n);
        CK(hipMemcpy(h.data(), dev, n, hipMemcpyDeviceToHost));
        for (std::uint8_t b : h) {
            bits_fnv = (bits_fnv ^ b) * 1099511628211ull;
            part_fnv[part_idx] = (part_fnv[part_idx] ^ b) * 1099511628211ull;
        }
    };
    struct Var { int par, rows, upv2, down2, uptm; };
    constexpr int kVars = 6;
    const Var vars[kVars] = {{0, 2, 0, 0, 0}, {1, 2, 0, 0, 0}, {0, 4, 0, 0, 0}, {1, 4, 0, 0, 0}, {0, 2, 1, 0, 0}, {1, 4, 1, 0, 0}};
    float *dm2[kVars], *di2[kVars], *da2[kVars], *dv2[kVars];
    void* dq2[kVars];
    for (int k = 0; k < kVars; ++k) {
        dm2[k] = dalloc<float>(std::size_t(kMaxT) * D);
        di2[k] = dalloc<float>(std::size_t(kMaxT) * 4);
        da2[k] = dalloc<float>(std::size_t(kMaxT) * R);
        dv2[k] = dalloc<float>(std::size_t(kMaxT) * 4);
        dq2[k] = dalloc<std::uint8_t>(std::size_t(kMaxT) * (D / 32) * 36);
    }
    for (int T = 1; T <= kMaxT; ++T)
        for (int with_q8 = 0; with_q8 < 2; ++with_q8)
            for (int with_inj = 0; with_inj < 2; ++with_inj) {
                const Set& s = sets[(T + with_q8 + with_inj) % kSets];
                for (int k = 0; k < kVars; ++k) {
                    CK(hipMemset(dm2[k], 0, std::size_t(kMaxT) * D * 4));
                    CK(hipMemset(di2[k], 0, std::size_t(kMaxT) * 16));
                    CK(hipMemset(da2[k], 0, std::size_t(kMaxT) * R * 4));
                    CK(hipMemset(dv2[k], 0, std::size_t(kMaxT) * 16));
                    CK(hipMemset(dq2[k], 0, std::size_t(kMaxT) * (D / 32) * 36));
                    nf::k::hc_fp8_set_par(vars[k].par);
                    nf::k::hc_fp8_set_rows(vars[k].rows);
                    nf::k::hc_fp8_set_upv2(vars[k].upv2);
                    if (!nf::k::hc_pre_fused_fp8(s.qd, s.sd, s.qu, s.su, with_inj ? s.wi : nullptr, s.norm, dx, dm2[k], with_inj ? di2[k] : nullptr, da2[k], dv2[k], T, D, R, kEps, alpha_d, alpha_i, st,
                                                 with_q8 ? dq2[k] : nullptr)) {
                        std::printf("refused T=%d\n", T);
                        return 1;
                    }
                }
                CK(hipStreamSynchronize(st));
                auto cmp = [&](void* a, void* b, std::size_t n) {
                    std::vector<std::uint8_t> ha(n), hb(n);
                    CK(hipMemcpy(ha.data(), a, n, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(hb.data(), b, n, hipMemcpyDeviceToHost));
                    return std::memcmp(ha.data(), hb.data(), n) == 0;
                };
                part_idx = 0; fnv_bytes(dm2[0], std::size_t(T) * D * 4);
                part_idx = 1; fnv_bytes(da2[0], std::size_t(T) * R * 4);
                part_idx = 2; fnv_bytes(dv2[0], std::size_t(T) * 16);
                if (with_inj) { part_idx = 3; fnv_bytes(di2[0], std::size_t(T) * 16); }
                if (with_q8) { part_idx = 4; fnv_bytes(dq2[0], std::size_t(T) * (D / 32) * 36); }
                for (int k = 1; k < kVars; ++k) {
                    const bool same = cmp(dm2[0], dm2[k], std::size_t(T) * D * 4) && cmp(da2[0], da2[k], std::size_t(T) * R * 4) && cmp(dv2[0], dv2[k], std::size_t(T) * 16) &&
                                      (!with_inj || cmp(di2[0], di2[k], std::size_t(T) * 16)) && (!with_q8 || cmp(dq2[0], dq2[k], std::size_t(T) * (D / 32) * 36));
                    if (!same) {
                        ok = false;
                        std::printf("  RED   T=%d q8=%d inj=%d: par=%d rows=%d upv2=%d down2=%d uptm=%d differs from par=0 rows=2 upv2=0\n", T, with_q8, with_inj, vars[k].par, vars[k].rows, vars[k].upv2, vars[k].down2, vars[k].uptm);
                    }
                }
            }
    std::printf("  %s  every launch shape (and the v2 up kernels) byte-identical to par=0 rows=2 upv2=0 for T = 1..8 (q8 and plain up, with and without the inject rows)\n", ok ? "GREEN" : "RED  ");
    std::printf("HC_FP8_BENCH_BITS fnv64=%016llx\n", static_cast<unsigned long long>(bits_fnv));
    std::printf("HC_FP8_BENCH_PARTS mixed=%016llx a=%016llx inv=%016llx inj=%016llx q8=%016llx\n", static_cast<unsigned long long>(part_fnv[0]), static_cast<unsigned long long>(part_fnv[1]),
                static_cast<unsigned long long>(part_fnv[2]), static_cast<unsigned long long>(part_fnv[3]), static_cast<unsigned long long>(part_fnv[4]));
    if (have_golden) {
        const bool g = bits_fnv == golden;
        std::printf("  %s  output bytes against the pinned digest: fnv64=%016llx, golden %016llx\n", g ? "GREEN" : "RED  ", static_cast<unsigned long long>(bits_fnv), static_cast<unsigned long long>(golden));
        if (!g) ok = false;
    }
    (void)expect_d3;

    std::printf("  cold timings, median of %d (us)          down: p0r2   p1r2   p0r4   p1r4 |  up_q8: old p0  old p1   v2   |  up: old p0  old p1   v2\n", reps);
    for (int T : {1, 2, 3, 4, 5, 8}) {
        double dn[4], uq[3], up[3];
        nf::k::hc_fp8_set_upv2(0);
        for (int k = 0; k < 4; ++k) {
            nf::k::hc_fp8_set_par(vars[k].par);
            nf::k::hc_fp8_set_rows(vars[k].rows);
            dn[k] = time_cold(st, reps, [&](int i) {
                const Set& s = sets[i % kSets];
                nf::k::hc_pre_fused_fp8(s.qd, s.sd, s.qu, s.su, s.wi, s.norm, dx, dm[0], di[0], da[0], dv[0], T, D, R, kEps, alpha_d, alpha_i, st, nullptr, 1);
            });
        }
        nf::k::hc_fp8_set_rows(2);
        constexpr int kUpVars = 3;
        for (int k = 0; k < kUpVars; ++k) {
            nf::k::hc_fp8_set_upv2(k >= 2 ? 1 : 0);
            nf::k::hc_fp8_set_par(k == 1 ? 1 : 0);
            uq[k] = time_cold(st, reps, [&](int i) {
                const Set& s = sets[i % kSets];
                nf::k::hc_pre_fused_fp8(s.qd, s.sd, s.qu, s.su, s.wi, s.norm, dx, dm[0], di[0], da[0], dv[0], T, D, R, kEps, alpha_d, alpha_i, st, dq[0], 2);
            });
            up[k] = time_cold(st, reps, [&](int i) {
                const Set& s = sets[i % kSets];
                nf::k::hc_pre_fused_fp8(s.qd, s.sd, s.qu, s.su, s.wi, s.norm, dx, dm[0], di[0], da[0], dv[0], T, D, R, kEps, alpha_d, alpha_i, st, nullptr, 2);
            });
        }
        std::printf("                                  T=%d      %8.1f %6.1f %6.1f %6.1f | %8.1f %6.1f %6.1f | %6.1f %6.1f %6.1f\n", T, dn[0], dn[1], dn[2], dn[3], uq[0], uq[1], uq[2], up[0], up[1], up[2]);
        if (T == 1) { t1_down = dn[0]; t1_upq8 = uq[2]; t1_up = up[2]; }
    }
    std::printf("HC_FP8_BENCH_T1 down_us=%.1f up_q8_us=%.1f up_us=%.1f\n", t1_down, t1_upq8, t1_up);
    bool floor_ok = true;
    auto chk = [&](const char* what, double v, double fl) {
        if (fl > 0 && !(v <= fl)) { std::printf("  RED    speed floor: %s %.1f us is over the floor %.1f us\n", what, v, fl); floor_ok = false; }
        else if (fl > 0) std::printf("  GREEN  speed floor: %s %.1f us <= %.1f us\n", what, v, fl);
    };
    chk("down (T=1, the engine's launch)", t1_down, floor_down);
    chk("up_q8 (T=1, the engine's launch)", t1_upq8, floor_upq8);
    chk("up (T=1, the engine's launch)", t1_up, floor_up);
    (void)floor_cm2; (void)floor_cm4;
    if (floor_down <= 0 && floor_upq8 <= 0 && floor_up <= 0) {
        const int kBig = 48, N = 96;
        std::vector<Set> big(kBig);
        for (auto& s : big) {
            s.qd = upload(codes(std::size_t(R) * S));
            s.sd = upload(scales(std::size_t(R) * S / 32));
            s.qu = upload(codes(std::size_t(S) * R));
            s.su = upload(scales(std::size_t(S) * R / 32));
            s.wi = sets[0].wi;
            s.norm = sets[0].norm;
        }
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        nf::k::hc_fp8_set_par(1);
        nf::k::hc_fp8_set_rows(2);
        nf::k::hc_fp8_set_upv2(1);
        std::printf("  chained (down + up_q8 per pair, %d pairs, median of 9 chains, us per pair)   rotating(48 sets)   few(8 sets)   one set\n", N);
        for (int T : {1, 2, 3, 4, 5, 8}) {
            double res[3];
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<double> v;
                for (int rep = 0; rep < 11; ++rep) {
                    bench_flush(st);
                    CK(hipEventRecord(e0, st));
                    for (int i = 0; i < N; ++i) {
                        const Set& s = mode == 0 ? big[i % kBig] : (mode == 1 ? sets[i % kSets] : big[0]);
                        nf::k::hc_pre_fused_fp8(s.qd, s.sd, s.qu, s.su, s.wi, s.norm, dx, dm[0], di[0], da[0], dv[0], T, D, R, kEps, alpha_d, alpha_i, st, nullptr, 1);
                        nf::k::hc_pre_fused_fp8(s.qd, s.sd, s.qu, s.su, s.wi, s.norm, dx, dm[0], di[0], da[0], dv[0], T, D, R, kEps, alpha_d, alpha_i, st, dq[0], 2);
                    }
                    CK(hipEventRecord(e1, st));
                    CK(hipEventSynchronize(e1));
                    float ms = 0;
                    CK(hipEventElapsedTime(&ms, e0, e1));
                    if (rep >= 2) v.push_back(double(ms) * 1000.0 / N);
                }
                std::sort(v.begin(), v.end());
                res[mode] = v[v.size() / 2];
            }
            std::printf("                                                                            T=%d  %8.1f %12.1f %10.1f\n", T, res[0], res[1], res[2]);
        }
    }
    std::printf("%s\n", ok && floor_ok ? "HC_FP8_BENCH PASS" : "HC_FP8_BENCH FAIL");
    if (!ok) return 1;
    return floor_ok ? 0 : 3;
}
