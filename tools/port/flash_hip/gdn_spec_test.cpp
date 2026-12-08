#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dense_decode.h"
#include "kernels.h"

namespace nf = starlight::flash_next;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

static constexpr int kNk = 16, kNv = 32;
static constexpr std::size_t kS = std::size_t(kNv) * 128 * 128;
static constexpr std::size_t kC = std::size_t(2 * kNk + kNv) * 128;

static std::vector<float> fetch(const float* d, std::size_t n) {
    std::vector<float> h(n);
    CK(hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost));
    return h;
}
static bool same_bits(const std::vector<float>& a, const std::vector<float>& b, std::size_t* first = nullptr) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (first) *first = i;
            return false;
        }
    return true;
}

struct Window {
    std::vector<float> S0, qkv, g, beta;
    float *dS0 = nullptr, *dqkv = nullptr, *dg = nullptr, *dbeta = nullptr;
    int T = 0;
};

static Window make_window(std::mt19937& rng, int T) {
    Window w;
    w.T = T;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    w.S0.resize(kS);
    for (auto& v : w.S0) v = 0.3f * nd(rng);
    w.qkv.resize(kC * T);
    for (std::size_t r = 0; r < std::size_t(T); ++r)
        for (std::size_t i = 0; i < kC; ++i) w.qkv[r * kC + i] = nd(rng) * (i < std::size_t(2 * kNk) * 128 ? 0.09f : 1.f);
    w.g.resize(std::size_t(kNv) * T);
    for (auto& v : w.g) v = -2.0f * ud(rng);
    w.beta.resize(std::size_t(kNv) * T);
    for (auto& v : w.beta) v = ud(rng);
    w.dS0 = dalloc<float>(kS);
    w.dqkv = dalloc<float>(w.qkv.size());
    w.dg = dalloc<float>(w.g.size());
    w.dbeta = dalloc<float>(w.beta.size());
    CK(hipMemcpy(w.dS0, w.S0.data(), kS * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(w.dqkv, w.qkv.data(), w.qkv.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(w.dg, w.g.data(), w.g.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(w.dbeta, w.beta.data(), w.beta.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipDeviceSynchronize());
    return w;
}
static void free_window(Window& w) {
    CK(hipFree(w.dS0)); CK(hipFree(w.dqkv)); CK(hipFree(w.dg)); CK(hipFree(w.dbeta));
}

int main(int argc, char** argv) {
    int reps = 200;
    bool fault = false;
    for (int i = 1; i < argc; ++i) {
        if (i + 1 < argc && std::string(argv[i]) == "--reps") reps = std::atoi(argv[i + 1]);
        if (std::string(argv[i]) == "--fault") fault = true;
    }
    hipStream_t st;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    std::mt19937 rng(12345);
    int fails = 0;

    {
        float* dSa = dalloc<float>(kS);
        float* dSb = dalloc<float>(kS);
        float* doa = dalloc<float>(std::size_t(16) * kNv * 128);
        float* dob = dalloc<float>(std::size_t(16) * kNv * 128);
        std::size_t cells = 0, bad = 0;
        for (int T : {1, 2, 3, 4, 5, 8, 16}) {
            for (int modulo = 0; modulo < 2; ++modulo) {
                Window w = make_window(rng, T);
                CK(hipMemcpyAsync(dSa, w.dS0, kS * sizeof(float), hipMemcpyDeviceToDevice, st));
                CK(hipMemsetAsync(dSb, 0x7f, kS * sizeof(float), st));
                CK(hipMemsetAsync(doa, 0, std::size_t(16) * kNv * 128 * sizeof(float), st));
                CK(hipMemsetAsync(dob, 0, std::size_t(16) * kNv * 128 * sizeof(float), st));
                nf::k::gdn_step(dSa, w.dqkv, w.dg, w.dbeta, doa, T, kNk, kNv, modulo != 0, st);
                nf::k::gdn_step_io(w.dS0, dSb, w.dqkv, w.dg, w.dbeta, dob, T, kNk, kNv, modulo != 0, st);
                CK(hipStreamSynchronize(st));
                std::size_t at = 0;
                const bool s_ok = same_bits(fetch(dSa, kS), fetch(dSb, kS), &at);
                std::size_t at_o = 0;
                const auto oa = fetch(doa, std::size_t(T) * kNv * 128), ob = fetch(dob, std::size_t(T) * kNv * 128);
                const bool o_ok = same_bits(oa, ob, &at_o);
                const bool in_ok = same_bits(fetch(w.dS0, kS), w.S0);
                ++cells;
                if (!s_ok || !o_ok || !in_ok) {
                    ++bad;
                    std::printf("  io T=%d modulo=%d: state %s (first diff at %zu) out %s S_in %s\n", T, modulo, s_ok ? "same" : "DIFFERS", at, o_ok ? "same" : "DIFFERS", in_ok ? "untouched" : "CHANGED");
                    if (!o_ok) {
                        std::size_t nd = 0;
                        for (std::size_t i = 0; i < oa.size(); ++i) nd += std::memcmp(&oa[i], &ob[i], 4) != 0;
                        std::uint32_t ua, ub;
                        std::memcpy(&ua, &oa[at_o], 4);
                        std::memcpy(&ub, &ob[at_o], 4);
                        std::printf("     out: %zu of %zu words differ; first at %zu (row %zu head %zu col %zu): in-place %08x (%g) vs io %08x (%g)\n", nd, oa.size(), at_o, at_o / (kNv * 128), (at_o / 128) % kNv, at_o % 128, ua, oa[at_o], ub, ob[at_o]);
                        float* d2 = dalloc<float>(kS);
                        float* o2 = dalloc<float>(std::size_t(16) * kNv * 128);
                        CK(hipMemcpyAsync(d2, w.dS0, kS * sizeof(float), hipMemcpyDeviceToDevice, st));
                        CK(hipMemsetAsync(o2, 0, std::size_t(16) * kNv * 128 * sizeof(float), st));
                        nf::k::gdn_step(d2, w.dqkv, w.dg, w.dbeta, o2, T, kNk, kNv, modulo != 0, st);
                        CK(hipStreamSynchronize(st));
                        const auto o2h = fetch(o2, std::size_t(T) * kNv * 128);
                        std::printf("     in-place run twice: %s\n", same_bits(oa, o2h) ? "identical" : "DIFFERENT (production kernel is not self-deterministic here)");
                        CK(hipFree(d2)); CK(hipFree(o2));
                    }
                }
                free_window(w);
            }
        }
        std::printf("io     : %zu cells, %zu differ\n", cells, bad);
        if (bad) ++fails;
        CK(hipFree(dSa)); CK(hipFree(dSb)); CK(hipFree(doa)); CK(hipFree(dob));
    }

    {
        float* dAlt = dalloc<float>(kS);
        float* dRef = dalloc<float>(kS);
        float* dout = dalloc<float>(std::size_t(8) * kNv * 128);
        std::size_t cells = 0, bad = 0;
        for (int T : {2, 3, 4, 5}) {
            Window w = make_window(rng, T);
            nf::k::gdn_step_io(w.dS0, dAlt, w.dqkv, w.dg, w.dbeta, dout, T, kNk, kNv, true, st);
            for (int Tm = 1; Tm < T; ++Tm) {
                nf::k::gdn_step_io(w.dS0, dAlt, w.dqkv, w.dg, w.dbeta, dout, Tm, kNk, kNv, true, st);
                CK(hipMemcpyAsync(dRef, w.dS0, kS * sizeof(float), hipMemcpyDeviceToDevice, st));
                nf::k::gdn_step(dRef, w.dqkv, w.dg, w.dbeta, dout, Tm, kNk, kNv, true, st);
                CK(hipStreamSynchronize(st));
                ++cells;
                if (!same_bits(fetch(dAlt, kS), fetch(dRef, kS))) {
                    ++bad;
                    std::printf("  replay T=%d Tm=%d: state DIFFERS\n", T, Tm);
                }
                nf::k::gdn_step_io(w.dS0, dAlt, w.dqkv, w.dg, w.dbeta, dout, T, kNk, kNv, true, st);
            }
            free_window(w);
        }
        std::printf("replay : %zu cells, %zu differ\n", cells, bad);
        if (bad) ++fails;
        CK(hipFree(dAlt)); CK(hipFree(dRef)); CK(hipFree(dout));
    }

    {
        constexpr int kLay = 36;
        constexpr int kHist = 3;
        const int conv_c = 2 * kNk * 128 + kNv * 128;
        std::size_t cells = 0, bad = 0;
        for (int T = 1; T <= 4; ++T) {
            std::vector<Window> win;
            for (int l = 0; l < kLay; ++l) win.push_back(make_window(rng, 4));
            std::vector<float*> dA(kLay), dB(kLay), dout(kLay);
            std::vector<float*> snap(kLay), rows(kLay), hA(kLay), hB(kLay);
            std::vector<std::vector<float>> hsnap(kLay), hrows(kLay);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<unsigned long long> tS, tC;
            for (int l = 0; l < kLay; ++l) {
                dA[l] = dalloc<float>(kS);
                dB[l] = dalloc<float>(kS);
                dout[l] = dalloc<float>(std::size_t(T) * kNv * 128);
                CK(hipMemset(dA[l], 0x7f, kS * sizeof(float)));
                CK(hipMemset(dB[l], 0x7f, kS * sizeof(float)));
                tS.insert(tS.end(), {reinterpret_cast<unsigned long long>(win[l].dS0), reinterpret_cast<unsigned long long>(dB[l]), reinterpret_cast<unsigned long long>(win[l].dqkv),
                                     reinterpret_cast<unsigned long long>(win[l].dg), reinterpret_cast<unsigned long long>(win[l].dbeta)});
                hsnap[l].resize(std::size_t(conv_c) * kHist);
                hrows[l].resize(std::size_t(4) * conv_c);
                for (auto& v : hsnap[l]) v = nd(rng);
                for (auto& v : hrows[l]) v = nd(rng);
                snap[l] = dalloc<float>(hsnap[l].size());
                rows[l] = dalloc<float>(hrows[l].size());
                hA[l] = dalloc<float>(hsnap[l].size());
                hB[l] = dalloc<float>(hsnap[l].size());
                CK(hipMemcpy(snap[l], hsnap[l].data(), hsnap[l].size() * sizeof(float), hipMemcpyHostToDevice));
                CK(hipMemcpy(rows[l], hrows[l].data(), hrows[l].size() * sizeof(float), hipMemcpyHostToDevice));
                CK(hipMemset(hA[l], 0x7f, hsnap[l].size() * sizeof(float)));
                CK(hipMemset(hB[l], 0x7f, hsnap[l].size() * sizeof(float)));
                tC.insert(tC.end(), {reinterpret_cast<unsigned long long>(snap[l]), reinterpret_cast<unsigned long long>(rows[l]), reinterpret_cast<unsigned long long>(hB[l])});
            }
            auto* dtS = dalloc<unsigned long long>(tS.size());
            auto* dtC = dalloc<unsigned long long>(tC.size());
            CK(hipMemcpy(dtS, tS.data(), tS.size() * sizeof(unsigned long long), hipMemcpyHostToDevice));
            CK(hipMemcpy(dtC, tC.data(), tC.size() * sizeof(unsigned long long), hipMemcpyHostToDevice));
            CK(hipDeviceSynchronize());
            for (int modulo = 0; modulo < 2; ++modulo) {
                for (int l = 0; l < kLay; ++l) {
                    nf::k::gdn_step_io(win[l].dS0, dA[l], win[l].dqkv, win[l].dg, win[l].dbeta, dout[l], T, kNk, kNv, modulo != 0, st);
                    nf::k::hist_replay(snap[l], rows[l], hA[l], T, conv_c, kHist, st);
                }
                nf::k::gdn_step_io_batch(dtS, fault ? kLay - 1 : kLay, T, kNk, kNv, modulo != 0, st);
                nf::k::hist_replay_batch(dtC, fault ? kLay - 1 : kLay, T, conv_c, kHist, st);
                CK(hipStreamSynchronize(st));
                for (int l = 0; l < kLay; ++l) {
                    ++cells;
                    std::size_t first = 0;
                    const bool okS = same_bits(fetch(dA[l], kS), fetch(dB[l], kS), &first);
                    const bool okH = same_bits(fetch(hA[l], hsnap[l].size()), fetch(hB[l], hsnap[l].size()));
                    if (!okS || !okH) {
                        ++bad;
                        if (bad <= 5) std::printf("  tbl FAIL: T=%d modulo=%d layer %d state %s (first diff %zu) conv-history %s\n", T, modulo, l, okS ? "same" : "DIFFERS", first, okH ? "same" : "DIFFERS");
                    }
                }
            }
            for (int l = 0; l < kLay; ++l) {
                free_window(win[l]);
                CK(hipFree(dA[l])); CK(hipFree(dB[l])); CK(hipFree(dout[l])); CK(hipFree(snap[l])); CK(hipFree(rows[l])); CK(hipFree(hA[l])); CK(hipFree(hB[l]));
            }
            CK(hipFree(dtS)); CK(hipFree(dtC));
        }
        std::printf("tbl    : %zu layer-cells (36 layers x T 1..4 x 2 pairings), %zu differ\n", cells, bad);
        if (bad) ++fails;
    }

    {
        const std::size_t sizes[] = {16, 4096, 98304, 491520, 65536, 98304, 16, 480 * 1024};
        const int n = int(sizeof(sizes) / sizeof(sizes[0]));
        std::vector<unsigned long long> tbl;
        std::vector<char*> src(n), dst(n);
        std::vector<std::vector<char>> host(n);
        std::size_t max_b = 0;
        for (int i = 0; i < n; ++i) {
            CK(hipMalloc(&src[i], sizes[i]));
            CK(hipMalloc(&dst[i], sizes[i]));
            host[i].resize(sizes[i]);
            for (std::size_t j = 0; j < sizes[i]; ++j) host[i][j] = char(rng() & 0xff);
            CK(hipMemcpy(src[i], host[i].data(), sizes[i], hipMemcpyHostToDevice));
            CK(hipMemset(dst[i], 0xab, sizes[i]));
            tbl.push_back(reinterpret_cast<unsigned long long>(dst[i]));
            tbl.push_back(reinterpret_cast<unsigned long long>(src[i]));
            tbl.push_back(sizes[i]);
            max_b = std::max(max_b, sizes[i]);
        }
        auto* dt = dalloc<unsigned long long>(tbl.size());
        CK(hipMemcpy(dt, tbl.data(), tbl.size() * sizeof(unsigned long long), hipMemcpyHostToDevice));
        CK(hipDeviceSynchronize());
        nf::k::copy_batch(dt, n, max_b, st);
        CK(hipStreamSynchronize(st));
        std::size_t bad = 0;
        for (int i = 0; i < n; ++i) {
            std::vector<char> back(sizes[i]);
            CK(hipMemcpy(back.data(), dst[i], sizes[i], hipMemcpyDeviceToHost));
            if (std::memcmp(back.data(), host[i].data(), sizes[i]) != 0) {
                ++bad;
                std::printf("  batch entry %d (%zu B) DIFFERS\n", i, sizes[i]);
            }
        }
        std::printf("batch  : %d entries, %zu differ\n", n, bad);
        if (bad) ++fails;
        for (int i = 0; i < n; ++i) { CK(hipFree(src[i])); CK(hipFree(dst[i])); }
        CK(hipFree(dt));
    }

    {
        constexpr int kLayers = 36, kPle = 4;
        const std::size_t conv_b = 98304, ple_b = 491520;
        std::vector<float*> S(kLayers), Ssnap(kLayers);
        std::vector<char*> conv(kLayers), conv_snap(kLayers), ple(kPle), ple_snap(kPle);
        for (int i = 0; i < kLayers; ++i) {
            S[i] = dalloc<float>(kS);
            Ssnap[i] = dalloc<float>(kS);
            CK(hipMalloc(&conv[i], conv_b));
            CK(hipMalloc(&conv_snap[i], conv_b));
            CK(hipMemset(S[i], 1, kS * sizeof(float)));
            CK(hipMemset(conv[i], 2, conv_b));
        }
        for (int i = 0; i < kPle; ++i) {
            CK(hipMalloc(&ple[i], ple_b));
            CK(hipMalloc(&ple_snap[i], ple_b));
            CK(hipMemset(ple[i], 3, ple_b));
        }
        std::vector<unsigned long long> tbl;
        for (int i = 0; i < kLayers; ++i) { tbl.push_back(reinterpret_cast<unsigned long long>(conv_snap[i])); tbl.push_back(reinterpret_cast<unsigned long long>(conv[i])); tbl.push_back(conv_b); }
        for (int i = 0; i < kPle; ++i) { tbl.push_back(reinterpret_cast<unsigned long long>(ple_snap[i])); tbl.push_back(reinterpret_cast<unsigned long long>(ple[i])); tbl.push_back(ple_b); }
        auto* dt = dalloc<unsigned long long>(tbl.size());
        CK(hipMemcpy(dt, tbl.data(), tbl.size() * sizeof(unsigned long long), hipMemcpyHostToDevice));
        CK(hipDeviceSynchronize());
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        auto run = [&](auto&& fn) {
            std::vector<float> ms;
            for (int r = 0; r < reps + 5; ++r) {
                CK(hipEventRecord(e0, st));
                fn();
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float m = 0;
                CK(hipEventElapsedTime(&m, e0, e1));
                if (r >= 5) ms.push_back(m * 1000.f);
            }
            std::sort(ms.begin(), ms.end());
            return ms[ms.size() / 2];
        };
        const double old_us = run([&] {
            for (int i = 0; i < kLayers; ++i) {
                CK(hipMemcpyAsync(Ssnap[i], S[i], kS * sizeof(float), hipMemcpyDeviceToDevice, st));
                CK(hipMemcpyAsync(conv_snap[i], conv[i], conv_b, hipMemcpyDeviceToDevice, st));
            }
            for (int i = 0; i < kPle; ++i) CK(hipMemcpyAsync(ple_snap[i], ple[i], ple_b, hipMemcpyDeviceToDevice, st));
        });
        const double conv_old_us = run([&] {
            for (int i = 0; i < kLayers; ++i) CK(hipMemcpyAsync(conv_snap[i], conv[i], conv_b, hipMemcpyDeviceToDevice, st));
            for (int i = 0; i < kPle; ++i) CK(hipMemcpyAsync(ple_snap[i], ple[i], ple_b, hipMemcpyDeviceToDevice, st));
        });
        const double new_us = run([&] { nf::k::copy_batch(dt, kLayers + kPle, ple_b, st); });
        std::printf("snapshot of one window: old (76 copies: 36 x 2 MiB S + 36 conv + 4 PLE) %.1f us | conv + PLE only, 40 copies %.1f us | one copy_batch launch (conv + PLE) %.1f us\n", old_us, conv_old_us, new_us);

        Window w = make_window(rng, 4);
        float* dSa = dalloc<float>(kS);
        float* dSb = dalloc<float>(kS);
        float* dout = dalloc<float>(std::size_t(8) * kNv * 128);
        CK(hipMemcpy(dSa, w.dS0, kS * sizeof(float), hipMemcpyDeviceToDevice));
        CK(hipDeviceSynchronize());
        const double inpl = run([&] { for (int i = 0; i < 36; ++i) nf::k::gdn_step(dSa, w.dqkv, w.dg, w.dbeta, dout, 4, kNk, kNv, true, st); });
        const double io = run([&] { for (int i = 0; i < 36; ++i) nf::k::gdn_step_io(w.dS0, dSb, w.dqkv, w.dg, w.dbeta, dout, 4, kNk, kNv, true, st); });
        std::printf("36 x gdn_step T=4: in place %.1f us | gdn_step_io %.1f us\n", inpl, io);

        std::vector<unsigned long long> tt, tcv;
        const int conv_c2 = 2 * kNk * 128 + kNv * 128;
        float* hbuf = dalloc<float>(std::size_t(conv_c2) * 4 * 2);
        for (int i = 0; i < kLayers; ++i) {
            tt.insert(tt.end(), {reinterpret_cast<unsigned long long>(S[i]), reinterpret_cast<unsigned long long>(Ssnap[i]), reinterpret_cast<unsigned long long>(w.dqkv),
                                 reinterpret_cast<unsigned long long>(w.dg), reinterpret_cast<unsigned long long>(w.dbeta)});
            tcv.insert(tcv.end(), {reinterpret_cast<unsigned long long>(hbuf), reinterpret_cast<unsigned long long>(hbuf + std::size_t(conv_c2) * 4), reinterpret_cast<unsigned long long>(hbuf)});
        }
        auto* dtt = dalloc<unsigned long long>(tt.size());
        auto* dtcv = dalloc<unsigned long long>(tcv.size());
        CK(hipMemcpy(dtt, tt.data(), tt.size() * sizeof(unsigned long long), hipMemcpyHostToDevice));
        CK(hipMemcpy(dtcv, tcv.data(), tcv.size() * sizeof(unsigned long long), hipMemcpyHostToDevice));
        CK(hipDeviceSynchronize());
        for (int Tm = 1; Tm <= 3; ++Tm) {
            const double per = run([&] { for (int i = 0; i < kLayers; ++i) { nf::k::gdn_step_io(S[i], Ssnap[i], w.dqkv, w.dg, w.dbeta, dout, Tm, kNk, kNv, true, st); nf::k::hist_replay(hbuf, hbuf + std::size_t(conv_c2) * 4, hbuf, Tm, conv_c2, 3, st); } });
            const double bat = run([&] { nf::k::gdn_step_io_batch(dtt, kLayers, Tm, kNk, kNv, true, st); nf::k::hist_replay_batch(dtcv, kLayers, Tm, conv_c2, 3, st); });
            std::printf("replay of %d layers, Tm=%d: per-layer launches (gdn_step_io + hist_replay) %.1f us | batched (2 launches) %.1f us\n", kLayers, Tm, per, bat);
        }
    }
    std::printf(fails ? "FAIL (%d cells)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
