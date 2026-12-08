#include "../../nvidia_flash/hc_fp8.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

static const int D = 2560, S = 4 * D, R = 320, kTmax = 8, kLayers = 48;
static const float kEps = 1e-6f, kAlphaD = 0.5f, kAlphaI = 0.25f;

struct Set {
    std::uint8_t *Wdq, *Wds, *Wuq, *Wus;
    std::uint16_t* Wi;
};
struct Io {
    float *scale, *x, *a, *inj, *inv, *mixed;
    k::Q81* q8;
};

template <class T> static T* upload(const std::vector<T>& h) {
    void* p = nullptr;
    CK(cudaMalloc(&p, h.size() * sizeof(T)));
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(p);
}
template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}

static Set make_set(std::mt19937& rng) {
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
        for (auto& c : v) c = std::uint8_t(108 + (rng() % 8));
        return v;
    };
    Set w{};
    w.Wdq = upload(codes(std::size_t(R) * S));
    w.Wds = upload(scales(std::size_t(R) * (S / 32)));
    w.Wuq = upload(codes(std::size_t(4) * D * R));
    w.Wus = upload(scales(std::size_t(4) * D * (R / 32)));
    std::vector<std::uint16_t> wi(std::size_t(4) * S);
    for (auto& u : wi) {
        const float f = nd(rng) * 0.02f;
        std::uint32_t b;
        std::memcpy(&b, &f, 4);
        u = std::uint16_t(b >> 16);
    }
    w.Wi = upload(wi);
    return w;
}

static void run_pre(const Set& w, const Io& o, int T, bool q8, int tf, cudaStream_t s) {
    k::hc_fp8_set_tf(tf);
    const bool ok = k::hc_pre_fused_fp8(w.Wdq, w.Wds, w.Wuq, w.Wus, w.Wi, o.scale, o.x, o.mixed, o.inj, o.a, o.inv, T, D, R, kEps, kAlphaD, kAlphaI, s, q8 ? static_cast<void*>(o.q8) : nullptr, 3);
    if (!ok) {
        std::fprintf(stderr, "hc_tf_probe: the launcher refused T=%d q8=%d\n", T, int(q8));
        std::exit(2);
    }
}

static std::vector<unsigned char> snap(const Io& o, int T, bool q8) {
    std::vector<unsigned char> out;
    auto add = [&](const void* d, std::size_t bytes) {
        std::vector<unsigned char> h(bytes);
        CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
        out.insert(out.end(), h.begin(), h.end());
    };
    add(o.mixed, sizeof(float) * std::size_t(T) * D);
    if (q8) add(o.q8, sizeof(k::Q81) * std::size_t(T) * D / 32);
    add(o.inj, sizeof(float) * std::size_t(T) * 4);
    add(o.a, sizeof(float) * std::size_t(T) * R);
    add(o.inv, sizeof(float) * std::size_t(T) * 4);
    return out;
}

static void clear(const Io& o) {
    CK(cudaMemset(o.mixed, 0xff, sizeof(float) * std::size_t(kTmax) * D));
    CK(cudaMemset(o.q8, 0xff, sizeof(k::Q81) * std::size_t(kTmax) * D / 32));
    CK(cudaMemset(o.inj, 0xff, sizeof(float) * std::size_t(kTmax) * 4));
    CK(cudaMemset(o.a, 0xff, sizeof(float) * std::size_t(kTmax) * R));
    CK(cudaMemset(o.inv, 0xff, sizeof(float) * std::size_t(kTmax) * 4));
    CK(cudaDeviceSynchronize());
}

static bool g_digest = false;
static unsigned long long g_total = 1469598103934665603ull;
static unsigned long long fnv(const std::vector<unsigned char>& v) {
    unsigned long long h = 1469598103934665603ull;
    for (unsigned char c : v) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}
static void digest_line(const char* what, int a, int b, const std::vector<unsigned char>& ship, const std::vector<unsigned char>& fast) {
    const unsigned long long x = fnv(ship), y = fnv(fast);
    g_total = (g_total ^ x) * 1099511628211ull;
    g_total = (g_total ^ y) * 1099511628211ull;
    std::printf("  digest %s %d %d ship %016llx 36sm %016llx\n", what, a, b, x, y);
}

static int g_premise_bad = 0;
struct Counts {
    unsigned long long down, up;
};
static Counts counts() { return {k::hc_fp8_tf_launches(0), k::hc_fp8_tf_launches(1)}; }
static void premise(const char* what, const Counts& before, int tf, bool q8, int calls) {
    const Counts a = counts();
    const unsigned long long wd = tf ? static_cast<unsigned long long>(calls) : 0, wu = (tf && !q8) ? static_cast<unsigned long long>(calls) : 0;
    if (a.down - before.down != wd || a.up - before.up != wu) {
        ++g_premise_bad;
        std::printf("  PREMISE %s: tf=%d q8=%d: the token-fused down launched %llu times (wanted %llu), the 8x2 up %llu (wanted %llu)\n", what, tf, int(q8), a.down - before.down, wd, a.up - before.up, wu);
    }
}

int main(int argc, char** argv) {
    int sets = 3, fault = 0;
    bool chain = false, time_it = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--sets" && i + 1 < argc) sets = std::atoi(argv[++i]);
        else if (a == "--chain") chain = true;
        else if (a == "--time") time_it = true;
        else if (a == "--digest") g_digest = true;
        else if (a == "--fault" && i + 1 < argc) fault = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: hc_tf_probe [--sets N] [--chain] [--time] [--digest] [--fault N]\n");
            return 2;
        }
    }
    if (fault > 0) setenv("STARLIGHT_HC_TF_FAULT", std::to_string(fault).c_str(), 1);
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("hc_tf_probe: %s, %d SMs, fault %d\n", prop.name, prop.multiProcessorCount, fault);
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    Io o{};
    {
        std::vector<float> sc(S), x(std::size_t(kTmax) * S);
        for (auto& f : sc) f = 0.8f + 0.4f * (rng() % 1000) / 1000.f;
        o.scale = upload(sc);
        o.x = dalloc<float>(std::size_t(kTmax) * S);
        o.a = dalloc<float>(std::size_t(kTmax) * R);
        o.inj = dalloc<float>(std::size_t(kTmax) * 4);
        o.inv = dalloc<float>(std::size_t(kTmax) * 4);
        o.mixed = dalloc<float>(std::size_t(kTmax) * D);
        o.q8 = dalloc<k::Q81>(std::size_t(kTmax) * D / 32);
    }
    int cells = 0, bad = 0;
    for (int si = 0; si < sets; ++si) {
        const Set w = make_set(rng);
        std::vector<float> x(std::size_t(kTmax) * S);
        for (auto& f : x) f = nd(rng) * (1.0f + 0.5f * si);
        CK(cudaMemcpy(o.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int T = 1; T <= kTmax; ++T)
            for (int q8 = 0; q8 < 2; ++q8) {
                clear(o);
                Counts c0 = counts();
                run_pre(w, o, T, q8 != 0, 0, st);
                CK(cudaStreamSynchronize(st));
                premise("shipped arm", c0, 0, q8 != 0, 1);
                const auto ref = snap(o, T, q8 != 0);
                clear(o);
                c0 = counts();
                run_pre(w, o, T, q8 != 0, 1, st);
                CK(cudaStreamSynchronize(st));
                premise("36-SM arm", c0, 1, q8 != 0, 1);
                const auto got = snap(o, T, q8 != 0);
                ++cells;
                std::size_t first = got.size();
                for (std::size_t i = 0; i < std::min(got.size(), ref.size()); ++i)
                    if (got[i] != ref[i]) {
                        first = i;
                        break;
                    }
                const bool eq = got == ref;
                if (!eq) ++bad;
                if (g_digest) digest_line("cell", si * 100 + T, q8, ref, got);
                std::printf("  %s set %d T=%d q8=%d: %zu bytes%s\n", eq ? "equal" : "DIFFERS", si, T, q8, ref.size(), eq ? "" : (" (first difference at byte " + std::to_string(first) + ")").c_str());
            }
    }
    if (chain) {
        std::vector<Set> ws;
        for (int l = 0; l < kLayers; ++l) ws.push_back(make_set(rng));
        for (int T : {1, 2, 3, 4, 8})
            for (int q8 = 0; q8 < 2; ++q8) {
                std::vector<unsigned char> res[2];
                for (int tf = 0; tf < 2; ++tf) {
                    clear(o);
                    const Counts c0 = counts();
                    for (int l = 0; l < kLayers; ++l) {
                        run_pre(ws[l], o, T, q8 != 0, tf, st);
                        const auto one = snap(o, T, q8 != 0);
                        res[tf].insert(res[tf].end(), one.begin(), one.end());
                    }
                    premise("chain", c0, tf, q8 != 0, kLayers);
                }
                ++cells;
                const bool eq = res[0] == res[1];
                if (!eq) ++bad;
                if (g_digest) digest_line("chain", T, q8, res[0], res[1]);
                std::printf("  %s chain of %d layers T=%d q8=%d: %zu bytes\n", eq ? "equal" : "DIFFERS", kLayers, T, q8, res[0].size());
            }
        for (int T : {2, 4}) {
            std::vector<unsigned char> res[2];
            for (int tf = 0; tf < 2; ++tf) {
                clear(o);
                for (int rep = 0; rep < 8; ++rep)
                    for (int l = 0; l < kLayers; ++l) run_pre(ws[l], o, T, true, tf, st);
                CK(cudaStreamSynchronize(st));
                res[tf] = snap(o, T, true);
            }
            ++cells;
            const bool eq = res[0] == res[1];
            if (!eq) ++bad;
            if (g_digest) digest_line("b2b", T, 0, res[0], res[1]);
            std::printf("  %s %d x %d layers back to back, last output, T=%d\n", eq ? "equal" : "DIFFERS", 8, kLayers, T);
        }
    }
    if (time_it) {
        std::vector<Set> ws;
        for (int l = 0; l < 12; ++l) ws.push_back(make_set(rng));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        std::printf("us per layer (down + up, weights L2-cold: 12 sets in rotation, median of 30 chains of 48 layers)\n  T      1      2      3      4      8\n");
        for (int tf = 0; tf < 2; ++tf) {
            std::printf("  %s", tf ? "36sm" : "ship");
            for (int T : {1, 2, 3, 4, 8}) {
                std::vector<double> v;
                for (int r = 0; r < 32; ++r) {
                    CK(cudaEventRecord(e0, st));
                    for (int l = 0; l < kLayers; ++l) run_pre(ws[l % 12], o, T, (l % 3) != 0, tf, st);
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    if (r >= 2) v.push_back(double(ms) * 1000.0 / kLayers);
                }
                std::sort(v.begin(), v.end());
                std::printf(" %6.2f", v[v.size() / 2]);
            }
            std::printf("\n");
        }
    }
    if (g_digest) std::printf("  digest total %016llx\n", g_total);
    if (g_premise_bad) {
        std::printf("hc_tf_probe: COULD NOT JUDGE (premise: %d call groups did not run the shapes this probe compares)\n", g_premise_bad);
        return 2;
    }
    if (bad) {
        std::printf("hc_tf_probe: RED (%d of %d cells differ from the shipped launch)\n", bad, cells);
        return 1;
    }
    std::printf("hc_tf_probe: GREEN (%d cells, every output byte equal to the shipped launch)\n", cells);
    return 0;
}
