#include "kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = starlight::flash_next::k;

namespace {

constexpr int D = 2560, HC = 4, S = HC * D, R = 320;
constexpr double kGate = 2e-6;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    std::uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    double uni() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
    float gauss() {
        double a = 0;
        for (int i = 0; i < 12; ++i) a += uni();
        return static_cast<float>(a - 6.0);
    }
};

std::uint16_t f2bf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

template <class T>
T* dev_copy(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return d;
}
template <class T>
T* dev_zero(std::size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(d, 0, n * sizeof(T)), "memset");
    return d;
}
std::vector<float> fetch(const float* d, std::size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    return h;
}
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double mx = 0, ref = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
        ref = std::max(ref, static_cast<double>(std::fabs(b[i])));
    }
    return ref > 0 ? mx / ref : mx;
}

struct Weights {
    std::uint16_t *down, *up, *inj;
    float* scale;
};
struct Scratch {
    float *n, *a, *g, *inv, *mixed, *injv;
};

constexpr float kEps = 1e-6f;

void run_generic(const Weights& w, const float* x, Scratch& s, float* mixed, float* inj, float alpha_d, float eps, cudaStream_t st) {
    k::grouped_rmsnorm(x, w.scale, s.n, 1, HC, D, eps, st);
    k::gemv_bf16(w.down, s.n, s.a, S, R, 1, alpha_d, k::Act::Silu, st);
    k::gemv_bf16(w.up, s.a, s.g, R, S, 1, 1.f, k::Act::Sigmoid, st);
    k::hc_combine(s.g, s.n, mixed, 1, D, st);
    if (inj) k::gemv_bf16(w.inj, s.n, inj, S, HC, 1, 1.f / HC, k::Act::TwoSigmoid, st);
}
bool run_fused(const Weights& w, const float* x, Scratch& s, float* mixed, float* inj, float alpha_d, float eps, cudaStream_t st) {
    return k::hc_pre_fused(w.down, w.up, inj ? w.inj : nullptr, w.scale, x, mixed, inj, s.a, s.inv, 1, D, R, eps, alpha_d, 1.f / HC, st);
}

}

int main() {
    ck(cudaSetDevice(0), "cudaSetDevice");
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    Rng rng(7);
    std::vector<std::uint16_t> hd(std::size_t(R) * S), hu(std::size_t(S) * R), hi(std::size_t(HC) * S);
    for (auto& v : hd) v = f2bf(0.02f * rng.gauss());
    for (auto& v : hu) v = f2bf(0.06f * rng.gauss());
    for (auto& v : hi) v = f2bf(0.03f * rng.gauss());
    std::vector<float> hs(S);
    for (auto& v : hs) v = 1.0f + 0.25f * rng.gauss();
    Weights w{dev_copy(hd), dev_copy(hu), dev_copy(hi), dev_copy(hs)};
    Scratch s{dev_zero<float>(S), dev_zero<float>(R), dev_zero<float>(S), dev_zero<float>(4), dev_zero<float>(D), dev_zero<float>(HC)};
    float* x = dev_zero<float>(S);
    float *m_ref = dev_zero<float>(D), *m_fus = dev_zero<float>(D), *i_ref = dev_zero<float>(HC), *i_fus = dev_zero<float>(HC);
    ck(cudaDeviceSynchronize(), "setup sync");

    int bad = 0;
    auto set_x = [&](double scale, std::uint64_t seed) {
        Rng r(seed);
        std::vector<float> hx(S);
        for (int g = 0; g < HC; ++g)
            for (int c = 0; c < D; ++c) hx[std::size_t(g) * D + c] = static_cast<float>(scale * (0.4 + 0.6 * g) * r.gauss());
        ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "x");
        ck(cudaDeviceSynchronize(), "x sync");
    };
    auto compare = [&](const char* name, bool with_inj, float alpha_fused, float eps_fused, float eps_ref, bool expect_red) {
        run_generic(w, x, s, m_ref, with_inj ? i_ref : nullptr, 0.25f, eps_ref, st);
        const bool launched = run_fused(w, x, s, m_fus, with_inj ? i_fus : nullptr, alpha_fused, eps_fused, st);
        ck(cudaStreamSynchronize(st), "sync");
        if (!launched) {
            std::printf("%-34s FAIL (fused arm refused the real geometry)\n", name);
            ++bad;
            return;
        }
        const double e_m = rel_err(fetch(m_fus, D), fetch(m_ref, D));
        const double e_i = with_inj ? rel_err(fetch(i_fus, HC), fetch(i_ref, HC)) : 0.0;
        const double e = std::max(e_m, e_i);
        if (!expect_red) {
            const bool ok = e <= kGate;
            std::printf("%-34s %s mixed %.2e inj %.2e (gate %.0e)\n", name, ok ? "GREEN " : "FAIL  ", e_m, e_i, kGate);
            if (!ok) ++bad;
        } else {
            const bool caught = e > 100.0 * kGate;
            std::printf("%-34s %s mixed %.2e inj %.2e (must exceed %.0e)\n", name, caught ? "RED ok" : "NOT CAUGHT", e_m, e_i, 100.0 * kGate);
            if (!caught) ++bad;
        }
    };

    set_x(1.0, 11);
    compare("unit scale, with injection", true, 0.25f, kEps, kEps, false);
    compare("unit scale, no injection", false, 0.25f, kEps, kEps, false);
    set_x(30.0, 12);
    compare("large activations", true, 0.25f, kEps, kEps, false);
    set_x(3e-3, 13);
    compare("small activations (eps matters)", true, 0.25f, kEps, kEps, false);
    set_x(1.0, 14);
    compare("unit scale, second draw", true, 0.25f, kEps, kEps, false);

    set_x(1.0, 15);
    compare("RED hc_alpha (1/(HC+1))", true, 1.f / (HC + 1), kEps, kEps, true);
    set_x(3e-3, 16);
    compare("RED eps x10 (small activations)", true, 0.25f, kEps * 10.f, kEps, true);

    if (std::getenv("STARLIGHT_HCF_BENCH")) {
        set_x(1.0, 17);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const int N = 400;
        double tg[2] = {0, 0}, tf[2] = {0, 0};
        for (int inj_on = 0; inj_on < 2; ++inj_on) {
            std::vector<float> g(5), f(5);
            for (int rep = 0; rep < 5; ++rep) {
                float ms = 0;
                for (int i = 0; i < 20; ++i) run_generic(w, x, s, m_ref, inj_on ? i_ref : nullptr, 0.25f, kEps, st);
                cudaEventRecord(e0, st);
                for (int i = 0; i < N; ++i) run_generic(w, x, s, m_ref, inj_on ? i_ref : nullptr, 0.25f, kEps, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                g[rep] = ms * 1000.f / N;
                for (int i = 0; i < 20; ++i) run_fused(w, x, s, m_fus, inj_on ? i_fus : nullptr, 0.25f, kEps, st);
                cudaEventRecord(e0, st);
                for (int i = 0; i < N; ++i) run_fused(w, x, s, m_fus, inj_on ? i_fus : nullptr, 0.25f, kEps, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                f[rep] = ms * 1000.f / N;
            }
            std::sort(g.begin(), g.end());
            std::sort(f.begin(), f.end());
            tg[inj_on] = g[2];
            tf[inj_on] = f[2];
            std::printf("bench %-14s generic %.1f us/call, fused %.1f us/call (x%.2f)  [median of 5 reps x %d calls, back-to-back launches]\n", inj_on ? "with inj" : "no inj", g[2], f[2],
                        g[2] / f[2], N);
        }
    }

    if (std::getenv("STARLIGHT_HCF_BENCH")) {
        const std::size_t flush_bytes = std::size_t(128) << 20;
        void* flush = nullptr;
        ck(cudaMalloc(&flush, flush_bytes), "flush alloc");
        const int N = 200;
        std::vector<cudaEvent_t> ev(2 * N);
        for (auto& e : ev) cudaEventCreate(&e);
        for (int inj_on = 0; inj_on < 2; ++inj_on) {
            double med[2];
            for (int arm = 0; arm < 2; ++arm) {
                std::vector<double> reps;
                for (int rep = 0; rep < 3; ++rep) {
                    for (int i = 0; i < N; ++i) {
                        cudaMemsetAsync(flush, i, flush_bytes, st);
                        cudaEventRecord(ev[2 * i], st);
                        if (arm == 0) run_generic(w, x, s, m_ref, inj_on ? i_ref : nullptr, 0.25f, kEps, st);
                        else run_fused(w, x, s, m_fus, inj_on ? i_fus : nullptr, 0.25f, kEps, st);
                        cudaEventRecord(ev[2 * i + 1], st);
                    }
                    cudaStreamSynchronize(st);
                    double tot = 0;
                    for (int i = 0; i < N; ++i) {
                        float ms = 0;
                        cudaEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]);
                        tot += ms;
                    }
                    reps.push_back(tot * 1000.0 / N);
                }
                std::sort(reps.begin(), reps.end());
                med[arm] = reps[1];
            }
            std::printf("bench COLD L2 %-9s generic %.1f us/call, fused %.1f us/call (x%.2f)  [median of 3 reps x %d calls, 128 MB flush before each]\n", inj_on ? "with inj" : "no inj", med[0], med[1],
                        med[0] / med[1], N);
        }
        cudaFree(flush);
    }

    if (bad) {
        std::printf("FAIL: %d checks\n", bad);
        return 1;
    }
    std::puts("OK flash_next hc_fused: the fused pre-mix equals the generic arm; both wiring faults are detected");
    return 0;
}
