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

__global__ void spin_k(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}
__global__ void touch_k(const uint4* a, size_t na, const uint4* b, size_t nb, const uint4* c, size_t nc, const uint4* d, size_t nd_, const uint4* e, size_t ne, unsigned* out) {
    unsigned s = 0;
    const size_t stride = size_t(gridDim.x) * blockDim.x, i0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t i = i0; i < na; i += stride) { const uint4 v = a[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    for (size_t i = i0; i < nb; i += stride) { const uint4 v = b[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    for (size_t i = i0; i < nc; i += stride) { const uint4 v = c[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    for (size_t i = i0; i < nd_; i += stride) { const uint4 v = d[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    for (size_t i = i0; i < ne; i += stride) { const uint4 v = e[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0xdeadbeef) out[0] = s;
}
__global__ void touch_sliced_k(const char* p0, unsigned n0, const char* p1, unsigned n1, const char* p2, unsigned n2, const char* p3, unsigned n3, const char* p4, unsigned n4, int step, unsigned* out) {
    const char* ps[5] = {p0, p1, p2, p3, p4};
    const unsigned ns[5] = {n0, n1, n2, n3, n4};
    unsigned sink = 0;
    for (int r = 0; r < 5; ++r) {
        const unsigned long long bytes = ns[r], nb = gridDim.x, b = blockIdx.x;
        const unsigned long long b0 = (bytes * b / nb) & ~127ull, b1 = (b + 1 == nb) ? bytes : ((bytes * (b + 1) / nb) & ~127ull);
        for (unsigned long long o = b0 + static_cast<unsigned long long>(threadIdx.x) * step; o < b1; o += static_cast<unsigned long long>(blockDim.x) * step) {
            unsigned v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ps[r] + o) : "memory");
            sink += v;
        }
    }
    if (sink == 0x12345678u) out[0] = sink;
}
static const float kEps = 1e-6f, kAlphaD = 0.5f, kAlphaI = 0.25f;

struct Set {
    std::uint8_t *Wdq, *Wds, *Wuq, *Wus;
    std::uint16_t* Wi;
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

#if defined(HC_TIMELINE)
namespace starlight::flash_next::k { void hc_fp8_timeline_dump(int T); }
#endif

int main(int argc, char** argv) {
    [[maybe_unused]] bool timeline = false;
    std::vector<int> Ts = {1, 2, 3, 4, 8};
    int part = 3, reps = 30;
    std::string q8mode = "mix";
    bool warm = false;
    int pf = 0, gap_us = 0, nsets_opt = 0, pretouch_us = -1, sliced_step = 0, sliced_grid = 160;
    bool percall = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--T" && i + 1 < argc) {
            Ts.clear();
            std::string s = argv[++i];
            std::size_t p = 0;
            while (p < s.size()) {
                const std::size_t q = s.find(',', p);
                Ts.push_back(std::atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        } else if (a == "--part" && i + 1 < argc) part = std::atoi(argv[++i]);
        else if (a == "--q8" && i + 1 < argc) q8mode = argv[++i];
        else if (a == "--warm") warm = true;
        else if (a == "--timeline") timeline = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--pf" && i + 1 < argc) pf = std::atoi(argv[++i]);
        else if (a == "--nsets" && i + 1 < argc) nsets_opt = std::atoi(argv[++i]);
        else if (a == "--pretouch" && i + 1 < argc) pretouch_us = std::atoi(argv[++i]);
        else if (a == "--sliced" && i + 1 < argc) sliced_step = std::atoi(argv[++i]);
        else if (a == "--sgrid" && i + 1 < argc) sliced_grid = std::atoi(argv[++i]);
        else if (a == "--percall") percall = true;
        else if (a == "--gap" && i + 1 < argc) gap_us = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: hc_pair_time [--T 1,2,3,4,8] [--part 1|2|3] [--q8 mix|0|1] [--warm] [--reps N] [--pf 0|1|2] [--gap US]\n");
            return 2;
        }
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("hc_pair_time: %s, %d SMs, part %d, q8 %s, weights %s, pf %d, gap %d us\n", prop.name, prop.multiProcessorCount, part, q8mode.c_str(), warm ? "warm (one set)" : "cold (12 sets in rotation)", pf, gap_us);
#if defined(HC_PAIR_EXPERIMENTS)
    k::hc_fp8_set_pf(pf);
#else
    if (pf != 0) {
        std::fprintf(stderr, "hc_pair_time: --pf needs the experiment patch and -DHC_PAIR_EXPERIMENTS (see the header of this file)\n");
        return 2;
    }
#endif
    int khz = 0;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev));
    const long long gap_cycles = static_cast<long long>(gap_us) * khz / 1000;
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    std::vector<float> sc(S), x(std::size_t(kTmax) * S);
    for (auto& f : sc) f = 0.8f + 0.4f * (rng() % 1000) / 1000.f;
    for (auto& f : x) f = nd(rng);
    float* d_scale = upload(sc);
    float* d_x = upload(x);
    float* d_a = dalloc<float>(std::size_t(kTmax) * R);
    float* d_inj = dalloc<float>(std::size_t(kTmax) * 4);
    float* d_inv = dalloc<float>(std::size_t(kTmax) * 4);
    float* d_mixed = dalloc<float>(std::size_t(kTmax) * D);
    k::Q81* d_q8 = dalloc<k::Q81>(std::size_t(kTmax) * D / 32);
    const int nsets = nsets_opt > 0 ? nsets_opt : (warm ? 1 : 12);
    std::vector<Set> ws;
    for (int l = 0; l < nsets; ++l) ws.push_back(make_set(rng));
    k::hc_pre_fused_fp8(ws[0].Wdq, ws[0].Wds, ws[0].Wuq, ws[0].Wus, ws[0].Wi, d_scale, d_x, d_mixed, d_inj, d_a, d_inv, 4, D, R, kEps, kAlphaD, kAlphaI, st, nullptr, 3);
    CK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<cudaEvent_t> pe0(kLayers), pe1(kLayers);
    for (int l = 0; l < kLayers; ++l) { CK(cudaEventCreate(&pe0[l])); CK(cudaEventCreate(&pe1[l])); }
    unsigned* d_sink = dalloc<unsigned>(16);
    std::printf("us per call (median of %d chains of %d calls)\n  T", reps, kLayers);
    for (int T : Ts) std::printf(" %7d", T);
    std::printf("\n   ");
    for (int T : Ts) {
        std::vector<double> v;
        for (int r = 0; r < reps + 2; ++r) {
            CK(cudaEventRecord(e0, st));
            for (int l = 0; l < kLayers; ++l) {
                const bool q8 = q8mode == "1" || (q8mode == "mix" && (l % 3) != 0);
                const Set& w = ws[l % nsets];
#if defined(HC_PAIR_EXPERIMENTS)
                if (pf > 0) {
                    const Set& nx = ws[(l + 1) % nsets];
                    k::hc_fp8_set_next(nx.Wdq, nx.Wds, nx.Wuq, nx.Wus, nx.Wi);
                }
#endif
                if (pretouch_us >= 0 && sliced_step > 0) {
                    touch_sliced_k<<<sliced_grid, 256, 0, st>>>(reinterpret_cast<const char*>(w.Wdq), unsigned(std::size_t(R) * S), reinterpret_cast<const char*>(w.Wds), unsigned(std::size_t(R) * (S / 32)),
                                                           reinterpret_cast<const char*>(w.Wuq), unsigned(std::size_t(4) * D * R), reinterpret_cast<const char*>(w.Wus), unsigned(std::size_t(4) * D * (R / 32)),
                                                           reinterpret_cast<const char*>(w.Wi), unsigned(std::size_t(4) * S * 2), sliced_step, d_sink);
                    if (pretouch_us > 0) spin_k<<<1, 32, 0, st>>>(static_cast<long long>(pretouch_us) * khz / 1000);
                } else if (pretouch_us >= 0) {
                    touch_k<<<144, 256, 0, st>>>(reinterpret_cast<const uint4*>(w.Wdq), std::size_t(R) * S / 16, reinterpret_cast<const uint4*>(w.Wds), std::size_t(R) * (S / 32) / 16,
                                                  reinterpret_cast<const uint4*>(w.Wuq), std::size_t(4) * D * R / 16, reinterpret_cast<const uint4*>(w.Wus), std::size_t(4) * D * (R / 32) / 16,
                                                  reinterpret_cast<const uint4*>(w.Wi), std::size_t(4) * S * 2 / 16, d_sink);
                    if (pretouch_us > 0) spin_k<<<1, 32, 0, st>>>(static_cast<long long>(pretouch_us) * khz / 1000);
                }
                if (percall) CK(cudaEventRecord(pe0[l], st));
                if (!k::hc_pre_fused_fp8(w.Wdq, w.Wds, w.Wuq, w.Wus, w.Wi, d_scale, d_x, d_mixed, d_inj, d_a, d_inv, T, D, R, kEps, kAlphaD, kAlphaI, st, q8 ? static_cast<void*>(d_q8) : nullptr, part)) {
                    std::fprintf(stderr, "hc_pair_time: the launcher refused T=%d\n", T);
                    return 2;
                }
                if (percall) CK(cudaEventRecord(pe1[l], st));
                if (gap_cycles > 0) spin_k<<<1, 32, 0, st>>>(gap_cycles);
            }
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (percall) {
                std::vector<double> pc;
                for (int l = 0; l < kLayers; ++l) { float m = 0; CK(cudaEventElapsedTime(&m, pe0[l], pe1[l])); pc.push_back(double(m) * 1000.0); }
                std::sort(pc.begin(), pc.end());
                if (r >= 2) v.push_back(pc[pc.size() / 2]);
            } else if (r >= 2) v.push_back(double(ms) * 1000.0 / kLayers);
        }
        std::sort(v.begin(), v.end());
        std::printf(" %7.2f", v[v.size() / 2]);
#if defined(HC_TIMELINE)
        if (timeline) { CK(cudaDeviceSynchronize()); std::printf("\n"); k::hc_fp8_timeline_dump(T); }
#endif
    }
    std::printf("\n");
#if defined(HC_PAIR_EXPERIMENTS)
    std::printf("launches that carried a next-pair announcement: %llu\n", k::hc_fp8_pf_launches());
#endif
    return 0;
}
