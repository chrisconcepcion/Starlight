#include "backend/hip/ops/iq_gemm_fp8.cuh"
#include "backend/hip/ops/iq_gemm_fp8t.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace iq = starlight::ops::detail::iq;
namespace tab = starlight::hip_backend::ops::iq;

#define CK(x)                                                                                        \
    do {                                                                                             \
        const hipError_t e_ = (x);                                                                   \
        if (e_ != hipSuccess) {                                                                      \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

namespace {

float e4m3_decode(std::uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 0) { v = std::ldexp(static_cast<float>(m), -9); }
    else if (e == 15 && m == 7) { return NAN; }
    else { v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7); }
    return (b & 0x80) ? -v : v;
}

std::uint8_t e4m3_encode(float x) {
    const std::uint8_t sign = std::signbit(x) ? 0x80 : 0;
    const double a = std::fabs(static_cast<double>(x));
    if (a == 0.0) { return sign; }
    if (a < std::ldexp(1.0, -6)) {
        const double q = a / std::ldexp(1.0, -9);
        double r = std::nearbyint(q);
        return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(r));
    }
    int e;
    const double fr = std::frexp(a, &e);
    int ex = e - 1;
    double mq = std::nearbyint((2.0 * fr - 1.0) * 8.0);
    if (mq >= 8.0) { mq = 0.0; ++ex; }
    if (ex > 8 || (ex == 8 && mq > 6.0)) { return static_cast<std::uint8_t>(sign | 0x7E); }
    return static_cast<std::uint8_t>(sign | ((ex + 7) << 3) | static_cast<int>(mq));
}

float half_to_float(std::uint16_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) { v = std::ldexp(static_cast<float>(m), -24); }
    else if (e == 31) { v = m ? NAN : INFINITY; }
    else { v = std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, e - 15); }
    return s ? -v : v;
}

std::uint16_t f2bf(float x) {
    std::uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) { return static_cast<std::uint16_t>((b >> 16) | 0x40u); }
    b += 0x7fffu + ((b >> 16) & 1u);
    return static_cast<std::uint16_t>(b >> 16);
}
float bf2f(std::uint16_t h) {
    const std::uint32_t b = static_cast<std::uint32_t>(h) << 16;
    float x;
    std::memcpy(&x, &b, 4);
    return x;
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<std::uint32_t>(s >> 16);
    }
};

std::uint8_t ksigns(int v) { return static_cast<std::uint8_t>(v | ((__builtin_popcount(v) & 1) << 7)); }

void dequant_iq4_xs(const std::uint8_t* b, float* y) {
    const float d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
    const unsigned scales_h = static_cast<unsigned>(b[2] | (b[3] << 8));
    const std::uint8_t* scales_l = b + 4;
    const std::uint8_t* qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j]      = dl * static_cast<float>(tab::kValuesIq4nl[qs[j] & 0xf]);
            y[j + 16] = dl * static_cast<float>(tab::kValuesIq4nl[qs[j] >> 4]);
        }
        y += 32;
        qs += 16;
    }
}

void dequant_iq3_s(const std::uint8_t* b, float* y) {
    const float d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
    const std::uint8_t* qs = b + 2;
    const std::uint8_t* qh = b + 66;
    const std::uint8_t* signs = b + 74;
    const std::uint8_t* scales = b + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0xf));
        const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
        for (int half = 0; half < 2; ++half) {
            const float db = half == 0 ? db1 : db2;
            const unsigned qhv = qh[half];
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t g1 = tab::kIq3sGrid[qs[2 * l + 0] | ((qhv << (8 - 2 * l)) & 256)];
                const std::uint32_t g2 = tab::kIq3sGrid[qs[2 * l + 1] | ((qhv << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * static_cast<float>((g1 >> (8 * j)) & 0xff) * ((signs[l] & (1 << (j + 0))) ? -1.f : 1.f);
                    y[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xff) * ((signs[l] & (1 << (j + 4))) ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

void dequant_iq3_xxs(const std::uint8_t* b, float* y) {
    const float d = half_to_float(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
    const std::uint8_t* qs = b + 2;
    const std::uint8_t* sas = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        std::uint32_t aux32;
        std::memcpy(&aux32, sas + 4 * ib32, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t sg = ksigns(static_cast<int>((aux32 >> (7 * l)) & 127));
            const std::uint32_t g1 = tab::kIq3xxsGrid[qs[2 * l + 0]];
            const std::uint32_t g2 = tab::kIq3xxsGrid[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * static_cast<float>((g1 >> (8 * j)) & 0xff) * ((sg & (1 << (j + 0))) ? -1.f : 1.f);
                y[j + 4] = db * static_cast<float>((g2 >> (8 * j)) & 0xff) * ((sg & (1 << (j + 4))) ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void dequant_block(int fmt, const std::uint8_t* b, float* y) {
    if (fmt == iq::kFmtIq4Xs) { dequant_iq4_xs(b, y); }
    else if (fmt == iq::kFmtIq3S) { dequant_iq3_s(b, y); }
    else { dequant_iq3_xxs(b, y); }
}

int tiled_v_column_host(int c) {
    const int head_g = c >> 7;
    const int head_e = (head_g & 15) * 3 + (head_g >> 4);
    return (head_e << 7) | (c & 127);
}

const char* fmt_name(int f) { return f == iq::kFmtIq4Xs ? "IQ4_XS" : (f == iq::kFmtIq3S ? "IQ3_S" : "IQ3_XXS"); }

__global__ void cvt_probe(const float* in, std::uint8_t* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    if (i < n) { out[i] = static_cast<std::uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(in[i], 0.0f, 0, false) & 0xFF); }
#else
    (void)in; (void)out; (void)n; (void)i;
#endif
}

struct F32Epi {
    float* out;
    std::int32_t stride_t;
    __device__ __forceinline__ void apply(int row, int token, float sum) const {
        out[static_cast<std::int64_t>(token) * stride_t + row] = sum;
    }
};

int g_fail = 0, g_cases = 0;

bool case_cvt() {
    std::vector<float> v;
    Rng rng(0xC0FFEEULL);
    for (int i = 0; i < (1 << 20); ++i) {
        const double e = -13.0 + 21.7 * (static_cast<double>(rng.next() & 0xFFFFF) / 1048576.0);
        const double m = std::exp2(e);
        v.push_back(static_cast<float>(rng.next() & 1 ? -m : m));
    }
    std::vector<float> grid;
    for (int b = 0; b < 127; ++b) { grid.push_back(e4m3_decode(static_cast<std::uint8_t>(b))); }
    for (std::size_t i = 0; i + 1 < grid.size(); ++i) {
        const float mid = 0.5f * (grid[i] + grid[i + 1]);
        for (const float s : {-1.0f, 0.0f, 1.0f}) {
            const float x = s == 0.0f ? mid : std::nextafter(mid, s * 1e30f);
            v.push_back(x);
            v.push_back(-x);
        }
        v.push_back(grid[i]);
        v.push_back(-grid[i]);
    }
    const int n = static_cast<int>(v.size());
    float* din;
    std::uint8_t* dout;
    CK(hipMalloc(&din, n * 4));
    CK(hipMalloc(&dout, n));
    CK(hipMemcpy(din, v.data(), n * 4, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(cvt_probe, dim3((n + 255) / 256), dim3(256), 0, 0, din, dout, n);
    CK(hipDeviceSynchronize());
    std::vector<std::uint8_t> got(n);
    CK(hipMemcpy(got.data(), dout, n, hipMemcpyDeviceToHost));
    CK(hipFree(din));
    CK(hipFree(dout));
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const std::uint8_t want = e4m3_encode(v[i]);
        if (!(e4m3_decode(got[i]) == e4m3_decode(want))) {
            if (bad < 5) { std::printf("    cvt mismatch: x=%.9g hw=0x%02x host=0x%02x\n", v[i], got[i], want); }
            ++bad;
        }
    }
    ++g_cases;
    std::printf("[cvt ] hardware e4m3 conversion vs host round-to-nearest-even: %d values, %d mismatches  %s\n", n, bad, bad ? "RED" : "GREEN");
    if (bad) { ++g_fail; }
    return bad == 0;
}

struct Problem {
    int fmt, N, K, T;
    std::vector<std::uint8_t> blocks;
    std::vector<float> w;
    std::vector<std::uint8_t> a8;
    std::vector<float> xs;
};

Problem make_problem(int fmt, int N, int K, int T, std::uint64_t seed) {
    Problem p;
    p.fmt = fmt; p.N = N; p.K = K; p.T = T;
    Rng rng(seed);
    const int bb = iq::block_bytes(fmt);
    const std::size_t nblk = static_cast<std::size_t>(N) * (K / 256);
    p.blocks.resize(nblk * bb);
    for (auto& b : p.blocks) { b = static_cast<std::uint8_t>(rng.next()); }
    for (std::size_t b = 0; b < nblk; ++b) {
        const std::uint16_t d = static_cast<std::uint16_t>(((15 - 10) << 10) | (rng.next() & 0x3FF));
        p.blocks[b * bb + 0] = static_cast<std::uint8_t>(d & 0xFF);
        p.blocks[b * bb + 1] = static_cast<std::uint8_t>(d >> 8);
    }
    p.w.resize(static_cast<std::size_t>(N) * K);
    for (std::size_t b = 0; b < nblk; ++b) { dequant_block(fmt, &p.blocks[b * bb], &p.w[b * 256]); }
    p.a8.resize(static_cast<std::size_t>(T) * K);
    for (auto& v : p.a8) {
        std::uint8_t b = static_cast<std::uint8_t>(rng.next());
        if ((b & 0x7F) == 0x7F) { b &= 0xFE; }
        v = b;
    }
    p.xs.resize(T);
    for (auto& s : p.xs) { s = std::ldexp(1.0f + static_cast<float>(rng.next() & 255) / 256.0f, -8 + static_cast<int>(rng.next() % 5)); }
    return p;
}

template <int FMT, int BN>
void launch_plain(const Problem& p, bool tiled, float wscale, const std::uint8_t* dW, const std::uint8_t* dx8, const float* dxs, float* dout) {
    iq::launch_gemm8_bn<FMT, BN>(tiled, dW, dx8, dxs, p.N, p.K, p.T, wscale, F32Epi{dout, p.N}, 0);
}
template <int FMT, int BN>
void launch_sw(const Problem& p, float wscale, const std::uint8_t* dW, const std::uint8_t* dx8, const float* dxs, std::uint16_t* dout) {
    iq::launch_gemm8_swiglu_bn<FMT, BN>(dW, dx8, dxs, p.N / 2, p.K, p.T, wscale, dout, 0);
}

template <int FMT>
void launch_plain_t(const Problem& p, bool tiled, float wscale, const std::uint8_t* dW, const std::uint8_t* dfrag, const float* dxs, float* dout) {
    iq::launch_gemm8t<FMT>(tiled, dW, dfrag, dxs, p.N, p.K, p.T, wscale, F32Epi{dout, p.N}, 0);
}
template <int FMT>
void launch_sw_t(const Problem& p, float wscale, const std::uint8_t* dW, const std::uint8_t* dfrag, const float* dxs, std::uint16_t* dout) {
    iq::launch_gemm8t_swiglu<FMT>(dW, dfrag, dxs, p.N / 2, p.K, p.T, wscale, dout, 0);
}

std::vector<std::uint8_t> pack_frag(const std::vector<std::uint8_t>& a8, int T, int K) {
    const int mtiles = (T + 15) / 16, ksteps = K / 16;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(mtiles) * 16 * K, 0);
    for (int mt = 0; mt < mtiles; ++mt) {
        for (int kt = 0; kt < ksteps; ++kt) {
            for (int lane = 0; lane < 32; ++lane) {
                const int row = mt * 16 + (lane & 15), k0 = kt * 16 + (lane >> 4) * 8;
                std::uint8_t* dst = &out[(static_cast<std::size_t>(mt) * ksteps + kt) * 256 + lane * 8];
                if (row < T) { std::memcpy(dst, &a8[static_cast<std::size_t>(row) * K + k0], 8); }
            }
        }
    }
    return out;
}

bool case_quant(int K, int T, std::uint64_t seed, const char* tag) {
    Rng rng(seed);
    auto gauss = [&]() {
        double a = 0;
        for (int i = 0; i < 12; ++i) { a += (rng.next() & 0xFFFFu) / 65536.0; }
        return static_cast<float>(a - 6.0);
    };
    std::vector<std::uint16_t> xb(static_cast<std::size_t>(T) * K);
    std::vector<float> xf(xb.size());
    for (int t = 0; t < T; ++t) {
        const bool zero_row = t == T / 2 && T > 2;
        const float row_scale = 0.01f * std::exp(0.5f * gauss());
        for (int k = 0; k < K; ++k) {
            float v = zero_row ? 0.0f : gauss() * row_scale * std::exp(0.6f * gauss());
            if (!zero_row && (rng.next() % 997u) == 0u) { v *= 30.0f; }
            const std::uint16_t b = f2bf(v);
            xb[static_cast<std::size_t>(t) * K + k] = b;
            xf[static_cast<std::size_t>(t) * K + k] = bf2f(b);
        }
    }
    std::vector<std::uint8_t> row_major(xb.size());
    std::vector<float> want_scale(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) { amax = std::max(amax, std::fabs(xf[static_cast<std::size_t>(t) * K + k])); }
        const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
        const float inv   = 1.0f / scale;
        want_scale[static_cast<std::size_t>(t)] = scale;
        for (int k = 0; k < K; ++k) { row_major[static_cast<std::size_t>(t) * K + k] = e4m3_encode(xf[static_cast<std::size_t>(t) * K + k] * inv); }
    }
    const std::vector<std::uint8_t> want = pack_frag(row_major, T, K);
    std::uint16_t* dx = nullptr;
    std::uint8_t* dfrag = nullptr;
    float* dsc = nullptr;
    CK(hipMalloc(&dx, xb.size() * 2));
    CK(hipMalloc(&dfrag, want.size()));
    CK(hipMalloc(&dsc, static_cast<std::size_t>(T) * 4));
    CK(hipMemcpy(dx, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemset(dfrag, 0xA5, want.size()));
    CK(hipMemset(dsc, 0, static_cast<std::size_t>(T) * 4));
    iq::launch_quant_fp8_frag(dx, dfrag, dsc, T, K, nullptr);
    CK(hipDeviceSynchronize());
    std::vector<std::uint8_t> got(want.size());
    std::vector<float> got_scale(static_cast<std::size_t>(T));
    CK(hipMemcpy(got.data(), dfrag, got.size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(got_scale.data(), dsc, got_scale.size() * 4, hipMemcpyDeviceToHost));
    CK(hipFree(dx));
    CK(hipFree(dfrag));
    CK(hipFree(dsc));
    std::size_t bad_bytes = 0, bad_scales = 0;
    for (std::size_t i = 0; i < got.size(); ++i) { bad_bytes += got[i] != want[i]; }
    for (int t = 0; t < T; ++t) { bad_scales += std::memcmp(&got_scale[static_cast<std::size_t>(t)], &want_scale[static_cast<std::size_t>(t)], 4) != 0; }
    const bool ok = bad_bytes == 0 && bad_scales == 0;
    ++g_cases;
    if (!ok) { ++g_fail; }
    std::printf("[quant] %-12s K=%5d T=%4d: %zu of %zu fragment bytes differ, %zu of %d scales differ  %s\n", tag, K, T, bad_bytes, got.size(),
                bad_scales, T, ok ? "GREEN" : "RED");
    return ok;
}

bool run_plain(int fmt, int bn, int N, int K, int T, bool tiled, float wscale, std::uint64_t seed, const char* tag, int route = 1) {
    Problem p = make_problem(fmt, N, K, T, seed);
    std::uint8_t *dW, *dx8;
    float *dxs, *dout;
    CK(hipMalloc(&dW, p.blocks.size()));
    const std::vector<std::uint8_t> frag = route == 2 ? pack_frag(p.a8, T, K) : std::vector<std::uint8_t>();
    CK(hipMalloc(&dx8, route == 2 ? frag.size() : p.a8.size()));
    CK(hipMalloc(&dxs, T * 4));
    CK(hipMalloc(&dout, static_cast<std::size_t>(T) * N * 4));
    CK(hipMemcpy(dW, p.blocks.data(), p.blocks.size(), hipMemcpyHostToDevice));
    if (route == 2) { CK(hipMemcpy(dx8, frag.data(), frag.size(), hipMemcpyHostToDevice)); }
    else { CK(hipMemcpy(dx8, p.a8.data(), p.a8.size(), hipMemcpyHostToDevice)); }
    CK(hipMemcpy(dxs, p.xs.data(), T * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dout, 0xFF, static_cast<std::size_t>(T) * N * 4));
    if (route == 2) {
        if (fmt == iq::kFmtIq4Xs) { launch_plain_t<iq::kFmtIq4Xs>(p, tiled, wscale, dW, dx8, dxs, dout); }
        else if (fmt == iq::kFmtIq3S) { launch_plain_t<iq::kFmtIq3S>(p, tiled, wscale, dW, dx8, dxs, dout); }
        else { launch_plain_t<iq::kFmtIq3Xxs>(p, tiled, wscale, dW, dx8, dxs, dout); }
    } else if (fmt == iq::kFmtIq4Xs) { bn == 128 ? launch_plain<iq::kFmtIq4Xs, 128>(p, tiled, wscale, dW, dx8, dxs, dout) : launch_plain<iq::kFmtIq4Xs, 256>(p, tiled, wscale, dW, dx8, dxs, dout); }
    else if (fmt == iq::kFmtIq3S) { bn == 128 ? launch_plain<iq::kFmtIq3S, 128>(p, tiled, wscale, dW, dx8, dxs, dout) : launch_plain<iq::kFmtIq3S, 256>(p, tiled, wscale, dW, dx8, dxs, dout); }
    else { bn == 128 ? launch_plain<iq::kFmtIq3Xxs, 128>(p, tiled, wscale, dW, dx8, dxs, dout) : launch_plain<iq::kFmtIq3Xxs, 256>(p, tiled, wscale, dW, dx8, dxs, dout); }
    CK(hipDeviceSynchronize());
    std::vector<float> got(static_cast<std::size_t>(T) * N);
    CK(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
    CK(hipFree(dW)); CK(hipFree(dx8)); CK(hipFree(dxs)); CK(hipFree(dout));

    std::vector<float> wq(p.w.size());
    for (std::size_t i = 0; i < wq.size(); ++i) { wq[i] = e4m3_decode(e4m3_encode(p.w[i] * wscale)); }
    std::vector<float> af(p.a8.size());
    for (std::size_t i = 0; i < af.size(); ++i) { af[i] = e4m3_decode(p.a8[i]); }
    double worst = 0.0;
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const double ts = static_cast<double>(p.xs[t]) / static_cast<double>(wscale);
        for (int r = 0; r < N; ++r) {
            double acc = 0.0, sab = 0.0;
            const float* wr = &wq[static_cast<std::size_t>(r) * K];
            const float* ar = &af[static_cast<std::size_t>(t) * K];
            for (int k = 0; k < K; ++k) {
                const double term = static_cast<double>(wr[k]) * static_cast<double>(ar[tiled ? tiled_v_column_host(k) : k]);
                acc += term;
                sab += std::fabs(term);
            }
            const double want = acc * ts;
            const double g = got[static_cast<std::size_t>(t) * N + r];
            const double tol = 2e-5 * sab * ts + 1e-30;
            const double err = std::fabs(g - want);
            if (!(err <= tol)) {
                if (bad < 5) { std::printf("    %s: t=%d r=%d got %.9g want %.9g (|err| %.3g > tol %.3g)\n", tag, t, r, g, want, err, tol); }
                ++bad;
            }
            worst = std::max(worst, err / (sab * ts + 1e-30));
        }
    }
    ++g_cases;
    std::printf("[plain] %-7s %s N=%4d K=%5d T=%3d %s wscale=%2.0f: worst |err|/sum|terms| = %.2e, %d bad  %s\n", fmt_name(fmt),
                route == 2 ? "frag   " : (bn == 128 ? "BN=128 " : "BN=256 "), N, K, T, tiled ? "tiledV" : "      ", wscale, worst, bad, bad ? "RED" : "GREEN");
    if (bad) { ++g_fail; }
    return bad == 0;
}

bool run_swiglu(int fmt, int bn, int NI, int K, int T, float wscale, std::uint64_t seed, int route = 1) {
    Problem p = make_problem(fmt, 2 * NI, K, T, seed);
    std::uint8_t *dW, *dx8;
    float* dxs;
    std::uint16_t* dout;
    CK(hipMalloc(&dW, p.blocks.size()));
    const std::vector<std::uint8_t> frag = route == 2 ? pack_frag(p.a8, T, K) : std::vector<std::uint8_t>();
    CK(hipMalloc(&dx8, route == 2 ? frag.size() : p.a8.size()));
    CK(hipMalloc(&dxs, T * 4));
    CK(hipMalloc(&dout, static_cast<std::size_t>(T) * NI * 2));
    CK(hipMemcpy(dW, p.blocks.data(), p.blocks.size(), hipMemcpyHostToDevice));
    if (route == 2) { CK(hipMemcpy(dx8, frag.data(), frag.size(), hipMemcpyHostToDevice)); }
    else { CK(hipMemcpy(dx8, p.a8.data(), p.a8.size(), hipMemcpyHostToDevice)); }
    CK(hipMemcpy(dxs, p.xs.data(), T * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dout, 0xFF, static_cast<std::size_t>(T) * NI * 2));
    if (route == 2) {
        if (fmt == iq::kFmtIq4Xs) { launch_sw_t<iq::kFmtIq4Xs>(p, wscale, dW, dx8, dxs, dout); }
        else if (fmt == iq::kFmtIq3S) { launch_sw_t<iq::kFmtIq3S>(p, wscale, dW, dx8, dxs, dout); }
        else { launch_sw_t<iq::kFmtIq3Xxs>(p, wscale, dW, dx8, dxs, dout); }
    } else if (fmt == iq::kFmtIq4Xs) { bn == 128 ? launch_sw<iq::kFmtIq4Xs, 128>(p, wscale, dW, dx8, dxs, dout) : launch_sw<iq::kFmtIq4Xs, 256>(p, wscale, dW, dx8, dxs, dout); }
    else if (fmt == iq::kFmtIq3S) { bn == 128 ? launch_sw<iq::kFmtIq3S, 128>(p, wscale, dW, dx8, dxs, dout) : launch_sw<iq::kFmtIq3S, 256>(p, wscale, dW, dx8, dxs, dout); }
    else { bn == 128 ? launch_sw<iq::kFmtIq3Xxs, 128>(p, wscale, dW, dx8, dxs, dout) : launch_sw<iq::kFmtIq3Xxs, 256>(p, wscale, dW, dx8, dxs, dout); }
    CK(hipDeviceSynchronize());
    std::vector<std::uint16_t> got(static_cast<std::size_t>(T) * NI);
    CK(hipMemcpy(got.data(), dout, got.size() * 2, hipMemcpyDeviceToHost));
    CK(hipFree(dW)); CK(hipFree(dx8)); CK(hipFree(dxs)); CK(hipFree(dout));

    std::vector<float> wq(p.w.size());
    for (std::size_t i = 0; i < wq.size(); ++i) { wq[i] = e4m3_decode(e4m3_encode(p.w[i] * wscale)); }
    std::vector<float> af(p.a8.size());
    for (std::size_t i = 0; i < af.size(); ++i) { af[i] = e4m3_decode(p.a8[i]); }
    int bad = 0;
    double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        const double ts = static_cast<double>(p.xs[t]) / static_cast<double>(wscale);
        for (int r = 0; r < NI; ++r) {
            double g = 0.0, u = 0.0, sg = 0.0, su = 0.0;
            const float* wg = &wq[static_cast<std::size_t>(r) * K];
            const float* wu = &wq[static_cast<std::size_t>(NI + r) * K];
            const float* ar = &af[static_cast<std::size_t>(t) * K];
            for (int k = 0; k < K; ++k) {
                g += static_cast<double>(wg[k]) * ar[k];
                u += static_cast<double>(wu[k]) * ar[k];
                sg += std::fabs(static_cast<double>(wg[k]) * ar[k]);
                su += std::fabs(static_cast<double>(wu[k]) * ar[k]);
            }
            g *= ts; u *= ts; sg *= ts; su *= ts;
            const double want = g / (1.0 + std::exp(-g)) * u;
            const double have = bf2f(got[static_cast<std::size_t>(t) * NI + r]);
            const double tol = 0.5 * 0.0078125 * std::fabs(want) + 2e-5 * (std::fabs(u) * sg * 1.1 + std::fabs(g / (1.0 + std::exp(-g))) * su) + 1e-30;
            const double err = std::fabs(have - want);
            if (!(err <= tol * 1.0001 + 1e-12)) {
                if (bad < 5) { std::printf("    swiglu: t=%d r=%d got %.6g want %.6g (|err| %.3g > tol %.3g)\n", t, r, have, want, err, tol); }
                ++bad;
            }
            worst = std::max(worst, err / (std::fabs(want) + 1e-30));
        }
    }
    ++g_cases;
    std::printf("[swiglu] %-7s %s NI=%4d K=%5d T=%3d wscale=%2.0f: %d bad (worst relative %.2e)  %s\n", fmt_name(fmt),
                route == 2 ? "frag   " : (bn == 128 ? "BN=128 " : "BN=256 "), NI, K, T, wscale, bad, worst, bad ? "RED" : "GREEN");
    if (bad) { ++g_fail; }
    return bad == 0;
}

}

int main() {
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("iq_gemm_fp8_cell on %s\n", prop.name);
    case_cvt();
    std::uint64_t seed = 1;
    for (int fmt = 0; fmt < 3; ++fmt) {
        for (int bn : {128, 256}) {
            run_plain(fmt, bn, 384, 512, 200, false, 1.0f, seed++, "plain");
            run_plain(fmt, bn, 384, 512, 200, false, 32.0f, seed++, "plain");
            run_plain(fmt, bn, 136, 256, 17, false, 32.0f, seed++, "plain-ragged");
        }
    }
    run_plain(iq::kFmtIq3S, 128, 128, 6144, 130, true, 32.0f, seed++, "tiled");
    run_plain(iq::kFmtIq3S, 256, 128, 6144, 260, true, 32.0f, seed++, "tiled");
    for (int fmt = 0; fmt < 3; ++fmt) {
        for (int bn : {128, 256}) {
            run_swiglu(fmt, bn, 192, 512, 200, 32.0f, seed++);
            run_swiglu(fmt, bn, 64, 256, 33, 32.0f, seed++);
        }
    }
    for (int fmt = 0; fmt < 3; ++fmt) {
        run_plain(fmt, 0, 384, 512, 200, false, 1.0f, seed++, "plain", 2);
        run_plain(fmt, 0, 384, 512, 200, false, 32.0f, seed++, "plain", 2);
        run_plain(fmt, 0, 136, 256, 17, false, 32.0f, seed++, "plain-ragged", 2);
        run_plain(fmt, 0, 200, 1024, 600, false, 32.0f, seed++, "plain-multi-tile", 2);
    }
    run_plain(iq::kFmtIq3S, 0, 128, 6144, 130, true, 32.0f, seed++, "tiled", 2);
    run_plain(iq::kFmtIq3S, 0, 128, 6144, 520, true, 32.0f, seed++, "tiled", 2);
    for (int fmt = 0; fmt < 3; ++fmt) {
        run_swiglu(fmt, 0, 192, 512, 200, 32.0f, seed++, 2);
        run_swiglu(fmt, 0, 64, 256, 33, 32.0f, seed++, 2);
        run_swiglu(fmt, 0, 96, 1024, 600, 32.0f, seed++, 2);
    }
    case_quant(512, 1, seed++, "T=1");
    case_quant(512, 16, seed++, "T=16");
    case_quant(512, 17, seed++, "pad rows");
    case_quant(5120, 130, seed++, "K=5120");
    case_quant(6144, 600, seed++, "K=6144");
    case_quant(17408, 33, seed++, "K=17408");
    std::printf("\n%d cases, %d failed -> %s\n", g_cases, g_fail, g_fail ? "RED" : "GREEN");
    return g_fail ? 1 : 0;
}
