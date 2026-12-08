#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "slgguf/kernels/native_mmvq.hpp"
#include "bench_flush.h"
#include "dense_decode.h"

namespace bk = slgguf::kernels;
namespace nf = starlight::flash_next;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

static std::size_t blk_bytes(int type) { return type == 12 ? 144 : type == 13 ? 176 : 210; }
static const char* tname(int type) { return type == 12 ? "Q4_K" : type == 13 ? "Q5_K" : "Q6_K"; }

static std::mt19937_64 g_rng(0x9e3779b97f4a7c15ULL);
static hipStream_t g_st = nullptr;

static std::uint16_t rand_half() {
    const std::uint32_t r = static_cast<std::uint32_t>(g_rng());
    return static_cast<std::uint16_t>(((r & 1u) << 15) | ((8u + (r >> 1) % 10u) << 10) | ((r >> 8) & 0x3ffu));
}
static void put16(std::vector<std::uint8_t>& v, std::size_t o, std::uint16_t h) { std::memcpy(&v[o], &h, 2); }

static std::vector<std::uint8_t> make_weights(int type, int n_in, int n_out, int mode) {
    const std::size_t rb = std::size_t(n_in / 256) * blk_bytes(type);
    std::vector<std::uint8_t> w(rb * n_out);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = mode == 1 ? 0xff : mode == 2 ? 0x00 : static_cast<std::uint8_t>(g_rng());
    for (std::size_t b = 0; b < w.size() / blk_bytes(type); ++b) {
        const std::size_t o = b * blk_bytes(type);
        if (type == 14) {
            put16(w, o + 208, rand_half());
        } else {
            put16(w, o, rand_half());
            put16(w, o + 2, rand_half());
        }
    }
    return w;
}
static std::vector<std::uint8_t> make_q8(int n_in, int T, int mode) {
    const std::size_t nblk = std::size_t(n_in / 32) * T;
    std::vector<std::uint8_t> x(nblk * 36);
    for (std::size_t b = 0; b < nblk; ++b) {
        std::uint8_t* p = &x[b * 36];
        const std::uint16_t d = rand_half(), s = rand_half();
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &s, 2);
        for (int i = 0; i < 32; ++i) p[4 + i] = mode == 1 ? 0x80 : mode == 2 ? 0x7f : static_cast<std::uint8_t>(g_rng());
    }
    return x;
}
static std::vector<std::uint8_t> make_q8_quant(int n_in, int T) {
    std::vector<float> f(std::size_t(n_in) * T);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (std::size_t i = 0; i < f.size(); ++i) f[i] = nd(g_rng) * ((g_rng() % 97 == 0) ? 12.f : 1.f);
    float* df = nullptr;
    CK(hipMalloc(reinterpret_cast<void**>(&df), f.size() * 4));
    CK(hipMemcpy(df, f.data(), f.size() * 4, hipMemcpyHostToDevice));
    std::vector<std::uint8_t> x(bk::native_q8_1_bytes(n_in, T));
    void* dq = nullptr;
    CK(hipMalloc(&dq, x.size()));
    CK(hipDeviceSynchronize());
    bk::native_quantize_q8_1(df, dq, n_in, T, g_st);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(x.data(), dq, x.size(), hipMemcpyDeviceToHost));
    CK(hipFree(df));
    CK(hipFree(dq));
    x.resize(std::size_t(n_in / 32) * T * 36);
    return x;
}

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

template <class F> static double time_stream(int iters, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    for (int i = 0; i < 16; ++i) fn(i);
    CK(hipDeviceSynchronize());
    CK(hipEventRecord(e0, g_st));
    for (int i = 0; i < iters; ++i) fn(i);
    CK(hipEventRecord(e1, g_st));
    CK(hipEventSynchronize(e1));
    float ms = 0;
    CK(hipEventElapsedTime(&ms, e0, e1));
    CK(hipEventDestroy(e0));
    CK(hipEventDestroy(e1));
    return ms * 1000.0 / iters;
}

template <class F> static double time_cold(int reps, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(g_st);
        CK(hipEventRecord(e0, g_st));
        fn();
        CK(hipEventRecord(e1, g_st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(ms * 1000.0);
    }
    std::sort(v.begin(), v.end());
    CK(hipEventDestroy(e0));
    CK(hipEventDestroy(e1));
    return v[v.size() / 2];
}

struct Shape { int n_in, n_out; const char* what; };
static const Shape kShapes[] = {
    {2560, 10240, "qkv"}, {2560, 6144, "z / q6144"}, {4096, 2560, "ssm_out 4096"}, {6144, 2560, "ssm_out / o"}, {2560, 640, "shared 640"}, {2560, 12288, "qsa q"},
    {2560, 512, "k / v"}, {2560, 2048, "n_out 2048"}, {4096, 2048, "n_out 2048"}, {2560, 141312, "lm_head"},
    {256, 7, "tiny odd"}, {768, 513, "odd rows"}, {5120, 1025, "odd rows 5120"}, {2560, 3, "3 rows"},
};

static long g_cells = 0, g_bad = 0;
static int g_min_t = 2;
static int g_max_t = 4;

static std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }

static std::size_t compare_one(int type, int n_in, int n_out, int T, const std::vector<std::uint8_t>& w, const std::vector<std::uint8_t>& x, int fault, const char* tag) {
    std::uint8_t* dw = dalloc<std::uint8_t>(w.size());
    std::uint8_t* dx = dalloc<std::uint8_t>(x.size());
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, x.data(), x.size(), hipMemcpyHostToDevice));
    const std::size_t ny = std::size_t(n_out) * T;
    float* yd = dalloc<float>(ny);
    float* yc = dalloc<float>(ny);
    CK(hipMemset(yd, 0xff, ny * 4));
    CK(hipDeviceSynchronize());
    bk::native_mmvq(type, dw, dx, yd, n_in, n_out, T, g_st);
    CK(hipDeviceSynchronize());
    std::vector<float> ref(ny);
    CK(hipMemcpy(ref.data(), yd, ny * 4, hipMemcpyDeviceToHost));

    std::uint8_t* cw = dw;
    std::uint8_t* cx = dx;
    if (fault == 1) {
        cw = dalloc<std::uint8_t>(w.size());
        CK(hipMemcpy(cw, w.data(), w.size(), hipMemcpyHostToDevice));
        const std::uint8_t b = w[w.size() / 2] ^ 0x10;
        CK(hipMemcpy(cw + w.size() / 2, &b, 1, hipMemcpyHostToDevice));
    } else if (fault == 2) {
        cx = dalloc<std::uint8_t>(x.size());
        CK(hipMemcpy(cx, x.data(), x.size(), hipMemcpyHostToDevice));
        const std::size_t col = std::size_t(n_in / 32) * 36;
        CK(hipMemcpy(cx, x.data() + col, col, hipMemcpyHostToDevice));
        CK(hipMemcpy(cx + col, x.data(), col, hipMemcpyHostToDevice));
    }

    std::size_t bad = 0;
    for (int rows : {0, 1, 2, 4}) {
        CK(hipMemset(yc, 0xff, ny * 4));
        CK(hipDeviceSynchronize());
        const bool ok = nf::k::dense_kquant_mmvq_rows(rows, type, cw, cx, yc, n_in, n_out, T, g_st);
        CK(hipDeviceSynchronize());
        std::vector<float> got(ny);
        CK(hipMemcpy(got.data(), yc, ny * 4, hipMemcpyDeviceToHost));
        std::size_t nd = 0, first = 0;
        for (std::size_t i = 0; i < ny; ++i)
            if (!ok || std::memcmp(&got[i], &ref[i], 4) != 0) {
                if (!nd) first = i;
                ++nd;
            }
        ++g_cells;
        if (nd) {
            bad += nd;
            if (fault == 0) {
                std::printf("  FAIL %s %s n_in %d n_out %d T %d rows %d: %zu / %zu floats differ (first %zu: got %08x want %08x)%s\n", tname(type), tag, n_in, n_out, T, rows, nd, ny, first,
                            bits(got[first]), bits(ref[first]), ok ? "" : " (declined)");
                ++g_bad;
            }
        }
    }
    if (cw != dw) CK(hipFree(cw));
    if (cx != dx) CK(hipFree(cx));
    CK(hipFree(dw));
    CK(hipFree(dx));
    CK(hipFree(yd));
    CK(hipFree(yc));
    return bad;
}



int main(int argc, char** argv) {
    int reps = 15, fault = 0;
    bool quick = false, notime = false, sweep = false, timeonly = false, wave = false, wide = false;
    int wtype = 0;
    bool probe = false;
    int expect_mask = -1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fault") && i + 1 < argc) fault = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--notime")) notime = true;
        else if (!std::strcmp(argv[i], "--sweep")) sweep = true;
        else if (!std::strcmp(argv[i], "--wave")) wave = true;
        else if (!std::strcmp(argv[i], "--wide")) wide = true;
        else if (!std::strcmp(argv[i], "--probe")) probe = true;
        else if (!std::strcmp(argv[i], "--wtype") && i + 1 < argc) wtype = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--expect-wave-mask") && i + 1 < argc) expect_mask = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--timeonly")) timeonly = true;
    }
    if (expect_mask >= 0) { std::printf("kq_mmvq_test: --expect-wave-mask is not part of this build\n"); return 2; }
    if (!wide) setenv("STARLIGHT_FN_KQW", "0", 1);
    if (const char* sp = std::getenv("KQ_SPIN"); sp && sp[0] == '1') CK(hipSetDeviceFlags(hipDeviceScheduleSpin));
    bench_flush_init();
    CK(hipStreamCreateWithFlags(&g_st, hipStreamNonBlocking));
    {
        std::uint8_t* pw = dalloc<std::uint8_t>(210 * 4);
        std::uint8_t* px = dalloc<std::uint8_t>(36 * 8 * 4);
        float* py = dalloc<float>(4);
        CK(hipMemset(pw, 0, 210 * 4));
        CK(hipMemset(px, 0, 36 * 8 * 4));
        g_min_t = nf::k::dense_kquant_mmvq_rows(2, 14, pw, px, py, 256, 4, 1, g_st) ? 1 : 2;
        CK(hipDeviceSynchronize());
        CK(hipFree(pw)); CK(hipFree(px)); CK(hipFree(py));
        std::uint8_t* pw8 = dalloc<std::uint8_t>(210 * 4);
        std::uint8_t* px8 = dalloc<std::uint8_t>(std::size_t(36) * 8 * 8);
        float* py8 = dalloc<float>(4 * 8);
        CK(hipMemset(pw8, 0, 210 * 4));
        CK(hipMemset(px8, 0, std::size_t(36) * 8 * 8));
        g_max_t = nf::k::dense_kquant_mmvq_rows(2, 14, pw8, px8, py8, 256, 4, 8, g_st) ? 8 : 4;
        CK(hipDeviceSynchronize());
        CK(hipFree(pw8)); CK(hipFree(px8)); CK(hipFree(py8));
        std::printf("candidate takes T >= %d, T <= %d\n", g_min_t, g_max_t);
    }


    if (wave) { std::printf("kq_mmvq_test: --wave: the wave kernels are not part of this build\n"); return 2; }
    if (wide) { std::printf("kq_mmvq_test: --wide: the 5..8-row route is not part of this build\n"); return 2; }

    for (int n_in : {256, 2560, 4096})
        if (bk::native_q8_1_bytes(n_in, 4) != std::size_t(4) * (n_in / 32) * 36) {
            std::printf("FAIL: native_q8_1_bytes(%d, 4) = %zu, not 4 packed columns\n", n_in, bk::native_q8_1_bytes(n_in, 4));
            return 1;
        }


    if (sweep) {
        for (int type : {12, 14}) {
            for (int n_in : {2560, 6144}) {
                for (int n_out : {256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 3072, 3584, 4096, 5120, 6144, 8192}) {
                    const std::size_t wb = std::size_t(n_in / 256) * blk_bytes(type) * n_out;
                    std::uint8_t* dw = dalloc<std::uint8_t>(wb);
                    CK(hipMemset(dw, 0x33, wb));
                    std::uint8_t* dx = dalloc<std::uint8_t>(std::size_t(n_in / 32) * 36 * 4);
                    const auto hx = make_q8(n_in, 4, 0);
                    CK(hipMemcpy(dx, hx.data(), hx.size(), hipMemcpyHostToDevice));
                    float* dy = dalloc<float>(std::size_t(n_out) * 4);
                    CK(hipDeviceSynchronize());
                    const double td = time_cold(reps, [&] { bk::native_mmvq(type, dw, dx, dy, n_in, n_out, 4, g_st); });
                    double tr[3];
                    int ri = 0;
                    for (int rows : {1, 2, 4}) tr[ri++] = time_cold(reps, [&] { nf::k::dense_kquant_mmvq_rows(rows, type, dw, dx, dy, n_in, n_out, 4, g_st); });
                    std::printf("sweep %s n_in %4d n_out %5d (%5.1f MB): donor %6.1f | R1 %6.1f R2 %6.1f R4 %6.1f\n", tname(type), n_in, n_out, wb / 1e6, td, tr[0], tr[1], tr[2]);
                    CK(hipFree(dw));
                    CK(hipFree(dx));
                    CK(hipFree(dy));
                }
            }
        }
        return 0;
    }

    if (!timeonly) {
        float a = 1.0f, b = 1.0f;
        std::uint32_t u = bits(b) + 1;
        std::memcpy(&b, &u, 4);
        const bool detects = std::memcmp(&a, &b, 4) != 0;
        std::printf("control: comparator detects a one-ulp difference: %s\n", detects ? "yes" : "NO");
        if (!detects) return 1;
    }

    if (fault && !timeonly) {
        std::size_t total = 0;
        for (int type : {12, 13, 14}) {
            const auto w = make_weights(type, 2560, 640, 0);
            const auto x = make_q8(2560, 4, 0);
            const std::size_t d = compare_one(type, 2560, 640, 4, w, x, fault, "fault");
            std::printf("fault %d %s: %zu differing floats\n", fault, tname(type), d);
            total += d;
        }
        std::printf("fault %d: %zu differing floats in total (expect > 0) -> %s\n", fault, total, total ? "RED as designed" : "NOT RED (the cell is blind!)");
        return total ? 0 : 1;
    }

    if (!timeonly)
    for (int type : {12, 13, 14}) {
        const long bad0 = g_bad, cells0 = g_cells;
        for (const Shape& sh : kShapes) {
            if (quick && sh.n_out > 12288) continue;
            for (int T = g_min_t; T <= g_max_t; ++T) {
                const auto w = make_weights(type, sh.n_in, sh.n_out, 0);
                compare_one(type, sh.n_in, sh.n_out, T, w, make_q8(sh.n_in, T, 0), 0, "rand");
                compare_one(type, sh.n_in, sh.n_out, T, w, make_q8_quant(sh.n_in, T), 0, "quant");
                if (sh.n_out <= 12288) {
                    compare_one(type, sh.n_in, sh.n_out, T, make_weights(type, sh.n_in, sh.n_out, 1), make_q8(sh.n_in, T, 1), 0, "extreme-ff/-128");
                    compare_one(type, sh.n_in, sh.n_out, T, make_weights(type, sh.n_in, sh.n_out, 2), make_q8(sh.n_in, T, 2), 0, "extreme-00/+127");
                    compare_one(type, sh.n_in, sh.n_out, T, w, make_q8(sh.n_in, T, 1), 0, "extreme-rand/-128");
                }
            }
        }
        std::printf("%s: %ld launches compared, %ld differing\n", tname(type), g_cells - cells0, g_bad - bad0);
    }

    if (!notime) {
        std::printf("\ntimings (median of %d calls after a 256 MB clean-read cache flush, us; donor | candidate rows 1 / 2 / 4 | auto choice)\n", reps);
        static const Shape tshapes[] = {{2560, 10240, "qkv"}, {2560, 6144, "z / q6144"}, {6144, 2560, "ssm_out / o"}, {2560, 640, "shared 640"}, {2560, 12288, "qsa q"}, {2560, 512, "k / v"}, {2560, 2048, "n_out 2048"}, {4096, 2048, "n_out 2048"}, {2560, 141312, "lm_head"}};
        for (int type : {12, 13, 14}) {
            for (const Shape& sh : tshapes) {
                if (type != 14 && sh.n_out > 12288) continue;
                std::uint8_t* dw = dalloc<std::uint8_t>(std::size_t(sh.n_in / 256) * blk_bytes(type) * sh.n_out);
                const auto hw = make_weights(type, sh.n_in, std::min(sh.n_out, 4096), 0);
                for (std::size_t off = 0; off < std::size_t(sh.n_in / 256) * blk_bytes(type) * sh.n_out; off += hw.size())
                    CK(hipMemcpy(dw + off, hw.data(), std::min(hw.size(), std::size_t(sh.n_in / 256) * blk_bytes(type) * sh.n_out - off), hipMemcpyHostToDevice));
                std::uint8_t* dx = dalloc<std::uint8_t>(std::size_t(sh.n_in / 32) * 36 * 8);
                const auto hx = make_q8(sh.n_in, 8, 0);
                CK(hipMemcpy(dx, hx.data(), hx.size(), hipMemcpyHostToDevice));
                float* dy = dalloc<float>(std::size_t(sh.n_out) * 8);
                const double mb = double(std::size_t(sh.n_in / 256) * blk_bytes(type) * sh.n_out) / 1e6;
                for (int T = g_min_t; T <= g_max_t; ++T) {
                    const double td = time_cold(reps, [&] { bk::native_mmvq(type, dw, dx, dy, sh.n_in, sh.n_out, T, g_st); });
                    double tr[3];
                    int ri = 0;
                    for (int rows : {1, 2, 4}) tr[ri++] = time_cold(reps, [&] { nf::k::dense_kquant_mmvq_rows(rows, type, dw, dx, dy, sh.n_in, sh.n_out, T, g_st); });
                    const double ta = time_cold(reps, [&] { nf::k::dense_kquant_mmvq(type, dw, dx, dy, sh.n_in, sh.n_out, T, g_st); });
                    const double best = std::min({tr[0], tr[1], tr[2]});
                    std::printf("  %s %-10s n_in %4d n_out %6d (%6.1f MB) T %d: donor %7.1f | R1 %7.1f R2 %7.1f R4 %7.1f | auto %7.1f (%.2fx, %5.0f GB/s) best %.2fx\n", tname(type), sh.what, sh.n_in, sh.n_out, mb, T, td, tr[0], tr[1], tr[2], ta, td / ta, mb / ta * 1000.0, td / best);
                }
                CK(hipFree(dw));
                CK(hipFree(dx));
                CK(hipFree(dy));
            }
        }
    }

    std::printf("\nkq_mmvq_test: %ld launches compared, %ld differing -> %s\n", g_cells, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}
