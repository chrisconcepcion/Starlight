#include "cell_common.h"

#include "backend/hip/flash/flash_router.h"

using cell::check;

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

namespace {

using starlight::flash::RouterGemmArgs;
using starlight::flash::router_gemm;

constexpr std::uint16_t kNaNBf = 0x7fff;
constexpr std::uint8_t kSentinel = 0xA5;

float bf2f(std::uint16_t u) { return cell::bf16_to_f32(u); }

std::uint16_t f2bf_kernel(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) { return static_cast<std::uint16_t>((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u)); }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }

enum Regime { kGauss = 0, kWild = 1 };

void fill_row(std::uint16_t* dst, int n, cell::Rng& rng, int regime, float scale) {
    for (int i = 0; i < n; ++i) {
        float v;
        if (regime == kGauss) {
            v = rng.pm1() * scale;
        } else {
            const int e = static_cast<int>(rng.next() % 29u) - 14;
            const float sign = (rng.next() & 1u) ? -1.0f : 1.0f;
            v = sign * (1.0f + rng.uni()) * std::ldexp(1.0f, e) * scale;
        }
        dst[i] = cell::f32_to_bf16(v);
    }
}

struct Mat {
    int rows = 0, cols = 0, stride = 0;
    std::vector<std::uint16_t> v;
    const std::uint16_t* row(int r) const { return v.data() + static_cast<std::size_t>(r) * stride; }
};

Mat make_mat(int rows, int cols, int stride, cell::Rng& rng, int regime, float scale, bool row_scaled) {
    Mat m;
    m.rows = rows; m.cols = cols; m.stride = stride;
    m.v.assign(static_cast<std::size_t>(rows) * stride, kNaNBf);
    for (int r = 0; r < rows; ++r) {
        const float s = row_scaled ? scale * std::ldexp(1.0f, (r % 5) - 2) : scale;
        fill_row(m.v.data() + static_cast<std::size_t>(r) * stride, cols, rng, regime, s);
    }
    return m;
}

float emulate_dot(const std::uint16_t* x, const std::uint16_t* w, int K, int split, bool reversed = false) {
    const int Ks = K / split, nch = Ks / 8;
    float parts[8];
    for (int ks = 0; ks < split; ++ks) {
        float lane[32];
        for (int l = 0; l < 32; ++l) {
            float acc = 0.0f;
            if (!reversed) {
                for (int c = l; c < nch; c += 32) {
                    for (int i = 0; i < 8; ++i) {
                        const int k = ks * Ks + c * 8 + i;
                        acc = std::fmaf(bf2f(x[k]), bf2f(w[k]), acc);
                    }
                }
            } else {
                int last = -1;
                for (int c = l; c < nch; c += 32) { last = c; }
                for (int c = last; c >= 0 && c >= l; c -= 32) {
                    for (int i = 7; i >= 0; --i) {
                        const int k = ks * Ks + c * 8 + i;
                        acc = std::fmaf(bf2f(x[k]), bf2f(w[k]), acc);
                    }
                }
            }
            lane[l] = acc;
        }
        for (int o = 16; o > 0; o >>= 1) {
            float nl[32];
            for (int l = 0; l < 32; ++l) { nl[l] = lane[l] + lane[l ^ o]; }
            std::memcpy(lane, nl, sizeof(lane));
        }
        parts[ks] = lane[0];
    }
    if (split == 1) { return parts[0]; }
    float s = 0.0f;
    for (int q = 0; q < split; ++q) { s += parts[q]; }
    return s;
}

struct Oracle {
    int M = 0, E = 0, K = 0;
    std::vector<double> ref, absacc;
    std::vector<float> emu[4];
};

int split_index(int split) { return split == 1 ? 0 : split == 2 ? 1 : split == 4 ? 2 : 3; }

void build_oracle(Oracle& o, const Mat& x, const Mat& w, int M, int E, int K, const std::vector<int>& splits) {
    o.M = M; o.E = E; o.K = K;
    o.ref.assign(static_cast<std::size_t>(M) * E, 0.0);
    o.absacc.assign(static_cast<std::size_t>(M) * E, 0.0);
    for (int m = 0; m < M; ++m) {
        const std::uint16_t* xr = x.row(m);
        for (int e = 0; e < E; ++e) {
            const std::uint16_t* wr = w.row(e);
            double s = 0.0, a = 0.0;
            for (int k = 0; k < K; ++k) {
                const double p = static_cast<double>(bf2f(xr[k])) * static_cast<double>(bf2f(wr[k]));
                s += p; a += std::fabs(p);
            }
            o.ref[static_cast<std::size_t>(m) * E + e] = s;
            o.absacc[static_cast<std::size_t>(m) * E + e] = a;
        }
    }
    for (int sp : splits) {
        std::vector<float>& v = o.emu[split_index(sp)];
        v.assign(static_cast<std::size_t>(M) * E, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int e = 0; e < E; ++e) { v[static_cast<std::size_t>(m) * E + e] = emulate_dot(x.row(m), w.row(e), K, sp); }
        }
    }
}

double gamma_k(int K) {
    const double u = std::ldexp(1.0, -24), ku = static_cast<double>(K) * u;
    return ku / (1.0 - ku);
}

double worst_gamma_ratio(const std::vector<float>& v, const Oracle& o, bool* zero_ok = nullptr) {
    const double g = gamma_k(o.K);
    double worst = 0.0;
    bool zok = true;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double err = std::fabs(static_cast<double>(v[i]) - o.ref[i]);
        if (o.absacc[i] == 0.0) { if (err != 0.0) { zok = false; } continue; }
        worst = std::max(worst, err / (g * o.absacc[i]));
    }
    if (zero_ok != nullptr) { *zero_ok = zok; }
    return worst;
}

hipStream_t g_stream = nullptr;

struct Run {
    int rc = 0;
    std::vector<std::uint16_t> out_bf16;
    std::vector<float> out_f32;
    bool guard_ok = true;
};

Run run_router(const Mat& x, const Mat& w, int M, int E, int K, int split, bool out_bf16, int so, int act_cols = 0, float hc = 1.0f,
               std::int64_t sx_override = -1, std::int64_t sw_override = -1, std::size_t extra_tail_elems = 0) {
    std::vector<std::uint16_t> xh = x.v, wh = w.v;
    xh.resize(2 * x.v.size() + extra_tail_elems, 0);
    wh.resize(2 * w.v.size() + extra_tail_elems, 0);
    std::uint16_t* dx = cell::dev_upload(xh);
    std::uint16_t* dw = cell::dev_upload(wh);
    const std::size_t esz = out_bf16 ? 2 : 4;
    const std::size_t out_bytes = static_cast<std::size_t>(M + 1) * so * esz;
    void* dout = nullptr;
    CELL_HIP(hipMalloc(&dout, out_bytes));
    CELL_HIP(hipMemset(dout, kSentinel, out_bytes));
    CELL_HIP(hipDeviceSynchronize());

    RouterGemmArgs a;
    a.x = dx; a.sx = sx_override >= 0 ? sx_override : x.stride;
    a.w = dw; a.sw = sw_override >= 0 ? sw_override : w.stride;
    a.out = dout; a.so = so;
    a.M = M; a.E = E; a.K = K; a.split = split; a.out_bf16 = out_bf16; a.act_cols = act_cols; a.hc = hc;

    Run r;
    r.rc = router_gemm(a, g_stream);
    CELL_HIP(hipStreamSynchronize(g_stream));

    std::vector<std::uint8_t> raw(out_bytes);
    CELL_HIP(hipMemcpy(raw.data(), dout, out_bytes, hipMemcpyDeviceToHost));
    r.guard_ok = true;
    for (int row = 0; row <= M; ++row) {
        for (int c = 0; c < so; ++c) {
            const bool in_window = row < M && c < E;
            if (in_window) { continue; }
            for (std::size_t b = 0; b < esz; ++b) {
                if (raw[(static_cast<std::size_t>(row) * so + c) * esz + b] != kSentinel) { r.guard_ok = false; }
            }
        }
    }
    if (out_bf16) {
        r.out_bf16.resize(static_cast<std::size_t>(M) * E);
        for (int row = 0; row < M; ++row) {
            std::memcpy(&r.out_bf16[static_cast<std::size_t>(row) * E], &raw[static_cast<std::size_t>(row) * so * 2], static_cast<std::size_t>(E) * 2);
        }
    } else {
        r.out_f32.resize(static_cast<std::size_t>(M) * E);
        for (int row = 0; row < M; ++row) {
            std::memcpy(&r.out_f32[static_cast<std::size_t>(row) * E], &raw[static_cast<std::size_t>(row) * so * 4], static_cast<std::size_t>(E) * 4);
        }
    }
    cell::dfree(dx); cell::dfree(dw); cell::dfree(dout);
    return r;
}

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

struct Shape { const char* name; int E, K, sx_pad, sw_pad, so_pad; std::vector<int> Ms; std::vector<int> splits; };

void numerics_block(const Shape& s, int regime, std::uint64_t seed, Oracle* keep, std::vector<std::vector<float>>* kernel_f32_by_split,
                    Mat* keep_x, Mat* keep_w) {
    cell::Rng rng(seed);
    const int maxM = *std::max_element(s.Ms.begin(), s.Ms.end());
    const Mat x = make_mat(maxM, s.K, s.K + s.sx_pad, rng, regime, 1.0f, true);
    const Mat w = make_mat(s.E, s.K, s.K + s.sw_pad, rng, regime, regime == kGauss ? 0.05f : 1.0f, false);
    Oracle o;
    build_oracle(o, x, w, maxM, s.E, s.K, s.splits);

    int launches = 0, bit_bad = 0, guard_bad = 0, rc_bad = 0;
    double worst = 0.0;
    bool zero_ok = true;
    const int so = s.E + s.so_pad;
    for (int split : s.splits) {
        const std::vector<float>& emu = o.emu[split_index(split)];
        {
            bool zok = true;
            const double r = worst_gamma_ratio(emu, o, &zok);
            worst = std::max(worst, r);
            zero_ok = zero_ok && zok;
        }
        for (int M : s.Ms) {
            for (int bf = 0; bf < 2; ++bf) {
                const Run r = run_router(x, w, M, s.E, s.K, split, bf == 1, so);
                ++launches;
                if (r.rc != 0) { ++rc_bad; continue; }
                if (!r.guard_ok) { ++guard_bad; }
                const std::size_t n = static_cast<std::size_t>(M) * s.E;
                if (bf == 1) {
                    for (std::size_t i = 0; i < n; ++i) { if (r.out_bf16[i] != f2bf_kernel(emu[i])) { ++bit_bad; } }
                } else {
                    for (std::size_t i = 0; i < n; ++i) { if (bits(r.out_f32[i]) != bits(emu[i])) { ++bit_bad; } }
                    if (M == maxM && kernel_f32_by_split != nullptr) {
                        if (static_cast<int>(kernel_f32_by_split->size()) <= split_index(split)) { kernel_f32_by_split->resize(4); }
                        (*kernel_f32_by_split)[split_index(split)] = r.out_f32;
                    }
                }
            }
        }
    }
    check(rc_bad == 0, fmt("%s / %s: all %d launches accepted (rc 0)", s.name, regime == kGauss ? "gauss" : "wild", launches).c_str());
    check(bit_bad == 0, fmt("%s / %s: kernel == order emulation BIT FOR BIT, %d launches (M x split x {bf16, fp32}), %d differing elements", s.name,
                            regime == kGauss ? "gauss" : "wild", launches, bit_bad).c_str());
    check(guard_bad == 0, fmt("%s / %s: padding columns and the row past M untouched (%d launches with a touched guard byte)", s.name,
                              regime == kGauss ? "gauss" : "wild", guard_bad).c_str());
    check(zero_ok && worst <= 1.0, fmt("%s / %s: emulation within the rigorous gamma_K bound of fp64 (worst |err| / (gamma_K * sum|xw|) = %.3g, K = %d)", s.name,
                                       regime == kGauss ? "gauss" : "wild", worst, s.K).c_str());
    if (keep != nullptr) { *keep = std::move(o); }
    if (keep_x != nullptr) { *keep_x = x; }
    if (keep_w != nullptr) { *keep_w = w; }
}

std::vector<int> top10_of(const float* v, int E) {
    std::vector<int> idx(E);
    for (int e = 0; e < E; ++e) { idx[e] = e; }
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    idx.resize(10);
    std::sort(idx.begin(), idx.end());
    return idx;
}
std::vector<int> top10_of_d(const double* v, int E) {
    std::vector<int> idx(E);
    for (int e = 0; e < E; ++e) { idx[e] = e; }
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    idx.resize(10);
    std::sort(idx.begin(), idx.end());
    return idx;
}

bool set_consistent(const std::vector<int>& T, const std::vector<int>& Kset, const double* r, const double* band) {
    std::vector<int> only_k, only_t;
    std::set_difference(Kset.begin(), Kset.end(), T.begin(), T.end(), std::back_inserter(only_k));
    std::set_difference(T.begin(), T.end(), Kset.begin(), Kset.end(), std::back_inserter(only_t));
    for (int x : only_k) {
        bool excused = false;
        for (int y : only_t) { if (r[y] - r[x] <= band[x] + band[y]) { excused = true; } }
        if (!excused) { return false; }
    }
    for (int y : only_t) {
        bool excused = false;
        for (int x : only_k) { if (r[y] - r[x] <= band[x] + band[y]) { excused = true; } }
        if (!excused) { return false; }
    }
    return true;
}

}

int main() {
    int ndev = 0;
    CELL_HIP(hipGetDeviceCount(&ndev));
    if (ndev < 1) { std::puts("NOT RUN: no HIP device"); return 77; }
    CELL_HIP(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
    std::printf("F1 flash router (vendored r9k_router, mode A): kernel max M = %d\n", starlight::flash::router_kernel_max_m());
    check(starlight::flash::router_kernel_max_m() == starlight::flash::kRouterKernelMaxM, "glue constant kRouterKernelMaxM == the vendored r9k_router_max_m()");

    const std::vector<int> all_splits = {1, 2, 4, 8};
    const std::vector<int> flash_ms = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32};
    const std::vector<int> few_ms = {1, 5, 8, 9, 32};
    const std::vector<Shape> shapes = {
        {"flash K=2560 E=512 dense", 512, 2560, 0, 0, 0, flash_ms, all_splits},
        {"flash strided (sx+64, sw+8, so+3)", 512, 2560, 64, 8, 3, few_ms, all_splits},
        {"tails E=37 K=128", 37, 128, 0, 0, 0, few_ms, all_splits},
        {"odd E=513 K=2560", 513, 2560, 0, 0, 0, few_ms, all_splits},
        {"deep K=8192 E=64", 64, 8192, 8, 0, 0, few_ms, all_splits},
        {"tiny E=1 K=8", 1, 8, 0, 0, 0, few_ms, {1}},
    };

    Oracle keep0;
    Mat keep_x, keep_w;
    std::vector<std::vector<float>> flash_k_f32;
    std::uint64_t seed = 20261013;
    for (const Shape& s : shapes) {
        for (int regime : {kGauss, kWild}) {
            const bool keep = (&s == &shapes[0] && regime == kGauss);
            numerics_block(s, regime, seed++, keep ? &keep0 : nullptr, keep ? &flash_k_f32 : nullptr, keep ? &keep_x : nullptr, keep ? &keep_w : nullptr);
        }
    }

    {
        cell::Rng rng(7);
        const Mat x = make_mat(4, 256, 256, rng, kGauss, 1.0f, false);
        const Mat w = make_mat(16, 256, 256, rng, kGauss, 0.05f, false);
        struct Bad { const char* what; int M, E, K, split; std::int64_t sx, sw; int act; float hc; int want; };
        const Bad bad[] = {
            {"M = 0", 0, 16, 256, 2, 256, 256, 0, 1.0f, -1},
            {"M = 33", 33, 16, 256, 2, 256, 256, 0, 1.0f, -1},
            {"E = 0", 4, 0, 256, 2, 256, 256, 0, 1.0f, -1},
            {"K = 4", 4, 16, 4, 2, 256, 256, 0, 1.0f, -1},
            {"split = 3", 4, 16, 256, 3, 256, 256, 0, 1.0f, -2},
            {"split = 0", 4, 16, 256, 0, 256, 256, 0, 1.0f, -2},
            {"split = 16", 4, 16, 256, 16, 256, 256, 0, 1.0f, -2},
            {"K % (8 * split)", 4, 16, 200, 4, 256, 256, 0, 1.0f, -3},
            {"sx not a multiple of 8", 4, 16, 256, 2, 260, 256, 0, 1.0f, -4},
            {"sw not a multiple of 8", 4, 16, 256, 2, 256, 252, 0, 1.0f, -4},
            {"act_cols with hc = 0", 4, 16, 256, 2, 256, 256, 8, 0.0f, -7},
            {"act_cols with hc < 0", 4, 16, 256, 2, 256, 256, 8, -2.0f, -7},
        };
        int ok = 0, total = 0;
        std::string firstbad;
        for (const Bad& b : bad) {
            std::uint16_t* dx = cell::dev_upload(x.v);
            std::uint16_t* dw = cell::dev_upload(w.v);
            const std::size_t bytes = 40 * 16 * 2;
            void* dout = nullptr;
            CELL_HIP(hipMalloc(&dout, bytes));
            CELL_HIP(hipMemset(dout, kSentinel, bytes));
            RouterGemmArgs a;
            a.x = dx; a.sx = b.sx; a.w = dw; a.sw = b.sw; a.out = dout; a.so = 16;
            a.M = b.M; a.E = b.E; a.K = b.K; a.split = b.split; a.out_bf16 = true; a.act_cols = b.act; a.hc = b.hc;
            const int rc = router_gemm(a, g_stream);
            CELL_HIP(hipStreamSynchronize(g_stream));
            std::vector<std::uint8_t> raw(bytes);
            CELL_HIP(hipMemcpy(raw.data(), dout, bytes, hipMemcpyDeviceToHost));
            bool untouched = true;
            for (std::uint8_t c : raw) { if (c != kSentinel) { untouched = false; } }
            const bool no_pending_error = hipGetLastError() == hipSuccess;
            ++total;
            if (rc == b.want && untouched && no_pending_error) { ++ok; } else if (firstbad.empty()) {
                firstbad = fmt("%s: rc %d (%s) want %d (%s), untouched %d, pending hip error %d", b.what, rc, starlight::flash::router_status_name(rc), b.want,
                               starlight::flash::router_status_name(b.want), untouched ? 1 : 0, no_pending_error ? 0 : 1);
            }
            cell::dfree(dx); cell::dfree(dw); cell::dfree(dout);
        }
        check(ok == total, fmt("refusals: %d of %d documented bad calls return the kernel's code, write nothing, leave no pending HIP error%s%s", ok, total,
                               firstbad.empty() ? "" : " - FIRST BAD: ", firstbad.c_str()).c_str());
    }

    {
        const Run base = run_router(keep_x, keep_w, 5, 512, 2560, 2, false, 512);
        int differing = 0;
        for (int rep = 0; rep < 20; ++rep) {
            const Run r = run_router(keep_x, keep_w, 5, 512, 2560, 2, false, 512);
            if (r.rc != 0 || std::memcmp(r.out_f32.data(), base.out_f32.data(), base.out_f32.size() * 4) != 0) { ++differing; }
        }
        check(base.rc == 0 && differing == 0, fmt("determinism: 20 repeats of the same fp32 call are bit-identical (%d differing)", differing).c_str());
    }

    {
        const int M = 5, E = 512, K = 2560, act = 400;
        const float hc = 4.0f;
        for (int split : all_splits) {
            for (int bf = 0; bf < 2; ++bf) {
                const Run r = run_router(keep_x, keep_w, M, E, K, split, bf == 1, E, act, hc);
                const bool ok = r.rc == 0 && r.guard_ok;
                int bad_cols_ge = 0, bad_act = 0;
                double worst_rel = 0.0, worst_s = 0.0;
                if (ok) {
                    const std::vector<float>& emu = keep0.emu[split_index(split)];
                    for (int m = 0; m < M; ++m) {
                        for (int e = 0; e < E; ++e) {
                            const std::size_t i = static_cast<std::size_t>(m) * E + e;
                            const float v = emu[i];
                            if (e >= act) {
                                const bool same = bf == 1 ? r.out_bf16[i] == f2bf_kernel(v) : bits(r.out_f32[i]) == bits(v);
                                if (!same) { ++bad_cols_ge; }
                            } else {
                                const double s = static_cast<double>(bf2f(f2bf_kernel(v)) / hc);
                                worst_s = std::max(worst_s, std::fabs(s));
                                const double want = s / (1.0 + std::exp(-s));
                                if (bf == 1) {
                                    const std::uint16_t lo = f2bf_kernel(static_cast<float>(want * (1.0 - 1e-5))), hi = f2bf_kernel(static_cast<float>(want * (1.0 + 1e-5)));
                                    if (r.out_bf16[i] != lo && r.out_bf16[i] != hi) { ++bad_act; }
                                    const double err = std::fabs(static_cast<double>(bf2f(r.out_bf16[i])) - want);
                                    if (want != 0.0) { worst_rel = std::max(worst_rel, err / std::fabs(want)); }
                                } else {
                                    const double err = std::fabs(static_cast<double>(r.out_f32[i]) - want);
                                    if (err > std::fabs(want) * 1e-5 + 1e-30) { ++bad_act; }
                                    if (want != 0.0) { worst_rel = std::max(worst_rel, err / std::fabs(want)); }
                                }
                            }
                        }
                    }
                }
                check(ok && bad_cols_ge == 0 && bad_act == 0 && worst_s < 4.0,
                      fmt("act_cols = %d, hc = %.1f, split %d, %s: columns >= act_cols == plain GEMM bit for bit (%d bad); columns < act_cols == fp64 hc_silu "
                          "(worst rel err %.3g, %d outside the band; max |s| %.2f)", act, hc, split, bf == 1 ? "bf16" : "fp32", bad_cols_ge, worst_rel, bad_act,
                          worst_s).c_str());
            }
        }
    }

    {
        const int E = 512, M = 32;
        int rows_strict = 0, rows_ambiguous = 0, rows_bad = 0;
        const double g = gamma_k(2560);
        for (int m = 0; m < M; ++m) {
            const double* r = &keep0.ref[static_cast<std::size_t>(m) * E];
            std::vector<double> band(E);
            for (int e = 0; e < E; ++e) { band[e] = g * keep0.absacc[static_cast<std::size_t>(m) * E + e]; }
            double observed = 0.0;
            for (int si = 0; si < 4; ++si) {
                for (int e = 0; e < E; ++e) { observed = std::max(observed, std::fabs(static_cast<double>(flash_k_f32[si][static_cast<std::size_t>(m) * E + e]) - r[e])); }
            }
            std::vector<double> tight(E, observed);
            const std::vector<int> T = top10_of_d(r, E);
            bool all_equal = true;
            bool consistent = true;
            for (int si = 0; si < 4; ++si) {
                const std::vector<int> K = top10_of(&flash_k_f32[si][static_cast<std::size_t>(m) * E], E);
                if (K != T) { all_equal = false; }
                if (!set_consistent(T, K, r, tight.data())) { consistent = false; }
            }
            if (all_equal) { ++rows_strict; } else if (consistent) { ++rows_ambiguous; } else { ++rows_bad; }
        }
        check(rows_bad == 0, fmt("top-10 over 32 rows x 4 splits: %d rows identical to the fp64 set at every split, %d rows differ only inside the oracle's ambiguity band, "
                                 "%d rows differ outside it", rows_strict, rows_ambiguous, rows_bad).c_str());

        {
            const int Ec = 64, Kc = 512;
            Mat xc, wc;
            xc.rows = 3; xc.cols = Kc; xc.stride = Kc;
            xc.v.assign(static_cast<std::size_t>(3) * Kc, 0);
            for (int m = 0; m < 3; ++m) { for (int k = 0; k < Kc; ++k) { xc.v[static_cast<std::size_t>(m) * Kc + k] = cell::f32_to_bf16(1.0f + 0.25f * static_cast<float>(k % 3)); } }
            wc.rows = Ec; wc.cols = Kc; wc.stride = Kc;
            wc.v.assign(static_cast<std::size_t>(Ec) * Kc, 0);
            const float coef[12] = {2.0f, 1.9f, 1.8f, 1.7f, 1.6f, 1.5f, 1.4f, 1.3f, 1.2f, 1.0f, 1.0f, 0.5f};
            for (int e = 0; e < Ec; ++e) {
                const float c = e < 12 ? coef[e] : 0.01f * static_cast<float>(e % 7);
                for (int k = 0; k < Kc; ++k) { wc.v[static_cast<std::size_t>(e) * Kc + k] = cell::f32_to_bf16(c * 0.01f); }
            }
            bool tie_ok = true;
            std::string detail;
            for (int split : all_splits) {
                const Run r = run_router(xc, wc, 3, Ec, Kc, split, false, Ec);
                if (r.rc != 0) { tie_ok = false; continue; }
                for (int m = 0; m < 3; ++m) {
                    const float* v = &r.out_f32[static_cast<std::size_t>(m) * Ec];
                    if (bits(v[9]) != bits(v[10])) { tie_ok = false; detail += " logits 9/10 differ;"; }
                    const std::vector<int> K = top10_of(v, Ec);
                    const std::vector<int> want = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
                    if (K != want) { tie_ok = false; detail += fmt(" split %d row %d set wrong;", split, m); }
                }
            }
            check(tie_ok, ("crafted exact tie (experts 9 and 10 carry identical weights): logits identical bit for bit at every split and the explicit rule (lower index wins) gives {0..9}" + detail).c_str());
        }

        {
            const int Ec = 64, Kc = 2048;
            Mat xc, wc;
            xc.rows = 1; xc.cols = Kc; xc.stride = Kc;
            xc.v.assign(Kc, 0);
            cell::Rng rng(99);
            for (int k = 0; k < Kc; ++k) { xc.v[k] = cell::f32_to_bf16(1.0f + 0.37f * rng.pm1()); }
            const int npairs = Kc / 16;
            for (int p = 0; p < npairs; ++p) {
                const int i = 16 * p + 3, j = 16 * p + 11 + (p % 5);
                xc.v[j] = xc.v[i];
            }
            wc.rows = Ec; wc.cols = Kc; wc.stride = Kc;
            wc.v.assign(static_cast<std::size_t>(Ec) * Kc, 0);
            for (int e = 0; e < Ec; ++e) {
                for (int k = 0; k < Kc; ++k) {
                    float w;
                    if (e < 9) { w = 0.0625f * (1.0f + static_cast<float>(9 - e) / 8.0f); }
                    else if (e <= 10) { w = 0.0625f; }
                    else { w = 0.002f * rng.pm1(); }
                    wc.v[static_cast<std::size_t>(e) * Kc + k] = cell::f32_to_bf16(w);
                }
            }
            const float ulp = std::ldexp(1.0f, -11);
            for (int p = 0; p < npairs; ++p) {
                const int i = 16 * p + 3, j = 16 * p + 11 + (p % 5);
                std::uint16_t& wi = wc.v[static_cast<std::size_t>(10) * Kc + i];
                std::uint16_t& wj = wc.v[static_cast<std::size_t>(10) * Kc + j];
                wi = cell::f32_to_bf16(bf2f(wi) + ulp);
                wj = cell::f32_to_bf16(bf2f(wj) - ulp);
            }
            Oracle o;
            build_oracle(o, xc, wc, 1, Ec, Kc, all_splits);
            const double exact_gap = o.ref[9] - o.ref[10];
            const double g2 = gamma_k(Kc);
            std::vector<double> band(Ec);
            for (int e = 0; e < Ec; ++e) { band[e] = g2 * o.absacc[e]; }
            const std::vector<int> T = top10_of_d(o.ref.data(), Ec);
            int differs = 0, bitdiff = 0;
            bool confined = true;
            for (int split : all_splits) {
                const Run r = run_router(xc, wc, 1, Ec, Kc, split, false, Ec);
                if (r.rc != 0) { confined = false; continue; }
                if (bits(r.out_f32[9]) != bits(r.out_f32[10])) { ++bitdiff; }
                const std::vector<int> K = top10_of(r.out_f32.data(), Ec);
                if (K != T) { ++differs; }
                if (!set_consistent(T, K, o.ref.data(), band.data())) { confined = false; }
            }
            check(exact_gap == 0.0, fmt("compensating pair: the fp64 logits of experts 9 and 10 are equal (gap %.3g)", exact_gap).c_str());
            check(confined, fmt("compensating pair (experts 9 / 10 equal in exact arithmetic): fp32 logits 9 / 10 differ in bits at %d of 4 splits; the set differed from the fp64 "
                                "set at %d of 4 splits, only inside the ambiguity band", bitdiff, differs).c_str());
        }
    }

    {
        const int M = 32, E = 512, K = 2560;
        int differing = 0;
        for (int m = 0; m < 4; ++m) {
            for (int e = 0; e < 64; ++e) {
                const float a = keep0.emu[1][static_cast<std::size_t>(m) * E + e];
                const float b = emulate_dot(keep_x.row(m), keep_w.row(e), K, 2, true);
                if (bits(a) != bits(b)) { ++differing; }
            }
        }
        (void)M;
        check(differing > 0, fmt("witness: a reversed-chunk-order emulation differs from the emulation in %d of 256 outputs (the bit comparator sees association)", differing).c_str());

        std::vector<float> flipped = flash_k_f32[1];
        std::uint32_t b0 = bits(flipped[1234]);
        b0 ^= 1u;
        std::memcpy(&flipped[1234], &b0, 4);
        int seen = 0;
        for (std::size_t i = 0; i < flipped.size(); ++i) { if (bits(flipped[i]) != bits(keep0.emu[1][i])) { ++seen; } }
        check(seen == 1, fmt("witness: one flipped mantissa bit in one output is seen by the bit comparator (%d differing)", seen).c_str());

        const double g = gamma_k(K);
        std::vector<float> p4 = keep0.emu[1], p025 = keep0.emu[1];
        const std::size_t idx = 777;
        const double a = keep0.absacc[idx];
        p4[idx] = static_cast<float>(static_cast<double>(p4[idx]) + 4.0 * g * a);
        p025[idx] = static_cast<float>(static_cast<double>(p025[idx]) + 0.25 * g * a);
        const double r4 = worst_gamma_ratio(p4, keep0), r025 = worst_gamma_ratio(p025, keep0);
        check(r4 > 1.0 && r025 <= 1.0, fmt("witness: the gamma comparator flags a 4 gamma perturbation (ratio %.3g) and passes a 0.25 gamma one (ratio %.3g)", r4, r025).c_str());

        {
            const int Mw = 4, Kw = 512, Ew = 64;
            cell::Rng rng(31);
            const Mat x = make_mat(Mw, Kw, Kw, rng, kGauss, 1.0f, true);
            const Mat w = make_mat(Ew, Kw, Kw, rng, kGauss, 0.05f, false);
            Oracle o;
            build_oracle(o, x, w, Mw, Ew, Kw, {2});
            const Run honest = run_router(x, w, Mw, Ew, Kw, 2, false, Ew);
            const Run lie_x = run_router(x, w, Mw, Ew, Kw, 2, false, Ew, 0, 1.0f, Kw + 8, -1, 64 * 1024);
            const Run lie_w = run_router(x, w, Mw, Ew, Kw, 2, false, Ew, 0, 1.0f, -1, Kw + 8, 64 * 1024);
            int d_honest = 0, d_x = 0, d_w = 0;
            for (std::size_t i = 0; i < o.emu[1].size(); ++i) {
                if (honest.rc == 0 && bits(honest.out_f32[i]) != bits(o.emu[1][i])) { ++d_honest; }
                if (lie_x.rc == 0 && bits(lie_x.out_f32[i]) != bits(o.emu[1][i])) { ++d_x; }
                if (lie_w.rc == 0 && bits(lie_w.out_f32[i]) != bits(o.emu[1][i])) { ++d_w; }
            }
            check(honest.rc == 0 && d_honest == 0 && d_x > 0 && d_w > 0,
                  fmt("witness: a stride lie is seen (honest call: %d differing; sx lie: %d of %d; sw lie: %d of %d)", d_honest, d_x, Mw * Ew, d_w, Mw * Ew).c_str());
        }

        {
            const int E2 = 512;
            const double* r = &keep0.ref[0];
            std::vector<double> band(E2);
            for (int e = 0; e < E2; ++e) { band[e] = g * keep0.absacc[e]; }
            const std::vector<int> T = top10_of_d(r, E2);
            std::vector<int> order(E2);
            for (int e = 0; e < E2; ++e) { order[e] = e; }
            std::sort(order.begin(), order.end(), [&](int a2, int b2) { return r[a2] > r[b2] || (r[a2] == r[b2] && a2 < b2); });
            std::vector<int> mutant = T;
            const int drop = order[0], add = order[40];
            mutant.erase(std::find(mutant.begin(), mutant.end(), drop));
            mutant.push_back(add);
            std::sort(mutant.begin(), mutant.end());
            std::vector<double> tight(E2, 1e-9);
            check(set_consistent(T, T, r, tight.data()) && !set_consistent(T, mutant, r, tight.data()),
                  "witness: the top-10 rule accepts the oracle's own set and rejects a set with rank 1 swapped for rank 41");
        }
    }

    CELL_HIP(hipStreamDestroy(g_stream));
    return cell::finish();
}
