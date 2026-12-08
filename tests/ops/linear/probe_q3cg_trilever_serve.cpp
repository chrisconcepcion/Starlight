#include "core/tensor.h"
#include "starlight/ops/linear.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace opsns = starlight::ops;
namespace detail = starlight::ops::detail;
using starlight::Tensor;
using starlight::Weight;
using starlight::DType;
using starlight::QType;
using starlight::QuantLayout;

int g_red = 0;

struct Shape {
    int n;
    int k;
    int t;
    const char* tag;
};

struct Planes {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
    std::size_t code_row_bytes;
    std::size_t scale_row_u16;
};

Planes make_q3_planes(int n, int k, std::mt19937& rng) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    Planes p;
    p.code_row_bytes = gpr * 24;
    p.scale_row_u16  = gpr;
    p.codes.resize(static_cast<std::size_t>(n) * p.code_row_bytes);
    p.scales.resize(static_cast<std::size_t>(n) * gpr);
    for (auto& b : p.codes) { b = static_cast<std::uint8_t>(rng()); }
    for (auto& s : p.scales) {
        const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
        s = __half_as_ushort(__float2half_rn(f));
    }
    return p;
}

Planes make_q4_planes(int n, int k, std::mt19937& rng) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    Planes p;
    p.code_row_bytes = gpr * 32;
    p.scale_row_u16  = gpr;
    p.codes.resize(static_cast<std::size_t>(n) * p.code_row_bytes);
    p.scales.resize(static_cast<std::size_t>(n) * gpr);
    for (auto& b : p.codes) { b = static_cast<std::uint8_t>(rng()); }
    for (auto& s : p.scales) {
        const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
        s = __half_as_ushort(__float2half_rn(f));
    }
    return p;
}

std::vector<__nv_bfloat16> make_x(int k, int t, std::mt19937& rng) {
    std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
    for (auto& v : xh) {
        v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
    }
    return xh;
}

struct DeviceBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit DeviceBuf(std::size_t b) : bytes(b) {
        if (cudaMalloc(&p, b) != cudaSuccess) { std::printf("OOM %zu\n", b); std::exit(1); }
    }
    ~DeviceBuf() { if (p) { cudaFree(p); } }
};

void run_linear(const Planes& pl, const std::vector<__nv_bfloat16>& xh, int n, int k, int t,
                bool is_q4, std::vector<__nv_bfloat16>& out, void* wdev, void* xdev,
                void* odev) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    cudaMemcpy(wdev, pl.codes.data(), pl.codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(static_cast<std::uint8_t*>(wdev) + pl.codes.size(), pl.scales.data(),
               pl.scales.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(xdev, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(odev, 0xEE, static_cast<std::size_t>(n) * t * 2);

    Tensor x{};
    x.data = xdev;
    x.dtype = DType::BF16;
    x.ne[0] = k; x.ne[1] = t; x.ne[2] = 1; x.ne[3] = 1;
    x.nb[0] = 2; x.nb[1] = static_cast<std::int64_t>(k) * 2; x.nb[2] = x.nb[1] * t; x.nb[3] = x.nb[2];
    Tensor o{};
    o.data = odev;
    o.dtype = DType::BF16;
    o.ne[0] = n; o.ne[1] = t; o.ne[2] = 1; o.ne[3] = 1;
    o.nb[0] = 2; o.nb[1] = static_cast<std::int64_t>(n) * 2; o.nb[2] = o.nb[1] * t; o.nb[3] = o.nb[2];

    Weight w{};
    w.qtype = is_q4 ? QType::Q4G64_F16S : QType::Q3G64_F16S;
    w.qdata = wdev;
    w.scales = static_cast<const std::uint8_t*>(wdev) + pl.codes.size();
    w.n = n; w.k = k;
    w.shape[0] = n; w.shape[1] = k; w.shape[2] = 1; w.shape[3] = 1;
    w.padded_shape[0] = n; w.padded_shape[1] = k; w.padded_shape[2] = 1; w.padded_shape[3] = 1;
    w.ndim = 2;
    w.group = 64; w.group_size = 64;
    w.layout = QuantLayout::RowSplit;
    w.scale_dtype = DType::FP16;
    w.scale_ne[0] = static_cast<std::int32_t>(n * gpr);
    w.scale_nb[0] = static_cast<std::int64_t>(n * gpr) * 2;

    opsns::linear(x, w, o, nullptr);
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("RED linear() launch error: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    out.resize(static_cast<std::size_t>(n) * t);
    cudaMemcpy(out.data(), odev, out.size() * 2, cudaMemcpyDeviceToHost);
}

std::size_t bitdiffs(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                     double* max_abs) {
    std::size_t d = 0;
    *max_abs = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 2) != 0) {
            ++d;
            *max_abs = std::max(*max_abs, static_cast<double>(
                std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i]))));
        }
    }
    return d;
}

std::size_t count_zeros(const std::vector<__nv_bfloat16>& v) {
    const __nv_bfloat16 z = __float2bfloat16_rn(0.f);
    std::size_t c = 0;
    for (const auto& x : v) { if (std::memcmp(&x, &z, 2) == 0) { ++c; } }
    return c;
}

double q3_oracle_worst(const Planes& pl, const std::vector<__nv_bfloat16>& xh,
                       const std::vector<__nv_bfloat16>& out, int n, int k, int t,
                       std::mt19937& rng, int rows_to_sample) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    double worst = -1.0;
    for (int s = 0; s < rows_to_sample; ++s) {
        const int r = static_cast<int>(rng() % static_cast<unsigned>(n));
        for (int c = 0; c < t; ++c) {
            double acc = 0.0;
            for (std::size_t g = 0; g < gpr; ++g) {
                const float scale = __half2float(__ushort_as_half(
                    pl.scales[static_cast<std::size_t>(r) * gpr + g]));
                const std::uint8_t* cg = pl.codes.data() +
                    static_cast<std::size_t>(r) * pl.code_row_bytes + g * 24;
                for (int i = 0; i < 64; ++i) {
                    acc += static_cast<double>(detail::q3_decode_one(cg, i, scale)) *
                           static_cast<double>(
                               __bfloat162float(xh[static_cast<std::size_t>(c) * k + g * 64 + i]));
                }
            }
            const double denom = std::max(1.0, std::fabs(acc));
            const double e = std::fabs(static_cast<double>(
                __bfloat162float(out[static_cast<std::size_t>(c) * n + r])) - acc) / denom;
            worst = std::max(worst, e);
        }
    }
    return worst;
}

double q4_oracle_worst(const Planes& pl, const std::vector<__nv_bfloat16>& xh,
                       const std::vector<__nv_bfloat16>& out, int n, int k, int t,
                       std::mt19937& rng, int rows_to_sample) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    double worst = -1.0;
    for (int s = 0; s < rows_to_sample; ++s) {
        const int r = static_cast<int>(rng() % static_cast<unsigned>(n));
        for (int c = 0; c < t; ++c) {
            double acc = 0.0;
            for (std::size_t g = 0; g < gpr; ++g) {
                const float scale = __half2float(__ushort_as_half(
                    pl.scales[static_cast<std::size_t>(r) * gpr + g]));
                const std::uint8_t* cg = pl.codes.data() +
                    static_cast<std::size_t>(r) * pl.code_row_bytes + g * 32;
                for (int i = 0; i < 64; ++i) {
                    const std::uint8_t packed = cg[i / 2];
                    const int q = (i % 2 == 0) ? (packed & 0x0fu) : (packed >> 4);
                    const int qs = (q ^ 0x08) - 0x08;
                    acc += static_cast<double>(qs) * static_cast<double>(scale) *
                           static_cast<double>(
                               __bfloat162float(xh[static_cast<std::size_t>(c) * k + g * 64 + i]));
                }
            }
            const double denom = std::max(1.0, std::fabs(acc));
            const double e = std::fabs(static_cast<double>(
                __bfloat162float(out[static_cast<std::size_t>(c) * n + r])) - acc) / denom;
            worst = std::max(worst, e);
        }
    }
    return worst;
}

void set_env(const char* kv) {
    if (kv == nullptr) { return; }
    std::string s(kv);
    const std::size_t eq = s.find('=');
    setenv(s.substr(0, eq).c_str(), eq == std::string::npos ? "" : s.substr(eq + 1).c_str(), 1);
}

void clear_env(const char* name) { unsetenv(name); }

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    std::mt19937 rng(3141592653u);

    {
        const Shape shapes[] = {{2048, 5120, 4, "gdn qk"}, {3072, 5120, 4, "gdn vz/output"}};
        for (const Shape& sh : shapes) {
            const Planes pl = make_q3_planes(sh.n, sh.k, rng);
            const auto xh = make_x(sh.k, sh.t, rng);
            DeviceBuf wdev(pl.codes.size() + pl.scales.size() * 2 + 256);
            DeviceBuf xdev(xh.size() * 2);
            DeviceBuf odev(static_cast<std::size_t>(sh.n) * sh.t * 2);
            clear_env("STARLIGHT_Q3_PAIR_CROSS");
            std::vector<__nv_bfloat16> a, b4, b2;
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, a, wdev.p, xdev.p, odev.p);
            set_env("STARLIGHT_Q3_PAIR_CROSS=4");
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, b4, wdev.p, xdev.p, odev.p);
            set_env("STARLIGHT_Q3_PAIR_CROSS=2");
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, b2, wdev.p, xdev.p, odev.p);
            clear_env("STARLIGHT_Q3_PAIR_CROSS");

            double m1 = 0, m2 = 0;
            const std::size_t d4 = bitdiffs(a, b4, &m1);
            const std::size_t d2 = bitdiffs(a, b2, &m2);
            const double oa = q3_oracle_worst(pl, xh, a, sh.n, sh.k, sh.t, rng, 32);
            const double ob = q3_oracle_worst(pl, xh, b4, sh.n, sh.k, sh.t, rng, 32);
            const double zb = static_cast<double>(count_zeros(b4)) /
                              static_cast<double>(b4.size());
            std::printf("GDN n=%d k=%d T=%d: A-vs-CROSS4 bitdiffs=%zu/%zu (%.3f%%) max_abs=%.4f | "
                        "A-vs-CROSS2 bitdiffs=%zu/%zu | witness zeros=%.4f | oracle A=%.3f%% "
                        "CROSS4=%.3f%%\n",
                        sh.n, sh.k, sh.t, d4, a.size(),
                        100.0 * static_cast<double>(d4) / static_cast<double>(a.size()), m1,
                        d2, a.size(), zb, oa * 100.0, ob * 100.0);
            if (d4 == 0) { std::printf("NOTE GDN n=%d: CROSS4 bit-identical to A this run "
                                       "(association may cancel at greedy cells — legal)\n", sh.n); }
            if (oa > 0.02 || ob > 0.02) { std::printf("RED gdn oracle\n"); ++g_red; }
            if (zb > 0.05) { std::printf("RED gdn witness blind\n"); ++g_red; }
        }
    }

    {
        const Shape shapes[] = {{5120, 17408, 4, "wide gate (mlp/down)"},
                               {5120, 3072, 4, "wide secondary"}};
        for (const Shape& sh : shapes) {
            const Planes pl = make_q3_planes(sh.n, sh.k, rng);
            const auto xh = make_x(sh.k, sh.t, rng);
            DeviceBuf wdev(pl.codes.size() + pl.scales.size() * 2 + 256);
            DeviceBuf xdev(xh.size() * 2);
            DeviceBuf odev(static_cast<std::size_t>(sh.n) * sh.t * 2);
            clear_env("STARLIGHT_Q3_WIDE_TMA");
            clear_env("STARLIGHT_Q3_WIDE_KSC8");
            std::vector<__nv_bfloat16> a, b1, b2, b3;
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, a, wdev.p, xdev.p, odev.p);
            set_env("STARLIGHT_Q3_WIDE_TMA=1");
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, b1, wdev.p, xdev.p, odev.p);
            clear_env("STARLIGHT_Q3_WIDE_TMA");
            set_env("STARLIGHT_Q3_WIDE_KSC8=1");
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, b2, wdev.p, xdev.p, odev.p);
            set_env("STARLIGHT_Q3_WIDE_TMA=1");
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, b3, wdev.p, xdev.p, odev.p);
            clear_env("STARLIGHT_Q3_WIDE_TMA");
            clear_env("STARLIGHT_Q3_WIDE_KSC8");

            double m = 0;
            const std::size_t d_tma4 = bitdiffs(a, b1, &m);
            const std::size_t d_ksc8 = bitdiffs(a, b2, &m);
            const std::size_t d_tma8 = bitdiffs(b2, b3, &m);
            const double oa = q3_oracle_worst(pl, xh, a, sh.n, sh.k, sh.t, rng, 16);
            const double ob3 = q3_oracle_worst(pl, xh, b3, sh.n, sh.k, sh.t, rng, 16);
            std::printf("WIDE n=%d k=%d T=%d: TMA4-vs-A bitdiffs=%zu/%zu (law: 0) | "
                        "KSC8-vs-A bitdiffs=%zu/%zu (association) | TMA8-vs-KSC8 "
                        "bitdiffs=%zu/%zu (law: 0) | oracle A=%.3f%% KSC8TMA=%.3f%%\n",
                        sh.n, sh.k, sh.t, d_tma4, a.size(), d_ksc8, a.size(), d_tma8,
                        a.size(), oa * 100.0, ob3 * 100.0);
            if (d_tma4 != 0) { std::printf("RED wide TMA4 not bit-exact vs A\n"); ++g_red; }
            if (d_tma8 != 0) { std::printf("RED wide TMA8 not bit-exact vs KSC8\n"); ++g_red; }
            if (oa > 0.02 || ob3 > 0.02) { std::printf("RED wide oracle\n"); ++g_red; }
        }
        {
            const Shape sh{5120, 8704, 4, "wide k8704 fallback"};
            const Planes pl = make_q3_planes(sh.n, sh.k, rng);
            const auto xh = make_x(sh.k, sh.t, rng);
            DeviceBuf wdev(pl.codes.size() + pl.scales.size() * 2 + 256);
            DeviceBuf xdev(xh.size() * 2);
            DeviceBuf odev(static_cast<std::size_t>(sh.n) * sh.t * 2);
            clear_env("STARLIGHT_Q3_WIDE_TMA");
            clear_env("STARLIGHT_Q3_WIDE_KSC8");
            std::vector<__nv_bfloat16> a, b;
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, a, wdev.p, xdev.p, odev.p);
            set_env("STARLIGHT_Q3_WIDE_KSC8=1");
            run_linear(pl, xh, sh.n, sh.k, sh.t, false, b, wdev.p, xdev.p, odev.p);
            clear_env("STARLIGHT_Q3_WIDE_KSC8");
            double m = 0;
            const std::size_t d = bitdiffs(a, b, &m);
            std::printf("WIDE n=%d k=%d T=%d: KSC8-requested fallback-vs-A bitdiffs=%zu/%zu "
                        "(law: 0 — both served by KSC4; banner must print ksc8=fallback)\n",
                        sh.n, sh.k, sh.t, d, a.size());
            if (d != 0) { std::printf("RED k8704 fallback not bit-identical to A\n"); ++g_red; }
        }
    }

    {
        const Shape sh{17408, 5120, 4, "gate_up"};
        const Planes pl = make_q4_planes(sh.n, sh.k, rng);
        const auto xh = make_x(sh.k, sh.t, rng);
        DeviceBuf wdev(pl.codes.size() + pl.scales.size() * 2 + 256);
        DeviceBuf xdev(xh.size() * 2);
        DeviceBuf odev(static_cast<std::size_t>(sh.n) * sh.t * 2);
        clear_env("STARLIGHT_Q4_GATEUP_ROWS32");
        std::vector<__nv_bfloat16> a, b;
        run_linear(pl, xh, sh.n, sh.k, sh.t, true, a, wdev.p, xdev.p, odev.p);
        set_env("STARLIGHT_Q4_GATEUP_ROWS32=1");
        run_linear(pl, xh, sh.n, sh.k, sh.t, true, b, wdev.p, xdev.p, odev.p);
        clear_env("STARLIGHT_Q4_GATEUP_ROWS32");

        double m = 0;
        const std::size_t d = bitdiffs(a, b, &m);
        const double oa = q4_oracle_worst(pl, xh, a, sh.n, sh.k, sh.t, rng, 16);
        const double ob = q4_oracle_worst(pl, xh, b, sh.n, sh.k, sh.t, rng, 16);
        std::printf("Q4 n=%d k=%d T=%d: ROWS32-vs-small_t bitdiffs=%zu/%zu (law: 0) "
                    "max_abs=%.4f | oracle A=%.3f%% ROWS32=%.3f%%\n",
                    sh.n, sh.k, sh.t, d, a.size(), m, oa * 100.0, ob * 100.0);
        if (d != 0) { std::printf("RED q4 ROWS32 not bit-identical\n"); ++g_red; }
        if (oa > 0.02 || ob > 0.02) { std::printf("RED q4 oracle\n"); ++g_red; }
    }

    std::printf(g_red == 0 ? "PROBE GREEN — all served-path legs within their laws\n"
                           : "PROBE RED — %d law violations\n", g_red);
    return g_red == 0 ? 0 : 1;
}
