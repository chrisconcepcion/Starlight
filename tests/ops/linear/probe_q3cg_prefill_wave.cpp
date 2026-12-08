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

struct Planes {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales;
    std::size_t code_row_bytes;
};

Planes make_q3_planes(int n, int k, std::mt19937& rng) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    Planes p;
    p.code_row_bytes = gpr * 24;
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
                std::vector<__nv_bfloat16>& out, void* wdev, void* xdev, void* odev) {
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
    w.qtype = QType::Q3G64_F16S;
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

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    std::mt19937 rng(3141592653u);

    struct Shape { int n, k, t; const char* tag; };
    const Shape shapes[] = {
        {2048, 5120, 280, "gdn qk half (guarded)"},
        {2048, 5120, 512, "gdn qk half (full)"},
        {6144, 5120, 280, "gdn vz/output half (guarded)"},
        {6144, 5120, 512, "gdn vz/output half (full)"},
    };

    for (const Shape& sh : shapes) {
        const Planes pl = make_q3_planes(sh.n, sh.k, rng);
        const auto xh = make_x(sh.k, sh.t, rng);
        DeviceBuf wdev(pl.codes.size() + pl.scales.size() * 2 + 256);
        DeviceBuf xdev(xh.size() * 2);
        DeviceBuf odev(static_cast<std::size_t>(sh.n) * sh.t * 2);

        unsetenv("STARLIGHT_Q3_PREFILL_WAVE");
        std::vector<__nv_bfloat16> a, b;
        run_linear(pl, xh, sh.n, sh.k, sh.t, a, wdev.p, xdev.p, odev.p);

        setenv("STARLIGHT_Q3_PREFILL_WAVE", "1", 1);
        run_linear(pl, xh, sh.n, sh.k, sh.t, b, wdev.p, xdev.p, odev.p);
        unsetenv("STARLIGHT_Q3_PREFILL_WAVE");

        double max_abs = 0.0;
        const std::size_t d = bitdiffs(a, b, &max_abs);
        const std::size_t za = count_zeros(a);
        const std::size_t zb = count_zeros(b);
        std::mt19937 ora(97u), orb(97u);
        const double wa = q3_oracle_worst(pl, xh, a, sh.n, sh.k, sh.t, ora, 4);
        const double wb = q3_oracle_worst(pl, xh, b, sh.n, sh.k, sh.t, orb, 4);
        if (d != 0) { ++g_red; }
        if (za != 0 || zb != 0) { ++g_red; }
        if (wa < 0 || wa > 0.01 || wb < 0 || wb > 0.01) { ++g_red; }
        std::printf(
            "PROBE %s n=%d k=%d T=%d: A(fix) vs B(wave) bitdiffs=%zu/%zu max_abs=%.4f "
            "%s | witness zeros A=%zu B=%zu %s | fp64 oracle worst A=%.4f%% B=%.4f%% "
            "(bf16 class)\n",
            sh.tag, sh.n, sh.k, sh.t, d, a.size(), max_abs,
            d == 0 ? "BIT-EXACT" : "RED",
            za, zb, (za == 0 && zb == 0) ? "NONZERO-GREEN" : "RED",
            wa * 100.0, wb * 100.0);
        std::fflush(stdout);
    }

    if (g_red != 0) {
        std::printf("SERVED-PATH PROBE RED — do not bank the wave arm\n");
        return 1;
    }
    std::printf("DONE probe_q3cg_prefill_wave — banner witness: the ACCEPT lines above "
                "(stderr) must show prefill_wave=off then prefill_wave=on at the same "
                "n/k/T\n");
    return 0;
}
