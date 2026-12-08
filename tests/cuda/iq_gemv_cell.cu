#include "ops/linear/iq/iq_format.h"
#include "ops/linear/iq/iq_gemv.cuh"
#include "ops/linear/iq/iq_mma.cuh"
#include "ops/linear/iq/iq_wide.cuh"

#include "core/tensor.h"
#include "targets/qwen3_6_27b/impl/load/ggml_shard.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::ops::detail;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                               \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

struct Golden {
    int type = 0;
    int n = 0, k = 0, block_bytes = 0;
    std::vector<std::uint8_t> blocks;
    std::vector<float> deq;
    std::string path;
    QType qtype() const { return type == 0 ? QType::IQ4_XS : (type == 1 ? QType::IQ3_S : QType::IQ3_XXS); }
    const char* name() const { return type == 0 ? "IQ4_XS" : (type == 1 ? "IQ3_S" : "IQ3_XXS"); }
};

bool load_golden(const char* path, Golden& g) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return false; }
    char magic[4];
    std::uint32_t hdr[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "IQG1", 4) != 0 || std::fread(hdr, 4, 4, f) != 4) {
        std::fprintf(stderr, "bad golden header %s\n", path);
        std::fclose(f);
        return false;
    }
    g.type = static_cast<int>(hdr[0]); g.n = static_cast<int>(hdr[1]); g.k = static_cast<int>(hdr[2]); g.block_bytes = static_cast<int>(hdr[3]);
    g.blocks.resize(static_cast<std::size_t>(g.n) * (g.k / 256) * g.block_bytes);
    g.deq.resize(static_cast<std::size_t>(g.n) * g.k);
    const bool ok = std::fread(g.blocks.data(), 1, g.blocks.size(), f) == g.blocks.size() &&
                    std::fread(g.deq.data(), 4, g.deq.size(), f) == g.deq.size();
    std::fclose(f);
    g.path = path;
    return ok;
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

struct Lcg {
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    float next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const float u = static_cast<float>((s >> 40) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
        return (s >> 63) ? u * std::fabs(u) * 4.0f : u;
    }
};

struct QBlock { float d; std::int8_t q[32]; };
QBlock quantize_block(const float* f) {
    QBlock b;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(f[i])); }
    b.d = amax / 127.0f;
    for (int i = 0; i < 32; ++i) { b.q[i] = static_cast<std::int8_t>(amax == 0.0f ? 0 : static_cast<int>(std::round(f[i] / b.d))); }
    return b;
}

std::vector<QBlock> quantize_row(const float* x, int k, bool wide256) {
    std::vector<QBlock> qb(k / 32);
    if (!wide256) {
        for (int b = 0; b < k / 32; ++b) { qb[b] = quantize_block(x + b * 32); }
        return qb;
    }
    for (int sbk = 0; sbk < k / 256; ++sbk) {
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) { amax = std::max(amax, std::fabs(x[sbk * 256 + i])); }
        const float d = amax / 127.0f;
        for (int j = 0; j < 8; ++j) {
            QBlock& b = qb[sbk * 8 + j];
            b.d = d;
            for (int i = 0; i < 32; ++i) { b.q[i] = static_cast<std::int8_t>(amax == 0.0f ? 0 : static_cast<int>(std::round(x[sbk * 256 + j * 32 + i] / d))); }
        }
    }
    return qb;
}
bool ref_wide(int fmt, int ns, int n_rows, int k, int t, int tt) {
    const int sms = starlight::ops::detail::iq::plan_sms();
    const int w   = starlight::ops::detail::iq::wide_slice_width(ns, n_rows, k, sms);
    const int c0  = (tt / w) * w;
    return starlight::ops::detail::iq::wide_selected(fmt, ns, n_rows, k, std::min(w, t - c0), sms);
}

void ref_product(const float* wrow, const std::vector<QBlock>& qb, int k, double& y, double& scale) {
    y = 0.0;
    scale = 0.0;
    for (int b = 0; b < k / 32; ++b) {
        double s = 0.0, sa = 0.0;
        for (int i = 0; i < 32; ++i) {
            const double term = static_cast<double>(qb[b].q[i]) * static_cast<double>(wrow[b * 32 + i]);
            s += term;
            sa += std::fabs(term);
        }
        y += static_cast<double>(qb[b].d) * s;
        scale += static_cast<double>(qb[b].d) * sa;
    }
}

void tiled_v_permute(const std::vector<float>& x_engine, std::vector<float>& x_gguf, int k) {
    const int heads = k / 128, nvk = 3, nk = heads / nvk;
    x_gguf.resize(k);
    for (int hp = 0; hp < heads; ++hp) {
        const int he = (hp % nk) * nvk + hp / nk;
        for (int i = 0; i < 128; ++i) { x_gguf[hp * 128 + i] = x_engine[he * 128 + i]; }
    }
}

Weight make_weight(const void* dev, std::uint64_t bytes, QType qt, int n, int k, QuantLayout layout) {
    Weight w{};
    w.payload = dev;
    w.payload_bytes = bytes;
    w.qtype = qt;
    w.layout = layout;
    w.group_size = 256;
    w.qdata = dev;
    w.n = n;
    w.k = k;
    w.group = 256;
    w.ndim = 2;
    w.shape[0] = n; w.shape[1] = k;
    w.padded_shape[0] = n; w.padded_shape[1] = k;
    return w;
}

int g_fail = 0, g_cases = 0;

bool g_print_hash = false;
std::uint64_t g_hash = 1469598103934665603ULL;
inline void hash16(std::uint16_t v) {
    g_hash = (g_hash ^ (v & 0xFFU)) * 1099511628211ULL;
    g_hash = (g_hash ^ (v >> 8)) * 1099511628211ULL;
}

void report(bool ok, const std::string& what, double worst, double bound) {
    ++g_cases;
    if (!ok) { ++g_fail; }
    if (g_print_hash) {
        std::printf("  %-4s %-66s worst %.3e  bound %.3e  hash %016llx\n", ok ? "ok" : "FAIL", what.c_str(), worst, bound,
                    static_cast<unsigned long long>(g_hash));
        g_hash = 1469598103934665603ULL;
        return;
    }
    std::printf("  %-4s %-66s worst %.3e  bound %.3e\n", ok ? "ok" : "FAIL", what.c_str(), worst, bound);
}

bool close_bf16(std::uint16_t gpu, double ref, double scale, double& worst, double& bound) {
    hash16(gpu);
    const double tol = 4e-3 * scale + std::fabs(ref) / 128.0 + 1e-12;
    const double err = std::fabs(static_cast<double>(bf2f(gpu)) - ref);
    worst = std::max(worst, err / tol);
    bound = 1.0;
    return err <= tol;
}

struct DeviceBuf {
    void* p = nullptr;
    explicit DeviceBuf(std::size_t bytes) { CK(cudaMalloc(&p, bytes)); CK(cudaMemset(p, 0, bytes)); }
    ~DeviceBuf() { if (p) { (void)cudaFree(p); } }
    DeviceBuf(const DeviceBuf&) = delete;
};

struct GuardedBuf {
    static constexpr std::size_t kGuard = std::size_t{1} << 20;
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit GuardedBuf(std::size_t n) : bytes(n) {
        CK(cudaMalloc(&p, n + kGuard));
        CK(cudaMemset(p, 0, n));
        CK(cudaMemset(static_cast<std::uint8_t*>(p) + n, 0xA5, kGuard));
    }
    ~GuardedBuf() { if (p) { (void)cudaFree(p); } }
    GuardedBuf(const GuardedBuf&) = delete;
    bool intact() const {
        std::vector<std::uint8_t> z(kGuard);
        CK(cudaMemcpy(z.data(), static_cast<const std::uint8_t*>(p) + bytes, kGuard, cudaMemcpyDeviceToHost));
        for (const std::uint8_t b : z) { if (b != 0xA5) { return false; } }
        return true;
    }
};

void tile_rows(const Golden& g, int n, int shift, std::vector<std::uint8_t>& out) {
    const std::size_t rb = static_cast<std::size_t>(g.k / 256) * g.block_bytes;
    out.resize(rb * n);
    for (int r = 0; r < n; ++r) { std::memcpy(out.data() + rb * r, g.blocks.data() + rb * ((r + shift) % g.n), rb); }
}

void run_one(const Golden& g, bool tiled_v) {
    const int k = g.k;
    const QuantLayout layout = tiled_v ? QuantLayout::GgmlBlocksTiledV : QuantLayout::GgmlBlocks;
    DeviceBuf wbuf(g.blocks.size());
    CK(cudaMemcpy(wbuf.p, g.blocks.data(), g.blocks.size(), cudaMemcpyHostToDevice));
    const Weight w = make_weight(wbuf.p, g.blocks.size(), g.qtype(), g.n, k, layout);
    cudaStream_t stream = nullptr;

    for (const int forced : {0, 1, 2, 3}) {
    iq_set_gemm_min_tokens(forced);
    iq_set_gemm_tile_tokens(forced ? 256 : 0);
    const std::vector<int> ts = forced ? std::vector<int>{1, 3, 8, 16, 17, 33, 37, 48, 63, 64, 65, 100, 127, 128, 129, 130, 193, 250, 256, 384, 500, 512, 640}
                                       : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 24, 25, 32, 33, 37, 48, 63, 64, 65, 100, 130, 250, 500};
    for (const int t : ts) {
        Lcg rng(1234 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        DeviceBuf xd(xb.size() * 2);
        GuardedBuf od(static_cast<std::size_t>(t) * g.n * 2);
        CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        Tensor out(od.p, DType::BF16, {g.n, t});
        iq_linear_dispatch(x, w, out, stream);
        CK(cudaDeviceSynchronize());
        std::vector<std::uint16_t> y(static_cast<std::size_t>(t) * g.n);
        CK(cudaMemcpy(y.data(), od.p, y.size() * 2, cudaMemcpyDeviceToHost));
        double worst = 0, bound = 1;
        bool ok = od.intact();
        for (int tt = 0; tt < t; ++tt) {
            std::vector<float> xs(xf.begin() + static_cast<std::size_t>(tt) * k, xf.begin() + static_cast<std::size_t>(tt + 1) * k);
            if (tiled_v) { std::vector<float> xp; tiled_v_permute(xs, xp, k); xs.swap(xp); }
            const std::vector<QBlock> qb = quantize_row(xs.data(), k, ref_wide(g.type, 1, g.n, k, t, tt));
            for (int r = 0; r < g.n; ++r) {
                double yr, sc;
                ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yr, sc);
                ok &= close_bf16(y[static_cast<std::size_t>(tt) * g.n + r], yr, sc, worst, bound);
            }
        }
        report(ok, std::string(g.name()) + (forced ? " gemm" + std::to_string(forced) + " " : " store ") + "    K=" + std::to_string(k) + " T=" + std::to_string(t) + (tiled_v ? " tiledV" : ""), worst, bound);
    }
    }
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);

    for (const int forced : {0, 1, 2, 3}) {
    iq_set_gemm_min_tokens(forced);
    iq_set_gemm_tile_tokens(forced ? 256 : 0);
    for (const int t : forced ? std::vector<int>{33, 64, 65, 128, 129, 200, 256, 384, 512} : std::vector<int>{4}) {
        Lcg rng(77 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size()), rb(static_cast<std::size_t>(t) * g.n);
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        for (auto& v : rb) { v = f2bf(rng.next() * 3.0f); }
        DeviceBuf xd(xb.size() * 2), rd(rb.size() * 2);
        CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(rd.p, rb.data(), rb.size() * 2, cudaMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        Tensor res(rd.p, DType::BF16, {g.n, t});
        iq_linear_add_dispatch(x, w, res, stream);
        CK(cudaDeviceSynchronize());
        std::vector<std::uint16_t> y(rb.size());
        CK(cudaMemcpy(y.data(), rd.p, y.size() * 2, cudaMemcpyDeviceToHost));
        double worst = 0, bound = 1;
        bool ok = true;
        for (int tt = 0; tt < t; ++tt) {
            std::vector<float> xs(xf.begin() + static_cast<std::size_t>(tt) * k, xf.begin() + static_cast<std::size_t>(tt + 1) * k);
            if (tiled_v) { std::vector<float> xp; tiled_v_permute(xs, xp, k); xs.swap(xp); }
            const std::vector<QBlock> qb = quantize_row(xs.data(), k, ref_wide(g.type, 1, g.n, k, t, tt));
            for (int r = 0; r < g.n; ++r) {
                double yr, sc;
                ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yr, sc);
                const double base = bf2f(rb[static_cast<std::size_t>(tt) * g.n + r]);
                ok &= close_bf16(y[static_cast<std::size_t>(tt) * g.n + r], base + yr, sc + std::fabs(base) * 0.0, worst, bound);
            }
        }
        report(ok, std::string(g.name()) + (forced ? " gemm-add" + std::to_string(forced) + "  K=" : " add       K=") + std::to_string(k) + " T=" + std::to_string(t) + (tiled_v ? " tiledV" : ""), worst, bound);
    }
    }
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
}

void run_structured(const Golden& g) {
    if (g.k != 5120) { return; }
    const int k = g.k;
    cudaStream_t stream = nullptr;
    for (const int forced : {0, 1}) {
    iq_set_gemm_min_tokens(forced);
    iq_set_gemm_tile_tokens(forced ? 256 : 0);
    const std::vector<int> ts = forced ? std::vector<int>{1, 4, 33, 37, 64, 65, 100, 128, 129, 250, 256, 512} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 19, 25, 32, 33, 64, 65, 130, 250, 500, 512};
    for (const int t : ts) {
        Lcg rng(4321 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        DeviceBuf xd(xb.size() * 2);
        CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        std::vector<std::vector<double>> yg(t, std::vector<double>(g.n)), sg(t, std::vector<double>(g.n));
        std::vector<std::vector<double>> yw, sw;
        for (int tt = 0; tt < t; ++tt) {
            const std::vector<QBlock> qb = quantize_row(xf.data() + static_cast<std::size_t>(tt) * k, k, false);
            for (int r = 0; r < g.n; ++r) { ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yg[tt][r], sg[tt][r]); }
        }
        if (t > 32) {
            yw.assign(t, std::vector<double>(g.n));
            sw.assign(t, std::vector<double>(g.n));
            for (int tt = 0; tt < t; ++tt) {
                const std::vector<QBlock> qb = quantize_row(xf.data() + static_cast<std::size_t>(tt) * k, k, true);
                for (int r = 0; r < g.n; ++r) { ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yw[tt][r], sw[tt][r]); }
            }
        }
        {
            const int n = 14336;
            std::vector<std::uint8_t> tiled;
            tile_rows(g, n, 0, tiled);
            DeviceBuf wb(tiled.size());
            CK(cudaMemcpy(wb.p, tiled.data(), tiled.size(), cudaMemcpyHostToDevice));
            const Weight w = make_weight(wb.p, tiled.size(), g.qtype(), n, k, QuantLayout::GgmlBlocks);
            DeviceBuf qd(static_cast<std::size_t>(t) * 6144 * 2), gd(static_cast<std::size_t>(t) * 6144 * 2), kd(static_cast<std::size_t>(t) * 1024 * 2), vd(static_cast<std::size_t>(t) * 1024 * 2);
            Tensor q(qd.p, DType::BF16, {6144, t}), gate(gd.p, DType::BF16, {6144, t}), kk(kd.p, DType::BF16, {1024, t}), v(vd.p, DType::BF16, {1024, t});
            iq_attn_input_dispatch(x, w, q, gate, kk, v, stream);
            CK(cudaDeviceSynchronize());
            std::vector<std::uint16_t> hq(static_cast<std::size_t>(t) * 6144), hg(hq.size()), hk(static_cast<std::size_t>(t) * 1024), hv(hk.size());
            CK(cudaMemcpy(hq.data(), qd.p, hq.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hg.data(), gd.p, hg.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hk.data(), kd.p, hk.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), vd.p, hv.size() * 2, cudaMemcpyDeviceToHost));
            double worst = 0, bound = 1;
            bool ok = true;
            for (int tt = 0; tt < t; ++tt) {
                const bool wd = ref_wide(g.type, 1, n, k, t, tt);
                const std::vector<double>& Y = wd ? yw[tt] : yg[tt];
                const std::vector<double>& S = wd ? sw[tt] : sg[tt];
                for (int r = 0; r < n; ++r) {
                    const int gr = r % g.n;
                    std::uint16_t got;
                    if (r < 6144) { got = hq[static_cast<std::size_t>(tt) * 6144 + r]; }
                    else if (r < 7168) { got = hk[static_cast<std::size_t>(tt) * 1024 + (r - 6144)]; }
                    else if (r < 13312) { got = hg[static_cast<std::size_t>(tt) * 6144 + (r - 7168)]; }
                    else { got = hv[static_cast<std::size_t>(tt) * 1024 + (r - 13312)]; }
                    ok &= close_bf16(got, Y[gr], S[gr], worst, bound);
                }
            }
            report(ok, std::string(g.name()) + (forced ? " gemm: " : " ") + "attn_in   14336x5120 T=" + std::to_string(t), worst, bound);
        }
        {
            const int n = 16384;
            std::vector<std::uint8_t> tiled;
            tile_rows(g, n, 5, tiled);
            DeviceBuf wb(tiled.size());
            CK(cudaMemcpy(wb.p, tiled.data(), tiled.size(), cudaMemcpyHostToDevice));
            const Weight w = make_weight(wb.p, tiled.size(), g.qtype(), n, k, QuantLayout::GgmlBlocks);
            DeviceBuf qd(static_cast<std::size_t>(t) * 10240 * 2), zd(static_cast<std::size_t>(t) * 6144 * 2);
            Tensor qkv(qd.p, DType::BF16, {10240, t}), z(zd.p, DType::BF16, {6144, t});
            iq_gdn_input_dispatch(x, w, qkv, z, stream);
            CK(cudaDeviceSynchronize());
            std::vector<std::uint16_t> hq(static_cast<std::size_t>(t) * 10240), hz(static_cast<std::size_t>(t) * 6144);
            CK(cudaMemcpy(hq.data(), qd.p, hq.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hz.data(), zd.p, hz.size() * 2, cudaMemcpyDeviceToHost));
            double worst = 0, bound = 1;
            bool ok = true;
            for (int tt = 0; tt < t; ++tt) {
                const bool wd = ref_wide(g.type, 1, n, k, t, tt);
                const std::vector<double>& Y = wd ? yw[tt] : yg[tt];
                const std::vector<double>& S = wd ? sw[tt] : sg[tt];
                for (int r = 0; r < n; ++r) {
                    const int gr = (r + 5) % g.n;
                    const std::uint16_t got = r < 10240 ? hq[static_cast<std::size_t>(tt) * 10240 + r] : hz[static_cast<std::size_t>(tt) * 6144 + (r - 10240)];
                    ok &= close_bf16(got, Y[gr], S[gr], worst, bound);
                }
            }
            report(ok, std::string(g.name()) + (forced ? " gemm: " : " ") + "gdn_in    16384x5120 T=" + std::to_string(t), worst, bound);
        }
        {
            const int ni = 2048;
            std::vector<std::uint8_t> gate_rows, up_rows, all;
            tile_rows(g, ni, 0, gate_rows);
            tile_rows(g, ni, 11, up_rows);
            all = gate_rows;
            all.insert(all.end(), up_rows.begin(), up_rows.end());
            DeviceBuf wb(all.size());
            CK(cudaMemcpy(wb.p, all.data(), all.size(), cudaMemcpyHostToDevice));
            const Weight w = make_weight(wb.p, all.size(), g.qtype(), 2 * ni, k, QuantLayout::GgmlBlocks);
            GuardedBuf od(static_cast<std::size_t>(t) * ni * 2);
            Tensor out(od.p, DType::BF16, {ni, t});
            iq_linear_swiglu_dispatch(x, w, out, stream);
            CK(cudaDeviceSynchronize());
            std::vector<std::uint16_t> ho(static_cast<std::size_t>(t) * ni);
            CK(cudaMemcpy(ho.data(), od.p, ho.size() * 2, cudaMemcpyDeviceToHost));
            double worst = 0, bound = 1;
            bool ok = od.intact();
            for (int tt = 0; tt < t; ++tt) {
                const bool wd = ref_wide(g.type, 2, ni, k, t, tt);
                const std::vector<double>& Y = wd ? yw[tt] : yg[tt];
                const std::vector<double>& S = wd ? sw[tt] : sg[tt];
                for (int i = 0; i < ni; ++i) {
                    const double gv = Y[i % g.n], uv = Y[(i + 11) % g.n];
                    const double ref = gv / (1.0 + std::exp(-gv)) * uv;
                    const double sgv = S[i % g.n], suv = S[(i + 11) % g.n];
                    const double scale = std::fabs(uv) * 1.1 * 4e-3 * sgv + std::fabs(gv / (1.0 + std::exp(-gv))) * 4e-3 * suv;
                    const double tol = scale + std::fabs(ref) / 128.0 + 1e-12;
                    hash16(ho[static_cast<std::size_t>(tt) * ni + i]);
                    const double err = std::fabs(static_cast<double>(bf2f(ho[static_cast<std::size_t>(tt) * ni + i])) - ref);
                    worst = std::max(worst, err / tol);
                    ok &= err <= tol;
                }
            }
            report(ok, std::string(g.name()) + (forced ? " gemm: " : " ") + "swiglu    2x2048x5120 T=" + std::to_string(t), worst, bound);
        }
    }
    }
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
}

void run_slab_identity(const Golden& g, bool tiled_v) {
    const int k = g.k;
    cudaStream_t stream = nullptr;
    const QuantLayout layout = tiled_v ? QuantLayout::GgmlBlocksTiledV : QuantLayout::GgmlBlocks;
    DeviceBuf wsmall(g.blocks.size());
    CK(cudaMemcpy(wsmall.p, g.blocks.data(), g.blocks.size(), cudaMemcpyHostToDevice));
    const Weight w_small = make_weight(wsmall.p, g.blocks.size(), g.qtype(), g.n, k, layout);
    std::vector<std::uint8_t> t5120;
    tile_rows(g, 5120, 3, t5120);
    DeviceBuf wreal(t5120.size());
    CK(cudaMemcpy(wreal.p, t5120.data(), t5120.size(), cudaMemcpyHostToDevice));
    const Weight w_real = make_weight(wreal.p, t5120.size(), g.qtype(), 5120, k, layout);
    const bool structured = k == 5120 && !tiled_v;
    std::vector<std::uint8_t> attn_rows, gdn_rows, swi_rows, up_rows;
    if (structured) {
        tile_rows(g, 14336, 0, attn_rows);
        tile_rows(g, 16384, 5, gdn_rows);
        tile_rows(g, 2048, 0, swi_rows);
        tile_rows(g, 2048, 11, up_rows);
        swi_rows.insert(swi_rows.end(), up_rows.begin(), up_rows.end());
    }
    DeviceBuf wattn(structured ? attn_rows.size() : 1), wgdn(structured ? gdn_rows.size() : 1), wswi(structured ? swi_rows.size() : 1);
    if (structured) {
        CK(cudaMemcpy(wattn.p, attn_rows.data(), attn_rows.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wgdn.p, gdn_rows.data(), gdn_rows.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wswi.p, swi_rows.data(), swi_rows.size(), cudaMemcpyHostToDevice));
    }
    const Weight w_attn = make_weight(wattn.p, attn_rows.size(), g.qtype(), 14336, k, QuantLayout::GgmlBlocks);
    const Weight w_gdn  = make_weight(wgdn.p, gdn_rows.size(), g.qtype(), 16384, k, QuantLayout::GgmlBlocks);
    const Weight w_swi  = make_weight(wswi.p, swi_rows.size(), g.qtype(), 4096, k, QuantLayout::GgmlBlocks);

    for (const int forced : {0, 1, 2, 3}) {
        iq_set_gemm_min_tokens(forced);
        iq_set_gemm_tile_tokens(forced ? 256 : 0);
        const Weight& w = forced == 0 ? w_real : w_small;
        for (const int t : {256, 300, 384, 512, 640, 1000}) {
            Lcg rng(9001 + t);
            std::vector<std::uint16_t> xb(static_cast<std::size_t>(t) * k);
            for (auto& v : xb) { v = f2bf(rng.next()); }
            DeviceBuf xd(xb.size() * 2);
            CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
            Tensor x(xd.p, DType::BF16, {k, t});
            std::vector<std::uint16_t> rb(static_cast<std::size_t>(t) * w.n);
            for (auto& v : rb) { v = f2bf(rng.next() * 3.0f); }

            bool guards_ok = true;
            auto copy_out = [&](const void* dev, std::size_t elems) {
                std::vector<std::uint16_t> h(elems);
                CK(cudaMemcpy(h.data(), dev, elems * 2, cudaMemcpyDeviceToHost));
                return h;
            };
            auto run_all = [&](int slabs) {
                iq_set_wide_slabs(slabs);
                std::vector<std::vector<std::uint16_t>> outs;
                {
                    GuardedBuf od(static_cast<std::size_t>(t) * w.n * 2);
                    Tensor out(od.p, DType::BF16, {w.n, t});
                    iq_linear_dispatch(x, w, out, stream);
                    CK(cudaDeviceSynchronize());
                    outs.push_back(copy_out(od.p, static_cast<std::size_t>(t) * w.n));
                    guards_ok &= od.intact();
                }
                {
                    DeviceBuf rd(rb.size() * 2);
                    CK(cudaMemcpy(rd.p, rb.data(), rb.size() * 2, cudaMemcpyHostToDevice));
                    Tensor res(rd.p, DType::BF16, {w.n, t});
                    iq_linear_add_dispatch(x, w, res, stream);
                    CK(cudaDeviceSynchronize());
                    outs.push_back(copy_out(rd.p, rb.size()));
                }
                if (structured && forced <= 1) {
                    {
                        GuardedBuf qd(static_cast<std::size_t>(t) * 6144 * 2), gd(static_cast<std::size_t>(t) * 6144 * 2),
                            kd(static_cast<std::size_t>(t) * 1024 * 2), vd(static_cast<std::size_t>(t) * 1024 * 2);
                        Tensor q(qd.p, DType::BF16, {6144, t}), gate(gd.p, DType::BF16, {6144, t}), kk(kd.p, DType::BF16, {1024, t}), v(vd.p, DType::BF16, {1024, t});
                        iq_attn_input_dispatch(x, w_attn, q, gate, kk, v, stream);
                        CK(cudaDeviceSynchronize());
                        outs.push_back(copy_out(qd.p, static_cast<std::size_t>(t) * 6144));
                        outs.push_back(copy_out(gd.p, static_cast<std::size_t>(t) * 6144));
                        outs.push_back(copy_out(kd.p, static_cast<std::size_t>(t) * 1024));
                        outs.push_back(copy_out(vd.p, static_cast<std::size_t>(t) * 1024));
                        guards_ok &= qd.intact() && gd.intact() && kd.intact() && vd.intact();
                    }
                    {
                        GuardedBuf qd(static_cast<std::size_t>(t) * 10240 * 2), zd(static_cast<std::size_t>(t) * 6144 * 2);
                        Tensor qkv(qd.p, DType::BF16, {10240, t}), z(zd.p, DType::BF16, {6144, t});
                        iq_gdn_input_dispatch(x, w_gdn, qkv, z, stream);
                        CK(cudaDeviceSynchronize());
                        outs.push_back(copy_out(qd.p, static_cast<std::size_t>(t) * 10240));
                        outs.push_back(copy_out(zd.p, static_cast<std::size_t>(t) * 6144));
                        guards_ok &= qd.intact() && zd.intact();
                    }
                    {
                        GuardedBuf od(static_cast<std::size_t>(t) * 2048 * 2);
                        Tensor out(od.p, DType::BF16, {2048, t});
                        iq_linear_swiglu_dispatch(x, w_swi, out, stream);
                        CK(cudaDeviceSynchronize());
                        outs.push_back(copy_out(od.p, static_cast<std::size_t>(t) * 2048));
                        guards_ok &= od.intact();
                    }
                }
                return outs;
            };
            const auto base = run_all(1);
            bool ok = guards_ok;
            double diff = 0.0;
            for (const auto& o : base) {
                bool any = false;
                for (const std::uint16_t v : o) { any |= v != 0; }
                ok &= any;
            }
            for (const int slabs : {2, 3, 4}) {
                const auto grouped = run_all(slabs);
                for (std::size_t i = 0; i < base.size(); ++i) {
                    for (std::size_t j = 0; j < base[i].size(); ++j) { diff += base[i][j] != grouped[i][j] ? 1.0 : 0.0; }
                }
            }
            ok &= guards_ok && diff == 0.0;
            iq_set_wide_slabs(0);
            report(ok, std::string(g.name()) + " slab identity " + (forced == 0 ? "engine plan   " : "gemm" + std::to_string(forced) + "         ") +
                       " K=" + std::to_string(k) + " T=" + std::to_string(t) + " (slabs 2/3/4 vs 1)" + (tiled_v ? " tiledV" : ""), diff, 0.0);
        }
    }
    iq_set_wide_slabs(0);
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
}

void bench_one(const Golden& g) {
    struct Shape { const char* name; int n; int k_need; };
    const Shape shapes[] = {{"gate_up", 34816, 5120}, {"gdn_in", 16384, 5120}, {"head", 141312, 5120}, {"down", 5120, 17408}, {"out", 5120, 6144}};
    constexpr double kPeakGBs = 896.0;
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (const Shape& s : shapes) {
        if (g.k != s.k_need) { continue; }
        std::vector<std::uint8_t> tiled;
        tile_rows(g, s.n, 0, tiled);
        const std::size_t bytes = tiled.size();
        const int copies = static_cast<int>(std::max<std::size_t>(2, (std::size_t{480} << 20) / bytes + 1));
        std::vector<void*> wd(copies);
        for (int c = 0; c < copies; ++c) { CK(cudaMalloc(&wd[c], bytes)); CK(cudaMemcpy(wd[c], tiled.data(), bytes, cudaMemcpyHostToDevice)); }
        for (const int t : {1, 2, 3, 4, 8, 16, 32, 64, 128, 256}) {
            DeviceBuf xd(static_cast<std::size_t>(t) * g.k * 2), od(static_cast<std::size_t>(t) * s.n * 2);
            std::vector<std::uint16_t> xb(static_cast<std::size_t>(t) * g.k);
            Lcg rng(9);
            for (auto& v : xb) { v = f2bf(rng.next()); }
            CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
            Tensor x(xd.p, DType::BF16, {g.k, t}), out(od.p, DType::BF16, {s.n, t});
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            const int iters = copies * (t <= 8 ? 4 : 1);
            for (int i = 0; i < copies; ++i) { Weight w = make_weight(wd[i], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_dispatch(x, w, out, nullptr); }
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0, nullptr));
            for (int i = 0; i < iters; ++i) { Weight w = make_weight(wd[i % copies], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_dispatch(x, w, out, nullptr); }
            CK(cudaEventRecord(e1, nullptr));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / iters;
            double us2 = 0.0;
            if (t <= 8) {
                std::uint8_t* act = nullptr;
                CK(cudaMalloc(reinterpret_cast<void**>(&act), starlight::ops::detail::iq::act_scratch_bytes(8, g.k)));
                const int fmt = g.type;
                const int tp = starlight::ops::detail::iq::pad_columns(t);
                starlight::ops::detail::iq::launch_quantize(static_cast<const std::uint16_t*>(xd.p), act, g.k, t, tp, false, 16, nullptr);
                CK(cudaDeviceSynchronize());
                cudaEvent_t k0, k1;
                CK(cudaEventCreate(&k0)); CK(cudaEventCreate(&k1));
                CK(cudaEventRecord(k0, nullptr));
                for (int i = 0; i < iters; ++i) { starlight::ops::detail::iq::launch_gemv(fmt, tp, t, static_cast<const std::uint8_t*>(wd[i % copies]), act, s.n, g.k, sms, starlight::ops::detail::iq::StoreEpilogue{static_cast<std::uint16_t*>(od.p), s.n}, nullptr); }
                CK(cudaEventRecord(k1, nullptr));
                CK(cudaEventSynchronize(k1));
                float ms2 = 0;
                CK(cudaEventElapsedTime(&ms2, k0, k1));
                us2 = ms2 * 1000.0 / iters;
                CK(cudaEventDestroy(k0)); CK(cudaEventDestroy(k1)); (void)cudaFree(act);
            }
            double us3 = 0.0;
            if (t >= 3 && t <= 64 && starlight::ops::detail::iq::mma_supported(g.type, s.n, g.k, t)) {
                std::uint8_t* act = nullptr;
                CK(cudaMalloc(reinterpret_cast<void**>(&act), starlight::ops::detail::iq::mma_act_bytes(64, g.k)));
                const int fmt = g.type;
                const int tp = starlight::ops::detail::iq::mma_tokpad(t);
                starlight::ops::detail::iq::launch_quantize_mma(static_cast<const std::uint16_t*>(xd.p), act, g.k, t, tp, false, 16, fmt, nullptr);
                CK(cudaDeviceSynchronize());
                cudaEvent_t k0, k1;
                CK(cudaEventCreate(&k0)); CK(cudaEventCreate(&k1));
                CK(cudaEventRecord(k0, nullptr));
                for (int i = 0; i < iters; ++i) { starlight::ops::detail::iq::launch_mma<1>(fmt, tp, static_cast<const std::uint8_t*>(wd[i % copies]), act, s.n, g.k, t, starlight::ops::detail::iq::StoreEpilogue{static_cast<std::uint16_t*>(od.p), s.n}, nullptr); }
                CK(cudaEventRecord(k1, nullptr));
                CK(cudaEventSynchronize(k1));
                float ms3 = 0;
                CK(cudaEventElapsedTime(&ms3, k0, k1));
                us3 = ms3 * 1000.0 / iters;
                CK(cudaEventDestroy(k0)); CK(cudaEventDestroy(k1)); (void)cudaFree(act);
            }
            std::printf("  bench %-7s %-9s T=%-2d  %9.1f us  %6.1f GB/s  (%.0f%% of %.0f)   gemv-only %8.1f us (%.0f%%)   mma-only %8.1f us (%.0f%%)\n", g.name(), s.name, t, us, static_cast<double>(bytes) / (us * 1e-6) / 1e9, 100.0 * static_cast<double>(bytes) / (us * 1e-6) / 1e9 / kPeakGBs, kPeakGBs, us2, us2 > 0 ? 100.0 * static_cast<double>(bytes) / (us2 * 1e-6) / 1e9 / kPeakGBs : 0.0, us3, us3 > 0 ? 100.0 * static_cast<double>(bytes) / (us3 * 1e-6) / 1e9 / kPeakGBs : 0.0);
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        }
        if (s.n == 34816) {
            const int ni = s.n / 2;
            for (const int t : {1, 2, 4, 8, 16, 64, 128}) {
                DeviceBuf xd(static_cast<std::size_t>(t) * g.k * 2), od(static_cast<std::size_t>(t) * ni * 2);
                std::vector<std::uint16_t> xb(static_cast<std::size_t>(t) * g.k);
                Lcg rng(9);
                for (auto& v : xb) { v = f2bf(rng.next()); }
                CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
                Tensor x(xd.p, DType::BF16, {g.k, t}), out(od.p, DType::BF16, {ni, t});
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                const int iters = copies * 4;
                for (int i = 0; i < copies; ++i) { Weight w = make_weight(wd[i], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_swiglu_dispatch(x, w, out, nullptr); }
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0, nullptr));
                for (int i = 0; i < iters; ++i) { Weight w = make_weight(wd[i % copies], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_swiglu_dispatch(x, w, out, nullptr); }
                CK(cudaEventRecord(e1, nullptr));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                const double us = ms * 1000.0 / iters;
                std::printf("  bench %-7s %-9s T=%-2d  %9.1f us  %6.1f GB/s  (%.0f%% of %.0f)   [fused swiglu]\n", g.name(), "gu_swiglu", t, us, static_cast<double>(bytes) / (us * 1e-6) / 1e9, 100.0 * static_cast<double>(bytes) / (us * 1e-6) / 1e9 / kPeakGBs, kPeakGBs);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
        }
        for (void* p : wd) { (void)cudaFree(p); }
    }
}

using starlight::targets::qwen3_6_27b::detail::GgmlColRange;
using starlight::targets::qwen3_6_27b::detail::GgmlShardSpec;
using starlight::targets::qwen3_6_27b::detail::ggml_rowk_cols_raw;
using starlight::targets::qwen3_6_27b::detail::ggml_shard_image_raw;

Golden shard_of(const Golden& g, const GgmlShardSpec& spec) {
    Golden s;
    s.type = g.type;
    s.block_bytes = g.block_bytes;
    s.path = g.path;
    s.blocks = ggml_shard_image_raw(g.blocks.data(), static_cast<std::uint64_t>(g.n), static_cast<std::uint64_t>(g.k), static_cast<std::uint64_t>(g.block_bytes), spec);
    std::uint64_t rows = 0, cols = 0;
    for (const auto& r : spec.rows) { rows += r.count; }
    std::vector<GgmlColRange> cr = spec.cols;
    if (cr.empty()) { cr.push_back({0, static_cast<std::uint64_t>(g.k)}); }
    for (const auto& c : cr) { cols += c.columns; }
    s.n = static_cast<int>(rows);
    s.k = static_cast<int>(cols);
    s.deq.resize(rows * cols);
    std::uint64_t dr = 0;
    for (const auto& r : spec.rows) {
        for (std::uint64_t i = 0; i < r.count; ++i, ++dr) {
            std::uint64_t off = 0;
            for (const auto& c : cr) {
                std::memcpy(s.deq.data() + dr * cols + off, g.deq.data() + (r.src_row0 + i) * static_cast<std::uint64_t>(g.k) + c.col0, c.columns * sizeof(float));
                off += c.columns;
            }
        }
    }
    return s;
}

int tp2_source_col(bool tiled_v, int rank, int k_full, int p) {
    const int kh = k_full / 2;
    if (!tiled_v) { return rank * kh + p; }
    const int heads_local = kh / 128, kl = heads_local / 3;
    const int hl = p / 128, v = hl / kl, kk = hl % kl;
    const int he_global = rank * heads_local + kk * 3 + v;
    return ((he_global % 3) * (k_full / 128 / 3) + he_global / 3) * 128 + p % 128;
}

void run_tp2_full_rows(const Golden& g, bool tiled_v) {
    constexpr int n = 5120;
    const int k     = g.k;
    const QuantLayout layout = tiled_v ? QuantLayout::GgmlBlocksTiledV : QuantLayout::GgmlBlocks;
    std::vector<std::uint8_t> tiled;
    tile_rows(g, n, 0, tiled);
    DeviceBuf wbuf(tiled.size());
    CK(cudaMemcpy(wbuf.p, tiled.data(), tiled.size(), cudaMemcpyHostToDevice));
    const Weight w = make_weight(wbuf.p, tiled.size(), g.qtype(), n, k, layout);
    cudaStream_t stream = nullptr;
    for (const int t : {1, 4, 8, 17, 33, 64, 100, 128, 129, 200, 256, 300}) {
        Lcg rng(31000 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        DeviceBuf xd(xb.size() * 2);
        GuardedBuf od(static_cast<std::size_t>(t) * n * 2);
        CK(cudaMemcpy(xd.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        Tensor out(od.p, DType::BF16, {n, t});
        iq_linear_dispatch(x, w, out, stream);
        CK(cudaDeviceSynchronize());
        std::vector<std::uint16_t> y(static_cast<std::size_t>(t) * n);
        CK(cudaMemcpy(y.data(), od.p, y.size() * 2, cudaMemcpyDeviceToHost));
        double worst = 0, bound = 1;
        bool ok = od.intact();
        for (int tt = 0; tt < t; ++tt) {
            std::vector<float> xs(xf.begin() + static_cast<std::size_t>(tt) * k, xf.begin() + static_cast<std::size_t>(tt + 1) * k);
            if (tiled_v) { std::vector<float> xp; tiled_v_permute(xs, xp, k); xs.swap(xp); }
            const std::vector<QBlock> qb = quantize_row(xs.data(), k, ref_wide(g.type, 1, n, k, t, tt));
            std::vector<double> yr(g.n), sc(g.n);
            for (int r = 0; r < g.n; ++r) { ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yr[r], sc[r]); }
            for (int r = 0; r < n; ++r) {
                ok &= close_bf16(y[static_cast<std::size_t>(tt) * n + r], yr[r % g.n], sc[r % g.n], worst, bound);
            }
        }
        const int plan = starlight::ops::detail::iq::wide_plan(1, n, k, starlight::ops::detail::iq::plan_sms());
        report(ok, std::string(g.name()) + " tp2 shard at the engine's N=5120  K=" + std::to_string(k) + " T=" + std::to_string(t) + " plan=" + std::to_string(plan) + (tiled_v ? " tiledV" : ""), worst, bound);
    }
}

void run_tp2(const Golden& g, bool tiled_v) {
    const bool ksplit = g.path.find("down") != std::string::npos || g.path.find("out") != std::string::npos;
    const int k = g.k;
    cudaStream_t stream = nullptr;
    if (!ksplit) {
        for (int rank = 0; rank < 2; ++rank) {
            GgmlShardSpec spec;
            spec.rows = {{static_cast<std::uint64_t>(rank) * (g.n / 2), static_cast<std::uint64_t>(g.n / 2)}};
            const Golden s = shard_of(g, spec);
            std::printf("-- tp2 row shard %d of %s: N=%d K=%d\n", rank, g.name(), s.n, s.k);
            run_one(s, false);
        }
        return;
    }
    Golden sh[2];
    for (int rank = 0; rank < 2; ++rank) {
        GgmlShardSpec spec;
        spec.rows = {{0, static_cast<std::uint64_t>(g.n)}};
        spec.cols = ggml_rowk_cols_raw(tiled_v, rank, 2, static_cast<std::uint64_t>(k));
        sh[rank] = shard_of(g, spec);
        std::printf("-- tp2 K shard %d of %s: N=%d K=%d%s\n", rank, g.name(), sh[rank].n, sh[rank].k, tiled_v ? " (tiled V, local K heads = K/128/3)" : "");
        run_one(sh[rank], tiled_v);
        run_tp2_full_rows(sh[rank], tiled_v);
    }
    const int kh = k / 2;
    const QuantLayout layout = tiled_v ? QuantLayout::GgmlBlocksTiledV : QuantLayout::GgmlBlocks;
    DeviceBuf w0(sh[0].blocks.size()), w1(sh[1].blocks.size());
    CK(cudaMemcpy(w0.p, sh[0].blocks.data(), sh[0].blocks.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w1.p, sh[1].blocks.data(), sh[1].blocks.size(), cudaMemcpyHostToDevice));
    const Weight wt[2] = {make_weight(w0.p, sh[0].blocks.size(), g.qtype(), g.n, kh, layout), make_weight(w1.p, sh[1].blocks.size(), g.qtype(), g.n, kh, layout)};
    for (const int t : {1, 2, 4, 8, 9, 33, 64, 130, 250}) {
        Lcg rng(9000 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        std::vector<std::uint16_t> yd[2];
        for (int rank = 0; rank < 2; ++rank) {
            std::vector<std::uint16_t> xr(static_cast<std::size_t>(t) * kh);
            for (int tt = 0; tt < t; ++tt) {
                std::memcpy(xr.data() + static_cast<std::size_t>(tt) * kh, xb.data() + static_cast<std::size_t>(tt) * k + static_cast<std::size_t>(rank) * kh, static_cast<std::size_t>(kh) * 2);
            }
            DeviceBuf xd(xr.size() * 2);
            GuardedBuf od(static_cast<std::size_t>(t) * g.n * 2);
            CK(cudaMemcpy(xd.p, xr.data(), xr.size() * 2, cudaMemcpyHostToDevice));
            Tensor x(xd.p, DType::BF16, {kh, t});
            Tensor out(od.p, DType::BF16, {g.n, t});
            iq_linear_dispatch(x, wt[rank], out, stream);
            CK(cudaDeviceSynchronize());
            yd[rank].resize(static_cast<std::size_t>(t) * g.n);
            CK(cudaMemcpy(yd[rank].data(), od.p, yd[rank].size() * 2, cudaMemcpyDeviceToHost));
        }
        double worst = 0, bound = 1;
        bool ok = true;
        for (int tt = 0; tt < t; ++tt) {
            double ref[2][4096] = {};
            double scale[2][4096] = {};
            for (int rank = 0; rank < 2; ++rank) {
                std::vector<float> xs(static_cast<std::size_t>(kh));
                for (int p = 0; p < kh; ++p) { xs[p] = xf[static_cast<std::size_t>(tt) * k + static_cast<std::size_t>(rank) * kh + p]; }
                std::vector<float> xp;
                if (tiled_v) { tiled_v_permute(xs, xp, kh); } else { xp = xs; }
                const std::vector<QBlock> qb = quantize_row(xp.data(), kh, ref_wide(g.type, 1, g.n, kh, t, tt));
                for (int r = 0; r < g.n; ++r) {
                    std::vector<float> wrow(static_cast<std::size_t>(kh));
                    for (int p = 0; p < kh; ++p) { wrow[p] = g.deq[static_cast<std::size_t>(r) * k + tp2_source_col(tiled_v, rank, k, p)]; }
                    ref_product(wrow.data(), qb, kh, ref[rank][r], scale[rank][r]);
                }
            }
            for (int r = 0; r < g.n; ++r) {
                hash16(yd[0][static_cast<std::size_t>(tt) * g.n + r]);
                hash16(yd[1][static_cast<std::size_t>(tt) * g.n + r]);
                const double got = static_cast<double>(bf2f(yd[0][static_cast<std::size_t>(tt) * g.n + r])) + static_cast<double>(bf2f(yd[1][static_cast<std::size_t>(tt) * g.n + r]));
                const double want = ref[0][r] + ref[1][r];
                const double tol = 4e-3 * (scale[0][r] + scale[1][r]) + (std::fabs(ref[0][r]) + std::fabs(ref[1][r])) / 128.0 + 1e-12;
                const double err = std::fabs(got - want);
                worst = std::max(worst, err / tol);
                ok &= err <= tol;
            }
        }
        report(ok, std::string(g.name()) + " tp2 y0+y1 == full product (semantic head map)  K=" + std::to_string(k) + " T=" + std::to_string(t) + (tiled_v ? " tiledV" : ""), worst, bound);
    }
}

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool bench = false, bench_only = false, tp2 = false;
    int also_dev = -1;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") { bench = true; }
        else if (std::string(argv[i]) == "--bench-only") { bench = true; bench_only = true; }
        else if (std::string(argv[i]) == "--hash") { g_print_hash = true; }
        else if (std::string(argv[i]) == "--tp2") { tp2 = true; }
        else if (std::string(argv[i]) == "--also-device" && i + 1 < argc) { also_dev = std::atoi(argv[++i]); }
        else { files.push_back(argv[i]); }
    }
    if (files.empty()) { std::fprintf(stderr, "usage: iq_gemv_cell [--bench] [--tp2] [--hash] [--also-device N] GOLDEN.bin ...\n"); return 2; }
    int dev0 = 0;
    CK(cudaGetDevice(&dev0));
    std::vector<int> devices{dev0};
    if (also_dev >= 0 && also_dev != dev0) { devices.push_back(also_dev); }
    for (const int dev : devices) {
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s\n", dev, prop.name);
    for (const std::string& path : files) {
        Golden g;
        if (!load_golden(path.c_str(), g)) { return 2; }
        std::printf("== %s  (%s N=%d K=%d) on device %d\n", path.c_str(), g.name(), g.n, g.k, dev);
        const bool tiled_v = path.find("ssmout") != std::string::npos;
        if (!bench_only) {
            try {
                if (tp2) {
                    run_tp2(g, tiled_v);
                } else {
                    run_one(g, tiled_v);
                    if (!tiled_v) { run_structured(g); }
                    run_slab_identity(g, tiled_v);
                }
            } catch (const std::exception& ex) {
                ++g_cases;
                ++g_fail;
                std::printf("  FAIL %s on device %d: exception: %s\n", path.c_str(), dev, ex.what());
                (void)cudaGetLastError();
            }
        }
        if (bench) { bench_one(g); }
    }
    }
    std::printf("\nRESULT: %s  (%d cases, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
