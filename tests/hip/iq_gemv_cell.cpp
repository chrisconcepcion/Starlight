#include "backend/hip/ops/iq_gemv.cuh"
#include "backend/hip/ops/iq_wmma8.cuh"
#include "ops/linear/iq/iq_format.h"

#include "core/tensor.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::ops::detail;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const hipError_t e_ = (x);                                                               \
        if (e_ != hipSuccess) {                                                                  \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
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
    const int heads = k / 128, nk = 16, nvk = heads / nk;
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

void report(bool ok, const std::string& what, double worst, double bound) {
    ++g_cases;
    if (!ok) { ++g_fail; }
    std::printf("  %-4s %-66s worst %.3e  bound %.3e\n", ok ? "ok" : "FAIL", what.c_str(), worst, bound);
}

double g_tol_scale = 4e-3;
bool close_bf16(std::uint16_t gpu, double ref, double scale, double& worst, double& bound) {
    const double tol = g_tol_scale * scale + std::fabs(ref) / 128.0 + 1e-12;
    const double err = std::fabs(static_cast<double>(bf2f(gpu)) - ref);
    worst = std::max(worst, err / tol);
    bound = 1.0;
    return err <= tol;
}

struct DeviceBuf {
    void* p = nullptr;
    explicit DeviceBuf(std::size_t bytes) { CK(hipMalloc(&p, bytes)); CK(hipMemset(p, 0, bytes)); }
    ~DeviceBuf() { if (p) { (void)hipFree(p); } }
    DeviceBuf(const DeviceBuf&) = delete;
};

struct GuardedBuf {
    static constexpr std::size_t kGuard = std::size_t{1} << 20;
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit GuardedBuf(std::size_t n) : bytes(n) {
        CK(hipMalloc(&p, n + kGuard));
        CK(hipMemset(p, 0, n));
        CK(hipMemset(static_cast<std::uint8_t*>(p) + n, 0xA5, kGuard));
    }
    ~GuardedBuf() { if (p) { (void)hipFree(p); } }
    GuardedBuf(const GuardedBuf&) = delete;
    bool intact() const {
        std::vector<std::uint8_t> z(kGuard);
        CK(hipMemcpy(z.data(), static_cast<const std::uint8_t*>(p) + bytes, kGuard, hipMemcpyDeviceToHost));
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
    CK(hipMemcpy(wbuf.p, g.blocks.data(), g.blocks.size(), hipMemcpyHostToDevice));
    const Weight w = make_weight(wbuf.p, g.blocks.size(), g.qtype(), g.n, k, layout);
    hipStream_t stream = nullptr;

    for (const int forced : {0, 1, 2}) {
    iq_set_gemm_min_tokens(forced ? 1 : 0);
    g_tol_scale = forced == 2 ? 8e-3 : 4e-3;
    iq_set_fp8_prefill(forced == 2 ? 1 : 0, 1);
    iq_set_gemm_tile_tokens(forced ? 256 : 0);
    const std::vector<int> ts = forced ? std::vector<int>{1, 2, 3, 4, 5, 8, 11, 15, 16, 33, 130, 250, 500}
                                       : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 19, 37, 130, 250, 500};
    for (const int t : ts) {
        Lcg rng(1234 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        DeviceBuf xd(xb.size() * 2);
        GuardedBuf od(static_cast<std::size_t>(t) * g.n * 2);
        CK(hipMemcpy(xd.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        Tensor out(od.p, DType::BF16, {g.n, t});
        iq_linear_dispatch(x, w, out, stream);
        CK(hipDeviceSynchronize());
        std::vector<std::uint16_t> y(static_cast<std::size_t>(t) * g.n);
        CK(hipMemcpy(y.data(), od.p, y.size() * 2, hipMemcpyDeviceToHost));
        double worst = 0, bound = 1;
        bool ok = od.intact();
        for (int tt = 0; tt < t; ++tt) {
            std::vector<float> xs(xf.begin() + static_cast<std::size_t>(tt) * k, xf.begin() + static_cast<std::size_t>(tt + 1) * k);
            if (tiled_v) { std::vector<float> xp; tiled_v_permute(xs, xp, k); xs.swap(xp); }
            std::vector<QBlock> qb(k / 32);
            for (int b = 0; b < k / 32; ++b) { qb[b] = quantize_block(xs.data() + b * 32); }
            for (int r = 0; r < g.n; ++r) {
                double yr, sc;
                ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yr, sc);
                ok &= close_bf16(y[static_cast<std::size_t>(tt) * g.n + r], yr, sc, worst, bound);
            }
        }
        report(ok, std::string(g.name()) + (forced == 2 ? " fp8   " : forced ? " gemm  " : " store ") + "    K=" + std::to_string(k) + " T=" + std::to_string(t) + (tiled_v ? " tiledV" : ""), worst, bound);
    }
    }
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
    iq_set_fp8_prefill(-1, 0);
    g_tol_scale = 4e-3;

    for (const int forced : {0, 1, 2}) {
    iq_set_gemm_min_tokens(forced ? 1 : 0);
    g_tol_scale = forced == 2 ? 8e-3 : 4e-3;
    iq_set_fp8_prefill(forced == 2 ? 1 : 0, 1);
    iq_set_gemm_tile_tokens(forced ? 256 : 0);
    {
        const int t = 4;
        Lcg rng(77);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size()), rb(static_cast<std::size_t>(t) * g.n);
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        for (auto& v : rb) { v = f2bf(rng.next() * 3.0f); }
        DeviceBuf xd(xb.size() * 2), rd(rb.size() * 2);
        CK(hipMemcpy(xd.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(rd.p, rb.data(), rb.size() * 2, hipMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        Tensor res(rd.p, DType::BF16, {g.n, t});
        iq_linear_add_dispatch(x, w, res, stream);
        CK(hipDeviceSynchronize());
        std::vector<std::uint16_t> y(rb.size());
        CK(hipMemcpy(y.data(), rd.p, y.size() * 2, hipMemcpyDeviceToHost));
        double worst = 0, bound = 1;
        bool ok = true;
        for (int tt = 0; tt < t; ++tt) {
            std::vector<float> xs(xf.begin() + static_cast<std::size_t>(tt) * k, xf.begin() + static_cast<std::size_t>(tt + 1) * k);
            if (tiled_v) { std::vector<float> xp; tiled_v_permute(xs, xp, k); xs.swap(xp); }
            std::vector<QBlock> qb(k / 32);
            for (int b = 0; b < k / 32; ++b) { qb[b] = quantize_block(xs.data() + b * 32); }
            for (int r = 0; r < g.n; ++r) {
                double yr, sc;
                ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yr, sc);
                const double base = bf2f(rb[static_cast<std::size_t>(tt) * g.n + r]);
                ok &= close_bf16(y[static_cast<std::size_t>(tt) * g.n + r], base + yr, sc + std::fabs(base) * 0.0, worst, bound);
            }
        }
        report(ok, std::string(g.name()) + (forced == 2 ? " fp8-add    K=" : forced ? " gemm-add   K=" : " add       K=") + std::to_string(k) + " T=4" + (tiled_v ? " tiledV" : ""), worst, bound);
    }
    }
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
    iq_set_fp8_prefill(-1, 0);
    g_tol_scale = 4e-3;
}

void run_structured(const Golden& g) {
    if (g.k != 5120) { return; }
    const int k = g.k;
    hipStream_t stream = nullptr;
    for (const int forced : {0, 1, 2}) {
    iq_set_gemm_min_tokens(forced ? 1 : 0);
    g_tol_scale = forced == 2 ? 8e-3 : 4e-3;
    iq_set_fp8_prefill(forced == 2 ? 1 : 0, 1);
    iq_set_gemm_tile_tokens(forced ? 256 : 0);
    const std::vector<int> ts = forced ? std::vector<int>{1, 4, 9, 33, 250} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 9, 16, 19, 130, 250, 500};
    for (const int t : ts) {
        Lcg rng(4321 + t);
        std::vector<float> xf(static_cast<std::size_t>(t) * k);
        std::vector<std::uint16_t> xb(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) { xb[i] = f2bf(rng.next()); xf[i] = bf2f(xb[i]); }
        DeviceBuf xd(xb.size() * 2);
        CK(hipMemcpy(xd.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
        Tensor x(xd.p, DType::BF16, {k, t});
        std::vector<std::vector<double>> yg(t, std::vector<double>(g.n)), sg(t, std::vector<double>(g.n));
        for (int tt = 0; tt < t; ++tt) {
            std::vector<QBlock> qb(k / 32);
            for (int b = 0; b < k / 32; ++b) { qb[b] = quantize_block(xf.data() + static_cast<std::size_t>(tt) * k + b * 32); }
            for (int r = 0; r < g.n; ++r) { ref_product(g.deq.data() + static_cast<std::size_t>(r) * k, qb, k, yg[tt][r], sg[tt][r]); }
        }
        {
            const int n = 14336;
            std::vector<std::uint8_t> tiled;
            tile_rows(g, n, 0, tiled);
            DeviceBuf wb(tiled.size());
            CK(hipMemcpy(wb.p, tiled.data(), tiled.size(), hipMemcpyHostToDevice));
            const Weight w = make_weight(wb.p, tiled.size(), g.qtype(), n, k, QuantLayout::GgmlBlocks);
            DeviceBuf qd(static_cast<std::size_t>(t) * 6144 * 2), gd(static_cast<std::size_t>(t) * 6144 * 2), kd(static_cast<std::size_t>(t) * 1024 * 2), vd(static_cast<std::size_t>(t) * 1024 * 2);
            Tensor q(qd.p, DType::BF16, {6144, t}), gate(gd.p, DType::BF16, {6144, t}), kk(kd.p, DType::BF16, {1024, t}), v(vd.p, DType::BF16, {1024, t});
            iq_attn_input_dispatch(x, w, q, gate, kk, v, stream);
            CK(hipDeviceSynchronize());
            std::vector<std::uint16_t> hq(static_cast<std::size_t>(t) * 6144), hg(hq.size()), hk(static_cast<std::size_t>(t) * 1024), hv(hk.size());
            CK(hipMemcpy(hq.data(), qd.p, hq.size() * 2, hipMemcpyDeviceToHost));
            CK(hipMemcpy(hg.data(), gd.p, hg.size() * 2, hipMemcpyDeviceToHost));
            CK(hipMemcpy(hk.data(), kd.p, hk.size() * 2, hipMemcpyDeviceToHost));
            CK(hipMemcpy(hv.data(), vd.p, hv.size() * 2, hipMemcpyDeviceToHost));
            double worst = 0, bound = 1;
            bool ok = true;
            for (int tt = 0; tt < t; ++tt) {
                for (int r = 0; r < n; ++r) {
                    const int gr = r % g.n;
                    std::uint16_t got;
                    if (r < 6144) { got = hq[static_cast<std::size_t>(tt) * 6144 + r]; }
                    else if (r < 7168) { got = hk[static_cast<std::size_t>(tt) * 1024 + (r - 6144)]; }
                    else if (r < 13312) { got = hg[static_cast<std::size_t>(tt) * 6144 + (r - 7168)]; }
                    else { got = hv[static_cast<std::size_t>(tt) * 1024 + (r - 13312)]; }
                    ok &= close_bf16(got, yg[tt][gr], sg[tt][gr], worst, bound);
                }
            }
            report(ok, std::string(g.name()) + (forced == 2 ? " fp8: " : forced ? " gemm: " : " ") + "attn_in   14336x5120 T=" + std::to_string(t), worst, bound);
        }
        {
            const int n = 16384;
            std::vector<std::uint8_t> tiled;
            tile_rows(g, n, 5, tiled);
            DeviceBuf wb(tiled.size());
            CK(hipMemcpy(wb.p, tiled.data(), tiled.size(), hipMemcpyHostToDevice));
            const Weight w = make_weight(wb.p, tiled.size(), g.qtype(), n, k, QuantLayout::GgmlBlocks);
            DeviceBuf qd(static_cast<std::size_t>(t) * 10240 * 2), zd(static_cast<std::size_t>(t) * 6144 * 2);
            Tensor qkv(qd.p, DType::BF16, {10240, t}), z(zd.p, DType::BF16, {6144, t});
            iq_gdn_input_dispatch(x, w, qkv, z, stream);
            CK(hipDeviceSynchronize());
            std::vector<std::uint16_t> hq(static_cast<std::size_t>(t) * 10240), hz(static_cast<std::size_t>(t) * 6144);
            CK(hipMemcpy(hq.data(), qd.p, hq.size() * 2, hipMemcpyDeviceToHost));
            CK(hipMemcpy(hz.data(), zd.p, hz.size() * 2, hipMemcpyDeviceToHost));
            double worst = 0, bound = 1;
            bool ok = true;
            for (int tt = 0; tt < t; ++tt) {
                for (int r = 0; r < n; ++r) {
                    const int gr = (r + 5) % g.n;
                    const std::uint16_t got = r < 10240 ? hq[static_cast<std::size_t>(tt) * 10240 + r] : hz[static_cast<std::size_t>(tt) * 6144 + (r - 10240)];
                    ok &= close_bf16(got, yg[tt][gr], sg[tt][gr], worst, bound);
                }
            }
            report(ok, std::string(g.name()) + (forced == 2 ? " fp8: " : forced ? " gemm: " : " ") + "gdn_in    16384x5120 T=" + std::to_string(t), worst, bound);
        }
        {
            const int ni = 2048;
            std::vector<std::uint8_t> gate_rows, up_rows, all;
            tile_rows(g, ni, 0, gate_rows);
            tile_rows(g, ni, 11, up_rows);
            all = gate_rows;
            all.insert(all.end(), up_rows.begin(), up_rows.end());
            DeviceBuf wb(all.size());
            CK(hipMemcpy(wb.p, all.data(), all.size(), hipMemcpyHostToDevice));
            const Weight w = make_weight(wb.p, all.size(), g.qtype(), 2 * ni, k, QuantLayout::GgmlBlocks);
            GuardedBuf od(static_cast<std::size_t>(t) * ni * 2);
            Tensor out(od.p, DType::BF16, {ni, t});
            iq_linear_swiglu_dispatch(x, w, out, stream);
            CK(hipDeviceSynchronize());
            std::vector<std::uint16_t> ho(static_cast<std::size_t>(t) * ni);
            CK(hipMemcpy(ho.data(), od.p, ho.size() * 2, hipMemcpyDeviceToHost));
            double worst = 0, bound = 1;
            bool ok = od.intact();
            for (int tt = 0; tt < t; ++tt) {
                for (int i = 0; i < ni; ++i) {
                    const double gv = yg[tt][i % g.n], uv = yg[tt][(i + 11) % g.n];
                    const double ref = gv / (1.0 + std::exp(-gv)) * uv;
                    const double sgv = sg[tt][i % g.n], suv = sg[tt][(i + 11) % g.n];
                    const double scale = std::fabs(uv) * 1.1 * g_tol_scale * sgv + std::fabs(gv / (1.0 + std::exp(-gv))) * g_tol_scale * suv;
                    const double tol = scale + std::fabs(ref) / 128.0 + 1e-12;
                    const double err = std::fabs(static_cast<double>(bf2f(ho[static_cast<std::size_t>(tt) * ni + i])) - ref);
                    worst = std::max(worst, err / tol);
                    ok &= err <= tol;
                }
            }
            report(ok, std::string(g.name()) + (forced == 2 ? " fp8: " : forced ? " gemm: " : " ") + "swiglu    2x2048x5120 T=" + std::to_string(t), worst, bound);
        }
    }
    }
    iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
    iq_set_fp8_prefill(-1, 0);
    g_tol_scale = 4e-3;
}

void bench_one(const Golden& g) {
    struct Shape { const char* name; int n; int k_need; };
    const Shape shapes[] = {{"gate_up", 34816, 5120}, {"gdn_in", 16384, 5120}, {"head", 141312, 5120}, {"down", 5120, 17408}};
    for (const Shape& s : shapes) {
        if (g.k != s.k_need) { continue; }
        std::vector<std::uint8_t> tiled;
        tile_rows(g, s.n, 0, tiled);
        const std::size_t bytes = tiled.size();
        const int copies = static_cast<int>(std::max<std::size_t>(2, (std::size_t{480} << 20) / bytes + 1));
        std::vector<void*> wd(copies);
        for (int c = 0; c < copies; ++c) { CK(hipMalloc(&wd[c], bytes)); CK(hipMemcpy(wd[c], tiled.data(), bytes, hipMemcpyHostToDevice)); }
        for (const int t : {1, 2, 4, 8, 16}) {
            DeviceBuf xd(static_cast<std::size_t>(t) * g.k * 2), od(static_cast<std::size_t>(t) * s.n * 2);
            std::vector<std::uint16_t> xb(static_cast<std::size_t>(t) * g.k);
            Lcg rng(9);
            for (auto& v : xb) { v = f2bf(rng.next()); }
            CK(hipMemcpy(xd.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
            Tensor x(xd.p, DType::BF16, {g.k, t}), out(od.p, DType::BF16, {s.n, t});
            hipEvent_t e0, e1;
            CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
            const int iters = copies * 4;
            for (int i = 0; i < copies; ++i) { Weight w = make_weight(wd[i], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_dispatch(x, w, out, nullptr); }
            CK(hipDeviceSynchronize());
            CK(hipEventRecord(e0, nullptr));
            for (int i = 0; i < iters; ++i) { Weight w = make_weight(wd[i % copies], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_dispatch(x, w, out, nullptr); }
            CK(hipEventRecord(e1, nullptr));
            CK(hipEventSynchronize(e1));
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / iters;
            std::uint8_t* act = nullptr;
            CK(hipMalloc(reinterpret_cast<void**>(&act), starlight::ops::detail::iq::act_scratch_bytes(16, g.k)));
            const int fmt = g.type;
            const int tp = t > 8 ? 16 : starlight::ops::detail::iq::pad_columns(t);
            starlight::ops::detail::iq::launch_quantize(static_cast<const std::uint16_t*>(xd.p), act, g.k, t, tp, false, 16, nullptr);
            struct Epi { std::uint16_t* o; int n; __device__ __forceinline__ void apply(int row, int tok, float v) const { o[static_cast<std::size_t>(tok) * n + row] = static_cast<std::uint16_t>(__float_as_uint(v) >> 16); } };
            CK(hipDeviceSynchronize());
            hipEvent_t k0, k1;
            CK(hipEventCreate(&k0)); CK(hipEventCreate(&k1));
            CK(hipEventRecord(k0, nullptr));
            if (t <= 8) {
                for (int i = 0; i < iters; ++i) { starlight::ops::detail::iq::launch_gemv(fmt, tp, t, static_cast<const std::uint8_t*>(wd[i % copies]), act, s.n, g.k, 32, Epi{static_cast<std::uint16_t*>(od.p), s.n}, nullptr); }
            }
            CK(hipEventRecord(k1, nullptr));
            CK(hipEventSynchronize(k1));
            float ms2 = 0;
            CK(hipEventElapsedTime(&ms2, k0, k1));
            const double us2 = ms2 * 1000.0 / iters;
            double us3 = 0.0;
            if (t >= 5) {
                starlight::ops::detail::iq::launch_quantize(static_cast<const std::uint16_t*>(xd.p), act, g.k, t, 16, false, 16, nullptr);
                CK(hipDeviceSynchronize());
                hipEvent_t m0, m1;
                CK(hipEventCreate(&m0)); CK(hipEventCreate(&m1));
                CK(hipEventRecord(m0, nullptr));
                for (int i = 0; i < iters; ++i) { starlight::ops::detail::iq::launch_wmma8(fmt, static_cast<const std::uint8_t*>(wd[i % copies]), act, s.n, g.k, t, 32, Epi{static_cast<std::uint16_t*>(od.p), s.n}, nullptr); }
                CK(hipEventRecord(m1, nullptr));
                CK(hipEventSynchronize(m1));
                float ms3 = 0;
                CK(hipEventElapsedTime(&ms3, m0, m1));
                us3 = ms3 * 1000.0 / iters;
                CK(hipEventDestroy(m0)); CK(hipEventDestroy(m1));
            }
            CK(hipEventDestroy(k0)); CK(hipEventDestroy(k1)); (void)hipFree(act);
            const double us2s = t <= 8 ? us2 : 0.0;
            std::printf("  bench %-7s %-9s T=%d  %8.1f us  %6.1f GB/s  (%.0f%% of 634)   gemv-only %7.1f us (%.0f%%)   wmma8-only %7.1f us (%.0f%%)\n", g.name(), s.name, t, us, static_cast<double>(bytes) / (us * 1e-6) / 1e9, 100.0 * static_cast<double>(bytes) / (us * 1e-6) / 1e9 / 634.0, us2s, us2s > 0 ? 100.0 * static_cast<double>(bytes) / (us2s * 1e-6) / 1e9 / 634.0 : 0.0, us3, us3 > 0 ? 100.0 * static_cast<double>(bytes) / (us3 * 1e-6) / 1e9 / 634.0 : 0.0);
            CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
        }
        if (s.n == 34816) {
            const int ni = s.n / 2;
            for (const int t : {1, 2, 4, 8, 16}) {
                DeviceBuf xd(static_cast<std::size_t>(t) * g.k * 2), od(static_cast<std::size_t>(t) * ni * 2);
                std::vector<std::uint16_t> xb(static_cast<std::size_t>(t) * g.k);
                Lcg rng(9);
                for (auto& v : xb) { v = f2bf(rng.next()); }
                CK(hipMemcpy(xd.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
                Tensor x(xd.p, DType::BF16, {g.k, t}), out(od.p, DType::BF16, {ni, t});
                hipEvent_t e0, e1;
                CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
                const int iters = copies * 4;
                for (int i = 0; i < copies; ++i) { Weight w = make_weight(wd[i], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_swiglu_dispatch(x, w, out, nullptr); }
                CK(hipDeviceSynchronize());
                CK(hipEventRecord(e0, nullptr));
                for (int i = 0; i < iters; ++i) { Weight w = make_weight(wd[i % copies], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_swiglu_dispatch(x, w, out, nullptr); }
                CK(hipEventRecord(e1, nullptr));
                CK(hipEventSynchronize(e1));
                float ms = 0;
                CK(hipEventElapsedTime(&ms, e0, e1));
                const double us = ms * 1000.0 / iters;
                std::printf("  bench %-7s %-9s T=%d  %8.1f us  %6.1f GB/s  (%.0f%% of 634)   [fused swiglu]\n", g.name(), "gu_swiglu", t, us, static_cast<double>(bytes) / (us * 1e-6) / 1e9, 100.0 * static_cast<double>(bytes) / (us * 1e-6) / 1e9 / 634.0);
                CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
            }
        }
        iq_set_gemm_min_tokens(1);
        for (const int t : {1, 2, 4, 8, 16, 64, 256, 512, 2048}) {
            DeviceBuf xd(static_cast<std::size_t>(t) * g.k * 2), od(static_cast<std::size_t>(t) * s.n * 2);
            std::vector<std::uint16_t> xb(static_cast<std::size_t>(t) * g.k);
            Lcg rng(9);
            for (auto& v : xb) { v = f2bf(rng.next()); }
            CK(hipMemcpy(xd.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
            Tensor x(xd.p, DType::BF16, {g.k, t}), out(od.p, DType::BF16, {s.n, t});
            hipEvent_t e0, e1;
            CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
            const int iters = copies * 2;
            for (int i = 0; i < copies; ++i) { Weight w = make_weight(wd[i], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_dispatch(x, w, out, nullptr); }
            CK(hipDeviceSynchronize());
            CK(hipEventRecord(e0, nullptr));
            for (int i = 0; i < iters; ++i) { Weight w = make_weight(wd[i % copies], bytes, g.qtype(), s.n, g.k, QuantLayout::GgmlBlocks); iq_linear_dispatch(x, w, out, nullptr); }
            CK(hipEventRecord(e1, nullptr));
            CK(hipEventSynchronize(e1));
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / iters;
            const double tflops = 2.0 * s.n * g.k * t / (us * 1e-6) / 1e12;
            std::printf("  bench %-7s %-9s T=%-3d GEMM  %9.1f us  %6.2f TFLOPS  %7.1f tok/s per layer-op\n", g.name(), s.name, t, us, tflops, t / (us * 1e-6));
            CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
        }
        iq_set_gemm_min_tokens(0);
    iq_set_gemm_tile_tokens(0);
    iq_set_fp8_prefill(-1, 0);
    g_tol_scale = 4e-3;
        for (void* p : wd) { (void)hipFree(p); }
    }
}

}

int main(int argc, char** argv) {
    bool bench = false;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") { bench = true; } else { files.push_back(argv[i]); }
    }
    if (files.empty()) { std::fprintf(stderr, "usage: iq_gemv_cell [--bench] GOLDEN.bin ...\n"); return 2; }
    int dev = 0;
    CK(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, dev));
    std::printf("device: %s\n", prop.name);
    for (const std::string& path : files) {
        Golden g;
        if (!load_golden(path.c_str(), g)) { return 2; }
        std::printf("== %s  (%s N=%d K=%d)\n", path.c_str(), g.name(), g.n, g.k);
        const bool tiled_v = path.find("ssmout") != std::string::npos;
        run_one(g, tiled_v);
        if (!tiled_v) { run_structured(g); }
        if (bench) { bench_one(g); }
    }
    std::printf("\nRESULT: %s  (%d cases, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
