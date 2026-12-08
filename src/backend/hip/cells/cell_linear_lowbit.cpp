#include "backend/hip/arena.h"
#include "backend/hip/device.h"
#include "core/tensor.h"
#include "starlight/ops/linear.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using starlight::DType;
using starlight::QType;
using starlight::QuantLayout;
using starlight::Tensor;
using starlight::Weight;
using namespace starlight::hip_backend;

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++g_fail; }
}

std::uint16_t f16_bits(float v) {
    _Float16 h = static_cast<_Float16>(v);
    std::uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}
float f16_value(std::uint16_t b) {
    _Float16 h{};
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
}
std::uint16_t bf16_rne(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return static_cast<std::uint16_t>(b >> 16);
}
float bf16_value(std::uint16_t h) {
    std::uint32_t b = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

struct Rng {
    std::uint32_t s;
    explicit Rng(std::uint32_t seed) : s(seed * 2654435761u + 12345u) {}
    std::uint32_t next() { s = s * 1664525u + 1013904223u; return s >> 8; }
};

struct Fixture {
    int bits = 3, n = 0, k = 0;
    std::vector<std::int8_t> codes;
    std::vector<std::uint16_t> scales;
};

Fixture make_fixture(int bits, int n, int k, std::uint32_t seed, int regime) {
    Fixture f;
    f.bits = bits;
    f.n = n;
    f.k = k;
    const int lo = -(1 << (bits - 1)), hi = (1 << (bits - 1)) - 1;
    Rng rng(seed);
    f.codes.resize(static_cast<std::size_t>(n) * k);
    for (auto& c : f.codes) {
        if (regime == 1) { c = static_cast<std::int8_t>((rng.next() & 1) ? lo : hi); }
        else { c = static_cast<std::int8_t>(lo + static_cast<int>(rng.next() % static_cast<unsigned>(hi - lo + 1))); }
    }
    const int groups = k / 64;
    f.scales.resize(static_cast<std::size_t>(n) * groups);
    for (auto& s : f.scales) {
        const float mag = 0.0007f + 0.0013f * static_cast<float>(rng.next() % 97);
        const bool neg = (rng.next() & 1) != 0;
        s = f16_bits(regime == 2 && rng.next() % 11 == 0 ? 0.0f : (neg ? -mag : mag));
    }
    return f;
}

std::vector<std::uint8_t> pack(const Fixture& f, int bits) {
    const int groups = f.k / 64;
    const int gb = bits * 8;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(f.n) * groups * gb, 0);
    for (int r = 0; r < f.n; ++r) {
        for (int g = 0; g < groups; ++g) {
            const std::int8_t* c = &f.codes[static_cast<std::size_t>(r) * f.k + static_cast<std::size_t>(g) * 64];
            std::uint8_t* o = &out[(static_cast<std::size_t>(r) * groups + g) * gb];
            if (bits == 3) {
                for (int p = 0; p < 8; ++p) {
                    std::uint32_t v = 0;
                    for (int w = 0; w < 8; ++w) { v |= (static_cast<std::uint32_t>(c[p * 8 + w]) & 7u) << (3 * w); }
                    o[p * 3 + 0] = static_cast<std::uint8_t>(v & 0xff);
                    o[p * 3 + 1] = static_cast<std::uint8_t>((v >> 8) & 0xff);
                    o[p * 3 + 2] = static_cast<std::uint8_t>((v >> 16) & 0xff);
                }
            } else if (bits == 2) {
                for (int b = 0; b < 16; ++b) {
                    std::uint32_t v = 0;
                    for (int j = 0; j < 4; ++j) { v |= (static_cast<std::uint32_t>(c[b * 4 + j]) & 3u) << (2 * j); }
                    o[b] = static_cast<std::uint8_t>(v);
                }
            } else {
                for (int b = 0; b < 32; ++b) {
                    o[b] = static_cast<std::uint8_t>((static_cast<unsigned>(c[2 * b]) & 0xfu) | ((static_cast<unsigned>(c[2 * b + 1]) & 0xfu) << 4));
                }
            }
        }
    }
    return out;
}

Weight make_weight(QType qt, int n, int k, const void* q, const void* s) {
    Weight w{};
    w.qtype = qt;
    w.layout = QuantLayout::RowSplit;
    w.n = n;
    w.k = k;
    w.group = 64;
    w.group_size = 64;
    w.ndim = 2;
    w.shape[0] = n;
    w.shape[1] = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.qdata = const_cast<void*>(q);
    w.scales = const_cast<void*>(s);
    w.scale_dtype = DType::FP16;
    w.scale_ne[0] = k / 64;
    w.scale_ne[1] = n;
    return w;
}

constexpr int kMaxT = 100;

struct Bench {
    DeviceContext gpu{0};
    std::vector<std::uint16_t> x_bits;
    DeviceBuffer dx;
    int k = 0;
    Bench(int k_, std::uint32_t seed) : x_bits(static_cast<std::size_t>(k_) * kMaxT), dx(0, static_cast<std::size_t>(k_) * kMaxT * 2), k(k_) {
        Rng rng(seed);
        for (std::size_t i = 0; i < x_bits.size(); ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.0023f) * 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.037f) + 0.05f * (static_cast<float>(rng.next() % 200) / 100.0f - 1.0f);
            x_bits[i] = bf16_rne(v);
        }
        dx.copy_from_host(x_bits.data(), x_bits.size() * 2);
    }
};

struct Run {
    std::vector<std::uint16_t> out;
    bool guard_intact = true;
    bool threw = false;
    std::string what;
};
Run run_linear(Bench& b, const Weight& w, int t, std::uint16_t poison) {
    const int n = w.n;
    const std::size_t guard_tokens = 16;
    const std::size_t total = static_cast<std::size_t>(n) * (static_cast<std::size_t>(t) + guard_tokens);
    DeviceBuffer dy(0, total * 2);
    std::vector<std::uint16_t> init(total, poison);
    dy.copy_from_host(init.data(), total * 2);
    Run r;
    try {
        Tensor xt(b.dx.p, DType::BF16, {b.k, t});
        Tensor ot(dy.p, DType::BF16, {n, t});
        starlight::ops::linear(xt, w, ot, b.gpu.stream);
        b.gpu.synchronize();
    } catch (const std::invalid_argument& e) {
        r.threw = true;
        r.what = e.what();
    }
    std::vector<std::uint16_t> all(total);
    STARLIGHT_HIP_CHECK(hipMemcpy(all.data(), dy.p, total * 2, hipMemcpyDeviceToHost));
    r.out.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(n) * t));
    for (std::size_t i = static_cast<std::size_t>(n) * t; i < total; ++i) { r.guard_intact = r.guard_intact && all[i] == poison; }
    return r;
}

std::size_t count_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    if (a.size() != b.size()) { return a.size() + b.size(); }
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { d += a[i] != b[i]; }
    return d;
}

struct Planes {
    DeviceBuffer q, s;
    Planes(const std::vector<std::uint8_t>& qb, const std::vector<std::uint16_t>& sb, std::size_t pad_front = 0)
        : q(0, qb.size() + pad_front), s(0, sb.size() * 2) {
        std::vector<std::uint8_t> padded(qb.size() + pad_front, 0);
        std::copy(qb.begin(), qb.end(), padded.begin() + static_cast<std::ptrdiff_t>(pad_front));
        q.copy_from_host(padded.data(), padded.size());
        s.copy_from_host(sb.data(), sb.size() * 2);
    }
    const void* qdata(std::size_t pad_front = 0) const { return static_cast<const std::uint8_t*>(q.p) + pad_front; }
};

void oracle_row(const Fixture& f, const std::vector<std::uint16_t>& x_bits, int r, int t, double& ref, double& l1) {
    const int groups = f.k / 64;
    ref = 0.0;
    l1 = 0.0;
    for (int g = 0; g < groups; ++g) {
        const float sc = f16_value(f.scales[static_cast<std::size_t>(r) * groups + g]);
        for (int i = 0; i < 64; ++i) {
            const int kk = g * 64 + i;
            const float wv = bf16_value(bf16_rne(static_cast<float>(f.codes[static_cast<std::size_t>(r) * f.k + kk]) * sc));
            const double term = static_cast<double>(wv) * static_cast<double>(bf16_value(x_bits[static_cast<std::size_t>(t) * f.k + kk]));
            ref += term;
            l1 += std::fabs(term);
        }
    }
}

bool oracle_ok(const Fixture& f, const std::vector<std::uint16_t>& x_bits, const std::vector<std::uint16_t>& out, int t, std::size_t& checked, double& worst) {
    bool ok = true;
    std::vector<int> rows;
    for (int r = 0; r < f.n; r += 37) { rows.push_back(r); }
    for (int r = std::max(0, f.n - 16); r < f.n; ++r) { rows.push_back(r); }
    for (int r = 0; r < std::min(16, f.n); ++r) { rows.push_back(r); }
    for (int tok = 0; tok < t; ++tok) {
        for (int r : rows) {
            double ref, l1;
            oracle_row(f, x_bits, r, tok, ref, l1);
            const double got = static_cast<double>(bf16_value(out[static_cast<std::size_t>(tok) * f.n + r]));
            const double tol = 0.0079 * std::fabs(ref) + 4e-5 * l1 + 1e-6;
            const double err = std::fabs(got - ref);
            worst = std::max(worst, tol > 0 ? err / tol : 0.0);
            ++checked;
            if (!(err <= tol)) { ok = false; }
        }
    }
    return ok;
}

void shape_cell(int bits, int n, int k, bool full_t_grid, std::uint32_t seed, int regime) {
    const QType lowq = bits == 3 ? QType::Q3G64_F16S : QType::Q2G64_F16S;
    const char* nm = bits == 3 ? "Q3G64" : "Q2G64";
    const Fixture f = make_fixture(bits, n, k, seed, regime);
    const auto low = pack(f, bits);
    const auto q4 = pack(f, 4);
    Planes plow(low, f.scales), pq4(q4, f.scales);
    Bench b(k, seed ^ 0x9e37u);
    const Weight wl = make_weight(lowq, n, k, plow.q.p, plow.s.p);
    const Weight w4 = make_weight(QType::Q4G64_F16S, n, k, pq4.q.p, pq4.s.p);

    std::vector<int> ts;
    if (full_t_grid) { for (int t = 1; t <= 16; ++t) { ts.push_back(t); } }
    else { ts = {1, 2, 5, 8, 9, 16}; }
    for (int t : {17, 31, 33, 100}) { ts.push_back(t); }

    std::size_t bit_bad = 0, runs = 0, checked = 0, unwritten = 0, guard_bad = 0, nondet = 0;
    double worst = 0.0;
    bool oracle_all = true;
    for (int t : ts) {
        const Run a = run_linear(b, wl, t, 0xA5A5);
        const Run a2 = run_linear(b, wl, t, 0x5A5A);
        const Run ref = run_linear(b, w4, t, 0xA5A5);
        ++runs;
        if (a.threw || a2.threw || ref.threw) {
            std::printf("  %s %dx%d T=%d: unexpected refusal: %s%s\n", nm, n, k, t, a.what.c_str(), ref.what.c_str());
            ++bit_bad;
            continue;
        }
        bit_bad += count_diff(a.out, ref.out) != 0;
        nondet += count_diff(a.out, a2.out) != 0;
        for (std::size_t i = 0; i < a.out.size(); ++i) { unwritten += a.out[i] == 0xA5A5 && a2.out[i] == 0x5A5A; }
        guard_bad += (!a.guard_intact) || (!a2.guard_intact);
        oracle_all = oracle_ok(f, b.x_bits, a.out, std::min(t, 4), checked, worst) && oracle_all;
        if (t > 4) {
            std::vector<std::uint16_t> tail(static_cast<std::size_t>(n));
            for (int r = 0; r < n; ++r) { tail[static_cast<std::size_t>(r)] = a.out[static_cast<std::size_t>(t - 1) * n + r]; }
            std::vector<std::uint16_t> xt_bits(b.x_bits.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(t - 1) * k),
                                               b.x_bits.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(t) * k));
            oracle_all = oracle_ok(f, xt_bits, tail, 1, checked, worst) && oracle_all;
        }
    }
    char tag[160];
    std::snprintf(tag, sizeof(tag), "%s %5dx%-5d regime %d (%zu widths)", nm, n, k, regime, runs);
    check(bit_bad == 0, std::string(tag) + ": bit-identical to the same codes in the Q4G64 container (T 1..16 + sliced 17/31/33/100 through ops::linear)");
    check(oracle_all, std::string(tag) + ": fp64 oracle on " + std::to_string(checked) + " sampled outputs (worst error / tolerance " + std::to_string(worst) + ")");
    check(unwritten == 0 && guard_bad == 0, std::string(tag) + ": every [N,T] element written, guard band past token T untouched");
    check(nondet == 0, std::string(tag) + ": deterministic across repeats (two poisons, same bits)");
}

void falsifier_cell(int bits) {
    const QType lowq = bits == 3 ? QType::Q3G64_F16S : QType::Q2G64_F16S;
    const char* nm = bits == 3 ? "Q3G64" : "Q2G64";
    const int n = 256, k = 5120, t = 8;
    const Fixture f = make_fixture(bits, n, k, 77u + static_cast<unsigned>(bits), 0);
    const auto low = pack(f, bits);
    Planes plow(low, f.scales);
    Bench b(k, 4242u);
    const Weight wl = make_weight(lowq, n, k, plow.q.p, plow.s.p);
    const Run kernel = run_linear(b, wl, t, 0xA5A5);

    auto q4_ref = [&](const Fixture& g, const std::vector<std::uint16_t>* scale_override = nullptr) {
        const auto q4 = pack(g, 4);
        Planes p(q4, scale_override ? *scale_override : g.scales);
        const Weight w4 = make_weight(QType::Q4G64_F16S, n, k, p.q.p, p.s.p);
        return run_linear(b, w4, t, 0xA5A5).out;
    };
    const auto honest = q4_ref(f);
    check(count_diff(kernel.out, honest) == 0, std::string(nm) + " falsifier baseline: the honest Q4-container reference is bit-identical");
    {
        Fixture g = f;
        for (int r = 0; r < n; ++r) {
            for (int gi = 0; gi < k / 64; ++gi) {
                std::int8_t* c = &g.codes[static_cast<std::size_t>(r) * k + static_cast<std::size_t>(gi) * 64];
                std::swap_ranges(c, c + 32, c + 32);
            }
        }
        check(count_diff(kernel.out, q4_ref(g)) > 0, std::string(nm) + " falsifier: halves-swapped reference differs from the kernel (a half-lane slot bug would be seen)");
    }
    {
        Fixture g = f;
        for (int r = 0; r < n; ++r) {
            for (int gi = 0; gi < k / 64; ++gi) {
                std::int8_t* c = &g.codes[static_cast<std::size_t>(r) * k + static_cast<std::size_t>(gi) * 64];
                for (int h = 0; h < 2; ++h) {
                    for (int s = 0; s < 2; ++s) { std::swap_ranges(c + h * 32 + s * 8, c + h * 32 + s * 8 + 8, c + h * 32 + (3 - s) * 8); }
                }
            }
        }
        check(count_diff(kernel.out, q4_ref(g)) > 0, std::string(nm) + " falsifier: slot-permuted reference differs from the kernel");
    }
    {
        Fixture g = f;
        for (auto& c : g.codes) { if (c < 0) { c = static_cast<std::int8_t>(c + (1 << bits)); } }
        check(count_diff(kernel.out, q4_ref(g)) > 0, std::string(nm) + " falsifier: unsigned-code reference differs from the kernel (a sign-extension bug would be seen)");
    }
    {
        std::vector<std::uint16_t> sc = f.scales;
        std::rotate(sc.begin(), sc.begin() + 1, sc.end());
        check(count_diff(kernel.out, q4_ref(f, &sc)) > 0, std::string(nm) + " falsifier: scale-off-by-one reference differs from the kernel");
    }
    {
        Fixture g = f;
        g.codes[static_cast<std::size_t>(3) * k + 100] = static_cast<std::int8_t>(g.codes[static_cast<std::size_t>(3) * k + 100] == 0 ? 1 : 0);
        const auto ref = q4_ref(g);
        std::size_t other = 0, row3 = 0;
        for (int tok = 0; tok < t; ++tok) {
            for (int r = 0; r < n; ++r) {
                const bool d = kernel.out[static_cast<std::size_t>(tok) * n + r] != ref[static_cast<std::size_t>(tok) * n + r];
                if (r == 3) { row3 += d; } else { other += d; }
            }
        }
        check(row3 > 0 && other == 0, std::string(nm) + " falsifier: one flipped code changes row 3 in " + std::to_string(row3) + " of 8 tokens and no other row (" + std::to_string(other) + ")");
    }
}

void refusal_cell(int bits) {
    const QType lowq = bits == 3 ? QType::Q3G64_F16S : QType::Q2G64_F16S;
    const char* nm = bits == 3 ? "Q3G64" : "Q2G64";
    const int n = 64, k = 256;
    const Fixture f = make_fixture(bits, n, k, 5u + static_cast<unsigned>(bits), 0);
    const auto low = pack(f, bits);
    Planes plow(low, f.scales, 16);
    Bench b(k, 99u);
    int bad = 0, cases = 0;
    auto expect_refusal = [&](const char* label, const Weight& w, int t) {
        ++cases;
        const Run r = run_linear(b, w, t, 0xA5A5);
        const bool all_poison = std::all_of(r.out.begin(), r.out.end(), [](std::uint16_t v) { return v == 0xA5A5; });
        const bool ok = r.threw && all_poison && r.guard_intact;
        if (!ok) { ++bad; std::printf("  refusal '%s' (%s): threw=%d output_untouched=%d FAIL\n", label, nm, r.threw, all_poison && r.guard_intact); }
    };
    Weight good = make_weight(lowq, n, k, plow.qdata(16), plow.s.p);
    {
        const Run r = run_linear(b, good, 4, 0xA5A5);
        check(!r.threw, std::string(nm) + " refusal baseline: the unmodified weight runs");
    }
    { Weight w = good; w.qdata = const_cast<void*>(plow.qdata(17)); expect_refusal("misaligned code plane (+1)", w, 4); }
    { Weight w = good; w.qdata = const_cast<void*>(plow.qdata(18)); expect_refusal("misaligned code plane (+2)", w, 4); }
    { Weight w = good; w.scales = nullptr; expect_refusal("null scales", w, 4); }
    { Weight w = good; w.qdata = nullptr; expect_refusal("null codes", w, 4); }
    { Weight w = good; w.group = 32; w.group_size = 32; expect_refusal("group 32", w, 4); }
    { Weight w = good; w.scale_dtype = DType::BF16; expect_refusal("BF16 scales", w, 4); }
    { Weight w = good; w.layout = QuantLayout::BlockScaleK16M128x4; expect_refusal("wrong layout", w, 4); }
    { Weight w = good; w.padded_shape[1] = k + 64; expect_refusal("padded K != K", w, 4); }
    {
        Bench b96(96, 98u);
        Weight w = make_weight(lowq, n, 96, plow.qdata(16), plow.s.p);
        w.scale_ne[0] = 1;
        ++cases;
        const Run r = run_linear(b96, w, 4, 0xA5A5);
        const bool all_poison = std::all_of(r.out.begin(), r.out.end(), [](std::uint16_t v) { return v == 0xA5A5; });
        if (!(r.threw && all_poison && r.guard_intact)) { ++bad; std::printf("  refusal 'K %% 64 != 0' (%s): threw=%d untouched=%d FAIL\n", nm, r.threw, all_poison); }
    }
    { Weight w = good; w.k = 192; expect_refusal("weight K disagrees with the activations (192 vs 256)", w, 4); }
    {
        Weight w = good; w.n = 24; w.shape[0] = 24; w.padded_shape[0] = 24; w.scale_ne[1] = 24;
        ++cases;
        const Run r = run_linear(b, w, 4, 0xA5A5);
        const bool all_poison = std::all_of(r.out.begin(), r.out.end(), [](std::uint16_t v) { return v == 0xA5A5; });
        if (!(r.threw && all_poison && r.guard_intact)) { ++bad; std::printf("  refusal 'N %% 16 != 0' (%s): threw=%d untouched=%d FAIL\n", nm, r.threw, all_poison); }
    }
    {
        Weight w = good; w.qtype = QType::Q5G64_F16S; expect_refusal("unrouted qtype (Q5G64)", w, 4);
    }
    check(bad == 0, std::string(nm) + ": " + std::to_string(cases) + " refusals throw std::invalid_argument and leave the output untouched");
}

}

namespace starlight::ops::detail {
void w8_dispatch(const Tensor&, const Weight&, Tensor&, LinearPolicy, hipStream_t) {
    throw std::logic_error("cell_linear_lowbit: a low-bit cell reached the W8 dispatcher");
}
}

int main(int argc, char** argv) {
    const bool lut_child = argc == 2 && std::strcmp(argv[1], "--lut-arm") == 0;
    const bool own_half_child = lut_child || (argc == 2 && std::strcmp(argv[1], "--own-half-arm") == 0);
    if (::setenv("STARLIGHT_GFX11_Q4_OWN_HALF", own_half_child ? "1" : "0", 1) != 0 ||
        ::setenv("STARLIGHT_GFX11_QLOW_OWN_HALF", own_half_child ? "1" : "0", 1) != 0 ||
        ::setenv("STARLIGHT_GFX11_Q4_LUT", lut_child ? "1" : "0", 1) != 0) {
        std::perror("setenv low-bit arm");
        return 2;
    }
    std::printf("cell_linear_lowbit: ops::linear on Q3G64_F16S / Q2G64_F16S (DFlash2 low-bit drafter rows); arm=%s\n",
                lut_child ? "gfx11-exact-lut" : own_half_child ? "gfx11-own-half" : "base");
    struct Shape { int n, k; bool full; };
    const Shape shapes[] = {
        {16, 128, true},
        {48, 192, true},
        {256, 5120, true},
        {1024, 5120, true},
        {4096, 5120, false},
        {5120, 4096, false},
        {17408, 5120, false},
        {5120, 17408, false},
        {5120, 25600, false},
    };
    for (int bits : {3, 2}) {
        std::printf("== %s\n", bits == 3 ? "Q3G64_F16S" : "Q2G64_F16S");
        std::uint32_t seed = 100u + static_cast<std::uint32_t>(bits);
        for (const Shape& s : shapes) {
            shape_cell(bits, s.n, s.k, s.full, seed++, 0);
        }
        shape_cell(bits, 1024, 5120, false, seed++, 1);
        shape_cell(bits, 1024, 5120, false, seed++, 2);
        falsifier_cell(bits);
        refusal_cell(bits);
    }
    if (g_fail == 0 && !own_half_child) {
        hipDeviceProp_t properties{};
        STARLIGHT_HIP_CHECK(hipGetDeviceProperties(&properties, 0));
        if (std::strncmp(properties.gcnArchName, "gfx11", 5) == 0) {
            std::fflush(stdout);
            for (const char* mode : {"--own-half-arm", "--lut-arm"}) {
                char* child_args[] = {argv[0], const_cast<char*>(mode), nullptr};
                pid_t pid = -1;
                const int spawn_rc = ::posix_spawnp(&pid, argv[0], nullptr, nullptr, child_args, environ);
                int status = 0;
                const bool ok = spawn_rc == 0 && ::waitpid(pid, &status, 0) == pid &&
                                WIFEXITED(status) && WEXITSTATUS(status) == 0;
                check(ok, std::string("permanent gfx11 ") + mode +
                          ": unchanged cross-format identity, fp64 oracles and falsifiers");
            }
        }
    }
    if (g_fail == 0) {
        std::puts("PASS");
        return 0;
    }
    std::printf("FAIL (%d checks)\n", g_fail);
    return 1;
}
