#include "ops/linear/linear_test_common.h"

#include "ops/linear/q4/q4_launch.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace lt = starlight::test::linear;
namespace qw = starlight::test::quantized_weight;
namespace dt = starlight::ops::detail;

constexpr int kK = 5120;

std::uint16_t f32_to_f16_bits(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    const std::uint32_t sign = (b >> 16) & 0x8000u;
    const int exp            = static_cast<int>((b >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant       = b & 0x7fffffu;
    if (((b >> 23) & 0xffu) == 0) { return static_cast<std::uint16_t>(sign); }
    if (exp >= 31) { return static_cast<std::uint16_t>(sign | 0x7bffu); }
    if (exp <= 0) {
        if (exp < -10) { return static_cast<std::uint16_t>(sign); }
        mant |= 0x800000u;
        const int shift        = 14 - exp;
        std::uint32_t half_m   = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half_m & 1u))) { ++half_m; }
        return static_cast<std::uint16_t>(sign | half_m);
    }
    std::uint32_t half_m = mant >> 13;
    const std::uint32_t rem = mant & 0x1fffu;
    std::uint32_t out    = (static_cast<std::uint32_t>(exp) << 10) | half_m;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) { ++out; }
    return static_cast<std::uint16_t>(sign | out);
}

float f16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1fu;
    std::uint32_t mant       = h & 0x3ffu;
    std::uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            out = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((mant & 0x3ffu) << 13);
        }
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

struct Planes {
    qw::PackedWeight packed;
    std::unique_ptr<starlight::DeviceBuffer> dev;
    Weight weight{};
    int n = 0;
    std::size_t scale_off = 0;
};

Planes make_planes(int n, std::uint32_t seed, bool adversarial_scales, int k = kK) {
    Planes p;
    p.n      = n;
    p.packed = lt::make_q4g64_f16s_weight(n, k, seed);
    std::mt19937 rng(seed * 2246822519u + 7u);
    const std::size_t code_bytes = static_cast<std::size_t>(n) * k / 2;
    for (std::size_t i = 0; i < code_bytes; ++i) { p.packed.payload[i] = static_cast<std::uint8_t>(rng() & 0xffu); }
    p.scale_off = static_cast<std::size_t>(p.packed.scale_plane_offset);
    const std::size_t groups = static_cast<std::size_t>(n) * (k / 64);
    std::uniform_real_distribution<float> mag(-7.f, 4.f);
    std::uniform_int_distribution<int> sgn(0, 1);
    for (std::size_t g = 0; g < groups; ++g) {
        float v = std::exp2(mag(rng)) * (sgn(rng) ? -1.f : 1.f);
        if (adversarial_scales && (g % 7) == 0) { v = std::ldexp(1.f, -24) * (1 + static_cast<int>(rng() % 1000)); }
        std::uint16_t h = f32_to_f16_bits(v);
        std::memcpy(&p.packed.payload[p.scale_off + g * 2], &h, 2);
    }
    p.dev = std::make_unique<starlight::DeviceBuffer>(p.packed.payload.size());
    p.dev->copy_from_host(p.packed.payload.data(), p.packed.payload.size());
    p.weight = p.packed.device_weight(p.dev->p);
    return p;
}

std::uint16_t bf16_bits(float v) { return starlight::test::f32_to_bf16(v); }

using LaunchFn = std::function<void(const Tensor&, const Weight&, Tensor&, cudaStream_t)>;

std::vector<std::uint16_t> run(const LaunchFn& fn, const Weight& w, starlight::DeviceBuffer& dx, int n, int t,
                               starlight::DeviceBuffer& dout, int k = kK) {
    Tensor x(dx.p, DType::BF16, {k, t});
    Tensor out(dout.p, DType::BF16, {n, t});
    dout.fill(0xff);
    fn(x, w, out, nullptr);
    starlight::test::cuda_synchronize();
    std::vector<std::uint16_t> h(static_cast<std::size_t>(n) * t);
    dout.copy_to_host(h.data(), h.size() * 2);
    return h;
}

struct Variant {
    std::string name;
    int rows;
    LaunchFn fn;
};

int part1_identity() {
    int failures = 0;
    long long cells = 0;
    const int shapes[] = {16, 48, 64, 2048, 3584, 4112, 17408};
    const int tmax     = 16;
    std::mt19937 rng(20261010u);
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(kK) * tmax);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (std::size_t i = 0; i < xbits.size(); ++i) {
        float v = dist(rng);
        const unsigned r = rng() % 64u;
        if (r == 0) { v = 0.f; }
        if (r == 1) { v = -0.f; }
        if (r == 2) { v *= 256.f; }
        if (r == 3) { v *= 1e-30f; }
        xbits[i] = bf16_bits(v);
    }
    starlight::DeviceBuffer dx(xbits.size() * 2);
    dx.copy_from_host(xbits.data(), dx.bytes);

    std::vector<Variant> variants;
    for (const int rows : {16, 32}) {
        for (const int stages : {1, 2}) {
            variants.push_back({"q4_sv_r" + std::to_string(rows) + "s" + std::to_string(stages), rows,
                                [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                                    dt::launch_q4_serve_mma_variant(x, w, o, st, rows, stages);
                                }});
        }
    }
    variants.push_back({"q4_sv_serve", 16, dt::launch_q4_serve_mma});

    for (const int n : shapes) {
        const Planes p = make_planes(n, 1000u + static_cast<std::uint32_t>(n), n == 2048);
        starlight::DeviceBuffer dout(static_cast<std::size_t>(n) * tmax * 2);
        long long shape_mism = 0;
        for (int t = 2; t <= tmax; ++t) {
            const std::vector<std::uint16_t> ref_small = run(dt::launch_q4_small_t_serve, p.weight, dx, n, t, dout);
            std::vector<std::uint16_t> ref = ref_small;
            if ((n % 32) == 0) {
                ref = run(dt::launch_q4_gateup_rows32_serve, p.weight, dx, n, t, dout);
                long long m0 = 0;
                for (std::size_t i = 0; i < ref.size(); ++i) { m0 += (ref[i] != ref_small[i]); }
                if (m0 != 0) {
                    std::printf("FAIL  n=%d T=%d rows32 vs small_t (banked-identical pair): %lld mismatches\n", n, t, m0);
                    ++failures;
                }
            }
            for (const auto& v : variants) {
                if ((n % v.rows) != 0 && v.name != "q4_sv_serve") { continue; }
                const std::vector<std::uint16_t> got = run(v.fn, p.weight, dx, n, t, dout);
                long long mism = 0;
                for (std::size_t i = 0; i < ref.size(); ++i) { mism += (got[i] != ref[i]); }
                ++cells;
                shape_mism += mism;
                if (mism != 0) {
                    ++failures;
                    std::printf("FAIL  n=%d T=%d %s: %lld / %zu outputs differ from the served kernel\n", n, t,
                                v.name.c_str(), mism, ref.size());
                }
            }
        }
        std::printf("part1 n=%-6d T=2..16 x %zu schedules: %lld mismatching outputs\n", n, variants.size(), shape_mism);
    }
    std::printf("part1: %lld (shape, T, schedule) cells, %d failing\n", cells, failures);
    return failures;
}

int part2_one_hot() {
    int failures = 0;
    const int n  = 64;
    const Planes p = make_planes(n, 777u, false);
    const std::size_t scale_off = p.scale_off;
    auto ref_weight = [&](int row, int c) {
        const std::size_t byte = static_cast<std::size_t>(row) * (kK / 2) + static_cast<std::size_t>(c / 2);
        const std::uint8_t b   = p.packed.payload[byte];
        const int nib          = (c & 1) ? (b >> 4) : (b & 0x0f);
        const int s            = (nib ^ 8) - 8;
        std::uint16_t h;
        std::memcpy(&h, &p.packed.payload[scale_off + (static_cast<std::size_t>(row) * (kK / 64) + c / 64) * 2], 2);
        return bf16_bits(static_cast<float>(s) * f16_bits_to_f32(h));
    };

    struct V {
        std::string name;
        LaunchFn fn;
    };
    std::vector<V> vs;
    for (const int rows : {16, 32}) {
        for (const int stages : {1, 2}) {
            vs.push_back({"r" + std::to_string(rows) + "s" + std::to_string(stages),
                          [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                              dt::launch_q4_serve_mma_variant(x, w, o, st, rows, stages);
                          }});
        }
    }
    long long observed = 0;
    for (const int t : {2, 8, 9, 16}) {
        std::vector<std::uint16_t> xbits(static_cast<std::size_t>(kK) * t);
        starlight::DeviceBuffer dx(xbits.size() * 2);
        starlight::DeviceBuffer dout(static_cast<std::size_t>(n) * t * 2);
        for (const auto& v : vs) {
            long long mism = 0;
            for (int c0 = 0; c0 < kK; c0 += t) {
                std::fill(xbits.begin(), xbits.end(), 0);
                for (int col = 0; col < t; ++col) {
                    if (c0 + col < kK) { xbits[static_cast<std::size_t>(col) * kK + c0 + col] = 0x3f80; }
                }
                dx.copy_from_host(xbits.data(), dx.bytes);
                const std::vector<std::uint16_t> got = run(v.fn, p.weight, dx, n, t, dout);
                for (int col = 0; col < t && c0 + col < kK; ++col) {
                    for (int row = 0; row < n; ++row) {
                        const std::uint16_t want = ref_weight(row, c0 + col);
                        const std::uint16_t g    = got[static_cast<std::size_t>(col) * n + row];
                        ++observed;
                        const bool both_zero = ((want & 0x7fffu) == 0) && ((g & 0x7fffu) == 0);
                        if (g != want && !both_zero) { ++mism; }
                    }
                }
            }
            if (mism != 0) {
                ++failures;
                std::printf("FAIL  one-hot %s T=%d: %lld decoded weights differ from the reference\n", v.name.c_str(), t, mism);
            }
        }
    }
    std::printf("part2: %lld one-hot weight observations, %d failing\n", observed, failures);
    return failures;
}

void launch_small_t_slices8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t t = static_cast<std::int32_t>(x.ne[1]);
    std::int32_t off     = 0;
    while (off < t) {
        const std::int32_t left = t - off;
        const std::int32_t cnt  = left >= 10 ? 8 : left;
        const Tensor xs         = x.slice(1, off, cnt);
        Tensor os               = out.slice(1, off, cnt);
        dt::launch_q4_small_t_serve(xs, w, os, stream);
        off += cnt;
    }
}

int part3_wide_identity() {
    int failures      = 0;
    long long cells   = 0;
    constexpr int tmax = dt::kQ4DrafterBandMaxT;
    struct Shape {
        int n;
        int k;
    };
    const Shape shapes[] = {{16, 5120},   {48, 5120},   {64, 5120},    {1024, 5120},  {4112, 5120}, {17408, 5120},
                            {4096, 5120}, {48, 4096},   {1024, 4096},  {5120, 4096},  {48, 17408},  {4112, 17408},
                            {5120, 17408}, {48, 25600}, {1024, 25600}, {5120, 25600}};
    std::mt19937 rng(20261016u);
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(25600) * tmax);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (std::size_t i = 0; i < xbits.size(); ++i) {
        float v = dist(rng);
        const unsigned r = rng() % 64u;
        if (r == 0) { v = 0.f; }
        if (r == 1) { v = -0.f; }
        if (r == 2) { v *= 256.f; }
        if (r == 3) { v *= 1e-30f; }
        xbits[i] = bf16_bits(v);
    }
    starlight::DeviceBuffer dx(xbits.size() * 2);
    dx.copy_from_host(xbits.data(), dx.bytes);

    for (const Shape& sh : shapes) {
        const Planes p = make_planes(sh.n, 4000u + static_cast<std::uint32_t>(sh.n) + static_cast<std::uint32_t>(sh.k),
                                     sh.n == 4112, sh.k);
        starlight::DeviceBuffer dout(static_cast<std::size_t>(sh.n) * tmax * 2);
        long long shape_mism = 0;
        for (int t = dt::kQ4DrafterBandMinT; t <= tmax; ++t) {
            const std::vector<std::uint16_t> ref = run(launch_small_t_slices8, p.weight, dx, sh.n, t, dout, sh.k);
            const std::vector<std::uint16_t> got = run(dt::launch_q4_serve_mma_wide, p.weight, dx, sh.n, t, dout, sh.k);
            long long mism = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) { mism += (got[i] != ref[i]); }
            ++cells;
            shape_mism += mism;
            if (mism != 0) {
                ++failures;
                std::printf("FAIL  wide n=%d k=%d T=%d: %lld / %zu outputs differ from the 8-column-slice chain\n",
                            sh.n, sh.k, t, mism, ref.size());
            }
        }
        std::printf("part3 n=%-6d k=%-6d T=17..24: %lld mismatching outputs\n", sh.n, sh.k, shape_mism);
    }
    std::printf("part3: %lld (shape, T) cells, %d failing\n", cells, failures);
    return failures;
}

int part3_wide_one_hot() {
    int failures   = 0;
    long long observed = 0;
    const int n    = 64;
    for (const int k : {5120, 17408}) {
        const Planes p = make_planes(n, 888u + static_cast<std::uint32_t>(k), false, k);
        auto ref_weight = [&](int row, int c) {
            const std::size_t byte = static_cast<std::size_t>(row) * (k / 2) + static_cast<std::size_t>(c / 2);
            const std::uint8_t b   = p.packed.payload[byte];
            const int nib          = (c & 1) ? (b >> 4) : (b & 0x0f);
            const int s            = (nib ^ 8) - 8;
            std::uint16_t h;
            std::memcpy(&h, &p.packed.payload[p.scale_off + (static_cast<std::size_t>(row) * (k / 64) + c / 64) * 2], 2);
            return bf16_bits(static_cast<float>(s) * f16_bits_to_f32(h));
        };
        for (const int t : {17, 24}) {
            std::vector<std::uint16_t> xbits(static_cast<std::size_t>(k) * t);
            starlight::DeviceBuffer dx(xbits.size() * 2);
            starlight::DeviceBuffer dout(static_cast<std::size_t>(n) * t * 2);
            long long mism = 0;
            for (int c0 = 0; c0 < k; c0 += t) {
                std::fill(xbits.begin(), xbits.end(), 0);
                for (int col = 0; col < t; ++col) {
                    if (c0 + col < k) { xbits[static_cast<std::size_t>(col) * k + c0 + col] = 0x3f80; }
                }
                dx.copy_from_host(xbits.data(), dx.bytes);
                const std::vector<std::uint16_t> got = run(dt::launch_q4_serve_mma_wide, p.weight, dx, n, t, dout, k);
                for (int col = 0; col < t && c0 + col < k; ++col) {
                    for (int row = 0; row < n; ++row) {
                        const std::uint16_t want = ref_weight(row, c0 + col);
                        const std::uint16_t g    = got[static_cast<std::size_t>(col) * n + row];
                        ++observed;
                        const bool both_zero = ((want & 0x7fffu) == 0) && ((g & 0x7fffu) == 0);
                        if (g != want && !both_zero) { ++mism; }
                    }
                }
            }
            if (mism != 0) {
                ++failures;
                std::printf("FAIL  one-hot wide k=%d T=%d: %lld decoded weights differ from the reference\n", k, t, mism);
            }
        }
    }
    std::printf("part3b: %lld one-hot weight observations through the wide kernel, %d failing\n", observed, failures);
    return failures;
}

}

int main() {
    try {
        if (!lt::cuda_available()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        starlight::test::cuda_check(cudaSetDevice(0), "cudaSetDevice");
        int failures = 0;
        failures += part1_identity();
        failures += part2_one_hot();
        failures += part3_wide_identity();
        failures += part3_wide_one_hot();
        if (failures == 0) {
            std::printf("OK q4_serve_mma: bit-identical to q4_small_t / q4_gateup_rows32 over T=2..16 x 4 schedules, "
                        "and the three-N-tile drafter band T=17..24 equals the 8-column-slice chain at k in "
                        "{4096, 5120, 17408, 25600}; every decoded weight matches the reference\n");
            return 0;
        }
        std::printf("FAIL q4_serve_mma: %d failing cells\n", failures);
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_q4_serve_mma_identity: %s\n", e.what());
        return 2;
    }
}
