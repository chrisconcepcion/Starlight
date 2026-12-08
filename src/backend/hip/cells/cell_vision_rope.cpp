#include "cell_common.h"
#include "core/tensor.h"
#include "starlight/ops/rope.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

using namespace cell;
using starlight::DType;
using starlight::Tensor;

namespace {

constexpr int kD = 72;
constexpr int kHeads = 16;
constexpr int kPairs = 36;
constexpr int kStride = 3 * 1152;
constexpr float kTheta = 10000.0f;

struct Policy {
    bool swap_axes = false;
    bool single_axis = false;
};

void ideal_head(const std::uint16_t* x, std::int32_t p0, std::int32_t p1, const Policy& pol, double* out, double* tol) {
    for (int i = 0; i < kPairs; ++i) {
        int axis = i / 18;
        int local = i % 18;
        if (pol.swap_axes) { axis = 1 - axis; }
        double freq = std::pow(static_cast<double>(kTheta), -2.0 * local / 36.0);
        if (pol.single_axis) {
            axis = 0;
            freq = std::pow(static_cast<double>(kTheta), -2.0 * i / 36.0);
        }
        const double ang = static_cast<double>(axis == 0 ? p0 : p1) * freq;
        const double a = bf16_to_f32(x[i]), b = bf16_to_f32(x[i + kPairs]);
        out[i] = a * std::cos(ang) - b * std::sin(ang);
        out[i + kPairs] = b * std::cos(ang) + a * std::sin(ang);
        tol[i] = tol[i + kPairs] = (2e-5 + 2.4e-7 * std::fabs(ang)) * (std::fabs(a) + std::fabs(b));
    }
}

struct Fixture {
    int T = 0;
    std::vector<std::uint16_t> qkv;
    std::vector<std::int32_t> pos;
};

Fixture make_fixture(int T, Rng& r, int max_pos, bool zero_pos = false) {
    Fixture f;
    f.T = T;
    f.qkv.resize(std::size_t(T) * kStride);
    for (auto& v : f.qkv) { v = f32_to_bf16(r.pm1() * 4.0f); }
    f.pos.resize(std::size_t(2) * T);
    for (int t = 0; t < T; ++t) {
        f.pos[t] = zero_pos ? 0 : static_cast<std::int32_t>(r.next() % static_cast<unsigned>(max_pos));
        f.pos[T + t] = zero_pos ? 0 : static_cast<std::int32_t>(r.next() % static_cast<unsigned>(max_pos));
    }
    return f;
}

struct Result {
    std::vector<std::uint16_t> qkv;
    bool threw = false;
    std::string what;
};

Result run(const Fixture& f, int mode, const std::vector<std::int32_t>* pos_override = nullptr, float theta = kTheta) {
    auto* d_qkv = dev_upload(f.qkv);
    auto* d_pos = dev_upload(pos_override ? *pos_override : f.pos);
    auto* base = reinterpret_cast<std::uint8_t*>(d_qkv);
    Tensor q(base, DType::BF16, {kD, kHeads, f.T});
    Tensor k(base + 1152 * 2, DType::BF16, {kD, kHeads, f.T});
    q.nb[2] = kStride * 2;
    k.nb[2] = kStride * 2;
    Tensor p(d_pos, DType::I32, {f.T, 2});
    Result res;
    try {
        if (mode == 0) {
            starlight::ops::rope(p, kD, theta, q, k, static_cast<hipStream_t>(nullptr));
        } else {
            starlight::ops::rope(p, kD, theta, q, static_cast<hipStream_t>(nullptr));
            starlight::ops::rope(p, kD, theta, k, static_cast<hipStream_t>(nullptr));
        }
        CELL_HIP(hipDeviceSynchronize());
    } catch (const std::exception& e) {
        res.threw = true;
        res.what = e.what();
    }
    res.qkv = dev_download(d_qkv, f.qkv.size());
    dfree(d_qkv);
    dfree(d_pos);
    return res;
}

std::size_t outside_tolerance(const Fixture& f, const Result& res, const Policy& pol, double* worst) {
    std::size_t bad = 0;
    *worst = 0.0;
    double ideal[kD], tol[kD];
    for (int t = 0; t < f.T; ++t) {
        for (int plane = 0; plane < 2; ++plane) {
            for (int h = 0; h < kHeads; ++h) {
                const std::size_t off = std::size_t(t) * kStride + plane * 1152 + h * kD;
                ideal_head(&f.qkv[off], f.pos[t], f.pos[f.T + t], pol, ideal, tol);
                for (int d = 0; d < kD; ++d) {
                    const double got = bf16_to_f32(res.qkv[off + d]);
                    const double allowed = std::ldexp(std::fabs(ideal[d]), -8) + tol[d];
                    const double err = std::fabs(got - ideal[d]);
                    if (err > allowed) { ++bad; }
                    *worst = std::max(*worst, allowed > 0 ? err / allowed : err);
                }
            }
        }
    }
    return bad;
}

std::size_t untouched_diffs(const Fixture& f, const Result& res) {
    std::size_t d = 0;
    for (int t = 0; t < f.T; ++t) {
        const std::size_t off = std::size_t(t) * kStride + 2 * 1152;
        for (int i = 0; i < 1152; ++i) { d += res.qkv[off + i] != f.qkv[off + i]; }
    }
    return d;
}

void one(const char* label, int T, int max_pos, Rng& r) {
    char msg[260];
    const Fixture f = make_fixture(T, r, max_pos);
    for (int mode = 0; mode < 2; ++mode) {
        const Result res = run(f, mode);
        double worst = 0;
        const std::size_t bad = res.threw ? 1 : outside_tolerance(f, res, Policy{}, &worst);
        std::snprintf(msg, sizeof msg, "%s %s: within tolerance of the FP64 contract (%zu outside, worst error / allowed = %.3f)%s%s", label,
                      mode == 0 ? "q,k form" : "single-tensor form", bad, worst, res.threw ? " THREW: " : "", res.threw ? res.what.c_str() : "");
        check(!res.threw && bad == 0, msg);
        if (mode == 0) {
            const std::size_t u = res.threw ? 1 : untouched_diffs(f, res);
            std::snprintf(msg, sizeof msg, "%s B: the v plane of the packed qkv buffer is bit-untouched (%zu elements differ)", label, u);
            check(!res.threw && u == 0, msg);
        }
    }
}

}

int main() {
    Rng r(0x5669'7369'6f6eull);
    std::puts("rope Vision 2-D cell (HIP): positions [T,2], head_dim = rotary_dim = 72, padded token stride, vs the FP64 contract");
    one("T=1", 1, 96, r);
    one("T=7", 7, 96, r);
    one("T=300", 300, 96, r);
    one("T=4096 (a 64x64 patch grid's positions)", 4096, 64, r);
    one("T=257, large positions", 257, 4096, r);

    {
        const Fixture f = make_fixture(64, r, 1, true);
        const Result res = run(f, 0);
        std::size_t d = 0;
        for (int t = 0; t < f.T; ++t) {
            for (int i = 0; i < 2 * 1152; ++i) { d += res.qkv[std::size_t(t) * kStride + i] != f.qkv[std::size_t(t) * kStride + i]; }
        }
        char msg[160];
        std::snprintf(msg, sizeof msg, "C: position 0 is the identity rotation, bit for bit (%zu elements differ)", d);
        check(!res.threw && d == 0, msg);
    }

    {
        const Fixture f = make_fixture(5, r, 50);
        {
            const Result res = run(f, 0, nullptr, 0.0f);
            check(res.threw, "D1: theta = 0 is refused");
        }
        {
            std::vector<std::uint16_t> x(std::size_t(256) * 4 * 5, f32_to_bf16(0.5f));
            std::vector<std::int32_t> p(10, 3);
            auto* d_x = dev_upload(x);
            auto* d_p = dev_upload(p);
            Tensor xt(d_x, DType::BF16, {256, 4, 5});
            Tensor pt(d_p, DType::I32, {5, 2});
            bool threw = false;
            try { starlight::ops::rope(pt, 64, kTheta, xt, static_cast<hipStream_t>(nullptr)); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "D2: [T,2] positions on a D256 tensor are refused");
            dfree(d_x);
            dfree(d_p);
        }
        {
            auto* d_x = dev_upload(f.qkv);
            auto* d_p = dev_upload(f.pos);
            Tensor xt(d_x, DType::BF16, {kD, kHeads, f.T});
            xt.nb[2] = (kD * kHeads - 2) * 2;
            Tensor pt(d_p, DType::I32, {f.T, 2});
            bool threw = false;
            try { starlight::ops::rope(pt, kD, kTheta, xt, static_cast<hipStream_t>(nullptr)); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "D3: a token stride below one token's [72,16] block is refused");
            dfree(d_x);
            dfree(d_p);
        }
    }

    {
        const Fixture f = make_fixture(300, r, 96);
        const Result res = run(f, 0);
        double worst = 0;
        char msg[200];
        std::size_t bad = outside_tolerance(f, res, Policy{true, false}, &worst);
        std::snprintf(msg, sizeof msg, "W1 falsifier: the two axes swapped is outside the tolerance in %zu elements", bad);
        check(!res.threw && bad > 0, msg);
        bad = outside_tolerance(f, res, Policy{false, true}, &worst);
        std::snprintf(msg, sizeof msg, "W3 falsifier: a single-axis rope is outside the tolerance in %zu elements", bad);
        check(!res.threw && bad > 0, msg);
        std::vector<std::int32_t> tm(f.pos.size());
        for (int t = 0; t < f.T; ++t) { tm[std::size_t(t) * 2] = f.pos[t]; tm[std::size_t(t) * 2 + 1] = f.pos[f.T + t]; }
        const Result res2 = run(f, 0, &tm);
        const std::size_t d = res2.threw ? 0 : diff_count(res.qkv, res2.qkv);
        std::snprintf(msg, sizeof msg, "W2 falsifier: token-major positions differ from the axis-major result in %zu elements", d);
        check(!res.threw && !res2.threw && d > 0, msg);
    }
    std::printf("%d failing checks\n", g_fail);
    return finish();
}
