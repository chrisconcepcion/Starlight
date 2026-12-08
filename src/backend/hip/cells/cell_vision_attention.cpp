#include "cell_common.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/vision_attention.h"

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
constexpr int kStride = 3 * 1152;

struct Fixture {
    int P = 0;
    std::vector<std::uint16_t> qkv;
    std::vector<std::int32_t> cu;
};

Fixture make_fixture(int P, const std::vector<std::int32_t>& cu, float qk_amp, float v_amp, Rng& r) {
    Fixture f;
    f.P = P;
    f.cu = cu;
    f.qkv.resize(std::size_t(P) * kStride);
    for (int t = 0; t < P; ++t) {
        for (int i = 0; i < kStride; ++i) {
            const float amp = i < 2 * 1152 ? qk_amp : v_amp;
            f.qkv[std::size_t(t) * kStride + i] = f32_to_bf16(r.pm1() * amp);
        }
    }
    return f;
}

struct Result {
    std::vector<std::uint16_t> out;
    bool threw = false;
    std::string what;
};

enum class Form { CuSeqlens, Uniform };

Result run(const Fixture& f, Form form, int uniform_len = 0, DType cu_dtype = DType::I32, bool noncontig_out = false, int v_plane = 2) {
    auto* d_qkv = dev_upload(f.qkv);
    auto* d_cu = dev_upload(f.cu);
    std::vector<std::uint16_t> init(std::size_t(f.P) * 1152 * (noncontig_out ? 2 : 1), 0xBEEFu);
    auto* d_out = dev_upload(init);
    auto* base = reinterpret_cast<std::uint8_t*>(d_qkv);
    Tensor q(base, DType::BF16, {kD, kHeads, f.P});
    Tensor k(base + 1152 * 2, DType::BF16, {kD, kHeads, f.P});
    Tensor v(base + v_plane * 1152 * 2, DType::BF16, {kD, kHeads, f.P});
    q.nb[2] = k.nb[2] = v.nb[2] = kStride * 2;
    Tensor out(d_out, DType::BF16, {kD, kHeads, f.P});
    if (noncontig_out) { out.nb[2] = 1152 * 4; }
    Result res;
    try {
        if (form == Form::CuSeqlens) {
            Tensor cu(d_cu, cu_dtype, {static_cast<std::int32_t>(f.cu.size())});
            const std::size_t cap = std::max<std::size_t>(
                256, starlight::ops::vision_attention_workspace_capacity_bytes(1, f.P, 1, std::max<int>(1, static_cast<int>(f.cu.size()) - 1)));
            void* ws = nullptr;
            CELL_HIP(hipMalloc(&ws, cap));
            {
                starlight::WorkspaceArena arena(starlight::DeviceSpan{ws, cap});
                try {
                    starlight::ops::vision_attention(q, k, v, cu, arena, out, static_cast<hipStream_t>(nullptr));
                    CELL_HIP(hipDeviceSynchronize());
                } catch (...) {
                    dfree(ws);
                    throw;
                }
            }
            dfree(ws);
        } else {
            starlight::ops::vision_attention(q, k, v, static_cast<std::int32_t>(uniform_len), out, static_cast<hipStream_t>(nullptr));
            CELL_HIP(hipDeviceSynchronize());
        }
    } catch (const std::exception& e) {
        res.threw = true;
        res.what = e.what();
    }
    res.out = dev_download(d_out, std::size_t(f.P) * 1152 * (noncontig_out ? 2 : 1));
    dfree(d_qkv);
    dfree(d_cu);
    dfree(d_out);
    return res;
}

void oracle(const Fixture& f, std::vector<double>& ideal, double scale, bool ignore_segments = false, int v_plane = 2) {
    ideal.assign(std::size_t(f.P) * 1152, 0.0);
    std::vector<int> seg_begin(f.P), seg_end(f.P);
    if (ignore_segments) {
        std::fill(seg_begin.begin(), seg_begin.end(), 0);
        std::fill(seg_end.begin(), seg_end.end(), f.P);
    } else {
        for (std::size_t s = 0; s + 1 < f.cu.size(); ++s) {
            for (int t = f.cu[s]; t < f.cu[s + 1]; ++t) { seg_begin[t] = f.cu[s]; seg_end[t] = f.cu[s + 1]; }
        }
    }
    std::vector<double> kf(std::size_t(f.P) * 1152), vf(std::size_t(f.P) * 1152), qf(std::size_t(f.P) * 1152);
    for (int t = 0; t < f.P; ++t) {
        for (int i = 0; i < 1152; ++i) {
            qf[std::size_t(t) * 1152 + i] = bf16_to_f32(f.qkv[std::size_t(t) * kStride + i]);
            kf[std::size_t(t) * 1152 + i] = bf16_to_f32(f.qkv[std::size_t(t) * kStride + 1152 + i]);
            vf[std::size_t(t) * 1152 + i] = bf16_to_f32(f.qkv[std::size_t(t) * kStride + v_plane * 1152 + i]);
        }
    }
    std::vector<double> score;
    for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < f.P; ++t) {
            const int b = seg_begin[t], e = seg_end[t];
            score.assign(std::size_t(e - b), 0.0);
            double mx = -1e300;
            for (int j = b; j < e; ++j) {
                double s = 0.0;
                for (int d = 0; d < kD; ++d) { s += qf[std::size_t(t) * 1152 + h * kD + d] * kf[std::size_t(j) * 1152 + h * kD + d]; }
                s *= scale;
                score[std::size_t(j - b)] = s;
                mx = std::max(mx, s);
            }
            double denom = 0.0;
            for (auto& s : score) { s = std::exp(s - mx); denom += s; }
            for (int d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (int j = b; j < e; ++j) { acc += score[std::size_t(j - b)] * vf[std::size_t(j) * 1152 + h * kD + d]; }
                ideal[std::size_t(t) * 1152 + h * kD + d] = acc / denom;
            }
        }
    }
}

std::size_t outside(const std::vector<std::uint16_t>& got, const std::vector<double>& ideal, double v_amp, double* worst) {
    std::size_t bad = 0;
    *worst = 0.0;
    for (std::size_t i = 0; i < ideal.size(); ++i) {
        const double g = bf16_to_f32(got[i]);
        const double allowed = std::ldexp(std::fabs(ideal[i]), -8) + 2e-5 * v_amp;
        const double err = std::fabs(g - ideal[i]);
        if (!(err <= allowed)) { ++bad; }
        *worst = std::max(*worst, err / allowed);
    }
    return bad;
}

void one(const char* label, int P, const std::vector<std::int32_t>& cu, float qk_amp, float v_amp, Rng& r, int uniform_len = 0) {
    char msg[300];
    const Fixture f = make_fixture(P, cu, qk_amp, v_amp, r);
    std::vector<double> ideal;
    oracle(f, ideal, 1.0 / std::sqrt(72.0));
    const Result a = run(f, Form::CuSeqlens);
    double worst = 0.0;
    const std::size_t bad = a.threw ? ideal.size() : outside(a.out, ideal, v_amp, &worst);
    std::snprintf(msg, sizeof msg, "%s: cu_seqlens form within tolerance of the FP64 contract (%zu of %zu outside, worst error / allowed = %.3f)%s%s", label, bad,
                  ideal.size(), worst, a.threw ? " THREW: " : "", a.threw ? a.what.c_str() : "");
    check(!a.threw && bad == 0, msg);
    if (uniform_len > 0) {
        const Result u = run(f, Form::Uniform, uniform_len);
        const std::size_t d = u.threw ? 1 : diff_count(u.out, a.out);
        std::snprintf(msg, sizeof msg, "%s C: equal-segment overload == cu_seqlens overload, bit for bit (%zu elements differ)%s%s", label, d, u.threw ? " THREW: " : "",
                      u.threw ? u.what.c_str() : "");
        check(!u.threw && !a.threw && d == 0, msg);
    }
}

}

int main() {
    Rng r(0x5669'7341'7474ull);
    std::puts("vision_attention cell (HIP): packed non-causal MHA vs the FP64 contract, ragged segments, padded q/k/v token stride");
    const auto one_seg = [](int p) { return std::vector<std::int32_t>{0, p}; };

    one("P=1 flat", 1, one_seg(1), 0.5f, 3.0f, r);
    one("P=5 flat", 5, one_seg(5), 0.5f, 3.0f, r);
    one("P=33 sharp", 33, one_seg(33), 4.0f, 3.0f, r);
    one("P=130 sharp (crosses the 128-query block)", 130, one_seg(130), 4.0f, 3.0f, r);
    one("P=1030 flat (crosses 32 key tiles and 8 query blocks)", 1030, one_seg(1030), 0.5f, 3.0f, r);
    one("P=1030 sharp", 1030, one_seg(1030), 4.0f, 3.0f, r);
    one("ragged 0,100,300 (boundaries off the 128 / 32 tiles), uniform 100", 300, {0, 100, 200, 300}, 4.0f, 3.0f, r, 100);
    one("ragged 0,100,300 flat", 300, {0, 100, 300}, 0.5f, 3.0f, r);
    one("many tiny segments 1,1,128,1,386", 517, {0, 1, 2, 130, 131, 517}, 4.0f, 3.0f, r);
    one("uniform 4 x 128", 512, {0, 128, 256, 384, 512}, 4.0f, 3.0f, r, 128);
    one("uniform 17 x 29 (nothing aligned)", 493, [] { std::vector<std::int32_t> v; for (int i = 0; i <= 17; ++i) { v.push_back(i * 29); } return v; }(), 4.0f, 3.0f, r, 29);

    {
        const Fixture f = make_fixture(40, one_seg(40), 0.5f, 3.0f, r);
        const Result bad_dtype = run(f, Form::CuSeqlens, 0, DType::FP32);
        check(bad_dtype.threw, "D1: cu_seqlens of the wrong dtype is refused");
        const Result nc = run(f, Form::CuSeqlens, 0, DType::I32, true);
        check(nc.threw, "D2: a non-contiguous out is refused");
        const Result bad_len = run(f, Form::Uniform, 7);
        check(bad_len.threw, "D3: a uniform segment length that does not divide P is refused");
        const Result zero_len = run(f, Form::Uniform, 0);
        check(zero_len.threw, "D4: a uniform segment length of 0 is refused");
        std::size_t touched = 0;
        for (auto v : bad_dtype.out) { touched += v != 0xBEEFu; }
        for (auto v : bad_len.out) { touched += v != 0xBEEFu; }
        char msg[120];
        std::snprintf(msg, sizeof msg, "D5: refused calls leave the output untouched (%zu elements written)", touched);
        check(touched == 0, msg);
    }

    {
        const Fixture f = make_fixture(300, {0, 100, 300}, 4.0f, 3.0f, r);
        const Result a = run(f, Form::CuSeqlens);
        std::vector<double> ideal;
        double worst = 0.0;
        char msg[200];
        oracle(f, ideal, 1.0 / std::sqrt(73.0));
        std::size_t bad = a.threw ? 0 : outside(a.out, ideal, 3.0, &worst);
        std::snprintf(msg, sizeof msg, "W1 falsifier: the 1/sqrt(73) scale is outside the tolerance in %zu elements", bad);
        check(!a.threw && bad > 0, msg);
        oracle(f, ideal, 1.0 / std::sqrt(72.0), true);
        bad = a.threw ? 0 : outside(a.out, ideal, 3.0, &worst);
        std::snprintf(msg, sizeof msg, "W2 falsifier: attention across the segment boundaries is outside the tolerance in %zu elements", bad);
        check(!a.threw && bad > 0, msg);
        oracle(f, ideal, 1.0 / std::sqrt(72.0), false, 1);
        bad = a.threw ? 0 : outside(a.out, ideal, 3.0, &worst);
        std::snprintf(msg, sizeof msg, "W3 falsifier: V read from the K plane is outside the tolerance in %zu elements", bad);
        check(!a.threw && bad > 0, msg);
    }
    std::printf("%d failing checks\n", g_fail);
    return finish();
}
