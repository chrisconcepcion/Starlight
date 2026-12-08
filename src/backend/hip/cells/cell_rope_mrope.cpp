#include "cell_common.h"
#include "core/tensor.h"
#include "starlight/ops/rope.h"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <string>

using namespace cell;
using starlight::DType;
using starlight::Tensor;

namespace {

constexpr int kHeadDim = 256;
constexpr int kRotary = 64;
constexpr int kPairs = kRotary / 2;
constexpr float kTheta = 10000000.0f;

struct Dev {
    std::uint16_t* x = nullptr;
    std::int32_t* pos = nullptr;
    std::size_t x_elems = 0;
};

std::vector<std::uint16_t> run_rope(const std::vector<std::uint16_t>& host_x, int heads, int T, const std::vector<std::int32_t>& pos_host,
                                    int pos_cols, bool* threw, std::string* what) {
    auto* d_x = dev_upload(host_x);
    auto* d_p = dev_upload(pos_host);
    Tensor x(d_x, DType::BF16, {kHeadDim, heads, T});
    Tensor p(d_p, DType::I32, {T, pos_cols});
    *threw = false;
    try {
        starlight::ops::rope(p, kRotary, kTheta, x, static_cast<hipStream_t>(nullptr));
        CELL_HIP(hipDeviceSynchronize());
    } catch (const std::exception& e) {
        *threw = true;
        *what = e.what();
    }
    auto out = dev_download(d_x, host_x.size());
    dfree(d_x);
    dfree(d_p);
    return out;
}

std::vector<std::uint16_t> compose(const std::vector<std::uint16_t>& x, const std::vector<std::uint16_t>& r0, const std::vector<std::uint16_t>& r1,
                                   const std::vector<std::uint16_t>& r2, int heads, int T, int shift) {
    std::vector<std::uint16_t> out = x;
    const std::vector<std::uint16_t>* rot[3] = {&r0, &r1, &r2};
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            const std::size_t base = (std::size_t(t) * heads + h) * kHeadDim;
            for (int i = 0; i < kPairs; ++i) {
                const auto& src = *rot[(i + shift) % 3];
                out[base + i] = src[base + i];
                out[base + i + kPairs] = src[base + i + kPairs];
            }
        }
    }
    return out;
}

std::vector<std::int32_t> axis_major(const std::vector<std::int32_t>& a0, const std::vector<std::int32_t>& a1, const std::vector<std::int32_t>& a2) {
    std::vector<std::int32_t> p;
    p.insert(p.end(), a0.begin(), a0.end());
    p.insert(p.end(), a1.begin(), a1.end());
    p.insert(p.end(), a2.begin(), a2.end());
    return p;
}

void one_case(const char* label, int heads, int T, std::int32_t base_pos, Rng& r) {
    char msg[200];
    std::vector<std::uint16_t> x(std::size_t(kHeadDim) * heads * T);
    for (auto& v : x) { v = f32_to_bf16(r.pm1() * 2.0f); }
    std::vector<std::int32_t> a0(T), a1(T), a2(T);
    for (int t = 0; t < T; ++t) {
        a0[t] = base_pos + t;
        a1[t] = base_pos / 2 + static_cast<std::int32_t>(r.next() % 97) + 3;
        a2[t] = base_pos / 3 + static_cast<std::int32_t>(r.next() % 211) + 11;
    }
    bool th = false;
    std::string why;
    auto r0 = run_rope(x, heads, T, a0, 1, &th, &why);
    check(!th, "1-D launch on axis 0 runs");
    auto r1 = run_rope(x, heads, T, a1, 1, &th, &why);
    auto r2 = run_rope(x, heads, T, a2, 1, &th, &why);
    auto m = run_rope(x, heads, T, axis_major(a0, a1, a2), 3, &th, &why);
    std::snprintf(msg, sizeof msg, "%s A: [T,3] MRoPE (distinct axes) %s%s", label, th ? "THREW: " : "== per-pair composition of three 1-D launches", th ? why.c_str() : "");
    const auto want = compose(x, r0, r1, r2, heads, T, 0);
    check(!th && diff_count(m, want) == 0, msg);
    auto me = run_rope(x, heads, T, axis_major(a0, a0, a0), 3, &th, &why);
    std::snprintf(msg, sizeof msg, "%s B: [T,3] with equal axes bit-identical to the 1-D launch (%zu diff)%s", label, diff_count(me, r0), th ? " THREW" : "");
    check(!th && diff_count(me, r0) == 0, msg);
    const auto wrong = compose(x, r0, r1, r2, heads, T, 1);
    std::snprintf(msg, sizeof msg, "%s W1 falsifier: rotated axis assignment differs from the device result in %zu elements", label, diff_count(m, wrong));
    check(!th && diff_count(m, wrong) > 0, msg);
    std::vector<std::int32_t> tm(std::size_t(T) * 3);
    for (int t = 0; t < T; ++t) { tm[std::size_t(t) * 3 + 0] = a0[t]; tm[std::size_t(t) * 3 + 1] = a1[t]; tm[std::size_t(t) * 3 + 2] = a2[t]; }
    auto mt = run_rope(x, heads, T, tm, 3, &th, &why);
    std::snprintf(msg, sizeof msg, "%s W2 falsifier: token-major positions differ from the axis-major result in %zu elements", label, diff_count(mt, m));
    check(!th && (T == 1 ? true : diff_count(mt, m) > 0), msg);
}

}

int main() {
    Rng r(0x4d52'6f50'45ull);
    std::puts("rope MRoPE cell (HIP): Text MRoPE [T,3] = per-pair axis i%3, bit-exact decomposition onto the 1-D op");
    one_case("T=1 (bridge shape), 24 heads", 24, 1, 20003, r);
    one_case("T=1 (bridge shape), 4 heads", 4, 1, 262000, r);
    one_case("T=37, 24 heads", 24, 37, 5000, r);
    one_case("T=37, 4 heads, large positions", 4, 37, 262000, r);
    one_case("T=1024, 4 heads", 4, 1024, 0, r);

    {
        bool th = false;
        std::string why;
        constexpr int T = 5, H = 4;
        std::vector<std::uint16_t> x(std::size_t(kHeadDim) * H * T, f32_to_bf16(0.5f));
        std::vector<std::int32_t> p2(std::size_t(T) * 2, 7);
        (void)run_rope(x, H, T, p2, 2, &th, &why);
        check(th, "D1: [T,2] positions are refused (Vision 2-D is not a text-domain mode)");
        std::vector<std::int32_t> p3(std::size_t(T) * 3, 7);
        std::vector<std::uint16_t> x128(std::size_t(128) * H * T, f32_to_bf16(0.5f));
        {
            auto* d_x = dev_upload(x128);
            auto* d_p = dev_upload(p3);
            Tensor xt(d_x, DType::BF16, {128, H, T});
            Tensor pt(d_p, DType::I32, {T, 3});
            bool threw = false;
            try { starlight::ops::rope(pt, 128, kTheta, xt, static_cast<hipStream_t>(nullptr)); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "D2: [T,3] positions outside the D256/R64 domain (D128) are refused");
            dfree(d_x);
            dfree(d_p);
        }
        std::vector<std::int32_t> pbad(std::size_t(T + 1) * 3, 7);
        {
            auto* d_x = dev_upload(x);
            auto* d_p = dev_upload(pbad);
            Tensor xt(d_x, DType::BF16, {kHeadDim, H, T});
            Tensor pt(d_p, DType::I32, {T + 1, 3});
            bool threw = false;
            try { starlight::ops::rope(pt, kRotary, kTheta, xt, static_cast<hipStream_t>(nullptr)); } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "D3: positions length != T is refused");
            dfree(d_x);
            dfree(d_p);
        }
    }
    std::printf("%d failing checks\n", g_fail);
    std::puts(g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
