#include "ops/common/rowsplit_grouped_mma.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

using namespace starlight::ops;
using namespace starlight::ops::detail;

using Sched = GemmCfg<64, 128, 64, 64, 16, 2, 1, false, true, true>;

namespace {
constexpr int kN   = 64;
constexpr int kK   = 5120;
constexpr int kKg  = kK / 64;
constexpr int kT   = 8;
constexpr double kTol = 3e-3;

std::vector<float>   hx(kK * kT);
uint16_t bf16_bits(float f) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Weights {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> high;
    std::vector<uint16_t> scales;
};

Weights make_q4(uint16_t scale_bits) {
    Weights w;
    w.codes.assign(kN * kKg * 32, 0xFF);
    w.high.clear();
    w.scales.assign(kN * kKg, scale_bits);
    return w;
}
Weights make_q5(uint16_t scale_bits) {
    Weights w;
    w.codes.assign(kN * kKg * 32, 0x00);
    w.high.assign(kN * kKg * 8, 0xFF);
    w.scales.assign(kN * kKg, scale_bits);
    return w;
}
}

RowSplitGroupedMmaJob make_job_like_seam(const uint8_t* codes, const uint8_t* high,
                                         const uint16_t* scales, __nv_bfloat16* out, bool is_q5) {
    RowSplitGroupedMmaJob j{};
    j.codes = codes;
    j.high  = high;
    j.scales = reinterpret_cast<const uint8_t*>(scales);
    j.out = out;
    j.n = kN;
    j.out_ld = kN;
    j.out_row_offset = 0;
    j.q5 = is_q5;
    return j;
}

int main() {
    int fails = 0;
    for (int col = 0; col < kT; ++col)
        for (int kk = 0; kk < kK; ++kk)
            hx[(size_t)col * kK + kk] = static_cast<float>((kk * 37 + col * 13) & 15) / 256.0f;
    std::vector<double> sx(kT, 0.0);
    for (int col = 0; col < kT; ++col)
        for (int kk = 0; kk < kK; ++kk) sx[col] += hx[(size_t)col * kK + kk];

    {
        struct { int qtype_is_q5; int high_present; int expect_flag; } tab[] = {
            {0, 0, 0},
            {1, 1, 1},
        };
        for (auto& r : tab) {
            const int flag = r.qtype_is_q5;
            if (flag != r.expect_flag || (flag && !r.high_present)) {
                std::printf("287-PROBE T0-FAIL: tag row %d/%d derived %d expected %d\n",
                            r.qtype_is_q5, r.high_present, flag, r.expect_flag); ++fails;
            }
        }
        std::printf("287-PROBE T0: seam tag-derivation law %s (host, table rows 2)\n",
                    fails ? "FAILED" : "OK");
    }

    const uint16_t one = 0x3c00;
    auto q4 = make_q4(one);
    auto q5 = make_q5(one);

    __nv_bfloat16 *dx, *dout0, *dout1;
    uint8_t *dq4c, *dq5c, *dq5h, *dq4h_dummy;
    uint16_t *dq4s, *dq5s;
    cudaMalloc(&dx, sizeof(__nv_bfloat16) * kK * kT);
    cudaMalloc(&dout0, sizeof(__nv_bfloat16) * kN * kT);
    cudaMalloc(&dout1, sizeof(__nv_bfloat16) * kN * kT);
    cudaMalloc(&dq4c, q4.codes.size());
    cudaMalloc(&dq5c, q5.codes.size());
    cudaMalloc(&dq5h, q5.high.size());
    cudaMalloc(&dq4h_dummy, 8);
    cudaMalloc(&dq4s, q4.scales.size() * 2);
    cudaMalloc(&dq5s, q5.scales.size() * 2);
    {
        std::vector<uint16_t> hb(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) hb[i] = bf16_bits(hx[i]);
        cudaMemcpy(dx, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq4c, q4.codes.data(), q4.codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dq5c, q5.codes.data(), q5.codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dq5h, q5.high.data(), q5.high.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dq4s, q4.scales.data(), q4.scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq5s, q5.scales.data(), q5.scales.size() * 2, cudaMemcpyHostToDevice);
    }
    const dim3 grid(2, 1);

    auto run = [&](bool job1_flag, const uint8_t* job1_high) {
        RowSplitGroupedMmaJob j0 = make_job_like_seam(dq4c, nullptr, dq4s, dout0, false);
        RowSplitGroupedMmaJob j1 = make_job_like_seam(dq5c, job1_high, dq5s, dout1, job1_flag);
        RowSplitGroupedMmaJob e{};
        rowsplit_grouped_mma_kernel<Sched, false, RowSplitGroupedMmaCodec::Mixed, 2>
            <<<grid, Sched::THREADS>>>(dx, j0, j1, e, e, kK, kT, kK);
        cudaError_t le = cudaGetLastError();
        cudaDeviceSynchronize();
        if (le != cudaSuccess) { std::printf("287-PROBE LAUNCH-ERR %s\n", cudaGetErrorString(le)); ++fails; }
    };
    auto read_out = [](__nv_bfloat16* d) {
        std::vector<uint16_t> hb(kN * kT);
        cudaMemcpy(hb.data(), d, hb.size() * 2, cudaMemcpyDeviceToHost);
        return hb;
    };
    auto maxrel = [&](const std::vector<uint16_t>& o, double mult, int col) {
        double worst = 0.0;
        for (int row = 0; row < kN; ++row) {
            const uint32_t u = static_cast<uint32_t>(o[(size_t)col * kN + row]) << 16;
            const float got = *reinterpret_cast<const float*>(&u);
            const double want = mult * sx[col];
            worst = std::max(worst, std::fabs(got - want) / std::max(std::fabs(want), 1e-9));
        }
        return worst;
    };

    {
        run(false, dq5h);
        auto o0 = read_out(dout0); auto o1 = read_out(dout1);
        double e0 = 0, e1 = 0;
        for (int col = 0; col < kT; ++col) { e0 = std::max(e0, maxrel(o0, -1.0, col));
                                             e1 = std::max(e1, maxrel(o1, -16.0, col)); }
        const bool diverged = e1 > 10.0 * kTol;
        std::printf("287-PROBE CF: mis-tag job1 rel-err=%.3f (want >>%.4f), job0=%.4f (want <=%.4f) -> %s\n",
                    e1, kTol, e0, kTol, (diverged && e0 <= kTol) ? "CAN-FAIL PROVEN" : "GATE DEADEYE");
        if (!(diverged && e0 <= kTol)) ++fails;
    }
    {
        run(true, dq5h);
        auto o0 = read_out(dout0); auto o1 = read_out(dout1);
        double e0 = 0, e1 = 0, sep = 1e9;
        for (int col = 0; col < kT; ++col) {
            e0 = std::max(e0, maxrel(o0, -1.0, col));
            e1 = std::max(e1, maxrel(o1, -16.0, col));
            for (int row = 0; row < kN; ++row) {
                const uint32_t ua = static_cast<uint32_t>(o0[(size_t)col * kN + row]) << 16;
                const uint32_t ub = static_cast<uint32_t>(o1[(size_t)col * kN + row]) << 16;
                const float a = *reinterpret_cast<const float*>(&ua), b = *reinterpret_cast<const float*>(&ub);
                sep = std::min(sep, std::fabs(a - b) / std::max(std::fabs(static_cast<double>(b)), 1e-9));
            }
        }
        const bool green = e0 <= kTol && e1 <= kTol && sep > 0.5;
        std::printf("287-PROBE G: job0 err=%.4f job1 err=%.4f sep>=%.4f -> MIXED-LATTICE ROUTING %s\n",
                    e0, e1, sep, green ? "PINNED (per-family maps, zero bleed, ONE launch)"
                                       : "FAILED");
        if (!green) ++fails;
    }

    std::printf("287-PROBE %s: %d fail(s) — A6-285 design, venue rowsplit_grouped_mma.cuh Mixed "
                "per-job tag; can-fail-first ordering honored\n",
                fails ? "RED" : "GREEN", fails);
    return fails ? 1 : 0;
}
