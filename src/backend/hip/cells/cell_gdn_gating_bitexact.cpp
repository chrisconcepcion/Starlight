#include "backend/hip/bf16_gdn_gating.cpp"
#include "cell_common.h"

#include <cmath>
#include <cstdlib>

using namespace cell;
namespace dd = starlight::ops::detail;

int main() {
    constexpr int H = 48, K = 5120;
    Rng r(0xa6f7da207ull);
    std::vector<std::uint16_t> aw(size_t(H) * K), bw(size_t(H) * K);
    for (auto& v : aw) { v = f32_to_bf16(r.pm1() * ((r.next() & 7) == 0 ? 4.0f : 0.05f)); }
    for (auto& v : bw) { v = f32_to_bf16(r.pm1() * ((r.next() & 7) == 0 ? 4.0f : 0.05f)); }
    std::vector<float> A_log(H), dt(H);
    for (int h = 0; h < H; ++h) { A_log[h] = -2.0f + 0.017f * h; dt[h] = -0.8f + 0.031f * h; }

    auto* d_aw = dev_upload(aw); auto* d_bw = dev_upload(bw);
    auto* d_A = dev_upload(A_log); auto* d_dt = dev_upload(dt);

    bool witness_done = false;
    for (int T : {2, 3, 4, 5, 6, 7, 8}) {
        std::vector<std::uint16_t> x(size_t(K) * T);
        for (auto& v : x) { v = f32_to_bf16(r.pm1() * ((r.next() & 15) == 0 ? 8.0f : 1.0f)); }
        auto* d_x = dev_upload(x);
        float *g0, *b0, *g1, *b1;
        CELL_HIP(hipMalloc(&g0, size_t(H) * T * 4)); CELL_HIP(hipMalloc(&b0, size_t(H) * T * 4));
        CELL_HIP(hipMalloc(&g1, size_t(H) * T * 4)); CELL_HIP(hipMalloc(&b1, size_t(H) * T * 4));
        CELL_HIP(hipMemset(g0, 0xff, size_t(H) * T * 4)); CELL_HIP(hipMemset(g1, 0xff, size_t(H) * T * 4));
        CELL_HIP(hipMemset(b0, 0xff, size_t(H) * T * 4)); CELL_HIP(hipMemset(b1, 0xff, size_t(H) * T * 4));
        hipLaunchKernelGGL(dd::bf16_gdn_gating_small_t_kernel, dim3((2 * H + 7) / 8), dim3(dd::BLOCK), 0, 0,
                           d_x, d_aw, d_bw, d_A, d_dt, g0, b0, T);
        hipLaunchKernelGGL(dd::bf16_gdn_gating_small_t_wave_kernel,
                           dim3((2 * H * T + dd::BLOCK / dd::WAVE - 1) / (dd::BLOCK / dd::WAVE)),
                           dim3(dd::BLOCK), 0, 0, d_x, d_aw, d_bw, d_A, d_dt, g1, b1, T);
        CELL_HIP(hipDeviceSynchronize());
        auto G0 = dev_download(g0, size_t(H) * T), B0 = dev_download(b0, size_t(H) * T);
        auto G1 = dev_download(g1, size_t(H) * T), B1 = dev_download(b1, size_t(H) * T);
        char msg[96];
        std::snprintf(msg, sizeof msg, "T=%d wave kernel bit-identical to legacy (g: %zu diff, beta: %zu diff)", T,
                      diff_count(G0, G1), diff_count(B0, B1));
        check(diff_count(G0, G1) == 0 && diff_count(B0, B1) == 0, msg);
        bool written = true;
        for (float v : G1) { written = written && std::isfinite(v); }
        for (float v : B1) { written = written && std::isfinite(v); }
        check(written, "every (head,token) output written and finite");

        if (!witness_done && T == 4) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) { acc += bf16_to_f32(aw[k]) * bf16_to_f32(x[k]); }
            const float sp = acc + dt[0];
            const float softp = sp > 20.0f ? sp : std::log1p(std::exp(sp));
            const float g_seq = -std::exp(A_log[0]) * softp;
            float g_dev = G1[0];
            int differ = (std::memcmp(&g_seq, &g_dev, 4) != 0) ? 1 : 0;
            for (int h = 1; h < 16 && !differ; ++h) {
                float a2 = 0.0f;
                for (int k = 0; k < K; ++k) { a2 += bf16_to_f32(aw[size_t(h) * K + k]) * bf16_to_f32(x[k]); }
                const float sp2 = a2 + dt[h];
                const float gs = -std::exp(A_log[h]) * (sp2 > 20.0f ? sp2 : std::log1p(std::exp(sp2)));
                float gd = G1[size_t(h)];
                differ = std::memcmp(&gs, &gd, 4) != 0;
            }
            check(differ == 1, "WITNESS: a reordered (sequential-k) sum differs from the device in >=1 bit");
            witness_done = true;
        }
        dfree(d_x); dfree(g0); dfree(b0); dfree(g1); dfree(b1);
    }
    return finish();
}
