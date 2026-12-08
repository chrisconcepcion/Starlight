#include "backend/hip/mxfp4_quant.cpp"
#include "cell_common.h"

#include <cmath>

using namespace cell;
namespace dd = starlight::ops::detail;

int main() {
    Rng r(0x1ab3cbbffull);
    const int Ks[] = {5120, 17408, 25600, 4096, 8};
    const int Ts[] = {1, 2, 3, 4, 7, 8, 16, 33};
    for (int K : Ks) {
        for (int T : Ts) {
            std::vector<std::uint16_t> x(size_t(T) * K);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    float v = r.pm1() * ((r.next() & 31) == 0 ? 300.0f : 1.5f);
                    x[size_t(t) * K + k] = f32_to_bf16(v);
                }
            }
            if (T > 1) { for (int k = 0; k < K; ++k) { x[size_t(1) * K + k] = 0; } }
            if (T > 2) { for (int k = 0; k < K; ++k) { x[size_t(2) * K + k] = f32_to_bf16(1e-39f); } }
            if (T > 4) { x[size_t(4) * K + (K / 3)] = 0x7fc0; }
            if (T > 5) { x[size_t(5) * K + (K / 2)] = 0x7f80; x[size_t(5) * K + 1] = 0xff80; }
            if (T > 6) { for (int k = 0; k < K; ++k) { x[size_t(6) * K + k] = f32_to_bf16((k & 1) ? 7.0f : -7.0f); } }
            auto* d_x = dev_upload(x);
            std::uint8_t *q0, *q1; float *s0, *s1;
            CELL_HIP(hipMalloc(&q0, size_t(T) * K)); CELL_HIP(hipMalloc(&q1, size_t(T) * K));
            CELL_HIP(hipMalloc(&s0, T * 4)); CELL_HIP(hipMalloc(&s1, T * 4));
            CELL_HIP(hipMemset(q0, 0xa5, size_t(T) * K)); CELL_HIP(hipMemset(q1, 0x5a, size_t(T) * K));
            CELL_HIP(hipMemset(s0, 0xff, T * 4)); CELL_HIP(hipMemset(s1, 0xff, T * 4));
            hipLaunchKernelGGL(dd::mxfp4_bf16_row_quant_fp8_kernel, dim3(T), dim3(256), 0, 0, d_x, q0, s0, T, K);
            hipLaunchKernelGGL(dd::mxfp4_bf16_row_quant_fp8_v8_kernel, dim3(T), dim3(256), 0, 0, d_x, q1, s1, T, K);
            CELL_HIP(hipDeviceSynchronize());
            auto Q0 = dev_download(q0, size_t(T) * K), Q1 = dev_download(q1, size_t(T) * K);
            auto S0 = dev_download(s0, T), S1 = dev_download(s1, T);
            char msg[112];
            std::snprintf(msg, sizeof msg, "K=%-5d T=%-2d v8 == scalar (payload %zu diff, scales %zu diff)", K, T,
                          diff_count(Q0, Q1), diff_count(S0, S1));
            check(diff_count(Q0, Q1) == 0 && diff_count(S0, S1) == 0, msg);

            if (K == 5120 && T == 8) {
                auto Qm = Q0; Qm[12345 % Qm.size()] ^= 1;
                check(diff_count(Qm, Q1) == 1, "WITNESS: a 1-bit payload flip is detected by the comparator");
                auto Sm = S0; std::uint32_t sb; std::memcpy(&sb, &Sm[0], 4); sb += 1; std::memcpy(&Sm[0], &sb, 4);
                check(diff_count(Sm, S1) == 1, "WITNESS: a 1-ulp scale move is detected by the comparator");
                std::size_t changed = 0;
                for (int t = 0; t < T; ++t) {
                    float sc = S0[t];
                    if (!std::isfinite(sc) || sc == 1.0f) { continue; }
                    const float inv0 = 1.0f / sc, inv1 = 1.0f / (sc * (1.0f + 1.1920929e-7f));
                    for (int k = 0; k < K; ++k) {
                        const float v = bf16_to_f32(x[size_t(t) * K + k]);
                        if (!std::isfinite(v)) { continue; }
                        changed += (std::lrintf(v * inv0 * 8.0f) != std::lrintf(v * inv1 * 8.0f));
                    }
                }
                check(changed > 0, "WITNESS: a 1-ulp scale perturbation changes quantized codes (cell is sensitive)");
            }
            dfree(d_x); dfree(q0); dfree(q1); dfree(s0); dfree(s1);
        }
    }
    return finish();
}
