#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "backend/hip/ops/mxfp4_requant.h"

namespace {

std::uint16_t fp32_to_bf16_host(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

void build_nvfp4(int N, int K, float sigma, std::uint32_t seed, std::vector<std::uint8_t>& codes,
                 std::vector<std::uint8_t>& scales) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> val_rng(0.0f, sigma);
    const int groups16 = K / 16;
    const int k_scale_tiles = K / 64;
    codes.assign(static_cast<std::size_t>(N) * (K / 2), 0);
    scales.assign(static_cast<std::size_t>((N + 127) / 128) * k_scale_tiles * 512, 0);
    for (int row = 0; row < N; ++row) {
        for (int g16 = 0; g16 < groups16; ++g16) {
            float amax = 0.0f;
            float vals[16];
            for (int j = 0; j < 16; ++j) {
                vals[j] = val_rng(rng);
                amax = std::max(amax, std::fabs(vals[j]));
            }
            float s = amax / 6.0f;
            if (s <= 0.0f) { s = 1e-30f; }
            int e;
            std::frexp(s, &e);
            const int exp_field = std::min(15, std::max(1, e + 6));
            const std::uint8_t scale_byte =
                static_cast<std::uint8_t>((exp_field << 3) | (rng() % 8));
            scales[starlight::ops::detail::nvfp4_scale_offset_host(row, g16, k_scale_tiles)] =
                scale_byte;
            const float sc = starlight::ops::detail::e4m3_decode_host(scale_byte);
            for (int j = 0; j < 16; ++j) {
                const float mag = std::fabs(vals[j]) / sc;
                std::uint8_t code = starlight::ops::detail::e2m1_encode_mag_host(mag);
                if (vals[j] < 0.0f) { code |= 8; }
                const std::size_t idx = static_cast<std::size_t>(row) * K + g16 * 16 + j;
                if (idx % 2 == 0) { codes[idx / 2] |= code; }
                else { codes[idx / 2] |= static_cast<std::uint8_t>(code << 4); }
            }
        }
    }
    (void)fp32_to_bf16_host;
}

}

int main() {
    using namespace starlight::ops::detail;
    constexpr int N = 512;
    constexpr int K = 5120;
    constexpr float kDivisor = 64.0f;

    {
        std::vector<std::uint8_t> codes, scales;
        build_nvfp4(N, K, 0.2f, 7, codes, scales);
        std::vector<std::uint8_t> out_codes(codes.size(), 0xEE);
        std::vector<std::uint8_t> ws(static_cast<std::size_t>(K / 32) * N, 0xEE);
        std::vector<std::uint8_t> wref(N, 0xEE);
        const Mxfp4RequantStats st = requant_nvfp4_to_mxfp4_host(
            codes.data(), scales.data(), N, K, kDivisor, out_codes.data(), ws.data(),
            wref.data());

        bool a_ok = true;
        for (int row = 0; row < N && a_ok; ++row) {
            const int wref_e = wref[row];
            for (int g32 = 0; g32 < K / 32; ++g32) {
                const int e = ws[static_cast<std::size_t>(g32) * N + row];
                if (e < 1 || e > 254) { a_ok = false; break; }
                if (wref_e - e > 15 || e > wref_e) { a_ok = false; break; }
            }
        }
        std::printf("[E9a] e8m0 range+depth: %s (max_dsh=%d, clamped=%lld)\n", a_ok ? "PASS" : "FAIL",
                    st.max_dsh, static_cast<long long>(st.n_clamped));
        if (!a_ok) { return 1; }

        const double rel = st.rel_rms();
        const bool b_ok = rel < 0.20;
        std::printf("[E9b] fidelity: relRMS=%.4f (banked ~0.113, gate 0.20), max_abs=%.3e, n=%lld\n",
                    rel, st.max_abs_err, static_cast<long long>(st.n_values));
        if (!b_ok) { return 2; }

        bool c_ok = true;
        for (std::size_t idx = 0; idx < static_cast<std::size_t>(N) * K; idx += 97) {
            const int row = static_cast<int>(idx / K);
            const int g32 = static_cast<int>((idx % K) / 32);
            const std::uint8_t byte = out_codes[idx / 2];
            const std::uint8_t nib = (idx % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
            const float scale =
                std::ldexp(1.0f, ws[static_cast<std::size_t>(g32) * N + row] - 127);
            const float deq = e2m1_mag_host(nib & 7) * ((nib & 8) ? -1.0f : 1.0f) * scale;
            const std::uint8_t obyte = codes[idx / 2];
            const std::uint8_t onib = (idx % 2 == 0) ? (obyte & 0x0F) : (obyte >> 4);
            const int g16 = static_cast<int>(idx % K) / 16;
            const float osc = e4m3_decode_host(
                scales[nvfp4_scale_offset_host(row, g16, K / 64)]);
            const float odeq = e2m1_mag_host(onib & 7) * ((onib & 8) ? -1.0f : 1.0f) * osc / kDivisor;
            const double err = std::fabs(static_cast<double>(deq) - odeq);
            if (err > 6.0 * scale + 1e-9) { c_ok = false; break; }
        }
        std::printf("[E9c] layout roundtrip: %s\n", c_ok ? "PASS" : "FAIL");
        if (!c_ok) { return 3; }
    }

    {
        const int n2 = 8, k2 = 128;
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(n2) * (k2 / 2), 0);
        std::vector<std::uint8_t> scales(static_cast<std::size_t>((n2 + 127) / 128) *
                                         (k2 / 64) * 512, 0);
        const std::uint8_t scale_byte = (10 << 3) | 0;
        for (int r2 = 0; r2 < n2; ++r2) {
            for (int g16 = 0; g16 < k2 / 16; ++g16) {
                scales[nvfp4_scale_offset_host(r2, g16, k2 / 64)] = scale_byte;
            }
        }
        for (std::size_t idx = 0; idx < static_cast<std::size_t>(n2) * k2; ++idx) {
            const std::uint8_t code = static_cast<std::uint8_t>(idx % 16);
            if (idx % 2 == 0) { codes[idx / 2] |= code; }
            else { codes[idx / 2] |= static_cast<std::uint8_t>(code << 4); }
        }
        std::vector<std::uint8_t> out_codes(codes.size(), 0xEE);
        std::vector<std::uint8_t> ws(static_cast<std::size_t>(k2 / 32) * n2, 0xEE);
        std::vector<std::uint8_t> wref(n2, 0xEE);
        const Mxfp4RequantStats st =
            requant_nvfp4_to_mxfp4_host(codes.data(), scales.data(), n2, k2, 1.0f,
                                        out_codes.data(), ws.data(), wref.data());
        bool d_ok = (st.sq_err == 0.0);
        for (std::size_t idx = 0; idx < static_cast<std::size_t>(n2) * k2 && d_ok; ++idx) {
            const std::uint8_t ob = codes[idx / 2];
            const std::uint8_t nb = out_codes[idx / 2];
            const std::uint8_t o = (idx % 2 == 0) ? (ob & 0x0F) : (ob >> 4);
            const std::uint8_t n = (idx % 2 == 0) ? (nb & 0x0F) : (nb >> 4);
            const bool mag_ok = ((o & 7) == (n & 7)) && ((o & 8) == (n & 8));
            if (!mag_ok) { d_ok = false; }
        }
        std::printf("[E9d] lattice exactness: %s (sq_err=%g)\n", d_ok ? "PASS" : "FAIL", st.sq_err);
        if (!d_ok) { return 4; }
    }

    std::printf("[E9] all cells PASS\n");
    return 0;
}
