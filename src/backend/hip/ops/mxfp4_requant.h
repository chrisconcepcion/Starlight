#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>
#include <cstdint>
#include <cstring>

namespace starlight::ops::detail {

inline std::int64_t nvfp4_scale_offset_host(int row, int group, int k_scale_tiles_per_row) {
    const int m_tile = row / 128;
    const int row_inner = row - m_tile * 128;
    const int scale_tile = group / 4;
    const int scale_lane = group & 3;
    const int row_mod32 = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    return static_cast<std::int64_t>(m_tile * k_scale_tiles_per_row + scale_tile) * 512 +
           row_mod32 * 16 + row_quartile * 4 + scale_lane;
}

inline float e4m3_decode_host(std::uint8_t byte) {
    const int sign = (byte >> 7) & 1;
    const int exp = (byte >> 3) & 0xF;
    const int mant = byte & 7;
    float val;
    if (exp == 0) {
        val = static_cast<float>(mant) * (1.0f / 8.0f) * std::ldexp(1.0f, -6);
    } else {
        val = (1.0f + static_cast<float>(mant) * (1.0f / 8.0f)) * std::ldexp(1.0f, exp - 7);
    }
    return sign ? -val : val;
}

inline float e2m1_mag_host(std::uint8_t code3) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return mag[code3 & 7];
}

inline std::uint8_t e2m1_encode_mag_host(float v) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int best = 0;
    float best_d = std::fabs(v - mag[0]);
    for (int i = 1; i < 8; ++i) {
        const float d = std::fabs(v - mag[i]);
        if (d < best_d || (d == best_d && (i & 1) == 0)) {
            best = i;
            best_d = d;
        }
    }
    return static_cast<std::uint8_t>(best);
}

struct Mxfp4RequantStats {
    std::int64_t n_values = 0;
    std::int64_t n_clamped = 0;
    double sq_err = 0.0;
    double sq_orig = 0.0;
    double max_abs_err = 0.0;
    int max_dsh = 0;
    double rel_rms() const {
        return sq_orig > 0.0 ? std::sqrt(sq_err / sq_orig) : 0.0;
    }
};

inline Mxfp4RequantStats requant_nvfp4_to_mxfp4_host(
    const std::uint8_t* codes_in, const std::uint8_t* scales_in, int N, int K,
    float divisor, std::uint8_t* codes_out, std::uint8_t* ws_out, std::uint8_t* wref_out) {
    Mxfp4RequantStats st;
    const int groups32 = K / 32;
    const int k_scale_tiles = K / 64;
    std::memcpy(codes_out, codes_in, static_cast<std::size_t>(N) * (K / 2));

    static const float* e4m3_lut = [] {
        static float t[256];
        for (int b = 0; b < 256; ++b) { t[b] = e4m3_decode_host(static_cast<std::uint8_t>(b)); }
        return t;
    }();
    static const float* e2m1_lut = [] {
        static float t[16];
        for (int n = 0; n < 16; ++n) {
            t[n] = e2m1_mag_host(static_cast<std::uint8_t>(n & 7)) * ((n & 8) ? -1.0f : 1.0f);
        }
        return t;
    }();
    static const std::int8_t* nib_offset_lut = [] {
        static std::int8_t t[2] = {0, 1};
        return t;
    }();
    (void)nib_offset_lut;

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nthreads = std::clamp(hw > 0 ? hw : 4, 1, 32);
    std::vector<Mxfp4RequantStats> per_thread(static_cast<std::size_t>(nthreads));
    std::vector<std::thread> pool;
    auto worker = [&](int tid) {
        Mxfp4RequantStats& lst = per_thread[static_cast<std::size_t>(tid)];
        for (int row = tid; row < N; row += nthreads) {
            std::uint8_t* ws_row = ws_out + static_cast<std::ptrdiff_t>(row);
            const std::size_t row_base = static_cast<std::size_t>(row) * (K / 2);
            int row_exp_max = -127;
            for (int g32 = 0; g32 < groups32; ++g32) {
                const float sc_lo = e4m3_lut[scales_in[nvfp4_scale_offset_host(
                    row, g32 * 2, k_scale_tiles)]] / divisor;
                const float sc_hi = e4m3_lut[scales_in[nvfp4_scale_offset_host(
                    row, g32 * 2 + 1, k_scale_tiles)]] / divisor;
                const std::uint8_t* cb = codes_in + row_base + g32 * 16;
                float amax = 0.f;
                for (int b = 0; b < 16; ++b) {
                    const float sl = (b < 8) ? sc_lo : sc_hi;
                    amax = std::max(amax, std::fabs(e2m1_lut[cb[b] & 0x0F] * sl));
                    amax = std::max(amax, std::fabs(e2m1_lut[cb[b] >> 4] * sl));
                }
                int e = (amax > 0.0f) ? static_cast<int>(std::ceil(std::log2(amax / 6.0f))) : 0;
                e += 127;
                if (e < 1) { e = 1; }
                if (e > 254) { e = 254; }
                ws_row[static_cast<std::ptrdiff_t>(g32) * N] = static_cast<std::uint8_t>(e);
                row_exp_max = std::max(row_exp_max, e);
            }
            wref_out[row] = static_cast<std::uint8_t>(row_exp_max < 1 ? 1 : row_exp_max);

            const int wref_e = wref_out[row];
            for (int g32 = 0; g32 < groups32; ++g32) {
                const int wsb = ws_row[static_cast<std::ptrdiff_t>(g32) * N];
                const float scale = std::ldexp(1.0f, wsb - 127);
                const int dsh = wref_e - wsb;
                if (dsh > lst.max_dsh) { lst.max_dsh = dsh; }
                if (dsh > 15) { ++lst.n_clamped; }
                const float sc_lo = e4m3_lut[scales_in[nvfp4_scale_offset_host(
                    row, g32 * 2, k_scale_tiles)]] / divisor;
                const float sc_hi = e4m3_lut[scales_in[nvfp4_scale_offset_host(
                    row, g32 * 2 + 1, k_scale_tiles)]] / divisor;
                const float inv_s = 1.0f / scale;
                std::uint8_t* cb_out = codes_out + row_base + g32 * 16;
                const std::uint8_t* cb_in = codes_in + row_base + g32 * 16;
                for (int b = 0; b < 16; ++b) {
                    const float sl = (b < 8) ? sc_lo : sc_hi;
                    const float v0 = e2m1_lut[cb_in[b] & 0x0F] * sl;
                    const float v1 = e2m1_lut[cb_in[b] >> 4] * sl;
                    const std::uint8_t c0 =
                        static_cast<std::uint8_t>(e2m1_encode_mag_host(std::fabs(v0 * inv_s)) |
                                                  (cb_in[b] & 0x08));
                    const std::uint8_t c1 = static_cast<std::uint8_t>(
                        e2m1_encode_mag_host(std::fabs(v1 * inv_s)) |
                        ((cb_in[b] & 0x80) ? 0x08 : 0x00));
                    cb_out[b] = static_cast<std::uint8_t>(c0 | (c1 << 4));
                    const float d0 = e2m1_lut[c0 & 0x0F] * scale - v0;
                    const float d1 = e2m1_lut[c1 & 0x0F] * scale - v1;
                    lst.sq_err += static_cast<double>(d0) * d0 + static_cast<double>(d1) * d1;
                    lst.sq_orig += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
                    const float a0 = std::fabs(d0);
                    const float a1 = std::fabs(d1);
                    if (a0 > lst.max_abs_err) { lst.max_abs_err = a0; }
                    if (a1 > lst.max_abs_err) { lst.max_abs_err = a1; }
                    lst.n_values += 2;
                }
            }
        }
    };
    for (int t = 1; t < nthreads; ++t) { pool.emplace_back(worker, t); }
    worker(0);
    for (auto& th : pool) { th.join(); }
    for (const auto& lst : per_thread) {
        st.sq_err += lst.sq_err;
        st.sq_orig += lst.sq_orig;
        st.n_values += lst.n_values;
        st.n_clamped += lst.n_clamped;
        st.max_dsh = std::max(st.max_dsh, lst.max_dsh);
        st.max_abs_err = std::max(st.max_abs_err, lst.max_abs_err);
    }
    return st;
}

inline void emit_e4m3_view_from_ws(const std::uint8_t* ws, int N, int K,
                                   std::uint8_t* plane_out) {
    const int groups16 = K / 16;
    const int k_scale_tiles = K / 64;
    for (int row = 0; row < N; ++row) {
        for (int g16 = 0; g16 < groups16; ++g16) {
            const int k = static_cast<int>(ws[static_cast<std::size_t>((g16 / 2)) * N + row]) -
                          127;
            int e6 = k + 13;
            if (e6 < 1) { e6 = 1; }
            if (e6 > 15) { e6 = 15; }
            plane_out[nvfp4_scale_offset_host(row, g16, k_scale_tiles)] =
                static_cast<std::uint8_t>(e6 << 3);
        }
    }
}

inline std::int64_t ue8m0_scale_offset_host(int row, int group32, int k32_tiles_per_row) {
    return nvfp4_scale_offset_host(row, group32, k32_tiles_per_row);
}

inline void emit_ue8m0_plane_from_ws(const std::uint8_t* ws, int N, int K,
                                      std::uint8_t* plane_out) {
    const int groups32 = K / 32;
    const int k32_tiles = K / 128;
    for (int row = 0; row < N; ++row) {
        for (int g32 = 0; g32 < groups32; ++g32) {
            plane_out[nvfp4_scale_offset_host(row, g32, k32_tiles)] =
                ws[static_cast<std::size_t>(g32) * N + row];
        }
    }
}

}
