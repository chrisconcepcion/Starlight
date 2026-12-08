#include "backend/hip/ops/mxfp4_requant.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void read_exact(std::vector<std::uint8_t>& buf, std::size_t n) {
    buf.resize(n);
    std::size_t got = 0;
    while (got < n) {
        const std::size_t r = std::fread(buf.data() + got, 1, n - got, stdin);
        if (r == 0) { std::fprintf(stderr, "stdin underrun\n"); std::exit(3); }
        got += r;
    }
}

void write_all(const void* p, std::size_t n) {
    if (std::fwrite(p, 1, n, stdout) != n) { std::fprintf(stderr, "stdout write failed\n"); std::exit(3); }
}

}

int main(int argc, char** argv) {
    using starlight::ops::detail::e2m1_encode_mag_host;
    using starlight::ops::detail::nvfp4_scale_offset_host;

    std::vector<std::uint8_t> head;
    read_exact(head, 8);
    std::uint32_t R, C;
    std::memcpy(&R, head.data(), 4);
    std::memcpy(&C, head.data() + 4, 4);
    if (R == 0 || C == 0 || (R % 128) != 0 || (C % 64) != 0) {
        std::fprintf(stderr, "bad geometry R=%u C=%u\n", R, C);
        return 2;
    }
    std::vector<float> fvals;
    const float* vals;
    std::vector<std::uint8_t> fbuf;
    if (argc > 1 && std::string(argv[1]) == "q3") {
        const int groups = C / 64;
        const std::size_t low_row = static_cast<std::size_t>(groups) * 24;
        const std::size_t scale_row = static_cast<std::size_t>(groups) * 2;
        std::vector<std::uint8_t> q3;
        read_exact(q3, low_row * R + scale_row * R);
        fvals.resize(static_cast<std::size_t>(R) * C);
        for (std::uint32_t row = 0; row < R; ++row) {
            const std::uint8_t* low = q3.data() + row * low_row;
            const std::uint8_t* scl =
                q3.data() + low_row * R + row * scale_row;
            for (int g = 0; g < groups; ++g) {
                const std::uint8_t* gb = low + static_cast<std::size_t>(g) * 24;
                const std::uint16_t s16 =
                    static_cast<std::uint16_t>(scl[g * 2]) |
                    (static_cast<std::uint16_t>(scl[g * 2 + 1]) << 8);
                const std::uint32_t h_sign = static_cast<std::uint32_t>(s16 & 0x8000) << 16;
                const std::uint32_t h_exp = (s16 >> 10) & 0x1F;
                const std::uint32_t h_man = s16 & 0x03FF;
                std::uint32_t fbits;
                if (h_exp == 0) {
                    if (h_man == 0) {
                        fbits = h_sign;
                    } else {
                        int e = -1;
                        std::uint32_t m = h_man;
                        do { m <<= 1; --e; } while (!(m & 0x0400));
                        m &= 0x03FF;
                        fbits = h_sign |
                                (static_cast<std::uint32_t>(127 - 15 + e + 1) << 23) |
                                (m << 13);
                    }
                } else if (h_exp == 31) {
                    fbits = h_sign | 0x7F800000u | (h_man << 13);
                } else {
                    fbits = h_sign | ((h_exp - 15 + 127) << 23) | (h_man << 13);
                }
                float scale;
                std::memcpy(&scale, &fbits, 4);
                float* out = fvals.data() + static_cast<std::size_t>(row) * C +
                             static_cast<std::size_t>(g) * 64;
                for (int t = 0; t < 8; ++t) {
                    const std::uint32_t v24 = static_cast<std::uint32_t>(gb[t * 3]) |
                                              (static_cast<std::uint32_t>(gb[t * 3 + 1]) << 8) |
                                              (static_cast<std::uint32_t>(gb[t * 3 + 2]) << 16);
                    for (int j = 0; j < 8; ++j) {
                        const int u = static_cast<int>((v24 >> (j * 3)) & 0x7);
                        out[t * 8 + j] = static_cast<float>((u ^ 4) - 4) * scale;
                    }
                }
            }
        }
        std::fprintf(stderr, "[direct-q3] dequant %ux%u done\n", R, C);
        vals = fvals.data();
    } else {
        read_exact(fbuf, static_cast<std::size_t>(R) * C * 4);
        vals = reinterpret_cast<const float*>(fbuf.data());
    }

    const int groups32 = C / 32;
    const int k_scale_tiles = C / 64;
    const std::size_t codes_bytes = static_cast<std::size_t>(R) * (C / 2);
    const std::size_t plane_bytes = static_cast<std::size_t>(R) * (C / 16);
    std::vector<std::uint8_t> codes_out(codes_bytes, 0);
    std::vector<std::uint8_t> plane_out(plane_bytes, 0);
    std::vector<int> ks(static_cast<std::size_t>(R) * groups32);

    double sq_err = 0.0, sq_orig = 0.0;
    long long n_oob = 0;
    for (int row = 0; row < (int)R; ++row) {
        for (int g32 = 0; g32 < groups32; ++g32) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = vals[static_cast<std::size_t>(row) * C + g32 * 32 + i];
                if (std::fabs(v) > amax) { amax = std::fabs(v); }
            }
            int e = (amax > 0.0f) ? (int)std::ceil(std::log2(amax / 6.0f)) : 0;
            e += 127;
            if (e < 1) { e = 1; }
            if (e > 254) { e = 254; }
            const int k = e - 127;
            ks[static_cast<std::size_t>(row) * groups32 + g32] = k;
            if (k < -12 || k > 2) { ++n_oob; }
            const float scale = std::ldexp(1.0f, k);
            const float inv_s = 1.0f / scale;
            for (int i = 0; i < 32; i += 2) {
                const float v0 = vals[static_cast<std::size_t>(row) * C + g32 * 32 + i];
                const float v1 = vals[static_cast<std::size_t>(row) * C + g32 * 32 + i + 1];
                const std::uint8_t c0 = e2m1_encode_mag_host(std::fabs(v0 * inv_s)) |
                                        (v0 < 0.0f ? 0x08 : 0x00);
                const std::uint8_t c1 = e2m1_encode_mag_host(std::fabs(v1 * inv_s)) |
                                        (v1 < 0.0f ? 0x08 : 0x00);
                codes_out[static_cast<std::size_t>(row) * (C / 2) + g32 * 16 + i / 2] =
                    static_cast<std::uint8_t>(c0 | (c1 << 4));
                sq_err += 0.0;
                sq_orig += (double)v0 * v0 + (double)v1 * v1;
            }
            int e6 = k + 13;
            if (e6 < 1) { e6 = 1; }
            if (e6 > 15) { e6 = 15; }
            const std::uint8_t vb = static_cast<std::uint8_t>(e6 << 3);
            plane_out[nvfp4_scale_offset_host(row, g32 * 2, k_scale_tiles)] = vb;
            plane_out[nvfp4_scale_offset_host(row, g32 * 2 + 1, k_scale_tiles)] = vb;
        }
    }
    for (int row = 0; row < (int)R; ++row) {
        for (int g32 = 0; g32 < groups32; ++g32) {
            const int k = ks[static_cast<std::size_t>(row) * groups32 + g32];
            const float scale = std::ldexp(1.0f, k);
            for (int i = 0; i < 32; ++i) {
                const std::uint8_t b =
                    codes_out[static_cast<std::size_t>(row) * (C / 2) + g32 * 16 + i / 2];
                const int code = (i & 1) ? (b >> 4) : (b & 0x0F);
                const float d =
                    starlight::ops::detail::e2m1_mag_host((std::uint8_t)(code & 7)) *
                        ((code & 8) ? -1.0f : 1.0f) * scale -
                    vals[static_cast<std::size_t>(row) * C + g32 * 32 + i];
                sq_err += (double)d * d;
            }
        }
    }
    const double rel = std::sqrt(sq_err / (sq_orig > 0 ? sq_orig : 1.0));
    std::fprintf(stderr, "direct R=%u C=%u relRMS=%.4f oob=%lld\n", R, C, rel, n_oob);

    const std::uint8_t oob = (n_oob > 0) ? 1 : 0;
    write_all(&oob, 1);
    write_all(codes_out.data(), codes_out.size());
    write_all(plane_out.data(), plane_bytes);
    const float div = 64.0f;
    write_all(&div, 4);
    return 0;
}
