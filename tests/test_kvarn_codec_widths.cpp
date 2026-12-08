#include "ops/kvarn/kvarn_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using starlight::ops::kvarn::dequantize_k_tile;
using starlight::ops::kvarn::dequantize_v_tile;
using starlight::ops::kvarn::fwht;
using starlight::ops::kvarn::KvarnKTile;
using starlight::ops::kvarn::KvarnVTile;
using starlight::ops::kvarn::quantize_k_tile;
using starlight::ops::kvarn::quantize_v_tile;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("  FAIL: %s\n", what.c_str());
    } else {
        std::printf("  ok: %s\n", what.c_str());
    }
}

std::vector<float> synthetic_kv(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(static_cast<std::size_t>(n));
    for (float& x : v) { x = dist(rng); }
    return v;
}

double snr_db(const float* ref, const float* test, std::size_t n) {
    double sig = 0.0, err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(test[i]) - static_cast<double>(ref[i]);
        sig += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        err += d * d;
    }
    if (err <= 0.0) { return 300.0; }
    return 10.0 * std::log10(sig / err);
}

double cosine(const float* a, const float* b, std::size_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        aa += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        bb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (aa > 0.0 && bb > 0.0) ? ab / std::sqrt(aa * bb) : 0.0;
}

std::vector<double> k_dequant_oracle(const KvarnKTile& tile) {
    const int D = tile.D, G = tile.G;
    const int bits = tile.k_bits;
    const int row_bytes = (G * bits + 7) / 8;
    std::vector<double> out(D * G, 0.0);
    std::vector<double> col(D);
    for (int j = 0; j < G; ++j) {
        for (int i = 0; i < D; ++i) {
            const int bit = j * bits;
            const int byte = bit / 8;
            const int off  = bit % 8;
            std::uint32_t window = tile.q_packed[static_cast<std::size_t>(i) * row_bytes + byte];
            if (off + bits > 8 && byte + 1 < row_bytes) {
                window |= static_cast<std::uint32_t>(
                              tile.q_packed[static_cast<std::size_t>(i) * row_bytes + byte + 1])
                          << 8;
            }
            const int q = static_cast<int>((window >> off) & ((1u << bits) - 1u));
            col[static_cast<std::size_t>(i)] =
                (static_cast<double>(q) * static_cast<double>(tile.s_col_K[i]) +
                 static_cast<double>(tile.zp_K[i])) *
                static_cast<double>(tile.s_row_K[j]);
        }
        for (int len = 1; len < D; len <<= 1) {
            for (int i = 0; i < D; i += 2 * len) {
                for (int k = 0; k < len; ++k) {
                    const double u = col[i + k];
                    const double v = col[i + len + k];
                    col[i + k] = u + v;
                    col[i + len + k] = u - v;
                }
            }
        }
        const double norm = 1.0 / std::sqrt(static_cast<double>(D));
        for (int i = 0; i < D; ++i) {
            out[static_cast<std::size_t>(i) * G + j] = col[static_cast<std::size_t>(i)] * norm;
        }
    }
    return out;
}

}

int main() {
    std::printf("[Test 1] Default-width bit identity (k_bits=4, v_bits=2)\n");
    {
        const int D = 128, G = 64;
        auto k_in = synthetic_kv(D * G, 1171);
        auto k_tile = quantize_k_tile(k_in.data(), D, G);
        check(k_tile.k_bits == 4, "K tile default k_bits == 4");
        check(static_cast<int>(k_tile.q_packed.size()) == D * G / 2, "K default packed size D*G/2");
        bool nibble_ok = true;
        for (int i = 0; i < D && nibble_ok; ++i) {
            for (int k = 0; k < G / 2; ++k) {
                const std::uint8_t byte = k_tile.q_packed[i * (G / 2) + k];
                const int lo = byte & 0x0F, hi = (byte >> 4) & 0x0F;
                if (lo > 15 || hi > 15) { nibble_ok = false; }
            }
        }
        check(nibble_ok, "K default bytes are nibble pairs (both halves <= 15)");

        auto v_in = synthetic_kv(G * D, 1172);
        auto v_tile = quantize_v_tile(v_in.data(), G, D);
        check(v_tile.v_bits == 2, "V tile default v_bits == 2");
        check(static_cast<int>(v_tile.q_packed.size()) == G * D / 4, "V default packed size G*D/4");
        bool quad_ok = true;
        for (int i = 0; i < G && quad_ok; ++i) {
            for (int k = 0; k < D / 4; ++k) {
                const std::uint8_t byte = v_tile.q_packed[i * (D / 4) + k];
                if ((byte >> 6) > 3) { quad_ok = false; }
            }
        }
        check(quad_ok, "V default bytes are 2-bit code quads (all <= 3)");

        std::vector<float> k_out(D * G), v_out(G * D);
        dequantize_k_tile(k_tile, k_out.data());
        dequantize_v_tile(v_tile, v_out.data());
        const double k_snr = snr_db(k_in.data(), k_out.data(), D * G);
        const double v_snr = snr_db(v_in.data(), v_out.data(), G * D);
        std::printf("  K4 SNR=%.2f dB, V2 SNR=%.2f dB\n", k_snr, v_snr);
        check(k_snr > 18.0, "default K4 round-trip SNR > 18 dB");
        check(v_snr > 4.5, "default V2 round-trip SNR > 4.5 dB");
    }

    std::printf("[Test 2] 5-bit little-endian bitstream layout (hand-computed)\n");
    {
        const std::uint8_t expect[5] = {0x41, 0x0C, 0x52, 0xCC, 0x41};
        KvarnKTile tile;
        tile.D = 1;
        tile.G = 8;
        tile.k_bits = 5;
        tile.q_packed.assign(expect, expect + 5);
        tile.s_col_K.assign(1, 1.0f);
        tile.zp_K.assign(1, 0.0f);
        tile.s_row_K.assign(8, 1.0f);
        std::vector<float> out(8);
        dequantize_k_tile(tile, out.data());
        static const float code_f[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        bool layout_ok = true;
        for (int i = 0; i < 8; ++i) {
            if (std::fabs(out[i] - code_f[i]) > 1e-4f) { layout_ok = false; }
        }
        check(layout_ok, "5-bit unpack reproduces hand-packed codes 1..8 (0x41,0x0C,0x52,0xCC,0x41)");
    }

    std::printf("[Test 2b] 3-bit little-endian bitstream layout (hand-computed)\n");
    {
        const std::uint8_t expect[3] = {0x88, 0xC6, 0xFA};
        KvarnKTile tile;
        tile.D = 1;
        tile.G = 8;
        tile.k_bits = 3;
        tile.q_packed.assign(expect, expect + 3);
        tile.s_col_K.assign(1, 1.0f);
        tile.zp_K.assign(1, 0.0f);
        tile.s_row_K.assign(8, 1.0f);
        std::vector<float> out(8);
        dequantize_k_tile(tile, out.data());
        static const float code_f[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        bool layout_ok = true;
        for (int i = 0; i < 8; ++i) {
            if (std::fabs(out[i] - code_f[i]) > 1e-4f) { layout_ok = false; }
        }
        check(layout_ok, "3-bit unpack reproduces hand-packed codes 0..7 (0x88,0xC6,0xFA)");
    }

    std::printf("[Test 3] k5v4 round-trip at served + reference shapes\n");
    {
        struct Shape { int D, G; };
        for (auto [D, G] : {Shape{256, 64}, Shape{128, 128}}) {
            auto k_in = synthetic_kv(D * G, 9000 + D + G);
            auto v_in = synthetic_kv(G * D, 7000 + D + G);

            auto k_tile = quantize_k_tile(k_in.data(), D, G, 5);
            auto v_tile = quantize_v_tile(v_in.data(), G, D, 4);
            check(k_tile.k_bits == 5 && v_tile.v_bits == 4, "tile widths recorded (5, 4)");
            check(static_cast<int>(k_tile.q_packed.size()) == D * ((G * 5 + 7) / 8),
                  "K5 packed size = D * ceil(G*5/8)");
            check(static_cast<int>(v_tile.q_packed.size()) == G * ((D * 4 + 7) / 8),
                  "V4 packed size = G * ceil(D*4/8)");

            std::vector<float> k_out(D * G), v_out(G * D);
            dequantize_k_tile(k_tile, k_out.data());
            dequantize_v_tile(v_tile, v_out.data());

            const double k_snr = snr_db(k_in.data(), k_out.data(), D * G);
            const double v_snr = snr_db(v_in.data(), v_out.data(), G * D);
            const double k_cos = cosine(k_in.data(), k_out.data(), D * G);
            const double v_cos = cosine(v_in.data(), v_out.data(), G * D);
            std::printf("  K5 [D=%d,G=%d] SNR=%.2f dB cos=%.5f | V4 SNR=%.2f dB cos=%.5f\n",
                        D, G, k_snr, k_cos, v_snr, v_cos);
            check(k_snr > 22.0, "K5 SNR > 22 dB");
            check(k_cos > 0.998, "K5 cosine > 0.998");
            check(v_snr > 14.0, "V4 SNR > 14 dB");
            check(v_cos > 0.99, "V4 cosine > 0.99");
        }
    }

    std::printf("[Test 3b] k3v3 round-trip at served + reference shapes\n");
    {
        struct Shape { int D, G; };
        for (auto [D, G] : {Shape{256, 64}, Shape{128, 128}}) {
            auto k_in = synthetic_kv(D * G, 9000 + D + G);
            auto v_in = synthetic_kv(G * D, 7000 + D + G);

            auto k_tile = quantize_k_tile(k_in.data(), D, G, 3);
            auto v_tile = quantize_v_tile(v_in.data(), G, D, 3);
            check(k_tile.k_bits == 3 && v_tile.v_bits == 3, "tile widths recorded (3, 3)");
            check(static_cast<int>(k_tile.q_packed.size()) == D * ((G * 3 + 7) / 8),
                  "K3 packed size = D * ceil(G*3/8)");
            check(static_cast<int>(v_tile.q_packed.size()) == G * ((D * 3 + 7) / 8),
                  "V3 packed size = G * ceil(D*3/8)");

            std::vector<float> k_out(D * G), v_out(G * D);
            dequantize_k_tile(k_tile, k_out.data());
            dequantize_v_tile(v_tile, v_out.data());

            const double k_snr = snr_db(k_in.data(), k_out.data(), D * G);
            const double v_snr = snr_db(v_in.data(), v_out.data(), G * D);
            const double k_cos = cosine(k_in.data(), k_out.data(), D * G);
            const double v_cos = cosine(v_in.data(), v_out.data(), G * D);
            std::printf("  K3 [D=%d,G=%d] SNR=%.2f dB cos=%.5f | V3 SNR=%.2f dB cos=%.5f\n",
                        D, G, k_snr, k_cos, v_snr, v_cos);
            check(k_snr > 12.0, "K3 SNR > 12 dB");
            check(k_cos > 0.97, "K3 cosine > 0.97");
            check(v_snr > 8.0, "V3 SNR > 8 dB");
            check(v_cos > 0.965, "V3 cosine > 0.965");
        }
    }

    std::printf("[Test 4] FP64 dequant-oracle agreement (served shape)\n");
    {
        const int D = 256, G = 64;
        auto k_in = synthetic_kv(D * G, 4242);
        auto k_tile = quantize_k_tile(k_in.data(), D, G, 5);
        std::vector<float> k_out(D * G);
        dequantize_k_tile(k_tile, k_out.data());
        const auto oracle = k_dequant_oracle(k_tile);

        double max_abs = 0.0, sum_sq = 0.0;
        for (int i = 0; i < D * G; ++i) {
            const double d = std::fabs(static_cast<double>(k_out[i]) - oracle[i]);
            max_abs = std::max(max_abs, d);
            sum_sq += d * d;
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(D * G));
        std::printf("  K5 float-vs-FP64-oracle: max=%.3e rms=%.3e\n", max_abs, rms);
        check(max_abs < 1e-3, "K5 codec matches FP64 oracle (max < 1e-3)");
        check(rms < 1e-4, "K5 codec matches FP64 oracle (rms < 1e-4)");

        double worst_ratio = 0.0;
        for (int j = 0; j < G; ++j) {
            double ssum = 0.0;
            for (int i = 0; i < D; ++i) {
                ssum += static_cast<double>(k_tile.s_col_K[i]) *
                        static_cast<double>(k_tile.s_col_K[i]);
            }
            const double bound = 0.5 * static_cast<double>(k_tile.s_row_K[j]) * std::sqrt(ssum);
            if (bound <= 0.0) { continue; }
            for (int i = 0; i < D; ++i) {
                const double err = std::fabs(static_cast<double>(k_out[i * G + j]) -
                                             static_cast<double>(k_in[i * G + j]));
                worst_ratio = std::max(worst_ratio, err / bound);
            }
        }
        std::printf("  K5 worst |err| / per-token energy bound = %.3f\n", worst_ratio);
        check(worst_ratio < 1.0, "K5 error within the per-token energy envelope");
    }

    std::printf("[Test 5] Determinism + width bookkeeping\n");
    {
        const int D = 128, G = 64;
        auto k_in = synthetic_kv(D * G, 31337);
        auto t1 = quantize_k_tile(k_in.data(), D, G, 5);
        auto t2 = quantize_k_tile(k_in.data(), D, G, 5);
        check(t1.q_packed == t2.q_packed && t1.s_col_K == t2.s_col_K &&
                  t1.zp_K == t2.zp_K && t1.s_row_K == t2.s_row_K,
              "K5 quantize bit-identical across runs");
        auto v1 = quantize_v_tile(k_in.data(), G, D, 4);
        auto v2 = quantize_v_tile(k_in.data(), G, D, 4);
        check(v1.q_packed == v2.q_packed && v1.s_row_V == v2.s_row_V &&
                  v1.zp_V == v2.zp_V && v1.s_col_V == v2.s_col_V,
              "V4 quantize bit-identical across runs");
        bool wide_code_seen = false;
        for (int i = 0; i < D && !wide_code_seen; ++i) {
            for (int j = 0; j < G; ++j) {
                const int bit = j * 5;
                const int byte = bit / 8, off = bit % 8;
                const int rb = (G * 5 + 7) / 8;
                std::uint32_t w = t1.q_packed[i * rb + byte];
                if (off + 5 > 8 && byte + 1 < rb) {
                    w |= static_cast<std::uint32_t>(t1.q_packed[i * rb + byte + 1]) << 8;
                }
                if (((w >> off) & 31u) > 15u) { wide_code_seen = true; break; }
            }
        }
        check(wide_code_seen, "K5 stream contains codes > 15 (true 5-bit usage)");
        check(quantize_k_tile(k_in.data(), D, G, 5).k_bits == 5 &&
                  quantize_k_tile(k_in.data(), D, G, 4).k_bits == 4,
              "k_bits round-trips through the struct");
    }

    std::printf("[Test 5b] 3-bit determinism + full-range usage\n");
    {
        const int D = 128, G = 64;
        auto k_in = synthetic_kv(D * G, 31337);
        auto t1 = quantize_k_tile(k_in.data(), D, G, 3);
        auto t2 = quantize_k_tile(k_in.data(), D, G, 3);
        check(t1.q_packed == t2.q_packed && t1.s_col_K == t2.s_col_K &&
                  t1.zp_K == t2.zp_K && t1.s_row_K == t2.s_row_K,
              "K3 quantize bit-identical across runs");
        auto v1 = quantize_v_tile(k_in.data(), G, D, 3);
        auto v2 = quantize_v_tile(k_in.data(), G, D, 3);
        check(v1.q_packed == v2.q_packed && v1.s_row_V == v2.s_row_V &&
                  v1.zp_V == v2.zp_V && v1.s_col_V == v2.s_col_V,
              "V3 quantize bit-identical across runs");
        const int rb = (G * 3 + 7) / 8;
        bool full_range = true;
        for (int i = 0; i < D && full_range; ++i) {
            int lo = 8, hi = -1;
            for (int j = 0; j < G; ++j) {
                const int bit = j * 3;
                const int byte = bit / 8, off = bit % 8;
                std::uint32_t w = t1.q_packed[i * rb + byte];
                if (off + 3 > 8 && byte + 1 < rb) {
                    w |= static_cast<std::uint32_t>(t1.q_packed[i * rb + byte + 1]) << 8;
                }
                const int q = static_cast<int>((w >> off) & 7u);
                lo = std::min(lo, q);
                hi = std::max(hi, q);
            }
            if (lo != 0 || hi != 7) { full_range = false; }
        }
        check(full_range, "K3 every row spans codes 0..7 (true 3-bit usage)");
        check(quantize_k_tile(k_in.data(), D, G, 3).k_bits == 3 &&
                  quantize_v_tile(k_in.data(), G, D, 3).v_bits == 3,
              "3-bit widths round-trip through the structs");
    }

    std::printf(failures == 0 ? "ALL PASS\n" : "FAILURES: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
