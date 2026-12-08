#include "ops/kvarn/kvarn_codec.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
    }
}

double compute_snr_db(const float* ref, const float* test, size_t n) {
    double sig_pwr = 0.0;
    double noise_pwr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double diff = r - test[i];
        sig_pwr += r * r;
        noise_pwr += diff * diff;
    }
    if (noise_pwr <= 1e-15) return 999.0;
    return 10.0 * std::log10(sig_pwr / noise_pwr);
}

double compute_cosine_similarity(const float* ref, const float* test, size_t n) {
    double dot = 0.0;
    double norm_r = 0.0;
    double norm_t = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(ref[i]) * test[i];
        norm_r += static_cast<double>(ref[i]) * ref[i];
        norm_t += static_cast<double>(test[i]) * test[i];
    }
    if (norm_r <= 1e-15 || norm_t <= 1e-15) return 1.0;
    return dot / (std::sqrt(norm_r) * std::sqrt(norm_t));
}

std::vector<float> generate_synthetic_kv(int rows, int cols, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> outlier_dist(5.0f, 15.0f);

    std::vector<float> out(rows * cols);
    for (int i = 0; i < rows * cols; ++i) {
        out[i] = norm_dist(rng);
    }
    for (int i = 0; i < rows; i += 16) {
        const float multiplier = outlier_dist(rng);
        for (int j = 0; j < cols; ++j) {
            out[i * cols + j] *= multiplier;
        }
    }
    return out;
}

}

int main() {
    using namespace starlight::ops::kvarn;
    std::cout << "=== KVarN Codec Reference & Accuracy Test ===\n";

    {
        std::cout << "[Test 1] FWHT Orthonormality & Invertibility...\n";
        for (int D : {64, 128, 256, 512}) {
            std::mt19937 rng(1234 + D);
            std::normal_distribution<float> dist(0.0f, 2.0f);
            std::vector<float> x(D);
            std::vector<float> original(D);
            double orig_norm_sq = 0.0;
            for (int i = 0; i < D; ++i) {
                x[i] = dist(rng);
                original[i] = x[i];
                orig_norm_sq += x[i] * x[i];
            }

            fwht(x.data(), D);

            double fwht_norm_sq = 0.0;
            for (int i = 0; i < D; ++i) {
                fwht_norm_sq += x[i] * x[i];
            }
            check(std::abs(fwht_norm_sq - orig_norm_sq) / orig_norm_sq < 1e-4,
                  "FWHT energy preservation for D=" + std::to_string(D));

            fwht(x.data(), D);

            double max_err = 0.0;
            for (int i = 0; i < D; ++i) {
                max_err = std::max(max_err, static_cast<double>(std::abs(x[i] - original[i])));
            }
            check(max_err < 1e-5, "FWHT H(H(x)) == x for D=" + std::to_string(D) +
                  " (max err=" + std::to_string(max_err) + ")");
        }
    }

    {
        std::cout << "[Test 2] Log-domain Sinkhorn Balance...\n";
        constexpr int R = 128, C = 128;
        auto raw = generate_synthetic_kv(R, C, 999);

        std::vector<float> balanced(R * C);
        std::vector<float> r_log(R);
        std::vector<float> c_log(C);
        sinkhorn_balance_log(raw.data(), R, C, balanced.data(), r_log.data(), c_log.data(), 16);

        auto compute_spread = [](const float* mat, int rows, int cols) {
            float min_s = 1e9f, max_s = 0.0f;
            for (int i = 0; i < rows; ++i) {
                float sum_sq = 0.0f;
                for (int j = 0; j < cols; ++j) { sum_sq += mat[i * cols + j] * mat[i * cols + j]; }
                float s = std::sqrt(sum_sq / cols);
                min_s = std::min(min_s, s);
                max_s = std::max(max_s, s);
            }
            for (int j = 0; j < cols; ++j) {
                float sum_sq = 0.0f;
                for (int i = 0; i < rows; ++i) { sum_sq += mat[i * cols + j] * mat[i * cols + j]; }
                float s = std::sqrt(sum_sq / rows);
                min_s = std::min(min_s, s);
                max_s = std::max(max_s, s);
            }
            return max_s / std::max(min_s, 1e-8f);
        };

        float raw_spread = compute_spread(raw.data(), R, C);
        float bal_spread = compute_spread(balanced.data(), R, C);

        std::cout << "  Raw spread = " << raw_spread << ", Balanced spread = " << bal_spread << '\n';
        check(bal_spread < raw_spread, "Sinkhorn reduces std spread across matrix");
        check(bal_spread < 3.0f, "Sinkhorn balanced spread is well-conditioned (<3.0)");
    }

    {
        std::cout << "[Test 3] K-Tile (int4 RTN) Accuracy...\n";
        for (auto [D, G] : std::vector<std::pair<int, int>>{{256, 128}, {128, 128}, {256, 64}, {128, 64}}) {
            auto original = generate_synthetic_kv(D, G, 1000 + D + G);
            auto tile = quantize_k_tile(original.data(), D, G);

            check(static_cast<int>(tile.q_packed.size()) == D * G / 2, "K tile packed byte size");
            check(static_cast<int>(tile.s_col_K.size()) == D, "K tile s_col size");
            check(static_cast<int>(tile.zp_K.size()) == D, "K tile zp size");
            check(static_cast<int>(tile.s_row_K.size()) == G, "K tile s_row size");

            std::vector<float> reconstructed(D * G);
            dequantize_k_tile(tile, reconstructed.data());

            double snr = compute_snr_db(original.data(), reconstructed.data(), D * G);
            double cosine = compute_cosine_similarity(original.data(), reconstructed.data(), D * G);

            std::cout << "  K [D=" << D << ", G=" << G << "] -> SNR = " << snr << " dB, Cosine = " << cosine << '\n';
            check(snr > 18.0, "K tile int4 SNR > 18 dB (got " + std::to_string(snr) + " dB)");
            check(cosine > 0.99, "K tile int4 Cosine Similarity > 0.99 (got " + std::to_string(cosine) + ")");
        }
    }

    {
        std::cout << "[Test 4] V-Tile (int2 RTN) Accuracy...\n";
        for (auto [G, D] : std::vector<std::pair<int, int>>{{128, 256}, {128, 128}, {64, 256}, {64, 128}}) {
            auto original = generate_synthetic_kv(G, D, 2000 + G + D);
            auto tile = quantize_v_tile(original.data(), G, D);

            check(static_cast<int>(tile.q_packed.size()) == G * D / 4, "V tile packed byte size");
            check(static_cast<int>(tile.s_row_V.size()) == G, "V tile s_row size");
            check(static_cast<int>(tile.zp_V.size()) == G, "V tile zp size");
            check(static_cast<int>(tile.s_col_V.size()) == D, "V tile s_col size");

            std::vector<float> reconstructed(G * D);
            dequantize_v_tile(tile, reconstructed.data());

            double snr = compute_snr_db(original.data(), reconstructed.data(), G * D);
            double cosine = compute_cosine_similarity(original.data(), reconstructed.data(), G * D);

            std::cout << "  V [G=" << G << ", D=" << D << "] -> SNR = " << snr << " dB, Cosine = " << cosine << '\n';
            check(snr > 4.5, "V tile int2 SNR > 4.5 dB (got " + std::to_string(snr) + " dB)");
            check(cosine > 0.85, "V tile int2 Cosine Similarity > 0.85 (got " + std::to_string(cosine) + ")");
        }
    }

    {
        std::cout << "[Test 5] Strict Bit-Level Determinism...\n";
        constexpr int D = 256, G = 128;
        auto k_data = generate_synthetic_kv(D, G, 7777);
        auto v_data = generate_synthetic_kv(G, D, 8888);

        auto k_tile0 = quantize_k_tile(k_data.data(), D, G);
        auto v_tile0 = quantize_v_tile(v_data.data(), G, D);

        for (int trial = 1; trial <= 50; ++trial) {
            auto k_tile = quantize_k_tile(k_data.data(), D, G);
            auto v_tile = quantize_v_tile(v_data.data(), G, D);

            check(k_tile.q_packed == k_tile0.q_packed, "K tile packed codes bit-identical on trial " + std::to_string(trial));
            check(k_tile.s_col_K == k_tile0.s_col_K, "K tile s_col bit-identical on trial " + std::to_string(trial));
            check(k_tile.zp_K == k_tile0.zp_K, "K tile zp bit-identical on trial " + std::to_string(trial));
            check(k_tile.s_row_K == k_tile0.s_row_K, "K tile s_row bit-identical on trial " + std::to_string(trial));

            check(v_tile.q_packed == v_tile0.q_packed, "V tile packed codes bit-identical on trial " + std::to_string(trial));
            check(v_tile.s_row_V == v_tile0.s_row_V, "V tile s_row bit-identical on trial " + std::to_string(trial));
            check(v_tile.zp_V == v_tile0.zp_V, "V tile zp bit-identical on trial " + std::to_string(trial));
            check(v_tile.s_col_V == v_tile0.s_col_V, "V tile s_col bit-identical on trial " + std::to_string(trial));
        }
        std::cout << "  50/50 trials bit-identical for both K and V tiles.\n";
    }

    if (failures == 0) {
        std::cout << "\n=== All KVarN Codec Tests Passed Successfully ===\n";
        return 0;
    }
    std::cerr << "\n=== " << failures << " check(s) failed ===\n";
    return 1;
}
