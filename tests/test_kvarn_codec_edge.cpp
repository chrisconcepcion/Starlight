#include "ops/kvarn/kvarn_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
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

void test_fwht_small() {
    using starlight::ops::kvarn::fwht;
    for (int D : {4, 8, 16, 32}) {
        std::mt19937 rng(2222 + D);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> x(D), orig(D);
        double norm2 = 0.0;
        for (int i = 0; i < D; ++i) {
            x[i] = dist(rng);
            orig[i] = x[i];
            norm2 += static_cast<double>(x[i]) * x[i];
        }
        fwht(x.data(), D);

        double hnorm2 = 0.0;
        for (int i = 0; i < D; ++i) hnorm2 += static_cast<double>(x[i]) * x[i];
        check(std::abs(hnorm2 - norm2) / norm2 < 1e-5,
              "FWHT(D=" + std::to_string(D) + ") is energy-preserving (scale "
              + std::to_string(hnorm2 / norm2) + " ≈ 1.0)");

        fwht(x.data(), D);
        double max_err = 0.0;
        for (int i = 0; i < D; ++i)
            max_err = std::max(max_err, static_cast<double>(std::abs(x[i] - orig[i])));
        check(max_err < 1e-4,
              "FWHT(D=" + std::to_string(D) + ") H(H(x)) == x (max err "
              + std::to_string(max_err) + ")");
    }
}

void test_sinkhorn_rectangular() {
    using starlight::ops::kvarn::sinkhorn_balance_log;
    auto spread = [](const float* m, int rows, int cols) {
        float mn = 1e9f, mx = 0.0f;
        for (int i = 0; i < rows; ++i) {
            float s = 0.0f;
            for (int j = 0; j < cols; ++j) s += m[i * cols + j] * m[i * cols + j];
            s = std::sqrt(s / cols);
            mn = std::min(mn, s);
            mx = std::max(mx, s);
        }
        for (int j = 0; j < cols; ++j) {
            float s = 0.0f;
            for (int i = 0; i < rows; ++i) s += m[i * cols + j] * m[i * cols + j];
            s = std::sqrt(s / rows);
            mn = std::min(mn, s);
            mx = std::max(mx, s);
        }
        return mx / std::max(mn, 1e-9f);
    };

    for (auto [R, C] : std::vector<std::pair<int, int>>{{128, 64}, {64, 128}, {32, 256}}) {
        std::mt19937 rng(3333 + R + C);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> raw(R * C);
        for (auto& v : raw) v = dist(rng);

        std::vector<float> bal(R * C);
        std::vector<float> rl(R), cl(C);
        sinkhorn_balance_log(raw.data(), R, C, bal.data(), rl.data(), cl.data(), 16);

        bool finite = std::all_of(bal.begin(), bal.end(), [](float v) { return std::isfinite(v); });
        check(finite, "Sinkhorn rectangular (" + std::to_string(R) + "x" + std::to_string(C) +
                      ") output is finite");
        check(spread(bal.data(), R, C) < spread(raw.data(), R, C),
              "Sinkhorn rectangular (" + std::to_string(R) + "x" + std::to_string(C) +
              ") reduces row/col spread");
        check(spread(bal.data(), R, C) < 3.0f,
              "Sinkhorn rectangular (" + std::to_string(R) + "x" + std::to_string(C) +
              ") is well-conditioned (<3.0)");
    }
}

void test_degenerate_tiles() {
    using starlight::ops::kvarn::quantize_k_tile;
    using starlight::ops::kvarn::dequantize_k_tile;
    using starlight::ops::kvarn::quantize_v_tile;
    using starlight::ops::kvarn::dequantize_v_tile;
    const int D = 256, G = 64;

    {
        std::vector<float> zero(D * G, 0.0f);
        auto k = quantize_k_tile(zero.data(), D, G);
        std::vector<float> rec(D * G, 1.0f);
        dequantize_k_tile(k, rec.data());
        float mx = 0.0f;
        for (float v : rec) mx = std::max(mx, std::abs(v));
        check(mx < 1e-4, "K tile all-zeros dequantizes near zero (max |v| = " + std::to_string(mx) + ")");
        check(static_cast<int>(k.q_packed.size()) == D * G / 2, "K tile packed bytes = D*G/2");
    }

    {
        std::mt19937 rng(4444);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> v(D * G);
        for (auto& x : v) x = dist(rng);
        v[D * G / 2] = 1e6f;
        auto k = quantize_k_tile(v.data(), D, G);
        std::vector<float> rec(D * G);
        dequantize_k_tile(k, rec.data());
        double max_err = 0.0;
        for (size_t i = 0; i < rec.size(); ++i)
            max_err = std::max(max_err, static_cast<double>(std::abs(rec[i] - v[i])));
        check(std::isfinite(rec[static_cast<std::size_t>(D) * G / 2]),
              "K tile huge-outlier dequant is finite");
        check(max_err < 0.5 * std::abs(1e6f),
              "K tile huge-outlier absolute error is large but bounded (< 5e5)");
    }

    {
        std::vector<float> zero(G * D, 0.0f);
        auto t = quantize_v_tile(zero.data(), G, D);
        std::vector<float> rec(G * D, 1.0f);
        dequantize_v_tile(t, rec.data());
        float mx = 0.0f;
        for (float x : rec) mx = std::max(mx, std::abs(x));
        check(mx < 1e-4, "V tile all-zeros dequantizes near zero");
        check(static_cast<int>(t.q_packed.size()) == G * D / 4, "V tile packed bytes = G*D/4");
        check(static_cast<int>(t.s_row_V.size()) == G, "V tile s_row size = G");
        check(static_cast<int>(t.zp_V.size()) == G, "V tile zp size = G");
        check(static_cast<int>(t.s_col_V.size()) == D, "V tile s_col size = D");
    }

    {
        std::vector<float> c(D * G, 3.0f);
        auto k = quantize_k_tile(c.data(), D, G);
        std::vector<float> rec(D * G);
        dequantize_k_tile(k, rec.data());
        float mx = 0.0f;
        for (float x : rec) mx = std::max(mx, std::abs(x - 3.0f));
        check(mx < 0.5, "K tile constant(3.0) dequant stays near 3.0 (max dev = " + std::to_string(mx) + ")");
    }
}

}

int main() {
    test_fwht_small();
    test_sinkhorn_rectangular();
    test_degenerate_tiles();

    if (failures == 0) {
        std::cout << "PASS: kvarn codec edge cases — small-FWHT invertibility, rectangular "
                     "Sinkhorn conditioning, degenerate/outlier tile round-trip, and "
                     "documented packed-byte layout all hold.\n";
    } else {
        std::cerr << failures << " assertion(s) failed.\n";
    }
    return failures == 0 ? 0 : 1;
}
