#include "core/device.h"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace starlight::ops::detail;

namespace {

constexpr std::int32_t kHidden     = 5120;
constexpr std::int32_t kQkRows     = 4096;
constexpr std::int32_t kValueRows  = 6144;
constexpr std::int32_t kValueZRows = 12288;
constexpr std::int32_t kQkvRows    = 10240;
constexpr std::int32_t kGroups     = kHidden / 64;
constexpr std::int32_t T           = 60;

static std::uint16_t f32_to_f16(float f) { return __half_as_ushort(__float2half_rn(f)); }
static float f16_to_f32(std::uint16_t u) { return __half2float(__ushort_as_half(u)); }

static void q3_quantize(const float* w, std::uint8_t* codes24, std::uint16_t* scale16) {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) max_abs = std::max(max_abs, std::fabs(w[i]));
    float scale = max_abs / 3.5f;
    if (scale == 0.0f) scale = 1.0e-12f;
    *scale16 = f32_to_f16(scale);
    for (int pack = 0; pack < 8; ++pack) {
        int val24 = 0;
        for (int within = 0; within < 8; ++within) {
            int q = static_cast<int>(std::lround(static_cast<double>(w[pack * 8 + within]) /
                                                 static_cast<double>(scale)));
            q = std::max(-4, std::min(3, q));
            val24 |= (q & 0x7) << (within * 3);
        }
        codes24[pack * 3 + 0] = static_cast<std::uint8_t>(val24 & 0xffu);
        codes24[pack * 3 + 1] = static_cast<std::uint8_t>((val24 >> 8) & 0xffu);
        codes24[pack * 3 + 2] = static_cast<std::uint8_t>((val24 >> 16) & 0xffu);
    }
}

struct Q3Weight {
    std::vector<std::uint8_t>  codes;
    std::vector<std::uint16_t> scales;
    std::vector<float>         dequant;
};

Q3Weight build_q3_weight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    Q3Weight w;
    w.codes.resize(static_cast<std::size_t>(n) * kGroups * 24);
    w.scales.resize(static_cast<std::size_t>(n) * kGroups);
    w.dequant.resize(static_cast<std::size_t>(n) * k);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (std::int32_t row = 0; row < n; ++row) {
        std::uint8_t*  row_codes  = w.codes.data() + static_cast<std::size_t>(row) * kGroups * 24;
        std::uint16_t* row_scales = w.scales.data() + static_cast<std::size_t>(row) * kGroups;
        for (std::int32_t g = 0; g < kGroups; ++g) {
            float grp[64];
            for (int i = 0; i < 64; ++i) grp[i] = dist(rng);
            std::uint8_t  codes24[24];
            std::uint16_t scale16;
            q3_quantize(grp, codes24, &scale16);
            std::copy(codes24, codes24 + 24, row_codes + g * 24);
            row_scales[g] = scale16;
            const float scale = f16_to_f32(scale16);
            for (int i = 0; i < 64; ++i)
                w.dequant[static_cast<std::size_t>(row) * k + g * 64 + i] =
                    q3_decode_one(row_codes + g * 24, i, scale);
        }
    }
    return w;
}

std::vector<__nv_bfloat16> build_activation(std::int32_t k, std::int32_t T, std::uint32_t seed) {
    std::vector<__nv_bfloat16> x(static_cast<std::size_t>(k) * T);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16(dist(rng));
    return x;
}

}

int main() {
    cudaSetDevice(0);
    const std::int32_t k = kHidden;

    Q3Weight qk_w = build_q3_weight(kQkRows, k, 11U);
    Q3Weight vz_w = build_q3_weight(kValueZRows, k, 22U);
    auto h = build_activation(k, T, 33U);

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_z = nullptr;
    std::uint8_t*  d_qk_codes = nullptr;
    std::uint16_t* d_qk_scales = nullptr;
    std::uint8_t*  d_vz_codes = nullptr;
    std::uint16_t* d_vz_scales = nullptr;

    const std::size_t x_bytes   = h.size() * sizeof(__nv_bfloat16);
    const std::size_t qkv_elems = static_cast<std::size_t>(kQkvRows) * T;
    const std::size_t z_elems   = static_cast<std::size_t>(kValueRows) * T;

    cudaMalloc(&d_x, x_bytes);
    cudaMalloc(&d_qkv, qkv_elems * 2);
    cudaMalloc(&d_z, z_elems * 2);
    cudaMalloc(&d_qk_codes, qk_w.codes.size());
    cudaMalloc(&d_qk_scales, qk_w.scales.size() * 2);
    cudaMalloc(&d_vz_codes, vz_w.codes.size());
    cudaMalloc(&d_vz_scales, vz_w.scales.size() * 2);

    {
        std::vector<__nv_bfloat16> pz(z_elems);
        for (auto& p : pz) p = __float2bfloat16(1e30f);
        cudaMemcpy(d_z, pz.data(), pz.size() * 2, cudaMemcpyHostToDevice);
        for (int t = 0; t < T; ++t) {
            std::vector<__nv_bfloat16> col(kValueRows);
            for (int r = 0; r < kValueRows; ++r) col[r] = __float2bfloat16(1e30f);
            cudaMemcpy(d_qkv + static_cast<std::size_t>(t) * kQkvRows + kQkRows,
                       col.data(), col.size() * 2, cudaMemcpyHostToDevice);
        }
    }

    cudaMemcpy(d_x, h.data(), x_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qk_codes, qk_w.codes.data(), qk_w.codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qk_scales, qk_w.scales.data(), qk_w.scales.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vz_codes, vz_w.codes.data(), vz_w.codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vz_scales, vz_w.scales.data(), vz_w.scales.size() * 2, cudaMemcpyHostToDevice);

    __nv_bfloat16* value_out = d_qkv + static_cast<std::size_t>(kQkRows);
    q2_rowsplit_gemm_simt_launch_kernel<kHidden, false, false, Q3RowsplitSimtCodec>(
        d_x, d_qk_codes, d_qk_scales, d_qkv, nullptr, kQkRows, 0, 0,
        kQkvRows, 0, 0, T, 0);
    q2_rowsplit_gemm_simt_launch_kernel<kHidden, true, false, Q3RowsplitSimtCodec>(
        d_x, d_vz_codes, d_vz_scales, value_out, d_z, kValueZRows, kValueRows, 0,
        kQkvRows, kValueRows, kValueRows, T, 0);
    cudaDeviceSynchronize();

    std::vector<double> ref_val(static_cast<std::size_t>(kValueRows) * T, 0.0);
    std::vector<double> ref_z  (static_cast<std::size_t>(kValueRows) * T, 0.0);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < kValueRows; ++r) {
            double av = 0.0, az = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                const float xv = __bfloat162float(h[static_cast<std::size_t>(t) * k + kk]);
                av += vz_w.dequant[static_cast<std::size_t>(r) * k + kk] * xv;
                az += vz_w.dequant[static_cast<std::size_t>(kValueRows + r) * k + kk] * xv;
            }
            ref_val[static_cast<std::size_t>(t) * kValueRows + r] = av;
            ref_z  [static_cast<std::size_t>(t) * kValueRows + r] = az;
        }

    std::vector<__nv_bfloat16> h_qkv(qkv_elems), h_z(z_elems);
    cudaMemcpy(h_qkv.data(), d_qkv, qkv_elems * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_z.data(), d_z, z_elems * 2, cudaMemcpyDeviceToHost);

    double val_err = 0.0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < kValueRows; ++r) {
            double got = __bfloat162float(h_qkv[static_cast<std::size_t>(t) * kQkvRows + kQkRows + r]);
            val_err = std::max(val_err, std::fabs(got - ref_val[static_cast<std::size_t>(t) * kValueRows + r]));
        }

    double z_correct_err = 0.0, z_shifted_err = 0.0;
    long z_correct_hits = 0, z_shifted_hits = 0;
    auto rel_tol = [](double ref) { return 0.01 * std::max(1.0, std::fabs(ref)) + 0.01; };
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < kValueRows; ++r) {
            double got = __bfloat162float(h_z[static_cast<std::size_t>(t) * kValueRows + r]);
            double refc = ref_z[static_cast<std::size_t>(t) * kValueRows + r];
            double ec = std::fabs(got - refc);
            double es = (t > 0) ? std::fabs(got - ref_z[static_cast<std::size_t>(t - 1) * kValueRows + r]) : 1e9;
            z_correct_err = std::max(z_correct_err, ec);
            z_shifted_err = std::max(z_shifted_err, es);
            if (ec < rel_tol(refc)) ++z_correct_hits;
            if (t > 0 && es < rel_tol(refc)) ++z_shifted_hits;
        }
    double z_t0_max = 0.0;
    for (int r = 0; r < kValueRows; ++r)
        z_t0_max = std::max(z_t0_max, static_cast<double>(std::fabs(__bfloat162float(h_z[r]))));

    const double BF16_TOL = 1.5;
    bool a_ok  = val_err < BF16_TOL;
    bool z_ok  = (z_correct_err < BF16_TOL) && (z_correct_hits >= 0.99 * kValueRows * T);
    bool z_bug = (z_shifted_err < BF16_TOL) && (z_shifted_hits == kValueRows * (T - 1)) &&
                 (z_t0_max > 1e20);

    std::fprintf(stderr, "[q3_gdn_simt_parity] value max_err=%.6f z_correct max_err=%.6f hits=%ld z_t0_max=%.3e\n",
                 val_err, z_correct_err, z_correct_hits, z_t0_max);
    if (!a_ok || !z_ok) {
        std::fprintf(stderr,
                     "[q3_gdn_simt_parity] FAIL a_ok=%d z_ok=%d z_token_shifted_bug=%d "
                     "(quad-arm mis-decode and/or b_row0 z token-shift)\n",
                     (int)a_ok, (int)z_ok, (int)z_bug);
        cudaFree(d_x); cudaFree(d_qkv); cudaFree(d_z);
        cudaFree(d_qk_codes); cudaFree(d_qk_scales); cudaFree(d_vz_codes); cudaFree(d_vz_scales);
        return 1;
    }
    std::fprintf(stderr, "[q3_gdn_simt_parity] OK Q3 GDN dual-output SIMT parity (T=%d)\n", T);

    cudaFree(d_x); cudaFree(d_qkv); cudaFree(d_z);
    cudaFree(d_qk_codes); cudaFree(d_qk_scales); cudaFree(d_vz_codes); cudaFree(d_vz_scales);
    return 0;
}
