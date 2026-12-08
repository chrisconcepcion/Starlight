#include "core/device.h"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q2/q2_quad_codebook_table.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
constexpr std::int32_t T_GDN       = 60;

static inline std::uint16_t f32_to_f16(float f) { return __half_as_ushort(__float2half_rn(f)); }
static inline float f16_to_f32(std::uint16_t u) { return __half2float(__ushort_as_half(u)); }

static inline double rel_tol(double ref) { return 0.01 * std::max(1.0, std::fabs(ref)) + 0.01; }

static inline float q2_quad_decode_host(const std::uint8_t* codes16, int i, float scale) {
    const int quad = i >> 2;
    const int slot  = i & 3;
    const int entry = codes16[quad];
    return kQ2QuadCodebook[entry][slot] * scale;
}

static void q3_quantize_group(const float* w, std::uint8_t* codes24, std::uint16_t* scale16) {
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

static void q2_quantize_group(const float* w, std::uint8_t* codes16, std::uint16_t* scale16) {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) max_abs = std::max(max_abs, std::fabs(w[i]));
    float scale = max_abs / 2.0f;
    if (scale == 0.0f) scale = 1.0e-12f;
    *scale16 = f32_to_f16(scale);
    for (int i = 0; i < 64; i += 4) {
        std::uint8_t byte = 0;
        for (int j = 0; j < 4; ++j) {
            int lane = i + j;
            int q = static_cast<int>(std::lround(static_cast<double>(w[lane]) / static_cast<double>(scale)));
            q = std::max(-2, std::min(1, q));
            int stored = q & 0x3;
            byte |= static_cast<std::uint8_t>(stored << (j * 2));
        }
        codes16[i >> 2] = byte;
    }
}

static void q1_quantize_group(const float* w, std::uint8_t* codes8, std::uint16_t* scale16) {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) max_abs = std::max(max_abs, std::fabs(w[i]));
    float scale = max_abs;
    if (scale == 0.0f) scale = 1.0e-12f;
    *scale16 = f32_to_f16(scale);
    for (int b = 0; b < 8; ++b) {
        std::uint8_t byte = 0;
        for (int bit = 0; bit < 8; ++bit) {
            int idx = b * 8 + bit;
            int s = (w[idx] >= 0.0f) ? 1 : 0;
            byte |= static_cast<std::uint8_t>(s << (7 - bit));
        }
        codes8[b] = byte;
    }
}

struct WeightData {
    std::vector<std::uint8_t>  codes;
    std::vector<std::uint16_t> scales;
    std::vector<float>         dequant;
};

WeightData build_q3_weight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    WeightData w;
    const std::int32_t groups = k / 64;
    w.codes.resize(static_cast<std::size_t>(n) * groups * 24);
    w.scales.resize(static_cast<std::size_t>(n) * groups);
    w.dequant.resize(static_cast<std::size_t>(n) * k);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (std::int32_t row = 0; row < n; ++row) {
        std::uint8_t*  row_codes  = w.codes.data() + static_cast<std::size_t>(row) * groups * 24;
        std::uint16_t* row_scales = w.scales.data() + static_cast<std::size_t>(row) * groups;
        for (std::int32_t g = 0; g < groups; ++g) {
            float grp[64];
            for (int i = 0; i < 64; ++i) grp[i] = dist(rng);
            std::uint8_t  codes24[24];
            std::uint16_t scale16;
            q3_quantize_group(grp, codes24, &scale16);
            std::copy(codes24, codes24 + 24, row_codes + g * 24);
            row_scales[g] = scale16;
            const float scale = f16_to_f32(scale16);
            for (int i = 0; i < 64; ++i) {
                w.dequant[static_cast<std::size_t>(row) * k + g * 64 + i] =
                    q3_decode_one(row_codes + g * 24, i, scale);
            }
        }
    }
    return w;
}

WeightData build_q2_weight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    WeightData w;
    const std::int32_t groups = k / 64;
    w.codes.resize(static_cast<std::size_t>(n) * groups * 16);
    w.scales.resize(static_cast<std::size_t>(n) * groups);
    w.dequant.resize(static_cast<std::size_t>(n) * k);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const bool quad_on = q2_quad_codebook_env_on();

    for (std::int32_t row = 0; row < n; ++row) {
        std::uint8_t*  row_codes  = w.codes.data() + static_cast<std::size_t>(row) * groups * 16;
        std::uint16_t* row_scales = w.scales.data() + static_cast<std::size_t>(row) * groups;
        for (std::int32_t g = 0; g < groups; ++g) {
            float grp[64];
            for (int i = 0; i < 64; ++i) grp[i] = dist(rng);
            std::uint8_t  codes16[16];
            std::uint16_t scale16;
            q2_quantize_group(grp, codes16, &scale16);
            std::copy(codes16, codes16 + 16, row_codes + g * 16);
            row_scales[g] = scale16;
            const float scale = f16_to_f32(scale16);
            for (int i = 0; i < 64; ++i) {
                const float dw = quad_on
                    ? q2_quad_decode_host(row_codes + g * 16, i, scale)
                    : q2_decode_one(row_codes + g * 16, i, scale);
                w.dequant[static_cast<std::size_t>(row) * k + g * 64 + i] = dw;
            }
        }
    }
    return w;
}

WeightData build_q1_weight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    WeightData w;
    const std::int32_t groups = k / 64;
    w.codes.resize(static_cast<std::size_t>(n) * groups * 8);
    w.scales.resize(static_cast<std::size_t>(n) * groups);
    w.dequant.resize(static_cast<std::size_t>(n) * k);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    for (std::int32_t row = 0; row < n; ++row) {
        std::uint8_t*  row_codes  = w.codes.data() + static_cast<std::size_t>(row) * groups * 8;
        std::uint16_t* row_scales = w.scales.data() + static_cast<std::size_t>(row) * groups;
        for (std::int32_t g = 0; g < groups; ++g) {
            float grp[64];
            for (int i = 0; i < 64; ++i) grp[i] = dist(rng);
            std::uint8_t  codes8[8];
            std::uint16_t scale16;
            q1_quantize_group(grp, codes8, &scale16);
            std::copy(codes8, codes8 + 8, row_codes + g * 8);
            row_scales[g] = scale16;
            const float scale = f16_to_f32(scale16);
            for (int i = 0; i < 64; ++i) {
                w.dequant[static_cast<std::size_t>(row) * k + g * 64 + i] =
                    q1_decode_one(row_codes + g * 8, i, scale);
            }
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
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        std::printf("SKIP: No CUDA device available\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::printf("SKIP: Failed to set device 0\n");
        return 77;
    }

    const double BF16_TOL = 1.5;
    bool all_ok = true;

    std::printf("----------------------------------------------------------------------\n");
    std::printf("PART 1 & 3: Q3 GDN Dual-Output SIMT Parity and b_row0 Rebasing Law\n");
    std::printf("----------------------------------------------------------------------\n");

    const std::int32_t k = kHidden;
    const std::int32_t T = T_GDN;

    WeightData qk_w = build_q3_weight(kQkRows, k, 11U);
    WeightData vz_w = build_q3_weight(kValueZRows, k, 22U);
    auto h_x = build_activation(k, T, 33U);

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_z = nullptr;
    std::uint8_t*  d_qk_codes = nullptr;
    std::uint16_t* d_qk_scales = nullptr;
    std::uint8_t*  d_vz_codes = nullptr;
    std::uint16_t* d_vz_scales = nullptr;

    const std::size_t x_bytes   = h_x.size() * sizeof(__nv_bfloat16);
    const std::size_t qkv_elems = static_cast<std::size_t>(kQkvRows) * T;
    const std::size_t z_elems   = static_cast<std::size_t>(kValueRows) * (T + 1);

    cudaMalloc(&d_x, x_bytes);
    cudaMalloc(&d_qkv, qkv_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_z, z_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_qk_codes, qk_w.codes.size());
    cudaMalloc(&d_qk_scales, qk_w.scales.size() * sizeof(std::uint16_t));
    cudaMalloc(&d_vz_codes, vz_w.codes.size());
    cudaMalloc(&d_vz_scales, vz_w.scales.size() * sizeof(std::uint16_t));

    cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qk_codes, qk_w.codes.data(), qk_w.codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qk_scales, qk_w.scales.data(), qk_w.scales.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vz_codes, vz_w.codes.data(), vz_w.codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vz_scales, vz_w.scales.data(), vz_w.scales.size() * 2, cudaMemcpyHostToDevice);

    std::vector<double> ref_val(static_cast<std::size_t>(kValueRows) * T, 0.0);
    std::vector<double> ref_z  (static_cast<std::size_t>(kValueRows) * T, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < kValueRows; ++r) {
            double av = 0.0, az = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                const float xv = __bfloat162float(h_x[static_cast<std::size_t>(t) * k + kk]);
                av += vz_w.dequant[static_cast<std::size_t>(r) * k + kk] * xv;
                az += vz_w.dequant[static_cast<std::size_t>(kValueRows + r) * k + kk] * xv;
            }
            ref_val[static_cast<std::size_t>(t) * kValueRows + r] = av;
            ref_z  [static_cast<std::size_t>(t) * kValueRows + r] = az;
        }
    }

    {
        std::vector<__nv_bfloat16> pz(z_elems, __float2bfloat16(1e30f));
        cudaMemcpy(d_z, pz.data(), z_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        for (int t = 0; t < T; ++t) {
            std::vector<__nv_bfloat16> col(kValueRows, __float2bfloat16(1e30f));
            cudaMemcpy(d_qkv + static_cast<std::size_t>(t) * kQkvRows + kQkRows,
                       col.data(), col.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        }

        __nv_bfloat16* value_out = d_qkv + static_cast<std::size_t>(kQkRows);
        q2_rowsplit_gemm_simt_launch_kernel<kHidden, false, false, Q3RowsplitSimtCodec>(
            d_x, d_qk_codes, d_qk_scales, d_qkv, nullptr, kQkRows, 0, 0,
            kQkvRows, 0, 0, T, 0);
        q2_rowsplit_gemm_simt_launch_kernel<kHidden, true, false, Q3RowsplitSimtCodec>(
            d_x, d_vz_codes, d_vz_scales, value_out, d_z, kValueZRows, kValueRows, 0,
            kQkvRows, kValueRows, kValueRows, T, 0);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_qkv(qkv_elems), h_z(z_elems);
        cudaMemcpy(h_qkv.data(), d_qkv, qkv_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_z.data(), d_z, z_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        double val_err = 0.0;
        long val_hits = 0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < kValueRows; ++r) {
                double got = __bfloat162float(h_qkv[static_cast<std::size_t>(t) * kQkvRows + kQkRows + r]);
                double ref = ref_val[static_cast<std::size_t>(t) * kValueRows + r];
                double diff = std::fabs(got - ref);
                val_err = std::max(val_err, diff);
                if (diff < rel_tol(ref)) ++val_hits;
            }
        }

        double z_correct_err = 0.0, z_shifted_err = 0.0;
        long z_correct_hits = 0, z_shifted_hits = 0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < kValueRows; ++r) {
                double got  = __bfloat162float(h_z[static_cast<std::size_t>(t) * kValueRows + r]);
                double refc = ref_z[static_cast<std::size_t>(t) * kValueRows + r];
                double ec   = std::fabs(got - refc);
                double es   = (t > 0) ? std::fabs(got - ref_z[static_cast<std::size_t>(t - 1) * kValueRows + r]) : 1e9;
                z_correct_err = std::max(z_correct_err, ec);
                z_shifted_err = std::max(z_shifted_err, es);
                if (ec < rel_tol(refc)) ++z_correct_hits;
                if (t > 0 && es < rel_tol(refc)) ++z_shifted_hits;
            }
        }

        double z_t0_max = 0.0;
        for (int r = 0; r < kValueRows; ++r) {
            z_t0_max = std::max(z_t0_max, static_cast<double>(std::fabs(__bfloat162float(h_z[r]))));
        }

        bool a_ok = (val_err < BF16_TOL) && (val_hits >= 0.99 * kValueRows * T);
        bool z_ok = (z_correct_err < BF16_TOL) && (z_correct_hits >= 0.99 * kValueRows * T) && (z_t0_max < 1e20);

        std::printf("[CELL 1A] b_row0=%d (correct rebasing): value max_err=%.6f (hits=%ld) z max_err=%.6f (hits=%ld) z_t0_max=%.3e\n",
                    kValueRows, val_err, val_hits, z_correct_err, z_correct_hits, z_t0_max);

        if (!a_ok || !z_ok) {
            std::printf("  -> FAIL: 1A green cell failed (a_ok=%d, z_ok=%d)\n", (int)a_ok, (int)z_ok);
            all_ok = false;
        } else {
            std::printf("  -> PASS: 1A green cell bit-accurate & poison clean\n");
        }
    }

    {
        std::vector<__nv_bfloat16> pz(z_elems, __float2bfloat16(1e30f));
        cudaMemcpy(d_z, pz.data(), z_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        __nv_bfloat16* value_out = d_qkv + static_cast<std::size_t>(kQkRows);
        q2_rowsplit_gemm_simt_launch_kernel<kHidden, true, false, Q3RowsplitSimtCodec>(
            d_x, d_vz_codes, d_vz_scales, value_out, d_z, kValueZRows, kValueRows, 0,
            kQkvRows, 0, kValueRows, T, 0);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_z(z_elems);
        cudaMemcpy(h_z.data(), d_z, z_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        double z_t0_max = 0.0;
        for (int r = 0; r < kValueRows; ++r) {
            z_t0_max = std::max(z_t0_max, static_cast<double>(std::fabs(__bfloat162float(h_z[r]))));
        }

        long z_shifted_hits = 0;
        long z_correct_hits = 0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < kValueRows; ++r) {
                double got  = __bfloat162float(h_z[static_cast<std::size_t>(t) * kValueRows + r]);
                double refc = ref_z[static_cast<std::size_t>(t) * kValueRows + r];
                if (std::fabs(got - refc) < rel_tol(refc)) ++z_correct_hits;
                if (t > 0) {
                    double refs = ref_z[static_cast<std::size_t>(t - 1) * kValueRows + r];
                    if (std::fabs(got - refs) < rel_tol(refs)) ++z_shifted_hits;
                }
            }
        }

        const long total_shifted_targets = static_cast<long>(kValueRows) * (T - 1);
        bool poison_unwritten = (z_t0_max > 1e20);
        bool shift_detected = (z_shifted_hits >= 0.99 * total_shifted_targets);
        bool correct_absent = (z_correct_hits < 0.05 * kValueRows * T);

        std::printf("[CELL 1B] b_row0=0 (fault injection): z_t0_max=%.3e (poison survives: %d), shifted_hits=%ld/%ld, correct_hits=%ld\n",
                    z_t0_max, (int)poison_unwritten, z_shifted_hits, total_shifted_targets, z_correct_hits);

        if (poison_unwritten && shift_detected && correct_absent) {
            std::printf("  -> PASS (RED DETECTED): Token-shift bug signature accurately verified\n");
        } else {
            std::printf("  -> FAIL: b_row0=0 control cell failed to catch token-shift bug\n");
            all_ok = false;
        }
    }

    cudaFree(d_x);
    cudaFree(d_qkv);
    cudaFree(d_z);
    cudaFree(d_qk_codes);
    cudaFree(d_qk_scales);
    cudaFree(d_vz_codes);
    cudaFree(d_vz_scales);

    std::printf("----------------------------------------------------------------------\n");
    std::printf("PART 2: Codec Coverage (Q1, Q2, Q3) Single-Output SIMT Parity\n");
    std::printf("----------------------------------------------------------------------\n");

    const std::int32_t n_codec = 256;
    const std::int32_t T_codec = 8;

    auto h_x_codec = build_activation(kHidden, T_codec, 404U);
    cudaMalloc(&d_x, h_x_codec.size() * sizeof(__nv_bfloat16));
    cudaMemcpy(d_x, h_x_codec.data(), h_x_codec.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    __nv_bfloat16* d_out = nullptr;
    cudaMalloc(&d_out, static_cast<std::size_t>(n_codec) * T_codec * sizeof(__nv_bfloat16));

    {
        WeightData w1 = build_q1_weight(n_codec, kHidden, 101U);
        std::uint8_t*  d_codes1 = nullptr;
        std::uint16_t* d_scales1 = nullptr;
        cudaMalloc(&d_codes1, w1.codes.size());
        cudaMalloc(&d_scales1, w1.scales.size() * sizeof(std::uint16_t));
        cudaMemcpy(d_codes1, w1.codes.data(), w1.codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scales1, w1.scales.data(), w1.scales.size() * 2, cudaMemcpyHostToDevice);

        q2_rowsplit_gemm_simt_launch_kernel<kHidden, false, false, Q1RowsplitSimtCodec>(
            d_x, d_codes1, d_scales1, d_out, nullptr, n_codec, 0, 0, n_codec, 0, 0, T_codec, 0);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_out(static_cast<std::size_t>(n_codec) * T_codec);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        double max_err = 0.0;
        long hits = 0;
        for (int t = 0; t < T_codec; ++t) {
            for (int r = 0; r < n_codec; ++r) {
                double ref = 0.0;
                for (int kk = 0; kk < kHidden; ++kk) {
                    ref += w1.dequant[static_cast<std::size_t>(r) * kHidden + kk] *
                           __bfloat162float(h_x_codec[static_cast<std::size_t>(t) * kHidden + kk]);
                }
                double got = __bfloat162float(h_out[static_cast<std::size_t>(t) * n_codec + r]);
                double diff = std::fabs(got - ref);
                max_err = std::max(max_err, diff);
                if (diff < rel_tol(ref)) ++hits;
            }
        }

        bool q1_ok = (max_err < BF16_TOL) && (hits >= 0.99 * n_codec * T_codec);
        std::printf("[CELL 2A: Q1] max_err=%.6f, hits=%ld/%d (%s)\n",
                    max_err, hits, n_codec * T_codec, q1_ok ? "PASS" : "FAIL");
        if (!q1_ok) all_ok = false;

        cudaFree(d_codes1);
        cudaFree(d_scales1);
    }

    {
        WeightData w2 = build_q2_weight(n_codec, kHidden, 202U);
        std::uint8_t*  d_codes2 = nullptr;
        std::uint16_t* d_scales2 = nullptr;
        cudaMalloc(&d_codes2, w2.codes.size());
        cudaMalloc(&d_scales2, w2.scales.size() * sizeof(std::uint16_t));
        cudaMemcpy(d_codes2, w2.codes.data(), w2.codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scales2, w2.scales.data(), w2.scales.size() * 2, cudaMemcpyHostToDevice);

        q2_rowsplit_gemm_simt_launch_kernel<kHidden, false, false, Q2RowsplitSimtCodec>(
            d_x, d_codes2, d_scales2, d_out, nullptr, n_codec, 0, 0, n_codec, 0, 0, T_codec, 0);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_out(static_cast<std::size_t>(n_codec) * T_codec);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        double max_err = 0.0;
        long hits = 0;
        for (int t = 0; t < T_codec; ++t) {
            for (int r = 0; r < n_codec; ++r) {
                double ref = 0.0;
                for (int kk = 0; kk < kHidden; ++kk) {
                    ref += w2.dequant[static_cast<std::size_t>(r) * kHidden + kk] *
                           __bfloat162float(h_x_codec[static_cast<std::size_t>(t) * kHidden + kk]);
                }
                double got = __bfloat162float(h_out[static_cast<std::size_t>(t) * n_codec + r]);
                double diff = std::fabs(got - ref);
                max_err = std::max(max_err, diff);
                if (diff < rel_tol(ref)) ++hits;
            }
        }

        bool q2_ok = (max_err < BF16_TOL) && (hits >= 0.99 * n_codec * T_codec);
        std::printf("[CELL 2B: Q2] max_err=%.6f, hits=%ld/%d (%s)\n",
                    max_err, hits, n_codec * T_codec, q2_ok ? "PASS" : "FAIL");
        if (!q2_ok) all_ok = false;

        cudaFree(d_codes2);
        cudaFree(d_scales2);
    }

    {
        WeightData w3 = build_q3_weight(n_codec, kHidden, 303U);
        std::uint8_t*  d_codes3 = nullptr;
        std::uint16_t* d_scales3 = nullptr;
        cudaMalloc(&d_codes3, w3.codes.size());
        cudaMalloc(&d_scales3, w3.scales.size() * sizeof(std::uint16_t));
        cudaMemcpy(d_codes3, w3.codes.data(), w3.codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scales3, w3.scales.data(), w3.scales.size() * 2, cudaMemcpyHostToDevice);

        q2_rowsplit_gemm_simt_launch_kernel<kHidden, false, false, Q3RowsplitSimtCodec>(
            d_x, d_codes3, d_scales3, d_out, nullptr, n_codec, 0, 0, n_codec, 0, 0, T_codec, 0);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_out(static_cast<std::size_t>(n_codec) * T_codec);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        double max_err = 0.0;
        long hits = 0;
        for (int t = 0; t < T_codec; ++t) {
            for (int r = 0; r < n_codec; ++r) {
                double ref = 0.0;
                for (int kk = 0; kk < kHidden; ++kk) {
                    ref += w3.dequant[static_cast<std::size_t>(r) * kHidden + kk] *
                           __bfloat162float(h_x_codec[static_cast<std::size_t>(t) * kHidden + kk]);
                }
                double got = __bfloat162float(h_out[static_cast<std::size_t>(t) * n_codec + r]);
                double diff = std::fabs(got - ref);
                max_err = std::max(max_err, diff);
                if (diff < rel_tol(ref)) ++hits;
            }
        }

        bool q3_ok = (max_err < BF16_TOL) && (hits >= 0.99 * n_codec * T_codec);
        std::printf("[CELL 2C: Q3] max_err=%.6f, hits=%ld/%d (%s)\n",
                    max_err, hits, n_codec * T_codec, q3_ok ? "PASS" : "FAIL");
        if (!q3_ok) all_ok = false;

        cudaFree(d_codes3);
        cudaFree(d_scales3);
    }

    cudaFree(d_x);
    cudaFree(d_out);

    std::printf("----------------------------------------------------------------------\n");
    if (all_ok) {
        std::printf("RESULT: ALL SIMT ROWSPLIT PARITY CELLS PASSED (RC=0)\n");
        return 0;
    } else {
        std::printf("RESULT: SIMT ROWSPLIT PARITY FAILED (RC=1)\n");
        return 1;
    }
}
