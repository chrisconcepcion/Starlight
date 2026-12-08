#include "ops/linear/q2/q2_verify_f8mma.cuh"
#include "ops/linear/q4/q4_verify_f8mma.cuh"
#include "core/arena.h"
#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops::detail;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++failures; }
}

__global__ void lut_probe_kernel(std::uint32_t* out4) {
    const std::uint8_t bytes[4] = {0x1B, 0x4B, 0xE4, 0x80};
    for (int b = 0; b < 4; ++b) {
        out4[b] = q2_byte4_to_e4m3(bytes[b], kQ2CodeE4M3);
    }
}
}

int main() {
    {
        std::uint8_t lut_host[4];
        cudaMemcpyFromSymbol(lut_host, kQ2CodeE4M3, 4);
        const float expect[4] = {0.f, +1.f, -2.f, -1.f};
        bool ok = true;
        for (int u = 0; u < 4; ++u) {
            __nv_fp8_e4m3 f{std::uint8_t(0)}; f.__x = lut_host[u];
            const float v = static_cast<float>(f);
            const float q = (u ^ 2) - 2;
            ok = ok && (v == expect[u]) && (q == expect[u]);
        }
        check(ok, "LUT exactness: kQ2CodeE4M3 == {0,+1,-2,-1} in e4m3");
    }

    const int rows = 2048, k = 5120, cols = 4;
    const int groups = rows * (k / 64);
    std::mt19937 gen(20260919u);
    std::uniform_int_distribution<int> code_dist(0, 3);
    std::normal_distribution<float> scale_nd(0.03f, 0.01f);
    std::normal_distribution<float> x_nd(0.f, 0.1f);

    std::vector<std::uint8_t> codes(groups * 16);
    for (auto& b : codes) { b = std::uint8_t(code_dist(gen)); }
    std::vector<std::uint16_t> scales(groups);
    for (auto& s : scales) {
        const float v = std::fabs(scale_nd(gen)) + 1e-4f;
        const __half h = __float2half(v);
        std::memcpy(&s, &h, 2);
    }
    std::vector<__nv_bfloat16> x(k * cols);
    for (auto& v : x) { v = __float2bfloat16(x_nd(gen)); }

    std::uint8_t* d_codes; std::uint16_t* d_scales; __nv_bfloat16* d_x; __nv_bfloat16* d_out;
    cudaMalloc(&d_codes, codes.size()); cudaMalloc(&d_scales, scales.size() * 2);
    cudaMalloc(&d_x, x.size() * 2); cudaMalloc(&d_out, std::size_t(rows) * cols * 2);
    cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice);

    std::uint8_t *d_e0, *d_e1, *d_xb;
    const int nblk = k / 32;
    cudaMalloc(&d_e0, std::size_t(8) * k); cudaMalloc(&d_e1, std::size_t(8) * k);
    cudaMalloc(&d_xb, std::size_t(8) * nblk);
    q4_xf8s_stage_x_kernel<<<(8 * nblk * 32 + 255) / 256, 256>>>(
        d_x, k, cols, d_e0, d_e1, d_xb, nullptr);

    auto run_kernel = [&]() {
        q2_verify_f8mma_kernel<2><<<dim3((rows + 31) / 32, 1u, 1u), 64>>>(
            d_e0, d_e1, d_xb, d_codes, reinterpret_cast<const std::uint8_t*>(d_scales),
            d_out, rows, rows, k, cols, k / 64);
        cudaDeviceSynchronize();
    };
    run_kernel();
    std::vector<__nv_bfloat16> out1(std::size_t(rows) * cols);
    cudaMemcpy(out1.data(), d_out, out1.size() * 2, cudaMemcpyDeviceToHost);
    run_kernel();
    std::vector<__nv_bfloat16> out2(std::size_t(rows) * cols);
    cudaMemcpy(out2.data(), d_out, out2.size() * 2, cudaMemcpyDeviceToHost);

    check(std::memcmp(out1.data(), out2.data(), out1.size() * 2) == 0,
          "determinism: two runs byte-equal");

    std::vector<double> ref(std::size_t(rows) * cols, 0.0);
    std::vector<double> wrow(k);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k / 64; ++g) {
            const float sc = __half2float(*reinterpret_cast<__half*>(&scales[r * (k / 64) + g]));
            for (int j = 0; j < 64; ++j) {
                const int byte = codes[(std::size_t)r * (k / 64) * 16 + g * 16 + j / 4];
                const int u = (byte >> ((j % 4) * 2)) & 3;
                wrow[g * 64 + j] = double(((u ^ 2) - 2)) * sc;
            }
        }
        for (int c = 0; c < cols; ++c) {
            double acc = 0;
            for (int kk = 0; kk < k; ++kk) { acc += wrow[kk] * double(__bfloat162float(x[c * k + kk])); }
            ref[std::size_t(c) * rows + r] = acc;
        }
    }
    double num = 0, den = 0, max_abs_err = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = double(__bfloat162float(out1[i])) - ref[i];
        num += d * d; den += ref[i] * ref[i];
        max_abs_err = std::max(max_abs_err, std::fabs(d));
    }
    const double rel_l2 = std::sqrt(num / den);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "accuracy vs fp64 reference: rel-L2 %.5f (gate <= 2e-2), max|err| %.5f",
                  rel_l2, max_abs_err);
    check(rel_l2 <= 2e-2, buf);

    {
        std::uint8_t lut_host[32];
        cudaMemcpyFromSymbol(lut_host, kQ2PairCodebookE4M3BytesDev, 32);
        bool ok = true;
        for (int e = 0; e < 16 && ok; ++e) {
            for (int s = 0; s < 2; ++s) {
                __nv_fp8_e4m3 f{std::uint8_t(0)};
                f.__x = lut_host[e * 2 + s];
                if (static_cast<float>(f) != kQ2PairCodebookE4M3[e][s]) { ok = false; }
            }
        }
        check(ok, "codebook byte image: all 32 bytes decode (e4m3) == table floats exactly");
    }

    std::uniform_int_distribution<int> entry_dist(0, 15);
    std::vector<std::uint8_t> cb_codes(groups * 16);
    for (std::size_t b = 0; b < cb_codes.size(); ++b) {
        cb_codes[b] = std::uint8_t(entry_dist(gen) | (entry_dist(gen) << 4));
    }
    std::uint8_t* d_cb_codes;
    __nv_bfloat16* d_cb_out;
    cudaMalloc(&d_cb_codes, cb_codes.size());
    cudaMalloc(&d_cb_out, std::size_t(rows) * cols * 2);
    cudaMemcpy(d_cb_codes, cb_codes.data(), cb_codes.size(), cudaMemcpyHostToDevice);

    auto run_cbook = [&]() {
        q2_verify_f8mma_kernel<2, true><<<dim3((rows + 31) / 32, 1u, 1u), 64>>>(
            d_e0, d_e1, d_xb, d_cb_codes, reinterpret_cast<const std::uint8_t*>(d_scales),
            d_cb_out, rows, rows, k, cols, k / 64);
        cudaDeviceSynchronize();
    };
    run_cbook();
    std::vector<__nv_bfloat16> cb_out1(std::size_t(rows) * cols);
    cudaMemcpy(cb_out1.data(), d_cb_out, cb_out1.size() * 2, cudaMemcpyDeviceToHost);
    run_cbook();
    std::vector<__nv_bfloat16> cb_out2(std::size_t(rows) * cols);
    cudaMemcpy(cb_out2.data(), d_cb_out, cb_out2.size() * 2, cudaMemcpyDeviceToHost);

    check(std::memcmp(cb_out1.data(), cb_out2.data(), cb_out1.size() * 2) == 0,
          "codebook arm determinism: two runs byte-equal");

    std::vector<double> cb_ref(std::size_t(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k / 64; ++g) {
            const float sc = __half2float(*reinterpret_cast<__half*>(&scales[r * (k / 64) + g]));
            for (int p = 0; p < 32; ++p) {
                const int byte = cb_codes[(std::size_t)r * (k / 64) * 16 + g * 16 + (p >> 1)];
                const int entry = (p & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                wrow[g * 64 + 2 * p]     = double(kQ2PairCodebookE4M3[entry][0]) * sc;
                wrow[g * 64 + 2 * p + 1] = double(kQ2PairCodebookE4M3[entry][1]) * sc;
            }
        }
        for (int c = 0; c < cols; ++c) {
            double acc = 0;
            for (int kk = 0; kk < k; ++kk) { acc += wrow[kk] * double(__bfloat162float(x[c * k + kk])); }
            cb_ref[std::size_t(c) * rows + r] = acc;
        }
    }
    double cnum = 0, cden = 0;
    for (std::size_t i = 0; i < cb_ref.size(); ++i) {
        const double d = double(__bfloat162float(cb_out1[i])) - cb_ref[i];
        cnum += d * d; cden += cb_ref[i] * cb_ref[i];
    }
    const double cb_rel = std::sqrt(cnum / cden);
    std::snprintf(buf, sizeof(buf), "codebook accuracy vs fp64 table reference: rel-L2 %.5f (gate <= 2e-2)", cb_rel);
    check(cb_rel <= 2e-2, buf);

    {
        std::uint32_t lut_host[256];
        cudaMemcpyFromSymbol(lut_host, kQ2QuadCodebookE4M3U32Dev, 256 * 4);
        bool ok = true;
        for (int e = 0; e < 256 && ok; ++e) {
            for (int s = 0; s < 4; ++s) {
                __nv_fp8_e4m3 f{std::uint8_t(0)};
                f.__x = static_cast<std::uint8_t>(lut_host[e] >> (8 * s));
                if (static_cast<float>(f) != kQ2QuadCodebook[e][s]) { ok = false; }
            }
        }
        check(ok, "quad u32 image: all 256 entries' 4 bytes decode (e4m3) == table floats");
    }

    std::vector<std::uint8_t> qd_codes(groups * 16);
    for (auto& b : qd_codes) { b = std::uint8_t(entry_dist(gen) | (entry_dist(gen) << 4)); }
    std::uint8_t* d_qd_codes;
    __nv_bfloat16* d_qd_out;
    cudaMalloc(&d_qd_codes, qd_codes.size());
    cudaMalloc(&d_qd_out, std::size_t(rows) * cols * 2);
    cudaMemcpy(d_qd_codes, qd_codes.data(), qd_codes.size(), cudaMemcpyHostToDevice);

    auto run_quad = [&]() {
        q2_verify_f8mma_kernel<2, false, true><<<dim3((rows + 31) / 32, 1u, 1u), 64>>>(
            d_e0, d_e1, d_xb, d_qd_codes, reinterpret_cast<const std::uint8_t*>(d_scales),
            d_qd_out, rows, rows, k, cols, k / 64);
        cudaDeviceSynchronize();
    };
    run_quad();
    std::vector<__nv_bfloat16> qd1(std::size_t(rows) * cols);
    cudaMemcpy(qd1.data(), d_qd_out, qd1.size() * 2, cudaMemcpyDeviceToHost);
    run_quad();
    std::vector<__nv_bfloat16> qd2(std::size_t(rows) * cols);
    cudaMemcpy(qd2.data(), d_qd_out, qd2.size() * 2, cudaMemcpyDeviceToHost);
    check(std::memcmp(qd1.data(), qd2.data(), qd1.size() * 2) == 0,
          "quad arm determinism: two runs byte-equal");

    std::vector<double> qd_ref(std::size_t(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k / 64; ++g) {
            const float sc = __half2float(*reinterpret_cast<__half*>(&scales[r * (k / 64) + g]));
            for (int b = 0; b < 16; ++b) {
                const int entry = qd_codes[(std::size_t)r * (k / 64) * 16 + g * 16 + b];
                for (int s = 0; s < 4; ++s) {
                    wrow[g * 64 + b * 4 + s] = double(kQ2QuadCodebook[entry][s]) * sc;
                }
            }
        }
        for (int c = 0; c < cols; ++c) {
            double acc = 0;
            for (int kk = 0; kk < k; ++kk) { acc += wrow[kk] * double(__bfloat162float(x[c * k + kk])); }
            qd_ref[std::size_t(c) * rows + r] = acc;
        }
    }
    double qnum = 0, qden = 0;
    for (std::size_t i = 0; i < qd_ref.size(); ++i) {
        const double d = double(__bfloat162float(qd1[i])) - qd_ref[i];
        qnum += d * d; qden += qd_ref[i] * qd_ref[i];
    }
    const double qd_rel = std::sqrt(qnum / qden);
    std::snprintf(buf, sizeof(buf), "quad accuracy vs fp64 table reference: rel-L2 %.5f (gate <= 2e-2)", qd_rel);
    check(qd_rel <= 2e-2, buf);

    std::printf("%s\n", failures ? "CELL RED" : "CELL GREEN");
    return failures ? 1 : 0;
}
