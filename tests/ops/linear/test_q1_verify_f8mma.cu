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

__global__ void nibble_probe_kernel(std::uint32_t* out16) {
    for (unsigned n = 0; n < 16; ++n) { out16[n] = q1_nibble_to_e4m3(n); }
}
}

int main() {
    {
        std::uint32_t host[16];
        nibble_probe_kernel<<<1, 32>>>(host);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::printf("FAIL: nibble probe launch (%s)\n", cudaGetErrorString(e));
            ++failures;
        }
        bool ok = true;
        for (unsigned n = 0; n < 16 && ok; ++n) {
            for (int j = 0; j < 4; ++j) {
                const std::uint8_t byte = static_cast<std::uint8_t>(host[n] >> (8 * j));
                __nv_fp8_e4m3 f{std::uint8_t(0)};
                f.__x = byte;
                const float v = static_cast<float>(f);
                const int bit = (static_cast<int>(n) >> (3 - j)) & 1;
                const float expect = bit ? +1.f : -1.f;
                if (v != expect) { ok = false; }
            }
        }
        check(ok, "nibble expansion: all 16 nibbles decode (e4m3) == +/-1 per MSB-first law");
    }

    {
        std::mt19937 gen(20260920u);
        bool ok = true;
        for (int t = 0; t < 4096 && ok; ++t) {
            std::uint8_t cg[8];
            for (auto& b : cg) { b = std::uint8_t(gen() & 0xFF); }
            const float scale = 0.031f + static_cast<float>(gen() % 1000) / 100000.f;
            for (int i = 0; i < 64; ++i) {
                const float via_fn  = q1_decode_one(cg, i, scale);
                const int bit       = (cg[i >> 3] >> (7 - (i & 7))) & 1;
                const float via_law = static_cast<float>(2 * bit - 1) * scale;
                if (via_fn != via_law) { ok = false; break; }
            }
        }
        check(ok, "q1_decode_one == inline sign law (4096 random groups x 64 weights)");
    }

    const int rows = 2048, k = 5120, cols = 4;
    const int groups_per_row = k / 64;
    const int groups = rows * groups_per_row;
    std::mt19937 gen(20260920u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> scale_nd(0.03f, 0.01f);
    std::normal_distribution<float> x_nd(0.f, 0.1f);

    std::vector<std::uint8_t> codes(groups * 8);
    for (auto& b : codes) { b = std::uint8_t(byte_dist(gen)); }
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
        q2_verify_f8mma_kernel<2, false, false, true><<<dim3((rows + 31) / 32, 1u, 1u), 64>>>(
            d_e0, d_e1, d_xb, d_codes, reinterpret_cast<const std::uint8_t*>(d_scales),
            d_out, rows, rows, k, cols, groups_per_row);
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
        for (int g = 0; g < groups_per_row; ++g) {
            const float sc = __half2float(
                *reinterpret_cast<__half*>(&scales[r * groups_per_row + g]));
            const std::uint8_t* cg = codes.data() +
                (std::size_t(r) * groups_per_row + g) * 8;
            for (int j = 0; j < 64; ++j) { wrow[g * 64 + j] = double(q1_decode_one(cg, j, sc)); }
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

    std::printf("%s\n", failures ? "CELL RED" : "CELL GREEN");
    return failures ? 1 : 0;
}
