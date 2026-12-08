#include "ops/linear/linear_test_common.h"
#include "ops/linear/q2_quad_fixture_splice.h"

#include <cuda_runtime.h>

#include <cstdlib>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

inline std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>(u >> 16);
}
inline float bf16_to_f32(std::uint16_t h) {
    std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        cudaError_t _e = (call);                                                               \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

struct DeviceBuffer {
    void* p = nullptr;
    std::size_t bytes = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t b) : bytes(b) {
        if (b) { CUDA_CHECK(cudaMalloc(&p, b)); }
    }
    ~DeviceBuffer() {
        if (p) { cudaFree(p); }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void copy_from_host(const void* h, std::size_t b) {
        CUDA_CHECK(cudaMemcpy(p, h, b, cudaMemcpyHostToDevice));
    }
    void copy_to_host(void* h, std::size_t b) const {
        CUDA_CHECK(cudaMemcpy(h, p, b, cudaMemcpyDeviceToHost));
    }
};

int measure(starlight::QType qtype, int n, int k, std::uint32_t seed, bool quad = true) {
    using namespace starlight;
    using namespace starlight::test::quantized_weight;
    using namespace starlight::test::linear;

    ::setenv("STARLIGHT_Q2_QUAD_CODEBOOK", quad ? "1" : "0", 1);
    ::setenv("STARLIGHT_Q2_PAIR_CODEBOOK", "0", 1);
    const bool q2_quad = (qtype == QType::Q2G64_F16S) && quad;
    const char* name = (qtype == QType::Q3G64_F16S)  ? "Q3G64_F16S"
                       : q2_quad                     ? "Q2G64_F16S/quad"
                                                     : "Q2G64_F16S/plain";

    PackedWeight host = (qtype == QType::Q3G64_F16S) ? make_q3g64_f16s_weight(n, k, seed)
                                                    : make_q2g64_f16s_weight(n, k, seed);
    if (q2_quad) {
        host = starlight::test::q2quad::splice_plain_fixture_quad(std::move(host));
    }
    std::vector<std::int32_t> rows(n);
    for (int i = 0; i < n; ++i) { rows[i] = i; }
    std::vector<float> oracle = materialize_rows_fp32(host, rows);

    std::mt19937 gen(seed ^ 0x9e3779b9u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<std::uint16_t> xbf16(k);
    std::vector<float> xoracle(k);
    for (int i = 0; i < k; ++i) {
        const float x = dist(gen);
        xbf16[i]     = f32_to_bf16(x);
        xoracle[i]   = bf16_to_f32(xbf16[i]);
    }

    DeviceBuffer d_w(host.payload.size());
    d_w.copy_from_host(host.payload.data(), host.payload.size());
    const Weight weight = host.device_weight(d_w.p);

    DeviceBuffer d_x(xbf16.size() * 2);
    d_x.copy_from_host(xbf16.data(), d_x.bytes);

    DeviceBuffer d_out(static_cast<std::size_t>(n) * 2);
    std::vector<std::uint16_t> out_bf16(n);

    Tensor input(d_x.p, DType::BF16, {k, 1});
    Tensor destination(d_out.p, DType::BF16, {n, 1});

    ops::linear(input, weight, destination, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const int iters = 30;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        ops::linear(input, weight, destination, nullptr);
    }
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    const float ms_per = ms / iters;

    d_out.copy_to_host(out_bf16.data(), d_out.bytes);
    std::vector<float> out_fp32(n);
    for (int i = 0; i < n; ++i) { out_fp32[i] = bf16_to_f32(out_bf16[i]); }

    std::vector<double> ref(n, 0.0);
    cpu_linear_gemm_fp64(oracle.data(), xoracle.data(), ref.data(), n, k, 1);

    double dot_qf = 0.0, dot_qq = 0.0, dot_ff = 0.0, maxdiff = 0.0;
    for (int i = 0; i < n; ++i) {
        dot_qf += static_cast<double>(out_fp32[i]) * ref[i];
        dot_qq += static_cast<double>(out_fp32[i]) * out_fp32[i];
        dot_ff += ref[i] * ref[i];
        maxdiff = std::max(maxdiff, std::fabs(static_cast<double>(out_fp32[i]) - ref[i]));
    }
    const double cosine = dot_qf / (std::sqrt(dot_qq) * std::sqrt(dot_ff) + 1e-12);
    const double gflops = (2.0 * static_cast<double>(n) * static_cast<double>(k)) /
                          (ms_per / 1000.0) / 1e9;

    std::printf("%-11s N=%d K=%d: cosine=%.5f max_abs_diff=%.4e  %.4f ms/GEMV(T=1)  %.1f "
                "GEMV-GFLOP/s\n",
                name, n, k, cosine, maxdiff, ms_per, gflops);
    return (cosine < 0.99) ? 1 : 0;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int fail = 0;
    fail += measure(starlight::QType::Q3G64_F16S, 5120, 6144, 167u);
    fail += measure(starlight::QType::Q3G64_F16S, 5120, 17408, 173u);
    fail += measure(starlight::QType::Q2G64_F16S, 5120, 6144, 167u, false);
    fail += measure(starlight::QType::Q2G64_F16S, 5120, 17408, 173u, false);
    fail += measure(starlight::QType::Q2G64_F16S, 5120, 6144, 167u, true);
    fail += measure(starlight::QType::Q2G64_F16S, 5120, 17408, 173u, true);
    std::printf(fail == 0 ? "OK Q3Q2_MEASURE\n" : "FAIL Q3Q2_MEASURE\n");
    return fail ? 1 : 0;
}
