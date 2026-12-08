#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>

#include "ops/kernel/gqa_attention_kv_quant.cuh"

namespace {

using namespace starlight::ops;

__global__ void dequant_test_kernel(const std::int8_t* __restrict__ codes,
                                    const float* __restrict__ scales,
                                    __nv_bfloat16* __restrict__ out,
                                    int n_chunks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_chunks) {
        int4 res = gqa_kv_dequant_i8x8_from(codes + idx * 8, scales[idx]);
        store_vec(out + idx * 8, res);
    }
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

int test_dequant_roundtrip() {
    constexpr int kChunks = 1000;
    std::vector<std::int8_t> h_codes(kChunks * 8);
    std::vector<float> h_scales(kChunks);
    std::vector<__nv_bfloat16> h_expect(kChunks * 8);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> code_d(-127, 127);
    for (int i = 0; i < kChunks; ++i) {
        float s = 0.25f + 0.1f * (i % 7);
        h_scales[i] = s;
        for (int j = 0; j < 8; ++j) {
            std::int8_t c = static_cast<std::int8_t>(code_d(rng));
            h_codes[i * 8 + j] = c;
            h_expect[i * 8 + j] = __float2bfloat16_rn(static_cast<float>(c) * s);
        }
    }

    std::int8_t* d_codes = nullptr;
    float* d_scales = nullptr;
    __nv_bfloat16* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_codes, h_codes.size()));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_expect.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));

    int block = 256;
    int grid = (kChunks + block - 1) / block;
    dequant_test_kernel<<<grid, block>>>(d_codes, d_scales, d_out, kChunks);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_got(h_expect.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out));

    int bad = 0;
    for (std::size_t i = 0; i < h_got.size(); ++i) {
        float got_f = __bfloat162float(h_got[i]);
        float exp_f = __bfloat162float(h_expect[i]);
        if (got_f != exp_f) {
            if (bad < 5) {
                std::printf("[fail] idx=%zu: got=%f exp=%f\n", i, got_f, exp_f);
            }
            bad++;
        }
    }
    if (bad > 0) {
        std::printf("[fail] %d mismatches in dequant roundtrip\n", bad);
        return 1;
    }
    std::printf("[ok] I8 production prologue dequant (gqa_kv_dequant_i8x8_from) matches reference over %d chunks (8000 elements)\n",
                kChunks);
    return 0;
}

int test_scale_bf16_preserved() {
    constexpr int kScales = 32;
    std::vector<std::int8_t> h_codes(kScales * 8);
    std::vector<float> h_scales(kScales);
    std::vector<__nv_bfloat16> h_expect(kScales * 8);

    for (int s = 0; s < kScales; ++s) {
        float f = 0.125f * static_cast<float>(s + 1);
        __half h = __float2half(f);
        float s_val = __half2float(h);
        h_scales[s] = s_val;
        for (int j = 0; j < 8; ++j) {
            h_codes[s * 8 + j] = 3;
            h_expect[s * 8 + j] = __float2bfloat16_rn(3.0f * s_val);
        }
    }

    std::int8_t* d_codes = nullptr;
    float* d_scales = nullptr;
    __nv_bfloat16* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_codes, h_codes.size()));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_expect.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));

    dequant_test_kernel<<<1, kScales>>>(d_codes, d_scales, d_out, kScales);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_got(h_expect.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out));

    for (std::size_t i = 0; i < h_got.size(); ++i) {
        if (__bfloat162float(h_got[i]) != __bfloat162float(h_expect[i])) {
            std::printf("[fail] scale test idx=%zu: got=%f exp=%f\n", i,
                        __bfloat162float(h_got[i]), __bfloat162float(h_expect[i]));
            return 1;
        }
    }
    std::printf("[ok] I8 dequant scale precision preserved on device\n");
    return 0;
}

}

int main() {
    if (test_dequant_roundtrip() != 0) return 1;
    if (test_scale_bf16_preserved() != 0) return 1;
    std::printf("starlight_slice3_i8_dequant_test: all checks passed\n");
    return 0;
}
