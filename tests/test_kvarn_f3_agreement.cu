#include "core/tensor.h"
#include "starlight/types.h"
#include "ops/kvarn/kvarn_workspace_launch.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace starlight;
using namespace starlight::ops;

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
        return;
    }
    std::cout << "  ok: " << msg << '\n';
}

#define CUDA_CHECK_TEST(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        std::cerr << "CUDA error at line " << __LINE__ << ": " \
                  << cudaGetErrorString(err_) << '\n'; \
        exit(1); \
    } \
} while (0)

}

int main() {
    int dev_count = 0;
    CUDA_CHECK_TEST(cudaGetDeviceCount(&dev_count));
    if (dev_count == 0) {
        std::cout << "No CUDA device available; skipping test.\n";
        return 77;
    }
    CUDA_CHECK_TEST(cudaSetDevice(0));

    std::cout << "=== Running Device-Level F3 Scale Agreement Test ===\n";

    constexpr int kLayers = 1;
    constexpr int kHeads  = 2;
    constexpr int kPages  = 2;
    constexpr int kTileBytes = 972;
    constexpr int kScratchFloats = 1152;
    constexpr std::size_t kTotalBytes = kLayers * kHeads * kPages * kTileBytes;

    std::vector<float> h_src(kScratchFloats, 0.0f);
    for (int i = 0; i < 256; ++i) h_src[0 + i]   = 0.25f + 0.001f * (i % 64);
    for (int i = 0; i < 256; ++i) h_src[256 + i] = -0.50f + 0.002f * (i % 64);
    for (int i = 0; i < 64; ++i)  h_src[512 + i] = 1.00f + 0.010f * i;
    for (int i = 0; i < 256; ++i) h_src[576 + i] = 0.15f + 0.001f * (i % 64);
    for (int i = 0; i < 64; ++i)  h_src[832 + i] = -0.10f + 0.005f * i;
    for (int i = 0; i < 64; ++i)  h_src[1088 + i] = 2.00f + 0.025f * i;

    float* d_src = nullptr;
    CUDA_CHECK_TEST(cudaMalloc(&d_src, kScratchFloats * sizeof(float)));
    CUDA_CHECK_TEST(cudaMemcpy(d_src, h_src.data(), kScratchFloats * sizeof(float),
                               cudaMemcpyHostToDevice));

    std::uint8_t* d_scales = nullptr;
    CUDA_CHECK_TEST(cudaMalloc(&d_scales, kTotalBytes));
    CUDA_CHECK_TEST(cudaMemset(d_scales, 0, kTotalBytes));

    Tensor scales(d_scales, DType::U8, {kLayers, kHeads, kPages, kTileBytes});
    check(scales.dtype == DType::U8, "Scale tensor dtype is DType::U8");
    check(scales.bytes() == kTotalBytes, "Scale tensor bytes = 3888 (2 heads x 2 pages x 972 B)");

    cudaStream_t stream = nullptr;
    CUDA_CHECK_TEST(cudaStreamCreate(&stream));

    kvarn_store_scales_launch(scales, d_src, 0, 0, 0, stream);
    CUDA_CHECK_TEST(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_scales(kTotalBytes, 0);
    CUDA_CHECK_TEST(cudaMemcpy(h_scales.data(), d_scales, kTotalBytes, cudaMemcpyDeviceToHost));

    std::cout << "\n[Check 1: Group 5 (srow_V) byte offset in Head 0 tile]\n";
    bool all_srow_v_nonzero = true;
    for (int i = 0; i < 64; ++i) {
        if (h_scales[896 + i] == 0) {
            all_srow_v_nonzero = false;
            break;
        }
    }
    check(all_srow_v_nonzero,
          "Tile offset [896, 960) holds non-zero srow_V FP8 fields (NOT 0; proves F3 fix)");

    std::cout << "\n[Check 2: Group Exponents at offset 960..972]\n";
    for (int g = 0; g < 6; ++g) {
        const __half exp_half = *reinterpret_cast<const __half*>(&h_scales[960 + 2 * g]);
        const float exp_f = __half2float(exp_half);
        check(std::isfinite(exp_f) && exp_f > 0.0f,
              "Group " + std::to_string(g) + " exponent at 960+" + std::to_string(2 * g) +
              " is valid positive float (" + std::to_string(exp_f) + ")");
    }

    const float exp5 = __half2float(*reinterpret_cast<const __half*>(&h_scales[960 + 10]));
    bool srow_precision_ok = true;
    for (int i = 0; i < 64; ++i) {
        const float deq = __half2float(__nv_cvt_fp8_to_halfraw(h_scales[896 + i], __NV_E4M3)) * exp5;
        const float ref = h_src[1088 + i];
        const float rel_err = fabsf(deq - ref) / ref;
        if (rel_err > 0.10f) {
            srow_precision_ok = false;
            break;
        }
    }
    check(srow_precision_ok, "srow_V fields at 896 decode to original values within E4M3 tolerance");

    std::cout << "\n[Check 3: Absence of Next-Head Memory Corruption (1088 Bug Red Guard)]\n";
    bool head1_unpolluted = true;
    int corrupt_offset = -1;
    for (std::size_t i = kTileBytes; i < kTotalBytes; ++i) {
        if (h_scales[i] != 0) {
            head1_unpolluted = false;
            corrupt_offset = static_cast<int>(i);
            break;
        }
    }
    check(head1_unpolluted,
          head1_unpolluted
              ? "Head 1 tile memory (offset 972..1944) is strictly UNPOLLUTED (0x00)"
              : "CORRUPTION DETECTED: non-zero byte found at offset " + std::to_string(corrupt_offset) +
                " (would redden on 1088 bug)");

    std::cout << "\n[Check 4: Production Load Round-Trip (load_scales_launch)]\n";
    float* d_dst = nullptr;
    CUDA_CHECK_TEST(cudaMalloc(&d_dst, kScratchFloats * sizeof(float)));
    CUDA_CHECK_TEST(cudaMemset(d_dst, 0, kScratchFloats * sizeof(float)));

    kvarn_load_scales_launch(scales, d_dst, 0, 0, 0, stream);
    CUDA_CHECK_TEST(cudaStreamSynchronize(stream));

    std::vector<float> h_dst(kScratchFloats, 0.0f);
    CUDA_CHECK_TEST(cudaMemcpy(h_dst.data(), d_dst, kScratchFloats * sizeof(float),
                               cudaMemcpyDeviceToHost));

    bool load_srow_v_ok = true;
    for (int i = 0; i < 64; ++i) {
        const float ref = h_src[1088 + i];
        const float val = h_dst[1088 + i];
        if (fabsf(val - ref) / ref > 0.10f) {
            load_srow_v_ok = false;
            break;
        }
    }
    check(load_srow_v_ok, "load_scales_launch restores srow_V to scratch offset 1088 within E4M3 tolerance");

    bool dead_slots_clean = true;
    for (int i = 896; i < 1088; ++i) {
        if (h_dst[i] != 0.0f) {
            dead_slots_clean = false;
            break;
        }
    }
    check(dead_slots_clean, "Scratch dead slots [896, 1088) remain 0.0f after load");

    std::cout << "\n[Check 5: Multi-Head and Multi-Page Tile Stride Isolation]\n";
    std::vector<float> h_src_h1(kScratchFloats, 5.0f);
    std::vector<float> h_src_p1(kScratchFloats, 9.0f);
    float* d_src2 = nullptr;
    CUDA_CHECK_TEST(cudaMalloc(&d_src2, kScratchFloats * sizeof(float)));

    CUDA_CHECK_TEST(cudaMemcpy(d_src2, h_src_h1.data(), kScratchFloats * sizeof(float),
                               cudaMemcpyHostToDevice));
    kvarn_store_scales_launch(scales, d_src2, 0, 1, 0, stream);

    CUDA_CHECK_TEST(cudaMemcpy(d_src2, h_src_p1.data(), kScratchFloats * sizeof(float),
                               cudaMemcpyHostToDevice));
    kvarn_store_scales_launch(scales, d_src2, 0, 0, 1, stream);
    CUDA_CHECK_TEST(cudaStreamSynchronize(stream));

    CUDA_CHECK_TEST(cudaMemcpy(h_scales.data(), d_scales, kTotalBytes, cudaMemcpyDeviceToHost));

    const float exp5_check = __half2float(*reinterpret_cast<const __half*>(&h_scales[960 + 10]));
    check(fabsf(exp5_check - exp5) < 1e-4f, "Head 0 tile exponent untouched by subsequent stores");

    const bool h1_srow_v_nonzero = (h_scales[kTileBytes + 896] != 0);
    check(h1_srow_v_nonzero, "Head 1 tile correctly written at stride 972 with srow_V at 972+896");

    const bool p1_srow_v_nonzero = (h_scales[2 * kTileBytes + 896] != 0);
    check(p1_srow_v_nonzero, "Page 1 tile correctly written at stride 1944 with srow_V at 1944+896");

    CUDA_CHECK_TEST(cudaStreamDestroy(stream));
    CUDA_CHECK_TEST(cudaFree(d_src));
    CUDA_CHECK_TEST(cudaFree(d_src2));
    CUDA_CHECK_TEST(cudaFree(d_dst));
    CUDA_CHECK_TEST(cudaFree(d_scales));

    if (failures == 0) {
        std::cout << "\nALL DEVICE-LEVEL F3 SCALE AGREEMENT CHECKS PASSED (100% green)\n";
        return 0;
    }
    std::cerr << "\n" << failures << " check(s) failed\n";
    return 1;
}
