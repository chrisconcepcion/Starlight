#include "ops/kvarn/kvarn_codec.h"
#include "ops/kvarn/kvarn_tile_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

using namespace starlight::ops::kvarn;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

std::vector<float> random_tile(std::mt19937& rng, int n) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

float snr_db(const float* a, const float* b, int n) {
    double sig = 0, noise = 0;
    for (int i = 0; i < n; ++i) {
        sig += double(a[i]) * double(a[i]);
        noise += double(a[i] - b[i]) * double(a[i] - b[i]);
    }
    return 10.0 * std::log10(sig / (noise + 1e-30));
}

double cosine(const float* a, const float* b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(na * nb + 1e-30);
}

void test_k(std::mt19937& rng) {
    const int N = kKvarnTileD * kKvarnTileG;
    std::vector<float> in_f = random_tile(rng, N);
    std::vector<__nv_bfloat16> in_bf(N);
    for (int i = 0; i < N; ++i) {
        in_bf[i] = __float2bfloat16(in_f[i]);
    }

    std::vector<float> in_cpu(N);
    for (int i = 0; i < N; ++i) {
        in_cpu[i] = __bfloat162float(in_bf[i]);
    }
    const KvarnKTile cpu_tile = quantize_k_tile(in_cpu.data(), kKvarnTileD, kKvarnTileG);
    std::vector<float> cpu_deq(N);
    dequantize_k_tile(cpu_tile, cpu_deq.data());

    void* d_in = nullptr;
    std::uint8_t* d_q = nullptr;
    float* d_sc = nullptr;
    float* d_zp = nullptr;
    float* d_sr = nullptr;
    void* d_out = nullptr;
    cudaMalloc(&d_in, N * sizeof(__nv_bfloat16));
    cudaMalloc(&d_q, kKvarnTileD * (kKvarnTileG / 2));
    cudaMalloc(&d_sc, kKvarnTileD * sizeof(float));
    cudaMalloc(&d_zp, kKvarnTileD * sizeof(float));
    cudaMalloc(&d_sr, kKvarnTileG * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(__nv_bfloat16));
    cudaMemcpy(d_in, in_bf.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    std::vector<std::uint8_t> q1(kKvarnTileD * (kKvarnTileG / 2));
    std::vector<float> sc1(kKvarnTileD), zp1(kKvarnTileD), sr1(kKvarnTileG);
    quantize_k_tile_gpu(d_in, d_q, d_sc, d_zp, d_sr, nullptr);
    cudaMemcpy(q1.data(), d_q, q1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sc1.data(), d_sc, sc1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(zp1.data(), d_zp, zp1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sr1.data(), d_sr, sr1.size() * 4, cudaMemcpyDeviceToHost);

    std::vector<std::uint8_t> q2(q1.size());
    std::vector<float> sc2(sc1.size()), zp2(zp1.size()), sr2(sr1.size());
    quantize_k_tile_gpu(d_in, d_q, d_sc, d_zp, d_sr, nullptr);
    cudaMemcpy(q2.data(), d_q, q2.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sc2.data(), d_sc, sc2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(zp2.data(), d_zp, zp2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sr2.data(), d_sr, sr2.size() * 4, cudaMemcpyDeviceToHost);

    check(q1 == q2 && sc1 == sc2 && zp1 == zp2 && sr1 == sr2, "K determinism (bit-identical)");

    int code_diff = 0;
    int max_code_diff = 0;
    for (std::size_t i = 0; i < q1.size(); ++i) {
        const int d0 = std::abs(int(q1[i] & 0x0F) - int(cpu_tile.q_packed[i] & 0x0F));
        const int d1 = std::abs(int((q1[i] >> 4) & 0x0F) - int((cpu_tile.q_packed[i] >> 4) & 0x0F));
        if (d0 || d1) {
            ++code_diff;
            max_code_diff = std::max({max_code_diff, d0, d1});
        }
    }
    const double diff_rate = double(code_diff) / q1.size();
    check(diff_rate < 0.001 && max_code_diff <= 1,
          "K code parity with CPU (last-ulp boundary flips only)");

    dequantize_k_tile_gpu(d_q, d_sc, d_zp, d_sr, d_out, nullptr);
    std::vector<__nv_bfloat16> out_bf(N);
    cudaMemcpy(out_bf.data(), d_out, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    std::vector<float> gpu_deq(N);
    for (int i = 0; i < N; ++i) {
        gpu_deq[i] = __bfloat162float(out_bf[i]);
    }
    const double cos = cosine(cpu_deq.data(), gpu_deq.data(), N);
    check(cos > 0.999, "K dequant cosine vs CPU");

    const float snr_cpu = snr_db(in_cpu.data(), cpu_deq.data(), N);
    const float snr_gpu = snr_db(in_cpu.data(), gpu_deq.data(), N);
    check(std::abs(snr_gpu - snr_cpu) < 0.5f, "K round-trip SNR matches CPU");

    cudaFree(d_in);
    cudaFree(d_q);
    cudaFree(d_sc);
    cudaFree(d_zp);
    cudaFree(d_sr);
    cudaFree(d_out);
}

void test_v(std::mt19937& rng) {
    const int N = kKvarnTileG * kKvarnTileD;
    std::vector<float> in_f = random_tile(rng, N);
    std::vector<__nv_bfloat16> in_bf(N);
    for (int i = 0; i < N; ++i) {
        in_bf[i] = __float2bfloat16(in_f[i]);
    }

    std::vector<float> in_cpu(N);
    for (int i = 0; i < N; ++i) {
        in_cpu[i] = __bfloat162float(in_bf[i]);
    }
    const KvarnVTile cpu_tile = quantize_v_tile(in_cpu.data(), kKvarnTileG, kKvarnTileD);
    std::vector<float> cpu_deq(N);
    dequantize_v_tile(cpu_tile, cpu_deq.data());

    void* d_in = nullptr;
    std::uint8_t* d_q = nullptr;
    float* d_sr = nullptr;
    float* d_zp = nullptr;
    float* d_sc = nullptr;
    void* d_out = nullptr;
    cudaMalloc(&d_in, N * sizeof(__nv_bfloat16));
    cudaMalloc(&d_q, kKvarnTileG * (kKvarnTileD / 4));
    cudaMalloc(&d_sr, kKvarnTileG * sizeof(float));
    cudaMalloc(&d_zp, kKvarnTileG * sizeof(float));
    cudaMalloc(&d_sc, kKvarnTileD * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(__nv_bfloat16));
    cudaMemcpy(d_in, in_bf.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    std::vector<std::uint8_t> q1(kKvarnTileG * (kKvarnTileD / 4));
    std::vector<float> sr1(kKvarnTileG), zp1(kKvarnTileG), sc1(kKvarnTileD);
    quantize_v_tile_gpu(d_in, d_q, d_sr, d_zp, d_sc, nullptr);
    cudaMemcpy(q1.data(), d_q, q1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sr1.data(), d_sr, sr1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(zp1.data(), d_zp, zp1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc1.data(), d_sc, sc1.size() * 4, cudaMemcpyDeviceToHost);

    std::vector<std::uint8_t> q2(q1.size());
    std::vector<float> sr2(sr1.size()), zp2(zp1.size()), sc2(sc1.size());
    quantize_v_tile_gpu(d_in, d_q, d_sr, d_zp, d_sc, nullptr);
    cudaMemcpy(q2.data(), d_q, q2.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sr2.data(), d_sr, sr2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(zp2.data(), d_zp, zp2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc2.data(), d_sc, sc2.size() * 4, cudaMemcpyDeviceToHost);

    check(q1 == q2 && sr1 == sr2 && zp1 == zp2 && sc1 == sc2, "V determinism (bit-identical)");

    int code_diff = 0;
    int max_code_diff = 0;
    for (std::size_t i = 0; i < q1.size(); ++i) {
        for (int shift = 0; shift < 8; shift += 2) {
            const int d = std::abs(int((q1[i] >> shift) & 0x03) -
                                   int((cpu_tile.q_packed[i] >> shift) & 0x03));
            if (d) {
                ++code_diff;
                max_code_diff = std::max(max_code_diff, d);
            }
        }
    }
    const double diff_rate = double(code_diff) / (q1.size() * 4);
    check(diff_rate < 0.001 && max_code_diff <= 1,
          "V code parity with CPU (last-ulp boundary flips only)");

    dequantize_v_tile_gpu(d_q, d_sr, d_zp, d_sc, d_out, nullptr);
    std::vector<__nv_bfloat16> out_bf(N);
    cudaMemcpy(out_bf.data(), d_out, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    std::vector<float> gpu_deq(N);
    for (int i = 0; i < N; ++i) {
        gpu_deq[i] = __bfloat162float(out_bf[i]);
    }
    const double cos = cosine(cpu_deq.data(), gpu_deq.data(), N);
    check(cos > 0.999, "V dequant cosine vs CPU");

    const float snr_cpu = snr_db(in_cpu.data(), cpu_deq.data(), N);
    const float snr_gpu = snr_db(in_cpu.data(), gpu_deq.data(), N);
    check(std::abs(snr_gpu - snr_cpu) < 0.5f, "V round-trip SNR matches CPU");

    cudaFree(d_in);
    cudaFree(d_q);
    cudaFree(d_sr);
    cudaFree(d_zp);
    cudaFree(d_sc);
    cudaFree(d_out);
}

}

void test_width_sweep() {
    const int N  = kKvarnTileG * kKvarnTileD;
    const int KQ = kKvarnTileD * kKvarnTileG;
    const int VQ = kKvarnTileG * kKvarnTileD;

    void* d_in = nullptr;
    std::uint8_t* d_q = nullptr;
    float* d_sa = nullptr;
    float* d_zp = nullptr;
    float* d_sb = nullptr;
    void* d_out = nullptr;
    cudaMalloc(&d_in, N * sizeof(__nv_bfloat16));
    cudaMalloc(&d_q, KQ);
    cudaMalloc(&d_sa, kKvarnTileD * sizeof(float));
    cudaMalloc(&d_zp, std::max(kKvarnTileD, kKvarnTileG) * sizeof(float));
    cudaMalloc(&d_sb, std::max(kKvarnTileD, kKvarnTileG) * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(__nv_bfloat16));

    std::mt19937 rng(777u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int side = 0; side < 2; ++side) {
        const bool is_v = side == 1;
        std::vector<float> in_f(N);
        for (int i = 0; i < N; ++i) { in_f[i] = dist(rng); }
        std::vector<__nv_bfloat16> in_bf(N);
        for (int i = 0; i < N; ++i) { in_bf[i] = __float2bfloat16(in_f[i]); }
        cudaMemcpy(d_in, in_bf.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        for (int bits = 2; bits <= 8; ++bits) {
            if (is_v) {
                quantize_v_tile_gpu(d_in, d_q, d_sa, d_zp, d_sb, nullptr, bits);
            } else {
                quantize_k_tile_gpu(d_in, d_q, d_sa, d_zp, d_sb, nullptr, bits);
            }
            if (is_v) {
                dequantize_v_tile_gpu(d_q, d_sa, d_zp, d_sb, d_out, nullptr, bits);
            } else {
                dequantize_k_tile_gpu(d_q, d_sa, d_zp, d_sb, d_out, nullptr, bits);
            }
            std::vector<__nv_bfloat16> out_bf(N);
            cudaMemcpy(out_bf.data(), d_out, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            std::vector<float> deq(N);
            for (int i = 0; i < N; ++i) { deq[i] = __bfloat162float(out_bf[i]); }
            const double cos = cosine(in_f.data(), deq.data(), N);
            const double kfloor = bits >= 6 ? 0.999 : (bits >= 4 ? 0.995
                                                                 : (bits == 3 ? 0.98 : 0.90));
            const double vfloor = bits >= 6 ? 0.999 : (bits >= 4 ? 0.990
                                                                 : (bits == 3 ? 0.97 : 0.85));
            const double floor_cos = is_v ? vfloor : kfloor;
            check(cos > floor_cos,
                  (std::string(is_v ? "V" : "K") + " round-trip cosine bits=" +
                   std::to_string(bits) + " cos=" + std::to_string(cos))
                      .c_str());

            std::vector<std::uint8_t> q1(KQ);
            cudaMemcpy(q1.data(), d_q,
                       static_cast<size_t>(is_v ? kKvarnTileG * kKvarnTileD * bits / 8
                                                : kKvarnTileD * kKvarnTileG * bits / 8),
                       cudaMemcpyDeviceToHost);
            if (is_v) {
                quantize_v_tile_gpu(d_in, d_q, d_sa, d_zp, d_sb, nullptr, bits);
            } else {
                quantize_k_tile_gpu(d_in, d_q, d_sa, d_zp, d_sb, nullptr, bits);
            }
            std::vector<std::uint8_t> q2(KQ);
            cudaMemcpy(q2.data(), d_q,
                       static_cast<size_t>(is_v ? kKvarnTileG * kKvarnTileD * bits / 8
                                                : kKvarnTileD * kKvarnTileG * bits / 8),
                       cudaMemcpyDeviceToHost);
            check(std::equal(q1.begin(), q1.begin() +
                                 static_cast<long>(is_v ? kKvarnTileG * kKvarnTileD * bits / 8
                                                        : kKvarnTileD * kKvarnTileG * bits / 8),
                                 q2.begin()),
                  (std::string(is_v ? "V" : "K") + " determinism bits=" +
                   std::to_string(bits))
                      .c_str());
        }
    }
    cudaFree(d_in);
    cudaFree(d_q);
    cudaFree(d_sa);
    cudaFree(d_zp);
    cudaFree(d_sb);
    cudaFree(d_out);
}

int main() {
    cudaError_t err = cudaSetDevice(0);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        std::printf("kvarn_tile_cuda: no GPU, skipping\n");
        return 0;
    }
    if (err != cudaSuccess) {
        std::printf("FAIL: cudaSetDevice: %s\n", cudaGetErrorString(err));
        return 1;
    }

    std::mt19937 rng(20260824u);
    for (int trial = 0; trial < 5; ++trial) {
        test_k(rng);
        test_v(rng);
    }
    test_width_sweep();
    if (failures == 0) {
        std::printf("kvarn_tile_cuda: all checks passed\n");
        return 0;
    }
    std::printf("kvarn_tile_cuda: %d failures\n", failures);
    return 1;
}
