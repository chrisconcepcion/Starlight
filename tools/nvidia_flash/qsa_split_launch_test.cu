#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

__global__ void oversize_k(float* out) {
    extern __shared__ float sm[];
    sm[threadIdx.x] = 1.f;
    __syncthreads();
    if (threadIdx.x == 0) out[0] = sm[0];
}

int main(int argc, char** argv) {
    int max_ctx = 163840, step = 1021;
    bool falsify = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--step" && i + 1 < argc) step = std::max(1, std::atoi(argv[++i]));
        else if (a == "--falsify") falsify = true;
        else {
            std::fprintf(stderr, "usage: qsa_split_launch_test [--max-ctx N] [--step S] [--falsify]\n");
            return 2;
        }
    }
    constexpr int H = 24, KV = 2, hd = 256, Tmax = 8;
    if (falsify) {
        float* d = nullptr;
        CK(cudaMalloc(&d, 4));
        oversize_k<<<1, 32, 256 * 1024>>>(d);
        const cudaError_t e = cudaGetLastError();
        if (e == cudaSuccess) {
            std::printf("FALSIFY: BLIND -- the oversized launch was ACCEPTED, so this check cannot see a refused launch\n");
            return 0;
        }
        std::printf("FALSIFY: the oversized launch was refused (%s) and the check saw it -> exit 3\n", cudaGetErrorString(e));
        return 3;
    }

    std::mt19937_64 rng(7);
    const std::size_t krows = std::size_t(KV) * max_ctx;
    std::vector<std::uint8_t> hk(krows * 128), hv(krows * 128);
    for (auto& b : hk) b = static_cast<std::uint8_t>(rng());
    for (auto& b : hv) b = static_cast<std::uint8_t>(rng());
    std::vector<__half> hks(krows * 8), hvs(krows * 8);
    std::uniform_real_distribution<float> sc(0.02f, 0.2f);
    for (auto& h : hks) h = __float2half(sc(rng));
    for (auto& h : hvs) h = __float2half(sc(rng));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq(std::size_t(Tmax) * H * hd), hg(std::size_t(Tmax) * H * 2 * hd);
    for (auto& v : hq) v = nd(rng);
    for (auto& v : hg) v = 1.4f * nd(rng);

    void *dk, *dv, *dks, *dvs;
    float *dq, *dg, *dout, *dws;
    CK(cudaMalloc(&dk, hk.size()));
    CK(cudaMalloc(&dv, hv.size()));
    CK(cudaMalloc(&dks, hks.size() * 2));
    CK(cudaMalloc(&dvs, hvs.size() * 2));
    CK(cudaMalloc(&dq, hq.size() * 4));
    CK(cudaMalloc(&dg, hg.size() * 4));
    CK(cudaMalloc(&dout, std::size_t(Tmax) * H * hd * 4));
    const std::size_t ws_bytes = k::qsa_split_ws_bytes(H, hd, max_ctx);
    CK(cudaMalloc(&dws, ws_bytes));
    CK(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

    std::vector<int> pos;
    for (int p = 0; p + 1 <= max_ctx; p += step) pos.push_back(p);
    for (int n = 32; n <= 96 * 768 + 3072 && n <= max_ctx; n += 96 * 32) {
        for (int d = -1; d <= 1; ++d) if (n + d >= 0) pos.push_back(n + d);
    }
    for (int p : {70655, 70656, 70657, 73727, 73728, 126190, max_ctx - 8, max_ctx - 5, max_ctx - 1}) if (p >= 0 && p < max_ctx) pos.push_back(p);
    std::sort(pos.begin(), pos.end());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());

    int launches = 0, nonfinite = 0, max_chunk = 0;
    std::vector<float> ho(std::size_t(Tmax) * H * hd);
    for (const int T : {1, 5, 8}) {
        for (const int p0 : pos) {
            if (p0 + T > max_ctx) continue;
            CK(cudaMemset(dout, 0xff, std::size_t(Tmax) * H * hd * 4));
            k::qsa_attn_split(dq, dg, dk, dv, dks, dvs, k::kKvQ4, dout, dws, T, p0, H, KV, hd, max_ctx, 0, nullptr);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            max_chunk = std::max(max_chunk, k::qsa_split_chunk(p0 + T));
            ++launches;
            if ((launches % 16) == 0 || p0 >= max_ctx - 16) {
                CK(cudaMemcpy(ho.data(), dout, std::size_t(T) * H * hd * 4, cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < std::size_t(T) * H * hd; ++i) if (!std::isfinite(ho[i])) { ++nonfinite; break; }
            }
        }
    }
    std::printf("qsa_split_launch: %d launches (T = 1, 5, 8; %zu positions up to %d; widest chunk %d keys); non-finite outputs in sampled readbacks: %d\n", launches, pos.size(), max_ctx, max_chunk, nonfinite);
    if (nonfinite) {
        std::printf("FAIL: non-finite output\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
