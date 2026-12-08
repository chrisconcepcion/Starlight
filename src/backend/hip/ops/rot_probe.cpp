#include "backend/hip/ops/q4_dot4_gemv.h"
#include "core/device.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cstring>
int main() {
    hipStream_t st; STARLIGHT_GPU_CHECK(hipStreamCreate(&st));
    const int k = 5120;
    std::vector<std::uint16_t> hx(k);
    std::mt19937 rng(3);
    std::vector<float> xf(k);
    for (int i = 0; i < k; ++i) {
        xf[i] = 0.01f * (1.0f + (float)(rng() % 97));
        std::uint32_t b; std::memcpy(&b, &xf[i], 4);
        hx[i] = (std::uint16_t)(b >> 16);
    }
    std::uint16_t *dx = nullptr, *dy = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&dx, k * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&dy, k * 2));
    STARLIGHT_GPU_CHECK(hipMemcpy(dx, hx.data(), k * 2, hipMemcpyHostToDevice));
    starlight::hip_backend::ops::hadamard_rotate_bf16_engine(dx, dy, k, 1, st);
    STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
    std::vector<std::uint16_t> hy(k);
    STARLIGHT_GPU_CHECK(hipMemcpy(hy.data(), dy, k * 2, hipMemcpyDeviceToHost));
    auto fwht = [](std::vector<float>& w) {
        for (int b0 = 0; b0 < (int)w.size(); b0 += 128) {
            float* v = w.data() + b0;
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = i; j < i + len; ++j) {
                        float a = v[j], b = v[j + len];
                        v[j] = a + b; v[j + len] = a - b;
                    }
            for (int i = 0; i < 128; ++i) v[i] /= 11.3137085f;
        }
    };
    fwht(xf);
    double serr = 0, sref = 0;
    for (int i = 0; i < k; ++i) {
        float g; std::uint32_t b = (std::uint32_t)hy[i] << 16; std::memcpy(&g, &b, 4);
        serr += (double)(g - xf[i]) * (g - xf[i]);
        sref += (double)xf[i] * xf[i];
    }
    std::printf("rotate kernel vs CPU rel = %.6f\n", std::sqrt(serr / sref));
    return 0;
}
