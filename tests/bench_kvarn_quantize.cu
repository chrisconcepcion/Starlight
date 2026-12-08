#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "core/device.h"
#include "ops/kvarn/kvarn_workspace_launch.h"

using namespace starlight;
using namespace starlight::ops;
namespace {
constexpr int kD = 256, kG = 64, kHeads = 2;
constexpr int kIters = 2000;
void fill_f32(float* p, int n, unsigned seed) {
    for (int i = 0; i < n; ++i) p[i] = (seed * 2654435761u + i) % 1000 / 1000.0f * 2.0f - 1.0f;
}
}
int main() {
    cudaSetDevice(0);
    const int ktiles_bytes = kHeads * kD * kG * 2;
    const int kKbytes = kHeads * 8192;
    const int kVbytes = kHeads * 4096;
    DeviceBuffer ktile(ktiles_bytes), vtile(ktiles_bytes);
    DeviceBuffer kdst(kKbytes), vdst(kVbytes);
    DeviceBuffer scales_host(kHeads * 1152 * 4);
    std::vector<__nv_bfloat16> tk(kHeads * kD * kG), tv(kHeads * kD * kG);
    for (int i = 0; i < (int)tk.size(); ++i) tk[i] = __float2bfloat16((i % 977) / 977.0f * 2 - 1);
    for (int i = 0; i < (int)tv.size(); ++i) tv[i] = __float2bfloat16((i % 773) / 773.0f * 2 - 1);
    ktile.copy_from_host(tk.data(), tk.size() * sizeof(__nv_bfloat16));
    vtile.copy_from_host(tv.data(), tv.size() * sizeof(__nv_bfloat16));
    std::vector<float> sc(kHeads * 1152);
    fill_f32(sc.data(), (int)sc.size(), 7);
    scales_host.copy_from_host(sc.data(), sc.size() * sizeof(float));
    auto* kt = static_cast<char*>(ktile.p); auto* vt = static_cast<char*>(vtile.p);
    auto* kd = static_cast<std::uint8_t*>(kdst.p); auto* vd = static_cast<std::uint8_t*>(vdst.p);
    auto* sph = static_cast<float*>(scales_host.p);
    auto quant = [&](cudaStream_t st) {
        for (int h = 0; h < kHeads; ++h) {
            kvarn_quantize_head_k((char*)kt + h*kD*kG*2, (std::uint8_t*)kd + h*8192, sph, sph+256, sph+512, st, 4);
            kvarn_quantize_head_v((char*)vt + h*kD*kG*2, (std::uint8_t*)vd + h*4096, sph+512, sph+832, sph+576, st, 2);
        }
    };
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaStream_t s0; cudaStreamCreate(&s0);
    for (int i = 0; i < 50; ++i) quant(s0);
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < kIters; ++i) quant(s0);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float m0; cudaEventElapsedTime(&m0, a, b); m0 /= kIters;
    printf("[1-stream] quantize = %.3f ms/iter  = %.2f us/page\n", m0, m0*1000);
    for (int ns : {2,4,8}) {
        std::vector<cudaStream_t> ss(ns);
        for (auto& s : ss) cudaStreamCreate(&s);
        for (int i = 0; i < 10; ++i) for (auto& s : ss) quant(s);
        cudaDeviceSynchronize();
        cudaEventRecord(a); for (int i = 0; i < kIters; ++i) for (auto& s : ss) quant(s); cudaEventRecord(b); cudaEventSynchronize(b);
        float mn; cudaEventElapsedTime(&mn, a, b); mn /= kIters;
        printf("[%d-stream] total=%.3f ms  per-work=%.3f ms  -> %.2f x per-work speedup\n", ns, mn, mn/ns, (m0/(mn/ns)));
        for (auto& s : ss) cudaStreamDestroy(s);
    }
    cudaStreamDestroy(s0);
    return 0;
}
