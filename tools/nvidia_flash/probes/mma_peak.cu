#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define ITERS 20000

template <int KIND>
__global__ void k(float* out, int iters) {
    uint32_t a0 = threadIdx.x * 2654435761u, a1 = a0 ^ 0x9e3779b9u, a2 = a0 + 1, a3 = a1 + 3;
    uint32_t b0 = a1 + 5, b1 = a0 + 7;
    float f[8][4];
    int32_t c[8][4];
    uint32_t h[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 4; ++i) { f[j][i] = 0.f; c[j][i] = 0; }
        h[j][0] = 0; h[j][1] = 0;
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (KIND == 0) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(f[j][0]), "+f"(f[j][1]), "+f"(f[j][2]), "+f"(f[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if (KIND == 1) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                             : "+r"(h[j][0]), "+r"(h[j][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if (KIND == 2) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(f[j][0]), "+f"(f[j][1]), "+f"(f[j][2]), "+f"(f[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if (KIND == 3) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if (KIND == 5) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3]) : "r"(a0), "r"(a1), "r"(b0));
            } else if (KIND == 4) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(f[j][0]), "+f"(f[j][1]), "+f"(f[j][2]), "+f"(f[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    float s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { s += f[j][0] + f[j][1] + f[j][2] + f[j][3] + float(c[j][0] + c[j][1] + c[j][2] + c[j][3]) + float(h[j][0] ^ h[j][1]); }
    if (s == 123456.f) out[0] = s;
}

template <int KIND>
double run(const char* name, double flop_per_mma, int sms) {
    float* out;
    cudaMalloc(&out, 4);
    const int bps = getenv("BPS") ? atoi(getenv("BPS")) : 4; const int thr = getenv("THR") ? atoi(getenv("THR")) : 256; const int blocks = sms * bps, threads = thr;
    k<KIND><<<blocks, threads>>>(out, 64);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k<KIND><<<blocks, threads>>>(out, ITERS);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    const double warps = double(blocks) * threads / 32;
    const double flops = warps * ITERS * 8 * flop_per_mma;
    std::printf("%-28s %8.2f ms  %7.1f TFLOPS (TOPS)\n", name, ms, flops / (ms * 1e-3) / 1e12);
    cudaFree(out);
    return flops / (ms * 1e-3) / 1e12;
}

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    int clk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    std::printf("%s  sms=%d  clock=%d MHz\n", p.name, p.multiProcessorCount, clk / 1000);
    run<0>("bf16 -> f32 acc (m16n8k16)", 4096.0, p.multiProcessorCount);
    run<1>("f16 -> f16 acc (m16n8k16)", 4096.0, p.multiProcessorCount);
    run<2>("f16 -> f32 acc (m16n8k16)", 4096.0, p.multiProcessorCount);
    run<3>("s8 -> s32 (m16n8k32)", 8192.0, p.multiProcessorCount);
    run<5>("s8 -> s32 (m16n8k16)", 4096.0, p.multiProcessorCount);
    run<4>("e4m3 -> f32 (m16n8k32)", 8192.0, p.multiProcessorCount);
    return 0;
}
