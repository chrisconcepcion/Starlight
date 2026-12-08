#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3,
                                         unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3,
                                       unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#define ITERS 20000
#define WARPS_PER_CTA 8

__global__ void bench_bf16(float* out) {
    unsigned a0 = threadIdx.x + 1, a1 = threadIdx.x + 2, a2 = threadIdx.x + 3, a3 = threadIdx.x + 4;
    unsigned b0 = threadIdx.x + 5, b1 = threadIdx.x + 6;
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int i = 0; i < ITERS; ++i) {
        mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        mma_bf16(c0, c1, c2, c3, a1, a2, a3, a0, b1, b0);
        mma_bf16(c0, c1, c2, c3, a2, a3, a0, a1, b0, b1);
        mma_bf16(c0, c1, c2, c3, a3, a0, a1, a2, b1, b0);
    }
    if (c0 + c1 + c2 + c3 == 12345.0f) out[threadIdx.x] = c0;
}
__global__ void bench_s8(float* out) {
    unsigned a0 = threadIdx.x + 1, a1 = threadIdx.x + 2, a2 = threadIdx.x + 3, a3 = threadIdx.x + 4;
    unsigned b0 = threadIdx.x + 5, b1 = threadIdx.x + 6;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int i = 0; i < ITERS; ++i) {
        mma_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        mma_s8(c0, c1, c2, c3, a1, a2, a3, a0, b1, b0);
        mma_s8(c0, c1, c2, c3, a2, a3, a0, a1, b0, b1);
        mma_s8(c0, c1, c2, c3, a3, a0, a1, a2, b1, b0);
    }
    if (c0 + c1 + c2 + c3 == 12345) out[threadIdx.x] = (float)c0;
}

static float time_bf16(float* out, int ctas) {
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    bench_bf16<<<ctas, WARPS_PER_CTA * 32>>>(out);
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int r = 0; r < 5; ++r) bench_bf16<<<ctas, WARPS_PER_CTA * 32>>>(out);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    return ms / 5.0f;
}
static float time_s8(float* out, int ctas) {
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    bench_s8<<<ctas, WARPS_PER_CTA * 32>>>(out);
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int r = 0; r < 5; ++r) bench_s8<<<ctas, WARPS_PER_CTA * 32>>>(out);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    return ms / 5.0f;
}

int main() {
    int dev; cudaGetDevice(&dev);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    printf("GPU: %s (sm_%d%d), SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);
    float* out; cudaMalloc(&out, 32 * sizeof(float));
    const int ctas = p.multiProcessorCount * 4;
    const double instrs = (double)ITERS * 4 * WARPS_PER_CTA * ctas;
    float ms_bf = time_bf16(out, ctas);
    float ms_i8 = time_s8(out, ctas);
    double macs_bf = instrs * 2048.0 / (ms_bf * 1e-3) / 1e12;
    double macs_i8 = instrs * 4096.0 / (ms_i8 * 1e-3) / 1e12;
    printf("  bf16 m16n8k16: %.3f ms  -> %.2f TMAC/s (%.1f TFLOP/s)\n", ms_bf, macs_bf, macs_bf * 2);
    printf("  int8 m16n8k32: %.3f ms  -> %.2f TMAC/s\n", ms_i8, macs_i8);
    printf("  int8 / bf16 throughput ratio = %.2fx\n", macs_i8 / macs_bf);
    printf("  %s\n", macs_i8 / macs_bf >= 1.6 ? "int8 IS meaningfully faster -> lever viable"
                                              : "int8 NOT ~2x on this GPU -> lever likely dead");
    return 0;
}
