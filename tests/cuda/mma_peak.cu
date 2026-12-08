#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);           \
            std::exit(2);                                                                                           \
        }                                                                                                           \
    } while (0)

constexpr int NACC = 8;

__global__ void k_s8(void* out, int iters) {
    std::uint32_t a0 = 0x01020304u + threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
    int acc[NACC][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(acc[j][0]), "+r"(acc[j][1]), "+r"(acc[j][2]), "+r"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    int s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]; }
    if (s == 0x7fffffff) { static_cast<int*>(out)[0] = s; }
}

__global__ void k_e4m3(void* out, int iters) {
    std::uint32_t a0 = 0x38383838u ^ threadIdx.x, a1 = a0, a2 = a0, a3 = a0, b0 = 0x38383838u, b1 = b0;
    float acc[NACC][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]; }
    if (s == 123.456f) { static_cast<float*>(out)[0] = s; }
}

__global__ void k_f16(void* out, int iters) {
    std::uint32_t a0 = 0x3c003c00u ^ threadIdx.x, a1 = a0, a2 = a0, a3 = a0, b0 = 0x3c003c00u, b1 = b0;
    float acc[NACC][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]; }
    if (s == 123.456f) { static_cast<float*>(out)[0] = s; }
}

__global__ void k_f16h(void* out, int iters) {
    std::uint32_t a0 = 0x3c003c00u ^ threadIdx.x, a1 = a0, a2 = a0, a3 = a0, b0 = 0x3c003c00u, b1 = b0;
    std::uint32_t acc[NACC][2] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                         : "+r"(acc[j][0]), "+r"(acc[j][1])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    std::uint32_t s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s ^= acc[j][0] ^ acc[j][1]; }
    if (s == 0x12345u) { static_cast<float*>(out)[0] = 1.0f; }
}

__global__ void k_bf16(void* out, int iters) {
    std::uint32_t a0 = 0x3f803f80u ^ threadIdx.x, a1 = a0, a2 = a0, a3 = a0, b0 = 0x3f803f80u, b1 = b0;
    float acc[NACC][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]; }
    if (s == 123.456f) { static_cast<float*>(out)[0] = s; }
}

__global__ void k_fp4(void* out, int iters) {
    std::uint32_t a0 = 0x22222222u ^ threadIdx.x, a1 = a0, a2 = a0, a3 = a0, b0 = 0x22222222u, b1 = b0;
    std::uint32_t sa = 0x38383838u, sb = 0x38383838u;
    const std::uint16_t bida = 0, tida = 0, bidb = 0, tidb = 0;
    float acc[NACC][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "h"(bida), "h"(tida), "r"(sb), "h"(bidb), "h"(tidb));
        }
    }
    float s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]; }
    if (s == 123.456f) { static_cast<float*>(out)[0] = s; }
}

int main() {
    int dev = 0, sms = 0, clk_khz = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    std::printf("device %d: %s, %d SMs, clock attr %.0f MHz\n", dev, p.name, sms, clk_khz / 1000.0);
    void* out = nullptr;
    CK(cudaMalloc(&out, 64));
    const int blocks = sms * 4, threads = 256, iters = 40000;
    const double warps = static_cast<double>(blocks) * (threads / 32);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    struct Form { const char* name; void (*kernel)(void*, int); double ops; };
    const Form forms[] = {
        {"s8   m16n8k32 (s32 acc)", k_s8, 16.0 * 8 * 32 * 2},
        {"e4m3 m16n8k32 (f32 acc)", k_e4m3, 16.0 * 8 * 32 * 2},
        {"f16  m16n8k16 (f32 acc)", k_f16, 16.0 * 8 * 16 * 2},
        {"f16  m16n8k16 (f16 acc)", k_f16h, 16.0 * 8 * 16 * 2},
        {"bf16 m16n8k16 (f32 acc)", k_bf16, 16.0 * 8 * 16 * 2},
        {"e2m1 m16n8k64 block-scaled (f32 acc)", k_fp4, 16.0 * 8 * 64 * 2},
    };
    for (const Form& f : forms) {
        f.kernel<<<blocks, threads>>>(out, 200);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        for (int rep = 0; rep < 2; ++rep) {
            CK(cudaEventRecord(e0));
            f.kernel<<<blocks, threads>>>(out, iters);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            CK(cudaGetLastError());
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double total = warps * iters * NACC * f.ops;
            std::printf("  %-40s %8.1f ms  %7.1f TOPS   %6.0f ops/SM/clk at %.0f MHz\n", f.name, ms, total / (ms * 1e-3) / 1e12,
                        total / (ms * 1e-3) / sms / (clk_khz * 1e3), clk_khz / 1000.0);
        }
    }
    (void)cudaFree(out);
    return 0;
}
