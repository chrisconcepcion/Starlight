#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); return 1; } \
    } while (0)

constexpr int kChains = 8;
constexpr int kIters  = 4096;

template <int KIND>
__global__ void probe(int* sink, int seed) {
    std::uint32_t a0 = 0x01020304U * (threadIdx.x + seed), a1 = 0x05060708U + threadIdx.x, a2 = 0x090a0b0cU, a3 = 0x0d0e0f10U + seed;
    std::uint32_t b0 = 0x11121314U + threadIdx.x, b1 = 0x15161718U;
    if constexpr (KIND == 1 || KIND == 2 || KIND == 3) {
        a0 &= 0x3C003C00U; a1 &= 0x3C003C00U; a2 &= 0x3C003C00U; a3 &= 0x3C003C00U; b0 &= 0x3C003C00U; b1 &= 0x3C003C00U;
    }
    int ci[kChains][4];
    float cf[kChains][4];
    std::uint32_t ch[kChains][2];
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { ci[c][i] = 0; cf[c][i] = 0.0f; }
        ch[c][0] = ch[c][1] = 0;
    }
    for (int it = 0; it < kIters; ++it) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            if constexpr (KIND == 0) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+r"(ci[c][0]), "+r"(ci[c][1]), "+r"(ci[c][2]), "+r"(ci[c][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 1) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 2) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                             : "+r"(ch[c][0]), "+r"(ch[c][1])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else if constexpr (KIND == 3) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    int s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
        s ^= ci[c][0] ^ ci[c][3] ^ static_cast<int>(cf[c][0]) ^ static_cast<int>(cf[c][3]) ^ static_cast<int>(ch[c][0]);
    }
    if (s == 0x7fffffff) { sink[threadIdx.x] = s; }
}

template <int KIND>
int run(const char* name, double ops_per_mma, int sms, int* sink) {
    for (const int blocks_per_sm : {1, 2, 4}) {
        for (const int warps : {4, 8}) {
            const int grid = sms * blocks_per_sm;
            probe<KIND><<<grid, warps * 32>>>(sink, 1);
            CK(cudaDeviceSynchronize());
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            probe<KIND><<<grid, warps * 32>>>(sink, 2);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double mmas = static_cast<double>(grid) * warps * kChains * kIters;
            const double tops = mmas * ops_per_mma / (ms * 1e-3) / 1e12;
            std::printf("  %-26s blocks/SM=%d warps/block=%d  %8.2f ms  %7.1f T(FL)OPS  (%.1f MMA/clk/SM @2.45GHz)\n", name, blocks_per_sm, warps, ms, tops,
                        mmas / (ms * 1e-3) / sms / 2.45e9);
            CK(cudaEventDestroy(e0));
            CK(cudaEventDestroy(e1));
        }
    }
    return 0;
}

int main() {
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    int clk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
    std::printf("device %s  SMs %d  clock %.2f GHz\n", p.name, sms, clk / 1e6);
    int* sink = nullptr;
    CK(cudaMalloc(&sink, 4096));
    if (run<0>("s8 m16n8k32 (s32 acc)", 16.0 * 8 * 32 * 2, sms, sink)) { return 1; }
    if (run<1>("f16 m16n8k16 (f32 acc)", 16.0 * 8 * 16 * 2, sms, sink)) { return 1; }
    if (run<2>("f16 m16n8k16 (f16 acc)", 16.0 * 8 * 16 * 2, sms, sink)) { return 1; }
    if (run<3>("bf16 m16n8k16 (f32 acc)", 16.0 * 8 * 16 * 2, sms, sink)) { return 1; }
    if (run<4>("e4m3 m16n8k32 (f32 acc)", 16.0 * 8 * 32 * 2, sms, sink)) { return 1; }
    return 0;
}
