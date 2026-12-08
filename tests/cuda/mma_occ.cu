#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

template <int NACC, bool SCALE>
__global__ void k_s8(int* out, int iters, int ls0) {
    std::uint32_t a0 = 0x01020304u + threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
    int acc[NACC][4] = {};
    int ls           = ls0 + threadIdx.x;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NACC; ++j) {
            if constexpr (!SCALE) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+r"(acc[j][0]), "+r"(acc[j][1]), "+r"(acc[j][2]), "+r"(acc[j][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
                int c[4];
                const std::uint32_t bj = b0 + static_cast<std::uint32_t>(j) * 0x01010101u;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                             : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bj), "r"(b1), "r"(0));
                acc[j][0] += c[0] * ls;
                acc[j][1] += c[1] * ls;
                acc[j][2] += c[2] * ls;
                acc[j][3] += c[3] * ls;
            }
        }
        a0 += 1;
        ls += 1;
    }
    int s = 0;
#pragma unroll
    for (int j = 0; j < NACC; ++j) { s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3]; }
    if (s == 0x7fffffff) { out[0] = s; }
}

template <int NACC, bool SCALE>
static double run(int sms, int warps_per_sm, int iters, int* d_out) {
    int threads = warps_per_sm >= 8 ? 256 : 32 * warps_per_sm;
    int blocks  = sms * (warps_per_sm >= 8 ? warps_per_sm / 8 : 1);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    k_s8<NACC, SCALE><<<blocks, threads>>>(d_out, 16, 1);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    k_s8<NACC, SCALE><<<blocks, threads>>>(d_out, iters, 1);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double mmas = static_cast<double>(blocks) * (threads / 32) * iters * NACC;
    return mmas * (16.0 * 8 * 32 * 2) / (ms * 1e-3) / 1e12;
}

int main(int argc, char** argv) {
    const bool scale = argc > 1 && std::strcmp(argv[1], "--dep") == 0;
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    int* d_out = nullptr;
    CK(cudaMalloc(&d_out, 16));
    const int wps[] = {4, 8, 16, 24, 32};
    std::printf("s8 m16n8k32, %d SMs, %s : TOPS by warps per SM (rows) and independent MMAs per warp (columns)\n", sms, scale ? "with acc += c * ls after every MMA" : "plain accumulate");
    std::printf("%8s %8s %8s %8s %8s %8s\n", "warps/SM", "ILP 1", "ILP 2", "ILP 4", "ILP 8", "ILP 16");
    for (int w : wps) {
        double r[5];
        if (!scale) {
            r[0] = run<1, false>(sms, w, 40000, d_out);
            r[1] = run<2, false>(sms, w, 20000, d_out);
            r[2] = run<4, false>(sms, w, 10000, d_out);
            r[3] = run<8, false>(sms, w, 5000, d_out);
            r[4] = run<16, false>(sms, w, 2500, d_out);
        } else {
            r[0] = run<1, true>(sms, w, 40000, d_out);
            r[1] = run<2, true>(sms, w, 20000, d_out);
            r[2] = run<4, true>(sms, w, 10000, d_out);
            r[3] = run<8, true>(sms, w, 5000, d_out);
            r[4] = run<16, true>(sms, w, 2500, d_out);
        }
        std::printf("%8d %8.1f %8.1f %8.1f %8.1f %8.1f\n", w, r[0], r[1], r[2], r[3], r[4]);
    }
    return 0;
}
