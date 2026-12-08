#include "ops/linear/q4/q4_verify_f8mma.cuh"

using namespace starlight::ops::detail;

namespace a275 {

void copy_lut(unsigned char* host16) {
    cudaMemcpyFromSymbol(host16, kQ4NibE4M3, 16);
}

void run_stage(const void* x_bf16, int k, int t, unsigned char* e0, unsigned char* e1,
               unsigned char* xb, cudaStream_t s) {
    const int tasks = 8 * (k >> 5);
    q4_xf8s_stage_x_kernel<<<(tasks * 32 + 255) / 256, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), k, t, e0, e1, xb, nullptr);
}

void run_gemm(const unsigned char* e0, const unsigned char* e1, const unsigned char* xb,
              const unsigned char* codes, const unsigned char* scales, void* out_bf16,
              int out_ld, int rows, int k, int cols, int padded_groups, cudaStream_t s) {
    constexpr int WARPS = 4;
    q4_verify_f8mma_kernel<WARPS><<<(rows + WARPS * 16 - 1) / (WARPS * 16), WARPS * 32, 0, s>>>(
        e0, e1, xb, codes, scales, static_cast<__nv_bfloat16*>(out_bf16), out_ld, rows, k, cols,
        padded_groups);
}

int sync(cudaStream_t s) { return static_cast<int>(cudaStreamSynchronize(s)); }

}
