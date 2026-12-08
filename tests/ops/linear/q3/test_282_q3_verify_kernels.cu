#include "ops/linear/q3/q3_verify_f8mma.cuh"
#include "ops/linear/q4/q4_verify_f8mma.cuh"

using namespace starlight::ops::detail;

namespace a282 {
void copy_lut(unsigned char* host8) { cudaMemcpyFromSymbol(host8, kQ3CodeE4M3, 8); }
void run_stage(const void* x, int k, int t, unsigned char* e0, unsigned char* e1,
               unsigned char* xb) {
    const int tasks = 8 * (k >> 5);
    q4_xf8s_stage_x_kernel<<<(tasks * 32 + 255) / 256, 256>>>(
        static_cast<const __nv_bfloat16*>(x), k, t, e0, e1, xb, nullptr);
}
void run_gemm(const unsigned char* e0, const unsigned char* e1, const unsigned char* xb,
              const unsigned char* codes, const unsigned char* scales,
              void* out_bf16, int out_ld, int rows, int k, int cols, int padded_groups) {
    constexpr int WARPS = 4;
    q3_verify_f8mma_kernel<WARPS><<<(rows + WARPS * 16 - 1) / (WARPS * 16), WARPS * 32>>>(
        e0, e1, xb, codes, scales, static_cast<__nv_bfloat16*>(out_bf16), out_ld, rows, k, cols,
        padded_groups);
}
}
