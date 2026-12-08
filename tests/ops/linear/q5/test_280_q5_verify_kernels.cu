#include "ops/linear/q5/q5_verify_f8mma.cuh"

using namespace starlight::ops::detail;

namespace a280 {
void copy_lut(unsigned char* host32) { cudaMemcpyFromSymbol(host32, kQ5CodeE4M3, 32); }
void run_gemm(const unsigned char* e0, const unsigned char* e1, const unsigned char* xb,
              const unsigned char* codes, const unsigned char* high, const unsigned char* scales,
              void* out_bf16, int out_ld, int rows, int k, int cols, int padded_groups) {
    constexpr int WARPS = 4;
    q5_verify_f8mma_kernel<WARPS><<<(rows + WARPS * 16 - 1) / (WARPS * 16), WARPS * 32>>>(
        e0, e1, xb, codes, high, scales, static_cast<__nv_bfloat16*>(out_bf16), out_ld, rows, k,
        cols, padded_groups);
}
}
