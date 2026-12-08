#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_pair_ksplit.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;
using PairC16 = detail::Q3MmaR64C16S2W4;
using KSplit = detail::Q3PairKSplitSchedule;

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { return 77; }
    const int rows = 64, k = 5120, cols = 4;
    const std::size_t groups = static_cast<std::size_t>(rows) * k / 64;
    std::vector<std::uint8_t> payload(groups * 24, 0x5A);
    std::vector<std::uint16_t> scale_payload(groups, 0x3C00);
    void *wmem = nullptr, *smem = nullptr, *xmem = nullptr, *omem1 = nullptr, *omem2 = nullptr;
    if (cudaMalloc(&wmem, payload.size()) != cudaSuccess) { return 1; }
    cudaMemcpy(wmem, payload.data(), payload.size(), cudaMemcpyHostToDevice);
    if (cudaMalloc(&smem, scale_payload.size() * 2) != cudaSuccess) { return 1; }
    cudaMemcpy(smem, scale_payload.data(), scale_payload.size() * 2, cudaMemcpyHostToDevice);
    const std::size_t x_bytes = static_cast<std::size_t>(k) * cols * 2;
    if (cudaMalloc(&xmem, x_bytes) != cudaSuccess) { return 1; }
    cudaMemset(xmem, 0x3C, x_bytes);
    if (cudaMalloc(&omem1, static_cast<std::size_t>(rows) * cols * 2) != cudaSuccess) { return 1; }
    if (cudaMalloc(&omem2, static_cast<std::size_t>(rows) * cols * 2) != cudaSuccess) { return 1; }
    cudaMemset(omem1, 0, static_cast<std::size_t>(rows) * cols * 2);
    cudaMemset(omem2, 0, static_cast<std::size_t>(rows) * cols * 2);

    const auto* xp = static_cast<const __nv_bfloat16*>(xmem);
    const auto* codes = static_cast<const std::uint8_t*>(wmem);
    const auto* scales = static_cast<const std::uint16_t*>(smem);
    auto* o1 = static_cast<__nv_bfloat16*>(omem1);
    auto* o2 = static_cast<__nv_bfloat16*>(omem2);

    {
        const dim3 grid(1, 1, 1);
        detail::q3_rowsplit_gemm_mma_kernel<PairC16, false, detail::Q3MmaEpilogue::Store>
            <<<grid, PairC16::kThreads, 0, 0>>>(xp, codes, scales, nullptr, o1, rows, k, cols,
                                                k);
        detail::q3_rowsplit_gemm_pair_ksplit_kernel<KSplit>
            <<<grid, KSplit::kThreads, 0, 0>>>(xp, codes, scales, o2, rows, k, cols, k);
        cudaError_t e = cudaDeviceSynchronize();
        std::printf("sync: %s\n", cudaGetErrorString(e));
        if (e != cudaSuccess) { return 2; }
    }

    std::vector<std::uint16_t> h1(rows * cols), h2(rows * cols);
    cudaMemcpy(h1.data(), omem1, h1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h2.data(), omem2, h2.size() * 2, cudaMemcpyDeviceToHost);
    int mism = 0;
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            const std::size_t i = static_cast<std::size_t>(c) * rows + r;
            if (h1[i] != h2[i]) {
                if (mism < 10) {
                    std::printf("MISMATCH col=%d row=%d c16=%04x ksplit=%04x\n", c, r, h1[i],
                                h2[i]);
                }
                ++mism;
            }
        }
    }
    std::printf("total mismatches: %d / %zu\n", mism, h1.size());
    std::printf("sample c16: %04x %04x %04x | ksplit: %04x %04x %04x\n", h1[0], h1[1], h1[2],
                h2[0], h2[1], h2[2]);
    return 0;
}
