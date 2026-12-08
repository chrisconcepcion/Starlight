#include "core/device.h"
#include "core/tensor.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q3/q3_mma_launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace starlight;
namespace detail = starlight::ops::detail;

constexpr int kIters = 200;

float time_arm(const Tensor& x, const Weight& w, Tensor& out, bool narrow, int iters) {
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    for (int i = 0; i < 20; ++i) {
        if (narrow) { detail::launch_q3_mma_pair_narrow(x, w, out, 0); }
        else { detail::launch_q3_mma_pair_c16(x, w, out, 0); }
    }
    cudaDeviceSynchronize();
    cudaEventRecord(beg);
    for (int i = 0; i < iters; ++i) {
        if (narrow) { detail::launch_q3_mma_pair_narrow(x, w, out, 0); }
        else { detail::launch_q3_mma_pair_c16(x, w, out, 0); }
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, beg, end);
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    return ms / iters * 1e3f;
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    struct Case { int n, k, t; };
    const Case cases[] = {{2048, 5120, 4}, {3072, 5120, 4}, {6144, 5120, 4},
                          {4096, 5120, 4}, {12288, 5120, 4}};
    int go_shapes = 0;
    for (const Case& c : cases) {
        const std::size_t groups = static_cast<std::size_t>(c.n) * c.k / 64;
        std::vector<std::uint8_t> payload(groups * 24 + groups * 2 + 256, 0x5A);
        void* wmem = nullptr;
        if (cudaMalloc(&wmem, payload.size()) != cudaSuccess) { return 1; }
        cudaMemcpy(wmem, payload.data(), payload.size(), cudaMemcpyHostToDevice);
        void* xmem = nullptr;
        const std::size_t x_bytes = static_cast<std::size_t>(c.k) * c.t * 2;
        if (cudaMalloc(&xmem, x_bytes) != cudaSuccess) { return 1; }
        cudaMemset(xmem, 0x3C, x_bytes);
        void* omem = nullptr;
        const std::size_t o_bytes = static_cast<std::size_t>(c.n) * c.t * 2;
        if (cudaMalloc(&omem, o_bytes) != cudaSuccess) { return 1; }

        Weight w{};
        w.qtype = QType::Q3G64_F16S;
        w.layout = QuantLayout::RowSplit;
        w.scale_dtype = DType::FP16;
        w.group_size = 64;
        w.group = 64;
        w.n = c.n;
        w.k = c.k;
        w.padded_shape[0] = c.n;
        w.padded_shape[1] = c.k;
        w.qdata = static_cast<std::uint8_t*>(wmem);
        w.qhigh = nullptr;
        w.scales = static_cast<const void*>(static_cast<std::uint8_t*>(wmem) + groups * 24);
        Tensor x(xmem, DType::BF16, {c.k, c.t});
        Tensor out(omem, DType::BF16, {c.n, c.t});

        const float c16 = time_arm(x, w, out, false, kIters);
        const float c8 = time_arm(x, w, out, true, kIters);
        const float cut = (c16 - c8) / c16 * 100.f;
        if (cut >= 15.f) { ++go_shapes; }
        std::printf("RESULT n=%d k=%d T=%d c16=%.2fus c8=%.2fus cut=%.1f%%\n",
                    c.n, c.k, c.t, c16, c8, cut);
        cudaFree(wmem);
        cudaFree(xmem);
        cudaFree(omem);
    }
    std::printf("GO-GATE (>=15%% cut at >=3 of 5 shapes): %s (%d shapes met)\n",
                go_shapes >= 3 ? "GO" : "NO-GO", go_shapes);
    return 0;
}
