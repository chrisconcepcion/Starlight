#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/device.h"
#include "core/dtype.h"
#include "starlight/ops/speculative_round.h"

using namespace starlight;
using namespace starlight::ops;

namespace {

int run_test_case(const char* name, int B, int K,
                  const std::vector<int>& h_anchors,
                  const std::vector<int>& h_drafts,
                  const std::vector<int>& h_base_pos,
                  const std::vector<int>& h_ext) {
    const int T = K + 1;
    DeviceBuffer d_anchors(B * 4);
    DeviceBuffer d_drafts(K * B * 4);
    DeviceBuffer d_base_pos(B * 4);
    DeviceBuffer d_ext(B * 4);
    DeviceBuffer d_vids(T * B * 4);
    DeviceBuffer d_vpos(T * B * 4);

    d_anchors.copy_from_host(h_anchors.data(), B * 4);
    d_drafts.copy_from_host(h_drafts.data(), K * B * 4);
    d_base_pos.copy_from_host(h_base_pos.data(), B * 4);
    d_ext.copy_from_host(h_ext.data(), B * 4);
    d_vids.fill(0);
    d_vpos.fill(0);

    Tensor t_anchors(d_anchors.p, DType::I32, {B});
    Tensor t_drafts(d_drafts.p, DType::I32, {K, B});
    Tensor t_base_pos(d_base_pos.p, DType::I32, {B});
    Tensor t_ext(d_ext.p, DType::I32, {B});
    Tensor t_vids(d_vids.p, DType::I32, {T, B});
    Tensor t_vpos(d_vpos.p, DType::I32, {T, B});

    cudaStream_t s = 0;
    speculative_prepare_verify_inputs(t_anchors, t_drafts, t_base_pos, t_ext, t_vids, t_vpos, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<int> out_vids(T * B), out_vpos(T * B);
    CUDA_CHECK(cudaMemcpy(out_vids.data(), d_vids.p, T * B * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_vpos.data(), d_vpos.p, T * B * 4, cudaMemcpyDeviceToHost));

    int fails = 0;
    for (int b = 0; b < B; ++b) {
        const int ext_b = h_ext[b];
        const int anch_b = h_anchors[b];
        const int base_b = h_base_pos[b];
        for (int j = 0; j < T; ++j) {
            const int actual_vid = out_vids[static_cast<std::size_t>(j + b * T)];
            const int actual_pos = out_vpos[static_cast<std::size_t>(j + b * T)];

            int expected_vid = (j == 0) ? anch_b : (j <= ext_b ? h_drafts[static_cast<std::size_t>((j - 1) + b * K)] : anch_b);
            int expected_pos = base_b + j;

            if (actual_vid != expected_vid) {
                std::fprintf(stderr,
                    "TEST=T0.5 INV=INV-7 round=0 layer=0 lane=%d expected=%d actual=%d [case=%s j=%d vid]\n",
                    b, expected_vid, actual_vid, name, j);
                ++fails;
            }
            if (actual_pos != expected_pos) {
                std::fprintf(stderr,
                    "TEST=T0.5 INV=INV-7 round=0 layer=0 lane=%d expected=%d actual=%d [case=%s j=%d pos]\n",
                    b, expected_pos, actual_pos, name, j);
                ++fails;
            }
        }
    }
    return fails;
}

int run() {
    cudaSetDevice(0);
    int total_fails = 0;

    {
        const int B = 2, K = 3;
        std::vector<int> anchors = {1001, 2001};
        std::vector<int> drafts = {10, 20, 30,  40, 50, 60};
        std::vector<int> base_pos = {50, 80};
        std::vector<int> ext = {3, 3};
        total_fails += run_test_case("normal_full", B, K, anchors, drafts, base_pos, ext);
    }

    {
        const int B = 2, K = 3;
        std::vector<int> anchors = {1001, 2001};
        std::vector<int> drafts = {10, 20, 30,  40, 50, 60};
        std::vector<int> base_pos = {50, 80};
        std::vector<int> ext = {0, 0};
        total_fails += run_test_case("ext0_degenerate", B, K, anchors, drafts, base_pos, ext);
    }

    {
        const int B = 2, K = 3;
        std::vector<int> anchors = {1001, 2001};
        std::vector<int> drafts = {10, 20, 30,  40, 50, 60};
        std::vector<int> base_pos = {50, 80};
        std::vector<int> ext = {1, 2};
        total_fails += run_test_case("partial_padded", B, K, anchors, drafts, base_pos, ext);
    }

    {
        const int B = 1, K = 3;
        std::vector<int> anchors = {3001};
        std::vector<int> drafts = {70, 80, 90};
        std::vector<int> base_pos = {120};
        std::vector<int> ext = {2};
        total_fails += run_test_case("b1_shrink", B, K, anchors, drafts, base_pos, ext);
    }

    if (total_fails == 0) {
        std::printf("PASS: T0.5 prepare_verify_inputs battery clean\n");
        return 0;
    }
    std::printf("FAIL: T0.5 prepare_verify_inputs battery failed (%d violations)\n", total_fails);
    return 1;
}

}

int main() {
    return run();
}
