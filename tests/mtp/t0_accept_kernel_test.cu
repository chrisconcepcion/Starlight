#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/arena.h"
#include "core/device.h"
#include "core/dtype.h"
#include "starlight/ops/sampling.h"
#include "starlight/ops/speculative_round.h"
#include "starlight/ops/mtp_round.h"

using namespace starlight;
using namespace starlight::ops;

namespace {

int test_accept_case(const char* name, int B, int K, int vocab_size,
                     const std::vector<int>& h_tgt,
                     const std::vector<int>& h_drafts,
                     const std::vector<int>& h_ext,
                     const std::vector<int>& h_anchors,
                     const std::vector<int>& h_lens,
                     const std::vector<int>& expected_acc,
                     const std::vector<int>& expected_lic_counts,
                     const std::vector<std::vector<int>>& expected_lic_tokens) {
    const int T = K + 1;
    WorkspaceArena arena(16ULL * 1024 * 1024);

    DeviceBuffer d_tgt(T * B * 4);
    DeviceBuffer d_drafts(K * B * 4);
    DeviceBuffer d_ext(B * 4);
    DeviceBuffer d_anchors(B * 4);
    DeviceBuffer d_lens(B * 4);
    DeviceBuffer d_lic(T * B * 4);
    DeviceBuffer d_licc(B * 4);
    DeviceBuffer d_acc(B * 4);
    DeviceBuffer d_cfg(B * sizeof(SamplingConfig));

    DeviceBuffer d_logits((std::size_t)vocab_size * T * B * 2);
    d_logits.fill(0);

    d_tgt.copy_from_host(h_tgt.data(), T * B * 4);
    d_drafts.copy_from_host(h_drafts.data(), K * B * 4);
    d_ext.copy_from_host(h_ext.data(), B * 4);
    d_anchors.copy_from_host(h_anchors.data(), B * 4);
    d_lens.copy_from_host(h_lens.data(), B * 4);
    d_lic.fill(0);
    d_licc.fill(0);
    d_acc.fill(0);

    std::vector<SamplingConfig> cfgs(B);
    for (auto& c : cfgs) {
        c.temperature = 0.0f;
    }
    d_cfg.copy_from_host(cfgs.data(), B * sizeof(SamplingConfig));

    Tensor t_tgt(d_tgt.p, DType::I32, {T, B});
    Tensor t_logits(d_logits.p, DType::BF16, {vocab_size, T, B});
    Tensor t_drafts(d_drafts.p, DType::I32, {K, B});
    Tensor t_ext(d_ext.p, DType::I32, {B});
    Tensor t_lens(d_lens.p, DType::I32, {B});
    Tensor t_anchors(d_anchors.p, DType::I32, {B});
    Tensor t_lic(d_lic.p, DType::I32, {T, B});
    Tensor t_licc(d_licc.p, DType::I32, {B});
    Tensor t_acc(d_acc.p, DType::I32, {B});

    cudaStream_t s = 0;
    speculative_accept_greedy_drafts(
        t_tgt, t_logits, t_drafts, t_ext, t_lens, t_anchors,
        t_lic, t_licc, t_acc, vocab_size,
        reinterpret_cast<const SamplingConfig*>(d_cfg.p),
        arena, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<int> out_acc(B), out_licc(B), out_anchors(B), out_lens(B);
    std::vector<int> out_lic(T * B);
    CUDA_CHECK(cudaMemcpy(out_acc.data(), d_acc.p, B * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_licc.data(), d_licc.p, B * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_anchors.data(), d_anchors.p, B * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_lens.data(), d_lens.p, B * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_lic.data(), d_lic.p, T * B * 4, cudaMemcpyDeviceToHost));

    int fails = 0;
    for (int b = 0; b < B; ++b) {
        if (out_acc[b] != expected_acc[b]) {
            std::fprintf(stderr,
                "TEST=T0.4 INV=INV-7 round=0 layer=0 lane=%d expected=%d actual=%d [case=%s acc]\n",
                b, expected_acc[b], out_acc[b], name);
            ++fails;
        }
        if (out_licc[b] != expected_lic_counts[b]) {
            std::fprintf(stderr,
                "TEST=T0.4 INV=INV-7 round=0 layer=0 lane=%d expected=%d actual=%d [case=%s licc]\n",
                b, expected_lic_counts[b], out_licc[b], name);
            ++fails;
        }
        const int L = expected_lic_counts[b];
        for (int i = 0; i < L; ++i) {
            const int actual_tok = out_lic[static_cast<std::size_t>(i + b * T)];
            const int expected_tok = expected_lic_tokens[static_cast<std::size_t>(b)][static_cast<std::size_t>(i)];
            if (actual_tok != expected_tok) {
                std::fprintf(stderr,
                    "TEST=T0.4 INV=INV-7 round=0 layer=0 lane=%d expected=%d actual=%d [case=%s lic_tok_%d]\n",
                    b, expected_tok, actual_tok, name, i);
                ++fails;
            }
        }
    }

    DeviceBuffer d_front(B * 4);
    DeviceBuffer d_remain(B * 4);
    DeviceBuffer d_rope0(B * 4);
    DeviceBuffer d_alignids(T * B * 4);
    DeviceBuffer d_next_ext(B * 4);
    const int S = std::max(1, K - 1);
    DeviceBuffer d_arpos(B * S * 4);
    DeviceBuffer d_arrope(B * S * 4);
    DeviceBuffer d_arvalid(B * S * 4);

    std::vector<int> h_front(B), h_remain(B), h_rope0(B, 0);
    for (int b = 0; b < B; ++b) {
        h_front[b] = h_lens[b] + out_licc[b];
        h_remain[b] = 100 - out_licc[b];
    }
    d_front.copy_from_host(h_front.data(), B * 4);
    d_remain.copy_from_host(h_remain.data(), B * 4);
    d_rope0.copy_from_host(h_rope0.data(), B * 4);

    Tensor t_verify_ids = t_tgt;
    Tensor t_alignids(d_alignids.p, DType::I32, {T, B});
    Tensor t_next_ext(d_next_ext.p, DType::I32, {B});
    Tensor t_arpos(d_arpos.p, DType::I32, {B, S});
    Tensor t_arrope(d_arrope.p, DType::I32, {B, S});
    Tensor t_arvalid(d_arvalid.p, DType::I32, {B, S});

    mtp_prepare_next_round(
        t_verify_ids, t_anchors, t_acc,
        Tensor(d_front.p, DType::I32, {B}),
        Tensor(d_remain.p, DType::I32, {B}),
        t_licc,
        Tensor(d_rope0.p, DType::I32, {B}),
        t_alignids, t_next_ext,
        t_arpos, t_arrope, t_arvalid,
        4096, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<int> out_next_ext(B);
    CUDA_CHECK(cudaMemcpy(out_next_ext.data(), d_next_ext.p, B * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        if (out_next_ext[b] < 0 || out_next_ext[b] > K) {
            std::fprintf(stderr,
                "TEST=T0.4 INV=INV-7 round=0 layer=0 lane=%d expected=[0..%d] actual=%d [case=%s next_ext bounds]\n",
                b, K, out_next_ext[b], name);
            ++fails;
        }
    }

    return fails;
}

int run() {
    cudaSetDevice(0);
    int total_fails = 0;
    const int B = 2, K = 3, vocab_size = 1000;

    {
        std::vector<int> drafts = {10, 20, 30,  40, 50, 60};
        std::vector<int> tgts   = {10, 20, 30, 999,  40, 50, 60, 888};
        std::vector<int> ext    = {3, 3};
        std::vector<int> anchors = {5, 6};
        std::vector<int> lens   = {10, 20};
        std::vector<int> exp_acc = {3, 3};
        std::vector<int> exp_licc = {4, 4};
        std::vector<std::vector<int>> exp_lic_toks = {{10, 20, 30, 999}, {40, 50, 60, 888}};

        total_fails += test_accept_case("all_accept", B, K, vocab_size,
                                        tgts, drafts, ext, anchors, lens,
                                        exp_acc, exp_licc, exp_lic_toks);
    }

    {
        std::vector<int> drafts = {10, 20, 30,  40, 50, 60};
        std::vector<int> tgts   = {100, 200, 300, 400,  500, 600, 700, 800};
        std::vector<int> ext    = {0, 0};
        std::vector<int> anchors = {5, 6};
        std::vector<int> lens   = {10, 20};
        std::vector<int> exp_acc = {0, 0};
        std::vector<int> exp_licc = {1, 1};
        std::vector<std::vector<int>> exp_lic_toks = {{100}, {500}};

        total_fails += test_accept_case("none_accept_ext0", B, K, vocab_size,
                                        tgts, drafts, ext, anchors, lens,
                                        exp_acc, exp_licc, exp_lic_toks);
    }

    {
        std::vector<int> drafts = {10, 20, 30,  40, 50, 60};
        std::vector<int> tgts   = {10, 999, 300, 400,  40, 50, 888, 700};
        std::vector<int> ext    = {3, 3};
        std::vector<int> anchors = {5, 6};
        std::vector<int> lens   = {10, 20};
        std::vector<int> exp_acc = {1, 2};
        std::vector<int> exp_licc = {2, 3};
        std::vector<std::vector<int>> exp_lic_toks = {{10, 999}, {40, 50, 888}};

        total_fails += test_accept_case("partial_accept", B, K, vocab_size,
                                        tgts, drafts, ext, anchors, lens,
                                        exp_acc, exp_licc, exp_lic_toks);
    }

    if (total_fails == 0) {
        std::printf("PASS: T0.4 Accept kernel battery clean\n");
        return 0;
    }
    std::printf("FAIL: T0.4 Accept kernel battery failed (%d violations)\n", total_fails);
    return 1;
}

}

int main() {
    return run();
}
