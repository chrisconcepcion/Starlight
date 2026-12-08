#include "core/multi_gpu/one_shot_allreduce.h"
#include "core/multi_gpu/one_shot_argmax.h"
#include "core/device.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <thread>
#include <atomic>
#include <cmath>
#include <algorithm>

using namespace starlight::multi_gpu;

int test_allreduce() {
    std::printf("=== Testing OneShotAllReduce Numerical Correctness (1000 rounds) ===\n");

    OneShotAllReduce ar;
    const std::size_t n_elems = 20480;

    std::vector<void*> dev_ptrs(2, nullptr);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaMalloc(&dev_ptrs[r], n_elems * sizeof(__nv_bfloat16));
    }

    std::vector<cudaStream_t> streams(2);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaStreamCreate(&streams[r]);
    }

    const int iters = 1000;
    std::atomic<bool> start{false};
    std::atomic<bool> err{false};

    auto worker = [&](int rank) {
        cudaSetDevice(rank);
        std::vector<__nv_bfloat16> host_in(n_elems);
        std::vector<__nv_bfloat16> host_out(n_elems);

        while (!start.load()) {}

        for (int iter = 0; iter < iters; ++iter) {
            float val = static_cast<float>(rank == 0 ? (iter + 1) : (iter + 1) * 2);
            for (std::size_t i = 0; i < n_elems; ++i) {
                host_in[i] = __float2bfloat16(val + static_cast<float>(i % 7));
            }
            cudaMemcpyAsync(dev_ptrs[rank], host_in.data(), n_elems * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, streams[rank]);

            ar.allreduce_bf16(rank, dev_ptrs[rank], n_elems, streams[rank]);

            cudaMemcpyAsync(host_out.data(), dev_ptrs[rank], n_elems * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToHost, streams[rank]);
            cudaStreamSynchronize(streams[rank]);

            float v0 = static_cast<float>(iter + 1);
            float v1 = static_cast<float>((iter + 1) * 2);
            for (std::size_t i = 0; i < n_elems; ++i) {
                __nv_bfloat16 in0 = __float2bfloat16(v0 + static_cast<float>(i % 7));
                __nv_bfloat16 in1 = __float2bfloat16(v1 + static_cast<float>(i % 7));
                float expected = __bfloat162float(__hadd(in0, in1));
                float actual = __bfloat162float(host_out[i]);
                if (std::fabs(actual - expected) > 1e-4f) {
                    std::printf("[ERROR] Rank %d iter %d elem %zu: got %.3f, want %.3f\n",
                                rank, iter, i, actual, expected);
                    err.store(true);
                    return;
                }
            }
        }
    };

    std::thread t0(worker, 0);
    std::thread t1(worker, 1);

    start.store(true);
    t0.join();
    t1.join();

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaFree(dev_ptrs[r]);
        cudaStreamDestroy(streams[r]);
    }

    if (!err.load()) {
        std::printf(">>> SUCCESS: 1000/1000 rounds OneShotAllReduce 100%% bit-exact and correct! <<<\n");
        return 0;
    } else {
        std::printf(">>> OneShotAllReduce FAILED <<<\n");
        return 1;
    }
}

int test_argmax() {
    std::printf("=== Testing OneShotArgmax Multi-Token (T=4) Numerical Correctness (500 rounds) ===\n");

    OneShotArgmax argmax;
    const int n_rows = 20480;
    const int T = 4;

    std::vector<void*> dev_logits(2, nullptr);
    std::vector<void*> dev_out(2, nullptr);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaMalloc(&dev_logits[r], n_rows * T * sizeof(__nv_bfloat16));
        cudaMalloc(&dev_out[r], T * sizeof(int));
    }

    std::vector<cudaStream_t> streams(2);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaStreamCreate(&streams[r]);
    }

    const int iters = 500;
    std::atomic<bool> start{false};
    std::atomic<bool> err{false};

    auto worker = [&](int rank) {
        cudaSetDevice(rank);
        std::vector<__nv_bfloat16> host_logits(n_rows * T, __float2bfloat16(0.0f));
        std::vector<int> host_out(T, 0);

        while (!start.load()) {}

        for (int iter = 0; iter < iters; ++iter) {
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < n_rows; ++i) {
                    host_logits[t * n_rows + i] = __float2bfloat16(-10.0f);
                }
                int winner_rank = (iter + t) % 2;
                int target_local_idx = (iter * 17 + t * 31) % n_rows;
                if (rank == winner_rank) {
                    host_logits[t * n_rows + target_local_idx] = __float2bfloat16(100.0f + static_cast<float>(t));
                } else {
                    host_logits[t * n_rows + target_local_idx] = __float2bfloat16(50.0f);
                }
            }

            cudaMemcpyAsync(dev_logits[rank], host_logits.data(), n_rows * T * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, streams[rank]);

            starlight::Tensor logits_t(dev_logits[rank], starlight::DType::BF16, {n_rows, T});
            starlight::Tensor out_t(dev_out[rank], starlight::DType::I32, {T});

            argmax.allreduce_argmax(rank, logits_t, out_t, nullptr, streams[rank]);

            cudaMemcpyAsync(host_out.data(), dev_out[rank], T * sizeof(int),
                            cudaMemcpyDeviceToHost, streams[rank]);
            cudaStreamSynchronize(streams[rank]);

            for (int t = 0; t < T; ++t) {
                int winner_rank = (iter + t) % 2;
                int target_local_idx = (iter * 17 + t * 31) % n_rows;
                int expected_global_tok = target_local_idx + winner_rank * n_rows;
                if (host_out[t] != expected_global_tok) {
                    std::printf("[ERROR] Argmax Rank %d iter %d t=%d: got tok %d, want %d\n",
                                rank, iter, t, host_out[t], expected_global_tok);
                    err.store(true);
                    return;
                }
            }
        }
    };

    std::thread t0(worker, 0);
    std::thread t1(worker, 1);

    start.store(true);
    t0.join();
    t1.join();

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaFree(dev_logits[r]);
        cudaFree(dev_out[r]);
        cudaStreamDestroy(streams[r]);
    }

    if (!err.load()) {
        std::printf(">>> SUCCESS: 500/500 rounds OneShotArgmax (T=4) 100%% bit-exact and correct! <<<\n");
        return 0;
    } else {
        std::printf(">>> OneShotArgmax FAILED <<<\n");
        return 1;
    }
}

int main() {
    int rc = 0;
    rc |= test_allreduce();
    rc |= test_argmax();
    return rc;
}
