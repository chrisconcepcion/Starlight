#include "core/multi_gpu/tp_group.h"
#include "core/device.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nccl.h>

#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#include <atomic>

using namespace starlight;
using namespace starlight::multi_gpu;

__global__ void one_shot_ar_pinned_vec_kernel(__nv_bfloat16* local_buf,
                                              const __nv_bfloat16* peer_host_buf,
                                              __nv_bfloat16* my_host_buf,
                                              volatile int* my_flag,
                                              volatile const int* peer_flag,
                                              int expected_flag,
                                              int n_elems) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int n_vec = n_elems / 8;

    const uint4* local_v = reinterpret_cast<const uint4*>(local_buf);
    uint4* host_v = reinterpret_cast<uint4*>(my_host_buf);
    const uint4* peer_v = reinterpret_cast<const uint4*>(peer_host_buf);
    uint4* out_v = reinterpret_cast<uint4*>(local_buf);

    for (int i = tid; i < n_vec; i += stride) {
        host_v[i] = local_v[i];
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *my_flag = expected_flag;
        __threadfence_system();
        while (*peer_flag < expected_flag) {
            #if __CUDA_ARCH__ >= 700
            __nanosleep(50);
            #endif
        }
    }
    __syncthreads();

    for (int i = tid; i < n_vec; i += stride) {
        const uint4 l = local_v[i];
        const uint4 p = peer_v[i];

        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&l);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p);

        uint4 r;
        __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            r2[j] = __hadd2(l2[j], p2[j]);
        }
        out_v[i] = r;
    }
}

int main() {
    std::printf("=== Multi-GPU 2-Rank AllReduce Microbench (2x RTX 5060 Ti) ===\n\n");

    TpGroupOptions o;
    o.devices = {0, 1};
    TpGroup group(std::move(o));

    const std::size_t n_elems_10k = 5120;
    const std::size_t n_elems_40k = 20480;

    const std::size_t cap = 16ULL * 1024 * 1024;
    DeviceArena& a0 = group.make_arena(0, cap);
    DeviceArena& a1 = group.make_arena(1, cap);

    cudaStream_t s0 = group.stream(0);
    cudaStream_t s1 = group.stream(1);

    std::printf("--- Test 1: Standard Eager NCCL AllReduce ---\n");
    for (std::size_t n : {n_elems_10k, n_elems_40k}) {
        void* p0 = a0.alloc_bytes(n * 2, 256).data;
        void* p1 = a1.alloc_bytes(n * 2, 256).data;
        std::vector<void*> ptrs{p0, p1};

        for (int i = 0; i < 50; ++i) group.allreduce_bf16(ptrs, n);
        group.synchronize_all();

        const int iters = 1000;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            group.allreduce_bf16(ptrs, n);
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        std::printf("Eager NCCL AR %5zu elems (%5.1f KB): %6.2f us/call  (128 ARs = %5.2f ms)\n",
                    n, n * 2.0 / 1024.0, us, us * 128.0 / 1000.0);
    }

    std::printf("\n--- Test 2: Dual-Thread Concurrent NCCL AllReduce (Decode Pattern) ---\n");
    for (std::size_t n : {n_elems_10k, n_elems_40k}) {
        void* p0 = a0.alloc_bytes(n * 2, 256).data;
        void* p1 = a1.alloc_bytes(n * 2, 256).data;

        std::atomic<bool> start{false};
        std::atomic<bool> done0{false}, done1{false};
        const int iters = 1000;

        auto worker = [&](int rank, void* ptr, std::atomic<bool>& done) {
            cudaSetDevice(group.device_of(rank));
            while (!start.load()) {}
            for (int i = 0; i < iters; ++i) {
                group.allreduce_local_bf16(rank, ptr, n);
            }
            cudaStreamSynchronize(group.stream(rank));
            done.store(true);
        };

        group.allreduce_local_bf16(0, p0, n);
        group.allreduce_local_bf16(1, p1, n);
        group.synchronize_all();

        std::thread t_r0(worker, 0, p0, std::ref(done0));
        std::thread t_r1(worker, 1, p1, std::ref(done1));

        auto t0 = std::chrono::steady_clock::now();
        start.store(true);
        t_r0.join();
        t_r1.join();
        auto t1 = std::chrono::steady_clock::now();

        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        std::printf("Dual-Thread NCCL AR %5zu elems (%5.1f KB): %6.2f us/call  (128 ARs = %5.2f ms)\n",
                    n, n * 2.0 / 1024.0, us, us * 128.0 / 1000.0);
    }

    std::printf("\n--- Test 3: CUDA Graph-Captured 128x NCCL AllReduce Sequence ---\n");
    for (std::size_t n : {n_elems_10k, n_elems_40k}) {
        void* p0 = a0.alloc_bytes(n * 2, 256).data;
        void* p1 = a1.alloc_bytes(n * 2, 256).data;

        cudaGraph_t g0, g1;
        cudaGraphExec_t exec0, exec1;

        cudaSetDevice(0);
        cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal);
        for (int l = 0; l < 128; ++l) {
            group.allreduce_local_bf16(0, p0, n);
        }
        cudaStreamEndCapture(s0, &g0);
        cudaGraphInstantiate(&exec0, g0, nullptr, nullptr, 0);

        cudaSetDevice(1);
        cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal);
        for (int l = 0; l < 128; ++l) {
            group.allreduce_local_bf16(1, p1, n);
        }
        cudaStreamEndCapture(s1, &g1);
        cudaGraphInstantiate(&exec1, g1, nullptr, nullptr, 0);

        cudaSetDevice(0); cudaGraphLaunch(exec0, s0);
        cudaSetDevice(1); cudaGraphLaunch(exec1, s1);
        group.synchronize_all();

        const int iters = 200;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            cudaSetDevice(0); cudaGraphLaunch(exec0, s0);
            cudaSetDevice(1); cudaGraphLaunch(exec1, s1);
            group.synchronize_all();
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double us_per_ar = (ms_total * 1000.0) / 128.0;

        std::printf("Graph 128x NCCL AR %5zu elems (%5.1f KB): %6.2f ms total -> %5.2f us/AR\n",
                    n, n * 2.0 / 1024.0, ms_total, us_per_ar);

        cudaGraphExecDestroy(exec0);
        cudaGraphExecDestroy(exec1);
        cudaGraphDestroy(g0);
        cudaGraphDestroy(g1);
    }

    std::printf("\n--- Test 4: Pinned Host Memory Direct One-Shot AllReduce ---\n");
    for (std::size_t n : {n_elems_10k, n_elems_40k}) {
        void* dev_p0 = a0.alloc_bytes(n * 2, 256).data;
        void* dev_p1 = a1.alloc_bytes(n * 2, 256).data;

        __nv_bfloat16 *host_p0 = nullptr, *host_p1 = nullptr;
        int *flag0 = nullptr, *flag1 = nullptr;

        cudaSetDevice(0);
        cudaHostAlloc(&host_p0, n * sizeof(__nv_bfloat16), cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&flag0, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable);
        *flag0 = 0;

        cudaSetDevice(1);
        cudaHostAlloc(&host_p1, n * sizeof(__nv_bfloat16), cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&flag1, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable);
        *flag1 = 0;

        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;

        const int iters = 1000;
        int step = 0;

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            step++;
            cudaSetDevice(0);
            one_shot_ar_pinned_vec_kernel<<<blocks, threads, 0, s0>>>(
                static_cast<__nv_bfloat16*>(dev_p0),
                host_p1, host_p0, flag0, flag1, step, n);

            cudaSetDevice(1);
            one_shot_ar_pinned_vec_kernel<<<blocks, threads, 0, s1>>>(
                static_cast<__nv_bfloat16*>(dev_p1),
                host_p0, host_p1, flag1, flag0, step, n);
        }
        group.synchronize_all();
        auto t1 = std::chrono::steady_clock::now();

        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        std::printf("Pinned One-Shot AR %5zu elems (%5.1f KB): %6.2f us/call  (128 ARs = %5.2f ms)\n",
                    n, n * 2.0 / 1024.0, us, us * 128.0 / 1000.0);

        cudaFreeHost(host_p0);
        cudaFreeHost(host_p1);
        cudaFreeHost(flag0);
        cudaFreeHost(flag1);
    }

    std::printf("\n=== Microbench Completed ===\n");
    return 0;
}
