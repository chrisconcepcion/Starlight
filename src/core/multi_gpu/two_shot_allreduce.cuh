#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace starlight::multi_gpu {

namespace two_shot_detail {

inline constexpr int kMaxBlocks = 64;
inline constexpr int kThreads = 512;
inline constexpr long long kTimeoutCycles = 6'000'000'000LL;

struct alignas(128) Mailbox {
    unsigned long long peer_buf;
    std::uint32_t buf_epoch;
    std::uint32_t status;
    std::uint32_t pad[28];
    std::uint32_t push_epoch[kMaxBlocks];
    std::uint32_t gather_epoch[kMaxBlocks];
};

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_sys(std::uint32_t* p, std::uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint4 ld_vol(const void* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_vol(void* p, const uint4& v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 add_bf16x8(const uint4& a, const uint4& b) {
    uint4 r;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) { pr[i] = __hadd2(pa[i], pb[i]); }
    return r;
}

__device__ __forceinline__ bool wait_epoch(const std::uint32_t* flag, std::uint32_t epoch) {
    const long long t0 = clock64();
    while (static_cast<std::int32_t>(ld_acquire_sys(flag) - epoch) < 0) {
        if (clock64() - t0 > kTimeoutCycles) { return false; }
    }
    return true;
}

__device__ __forceinline__ void chunk_of(std::size_t base, std::size_t len, int b, int nb, std::size_t& lo, std::size_t& hi) {
    lo = base + len * static_cast<std::size_t>(b) / nb;
    hi = base + len * static_cast<std::size_t>(b + 1) / nb;
}

template <int kUnroll>
__global__ void __launch_bounds__(kThreads) two_shot_kernel(__nv_bfloat16* local, char* my_stage, char* peer_stage, Mailbox* mine, Mailbox* theirs, int rank,
                                                            std::size_t n_vec, std::uint32_t epoch) {
    __shared__ int s_ok;
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    char* loc = reinterpret_cast<char*>(local);

    const std::size_t h = n_vec / 2;
    const std::size_t my_base = rank == 0 ? 0 : h, my_len = rank == 0 ? h : n_vec - h;
    const std::size_t pe_base = rank == 0 ? h : 0, pe_len = rank == 0 ? n_vec - h : h;

    if (b == 0 && tid == 0) {
        asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(&theirs->peer_buf), "l"(reinterpret_cast<unsigned long long>(local)) : "memory");
        __threadfence_system();
        st_release_sys(&theirs->buf_epoch, epoch);
    }

    {
        std::size_t lo, hi;
        chunk_of(pe_base, pe_len, b, nb, lo, hi);
        for (std::size_t i = lo + tid; i < hi; i += static_cast<std::size_t>(kThreads) * kUnroll) {
            uint4 v[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const std::size_t j = i + static_cast<std::size_t>(u) * kThreads;
                if (j < hi) { v[u] = ld_vol(loc + j * 16); }
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const std::size_t j = i + static_cast<std::size_t>(u) * kThreads;
                if (j < hi) { st_vol(peer_stage + (j - pe_base) * 16, v[u]); }
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) { st_release_sys(&theirs->push_epoch[b], epoch); }
    }

    if (tid == 0) {
        s_ok = wait_epoch(&mine->push_epoch[b], epoch) && wait_epoch(&mine->buf_epoch, epoch) ? 1 : 0;
        if (!s_ok) { mine->status = 1; }
    }
    __syncthreads();
    if (!s_ok) { return; }
    {
        char* peer_buf;
        {
            unsigned long long p;
            asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(p) : "l"(&mine->peer_buf) : "memory");
            peer_buf = reinterpret_cast<char*>(p);
        }
        std::size_t lo, hi;
        chunk_of(my_base, my_len, b, nb, lo, hi);
        for (std::size_t i = lo + tid; i < hi; i += static_cast<std::size_t>(kThreads) * kUnroll) {
            uint4 a[kUnroll], c[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const std::size_t j = i + static_cast<std::size_t>(u) * kThreads;
                if (j < hi) {
                    a[u] = ld_vol(loc + j * 16);
                    c[u] = ld_vol(my_stage + (j - my_base) * 16);
                }
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const std::size_t j = i + static_cast<std::size_t>(u) * kThreads;
                if (j < hi) {
                    const uint4 s = add_bf16x8(a[u], c[u]);
                    st_vol(loc + j * 16, s);
                    st_vol(peer_buf + j * 16, s);
                }
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) { st_release_sys(&theirs->gather_epoch[b], epoch); }
    }

    if (tid == 0) {
        s_ok = wait_epoch(&mine->gather_epoch[b], epoch) ? 1 : 0;
        if (!s_ok) { mine->status = 1; }
    }
    __syncthreads();
}

}

class TwoShotAllReduce {
public:
    void init(std::size_t max_elems, int dev0 = 0, int dev1 = 1) {
        dev_[0] = dev0;
        dev_[1] = dev1;
        max_elems_ = max_elems;
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(dev_[r]));
            const int peer = dev_[1 - r];
            const cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { ck(e); }
            (void)cudaGetLastError();
            ck(cudaMalloc(&mb_[r], sizeof(two_shot_detail::Mailbox)));
            ck(cudaMemset(mb_[r], 0, sizeof(two_shot_detail::Mailbox)));
            ck(cudaMalloc(&stage_[r], (max_elems / 2 + 8) * sizeof(__nv_bfloat16)));
            epoch_[r] = 0;
        }
        const char* nb = std::getenv("STARLIGHT_AR2_BLOCKS");
        blocks_ = nb ? std::atoi(nb) : 16;
        if (blocks_ < 1) { blocks_ = 1; }
        if (blocks_ > two_shot_detail::kMaxBlocks) { blocks_ = two_shot_detail::kMaxBlocks; }
    }

    void launch(void* buf0, void* buf1, std::size_t n, cudaStream_t s0, cudaStream_t s1) {
        launch_rank(0, buf0, n, s0);
        launch_rank(1, buf1, n, s1);
    }

    void launch_rank(int rank, void* local, std::size_t n, cudaStream_t stream) {
        if (n % 8 != 0 || n > max_elems_) { std::printf("TwoShotAllReduce: n=%zu (cap %zu, multiple of 8 needed)\n", n, max_elems_); std::exit(2); }
        ck(cudaSetDevice(dev_[rank]));
        const std::uint32_t epoch = ++epoch_[rank];
        two_shot_detail::two_shot_kernel<4><<<blocks_, two_shot_detail::kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(local), stage_[rank], stage_[1 - rank], mb_[rank], mb_[1 - rank], rank, n / 8, epoch);
    }

    int blocks() const { return blocks_; }

    bool timed_out(int rank) {
        ck(cudaSetDevice(dev_[rank]));
        std::uint32_t st = 0;
        ck(cudaMemcpy(&st, &mb_[rank]->status, sizeof(st), cudaMemcpyDeviceToHost));
        return st != 0;
    }

private:
    static void ck(cudaError_t e) {
        if (e != cudaSuccess) { std::printf("TwoShotAllReduce: CUDA error %s\n", cudaGetErrorString(e)); std::exit(2); }
    }
    int dev_[2] = {0, 1};
    two_shot_detail::Mailbox* mb_[2] = {nullptr, nullptr};
    char* stage_[2] = {nullptr, nullptr};
    std::uint32_t epoch_[2] = {0, 0};
    std::size_t max_elems_ = 0;
    int blocks_ = 16;
};

}
