#include "core/multi_gpu/multi_gpu_hip_addendum.h"
#include "core/multi_gpu/status_transport.h"
#include "core/multi_gpu/one_shot_allreduce.h"
#include "core/vram_trace.h"
#include "core/device.h"

#include <stdexcept>
#include <unistd.h>
#include <string>
#include <cstdlib>
#include <atomic>

namespace starlight::multi_gpu {
namespace {

constexpr unsigned long long kFlagTimeoutPolls = 1ull << 15;

#if defined(__HIP__)
inline unsigned long long ar_poll_bound_world() {
    if (const char* s = std::getenv("STARLIGHT_AR_POLLS")) {
        std::size_t digits = 0;
        while (s[digits] >= '0' && s[digits] <= '9') ++digits;
        if (digits > 0 && digits <= 18 && s[digits] == '\0') {
            const unsigned long long v = std::strtoull(s, nullptr, 10);
            if (v > 0) return v;
        }
    }
    return kFlagTimeoutPolls;
}
#endif

#if defined(__HIP__)
typedef unsigned int nt_u32x4 __attribute__((ext_vector_type(4)));
static_assert(sizeof(uint4) == sizeof(nt_u32x4), "uint4/nontemporal-vector layout drift");
union U4NtPun {
    uint4 u;
    nt_u32x4 v;
};

__device__ __forceinline__ uint4 ld_uncached_uint4(const void* ptr) {
    const nt_u32x4* p = static_cast<const nt_u32x4*>(ptr);
    U4NtPun r;
    r.v = __builtin_nontemporal_load(p);
    return r.u;
}

__device__ __forceinline__ void st_writethrough_uint4(void* ptr, uint4 val) {
    U4NtPun r;
    r.u = val;
    nt_u32x4* p = static_cast<nt_u32x4*>(ptr);
    __builtin_nontemporal_store(r.v, p);
}
#else
__device__ __forceinline__ uint4 ld_uncached_uint4(const void* ptr) {
    uint4 ret;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

__device__ __forceinline__ void st_writethrough_uint4(void* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
}
#endif

__global__ void one_shot_ar_pinned_vec_kernel(__nv_bfloat16* __restrict__ local_buf,
                                              const __nv_bfloat16* __restrict__ peer_host_buf,
                                              __nv_bfloat16* __restrict__ my_host_buf,
                                              volatile int* my_flag,
                                              volatile const int* peer_flag,
                                              volatile int* my_gen,
                                              volatile const int* peer_gen,
                                              __nv_bfloat16* __restrict__ residual_buf,
                                              int n_elems,
                                              int rank,
                                              int step_gen,
                                              bool trace,
                                              unsigned int* status,
                                              unsigned long long timeout_polls) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int n_vec = n_elems / 8;
    const int expected_flag = step_gen;

    __shared__ unsigned int s_fail;
    bool ar_ok = true;
    if (threadIdx.x == 0) { s_fail = 0u; }

    const uint4* __restrict__ local_v = reinterpret_cast<const uint4*>(local_buf);
    uint4* __restrict__ host_v = reinterpret_cast<uint4*>(my_host_buf);
    const uint4* __restrict__ peer_v = reinterpret_cast<const uint4*>(peer_host_buf);
    uint4* __restrict__ out_v = reinterpret_cast<uint4*>(local_buf);
    uint4* __restrict__ res_v = reinterpret_cast<uint4*>(residual_buf);

    for (int i = tid; i < n_vec; i += stride) {
        st_writethrough_uint4(&host_v[i], local_v[i]);
    }
    const int rem_start = n_vec * 8;
    for (int i = rem_start + tid; i < n_elems; i += stride) {
        my_host_buf[i] = local_buf[i];
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *my_gen = step_gen;
        __threadfence_system();
        *my_flag = expected_flag;
        __threadfence_system();
#if defined(__HIP__)
        unsigned long long polls = 0;
        while (*peer_flag < expected_flag) {
            __builtin_amdgcn_s_sleep(1);
            if (++polls > timeout_polls) { starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), 1u); ar_ok = false; break; }
        }
#else
        while (*peer_flag < expected_flag) {
            #if __CUDA_ARCH__ >= 700
            __nanosleep(10);
            #endif
        }
#endif
        const int gen_at_flag = *peer_gen;
        int gen_obs = gen_at_flag;
#if defined(__HIP__)
        polls = 0;
        while (gen_obs < step_gen) {
            __builtin_amdgcn_s_sleep(1);
            gen_obs = *peer_gen;
            if (++polls > timeout_polls) { starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), 1u); ar_ok = false; break; }
        }
#else
        while (gen_obs < step_gen) {
            #if __CUDA_ARCH__ >= 700
            __nanosleep(10);
            #endif
            gen_obs = *peer_gen;
        }
#endif
        if (trace && (step_gen <= 16 || gen_at_flag < step_gen)) {
            printf("[A1TRACE-KAR] rank=%d step=%d expected_gen=%d gen_at_flag=%d gen_final=%d flag_obs=%d verdict=%s\n",
                   rank, step_gen, step_gen, gen_at_flag, gen_obs, (int)*peer_flag,
                   (gen_at_flag >= step_gen ? "ACCEPT" : "REJECT-candidate"));
        }
    }
    if (!ar_ok) { atomicOr(&s_fail, 1u); }
    __syncthreads();
    if (s_fail != 0u) { return; }

    if (res_v != nullptr) {
        for (int i = tid; i < n_vec; i += stride) {
            const uint4 l = local_v[i];
            const uint4 p = ld_uncached_uint4(&peer_v[i]);
            const uint4 x = res_v[i];

            const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&l);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);

            uint4 r;
            uint4 res_out;
            __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
            __nv_bfloat162* rx = reinterpret_cast<__nv_bfloat162*>(&res_out);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 sum = __hadd2(l2[j], p2[j]);
                r2[j] = sum;
                rx[j] = __hadd2(x2[j], sum);
            }
            out_v[i] = r;
            res_v[i] = res_out;
        }
        for (int i = rem_start + tid; i < n_elems; i += stride) {
            float sum = __bfloat162float(local_buf[i]) + __bfloat162float(peer_host_buf[i]);
            local_buf[i] = __float2bfloat16(sum);
            residual_buf[i] = __float2bfloat16(__bfloat162float(residual_buf[i]) + sum);
        }
    } else {
        for (int i = tid; i < n_vec; i += stride) {
            const uint4 l = local_v[i];
            const uint4 p = ld_uncached_uint4(&peer_v[i]);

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
        for (int i = rem_start + tid; i < n_elems; i += stride) {
            float sum = __bfloat162float(local_buf[i]) + __bfloat162float(peer_host_buf[i]);
            local_buf[i] = __float2bfloat16(sum);
        }
    }
}


constexpr int kOneShotMaxWorld = OneShotAllReduce::kMaxWorld;

struct PeerArgs {
    __nv_bfloat16* buf[kOneShotMaxWorld];
    volatile int* flag[kOneShotMaxWorld];
    volatile int* gen[kOneShotMaxWorld];
};

struct ArTestInject {
    int stall_rank = -1;
    int ahead_rank = 1;
    int ahead_k = 0;
    bool stuck_front = false;
    bool active() const { return stall_rank >= 0 || ahead_k > 0 || stuck_front; }
};

const ArTestInject& ar_test_inject() {
    static const ArTestInject inj = [] {
        ArTestInject j;
        if (const char* v = std::getenv("STARLIGHT_AR_TEST_STALL_RANK")) j.stall_rank = std::atoi(v);
        if (const char* v = std::getenv("STARLIGHT_AR_TEST_AHEAD")) j.ahead_k = std::atoi(v);
        if (const char* v = std::getenv("STARLIGHT_AR_TEST_AHEAD_RANK")) j.ahead_rank = std::atoi(v);
        j.stuck_front = std::getenv("STARLIGHT_AR_TEST_STUCK_NCCL") != nullptr;
        return j;
    }();
    return inj;
}

__global__ void ar_test_stream_block_kernel(unsigned long long spin_cycles) {
#if defined(__HIP__)
    const unsigned long long t0 = (unsigned long long)clock64();
    while ((unsigned long long)clock64() - t0 < spin_cycles) {
        __builtin_amdgcn_s_sleep(64);
    }
#endif
}

__device__ __forceinline__ uint4 ar_hadd2_u4(const uint4& a, const uint4& b) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    uint4 r;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        r2[j] = __hadd2(a2[j], b2[j]);
    }
    return r;
}

__device__ __forceinline__ bool ar_wait_peer(volatile const int* peer_flag,
                                             volatile const int* peer_gen,
                                             int expected_flag,
                                             int step_gen,
                                             int& gen_at_flag,
                                             int& gen_final,
                                             unsigned int* status,
                                             ArDiagCell* diag_cell,
                                             unsigned long long timeout_polls) {
#if defined(__HIP__)
    unsigned long long polls = 0;
    while (*peer_flag < expected_flag) {
        __builtin_amdgcn_s_sleep(1);
        if (++polls > timeout_polls) {
            starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), 1u);
            if (diag_cell) { diag_cell->flag = *peer_flag; diag_cell->gen = *peer_gen; }
            return false;
        }
    }
    gen_at_flag = *peer_gen;
    polls = 0;
    while (gen_at_flag < step_gen) {
        __builtin_amdgcn_s_sleep(1);
        gen_at_flag = *peer_gen;
        if (++polls > timeout_polls) {
            starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), 1u);
            if (diag_cell) { diag_cell->flag = *peer_flag; diag_cell->gen = gen_at_flag; }
            gen_final = gen_at_flag;
            return false;
        }
    }
    gen_final = gen_at_flag;
    if (gen_at_flag > step_gen) {
        starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), kArStatusStalePass);
        if (diag_cell) { diag_cell->flag = kArDiagAheadMark; diag_cell->gen = gen_at_flag; }
    }
    return true;
#else
    (void)diag_cell;
    while (*peer_flag < expected_flag) {
        #if __CUDA_ARCH__ >= 700
        __nanosleep(10);
        #endif
    }
    gen_at_flag = *peer_gen;
    while (gen_at_flag < step_gen) {
        #if __CUDA_ARCH__ >= 700
        __nanosleep(10);
        #endif
        gen_at_flag = *peer_gen;
    }
    gen_final = gen_at_flag;
    return true;
#endif
}

__global__ void one_shot_ar_pinned_vec_kernel_world(__nv_bfloat16* __restrict__ local_buf,
                                                    PeerArgs peers,
                                                    __nv_bfloat16* __restrict__ residual_buf,
                                                    int n_elems,
                                                    int rank,
                                                    int world,
                                                    int step_gen,
                                                    bool trace,
                                                    unsigned int* status,
                                                    ArDiagCell* my_diag_row,
                                                    int test_stall_rank,
                                                    unsigned long long timeout_polls) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int n_vec = n_elems / 8;
    if (test_stall_rank >= 0 && rank == test_stall_rank) { return; }
    const int expected_flag = step_gen;

    __shared__ unsigned int s_fail;
    bool ar_ok = true;
    if (threadIdx.x == 0) { s_fail = 0u; }

    const uint4* __restrict__ local_v = reinterpret_cast<const uint4*>(local_buf);
    uint4* __restrict__ out_v = reinterpret_cast<uint4*>(local_buf);
    uint4* __restrict__ res_v = reinterpret_cast<uint4*>(residual_buf);
    const uint4* __restrict__ peer_v[kOneShotMaxWorld];
    for (int p = 0; p < world; ++p) {
        peer_v[p] = reinterpret_cast<const uint4*>(peers.buf[p]);
    }

    __nv_bfloat16* __restrict__ my_host = peers.buf[rank];
    uint4* __restrict__ host_v = reinterpret_cast<uint4*>(my_host);
    for (int i = tid; i < n_vec; i += stride) {
        st_writethrough_uint4(&host_v[i], local_v[i]);
    }
    const int rem_start = n_vec * 8;
    for (int i = rem_start + tid; i < n_elems; i += stride) {
        my_host[i] = local_buf[i];
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *peers.gen[rank] = step_gen;
        __threadfence_system();
        *peers.flag[rank] = expected_flag;
        __threadfence_system();
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            int gen_at_flag = 0;
            int gen_final = 0;
            ar_ok = ar_wait_peer(peers.flag[p], peers.gen[p], expected_flag, step_gen,
                                 gen_at_flag, gen_final, status,
                                 (my_diag_row != nullptr) ? &my_diag_row[p] : nullptr,
                                 timeout_polls) && ar_ok;
            if (trace && (step_gen <= 16 || gen_at_flag < step_gen)) {
                printf("[A1TRACE-KAR-W] rank=%d peer=%d world=%d step=%d expected_gen=%d gen_at_flag=%d gen_final=%d flag_obs=%d verdict=%s\n",
                       rank, p, world, step_gen, step_gen, gen_at_flag, gen_final,
                       (int)*peers.flag[p],
                       (gen_at_flag >= step_gen ? "ACCEPT" : "REJECT-candidate"));
            }
            if (!ar_ok) break;
        }
    }
    if (!ar_ok) { atomicOr(&s_fail, 1u); }
    __syncthreads();
    if (s_fail != 0u) { return; }

    if (res_v != nullptr) {
        for (int i = tid; i < n_vec; i += stride) {
            uint4 acc = (rank == 0) ? local_v[i] : ld_uncached_uint4(&peer_v[0][i]);
            for (int p = 1; p < world; ++p) {
                const uint4 c = (rank == p) ? local_v[i] : ld_uncached_uint4(&peer_v[p][i]);
                acc = ar_hadd2_u4(acc, c);
            }
            const uint4 x = res_v[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);
            uint4 res_out;
            __nv_bfloat162* rx = reinterpret_cast<__nv_bfloat162*>(&res_out);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&acc);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                rx[j] = __hadd2(x2[j], a2[j]);
            }
            out_v[i] = acc;
            res_v[i] = res_out;
        }
        for (int i = rem_start + tid; i < n_elems; i += stride) {
            float sum = 0.0f;
            for (int p = 0; p < world; ++p) {
                const float c = (p == rank) ? __bfloat162float(local_buf[i])
                                            : __bfloat162float(peers.buf[p][i]);
                sum += c;
            }
            local_buf[i] = __float2bfloat16(sum);
            residual_buf[i] = __float2bfloat16(__bfloat162float(residual_buf[i]) + sum);
        }
    } else {
        for (int i = tid; i < n_vec; i += stride) {
            uint4 acc = (rank == 0) ? local_v[i] : ld_uncached_uint4(&peer_v[0][i]);
            for (int p = 1; p < world; ++p) {
                const uint4 c = (rank == p) ? local_v[i] : ld_uncached_uint4(&peer_v[p][i]);
                acc = ar_hadd2_u4(acc, c);
            }
            out_v[i] = acc;
        }
        for (int i = rem_start + tid; i < n_elems; i += stride) {
            float sum = 0.0f;
            for (int p = 0; p < world; ++p) {
                const float c = (p == rank) ? __bfloat162float(local_buf[i])
                                            : __bfloat162float(peers.buf[p][i]);
                sum += c;
            }
            local_buf[i] = __float2bfloat16(sum);
        }
    }
}

}

struct OneShotAllReduce::Impl {
    int world = 2;

    struct Slot {
        __nv_bfloat16* host_buf[OneShotAllReduce::kMaxWorld] = {};
        int* flag[OneShotAllReduce::kMaxWorld]               = {};
    };

    Slot slots[kNumSlots];
    __nv_bfloat16* slot_block[OneShotAllReduce::kMaxWorld] = {};
    int* host_epoch[OneShotAllReduce::kMaxWorld] = {};
    int* dev_epoch[OneShotAllReduce::kMaxWorld]  = {};
    int* host_status[OneShotAllReduce::kMaxWorld]     = {};
    int* dev_status_view[OneShotAllReduce::kMaxWorld] = {};
    int* host_gen[OneShotAllReduce::kMaxWorld] = {};
    int* dev_gen_view[OneShotAllReduce::kMaxWorld] = {};
    std::uint64_t rank_step[OneShotAllReduce::kMaxWorld] = {};
    std::uint64_t rank_gen[OneShotAllReduce::kMaxWorld] = {};
    ArProgress* host_progress[OneShotAllReduce::kMaxWorld] = {};
    ArDiagMatrix* host_diag[OneShotAllReduce::kMaxWorld] = {};
    int* dev_diag_view[OneShotAllReduce::kMaxWorld] = {};
    bool test_ahead_fired = false;
    bool test_front_blocked = false;

    explicit Impl(int w) : world(w) {
        const bool w2_deltas =
            []() { const char* v = getenv("STARLIGHT_L2STALL_W2_DELTAS");
                   return v != nullptr && v[0] == '1'; }();
        const bool block_staging = (world > 2) || (world == 2 && w2_deltas);
        for (int r = 0; r < world; ++r) {
            cudaSetDevice(r);
            CUDA_CHECK(cudaHostAlloc(&host_epoch[r], sizeof(int),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaMalloc(&dev_epoch[r], sizeof(int)));
            starlight::vram_trace_site("ar.epoch", sizeof(int));
            *host_epoch[r] = 0;
            CUDA_CHECK(cudaMemset(dev_epoch[r], 0, sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&host_gen[r], sizeof(int),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            *host_gen[r] = 0;
#if defined(__HIP__)
            void* gen_view_vp = nullptr;
            CUDA_CHECK(hipHostGetDevicePointer(&gen_view_vp, host_gen[r], 0));
            dev_gen_view[r] = static_cast<int*>(gen_view_vp);
#else
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_gen_view[r], host_gen[r], 0));
#endif
        }

        if (block_staging) {
            for (int r = 0; r < world; ++r) {
                constexpr std::size_t kFlagStride = 64;
                constexpr std::size_t kBufBytes   = kMaxElements * sizeof(__nv_bfloat16);
                constexpr std::size_t kRankBlock  = kNumSlots * (kBufBytes + kFlagStride);
                cudaSetDevice(r);
                CUDA_CHECK(cudaHostAlloc(&slot_block[r], kRankBlock,
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                unsigned char* base = reinterpret_cast<unsigned char*>(slot_block[r]);
                for (std::size_t s = 0; s < kNumSlots; ++s) {
                    slots[s].host_buf[r] =
                        reinterpret_cast<__nv_bfloat16*>(base + s * (kBufBytes + kFlagStride));
                    slots[s].flag[r] = reinterpret_cast<int*>(
                        base + s * (kBufBytes + kFlagStride) + kBufBytes);
                    *slots[s].flag[r] = 0;
                }
            }
        } else {
            for (std::size_t s = 0; s < kNumSlots; ++s) {
                for (int r = 0; r < world; ++r) {
                    cudaSetDevice(r);
                    CUDA_CHECK(cudaHostAlloc(&slots[s].host_buf[r],
                                             kMaxElements * sizeof(__nv_bfloat16),
                                             cudaHostAllocMapped | cudaHostAllocPortable));
                    CUDA_CHECK(cudaHostAlloc(&slots[s].flag[r], sizeof(int),
                                             cudaHostAllocMapped | cudaHostAllocPortable));
                    *slots[s].flag[r] = 0;
                }
            }
        }

        for (int r = 0; r < world; ++r) {
            cudaSetDevice(r);
            CUDA_CHECK(cudaHostAlloc(&host_status[r], sizeof(int),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            void* status_vp = nullptr;
            CUDA_CHECK(hipHostGetDevicePointer(&status_vp, host_status[r], 0));
            dev_status_view[r] = static_cast<int*>(status_vp);
            *host_status[r] = 0;
        }

        if (world > 2 || (world == 2 && w2_deltas)) {
            for (int r = 0; r < world; ++r) {
                (void)cudaSetDevice(r);
                CUDA_CHECK(cudaHostAlloc(&host_progress[r], sizeof(ArProgress),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&host_diag[r], sizeof(ArDiagMatrix),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                void* diag_vp = nullptr;
                CUDA_CHECK(hipHostGetDevicePointer(&diag_vp, host_diag[r], 0));
                dev_diag_view[r] = static_cast<int*>(diag_vp);
                host_progress[r]->inflight_since_ns = 0;
                host_progress[r]->inflight_gen = 0;
                host_progress[r]->inflight_slot = -1;
                for (int c = 0; c < kArLivenessMaxWorld; ++c) {
                    host_diag[r]->cell[c].flag = 0;
                    host_diag[r]->cell[c].gen = 0;
                }
            }
        }
    }

    ~Impl() {
        for (int r = 0; r < OneShotAllReduce::kMaxWorld; ++r) {
            if (host_status[r]) { cudaFreeHost(host_status[r]); }
            if (host_epoch[r]) { cudaFreeHost(host_epoch[r]); }
            if (dev_epoch[r]) { cudaFree(dev_epoch[r]); }
            if (host_progress[r]) { (void)cudaFreeHost(host_progress[r]); }
            if (host_diag[r]) { (void)cudaFreeHost(host_diag[r]); }
        }

        const bool block_staging = (slot_block[0] != nullptr);
        for (int r = 0; r < OneShotAllReduce::kMaxWorld; ++r) {
            if (block_staging) {
                if (slot_block[r]) { (void)cudaFreeHost(slot_block[r]); }
                continue;
            }
            for (std::size_t s = 0; s < kNumSlots; ++s) {
                if (slots[s].host_buf[r]) { cudaFreeHost(slots[s].host_buf[r]); }
                if (slots[s].flag[r]) { cudaFreeHost(slots[s].flag[r]); }
            }
        }
    }
};

OneShotAllReduce::OneShotAllReduce() : OneShotAllReduce(2) {}

OneShotAllReduce::OneShotAllReduce(int world) {
    if (world < 2 || world > kMaxWorld) {
        throw std::invalid_argument(
            "OneShotAllReduce: world=" + std::to_string(world) + " outside [2," +
            std::to_string(kMaxWorld) + "] — fixed-wire capability bound (a constant),"
            " not a capacity verdict (kMaxWorld mirrors kR1MaxWorld)");
    }
    impl_ = std::make_unique<Impl>(world);
}
OneShotAllReduce::~OneShotAllReduce() = default;

void OneShotAllReduce::advance_epoch(int rank, int epoch, cudaStream_t stream) {
    (void)stream;
    if (rank < 0 || rank >= impl_->world) return;
    *impl_->host_epoch[rank] = epoch;
}

void OneShotAllReduce::reset_step(int rank) {
    (void)rank;
}

bool OneShotAllReduce::last_call_timed_out(int rank) const {
    if (rank < 0 || rank >= impl_->world) {
        throw std::invalid_argument("OneShotAllReduce: rank=" + std::to_string(rank) +
                                    " outside [0," + std::to_string(impl_->world - 1) + "]");
    }
    return *impl_->host_status[rank] != 0;
}

int OneShotAllReduce::world() const { return impl_->world; }

const ArProgress* OneShotAllReduce::progress(int rank) const {
    if (rank < 0 || rank >= impl_->world) return nullptr;
    return impl_->host_progress[rank];
}

const ArDiagMatrix* OneShotAllReduce::diag(int rank) const {
    if (rank < 0 || rank >= impl_->world) return nullptr;
    return impl_->host_diag[rank];
}

void OneShotAllReduce::dump_wedge_matrix_and_exit(int code, const char* tag, int rank,
                                                  std::uint64_t gen, std::size_t slot_idx) {
    ArWatchdogView v{};
    v.world = impl_->world;
    for (int r = 0; r < impl_->world; ++r) {
        v.progress[r] = impl_->host_progress[r];
        v.diag[r] = impl_->host_diag[r];
        v.heartbeat[r] = nullptr;
    }
    ar_watchdog_dump(stderr, v, rank, tag, ar_now_ns());
    std::fprintf(stderr,
                 "%s observer-context rank=%d gen=%llu slot=%zu — exiting process by design "
                 "(code %d); bank console\n",
                 tag, rank, (unsigned long long)gen, slot_idx, code);
    std::fflush(stderr);
    std::fflush(stdout);
    ::_exit(code);
}

void OneShotAllReduce::allreduce_bf16(int rank, void* local_ptr, std::size_t n_elems,
                                      cudaStream_t stream, void* residual_ptr) {
    if (rank < 0 || rank >= impl_->world) {
        throw std::invalid_argument("OneShotAllReduce: rank=" + std::to_string(rank) +
                                    " outside [0," + std::to_string(impl_->world - 1) + "]");
    }
    if (n_elems > kMaxElements) {
        throw std::invalid_argument("OneShotAllReduce: n_elems exceeds kMaxElements (65536)");
    }
    if (*impl_->host_status[rank] != 0) {
        const int pending = *impl_->host_status[rank];
        *impl_->host_status[rank] = 0;
        std::fprintf(stderr,
            "[AR-FAILOUT] rank=%d pending-status=%d (1=AR timeout) — exiting process by "
            "design; last MC31-H step line (if any) marks the boundary; bank console\n",
            rank, pending);
        std::fflush(stderr); std::fflush(stdout);
        ::_exit(70);
    }

    const std::uint64_t gen  = ++impl_->rank_gen[rank];
    const std::size_t slot_idx = (impl_->rank_step[rank]) % kNumSlots;
    const int expected_flag = static_cast<int>(gen);

    auto& slot = impl_->slots[slot_idx];

    const int threads = 1024;
    const int blocks = 1;

    PeerArgs pa{};
    for (int p = 0; p < impl_->world; ++p) {
        pa.buf[p]  = slot.host_buf[p];
        pa.flag[p] = slot.flag[p];
        pa.gen[p]  = impl_->dev_gen_view[p];
    }

    ArProgress* progress = nullptr;
    std::uint64_t deadline_ns = 0;
    if (impl_->world > 2) {
        const ArTestInject& inj = ar_test_inject();
        const int drill_rank = inj.ahead_rank;
        if (inj.stuck_front && rank == drill_rank && !impl_->test_front_blocked) {
            impl_->test_front_blocked = true;
            std::fprintf(stderr,
                         "[AR-TEST-STUCKFRONT] rank=%d blocking stream front (fake "
                         "collective, ~1<<33 cycles) — AR kernel will queue behind it\n",
                         rank);
            std::fflush(stderr);
            ar_test_stream_block_kernel<<<1, 32, 0, stream>>>(1ull << 33);
        }
        if (inj.ahead_k > 0 && rank == drill_rank && !impl_->test_ahead_fired) {
            impl_->test_ahead_fired = true;
            const std::uint64_t phantom = (impl_->rank_gen[rank] += (std::uint64_t)inj.ahead_k);
            auto& ph_slot = impl_->slots[impl_->rank_step[rank] % kNumSlots];
            *static_cast<volatile int*>(impl_->host_gen[rank]) = static_cast<int>(phantom);
            std::atomic_thread_fence(std::memory_order_release);
            *static_cast<volatile int*>(ph_slot.flag[rank]) = static_cast<int>(phantom);
            std::fprintf(stderr,
                         "[AR-TEST-AHEAD] rank=%d k=%d phantom_stamp=%d slot=%zu — call "
                         "skipped, peers must census or die loud\n",
                         rank, inj.ahead_k, (int)phantom, impl_->rank_step[rank] % kNumSlots);
            std::fflush(stderr);
            return;
        }
        progress = impl_->host_progress[rank];
        deadline_ns = ar_now_ns() + ar_deadline_ns();
        progress->inflight_gen = static_cast<int>(gen);
        progress->inflight_slot = static_cast<int>(slot_idx);
        progress->inflight_since_ns = ar_now_ns();
    }

    constexpr int kArLagRetries = 16;
    const bool mc31h = [](){ static const bool on = getenv("STARLIGHT_MC31") != nullptr; return on; }();
    const bool defer_status = []() {
        const char* v = getenv("STARLIGHT_AR_DEFER_STATUS");
        return v != nullptr && v[0] == '1';
    }();
    for (int try_no = 0;; ++try_no) {
        if (impl_->world == 2) {
            const int peer = 1 - rank;
            one_shot_ar_pinned_vec_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(local_ptr),
                slot.host_buf[peer],
                slot.host_buf[rank],
                slot.flag[rank],
                slot.flag[peer],
                impl_->host_gen[rank],
                impl_->host_gen[peer],
                static_cast<__nv_bfloat16*>(residual_ptr),
                static_cast<int>(n_elems),
                rank,
                static_cast<int>(gen),
                [](){ static const bool on = getenv("STARLIGHT_MB_ARGMAX_TRACE") != nullptr; return on; }(),
                reinterpret_cast<unsigned int*>(impl_->dev_status_view[rank]),
                kFlagTimeoutPolls);
        } else {
            one_shot_ar_pinned_vec_kernel_world<<<blocks, threads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(local_ptr),
                pa,
                static_cast<__nv_bfloat16*>(residual_ptr),
                static_cast<int>(n_elems),
                rank,
                impl_->world,
                static_cast<int>(gen),
                [](){ static const bool on = getenv("STARLIGHT_MB_ARGMAX_TRACE") != nullptr; return on; }(),
                reinterpret_cast<unsigned int*>(impl_->dev_status_view[rank]),
                reinterpret_cast<ArDiagCell*>(impl_->dev_diag_view[rank]),
                ar_test_inject().stall_rank,
#if defined(__HIP__)
                ar_poll_bound_world());
#else
                kFlagTimeoutPolls);
#endif
        }
        if (defer_status) {
            break;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int pending = *impl_->host_status[rank];
        if (impl_->world > 2) {
            if (pending & kArStatusStalePass) {
                int ahead_peer = -1;
                const int ahead_delta = ar_diag_max_ahead_delta(*impl_->host_diag[rank],
                                                                impl_->world, rank,
                                                                static_cast<int>(gen),
                                                                &ahead_peer);
                if (ahead_peer >= 0) {
                    const ArDiagCell& c = impl_->host_diag[rank]->cell[ahead_peer];
                    std::fprintf(stderr,
                                 "[AR-STALEPASS] rank=%d gen=%llu slot=%zu peer=%d "
                                 "gen_at_flag=%d delta=%d\n",
                                 rank, (unsigned long long)gen, slot_idx, ahead_peer, c.gen,
                                 ahead_delta);
                    std::fflush(stderr);
                }
                if (ahead_delta > kDesyncWindow) {
                    dump_wedge_matrix_and_exit(73, "[AR-DESYNC]", rank, gen, slot_idx);
                }
            }
            if (ar_now_ns() > deadline_ns) {
                dump_wedge_matrix_and_exit(71, "[AR-DEADLINE]", rank, gen, slot_idx);
            }
        }
        if (pending == 0) break;
        *impl_->host_status[rank] = 0;
        if (pending & 2) {
            std::fprintf(stderr, "[AR-FAILOUT] rank=%d unexpected parity bit (status=%d) — "
                                 "cross-family aliasing, exiting by design\n", rank, pending);
            std::fflush(stderr); std::fflush(stdout);
            ::_exit(70);
        }
        if (try_no + 1 >= kArLagRetries) {
            std::fprintf(stderr,
                "[AR-FAILOUT] rank=%d gen=%llu slot=%zu after %d retries (status=%d) — "
                "exiting process by design; sustained peer absence is death, not lag\n",
                rank, (unsigned long long)gen, slot_idx, try_no + 1, pending);
            std::fflush(stderr); std::fflush(stdout);
            ::_exit(70);
        }
        if (mc31h || impl_->world > 2) {
            std::fprintf(stderr, "[AR-RETRY] rank=%d kind=ar gen=%llu slot=%zu try=%d status=%d\n",
                         rank, (unsigned long long)gen, slot_idx, try_no + 1, pending);
            std::fflush(stderr);
        }
    }
    if (impl_->world > 2) {
        impl_->host_progress[rank]->inflight_since_ns = 0;
    }
    impl_->rank_step[rank]++;
}

namespace {
__global__ void axpy_bf16_vec_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n_elems) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t n_vec = n_elems / 8;

    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    const uint4* src_v = reinterpret_cast<const uint4*>(src);

    for (std::size_t i = tid; i < n_vec; i += stride) {
        const uint4 d = dst_v[i];
        const uint4 s = src_v[i];
        const auto* d2 = reinterpret_cast<const __nv_bfloat162*>(&d);
        const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(&s);
        uint4 out;
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2[j] = __hadd2(d2[j], s2[j]);
        }
        dst_v[i] = out;
    }
    for (std::size_t i = n_vec * 8 + tid; i < n_elems; i += stride) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}
}

void one_shot_axpy_bf16(void* dst, const void* src, std::size_t n_elems, cudaStream_t stream) {
    if (dst == nullptr || src == nullptr || n_elems == 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>((n_elems + threads * 8 - 1) / (threads * 8));
    axpy_bf16_vec_kernel<<<std::min(blocks, 1024), threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(src),
        n_elems);
}

}
