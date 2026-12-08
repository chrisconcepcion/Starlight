#include "core/multi_gpu/multi_gpu_hip_addendum.h"
#include "core/multi_gpu/status_transport.h"
#include "core/multi_gpu/one_shot_allreduce.h"
#include "core/vram_trace.h"
#include "core/device.h"
#include "core/multi_gpu/tp_env.h"

#include <algorithm>
#include <stdexcept>
#include <unistd.h>
#include <string>
#include <cstdlib>

namespace starlight::multi_gpu {
namespace {

constexpr unsigned long long kFlagTimeoutPolls = 1ull << 15;

#if defined(__HIP__)
__device__ __forceinline__ uint4 ld_volatile_uint4(const void* ptr) {
    volatile uint4* p = static_cast<volatile uint4*>(const_cast<void*>(ptr));
    uint4 ret;
    ret.x = p->x;
    ret.y = p->y;
    ret.z = p->z;
    ret.w = p->w;
    return ret;
}

__device__ __forceinline__ void st_volatile_uint4(void* ptr, uint4 val) {
    volatile uint4* p = static_cast<volatile uint4*>(ptr);
    p->x = val.x;
    p->y = val.y;
    p->z = val.z;
    p->w = val.w;
}
#else
__device__ __forceinline__ uint4 ld_volatile_uint4(const void* ptr) {
    uint4 ret;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr)
                 : "memory");
    return ret;
}

__device__ __forceinline__ void st_volatile_uint4(void* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
}
#endif


constexpr int kPfSegs = kMaxL2PrefetchSegments;
struct L2PrefetchPlan {
    const char* ptr[kPfSegs];
    unsigned int end_line[kPfSegs];
    unsigned int total_lines;
    unsigned int pin_residual;
};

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
                                              unsigned long long timeout_polls,
                                              L2PrefetchPlan pf) {
#if !defined(__HIP__)
    if (blockIdx.x != 0) {
        const unsigned int helper_threads = (gridDim.x - 1u) * blockDim.x;
        if (pf.pin_residual != 0u && blockIdx.x == 1u && residual_buf != nullptr) {
            const std::uintptr_t rbase = reinterpret_cast<std::uintptr_t>(residual_buf);
            const std::uintptr_t first = rbase & ~static_cast<std::uintptr_t>(127);
            const int n_lines = static_cast<int>(((rbase - first) + static_cast<std::size_t>(n_elems) * 2u + 127u) / 128u);
            for (int ln = static_cast<int>(threadIdx.x); ln < n_lines; ln += static_cast<int>(blockDim.x)) {
                asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(first + static_cast<std::uintptr_t>(ln) * 128u));
            }
        }
        for (unsigned int line = (blockIdx.x - 1u) * blockDim.x + threadIdx.x; line < pf.total_lines;
             line += helper_threads) {
            int seg = 0;
#pragma unroll
            for (int i = 0; i < kPfSegs - 1; ++i) { seg += (line >= pf.end_line[i]) ? 1 : 0; }
            const unsigned int first = seg == 0 ? 0u : pf.end_line[seg - 1];
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf.ptr[seg] + static_cast<std::size_t>(line - first) * 128u));
        }
        return;
    }
#endif
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x;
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
        st_volatile_uint4(&host_v[i], local_v[i]);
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
    if (s_fail != 0u) {
        return;
    }

    if (res_v != nullptr) {
        for (int i = tid; i < n_vec; i += stride) {
            const uint4 l = local_v[i];
            const uint4 p = ld_volatile_uint4(&peer_v[i]);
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
            const uint4 p = ld_volatile_uint4(&peer_v[i]);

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

bool ar_status_sync_elided() noexcept {
#if defined(__HIP__)
    return false;
#else
    static const bool on = starlight::env_flag("STARLIGHT_AR_ELIDE_STATUS_SYNC", true);
    return on;
#endif
}

bool ar_l2_prefetch_on() noexcept {
#if defined(__HIP__)
    return false;
#else
    static const bool on = starlight::env_flag("STARLIGHT_AR_L2_PREFETCH", true);
    return on;
#endif
}

bool ar_l2_prefetch_pin_residual() noexcept {
    static const bool on = starlight::env_flag("STARLIGHT_AR_L2_PREFETCH_PIN", true);
    return on;
}

std::size_t ar_l2_prefetch_cap_bytes() noexcept {
    static const std::size_t cap = [] {
        const char* e = std::getenv("STARLIGHT_AR_L2_PREFETCH_KB");
        const long kb = (e != nullptr && e[0] != '\0') ? std::atol(e) : kDefaultL2PrefetchKb;
        return static_cast<std::size_t>(kb > 0 ? kb : 0) * 1024u;
    }();
    return cap;
}

int ar_l2_prefetch_helper_blocks() noexcept {
    static const int n = [] {
        const char* e = std::getenv("STARLIGHT_AR_L2_PREFETCH_BLOCKS");
        const long v  = (e != nullptr && e[0] != '\0') ? std::atol(e) : 8L;
        return static_cast<int>(v < 1 ? 1 : (v > 64 ? 64 : v));
    }();
    return n;
}

}

struct OneShotAllReduce::Impl {
    struct Slot {
        __nv_bfloat16* host_buf[2] = {nullptr, nullptr};
        int* flag[2]               = {nullptr, nullptr};
    };

    Slot slots[kNumSlots];
    int* host_epoch[2]         = {nullptr, nullptr};
    int* dev_epoch[2]          = {nullptr, nullptr};
    int* host_status[2]        = {nullptr, nullptr};
    int* dev_status_view[2]    = {nullptr, nullptr};
    int* host_gen[2]           = {nullptr, nullptr};
    int* dev_gen_view[2]       = {nullptr, nullptr};
    std::uint64_t rank_step[2] = {0, 0};
    std::uint64_t rank_gen[2] = {0, 0};
    L2PrefetchSegment pf_seg[2][kPfSegs] = {};
    int pf_count[2]            = {0, 0};
    std::size_t last_pf_bytes[2] = {0, 0};

    Impl() {
        for (int r = 0; r < 2; ++r) {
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

        for (std::size_t s = 0; s < kNumSlots; ++s) {
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                CUDA_CHECK(cudaHostAlloc(&slots[s].host_buf[r],
                                         kMaxElements * sizeof(__nv_bfloat16),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&slots[s].flag[r], sizeof(int),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                *slots[s].flag[r] = 0;
            }
        }

        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            CUDA_CHECK(cudaHostAlloc(&host_status[r], sizeof(int),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            void* status_vp = nullptr;
#if defined(__HIP__)
            CUDA_CHECK(hipHostGetDevicePointer(&status_vp, host_status[r], 0));
#else
            CUDA_CHECK(cudaHostGetDevicePointer(&status_vp, host_status[r], 0));
#endif
            dev_status_view[r] = static_cast<int*>(status_vp);
            *host_status[r] = 0;
        }
    }

    ~Impl() {
        for (int r = 0; r < 2; ++r) {
            if (host_status[r]) { cudaFreeHost(host_status[r]); }
            if (host_epoch[r]) { cudaFreeHost(host_epoch[r]); }
            if (dev_epoch[r]) { cudaFree(dev_epoch[r]); }
        }

        for (std::size_t s = 0; s < kNumSlots; ++s) {
            for (int r = 0; r < 2; ++r) {
                if (slots[s].host_buf[r]) { cudaFreeHost(slots[s].host_buf[r]); }
                if (slots[s].flag[r]) { cudaFreeHost(slots[s].flag[r]); }
            }
        }
    }
};

OneShotAllReduce::OneShotAllReduce() : impl_(std::make_unique<Impl>()) {}
OneShotAllReduce::~OneShotAllReduce() = default;

void OneShotAllReduce::advance_epoch(int rank, int epoch, cudaStream_t stream) {
    (void)stream;
    if (rank != 0 && rank != 1) return;
    *impl_->host_epoch[rank] = epoch;
}

void OneShotAllReduce::reset_step(int rank) {
    (void)rank;
}

bool OneShotAllReduce::last_call_timed_out(int rank) const {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("OneShotAllReduce: only 2 ranks supported (rank must be 0 or 1)");
    }
    return *impl_->host_status[rank] != 0;
}

void OneShotAllReduce::set_l2_prefetch_hint(int rank, const L2PrefetchSegment* segments, int count) {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("OneShotAllReduce: only 2 ranks supported (rank must be 0 or 1)");
    }
    int n = 0;
    for (int i = 0; segments != nullptr && i < count && n < kMaxL2PrefetchSegments; ++i) {
        if (segments[i].ptr != nullptr && segments[i].bytes != 0) { impl_->pf_seg[rank][n++] = segments[i]; }
    }
    impl_->pf_count[rank] = n;
}

void OneShotAllReduce::set_l2_prefetch_hint(int rank, const void* ptr, std::size_t bytes) {
    const L2PrefetchSegment seg{ptr, bytes};
    set_l2_prefetch_hint(rank, &seg, 1);
}

std::size_t OneShotAllReduce::last_l2_prefetch_bytes(int rank) const {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("OneShotAllReduce: only 2 ranks supported (rank must be 0 or 1)");
    }
    return impl_->last_pf_bytes[rank];
}

std::size_t OneShotAllReduce::dispatch_cap() {
    static const std::size_t cap = !starlight::env_flag("STARLIGHT_AR_ONESHOT_WIDE", true)    ? kLegacyMaxElements
                                   : !starlight::env_flag("STARLIGHT_AR_ONESHOT_WIDE24", true) ? kWp12MaxElements
                                                                                         : kMaxElements;
    return cap;
}

void OneShotAllReduce::allreduce_bf16(int rank, void* local_ptr, std::size_t n_elems,
                                      cudaStream_t stream, void* residual_ptr) {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("OneShotAllReduce: only 2 ranks supported (rank must be 0 or 1)");
    }
    if (n_elems > kMaxElements) {
        throw std::invalid_argument("OneShotAllReduce: n_elems exceeds kMaxElements (" + std::to_string(kMaxElements) + ")");
    }
    L2PrefetchSegment hint[kMaxL2PrefetchSegments];
    const int hint_count = impl_->pf_count[rank];
    for (int i = 0; i < hint_count; ++i) { hint[i] = impl_->pf_seg[rank][i]; }
    impl_->pf_count[rank] = 0;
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
    const int peer = 1 - rank;

    const int threads = 1024;
    int blocks = 1;
    L2PrefetchPlan plan{};
    std::size_t plan_bytes = 0;
    if (ar_l2_prefetch_on() && hint_count > 0) {
        std::size_t budget = ar_l2_prefetch_cap_bytes();
        int k              = 0;
        unsigned int lines = 0;
        for (int i = 0; i < hint_count && budget >= 128; ++i) {
            const std::size_t take = std::min(hint[i].bytes, budget) & ~static_cast<std::size_t>(127);
            if (take == 0) { continue; }
            plan.ptr[k]      = static_cast<const char*>(hint[i].ptr);
            lines           += static_cast<unsigned int>(take / 128);
            plan.end_line[k] = lines;
            budget          -= take;
            plan_bytes      += take;
            ++k;
        }
        for (; k < kPfSegs; ++k) {
            plan.ptr[k]      = nullptr;
            plan.end_line[k] = lines;
        }
        plan.total_lines = lines;
        plan.pin_residual = (residual_ptr != nullptr && ar_l2_prefetch_pin_residual()) ? 1u : 0u;
        if (plan_bytes != 0) {
            constexpr std::size_t kBytesPerHelperSweep = std::size_t{1024} * 128;
            blocks += static_cast<int>(std::min<std::size_t>(
                static_cast<std::size_t>(ar_l2_prefetch_helper_blocks()),
                (plan_bytes + kBytesPerHelperSweep - 1) / kBytesPerHelperSweep));
        }
    }
    impl_->last_pf_bytes[rank] = plan_bytes;

    const auto launch_ar = [&]() {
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
            kFlagTimeoutPolls,
            plan);
    };

    if (ar_status_sync_elided()) {
        launch_ar();
        CUDA_CHECK(cudaGetLastError());
        impl_->rank_step[rank]++;
        return;
    }

    constexpr int kArLagRetries = 16;
    const bool mc31h = [](){ static const bool on = getenv("STARLIGHT_MC31") != nullptr; return on; }();
    for (int try_no = 0;; ++try_no) {
        launch_ar();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int pending = *impl_->host_status[rank];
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
        if (mc31h) {
            std::fprintf(stderr, "[AR-RETRY] rank=%d kind=ar gen=%llu slot=%zu try=%d status=%d\n",
                         rank, (unsigned long long)gen, slot_idx, try_no + 1, pending);
            std::fflush(stderr);
        }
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
