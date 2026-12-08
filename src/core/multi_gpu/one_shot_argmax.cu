#include "core/multi_gpu/argmax_parity_tag.h"
#include "core/multi_gpu/status_transport.h"
#include "core/multi_gpu/multi_gpu_hip_addendum.h"
#include "core/multi_gpu/one_shot_argmax.h"
#include "core/multi_gpu/one_shot_census_merge.h"
#include "core/device.h"
#include <stdexcept>
#include <unistd.h>
#include <cstdio>
#include <cmath>

namespace starlight::multi_gpu {
namespace {

constexpr unsigned long long kFlagTimeoutPolls = 1ull << 15;

struct ArgmaxPayload {
    float val;
    int   tok;
    float sumexp;
    float pad;
};

struct RivalPayload {
    float val;
    int   tok;
};

#if defined(__HIP__)
__device__ __forceinline__ void st_volatile_payload(volatile ArgmaxPayload* ptr, ArgmaxPayload val) {
    ptr->val    = val.val;
    ptr->tok    = val.tok;
    ptr->sumexp = val.sumexp;
    ptr->pad    = val.pad;
}

__device__ __forceinline__ ArgmaxPayload ld_volatile_payload(const volatile ArgmaxPayload* ptr) {
    ArgmaxPayload ret;
    ret.val    = ptr->val;
    ret.tok    = ptr->tok;
    ret.sumexp = ptr->sumexp;
    ret.pad    = ptr->pad;
    return ret;
}

__device__ __forceinline__ void st_volatile_rival(volatile RivalPayload* ptr, RivalPayload val) {
    ptr->val = val.val;
    ptr->tok = val.tok;
}

__device__ __forceinline__ RivalPayload ld_volatile_rival(const volatile RivalPayload* ptr) {
    RivalPayload ret;
    ret.val = ptr->val;
    ret.tok = ptr->tok;
    return ret;
}
#else
__device__ __forceinline__ void st_volatile_payload(volatile ArgmaxPayload* ptr, ArgmaxPayload val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(*reinterpret_cast<const unsigned int*>(&val.val)),
                   "r"(*reinterpret_cast<const unsigned int*>(&val.tok)),
                   "r"(*reinterpret_cast<const unsigned int*>(&val.sumexp)),
                   "r"(*reinterpret_cast<const unsigned int*>(&val.pad))
                 : "memory");
}

__device__ __forceinline__ ArgmaxPayload ld_volatile_payload(const volatile ArgmaxPayload* ptr) {
    ArgmaxPayload ret;
    unsigned int v, t, se, pd;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v), "=r"(t), "=r"(se), "=r"(pd)
                 : "l"(ptr)
                 : "memory");
    ret.val    = *reinterpret_cast<float*>(&v);
    ret.tok    = *reinterpret_cast<int*>(&t);
    ret.sumexp = *reinterpret_cast<float*>(&se);
    ret.pad    = *reinterpret_cast<float*>(&pd);
    return ret;
}

__device__ __forceinline__ void st_volatile_rival(volatile RivalPayload* ptr, RivalPayload val) {
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};"
                 : : "l"(ptr),
                     "r"(*reinterpret_cast<const unsigned int*>(&val.val)),
                     "r"(*reinterpret_cast<const unsigned int*>(&val.tok))
                 : "memory");
}

__device__ __forceinline__ RivalPayload ld_volatile_rival(const volatile RivalPayload* ptr) {
    RivalPayload ret;
    unsigned int v, t;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v), "=r"(t) : "l"(ptr) : "memory");
    ret.val = *reinterpret_cast<float*>(&v);
    ret.tok = *reinterpret_cast<int*>(&t);
    return ret;
}
#endif

__global__ void one_shot_tp_argmax_kernel(const __nv_bfloat16* __restrict__ logits,
                                          int n_rows,
                                          int T,
                                          int rank,
                                          volatile ArgmaxPayload* my_host_payload,
                                          const volatile ArgmaxPayload* peer_host_payload,
                                          volatile int* my_flag,
                                          volatile const int* peer_flag,
                                          int expected_epoch,
                                          const int* __restrict__ draft_vocab_ids,
                                          int* __restrict__ out_token,
                                          bool emit_conf,
                                          volatile float* my_conf,
                                          bool trace,
                                          bool parity,
                                          bool mc31,
                                          std::uint64_t stamp,
                                          std::size_t slot_idx,
                                          unsigned int* status,
                                          unsigned long long timeout_polls) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const __nv_bfloat16* token_logits = logits + static_cast<std::size_t>(t) * n_rows;

    float max_v = -1e30f;
    int max_idx = -1;
    float max2_v = -1e30f;
    float lse_m = -1e30f;
    float lse_s = 0.0f;

    for (int i = tid; i < n_rows; i += blockDim.x) {
        float v = __bfloat162float(token_logits[i]);
        if (v > max_v || (v == max_v && i < max_idx)) {
            if (mc31 && max_v > max2_v) { max2_v = max_v; }
            max_v = v;
            max_idx = i;
        } else if (mc31 && v > max2_v) {
            max2_v = v;
        }
        if (emit_conf) {
            if (v > lse_m) {
                lse_s = lse_s * __expf(lse_m - v) + 1.0f;
                lse_m = v;
            } else {
                lse_s += __expf(v - lse_m);
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        float ov = __shfl_xor_sync(0xffffffff, max_v, mask);
        int oi   = __shfl_xor_sync(0xffffffff, max_idx, mask);
        const bool take = (ov > max_v || (ov == max_v && oi < max_idx));
        if (mc31) {
            const float o2 = __shfl_xor_sync(0xffffffff, max2_v, mask);
            if (take) {
                const float new2 = (max_v > o2) ? max_v : o2;
                max2_v  = new2;
                max_v   = ov;
                max_idx = oi;
            } else {
                const float contrib = (oi != max_idx) ? ov : o2;
                if (contrib > max2_v) { max2_v = contrib; }
            }
        } else if (take) {
            max_v   = ov;
            max_idx = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    __shared__ float s_lse[32];
    __shared__ float s_val2[32];

    if (emit_conf) {
        const float wmax = max_v;
        float contrib     = lse_s * __expf(lse_m - wmax);
        #pragma unroll
        for (int mask = 16; mask > 0; mask /= 2) {
            contrib += __shfl_xor_sync(0xffffffff, contrib, mask);
        }
        if (lane == 0) { s_lse[warp] = contrib; }
    }

    if (lane == 0) {
        s_val[warp] = max_v;
        s_idx[warp] = max_idx;
        if (mc31) { s_val2[warp] = max2_v; }
    }
    __syncthreads();

    if (warp == 0) {
        max_v   = (lane < num_warps) ? s_val[lane] : -1e30f;
        max_idx = (lane < num_warps) ? s_idx[lane] : -1;
        max2_v  = (lane < num_warps && mc31) ? s_val2[lane] : -1e30f;
        if (mc31 && max_idx < 0) { max2_v = -1e30f; }
        #pragma unroll
        for (int mask = 16; mask > 0; mask /= 2) {
            float ov = __shfl_xor_sync(0xffffffff, max_v, mask);
            int oi   = __shfl_xor_sync(0xffffffff, max_idx, mask);
            const bool take = (ov > max_v || (ov == max_v && oi < max_idx));
            if (mc31) {
                const float o2 = __shfl_xor_sync(0xffffffff, max2_v, mask);
                if (take) {
                    max2_v = (max_v > o2) ? max_v : o2;
                    max_v  = ov;
                    max_idx = oi;
                } else if (oi >= 0) {
                    const float contrib = (oi != max_idx) ? ov : o2;
                    if (contrib > max2_v) { max2_v = contrib; }
                }
            } else if (take) {
                max_v   = ov;
                max_idx = oi;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int local_winner_idx = max_idx + rank * n_rows;
        float local_sumexp  = 0.0f;
        if (emit_conf) {
            for (int w = 0; w < num_warps; ++w) {
                local_sumexp += s_lse[w] * __expf(s_val[w] - max_v);
            }
        }
        ArgmaxPayload my_p{max_v, local_winner_idx, local_sumexp, 0.0f};
        if (parity) {
            my_p.pad = __uint_as_float(sampling_tag_mask(expected_epoch
                                       ^ __float_as_uint(max_v)
                                       ^ static_cast<unsigned int>(local_winner_idx)
                                       ^ __float_as_uint(local_sumexp)));
        }
        st_volatile_payload(&my_host_payload[t], my_p);

        __threadfence_system();
        my_flag[t] = expected_epoch;
        __threadfence_system();

#if defined(__HIP__)
        unsigned long long polls = 0;
        while (peer_flag[t] < expected_epoch) {
            __builtin_amdgcn_s_sleep(1);
            if (++polls > timeout_polls) { starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), 1u); return; }
        }
#else
        while (peer_flag[t] < expected_epoch) {
            #if __CUDA_ARCH__ >= 700
            __nanosleep(10);
            #endif
        }
#endif
        if (trace) {
            printf("[A1TRACE-K] t=%d rank=%d epoch=%d observed=%d\n",
                   t, rank, expected_epoch, (int)peer_flag[t]);
        }

        ArgmaxPayload peer_p = ld_volatile_payload(&peer_host_payload[t]);

        if (parity) {
            const unsigned int tag = sampling_tag_mask(expected_epoch
                                     ^ __float_as_uint(peer_p.val)
                                     ^ static_cast<unsigned int>(peer_p.tok)
                                     ^ __float_as_uint(peer_p.sumexp));
            if (tag != __float_as_uint(peer_p.pad)) {
                starlight_status_set_bits(reinterpret_cast<volatile std::uint32_t*>(status), 2u);
                printf("[ARTAG] t=%d rank=%d epoch=%d recomputed=%08x seen=%08x\n",
                       t, rank, expected_epoch, tag, __float_as_uint(peer_p.pad));
                return;
            }
        }

        int best_idx = (peer_p.val > my_p.val || (peer_p.val == my_p.val && peer_p.tok < my_p.tok))
                           ? peer_p.tok
                           : my_p.tok;

        if (mc31 && trace) {
            printf("[MC31] rank=%d step=%llu slot=%zu epoch=%d my=(vbits=%08x,tok=%d) peer=(vbits=%08x,tok=%d) win=%d my2nd_bits=%08x\n",
                   rank, (unsigned long long)stamp, slot_idx, expected_epoch,
                   __float_as_uint(my_p.val), my_p.tok,
                   __float_as_uint(peer_p.val), peer_p.tok,
                   (peer_p.val > my_p.val || (peer_p.val == my_p.val && peer_p.tok < my_p.tok))
                       ? 1 : 0,
                   __float_as_uint(max2_v));
        }

        int final_tok = (draft_vocab_ids != nullptr) ? draft_vocab_ids[best_idx] : best_idx;
        out_token[t] = final_tok;

        if (emit_conf && my_conf != nullptr) {
            const float m0 = (rank == 0) ? my_p.val   : peer_p.val;
            const float s0 = (rank == 0) ? my_p.sumexp : peer_p.sumexp;
            const float m1 = (rank == 0) ? peer_p.val  : my_p.val;
            const float s1 = (rank == 0) ? peer_p.sumexp : my_p.sumexp;
            const float M  = (m0 > m1) ? m0 : m1;
            const float S  = s0 * __expf(m0 - M) + s1 * __expf(m1 - M);
            my_conf[t]     = 1.0f / S;
        }
    }
}

__global__ void one_shot_tp_argmax_census_kernel(
        const __nv_bfloat16* __restrict__ logits,
        int n_rows, int T, int rank,
        volatile ArgmaxPayload* my_host_payload,
        const volatile ArgmaxPayload* peer_host_payload,
        volatile RivalPayload* my_host_rival,
        const volatile RivalPayload* peer_host_rival,
        MergedCensusRow* census_out,
        volatile int* my_flag,
        volatile const int* peer_flag,
        int expected_epoch,
        const int* __restrict__ draft_vocab_ids,
        int* __restrict__ out_token,
        bool trace) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const __nv_bfloat16* token_logits = logits + static_cast<std::size_t>(t) * n_rows;

    CensusCand first{0.f, -1}, second{0.f, -1};
    for (int i = tid; i < n_rows; i += blockDim.x) {
        census_take2(first, second, CensusCand{__bfloat162float(token_logits[i]), i});
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        const CensusCand o1{__shfl_xor_sync(0xffffffff, first.val, mask),
                            __shfl_xor_sync(0xffffffff, first.tok, mask)};
        const CensusCand o2{__shfl_xor_sync(0xffffffff, second.val, mask),
                            __shfl_xor_sync(0xffffffff, second.tok, mask)};
        census_take2(first, second, o1);
        census_take2(first, second, o2);
    }
    __shared__ float s_v[32];
    __shared__ int   s_i[32];
    __shared__ float s_rv[32];
    __shared__ int   s_ri[32];
    if (lane == 0) {
        s_v[warp]  = first.val;  s_i[warp]  = first.tok;
        s_rv[warp] = second.val; s_ri[warp] = second.tok;
    }
    __syncthreads();
    if (tid != 0) return;

    CensusCand b_first{0.f, -1}, b_second{0.f, -1};
    for (int w = 0; w < num_warps; ++w) {
        census_take2(b_first, b_second, CensusCand{s_v[w], s_i[w]});
        census_take2(b_first, b_second, CensusCand{s_rv[w], s_ri[w]});
    }
    const int my_win_global  = b_first.tok  + rank * n_rows;
    const int my_riv_global  = b_second.tok >= 0 ? b_second.tok + rank * n_rows : -1;

    ArgmaxPayload my_p{b_first.val, my_win_global, 0.0f, 0.0f};
    st_volatile_payload(&my_host_payload[t], my_p);
    st_volatile_rival(&my_host_rival[t], RivalPayload{b_second.val, my_riv_global});
    __threadfence_system();
    my_flag[t] = expected_epoch;
    __threadfence_system();
    while (peer_flag[t] < expected_epoch) {
        #if __CUDA_ARCH__ >= 700
        __nanosleep(10);
        #endif
    }
    if (trace) {
        printf("[A1TRACE-K] t=%d rank=%d epoch=%d observed=%d (census)\n",
               t, rank, expected_epoch, (int)peer_flag[t]);
    }
    const ArgmaxPayload   peer_p = ld_volatile_payload(&peer_host_payload[t]);
    const RivalPayload    peer_r = ld_volatile_rival(&peer_host_rival[t]);

    const CensusRow cr = merge_census(
        CensusCand{my_p.val, my_p.tok},
        CensusCand{peer_r.val, peer_r.tok},
        CensusCand{peer_p.val, peer_p.tok},
        my_riv_global >= 0 ? CensusCand{b_second.val, my_riv_global}
                           : CensusCand{0.f, -1});
    const int final_tok =
        (draft_vocab_ids != nullptr) ? draft_vocab_ids[cr.chosen_tok] : cr.chosen_tok;
    out_token[t] = final_tok;
    census_out[t] = MergedCensusRow{
        final_tok, cr.chosen_val,
        (draft_vocab_ids != nullptr) ? draft_vocab_ids[cr.rival_tok] : cr.rival_tok,
        cr.rival_val};
}

}

struct OneShotArgmax::Impl {
    struct Slot {
        ArgmaxPayload* host_payload[2] = {nullptr, nullptr};
        int* flag[2]                   = {nullptr, nullptr};
        float* conf[2]                 = {nullptr, nullptr};
        RivalPayload* host_rival[2]    = {nullptr, nullptr};
        MergedCensusRow* census[2]     = {nullptr, nullptr};
    };

    Slot slots[kNumSlots];
    std::uint64_t rank_step[2] = {0, 0};
    std::uint64_t rank_stamp[2] = {0, 0};
    int* host_status[2]        = {nullptr, nullptr};
    int* dev_status_view[2]    = {nullptr, nullptr};

    Impl() {
        for (std::size_t s = 0; s < kNumSlots; ++s) {
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                CUDA_CHECK(cudaHostAlloc(&slots[s].host_payload[r],
                                         kMaxTokens * sizeof(ArgmaxPayload),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&slots[s].flag[r],
                                         kMaxTokens * sizeof(int),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&slots[s].conf[r],
                                         kMaxTokens * sizeof(float),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&slots[s].host_rival[r],
                                         kMaxTokens * sizeof(RivalPayload),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&slots[s].census[r],
                                         kMaxTokens * sizeof(MergedCensusRow),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                for (std::size_t t = 0; t < kMaxTokens; ++t) {
                    slots[s].flag[r][t] = 0;
                    slots[s].conf[r][t] = 0.0f;
                    slots[s].host_rival[r][t] = RivalPayload{0.0f, -1};
                    slots[s].census[r][t]     = MergedCensusRow{0, 0.0f, 0, 0.0f};
                }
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
        }
        for (std::size_t s = 0; s < kNumSlots; ++s) {
            for (int r = 0; r < 2; ++r) {
                if (slots[s].host_payload[r]) { cudaFreeHost(slots[s].host_payload[r]); }
                if (slots[s].flag[r]) { cudaFreeHost(slots[s].flag[r]); }
                if (slots[s].conf[r]) { cudaFreeHost(slots[s].conf[r]); }
                if (slots[s].host_rival[r]) { cudaFreeHost(slots[s].host_rival[r]); }
                if (slots[s].census[r]) { cudaFreeHost(slots[s].census[r]); }
            }
        }
    }
};

OneShotArgmax::OneShotArgmax() : impl_(std::make_unique<Impl>()) {}
OneShotArgmax::~OneShotArgmax() = default;

void OneShotArgmax::advance_epoch(int rank, int epoch, cudaStream_t stream) {
    (void)rank; (void)epoch; (void)stream;
}

void OneShotArgmax::reset_step(int rank) {
    (void)rank;
}

void OneShotArgmax::allreduce_argmax(int rank, const Tensor& logits, Tensor& out_token,
                                     const int* draft_vocab_ids, cudaStream_t stream,
                                     bool emit_conf, bool census) {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("OneShotArgmax: rank must be 0 or 1");
    }
    if (*impl_->host_status[rank] != 0) {
        const int pending = *impl_->host_status[rank];
        *impl_->host_status[rank] = 0;
        std::fprintf(stderr,
            "[AR-FAILOUT] rank=%d argmax pending-status=%d (1=timeout, 2=PARITY MISMATCH"
            " — suspect (a) FIRMWARE-POSITIVE, capture [ARTAG] lines from the banked "
            "serve log) — exiting process by design\n",
            rank, pending);
        std::fflush(stderr); std::fflush(stdout);
        ::_exit(70);
        (void)0;
    }

    const std::uint64_t stamp = ++impl_->rank_stamp[rank];
    const std::size_t slot_idx = impl_->rank_step[rank] % kNumSlots;
    bool step_committed = false;
    const int expected_epoch = static_cast<int>(stamp);

    if (getenv("STARLIGHT_MB_ARGMAX_TRACE")) {
        std::fprintf(stderr, "[A1TRACE] rank=%d step=%llu slot=%zu epoch=%d T=%d n_rows=%d %s\n",
                     rank, (unsigned long long)stamp, slot_idx, expected_epoch,
                     (logits.ne[1] > 1) ? logits.ne[1] : 1, logits.ne[0],
                     draft_vocab_ids ? "draftvocab" : "raw");
        std::fflush(stderr);
    }

    auto& slot = impl_->slots[slot_idx];
    const int peer = 1 - rank;

    const int n_rows = logits.ne[0];
    const int T      = (logits.ne[1] > 1) ? logits.ne[1] : 1;
    if (static_cast<std::size_t>(T) > kMaxTokens) {
        throw std::invalid_argument("OneShotArgmax: T exceeds kMaxTokens");
    }
    constexpr int threads = 256;
    const bool parity = [](){ static const bool on = getenv("STARLIGHT_AR_PARITY") != nullptr; return on; }();
    const bool mc31 = [](){ static const bool on = getenv("STARLIGHT_MC31") != nullptr; return on; }();
    if (mc31) {
        static const bool announced31 = [](){
            std::printf("[MC31] armed gate=1 kNumSlots=%zu\n", kNumSlots);
            std::fflush(stdout);
            return true; }();
        (void)announced31;
        std::printf("[MC31-H] rank=%d step=%llu slot=%zu epoch=%d\n",
                    rank, (unsigned long long)stamp, slot_idx, expected_epoch);
        std::fflush(stdout);
    }
    if (parity) {
        static const bool announced = [](){
            std::printf("[ARPARITY] armed: payload pad-field parity tags ACTIVE (writer+reader, per-publish)\n");
            std::fflush(stdout);
            return true; }();
        (void)announced;
    }

    if (census) {
        if (emit_conf) {
            throw std::invalid_argument(
                "OneShotArgmax: census+emit_conf combination is not armed (see sibling "
                "kernel header; W5 gate and census are independent instruments)");
        }
        one_shot_tp_argmax_census_kernel<<<T, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits.data),
            n_rows, T, rank,
            slot.host_payload[rank],
            slot.host_payload[peer],
            slot.host_rival[rank],
            slot.host_rival[peer],
            slot.census[rank],
            slot.flag[rank],
            slot.flag[peer],
            expected_epoch,
            draft_vocab_ids,
            reinterpret_cast<int*>(out_token.data),
            [](){ static const bool on = getenv("STARLIGHT_MB_ARGMAX_TRACE") != nullptr; return on; }());
        return;
    }

    one_shot_tp_argmax_kernel<<<T, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data),
        n_rows,
        T,
        rank,
        slot.host_payload[rank],
        slot.host_payload[peer],
        slot.flag[rank],
        slot.flag[peer],
        expected_epoch,
        draft_vocab_ids,
        reinterpret_cast<int*>(out_token.data),
        emit_conf,
        slot.conf[rank],
        [](){ static const bool on = getenv("STARLIGHT_MB_ARGMAX_TRACE") != nullptr; return on; }(),
        parity,
        mc31,
        stamp,
        slot_idx,
        reinterpret_cast<unsigned int*>(impl_->dev_status_view[rank]),
        kFlagTimeoutPolls);
    constexpr int kArgmaxLagRetries = 16;
    const bool mc31h = [](){ static const bool on = getenv("STARLIGHT_MC31") != nullptr; return on; }();
    for (int try_no = 0;; ) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int pending = *impl_->host_status[rank];
        if (pending == 0) { step_committed = true; break; }
        *impl_->host_status[rank] = 0;
        if (try_no + 1 >= kArgmaxLagRetries) {
            std::fprintf(stderr, "[AR-FAILOUT] rank=%d argmax stamp=%llu slot=%zu after %d retries "
                                 "(status=%d) — exiting process by design\n",
                         rank, (unsigned long long)stamp, slot_idx, try_no + 1, pending);
            std::fflush(stderr); std::fflush(stdout);
            ::_exit(70);
        }
        if (mc31h) {
            std::fprintf(stderr, "[AR-RETRY] rank=%d kind=argmax stamp=%llu slot=%zu try=%d status=%d\n",
                         rank, (unsigned long long)stamp, slot_idx, try_no + 1, pending);
            std::fflush(stderr);
        }
        one_shot_tp_argmax_kernel<<<T, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits.data), n_rows, T, rank,
            slot.host_payload[rank], slot.host_payload[peer],
            slot.flag[rank], slot.flag[peer], expected_epoch, draft_vocab_ids,
            reinterpret_cast<int*>(out_token.data), emit_conf, slot.conf[rank],
            [](){ static const bool on = getenv("STARLIGHT_MB_ARGMAX_TRACE") != nullptr; return on; }(),
            parity, mc31, stamp, slot_idx,
            reinterpret_cast<unsigned int*>(impl_->dev_status_view[rank]), kFlagTimeoutPolls);
        ++try_no;
    }
    if (step_committed) impl_->rank_step[rank]++;
}

float OneShotArgmax::conf_from_payloads(int rank) const {
    const std::uint64_t step = impl_->rank_step[rank];
    if (step == 0) { return 0.0f; }
    return conf_from_payloads_at(rank, step - 1);
}

float OneShotArgmax::conf_from_payloads_at(int rank, std::uint64_t step) const {
    if (rank != 0 && rank != 1) { return 0.0f; }
    const std::size_t slot_idx = step % kNumSlots;
    const ArgmaxPayload p0 = impl_->slots[slot_idx].host_payload[0][0];
    const ArgmaxPayload p1 = impl_->slots[slot_idx].host_payload[1][0];
    const float m0 = p0.val, s0 = p0.sumexp;
    const float m1 = p1.val, s1 = p1.sumexp;
    if (s0 <= 0.0f || s1 <= 0.0f) { return 0.0f; }
    const float M = (m0 > m1) ? m0 : m1;
    const float S = s0 * std::exp(m0 - M) + s1 * std::exp(m1 - M);
    return 1.0f / S;
}

std::uint64_t OneShotArgmax::rank_step_now(int rank) const {
    if (rank != 0 && rank != 1) { return 0; }
    return impl_->rank_step[rank];
}

bool OneShotArgmax::last_call_timed_out(int rank) const {
    if (rank != 0 && rank != 1) { return false; }
    return *impl_->host_status[rank] != 0;
}

const MergedCensusRow* OneShotArgmax::merged_census_at(int rank, std::uint64_t step) const {
    if (rank != 0 && rank != 1) { return nullptr; }
    return impl_->slots[step % kNumSlots].census[rank];
}

float OneShotArgmax::last_conf(int rank) const {
    if (rank != 0 && rank != 1) { return 0.0f; }
    const std::uint64_t step = impl_->rank_step[rank];
    if (step == 0) { return 0.0f; }
    const std::size_t slot_idx = (step - 1) % kNumSlots;
    return impl_->slots[slot_idx].conf[rank][0];
}

}
