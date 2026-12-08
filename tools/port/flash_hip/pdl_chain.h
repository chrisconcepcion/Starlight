#pragma once

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::flash_next::pdl {

constexpr int kSlots = 1024;
constexpr unsigned long long kWaitTicks = 50000000ull;
constexpr unsigned kRetireAt = 0x7ff00000u;

struct Link {
    const unsigned* wait;
    unsigned* self;
    unsigned* err;
    unsigned target;
};

#if defined(__HIPCC__)
__device__ __forceinline__ unsigned ld_rlx(const unsigned* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }

__device__ __forceinline__ void wait(const Link& l) {
    if (l.wait == nullptr) return;
    if (threadIdx.x == 0) {
        unsigned long long t0 = 0;
        unsigned n = 0;
        while (ld_rlx(l.wait) < l.target) {
            __builtin_amdgcn_s_sleep(1);
            if ((++n & 63u) == 0u) {
                const unsigned long long t = __builtin_amdgcn_s_memrealtime();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kWaitTicks) {
                    __hip_atomic_fetch_add(l.err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    break;
                }
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

__device__ __forceinline__ void arrive(const Link& l) {
    if (l.self == nullptr) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_fetch_add(l.self, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif

struct State {
    unsigned* ctr = nullptr;
    unsigned expect[kSlots] = {};
    int next = 1;
    bool armed = false;
    bool falsify = false;
    unsigned long long seq = 0;
    int tail_slot = 0;
    unsigned long long tail_seq = 0;
    hipStream_t tail_stream = nullptr;
    unsigned long long n_heads = 0, n_links = 0, n_breaks = 0;
    unsigned test_cut = 0;
    bool test_never = false;
};
inline thread_local State g_state;

inline void begin(unsigned* ctr_dev) {
    State& st = g_state;
    st.ctr = ctr_dev;
    st.armed = ctr_dev != nullptr;
    st.tail_slot = 0;
}
inline void end() { begin(nullptr); }
inline bool armed() { return g_state.armed; }
inline void break_chain() { g_state.tail_slot = 0; }
inline void note_launch() { ++g_state.seq; }

struct Step {
    Link link{};
    bool any_order = false;
    Step(unsigned blocks, hipStream_t s, bool last = false) {
        State& st = g_state;
        if (!st.armed) return;
        link.err = st.ctr;
        if (st.tail_slot != 0 && st.tail_stream == s && st.tail_seq == st.seq) {
            if (!st.falsify) {
                link.wait = st.ctr + st.tail_slot;
                link.target = st.expect[st.tail_slot];
                if (st.test_never) {
                    link.wait = st.ctr + (kSlots - 1);
                    link.target = 1;
                } else if (st.test_cut) {
                    link.target = link.target > st.test_cut ? link.target - st.test_cut : 0;
                }
            }
            any_order = true;
            ++st.n_links;
        } else {
            if (st.tail_slot != 0) ++st.n_breaks;
            ++st.n_heads;
        }
        if (last) {
            st.tail_slot = 0;
            return;
        }
        const int wslot = link.wait != nullptr ? static_cast<int>(link.wait - st.ctr) : 0;
        int slot = st.next, tries = 0;
        while ((st.expect[slot] > kRetireAt || slot == wslot) && tries < kSlots) {
            slot = slot + 1 < kSlots - 1 ? slot + 1 : 1;
            ++tries;
        }
        if (tries >= kSlots - 2) {
            st.tail_slot = 0;
            return;
        }
        st.next = slot + 1 < kSlots - 1 ? slot + 1 : 1;
        link.self = st.ctr + slot;
        st.expect[slot] += blocks;
        st.tail_slot = slot;
        st.tail_stream = s;
    }
    ~Step() {
        State& st = g_state;
        if (st.armed && link.self != nullptr) st.tail_seq = st.seq;
    }
    Step(const Step&) = delete;
    Step& operator=(const Step&) = delete;
};

}

#define PDL_LAUNCH(ST, KERNEL, GRID, BLOCK, SMEM, STREAM, ...)                                                                                                          \
    do {                                                                                                                                                                \
        if ((ST).any_order) hipExtLaunchKernelGGL(KERNEL, (GRID), (BLOCK), (SMEM), (STREAM), nullptr, nullptr, hipExtAnyOrderLaunch, __VA_ARGS__, (ST).link);          \
        else KERNEL<<<(GRID), (BLOCK), (SMEM), (STREAM)>>>(__VA_ARGS__, (ST).link);                                                                                    \
    } while (0)
