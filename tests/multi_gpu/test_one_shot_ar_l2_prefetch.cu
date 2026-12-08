#include "core/device.h"
#include "core/multi_gpu/one_shot_allreduce.h"
#include "paired_event_stats.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

using namespace starlight::multi_gpu;

namespace {

constexpr std::size_t kElemsT12  = 61440;
constexpr std::size_t kWeightMiB = 45;
std::size_t hint_bytes_default() {
    const char* e = std::getenv("STARLIGHT_TEST_HINT_MIB");
    const long mib = (e != nullptr && e[0] != '\0') ? std::atol(e) : kDefaultL2PrefetchKb / 1024;
    return static_cast<std::size_t>(mib > 0 ? mib : kDefaultL2PrefetchKb / 1024) << 20;
}
const std::size_t kHintBytes = hint_bytes_default();
constexpr int kPool              = 12;
constexpr int kTimedIters        = 240;
constexpr double kMinSavedUs     = 6.0;
constexpr double kMaxStretchUs   = 2.5;

struct SpinBarrier {
    explicit SpinBarrier(int n) : n_(n) {}
    void wait() {
        const int g = gen_.load();
        if (count_.fetch_add(1) + 1 == n_) {
            count_.store(0);
            gen_.fetch_add(1);
        } else {
            while (gen_.load() == g) {}
        }
    }
    int n_;
    std::atomic<int> count_{0};
    std::atomic<int> gen_{0};
};

__global__ void gap_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}
double gap_us() {
    const char* e = std::getenv("STARLIGHT_TEST_GAP_US");
    return (e != nullptr && e[0] != '\0') ? std::atof(e) : 6.0;
}
bool residual_on() {
    const char* e = std::getenv("STARLIGHT_TEST_RESIDUAL");
    return e == nullptr || e[0] != '0';
}

__global__ void stream_read_kernel(const uint4* __restrict__ w, std::size_t n_vec, uint4* sink) {
    uint4 acc          = make_uint4(0, 0, 0, 0);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        const uint4 v = __ldcg(w + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) { sink[blockIdx.x] = acc; }
}

bool arm_on() {
    const char* v = std::getenv("STARLIGHT_AR_L2_PREFETCH");
    if (v == nullptr) { return true; }
    return v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T';
}

std::size_t cap_bytes() {
    const char* e = std::getenv("STARLIGHT_AR_L2_PREFETCH_KB");
    const long kb = (e != nullptr && e[0] != '\0') ? std::atol(e) : kDefaultL2PrefetchKb;
    return static_cast<std::size_t>(kb > 0 ? kb : 0) * 1024u;
}

struct SegSpec {
    bool use_ptr;
    std::size_t bytes;
};

std::size_t expected_pf(const SegSpec* segs, int count) {
    if (!arm_on()) { return 0; }
    std::size_t budget = cap_bytes(), total = 0;
    int taken = 0;
    for (int i = 0; i < count && taken < kMaxL2PrefetchSegments; ++i) {
        if (!segs[i].use_ptr || segs[i].bytes == 0) { continue; }
        ++taken;
        if (budget < 128) { continue; }
        const std::size_t take = std::min(segs[i].bytes, budget) & ~static_cast<std::size_t>(127);
        total += take;
        budget -= take;
    }
    return total;
}

float value_of(int rank, int iter, std::size_t i) {
    const float base = static_cast<float>(rank == 0 ? (iter + 1) : (iter + 1) * 2);
    return base + static_cast<float>(i % 7);
}

struct Case {
    const char* name;
    SegSpec seg[5];
    int count;
    bool cancel;
};

struct RankState {
    cudaStream_t s = nullptr;
    __nv_bfloat16* dev_a = nullptr;
    __nv_bfloat16* dev_b = nullptr;
    __nv_bfloat16* res_a = nullptr;
    __nv_bfloat16* res_b = nullptr;
    char* pool[kPool]    = {};
    uint4* sink          = nullptr;
    int sem_fail     = 0;
    int num_fail     = 0;
    long long num_bad = 0;
    double med_hinted = 0, med_hinted2 = 0, med_unhinted = 0, ar_unhinted = 0, ar_hinted = 0;
    double ar_pair_stretch = 0;
};

struct Shared {
    OneShotAllReduce ar;
    SpinBarrier bar{2};
    RankState st[2];
};

void rank_main(Shared& sh, int rank) {
    cudaSetDevice(rank);
    RankState& me = sh.st[rank];
    OneShotAllReduce& ar = sh.ar;
    SpinBarrier& bar     = sh.bar;

    constexpr std::size_t MiB = std::size_t{1} << 20;
    static const Case kCases[] = {
        {"6 MiB hint", {{true, 6 * MiB}}, 1, false},
        {"hint above the cap (100 MiB) clamps to STARLIGHT_AR_L2_PREFETCH_KB", {{true, 100 * MiB}}, 1, false},
        {"1 MiB + 100 B rounds down to the 128 B line", {{true, MiB + 100}}, 1, false},
        {"hint below one line (100 B) launches no helpers", {{true, 100}}, 1, false},
        {"null pointer launches no helpers", {{false, 6 * MiB}}, 1, false},
        {"hint then cancel(nullptr, 0) launches no helpers", {{true, 6 * MiB}}, 1, true},
        {"no hint at all", {{false, 0}}, 0, false},
        {"two segments 5 + 10 MiB are both prefetched", {{true, 5 * MiB}, {true, 10 * MiB}}, 2, false},
        {"segments spend the budget front to back (3 x 20 MiB)",
         {{true, 20 * MiB}, {true, 20 * MiB}, {true, 20 * MiB}}, 3, false},
        {"null / empty segments are skipped (2 + null + 0 + 3 MiB)",
         {{true, 2 * MiB}, {false, 8 * MiB}, {true, 0}, {true, 3 * MiB}}, 4, false},
        {"at most 4 segments are taken (5 x 1 MiB)",
         {{true, MiB}, {true, MiB}, {true, MiB}, {true, MiB}, {true, MiB}}, 5, false},
    };
    for (const Case& c : kCases) {
        bar.wait();
        L2PrefetchSegment segs[5];
        for (int i = 0; i < c.count; ++i) {
            segs[i] = {c.seg[i].use_ptr ? static_cast<const void*>(me.pool[0]) : nullptr, c.seg[i].bytes};
        }
        ar.set_l2_prefetch_hint(rank, segs, c.count);
        if (c.cancel) { ar.set_l2_prefetch_hint(rank, nullptr, 0); }
        ar.allreduce_bf16(rank, me.dev_a, 20480, me.s);
        const std::size_t want = c.cancel ? 0 : expected_pf(c.seg, c.count);
        const std::size_t got  = ar.last_l2_prefetch_bytes(rank);
        const bool ok1         = got == want;
        bar.wait();
        ar.allreduce_bf16(rank, me.dev_a, 20480, me.s);
        const std::size_t got2 = ar.last_l2_prefetch_bytes(rank);
        const bool ok2         = got2 == 0;
        cudaStreamSynchronize(me.s);
        if (rank == 0) {
            std::printf("%s  [semantics] %-62s launch prefetched %zu B (want %zu), next launch %zu B (want 0)\n",
                        (ok1 && ok2) ? "PASS" : "FAIL", c.name, got, want, got2);
        }
        if (!(ok1 && ok2)) { ++me.sem_fail; }
    }

    static const std::size_t kShapes[] = {20480, 40960, kElemsT12};
    std::vector<__nv_bfloat16> h_in(kElemsT12), h_res(kElemsT12), out_a(kElemsT12), out_b(kElemsT12),
        ra(kElemsT12), rb(kElemsT12);
    int iter = 0;
    for (std::size_t n : kShapes) {
        for (int with_res = 0; with_res < 2; ++with_res) {
            ++iter;
            for (std::size_t i = 0; i < n; ++i) {
                h_in[i]  = __float2bfloat16(value_of(rank, iter, i));
                h_res[i] = __float2bfloat16(static_cast<float>((i + static_cast<std::size_t>(rank)) % 5));
            }
            for (__nv_bfloat16* d : {me.dev_a, me.dev_b}) {
                cudaMemcpyAsync(d, h_in.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, me.s);
            }
            for (__nv_bfloat16* d : {me.res_a, me.res_b}) {
                cudaMemcpyAsync(d, h_res.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, me.s);
            }
            cudaStreamSynchronize(me.s);
            bar.wait();
            {
                const L2PrefetchSegment big[2] = {{me.pool[1], std::size_t{12} << 20}, {me.pool[2], std::size_t{12} << 20}};
                ar.set_l2_prefetch_hint(rank, big, 2);
            }
            ar.allreduce_bf16(rank, me.dev_a, n, me.s, with_res ? me.res_a : nullptr);
            ar.allreduce_bf16(rank, me.dev_b, n, me.s, with_res ? me.res_b : nullptr);
            cudaStreamSynchronize(me.s);
            cudaMemcpy(out_a.data(), me.dev_a, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            cudaMemcpy(out_b.data(), me.dev_b, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            cudaMemcpy(ra.data(), me.res_a, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            cudaMemcpy(rb.data(), me.res_b, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            long long bad = 0;
            for (std::size_t i = 0; i < n; ++i) {
                std::uint16_t a, b;
                std::memcpy(&a, &out_a[i], 2);
                std::memcpy(&b, &out_b[i], 2);
                bad += (a != b);
                if (with_res) {
                    std::memcpy(&a, &ra[i], 2);
                    std::memcpy(&b, &rb[i], 2);
                    bad += (a != b);
                } else {
                    const __nv_bfloat16 x = __float2bfloat16(value_of(0, iter, i));
                    const __nv_bfloat16 y = __float2bfloat16(value_of(1, iter, i));
                    const float want      = __bfloat162float(__hadd(x, y));
                    bad += (std::fabs(__bfloat162float(out_a[i]) - want) > 1e-4f);
                }
            }
            me.num_bad += bad;
            if (bad != 0) { ++me.num_fail; }
            if (rank == 0) {
                std::printf("%s  [numerics ] n=%-6zu residual=%d hinted vs unhinted: mismatches (rank 0) %lld\n",
                            bad == 0 ? "PASS" : "FAIL", n, with_res, bad);
            }
        }
    }

    const std::size_t n_vec = (kWeightMiB << 20) / sizeof(uint4);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, rank);
    const int grid = sms * 8;
    cudaEvent_t e_st, e_ar, e_rd;
    cudaEventCreate(&e_st);
    cudaEventCreate(&e_ar);
    cudaEventCreate(&e_rd);
    cudaMemsetAsync(me.dev_a, 0, kElemsT12 * sizeof(__nv_bfloat16), me.s);
    cudaStreamSynchronize(me.s);
    std::vector<double> unhinted, hinted1, hinted2, ar_unhinted, ar_hinted1, ar_hinted2;
    for (int i = -9; i < kTimedIters; ++i) {
        const int variant = ((i % 3) + 3) % 3;
        char* w           = me.pool[(i + 9) % kPool];
        bar.wait();
        if (variant == 1) {
            ar.set_l2_prefetch_hint(rank, w, kHintBytes);
        } else if (variant == 2) {
            const L2PrefetchSegment two[2] = {{me.dev_b, 128}, {w, kHintBytes}};
            ar.set_l2_prefetch_hint(rank, two, 2);
        }
        cudaMemsetAsync(me.dev_a, 0, kElemsT12 * sizeof(__nv_bfloat16), me.s);
        cudaEventRecord(e_st, me.s);
        ar.allreduce_bf16(rank, me.dev_a, kElemsT12, me.s, residual_on() ? me.res_a : nullptr);
        cudaEventRecord(e_ar, me.s);
        if (gap_us() > 0.0) { gap_kernel<<<1, 32, 0, me.s>>>(static_cast<long long>(gap_us() * 2400.0)); }
        stream_read_kernel<<<grid, 256, 0, me.s>>>(reinterpret_cast<const uint4*>(w), n_vec, me.sink);
        cudaEventRecord(e_rd, me.s);
        cudaEventSynchronize(e_rd);
        if (i >= 0) {
            float ms = 0, ms_ar = 0;
            cudaEventElapsedTime(&ms, e_ar, e_rd);
            cudaEventElapsedTime(&ms_ar, e_st, e_ar);
            (variant == 0 ? unhinted : (variant == 1 ? hinted1 : hinted2)).push_back(static_cast<double>(ms) * 1000.0);
            (variant == 0 ? ar_unhinted : (variant == 1 ? ar_hinted1 : ar_hinted2)).push_back(static_cast<double>(ms_ar) * 1000.0);
        }
    }
    me.ar_pair_stretch = starlight::test::paired_block_mean_median(ar_unhinted, ar_hinted1);
    std::printf("[paired-diagnostic] rank %d median-of-5 block means stretch %.9f us\n", rank, me.ar_pair_stretch);
    if (std::getenv("STARLIGHT_TEST_EVENT_PAIRS") != nullptr) {
        for (std::size_t i = 0; i < ar_unhinted.size(); ++i) {
            std::printf("[event-pair] rank=%d sample=%zu control=%.9f hinted=%.9f us\n", rank, i, ar_unhinted[i], ar_hinted1[i]);
        }
    }
    for (auto* v : {&unhinted, &hinted1, &hinted2, &ar_unhinted, &ar_hinted1, &ar_hinted2}) { std::sort(v->begin(), v->end()); }
    me.ar_unhinted = ar_unhinted[ar_unhinted.size() / 2];
    me.ar_hinted   = ar_hinted1[ar_hinted1.size() / 2];
    me.med_unhinted = unhinted[unhinted.size() / 2];
    me.med_hinted   = hinted1[hinted1.size() / 2];
    me.med_hinted2  = hinted2[hinted2.size() / 2];
    cudaEventDestroy(e_st);
    cudaEventDestroy(e_ar);
    cudaEventDestroy(e_rd);
}

}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("SKIP: needs 2 CUDA devices (found %d)\n", n_dev);
        return 77;
    }

    Shared* sh = new Shared();
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        RankState& me = sh->st[r];
        cudaStreamCreate(&me.s);
        cudaMalloc(&me.dev_a, kElemsT12 * sizeof(__nv_bfloat16));
        cudaMalloc(&me.dev_b, kElemsT12 * sizeof(__nv_bfloat16));
        cudaMalloc(&me.res_a, kElemsT12 * sizeof(__nv_bfloat16));
        cudaMalloc(&me.res_b, kElemsT12 * sizeof(__nv_bfloat16));
        cudaMalloc(&me.sink, std::size_t{1} << 20);
        for (int i = 0; i < kPool; ++i) {
            cudaMalloc(&me.pool[i], kWeightMiB << 20);
            cudaMemset(me.pool[i], i + 1, kWeightMiB << 20);
        }
        cudaMemset(me.dev_a, 0, kElemsT12 * sizeof(__nv_bfloat16));
        cudaDeviceSynchronize();
    }

    std::thread t0(rank_main, std::ref(*sh), 0), t1(rank_main, std::ref(*sh), 1);
    t0.join();
    t1.join();

    int failures = 0;
    for (int r = 0; r < 2; ++r) {
        failures += sh->st[r].sem_fail + sh->st[r].num_fail;
        const double saved1 = sh->st[r].med_unhinted - sh->st[r].med_hinted;
        const double saved2 = sh->st[r].med_unhinted - sh->st[r].med_hinted2;
        const bool ok       = sh->st[r].med_unhinted > 50.0 && saved1 >= kMinSavedUs && saved2 >= kMinSavedUs;
        std::printf("%s  [effect   ] rank %d streaming read after the AR: unhinted median %.1f us, hinted (1 segment) %.1f us "
                    "(saved %.1f), hinted (weight as 2nd segment) %.1f us (saved %.1f); need both >= %.1f "
                    "(hint %zu MiB over a cold %zu MiB weight)\n",
                    ok ? "PASS" : "FAIL", r, sh->st[r].med_unhinted, sh->st[r].med_hinted, saved1,
                    sh->st[r].med_hinted2, saved2, kMinSavedUs, kHintBytes >> 20, kWeightMiB);
        const double stretch = sh->st[r].ar_pair_stretch;
        const bool ok_ar     = stretch <= kMaxStretchUs;
        std::printf("%s  [effect   ] rank %d AR kernel (launch -> done) paired block-mean stretch: %+.3f us (limit %.1f)\n",
                    ok_ar ? "PASS" : "FAIL", r, stretch, kMaxStretchUs);
        std::printf("INFO  [effect   ] rank %d AR kernel median-of-80 diagnostic (not the verdict): unhinted %.1f us, hinted %.1f us (stretch %+.1f us)\n",
                    r, sh->st[r].ar_unhinted, sh->st[r].ar_hinted, sh->st[r].ar_hinted - sh->st[r].ar_unhinted);
        if (!ok_ar) { ++failures; }
        if (!ok) { ++failures; }
    }

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        RankState& me = sh->st[r];
        for (int i = 0; i < kPool; ++i) { cudaFree(me.pool[i]); }
        cudaFree(me.dev_a); cudaFree(me.dev_b); cudaFree(me.res_a); cudaFree(me.res_b); cudaFree(me.sink);
        cudaStreamDestroy(me.s);
    }
    delete sh;
    if (failures == 0) { std::printf("ALL PASS (0 failing checks)\n"); }
    return failures == 0 ? 0 : 1;
}
