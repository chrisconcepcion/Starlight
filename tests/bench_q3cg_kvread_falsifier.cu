#include "core/device.h"
#include "core/tensor.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"
#include "ops/launcher/gqa_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;

namespace {

constexpr int kD = 256;
constexpr int kQHeads = 12;
constexpr int kKVHeads = 2;
constexpr int kTokens = 4;
constexpr int kScalesPerTile = 1152;
constexpr int kKCodeBytesPerPage = 8192;
constexpr int kVCodeBytesPerPage = 8192;
constexpr int kThreads = 128;
constexpr int kSmem = kKvarnK4V4StageSmemBytes;

#define F_CHECK(x)                                                                   \
    do {                                                                             \
        auto e_ = (x);                                                               \
        if (e_ != cudaSuccess) {                                                     \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_),          \
                        __FILE__, __LINE__);                                         \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

struct Buffers {
    void* k_codes = nullptr;
    void* v_codes = nullptr;
    void* scales = nullptr;
    void* block_table = nullptr;
    void* q = nullptr;
    void* pos = nullptr;
    void* out = nullptr;
    void* acc = nullptr;
    void* pm = nullptr;
    void* pl = nullptr;
    void* consume_sink = nullptr;
};

__global__ void consume_uint4_kernel(const uint4* __restrict__ a, std::size_t n4a,
                                     const uint4* __restrict__ b, std::size_t n4b,
                                     const uint4* __restrict__ c, std::size_t n4c,
                                     unsigned* __restrict__ sink) {
    unsigned acc = 0;
    const std::size_t total = n4a + n4b + n4c;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (std::size_t)gridDim.x * blockDim.x) {
        uint4 v;
        if (i < n4a) {
            v = a[i];
        } else if (i < n4a + n4b) {
            v = b[i - n4a];
        } else {
            v = c[i - n4a - n4b];
        }
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) { sink[blockIdx.x] = acc; }
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double time_kernel(std::function<void(cudaStream_t)> fn, int reps) {
    cudaEvent_t t0, t1;
    F_CHECK(cudaEventCreate(&t0));
    F_CHECK(cudaEventCreate(&t1));
    for (int i = 0; i < 3; ++i) { fn(nullptr); }
    F_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        F_CHECK(cudaEventRecord(t0));
        fn(nullptr);
        F_CHECK(cudaEventRecord(t1));
        F_CHECK(cudaEventSynchronize(t1));
        float f = 0;
        F_CHECK(cudaEventElapsedTime(&f, t0, t1));
        ms.push_back(f);
    }
    F_CHECK(cudaEventDestroy(t0));
    F_CHECK(cudaEventDestroy(t1));
    return median_of(ms);
}

}

int main() {
    const int reps = [] { const char* e = std::getenv("REPS"); return e ? std::atoi(e) : 5; }();
    const int blocks = [] { const char* e = std::getenv("BLOCKS"); return e ? std::atoi(e) : 1088; }();
    const int pages_override = [] { const char* e = std::getenv("PAGES"); return e ? std::atoi(e) : 0; }();
    const int splits_override = [] { const char* e = std::getenv("SPLITS"); return e ? std::atoi(e) : 0; }();
    F_CHECK(cudaSetDevice(0));

    using KernelT = void (*)(const __nv_bfloat16*, const std::int32_t*, const std::uint8_t*,
                             const std::uint8_t*, const float*, std::int32_t, std::int32_t,
                             const std::int32_t*, const std::int32_t*, const std::int32_t*,
                             std::int32_t, std::int32_t, std::int32_t, std::int32_t, std::int32_t,
                             float, const __nv_bfloat16*, const __nv_bfloat16*, int, int,
                             const std::int32_t*, const std::int32_t*, int, __nv_bfloat16*,
                             float*, float*, float*, float*, __nv_bfloat16*);
    (void)sizeof(KernelT);
    auto* served_kernel =
        gqa_decode_slice6_kvarn_k5v4_kernel<Gqa27TpGeometry, 4, 4, false, false, 0, 4>;
    F_CHECK(cudaFuncSetAttribute(served_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmem));

    std::mt19937 rng(12345);
    const int geometries[] = {157, 1250, 2500};
    const char* names[] = {"10k", "80k", "160k"};

    std::printf("# kvread falsifier: served=gqa_decode_slice6_kvarn_k5v4<Gqa27TpGeometry,TT4,Wc4,MB0,MK0,KB4>"
                " reps=%d consume_blocks=%d\n", reps, blocks);
    std::printf("# bytes model: codes = pages*2*(8192+8192); scales = pages*2*1152*4 (fp32); both arms read BOTH\n");
    std::printf("%6s %8s %14s %12s %12s %14s %12s %8s\n",
                "geo", "pages", "kv_bytes_MB", "served_ms", "served_GBs", "consume_ms",
                "consume_GBs", "ratio");

    for (int gi = 0; gi < 3; ++gi) {
        const int pages = pages_override > 0 ? pages_override : geometries[gi];
        const int keys = pages * 64;
        const std::size_t s_bytes = (std::size_t)kScalesPerTile * 4 * kKVHeads * pages;

        Buffers B;
        F_CHECK(cudaMalloc(&B.k_codes, (std::size_t)kKCodeBytesPerPage * kKVHeads * pages));
        F_CHECK(cudaMalloc(&B.v_codes, (std::size_t)kVCodeBytesPerPage * kKVHeads * pages));
        F_CHECK(cudaMalloc(&B.scales, s_bytes));
        F_CHECK(cudaMalloc(&B.block_table, (std::size_t)pages * 4));
        F_CHECK(cudaMalloc(&B.q, (std::size_t)kD * kQHeads * kTokens * 2));
        F_CHECK(cudaMalloc(&B.pos, kTokens * 4));
        F_CHECK(cudaMalloc(&B.out, (std::size_t)kD * kQHeads * kTokens * 2));
        F_CHECK(cudaMalloc(&B.consume_sink, (std::size_t)blocks * 4));
        F_CHECK(cudaMemset(B.k_codes, 0x5a, (std::size_t)kKCodeBytesPerPage * kKVHeads * pages));
        F_CHECK(cudaMemset(B.v_codes, 0x5a, (std::size_t)kVCodeBytesPerPage * kKVHeads * pages));
        {
            std::vector<float> s(s_bytes / 4, 1.0f);
            F_CHECK(cudaMemcpy(B.scales, s.data(), s_bytes, cudaMemcpyHostToDevice));
        }
        {
            std::vector<std::int32_t> bt(pages);
            for (int i = 0; i < pages; ++i) { bt[i] = i; }
            F_CHECK(cudaMemcpy(B.block_table, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
        }
        {
            std::vector<__nv_bfloat16> q((std::size_t)kD * kQHeads * kTokens);
            for (auto& b : q) { b = __float2bfloat16((float)(rng() % 2000) / 1000.0f - 1.0f); }
            F_CHECK(cudaMemcpy(B.q, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
        }
        {
            std::vector<std::int32_t> pos(kTokens, keys - 1);
            F_CHECK(cudaMemcpy(B.pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
        }

        const GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(keys),
                                            static_cast<std::uint32_t>(keys)};
        const int splits = splits_override > 0
                               ? splits_override
                               : detail::gqa_attention_split_capacity(kQHeads, kTokens, DType::BF16,
                                                                      envelope);
        std::printf("# geo=%s pages=%d splits=%d grid=(%d,%d,%d) threads=%d smem=%zu\n", names[gi],
                    pages, splits, kKVHeads, splits, 1, kThreads, (std::size_t)kSmem);
        const std::size_t slots = (std::size_t)kTokens * kQHeads * splits;
        F_CHECK(cudaMalloc(&B.acc, slots * kD * 2));
        F_CHECK(cudaMalloc(&B.pm, slots * 4));
        F_CHECK(cudaMalloc(&B.pl, slots * 4));

        auto served_fn = [&](cudaStream_t st) {
            served_kernel<<<dim3(kKVHeads, splits, 1), kThreads, kSmem, st>>>(
                static_cast<const __nv_bfloat16*>(B.q),
                static_cast<const std::int32_t*>(B.pos),
                static_cast<const std::uint8_t*>(B.k_codes),
                static_cast<const std::uint8_t*>(B.v_codes),
                static_cast<const float*>(B.scales),
                kScalesPerTile,
                pages,
                static_cast<const std::int32_t*>(B.block_table),
                nullptr, nullptr,
                pages,
                kTokens, kTokens, 0,
                keys,
                1.0f / 16.0f,
                nullptr, nullptr,
                pages, 0,
                nullptr, nullptr, 0,
                static_cast<__nv_bfloat16*>(B.acc),
                static_cast<float*>(B.pm), static_cast<float*>(B.pl),
                nullptr, nullptr, nullptr);
            F_CHECK(cudaGetLastError());
        };

        const std::size_t k_n4 = ((std::size_t)kKCodeBytesPerPage * kKVHeads * pages) / 16;
        const std::size_t v_n4 = ((std::size_t)kVCodeBytesPerPage * kKVHeads * pages) / 16;
        const std::size_t s_n4 = s_bytes / 16;
        auto consume_fn = [&](cudaStream_t st) {
            consume_uint4_kernel<<<blocks, 256, 0, st>>>(
                static_cast<const uint4*>(B.k_codes), k_n4,
                static_cast<const uint4*>(B.v_codes), v_n4,
                static_cast<const uint4*>(B.scales), s_n4,
                static_cast<unsigned*>(B.consume_sink));
            F_CHECK(cudaGetLastError());
        };

        const double served_ms = time_kernel(served_fn, reps);
        const double consume_ms = time_kernel(consume_fn, reps);
        const double total_mb = (double)(k_n4 + v_n4 + s_n4) * 16.0 / 1e6;
        const double served_gbs = total_mb / (served_ms * 1e-3) / 1e3;
        const double consume_gbs = total_mb / (consume_ms * 1e-3) / 1e3;
        std::printf("%6s %8d %14.1f %12.4f %12.1f %14.4f %12.1f %8.3f\n",
                    names[gi], pages, total_mb, served_ms, served_gbs, consume_ms,
                    consume_gbs, consume_gbs / served_gbs);

        cudaFree(B.k_codes); cudaFree(B.v_codes); cudaFree(B.scales);
        cudaFree(B.block_table); cudaFree(B.q); cudaFree(B.pos); cudaFree(B.out);
        cudaFree(B.acc); cudaFree(B.pm); cudaFree(B.pl); cudaFree(B.consume_sink);
    }
    std::printf("# decision law: GO if ratio >= 1.5 at 80k; KILL if ratio ~ 1.0 (layout-bound)\n");
    return 0;
}
