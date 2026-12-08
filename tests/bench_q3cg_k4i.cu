#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"
#include "ops/launcher/gqa_attention.h"
#include "kvarn_k4i_fork.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::ops::detail;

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

#define F_CHECK(x)                                                                     \
    do {                                                                               \
        auto e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                       \
            std::printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__);    \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct Buffers {
    void* k_codes = nullptr; void* v_codes = nullptr; void* scales = nullptr;
    void* block_table = nullptr; void* q = nullptr; void* pos = nullptr;
    void* acc = nullptr; void* pm = nullptr; void* pl = nullptr;
};

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double time_kernel(std::function<void(cudaStream_t)> fn, int reps) {
    cudaEvent_t t0, t1;
    F_CHECK(cudaEventCreate(&t0)); F_CHECK(cudaEventCreate(&t1));
    for (int i = 0; i < 3; ++i) fn(nullptr);
    F_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        F_CHECK(cudaEventRecord(t0)); fn(nullptr); F_CHECK(cudaEventRecord(t1));
        F_CHECK(cudaEventSynchronize(t1));
        float f = 0; F_CHECK(cudaEventElapsedTime(&f, t0, t1)); ms.push_back(f);
    }
    F_CHECK(cudaEventDestroy(t0)); F_CHECK(cudaEventDestroy(t1));
    return median_of(ms);
}

template <class KernelPtr>
double run_and_time(KernelPtr kern, const Buffers& B, int pages, int splits, int keys, int reps,
                    double kv_mb, const char* name, unsigned char* ref, std::size_t ref_bytes) {
    F_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    double ms = time_kernel(
        [&](cudaStream_t st) {
            kern<<<dim3(kKVHeads, splits, 1), kThreads, kSmem, st>>>(
                static_cast<const __nv_bfloat16*>(B.q),
                static_cast<const std::int32_t*>(B.pos),
                static_cast<const std::uint8_t*>(B.k_codes),
                static_cast<const std::uint8_t*>(B.v_codes),
                static_cast<const float*>(B.scales),
                kScalesPerTile, pages,
                static_cast<const std::int32_t*>(B.block_table),
                nullptr, nullptr, pages,
                kTokens, kTokens, 0,
                keys, 1.0f / 16.0f,
                nullptr, nullptr, pages, 0,
                nullptr, nullptr, 0,
                static_cast<__nv_bfloat16*>(B.acc),
                static_cast<float*>(B.pm), static_cast<float*>(B.pl),
                nullptr, nullptr, nullptr);
            F_CHECK(cudaGetLastError());
        },
        reps);
    if (ref != nullptr) {
        std::vector<unsigned char> got(ref_bytes);
        F_CHECK(cudaMemcpy(got.data(), B.acc, ref_bytes, cudaMemcpyDeviceToHost));
        std::size_t diffs = 0;
        for (std::size_t i = 0; i < ref_bytes; ++i) diffs += (got[i] != ref[i]);
        std::printf("  %-8s %12.4f ms %10.1f GB/s   acc byte-diffs vs ref: %zu/%zu\n", name, ms,
                    kv_mb / ms, diffs, ref_bytes);
    } else {
        std::printf("  %-8s %12.4f ms %10.1f GB/s\n", name, ms, kv_mb / ms);
    }
    return ms;
}

}

int main() {
    const int reps = [] { const char* e = std::getenv("REPS"); return e ? std::atoi(e) : 5; }();
    F_CHECK(cudaSetDevice(0));
    std::mt19937 rng(12345);
    const int geometries[] = {157, 1250, 2500};
    const char* names[] = {"10k", "80k", "160k"};

    auto* served = gqa_decode_slice6_kvarn_k5v4_kernel<Gqa27TpGeometry, 4, 4, false, false, 0, 4>;
    auto* forked = gqa_decode_slice6_kvarn_k5v4_kernel_k4i<Gqa27TpGeometry, 4, 4, false, false, 0, 4>;

    std::printf("# k4i gate harness: served vs fork (v1 = renames; gate1 = byte-exact + parity)\n");
    for (int gi = 0; gi < 3; ++gi) {
        const int pages = geometries[gi];
        const int keys = pages * 64;
        const std::size_t s_bytes = (std::size_t)kScalesPerTile * 4 * kKVHeads * pages;
        const double kv_mb =
            (double)pages * kKVHeads * (kKCodeBytesPerPage + kVCodeBytesPerPage) / 1048576.0 +
            (double)s_bytes / 1048576.0;
        Buffers B;
        F_CHECK(cudaMalloc(&B.k_codes, (std::size_t)kKCodeBytesPerPage * kKVHeads * pages));
        F_CHECK(cudaMalloc(&B.v_codes, (std::size_t)kVCodeBytesPerPage * kKVHeads * pages));
        F_CHECK(cudaMalloc(&B.scales, s_bytes));
        F_CHECK(cudaMalloc(&B.block_table, (std::size_t)pages * 4));
        F_CHECK(cudaMalloc(&B.q, (std::size_t)kD * kQHeads * kTokens * 2));
        F_CHECK(cudaMalloc(&B.pos, kTokens * 4));
        F_CHECK(cudaMemset(B.k_codes, 0x5a, (std::size_t)kKCodeBytesPerPage * kKVHeads * pages));
        F_CHECK(cudaMemset(B.v_codes, 0x5a, (std::size_t)kVCodeBytesPerPage * kKVHeads * pages));
        {
            std::vector<float> s(s_bytes / 4, 1.0f);
            F_CHECK(cudaMemcpy(B.scales, s.data(), s_bytes, cudaMemcpyHostToDevice));
        }
        {
            std::vector<std::int32_t> bt(pages);
            for (int i = 0; i < pages; ++i) bt[i] = i;
            F_CHECK(cudaMemcpy(B.block_table, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
        }
        {
            std::vector<__nv_bfloat16> q((std::size_t)kD * kQHeads * kTokens);
            for (auto& b : q) b = __float2bfloat16((float)(rng() % 2000) / 1000.0f - 1.0f);
            F_CHECK(cudaMemcpy(B.q, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
        }
        {
            std::vector<std::int32_t> pos(kTokens, keys - 1);
            F_CHECK(cudaMemcpy(B.pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
        }
        const GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(keys),
                                            static_cast<std::uint32_t>(keys)};
        const int splits = gqa_attention_split_capacity(kQHeads, kTokens, DType::BF16, envelope);
        const std::size_t slots = (std::size_t)kTokens * kQHeads * splits;
        F_CHECK(cudaMalloc(&B.acc, slots * kD * 2));
        F_CHECK(cudaMalloc(&B.pm, slots * 4));
        F_CHECK(cudaMalloc(&B.pl, slots * 4));
        const std::size_t acc_bytes = slots * kD * 2;

        std::printf("geo=%s pages=%d splits=%d kv_bytes=%.1fMB\n", names[gi], pages, splits, kv_mb);
        run_and_time(served, B, pages, splits, keys, reps, kv_mb, "SERVED", nullptr, 0);
        {
            std::vector<unsigned char> ref(acc_bytes);
            F_CHECK(cudaMemcpy(ref.data(), B.acc, acc_bytes, cudaMemcpyDeviceToHost));
            run_and_time(forked, B, pages, splits, keys, reps, kv_mb, "FORK", ref.data(), acc_bytes);
        }
        cudaFree(B.k_codes); cudaFree(B.v_codes); cudaFree(B.scales); cudaFree(B.block_table);
        cudaFree(B.q); cudaFree(B.pos); cudaFree(B.acc); cudaFree(B.pm); cudaFree(B.pl);
    }
    return 0;
}
