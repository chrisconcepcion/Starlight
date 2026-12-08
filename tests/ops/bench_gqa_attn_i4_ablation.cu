#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <vector>

#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/gqa_attention_prefill_i4.cuh"

using namespace starlight::ops;

namespace {
constexpr int kD        = 256;
constexpr int kGroups   = 4;
constexpr int kPageRows = 64;
constexpr float kScale  = 0.0625f;
constexpr int kTokens   = 512;

#define BENCH_CUDA_CHECK(x)                                                        \
    do {                                                                           \
        cudaError_t e_ = (x);                                                      \
        if (e_ != cudaSuccess) {                                                   \
            std::printf("CUDA fail %s at %d: %s\n", #x, __LINE__,                  \
                        cudaGetErrorString(e_));                                   \
            return 1;                                                              \
        }                                                                          \
    } while (0)

float input_value(int token, int head, int d, int salt) {
    const unsigned h =
        static_cast<unsigned>(token * 131 + head * 17 + d * 7 + salt) * 2654435761u;
    const float u = static_cast<float>(h % 2001) / 1000.0f - 1.0f;
    return u * (1.0f + static_cast<float>((token + head + d + salt) % 5) * 0.75f);
}

}

#include <cstring>

unsigned short to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<unsigned short>(u >> 16);
}

int main(int argc, char** argv) {
    const int base_pos = (argc > 1) ? std::atoi(argv[1]) : 9504;
    const int q_heads = Gqa27Geometry::QHeads;
    const int kv_heads = Gqa27Geometry::KVHeads;
    const int total = base_pos + kTokens;
    const int pages = total / kPageRows + 2;

    const std::size_t q_elems = (std::size_t)kTokens * q_heads * kD;
    const std::size_t kv_elems = (std::size_t)kTokens * kv_heads * kD;
    const std::size_t code_elems = (std::size_t)pages * kv_heads * kPageRows * (kD / 2);
    const std::size_t scale_elems = (std::size_t)pages * kv_heads * kPageRows * kGroups;

    std::vector<unsigned short> h_q(q_elems), h_k(kv_elems), h_v(kv_elems);
    for (int t = 0; t < kTokens; ++t)
        for (int h = 0; h < q_heads; ++h)
            for (int d = 0; d < kD; ++d)
                h_q[(std::size_t)d + (std::size_t)kD * (h + (std::size_t)q_heads * t)] =
                    to_bf16(input_value(t, h, d, 11));
    for (int t = 0; t < kTokens; ++t)
        for (int h = 0; h < kv_heads; ++h)
            for (int d = 0; d < kD; ++d) {
                const std::size_t i =
                    (std::size_t)d + (std::size_t)kD * (h + (std::size_t)kv_heads * t);
                h_k[i] = to_bf16(input_value(t, h, d, 101));
                h_v[i] = to_bf16(input_value(t, h, d, 1001));
            }

    __nv_bfloat16 *d_q, *d_o;
    std::uint8_t *d_ck, *d_cv;
    __half *d_sk, *d_sv;
    std::int32_t *d_pos, *d_table;
    BENCH_CUDA_CHECK(cudaMalloc(&d_q, q_elems * 2));
    BENCH_CUDA_CHECK(cudaMalloc(&d_o, q_elems * 2));
    BENCH_CUDA_CHECK(cudaMalloc(&d_ck, code_elems));
    BENCH_CUDA_CHECK(cudaMalloc(&d_cv, code_elems));
    BENCH_CUDA_CHECK(cudaMalloc(&d_sk, scale_elems * 2));
    BENCH_CUDA_CHECK(cudaMalloc(&d_sv, scale_elems * 2));
    BENCH_CUDA_CHECK(cudaMalloc(&d_pos, 4));
    BENCH_CUDA_CHECK(cudaMalloc(&d_table, (std::size_t)pages * 4));
    BENCH_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * 2, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemcpy(d_ck, h_k.data(), kv_elems / 2, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemcpy(d_cv, h_v.data(), kv_elems / 2, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemset(d_sk, 0, scale_elems * 2));
    BENCH_CUDA_CHECK(cudaMemset(d_sv, 0, scale_elems * 2));
    std::vector<std::int32_t> h_table(pages), h_pos = {base_pos};
    for (int p = 0; p < pages; ++p) h_table[p] = p;
    BENCH_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), 4, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), (std::size_t)pages * 4,
                                cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemset(d_ck, 0x88, code_elems));
    BENCH_CUDA_CHECK(cudaMemset(d_cv, 0x88, code_elems));

    const GqaPrefillDirectMetadata meta{d_table};
    BENCH_CUDA_CHECK(cudaFuncSetAttribute(
        gqa_attention_prefill_i4_kernel<Gqa27Geometry, GqaPrefillDirectMetadata>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
    const dim3 grid(kTokens / 64u, (unsigned)q_heads, 1u);

    auto launch = [&]() {
        gqa_attention_prefill_i4_kernel<Gqa27Geometry, GqaPrefillDirectMetadata>
            <<<grid, kGqaPrefillThreads, kGqaPrefillSmemBytes>>>(
                (const __nv_bfloat16*)d_q, d_ck, d_cv, d_sk, d_sv, meta, d_pos,
                kScale, d_o, kTokens);
    };
    launch();
    BENCH_CUDA_CHECK(cudaGetLastError());
    BENCH_CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < 30; ++r) launch();
    cudaEventRecord(e1);
    BENCH_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("ABLATION base_pos=%d ctx=%d: %.1f us/call\n", base_pos,
                base_pos + kTokens, ms * 1000.f / 30.f);
    return 0;
}
