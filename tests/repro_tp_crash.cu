#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_decode_slice3_i8.cuh"

using namespace starlight::ops;

int main(int argc, char** argv) {
    using Geom = Gqa27TpGeometry;
    constexpr int D = 256;
    constexpr int KVHeads = Geom::KVHeads;
    constexpr int QHeads  = Geom::QHeads;
    constexpr int Groups  = Geom::GroupSize;
    constexpr int PageKeys = 64;
    int ctx = argc > 1 ? std::atoi(argv[1]) : 4096;
    int tokens = argc > 2 ? std::atoi(argv[2]) : 1;
    constexpr int WC = 4;
    int append = argc > 4 ? std::atoi(argv[4]) : 0;

    const int window = ctx;
    int target = window <= 4096 ? 64 / Geom::DecodeSplitScale : 480 / Geom::DecodeSplitScale;
    int splits = (window + target - 1) / target;
    const int kMinSplits = 4 * Geom::DecodeSplitScale;
    if (splits < kMinSplits) splits = kMinSplits;
    if (splits > Geom::DecodeSplits) splits = Geom::DecodeSplits;

    const int pos0 = argc > 5 ? std::atoi(argv[5]) : ctx - tokens;
    const int num_pages = (ctx + PageKeys) / PageKeys;
    const std::size_t N = (std::size_t)num_pages * KVHeads * PageKeys;
    std::mt19937_64 rng(0xC0FFEEULL);
    std::uniform_int_distribution<int> di(-8, 8);

    std::vector<std::int8_t> ck(N * D), cv(N * D);
    std::vector<__half> ks(N * Groups), vs(N * Groups);
    for (auto& x : ck) x = (std::int8_t)di(rng);
    for (auto& x : cv) x = (std::int8_t)di(rng);
    for (auto& x : ks) x = __float2half(0.01f + (di(rng) & 3) * 0.01f);
    for (auto& x : vs) x = __float2half(0.01f + (di(rng) & 3) * 0.01f);
    std::vector<__nv_bfloat16> q((std::size_t)tokens * QHeads * D);
    for (auto& x : q) x = __float2bfloat16(0.05f * di(rng));
    std::vector<__nv_bfloat16> in_k((std::size_t)KVHeads * D * tokens), in_v((std::size_t)KVHeads * D * tokens);
    for (auto& x : in_k) x = __float2bfloat16(0.05f * di(rng));
    for (auto& x : in_v) x = __float2bfloat16(0.05f * di(rng));
    std::vector<std::int32_t> bt(num_pages);
    for (int p = 0; p < num_pages; ++p) bt[p] = p;
    std::vector<std::int32_t> tr(1, 0);
    std::vector<std::int32_t> pos(tokens);
    for (int t = 0; t < tokens; ++t) pos[t] = pos0 + t;

    const std::size_t ns = (std::size_t)splits;
    std::vector<__nv_bfloat16> acc((std::size_t)tokens * QHeads * ns * D);
    std::vector<float> m((std::size_t)tokens * QHeads * ns), l((std::size_t)tokens * QHeads * ns);

    std::int8_t *d_ck, *d_cv; __half *d_ks, *d_vs;
    __nv_bfloat16 *d_q, *d_in_k, *d_in_v, *d_acc;
    std::int32_t *d_bt, *d_tr, *d_pos; float *d_m, *d_l;
    cudaMalloc(&d_ck, ck.size()); cudaMalloc(&d_cv, cv.size());
    cudaMalloc(&d_ks, ks.size() * 2); cudaMalloc(&d_vs, vs.size() * 2);
    cudaMalloc(&d_q, q.size() * 2);
    cudaMalloc(&d_in_k, in_k.size() * 2); cudaMalloc(&d_in_v, in_v.size() * 2);
    cudaMalloc(&d_acc, acc.size() * 2);
    cudaMalloc(&d_bt, bt.size() * 4); cudaMalloc(&d_tr, tr.size() * 4); cudaMalloc(&d_pos, pos.size() * 4);
    cudaMalloc(&d_m, m.size() * 4); cudaMalloc(&d_l, l.size() * 4);
    cudaMemcpy(d_ck, ck.data(), ck.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cv, cv.data(), cv.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in_k, in_k.data(), in_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in_v, in_v.data(), in_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tr, tr.data(), tr.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);

    const dim3 grid(KVHeads, splits, 1);
    constexpr int smem = kI8UnifiedSmemBytes<64, 32, 4, 64>;
    const float scale = 0.0625f;
    std::printf("ctx=%d tokens=%d wc=%d splits=%d pos0=%d smem=%d\n", ctx, tokens, WC, splits, pos0, smem);

    if (append) {
        GqaAppendInput input{static_cast<const __nv_bfloat16*>(d_in_k),
                             static_cast<const __nv_bfloat16*>(d_in_v)};
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<Geom, 1, WC, false, false, GqaAppendInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        gqa_decode_slice3_i8_kernel<Geom, 1, WC, false, false, GqaAppendInput>
            <<<grid, WC * 32, smem>>>(
                d_q, input, d_pos, d_ck, d_cv, d_ks, d_vs, d_bt, nullptr, d_tr, num_pages,
                1, 1, 0, num_pages * PageKeys, scale, d_acc, d_m, d_l);
    } else if (tokens == 1) {
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<Geom, 1, WC, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        gqa_decode_slice3_i8_kernel<Geom, 1, WC, false, false, GqaCachedInput>
            <<<grid, WC * 32, smem>>>(
                d_q, GqaCachedInput{}, d_pos, d_ck, d_cv, d_ks, d_vs, d_bt, nullptr, d_tr,
                num_pages, 1, 1, 0, num_pages * PageKeys, scale, d_acc, d_m, d_l);
    } else if (tokens == 4) {
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<Geom, 4, WC, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        gqa_decode_slice3_i8_kernel<Geom, 4, WC, false, false, GqaCachedInput>
            <<<grid, WC * 32, smem>>>(
                d_q, GqaCachedInput{}, d_pos, d_ck, d_cv, d_ks, d_vs, d_bt, nullptr, d_tr,
                num_pages, 4, 4, 0, num_pages * PageKeys, scale, d_acc, d_m, d_l);
    } else if (tokens == 5) {
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<Geom, 5, WC, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        gqa_decode_slice3_i8_kernel<Geom, 5, WC, false, false, GqaCachedInput>
            <<<grid, WC * 32, smem>>>(
                d_q, GqaCachedInput{}, d_pos, d_ck, d_cv, d_ks, d_vs, d_bt, nullptr, d_tr,
                num_pages, 5, 5, 0, num_pages * PageKeys, scale, d_acc, d_m, d_l);
    } else if (tokens == 6) {
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<Geom, 6, WC, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        gqa_decode_slice3_i8_kernel<Geom, 6, WC, false, false, GqaCachedInput>
            <<<grid, WC * 32, smem>>>(
                d_q, GqaCachedInput{}, d_pos, d_ck, d_cv, d_ks, d_vs, d_bt, nullptr, d_tr,
                num_pages, 6, 6, 0, num_pages * PageKeys, scale, d_acc, d_m, d_l);
    }
    auto e = cudaDeviceSynchronize();
    std::printf("result: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess ? 0 : 1;
}
