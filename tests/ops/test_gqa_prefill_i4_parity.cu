#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/device.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_prefill_bf16.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/gqa_attention_prefill_i4.cuh"
#include "ops/op_tester.h"

namespace {

using namespace starlight;
using namespace starlight::ops;

constexpr int kD        = 256;
constexpr int kGroups   = 4;
constexpr int kPageRows = 64;
constexpr float kScale  = 0.0625f;

constexpr double kRelL2 = 1.6e-1;
constexpr double kAbs   = 2.0;

int failures = 0;

std::uint16_t f32_to_bf16_bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float bf16_bits_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float input_value(int token, int head, int d, int salt) {
    const unsigned h =
        static_cast<unsigned>(token * 131 + head * 17 + d * 7 + salt) * 2654435761u;
    const float u = static_cast<float>(h % 2001) / 1000.0f - 1.0f;
    const float mag =
        1.0f + static_cast<float>((token + head + d + salt) % 5) * 0.75f;
    return u * mag;
}

float grid_value(int token, int head, int d, int salt) {
    const int v = (token * 64 + head * 16 + d + salt) % 15;
    return static_cast<float>(v - 7);
}

constexpr unsigned kDivUp(unsigned a, unsigned b) { return (a + b - 1) / b; }

template <typename Geometry>
int run_case(const char* gname, int tokens, int base_pos, bool exact) {
    const char* tag = exact ? "grid" : "rand";
    int local = 0;
    constexpr int kQHeads  = Geometry::QHeads;
    constexpr int kKVHeads = Geometry::KVHeads;
    const int total        = base_pos + tokens;
    const int pages        = total / kPageRows + 2;

    const std::size_t q_elems  = static_cast<std::size_t>(tokens) * kQHeads * kD;
    const std::size_t kv_elems = static_cast<std::size_t>(tokens) * kKVHeads * kD;
    const std::size_t b4_elems =
        static_cast<std::size_t>(pages) * kKVHeads * kPageRows * kD;
    const std::size_t code_elems =
        static_cast<std::size_t>(pages) * kKVHeads * kPageRows * (kD / 2);
    const std::size_t scale_elems =
        static_cast<std::size_t>(pages) * kKVHeads * kPageRows * kGroups;

    std::vector<std::uint16_t> h_q(q_elems), h_k(kv_elems), h_v(kv_elems);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < kQHeads; ++h) {
            for (int d = 0; d < kD; ++d) {
                h_q[static_cast<std::size_t>(d) + static_cast<std::size_t>(kD) *
                                                          (h + static_cast<std::size_t>(kQHeads) *
                                                                   t)] =
                    f32_to_bf16_bits(input_value(t, h, d, 11));
            }
        }
        for (int h = 0; h < kKVHeads; ++h) {
            for (int d = 0; d < kD; ++d) {
                const std::size_t i =
                    static_cast<std::size_t>(d) +
                    static_cast<std::size_t>(kD) *
                        (h + static_cast<std::size_t>(kKVHeads) * t);
                h_k[i] = (exact ? f32_to_bf16_bits(grid_value(t, h, d, 101)) : f32_to_bf16_bits(input_value(t, h, d, 101)));
                h_v[i] = (exact ? f32_to_bf16_bits(grid_value(t, h, d, 1001)) : f32_to_bf16_bits(input_value(t, h, d, 1001)));
            }
        }
    }
    std::vector<std::uint16_t> h_hk(static_cast<std::size_t>(base_pos) * kKVHeads * kD),
        h_hv(static_cast<std::size_t>(base_pos) * kKVHeads * kD);
    for (int t = 0; t < base_pos; ++t) {
        for (int h = 0; h < kKVHeads; ++h) {
            for (int d = 0; d < kD; ++d) {
                const std::size_t i =
                    static_cast<std::size_t>(d) +
                    static_cast<std::size_t>(kD) *
                        (h + static_cast<std::size_t>(kKVHeads) * t);
                h_hk[i] = (exact ? f32_to_bf16_bits(grid_value(t + 5000, h, d, 101)) : f32_to_bf16_bits(input_value(t + 5000, h, d, 101)));
                h_hv[i] = (exact ? f32_to_bf16_bits(grid_value(t + 5000, h, d, 1001)) : f32_to_bf16_bits(input_value(t + 5000, h, d, 1001)));
            }
        }
    }

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_hk = nullptr,
                  *d_hv = nullptr;
    __nv_bfloat16 *d_bk = nullptr, *d_bv = nullptr;
    std::uint8_t *d_ck = nullptr, *d_cv = nullptr;
    __half *d_sk = nullptr, *d_sv = nullptr;
    __nv_bfloat16 *d_o4 = nullptr, *d_ob = nullptr;
    std::int32_t *d_pos = nullptr, *d_pos0 = nullptr, *d_table = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bk, b4_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bv, b4_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ck, code_elems));
    CUDA_CHECK(cudaMalloc(&d_cv, code_elems));
    CUDA_CHECK(cudaMalloc(&d_sk, scale_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_sv, scale_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o4, q_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ob, q_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos0, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_table, pages * sizeof(std::int32_t)));
    if (!h_hk.empty()) {
        CUDA_CHECK(cudaMalloc(&d_hk, h_hk.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hv, h_hv.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_hk, h_hk.data(), h_hk.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hv, h_hv.data(), h_hv.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    std::vector<std::int32_t> h_table(pages), h_pos = {base_pos}, h_pos0 = {0};
    for (int p = 0; p < pages; ++p) { h_table[p] = p; }
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos0, h_pos0.data(), sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), pages * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bk, 0, b4_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_bv, 0, b4_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_ck, 0, code_elems));
    CUDA_CHECK(cudaMemset(d_cv, 0, code_elems));
    CUDA_CHECK(cudaMemset(d_sk, 0, scale_elems * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_sv, 0, scale_elems * sizeof(__half)));

    const GqaPrefillDirectMetadata meta{d_table};
    if (base_pos > 0) {
        const GqaPrefillDirectMetadata meta0{d_table};
        {
            constexpr int kBlock = kKVHeads == 4 ? 128 : 96;
            constexpr int kVec   = 8;
            const long long n =
                static_cast<long long>(base_pos) * kKVHeads * (kD / kVec);
            const int grid = static_cast<int>(kDivUp(static_cast<unsigned>(n),
                                                     static_cast<unsigned>(kBlock)));
            gqa_attention_prefill_fill_bf16_kernel<Geometry, GqaPrefillDirectMetadata>
                <<<grid, kBlock>>>(d_hk, d_hv, d_pos0, meta0, d_bk, d_bv, base_pos);
        }
        if (base_pos >= 128 && kKVHeads == 2) {
            constexpr int kTPT = 8;
            const int max_tiles = static_cast<int>(
                kDivUp(static_cast<unsigned>(base_pos + kTPT - 1),
                       static_cast<unsigned>(kTPT)));
            const dim3 grid(static_cast<unsigned>(max_tiles),
                            static_cast<unsigned>(kKVHeads),
                            static_cast<unsigned>(kGroups));
            gqa_attention_prefill_fill_i4_page_kernel<Geometry, GqaPrefillDirectMetadata>
                <<<grid, 256>>>(d_hk, d_hv, d_pos0, meta0, d_ck, d_cv, d_sk, d_sv,
                                 base_pos);
        } else {
            const long long units =
                static_cast<long long>(base_pos) * kKVHeads * kGroups;
            const int grid =
                static_cast<int>(kDivUp(static_cast<unsigned>(units), 8u));
            gqa_attention_prefill_fill_i4_kernel<Geometry, GqaPrefillDirectMetadata>
                <<<grid, 256>>>(d_hk, d_hv, d_pos0, meta0, d_ck, d_cv, d_sk, d_sv,
                                 base_pos);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    {
        constexpr int kBlock = kKVHeads == 4 ? 128 : 96;
        constexpr int kVec   = 8;
        const long long n =
            static_cast<long long>(tokens) * kKVHeads * (kD / kVec);
        const int grid = static_cast<int>(
            kDivUp(static_cast<unsigned>(n), static_cast<unsigned>(kBlock)));
        gqa_attention_prefill_fill_bf16_kernel<Geometry, GqaPrefillDirectMetadata>
            <<<grid, kBlock>>>(d_k, d_v, d_pos, meta, d_bk, d_bv, tokens);
    }
    if (tokens >= 128 && kKVHeads == 2) {
        constexpr int kTPT = 8;
        const int max_tiles = static_cast<int>(
            kDivUp(static_cast<unsigned>(tokens + kTPT - 1), static_cast<unsigned>(kTPT)));
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>(kKVHeads),
                        static_cast<unsigned>(kGroups));
        gqa_attention_prefill_fill_i4_page_kernel<Geometry, GqaPrefillDirectMetadata>
            <<<grid, 256>>>(d_k, d_v, d_pos, meta, d_ck, d_cv, d_sk, d_sv, tokens);
    } else {
        const long long units = static_cast<long long>(tokens) * kKVHeads * kGroups;
        const int grid =
            static_cast<int>(kDivUp(static_cast<unsigned>(units), 8u));
        gqa_attention_prefill_fill_i4_kernel<Geometry, GqaPrefillDirectMetadata>
            <<<grid, 256>>>(d_k, d_v, d_pos, meta, d_ck, d_cv, d_sk, d_sv, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFuncSetAttribute(gqa_attention_prefill_bf16_kernel<Geometry,
                                                                      GqaPrefillDirectMetadata>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kGqaPrefillSmemBytes));
    CUDA_CHECK(cudaFuncSetAttribute(gqa_attention_prefill_i4_kernel<Geometry,
                                                                    GqaPrefillDirectMetadata>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kGqaPrefillSmemBytes));
    const dim3 grid(static_cast<unsigned>(kDivUp(static_cast<unsigned>(tokens), 64u)),
                    static_cast<unsigned>(kQHeads), 1u);
    gqa_attention_prefill_bf16_kernel<Geometry, GqaPrefillDirectMetadata>
        <<<grid, kGqaPrefillThreads, kGqaPrefillSmemBytes>>>(d_q, d_bk, d_bv, meta,
                                                             d_pos, kScale, d_ob,
                                                             tokens);
    CUDA_CHECK(cudaGetLastError());
    gqa_attention_prefill_i4_kernel<Geometry, GqaPrefillDirectMetadata>
        <<<grid, kGqaPrefillThreads, kGqaPrefillSmemBytes>>>(
            d_q, d_ck, d_cv, d_sk, d_sv, meta, d_pos, kScale, d_o4, tokens);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint16_t> o4(q_elems), ob(q_elems);
    CUDA_CHECK(cudaMemcpy(o4.data(), d_o4, q_elems * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ob.data(), d_ob, q_elems * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost));
    for (auto p : {d_q, d_k, d_v, d_hk, d_hv, d_bk, d_bv, d_o4, d_ob}) {
        if (p != nullptr) { cudaFree(p); }
    }
    for (auto p : {d_pos, d_pos0, d_table}) {
        if (p != nullptr) { cudaFree(p); }
    }
    cudaFree(d_ck);
    cudaFree(d_cv);
    cudaFree(d_sk);
    cudaFree(d_sv);

    double num = 0.0, den = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < q_elems; ++i) {
        const double a = bf16_bits_to_f32(o4[i]);
        const double b = bf16_bits_to_f32(ob[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            std::fprintf(stderr, "FAIL %s T=%d B=%d: non-finite output\n", gname,
                         tokens, base_pos);
            ++local;
            break;
        }
        const double d = a - b;
        num += d * d;
        den += b * b;
        const double ad = std::fabs(d);
        if (ad > worst) { worst = ad; }
    }
    const double rel = std::sqrt(num / (den > 0 ? den : 1.0));
    const double rel_gate = exact ? 2e-3 : kRelL2;
    const double abs_gate = exact ? 5e-3 : kAbs;
    if (local == 0 && (rel > rel_gate || worst > abs_gate)) {
        std::fprintf(stderr, "FAIL %s/%s T=%d B=%d: rel-l2=%f worst-abs=%f\n", gname,
                     tag, tokens, base_pos, rel, worst);
        ++local;
    }
    if (local == 0) {
        std::fprintf(stderr, "info: %s/%s T=%d B=%d PASS rel-l2=%f worst-abs=%f\n",
                     gname, tag, tokens, base_pos, rel, worst);
    }
    failures += local;
    return local;
}

}

int main() {
    if (test::cuda_unavailable()) {
        std::puts("SKIP: no usable CUDA device");
        return 77;
    }
    run_case<Gqa27Geometry>("gqa27", 16, 0, true);
    run_case<Gqa27Geometry>("gqa27", 16, 0, false);
    run_case<Gqa27Geometry>("gqa27", 70, 0, false);
    run_case<Gqa27Geometry>("gqa27", 130, 100, false);
    run_case<Gqa27TpGeometry>("gqa27tp", 16, 0, true);
    run_case<Gqa27TpGeometry>("gqa27tp", 16, 0, false);
    run_case<Gqa27TpGeometry>("gqa27tp", 70, 0, false);
    run_case<Gqa27TpGeometry>("gqa27tp", 130, 100, false);
    if (failures == 0) { std::puts("ok"); }
    return failures == 0 ? 0 : 1;
}
