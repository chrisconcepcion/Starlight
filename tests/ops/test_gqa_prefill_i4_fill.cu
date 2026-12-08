#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/device.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/gqa_attention_prefill_i4.cuh"
#include "ops/kernel/i4_kv_codec_host.h"
#include "ops/op_tester.h"

namespace {

using namespace starlight;
using namespace starlight::ops;

constexpr int kD         = 256;
constexpr int kGroups    = 4;
constexpr int kPageRows  = 64;
constexpr int kCodeRowB  = 128;

int failures = 0;

std::uint16_t f32_to_bf16_bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

constexpr unsigned kDivUp(unsigned a, unsigned b) { return (a + b - 1) / b; }

float input_value(int token, int head, int d) {
    const unsigned h =
        static_cast<unsigned>(token * 131 + head * 17 + d * 7 + 3) * 2654435761u;
    const float u = static_cast<float>(h % 2001) / 1000.0f - 1.0f;
    const float mag = 1.0f + static_cast<float>((token + head + d) % 5) * 0.75f;
    return u * mag;
}

template <typename Geometry>
int run_geometry(const char* gname) {
    int local = 0;
    constexpr int kKVHeads = Geometry::KVHeads;
    const int token_counts[] = {1, 7, 8, 63, 64, 65, 127, 128, 200};

    for (const int tokens : token_counts) {
        const int pages = tokens / kPageRows + 2;
        const std::size_t in_elems =
            static_cast<std::size_t>(tokens) * kKVHeads * kD;
        const std::size_t code_elems =
            static_cast<std::size_t>(pages) * kKVHeads * kPageRows * kCodeRowB;
        const std::size_t scale_elems =
            static_cast<std::size_t>(pages) * kKVHeads * kPageRows * kGroups;

        std::vector<std::uint16_t> h_k(in_elems), h_v(in_elems);
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < kKVHeads; ++h) {
                for (int d = 0; d < kD; ++d) {
                    const std::size_t i =
                        static_cast<std::size_t>(d) +
                        static_cast<std::size_t>(kD) *
                            (h + static_cast<std::size_t>(kKVHeads) * t);
                    h_k[i] = f32_to_bf16_bits(input_value(t, h, d));
                    h_v[i] = f32_to_bf16_bits(input_value(t + 977, h + 31, d + 5));
                }
            }
        }

        std::vector<std::int32_t> h_pos = {0};
        std::vector<std::int32_t> h_table(pages);
        for (int p = 0; p < pages; ++p) { h_table[p] = p; }

        for (int variant = 0; variant < 2; ++variant) {
            const char* vname = variant == 0 ? "generic" : "page";
            std::vector<std::uint8_t> h_ck(code_elems, 0xAA), h_cv(code_elems, 0xAA);
            std::vector<std::uint16_t> h_sk(scale_elems, 0xABCD),
                h_sv(scale_elems, 0xABCD);

            __nv_bfloat16* d_k = nullptr;
            __nv_bfloat16* d_v = nullptr;
            std::uint8_t* d_ck = nullptr;
            std::uint8_t* d_cv = nullptr;
            __half* d_sk = nullptr;
            __half* d_sv = nullptr;
            std::int32_t* d_pos = nullptr;
            std::int32_t* d_table = nullptr;
            CUDA_CHECK(cudaMalloc(&d_k, in_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_v, in_elems * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ck, code_elems));
            CUDA_CHECK(cudaMalloc(&d_cv, code_elems));
            CUDA_CHECK(cudaMalloc(&d_sk, scale_elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_sv, scale_elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_pos, sizeof(std::int32_t)));
            CUDA_CHECK(cudaMalloc(&d_table, pages * sizeof(std::int32_t)));
            CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), in_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), in_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ck, h_ck.data(), code_elems, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cv, h_cv.data(), code_elems, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sk, h_sk.data(), scale_elems * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sv, h_sv.data(), scale_elems * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), pages * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));

            const GqaPrefillDirectMetadata meta{d_table};
            if (variant == 0) {
                constexpr int kFillBlock = 256;
                constexpr int kFillWarps = kFillBlock / 32;
                const long long units =
                    static_cast<long long>(tokens) * kKVHeads * kGroups;
                const int grid =
                    static_cast<int>(kDivUp(static_cast<unsigned>(units),
                                            static_cast<unsigned>(kFillWarps)));
                gqa_attention_prefill_fill_i4_kernel<Geometry, GqaPrefillDirectMetadata>
                    <<<grid, kFillBlock>>>(d_k, d_v, d_pos, meta, d_ck, d_cv, d_sk,
                                           d_sv, tokens);
            } else {
                constexpr int kPageBlock = 256;
                constexpr int kTokensPerTile = 8;
                const int max_tiles =
                    static_cast<int>(kDivUp(static_cast<unsigned>(tokens + kTokensPerTile - 1),
                                            static_cast<unsigned>(kTokensPerTile)));
                const dim3 grid(static_cast<unsigned>(max_tiles),
                                static_cast<unsigned>(kKVHeads),
                                static_cast<unsigned>(kGroups));
                gqa_attention_prefill_fill_i4_page_kernel<Geometry, GqaPrefillDirectMetadata>
                    <<<grid, kPageBlock>>>(d_k, d_v, d_pos, meta, d_ck, d_cv, d_sk,
                                           d_sv, tokens);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_ck.data(), d_ck, code_elems, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cv.data(), d_cv, code_elems, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sk.data(), d_sk, scale_elems * sizeof(__half),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sv.data(), d_sv, scale_elems * sizeof(__half),
                                  cudaMemcpyDeviceToHost));
            cudaFree(d_k);
            cudaFree(d_v);
            cudaFree(d_ck);
            cudaFree(d_cv);
            cudaFree(d_sk);
            cudaFree(d_sv);
            cudaFree(d_pos);
            cudaFree(d_table);

            for (int t = 0; t < tokens && local == 0; ++t) {
                const int page = t >> 6, off = t & 63;
                for (int h = 0; h < kKVHeads && local == 0; ++h) {
                    for (int g = 0; g < kGroups && local == 0; ++g) {
                        float kv[kD / kGroups], vv[kD / kGroups];
                        for (int d = 0; d < kD / kGroups; ++d) {
                            const std::size_t i =
                                static_cast<std::size_t>(g * (kD / kGroups) + d) +
                                static_cast<std::size_t>(kD) *
                                    (h + static_cast<std::size_t>(kKVHeads) * t);
                            std::uint32_t kf = static_cast<std::uint32_t>(h_k[i]) << 16;
                            std::uint32_t vf = static_cast<std::uint32_t>(h_v[i]) << 16;
                            std::memcpy(&kv[d], &kf, sizeof(float));
                            std::memcpy(&vv[d], &vf, sizeof(float));
                        }
                        const i4_host::QuantizedGroup ek = i4_host::quantize_group(kv);
                        const i4_host::QuantizedGroup ev = i4_host::quantize_group(vv);
                        const std::size_t crow =
                            (static_cast<std::size_t>(h) +
                             static_cast<std::size_t>(kKVHeads) * page) *
                                kPageRows +
                            off;
                        const std::size_t code_base = crow * kCodeRowB + g * 32;
                        const std::size_t sc_base =
                            (crow * kGroups + g);
                        for (int b = 0; b < 32; ++b) {
                            if (h_ck[code_base + b] != ek.packed[b]) {
                                std::fprintf(stderr,
                                             "FAIL %s/%s tokens=%d t=%d h=%d g=%d "
                                             "kcode[%d]=0x%02x want 0x%02x\n",
                                             gname, vname, tokens, t, h, g, b,
                                             h_ck[code_base + b], ek.packed[b]);
                                ++local;
                                break;
                            }
                            if (h_cv[code_base + b] != ev.packed[b]) {
                                std::fprintf(stderr,
                                             "FAIL %s/%s tokens=%d t=%d h=%d g=%d "
                                             "vcode[%d]=0x%02x want 0x%02x\n",
                                             gname, vname, tokens, t, h, g, b,
                                             h_cv[code_base + b], ev.packed[b]);
                                ++local;
                                break;
                            }
                        }
                        if (h_sk[sc_base] != ek.scale_half) {
                            std::fprintf(stderr,
                                         "FAIL %s/%s tokens=%d t=%d h=%d g=%d "
                                         "kscale=0x%04x want 0x%04x\n",
                                         gname, vname, tokens, t, h, g, h_sk[sc_base],
                                         ek.scale_half);
                            ++local;
                        }
                        if (h_sv[sc_base] != ev.scale_half) {
                            std::fprintf(stderr,
                                         "FAIL %s/%s tokens=%d t=%d h=%d g=%d "
                                         "vscale=0x%04x want 0x%04x\n",
                                         gname, vname, tokens, t, h, g, h_sv[sc_base],
                                         ev.scale_half);
                            ++local;
                        }
                    }
                }
            }
            if (local == 0) {
                std::fprintf(stderr, "info: %s/%s tokens=%d PASS\n", gname, vname, tokens);
            }
        }
    }

    {
        const int tokens = 8;
        const int pages  = 2;
        const std::size_t in_elems =
            static_cast<std::size_t>(tokens) * kKVHeads * kD;
        const std::size_t code_elems =
            static_cast<std::size_t>(pages) * kKVHeads * kPageRows * kCodeRowB;
        const std::size_t scale_elems =
            static_cast<std::size_t>(pages) * kKVHeads * kPageRows * kGroups;
        std::vector<std::uint16_t> zk(in_elems, 0), zv(in_elems, 0);
        std::vector<std::uint8_t> ck(code_elems, 0xAA), cv(code_elems, 0xAA);
        std::vector<std::uint16_t> sk(scale_elems, 0xABCD), sv(scale_elems, 0xABCD);
        std::vector<std::int32_t> pos = {0}, table = {0, 1};
        __nv_bfloat16* d_k = nullptr;
        __nv_bfloat16* d_v = nullptr;
        std::uint8_t* d_ck = nullptr;
        std::uint8_t* d_cv = nullptr;
        __half* d_sk = nullptr;
        __half* d_sv = nullptr;
        std::int32_t* d_pos = nullptr;
        std::int32_t* d_table = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, in_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v, in_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ck, code_elems));
        CUDA_CHECK(cudaMalloc(&d_cv, code_elems));
        CUDA_CHECK(cudaMalloc(&d_sk, scale_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_sv, scale_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(&d_table, 2 * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMemcpy(d_k, zk.data(), in_elems * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, zv.data(), in_elems * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ck, ck.data(), code_elems, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cv, cv.data(), code_elems, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sk, sk.data(), scale_elems * sizeof(__half),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sv, sv.data(), scale_elems * sizeof(__half),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_table, table.data(), 2 * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
        const GqaPrefillDirectMetadata meta{d_table};
        const long long units = static_cast<long long>(tokens) * kKVHeads * kGroups;
        const int grid =
            static_cast<int>(kDivUp(static_cast<unsigned>(units), 8u));
        gqa_attention_prefill_fill_i4_kernel<Geometry, GqaPrefillDirectMetadata>
            <<<grid, 256>>>(d_k, d_v, d_pos, meta, d_ck, d_cv, d_sk, d_sv, tokens);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(
            cudaMemcpy(ck.data(), d_ck, code_elems, cudaMemcpyDeviceToHost));
        CUDA_CHECK(
            cudaMemcpy(cv.data(), d_cv, code_elems, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sk.data(), d_sk, scale_elems * sizeof(__half),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sv.data(), d_sv, scale_elems * sizeof(__half),
                              cudaMemcpyDeviceToHost));
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_ck);
        cudaFree(d_cv);
        cudaFree(d_sk);
        cudaFree(d_sv);
        cudaFree(d_pos);
        cudaFree(d_table);
        for (int t = 0; t < tokens && local == 0; ++t) {
            for (int h = 0; h < kKVHeads && local == 0; ++h) {
                const std::size_t crow =
                    (static_cast<std::size_t>(h) +
                     static_cast<std::size_t>(kKVHeads) * (t >> 6)) *
                        kPageRows +
                    (t & 63);
                for (int b = 0; b < 64 && local == 0; ++b) {
                    if (ck[crow * kCodeRowB + b] != 0 ||
                        cv[crow * kCodeRowB + b] != 0) {
                        std::fprintf(stderr, "FAIL %s zero-chunk nonzero code\n", gname);
                        ++local;
                    }
                }
                for (int g = 0; g < kGroups && local == 0; ++g) {
                    if (sk[crow * kGroups + g] != 0 || sv[crow * kGroups + g] != 0) {
                        std::fprintf(stderr, "FAIL %s zero-chunk nonzero scale\n", gname);
                        ++local;
                    }
                }
            }
        }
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
    run_geometry<Gqa27Geometry>("gqa27");
    run_geometry<Gqa27TpGeometry>("gqa27tp");
    if (failures == 0) { std::puts("ok"); }
    return failures == 0 ? 0 : 1;
}
