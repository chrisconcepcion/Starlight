#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ops/launcher/gqa_attention.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

namespace {

constexpr int kHeadDim     = 256;
constexpr int kQueryHeads  = 24;
constexpr int kKvHeads     = 4;
constexpr int kPage        = 64;

std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) { return static_cast<std::uint16_t>((u >> 16) | 0x40U); }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t x) {
    std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::size_t coff(int d, int slot, int h, int page) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(slot) +
                static_cast<std::size_t>(kPage) *
                    (static_cast<std::size_t>(h) + static_cast<std::size_t>(kKvHeads) * page));
}

int run_case(int tokens, int history, const char* label) {
    const int last_pos       = history + tokens - 1;
    const int logical_pages  = (last_pos / kPage) + 1;
    const int physical_pages = logical_pages;
    std::vector<std::int32_t> table(static_cast<std::size_t>(logical_pages));
    for (int page = 0; page < logical_pages; ++page) {
        table[static_cast<std::size_t>(page)] = logical_pages - 1 - page;
    }

    const std::size_t q_count = static_cast<std::size_t>(tokens) * kQueryHeads * kHeadDim;
    const std::size_t k_count = static_cast<std::size_t>(tokens) * kKvHeads * kHeadDim;
    std::vector<std::uint16_t> hq(q_count);
    std::vector<std::uint16_t> hk(k_count);
    std::vector<std::uint16_t> hv(k_count);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) {
        positions[static_cast<std::size_t>(t)] = history + t;
        for (int h = 0; h < kQueryHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                hq[(static_cast<std::size_t>(t) * kQueryHeads + h) * kHeadDim + d] =
                    f32_to_bf16(static_cast<float>(((t * 7 + h * 3 + d) % 29) - 14) * 0.01f);
            }
        }
        for (int h = 0; h < kKvHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                const std::size_t off =
                    (static_cast<std::size_t>(t) * kKvHeads + h) * kHeadDim + d;
                hk[off] = f32_to_bf16(static_cast<float>(((t * 11 + h * 5 + d) % 23) - 11) * 0.015f);
                hv[off] = f32_to_bf16(static_cast<float>(((t * 13 + h * 7 + d) % 31) - 15) * 0.02f);
            }
        }
    }

    const std::size_t cache_elems =
        static_cast<std::size_t>(kHeadDim) * kPage * kKvHeads * physical_pages;
    std::vector<std::uint16_t> hkp(cache_elems);
    std::vector<std::uint16_t> hvp(cache_elems);
    for (int pos = 0; pos < history; ++pos) {
        const int pp   = table[static_cast<std::size_t>(pos / kPage)];
        const int slot = pos % kPage;
        for (int h = 0; h < kKvHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                hkp[coff(d, slot, h, pp)] =
                    f32_to_bf16(static_cast<float>(((pos * 3 + h * 5 + d * 7) % 37) - 18) * 0.008f);
                hvp[coff(d, slot, h, pp)] =
                    f32_to_bf16(static_cast<float>(((pos * 5 + h * 3 + d * 11) % 41) - 20) * 0.009f);
            }
        }
    }

    std::uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dkp = nullptr, *dvp = nullptr,
                  *dout = nullptr, *dacc = nullptr;
    std::int32_t *dpos = nullptr, *drows = nullptr, *dtable = nullptr;
    float *dm = nullptr, *dl = nullptr;
    hipMalloc(&dq, hq.size() * 2);
    hipMalloc(&dk, hk.size() * 2);
    hipMalloc(&dv, hv.size() * 2);
    hipMalloc(&dkp, hkp.size() * 2);
    hipMalloc(&dvp, hvp.size() * 2);
    hipMalloc(&dout, hq.size() * 2);
    hipMalloc(&dpos, positions.size() * 4);
    hipMalloc(&drows, 4);
    hipMalloc(&dtable, table.size() * 4);
    const std::int32_t row = 0;
    hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dv, hv.data(), hv.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dkp, hkp.data(), hkp.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dvp, hvp.data(), hvp.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dpos, positions.data(), positions.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(drows, &row, 4, hipMemcpyHostToDevice);
    hipMemcpy(dtable, table.data(), table.size() * 4, hipMemcpyHostToDevice);

    Tensor q(dq, DType::BF16, {kHeadDim, kQueryHeads, tokens, 1});
    Tensor k(dk, DType::BF16, {kHeadDim, kKvHeads, tokens, 1});
    Tensor v(dv, DType::BF16, {kHeadDim, kKvHeads, tokens, 1});
    Tensor pos(dpos, DType::I32, {tokens});
    Tensor rows(drows, DType::I32, {1});
    Tensor out(dout, DType::BF16, {kHeadDim, kQueryHeads, tokens, 1});
    PagedKVBatchLayerView cache{};
    cache.k_pages = Tensor(dkp, DType::BF16, {kHeadDim, kPage, kKvHeads, physical_pages});
    cache.v_pages = Tensor(dvp, DType::BF16, {kHeadDim, kPage, kKvHeads, physical_pages});
    cache.block_tables =
        Tensor(dtable, DType::I32, {logical_pages, 1});
    cache.head_dim     = kHeadDim;
    cache.num_kv_heads = kKvHeads;
    cache.dtype        = DType::BF16;

    ops::GqaExecutionEnvelope env{};
    env.min_visible_keys = 1;
    env.max_visible_keys = static_cast<std::uint32_t>(last_pos + 1);
    const std::int32_t splits =
        ops::detail::gqa_attention_split_capacity(kQueryHeads, tokens, DType::BF16, env);
    hipMalloc(&dacc, static_cast<std::size_t>(kHeadDim) * kQueryHeads * tokens * splits * 2);
    hipMalloc(&dm, static_cast<std::size_t>(kQueryHeads) * tokens * splits * 4);
    hipMalloc(&dl, static_cast<std::size_t>(kQueryHeads) * tokens * splits * 4);
    Tensor partial_acc(dacc, DType::BF16, {kHeadDim, kQueryHeads, tokens, splits});
    Tensor partial_m(dm, DType::FP32, {kQueryHeads, tokens, splits});
    Tensor partial_l(dl, DType::FP32, {kQueryHeads, tokens, splits});
    Tensor empty{};

    ops::detail::gqa_attention_small_t_launch(q, k, v, pos, empty, rows, 0.0625f, cache, env, 0,
                                              tokens, partial_acc, partial_m, partial_l, out,
                                              nullptr);
    hipDeviceSynchronize();

    std::vector<std::uint16_t> hout(hq.size());
    hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost);

    std::size_t bad = 0;
    float max_abs   = 0.0f;
    for (int t = 0; t < tokens; ++t) {
        const int qpos = history + t;
        for (int qh = 0; qh < kQueryHeads; ++qh) {
            const int kvh = qh / 6;
            std::vector<float> scores(static_cast<std::size_t>(qpos + 1));
            float m = -INFINITY;
            for (int p = 0; p <= qpos; ++p) {
                float dot = 0.0f;
                for (int d = 0; d < kHeadDim; ++d) {
                    const float qv = bf16_to_f32(
                        hq[(static_cast<std::size_t>(t) * kQueryHeads + qh) * kHeadDim + d]);
                    float kval = 0.0f;
                    if (p >= history) {
                        const int nt = p - history;
                        kval         = bf16_to_f32(
                            hk[(static_cast<std::size_t>(nt) * kKvHeads + kvh) * kHeadDim + d]);
                    } else {
                        const int pp   = table[static_cast<std::size_t>(p / kPage)];
                        const int slot = p % kPage;
                        kval           = bf16_to_f32(hkp[coff(d, slot, kvh, pp)]);
                    }
                    dot += qv * kval;
                }
                scores[static_cast<std::size_t>(p)] = dot * 0.0625f;
                m                                   = std::max(m, scores[static_cast<std::size_t>(p)]);
            }
            float z = 0.0f;
            for (float s : scores) { z += std::exp(s - m); }
            for (int d = 0; d < kHeadDim; ++d) {
                float ref = 0.0f;
                for (int p = 0; p <= qpos; ++p) {
                    float vv = 0.0f;
                    if (p >= history) {
                        const int nt = p - history;
                        vv           = bf16_to_f32(
                            hv[(static_cast<std::size_t>(nt) * kKvHeads + kvh) * kHeadDim + d]);
                    } else {
                        const int pp   = table[static_cast<std::size_t>(p / kPage)];
                        const int slot = p % kPage;
                        vv             = bf16_to_f32(hvp[coff(d, slot, kvh, pp)]);
                    }
                    ref += std::exp(scores[static_cast<std::size_t>(p)] - m) / z * vv;
                }
                const float got = bf16_to_f32(
                    hout[(static_cast<std::size_t>(t) * kQueryHeads + qh) * kHeadDim + d]);
                const float err = std::abs(got - ref);
                max_abs         = std::max(max_abs, err);
                if (err > 0.003f) { ++bad; }
            }
        }
    }

    std::cout << (bad == 0 ? "PASS" : "FAIL") << " GQA split-KV " << label << " T=" << tokens
              << " history=" << history << " splits=" << splits << " bad=" << bad
              << " max_abs=" << max_abs << "\n";
    return bad == 0 ? 0 : 1;
}

}

int main() {
    int failures = 0;
    failures += run_case(1, 70, "T1-POS70");
    failures += run_case(1, 512, "T1-POS512");
    failures += run_case(4, 64, "T4-POS64");
    failures += run_case(4, 256, "T4-POS256");
    return failures == 0 ? 0 : 1;
}
