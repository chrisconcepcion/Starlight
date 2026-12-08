#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ops/launcher/gqa_attention.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;

namespace {

constexpr int kHeadDim = 256;
constexpr int kQueryHeads = 24;
constexpr int kKvHeads = 4;
constexpr int kPageTokens = 64;
constexpr int kMaxTokens = 512;
constexpr int kPages = kMaxTokens / kPageTokens;

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_to_f32(std::uint16_t value) {
    std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::size_t cache_offset(int d, int slot, int head, int page) {
    return static_cast<std::size_t>(d) + static_cast<std::size_t>(kHeadDim) *
        (static_cast<std::size_t>(slot) + static_cast<std::size_t>(kPageTokens) *
        (static_cast<std::size_t>(head) + static_cast<std::size_t>(kKvHeads) * page));
}

void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

}

int main() {
    const std::array<int, kPages> page_table{{1, 4, 7, 2, 5, 0, 3, 6}};
    std::vector<std::int32_t> positions(kMaxTokens);
    std::vector<std::uint16_t> query(
        static_cast<std::size_t>(kMaxTokens) * kQueryHeads * kHeadDim);
    std::vector<std::uint16_t> key(
        static_cast<std::size_t>(kMaxTokens) * kKvHeads * kHeadDim);
    std::vector<std::uint16_t> value(key.size());
    for (int token = 0; token < kMaxTokens; ++token) {
        positions[token] = token;
        for (int head = 0; head < kQueryHeads; ++head) {
            for (int d = 0; d < kHeadDim; ++d) {
                query[(static_cast<std::size_t>(token) * kQueryHeads + head) * kHeadDim + d] =
                    f32_to_bf16(static_cast<float>(
                        (token * 5 + head * 7 + d * 3) % 43 - 21) * 0.006f);
            }
        }
        for (int head = 0; head < kKvHeads; ++head) {
            for (int d = 0; d < kHeadDim; ++d) {
                const std::size_t offset =
                    (static_cast<std::size_t>(token) * kKvHeads + head) * kHeadDim + d;
                key[offset] = f32_to_bf16(static_cast<float>(
                    (token * 11 + head * 5 + d * 7) % 47 - 23) * 0.005f);
                value[offset] = f32_to_bf16(static_cast<float>(
                    (token * 13 + head * 3 + d * 9) % 53 - 26) * 0.007f);
            }
        }
    }

    const std::size_t cache_elements =
        static_cast<std::size_t>(kHeadDim) * kPageTokens * kKvHeads * kPages;
    std::uint16_t *d_query = nullptr, *d_key = nullptr, *d_value = nullptr;
    std::uint16_t *d_k_pages = nullptr, *d_v_pages = nullptr, *d_output = nullptr;
    std::int32_t *d_positions = nullptr, *d_table_row = nullptr, *d_page_table = nullptr;
    hip_check(hipMalloc(&d_query, query.size() * 2), "allocate query");
    hip_check(hipMalloc(&d_key, key.size() * 2), "allocate key");
    hip_check(hipMalloc(&d_value, value.size() * 2), "allocate value");
    hip_check(hipMalloc(&d_k_pages, cache_elements * 2), "allocate K cache");
    hip_check(hipMalloc(&d_v_pages, cache_elements * 2), "allocate V cache");
    hip_check(hipMalloc(&d_output, query.size() * 2), "allocate output");
    hip_check(hipMalloc(&d_positions, positions.size() * 4), "allocate positions");
    hip_check(hipMalloc(&d_table_row, 4), "allocate table row");
    hip_check(hipMalloc(&d_page_table, page_table.size() * 4), "allocate page table");
    hip_check(hipMemcpy(d_query, query.data(), query.size() * 2, hipMemcpyHostToDevice),
              "copy query");
    hip_check(hipMemcpy(d_key, key.data(), key.size() * 2, hipMemcpyHostToDevice), "copy key");
    hip_check(hipMemcpy(d_value, value.data(), value.size() * 2, hipMemcpyHostToDevice),
              "copy value");
    hip_check(hipMemcpy(d_positions, positions.data(), positions.size() * 4,
                        hipMemcpyHostToDevice), "copy positions");
    const std::int32_t table_row = 0;
    hip_check(hipMemcpy(d_table_row, &table_row, 4, hipMemcpyHostToDevice), "copy table row");
    hip_check(hipMemcpy(d_page_table, page_table.data(), page_table.size() * 4,
                        hipMemcpyHostToDevice), "copy page table");

    PagedKVBatchLayerView cache{};
    cache.k_pages = Tensor(d_k_pages, DType::BF16,
                           {kHeadDim, kPageTokens, kKvHeads, kPages});
    cache.v_pages = Tensor(d_v_pages, DType::BF16,
                           {kHeadDim, kPageTokens, kKvHeads, kPages});
    cache.block_tables = Tensor(d_page_table, DType::I32, {kPages, 1});
    cache.head_dim = kHeadDim;
    cache.num_kv_heads = kKvHeads;
    cache.dtype = DType::BF16;
    Tensor rows(d_table_row, DType::I32, {1});
    Tensor empty{};
    std::size_t total_bad = 0;

    const auto run_case = [&](int tokens) {
        hip_check(hipMemset(d_k_pages, 0xff, cache_elements * 2), "clear K cache");
        hip_check(hipMemset(d_v_pages, 0xff, cache_elements * 2), "clear V cache");
        hip_check(hipMemset(d_output, 0xff,
                            static_cast<std::size_t>(tokens) * kQueryHeads * kHeadDim * 2),
                  "clear output");
        Tensor q(d_query, DType::BF16, {kHeadDim, kQueryHeads, tokens, 1});
        Tensor k(d_key, DType::BF16, {kHeadDim, kKvHeads, tokens, 1});
        Tensor v(d_value, DType::BF16, {kHeadDim, kKvHeads, tokens, 1});
        Tensor pos(d_positions, DType::I32, {tokens});
        Tensor out(d_output, DType::BF16, {kHeadDim, kQueryHeads, tokens, 1});
        starlight::ops::GqaExecutionEnvelope envelope{};
        envelope.min_visible_keys = 1;
        envelope.max_visible_keys = tokens;
        Tensor partial_acc{}, partial_m{}, partial_l{};
        starlight::ops::detail::gqa_attention_small_t_launch(
            q, k, v, pos, empty, rows, 0.0625f, cache, envelope, 0, tokens,
            partial_acc, partial_m, partial_l, out, nullptr);
        hip_check(hipDeviceSynchronize(), "synchronize GQA prefill");

        std::vector<std::uint16_t> k_cache(cache_elements);
        std::vector<std::uint16_t> v_cache(cache_elements);
        std::vector<std::uint16_t> output(
            static_cast<std::size_t>(tokens) * kQueryHeads * kHeadDim);
        hip_check(hipMemcpy(k_cache.data(), d_k_pages, cache_elements * 2,
                            hipMemcpyDeviceToHost), "read K cache");
        hip_check(hipMemcpy(v_cache.data(), d_v_pages, cache_elements * 2,
                            hipMemcpyDeviceToHost), "read V cache");
        hip_check(hipMemcpy(output.data(), d_output, output.size() * 2,
                            hipMemcpyDeviceToHost), "read output");

        std::size_t append_bad = 0;
        for (int token = 0; token < tokens; ++token) {
            const int page = page_table[token / kPageTokens];
            for (int head = 0; head < kKvHeads; ++head) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const std::size_t source =
                        (static_cast<std::size_t>(token) * kKvHeads + head) * kHeadDim + d;
                    const std::size_t destination =
                        cache_offset(d, token % kPageTokens, head, page);
                    append_bad += k_cache[destination] != key[source];
                    append_bad += v_cache[destination] != value[source];
                }
            }
        }

        std::array<int, 3> token_samples{{0, tokens / 2, tokens - 1}};
        constexpr std::array<int, 4> head_samples{{0, 5, 6, 23}};
        constexpr std::array<int, 5> dim_samples{{0, 1, 63, 127, 255}};
        std::size_t output_bad = 0;
        float max_abs = 0.0f;
        for (int token : token_samples) {
            for (int q_head : head_samples) {
                const int kv_head = q_head / 6;
                std::vector<float> scores(token + 1);
                float maximum = -INFINITY;
                for (int key_token = 0; key_token <= token; ++key_token) {
                    float dot = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) {
                        dot = std::fma(
                            bf16_to_f32(query[(static_cast<std::size_t>(token) * kQueryHeads +
                                               q_head) * kHeadDim + d]),
                            bf16_to_f32(key[(static_cast<std::size_t>(key_token) * kKvHeads +
                                             kv_head) * kHeadDim + d]), dot);
                    }
                    scores[key_token] = dot * 0.0625f;
                    maximum = std::max(maximum, scores[key_token]);
                }
                float denominator = 0.0f;
                for (float score : scores) denominator += std::exp(score - maximum);
                for (int d : dim_samples) {
                    float reference = 0.0f;
                    for (int key_token = 0; key_token <= token; ++key_token) {
                        reference += std::exp(scores[key_token] - maximum) / denominator *
                            bf16_to_f32(value[(static_cast<std::size_t>(key_token) * kKvHeads +
                                               kv_head) * kHeadDim + d]);
                    }
                    const float actual = bf16_to_f32(
                        output[(static_cast<std::size_t>(token) * kQueryHeads + q_head) *
                               kHeadDim + d]);
                    const float error = std::abs(actual - reference);
                    max_abs = std::max(max_abs, error);
                    if (!std::isfinite(actual) || error > 0.0125f) {
                        if (output_bad < 8) {
                            std::cerr << "GQA mismatch T=" << tokens << " token=" << token
                                      << " q_head=" << q_head << " d=" << d
                                      << " got=" << actual << " ref=" << reference
                                      << " abs=" << error << "\n";
                        }
                        ++output_bad;
                    }
                }
            }
        }
        std::cout << ((append_bad == 0 && output_bad == 0) ? "PASS" : "FAIL")
                  << " GQA prefill BF16 T=" << tokens << " append_bad=" << append_bad
                  << " output_bad=" << output_bad << " max_abs=" << max_abs << "\n";
        total_bad += append_bad + output_bad;
    };

    run_case(4);
    run_case(25);
    run_case(32);
    run_case(128);
    run_case(512);

    hip_check(hipFree(d_query), "free query");
    hip_check(hipFree(d_key), "free key");
    hip_check(hipFree(d_value), "free value");
    hip_check(hipFree(d_k_pages), "free K cache");
    hip_check(hipFree(d_v_pages), "free V cache");
    hip_check(hipFree(d_output), "free output");
    hip_check(hipFree(d_positions), "free positions");
    hip_check(hipFree(d_table_row), "free table row");
    hip_check(hipFree(d_page_table), "free page table");
    return total_bad == 0 ? 0 : 1;
}
