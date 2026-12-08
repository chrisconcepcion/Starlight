#pragma once

#include <cstddef>
#include <cstdint>

#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"

namespace starlight::ops::detail {

struct Q2MmaPrefillGeometry {
    std::int32_t n;
    std::int32_t k;
};

constexpr Q2MmaPrefillGeometry kQ2MmaPrefillCatalog[] = {
    {2048, 5120},
    {3072, 5120},
};

constexpr std::size_t kQ2MmaPrefillCatalogSize =
    sizeof(kQ2MmaPrefillCatalog) / sizeof(kQ2MmaPrefillCatalog[0]);

constexpr bool q2_mma_prefill_catalog_is_closed() noexcept {
    if (kQ2MmaPrefillCatalogSize != 2) { return false; }
    for (std::size_t i = 0; i < kQ2MmaPrefillCatalogSize; ++i) {
        if (kQ2MmaPrefillCatalog[i].k != 5120) { return false; }
        if (kQ2MmaPrefillCatalog[i].k % 64 != 0) { return false; }
        if (kQ2MmaPrefillCatalog[i].n != 2048 && kQ2MmaPrefillCatalog[i].n != 3072) {
            return false;
        }
        for (std::size_t j = i + 1; j < kQ2MmaPrefillCatalogSize; ++j) {
            if (kQ2MmaPrefillCatalog[i].n == kQ2MmaPrefillCatalog[j].n &&
                kQ2MmaPrefillCatalog[i].k == kQ2MmaPrefillCatalog[j].k) { return false; }
        }
    }
    return true;
}
static_assert(q2_mma_prefill_catalog_is_closed(), "q2 mma catalog must stay closed+exact");

struct Q2MmaVerifyGeometry {
    std::int32_t n;
    std::int32_t k;
};

constexpr Q2MmaVerifyGeometry kQ2MmaC128VerifyCatalog[] = {
    {4096, 5120},
    {2048, 5120},
    {12288, 5120},
    {6144, 5120},
};

constexpr std::size_t kQ2MmaC128VerifyCatalogSize =
    sizeof(kQ2MmaC128VerifyCatalog) / sizeof(kQ2MmaC128VerifyCatalog[0]);

constexpr bool q2_mma_c128_verify_catalog_is_closed() noexcept {
    if (kQ2MmaC128VerifyCatalogSize != 4) { return false; }
    for (std::size_t i = 0; i < kQ2MmaC128VerifyCatalogSize; ++i) {
        if (kQ2MmaC128VerifyCatalog[i].k != 5120) { return false; }
        if (kQ2MmaC128VerifyCatalog[i].n % 64 != 0) { return false; }
        if (kQ2MmaC128VerifyCatalog[i].n != 4096 && kQ2MmaC128VerifyCatalog[i].n != 2048 &&
            kQ2MmaC128VerifyCatalog[i].n != 12288 && kQ2MmaC128VerifyCatalog[i].n != 6144) {
            return false;
        }
        for (std::size_t j = i + 1; j < kQ2MmaC128VerifyCatalogSize; ++j) {
            if (kQ2MmaC128VerifyCatalog[i].n == kQ2MmaC128VerifyCatalog[j].n) { return false; }
        }
    }
    return true;
}
static_assert(q2_mma_c128_verify_catalog_is_closed(),
              "q2 C128 VERIFY catalog must stay closed+exact");

constexpr bool q2_mma_c128_verify_admits(std::int32_t n, std::int32_t k) noexcept {
    for (const Q2MmaVerifyGeometry& row : kQ2MmaC128VerifyCatalog) {
        if (row.n == n && row.k == k) { return true; }
    }
    return false;
}

inline constexpr const char* kQ2MmaC128VerifyScheduleName =
    "linear.q2.mma_r64c128_w64n16_s2.serial.b2.store";

struct Q2MmaC16PairGeometry {
    std::int32_t n;
    std::int32_t k;
};

constexpr Q2MmaC16PairGeometry kQ2MmaC16PairCatalog[] = {
    {2048, 5120},
    {3072, 5120},
    {6144, 5120},
};

constexpr std::size_t kQ2MmaC16PairCatalogSize =
    sizeof(kQ2MmaC16PairCatalog) / sizeof(kQ2MmaC16PairCatalog[0]);

constexpr std::int32_t kQ2MmaC128VerifyMinT = 128;

constexpr bool q2_mma_c128_verify_admits_t(std::int32_t n, std::int32_t k,
                                            std::int32_t T) noexcept {
    return q2_mma_c128_verify_admits(n, k) && T >= kQ2MmaC128VerifyMinT;
}

constexpr std::int32_t kQ2MmaC16PairMinT = 4;
constexpr std::int32_t kQ2MmaC16PairMaxT = kQ2MmaC128VerifyMinT;

constexpr bool q2_mma_c16pair_admits(std::int32_t n, std::int32_t k) noexcept {
    for (const Q2MmaC16PairGeometry& row : kQ2MmaC16PairCatalog) {
        if (row.n == n && row.k == k) { return true; }
    }
    return false;
}

constexpr bool q2_mma_c16pair_admits_t(std::int32_t n, std::int32_t k,
                                       std::int32_t T) noexcept {
    return q2_mma_c16pair_admits(n, k) && T >= kQ2MmaC16PairMinT && T < kQ2MmaC16PairMaxT;
}

constexpr bool q2_mma_pair_bands_are_disjoint() noexcept {
    for (std::size_t i = 0; i < kQ2MmaC16PairCatalogSize; ++i) {
        for (std::size_t j = 0; j < kQ2MmaC128VerifyCatalogSize; ++j) {
            const std::int32_t n = kQ2MmaC16PairCatalog[i].n;
            const std::int32_t k = kQ2MmaC16PairCatalog[i].k;
            if (kQ2MmaC128VerifyCatalog[j].n != n || kQ2MmaC128VerifyCatalog[j].k != k) {
                continue;
            }
            for (std::int32_t T = 1; T <= 4096; ++T) {
                if (q2_mma_c16pair_admits_t(n, k, T) && q2_mma_c128_verify_admits_t(n, k, T)) {
                    return false;
                }
            }
        }
    }
    return true;
}

constexpr bool q2_mma_c16pair_catalog_is_closed() noexcept {
    if (kQ2MmaC16PairCatalogSize != 3) { return false; }
    for (std::size_t i = 0; i < kQ2MmaC16PairCatalogSize; ++i) {
        if (kQ2MmaC16PairCatalog[i].k != 5120) { return false; }
        if (kQ2MmaC16PairCatalog[i].n % 64 != 0) { return false; }
        if (!q2_gdn_pair_family_nk(kQ2MmaC16PairCatalog[i].n, kQ2MmaC16PairCatalog[i].k)) {
            return false;
        }
        for (std::size_t j = i + 1; j < kQ2MmaC16PairCatalogSize; ++j) {
            if (kQ2MmaC16PairCatalog[i].n == kQ2MmaC16PairCatalog[j].n) { return false; }
        }
    }
    if (kQ2MmaC16PairMinT < 2 || kQ2MmaC16PairMinT >= kQ2MmaC16PairMaxT) { return false; }
    if (kQ2MmaC16PairMaxT != kQ2MmaC128VerifyMinT) { return false; }
    return q2_mma_pair_bands_are_disjoint();
}

constexpr bool name_starts_with(const char* candidate, const char* prefix) noexcept {
    std::size_t i = 0;
    while (prefix[i] != '\0' && candidate[i] == prefix[i]) { ++i; }
    return prefix[i] == '\0';
}
inline constexpr const char* kQ2MmaC16PairScheduleName =
    "linear.q2.mma_c16pair_r64c16_s2.pingpong.store.draft";
inline constexpr const char* kQ2MmaPrefillC16NamePrefix =
    "linear.q2.mma_r64c16";

static_assert(!name_starts_with(kQ2MmaC16PairScheduleName, kQ2MmaPrefillC16NamePrefix),
              "pair-C16 draft name collides with served prefill-C16 prefix (boot-grep class)");
static_assert(!name_starts_with(kQ2MmaPrefillC16NamePrefix, kQ2MmaC16PairScheduleName),
              "served prefill-C16 prefix collides with the draft name (other direction)");
static_assert(!name_starts_with(kQ2MmaC16PairScheduleName, kQ2MmaC128VerifyScheduleName),
              "draft name must not shadow the 215 VERIFY name either (third surface)");

constexpr bool q2_mma_c16pair_default_on() noexcept { return false; }

}
