#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

struct Q3MmaPrefillGeometry {
    std::int32_t n;
    std::int32_t k;
};

constexpr bool name_starts_with(const char* candidate, const char* prefix) noexcept {
    for (; *prefix != '\0'; ++candidate, ++prefix) {
        if (*candidate != *prefix) { return false; }
    }
    return true;
}

constexpr Q3MmaPrefillGeometry kQ3MmaPrefillCatalog[] = {
    {5120, 6144},
    {5120, 17408},
    {5120, 3072},
    {5120, 8704},
};

constexpr std::size_t kQ3MmaPrefillCatalogSize =
    sizeof(kQ3MmaPrefillCatalog) / sizeof(kQ3MmaPrefillCatalog[0]);

constexpr bool q3_mma_prefill_catalog_is_closed() noexcept {
    if (kQ3MmaPrefillCatalogSize != 4) { return false; }
    for (std::size_t i = 0; i < kQ3MmaPrefillCatalogSize; ++i) {
        if (kQ3MmaPrefillCatalog[i].n != 5120) { return false; }
        if (kQ3MmaPrefillCatalog[i].k % 64 != 0) { return false; }
        for (std::size_t j = i + 1; j < kQ3MmaPrefillCatalogSize; ++j) {
            if (kQ3MmaPrefillCatalog[i].k == kQ3MmaPrefillCatalog[j].k) { return false; }
        }
    }
    return true;
}

constexpr bool q3_mma_prefill_admits(std::int32_t n, std::int32_t k) noexcept {
    for (const Q3MmaPrefillGeometry& row : kQ3MmaPrefillCatalog) {
        if (row.n == n && row.k == k) { return true; }
    }
    return false;
}

inline constexpr const char* kQ3MmaPrefillScheduleName =
    "linear.q3.mma_r64c16_s2.pingpong.store";

inline constexpr const char* kQ3MmaPrefillWideScheduleName =
    "linear.q3.mma_r64c32_s2.pingpong.store.wide";

struct Q3MmaVerifyGeometry {
    std::int32_t n;
    std::int32_t k;
};

constexpr Q3MmaVerifyGeometry kQ3MmaC128VerifyCatalog[] = {
    {4096, 5120},
    {2048, 5120},
    {12288, 5120},
    {6144, 5120},
};

constexpr std::size_t kQ3MmaC128VerifyCatalogSize =
    sizeof(kQ3MmaC128VerifyCatalog) / sizeof(kQ3MmaC128VerifyCatalog[0]);

constexpr bool q3_mma_c128_verify_catalog_is_closed() noexcept {
    if (kQ3MmaC128VerifyCatalogSize != 4) { return false; }
    for (std::size_t i = 0; i < kQ3MmaC128VerifyCatalogSize; ++i) {
        if (kQ3MmaC128VerifyCatalog[i].k != 5120) { return false; }
        if (kQ3MmaC128VerifyCatalog[i].n % 64 != 0) { return false; }
        if (q3_mma_prefill_admits(kQ3MmaC128VerifyCatalog[i].n, kQ3MmaC128VerifyCatalog[i].k)) {
            return false;
        }
        for (std::size_t j = i + 1; j < kQ3MmaC128VerifyCatalogSize; ++j) {
            if (kQ3MmaC128VerifyCatalog[i].n == kQ3MmaC128VerifyCatalog[j].n) { return false; }
        }
    }
    return true;
}

constexpr bool q3_mma_c128_verify_admits(std::int32_t n, std::int32_t k) noexcept {
    for (const Q3MmaVerifyGeometry& row : kQ3MmaC128VerifyCatalog) {
        if (row.n == n && row.k == k) { return true; }
    }
    return false;
}

constexpr std::int32_t kQ3MmaC128VerifyMinT = 128;

constexpr bool q3_mma_c128_verify_admits_t(std::int32_t n, std::int32_t k,
                                           std::int32_t T) noexcept {
    return q3_mma_c128_verify_admits(n, k) && T >= kQ3MmaC128VerifyMinT;
}

inline constexpr const char* kQ3MmaC128VerifyScheduleName =
    "linear.q3.mma_r64c128_w64n16_s2.serial.b2.store";

struct Q3MmaC16PairGeometry {
    std::int32_t n;
    std::int32_t k;
};

constexpr Q3MmaC16PairGeometry kQ3MmaC16PairCatalog[] = {
    {2048, 5120},
    {3072, 5120},
    {6144, 5120},
};

constexpr std::size_t kQ3MmaC16PairCatalogSize =
    sizeof(kQ3MmaC16PairCatalog) / sizeof(kQ3MmaC16PairCatalog[0]);

constexpr std::int32_t kQ3MmaC16PairMinT = 4;
constexpr std::int32_t kQ3MmaC16PairMaxT = kQ3MmaC128VerifyMinT;

constexpr bool q3_mma_c16pair_admits(std::int32_t n, std::int32_t k) noexcept {
    for (const Q3MmaC16PairGeometry& row : kQ3MmaC16PairCatalog) {
        if (row.n == n && row.k == k) { return true; }
    }
    return false;
}

constexpr bool q3_mma_c16pair_admits_t(std::int32_t n, std::int32_t k,
                                       std::int32_t T) noexcept {
    return q3_mma_c16pair_admits(n, k) && T >= kQ3MmaC16PairMinT && T < kQ3MmaC16PairMaxT;
}

constexpr bool q3_mma_pair_bands_are_disjoint() noexcept {
    for (std::size_t i = 0; i < kQ3MmaC16PairCatalogSize; ++i) {
        for (std::size_t j = 0; j < kQ3MmaC128VerifyCatalogSize; ++j) {
            const std::int32_t n = kQ3MmaC16PairCatalog[i].n;
            const std::int32_t k = kQ3MmaC16PairCatalog[i].k;
            if (kQ3MmaC128VerifyCatalog[j].n != n || kQ3MmaC128VerifyCatalog[j].k != k) {
                continue;
            }
            for (std::int32_t T = 1; T <= 4096; ++T) {
                const bool a = q3_mma_c16pair_admits_t(n, k, T);
                const bool b = q3_mma_c128_verify_admits_t(n, k, T);
                if (a && b) { return false; }
            }
        }
    }
    for (std::size_t i = 0; i < kQ3MmaC16PairCatalogSize; ++i) {
        if (q3_mma_prefill_admits(kQ3MmaC16PairCatalog[i].n, kQ3MmaC16PairCatalog[i].k)) {
            return false;
        }
    }
    return true;
}

constexpr bool q3_mma_c16pair_catalog_is_closed() noexcept {
    if (kQ3MmaC16PairCatalogSize != 3) { return false; }
    for (std::size_t i = 0; i < kQ3MmaC16PairCatalogSize; ++i) {
        if (kQ3MmaC16PairCatalog[i].k != 5120) { return false; }
        if (kQ3MmaC16PairCatalog[i].n % 64 != 0) { return false; }
        if (kQ3MmaC16PairCatalog[i].n > 12288) { return false; }
        for (std::size_t j = i + 1; j < kQ3MmaC16PairCatalogSize; ++j) {
            if (kQ3MmaC16PairCatalog[i].n == kQ3MmaC16PairCatalog[j].n) { return false; }
        }
    }
    if (kQ3MmaC16PairMinT < 2 || kQ3MmaC16PairMinT >= kQ3MmaC16PairMaxT) { return false; }
    return q3_mma_pair_bands_are_disjoint();
}

inline constexpr const char* kQ3MmaC16PairScheduleName =
    "linear.q3.mma_c16pair_r64c16_s2.pingpong.store.draft";

constexpr bool q3_mma_c16pair_default_on() noexcept { return true; }

inline constexpr const char* kQ3MmaPairNarrowScheduleName =
    "linear.q3.mma_pair_r64c8_s2.pingpong.store.narrow";

constexpr std::int32_t kQ3MmaPairNarrowMaxT = 8;

constexpr bool q3_mma_pair_narrow_admits_t(std::int32_t n, std::int32_t k,
                                           std::int32_t T) noexcept {
    return q3_mma_c16pair_admits(n, k) && T >= kQ3MmaC16PairMinT && T <= kQ3MmaPairNarrowMaxT;
}

inline constexpr const char* kQ3MmaPairKSplitScheduleName =
    "linear.q3.mma_pair_r64c16_w8.ksplit2.store.ksplit";

constexpr std::int32_t kQ3MmaPairKSplitMaxT = 8;

constexpr Q3MmaC16PairGeometry kQ3MmaPairKSplitCatalog[] = {
    {2048, 5120},
    {3072, 5120},
};

constexpr std::size_t kQ3MmaPairKSplitCatalogSize =
    sizeof(kQ3MmaPairKSplitCatalog) / sizeof(kQ3MmaPairKSplitCatalog[0]);

constexpr bool q3_mma_pair_ksplit_catalog_is_closed() noexcept {
    if (kQ3MmaPairKSplitCatalogSize != 2) { return false; }
    for (std::size_t i = 0; i < kQ3MmaPairKSplitCatalogSize; ++i) {
        if (!q3_mma_c16pair_admits(kQ3MmaPairKSplitCatalog[i].n, kQ3MmaPairKSplitCatalog[i].k)) {
            return false;
        }
        if (kQ3MmaPairKSplitCatalog[i].k % 128 != 0) { return false; }
        for (std::size_t j = i + 1; j < kQ3MmaPairKSplitCatalogSize; ++j) {
            if (kQ3MmaPairKSplitCatalog[i].n == kQ3MmaPairKSplitCatalog[j].n) { return false; }
        }
    }
    return true;
}

constexpr bool q3_mma_pair_ksplit_admits(std::int32_t n, std::int32_t k) noexcept {
    for (const Q3MmaC16PairGeometry& row : kQ3MmaPairKSplitCatalog) {
        if (row.n == n && row.k == k) { return true; }
    }
    return false;
}

constexpr bool q3_mma_pair_ksplit_admits_t(std::int32_t n, std::int32_t k,
                                           std::int32_t T, std::int32_t padded_k) noexcept {
    return q3_mma_pair_ksplit_admits(n, k) && T >= kQ3MmaC16PairMinT && T <= kQ3MmaPairKSplitMaxT &&
           padded_k % 128 == 0;
}


}
