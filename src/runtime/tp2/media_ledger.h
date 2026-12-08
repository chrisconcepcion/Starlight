#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

inline constexpr int kMediaLedgerBase = 0x40000000;

struct MediaLedgerItem {
    std::array<std::uint8_t, 32> digest{};
    std::uint8_t modality = 0;
    std::int32_t grid_t = 0, grid_h = 0, grid_w = 0;
    std::vector<double> timestamps;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
};

[[nodiscard]] inline std::vector<int> media_ledger_tokens(std::span<const int> ids, std::span<const MediaLedgerItem> items) {
    std::vector<int> out(ids.begin(), ids.end());
    constexpr std::uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
    constexpr std::uint64_t kFnvPrime  = 0x100000001b3ULL;
    for (const MediaLedgerItem& item : items) {
        std::uint64_t seed = kFnvOffset;
        const auto mix = [&seed](std::uint8_t byte) {
            seed ^= byte;
            seed *= kFnvPrime;
        };
        for (std::uint8_t b : item.digest) { mix(b); }
        mix(item.modality);
        for (std::int32_t g : {item.grid_t, item.grid_h, item.grid_w}) {
            for (int shift = 0; shift < 32; shift += 8) { mix(static_cast<std::uint8_t>(static_cast<std::uint32_t>(g) >> shift)); }
        }
        for (double t : item.timestamps) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &t, sizeof(bits));
            for (int shift = 0; shift < 64; shift += 8) { mix(static_cast<std::uint8_t>(bits >> shift)); }
        }
        std::uint32_t column = 0;
        for (const auto& [begin, count] : item.spans) {
            if (begin > out.size() || count > out.size() - begin) {
                throw std::invalid_argument("media ledger: a picture span lies outside the prompt");
            }
            for (std::size_t i = 0; i < count; ++i, ++column) {
                std::uint64_t h = seed;
                for (int shift = 0; shift < 32; shift += 8) {
                    h ^= static_cast<std::uint8_t>(column >> shift);
                    h *= kFnvPrime;
                }
                h ^= h >> 29;
                out[begin + i] = kMediaLedgerBase | static_cast<int>(h & 0x3FFFFFFFULL);
            }
        }
    }
    return out;
}

}
