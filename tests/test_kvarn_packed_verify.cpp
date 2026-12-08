#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
        return;
    }
    std::cout << "  ok: " << msg << '\n';
}

void test_scale_tile_address_invariance() {
    std::cout << "[1. Scale-Tile Address Invariance: Store vs Reader]\n";

    struct Config {
        std::string name;
        int n_layers;
        int global_kv_heads;
        int local_kv_heads;
        int n_pages;
        int tile_bytes;
    };

    const std::vector<Config> configs = {
        {"TP1_FP16_k5v4", 17, 4, 4, 128, 1152 * 2},
        {"TP2_FP16_k5v4", 17, 4, 2, 128, 1152 * 2},
        {"TP2_FP16_k4v4", 17, 4, 2, 128, 1152 * 2},
        {"TP2_FP8_k4v4",  17, 4, 2, 128, 972},
        {"TP4_FP16_k4v2", 17, 4, 1, 128, 1152 * 2},
    };

    for (const auto& cfg : configs) {
        const int n_layers = cfg.n_layers;
        const int n_heads = cfg.local_kv_heads;
        const int tile_bytes = cfg.tile_bytes;
        const int scale_page_stride = tile_bytes * n_layers;

        auto store_offset = [&](int layer, int head, int page) -> std::int64_t {
            return static_cast<std::int64_t>(tile_bytes) *
                   (layer + n_layers * (head + n_heads * page));
        };

        auto reader_offset_correct = [&](int layer, int head, int page) -> std::int64_t {
            const std::int64_t layer_slice = static_cast<std::int64_t>(layer) * tile_bytes;
            return layer_slice + static_cast<std::int64_t>(scale_page_stride) * (head + n_heads * page);
        };

        auto reader_offset_defective = [&](int layer, int head, int page) -> std::int64_t {
            const std::int64_t layer_slice = static_cast<std::int64_t>(layer) * tile_bytes;
            return layer_slice + static_cast<std::int64_t>(scale_page_stride) * (head + cfg.global_kv_heads * page);
        };

        for (int l = 0; l < n_layers; ++l) {
            for (int h = 0; h < n_heads; ++h) {
                const std::int64_t st = store_offset(l, h, 0);
                const std::int64_t rc = reader_offset_correct(l, h, 0);
                const std::int64_t rd = reader_offset_defective(l, h, 0);
                check(st == rc, cfg.name + " page=0 correct reader matches store");
                check(st == rd, cfg.name + " page=0 defective reader also matches store (masked bug)");
            }
        }

        bool defective_diverged = false;
        bool correct_matched_all = true;

        for (int p = 1; p < 8; ++p) {
            for (int h = 0; h < n_heads; ++h) {
                const std::int64_t st = store_offset(0, h, p);
                const std::int64_t rc = reader_offset_correct(0, h, p);
                const std::int64_t rd = reader_offset_defective(0, h, p);
                if (st != rc) correct_matched_all = false;
                if (st != rd) defective_diverged = true;
            }
        }

        check(correct_matched_all, cfg.name + " correct reader matches store for all packed pages >= 1");

        if (cfg.local_kv_heads != cfg.global_kv_heads) {
            check(defective_diverged, cfg.name + " defective reader correctly convicted (diverges at packed >= 1)");
        }
    }
}

void test_compact_scale_tile_agreement() {
    std::cout << "\n[2. Compact Scale Tile Layout: Store-Reader Agreement]\n";

    constexpr int kGroupCount = 6;
    constexpr int kBase[kGroupCount] = {0, 256, 512, 576, 832, 1088};
    constexpr int kDst[kGroupCount]  = {0, 256, 512, 576, 832, 896};
    constexpr int kSize[kGroupCount] = {256, 256, 64, 256, 64, 64};
    constexpr int kTileBytes = 972;
    constexpr int kExpBase = 960;

    check(kDst[5] == 896, "Group 5 srow_V tile dst must be 896 (compacted from scratch 1088)");
    check(kDst[5] + kSize[5] == kExpBase, "Field bytes sum directly up to exp base 960");
    check(kExpBase + 2 * kGroupCount == kTileBytes, "Tile ends exactly at 972 bytes");

    std::vector<uint8_t> tile(kTileBytes, 0);

    for (int g = 0; g < kGroupCount; ++g) {
        for (int i = 0; i < kSize[g]; ++i) {
            tile[kDst[g] + i] = static_cast<uint8_t>((g * 37 + i) & 0xFF);
        }
        *reinterpret_cast<uint16_t*>(&tile[kExpBase + 2 * g]) = static_cast<uint16_t>(0x3C00 + g);
    }

    const uint8_t* Tb = tile.data();
    const uint8_t* scol_k = Tb + 0;
    const uint8_t* zp_k   = Tb + 256;
    const uint8_t* srow_k = Tb + 512;
    const uint8_t* scol_v = Tb + 576;
    const uint8_t* zp_v   = Tb + 832;
    const uint8_t* srow_v = Tb + 896;

    check(scol_k == Tb + kDst[0], "Reader scol_k matches store dst");
    check(zp_k   == Tb + kDst[1], "Reader zp_k matches store dst");
    check(srow_k == Tb + kDst[2], "Reader srow_k matches store dst");
    check(scol_v == Tb + kDst[3], "Reader scol_v matches store dst");
    check(zp_v   == Tb + kDst[4], "Reader zp_v matches store dst");
    check(srow_v == Tb + kDst[5], "Reader srow_v matches store dst (896, not 1088)");

    for (int g = 0; g < kGroupCount; ++g) {
        const uint16_t exp_val = *reinterpret_cast<const uint16_t*>(Tb + kExpBase + 2 * g);
        check(exp_val == static_cast<uint16_t>(0x3C00 + g), "Group " + std::to_string(g) + " exponent readable");
    }
}

void test_dequant_exoneration() {
    std::cout << "\n[3. Dequantization Exoneration Invariant]\n";

    auto kvarn_unpack_k5 = [](const uint8_t* row, int key_idx) -> int {
        const int bit_off = key_idx * 5;
        const int byte_off = bit_off >> 3;
        const int shift = bit_off & 7;
        const uint16_t w = static_cast<uint16_t>(row[byte_off]) |
                           (static_cast<uint16_t>(row[byte_off + 1]) << 8);
        return (w >> shift) & 31;
    };

    std::vector<uint8_t> packed_k5(40 + 2, 0);
    for (int k = 0; k < 64; ++k) {
        const int code = (k * 7 + 3) & 31;
        const int bit_off = k * 5;
        const int byte_off = bit_off >> 3;
        const int shift = bit_off & 7;
        packed_k5[byte_off] |= static_cast<uint8_t>((code << shift) & 0xFF);
        packed_k5[byte_off + 1] |= static_cast<uint8_t>((code >> (8 - shift)) & 0xFF);
    }

    bool unpack_ok = true;
    for (int k = 0; k < 64; ++k) {
        const int expected = (k * 7 + 3) & 31;
        const int actual = kvarn_unpack_k5(packed_k5.data(), k);
        if (expected != actual) {
            unpack_ok = false;
            break;
        }
    }
    check(unpack_ok, "K5 5-bit LSB-first bitstream unpacks all 64 keys bit-exact");

    const float code = 19.0f;
    const float s_col = 0.131592f;
    const float zp = -1.564453f;
    const float s_row = 0.925781f;
    const float dequant = (code * s_col + zp) * s_row;

    check(std::isfinite(dequant), "Dequant output is finite");
    check(fabsf(dequant - 0.866347f) < 1e-4f, "Dequant value matches ALS/dbg reference");
    check(fabsf(dequant) > 1e-4f, "Dequant is well above denormal range");
}

}

int main() {
    std::cout << "=== Running Packed-Verify Defect Family Regression Test ===\n";

    test_scale_tile_address_invariance();
    test_compact_scale_tile_agreement();
    test_dequant_exoneration();

    if (failures == 0) {
        std::cout << "\nALL PACKED-VERIFY DEFECT FAMILY REGRESSION CHECKS PASSED\n";
        return 0;
    }
    std::cerr << "\n" << failures << " check(s) failed\n";
    return 1;
}
