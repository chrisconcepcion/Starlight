#include "targets/qwen3_6_27b/impl/load/tp_load.h"

#include "nvfp4_shard_fixture.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

using starlight::artifact::block_scale_geometry;
using starlight::artifact::NumericFormat;
using starlight::multi_gpu::RowRange;
using starlight::targets::qwen3_6_27b::detail::Nvfp4ShardSpec;
using starlight::targets::qwen3_6_27b::detail::nvfp4_shard_image;

namespace {

std::uint64_t spec_rows(const Nvfp4ShardSpec& s) {
    std::uint64_t n = 0;
    for (const auto& r : s.rows) n += r.count;
    return n;
}

void unswizzle_to_natural(const std::uint8_t* stored, std::uint8_t* natural, std::uint64_t rows,
                          std::uint64_t cols) {
    const std::uint64_t gpr = cols / 16, k_tiles = cols / 64;
    for (std::uint64_t n = 0; n < rows; ++n) {
        const std::uint64_t m = n / 128, a = (n % 128) / 32, b = n % 32;
        for (std::uint64_t j = 0; j < gpr; ++j) {
            const std::uint64_t kt = j / 4, c = j % 4;
            natural[n * gpr + j] = stored[((m * k_tiles + kt) * 32 + b) * 16 + a * 4 + c];
        }
    }
}

const Nvfp4ShardCase* find_case(const char* name) {
    for (unsigned i = 0; i < kNvfp4ShardCaseCount; ++i)
        if (std::strcmp(kNvfp4ShardCases[i].name, name) == 0) return &kNvfp4ShardCases[i];
    return nullptr;
}


Nvfp4ShardSpec spec_of(const Nvfp4ShardCase& c) {
    Nvfp4ShardSpec spec;
    spec.columns = c.columns;
    spec.col0    = c.col0;
    for (unsigned r = 0; r < c.n_ranges; ++r) {
        spec.rows.push_back(RowRange{c.ranges[r][0], c.ranges[r][1]});
    }
    return spec;
}

int audit_gqkv_pair() {
    const Nvfp4ShardCase* r0 = find_case("gqkv4_r0");
    const Nvfp4ShardCase* r1 = find_case("gqkv4_r1");
    if (!r0 || !r1) { std::printf("FAIL: gqkv4 cases missing\n"); return 1; }
    const std::uint64_t N = r0->full_rows, K = r0->full_cols;
    const std::uint64_t gpr = K / 16;
    std::vector<int> owner(N, -1);
    const auto sg = block_scale_geometry(NumericFormat::NVFP4,
                                         std::array<std::uint64_t, 2>{N, K});
    std::vector<std::uint8_t> nat_full(N * gpr);
    unswizzle_to_natural(r0->full_image + sg.scale_plane_offset, nat_full.data(), N, K);
    int bad = 0;
    const Nvfp4ShardCase* ranks[2] = {r0, r1};
    for (int rk = 0; rk < 2; ++rk) {
        const Nvfp4ShardSpec spec = spec_of(*ranks[rk]);
        const std::uint64_t Ln = spec_rows(spec);
        std::vector<std::uint8_t> ln(Ln * gpr);
        unswizzle_to_natural(ranks[rk]->expected_image +
                                 block_scale_geometry(NumericFormat::NVFP4,
                                     std::array<std::uint64_t, 2>{Ln, K}).scale_plane_offset,
                             ln.data(), Ln, K);
        std::uint64_t li = 0;
        for (unsigned r = 0; r < ranks[rk]->n_ranges; ++r) {
            for (std::uint64_t i = 0; i < ranks[rk]->ranges[r][1]; ++i, ++li) {
                const std::uint64_t src = ranks[rk]->ranges[r][0] + i;
                if (owner[src] != -1) { std::printf("FAIL: row %llu owned twice\n",
                                                    (unsigned long long)src); ++bad; continue; }
                owner[src] = rk;
                if (std::memcmp(&nat_full[src * gpr], &ln[li * gpr], gpr) != 0) {
                    if (bad < 3) std::printf("FAIL: scales row %llu rank %d mismatch\n",
                                             (unsigned long long)src, rk);
                    ++bad;
                }
                if (std::memcmp(r0->full_image + src * (K / 2),
                                ranks[rk]->expected_image + li * (K / 2), K / 2) != 0) {
                    if (bad < 3) std::printf("FAIL: codes row %llu rank %d mismatch\n",
                                             (unsigned long long)src, rk);
                    ++bad;
                }
            }
        }
    }
    for (std::uint64_t n = 0; n < N; ++n) {
        if (owner[n] == -1) { std::printf("FAIL: fused row %llu unowned\n", (unsigned long long)n); ++bad; }
    }
    if (bad == 0) std::printf("ok   [gqkv4-pair]: disjoint + full coverage + byte-exact assembly\n");
    return bad ? 1 : 0;
}

}

int main() {
    int failures = 0;
    failures += audit_gqkv_pair();
    for (unsigned i = 0; i < kNvfp4ShardCaseCount; ++i) {
        const Nvfp4ShardCase& c = kNvfp4ShardCases[i];
        const Nvfp4ShardSpec spec = spec_of(c);
        try {
            const std::vector<std::uint8_t> got =
                nvfp4_shard_image(c.full_image, c.full_rows, c.full_cols, spec);
            if (got.size() != c.expected_bytes) {
                std::printf("FAIL [%s]: size %zu != expected %llu\n", c.name, got.size(),
                            c.expected_bytes);
                ++failures;
                continue;
            }
            int first_bad = -1;
            for (std::size_t b = 0; b < got.size(); ++b) {
                if (got[b] != c.expected_image[b]) { first_bad = static_cast<int>(b); break; }
            }
            if (first_bad >= 0) {
                std::printf("FAIL [%s]: byte %d got 0x%02x want 0x%02x\n", c.name, first_bad,
                            got[first_bad], c.expected_image[first_bad]);
                ++failures;
                continue;
            }
            const auto sg = block_scale_geometry(
                NumericFormat::NVFP4,
                std::array<std::uint64_t, 2>{c.full_rows, c.full_cols});
            const auto dg = block_scale_geometry(
                NumericFormat::NVFP4, std::array<std::uint64_t, 2>{spec_rows(spec), c.columns});
            if (std::memcmp(got.data() + dg.weight_divisor_offset,
                            c.full_image + sg.weight_divisor_offset, 4) != 0) {
                std::printf("FAIL [%s]: divisor not verbatim\n", c.name);
                ++failures;
                continue;
            }
            std::printf("ok   [%s]: %zu bytes exporter-exact, divisor verbatim\n", c.name,
                        got.size());
        } catch (const std::exception& e) {
            std::printf("FAIL [%s]: threw: %s\n", c.name, e.what());
            ++failures;
        }
    }

    struct BadCase { const char* name; std::uint64_t col0, columns; std::uint64_t rows; };
    const Nvfp4ShardCase& src = kNvfp4ShardCases[0];
    const BadCase bad[] = {
        {"rows%128",  0,   128, 100},
        {"col0%64",   32,  64,  128},
        {"cols>full", 0,   192, 128},
        {"col0+cols", 96,  64,  128},
    };
    for (const BadCase& b : bad) {
        Nvfp4ShardSpec spec;
        spec.columns = b.columns;
        spec.col0    = b.col0;
        spec.rows.push_back(RowRange{0, b.rows});
        bool threw = false;
        try {
            (void)nvfp4_shard_image(src.full_image, src.full_rows, src.full_cols, spec);
        } catch (...) {
            threw = true;
        }
        if (!threw) {
            std::printf("FAIL [contract/%s]: invalid spec encoded silently\n", b.name);
            ++failures;
        } else {
            std::printf("ok   [contract/%s]: rejected\n", b.name);
        }
    }

    if (failures != 0) {
        std::printf("nvfp4_shard_host: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("nvfp4_shard_host: PASS (%u placement cases + %zu contract cases)\n",
                kNvfp4ShardCaseCount, sizeof(bad) / sizeof(bad[0]));
    return 0;
}
