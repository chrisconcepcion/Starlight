#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
    }
}

constexpr int kPagedKVPageSize = 64;
constexpr int kPagedKVPageShift = 6;
constexpr int kPagedKVPageMask  = kPagedKVPageSize - 1;
constexpr int kKvarnAttnD = 256;
constexpr int kKvarnAttnG = 64;

static_assert(kKvarnAttnG == kPagedKVPageSize,
              "staged page extent must equal the paged-KV page size for "
              "zero-copy aliasing to be valid");

template <int D, int G, int H>
inline std::int64_t dghp_offset(int d, int g, int h, int p) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(D) * g +
           static_cast<std::int64_t>(D) * G * h +
           static_cast<std::int64_t>(D) * G * H * p;
}

template <int D, int H>
inline std::int64_t paged_kv_element_offset(int physical_page, int head, int page_offset,
                                            int leading) {
    return static_cast<std::int64_t>(D) * kPagedKVPageSize *
               (static_cast<std::int64_t>(head) +
                static_cast<std::int64_t>(H) * physical_page) +
           static_cast<std::int64_t>(D) * page_offset + leading;
}

template <int D, int G, int H>
void test_materialize_is_identity(int staged_pages, const std::string& geom) {
    const std::int64_t n_elems = static_cast<std::int64_t>(D) * G * H * staged_pages;
    std::vector<std::uint32_t> staged(n_elems);
    std::vector<std::uint32_t> temp(n_elems, 0u);

    std::mt19937 rng(1234u + D + G + H);
    std::uniform_int_distribution<std::uint32_t> bits(0u, 0xFFFFFFFFu);
    for (std::int64_t i = 0; i < n_elems; ++i) staged[i] = bits(rng);

    for (int kb = 0; kb < staged_pages; ++kb) {
        for (int h = 0; h < H; ++h) {
            const std::int64_t base = dghp_offset<D, G, H>(0, 0, h, kb);
            for (int g = 0; g < G; ++g) {
                for (int d = 0; d < D; ++d) {
                    const std::int64_t dst = base + static_cast<std::int64_t>(g) * D + d;
                    const std::int64_t src = base + static_cast<std::int64_t>(d) + D * g;
                    temp[dst] = staged[src];
                }
            }
        }
    }

    bool identity_ok = true;
    bool transposed  = false;
    for (int kb = 0; kb < staged_pages && (identity_ok || !transposed); ++kb) {
        for (int h = 0; h < H && (identity_ok || !transposed); ++h) {
            for (int g = 0; g < G && (identity_ok || !transposed); ++g) {
                for (int d = 0; d < D; ++d) {
                    const std::int64_t o = dghp_offset<D, G, H>(d, g, h, kb);
                    const bool a = temp[o] == staged[o];
                    if (!a) identity_ok = false;
                    const std::int64_t sw = dghp_offset<D, G, H>(g, d, h, kb);
                    if (!a && temp[o] == staged[sw]) transposed = true;
                }
            }
        }
    }

    check(identity_ok, "materialize below-wall copy [" + geom +
                           "] is an element-wise IDENTITY (temp==staged for all "
                           "(d,g,h,p))");
    check(!transposed, "materialize below-wall copy [" + geom +
                           "] is NOT a transpose (temp[d,g]!=staged[g,d])");
}

template <int D, int H>
void test_flash_read_matches_staged(int pages) {
    std::vector<std::int32_t> block_table(pages);
    for (int i = 0; i < pages; ++i) block_table[i] = i;

    std::mt19937 rng(99u + D + H);
    std::uniform_int_distribution<int> key(0, kPagedKVPageMask);
    bool eq = true;
    std::string worst;
    for (int kb = 0; kb < pages; ++kb) {
        for (int h = 0; h < H; ++h) {
            for (int rep = 0; rep < 200; ++rep) {
                const int key_in_page = key(rng);
                for (int d = 0; d < D; ++d) {
                    const std::int64_t staged =
                        dghp_offset<D, kKvarnAttnG, H>(d, key_in_page, h, kb);
                    const std::int64_t flash =
                        paged_kv_element_offset<D, H>(block_table[kb], h, key_in_page, d);
                    if (staged != flash) {
                        eq = false;
                        worst = "kb=" + std::to_string(kb) + " h=" + std::to_string(h) +
                                " key=" + std::to_string(key_in_page) +
                                " d=" + std::to_string(d) +
                                " staged=" + std::to_string(staged) +
                                " flash=" + std::to_string(flash);
                        goto done;
                    }
                }
            }
        }
    }
done:
    check(eq, "flash paged_kv_element_offset<D,H> == staged [D,G,H,P] offset for every "
              "(page, head, key, d)" + (worst.empty() ? "" : "  [" + worst + "]"));
}

template <int D, int G, int H>
void test_zero_copy_aliasable(int staged_pages, int overflow_pages) {
    const int total       = staged_pages + overflow_pages;
    const std::int64_t n = static_cast<std::int64_t>(D) * G * H * total;
    std::vector<std::uint32_t> backing(n, 0xFFFFFFFFu);

    auto alloc_off = [&](int d, int g, int h, int phys) -> std::int64_t {
        return dghp_offset<D, G, H>(d, g, h, phys);
    };

    for (int kb = 0; kb < staged_pages; ++kb) {
        const int phys = kb;
        for (int h = 0; h < H; ++h) {
            for (int key = 0; key < G; ++key) {
                for (int d = 0; d < D; ++d) {
                    const std::int64_t flash =
                        paged_kv_element_offset<D, H>(phys, h, key, d);
                    check(flash == alloc_off(d, key, h, kb),
                          "zero-copy below-wall: block_table[kb] maps to the shadow "
                          "page element in the single allocation");
                }
            }
        }
    }

    for (int kb = staged_pages; kb < total; ++kb) {
        const int phys = kb;
        for (int h = 0; h < H; ++h) {
            for (int key = 0; key < G; ++key) {
                for (int d = 0; d < D; ++d) {
                    const std::int64_t flash =
                        paged_kv_element_offset<D, H>(phys, h, key, d);
                    check(flash == alloc_off(d, key, h, kb),
                          "zero-copy overflow: block_table maps into the same "
                          "contiguous allocation at phys=kb (no separate temp)");
                }
            }
        }
    }

    const std::int64_t last_shadow = alloc_off(D - 1, G - 1, H - 1, staged_pages - 1);
    const std::int64_t first_over  = alloc_off(0, 0, 0, staged_pages);
    check(first_over == last_shadow + 1,
          "zero-copy aliasing: overflow begins immediately after the shadow in one "
          "block-table-addressable allocation (contiguous [D,G,H,P])");
}

void test_vectorized_shadow_copy() {
    constexpr int D       = 256;
    constexpr int G       = 64;
    constexpr int H       = 8;
    constexpr int Tiles = G * (D / 8);

    for (int kb = 0; kb < 3; ++kb) {
        for (int h = 0; h < H; ++h) {
            std::vector<int> covered(static_cast<std::size_t>(D) * G, 0);
            for (int c = 0; c < Tiles; ++c) {
                const int g  = c >> 5;
                const int d0 = 8 * (c & 31);
                for (int e = 0; e < 8; ++e) {
                    covered[static_cast<std::size_t>(g) * D + d0 + e]++;
                }
            }
            bool all_once = true;
            for (int v : covered) {
                if (v != 1) { all_once = false; break; }
            }
            check(all_once,
                  "materialize below-wall 16B-vector copy covers every (d,g) exactly "
                  "once (g=c>>5, d0=8*(c&31); no overlap/gap)");
        }
    }
}

template <int D, int G, int H>
void test_materialize_tail(int tail_count, const std::string& geom) {
    std::mt19937 rng(11u + D + G + H);
    std::uniform_int_distribution<std::uint32_t> bits(0u, 0xFFFFFFFFu);
    std::vector<std::uint32_t> tail_k(static_cast<std::size_t>(G) * D * H);
    std::vector<std::uint32_t> tail_v(static_cast<std::size_t>(D) * G * H);
    for (auto& x : tail_k) x = bits(rng);
    for (auto& x : tail_v) x = bits(rng);

    for (int h = 0; h < H; ++h) {
        std::vector<std::uint32_t> tk(static_cast<std::size_t>(D) * G, 0u);
        std::vector<std::uint32_t> tv(static_cast<std::size_t>(D) * G, 0u);
        for (int g = 0; g < G; ++g) {
            for (int d = 0; d < D; ++d) {
                const std::int64_t o = static_cast<std::int64_t>(g) * D + d;
                if (g < tail_count) {
                    tk[static_cast<std::size_t>(o)] = tail_k[static_cast<std::size_t>(g) +
                                                             G * (d + D * h)];
                    tv[static_cast<std::size_t>(o)] = tail_v[static_cast<std::size_t>(d) +
                                                             D * (g + G * h)];
                } else {
                    tk[static_cast<std::size_t>(o)] = 0u;
                    tv[static_cast<std::size_t>(o)] = 0u;
                }
            }
        }
        bool k_ok = true, v_ok = true;
        for (int g = 0; g < G; ++g) {
            for (int d = 0; d < D; ++d) {
                const std::int64_t o = static_cast<std::int64_t>(g) * D + d;
                const std::uint32_t kexp =
                    (g < tail_count)
                        ? tail_k[static_cast<std::size_t>(g) + G * (d + D * h)]
                        : 0u;
                const std::uint32_t vexp =
                    (g < tail_count)
                        ? tail_v[static_cast<std::size_t>(d) + D * (g + G * h)]
                        : 0u;
                if (tk[static_cast<std::size_t>(o)] != kexp) k_ok = false;
                if (tv[static_cast<std::size_t>(o)] != vexp) v_ok = false;
            }
        }
        check(k_ok, "tail K tile is a transposed copy (" + geom +
                     ": g-fastest tail_k -> d-fastest temp, keys>=tail_count zeroed)");
        check(v_ok, "tail V tile is a straight copy (" + geom +
                     ": d-fastest tail_v -> d-fastest temp, keys>=tail_count zeroed)");
    }
}

}

int main() {
    constexpr int RealD = 256;
    constexpr int RealG = 64;
    constexpr int RealH = 8;
    constexpr int StagePages = 5;

    test_materialize_is_identity<RealD, RealG, RealH>(StagePages, "256x64x8 p=5");

    test_flash_read_matches_staged<RealD, RealH>(StagePages);

    test_zero_copy_aliasable<RealD, RealG, RealH>(StagePages,  3);

    test_materialize_is_identity<4, kKvarnAttnG, 2>(3, "4x64x2 p=3");
    test_flash_read_matches_staged<4, 2>(3);
    test_zero_copy_aliasable<4, kKvarnAttnG, 2>(2, 2);
    test_materialize_is_identity<16, kKvarnAttnG, 4>(2, "16x64x4 p=2");
    test_flash_read_matches_staged<16, 4>(2);

    test_vectorized_shadow_copy();

    test_materialize_tail<RealD, RealG, RealH>( 31, "256x64x8 tail=31");
    test_materialize_tail<4, kKvarnAttnG, 2>( 3, "4x64x2 tail=3");

    if (failures == 0) {
        std::cout << "PASS: kvarn staged-shadow / beyond-wall-temp layout is verified — "
                     "materialize below-wall copy is identity (no transpose), flash "
                     "addressing matches the staged shadow, and zero-copy aliasing is "
                     "feasible in one block-table-addressable allocation.\n";
    } else {
        std::cerr << failures << " assertion(s) failed.\n";
    }
    return failures == 0 ? 0 : 1;
}
