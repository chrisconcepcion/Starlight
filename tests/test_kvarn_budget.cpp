#include <algorithm>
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
    }
}

constexpr std::uint64_t kBudget = 1024ull * 1024ull * 1024ull;
constexpr std::uint64_t kD      = 256ull;
constexpr std::uint64_t kG      = 64ull;
constexpr std::uint64_t kBF16   = 2ull;

std::uint64_t per_layer_page(std::uint64_t kv_heads) {
    return 2ull * kD * kG * kv_heads * kBF16;
}

std::uint64_t layers_count(int n_text_layers, bool with_mtp) {
    return static_cast<std::uint64_t>(n_text_layers) + (with_mtp ? 1ull : 0ull);
}

std::uint64_t per_page(int n_text_layers, std::uint64_t kv_heads, bool with_mtp) {
    return layers_count(n_text_layers, with_mtp) * per_layer_page(kv_heads);
}

int staged_page_capacity(int n_text_layers, std::uint64_t kv_heads, bool with_mtp,
                         int pool_pages) {
    if (pool_pages <= 0) return 0;
    const std::uint64_t layers = layers_count(std::max(n_text_layers, 0), with_mtp);
    if (layers == 0 || kv_heads <= 0) return 0;
    const std::uint64_t pp = layers * per_layer_page(kv_heads);
    const auto fit         = static_cast<int>(kBudget / pp);
    return std::max(0, std::min(pool_pages, fit));
}

std::uint64_t staged_bytes(int n_text_layers, std::uint64_t kv_heads, int stage_pages,
                           bool with_mtp) {
    if (stage_pages <= 0 || n_text_layers < 0 || kv_heads <= 0) return 0;
    const std::uint64_t layers = layers_count(n_text_layers, with_mtp);
    const std::uint64_t plp    = per_layer_page(kv_heads);
    return layers * plp * static_cast<std::uint64_t>(stage_pages) +
           static_cast<std::uint64_t>(stage_pages) * sizeof(std::int32_t) + plp;
}

std::uint64_t prefix_snapshot_bytes(int n_text_layers, std::uint64_t kv_heads, bool with_mtp,
                                    int hidden = 5120) {
    if (n_text_layers < 0 || kv_heads <= 0) return 0;
    return layers_count(n_text_layers, with_mtp) * per_layer_page(kv_heads) +
           static_cast<std::uint64_t>(hidden) * kBF16;
}

void check_fits_invariant(int n_text_layers, std::uint64_t kv_heads, bool with_mtp,
                          int pool_pages, const std::string& label) {
    if (n_text_layers <= 0 && !with_mtp) return;
    const int cap = staged_page_capacity(n_text_layers, kv_heads, with_mtp, pool_pages);
    if (cap <= 0) return;
    const std::uint64_t pp        = per_page(n_text_layers, kv_heads, with_mtp);
    const std::uint64_t page_bytes = pp * static_cast<std::uint64_t>(cap);

    check(page_bytes <= kBudget,
          label + ": per_page*capacity fits the budget "
          "(cap=" + std::to_string(cap) + " page_bytes=" + std::to_string(page_bytes) + ")");

    if (cap < pool_pages) {
        check(pp * static_cast<std::uint64_t>(cap + 1) > kBudget,
              label + ": exactly one more page would exceed the budget");
    }

    const std::uint64_t total    = staged_bytes(n_text_layers, kv_heads, cap, with_mtp);
    const std::uint64_t overhead = total - page_bytes;
    check(overhead < kBudget / 100,
          label + ": block-table + scratch overhead is <1% of the budget "
          "(overhead=" + std::to_string(overhead) + ")");
}

}

int main() {
    for (int layers : {1, 8, 16, 17, 32}) {
        for (std::uint64_t kv_heads : {1ull, 2ull, 4ull, 8ull}) {
            for (bool mtp : {false, true}) {
                check_fits_invariant(layers, kv_heads, mtp,  100000,
                                     "lb=" + std::to_string(layers) +
                                         " h=" + std::to_string(kv_heads) +
                                         (mtp ? " +mtp" : ""));
            }
        }
    }

    check(staged_bytes(16, 8, 0, true) == 0, "stage_pages<=0 -> staged_bytes 0");
    check(staged_bytes(-1, 8, 5, true) == 0, "n_text_layers<0 -> staged_bytes 0");
    check(staged_bytes(16, 0, 5, true) == 0, "kv_heads<=0 -> staged_bytes 0");
    check(prefix_snapshot_bytes(-1, 8, true) == 0, "n_text_layers<0 -> snapshot 0");
    check(prefix_snapshot_bytes(16, 0, true) == 0, "kv_heads<=0 -> snapshot 0");
    check(staged_page_capacity(16, 8, true, 0) == 0, "pool_pages<=0 -> capacity 0");
    check(staged_page_capacity(0, 8, false, 10) == 0, "layers==0 -> capacity 0");

    check(per_layer_page(2) == 128ull * 1024ull,
          "per-layer page = 128 KiB at kv_heads=2 (2*256*64*2*2)");
    check(per_layer_page(8) == 512ull * 1024ull,
          "per-layer page = 512 KiB at kv_heads=8 (2*256*64*8*2)");
    check(per_page(16, 2, true) == 17ull * 128ull * 1024ull,
          "per_page = 2.125 MiB (17 layers x 128 KiB at kv_heads=2)");

    {
        const int cap = staged_page_capacity(16, 2, true,  100000);
        check(cap >= 480 && cap <= 482,
              "the 1 GiB / 17-layer / kv_heads=2 wall is ~481 pages (~30.8k tokens), "
              "got " + std::to_string(cap));
        check(cap * 64 >= 30000, "the wall covers ~30k tokens (cap*64 >= 30000)");
    }

    {
        const std::uint64_t s = prefix_snapshot_bytes(16, 8, true, 5120);
        check(s == 17ull * 512ull * 1024ull + 5120ull * 2ull,
              "prefix snapshot = 17*512 KiB + 5120*2 for 17 layers / 8 heads");
        check(s > 0, "prefix snapshot is nonzero");
    }

    if (failures == 0) {
        std::cout << "PASS: kvarn staged-shadow / prefix-snapshot budget math is consistent "
                     "(capacity never exceeds the 1 GiB budget; exactly one more page "
                     "would exceed it; edge cases return 0).\n";
    } else {
        std::cerr << failures << " assertion(s) failed.\n";
    }
    return failures == 0 ? 0 : 1;
}
