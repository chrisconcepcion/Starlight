#include "targets/qwen3_6_27b/impl/load/ggml_shard.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight::targets::qwen3_6_27b::detail;
using starlight::multi_gpu::RowRange;

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

std::uint8_t pat(std::uint64_t row, std::uint64_t blk, std::uint64_t j) {
    std::uint64_t x = row * 0x9E3779B97F4A7C15ull ^ (blk + 1) * 0xC2B2AE3D27D4EB4Full ^ (j + 1) * 0x165667B19E3779F9ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    return static_cast<std::uint8_t>(x);
}

std::vector<std::uint8_t> make_payload(std::uint64_t rows, std::uint64_t cols, std::uint64_t block_bytes) {
    const std::uint64_t bpr = cols / 256;
    std::vector<std::uint8_t> p(static_cast<std::size_t>(rows * bpr * block_bytes));
    for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t b = 0; b < bpr; ++b) {
            std::uint8_t* dst = p.data() + (r * bpr + b) * block_bytes;
            for (std::uint64_t j = 0; j < block_bytes; ++j) { dst[j] = pat(r, b, j); }
        }
    }
    return p;
}

using BlockMap = std::function<void(std::uint64_t, std::uint64_t, std::uint64_t&, std::uint64_t&)>;

bool image_matches(const std::vector<std::uint8_t>& img, std::uint64_t local_rows, std::uint64_t local_cols, std::uint64_t block_bytes,
                   const BlockMap& map, std::vector<std::uint8_t>* cover, std::uint64_t full_bpr) {
    const std::uint64_t bpr = local_cols / 256;
    if (img.size() != local_rows * bpr * block_bytes) { return false; }
    bool ok = true;
    for (std::uint64_t r = 0; r < local_rows && ok; ++r) {
        for (std::uint64_t b = 0; b < bpr && ok; ++b) {
            std::uint64_t sr = 0, sb = 0;
            map(r, b, sr, sb);
            if (sb >= full_bpr) { ok = false; break; }
            const std::uint8_t* src = img.data() + (r * bpr + b) * block_bytes;
            for (std::uint64_t j = 0; j < block_bytes; ++j) {
                if (src[j] != pat(sr, sb, j)) { ok = false; break; }
            }
            if (cover != nullptr) { ++(*cover)[sr * full_bpr + sb]; }
        }
    }
    return ok;
}

struct RoleCase {
    const char* name;
    std::uint64_t rows, cols;
    std::vector<std::uint64_t> parts;
    bool rowk;
    bool tiled;
};

GgmlShardSpec spec_for(const RoleCase& c, int rank, int world) {
    GgmlShardSpec s;
    if (c.rowk) {
        s.rows = {{0, c.rows}};
        s.cols = ggml_rowk_cols_raw(c.tiled, rank, world, c.cols);
    } else if (!c.parts.empty()) {
        std::uint64_t base = 0;
        for (const std::uint64_t part : c.parts) {
            const std::uint64_t h = part / static_cast<std::uint64_t>(world);
            s.rows.push_back({base + static_cast<std::uint64_t>(rank) * h, h});
            base += part;
        }
    } else {
        const std::uint64_t h = c.rows / static_cast<std::uint64_t>(world);
        s.rows = {{static_cast<std::uint64_t>(rank) * h, h}};
    }
    return s;
}

std::uint64_t local_rows_of(const RoleCase& c, int world) { return c.rowk ? c.rows : c.rows / static_cast<std::uint64_t>(world); }
std::uint64_t local_cols_of(const RoleCase& c, int world) { return c.rowk ? c.cols / static_cast<std::uint64_t>(world) : c.cols; }

BlockMap oracle(const RoleCase& c, int rank, int world) {
    const std::uint64_t w = static_cast<std::uint64_t>(world), r = static_cast<std::uint64_t>(rank);
    if (c.rowk && c.tiled) {
        return [=](std::uint64_t lr, std::uint64_t lb, std::uint64_t& sr, std::uint64_t& sb) {
            const std::uint64_t kl = 16 / w, heads_local = 48 / w;
            sr = lr;
            std::uint64_t src_head[2];
            for (int i = 0; i < 2; ++i) {
                const std::uint64_t hl = 2 * lb + static_cast<std::uint64_t>(i);
                const std::uint64_t v = hl / kl, kk = hl % kl;
                const std::uint64_t he_local  = kk * 3 + v;
                const std::uint64_t he_global = r * heads_local + he_local;
                src_head[i] = (he_global % 3) * 16 + he_global / 3;
            }
            if (src_head[1] != src_head[0] + 1 || src_head[0] % 2 != 0) { sb = ~std::uint64_t{0} >> 1; return; }
            sb = src_head[0] / 2;
        };
    }
    if (c.rowk) {
        return [=](std::uint64_t lr, std::uint64_t lb, std::uint64_t& sr, std::uint64_t& sb) {
            sr = lr;
            sb = r * (c.cols / w / 256) + lb;
        };
    }
    if (!c.parts.empty()) {
        return [=](std::uint64_t lr, std::uint64_t lb, std::uint64_t& sr, std::uint64_t& sb) {
            std::uint64_t base = 0, lbase = 0;
            sb = lb;
            for (const std::uint64_t part : c.parts) {
                const std::uint64_t h = part / w;
                if (lr < lbase + h) { sr = base + r * h + (lr - lbase); return; }
                base += part;
                lbase += h;
            }
            sr = ~std::uint64_t{0} >> 1;
        };
    }
    return [=](std::uint64_t lr, std::uint64_t lb, std::uint64_t& sr, std::uint64_t& sb) {
        sr = r * (c.rows / w) + lr;
        sb = lb;
    };
}

void run_case(const RoleCase& c, const char* fmt_name, std::uint64_t block_bytes, bool cover_check) {
    const std::vector<std::uint8_t> payload = make_payload(c.rows, c.cols, block_bytes);
    const std::uint64_t full_bpr = c.cols / 256;
    for (const int world : {2, 4}) {
        const std::string tag = std::string(fmt_name) + " " + c.name + " w=" + std::to_string(world);
        std::vector<std::uint8_t> cover;
        if (cover_check) { cover.assign(static_cast<std::size_t>(c.rows * full_bpr), 0); }
        bool all_ok = true;
        for (int rank = 0; rank < world; ++rank) {
            std::vector<std::uint8_t> img;
            try {
                img = ggml_shard_image_raw(payload.data(), c.rows, c.cols, block_bytes, spec_for(c, rank, world));
            } catch (const std::exception& e) {
                check(false, tag + " rank " + std::to_string(rank) + " threw: " + e.what());
                all_ok = false;
                continue;
            }
            const std::uint64_t lr = local_rows_of(c, world), lc = local_cols_of(c, world);
            check(img.size() == ggml_shard_bytes_raw(lr, lc, block_bytes), tag + " rank " + std::to_string(rank) + " size == ggml_shard_bytes");
            all_ok &= image_matches(img, lr, lc, block_bytes, oracle(c, rank, world), cover_check ? &cover : nullptr, full_bpr);
        }
        check(all_ok, tag + " every rank's image == oracle");
        if (cover_check) {
            bool once = true;
            for (const std::uint8_t n : cover) { once &= (n == 1); }
            check(once, tag + " the ranks partition the source blocks (each used exactly once)");
        }
    }
}

}

int main() {
    struct Fmt { const char* name; std::uint64_t bytes; };
    const Fmt fmts[] = {{"IQ4_XS", 136}, {"IQ3_S", 110}, {"IQ3_XXS", 98}};

    const RoleCase gate_up{"mlp/gate_up [34816,5120]", 34816, 5120, {17408, 17408}, false, false};
    const RoleCase down{"mlp/down [5120,17408]", 5120, 17408, {}, true, false};
    const RoleCase attn_qkv{"attention/query_key_gate_value [14336,5120]", 14336, 5120, {6144, 1024, 6144, 1024}, false, false};
    const RoleCase attn_out{"attention/output [5120,6144]", 5120, 6144, {}, true, false};
    const RoleCase gdn_in{"gdn/query_key_value_z [16384,5120]", 16384, 5120, {2048, 2048, 6144, 6144}, false, false};
    const RoleCase gdn_out{"gdn/output tiled-V [5120,6144]", 5120, 6144, {}, true, true};
    const RoleCase head_{"output_head [141312,5120]", 141312, 5120, {}, false, false};

    for (const Fmt& f : fmts) {
        std::printf("== %s (%llu B / super-block)\n", f.name, static_cast<unsigned long long>(f.bytes));
        run_case(gate_up, f.name, f.bytes, true);
        run_case(down, f.name, f.bytes, true);
        run_case(attn_qkv, f.name, f.bytes, true);
        run_case(attn_out, f.name, f.bytes, true);
        run_case(gdn_in, f.name, f.bytes, true);
        run_case(gdn_out, f.name, f.bytes, true);
    }
    run_case(head_, "IQ4_XS", 136, true);

    {
        const std::uint64_t bb = 110;
        const std::vector<std::uint8_t> payload = make_payload(gdn_out.rows, gdn_out.cols, bb);
        GgmlShardSpec contiguous;
        contiguous.rows = {{0, gdn_out.rows}};
        contiguous.cols = ggml_rowk_cols_raw(false, 0, 2, gdn_out.cols);
        const std::vector<std::uint8_t> bad = ggml_shard_image_raw(payload.data(), gdn_out.rows, gdn_out.cols, bb, contiguous);
        const bool matches_tiled_oracle =
            image_matches(bad, gdn_out.rows, gdn_out.cols / 2, bb, oracle(gdn_out, 0, 2), nullptr, gdn_out.cols / 256);
        check(!matches_tiled_oracle, "RED arm: contiguous halves of a tiled-V tensor are refused by the tiled oracle");
        const std::vector<std::uint8_t> good = ggml_shard_image_raw(payload.data(), gdn_out.rows, gdn_out.cols, bb, spec_for(gdn_out, 0, 2));
        check(good != bad, "RED arm: the tiled shard and the contiguous shard are different bytes");
    }

    {
        const std::vector<GgmlColRange> r0 = ggml_rowk_cols_raw(true, 0, 2, 6144), r1 = ggml_rowk_cols_raw(true, 1, 2, 6144);
        check(r0.size() == 3 && r0[0].col0 == 0 && r0[0].columns == 1024 && r0[1].col0 == 2048 && r0[2].col0 == 4096, "tiled-V rank 0 ranges {0, 2048, 4096} x 1024");
        check(r1.size() == 3 && r1[0].col0 == 1024 && r1[1].col0 == 3072 && r1[2].col0 == 5120, "tiled-V rank 1 ranges {1024, 3072, 5120} x 1024");
        const std::vector<GgmlColRange> p0 = ggml_rowk_cols_raw(false, 0, 2, 17408), p1 = ggml_rowk_cols_raw(false, 1, 2, 17408);
        check(p0.size() == 1 && p0[0].col0 == 0 && p0[0].columns == 8704 && p1[0].col0 == 8704 && p1[0].columns == 8704, "plain K split of 17408 columns at world 2");
    }

    {
        auto throws = [](const std::function<void()>& f) { try { f(); } catch (const std::exception&) { return true; } return false; };
        const std::vector<std::uint8_t> small = make_payload(512, 5120, 110);
        check(throws([&] { (void)ggml_rowk_cols_raw(false, 0, 2, 5120 + 256); }), "an odd super-block count does not split at world 2");
        check(throws([&] { (void)ggml_rowk_cols_raw(false, 2, 2, 5120); }), "rank >= world refused");
        check(throws([&] { (void)ggml_rowk_cols_raw(true, 0, 2, 5120); }), "a tiled tensor that is not the 16 x 3 x 128 GDN output refused");
        check(throws([&] { (void)ggml_rowk_cols_raw(true, 0, 16, 6144); }), "16 K heads do not split into whole super-blocks at world 16");
        check(throws([&] { GgmlShardSpec s; s.rows = {{500, 100}}; (void)ggml_shard_image_raw(small.data(), 512, 5120, 110, s); }), "row range past the tensor refused");
        check(throws([&] { GgmlShardSpec s; s.rows = {{0, 1}}; s.cols = {{128, 256}}; (void)ggml_shard_image_raw(small.data(), 512, 5120, 110, s); }), "a column range off the super-block grid refused");
        check(throws([&] { GgmlShardSpec s; s.rows = {{0, 1}}; s.cols = {{4864, 512}}; (void)ggml_shard_image_raw(small.data(), 512, 5120, 110, s); }), "a column range past the row refused");
        check(throws([&] { GgmlShardSpec s; (void)ggml_shard_image_raw(small.data(), 512, 5120, 110, s); }), "an empty row selection refused");
    }

    std::printf("\nggml_shard_host: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
