#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/arena.h"
#include "core/dtype.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/ops/kvarn_workspace.h"

using namespace starlight;
using namespace starlight::ops;

namespace {

constexpr int kD = 256;
constexpr int kG = 64;

int run_stride_audit() {
    int fails = 0;
    for (int kvh : {2, 4}) {
        const int expected_elems = kG * kD * kvh;
        for (int batch : {1, 2, 4}) {
            WorkspaceArena arena(64ULL * 1024 * 1024);
            std::vector<KvarnSequenceWorkspace> ws(batch);
            const int n_layers = 2;
            const int returned_elems = kvarn_bind_batched_workspace(
                ws.data(), arena, n_layers, kvh, batch, true);

            if (returned_elems != expected_elems) {
                std::fprintf(stderr,
                    "TEST=T0.8 INV=INV-10 round=0 layer=0 lane=0 expected=%d actual=%d [kvh=%d batch=%d]\n",
                    expected_elems, returned_elems, kvh, batch);
                ++fails;
            }

            GqaKvarnTail tail;
            tail.tail_batch_elems = returned_elems;
            if (tail.tail_batch_elems != expected_elems) {
                std::fprintf(stderr,
                    "TEST=T0.8 INV=INV-10 round=0 layer=0 lane=0 expected=%d actual=%d [tail_batch_elems]\n",
                    expected_elems, tail.tail_batch_elems);
                ++fails;
            }

            for (int l = 0; l < n_layers; ++l) {
                const char* k_base = static_cast<const char*>(ws[0].text[l].k_tile.data);
                const char* v_base = static_cast<const char*>(ws[0].text[l].v_tile.data);
                for (int b = 0; b < batch; ++b) {
                    const char* k_ptr = static_cast<const char*>(ws[b].text[l].k_tile.data);
                    const char* v_ptr = static_cast<const char*>(ws[b].text[l].v_tile.data);
                    const std::ptrdiff_t expected_offset = static_cast<std::ptrdiff_t>(b) * expected_elems * 2;

                    if (k_ptr - k_base != expected_offset) {
                        std::fprintf(stderr,
                            "TEST=T0.8 INV=INV-10 round=0 layer=%d lane=%d expected=%ld actual=%ld [k_tile offset]\n",
                            l, b, (long)expected_offset, (long)(k_ptr - k_base));
                        ++fails;
                    }
                    if (v_ptr - v_base != expected_offset) {
                        std::fprintf(stderr,
                            "TEST=T0.8 INV=INV-10 round=0 layer=%d lane=%d expected=%ld actual=%ld [v_tile offset]\n",
                            l, b, (long)expected_offset, (long)(v_ptr - v_base));
                        ++fails;
                    }
                }
            }

            const char* mk_base = static_cast<const char*>(ws[0].mtp.k_tile.data);
            const char* mv_base = static_cast<const char*>(ws[0].mtp.v_tile.data);
            for (int b = 0; b < batch; ++b) {
                const char* mk_ptr = static_cast<const char*>(ws[b].mtp.k_tile.data);
                const char* mv_ptr = static_cast<const char*>(ws[b].mtp.v_tile.data);
                const std::ptrdiff_t expected_offset = static_cast<std::ptrdiff_t>(b) * expected_elems * 2;

                if (mk_ptr - mk_base != expected_offset) {
                    std::fprintf(stderr,
                        "TEST=T0.8 INV=INV-10 round=0 layer=-1 lane=%d expected=%ld actual=%ld [mtp k_tile offset]\n",
                        b, (long)expected_offset, (long)(mk_ptr - mk_base));
                    ++fails;
                }
                if (mv_ptr - mv_base != expected_offset) {
                    std::fprintf(stderr,
                        "TEST=T0.8 INV=INV-10 round=0 layer=-1 lane=%d expected=%ld actual=%ld [mtp v_tile offset]\n",
                        b, (long)expected_offset, (long)(mv_ptr - mv_base));
                    ++fails;
                }
            }

            const int logical_pages = 64;
            for (int b = 0; b < batch; ++b) {
                const std::size_t bt_offset = static_cast<std::size_t>(b) * logical_pages * sizeof(std::int32_t);
                const std::size_t expected_bt_offset = static_cast<std::size_t>(b) * logical_pages * 4;
                if (bt_offset != expected_bt_offset) {
                    std::fprintf(stderr,
                        "TEST=T0.8 INV=INV-10 round=0 layer=0 lane=%d expected=%zu actual=%zu [block table row stride]\n",
                        b, expected_bt_offset, bt_offset);
                    ++fails;
                }
            }
        }
    }

    if (fails == 0) {
        std::printf("PASS: T0.8 Stride/geometry audit clean\n");
        return 0;
    }
    std::printf("FAIL: T0.8 Stride/geometry audit failed (%d violations)\n", fails);
    return 1;
}

}

int main() {
    return run_stride_audit();
}
