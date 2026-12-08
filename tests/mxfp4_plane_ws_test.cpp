#include "backend/hip/ops/mxfp4_requant.h"
#include "artifact/reader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

using starlight::ops::detail::emit_e4m3_view_from_ws;
using starlight::ops::detail::emit_ue8m0_plane_from_ws;
using starlight::ops::detail::nvfp4_scale_offset_host;
using starlight::ops::detail::requant_nvfp4_to_mxfp4_host;
using starlight::ops::detail::ue8m0_scale_offset_host;

namespace {

std::uint64_t g_state = 0x243F6A8885A308D3ull;

std::uint8_t next_byte() {
    g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint8_t>(g_state >> 56);
}

std::int64_t count_oob(const std::vector<std::uint8_t>& ws) {
    std::int64_t oob = 0;
    for (const std::uint8_t wsb : ws) {
        const int k = static_cast<int>(wsb) - 127;
        if (k < -12 || k > 2) { ++oob; }
    }
    return oob;
}

int derive_ws_byte(const std::vector<std::uint8_t>& plane, int row, int blk, int k_scale_tiles) {
    const std::uint8_t pb = plane[nvfp4_scale_offset_host(row, blk * 2, k_scale_tiles)];
    return static_cast<int>(pb >> 3) - 13 + 127;
}

int fail(const char* what, int R, int C) {
    std::fprintf(stderr, "FAIL: %s (R=%d C=%d)\n", what, R, C);
    return 1;
}

int run_case(int R, int C, std::uint64_t seed) {
    const std::size_t codes_bytes = static_cast<std::size_t>(R) * (C / 2);
    const std::size_t plane_bytes =
        static_cast<std::size_t>((R + 127) / 128) * (C / 64) * 512;
    std::vector<std::uint8_t> codes(codes_bytes), plane(plane_bytes);
    std::vector<std::uint8_t> mx(codes_bytes);
    std::vector<std::uint8_t> ws(static_cast<std::size_t>(C / 32) * R);
    std::vector<std::uint8_t> wref(R);

    g_state = seed;
    for (auto& b : codes) { b = next_byte(); }
    for (auto& b : plane) { b = next_byte() & 0x7F; }

    (void)requant_nvfp4_to_mxfp4_host(codes.data(), plane.data(), R, C, 10000.0f,
                                      mx.data(), ws.data(), wref.data());
    std::vector<std::uint8_t> view(plane_bytes);
    emit_e4m3_view_from_ws(ws.data(), R, C, view.data());
    const int k_scale_tiles = C / 64;
    const int groups32 = C / 32;

    const std::size_t plane32_bytes =
        static_cast<std::size_t>((R + 127) / 128) * (C / 128) * 512;
    std::vector<std::uint8_t> view32(plane32_bytes);
    emit_ue8m0_plane_from_ws(ws.data(), R, C, view32.data());
    const int k32_tiles = C / 128;
    for (int row = 0; row < R; ++row) {
        for (int blk = 0; blk < groups32; ++blk) {
            const int want = static_cast<int>(ws[static_cast<std::size_t>(blk) * R + row]);
            const int got32 =
                view32[static_cast<std::size_t>(ue8m0_scale_offset_host(row, blk, k32_tiles))];
            if (got32 != want) {
                std::fprintf(stderr,
                             "FAIL: v2 plane byte != requant Ws row=%d blk=%d got=%d want=%d\n",
                             row, blk, got32, want);
                return 1;
            }
            const int k = want - 127;
            const int e6 = k + 13;
            if (e6 >= 1 && e6 <= 15) {
                const int derived = derive_ws_byte(view, row, blk, k_scale_tiles);
                if (derived != got32) {
                    std::fprintf(stderr,
                                 "FAIL: v1-derived != v2 byte row=%d blk=%d v1=%d v2=%d\n",
                                 row, blk, derived, got32);
                    return 1;
                }
            }
        }
    }

    for (int row = 0; row < R; ++row) {
        for (int blk = 0; blk < groups32; ++blk) {
            const int k = static_cast<int>(ws[static_cast<std::size_t>(blk) * R + row]) - 127;
            const int e6 = k + 13;
            if (e6 >= 1 && e6 <= 15) {
                const int derived = derive_ws_byte(view, row, blk, k_scale_tiles);
                const int want = k + 127;
                if (derived != want) {
                    std::fprintf(stderr,
                                 "FAIL: in-range derivation mismatch row=%d blk=%d k=%d "
                                 "derived=%d want=%d (seed=%llu)\n",
                                 row, blk, k, derived, want,
                                 static_cast<unsigned long long>(seed));
                    return 1;
                }
            }
        }
    }

    std::int64_t diverge = 0;
    for (int row = 0; row < R; ++row) {
        for (int blk = 0; blk < groups32; ++blk) {
            const int k = static_cast<int>(ws[static_cast<std::size_t>(blk) * R + row]) - 127;
            const int e6 = k + 13;
            if (e6 < 1 || e6 > 15) {
                ++diverge;
                const int derived = derive_ws_byte(view, row, blk, k_scale_tiles);
                const int want = k + 127;
                if (derived == want) {
                    return fail("saturated group derived EXACT value (impossible)", R, C);
                }
            }
        }
    }
    if (diverge != count_oob(ws)) {
        return fail("oob gate count != saturated group count", R, C);
    }
    return 0;
}

}

int main() {
    struct Shape { int r; int c; };
    const Shape census[] = {
        {48, 16384},
        {64, 17408},
        {64, 6144},
        {48, 14336},
        {256, 5120},
        {64, 34816},
        {16, 10240},
    };
    int cases = 0;
    for (const Shape& sh : census) {
        for (std::uint64_t seed : {0x243F6A8885A308D3ull, 0x13198A2E03707344ull}) {
            if (run_case(sh.r, sh.c, seed + cases) != 0) { return 1; }
            ++cases;
        }
    }
    for (int c : {128, 256, 512, 1024}) {
        for (std::uint64_t s = 0; s < 24; ++s) {
            if (run_case(32, c, 0xC0FFEEull + s * 7919 + c) != 0) { return 1; }
            ++cases;
        }
    }

    {
        const int R = 16, C = 512;
        const std::size_t codes_bytes = static_cast<std::size_t>(R) * (C / 2);
        const std::size_t plane_bytes = static_cast<std::size_t>((R + 127) / 128) * (C / 64) * 512;
        std::vector<std::uint8_t> codes(codes_bytes, 0x11), plane(plane_bytes, 0x01);
        std::vector<std::uint8_t> mx(codes_bytes);
        std::vector<std::uint8_t> ws(static_cast<std::size_t>(C / 32) * R);
        std::vector<std::uint8_t> wref(R);
        (void)requant_nvfp4_to_mxfp4_host(codes.data(), plane.data(), R, C, 2.0f,
                                          mx.data(), ws.data(), wref.data());
        const std::int64_t oob = count_oob(ws);
        if (oob == 0) {
            std::fprintf(stderr, "FAIL: crafted tiny-scale tensor produced no oob — "
                                 "RED fixture not firing\n");
            return 1;
        }
        std::vector<std::uint8_t> view(plane_bytes);
        emit_e4m3_view_from_ws(ws.data(), R, C, view.data());
        int bad = 0;
        const int k_scale_tiles = C / 64;
        for (int row = 0; row < R; ++row) {
            for (int blk = 0; blk < C / 32; ++blk) {
                const int k = static_cast<int>(ws[static_cast<std::size_t>(blk) * R + row]) - 127;
                if (k < -12) {
                    const int derived = derive_ws_byte(view, row, blk, k_scale_tiles);
                    if (derived != k + 127) { ++bad; }
                }
            }
        }
        if (bad == 0) {
            std::fprintf(stderr, "FAIL: oob derivation matched — divergence class missing\n");
            return 1;
        }
        ++cases;
    }

    std::printf("[mxfp4-plane-ws] PASS: %d cases — in-range derivation bit-exact, "
                "oob gate == saturation, oob derivation diverges (gate is load-bearing)\n",
                cases);

    {
        using starlight::artifact::BlockScaleGeometry;
        using starlight::artifact::NumericFormat;
        using starlight::artifact::StorageLayout;
        using starlight::artifact::block_scale_geometry;
        using starlight::artifact::format_name;
        using starlight::artifact::layout_name;
        using starlight::artifact::parse_format;
        using starlight::artifact::parse_layout;
        using starlight::artifact::tensor_encoded_size;
        if (std::string(format_name(NumericFormat::MXFP4V2)) != "MXFP4V2") { return 1; }
        if (std::string(layout_name(StorageLayout::BlockScaleK32M128x4V1)) !=
            "blockscale-k32-m128x4-v1") { return 1; }
        if (parse_format("MXFP4V2") != NumericFormat::MXFP4V2) { return 1; }
        if (parse_layout("blockscale-k32-m128x4-v1") != StorageLayout::BlockScaleK32M128x4V1) {
            return 1;
        }
        bool threw = false;
        try {
            (void)tensor_encoded_size(StorageLayout::BlockScaleK16M128x4V1, NumericFormat::MXFP4V2,
                                      std::span<const std::uint64_t>());
        } catch (const std::exception&) { threw = true; }
        if (!threw) { return fail("K16 layout accepted MXFP4V2 (must refuse)", 0, 0); }
        threw = false;
        try {
            (void)tensor_encoded_size(StorageLayout::BlockScaleK32M128x4V1, NumericFormat::MXFP4,
                                      std::span<const std::uint64_t>());
        } catch (const std::exception&) { threw = true; }
        if (!threw) { return fail("K32 layout accepted MXFP4 (must refuse)", 0, 0); }
        const std::uint64_t shapes[][2] = {
            {16384, 5120}, {14336, 5120}, {5120, 6144}, {5120, 17408}, {34816, 5120},
        };
        for (const auto& sh : shapes) {
            const std::span<const std::uint64_t> sp(sh, 2);
            const BlockScaleGeometry v1 = block_scale_geometry(NumericFormat::MXFP4, sp);
            const BlockScaleGeometry v2 = block_scale_geometry(NumericFormat::MXFP4V2, sp);
            if (v2.code_plane_bytes != v1.code_plane_bytes) {
                return fail("v2 code plane != v1", (int)sh[0], (int)sh[1]);
            }
            if (v2.scale_plane_bytes * 2 != v1.scale_plane_bytes) {
                return fail("v2 scale plane is not exactly half of v1", (int)sh[0], (int)sh[1]);
            }
            if (v2.groups_per_row * 2 != v1.groups_per_row || v2.k_tiles * 2 != v1.k_tiles) {
                return fail("v2 group/tile counts wrong", (int)sh[0], (int)sh[1]);
            }
            if (v2.scale_plane_offset != v1.scale_plane_offset) {
                return fail("v2 scale plane offset moved (codes identical)", (int)sh[0], (int)sh[1]);
            }
            if (tensor_encoded_size(StorageLayout::BlockScaleK32M128x4V1, NumericFormat::MXFP4V2,
                                    sp) != v2.encoded_bytes) {
                return fail("tensor_encoded_size disagrees with geometry", (int)sh[0], (int)sh[1]);
            }
            ++cases;
        }
    }

    std::printf("[mxfp4v2-geometry] PASS\n");
    return 0;
}
