#include "backend/hip/ops/mxfp4_requant.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void read_exact(std::vector<std::uint8_t>& buf, std::size_t n) {
    buf.resize(n);
    std::size_t got = 0;
    while (got < n) {
        const std::size_t r = std::fread(buf.data() + got, 1, n - got, stdin);
        if (r == 0) { std::fprintf(stderr, "stdin underrun\n"); std::exit(3); }
        got += r;
    }
}

void write_all(const std::uint8_t* p, std::size_t n) {
    if (std::fwrite(p, 1, n, stdout) != n) { std::fprintf(stderr, "stdout write failed\n"); std::exit(3); }
}

}

int main(int argc, char** argv) {
    const bool v2 = (argc > 1 && std::string(argv[1]) == "v2");
    std::vector<std::uint8_t> head;
    read_exact(head, 12);
    std::uint32_t R, C;
    float divisor_bits;
    std::memcpy(&R, head.data(), 4);
    std::memcpy(&C, head.data() + 4, 4);
    std::memcpy(&divisor_bits, head.data() + 8, 4);

    const std::size_t codes_bytes = static_cast<std::size_t>(R) * (C / 2);
    const std::size_t codes_off   = 0;
    const std::size_t scale_off   = (codes_bytes + 255u) / 256u * 256u;
    const std::size_t scale_bytes = static_cast<std::size_t>(R) * (C / 16);
    std::vector<std::uint8_t> payload;
    read_exact(payload, scale_off + scale_bytes);

    std::vector<std::uint8_t> mx(codes_bytes), ws(static_cast<std::size_t>(C / 32) * R),
        wref(R), view(scale_bytes);
    const starlight::ops::detail::Mxfp4RequantStats st =
        starlight::ops::detail::requant_nvfp4_to_mxfp4_host(
            payload.data() + codes_off, payload.data() + scale_off,
            static_cast<int>(R), static_cast<int>(C), divisor_bits,
            mx.data(), ws.data(), wref.data());
    starlight::ops::detail::emit_e4m3_view_from_ws(ws.data(), static_cast<int>(R),
                                                static_cast<int>(C), view.data());

    std::int64_t oob = 0;
    for (const std::uint8_t wsb : ws) {
        const int k = static_cast<int>(wsb) - 127;
        if (k < -12 || k > 2) { ++oob; }
    }
    const std::uint8_t oob_flag = oob > 0 ? 1 : 0;
    if (v2) {
        const std::size_t plane32_bytes = static_cast<std::size_t>(R) * (C / 32);
        std::vector<std::uint8_t> plane32(plane32_bytes, 0);
        starlight::ops::detail::emit_ue8m0_plane_from_ws(ws.data(), static_cast<int>(R),
                                                      static_cast<int>(C), plane32.data());
        std::vector<std::uint8_t> out(scale_off + plane32_bytes + 4, 0);
        std::memcpy(out.data() + codes_off, mx.data(), codes_bytes);
        std::memcpy(out.data() + scale_off, plane32.data(), plane32_bytes);
        const std::uint32_t folded = 0x3F800000u;
        std::memcpy(out.data() + scale_off + plane32_bytes, &folded, 4);
        write_all(&oob_flag, 1);
        write_all(out.data(), out.size());
        std::fprintf(stderr, "[mxfp4-requant-tool-v2] %ux%u relRMS=%.4f max_dsh=%d oob=%lld\n",
                     R, C, st.rel_rms(), st.max_dsh, static_cast<long long>(oob));
        return 0;
    }
    write_all(&oob_flag, 1);
    if (oob_flag == 0) {
        std::vector<std::uint8_t> out(scale_off + scale_bytes + 4, 0);
        std::memcpy(out.data() + codes_off, mx.data(), codes_bytes);
        std::memcpy(out.data() + scale_off, view.data(), scale_bytes);
        const std::uint32_t folded = 0x42800000u;
        std::memcpy(out.data() + scale_off + scale_bytes, &folded, 4);
        write_all(out.data(), out.size());
        std::fprintf(stderr, "[mxfp4-requant-tool] %ux%u relRMS=%.4f max_dsh=%d\n", R, C,
                     st.rel_rms(), st.max_dsh);
    } else {
        std::fprintf(stderr, "[mxfp4-requant-tool] %ux%u oob=%lld -> keep NVFP4\n", R, C,
                     static_cast<long long>(oob));
    }
    return 0;
}
