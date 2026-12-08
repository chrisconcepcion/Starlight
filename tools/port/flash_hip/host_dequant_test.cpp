#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "host_dequant.h"

namespace {
using namespace starlight::flash_next::hostq;

struct TypeTraits {
    const char* type_name;
    std::int64_t blck_size;
    std::int64_t blck_size_interleave;
    std::size_t type_size;
    bool is_quantized;
    void (*to_float)(const void* x, float* y, std::int64_t k);
};
using GetTraits = const TypeTraits* (*)(int);

std::uint16_t half_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    int e = int((u >> 23) & 0xff) - 127 + 15;
    std::uint32_t m = u & 0x7fffff;
    if (e <= 0) return std::uint16_t(sign);
    if (e >= 31) return std::uint16_t(sign | 0x7bff);
    std::uint32_t h = (std::uint32_t(e) << 10) | (m >> 13);
    if ((m & 0x1fff) > 0x1000 || ((m & 0x1fff) == 0x1000 && (h & 1))) ++h;
    return std::uint16_t(sign | h);
}

}

int main(int argc, char** argv) {
    const char* so = argc > 1 ? argv[1] : "/home/alice/beellama.cpp/build/bin/libggml-base.so";
    void* h = dlopen(so, RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        std::fprintf(stderr, "dlopen %s: %s\n", so, dlerror());
        return 2;
    }
    auto get = reinterpret_cast<GetTraits>(dlsym(h, "ggml_get_type_traits"));
    if (!get) {
        std::fprintf(stderr, "ggml_get_type_traits not found\n");
        return 2;
    }
    std::mt19937_64 rng(12345);
    int bad = 0;
    for (int type_id : {kQ4K, kIq4nl}) {
        const TypeTraits* tt = get(type_id);
        int be = 0, bb = 0;
        if (!block_geometry(type_id, be, bb)) {
            std::printf("FAIL %d: no geometry\n", type_id);
            return 1;
        }
        if (tt->blck_size != be || int(tt->type_size) != bb || !tt->to_float) {
            std::printf("FAIL %s: ggml says block %lld / %zu bytes, the header says %d / %d\n", tt->type_name, (long long)tt->blck_size, tt->type_size, be, bb);
            return 1;
        }
        const int nblocks = 4096;
        std::vector<std::uint8_t> blocks(std::size_t(nblocks) * bb);
        for (auto& x : blocks) x = std::uint8_t(rng());
        for (int i = 0; i < nblocks; ++i) {
            std::uint8_t* b = blocks.data() + std::size_t(i) * bb;
            const float d = std::ldexp(1.f + float(rng() % 1000) / 1000.f, int(rng() % 10) - 8);
            const std::uint16_t dh = half_bits(d);
            std::memcpy(b, &dh, 2);
            if (type_id == kQ4K) {
                const std::uint16_t mh = half_bits(std::ldexp(1.f + float(rng() % 1000) / 1000.f, int(rng() % 10) - 8));
                std::memcpy(b + 2, &mh, 2);
            }
        }
        std::vector<float> ref(std::size_t(nblocks) * be), got(std::size_t(nblocks) * be);
        tt->to_float(blocks.data(), ref.data(), std::int64_t(nblocks) * be);
        for (int i = 0; i < nblocks; ++i) dequant_block(type_id, blocks.data() + std::size_t(i) * bb, got.data() + std::size_t(i) * be);
        std::size_t diff = 0, first = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            if (std::memcmp(&ref[i], &got[i], 4) != 0) {
                if (!diff) first = i;
                ++diff;
            }
        std::printf("%s: %d random blocks, %zu of %zu values differ%s\n", tt->type_name, nblocks, diff, ref.size(), diff ? "  <-- FAIL" : "  (bit-identical)");
        if (diff) {
            std::printf("  first at %zu: ggml %.9g, header %.9g\n", first, ref[first], got[first]);
            ++bad;
        }
    }
    std::printf(bad ? "FAILED\n" : "OK\n");
    return bad ? 1 : 0;
}
