#include "cpu_trellis.h"

#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

namespace {

std::uint64_t fnv1a(std::uint64_t h, const void* p, std::size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

}

int main() {
    constexpr int D = 2560, kTrials = 200;
    const std::size_t act_bytes = starlight::flash_next::trellis::trellis_act_bytes();
    std::vector<float> x(static_cast<std::size_t>(D));
    std::vector<std::uint8_t> act(act_bytes);
    std::mt19937_64 rng(0x5eed20261119ull);
    std::uint64_t h_ord = 0xcbf29ce484222325ull, h_tiny = 0xcbf29ce484222325ull, h_dyadic = 0xcbf29ce484222325ull;
    for (int t = 0; t < kTrials; ++t) {
        if (t < 100) {
            for (int i = 0; i < D; ++i) {
                const double u = (static_cast<double>(rng() >> 11) / 1048576.0) - 0.5;
                const double m = (rng() & 1u) ? 4.0 : 0.25;
                x[static_cast<std::size_t>(i)] = static_cast<float>(u * m);
            }
            starlight::flash_next::trellis::trellis_prepare_token(D, x.data(), act.data());
            h_ord = fnv1a(h_ord, act.data(), act_bytes);
        } else if (t < 150) {
            for (int i = 0; i < D; ++i) {
                const double u = (static_cast<double>(rng() >> 11) / 1048576.0) - 0.5;
                const double m = (t & 1) ? 6e-8 : 1.2e-7;
                x[static_cast<std::size_t>(i)] = static_cast<float>(u * m);
            }
            starlight::flash_next::trellis::trellis_prepare_token(D, x.data(), act.data());
            h_tiny = fnv1a(h_tiny, act.data(), act_bytes);
        } else {
            for (int i = 0; i < D; ++i)
                x[static_cast<std::size_t>(i)] = static_cast<float>(static_cast<int>(rng() % 257) - 128) * 0.5f * ((rng() & 1u) ? 1.f : -1.f);
            starlight::flash_next::trellis::trellis_prepare_token(D, x.data(), act.data());
            h_dyadic = fnv1a(h_dyadic, act.data(), act_bytes);
        }
    }
    std::printf("ordinary %016lx tiny %016lx dyadic %016lx\n", h_ord, h_tiny, h_dyadic);
    return 0;
}
