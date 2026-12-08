#include "cpu_trellis.h"
#include "cpu_trellis_decode.hpp"
#include "cpu_trellis_hadamard.hpp"
#include "cpu_trellis_states.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace starlight::flash_next::trellis {
namespace {

using detail::TqIsa;
using detail::kTqBlock;
using detail::tq_block_bytes;
using detail::tq_isa;
using detail::tq_isa_name;
using detail::tq_rows;
using detail::tq_supported;

constexpr int kQ8_0Block = 32;
constexpr std::size_t kQ8_0Bytes = 34;

std::uint16_t float_to_fp16(float v) {
    return detail::tq_detail::tq_fp16_bits_trunc(v);
}

void quant_q8_0_row(const float* x, int n, std::uint8_t* dst) {
    for (int b0 = 0; b0 < n; b0 += kQ8_0Block) {
        float amax = 0.f;
        for (int j = 0; j < kQ8_0Block; ++j) amax = std::max(amax, std::fabs(x[b0 + j]));
        const float d = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = d > 0.f ? 1.f / d : 0.f;
        std::uint8_t* blk = dst + std::size_t(b0 / kQ8_0Block) * kQ8_0Bytes;
        const std::uint16_t dh = float_to_fp16(d);
        std::memcpy(blk, &dh, 2);
        std::int8_t* q = reinterpret_cast<std::int8_t*>(blk + 2);
        for (int j = 0; j < kQ8_0Block; ++j) {
            const float v = x[b0 + j] * inv;
            q[j] = (std::int8_t) std::lround(std::max(-127.f, std::min(127.f, v)));
        }
    }
}

std::size_t row_bytes(int type, int n) { return std::size_t(n / kTqBlock) * tq_block_bytes(type); }

}

bool trellis_expert_supported(int gu_type, int d_type, int D, int FF) noexcept {
    if (gu_type != kGgmlTq2T || d_type != kGgmlTq2T) return false;
    if (!tq_supported(gu_type) || !tq_supported(d_type)) return false;
    if (D % kTqBlock != 0 || FF % kTqBlock != 0) return false;
    if (FF % 32 != 0 || D % 64 != 0) return false;
    return D == 2560 && FF == 640;
}

const char* trellis_cpu_isa_name() noexcept { return tq_isa_name(tq_isa()); }

void trellis_expert_one(int gu_type, int d_type, int D, int FF, const std::uint8_t* gate, const std::uint8_t* up,
                        const std::uint8_t* down, const float* x_unrotated, float* y_out) {
    const int block = trellis_host_block();
    const float* gu_signs = trellis_host_signs(D);
    const float* d_signs = trellis_host_signs(FF);

    thread_local std::vector<float> x_rot, g_row, u_row, h_ff;
    x_rot.assign(x_unrotated, x_unrotated + D);
    trellis_hadamard_rotate(x_rot.data(), D, block, gu_signs);

    const std::size_t xq_row = std::size_t(D / kQ8_0Block) * kQ8_0Bytes;
    thread_local std::unique_ptr<std::uint8_t[]> xq_mem, hq_mem;
    thread_local std::size_t xq_cap = 0, hq_cap = 0;
    thread_local std::uint8_t* xq = nullptr;
    thread_local std::uint8_t* hq = nullptr;
    if (xq_cap < xq_row + 64) {
        xq_mem.reset(new std::uint8_t[xq_row + 64]);
        xq_cap = xq_row + 64;
        xq = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(xq_mem.get()) + 63) & ~std::uintptr_t(63));
    }
    quant_q8_0_row(x_rot.data(), D, xq);

    if (g_row.size() < std::size_t(FF)) g_row.resize(FF);
    if (u_row.size() < std::size_t(FF)) u_row.resize(FF);
    if (h_ff.size() < std::size_t(FF)) h_ff.resize(FF);

    const std::size_t gu_row = row_bytes(gu_type, D);
    const TqIsa isa = tq_isa();
    const void* act1[1] = {xq};
    float* gp[1] = {g_row.data()};
    float* upp[1] = {u_row.data()};
    tq_rows(isa, gu_type, gate, gu_row, D, act1, 1, gp, 0, FF);
    tq_rows(isa, gu_type, up, gu_row, D, act1, 1, upp, 0, FF);
    for (int r = 0; r < FF; ++r) {
        const float g = g_row[std::size_t(r)];
        h_ff[std::size_t(r)] = (g / (1.f + std::exp(-g))) * u_row[std::size_t(r)];
    }

    trellis_hadamard_rotate(h_ff.data(), FF, block, d_signs);
    const std::size_t hq_row = std::size_t(FF / kQ8_0Block) * kQ8_0Bytes;
    if (hq_cap < hq_row + 64) {
        hq_mem.reset(new std::uint8_t[hq_row + 64]);
        hq_cap = hq_row + 64;
        hq = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(hq_mem.get()) + 63) & ~std::uintptr_t(63));
    }
    quant_q8_0_row(h_ff.data(), FF, hq);

    const std::size_t d_row = row_bytes(d_type, FF);
    const void* act2[1] = {hq};
    float* out1[1] = {y_out};
    tq_rows(isa, d_type, down, d_row, FF, act2, 1, out1, 0, D);
}


}
