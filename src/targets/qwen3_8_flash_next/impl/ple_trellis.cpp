#define STARLIGHT_TQ_LUT_SPACE
#include "cpu_trellis_ggml_common.h"
#include "cpu_trellis_states.hpp"
#include "ple_quant.h"

#ifdef STARLIGHT_PLE_TRELLIS_SABOTAGE
#define TQ_IDX0(x) (((x) >> 21) ^ 1u)
#else
#define TQ_IDX0(x) ((x) >> 21)
#endif

namespace starlight::flash_next::plequant {
namespace {

namespace td = starlight::flash_next::trellis::detail::tq_detail;

inline float point(std::uint32_t i, int j) { return td::tq_half_to_float(tq_lut_f16[2 * i + static_cast<std::uint32_t>(j)]); }

template <int KB>
void deq_tqp(const std::uint8_t* p, float* y) {
    const float d = td::tq_half_to_float(td::tq_ld16(p));
    for (int t = 0; t < 64; ++t) {
        const std::uint32_t x = (td::tq_state_tqp<KB>(p + 2, t) & td::kTqStateMask) * 0x9e3779b1u;
        const std::uint32_t i0 = TQ_IDX0(x);
        y[2 * t + 0] = d * point(i0, 0);
        y[2 * t + 1] = d * point(i0, 1);
    }
}

}

void deq_tq2_t_block(const std::uint8_t* p, float* y) {
    const float d = td::tq_half_to_float(td::tq_ld16(p));
    std::uint32_t st[32];
    td::tq_states<8>(p + 2, st);
    for (int t = 0; t < 32; ++t) {
        const std::uint32_t x = (st[t] & td::kTqStateMask) * 0x9e3779b1u;
        const std::uint32_t i0 = TQ_IDX0(x), i1 = (x >> 10) & 2047u;
        y[4 * t + 0] = d * point(i0, 0);
        y[4 * t + 1] = d * point(i0, 1);
        y[4 * t + 2] = d * point(i1, 0);
        y[4 * t + 3] = d * point(i1, 1);
    }
}
void deq_tqp5_block(const std::uint8_t* p, float* y) { deq_tqp<5>(p, y); }
void deq_tqp6_block(const std::uint8_t* p, float* y) { deq_tqp<6>(p, y); }
void deq_tqp7_block(const std::uint8_t* p, float* y) { deq_tqp<7>(p, y); }

}
