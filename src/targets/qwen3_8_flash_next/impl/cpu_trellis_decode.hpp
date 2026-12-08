#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace starlight::flash_next::trellis::detail {

enum class TqIsa : int { scalar = 0, avx2 = 1, avx512 = 2 };

inline constexpr int kTqTypeK5X = 224;
inline constexpr int kTqTypeK4X = 225;
inline constexpr int kTqTypeK5T = 226;
inline constexpr int kTqTypeK4T = 227;
bool tq_supported(int ggml_type) noexcept;
int tq_kbits(int ggml_type) noexcept;
constexpr int kTqBlock = 128;
inline bool tq_pair_layout(int ggml_type) noexcept { return ggml_type >= 147 && ggml_type <= 149; }
inline size_t tq_block_bytes(int ggml_type) noexcept {
    return (size_t) (2 + (tq_pair_layout(ggml_type) ? 8 : 4) * tq_kbits(ggml_type));
}
TqIsa tq_isa();
bool tq_isa_ok(TqIsa isa);
bool tq_kernels_enabled();
const char* tq_isa_name(TqIsa isa);

const int16_t* tq_state_table();
const int16_t* tq_state_table_computed();
const int16_t* tq_state_table_for(int ggml_type);

void tq_rows(TqIsa isa, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
             float* const* out, int r0, int r1);
void tq_gu_rows(TqIsa isa, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                const void* const* act, int nt, float* const* ff, int r0, int r1);

inline constexpr int kTqMaxTokens = 8;
inline constexpr int kTqMaxN = 5120;

namespace tq_detail {
struct TqAct {
    alignas(64) int16_t q[kTqMaxN];
    alignas(64) float d[kTqMaxN / 32];
};
void unpack_act(const void* q8_0, int n, TqAct& a);
void tq_rows_scalar(int kb, const int16_t* tab, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                    float* const* out, int r0, int r1);
void tq_rows_avx2(int kb, const int16_t* tab, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                  float* const* out, int r0, int r1);
void tq_rows_avx2_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                      float* const* out, int r0, int r1);
void tq_rows_scalar_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                        float* const* out, int r0, int r1);
void tq_rows_avx512(int kb, const int16_t* tab, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                    float* const* out, int r0, int r1);
inline std::uint16_t tq_fp16_bits_trunc(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp = (bits >> 23) & 0xffu;
    const std::uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0));
    if (exp == 0) return static_cast<std::uint16_t>(sign);
    int e = static_cast<int>(exp) - 112;
    if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<std::uint16_t>(sign);
        const std::uint32_t m = mant | 0x800000u;
        return static_cast<std::uint16_t>(sign | (m >> ((1 - e) + 13)));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e) << 10) | (mant >> 13));
}
}

}
