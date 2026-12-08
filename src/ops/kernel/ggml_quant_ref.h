#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ops/kernel/ggml_iq_tables.h"
#include "ops/kernel/ggml_iq2xs_tables.h"

namespace starlight::ggml_ref {

inline std::uint16_t rd_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}
inline std::uint32_t rd_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

inline float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t man = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            std::uint32_t shifts = 0;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                ++shifts;
            }
            man &= 0x3FFu;
            bits = sign | ((113u - shifts) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

inline float bf16_to_fp32(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

struct TypeInfo {
    int id;
    const char* name;
    int block_elems;
    int block_bytes;
};

inline constexpr TypeInfo kTypes[] = {
    {0, "F32", 1, 4},      {1, "F16", 1, 2},       {30, "BF16", 1, 2},     {8, "Q8_0", 32, 34},
    {12, "Q4_K", 256, 144}, {13, "Q5_K", 256, 176}, {14, "Q6_K", 256, 210}, {20, "IQ4_NL", 32, 18},
    {23, "IQ4_XS", 256, 136}, {18, "IQ3_XXS", 256, 98}, {21, "IQ3_S", 256, 110}, {22, "IQ2_S", 256, 82},
    {42, "Q2_0", 64, 18},
    {2, "Q4_0", 32, 18},   {6, "Q5_0", 32, 22},    {7, "Q5_1", 32, 24},    {11, "Q3_K", 256, 110},
    {16, "IQ2_XXS", 256, 66}, {17, "IQ2_XS", 256, 74}, {29, "IQ1_M", 256, 56},
    {24, "I8", 1, 1},
    {144, "TQ2_T", 128, 34}, {145, "TQK6", 128, 26}, {146, "TQK7", 128, 30},
    {147, "TQ2_K", 128, 42}, {148, "TQ3_K", 128, 50}, {149, "TQ4_K", 128, 58},
    {150, "TQ2_S", 128, 22}, {151, "TQ3_S", 128, 18},
};

inline const TypeInfo* find_type(int type_id) {
    for (const TypeInfo& t : kTypes) {
        if (t.id == type_id) return &t;
    }
    return nullptr;
}

inline const TypeInfo* find_type(const std::string& name) {
    for (const TypeInfo& t : kTypes) {
        if (name == t.name) return &t;
    }
    return nullptr;
}

inline void dq_f32(const std::uint8_t* b, float* y) {
    std::memcpy(y, b, sizeof(float));
}
inline void dq_f16(const std::uint8_t* b, float* y) { y[0] = fp16_to_fp32(rd_u16(b)); }
inline void dq_bf16(const std::uint8_t* b, float* y) { y[0] = bf16_to_fp32(rd_u16(b)); }

inline void dq_q8_0(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    for (int i = 0; i < 32; ++i) y[i] = d * static_cast<float>(static_cast<std::int8_t>(b[2 + i]));
}

inline void dq_iq4_nl(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint8_t* qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = d * static_cast<float>(kKvaluesIq4nl[qs[j] & 0xF]);
        y[j + 16] = d * static_cast<float>(kKvaluesIq4nl[qs[j] >> 4]);
    }
}

inline void dq_iq4_xs(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint32_t scales_h = rd_u16(b + 2);
    const std::uint8_t* scales_l = b + 4;
    const std::uint8_t* qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const std::uint8_t* q = qs + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            y[32 * ib + j] = dl * static_cast<float>(kKvaluesIq4nl[q[j] & 0xF]);
            y[32 * ib + 16 + j] = dl * static_cast<float>(kKvaluesIq4nl[q[j] >> 4]);
        }
    }
}

inline float grid_byte(std::uint64_t grid, int j) { return static_cast<float>((grid >> (8 * j)) & 0xFFu); }
inline float sign_of(std::uint8_t signs, int j) { return (signs & kKmaskIq2xs[j]) ? -1.0f : 1.0f; }

inline void dq_iq3_xxs(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint8_t* qs = b + 2;
    const std::uint8_t* scales_and_signs = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const std::uint32_t aux32 = rd_u32(scales_and_signs + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = kKsignsIq2xs[(aux32 >> (7 * l)) & 127u];
            const std::uint32_t g1 = kIq3xxsGrid[qs[8 * ib32 + 2 * l + 0]];
            const std::uint32_t g2 = kIq3xxsGrid[qs[8 * ib32 + 2 * l + 1]];
            float* out = y + 32 * ib32 + 8 * l;
            for (int j = 0; j < 4; ++j) {
                out[j + 0] = db * grid_byte(g1, j) * sign_of(signs, j + 0);
                out[j + 4] = db * grid_byte(g2, j) * sign_of(signs, j + 4);
            }
        }
    }
}

inline void dq_iq3_s(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint8_t* qs_all = b + 2;
    const std::uint8_t* qh_all = b + 66;
    const std::uint8_t* signs_all = b + 74;
    const std::uint8_t* scales = b + 106;
    for (int pair = 0; pair < 4; ++pair) {
        const int sc = scales[pair];
        const float dbs[2] = {d * static_cast<float>(1 + 2 * (sc & 0xF)), d * static_cast<float>(1 + 2 * (sc >> 4))};
        for (int half = 0; half < 2; ++half) {
            const int ib32 = 2 * pair + half;
            const std::uint8_t* qs = qs_all + 16 * pair + 8 * half;
            const int qh = qh_all[2 * pair + half];
            const std::uint8_t* sg = signs_all + 8 * pair + 4 * half;
            for (int l = 0; l < 4; ++l) {
                const int i1 = qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256);
                const int i2 = qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256);
                const std::uint32_t g1 = kIq3sGrid[i1];
                const std::uint32_t g2 = kIq3sGrid[i2];
                float* out = y + 32 * ib32 + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    out[j + 0] = dbs[half] * grid_byte(g1, j) * sign_of(sg[l], j + 0);
                    out[j + 4] = dbs[half] * grid_byte(g2, j) * sign_of(sg[l], j + 4);
                }
            }
        }
    }
}

inline void dq_iq2_xxs(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const std::uint8_t* q = b + 2 + 8 * ib32;
        const std::uint32_t aux = rd_u32(q + 4);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t g = kIq2xxsGrid[q[l]];
            const std::uint8_t signs = kKsignsIq2xs[(aux >> (7 * l)) & 127u];
            float* out = y + 32 * ib32 + 8 * l;
            for (int j = 0; j < 8; ++j) out[j] = db * grid_byte(g, j) * sign_of(signs, j);
        }
    }
}

inline void dq_iq2_xs(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint8_t* scales = b + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int sc = scales[ib32];
        const float db[2] = {d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f, d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const std::uint16_t q = rd_u16(b + 2 + 2 * (4 * ib32 + l));
            const std::uint64_t g = kIq2xsGrid[q & 511u];
            const std::uint8_t signs = kKsignsIq2xs[q >> 9];
            float* out = y + 32 * ib32 + 8 * l;
            for (int j = 0; j < 8; ++j) out[j] = db[l / 2] * grid_byte(g, j) * sign_of(signs, j);
        }
    }
}

inline void dq_iq1_m(const std::uint8_t* b, float* y) {
    const std::uint8_t* qs = b;
    const std::uint8_t* qh = b + 32;
    const std::uint8_t* sc8 = b + 48;
    std::uint16_t sc[4];
    for (int i = 0; i < 4; ++i) sc[i] = rd_u16(sc8 + 2 * i);
    const std::uint16_t d16 = static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
    const float d = fp16_to_fp32(d16);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl[2] = {d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1), d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1)};
        const std::uint8_t* q = qs + 4 * ib;
        const std::uint8_t* h = qh + 2 * ib;
        const unsigned idx[4] = {q[0] | ((static_cast<unsigned>(h[0]) << 8) & 0x700u), q[1] | ((static_cast<unsigned>(h[0]) << 4) & 0x700u),
                                 q[2] | ((static_cast<unsigned>(h[1]) << 8) & 0x700u), q[3] | ((static_cast<unsigned>(h[1]) << 4) & 0x700u)};
        const float delta[4] = {(h[0] & 0x08) ? -0.125f : 0.125f, (h[0] & 0x80) ? -0.125f : 0.125f, (h[1] & 0x08) ? -0.125f : 0.125f, (h[1] & 0x80) ? -0.125f : 0.125f};
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t g = kIq1sGrid[idx[l]];
            float* out = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) out[j] = dl[l / 2] * (static_cast<float>(static_cast<std::int8_t>((g >> (8 * j)) & 0xFFu)) + delta[l]);
        }
    }
}

inline void dq_iq2_s(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint8_t* qs_all = b + 2;
    const std::uint8_t* qh = b + 66;
    const std::uint8_t* scales = b + 74;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int sc = scales[ib32];
        const float db[2] = {d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f, d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f};
        const std::uint8_t* qs = qs_all + 4 * ib32;
        const std::uint8_t* signs = qs_all + 32 + 4 * ib32;
        const int qhv = qh[ib32];
        for (int l = 0; l < 4; ++l) {
            const int idx = qs[l] | ((qhv << (8 - 2 * l)) & 0x300);
            const std::uint64_t g = kIq2sGrid[idx];
            float* out = y + 32 * ib32 + 8 * l;
            for (int j = 0; j < 8; ++j) out[j] = db[l / 2] * grid_byte(g, j) * sign_of(signs[l], j);
        }
    }
}

inline void scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

inline void dq_q4_k(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const float dmin = fp16_to_fp32(rd_u16(b + 2));
    const std::uint8_t* scales = b + 4;
    const std::uint8_t* qs = b + 16;
    for (int chunk = 0; chunk < 4; ++chunk) {
        std::uint8_t sc1, m1, sc2, m2;
        scale_min_k4(2 * chunk + 0, scales, &sc1, &m1);
        scale_min_k4(2 * chunk + 1, scales, &sc2, &m2);
        const float d1 = d * static_cast<float>(sc1), mm1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(sc2), mm2 = dmin * static_cast<float>(m2);
        const std::uint8_t* q = qs + 32 * chunk;
        for (int l = 0; l < 32; ++l) y[64 * chunk + l] = d1 * static_cast<float>(q[l] & 0xF) - mm1;
        for (int l = 0; l < 32; ++l) y[64 * chunk + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - mm2;
    }
}

inline void dq_q5_k(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const float dmin = fp16_to_fp32(rd_u16(b + 2));
    const std::uint8_t* scales = b + 4;
    const std::uint8_t* qh = b + 16;
    const std::uint8_t* qs = b + 48;
    for (int chunk = 0; chunk < 4; ++chunk) {
        std::uint8_t sc1, m1, sc2, m2;
        scale_min_k4(2 * chunk + 0, scales, &sc1, &m1);
        scale_min_k4(2 * chunk + 1, scales, &sc2, &m2);
        const float d1 = d * static_cast<float>(sc1), mm1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(sc2), mm2 = dmin * static_cast<float>(m2);
        const std::uint8_t u1 = static_cast<std::uint8_t>(1u << (2 * chunk));
        const std::uint8_t u2 = static_cast<std::uint8_t>(2u << (2 * chunk));
        const std::uint8_t* ql = qs + 32 * chunk;
        for (int l = 0; l < 32; ++l) y[64 * chunk + l] = d1 * static_cast<float>((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
        for (int l = 0; l < 32; ++l) y[64 * chunk + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mm2;
    }
}

inline void dq_q6_k(const std::uint8_t* b, float* y) {
    const std::uint8_t* ql_all = b;
    const std::uint8_t* qh_all = b + 128;
    const std::int8_t* sc_all = reinterpret_cast<const std::int8_t*>(b + 192);
    const float d = fp16_to_fp32(rd_u16(b + 208));
    for (int half = 0; half < 2; ++half) {
        const std::uint8_t* ql = ql_all + 64 * half;
        const std::uint8_t* qh = qh_all + 32 * half;
        const std::int8_t* sc = sc_all + 8 * half;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            float* out = y + 128 * half + l;
            out[0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            out[32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            out[64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            out[96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
    }
}

inline void dq_q2_0(const std::uint8_t* b, float* y) {
    const float d = fp16_to_fp32(rd_u16(b));
    const std::uint8_t* qs = b + 2;
    for (int e = 0; e < 64; ++e) {
        const int code = (qs[e >> 2] >> (2 * (e & 3))) & 3;
        y[e] = d * (static_cast<float>(code) - 1.0f);
    }
}

using BlockDecoder = void (*)(const std::uint8_t*, float*);

inline BlockDecoder block_decoder(int type_id) {
    switch (type_id) {
        case 0: return dq_f32;
        case 1: return dq_f16;
        case 30: return dq_bf16;
        case 8: return dq_q8_0;
        case 12: return dq_q4_k;
        case 13: return dq_q5_k;
        case 14: return dq_q6_k;
        case 20: return dq_iq4_nl;
        case 23: return dq_iq4_xs;
        case 18: return dq_iq3_xxs;
        case 21: return dq_iq3_s;
        case 22: return dq_iq2_s;
        case 16: return dq_iq2_xxs;
        case 17: return dq_iq2_xs;
        case 29: return dq_iq1_m;
        case 42: return dq_q2_0;
        default: return nullptr;
    }
}

inline std::size_t bytes_for_elements(int type_id, std::uint64_t n_elements) {
    const TypeInfo* t = find_type(type_id);
    if (t == nullptr) throw std::invalid_argument("ggml_ref: unsupported ggml type id " + std::to_string(type_id));
    if (n_elements % static_cast<std::uint64_t>(t->block_elems) != 0) {
        throw std::invalid_argument(std::string("ggml_ref: ") + t->name + ": " + std::to_string(n_elements) +
                                    " elements is not a whole number of " + std::to_string(t->block_elems) + "-element blocks");
    }
    return static_cast<std::size_t>(n_elements / static_cast<std::uint64_t>(t->block_elems)) * static_cast<std::size_t>(t->block_bytes);
}

inline void dequantize(int type_id, const std::uint8_t* src, std::uint64_t n_elements, float* dst) {
    const TypeInfo* t = find_type(type_id);
    const BlockDecoder dq = block_decoder(type_id);
    if (t == nullptr || dq == nullptr) throw std::invalid_argument("ggml_ref: unsupported ggml type id " + std::to_string(type_id));
    (void)bytes_for_elements(type_id, n_elements);
    const std::uint64_t blocks = n_elements / static_cast<std::uint64_t>(t->block_elems);
    for (std::uint64_t i = 0; i < blocks; ++i) {
        dq(src + i * static_cast<std::uint64_t>(t->block_bytes), dst + i * static_cast<std::uint64_t>(t->block_elems));
    }
}

}
