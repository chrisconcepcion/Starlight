#pragma once
#include "slgguf/kernels/iq_kernels.hpp"
#include <cstdint>

namespace starlight::flash_next::k {
bool moe_decode_supported(const slgguf::kernels::NativeExpertLayout& L);
bool tq_rot_q81(const float* h, int D, int rows, void* q8, void* stream);
void moe_decode_grouped(const slgguf::kernels::NativeExpertLayout& L,
                        const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                        const std::int32_t* n_groups, const std::int32_t* ent_dst,
                        const std::int32_t* ent_tok, std::int64_t cap_groups,
                        std::int64_t cap_entries, const void* x_q8_1, void* scratch,
                        float* out, void* stream, std::int64_t grid_groups = 0);
constexpr int kMoeTblMax = 48;
struct MoeTblV {
    unsigned long long grp_ptr[kMoeTblMax];
    std::int32_t grp_start[kMoeTblMax + 1];
    std::int32_t n_groups;
    std::uint8_t ent_tok[kMoeTblMax];
    std::uint8_t ent_dst[kMoeTblMax];
};
bool moe_decode_grouped_v(const slgguf::kernels::NativeExpertLayout& L, const MoeTblV& tv, std::int64_t cap_groups, std::int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                          void* stream, std::int64_t grid_groups = 0);
void moe_decode_set_q2_down_variant(int v);
void moe_decode_set_tq_route(int route);
int moe_decode_tq_route_witness();
bool moe_decode_tq_route_available(int route);
}
