#pragma once

#include "slgguf/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace slgguf::kernels {

constexpr int kPkSyncWords = 256;

struct PkMoeArgs {
    const int32_t* ids = nullptr;
    const float* weights = nullptr;
    const unsigned long long* ptab = nullptr;
    int n_tok = 0, k = 0, n_expert = 0;
    const void* xq = nullptr;
    const float* shared = nullptr;
    float* out = nullptr;
    float* parts = nullptr;
    unsigned int* sync = nullptr;
    bool shared_flag = false;
    unsigned long long* trace = nullptr;
};

enum PkTrace {
    PK_T_ENTRY_MIN, PK_T_ENTRY_MAX, PK_T_WAIT_MIN, PK_T_WAIT_MAX, PK_T_PLAN_MIN, PK_T_PLAN_MAX, PK_T_GU_FIRST, PK_T_GU_LAST,
    PK_T_GU_END_MIN, PK_T_GU_BUSY, PK_T_GU_ITEMS, PK_T_DOWN_FIRST, PK_T_DOWN_LAST, PK_T_DOWN_BUSY, PK_T_DOWN_ITEMS,
    PK_T_SWIGLU_WAIT, PK_T_SHARED_SEEN, PK_T_COMBINE_END, PK_T_BLOCK_END, PK_T_BLOCK_END_MIN, PK_T_SLOTS
};

bool pk_moe_ok(const NativeExpertLayout& L);
size_t pk_moe_scratch_bytes(int n_ff);
void pk_moe_experts(const NativeExpertLayout& L, const PkMoeArgs& a, void* scratch, void* stream);
void pk_moe_shared_done(unsigned int* sync, void* stream);

}
