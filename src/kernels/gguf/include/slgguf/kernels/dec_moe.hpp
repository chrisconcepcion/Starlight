#pragma once

#include "slgguf/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace slgguf::kernels {

constexpr int kDmCap = 128;

struct DmRing {
    int32_t n_tok = 0, layer = 0, n_vram = 0, n_peer = 0, n_cpu = 0, pad[3] = {};
    int32_t ids[kDmCap] = {};
    int32_t kind[kDmCap] = {};
};

struct DmPlan {
    int32_t counts[4];
    int32_t start[kDmCap + 1];
    int32_t dst[kDmCap];
    int32_t tok[kDmCap];
    int32_t kind[kDmCap];
    unsigned long long ptr[kDmCap];
};

struct DmRouteArgs {
    const int32_t* ids = nullptr;
    const float* x = nullptr;
    int n_tok = 0, k = 0, n_embd = 0, n_expert = 0, layer = 0;
    const int32_t* res0 = nullptr;
    const int32_t* res1 = nullptr;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    DmPlan* plan = nullptr;
    void* xq = nullptr;
    DmRing* ring_m = nullptr;
    float* x_m = nullptr;
    void* xq_m = nullptr;
    uint32_t* host_seq_m = nullptr;
    uint32_t* peer_seq_m = nullptr;
    uint32_t ring = 0;
    unsigned int* ctr = nullptr;
    unsigned int ctr_base = 0;
    int mode = 0;
    void* xq_pub = nullptr;
    const uint16_t* sh_gw = nullptr;
    float* sh_part = nullptr;
    unsigned long long* stats = nullptr;
    int peer_cap = 0;
    bool kinds = false;
};
int dec_moe_route_blocks(int n_tok, int n_embd);
void dec_moe_route(const DmRouteArgs& a, void* stream);

struct DmGlueArgs {
    const int32_t* ids = nullptr;
    const unsigned long long* ptab = nullptr;
    int n_tok = 0, k = 0, n_expert = 0;
    DmPlan* plan = nullptr;
    const void* xq = nullptr;
    bool ring_on = false;
    DmRouteArgs ring;
};
bool dec_moe_glue_ok(const NativeExpertLayout& L);
void dec_moe_glue(const NativeExpertLayout& L, const DmGlueArgs& a, void* scratch, float* out, int cap, void* stream);

struct DmPeerArgs {
    const DmRing* rings_m = nullptr;
    const uint8_t* xq_m = nullptr;
    size_t xq_stride = 0;
    const volatile uint32_t* seq_m = nullptr;
    uint32_t* done_m = nullptr;
    float* rows_m = nullptr;
    const unsigned long long* ptr = nullptr;
    const NativeExpertLayout* lay = nullptr;
    int n_expert = 0, k = 0, n_embd = 0, n_ff = 0, steps = 0;
    void* scratch = nullptr;
    unsigned int* arrive = nullptr;
    unsigned long long* stamps_m = nullptr;
    int gu2 = 0;
    uint32_t* diag_m = nullptr;
};
constexpr unsigned long long kDmWaitLimitNs = 200ull * 1000 * 1000;
constexpr int kDmDiagWords = 16;
std::string dec_moe_peer_diag(const uint32_t* diag);
size_t dec_moe_peer_scratch_bytes(int n_embd, int n_ff);
int dec_moe_peer_blocks(bool q2 = false);
bool dec_moe_formats_ok(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
bool dec_moe_peer_launch(const DmPeerArgs& a, int blocks, void* stream, bool q2 = false);

constexpr int kDmStatBucket = 8, kDmStatLayer = kDmStatBucket + 16 * 8, kDmStatLayers = 64, kDmStatPerLayer = 8;
constexpr int kDmStatCpu = kDmStatLayer + kDmStatPerLayer * kDmStatLayers;
constexpr int kDmStatWords = kDmStatCpu + 16;
std::string dec_moe_stats_text(const unsigned long long* w, double windows);

void dec_moe_wait(const DmPlan* plan, const volatile uint32_t* peer_done_m, const volatile uint32_t* host_flag_m,
                  uint32_t ring, void* stream, unsigned long long* stats = nullptr, int layer = 0, bool trigger = false,
                  bool skip_peer = false);

size_t dec_moe_vram_scratch_bytes(int n_ff);
void dec_moe_vram(const NativeExpertLayout& L, const DmPlan* plan, const void* xq, void* scratch, float* out,
                  unsigned int* sync, void* stream, int kind = 0, int cap = kDmCap);

void dec_moe_peer_math_test(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* start,
                            int n_groups, const int32_t* tok, const int32_t* dst, const void* xq, void* scratch,
                            float* out, void* stream);

constexpr uint32_t dec_moe_tag_word() { return 0x7fa5a5a5u; }
void dec_moe_combine(const float* parts, const float* peer_rows_m, const float* cpu_rows_m, const DmPlan* plan,
                     const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok,
                     const volatile uint32_t* peer_done_m, const volatile uint32_t* host_flag_m, uint32_t ring,
                     void* stream, bool dep = false, const volatile uint32_t* tag_done = nullptr);

}
