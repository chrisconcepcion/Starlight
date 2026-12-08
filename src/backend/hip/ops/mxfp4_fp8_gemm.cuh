#pragma once

#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace starlight::ops::detail {

inline void retire_device_buffer(void* p) {
    static std::vector<void*> graveyard;
    if (p == nullptr) { return; }
    if (std::getenv("RETIRE_FREE") != nullptr) {
        (void)hipFree(p);
        return;
    }
    graveyard.push_back(p);
}

using Fp8x8 = int __attribute__((ext_vector_type(2)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using U32x4 = unsigned __attribute__((ext_vector_type(4)));

inline bool mxfp4_w4a8_atiled_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_ATILED");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool mxfp4_w4a8_pipe_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_PIPE");
    return v == nullptr || v[0] != '0';
}

inline bool mxfp4_w4a8_k31_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_K31");
    return v == nullptr || v[0] != '0';
}

inline bool mxfp4_w4a8_forced_off() {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8");
    if (v == nullptr) { return false; }
    return v[0] == '0';
}

inline int mxfp4_w4a8_min_tokens() {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_MIN_T");
    if (v == nullptr || v[0] == '\0') { return 32; }
    const int n = std::atoi(v);
    return n > 0 ? n : 32;
}

inline bool mxfp4_w4a8_wanted(int tokens) {
    return tokens >= mxfp4_w4a8_min_tokens() && !mxfp4_w4a8_forced_off();
}

inline bool mxfp4_w4a8_use_fp8() {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_FP8");
    if (v == nullptr) { return true; }
    return v[0] != '0';
}

enum class Mxfp4Fp8EpilogueKind : std::uint8_t {
    Store = 0,
    AddResidual = 1,
    AttnInput = 2,
    GdnInput = 3,
};

void mxfp4_bf16_row_quant_fp8_launch(
    const std::uint16_t* x,
    std::uint8_t* a_fp8,
    float* a_scales,
    int tokens, int K,
    hipStream_t stream);

void mxfp4_fp8_pack_a_fragments_launch(
    const std::uint8_t* a_row,
    std::uint8_t* a_frag,
    int tokens, int K,
    hipStream_t stream);

void mxfp4_bf16_row_quant_fp8_frag_launch(
    const std::uint16_t* x,
    std::uint8_t* a_frag,
    float* a_scales,
    int tokens, int K,
    hipStream_t stream);

void mxfp4_decode_partial_epilogue_launch(
    float* partial,
    std::uint16_t* residual,
    int N, int tokens,
    hipStream_t stream);

struct Mxfp4Fp8ActScratch {
    std::uint8_t* a = nullptr;
    float* scales = nullptr;
    std::size_t cap_a = 0;
    std::size_t cap_s = 0;
};

inline Mxfp4Fp8ActScratch& mxfp4_fp8_act_scratch() {
    static Mxfp4Fp8ActScratch s;
    return s;
}

inline void mxfp4_fp8_ensure_act_scratch(std::size_t need_a, std::size_t need_s) {
    auto& s = mxfp4_fp8_act_scratch();
    if (need_a > s.cap_a) {
        retire_device_buffer(s.a);
        s.a = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.a, need_a));
        s.cap_a = need_a;
    }
    if (need_s > s.cap_s) {
        retire_device_buffer(s.scales);
        s.scales = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.scales, need_s));
        s.cap_s = need_s;
    }
}

inline Mxfp4Fp8ActScratch& mxfp4_fp8_decode_act_scratch(int K) {
    static Mxfp4Fp8ActScratch s;
    const std::size_t cap_a = static_cast<std::size_t>(32) * static_cast<std::size_t>(K);
    const std::size_t cap_s = 32 * sizeof(float);
    if (s.cap_a < cap_a) {
        retire_device_buffer(s.a);
        s.a = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.a, cap_a));
        s.cap_a = cap_a;
    }
    if (s.cap_s < cap_s) {
        retire_device_buffer(s.scales);
        s.scales = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.scales, cap_s));
        s.cap_s = cap_s;
    }
    return s;
}

struct Mxfp4Fp8FragScratch {
    std::uint8_t* frag = nullptr;
    std::size_t cap = 0;
};

inline Mxfp4Fp8FragScratch& mxfp4_fp8_frag_scratch() {
    static Mxfp4Fp8FragScratch s;
    return s;
}

inline void mxfp4_fp8_ensure_frag_scratch(std::size_t bytes) {
    auto& s = mxfp4_fp8_frag_scratch();
    if (bytes > s.cap) {
        retire_device_buffer(s.frag);
        s.frag = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.frag, bytes));
        s.cap = bytes;
    }
}

struct Mxfp4DecodeScratch {
    float* partial = nullptr;
    std::size_t cap_bytes = 0;
};

inline Mxfp4DecodeScratch& mxfp4_decode_scratch() {
    static Mxfp4DecodeScratch s;
    return s;
}

inline void mxfp4_decode_ensure_scratch(std::size_t bytes) {
    auto& s = mxfp4_decode_scratch();
    if (bytes > s.cap_bytes) {
        retire_device_buffer(s.partial);
        s.partial = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.partial, bytes));
        STARLIGHT_GPU_CHECK(hipMemset(s.partial, 0, bytes));
        s.cap_bytes = bytes;
    }
}

inline int mxfp4_decode_split_k(int N, int ) {
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_DECODE_KS");
    if (v != nullptr && v[0] != '\0') {
        const int n = std::atoi(v);
        return n > 0 ? n : 1;
    }
    const int nblk = (N + 63) / 64;
    const int fill = 100;
    for (int ks = 1; ks <= 16; ks <<= 1) {
        if (nblk * ks >= fill) { return ks; }
    }
    return 16;
}

inline bool mxfp4_w4a8_decode_wanted(int tokens) {
    if (mxfp4_w4a8_forced_off()) { return false; }
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_DECODE");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') { return false; }
    return tokens >= 1 && tokens <= 16;
}

template <Mxfp4Fp8EpilogueKind Epilogue>
void launch_mxfp4_fp8_wmma(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* out0, std::uint16_t* out1, std::uint16_t* out2, std::uint16_t* out3,
    hipStream_t stream, int per32 = 0);

bool launch_mxfp4_fp8_wmma_residual(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* residual,
    hipStream_t stream, int per32 = 0);

bool launch_mxfp4_fp8_wmma_store(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* out,
    hipStream_t stream, int per32 = 0);

bool launch_mxfp4_fp8_wmma_attn(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* q, std::uint16_t* gate, std::uint16_t* k, std::uint16_t* v,
    hipStream_t stream, int per32 = 0);

bool launch_mxfp4_fp8_wmma_gdn(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* qkv, std::uint16_t* z,
    hipStream_t stream, int per32 = 0);

constexpr int kMxDecDwn = 8;
constexpr int kMxDecDbk = 128;
constexpr int kMxDecKs = 4;
constexpr int kMxDecPad = 8;
constexpr int kMxDecMtile = 16;
constexpr int kMxDecMaxM = 64;

inline bool mxfp4_decode_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_MXFP4_DECODE");
    return v == nullptr || (v[0] != '0');
}

inline bool mxfp4_mxfp4_nt_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_MXFP4_NT");
    return v != nullptr && v[0] >= '1';
}

inline int mxfp4_mxfp4_split_k(int nblk, int M) {
    const char* fv = std::getenv("STARLIGHT_HIP_MXFP4_DKS_FORCE");
    if (fv != nullptr && fv[0] >= '1' && fv[0] <= '4') { return fv[0] - '0'; }
    const int fill = (M <= 24) ? 384 : 78;
    for (int ks = 1; ks < kMxDecKs; ks <<= 1) {
        if (nblk * ks >= fill) { return ks; }
    }
    return kMxDecKs;
}

struct Mxfp4DecScratch {
    float* partials = nullptr;
    int* cnt = nullptr;
    std::size_t cap_partials = 0;
    int cap_cnt = 0;
};

inline Mxfp4DecScratch& mxfp4_dec_scratch() {
    static Mxfp4DecScratch s;
    return s;
}

inline void mxfp4_dec_ensure_scratch(int N, int M) {
    auto& s = mxfp4_dec_scratch();
    const std::size_t need_p =
        static_cast<std::size_t>(kMxDecKs) * static_cast<std::size_t>(M) * N * sizeof(float);
    if (need_p > s.cap_partials) {
        retire_device_buffer(s.partials);
        s.partials = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.partials, need_p));
        s.cap_partials = need_p;
    }
    const int need_cnt = (N + kMxDecDwn * 16 - 1) / (kMxDecDwn * 16);
    if (need_cnt > s.cap_cnt) {
        retire_device_buffer(s.cnt);
        s.cnt = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.cnt, static_cast<std::size_t>(need_cnt) * sizeof(int)));
        STARLIGHT_GPU_CHECK(
            hipMemset(s.cnt, 0, static_cast<std::size_t>(need_cnt) * sizeof(int)));
        s.cap_cnt = need_cnt;
    }
}

struct Mxfp4ActMemo {
    const std::uint16_t* ptr = nullptr;
    int t = 0;
    int k = 0;
};

inline Mxfp4ActMemo& mxfp4_act_memo() {
    static Mxfp4ActMemo memo;
    return memo;
}

inline Mxfp4Fp8ActScratch& mxfp4_act_quant_memo(const std::uint16_t* x, int T, int K,
                                                hipStream_t stream) {
    auto& memo = mxfp4_act_memo();
    auto& act = mxfp4_fp8_decode_act_scratch(K);
    if (!(memo.ptr == x && memo.t == T && memo.k == K)) {
        mxfp4_bf16_row_quant_fp8_launch(x, act.a, act.scales, T, K, stream);
        memo.ptr = x;
        memo.t = T;
        memo.k = K;
    }
    return act;
}

inline void mxfp4_act_quant_mark_folded(const std::uint16_t* x, int T, int K) {
    auto& memo = mxfp4_act_memo();
    memo.ptr = x;
    memo.t = T;
    memo.k = K;
}

template <class Epilogue>
bool launch_mxfp4_mxfp4_decode(
    const std::uint8_t* codes, const std::uint8_t* ws, const std::uint8_t* wref,
    const std::uint8_t* wplane,
    const std::uint16_t* x, int N, int K, int T, Epilogue epilogue, hipStream_t stream,
    bool plane_per32 = false);

void mxfp4_rmsnorm_fp8_fold(const std::uint16_t* x, const std::uint16_t* weight,
                            std::uint16_t* out, int d, int rows, float eps,
                            bool unit_offset, hipStream_t stream);

}
