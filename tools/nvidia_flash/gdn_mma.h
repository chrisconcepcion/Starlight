#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::flash_next::k {

constexpr int kGdnChunk = 64;

struct GdnMmaWs {
    uint16_t *qh = nullptr, *kh = nullptr, *vh = nullptr;
    void *sAF = nullptr, *qF = nullptr, *kF = nullptr;
    void *wF = nullptr, *uF = nullptr;
    uint16_t* o = nullptr;
};
std::size_t gdn_mma_bytes_qkv_conv(int T, int Hk, int Hv);
std::size_t gdn_mma_bytes_gout(int T, int Hv);
std::size_t gdn_mma_bytes_gy(int T, int Hv);
bool gdn_mma_carve(GdnMmaWs& ws, void* qkv_conv, std::size_t qkv_conv_bytes, void* gout, std::size_t gout_bytes, void* gy, std::size_t gy_bytes, int T, int Hk, int Hv);

bool gdn_mma_supported(int Hk, int Hv, int dk, int dv);

void gdn_mma_prep(const uint16_t* qkv16, const float* conv_w, float* conv_state, uint16_t* qh, uint16_t* kh, uint16_t* vh, int T, int Hk, int Hv, bool modulo, unsigned* st, cudaStream_t s);
void gdn_mma_gates(const float* ga, const float* gb, const float* A, const float* dt_bias, float* G, float* beta, int T, int Hk, int Hv, bool modulo, cudaStream_t s);
void gdn_mma_pre(const GdnMmaWs& ws, const float* G, const float* beta, int T, int Hk, int Hv, unsigned* stats, cudaStream_t s, long long* prof = nullptr);
void gdn_mma_scan(const GdnMmaWs& ws, const float* G, float* S, int T, int Hk, int Hv, bool modulo, unsigned* stats, cudaStream_t s, int fault = 0);
void gdn_mma_out_norm_x16(const uint16_t* o, const uint16_t* z16, const float* norm_w, uint16_t* x16, int T, int Hk, int Hv, float eps, bool modulo, unsigned* st, cudaStream_t s);

}
