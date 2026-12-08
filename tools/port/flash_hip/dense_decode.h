#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace starlight::flash_next::k {
bool dense_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s);
bool dense_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s);
bool dense_kquant_mmvq(int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s);
bool dense_kquant_mmvq_rows(int rows, int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s);
bool dense_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s);
bool embed_rows(int type, const void* table, std::size_t row_bytes, const std::int32_t* tokens, std::int64_t n_tok, std::int64_t n_embd, float* out, hipStream_t s);
bool dense_gemv_bf16_2560(const std::uint16_t* W, const float* x, float* y, int n_out, int T, hipStream_t s);
bool dense_gemv_bf16_2560_mc(const std::uint16_t* W, const float* x, float* y, int n_out, int T, hipStream_t s);
bool dense_gemv_bf16_x2_2560(const std::uint16_t* W0, const std::uint16_t* W1, const float* x, float* y0, float* y1, int n0, int n1, int T, hipStream_t s);
void gdn_alpha_beta_fused_bf16(const std::uint16_t* Wa, const std::uint16_t* Wb, const float* x,
                               float* ga, float* gb, int D, int Hv, int T, hipStream_t s);
void gdn_step_io(const float* S_in, float* S_out, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k, int n_v, bool modulo_pairing, hipStream_t s);
void gdn_step_io_batch(const unsigned long long* tbl, int n_layers, int T, int n_k, int n_v, bool modulo_pairing, hipStream_t s);
void hist_replay_batch(const unsigned long long* tbl, int n_layers, int Tm, int C, int H, hipStream_t s);
bool moe_combine_inject_abl(const float* rows, const float* w, const float* sgl, const float* shared, float* x, const float* inj, const float* r, int T, int K, int D, hipStream_t s);
void copy_batch(const unsigned long long* table, int n, std::size_t max_bytes, hipStream_t s);
void router_topk_fast(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host = nullptr, std::int32_t ids_tag = 0);
bool router_topk_wave(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host = nullptr, std::int32_t ids_tag = 0, bool fence = false);
bool router_topk_wave_car(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host, std::int32_t ids_tag, const std::uint32_t* res_bits, float beta, int keep, unsigned long long* stat = nullptr, int conf = 0);
bool router_gemv_topk(const std::uint16_t* W0, const std::uint16_t* W1, const float* x, float* y0, float* y1, int n0, int n1, int T, std::int32_t* ids, float* w, int K, hipStream_t s,
                      std::int32_t* ids_host, std::int32_t ids_tag, const std::uint32_t* res_bits, float beta, int keep, unsigned long long* stat, int conf, unsigned* done);
}
