#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace starlight::flash_next::k {

constexpr int kMaxT = 8;

enum class Act : int { None = 0, Silu = 1, Sigmoid = 2, TwoSigmoid = 3 };

void gemv_bf16(const uint16_t* W, const float* x, float* y, int n_in, int n_out, int T, float alpha, Act act, cudaStream_t s);
void gemv_bf16_x2(const uint16_t* W0, const uint16_t* W1, const float* x, float* y0, float* y1, int n_in, int n0, int n1, int T, cudaStream_t s);
#if !defined(__HIP_PLATFORM_AMD__)
void gemv_bf16_x2p(const uint16_t* W0, const uint16_t* W1, const float* x, float* y0, float* y1, int n_in, int n0, int n1, int T, cudaStream_t s);
#endif

void grouped_rmsnorm(const float* x, const float* scale, float* n, int T, int n_groups, int group, float eps, cudaStream_t s);

void hc_combine(const float* g, const float* n, float* mixed, int T, int D, cudaStream_t s);

void hc_norm_bf16(const float* x, const float* scale, uint16_t* xb, float* inv, int T, int n_groups, int group, float eps, cudaStream_t s);
void hc_sig_combine(const float* g, const float* x, const float* scale, const float* inv, float* mixed, int T, int D, cudaStream_t s);
void hc_split_act(const float* a, uint16_t* xb2, float* inj, int T, int R, int HC, int ld, cudaStream_t s);

bool hc_pre_fused(const uint16_t* Wd, const uint16_t* Wu, const uint16_t* Wi, const float* scale, const float* x, float* mixed, float* inj, float* a_scratch,
                  float* inv_scratch, int T, int D, int R, float eps, float alpha_d, float alpha_i, cudaStream_t s);

void hc_cmp(const float* mixed, const float* ref, const float* inj, const float* inj_ref, int D, float* st6, cudaStream_t s);

void hc_inject(float* x, const float* y, const float* inj, int T, int D, cudaStream_t s);
void hc_inject_abl(float* x, const float* y, const float* inj, const float* r, int T, int D, cudaStream_t s);

void hc_expand(float* x, const float* emb, int T, int D, cudaStream_t s);

void quantize_q8_1(const float* x, void* q8, int n, cudaStream_t s);
void swiglu_quantize_q8_1(const float* gate, const float* up, void* q8, int n, cudaStream_t s);

void gdn_conv_l2(const float* qkv, const float* conv_w, float* conv_state, float* out, int T, int n_k_heads, int n_v_heads, cudaStream_t s);
void gdn_gates(const float* a, const float* b, const float* A, const float* dt_bias, float* g, float* beta, int T, int n_v_heads, cudaStream_t s);
void gdn_conv_l2_gates(const float* qkv, const float* conv_w, float* conv_state, float* out, const float* a, const float* b, const float* A, const float* dt_bias, float* g, float* beta, int T,
                       int n_k_heads, int n_v_heads, cudaStream_t s);
void gdn_step(float* S, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k_heads, int n_v_heads, bool modulo_pairing, cudaStream_t s);
void gdn_step_ref(float* S, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k_heads, int n_v_heads, bool modulo_pairing, cudaStream_t s);
void gdn_out_norm(const float* out, const float* z, const float* norm_w, float* y, int T, int n_v_heads, float eps, cudaStream_t s);
void gdn_out_norm_q8(const float* out, const float* z, const float* norm_w, void* q8, int T, int n_v_heads, float eps, cudaStream_t s);

void gdn_chunk_prep(const float* qkv, const float* conv_w, float* conv_state, const float* ga, const float* gb, const float* A, const float* dt_bias, uint16_t* q, uint16_t* k, uint16_t* v, float* G,
                    float* beta, int* cu, int T, int n_k_heads, int n_v_heads, bool modulo, cudaStream_t s);
void gdn_state_to_rad(const float* S, float* R, int n_k_heads, int n_v_heads, bool modulo, cudaStream_t s);
void gdn_state_from_rad(const float* R, float* S, int n_k_heads, int n_v_heads, bool modulo, cudaStream_t s);
void gdn_out_norm_rad(const uint16_t* o, const float* z, const float* norm_w, uint16_t* y, int T, int n_k_heads, int n_v_heads, float eps, bool modulo, cudaStream_t s);

enum KvDtype : int { kKvF32 = 0, kKvF16 = 1, kKvQ8 = 2, kKvQ4 = 3 };
size_t kv_row_bytes(int dtype, int hd);
size_t kv_scale_row_bytes(int dtype, int hd);
void kv_quantize_rows(const float* src, void* data, void* scales, int rows, int dtype, cudaStream_t s);

void qsa_prep(const float* qg, const float* kin, const float* vin, const float* q_scale, const float* k_scale, const float* cos_t,
              const float* sin_t, float* q_out, void* kcache, void* vcache, void* kscale, void* vscale, int kv_dtype, int T, int pos0, int H, int KV, int hd,
              int rd, int max_ctx, float eps, cudaStream_t s);
void qsa_attn(const float* q, const float* qg, const float* kcache, const float* vcache, float* o, int T, int pos0, int H, int KV, int hd,
              int max_ctx, cudaStream_t s);
int qsa_dense_max_keys(int hd);
int qsa_split_cap(int max_ctx);
int qsa_split_chunk(int n_max);
size_t qsa_split_ws_bytes(int H, int hd, int max_ctx);
void qsa_attn_split(const float* q, const float* qg, const void* kcache, const void* vcache, const void* kscale, const void* vscale, int kv_dtype, float* o, float* ws,
                    int T, int pos0, int H, int KV, int hd, int max_ctx, int sab_flags, cudaStream_t s);
constexpr int kSelKeysMax = 2052;
constexpr int kSelSlots = 1024;
void qsa_attn_split_sel(const float* q, const float* qg, const void* kcache, const void* vcache, const void* kscale, const void* vscale, int kv_dtype, const int* sel, const int* nkeys,
                        int sel_w, float* o, float* ws, int T, int chunk, int H, int KV, int hd, int max_ctx, cudaStream_t s);
void qsa_attn_sel_mma(const float* q, const float* qg, const void* kcache, const void* vcache, const void* kscale, const void* vscale, const int* sel, const int* nkeys, int sel_w, float* o, float* ws,
                      int T, int H, int KV, int hd, int max_ctx, cudaStream_t s);

void router_topk(const float* logits, int32_t* ids, float* w, int T, int n_exp, int K, cudaStream_t s, int32_t* ids_host = nullptr, int32_t ids_tag = 0);
void rw_ulp_noise(float* w, std::size_t n, std::uint32_t seed, cudaStream_t s);
void moe_combine(const float* rows, const float* w, const float* sgate_logit, const float* shared, float* out, int T, int K, int D, cudaStream_t s);
void moe_combine_inject(const float* rows, const float* w, const float* sgate_logit, const float* shared, float* x, const float* inj, int T, int K, int D, cudaStream_t s);
void moe_tables_gather(unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok, const unsigned long long* grp_ptr_h,
                       const int32_t* grp_start_h, const int32_t* n_groups_h, const int32_t* ent_dst_h, const int32_t* ent_tok_h, int G, int E, cudaStream_t s);

void spin_ns(unsigned long long ns, cudaStream_t s);

void ple_gate(const float* key_n, const float* q_n, const float* val, float* gv, int T, int D, cudaStream_t s);
void ple_conv_add(float* x, const float* gv, const float* gvn, const uint16_t* conv_w_f16, float* hist, int T, int C, int K, int dil, cudaStream_t s);
void ple_conv_add_rows(float* x, const float* gv, const float* gvn, const uint16_t* conv_w_f16, float* hist, int T, int C, int K, int dil, cudaStream_t s);

void hist_replay(const float* snap, const float* rows, float* hist, int Tm, int C, int H, cudaStream_t s);

constexpr int kArgmaxBlocks = 16;
struct ArgmaxExcl {
    int n = 0;
    int id[8] = {};
};
void argmax_rows(const float* logits, int T, int V, const unsigned char* valid, ArgmaxExcl excl, float* part_val, int* part_idx, int* out, cudaStream_t s, float* out_val = nullptr);

void nll_rows(const float* logits, int T, int V, int domain, const int* targets, float* out_nll, int* out_top1, float* out_p1, cudaStream_t s);

void nll_kl_rows(const float* logits, int T, int V, int domain, const int* targets, const int* ref_ids, const float* ref_lp, int K, float* out_nll, int* out_top1, float* out_p1, float* out_kl,
                 float* out_dp0, cudaStream_t s);

constexpr int kTopkMax = 64;
constexpr int kTopkBlocks = 32;
void topk_rows(const float* logits, int T, int V, const unsigned char* valid, ArgmaxExcl excl, int K, unsigned long long* part, unsigned long long* out, cudaStream_t s);
void topk_rows_part(const float* logits, int T, int V, int id0, const unsigned char* valid, ArgmaxExcl excl, int K, unsigned long long* part, unsigned long long* out, cudaStream_t s);
void topk_merge_rows(const unsigned long long* a, const unsigned long long* b, int T, int K, unsigned long long* out, cudaStream_t s);
inline bool topk_key_decode(unsigned long long key, int* id, float* logit) {
    if (key == 0) return false;
    const unsigned u = static_cast<unsigned>(key >> 32);
    const unsigned bits = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    float f;
    static_assert(sizeof(f) == sizeof(bits), "float is 32 bits");
    __builtin_memcpy(&f, &bits, sizeof(f));
    *id = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(key & 0xFFFFFFFFull));
    *logit = f;
    return true;
}

void sample_ranked(const unsigned long long* keys_row, int K, float temperature, float top_p, double u, int* out, cudaStream_t s, bool gumbel = false, unsigned long long seed = 0, unsigned long long index = 0);

void f32_to_bf16(const float* x, uint16_t* y, size_t n, cudaStream_t s);
void f32_to_bf16_f16(const float* x, uint16_t* xb, uint16_t* x16, size_t n, unsigned* st, cudaStream_t s);
void gdn_conv_l2_rows_h(const uint16_t* qkv, const float* conv_w, float* conv_state, float* out, int T, int n_k_heads, int n_v_heads, unsigned* st, cudaStream_t s);
void gdn_out_norm_x16(const float* out, const uint16_t* z, const float* norm_w, uint16_t* x16, int T, int n_v_heads, float eps, unsigned* st, cudaStream_t s);
void hc_norm_f16(const float* x, const float* scale, uint16_t* xb, float* inv, int T, int n_groups, int group, float eps, unsigned* st, cudaStream_t s);
void hc_split_act_h(const uint16_t* a, uint16_t* xb2, float* inj, int T, int R, int HC, int ld, unsigned* st, cudaStream_t s);
void hc_sig_combine_h(const uint16_t* g, const float* x, const float* scale, const float* inv, float* mixed, int T, int D, unsigned* st, cudaStream_t s);
void hc_sig_combine_x(const uint16_t* g, const uint16_t* xb, float* mixed, int T, int D, unsigned* st, cudaStream_t s);
void hc_sig_combine_x2(const uint16_t* g, const uint16_t* xb, uint16_t* ob, uint16_t* o16, int T, int D, unsigned* st, cudaStream_t s);
void swiglu_f16(const uint16_t* gate, const uint16_t* up, uint16_t* out, size_t n, unsigned* st, cudaStream_t s);
void bf16_to_f16_inplace(uint16_t* p, size_t n, unsigned* st, cudaStream_t s);
bool hc_inject_abl_h_supported(int D);
void hc_inject_abl_h(float* x, const uint16_t* y, const float* inj, const float* r, int T, int D, unsigned* st, cudaStream_t s);
bool hc_inject_norm_supported(int D, const void* r, const void* scale);
void hc_inject_norm_h(float* x, const uint16_t* y, const float* inj, const float* r, const float* scale, uint16_t* xb, float* inv, int T, int D, float eps, unsigned* st, cudaStream_t s);
void hc_inject_norm(float* x, const float* y, const float* inj, const float* r, const float* scale, uint16_t* xb, float* inv, int T, int D, float eps, unsigned* st, cudaStream_t s);
bool hc_inject_norm_bf16_supported(int D, const void* r, const void* scale);
void hc_inject_norm_bf16(float* x, const float* y, const float* inj, const float* r, const float* scale, uint16_t* xb, float* inv, int T, int D, float eps, cudaStream_t s);
void act_to_bf16(const float* x, uint16_t* y, size_t n, Act act, cudaStream_t s);
void act_inplace(float* y, size_t n, Act act, cudaStream_t s);
void swiglu_to_bf16(const float* gate, const float* up, uint16_t* out, size_t n, cudaStream_t s);
bool dequant_to_bf16(int type, const void* w, uint16_t* out, int n_out, int n_in, cudaStream_t s);
#if !defined(__HIP_PLATFORM_AMD__)
bool dequant_to_f16(int type, const void* w, uint16_t* out, int n_out, int n_in, cudaStream_t s);
#endif
void gdn_conv_l2_rows(const float* qkv, const float* conv_w, float* conv_state, float* out, int T, int n_k_heads, int n_v_heads, cudaStream_t s);
void mtp_add_embed(const float* h, const float* e, float* y, int T, int HC, int D, cudaStream_t s);
void mtp_tables(const int* ids, const void* base, size_t stride, int K, void* grp_ptr, int* grp_start, int* n_groups, int* ent_dst, int* ent_tok, cudaStream_t s, const unsigned long long* ptab = nullptr);
void probe_rows(const void* p, size_t row_bytes, int rows, unsigned long long* out, cudaStream_t s);
void probe_blobs(const unsigned long long* ptrs, size_t blob_bytes, int n, unsigned long long* out, cudaStream_t s);

}
