#pragma once

#include "config.h"
#include "model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace starlight::flash_next {

enum class LoopLoraSlot : int {
    QsaQ = 0,
    QsaK = 1,
    QsaV = 2,
    QsaO = 3,
    QsaQSharded = 4,
    QsaOSharded = 5,
    GdnQkv = 6,
    GdnZ = 7,
    GdnA = 8,
    GdnB = 9,
    GdnOut = 10,
    MoeGate = 11,
    ShGate = 12,
    ShUp = 13,
    ShDown = 14,
    Count = 15,
};

enum class LoopPrec : int { F32 = 0, F16 = 1 };

struct LoopAdapterConfig {
    int version = 0;
    std::string arch;
    int core_start = 16;
    int core_end = 32;
    int num_passes_default = 4;
    int coda_lora_layers = 8;
    int lora_rank = 16;
    int coda_lora_rank = 16;
    int router_lora_rank = 16;
    float lora_alpha = 32.0f;
    int mixer_rank = 128;
    int entry_rank = 128;
    int max_passes = 8;
    int t_max = 0;
    bool enable_dflash_bridges = false;
};

struct LoopLoraMat {
    bool present = false;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float scale = 2.0f;
    bool has_deltas = false;
    int n_slots = 0;
    const float* d_a = nullptr;
    const float* d_b = nullptr;
    std::vector<float> h_pass_delta;
    std::vector<float> h_rem_delta;
};

struct LoopMixerParams {
    bool present = false;
    int rank = 0;
    int n_slots = 0;
    const float* d_norm = nullptr;
    const float* d_mix_a = nullptr;
    const float* d_mix_b = nullptr;
    const float* d_gamma = nullptr;
    const float* d_gamma_pass = nullptr;
    const float* d_gamma_rem = nullptr;
    const float* d_dkappa = nullptr;
    const float* d_dkappa_pass = nullptr;
    const float* d_dkappa_rem = nullptr;
};

struct LoopEntryParams {
    bool present = false;
    int rank = 0;
    int n_slots = 0;
    const float* d_norm_s = nullptr;
    const float* d_norm_a = nullptr;
    const float* d_entry_a = nullptr;
    const float* d_entry_b = nullptr;
    const float* d_g_state_base = nullptr;
    const float* d_g_state_pass = nullptr;
    const float* d_g_state_rem = nullptr;
    const float* d_g_mix_base = nullptr;
    const float* d_g_mix_pass = nullptr;
    const float* d_g_mix_rem = nullptr;
};

struct LoopBridgeParams {
    bool present = false;
    int rank = 64;
    const float* d_norm = nullptr;
    const float* d_proj_a = nullptr;
    const float* d_proj_b = nullptr;
};

class LoopAdapter {
public:
    static constexpr int kMaxLoraRank = 32;

    ~LoopAdapter();

    void load(const std::string& safetensors_path, const Config& cfg, const TpShard* tp = nullptr);

    bool loaded() const { return loaded_; }
    const LoopAdapterConfig& config() const { return acfg_; }
    int core_start() const { return acfg_.core_start; }
    int core_end() const { return acfg_.core_end; }
    std::size_t weight_bytes() const { return weight_bytes_; }
    std::size_t scratch_bytes() const { return scratch_bytes_; }
    int scratch_cap_T() const { return scratch_cap_T_; }

    static constexpr int kTileCapT = 512;
    void ensure_scratch(int T, bool need_m_ref = false);

    bool is_core_layer(int layer) const { return loaded_ && layer >= acfg_.core_start && layer < acfg_.core_end; }
    bool is_coda_layer(int layer) const {
        return loaded_ && layer >= acfg_.core_end && layer < acfg_.core_end + acfg_.coda_lora_layers;
    }
    bool has_lora(int layer, int pass, LoopLoraSlot slot) const;
    bool has_dflash_bridge(int layer) const;

    void save_anchor(const float* x, int T, cudaStream_t s);
    void save_m_prev(const float* x, int T, cudaStream_t s);
    void save_m_ref(const float* x, int T, cudaStream_t s);

    void apply_workspace_entry(float* x, int pass, int total_passes, int T, cudaStream_t s);

    void apply_cross_pass_mixer(int layer, int pass, int total_passes, float* x, int T, cudaStream_t s);

    void apply_loop_cd(float* x, float omega, int T, cudaStream_t s);

    void add_lora(int layer, int pass, int total_passes, LoopLoraSlot slot,
                  const void* x, LoopPrec in_prec, void* y, LoopPrec out_prec, int T, cudaStream_t s);

    void apply_dflash_bridge(int layer, float* h, int T, cudaStream_t s);

    const float* prepare_dflash_tap(int layer, const float* x, int T, int HC,
                                    const float* pend_y, const float* pend_inj, const float* abl_r, cudaStream_t s);

    void debug_workspace_entry(const float* anchor, const float* m_prev, float* out,
                               int pass, int total_passes, int T, cudaStream_t s);
    void debug_cross_pass_mixer(int step_idx, const float* x, const float* m_prev, float* out,
                                int pass, int total_passes, int T, cudaStream_t s);
    void debug_loop_cd(const float* m_cur, const float* m_ref, float* out, float omega, int T, cudaStream_t s);

    static void swiglu_f32(const float* gate, const float* up, float* out, int n, cudaStream_t s);

private:
    const LoopLoraMat* find_lora(int layer, int pass, LoopLoraSlot slot) const;
    std::pair<int, int> compute_pass_rem_indices(int pass, int total_passes, int n_slots) const;

    bool loaded_ = false;
    LoopAdapterConfig acfg_{};
    Config mcfg_{};
    LoopEntryParams entry_{};
    std::vector<LoopMixerParams> mixers_;
    std::vector<std::vector<LoopLoraMat>> core_loras_;
    std::vector<std::vector<LoopLoraMat>> coda_loras_;
    std::vector<LoopBridgeParams> bridges_;

    std::vector<DeviceBuffer> weight_bufs_;
    std::size_t weight_bytes_ = 0;

    int scratch_cap_T_ = 0;
    DeviceBuffer d_anchor_;
    DeviceBuffer d_m_prev_;
    DeviceBuffer d_m_ref_;
    DeviceBuffer d_ws1_;
    DeviceBuffer d_ws2_;
    std::size_t scratch_bytes_ = 0;
};

}
