#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace starlight::flash {

enum class DeviceArch {
    CUDA_SM120_5070TI,
    CUDA_SM120_DUAL_5060TI,
    HIP_GFX1201_9070XT
};

struct FlashNextConfig {
    int n_layers = 48;
    int n_gdn_layers = 36;
    int n_qsa_layers = 12;
    int n_embd = 2560;
    int n_heads_q = 24;
    int n_heads_kv = 4;
    int head_dim = 256;
    int n_experts = 512;
    int top_k = 10;
    int shared_experts = 1;
    int max_context = 32768;
    int prefill_chunk = 512;
    int draft_tokens = 3;
    bool preserve_thinking = true;
};

struct HardwareProxyBudget {
    DeviceArch target_arch;
    std::string device_name;
    uint64_t total_vram_bytes = 0;
    
    uint64_t dense_weights_bytes = 0;
    uint64_t mtp_drafter_bytes = 0;
    uint64_t kv_cache_q4_bytes = 0;
    uint64_t fixed_gdn_state_bytes = 0;
    uint64_t runtime_scratch_bytes = 0;
    
    int primary_expert_slots = 0;
    int peer_expert_slots = 0;
    int total_expert_slots = 0;
    float expert_vram_coverage_pct = 0.0f;
    float projected_hit_rate_pct = 0.0f;
    
    float raw_decode_tps = 0.0f;
    float mtp_decode_tps = 0.0f;
    float prefill_tps = 0.0f;
};

HardwareProxyBudget compute_proxy_budget(DeviceArch arch, const FlashNextConfig& config, uint64_t card_vram_bytes = 16ULL * 1024 * 1024 * 1024);

}
