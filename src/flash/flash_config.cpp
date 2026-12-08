#include "starlight/flash/flash_config.h"

#include <algorithm>
#include <cmath>

namespace starlight::flash {

HardwareProxyBudget compute_proxy_budget(DeviceArch arch, const FlashNextConfig& config, uint64_t card_vram_bytes) {
    HardwareProxyBudget b;
    b.target_arch = arch;

    b.dense_weights_bytes = static_cast<uint64_t>(7.8 * 1024 * 1024 * 1024);
    b.mtp_drafter_bytes = static_cast<uint64_t>(1.2 * 1024 * 1024 * 1024);
    
    const uint64_t total_experts_bytes = static_cast<uint64_t>(28.5 * 1024 * 1024 * 1024);
    const uint64_t bytes_per_expert = total_experts_bytes / (config.n_layers * config.n_experts);

    const uint64_t kv_bytes_per_tok = static_cast<uint64_t>(12 * 2 * config.n_heads_kv * config.head_dim * 0.5625);
    b.kv_cache_q4_bytes = static_cast<uint64_t>(config.max_context) * kv_bytes_per_tok;
    
    b.fixed_gdn_state_bytes = static_cast<uint64_t>(config.n_gdn_layers * config.n_heads_kv * config.head_dim * config.head_dim * 2);

    float mem_bw_gb_s = 0.0f;
    float pcie_bw_gb_s = 0.0f;
    float tc_tflops = 0.0f;

    switch (arch) {
        case DeviceArch::CUDA_SM120_5070TI: {
            b.device_name = "NVIDIA GeForce RTX 5070 Ti 16GB";
            b.total_vram_bytes = card_vram_bytes;
            b.runtime_scratch_bytes = 1ULL * 1024 * 1024 * 1024;
            
            uint64_t resident = b.dense_weights_bytes + b.mtp_drafter_bytes + b.kv_cache_q4_bytes + b.fixed_gdn_state_bytes + b.runtime_scratch_bytes;
            uint64_t free_vram = (b.total_vram_bytes > resident) ? (b.total_vram_bytes - resident) : 0;
            b.primary_expert_slots = static_cast<int>(free_vram / bytes_per_expert);
            b.peer_expert_slots = 0;
            b.total_expert_slots = b.primary_expert_slots;

            mem_bw_gb_s = 896.0f;
            pcie_bw_gb_s = 31.5f;
            tc_tflops = 440.0f;
            break;
        }
        case DeviceArch::CUDA_SM120_DUAL_5060TI: {
            b.device_name = "Dual NVIDIA GeForce RTX 5060 Ti 16GB (TP2/Peer)";
            b.total_vram_bytes = 2ULL * card_vram_bytes;
            b.runtime_scratch_bytes = 1ULL * 1024 * 1024 * 1024;
            
            uint64_t primary_resident = b.dense_weights_bytes + b.mtp_drafter_bytes + b.kv_cache_q4_bytes + b.fixed_gdn_state_bytes + b.runtime_scratch_bytes;
            uint64_t free_primary = (card_vram_bytes > primary_resident) ? (card_vram_bytes - primary_resident) : 0;
            b.primary_expert_slots = static_cast<int>(free_primary / bytes_per_expert);

            uint64_t peer_overhead = 512ULL * 1024 * 1024;
            uint64_t free_peer = (card_vram_bytes > peer_overhead) ? (card_vram_bytes - peer_overhead) : 0;
            b.peer_expert_slots = static_cast<int>(free_peer / bytes_per_expert);

            b.total_expert_slots = b.primary_expert_slots + b.peer_expert_slots;

            mem_bw_gb_s = 576.0f;
            pcie_bw_gb_s = 28.0f;
            tc_tflops = 350.0f;
            break;
        }
        case DeviceArch::HIP_GFX1201_9070XT: {
            b.device_name = "AMD Radeon RX 9070 XT 16GB (RDNA4 gfx1201)";
            b.total_vram_bytes = card_vram_bytes;
            b.runtime_scratch_bytes = 1ULL * 1024 * 1024 * 1024;
            
            uint64_t resident = b.dense_weights_bytes + b.mtp_drafter_bytes + b.kv_cache_q4_bytes + b.fixed_gdn_state_bytes + b.runtime_scratch_bytes;
            uint64_t free_vram = (b.total_vram_bytes > resident) ? (b.total_vram_bytes - resident) : 0;
            b.primary_expert_slots = static_cast<int>(free_vram / bytes_per_expert);
            b.peer_expert_slots = 0;
            b.total_expert_slots = b.primary_expert_slots;

            mem_bw_gb_s = 690.0f;
            pcie_bw_gb_s = 28.0f;
            tc_tflops = 213.0f;
            break;
        }
    }

    int total_model_experts = config.n_layers * config.n_experts;
    b.expert_vram_coverage_pct = (static_cast<float>(b.total_expert_slots) / static_cast<float>(total_model_experts)) * 100.0f;
    
    float base_hit_rate = 0.85f;
    b.projected_hit_rate_pct = std::min(96.0f, base_hit_rate * (1.0f + 0.15f * (static_cast<float>(b.total_expert_slots) / 5000.0f)) * 100.0f);

    uint64_t active_bytes = static_cast<uint64_t>(config.n_layers * config.top_k) * bytes_per_expert;
    float hit_ratio = b.projected_hit_rate_pct / 100.0f;
    float vram_bytes_to_read = (b.dense_weights_bytes * 0.15f) + (active_bytes * hit_ratio);
    float pcie_bytes_to_read = active_bytes * (1.0f - hit_ratio);

    float t_vram_sec = (vram_bytes_to_read / (1024.0f * 1024.0f * 1024.0f)) / mem_bw_gb_s;
    float t_pcie_sec = (pcie_bytes_to_read / (1024.0f * 1024.0f * 1024.0f)) / pcie_bw_gb_s;
    float t_compute_sec = 0.003f;

    float t_token_sec = std::max(t_vram_sec + t_compute_sec, t_pcie_sec * 0.75f + t_vram_sec * 0.5f);
    b.raw_decode_tps = 1.0f / std::max(0.001f, t_token_sec);
    b.mtp_decode_tps = b.raw_decode_tps * 1.65f;

    float tflops_eff = tc_tflops * 0.45f;
    float flops_per_token = 24.0f * 1e9f;
    float prefill_comp = (tflops_eff * 1e12f) / flops_per_token;
    float prefill_cap = (mem_bw_gb_s / 690.0f) * 1800.0f;
    b.prefill_tps = std::min(prefill_comp, prefill_cap);

    return b;
}

}
