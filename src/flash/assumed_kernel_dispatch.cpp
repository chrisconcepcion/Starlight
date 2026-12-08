#include "starlight/flash/assumed_kernel_dispatch.h"

namespace starlight::flash {

AssumedKernelManifest get_assumed_kernel_manifest(DeviceArch arch) {
    AssumedKernelManifest m;
    m.kv_quant_format = "q4_0";

    switch (arch) {
        case DeviceArch::CUDA_SM120_5070TI:
            m.router_gemm_kernel = "cuda_sm120_native_bf16_router_gemm";
            m.moe_route_kernel = "cuda_sm120_native_router_softmax_top10";
            m.moe_expert_gemv_kernel = "cuda_sm120_iq_kernels_gemv_dp4a_mma";
            m.moe_prefill_kernel = "cuda_sm120_fused_int8_mma_mmq";
            m.hc_fused_kernel = "cuda_sm120_hc_fused_tc_mma";
            m.qsa_attention_decode_kernel = "cuda_sm120_qsa_dec_attn_online_softmax";
            m.qsa_attention_prefill_kernel = "cuda_sm120_cublas_flash_attn_v2";
            m.gdn_recurrent_kernel = "cuda_sm120_dec_gdn_rec_f32";
            m.uses_module_bridge = false;
            m.uses_peer_multi_gpu = false;
            break;

        case DeviceArch::CUDA_SM120_DUAL_5060TI:
            m.router_gemm_kernel = "cuda_sm120_native_bf16_router_gemm";
            m.moe_route_kernel = "cuda_sm120_native_router_softmax_top10";
            m.moe_expert_gemv_kernel = "cuda_sm120_iq_kernels_gemv_dp4a_mma";
            m.moe_prefill_kernel = "cuda_sm120_fused_int8_mma_mmq";
            m.hc_fused_kernel = "cuda_sm120_hc_fused_tc_mma";
            m.qsa_attention_decode_kernel = "cuda_sm120_qsa_dec_attn_online_softmax";
            m.qsa_attention_prefill_kernel = "cuda_sm120_cublas_flash_attn_v2";
            m.gdn_recurrent_kernel = "cuda_sm120_dec_gdn_rec_f32";
            m.uses_module_bridge = false;
            m.uses_peer_multi_gpu = true;
            break;

        case DeviceArch::HIP_GFX1201_9070XT:
            m.router_gemm_kernel = "r9k_router_gemm (r9700-stack hipModuleLoad bridge)";
            m.moe_route_kernel = "r9k_moe_route (r9700-stack hipModuleLoad bridge)";
            m.moe_expert_gemv_kernel = "R9V_tiered_iq_moe_hip + q2_0_port";
            m.moe_prefill_kernel = "R9V_r9v_moe_wmma_grouped_prefill";
            m.hc_fused_kernel = "r9k_hc_fused (r9700-stack hipModuleLoad bridge)";
            m.qsa_attention_decode_kernel = "r9k_qsa_attn_decode_g12";
            m.qsa_attention_prefill_kernel = "r9k_attn_prefill_kernel (COv5 75-83 TF/s bridge)";
            m.gdn_recurrent_kernel = "r9k_gdn_decode_mtp_sigmoid";
            m.uses_module_bridge = true;
            m.uses_peer_multi_gpu = false;
            break;
    }

    return m;
}

}
