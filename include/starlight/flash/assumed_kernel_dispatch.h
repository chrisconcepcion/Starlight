#pragma once

#include "starlight/flash/flash_config.h"
#include <string>

namespace starlight::flash {


struct AssumedKernelManifest {
    std::string router_gemm_kernel;
    std::string moe_route_kernel;
    std::string moe_expert_gemv_kernel;
    std::string moe_prefill_kernel;
    std::string hc_fused_kernel;
    std::string qsa_attention_decode_kernel;
    std::string qsa_attention_prefill_kernel;
    std::string gdn_recurrent_kernel;
    std::string kv_quant_format;
    bool uses_module_bridge = false;
    bool uses_peer_multi_gpu = false;
};

AssumedKernelManifest get_assumed_kernel_manifest(DeviceArch arch);

}
