#pragma once

#include "config.h"

#include "slgguf/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace starlight::flash_next {

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)), view_(std::exchange(o.view_, false)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            p_ = std::exchange(o.p_, nullptr);
            n_ = std::exchange(o.n_, 0);
            view_ = std::exchange(o.view_, false);
        }
        return *this;
    }
    static DeviceBuffer view(void* p, std::size_t n) {
        DeviceBuffer b;
        b.p_ = p;
        b.n_ = n;
        b.view_ = true;
        return b;
    }
    bool is_view() const { return view_; }
    void reset();
    void* data() const { return p_; }
    template <class T>
    T* as() const { return static_cast<T*>(p_); }
    std::size_t size() const { return n_; }

private:
    void* p_ = nullptr;
    std::size_t n_ = 0;
    bool view_ = false;
};

struct QMat {
    int type = -1;
    int n_in = 0, n_out = 0;
    const void* d = nullptr;
};
struct BMat {
    const std::uint16_t* d = nullptr;
    int n_in = 0, n_out = 0;
};
struct Fp8Mat {
    const std::uint8_t* q = nullptr;
    const std::uint8_t* sc = nullptr;
    int n_in = 0, n_out = 0;
};
struct HcWeights {
    const float* norm = nullptr;
    BMat down, up, inject;
    Fp8Mat down8, up8;
};

struct LayerWeights {
    int index = -1;
    bool qsa = false;
    HcWeights hc_attn, hc_ffn;
    QMat qkv, z, ssm_out;
    BMat alpha, beta;
    const float *conv_w = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    QMat q, k, v, o;
    QMat q_sh, o_sh;
    const float *q_scale = nullptr, *k_scale = nullptr;
    BMat idx_qk;
    const float *idx_qn = nullptr, *idx_kn = nullptr;
    BMat router, shared_gate;
    QMat sh_gate, sh_up, sh_down;
    const artifact::GgufTensorInfo *gate_exps = nullptr, *up_exps = nullptr, *down_exps = nullptr;
    slgguf::kernels::NativeExpertLayout expert_layout;
    const std::uint8_t* k15_rec = nullptr;
    bool k15_pinned = false;
    bool has_ple = false;
    BMat ple_key, ple_value;
    const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    const std::uint16_t* ple_conv = nullptr;

    std::vector<DeviceBuffer> bufs;
    std::size_t bytes = 0;
};

struct GlobalWeights {
    QMat embed;
    std::size_t embed_row_bytes = 0;
    bool embed_host = false;
    const artifact::GgufTensorInfo* embed_info = nullptr;
    QMat lm_head;
    HcWeights final_hc;
    std::vector<DeviceBuffer> bufs;
    std::size_t bytes = 0;
};

struct WeightOverlay {
    std::shared_ptr<const artifact::GgufModel> model;
    std::string only;
};
void set_weight_overlays(std::vector<WeightOverlay> overlays);
void attach_experts_sidecar(const std::filesystem::path& path);
const artifact::GgufModel* experts_sidecar_model();
const std::string& experts_sidecar_path();
void register_base_trellis_rotation(const artifact::GgufModel& base);
std::size_t weight_overlay_tensor_count();
const artifact::GgufTensorInfo* find_weight_tensor(const artifact::GgufModel& base, const std::string& name);

struct TpShard {
    int rank = 0, world = 1;
    bool shared_split = false;
    bool attn_shard = false;
    bool on() const { return world > 1; }
};

std::unique_ptr<LayerWeights> load_layer(const artifact::GgufModel& g, const Config& c, int layer, const TpShard* tp = nullptr);

struct MtpWeights {
    std::unique_ptr<LayerWeights> layer;
    BMat eh_first, eh_second;
    const float *enorm = nullptr, *hnorm = nullptr;
    const float *enorm1 = nullptr, *hnorm1 = nullptr;
    HcWeights out_hc;
    DeviceBuffer experts;
    std::vector<int> slot_of;
    std::size_t blob_stride = 0;
    std::vector<DeviceBuffer> bufs;
    std::size_t bytes = 0;
};
std::unique_ptr<MtpWeights> load_mtp(const artifact::GgufModel& g, const Config& c, const std::vector<int>* hot = nullptr);
std::unique_ptr<GlobalWeights> load_globals(const artifact::GgufModel& g, const Config& c, int lm_first = 0, int lm_count = -1);
QMat load_lm_head_rows(const artifact::GgufModel& g, const Config& c, int first, int count, std::vector<DeviceBuffer>& bufs, std::size_t& bytes);

}
