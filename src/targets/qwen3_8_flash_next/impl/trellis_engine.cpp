#include "trellis_engine.h"
#include <algorithm>
#include "cpu_trellis.h"

#include "slgguf/kernels/iq_kernels.hpp"
#include "slgguf/kernels/native_mmvq.hpp"
#include "kernels.h"
#include "model.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bk = slgguf::kernels;

namespace starlight::flash_next {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("flash_next: " + m); }

const artifact::GgufValue* meta(const artifact::GgufModel& g, const char* key) {
    return g.meta(key);
}

std::vector<std::int32_t> meta_i32_array(const artifact::GgufModel& g, const char* key, std::int64_t lo, std::int64_t hi) {
    const artifact::GgufValue* v = meta(g, key);
    const auto is_int = [](artifact::GgufValueType t) {
        using T = artifact::GgufValueType;
        return t == T::U8 || t == T::I8 || t == T::U16 || t == T::I16 || t == T::U32 || t == T::I32 || t == T::U64 || t == T::I64;
    };
    if (v == nullptr || !v->is_array() || !is_int(v->elem_type)) fail(std::string("sidecar missing integer array metadata key ") + key);
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(v->array_size));
    for (std::uint64_t i = 0; i < v->array_size; ++i) {
        if (i >= v->au.size()) fail(std::string("truncated array ") + key);
        const std::int64_t x = static_cast<std::int64_t>(v->au[i]);
        if (x < lo || x > hi) fail(std::string("value out of range in ") + key);
        out.push_back(static_cast<std::int32_t>(x));
    }
    return out;
}

}

namespace trellis {

void register_rotation_from_gguf(const artifact::GgufModel& g) {
    const artifact::GgufValue* bm = meta(g, "prism.hadamard.block_size");
    if (bm == nullptr || bm->is_array()) return;
    const int block = static_cast<int>(bm->u);
    if (block <= 0) fail("prism.hadamard.block_size is not positive");
    const std::vector<std::int32_t> widths_i = meta_i32_array(g, "prism.hadamard.sign_widths", 1, 1 << 20);
    const std::vector<std::int32_t> vals = meta_i32_array(g, "prism.hadamard.sign_values", -1, 1);
    std::size_t sum = 0;
    for (int w : widths_i) {
        if (w <= 0 || w % block != 0) fail("prism.hadamard.sign_widths entry is not a positive multiple of block size");
        sum += static_cast<std::size_t>(w);
    }
    if (sum != vals.size()) fail("prism.hadamard.sign_values length does not match sign_widths");
    std::vector<int> widths(widths_i.begin(), widths_i.end());
    std::vector<std::vector<float>> signs;
    signs.reserve(widths.size());
    std::size_t p = 0;
    for (int w : widths) {
        std::vector<float> s(static_cast<std::size_t>(w));
        for (int j = 0; j < w; ++j) s[static_cast<std::size_t>(j)] = vals[p + static_cast<std::size_t>(j)] < 0 ? -1.f : 1.f;
        p += static_cast<std::size_t>(w);
        signs.push_back(std::move(s));
    }
    std::vector<const float*> sptrs;
    sptrs.reserve(signs.size());
    for (auto& s : signs) sptrs.push_back(s.data());
    starlight::kernels::trellis_set_rotation(block, widths.data(), sptrs.data(), static_cast<int>(widths.size()));
    trellis_host_set_rotation(block, widths.data(), sptrs.data(), static_cast<int>(widths.size()));
    std::fprintf(stderr, "flash_next: trellis rotation registered (block %d, %zu sign widths)\n", block, widths.size());
}

void validate_boot(const artifact::GgufModel& base, int tp_world, int layer_begin, int layer_end, int model_layers) {
    bool any = false;
    for (int layer = 0; layer < model_layers; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".ffn_gate_exps.weight";
        const artifact::GgufTensorInfo* t = find_weight_tensor(base, p);
        if (t != nullptr && type_id(static_cast<int>(t->type_id))) any = true;
    }
    if (!any) return;
    if (layer_begin != 0 || layer_end != model_layers)
        fail("trellis (Gyro-M) routed experts: pipeline layer stages (layer_begin/layer_end) are not supported in this version");
    for (int layer = 0; layer < model_layers; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const artifact::GgufTensorInfo* g = find_weight_tensor(base, p + "ffn_gate_exps.weight");
        if (g == nullptr) continue;
        const int gu = static_cast<int>(g->type_id);
        const artifact::GgufTensorInfo* d = find_weight_tensor(base, p + "ffn_down_exps.weight");
        if (d == nullptr) fail(p + "missing down expert slab");
        const int dn = static_cast<int>(d->type_id);
        if (!type_id(gu)) continue;
        if (!bk::iq_supported(gu)) fail(p + "trellis gate/up type " + g->type_name + " is not supported by the kernel library yet");
        if (!bk::native_expert_supported(gu, dn, 2560, 640))
            fail(p + "no grouped expert kernel for trellis (" + g->type_name + ", " + d->type_name + ")");
    }
    std::fprintf(stderr, "flash_next: trellis expert tensors detected; boot checks passed (%s)\n", tp_world > 1 ? "tensor split: every layer on both ranks" : "single GPU, full model");
}

void requantize_routed_input(const float* h, int D, int T, void* q8_out, bool vendored_quant, cudaStream_t stream, void* rot_scratch, int max_rows) {
    if (T <= 0 || D <= 0 || max_rows <= 0) return;
    float* rot = static_cast<float*>(rot_scratch);
    const std::size_t q8_row = std::size_t(D / 32) * 36;
    for (int s0 = 0; s0 < T; s0 += max_rows) {
        const int n = std::min(max_rows, T - s0);
        starlight::kernels::trellis_rotate_rows(h + std::size_t(s0) * D, rot, n, D, stream);
        void* out = static_cast<std::uint8_t*>(q8_out) + std::size_t(s0) * q8_row;
        if (vendored_quant) {
            for (int r0 = 0; r0 < n; r0 += 8)
                bk::native_quantize_q8_1(rot + std::size_t(r0) * D, static_cast<std::uint8_t*>(out) + std::size_t(r0) * q8_row, D, std::min(8, n - r0), stream);
        } else
            k::quantize_q8_1(rot, out, D * n, stream);
    }
}

}
}
