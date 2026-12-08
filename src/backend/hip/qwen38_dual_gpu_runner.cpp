#include "artifact/binder.h"
#include "artifact/reader.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "ops/launcher/embed_gather.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"
#include "ops/launcher/gqa_attention.h"
#include "ops/launcher/sigmoid_gate_mul.h"
#include "ops/linear/w8/w8_dispatch.h"
#include "starlight/ops/rope.h"
#include "core/paged_kv_cache.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "starlight/ops/gated_delta_net.h"
#include "starlight/ops/gated_rmsnorm.h"
#include "starlight/ops/rmsnorm.h"
#include "core/arena.h"
#include "backend/hip/qwen38_decoder_state.h"
#include "backend/hip/qwen38_decoder.h"
#include "backend/hip/qwen_hip_decode_runtime.h"
#include "backend/hip/qwen_hip_decode_ops.h"
#include "backend/hip/qwen_hip_decode_adapter.h"
#include "backend/hip/qwen_hip_decode_engine.h"
#include "backend/hip/qwen_hip_finalize_storage.h"
#include "backend/hip/qwen_hip_runtime_storage.h"
#include "backend/hip/qwen_hip_layer_executor.h"
#include "backend/hip/qwen_hip_gdn.h"
#include "backend/hip/qwen_hip_attention.h"
#include "backend/hip/qwen_hip_transformer_executor.h"
#include "backend/hip/qwen_hip_transformer_scratch_storage.h"
#include "backend/hip/qwen_hip_persistent_state.h"
#include "backend/hip/qwen_hip_persistent_state_storage.h"

#include <hip/hip_runtime.h>

#include <starlight/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

using namespace starlight;
using namespace starlight::targets::qwen3_6_27b::detail;
using starlight::backend::hip::qwen38::DecodeResult;
using starlight::backend::hip::qwen38::DecodeSessionState;

namespace {

constexpr int kCut = 32;

struct Placement {
    artifact::ObjectHandle object;
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint64_t alignment;
};

std::uint64_t align_up(std::uint64_t x, std::uint64_t a) {
    return (x + a - 1) / a * a;
}

void hip_check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw std::runtime_error(
            std::string(what) + ": " + hipGetErrorString(e));
    }
}

}


static Weight dense_bf16_weight(
    void* ptr,
    std::int32_t rows,
    std::int32_t cols)
{
    Weight w{};
    w.payload = ptr;
    w.payload_bytes =
        std::uint64_t(rows) * std::uint64_t(cols) * 2;

    w.qtype = QType::BF16_CTRL;
    w.ndim = 2;

    w.qdata = ptr;
    w.qhigh = nullptr;
    w.scales = nullptr;

    w.n = rows;
    w.k = cols;
    w.group = 0;
    w.group_size = 0;

    w.layout = QuantLayout::Contiguous;

    w.shape[0] = rows;
    w.shape[1] = cols;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = cols;

    return w;
}

static Weight rowsplit_weight(
    void* ptr,
    artifact::NumericFormat fmt,
    std::int32_t rows,
    std::int32_t cols)
{
    const std::array<std::uint64_t,2> shape = {
        static_cast<std::uint64_t>(rows),
        static_cast<std::uint64_t>(cols)
    };

    const auto g =
        artifact::row_split_geometry(fmt, shape);

    Weight w{};

    w.payload = ptr;
    w.payload_bytes = g.encoded_bytes;
    w.ndim = 2;

    w.qdata = ptr;

    if (fmt == artifact::NumericFormat::Q4G64_F16S) {
        w.qtype = QType::Q4G64_F16S;
        w.group = 64;
        w.group_size = 64;
        w.qhigh = nullptr;
        w.high_plane_bytes = 0;
    } else if (fmt == artifact::NumericFormat::Q5G64_F16S) {
        w.qtype = QType::Q5G64_F16S;
        w.group = 64;
        w.group_size = 64;
        w.qhigh =
            static_cast<std::byte*>(ptr) +
            g.high_plane_offset;
        w.high_plane_bytes = g.high_plane_bytes;
    } else if (fmt == artifact::NumericFormat::W8G32_F16S) {
        w.qtype = QType::W8G32_F16S;
        w.group = 32;
        w.group_size = 32;
        w.qhigh = nullptr;
        w.high_plane_bytes = 0;
    } else {
        throw std::runtime_error(
            "rowsplit_weight: unsupported format");
    }

    w.scales =
        static_cast<std::byte*>(ptr) +
        g.scale_plane_offset;

    w.layout = QuantLayout::RowSplit;
    w.scale_dtype = DType::FP16;

    w.n = rows;
    w.k = cols;

    w.shape[0] = rows;
    w.shape[1] = cols;

    w.padded_shape[0] = rows;
    w.padded_shape[1] =
        static_cast<std::int32_t>(g.padded_columns);

    w.scale_ne[0] =
        static_cast<std::int32_t>(g.groups_per_row);
    w.scale_ne[1] = rows;

    w.scale_nb[0] = 2;
    w.scale_nb[1] =
        static_cast<std::int64_t>(
            g.groups_per_row * 2);

    return w;
}




struct HiddenDigest {
    std::size_t nonzero = 0;
    std::size_t nonfinite = 0;
    std::uint64_t checksum = 1469598103934665603ULL;
};

static HiddenDigest digest_bf16(
    const std::uint16_t* bits,
    std::size_t count)
{
    HiddenDigest d{};

    for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t b = bits[i];

        if (b != 0)
            ++d.nonzero;

        if ((b & 0x7f80u) == 0x7f80u)
            ++d.nonfinite;

        d.checksum ^= b;
        d.checksum *= 1099511628211ULL;
    }

    return d;
}

int main() {
    try {
        const std::filesystem::path path =
            "/coringa/junkers/models/qwen3_8_27b.starlight";

        artifact::Reader reader(path);
        artifact::Binder binder(reader);

        const auto profile =
            WeightsProfile::Qwen38GroupwiseInt;

        starlight::targets::qwen3_6::StartupFeatures features{
            .vision = false,
            .speculative = SpeculativeBackend::None,
            .proposal_head = ProposalHead::Full,
        };

        ArtifactLoadPlan plan =
            bind_artifact(binder, profile, features);

        const auto& m = plan.materialization;

        std::vector<int> owner(m.object_count, -1);

        const auto mark_h = [&](artifact::ObjectHandle h, int gpu) {
            if (h.index >= owner.size())
                throw std::runtime_error("bad object handle");
            owner[h.index] = gpu;
        };

        const auto mark_w = [&](const WeightPlan& w, int gpu) {
            mark_h(w.object, gpu);
        };

        const auto mark_layer = [&](const TextLayerPlan& layer, int gpu) {
            mark_h(layer.input_norm, gpu);

            if (layer.is_full_attention) {
                std::visit(
                    [&](const auto& p) {
                        using P = std::decay_t<decltype(p)>;

                        if constexpr (
                            std::is_same_v<P, SplitAttentionProjectionPlan>) {
                            mark_w(p.query_key, gpu);
                            mark_w(p.gate_value, gpu);
                        } else {
                            mark_w(p.query_key_gate_value, gpu);
                        }
                    },
                    layer.attention.projection);

                mark_h(layer.attention.query_norm, gpu);
                mark_h(layer.attention.key_norm, gpu);
                mark_w(layer.attention.output, gpu);
            } else {
                mark_h(layer.gdn.a_log, gpu);
                mark_h(layer.gdn.dt_bias, gpu);
                mark_h(layer.gdn.convolution, gpu);

                std::visit(
                    [&](const auto& p) {
                        using P = std::decay_t<decltype(p)>;

                        if constexpr (
                            std::is_same_v<P, SplitGdnControlProjectionPlan>) {
                            mark_w(p.a_projection, gpu);
                            mark_w(p.b_projection, gpu);
                        } else {
                            mark_w(p.a_b_projection, gpu);
                        }
                    },
                    layer.gdn.control_projection);

                std::visit(
                    [&](const auto& p) {
                        using P = std::decay_t<decltype(p)>;

                        if constexpr (
                            std::is_same_v<P, SplitGdnInputProjectionPlan>) {
                            mark_w(p.query_key, gpu);
                            mark_w(p.value_z, gpu);
                        } else {
                            mark_w(p.query_key_value_z, gpu);
                        }
                    },
                    layer.gdn.input_projection);

                mark_h(layer.gdn.norm, gpu);
                mark_w(layer.gdn.output, gpu);
            }

            mark_h(layer.post_attention_norm, gpu);
            mark_w(layer.mlp.gate_up, gpu);
            mark_w(layer.mlp.down, gpu);
        };

        mark_w(plan.bindings.token_embedding, 0);

        for (int i = 0; i < kCut; ++i)
            mark_layer(plan.bindings.text_layers[i], 0);

        for (int i = kCut; i < 64; ++i)
            mark_layer(plan.bindings.text_layers[i], 1);

        mark_h(plan.bindings.final_norm, 1);
        mark_w(plan.bindings.output_head, 1);

        std::array<std::vector<Placement>,2> placements;
        std::array<std::uint64_t,2> capacity{0,0};
        std::array<std::size_t,2> counts{0,0};

        for (const auto& dm : m.device_objects) {
            const int gpu = owner.at(dm.object.index);

            if (gpu < 0) {
                std::cerr
                    << "FAIL unowned device object index="
                    << dm.object.index
                    << "\n";
                return 10;
            }

            auto& cap = capacity[gpu];

            cap = align_up(cap, dm.alignment);

            placements[gpu].push_back(
                Placement{
                    dm.object,
                    cap,
                    dm.bytes,
                    dm.alignment
                });

            cap += dm.bytes;
            ++counts[gpu];
        }

        constexpr double GiB =
            1024.0 * 1024.0 * 1024.0;

        std::cout
            << "GPU0 plan objects=" << counts[0]
            << " bytes=" << capacity[0]
            << " GiB=" << double(capacity[0])/GiB
            << "\n";

        std::cout
            << "GPU1 plan objects=" << counts[1]
            << " bytes=" << capacity[1]
            << " GiB=" << double(capacity[1])/GiB
            << "\n";

        std::array<void*,2> base{nullptr,nullptr};

        for (int gpu=0; gpu<2; ++gpu) {
            hip_check(hipSetDevice(gpu), "hipSetDevice");

            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;

            hip_check(
                hipMemGetInfo(&free_bytes, &total_bytes),
                "hipMemGetInfo before model allocation");

            std::cout
                << "GPU" << gpu
                << " before malloc:"
                << " free=" << free_bytes
                << " total=" << total_bytes
                << " free_GiB=" << (double(free_bytes)/GiB)
                << " need_GiB=" << (double(capacity[gpu])/GiB)
                << "\n";

            const hipError_t alloc =
                hipMalloc(&base[gpu], capacity[gpu]);

            if (alloc != hipSuccess) {
                std::cerr
                    << "FAIL hipMalloc GPU" << gpu
                    << " need=" << capacity[gpu]
                    << " free=" << free_bytes
                    << " error=" << hipGetErrorString(alloc)
                    << "\n";
                return 13;
            }

            std::cout
                << "GPU" << gpu
                << " allocation OK\n";
        }

        std::uint64_t copied = 0;

        for (int gpu=0; gpu<2; ++gpu) {
            hip_check(hipSetDevice(gpu), "hipSetDevice");

            for (const auto& p : placements[gpu]) {
                const auto& desc =
                    reader.objects().at(p.object.index);

                const auto payload =
                    reader.payload(desc);

                if (payload.data.size() != p.bytes) {
                    std::cerr
                        << "FAIL payload size object="
                        << p.object.index
                        << " expected=" << p.bytes
                        << " got=" << payload.data.size()
                        << "\n";
                    return 11;
                }

                auto* dst =
                    static_cast<std::byte*>(base[gpu]) + p.offset;

                hip_check(
                    hipMemcpy(
                        dst,
                        payload.data.data(),
                        p.bytes,
                        hipMemcpyHostToDevice),
                    "hipMemcpy artifact object");

                copied += p.bytes;
            }

            hip_check(
                hipDeviceSynchronize(),
                "hipDeviceSynchronize");
        }



        starlight::backend::hip::qwen::
            QwenHipRuntimeStorage
                runtime_storage;

        auto& persistent_storage =
            runtime_storage.persistent;

        persistent_storage.allocate(
            plan.bindings.text_layers);

        auto& persistent_state =
            persistent_storage.layers();

        std::cout
            << "PASS Qwen3.8 persistent state allocation"
            << " gpu0_MiB="
            << (persistent_storage.gpu_bytes(0) / 1048576.0)
            << " gpu1_MiB="
            << (persistent_storage.gpu_bytes(1) / 1048576.0)
            << "\n";

        hip_check(
            hipSetDevice(0),
            "restore GPU0 after persistent allocation");

        std::vector<void*> object_ptr(m.object_count, nullptr);

        for (int gpu = 0; gpu < 2; ++gpu) {
            for (const auto& p : placements[gpu]) {
                object_ptr[p.object.index] =
                    static_cast<std::byte*>(base[gpu]) + p.offset;
            }
        }

        const WeightPlan& embedding_plan =
            plan.bindings.token_embedding;

        if (embedding_plan.format != artifact::NumericFormat::W8G32_F16S) {
            std::cerr
                << "FAIL real embedding format is not W8G32_F16S\n";
            return 20;
        }

        void* embedding_base =
            object_ptr.at(embedding_plan.object.index);

        if (embedding_base == nullptr) {
            std::cerr << "FAIL embedding object is not resident\n";
            return 21;
        }

        constexpr std::int32_t vocab = 248320;
        constexpr std::int32_t hidden = 5120;

        const std::array<std::uint64_t,2> embedding_shape = {
            static_cast<std::uint64_t>(vocab),
            static_cast<std::uint64_t>(hidden)
        };

        const artifact::RowSplitGeometry eg =
            artifact::row_split_geometry(
                artifact::NumericFormat::W8G32_F16S,
                embedding_shape);

        Weight embedding{};

        embedding.payload =
            embedding_base;
        embedding.payload_bytes =
            eg.encoded_bytes;

        embedding.qtype =
            QType::W8G32_F16S;

        embedding.group_size = 32;
        embedding.ndim = 2;

        embedding.qdata =
            embedding_base;

        embedding.qhigh =
            nullptr;

        embedding.scales =
            static_cast<std::byte*>(embedding_base)
            + eg.scale_plane_offset;

        embedding.n = vocab;
        embedding.k = hidden;
        embedding.group = 32;

        embedding.layout =
            QuantLayout::RowSplit;

        embedding.scale_dtype =
            DType::FP16;

        embedding.shape[0] = vocab;
        embedding.shape[1] = hidden;

        embedding.padded_shape[0] = vocab;
        embedding.padded_shape[1] =
            static_cast<std::int32_t>(eg.padded_columns);

        embedding.scale_ne[0] =
            static_cast<std::int32_t>(eg.groups_per_row);
        embedding.scale_ne[1] = vocab;

        embedding.scale_nb[0] = 2;
        embedding.scale_nb[1] =
            static_cast<std::int64_t>(eg.groups_per_row * 2);

        hip_check(hipSetDevice(0), "hipSetDevice embedding");

        std::int32_t* d_id = nullptr;
        std::uint16_t* d_hidden = nullptr;

        hip_check(
            hipMalloc(
                reinterpret_cast<void**>(&d_id),
                sizeof(std::int32_t)),
            "hipMalloc token id");

        hip_check(
            hipMalloc(
                reinterpret_cast<void**>(&d_hidden),
                hidden * sizeof(std::uint16_t)),
            "hipMalloc hidden");

        const std::int32_t token_id = 0;

        hip_check(
            hipMemcpy(
                d_id,
                &token_id,
                sizeof(token_id),
                hipMemcpyHostToDevice),
            "copy token id");

        Tensor ids(
            d_id,
            DType::I32,
            {1});

        Tensor hidden_out(
            d_hidden,
            DType::BF16,
            {hidden, 1});

        hipStream_t stream = nullptr;

        hip_check(
            hipStreamCreate(&stream),
            "hipStreamCreate embedding");

        starlight::ops::detail::embed_gather_w8_launch(
            ids,
            embedding,
            hidden_out,
            stream);

        hip_check(
            hipStreamSynchronize(stream),
            "embedding synchronize");

        std::vector<std::uint16_t> hidden_bits(hidden);

        hip_check(
            hipMemcpy(
                hidden_bits.data(),
                d_hidden,
                hidden_bits.size() * sizeof(std::uint16_t),
                hipMemcpyDeviceToHost),
            "copy embedding output");

        std::size_t nonzero = 0;
        std::uint64_t checksum = 1469598103934665603ULL;

        for (std::uint16_t v : hidden_bits) {
            if (v != 0)
                ++nonzero;

            checksum ^= static_cast<std::uint64_t>(v);
            checksum *= 1099511628211ULL;
        }

        if (nonzero == 0) {
            std::cerr
                << "FAIL real embedding produced all zeros\n";
            return 22;
        }

        std::cout
            << "PASS Qwen3.8 REAL embedding"
            << " token=" << token_id
            << " hidden=" << hidden
            << " nonzero=" << nonzero
            << " checksum=0x"
            << std::hex << checksum << std::dec
            << "\n";


        constexpr int H       = 5120;
        constexpr int D       = 128;
        constexpr int QH      = 16;
        constexpr int VH      = 48;
        constexpr int HEADS   = 48;
        constexpr int QKR     = 4096;
        constexpr int VZR     = 12288;
        constexpr int CONV_C  = 10240;
        constexpr int VR      = 6144;
        constexpr int GATE_UP = 34816;
        constexpr int MLP     = 17408;
        constexpr int SLOTS   = 2;

        constexpr float eps = 1.0e-6f;
        const float scale =
            1.0f / std::sqrt(float(D));

        const auto& layer0 =
            plan.bindings.text_layers.at(0);

        if (layer0.is_full_attention) {
            std::cerr <<
                "FAIL layer0 expected GDN but artifact says full attention\n";
            return 30;
        }

        const auto* ctrl =
            std::get_if<SplitGdnControlProjectionPlan>(
                &layer0.gdn.control_projection);

        const auto* inp =
            std::get_if<SplitGdnInputProjectionPlan>(
                &layer0.gdn.input_projection);

        if (!ctrl || !inp) {
            std::cerr <<
                "FAIL layer0 expected split Qwen3.8 GDN projections\n";
            return 31;
        }

        const auto ptr_for =
            [&](artifact::ObjectHandle h) -> void* {
                if (h.index >= object_ptr.size() ||
                    object_ptr[h.index] == nullptr) {
                    throw std::runtime_error(
                        "layer0 object is not resident on split arena");
                }
                return object_ptr[h.index];
            };

        Tensor input_norm_t(
            ptr_for(layer0.input_norm),
            DType::BF16,
            {H});

        Tensor post_norm_t(
            ptr_for(layer0.post_attention_norm),
            DType::BF16,
            {H});

        Tensor A_log_t(
            ptr_for(layer0.gdn.a_log),
            DType::FP32,
            {HEADS});

        Tensor dt_bias_t(
            ptr_for(layer0.gdn.dt_bias),
            DType::FP32,
            {HEADS});

        Tensor conv_weight_t(
            ptr_for(layer0.gdn.convolution),
            DType::BF16,
            {CONV_C,4});

        Tensor gdn_norm_t(
            ptr_for(layer0.gdn.norm),
            DType::BF16,
            {D});

        Weight aw =
            dense_bf16_weight(
                ptr_for(ctrl->a_projection.object),
                HEADS,
                H);

        Weight bw =
            dense_bf16_weight(
                ptr_for(ctrl->b_projection.object),
                HEADS,
                H);

        Weight gdn_q4 =
            rowsplit_weight(
                ptr_for(inp->query_key.object),
                artifact::NumericFormat::Q4G64_F16S,
                QKR,
                H);

        Weight gdn_q5 =
            rowsplit_weight(
                ptr_for(inp->value_z.object),
                artifact::NumericFormat::Q5G64_F16S,
                VZR,
                H);

        Weight out_w =
            rowsplit_weight(
                ptr_for(layer0.gdn.output.object),
                artifact::NumericFormat::Q5G64_F16S,
                H,
                VR);

        Weight gate_w =
            rowsplit_weight(
                ptr_for(layer0.mlp.gate_up.object),
                artifact::NumericFormat::Q4G64_F16S,
                GATE_UP,
                H);

        Weight down_w =
            rowsplit_weight(
                ptr_for(layer0.mlp.down.object),
                artifact::NumericFormat::Q5G64_F16S,
                H,
                MLP);

        auto& gpu0_gdn_storage =
            runtime_storage.gpu0_gdn;

        gpu0_gdn_storage.allocate(
            0,
            H,
            HEADS,
            QH,
            D,
            VH,
            MLP,
            CONV_C,
            SLOTS);

        auto* dh =
            gpu0_gdn_storage.h;

        auto* dg =
            gpu0_gdn_storage.g;

        auto* dbeta =
            gpu0_gdn_storage.beta;

        auto* dq =
            gpu0_gdn_storage.q;

        auto* dk =
            gpu0_gdn_storage.k;

        auto* dv =
            gpu0_gdn_storage.v;

        auto* dz =
            gpu0_gdn_storage.z;

        auto* do_recurrent =
            gpu0_gdn_storage.recurrent_output;

        auto* don =
            gpu0_gdn_storage.normalized_output;

        auto* dh_post =
            gpu0_gdn_storage.h_post;

        auto* dmlp =
            gpu0_gdn_storage.mlp;

        auto* dconv_states =
            gpu0_gdn_storage.conv_states;

        auto* drecurrent_states =
            gpu0_gdn_storage.recurrent_states;

        auto* dvalid =
            gpu0_gdn_storage.valid;

        auto* dinitial =
            gpu0_gdn_storage.initial;

        auto* dsnapshot =
            gpu0_gdn_storage.snapshot;

        void* dworkspace =
            gpu0_gdn_storage.workspace;

        WorkspaceArena ws(
            DeviceSpan{
                dworkspace,
                1<<20
            });

        Tensor x(
            d_hidden,
            DType::BF16,
            {H,1});

        Tensor h(
            dh,
            DType::BF16,
            {H,1});

        Tensor g_t(
            dg,
            DType::FP32,
            {HEADS,1});

        Tensor beta_t(
            dbeta,
            DType::FP32,
            {HEADS,1});

        Tensor conv_states_t(
            dconv_states,
            DType::BF16,
            {CONV_C,3,SLOTS});

        Tensor valid_t(
            dvalid,
            DType::I32,
            {1});

        Tensor initial_t(
            dinitial,
            DType::I32,
            {1});

        Tensor snapshot_t(
            dsnapshot,
            DType::I32,
            {1});

        Tensor q_flat(
            dq,
            DType::BF16,
            {QH*D,1});

        Tensor k_flat(
            dk,
            DType::BF16,
            {QH*D,1});

        Tensor v_flat(
            dv,
            DType::BF16,
            {VH*D,1});

        Tensor z_flat(
            dz,
            DType::BF16,
            {VH*D,1});

        Tensor q =
            q_flat.view({D,QH,1,1});

        Tensor k =
            k_flat.view({D,QH,1,1});

        Tensor v =
            v_flat.view({D,VH,1,1});

        Tensor z =
            z_flat.view({D,VH,1,1});

        Tensor recurrent_states_t(
            drecurrent_states,
            DType::FP32,
            {D,D,VH,SLOTS});

        Tensor o(
            do_recurrent,
            DType::BF16,
            {D,VH,1,1});

        Tensor on(
            don,
            DType::BF16,
            {D,VH,1,1});

        Tensor h_post(
            dh_post,
            DType::BF16,
            {H,1});

        Tensor mlp(
            dmlp,
            DType::BF16,
            {MLP,1});

        starlight::ops::detail::bf16_gdn_norm_gating_dispatch(
            x,
            input_norm_t,
            eps,
            h,
            aw,
            bw,
            A_log_t,
            dt_bias_t,
            ws,
            g_t,
            beta_t,
            stream);

        starlight::ops::detail::q4_q5_gdn_input_conv_snapshot_launch(
            h,
            gdn_q4,
            gdn_q5,
            conv_weight_t,
            conv_states_t,
            valid_t,
            initial_t,
            snapshot_t,
            q_flat,
            k_flat,
            v_flat,
            z_flat,
            stream);

        starlight::ops::gated_delta_net_snapshot(
            q,
            k,
            v,
            g_t,
            beta_t,
            scale,
            true,
            recurrent_states_t,
            valid_t,
            initial_t,
            snapshot_t,
            o,
            stream);

        starlight::ops::gated_rmsnorm(
            o,
            gdn_norm_t,
            z,
            eps,
            on,
            stream);

        Tensor on_flat =
            on.view({VR,1});

        starlight::ops::detail::q5_linear_add_dispatch(
            on_flat,
            out_w,
            x,
            ws,
            stream);

        starlight::ops::rmsnorm(
            x,
            post_norm_t,
            eps,
            true,
            h_post,
            stream);

        starlight::ops::detail::q4_linear_swiglu_dispatch(
            h_post,
            gate_w,
            mlp,
            ws,
            stream);

        starlight::ops::detail::q5_linear_add_dispatch(
            mlp,
            down_w,
            x,
            ws,
            stream);

        hip_check(
            hipStreamSynchronize(stream),
            "real layer0 synchronize");

        std::vector<std::uint16_t> layer0_bits(H);

        hip_check(
            hipMemcpy(
                layer0_bits.data(),
                d_hidden,
                H*2,
                hipMemcpyDeviceToHost),
            "copy real layer0 hidden");

        std::size_t layer0_nonzero = 0;
        std::size_t layer0_nonfinite = 0;
        std::uint64_t layer0_checksum =
            1469598103934665603ULL;

        for (std::uint16_t bits : layer0_bits) {
            if (bits != 0)
                ++layer0_nonzero;

            if ((bits & 0x7f80u) == 0x7f80u)
                ++layer0_nonfinite;

            layer0_checksum ^= bits;
            layer0_checksum *= 1099511628211ULL;
        }

        if (layer0_nonzero == 0 ||
            layer0_nonfinite != 0) {
            std::cerr
                << "FAIL Qwen3.8 REAL layer0"
                << " nonzero=" << layer0_nonzero
                << " nonfinite=" << layer0_nonfinite
                << "\n";
            return 32;
        }

        std::cout
            << "PASS Qwen3.8 REAL layer0 GDN"
            << " token=0"
            << " hidden_nonzero=" << layer0_nonzero
            << " nonfinite=" << layer0_nonfinite
            << " checksum=0x"
            << std::hex << layer0_checksum
            << std::dec
            << "\n";



        for (int real_layer_index = 1;
             real_layer_index <= 2;
             ++real_layer_index) {

            const auto& rl =
                plan.bindings.text_layers.at(
                    static_cast<std::size_t>(real_layer_index));

            if (rl.is_full_attention) {
                std::cerr
                    << "FAIL layer "
                    << real_layer_index
                    << " expected GDN\n";
                return 35;
            }

            const auto* rl_ctrl =
                std::get_if<SplitGdnControlProjectionPlan>(
                    &rl.gdn.control_projection);

            const auto* rl_inp =
                std::get_if<SplitGdnInputProjectionPlan>(
                    &rl.gdn.input_projection);

            if (!rl_ctrl || !rl_inp) {
                std::cerr
                    << "FAIL layer "
                    << real_layer_index
                    << " expected split GDN projections\n";
                return 36;
            }

            Tensor rl_input_norm(
                ptr_for(rl.input_norm),
                DType::BF16,
                {H});

            Tensor rl_post_norm(
                ptr_for(rl.post_attention_norm),
                DType::BF16,
                {H});

            Tensor rl_A_log(
                ptr_for(rl.gdn.a_log),
                DType::FP32,
                {HEADS});

            Tensor rl_dt_bias(
                ptr_for(rl.gdn.dt_bias),
                DType::FP32,
                {HEADS});

            Tensor rl_conv_weight(
                ptr_for(rl.gdn.convolution),
                DType::BF16,
                {CONV_C,4});

            Tensor rl_gdn_norm(
                ptr_for(rl.gdn.norm),
                DType::BF16,
                {D});

            Weight rl_aw =
                dense_bf16_weight(
                    ptr_for(rl_ctrl->a_projection.object),
                    HEADS,
                    H);

            Weight rl_bw =
                dense_bf16_weight(
                    ptr_for(rl_ctrl->b_projection.object),
                    HEADS,
                    H);

            Weight rl_q4 =
                rowsplit_weight(
                    ptr_for(rl_inp->query_key.object),
                    artifact::NumericFormat::Q4G64_F16S,
                    QKR,
                    H);

            Weight rl_q5 =
                rowsplit_weight(
                    ptr_for(rl_inp->value_z.object),
                    artifact::NumericFormat::Q5G64_F16S,
                    VZR,
                    H);

            Weight rl_out =
                rowsplit_weight(
                    ptr_for(rl.gdn.output.object),
                    artifact::NumericFormat::Q5G64_F16S,
                    H,
                    VR);

            Weight rl_gate =
                rowsplit_weight(
                    ptr_for(rl.mlp.gate_up.object),
                    artifact::NumericFormat::Q4G64_F16S,
                    GATE_UP,
                    H);

            Weight rl_down =
                rowsplit_weight(
                    ptr_for(rl.mlp.down.object),
                    artifact::NumericFormat::Q5G64_F16S,
                    H,
                    MLP);

            hip_check(
                hipMemset(
                    dconv_states,
                    0,
                    std::size_t(CONV_C)*3*SLOTS*2),
                "zero real GDN conv state");

            hip_check(
                hipMemset(
                    drecurrent_states,
                    0,
                    std::size_t(D)*D*VH*SLOTS*4),
                "zero real GDN recurrent state");

            starlight::ops::detail::bf16_gdn_norm_gating_dispatch(
                x,
                rl_input_norm,
                eps,
                h,
                rl_aw,
                rl_bw,
                rl_A_log,
                rl_dt_bias,
                ws,
                g_t,
                beta_t,
                stream);

            starlight::ops::detail::q4_q5_gdn_input_conv_snapshot_launch(
                h,
                rl_q4,
                rl_q5,
                rl_conv_weight,
                conv_states_t,
                valid_t,
                initial_t,
                snapshot_t,
                q_flat,
                k_flat,
                v_flat,
                z_flat,
                stream);

            starlight::ops::gated_delta_net_snapshot(
                q,
                k,
                v,
                g_t,
                beta_t,
                scale,
                true,
                recurrent_states_t,
                valid_t,
                initial_t,
                snapshot_t,
                o,
                stream);

            starlight::ops::gated_rmsnorm(
                o,
                rl_gdn_norm,
                z,
                eps,
                on,
                stream);

            Tensor rl_on_flat =
                on.view({VR,1});

            starlight::ops::detail::q5_linear_add_dispatch(
                rl_on_flat,
                rl_out,
                x,
                ws,
                stream);

            starlight::ops::rmsnorm(
                x,
                rl_post_norm,
                eps,
                true,
                h_post,
                stream);

            starlight::ops::detail::q4_linear_swiglu_dispatch(
                h_post,
                rl_gate,
                mlp,
                ws,
                stream);

            starlight::ops::detail::q5_linear_add_dispatch(
                mlp,
                rl_down,
                x,
                ws,
                stream);

            hip_check(
                hipStreamSynchronize(stream),
                "real GDN layer synchronize");

            std::vector<std::uint16_t>
                rl_bits(H);

            hip_check(
                hipMemcpy(
                    rl_bits.data(),
                    d_hidden,
                    H*2,
                    hipMemcpyDeviceToHost),
                "copy sequential GDN hidden");

            std::size_t nz = 0;
            std::size_t nf = 0;

            std::uint64_t sum =
                1469598103934665603ULL;

            for (std::uint16_t bits : rl_bits) {
                if (bits != 0)
                    ++nz;

                if ((bits & 0x7f80u) == 0x7f80u)
                    ++nf;

                sum ^= bits;
                sum *= 1099511628211ULL;
            }

            if (nz == 0 || nf != 0) {
                std::cerr
                    << "FAIL Qwen3.8 REAL layer"
                    << real_layer_index
                    << " GDN"
                    << " nonzero=" << nz
                    << " nonfinite=" << nf
                    << "\n";

                return 37;
            }

            std::cout
                << "PASS Qwen3.8 REAL layer"
                << real_layer_index
                << " GDN"
                << " hidden_nonzero=" << nz
                << " nonfinite=" << nf
                << " checksum=0x"
                << std::hex << sum
                << std::dec
                << "\n";
        }

        const auto& layer3 =
            plan.bindings.text_layers.at(3);

        if (!layer3.is_full_attention) {
            std::cerr
                << "FAIL layer3 expected Full Attention\n";
            return 40;
        }

        const auto* attn_split =
            std::get_if<SplitAttentionProjectionPlan>(
                &layer3.attention.projection);

        if (!attn_split) {
            std::cerr
                << "FAIL layer3 expected split Q4/Q5 projection\n";
            return 41;
        }

        constexpr int AHD  = 256;
        constexpr int AQH  = 24;
        constexpr int AKVH = 4;
        constexpr int AQR  = AHD * AQH;
        constexpr int AKR  = AHD * AKVH;
        constexpr int PAGE = 64;

        Tensor attn_input_norm(
            ptr_for(layer3.input_norm),
            DType::BF16,
            {H});

        Tensor q_norm_weight(
            ptr_for(layer3.attention.query_norm),
            DType::BF16,
            {AHD});

        Tensor k_norm_weight(
            ptr_for(layer3.attention.key_norm),
            DType::BF16,
            {AHD});

        Tensor attn_post_norm(
            ptr_for(layer3.post_attention_norm),
            DType::BF16,
            {H});

        Weight query_key_w =
            rowsplit_weight(
                ptr_for(attn_split->query_key.object),
                artifact::NumericFormat::Q4G64_F16S,
                7168,
                H);

        Weight gate_value_w =
            rowsplit_weight(
                ptr_for(attn_split->gate_value.object),
                artifact::NumericFormat::Q5G64_F16S,
                7168,
                H);

        Weight attn_out_w =
            rowsplit_weight(
                ptr_for(layer3.attention.output.object),
                artifact::NumericFormat::Q5G64_F16S,
                H,
                AQR);

        Weight attn_gate_w =
            rowsplit_weight(
                ptr_for(layer3.mlp.gate_up.object),
                artifact::NumericFormat::Q4G64_F16S,
                GATE_UP,
                H);

        Weight attn_down_w =
            rowsplit_weight(
                ptr_for(layer3.mlp.down.object),
                artifact::NumericFormat::Q5G64_F16S,
                H,
                MLP);

        auto& gpu0_attention_storage =
            runtime_storage.gpu0_attention;

        gpu0_attention_storage.allocate(
            0,
            H,
            AQR,
            AKR,
            MLP,
            AHD,
            PAGE,
            AKVH);

        auto* dah =
            gpu0_attention_storage.h;

        auto* daq =
            gpu0_attention_storage.q;

        auto* dagate =
            gpu0_attention_storage.gate;

        auto* dak =
            gpu0_attention_storage.k;

        auto* dav =
            gpu0_attention_storage.v;

        auto* daqn =
            gpu0_attention_storage.q_normed;

        auto* dakn =
            gpu0_attention_storage.k_normed;

        auto* daa =
            gpu0_attention_storage.attention;

        auto* dahpost =
            gpu0_attention_storage.h_post;

        auto* damlp =
            gpu0_attention_storage.mlp;

        auto* dkpages =
            gpu0_attention_storage.k_page;

        auto* dvpages =
            gpu0_attention_storage.v_page;

        auto* dapos =
            gpu0_attention_storage.position;

        auto* darow =
            gpu0_attention_storage.table_row;

        auto* datable =
            gpu0_attention_storage.block_table;

        Tensor ah(
            dah,
            DType::BF16,
            {H,1});

        starlight::ops::rmsnorm(
            x,
            attn_input_norm,
            eps,
            true,
            ah,
            stream);

        Tensor aq_flat(
            daq,
            DType::BF16,
            {AQR,1});

        Tensor agate_flat(
            dagate,
            DType::BF16,
            {AQR,1});

        Tensor ak_flat(
            dak,
            DType::BF16,
            {AKR,1});

        Tensor av_flat(
            dav,
            DType::BF16,
            {AKR,1});

        starlight::ops::detail::q4_q5_attn_input_dispatch(
            ah,
            query_key_w,
            gate_value_w,
            aq_flat,
            agate_flat,
            ak_flat,
            av_flat,
            stream);

        Tensor aq =
            aq_flat.view({AHD,AQH,1});

        Tensor agate =
            agate_flat.view({AHD,AQH,1});

        Tensor ak =
            ak_flat.view({AHD,AKVH,1});

        Tensor av =
            av_flat.view({AHD,AKVH,1});

        Tensor aqn(
            daqn,
            DType::BF16,
            {AHD,AQH,1});

        Tensor akn(
            dakn,
            DType::BF16,
            {AHD,AKVH,1});

        starlight::ops::rmsnorm(
            aq,
            q_norm_weight,
            eps,
            true,
            aqn,
            stream);

        starlight::ops::rmsnorm(
            ak,
            k_norm_weight,
            eps,
            true,
            akn,
            stream);

        Tensor positions(
            dapos,
            DType::I32,
            {1});

        starlight::ops::rope(
            positions,
            64,
            1.0e7f,
            aqn,
            akn,
            stream);

        PagedKVBatchLayerView cache{};

        cache.k_pages =
            Tensor(
                dkpages,
                DType::BF16,
                {AHD,PAGE,AKVH,1});

        cache.v_pages =
            Tensor(
                dvpages,
                DType::BF16,
                {AHD,PAGE,AKVH,1});

        cache.block_tables =
            Tensor(
                datable,
                DType::I32,
                {1,1});

        cache.head_dim = AHD;
        cache.num_kv_heads = AKVH;
        cache.dtype = DType::BF16;
        cache.quant_group = 0;

        Tensor table_rows(
            darow,
            DType::I32,
            {1});

        Tensor empty{};
        Tensor partial_acc{};
        Tensor partial_m{};
        Tensor partial_l{};

        starlight::ops::GqaExecutionEnvelope aenv{};
        aenv.min_visible_keys = 1;
        aenv.max_visible_keys = 1;

        Tensor attention(
            daa,
            DType::BF16,
            {AHD,AQH,1,1});

        Tensor aqn4 =
            aqn.view({AHD,AQH,1,1});

        Tensor akn4 =
            akn.view({AHD,AKVH,1,1});

        Tensor av4 =
            av.view({AHD,AKVH,1,1});

        starlight::ops::detail::gqa_attention_small_t_launch(
            aqn4,
            akn4,
            av4,
            positions,
            empty,
            table_rows,
            0.0625f,
            cache,
            aenv,
            0,
            1,
            partial_acc,
            partial_m,
            partial_l,
            attention,
            stream);

        starlight::ops::detail::sigmoid_gate_mul_launch(
            agate,
            attention,
            stream);

        Tensor attention_flat =
            attention.view({AQR,1});

        starlight::ops::detail::q5_linear_add_dispatch(
            attention_flat,
            attn_out_w,
            x,
            ws,
            stream);

        Tensor attn_h_post(
            dahpost,
            DType::BF16,
            {H,1});

        starlight::ops::rmsnorm(
            x,
            attn_post_norm,
            eps,
            true,
            attn_h_post,
            stream);

        Tensor attn_mlp(
            damlp,
            DType::BF16,
            {MLP,1});

        starlight::ops::detail::q4_linear_swiglu_dispatch(
            attn_h_post,
            attn_gate_w,
            attn_mlp,
            ws,
            stream);

        starlight::ops::detail::q5_linear_add_dispatch(
            attn_mlp,
            attn_down_w,
            x,
            ws,
            stream);

        hip_check(
            hipStreamSynchronize(stream),
            "real layer3 attention synchronize");

        std::vector<std::uint16_t>
            layer3_bits(H);

        hip_check(
            hipMemcpy(
                layer3_bits.data(),
                d_hidden,
                H*2,
                hipMemcpyDeviceToHost),
            "copy real layer3 hidden");

        std::size_t layer3_nonzero = 0;
        std::size_t layer3_nonfinite = 0;

        std::uint64_t layer3_checksum =
            1469598103934665603ULL;

        for (std::uint16_t bits : layer3_bits) {
            if (bits != 0)
                ++layer3_nonzero;

            if ((bits & 0x7f80u) == 0x7f80u)
                ++layer3_nonfinite;

            layer3_checksum ^= bits;
            layer3_checksum *= 1099511628211ULL;
        }

        std::vector<std::uint16_t>
            cached_k(AKR);

        std::vector<std::uint16_t>
            cached_v(AKR);

        const std::size_t page_plane_bytes =
            std::size_t(AHD) *
            PAGE *
            AKVH *
            sizeof(std::uint16_t);

        std::vector<std::uint16_t>
            whole_k(page_plane_bytes/2);

        std::vector<std::uint16_t>
            whole_v(page_plane_bytes/2);

        hip_check(
            hipMemcpy(
                whole_k.data(),
                dkpages,
                page_plane_bytes,
                hipMemcpyDeviceToHost),
            "copy K cache");

        hip_check(
            hipMemcpy(
                whole_v.data(),
                dvpages,
                page_plane_bytes,
                hipMemcpyDeviceToHost),
            "copy V cache");

        std::size_t cache_nonzero = 0;

        for (auto b : whole_k)
            if (b != 0) ++cache_nonzero;

        for (auto b : whole_v)
            if (b != 0) ++cache_nonzero;

        if (layer3_nonzero == 0 ||
            layer3_nonfinite != 0 ||
            cache_nonzero == 0) {

            std::cerr
                << "FAIL Qwen3.8 REAL layer3 Full Attention"
                << " nonzero=" << layer3_nonzero
                << " nonfinite=" << layer3_nonfinite
                << " cache_nonzero=" << cache_nonzero
                << "\n";

            return 42;
        }

        std::cout
            << "PASS Qwen3.8 REAL layer3 Full Attention"
            << " input=layer2_hidden"
            << " hidden_nonzero=" << layer3_nonzero
            << " nonfinite=" << layer3_nonfinite
            << " cache_nonzero=" << cache_nonzero
            << " checksum=0x"
            << std::hex << layer3_checksum
            << std::dec
            << "\n";


        auto validate_hidden =
            [&](int layer_index, const char* kind) {

                hip_check(
                    hipStreamSynchronize(stream),
                    "GPU0 layer synchronize");

                std::vector<std::uint16_t> bits(H);

                hip_check(
                    hipMemcpy(
                        bits.data(),
                        d_hidden,
                        H*2,
                        hipMemcpyDeviceToHost),
                    "copy GPU0 layer hidden");

                std::size_t nz = 0;
                std::size_t nf = 0;

                std::uint64_t checksum =
                    1469598103934665603ULL;

                for (std::uint16_t b : bits) {
                    if (b != 0)
                        ++nz;

                    if ((b & 0x7f80u) == 0x7f80u)
                        ++nf;

                    checksum ^= b;
                    checksum *= 1099511628211ULL;
                }

                if (nz == 0 || nf != 0) {
                    std::cerr
                        << "FAIL Qwen3.8 REAL layer"
                        << layer_index
                        << " "
                        << kind
                        << " nonzero="
                        << nz
                        << " nonfinite="
                        << nf
                        << "\n";

                    throw std::runtime_error(
                        "GPU0 sequential layer validation failed");
                }

                std::cout
                    << "PASS Qwen3.8 REAL layer"
                    << layer_index
                    << " "
                    << kind
                    << " hidden_nonzero="
                    << nz
                    << " nonfinite="
                    << nf
                    << " checksum=0x"
                    << std::hex
                    << checksum
                    << std::dec
                    << "\n";

                return checksum;
            };

        starlight::backend::hip::qwen::
            QwenHipTransformerRuntimeView
                transformer_runtime{
                    .geometry = {
                        .gdn = {
                            .hidden = H,
                            .heads = HEADS,
                            .conv_channels = CONV_C,
                            .state_dim = D,
                            .value_heads = VH,
                            .slots = SLOTS,
                            .query_key_rows = QKR,
                            .value_z_rows = VZR,
                            .value_rows = VR,
                            .gate_up_rows = GATE_UP,
                            .mlp_rows = MLP
                        },

                        .attention = {
                            .hidden = H,
                            .head_dim = AHD,
                            .query_heads = AQH,
                            .kv_heads = AKVH,
                            .page_size = PAGE,
                            .kv_pages =
                                static_cast<std::int32_t>(
                                    starlight::backend::hip::qwen::
                                        QwenHipPersistentStateStorage::
                                            kv_pages),
                            .projection_rows = 7168,
                            .attention_rows = AQR,
                            .gate_up_rows = GATE_UP,
                            .mlp_rows = MLP,
                            .rotary_dim = 64,
                            .rope_theta = 1.0e7f,
                            .attention_scale = 0.0625f
                        }
                    }
                };

        transformer_runtime.bind_gpu0(
            starlight::backend::hip::qwen::
                QwenHipTransformerScratchView{
                    .gdn = {
                        .x = &x,
                        .h = &h,
                        .g = &g_t,
                        .beta = &beta_t,

                        .valid = &valid_t,
                        .initial = &initial_t,
                        .snapshot = &snapshot_t,

                        .q_flat = &q_flat,
                        .k_flat = &k_flat,
                        .v_flat = &v_flat,
                        .z_flat = &z_flat,

                        .q = &q,
                        .k = &k,
                        .v = &v,
                        .z = &z,

                        .recurrent_output = &o,
                        .normalized_output = &on,

                        .h_post = &h_post,
                        .mlp = &mlp,

                        .workspace = &ws,

                        .rms_epsilon = eps,
                        .recurrent_scale = scale,
                        .stream = stream
                    },

                    .attention = {
                        .x = &x,
                        .h = &ah,

                        .q_flat = &aq_flat,
                        .gate_flat = &agate_flat,
                        .k_flat = &ak_flat,
                        .v_flat = &av_flat,

                        .q = &aq,
                        .gate = &agate,
                        .k = &ak,
                        .v = &av,

                        .q_normed = &aqn,
                        .k_normed = &akn,

                        .q4d = &aqn4,
                        .k4d = &akn4,
                        .v4d = &av4,

                        .positions = &positions,
                        .table_rows = &table_rows,

                        .empty = &empty,
                        .partial_acc = &partial_acc,
                        .partial_m = &partial_m,
                        .partial_l = &partial_l,

                        .gqa_env = &aenv,
                        .attention = &attention,

                        .h_post = &attn_h_post,
                        .mlp = &attn_mlp,

                        .workspace = &ws,
                        .rms_epsilon = eps,
                        .stream = stream
                    }
                });

        auto& gpu0_transformer =
            transformer_runtime.gpu0;

        auto run_real_gdn =
            [&](int layer_index) {

                const auto& rl =
                    plan.bindings.text_layers.at(
                        static_cast<std::size_t>(
                            layer_index));

                const auto state =
                    starlight::backend::hip::qwen::
                        make_persistent_layer_view(
                            persistent_state.at(
                                static_cast<std::size_t>(
                                    layer_index)));

                starlight::backend::hip::qwen::
                    execute_transformer_layer(
                        rl,
                        state,
                        gpu0_transformer,
                        ptr_for,
                        dense_bf16_weight,
                        rowsplit_weight);

                return validate_hidden(
                    layer_index,
                    "GDN");
            };

        auto run_real_attention =
            [&](int layer_index) {

                const auto& rl =
                    plan.bindings.text_layers.at(
                        static_cast<std::size_t>(
                            layer_index));

                const auto state =
                    starlight::backend::hip::qwen::
                        make_persistent_layer_view(
                            persistent_state.at(
                                static_cast<std::size_t>(
                                    layer_index)));

                starlight::backend::hip::qwen::
                    execute_transformer_layer(
                        rl,
                        state,
                        gpu0_transformer,
                        ptr_for,
                        dense_bf16_weight,
                        rowsplit_weight);

                return validate_hidden(
                    layer_index,
                    "FullAttention");
            };

        std::uint64_t gpu0_boundary_checksum = 0;

        for (int layer_index = 4;
             layer_index < 32;
             ++layer_index) {

            const auto& rl =
                plan.bindings.text_layers.at(
                    static_cast<std::size_t>(
                        layer_index));

            if (rl.is_full_attention) {
                gpu0_boundary_checksum =
                    run_real_attention(
                        layer_index);
            } else {
                gpu0_boundary_checksum =
                    run_real_gdn(
                        layer_index);
            }
        }

        std::cout
            << "PASS Qwen3.8 GPU0 REAL forward"
            << " layers=0..31"
            << " boundary_bytes=" << H*2
            << " boundary_checksum=0x"
            << std::hex
            << gpu0_boundary_checksum
            << std::dec
            << "\n";


        constexpr std::size_t boundary_bytes =
            std::size_t(H) * sizeof(std::uint16_t);

        void* boundary_host = nullptr;
        std::uint16_t* d_hidden_gpu1 = nullptr;

        hip_check(
            hipHostMalloc(
                &boundary_host,
                boundary_bytes,
                hipHostMallocDefault),
            "allocate pinned split boundary");

        hip_check(
            hipSetDevice(0),
            "select GPU0 for boundary D2H");

        hip_check(
            hipMemcpy(
                boundary_host,
                d_hidden,
                boundary_bytes,
                hipMemcpyDeviceToHost),
            "GPU0 -> pinned boundary");

        auto* boundary_bits =
            static_cast<std::uint16_t*>(boundary_host);

        std::uint64_t host_boundary_checksum =
            1469598103934665603ULL;

        std::size_t host_boundary_nonzero = 0;
        std::size_t host_boundary_nonfinite = 0;

        for (int i = 0; i < H; ++i) {
            const std::uint16_t bits =
                boundary_bits[i];

            if (bits != 0)
                ++host_boundary_nonzero;

            if ((bits & 0x7f80u) == 0x7f80u)
                ++host_boundary_nonfinite;

            host_boundary_checksum ^= bits;
            host_boundary_checksum *=
                1099511628211ULL;
        }

        if (host_boundary_checksum !=
                gpu0_boundary_checksum ||
            host_boundary_nonzero != H ||
            host_boundary_nonfinite != 0) {

            std::cerr
                << "FAIL Qwen3.8 split boundary host"
                << " gpu0=0x"
                << std::hex
                << gpu0_boundary_checksum
                << " host=0x"
                << host_boundary_checksum
                << std::dec
                << " nonzero="
                << host_boundary_nonzero
                << " nonfinite="
                << host_boundary_nonfinite
                << "\n";

            return 50;
        }

        hip_check(
            hipSetDevice(1),
            "select GPU1 for boundary H2D");

        hip_check(
            hipMalloc(
                reinterpret_cast<void**>(
                    &d_hidden_gpu1),
                boundary_bytes),
            "allocate GPU1 hidden boundary");

        hip_check(
            hipMemcpy(
                d_hidden_gpu1,
                boundary_host,
                boundary_bytes,
                hipMemcpyHostToDevice),
            "pinned boundary -> GPU1");

        std::vector<std::uint16_t>
            gpu1_boundary_bits(H);

        hip_check(
            hipMemcpy(
                gpu1_boundary_bits.data(),
                d_hidden_gpu1,
                boundary_bytes,
                hipMemcpyDeviceToHost),
            "verify GPU1 boundary");

        std::uint64_t gpu1_boundary_checksum =
            1469598103934665603ULL;

        std::size_t gpu1_boundary_nonzero = 0;
        std::size_t gpu1_boundary_nonfinite = 0;

        for (std::uint16_t bits :
             gpu1_boundary_bits) {

            if (bits != 0)
                ++gpu1_boundary_nonzero;

            if ((bits & 0x7f80u) == 0x7f80u)
                ++gpu1_boundary_nonfinite;

            gpu1_boundary_checksum ^= bits;
            gpu1_boundary_checksum *=
                1099511628211ULL;
        }

        if (gpu1_boundary_checksum !=
                gpu0_boundary_checksum ||
            gpu1_boundary_nonzero != H ||
            gpu1_boundary_nonfinite != 0) {

            std::cerr
                << "FAIL Qwen3.8 split boundary GPU1"
                << " source=0x"
                << std::hex
                << gpu0_boundary_checksum
                << " gpu1=0x"
                << gpu1_boundary_checksum
                << std::dec
                << " nonzero="
                << gpu1_boundary_nonzero
                << " nonfinite="
                << gpu1_boundary_nonfinite
                << "\n";

            return 51;
        }

        std::cout
            << "PASS Qwen3.8 REAL split boundary"
            << " GPU0->host_pinned->GPU1"
            << " bytes=" << boundary_bytes
            << " nonzero="
            << gpu1_boundary_nonzero
            << " nonfinite="
            << gpu1_boundary_nonfinite
            << " checksum=0x"
            << std::hex
            << gpu1_boundary_checksum
            << std::dec
            << "\n";

        hipStream_t stream1 = nullptr;

        hip_check(
            hipStreamCreate(&stream1),
            "create GPU1 stream");

        const auto& layer32 =
            plan.bindings.text_layers.at(32);

        if (layer32.is_full_attention) {
            std::cerr << "FAIL layer32 expected GDN\n";
            return 60;
        }

        const auto* l32_ctrl =
            std::get_if<SplitGdnControlProjectionPlan>(
                &layer32.gdn.control_projection);

        const auto* l32_inp =
            std::get_if<SplitGdnInputProjectionPlan>(
                &layer32.gdn.input_projection);

        if (!l32_ctrl || !l32_inp) {
            std::cerr
                << "FAIL layer32 expected split GDN projections\n";
            return 61;
        }

        auto& gpu1_gdn_storage =
            runtime_storage.gpu1_gdn;

        gpu1_gdn_storage.allocate(
            1,
            H,
            HEADS,
            QH,
            D,
            VH,
            MLP,
            CONV_C,
            SLOTS);

        auto* g1_h =
            gpu1_gdn_storage.h;

        auto* g1_g =
            gpu1_gdn_storage.g;

        auto* g1_beta =
            gpu1_gdn_storage.beta;

        auto* g1_q =
            gpu1_gdn_storage.q;

        auto* g1_k =
            gpu1_gdn_storage.k;

        auto* g1_v =
            gpu1_gdn_storage.v;

        auto* g1_z =
            gpu1_gdn_storage.z;

        auto* g1_o =
            gpu1_gdn_storage.recurrent_output;

        auto* g1_on =
            gpu1_gdn_storage.normalized_output;

        auto* g1_hpost =
            gpu1_gdn_storage.h_post;

        auto* g1_mlp =
            gpu1_gdn_storage.mlp;

        auto* g1_conv_states =
            gpu1_gdn_storage.conv_states;

        auto* g1_recurrent_states =
            gpu1_gdn_storage.recurrent_states;

        auto* g1_valid =
            gpu1_gdn_storage.valid;

        auto* g1_initial =
            gpu1_gdn_storage.initial;

        auto* g1_snapshot =
            gpu1_gdn_storage.snapshot;

        void* g1_workspace =
            gpu1_gdn_storage.workspace;



        WorkspaceArena g1_ws(
            DeviceSpan{
                g1_workspace,
                1<<20
            });

        Tensor l32_input_norm(
            ptr_for(layer32.input_norm),
            DType::BF16,
            {H});

        Tensor l32_post_norm(
            ptr_for(layer32.post_attention_norm),
            DType::BF16,
            {H});

        Tensor l32_A_log(
            ptr_for(layer32.gdn.a_log),
            DType::FP32,
            {HEADS});

        Tensor l32_dt_bias(
            ptr_for(layer32.gdn.dt_bias),
            DType::FP32,
            {HEADS});

        Tensor l32_conv_weight(
            ptr_for(layer32.gdn.convolution),
            DType::BF16,
            {CONV_C,4});

        Tensor l32_norm(
            ptr_for(layer32.gdn.norm),
            DType::BF16,
            {D});

        Weight l32_aw =
            dense_bf16_weight(
                ptr_for(l32_ctrl->a_projection.object),
                HEADS,
                H);

        Weight l32_bw =
            dense_bf16_weight(
                ptr_for(l32_ctrl->b_projection.object),
                HEADS,
                H);

        Weight l32_q4 =
            rowsplit_weight(
                ptr_for(l32_inp->query_key.object),
                artifact::NumericFormat::Q4G64_F16S,
                QKR,
                H);

        Weight l32_q5 =
            rowsplit_weight(
                ptr_for(l32_inp->value_z.object),
                artifact::NumericFormat::Q5G64_F16S,
                VZR,
                H);

        Weight l32_out =
            rowsplit_weight(
                ptr_for(layer32.gdn.output.object),
                artifact::NumericFormat::Q5G64_F16S,
                H,
                VR);

        Weight l32_gate =
            rowsplit_weight(
                ptr_for(layer32.mlp.gate_up.object),
                artifact::NumericFormat::Q4G64_F16S,
                GATE_UP,
                H);

        Weight l32_down =
            rowsplit_weight(
                ptr_for(layer32.mlp.down.object),
                artifact::NumericFormat::Q5G64_F16S,
                H,
                MLP);

        Tensor x1(
            d_hidden_gpu1,
            DType::BF16,
            {H,1});

        Tensor h1(g1_h,DType::BF16,{H,1});
        Tensor g1_t(g1_g,DType::FP32,{HEADS,1});
        Tensor beta1_t(g1_beta,DType::FP32,{HEADS,1});

        Tensor q1_flat(g1_q,DType::BF16,{QH*D,1});
        Tensor k1_flat(g1_k,DType::BF16,{QH*D,1});
        Tensor v1_flat(g1_v,DType::BF16,{VH*D,1});
        Tensor z1_flat(g1_z,DType::BF16,{VH*D,1});

        Tensor q1=q1_flat.view({D,QH,1,1});
        Tensor k1=k1_flat.view({D,QH,1,1});
        Tensor v1=v1_flat.view({D,VH,1,1});
        Tensor z1=z1_flat.view({D,VH,1,1});

        Tensor conv1_states(
            g1_conv_states,
            DType::BF16,
            {CONV_C,3,SLOTS});

        Tensor recurrent1_states(
            g1_recurrent_states,
            DType::FP32,
            {D,D,VH,SLOTS});

        Tensor valid1(g1_valid,DType::I32,{1});
        Tensor initial1(g1_initial,DType::I32,{1});
        Tensor snapshot1(g1_snapshot,DType::I32,{1});

        Tensor o1(
            g1_o,
            DType::BF16,
            {D,VH,1,1});

        Tensor on1(
            g1_on,
            DType::BF16,
            {D,VH,1,1});

        Tensor hpost1(
            g1_hpost,
            DType::BF16,
            {H,1});

        Tensor mlp1(
            g1_mlp,
            DType::BF16,
            {MLP,1});

        starlight::ops::detail::bf16_gdn_norm_gating_dispatch(
            x1,
            l32_input_norm,
            eps,
            h1,
            l32_aw,
            l32_bw,
            l32_A_log,
            l32_dt_bias,
            g1_ws,
            g1_t,
            beta1_t,
            stream1);

        starlight::ops::detail::q4_q5_gdn_input_conv_snapshot_launch(
            h1,
            l32_q4,
            l32_q5,
            l32_conv_weight,
            conv1_states,
            valid1,
            initial1,
            snapshot1,
            q1_flat,
            k1_flat,
            v1_flat,
            z1_flat,
            stream1);

        starlight::ops::gated_delta_net_snapshot(
            q1,
            k1,
            v1,
            g1_t,
            beta1_t,
            scale,
            true,
            recurrent1_states,
            valid1,
            initial1,
            snapshot1,
            o1,
            stream1);

        starlight::ops::gated_rmsnorm(
            o1,
            l32_norm,
            z1,
            eps,
            on1,
            stream1);

        Tensor on1_flat =
            on1.view({VR,1});

        starlight::ops::detail::q5_linear_add_dispatch(
            on1_flat,
            l32_out,
            x1,
            g1_ws,
            stream1);

        starlight::ops::rmsnorm(
            x1,
            l32_post_norm,
            eps,
            true,
            hpost1,
            stream1);

        starlight::ops::detail::q4_linear_swiglu_dispatch(
            hpost1,
            l32_gate,
            mlp1,
            g1_ws,
            stream1);

        starlight::ops::detail::q5_linear_add_dispatch(
            mlp1,
            l32_down,
            x1,
            g1_ws,
            stream1);

        hip_check(
            hipStreamSynchronize(stream1),
            "GPU1 layer32 synchronize");

        std::vector<std::uint16_t>
            layer32_bits(H);

        hip_check(
            hipMemcpy(
                layer32_bits.data(),
                d_hidden_gpu1,
                H*2,
                hipMemcpyDeviceToHost),
            "copy layer32 hidden");

        std::size_t layer32_nonzero = 0;
        std::size_t layer32_nonfinite = 0;

        std::uint64_t layer32_checksum =
            1469598103934665603ULL;

        for (std::uint16_t bits : layer32_bits) {
            if (bits != 0)
                ++layer32_nonzero;

            if ((bits & 0x7f80u) == 0x7f80u)
                ++layer32_nonfinite;

            layer32_checksum ^= bits;
            layer32_checksum *=
                1099511628211ULL;
        }

        if (layer32_nonzero != H ||
            layer32_nonfinite != 0 ||
            layer32_checksum == gpu1_boundary_checksum) {

            std::cerr
                << "FAIL Qwen3.8 REAL GPU1 layer32"
                << " nonzero=" << layer32_nonzero
                << " nonfinite=" << layer32_nonfinite
                << " checksum=0x"
                << std::hex << layer32_checksum
                << std::dec
                << "\n";

            return 62;
        }

        std::cout
            << "PASS Qwen3.8 REAL GPU1 layer32 GDN"
            << " input_checksum=0x"
            << std::hex
            << gpu1_boundary_checksum
            << " output_checksum=0x"
            << layer32_checksum
            << std::dec
            << " hidden_nonzero="
            << layer32_nonzero
            << " nonfinite="
            << layer32_nonfinite
            << "\n";


        auto validate_gpu1_hidden =
            [&](int layer_index, const char* kind) {

                hip_check(
                    hipStreamSynchronize(stream1),
                    "GPU1 sequential layer synchronize");

                std::vector<std::uint16_t> bits(H);

                hip_check(
                    hipMemcpy(
                        bits.data(),
                        d_hidden_gpu1,
                        H*2,
                        hipMemcpyDeviceToHost),
                    "copy GPU1 sequential hidden");

                const HiddenDigest d =
                    digest_bf16(bits.data(), bits.size());

                if (d.nonzero != H || d.nonfinite != 0) {
                    std::cerr
                        << "FAIL Qwen3.8 REAL GPU1 layer"
                        << layer_index
                        << " " << kind
                        << " nonzero=" << d.nonzero
                        << " nonfinite=" << d.nonfinite
                        << "\n";

                    throw std::runtime_error(
                        "GPU1 sequential layer validation failed");
                }

                std::cout
                    << "PASS Qwen3.8 REAL GPU1 layer"
                    << layer_index
                    << " " << kind
                    << " hidden_nonzero=" << d.nonzero
                    << " nonfinite=" << d.nonfinite
                    << " checksum=0x"
                    << std::hex << d.checksum
                    << std::dec
                    << "\n";

                return d.checksum;
            };

        auto& gpu1_attention_storage =
            runtime_storage.gpu1_attention;

        gpu1_attention_storage.allocate(
            1,
            H,
            AQR,
            AKR,
            MLP,
            AHD,
            PAGE,
            AKVH);

        auto* g1_ah =
            gpu1_attention_storage.h;

        auto* g1_aq =
            gpu1_attention_storage.q;

        auto* g1_agate =
            gpu1_attention_storage.gate;

        auto* g1_ak =
            gpu1_attention_storage.k;

        auto* g1_av =
            gpu1_attention_storage.v;

        auto* g1_aqn =
            gpu1_attention_storage.q_normed;

        auto* g1_akn =
            gpu1_attention_storage.k_normed;

        auto* g1_attention =
            gpu1_attention_storage.attention;

        auto* g1_attn_hpost =
            gpu1_attention_storage.h_post;

        auto* g1_attn_mlp =
            gpu1_attention_storage.mlp;

        auto* g1_kpages =
            gpu1_attention_storage.k_page;

        auto* g1_vpages =
            gpu1_attention_storage.v_page;

        auto* g1_position =
            gpu1_attention_storage.position;

        auto* g1_table_row =
            gpu1_attention_storage.table_row;

        auto* g1_block_table =
            gpu1_attention_storage.block_table;

        Tensor g1_ah_t(
            g1_ah,DType::BF16,{H,1});

        Tensor g1_aq_flat(
            g1_aq,DType::BF16,{AQR,1});

        Tensor g1_agate_flat(
            g1_agate,DType::BF16,{AQR,1});

        Tensor g1_ak_flat(
            g1_ak,DType::BF16,{AKR,1});

        Tensor g1_av_flat(
            g1_av,DType::BF16,{AKR,1});

        Tensor g1_aq_t =
            g1_aq_flat.view({AHD,AQH,1});

        Tensor g1_agate_t =
            g1_agate_flat.view({AHD,AQH,1});

        Tensor g1_ak_t =
            g1_ak_flat.view({AHD,AKVH,1});

        Tensor g1_av_t =
            g1_av_flat.view({AHD,AKVH,1});

        Tensor g1_aqn_t(
            g1_aqn,DType::BF16,{AHD,AQH,1});

        Tensor g1_akn_t(
            g1_akn,DType::BF16,{AHD,AKVH,1});

        Tensor g1_attention_t(
            g1_attention,
            DType::BF16,
            {AHD,AQH,1,1});

        Tensor g1_attn_hpost_t(
            g1_attn_hpost,
            DType::BF16,
            {H,1});

        Tensor g1_attn_mlp_t(
            g1_attn_mlp,
            DType::BF16,
            {MLP,1});

        Tensor g1_positions(
            g1_position,
            DType::I32,
            {1});

        Tensor g1_rows(
            g1_table_row,
            DType::I32,
            {1});

        PagedKVBatchLayerView g1_cache{};

        g1_cache.k_pages =
            Tensor(
                g1_kpages,
                DType::BF16,
                {AHD,PAGE,AKVH,1});

        g1_cache.v_pages =
            Tensor(
                g1_vpages,
                DType::BF16,
                {AHD,PAGE,AKVH,1});

        g1_cache.block_tables =
            Tensor(
                g1_block_table,
                DType::I32,
                {1,1});

        g1_cache.head_dim = AHD;
        g1_cache.num_kv_heads = AKVH;
        g1_cache.dtype = DType::BF16;
        g1_cache.quant_group = 0;

        Tensor g1_empty{};
        Tensor g1_partial_acc{};
        Tensor g1_partial_m{};
        Tensor g1_partial_l{};

        starlight::ops::GqaExecutionEnvelope g1_env{};
        g1_env.min_visible_keys = 1;
        g1_env.max_visible_keys = 1;

        Tensor g1_aqn4 =
            g1_aqn_t.view(
                {AHD,AQH,1,1});

        Tensor g1_akn4 =
            g1_akn_t.view(
                {AHD,AKVH,1,1});

        Tensor g1_av4 =
            g1_av_t.view(
                {AHD,AKVH,1,1});

        transformer_runtime.bind_gpu1(
            starlight::backend::hip::qwen::
                QwenHipTransformerScratchView{
                    .gdn = {
                        .x = &x1,
                        .h = &h1,
                        .g = &g1_t,
                        .beta = &beta1_t,

                        .valid = &valid1,
                        .initial = &initial1,
                        .snapshot = &snapshot1,

                        .q_flat = &q1_flat,
                        .k_flat = &k1_flat,
                        .v_flat = &v1_flat,
                        .z_flat = &z1_flat,

                        .q = &q1,
                        .k = &k1,
                        .v = &v1,
                        .z = &z1,

                        .recurrent_output = &o1,
                        .normalized_output = &on1,

                        .h_post = &hpost1,
                        .mlp = &mlp1,

                        .workspace = &g1_ws,

                        .rms_epsilon = eps,
                        .recurrent_scale = scale,
                        .stream = stream1
                    },

                    .attention = {
                        .x = &x1,
                        .h = &g1_ah_t,

                        .q_flat = &g1_aq_flat,
                        .gate_flat = &g1_agate_flat,
                        .k_flat = &g1_ak_flat,
                        .v_flat = &g1_av_flat,

                        .q = &g1_aq_t,
                        .gate = &g1_agate_t,
                        .k = &g1_ak_t,
                        .v = &g1_av_t,

                        .q_normed = &g1_aqn_t,
                        .k_normed = &g1_akn_t,

                        .q4d = &g1_aqn4,
                        .k4d = &g1_akn4,
                        .v4d = &g1_av4,

                        .positions = &g1_positions,
                        .table_rows = &g1_rows,

                        .empty = &g1_empty,
                        .partial_acc = &g1_partial_acc,
                        .partial_m = &g1_partial_m,
                        .partial_l = &g1_partial_l,

                        .gqa_env = &g1_env,
                        .attention = &g1_attention_t,

                        .h_post = &g1_attn_hpost_t,
                        .mlp = &g1_attn_mlp_t,

                        .workspace = &g1_ws,
                        .rms_epsilon = eps,
                        .stream = stream1
                    }
                });

        auto& gpu1_transformer =
            transformer_runtime.gpu1;

        auto run_gpu1_gdn =
            [&](int layer_index) {

                const auto& rl =
                    plan.bindings.text_layers.at(
                        static_cast<std::size_t>(
                            layer_index));

                const auto state =
                    starlight::backend::hip::qwen::
                        make_persistent_layer_view(
                            persistent_state.at(
                                static_cast<std::size_t>(
                                    layer_index)));

                starlight::backend::hip::qwen::
                    execute_transformer_layer(
                        rl,
                        state,
                        gpu1_transformer,
                        ptr_for,
                        dense_bf16_weight,
                        rowsplit_weight);

                return validate_gpu1_hidden(
                    layer_index,
                    "GDN");
            };

        auto run_gpu1_attention =
            [&](int layer_index) {

                const auto& rl =
                    plan.bindings.text_layers.at(
                        static_cast<std::size_t>(
                            layer_index));

                const auto state =
                    starlight::backend::hip::qwen::
                        make_persistent_layer_view(
                            persistent_state.at(
                                static_cast<std::size_t>(
                                    layer_index)));

                starlight::backend::hip::qwen::
                    execute_transformer_layer(
                        rl,
                        state,
                        gpu1_transformer,
                        ptr_for,
                        dense_bf16_weight,
                        rowsplit_weight);

                return validate_gpu1_hidden(
                    layer_index,
                    "FullAttention");
            };


        constexpr int VOCAB = 248320;

        auto& finalize_storage =
            runtime_storage.finalize;

        finalize_storage.allocate(
            1,
            H,
            VOCAB);

        auto* g1_final_hidden =
            finalize_storage.final_hidden;

        auto* g1_logits =
            finalize_storage.logits;

        starlight::backend::hip::qwen38::DecodeRuntime
            decode_runtime{};

        decode_runtime.gpu0_stream =
            reinterpret_cast<void*>(stream);

        decode_runtime.gpu1_stream =
            reinterpret_cast<void*>(stream1);

        decode_runtime.token_id =
            d_id;

        decode_runtime.gpu0_hidden =
            d_hidden;

        decode_runtime.gpu1_hidden =
            d_hidden_gpu1;

        decode_runtime.boundary_host =
            boundary_host;

        decode_runtime.boundary_bytes =
            boundary_bytes;

        decode_runtime.final_hidden =
            g1_final_hidden;

        decode_runtime.logits =
            g1_logits;

        decode_runtime.vocab =
            VOCAB;

        decode_runtime.hidden =
            H;

        Tensor final_norm_weight(
            ptr_for(plan.bindings.final_norm),
            DType::BF16,
            {H});

        Tensor final_hidden(
            g1_final_hidden,
            DType::BF16,
            {H,1});

        starlight::ops::rmsnorm(
            x1,
            final_norm_weight,
            eps,
            true,
            final_hidden,
            stream1);

        Weight lm_head =
            rowsplit_weight(
                ptr_for(plan.bindings.output_head.object),
                artifact::NumericFormat::W8G32_F16S,
                VOCAB,
                H);

        Tensor logits(
            g1_logits,
            DType::BF16,
            {VOCAB,1});

        starlight::ops::detail::w8_dispatch(
            final_hidden,
            lm_head,
            logits,
            starlight::ops::LinearPolicy::A16Only,
            stream1);

        hip_check(
            hipStreamSynchronize(stream1),
            "GPU1 final norm + lm_head synchronize");

        std::vector<std::uint16_t>
            final_hidden_bits(H);

        hip_check(
            hipMemcpy(
                final_hidden_bits.data(),
                g1_final_hidden,
                std::size_t(H)*2,
                hipMemcpyDeviceToHost),
            "copy final normalized hidden");

        std::size_t final_hidden_nonzero = 0;
        std::size_t final_hidden_nonfinite = 0;

        std::uint64_t final_hidden_checksum =
            1469598103934665603ULL;

        for (std::uint16_t bits :
             final_hidden_bits) {

            if (bits != 0)
                ++final_hidden_nonzero;

            if ((bits & 0x7f80u) == 0x7f80u)
                ++final_hidden_nonfinite;

            final_hidden_checksum ^= bits;
            final_hidden_checksum *=
                1099511628211ULL;
        }

        if (final_hidden_nonzero != H ||
            final_hidden_nonfinite != 0) {

            std::cerr
                << "FAIL Qwen3.8 final RMSNorm"
                << " nonzero=" << final_hidden_nonzero
                << " nonfinite=" << final_hidden_nonfinite
                << "\n";

            return 70;
        }

        std::vector<std::uint16_t>
            host_logits(VOCAB);

        hip_check(
            hipMemcpy(
                host_logits.data(),
                g1_logits,
                std::size_t(VOCAB)*2,
                hipMemcpyDeviceToHost),
            "copy real lm_head logits");

        auto bf16_host_to_float =
            [](std::uint16_t bits) -> float {
                std::uint32_t u =
                    static_cast<std::uint32_t>(bits) << 16;

                float f;
                __builtin_memcpy(&f, &u, sizeof(f));
                return f;
            };

        std::size_t logits_nonfinite = 0;

        std::uint64_t logits_checksum =
            1469598103934665603ULL;

        int argmax_token = -1;
        float argmax_logit =
            -std::numeric_limits<float>::infinity();

        int second_token = -1;
        float second_logit =
            -std::numeric_limits<float>::infinity();

        for (int token = 0;
             token < VOCAB;
             ++token) {

            const std::uint16_t bits =
                host_logits[
                    static_cast<std::size_t>(token)];

            logits_checksum ^= bits;
            logits_checksum *=
                1099511628211ULL;

            const float value =
                bf16_host_to_float(bits);

            if (!std::isfinite(value)) {
                ++logits_nonfinite;
                continue;
            }

            if (value > argmax_logit) {
                second_logit = argmax_logit;
                second_token = argmax_token;

                argmax_logit = value;
                argmax_token = token;
            }
            else if (value > second_logit) {
                second_logit = value;
                second_token = token;
            }
        }

        if (logits_nonfinite != 0 ||
            argmax_token < 0) {

            std::cerr
                << "FAIL Qwen3.8 REAL lm_head"
                << " nonfinite="
                << logits_nonfinite
                << " argmax="
                << argmax_token
                << "\n";

            return 71;
        }

        std::cout
            << "PASS Qwen3.8 REAL final RMSNorm"
            << " hidden_nonzero="
            << final_hidden_nonzero
            << " nonfinite="
            << final_hidden_nonfinite
            << " checksum=0x"
            << std::hex
            << final_hidden_checksum
            << std::dec
            << "\n";

        std::cout
            << "PASS Qwen3.8 REAL lm_head"
            << " vocab=" << VOCAB
            << " nonfinite="
            << logits_nonfinite
            << " checksum=0x"
            << std::hex
            << logits_checksum
            << std::dec
            << "\n";

        std::cout
            << "PASS Qwen3.8 FIRST TOKEN"
            << " input_token=0"
            << " output_token="
            << argmax_token
            << " logit="
            << argmax_logit
            << " runner_up="
            << second_token
            << " runner_up_logit="
            << second_logit
            << "\n";


        starlight::backend::hip::qwen::QwenHipDecodeRuntime qwen_decode_runtime{
            &decode_runtime,
            &ids,
            &embedding,
            &hidden_out,
            &stream,
            &x1,
            &final_norm_weight,
            &eps,
            &final_hidden,
            &stream1,
            &lm_head,
            &logits,
            &host_logits,
            dvalid,
            dinitial,
            dsnapshot,
            dapos,
            &aenv,
            g1_valid,
            g1_initial,
            g1_snapshot,
            g1_position,
            &g1_env
        };

        starlight::backend::hip::qwen::
            QwenHipDecodeRuntimeBundle
                decode_runtime_bundle{
                    qwen_decode_runtime,
                    plan.bindings.text_layers,
                    persistent_state,
                    gpu0_transformer,
                    gpu1_transformer,
                    ptr_for,
                    &dense_bf16_weight,
                    &rowsplit_weight,
                    64
                };

        auto run_session_step =
            [&](std::int32_t input_token)
                -> DecodeResult {

                const std::int32_t position =
                    decode_runtime_bundle.session().position;

                const auto execution =
                    decode_runtime_bundle.decode(
                        input_token);

                const DecodeResult& result =
                    execution.result;

                std::cout
                    << "PASS Qwen3.8 DECODE STEP"
                    << " position=" << position
                    << " input_token=" << input_token
                    << " output_token=" << result.token
                    << " logit=" << result.logit
                    << " runner_up=" << result.runner_up
                    << " runner_up_logit="
                    << result.runner_up_logit
                    << " logits_checksum=0x"
                    << std::hex
                    << result.logits_checksum
                    << std::dec
                    << "\n";

                return result;
            };


        persistent_storage.reset();

        const DecodeResult replay0 =
            run_session_step(
                0);

        if (replay0.token != 49276) {
            std::cerr
                << "FAIL Qwen3.8 GENERIC TOKEN0 REPLAY"
                << " expected=49276"
                << " got=" << replay0.token
                << " logit=" << replay0.logit
                << "\n";

            return 72;
        }

        std::cout
            << "PASS Qwen3.8 GENERIC TOKEN0 REPLAY"
            << " output_token=" << replay0.token
            << " logit=" << replay0.logit
            << "\n";

        const DecodeResult replay1 =
            run_session_step(
                replay0.token);

        std::cout
            << "PASS Qwen3.8 SECOND TOKEN"
            << " input_token=" << replay0.token
            << " position=1"
            << " output_token=" << replay1.token
            << " logit=" << replay1.logit
            << " runner_up=" << replay1.runner_up
            << " runner_up_logit="
            << replay1.runner_up_logit
            << "\n";


        std::uint64_t sequence_checksum =
            1469598103934665603ULL;

        auto fold_decode_token =
            [&](int position,
                const DecodeResult& r) {

                sequence_checksum ^=
                    static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(
                            position));
                sequence_checksum *=
                    1099511628211ULL;

                sequence_checksum ^=
                    static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(
                            r.token));
                sequence_checksum *=
                    1099511628211ULL;

                sequence_checksum ^=
                    r.logits_checksum;
                sequence_checksum *=
                    1099511628211ULL;
            };

        fold_decode_token(0, replay0);
        fold_decode_token(1, replay1);

        DecodeResult current = replay1;

        for (int position = 2;
             position < 64;
             ++position) {

            const int input_token =
                current.token;

            const int initial_slot =
                position & 1;

            const int snapshot_slot =
                initial_slot ^ 1;

            const int visible_keys =
                position + 1;

            if (decode_runtime_bundle.session().position != position)
                throw std::runtime_error(
                    "decode session position mismatch in page0");

            current =
                run_session_step(
                    input_token);

            fold_decode_token(
                position,
                current);

            std::cout
                << "PASS Qwen3.8 TOKEN"
                << " position=" << position
                << " input_token=" << input_token
                << " output_token=" << current.token
                << " logit=" << current.logit
                << " runner_up=" << current.runner_up
                << " runner_up_logit="
                << current.runner_up_logit
                << "\n";
        }

        std::cout
            << "PASS Qwen3.8 FULL KV PAGE"
            << " positions=64"
            << " last_position=63"
            << " final_token=" << current.token
            << " final_logit=" << current.logit
            << " sequence_checksum=0x"
            << std::hex
            << sequence_checksum
            << std::dec
            << "\n";


        const int page1_position = 64;
        const int page1_input_token = current.token;

        const int page1_initial_slot =
            page1_position & 1;

        const int page1_snapshot_slot =
            page1_initial_slot ^ 1;

        if (decode_runtime_bundle.session().position != page1_position)
            throw std::runtime_error(
                "decode session position mismatch at page1");

        const DecodeResult page1_first =
            run_session_step(
                page1_input_token);

        std::cout
            << "PASS Qwen3.8 KV PAGE CROSS"
            << " position=64"
            << " input_token=" << page1_input_token
            << " output_token=" << page1_first.token
            << " logit=" << page1_first.logit
            << " runner_up=" << page1_first.runner_up
            << " runner_up_logit="
            << page1_first.runner_up_logit
            << " logits_checksum=0x"
            << std::hex
            << page1_first.logits_checksum
            << std::dec
            << "\n";


        std::uint64_t two_page_checksum =
            sequence_checksum;

        auto fold_two_page =
            [&](int position,
                const DecodeResult& r) {

                two_page_checksum ^=
                    static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(
                            position));
                two_page_checksum *=
                    1099511628211ULL;

                two_page_checksum ^=
                    static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(
                            r.token));
                two_page_checksum *=
                    1099511628211ULL;

                two_page_checksum ^=
                    r.logits_checksum;
                two_page_checksum *=
                    1099511628211ULL;
            };

        fold_two_page(64, page1_first);

        DecodeResult page1_current =
            page1_first;

        for (int position = 65;
             position < 128;
             ++position) {

            const int input_token =
                page1_current.token;

            const int initial_slot =
                position & 1;

            const int snapshot_slot =
                initial_slot ^ 1;

            if (decode_runtime_bundle.session().position != position)
                throw std::runtime_error(
                    "decode session position mismatch in page1");

            page1_current =
                run_session_step(
                    input_token);

            fold_two_page(
                position,
                page1_current);

            std::cout
                << "PASS Qwen3.8 TOKEN"
                << " position=" << position
                << " input_token=" << input_token
                << " output_token="
                << page1_current.token
                << " logit="
                << page1_current.logit
                << " runner_up="
                << page1_current.runner_up
                << " runner_up_logit="
                << page1_current.runner_up_logit
                << "\n";
        }

        std::cout
            << "PASS Qwen3.8 TWO KV PAGES"
            << " positions=128"
            << " last_position=127"
            << " final_token="
            << page1_current.token
            << " final_logit="
            << page1_current.logit
            << " first_page_checksum=0x"
            << std::hex
            << sequence_checksum
            << " two_page_checksum=0x"
            << two_page_checksum
            << std::dec
            << "\n";


        const int page2_position = 128;
        const int page2_input_token =
            page1_current.token;

        const int page2_initial_slot =
            page2_position & 1;

        const int page2_snapshot_slot =
            page2_initial_slot ^ 1;

        if (decode_runtime_bundle.session().position != page2_position)
            throw std::runtime_error(
                "decode session position mismatch at page2");

        const DecodeResult page2_first =
            run_session_step(
                page2_input_token);

        std::cout
            << "PASS Qwen3.8 KV PAGE2 CROSS"
            << " position=128"
            << " input_token=" << page2_input_token
            << " output_token=" << page2_first.token
            << " logit=" << page2_first.logit
            << " runner_up=" << page2_first.runner_up
            << " runner_up_logit="
            << page2_first.runner_up_logit
            << " logits_checksum=0x"
            << std::hex
            << page2_first.logits_checksum
            << std::dec
            << "\n";


        std::uint64_t four_page_checksum =
            two_page_checksum;

        auto fold_four_page =
            [&](int position,
                const DecodeResult& r) {

                four_page_checksum ^=
                    static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(
                            position));
                four_page_checksum *=
                    1099511628211ULL;

                four_page_checksum ^=
                    static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(
                            r.token));
                four_page_checksum *=
                    1099511628211ULL;

                four_page_checksum ^=
                    r.logits_checksum;
                four_page_checksum *=
                    1099511628211ULL;
            };

        fold_four_page(128, page2_first);

        DecodeResult long_current =
            page2_first;

        for (int position = 129;
             position < 256;
             ++position) {

            if (decode_runtime_bundle.session().position != position)
                throw std::runtime_error(
                    "decode session position mismatch");

            const int input_token =
                long_current.token;

            long_current =
                run_session_step(
                    input_token);

            fold_four_page(
                position,
                long_current);

            if (position == 191 ||
                position == 192 ||
                position == 255) {

                std::cout
                    << "PASS Qwen3.8 TOKEN"
                    << " position=" << position
                    << " input_token=" << input_token
                    << " output_token="
                    << long_current.token
                    << " logit="
                    << long_current.logit
                    << " runner_up="
                    << long_current.runner_up
                    << " runner_up_logit="
                    << long_current.runner_up_logit
                    << "\n";
            }
        }

        std::cout
            << "PASS Qwen3.8 FOUR KV PAGES"
            << " positions=256"
            << " last_position=255"
            << " final_token="
            << long_current.token
            << " final_logit="
            << long_current.logit
            << " first_page_checksum=0x"
            << std::hex
            << sequence_checksum
            << " two_page_checksum=0x"
            << two_page_checksum
            << " four_page_checksum=0x"
            << four_page_checksum
            << std::dec
            << "\n";

        hip_check(
            hipSetDevice(0),
            "restore GPU0 before scratch frees");

        hipHostFree(boundary_host);

        hipFree(dah);
        hipFree(daq);
        hipFree(dagate);
        hipFree(dak);
        hipFree(dav);
        hipFree(daqn);
        hipFree(dakn);
        hipFree(daa);
        hipFree(dahpost);
        hipFree(damlp);
        hipFree(dkpages);
        hipFree(dvpages);
        hipFree(dapos);
        hipFree(darow);
        hipFree(datable);

        hipFree(dh);
        hipFree(dg);
        hipFree(dbeta);
        hipFree(dq);
        hipFree(dk);
        hipFree(dv);
        hipFree(dz);
        hipFree(do_recurrent);
        hipFree(don);
        hipFree(dh_post);
        hipFree(dmlp);
        hipFree(dconv_states);
        hipFree(drecurrent_states);
        hipFree(dvalid);
        hipFree(dinitial);
        hipFree(dsnapshot);
        hipFree(dworkspace);

        hip_check(
            hipStreamDestroy(stream),
            "hipStreamDestroy embedding");

        hip_check(
            hipFree(d_id),
            "hipFree token id");

        hip_check(
            hipFree(d_hidden),
            "hipFree hidden");

        for (int gpu=0; gpu<2; ++gpu) {
            hip_check(hipSetDevice(gpu), "hipSetDevice verify");

            std::array<std::size_t,3> probes = {
                0,
                placements[gpu].size()/2,
                placements[gpu].size()-1
            };

            for (std::size_t pi : probes) {
                const auto& p = placements[gpu][pi];
                const auto& desc =
                    reader.objects().at(p.object.index);
                const auto payload =
                    reader.payload(desc);

                const std::size_t n =
                    std::min<std::size_t>(
                        payload.data.size(),
                        4096);

                std::vector<std::byte> back(n);

                auto* src =
                    static_cast<std::byte*>(base[gpu]) + p.offset;

                hip_check(
                    hipMemcpy(
                        back.data(),
                        src,
                        n,
                        hipMemcpyDeviceToHost),
                    "hipMemcpy verify");

                if (std::memcmp(
                        back.data(),
                        payload.data.data(),
                        n) != 0) {
                    std::cerr
                        << "FAIL verify gpu=" << gpu
                        << " object=" << p.object.index
                        << "\n";
                    return 12;
                }
            }
        }

        std::size_t free0=0,total0=0;
        std::size_t free1=0,total1=0;

        hip_check(hipSetDevice(0), "hipSetDevice 0");
        hip_check(hipMemGetInfo(&free0,&total0), "hipMemGetInfo 0");

        hip_check(hipSetDevice(1), "hipSetDevice 1");
        hip_check(hipMemGetInfo(&free1,&total1), "hipMemGetInfo 1");

        std::cout
            << "PASS Qwen3.8 split materialization"
            << " cut=32"
            << " copied_bytes=" << copied
            << " gpu0_GiB=" << double(capacity[0])/GiB
            << " gpu1_GiB=" << double(capacity[1])/GiB
            << " gpu0_free_GiB=" << double(free0)/GiB
            << " gpu1_free_GiB=" << double(free1)/GiB
            << "\n";

        hip_check(hipSetDevice(0), "hipSetDevice free0");
        hip_check(hipFree(base[0]), "hipFree gpu0");

        hip_check(hipSetDevice(1), "hipSetDevice free1");
        hip_check(hipFree(base[1]), "hipFree gpu1");

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "FAIL exception: " << e.what() << "\n";
        return 99;
    }
}
