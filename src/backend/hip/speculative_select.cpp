#include <cuda_runtime.h>

#include "ops/launcher/speculative_round.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/speculative_round.cuh"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::ops::detail {
namespace {

const char* spec_pdump_path() {
    static const char* v = [] {
        const char* e = std::getenv("STARLIGHT_SPEC_PDUMP");
        return (e != nullptr && e[0] != '\0') ? e : nullptr;
    }();
    return v;
}

void spec_pdump_record(const Tensor& drafts, const Tensor& current_extents, const Tensor& lengths,
                       const Tensor& licensed_tokens, const Tensor& licensed_counts,
                       const Tensor& accepted, const SamplingConfig* configs,
                       const SamplingWorkspace& scratch, std::int32_t cols, GpuStream stream) {
    const std::int32_t k = cols - 1;
    SamplingConfig cfg0{};
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(&cfg0, configs, sizeof(SamplingConfig), hipMemcpyDeviceToHost,
                                    stream));
    STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
    if (!(cfg0.temperature > 0.0f) || cfg0.top_k == 1) { return; }

    std::int32_t extent = 0, len = 0, produced = 0, acc = 0;
    std::vector<std::int32_t> d(static_cast<std::size_t>(k)), tok(static_cast<std::size_t>(cols)),
        support(static_cast<std::size_t>(cols));
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cols) * kSamplerCandidateCap);
    std::vector<float> probs(static_cast<std::size_t>(cols) * kSamplerCandidateCap);
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(&extent, current_extents.data, sizeof(std::int32_t),
                                    hipMemcpyDeviceToHost, stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(&len, lengths.data, sizeof(std::int32_t), hipMemcpyDeviceToHost,
                                    stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(&produced, licensed_counts.data, sizeof(std::int32_t),
                                    hipMemcpyDeviceToHost, stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(&acc, accepted.data, sizeof(std::int32_t), hipMemcpyDeviceToHost,
                                    stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(d.data(), drafts.data, d.size() * sizeof(std::int32_t),
                                    hipMemcpyDeviceToHost, stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(tok.data(), licensed_tokens.data,
                                    tok.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                                    stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(support.data(), scratch.dist_support,
                                    support.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                                    stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(ids.data(), scratch.dist_idx, ids.size() * sizeof(std::int32_t),
                                    hipMemcpyDeviceToHost, stream));
    STARLIGHT_GPU_CHECK(hipMemcpyAsync(probs.data(), scratch.dist_prob, probs.size() * sizeof(float),
                                    hipMemcpyDeviceToHost, stream));
    STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));

    const std::int32_t header[6] = {0x32504450, cols, extent, len - produced, produced, acc};
    if (std::FILE* f = std::fopen(spec_pdump_path(), "ab")) {
        std::fwrite(header, sizeof(std::int32_t), 6, f);
        std::fwrite(d.data(), sizeof(std::int32_t), d.size(), f);
        std::fwrite(tok.data(), sizeof(std::int32_t), tok.size(), f);
        std::fwrite(support.data(), sizeof(std::int32_t), support.size(), f);
        std::fwrite(ids.data(), sizeof(std::int32_t), ids.size(), f);
        std::fwrite(probs.data(), sizeof(float), probs.size(), f);
        std::fclose(f);
    }
}

void require_dtype(const Tensor& tensor, DType dtype, const char* op, const char* label) {
    if (tensor.dtype != dtype || tensor.data == nullptr || !tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
}

__global__ void speculative_select_accepted_hidden_kernel(const std::uint16_t* __restrict__ hidden,
                                                          const std::int32_t* __restrict__ selectors,
                                                          std::uint16_t* __restrict__ out,
                                                          std::int32_t rows, std::int32_t cols) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (row >= rows) { return; }
    const int col = selectors[batch];
    if (col < 0 || col >= cols) { return; }
    out[static_cast<std::int64_t>(batch) * rows + row] =
        hidden[(static_cast<std::int64_t>(batch) * cols + col) * rows + row];
}

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchors,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_positions,
                                                         const std::int32_t* current_extents,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int extent    = current_extents[row];
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; j < T;
         j += blockDim.x * gridDim.x) {
        const int off = row * T + j;
        verify_ids[off] =
            j == 0 ? anchors[row] : (j <= extent ? drafts[row * k + j - 1] : anchors[row]);
        if (positions != nullptr) {
            positions[off] = base_positions[row] + (j <= extent ? j : extent);
        }
    }
}

__global__ void speculative_accept_force_a0_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    std::int32_t k, int force_a0) {
    const int row                   = static_cast<int>(blockIdx.x);
    const int cols                  = k + 1;
    int extent                      = current_extents[row];
    extent                          = extent < 0 ? 0 : (extent > k ? k : extent);
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    int a                           = 0;
    if (!force_a0) {
        while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
    }
    const int t_star = row_targets[a];
    for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
    for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
    row_tokens[a]        = t_star;
    const int produced   = a + 1;
    licensed_counts[row] = produced;
    accepted[row]        = a;
    anchors[row]         = t_star;
    lengths[row] += produced;
}

__global__ void proposal_remap_token_ids_kernel(std::int32_t* proposal_tokens,
                                                std::int32_t proposal_count,
                                                const std::int32_t* id_map, std::int32_t n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= proposal_count) { return; }
    const int idx = proposal_tokens[i];
    if (idx >= 0 && idx < n) { proposal_tokens[i] = id_map[idx]; }
}

}

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, GpuStream stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned>((k + kBlock) / kBlock), static_cast<unsigned>(batch));
    hipLaunchKernelGGL(speculative_prepare_verify_inputs_kernel, grid, dim3(kBlock), 0, stream,
                       static_cast<const std::int32_t*>(anchors.data),
                       static_cast<const std::int32_t*>(drafts.data),
                       static_cast<const std::int32_t*>(base_positions.data),
                       static_cast<const std::int32_t*>(current_extents.data),
                       static_cast<std::int32_t*>(verify_ids.data),
                       static_cast<std::int32_t*>(positions.data), k);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           GpuStream stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned>((k + kBlock) / kBlock), static_cast<unsigned>(batch));
    hipLaunchKernelGGL(speculative_prepare_verify_inputs_kernel, grid, dim3(kBlock), 0, stream,
                       static_cast<const std::int32_t*>(anchors.data),
                       static_cast<const std::int32_t*>(drafts.data), nullptr,
                       static_cast<const std::int32_t*>(current_extents.data),
                       static_cast<std::int32_t*>(verify_ids.data), nullptr, k);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void speculative_accept_force_a0_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             GpuStream stream) {
    (void)logits;
    (void)token_domain;
    (void)configs;
    (void)workspace;
    constexpr int force_a0 = 1;
    const int batch = drafts.ne[1];
    hipLaunchKernelGGL(speculative_accept_force_a0_kernel, dim3(static_cast<unsigned>(batch)),
                       dim3(1), 0, stream, static_cast<const std::int32_t*>(target_tokens.data),
                       static_cast<const std::int32_t*>(drafts.data),
                       static_cast<const std::int32_t*>(current_extents.data),
                       static_cast<std::int32_t*>(lengths.data),
                       static_cast<std::int32_t*>(anchors.data),
                       static_cast<std::int32_t*>(licensed_tokens.data),
                       static_cast<std::int32_t*>(licensed_counts.data),
                       static_cast<std::int32_t*>(accepted.data), drafts.ne[0], force_a0);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             GpuStream stream, const Tensor* proposal_ids,
                                             const Tensor* proposal_probs, bool block_verify,
                                             float keep_p) {
    const std::int32_t* prop_ids =
        proposal_ids == nullptr ? nullptr : static_cast<const std::int32_t*>(proposal_ids->data);
    const float* prop_probs =
        proposal_probs == nullptr ? nullptr : static_cast<const float*>(proposal_probs->data);
    static const bool proposal_witness = [] {
        const char* e = std::getenv("STARLIGHT_D2_STOCH_WITNESS");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (proposal_witness) {
        std::fprintf(stderr, "[d2-proposal-op] ids=%d probs=%d block=%d\n",
                     prop_ids != nullptr, prop_probs != nullptr, block_verify);
    }
    const char* force = std::getenv("STARLIGHT_MTP_FORCE_A0");
    if (force != nullptr && force[0] != '\0' && force[0] != '0') {
        speculative_accept_force_a0_launch(target_tokens, logits, drafts, current_extents, lengths,
                                           anchors, licensed_tokens, licensed_counts, accepted,
                                           token_domain, configs, workspace, stream);
        return;
    }
    const std::int32_t physical_rows     = logits.ne[0];
    const std::int32_t cols              = drafts.ne[0] + 1;
    const std::int32_t batch             = drafts.ne[1];
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (!layout.multiblock) {
        speculative_accept_greedy_drafts_kernel<<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            drafts.ne[0], prop_ids, prop_probs, block_verify ? 1 : 0, keep_p);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, cols, drafts.ne[0], scratch, layout.bytes);
    STARLIGHT_GPU_CHECK(hipGetLastError());
    const dim3 batched_group_grid(static_cast<unsigned int>(groups),
                                  static_cast<unsigned int>(cols),
                                  static_cast<unsigned int>(batch));
    speculative_sampling_group_finalize_kernel<<<batched_group_grid, kSamplerGroupBlock, 0,
                                                 stream>>>(
        static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, cols, partial_blocks, groups, scratch, layout.bytes,
        prop_ids, prop_probs, block_verify ? 1 : 0, keep_p);
    STARLIGHT_GPU_CHECK(hipGetLastError());
    if (spec_pdump_path() != nullptr && batch == 1) {
        spec_pdump_record(drafts, current_extents, lengths, licensed_tokens, licensed_counts,
                          accepted, configs, scratch, cols, stream);
    }
}

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, GpuStream stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = count <= 0 ? 1 : (count + kBlock - 1) / kBlock;
    hipLaunchKernelGGL(proposal_remap_token_ids_kernel, dim3(static_cast<unsigned>(grid)),
                       dim3(kBlock), 0, stream, static_cast<std::int32_t*>(proposal_tokens.data),
                       count, id_map, n);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, GpuStream stream) {
    constexpr const char* op = "speculative_select_accepted_hidden";
    require_dtype(hidden, DType::BF16, op, "hidden");
    if (hidden.ne[0] <= 0 || hidden.ne[1] <= 0 || hidden.ne[2] <= 0 || hidden.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid hidden shape");
    }
    require_dtype(selectors, DType::I32, op, "selectors");
    if (selectors.ne[0] != hidden.ne[2] || selectors.ne[1] != 1 || selectors.ne[2] != 1 ||
        selectors.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid selectors shape");
    }
    require_dtype(out, DType::BF16, op, "out");
    if (out.ne[0] != hidden.ne[0] || out.ne[1] != hidden.ne[2] || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid output shape");
    }

    constexpr int kBlock = 256;
    const int rows = hidden.ne[0];
    const int batch = hidden.ne[2];
    const int blocks = (rows + kBlock - 1) / kBlock;
    hipLaunchKernelGGL(speculative_select_accepted_hidden_kernel,
                       dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(batch)),
                       dim3(kBlock), 0, stream, static_cast<const std::uint16_t*>(hidden.data),
                       static_cast<const std::int32_t*>(selectors.data),
                       static_cast<std::uint16_t*>(out.data), rows, hidden.ne[1]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
