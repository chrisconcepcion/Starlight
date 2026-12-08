#include "starlight/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;

namespace {

struct AcceptCpuOracle {
    std::int32_t a;
    std::int32_t t_star;
    std::int32_t produced;
    std::vector<std::int32_t> licensed_tokens;
};

AcceptCpuOracle compute_cpu_oracle(const std::vector<std::int32_t>& targets,
                                   const std::vector<std::int32_t>& drafts,
                                   std::int32_t extent,
                                   std::int32_t k) {
    std::int32_t a = 0;
    while (a < extent && targets[a] == drafts[a]) {
        ++a;
    }
    const std::int32_t t_star = targets[a];
    std::vector<std::int32_t> lic(k + 1, 0);
    for (std::int32_t i = 0; i < a; ++i) {
        lic[i] = drafts[i];
    }
    lic[a] = t_star;
    return AcceptCpuOracle{
        .a = a,
        .t_star = t_star,
        .produced = a + 1,
        .licensed_tokens = lic,
    };
}

int test_case_determinism(const std::string& label,
                          std::int32_t k,
                          std::int32_t token_domain,
                          const std::vector<std::int32_t>& targets_h,
                          const std::vector<std::int32_t>& drafts_h,
                          std::int32_t extent_val,
                          std::int32_t init_len,
                          const ops::SamplingConfig& cfg,
                          std::size_t iterations = 50) {
    const std::int32_t cols = k + 1;
    const std::int32_t batch = 1;
    const std::int32_t physical_rows = token_domain;

    auto oracle = compute_cpu_oracle(targets_h, drafts_h, extent_val, k);

    GuardedDeviceBuffer d_targets(targets_h.size() * sizeof(std::int32_t));
    d_targets.copy_from_host(targets_h.data(), targets_h.size() * sizeof(std::int32_t));

    std::vector<std::uint16_t> dummy_logits(static_cast<std::size_t>(physical_rows) * cols, 0);
    GuardedDeviceBuffer d_logits(dummy_logits.size() * sizeof(std::uint16_t));
    d_logits.copy_from_host(dummy_logits.data(), dummy_logits.size() * sizeof(std::uint16_t));

    GuardedDeviceBuffer d_drafts(drafts_h.size() * sizeof(std::int32_t));
    d_drafts.copy_from_host(drafts_h.data(), drafts_h.size() * sizeof(std::int32_t));

    GuardedDeviceBuffer d_ext(sizeof(std::int32_t));
    d_ext.copy_from_host(&extent_val, sizeof(std::int32_t));

    GuardedDeviceBuffer d_cfg(sizeof(ops::SamplingConfig));
    d_cfg.copy_from_host(&cfg, sizeof(ops::SamplingConfig));

    const std::size_t ws_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch, batch);
    WorkspaceArena arena(std::max<std::size_t>(256, ws_bytes));

    std::vector<std::int32_t> baseline_acc;
    std::vector<std::int32_t> baseline_lic;
    std::vector<std::int32_t> baseline_licc;
    std::vector<std::int32_t> baseline_anch;
    std::vector<std::int32_t> baseline_len;

    int failures = 0;

    for (std::size_t iter = 0; iter < iterations; ++iter) {
        const std::uint8_t poison_byte = (iter % 3 == 0) ? 0x00 : ((iter % 3 == 1) ? 0x5A : 0xFF);

        GuardedDeviceBuffer d_len(sizeof(std::int32_t));
        d_len.copy_from_host(&init_len, sizeof(std::int32_t));

        GuardedDeviceBuffer d_anch(sizeof(std::int32_t));
        cudaMemset(d_anch.data(), poison_byte, sizeof(std::int32_t));

        GuardedDeviceBuffer d_lic(cols * sizeof(std::int32_t));
        cudaMemset(d_lic.data(), poison_byte, cols * sizeof(std::int32_t));

        GuardedDeviceBuffer d_licc(sizeof(std::int32_t));
        cudaMemset(d_licc.data(), poison_byte, sizeof(std::int32_t));

        GuardedDeviceBuffer d_acc(sizeof(std::int32_t));
        cudaMemset(d_acc.data(), poison_byte, sizeof(std::int32_t));

        Tensor t_tgt(d_targets.data(), DType::I32, {cols, batch});
        Tensor t_log(d_logits.data(), DType::BF16, {physical_rows, cols, batch});
        Tensor t_drf(d_drafts.data(), DType::I32, {k, batch});
        Tensor t_ext(d_ext.data(), DType::I32, {batch});
        Tensor t_len(d_len.data(), DType::I32, {batch});
        Tensor t_anch(d_anch.data(), DType::I32, {batch});
        Tensor t_lic(d_lic.data(), DType::I32, {cols, batch});
        Tensor t_licc(d_licc.data(), DType::I32, {batch});
        Tensor t_acc(d_acc.data(), DType::I32, {batch});

        ops::speculative_accept_greedy_drafts(
            t_tgt, t_log, t_drf, t_ext, t_len, t_anch, t_lic, t_licc, t_acc,
            token_domain, static_cast<const ops::SamplingConfig*>(d_cfg.data()),
            arena, nullptr);
        cuda_synchronize();

        std::vector<std::int32_t> cur_acc = from_device<std::int32_t>(d_acc.data(), 1);
        std::vector<std::int32_t> cur_lic = from_device<std::int32_t>(d_lic.data(), cols);
        std::vector<std::int32_t> cur_licc = from_device<std::int32_t>(d_licc.data(), 1);
        std::vector<std::int32_t> cur_anch = from_device<std::int32_t>(d_anch.data(), 1);
        std::vector<std::int32_t> cur_len = from_device<std::int32_t>(d_len.data(), 1);

        if (cur_acc[0] != oracle.a || cur_anch[0] != oracle.t_star ||
            cur_licc[0] != oracle.produced || cur_len[0] != init_len + oracle.produced) {
            std::cerr << "FAIL [" << label << " iter " << iter << "] mismatch with oracle: "
                      << "a=" << cur_acc[0] << " (exp " << oracle.a << ") "
                      << "t_star=" << cur_anch[0] << " (exp " << oracle.t_star << ") "
                      << "licc=" << cur_licc[0] << " (exp " << oracle.produced << ")\n";
            ++failures;
        }
        for (std::int32_t c = 0; c <= oracle.a; ++c) {
            if (cur_lic[static_cast<std::size_t>(c)] != oracle.licensed_tokens[static_cast<std::size_t>(c)]) {
                std::cerr << "FAIL [" << label << " iter " << iter << "] lic[" << c << "]="
                          << cur_lic[static_cast<std::size_t>(c)] << " (exp "
                          << oracle.licensed_tokens[static_cast<std::size_t>(c)] << ")\n";
                ++failures;
            }
        }

        if (iter == 0) {
            baseline_acc = cur_acc;
            baseline_lic = cur_lic;
            baseline_licc = cur_licc;
            baseline_anch = cur_anch;
            baseline_len = cur_len;
        } else {
            if (cur_acc != baseline_acc || cur_lic != baseline_lic ||
                cur_licc != baseline_licc || cur_anch != baseline_anch ||
                cur_len != baseline_len) {
                std::cerr << "NONDETERMINISM DETECTED [" << label << " iter " << iter << "] "
                          << "differs from baseline iter 0 (poison byte 0x" << std::hex
                          << static_cast<int>(poison_byte) << std::dec << ")\n";
                ++failures;
            }
        }
    }

    if (failures == 0) {
        std::cout << "PASS: " << label << " (" << iterations << " iterations byte-identical)\n";
    }
    return failures;
}

}

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA unavailable (return 77)\n";
        return 77;
    }

    int total_failures = 0;
    const std::int32_t k = 5;
    const std::int32_t token_domain = 248320;

    ops::SamplingConfig greedy_cfg{};
    greedy_cfg.temperature = 0.0f;
    greedy_cfg.top_k = 1;

    const std::vector<std::int32_t> hang_drafts = {248046, 248046, 198, 8839, 220};

    {
        std::vector<std::int32_t> targets = {248046, 248046, 99999, 8839, 220, 12345};
        total_failures += test_case_determinism(
            "hang_round12_partial_match_a2", k, token_domain, targets, hang_drafts, 5, 100, greedy_cfg);
    }

    {
        std::vector<std::int32_t> targets = {248046, 248046, 198, 8839, 220, 77777};
        total_failures += test_case_determinism(
            "hang_round12_full_match_a5", k, token_domain, targets, hang_drafts, 5, 100, greedy_cfg);
    }

    {
        std::vector<std::int32_t> targets = {11111, 248046, 198, 8839, 220, 77777};
        total_failures += test_case_determinism(
            "hang_round12_zero_match_a0", k, token_domain, targets, hang_drafts, 5, 100, greedy_cfg);
    }

    {
        std::vector<std::int32_t> targets = {248046, 248046, 198, 8839, 220, 77777};
        total_failures += test_case_determinism(
            "hang_round12_extent_clamp_ext1", k, token_domain, targets, hang_drafts, 1, 100, greedy_cfg);
    }

    {
        std::vector<std::int32_t> targets = {248046, 248046, 198, 8839, 220, 77777};
        total_failures += test_case_determinism(
            "hang_round12_zero_extent_ext0", k, token_domain, targets, hang_drafts, 0, 100, greedy_cfg);
    }

    {
        std::vector<std::int32_t> targets = {248046, 151645, 198, 8839, 220, 77777};
        total_failures += test_case_determinism(
            "hang_round12_stop_token_mismatch", k, token_domain, targets, hang_drafts, 5, 100, greedy_cfg);
    }

    std::cout << "\n=== Accept Kernel Determinism Summary ===\n";
    std::cout << "Total Failures: " << total_failures << "\n";
    if (total_failures == 0) {
        std::cout << "VERDICT: SAME-DEVICE ACCEPT KERNEL DETERMINISTIC (0 failures)\n";
    } else {
        std::cout << "VERDICT: NONDETERMINISM DETECTED IN ACCEPT KERNEL (" << total_failures << " failures)\n";
    }
    return total_failures == 0 ? 0 : 1;
}
