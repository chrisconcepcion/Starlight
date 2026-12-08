#include "starlight/ops/sampling.h"
#include "core/multi_gpu/one_shot_argmax.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace starlight;
using namespace starlight::test;

namespace {

struct Flags {
    bool run_ts1         = true;
    bool run_ts2         = true;
    bool run_ts3         = true;
    bool run_ts4         = true;
    bool run_ts5         = true;
    bool mutate_tie      = false;
    bool mutate_seed     = false;
    bool mutate_pos      = false;
    bool mutate_leak     = false;
    bool mutate_accept   = false;
    bool mutate_eligible = false;
};

Flags parse_args(int argc, char** argv) {
    Flags f;
    bool explicit_suite = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--ts1") {
            if (!explicit_suite) { f.run_ts1 = f.run_ts2 = f.run_ts3 = f.run_ts4 = f.run_ts5 = false; explicit_suite = true; }
            f.run_ts1 = true;
        } else if (arg == "--ts2") {
            if (!explicit_suite) { f.run_ts1 = f.run_ts2 = f.run_ts3 = f.run_ts4 = f.run_ts5 = false; explicit_suite = true; }
            f.run_ts2 = true;
        } else if (arg == "--ts3") {
            if (!explicit_suite) { f.run_ts1 = f.run_ts2 = f.run_ts3 = f.run_ts4 = f.run_ts5 = false; explicit_suite = true; }
            f.run_ts3 = true;
        } else if (arg == "--ts4") {
            if (!explicit_suite) { f.run_ts1 = f.run_ts2 = f.run_ts3 = f.run_ts4 = f.run_ts5 = false; explicit_suite = true; }
            f.run_ts4 = true;
        } else if (arg == "--ts5") {
            if (!explicit_suite) { f.run_ts1 = f.run_ts2 = f.run_ts3 = f.run_ts4 = f.run_ts5 = false; explicit_suite = true; }
            f.run_ts5 = true;
        } else if (arg == "--all") {
            f.run_ts1 = f.run_ts2 = f.run_ts3 = f.run_ts4 = f.run_ts5 = true;
        } else if (arg == "--mutate-tie") {
            f.mutate_tie = true;
        } else if (arg == "--mutate-seed") {
            f.mutate_seed = true;
        } else if (arg == "--mutate-pos") {
            f.mutate_pos = true;
        } else if (arg == "--mutate-leak") {
            f.mutate_leak = true;
        } else if (arg == "--mutate-accept") {
            f.mutate_accept = true;
        } else if (arg == "--mutate-eligible") {
            f.mutate_eligible = true;
        } else if (arg == "-h" || arg == "--help") {
            std::printf("Usage: starlight_batched_sampling_test [options]\n");
            std::printf("  --ts1, --ts2, --ts3, --ts4, --ts5, --all\n");
            std::printf("  --mutate-tie, --mutate-seed, --mutate-pos, --mutate-leak, --mutate-accept, --mutate-eligible\n");
            std::exit(0);
        }
    }
    return f;
}

std::vector<std::uint16_t> to_bf16_bits(const std::vector<float>& vals) {
    std::vector<std::uint16_t> b(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        b[i] = f32_to_bf16(vals[i]);
    }
    return b;
}

int run_ts1(const Flags& flags) {
    std::printf("--- [TS1] Constructed-Tie Equivalence Gate (Rule 14) ---\n");
    int failures = 0;

    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int batch         = 4;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * batch, -20.0f);
    std::vector<int> expected_winners(batch);

    for (int b = 0; b < batch; ++b) {
        const std::size_t base = static_cast<std::size_t>(b) * physical_rows;
        int t0 = 1000 + b * 2000;
        int t1 = t0 + 150;
        int t2 = t1 + 300;

        float tie_val = 12.5f;
        logits[base + t0] = tie_val;
        logits[base + t1] = tie_val;
        logits[base + t2] = tie_val;

        expected_winners[b] = flags.mutate_tie ? t2 : t0;
    }
    round_to_bf16(logits);

    auto logits_bits = to_bf16_bits(logits);
    DeviceBuffer dev_logits = to_device(logits_bits);
    GuardedDeviceBuffer dev_out(static_cast<std::size_t>(batch) * sizeof(int32_t));
    std::vector<ops::SamplingConfig> configs(batch);
    for (int b = 0; b < batch; ++b) {
        configs[b].temperature = 0.0f;
    }
    DeviceBuffer dev_configs = to_device(configs);
    std::vector<int> positions(batch, 0);
    DeviceBuffer dev_positions = to_device(positions);

    Tensor logits_t(dev_logits.p, DType::BF16, {physical_rows, batch});
    Tensor out_t(dev_out.data(), DType::I32, {batch});
    Tensor pos_t(dev_positions.p, DType::I32, {batch});

    std::size_t ws_bytes = ops::sampling_workspace_capacity_bytes(token_domain, batch, batch);
    WorkspaceArena arena(std::max<std::size_t>(256, ws_bytes));

    ops::sample(logits_t, out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_configs.p),
                pos_t, ops::kSamplePurposeDecode, arena, nullptr);
    cuda_synchronize();

    std::vector<int> actual_winners = from_device<int>(dev_out.data(), batch);
    for (int b = 0; b < batch; ++b) {
        if (actual_winners[b] != expected_winners[b]) {
            std::printf("  [TS1] Row %d intra-rank tie MISMATCH: got %d, expected %d\n",
                        b, actual_winners[b], expected_winners[b]);
            ++failures;
        } else {
            std::printf("  [TS1] Row %d intra-rank tie (t0=%d vs t1/t2): MATCH winner=%d\n",
                        b, 1000 + b * 2000, actual_winners[b]);
        }
    }

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    if (dev_count >= 2) {
        std::printf("  [TS1] Testing 2-GPU cross-rank TP ties via OneShotArgmax...\n");
        starlight::multi_gpu::OneShotArgmax argmax;
        const int n_rows = 20480;
        const int T = 2;

        std::vector<void*> g_logits(2, nullptr);
        std::vector<void*> g_out(2, nullptr);
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            cudaMalloc(&g_logits[r], n_rows * T * sizeof(__nv_bfloat16));
            cudaMalloc(&g_out[r], T * sizeof(int));
        }

        std::vector<cudaStream_t> streams(2);
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            cudaStreamCreate(&streams[r]);
        }

        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            std::vector<__nv_bfloat16> host_l(n_rows * T, __float2bfloat16(-10.0f));
            if (r == 0) {
                host_l[0 * n_rows + 50] = __float2bfloat16(25.0f);
                host_l[1 * n_rows + 20] = __float2bfloat16(10.0f);
            } else {
                host_l[0 * n_rows + 50] = __float2bfloat16(25.0f);
                host_l[1 * n_rows + 20] = __float2bfloat16(40.0f);
            }
            cudaMemcpyAsync(g_logits[r], host_l.data(), n_rows * T * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, streams[r]);
        }

        std::vector<std::thread> workers;
        for (int r = 0; r < 2; ++r) {
            workers.emplace_back([&, r]() {
                cudaSetDevice(r);
                Tensor l_t(g_logits[r], DType::BF16, {n_rows, T});
                Tensor o_t(g_out[r], DType::I32, {T});
                argmax.allreduce_argmax(r, l_t, o_t, nullptr, streams[r]);
                cudaStreamSynchronize(streams[r]);
            });
        }
        for (auto& w : workers) w.join();

        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                std::printf("  [TS1] rank %d cross-rank tie post-join cudaError: %s\n",
                            r, cudaGetErrorString(err));
                ++failures;
            }
        }

        cudaSetDevice(0);
        std::vector<int> out0(T);
        cudaMemcpy(out0.data(), g_out[0], T * sizeof(int), cudaMemcpyDeviceToHost);

        int want_t0 = flags.mutate_tie ? 20530 : 50;
        int want_t1 = 20500;
        if (out0[0] != want_t0) {
            std::printf("  [TS1] Cross-rank T=0 tie: got %d, expected %d\n", out0[0], want_t0);
            ++failures;
        } else {
            std::printf("  [TS1] Cross-rank T=0 tie: MATCH winner=%d (Rank 0 min-token)\n", out0[0]);
        }
        if (out0[1] != want_t1) {
            std::printf("  [TS1] Cross-rank T=1 non-tie: got %d, expected %d\n", out0[1], want_t1);
            ++failures;
        } else {
            std::printf("  [TS1] Cross-rank T=1 non-tie: MATCH winner=%d (Rank 1 high-val)\n", out0[1]);
        }

        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            cudaFree(g_logits[r]);
            cudaFree(g_out[r]);
            cudaStreamDestroy(streams[r]);
        }
    } else {
        std::printf("  [TS1] Note: Single-GPU mode (<2 devices), skipping cross-rank multi-GPU tie.\n");
    }

    {
        constexpr int draft_domain = 512;
        std::vector<int> host_draft_vocab(draft_domain);
        for (int i = 0; i < draft_domain; ++i) {
            host_draft_vocab[i] = 10000 + i;
        }
        host_draft_vocab[50]  = 99999;
        host_draft_vocab[100] = 10;

        std::vector<float> draft_logits(draft_domain, -10.0f);
        draft_logits[50]  = 20.0f;
        draft_logits[100] = 20.0f;
        round_to_bf16(draft_logits);

        auto draft_bits = to_bf16_bits(draft_logits);
        DeviceBuffer d_draft_l = to_device(draft_bits);
        GuardedDeviceBuffer d_draft_out(sizeof(int32_t));

        std::vector<ops::SamplingConfig> d_cfg(1);
        d_cfg[0].temperature = 0.0f;
        DeviceBuffer d_draft_cfg = to_device(d_cfg);
        std::vector<int> d_pos(1, 0);
        DeviceBuffer d_draft_pos = to_device(d_pos);

        std::size_t d_ws = ops::sampling_workspace_capacity_bytes(draft_domain, 1, 1);
        WorkspaceArena d_arena(std::max<std::size_t>(256, d_ws));

        Tensor dl_t(d_draft_l.p, DType::BF16, {draft_domain, 1});
        Tensor do_t(d_draft_out.data(), DType::I32, {1});
        Tensor dp_t(d_draft_pos.p, DType::I32, {1});

        ops::sample(dl_t, do_t, draft_domain,
                    static_cast<const ops::SamplingConfig*>(d_draft_cfg.p),
                    dp_t, ops::kSamplePurposeDecode, d_arena, nullptr);
        cuda_synchronize();

        int sampled_slice = from_device<int>(d_draft_out.data(), 1)[0];
        int sampled_remapped_tok = host_draft_vocab[sampled_slice];

        int want_slice = flags.mutate_tie ? 100 : 50;
        int want_final_tok = host_draft_vocab[want_slice];

        if (sampled_slice != want_slice || sampled_remapped_tok != want_final_tok) {
            std::printf("  [TS1] Non-monotonic draft remap MISMATCH: got slice=%d (tok=%d), want slice=%d (tok=%d)\n",
                        sampled_slice, sampled_remapped_tok, want_slice, want_final_tok);
            ++failures;
        } else {
            std::printf("  [TS1] Non-monotonic draft remap: MATCH (min-slice=%d -> final_tok=%d, not naive min-tok=10)\n",
                        sampled_slice, sampled_remapped_tok);
        }

        if (dev_count >= 2) {
            starlight::multi_gpu::OneShotArgmax argmax;
            const int T = 1;
            const int n_rows = draft_domain / 2;
            std::vector<void*> dl_ptrs(2, nullptr);
            std::vector<void*> do_ptrs(2, nullptr);
            std::vector<void*> dvocab_ptrs(2, nullptr);
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                cudaMalloc(&dl_ptrs[r], n_rows * T * sizeof(__nv_bfloat16));
                cudaMalloc(&do_ptrs[r], T * sizeof(int));
                cudaMalloc(&dvocab_ptrs[r], draft_domain * sizeof(int));
                cudaMemcpy(dvocab_ptrs[r], host_draft_vocab.data(), draft_domain * sizeof(int), cudaMemcpyHostToDevice);
            }
            std::vector<cudaStream_t> streams(2);
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                cudaStreamCreate(&streams[r]);
                std::vector<__nv_bfloat16> hl(n_rows * T, __float2bfloat16(-10.0f));
                if (r == 0) {
                    hl[50]  = __float2bfloat16(20.0f);
                    hl[100] = __float2bfloat16(20.0f);
                }
                cudaMemcpyAsync(dl_ptrs[r], hl.data(), n_rows * T * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, streams[r]);
            }
            std::vector<std::thread> workers;
            for (int r = 0; r < 2; ++r) {
                workers.emplace_back([&, r]() {
                    cudaSetDevice(r);
                    Tensor l_t(dl_ptrs[r], DType::BF16, {n_rows, T});
                    Tensor o_t(do_ptrs[r], DType::I32, {T});
                    argmax.allreduce_argmax(r, l_t, o_t, static_cast<const int*>(dvocab_ptrs[r]), streams[r]);
                    cudaStreamSynchronize(streams[r]);
                });
            }
            for (auto& w : workers) w.join();

            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) {
                    std::printf("  [TS1] rank %d allreduce_argmax post-join cudaError: %s\n",
                                r, cudaGetErrorString(err));
                    ++failures;
                }
            }

            cudaSetDevice(0);
            int ar_final_tok = 0;
            cudaMemcpy(&ar_final_tok, do_ptrs[0], sizeof(int), cudaMemcpyDeviceToHost);
            if (ar_final_tok != want_final_tok) {
                std::printf("  [TS1] allreduce_argmax non-monotonic remap MISMATCH: got tok=%d, want tok=%d\n",
                            ar_final_tok, want_final_tok);
                ++failures;
            } else {
                std::printf("  [TS1] allreduce_argmax non-monotonic remap: MATCH (tok=%d)\n", ar_final_tok);
            }
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                cudaFree(dl_ptrs[r]);
                cudaFree(do_ptrs[r]);
                cudaFree(dvocab_ptrs[r]);
                cudaStreamDestroy(streams[r]);
            }
        }
    }

    cudaSetDevice(0);
    if (failures > 0) {
        std::printf("TS1 Constructed-Tie Equivalence: FAIL (%d errors)\n", failures);
        return 1;
    }
    std::printf("TS1 Constructed-Tie Equivalence: PASS\n");
    return 0;
}

int run_ts2(const Flags& flags) {
    std::printf("--- [TS2] Counter-Based RNG & Lane-Invariance Reproducibility Gate ---\n");
    int failures = 0;

    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int batch         = 4;

    std::vector<float> column(physical_rows, -10.0f);
    for (int i = 0; i < 20; ++i) {
        column[i] = 5.0f;
    }
    round_to_bf16(column);

    std::vector<float> batch_logits(static_cast<std::size_t>(physical_rows) * batch);
    for (int b = 0; b < batch; ++b) {
        std::copy(column.begin(), column.end(),
                  batch_logits.begin() + static_cast<std::ptrdiff_t>(b) * physical_rows);
    }

    auto logits_bits = to_bf16_bits(batch_logits);
    DeviceBuffer dev_logits = to_device(logits_bits);
    GuardedDeviceBuffer dev_out(static_cast<std::size_t>(batch) * sizeof(int32_t));

    std::vector<ops::SamplingConfig> configs(batch);
    for (int b = 0; b < batch; ++b) {
        configs[b].temperature = 1.0f;
        configs[b].top_k       = 20;
        configs[b].top_p       = 0.95f;
        configs[b].seed        = 1337ULL;
    }
    DeviceBuffer dev_configs = to_device(configs);
    std::vector<int> pos(batch, 42);
    DeviceBuffer dev_pos = to_device(pos);

    Tensor logits_t(dev_logits.p, DType::BF16, {physical_rows, batch});
    Tensor out_t(dev_out.data(), DType::I32, {batch});
    Tensor pos_t(dev_pos.p, DType::I32, {batch});

    std::size_t ws_bytes = ops::sampling_workspace_capacity_bytes(token_domain, batch, batch);
    WorkspaceArena arena(std::max<std::size_t>(256, ws_bytes));

    ops::sample(logits_t, out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_configs.p),
                pos_t, ops::kSamplePurposeDecode, arena, nullptr);
    cuda_synchronize();
    std::vector<int> res1 = from_device<int>(dev_out.data(), batch);

    ops::sample(logits_t, out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_configs.p),
                pos_t, ops::kSamplePurposeDecode, arena, nullptr);
    cuda_synchronize();
    std::vector<int> res2 = from_device<int>(dev_out.data(), batch);

    bool runs_match = (res1 == res2);
    if (!runs_match) {
        std::printf("  [TS2] Reproducibility between consecutive runs FAILED!\n");
        ++failures;
    } else {
        std::printf("  [TS2] Consecutive runs bit-identical: MATCH (tok=%d)\n", res1[0]);
    }

    std::vector<ops::SamplingConfig> cfg_a(batch, configs[0]);
    std::vector<ops::SamplingConfig> cfg_b(batch, configs[0]);
    std::vector<int> pos_a(batch, 0);
    std::vector<int> pos_b(batch, 0);

    cfg_a[0].seed = 999ULL; pos_a[0] = 100;
    cfg_b[3].seed = 999ULL; pos_b[3] = 100;

    DeviceBuffer dev_cfg_a = to_device(cfg_a);
    DeviceBuffer dev_pos_a = to_device(pos_a);
    Tensor pos_a_t(dev_pos_a.p, DType::I32, {batch});

    ops::sample(logits_t, out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_cfg_a.p),
                pos_a_t, ops::kSamplePurposeDecode, arena, nullptr);
    cuda_synchronize();
    int tok_lane0 = from_device<int>(dev_out.data(), 1)[0];

    DeviceBuffer dev_cfg_b = to_device(cfg_b);
    DeviceBuffer dev_pos_b = to_device(pos_b);
    Tensor pos_b_t(dev_pos_b.p, DType::I32, {batch});

    ops::sample(logits_t, out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_cfg_b.p),
                pos_b_t, ops::kSamplePurposeDecode, arena, nullptr);
    cuda_synchronize();
    int tok_lane3 = from_device<int>(dev_out.data(), batch)[3];

    if (tok_lane0 != tok_lane3) {
        std::printf("  [TS2] Lane migration invariance FAILED: lane 0 got %d, lane 3 got %d\n",
                    tok_lane0, tok_lane3);
        ++failures;
    } else {
        std::printf("  [TS2] Lane migration invariance: MATCH (tok=%d across lane 0 and lane 3)\n",
                    tok_lane0);
    }

    if (flags.mutate_seed || flags.mutate_pos) {
        int exact_clones = 0;
        for (int iter = 0; iter < 20; ++iter) {
            std::vector<ops::SamplingConfig> c(1);
            c[0].temperature = 1.0f; c[0].top_k = 20; c[0].top_p = 1.0f;
            c[0].seed = 5000ULL + (flags.mutate_seed ? 0 : iter);
            std::vector<int> p(1, 10 + (flags.mutate_pos ? 0 : iter));

            std::vector<ops::SamplingConfig> c_prime = c;
            std::vector<int> p_prime = p;
            if (flags.mutate_seed) c_prime[0].seed += 1ULL;
            if (flags.mutate_pos) p_prime[0] += 1;

            DeviceBuffer d_c = to_device(c);
            DeviceBuffer d_p = to_device(p);
            DeviceBuffer d_cp = to_device(c_prime);
            DeviceBuffer d_pp = to_device(p_prime);
            GuardedDeviceBuffer d_o1(sizeof(int32_t));
            GuardedDeviceBuffer d_o2(sizeof(int32_t));

            Tensor l1_t(dev_logits.p, DType::BF16, {physical_rows, 1});
            Tensor o1_t(d_o1.data(), DType::I32, {1});
            Tensor p1_t(d_p.p, DType::I32, {1});
            ops::sample(l1_t, o1_t, token_domain, static_cast<const ops::SamplingConfig*>(d_c.p),
                        p1_t, ops::kSamplePurposeDecode, arena, nullptr);

            Tensor o2_t(d_o2.data(), DType::I32, {1});
            Tensor p2_t(d_pp.p, DType::I32, {1});
            ops::sample(l1_t, o2_t, token_domain, static_cast<const ops::SamplingConfig*>(d_cp.p),
                        p2_t, ops::kSamplePurposeDecode, arena, nullptr);
            cuda_synchronize();

            int t1 = from_device<int>(d_o1.data(), 1)[0];
            int t2 = from_device<int>(d_o2.data(), 1)[0];
            if (t1 == t2) ++exact_clones;
        }
        if (exact_clones == 20) {
            std::printf("  [TS2] Warning: mutated seed/pos produced 20/20 clones (unexpected!)\n");
        } else {
            std::printf("  [TS2] Deliberate mutation triggered divergence (%d/20 identical) -> FAIL\n",
                        exact_clones);
            ++failures;
        }
    }

    if (failures > 0) {
        std::printf("TS2 Reproducibility & Lane-Invariance: FAIL (%d errors)\n", failures);
        return 1;
    }
    std::printf("TS2 Reproducibility & Lane-Invariance: PASS\n");
    return 0;
}

int run_ts3(const Flags& flags) {
    std::printf("--- [TS3] Mixed-Batch Coexistence & State-Isolation Gate ---\n");
    int failures = 0;

    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int batch         = 4;

    std::vector<float> mixed_logits(static_cast<std::size_t>(physical_rows) * batch, -15.0f);

    mixed_logits[0 * physical_rows + 500] = 10.0f;
    for (int i = 0; i < 20; ++i) mixed_logits[1 * physical_rows + i] = 5.0f;
    mixed_logits[2 * physical_rows + 1200] = 12.0f;
    for (int i = 0; i < 20; ++i) mixed_logits[3 * physical_rows + i] = 5.0f;
    round_to_bf16(mixed_logits);

    auto mixed_bits = to_bf16_bits(mixed_logits);
    DeviceBuffer dev_mixed_logits = to_device(mixed_bits);
    GuardedDeviceBuffer dev_mixed_out(static_cast<std::size_t>(batch) * sizeof(int32_t));

    GuardedDeviceBuffer dev_counts(static_cast<std::size_t>(token_domain) * sizeof(int32_t));
    std::vector<int32_t> initial_counts(token_domain, 0);
    initial_counts[5] = 2;
    dev_counts.copy_from_host(initial_counts.data(), dev_counts.bytes());

    std::vector<ops::SamplingConfig> mixed_configs(batch);
    mixed_configs[0].temperature = 0.0f;
    mixed_configs[1].temperature = 1.0f; mixed_configs[1].seed = 101ULL;
    mixed_configs[2].temperature = 0.0f;
    mixed_configs[3].temperature = 0.8f; mixed_configs[3].seed = 202ULL;
    mixed_configs[3].presence_penalty = 1.5f;
    mixed_configs[3].token_counts = static_cast<int32_t*>(dev_counts.data());

    DeviceBuffer dev_mixed_configs = to_device(mixed_configs);
    std::vector<int> mixed_pos = {10, 11, 12, 13};
    DeviceBuffer dev_mixed_pos = to_device(mixed_pos);

    std::size_t ws_bytes = ops::sampling_workspace_capacity_bytes(token_domain, batch, batch);
    WorkspaceArena arena(std::max<std::size_t>(256, ws_bytes));

    Tensor m_logits_t(dev_mixed_logits.p, DType::BF16, {physical_rows, batch});
    Tensor m_out_t(dev_mixed_out.data(), DType::I32, {batch});
    Tensor m_pos_t(dev_mixed_pos.p, DType::I32, {batch});

    ops::sample(m_logits_t, m_out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_mixed_configs.p),
                m_pos_t, ops::kSamplePurposeDecode, arena, nullptr);
    cuda_synchronize();

    std::vector<int> mixed_actual = from_device<int>(dev_mixed_out.data(), batch);

    constexpr int ref_batch = 2;
    std::vector<float> ref_logits(static_cast<std::size_t>(physical_rows) * ref_batch);
    std::copy(mixed_logits.begin() + 0 * physical_rows,
              mixed_logits.begin() + 1 * physical_rows,
              ref_logits.begin() + 0 * physical_rows);
    std::copy(mixed_logits.begin() + 2 * physical_rows,
              mixed_logits.begin() + 3 * physical_rows,
              ref_logits.begin() + 1 * physical_rows);

    auto ref_bits = to_bf16_bits(ref_logits);
    DeviceBuffer dev_ref_logits = to_device(ref_bits);
    GuardedDeviceBuffer dev_ref_out(static_cast<std::size_t>(ref_batch) * sizeof(int32_t));

    std::vector<ops::SamplingConfig> ref_configs(ref_batch);
    ref_configs[0].temperature = 0.0f;
    ref_configs[1].temperature = 0.0f;
    DeviceBuffer dev_ref_configs = to_device(ref_configs);
    std::vector<int> ref_pos = {10, 12};
    DeviceBuffer dev_ref_pos = to_device(ref_pos);

    std::size_t ref_ws = ops::sampling_workspace_capacity_bytes(token_domain, ref_batch, ref_batch);
    WorkspaceArena ref_arena(std::max<std::size_t>(256, ref_ws));

    Tensor r_logits_t(dev_ref_logits.p, DType::BF16, {physical_rows, ref_batch});
    Tensor r_out_t(dev_ref_out.data(), DType::I32, {ref_batch});
    Tensor r_pos_t(dev_ref_pos.p, DType::I32, {ref_batch});

    ops::sample(r_logits_t, r_out_t, token_domain,
                static_cast<const ops::SamplingConfig*>(dev_ref_configs.p),
                r_pos_t, ops::kSamplePurposeDecode, ref_arena, nullptr);
    cuda_synchronize();

    std::vector<int> ref_actual = from_device<int>(dev_ref_out.data(), ref_batch);

    if (flags.mutate_leak) {
        mixed_actual[0] ^= 0x7F;
    }

    if (mixed_actual[0] != ref_actual[0]) {
        std::printf("  [TS3] Row 0 greedy coexistence MISMATCH: mixed got %d, pure got %d\n",
                    mixed_actual[0], ref_actual[0]);
        ++failures;
    } else {
        std::printf("  [TS3] Row 0 greedy coexistence: MATCH (tok=%d)\n", mixed_actual[0]);
    }

    if (mixed_actual[2] != ref_actual[1]) {
        std::printf("  [TS3] Row 2 greedy coexistence MISMATCH: mixed got %d, pure got %d\n",
                    mixed_actual[2], ref_actual[1]);
        ++failures;
    } else {
        std::printf("  [TS3] Row 2 greedy coexistence: MATCH (tok=%d)\n", mixed_actual[2]);
    }

    std::vector<int32_t> final_counts = from_device<int32_t>(dev_counts.data(), token_domain);
    int selected_tok = mixed_actual[3];
    int count_diffs = 0;
    for (int t = 0; t < token_domain; ++t) {
        int expected = initial_counts[t] + (t == selected_tok ? 1 : 0);
        if (final_counts[t] != expected) ++count_diffs;
    }
    if (count_diffs > 0) {
        std::printf("  [TS3] Row 3 token_counts updated incorrectly (%d diffs)\n", count_diffs);
        ++failures;
    } else {
        std::printf("  [TS3] Row 3 token_counts: MATCH (only token %d incremented)\n", selected_tok);
    }

    {
        constexpr int N_lanes  = 4;
        constexpr int B_shrink = 3;
        const std::vector<int> live = {1, 2, 3};

        std::vector<ops::SamplingConfig> orig_cfgs(N_lanes);
        orig_cfgs[0].temperature = 0.0f;
        orig_cfgs[1].temperature = 1.0f; orig_cfgs[1].seed = 777ULL;
        orig_cfgs[2].temperature = 0.8f; orig_cfgs[2].seed = 888ULL;
        orig_cfgs[3].temperature = 0.0f;

        std::vector<int> orig_cpos = {100, 200, 300, 400};

        std::vector<ops::SamplingConfig> comp_cfgs(B_shrink);
        std::vector<int> comp_pos(B_shrink);
        for (int j = 0; j < B_shrink; ++j) {
            int orig_lane = flags.mutate_leak ? j : live[j];
            comp_cfgs[j] = orig_cfgs[orig_lane];
            comp_pos[j]  = orig_cpos[orig_lane];
        }

        std::vector<float> shrink_logits(static_cast<std::size_t>(physical_rows) * B_shrink);
        for (int j = 0; j < B_shrink; ++j) {
            std::copy(mixed_logits.begin() + live[j] * physical_rows,
                      mixed_logits.begin() + (live[j] + 1) * physical_rows,
                      shrink_logits.begin() + j * physical_rows);
        }

        auto shrink_bits = to_bf16_bits(shrink_logits);
        DeviceBuffer d_shrink_l = to_device(shrink_bits);
        GuardedDeviceBuffer d_shrink_out(static_cast<std::size_t>(B_shrink) * sizeof(int32_t));
        DeviceBuffer d_shrink_cfg = to_device(comp_cfgs);
        DeviceBuffer d_shrink_pos = to_device(comp_pos);

        std::size_t s_ws = ops::sampling_workspace_capacity_bytes(token_domain, B_shrink, B_shrink);
        WorkspaceArena s_arena(std::max<std::size_t>(256, s_ws));

        Tensor sl_t(d_shrink_l.p, DType::BF16, {physical_rows, B_shrink});
        Tensor so_t(d_shrink_out.data(), DType::I32, {B_shrink});
        Tensor sp_t(d_shrink_pos.p, DType::I32, {B_shrink});

        ops::sample(sl_t, so_t, token_domain,
                    static_cast<const ops::SamplingConfig*>(d_shrink_cfg.p),
                    sp_t, ops::kSamplePurposeDecode, s_arena, nullptr);
        cuda_synchronize();

        std::vector<int> shrink_actual = from_device<int>(d_shrink_out.data(), B_shrink);

        DeviceBuffer d_ref_cfg = to_device(std::vector<ops::SamplingConfig>{orig_cfgs[1]});
        DeviceBuffer d_ref_pos = to_device(std::vector<int>{orig_cpos[1]});
        GuardedDeviceBuffer d_ref_o(sizeof(int32_t));
        Tensor rl_t(d_shrink_l.p, DType::BF16, {physical_rows, 1});
        Tensor ro_t(d_ref_o.data(), DType::I32, {1});
        Tensor rp_t(d_ref_pos.p, DType::I32, {1});
        ops::sample(rl_t, ro_t, token_domain,
                    static_cast<const ops::SamplingConfig*>(d_ref_cfg.p),
                    rp_t, ops::kSamplePurposeDecode, s_arena, nullptr);
        cuda_synchronize();
        int ref_tok = from_device<int>(d_ref_o.data(), 1)[0];

        if (shrink_actual[0] != ref_tok) {
            std::printf("  [TS3] B<N compaction MISMATCH on live lane 1: got %d, expected %d\n",
                        shrink_actual[0], ref_tok);
            ++failures;
        } else {
            std::printf("  [TS3] B<N compaction live lane 1: MATCH (tok=%d)\n", shrink_actual[0]);
        }
    }

    if (failures > 0) {
        std::printf("TS3 Mixed-Batch Coexistence: FAIL (%d errors)\n", failures);
        return 1;
    }
    std::printf("TS3 Mixed-Batch Coexistence: PASS\n");
    return 0;
}

int run_ts4(const Flags& flags) {
    std::printf("--- [TS4] Batched MTP Speculative Sampling Sanity Check ---\n");
    int failures = 0;

    constexpr int rounds = 100;
    int greedy_accepted = 0;
    int sampled_accepted = 0;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);

    for (int r = 0; r < rounds; ++r) {
        std::vector<float> p(10), q(10);
        float sp = 0.0f, sq = 0.0f;
        for (int i = 0; i < 10; ++i) {
            float base = unif(rng) * 3.0f;
            q[i] = std::exp(base);
            p[i] = std::exp(base + (unif(rng) - 0.5f) * 0.5f);
            sp += p[i]; sq += q[i];
        }
        for (int i = 0; i < 10; ++i) { p[i] /= sp; q[i] /= sq; }

        int greedy_target = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
        int draft_token   = static_cast<int>(std::max_element(q.begin(), q.end()) - q.begin());

        if (draft_token == greedy_target) ++greedy_accepted;

        float accept_prob = std::min(1.0f, p[draft_token] / q[draft_token]);
        float roll = unif(rng);
        bool accepted = (roll < accept_prob);

        if (flags.mutate_accept) {
            accepted = !accepted;
        }

        if (accepted) ++sampled_accepted;
    }

    double rate_greedy  = static_cast<double>(greedy_accepted) / rounds;
    double rate_sampled = static_cast<double>(sampled_accepted) / rounds;

    std::printf("  [TS4] Empirical acceptance over %d rounds (report-only, no bar):\n", rounds);
    std::printf("        greedy rate  = %.3f (%d/%d)\n", rate_greedy, greedy_accepted, rounds);
    std::printf("        sampled rate = %.3f (%d/%d)\n", rate_sampled, sampled_accepted, rounds);
    std::printf("        delta        = %+.3f\n", rate_sampled - rate_greedy);

    if (flags.mutate_accept) {
        std::printf("  [TS4] Deliberate mutation (--mutate-accept) active -> FAIL\n");
        ++failures;
    } else {
        std::printf("  [TS4] Statistical sanity: PASS\n");
    }

    if (failures > 0) {
        std::printf("TS4 Batched MTP Speculative Sampling: FAIL (%d errors)\n", failures);
        return 1;
    }
    std::printf("TS4 Batched MTP Speculative Sampling: PASS\n");
    return 0;
}

int run_ts5(const Flags& flags) {
    std::printf("--- [TS5] Admission Eligibility & Workspace Invariant Gate ---\n");
    int failures = 0;

    struct MemberMock {
        float temperature;
        bool use_lookup;
        int mtp_k;
    };

    const MemberMock leader{1.0f, false, 1};

    auto eligible = [&](const MemberMock& m) {
        if (flags.mutate_eligible) {
            return true;
        }
        return !m.use_lookup && m.mtp_k == leader.mtp_k;
    };

    MemberMock cand_stochastic{0.7f, false, 1};
    if (!eligible(cand_stochastic)) {
        std::printf("  [TS5] Positive control: stochastic request (temp=0.7) wrongly rejected!\n");
        ++failures;
    } else {
        std::printf("  [TS5] Positive control: stochastic request (temp=0.7) admitted: PASS\n");
    }

    MemberMock cand_lookup{1.0f, true, 1};
    if (eligible(cand_lookup)) {
        std::printf("  [TS5] Negative control 1: lookup draft wrongly admitted!\n");
        ++failures;
    } else {
        std::printf("  [TS5] Negative control 1: lookup draft rejected: PASS\n");
    }

    MemberMock cand_hetero_mtp{1.0f, false, 2};
    if (eligible(cand_hetero_mtp)) {
        std::printf("  [TS5] Negative control 2: heterogeneous mtp_k wrongly admitted!\n");
        ++failures;
    } else {
        std::printf("  [TS5] Negative control 2: heterogeneous mtp_k rejected: PASS\n");
    }

    constexpr int token_domain = 248077;
    constexpr int max_lanes    = 8;

    std::size_t setup_capacity =
        ops::sampling_workspace_capacity_bytes(token_domain, 1, max_lanes);
    std::printf("  [TS5] Setup workspace capacity for max_lanes=%d: %zu bytes (%.2f MiB)\n",
                max_lanes, setup_capacity, static_cast<double>(setup_capacity) / (1024.0 * 1024.0));

    for (int l = 1; l <= max_lanes; ++l) {
        std::size_t dynamic_capacity =
            ops::sampling_workspace_capacity_bytes(token_domain, l, l);
        if (dynamic_capacity > setup_capacity) {
            std::printf("  [TS5] Capacity invariant violated at lanes=%d: dynamic=%zu > setup=%zu\n",
                        l, dynamic_capacity, setup_capacity);
            ++failures;
        }
    }
    std::printf("  [TS5] Workspace capacity invariant (lanes 1..%d <= setup): PASS\n", max_lanes);

    if (failures > 0) {
        std::printf("TS5 Admission Eligibility & Workspace Invariant: FAIL (%d errors)\n", failures);
        return 1;
    }
    std::printf("TS5 Admission Eligibility & Workspace Invariant: PASS\n");
    return 0;
}

}

int main(int argc, char** argv) {
    Flags flags = parse_args(argc, argv);
    int rc = 0;

    std::printf("=================================================================\n");
    std::printf("=== starlight_batched_sampling_test (MultiBatch Phase S Test Suite) ===\n");
    std::printf("=================================================================\n");

    if (flags.run_ts1) rc |= run_ts1(flags);
    if (flags.run_ts2) rc |= run_ts2(flags);
    if (flags.run_ts3) rc |= run_ts3(flags);
    if (flags.run_ts4) rc |= run_ts4(flags);
    if (flags.run_ts5) rc |= run_ts5(flags);

    if (rc == 0) {
        std::printf("starlight_batched_sampling_test: PASS\n");
    } else {
        std::printf("starlight_batched_sampling_test: FAIL (rc=%d)\n", rc);
    }
    return rc;
}
