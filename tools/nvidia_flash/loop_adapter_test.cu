#include "loop_adapter.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace starlight::flash_next;

namespace {

#define TEST_CUDA(call)                                                               \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(e_));                                     \
            std::exit(2);                                                             \
        }                                                                             \
    } while (0)

std::vector<float> read_floats(std::ifstream& f, std::size_t n) {
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!f) {
        std::fprintf(stderr, "Failed reading %zu floats from vectors file\n", n);
        std::exit(2);
    }
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx || std::isnan(d)) mx = d;
    }
    return mx;
}

void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    float err = max_abs_diff(got, ref);
    std::printf("  %-26s max_abs_err=%.6g (tol=%.1e) -> %s\n",
                name, err, tol, (err <= tol ? "PASS" : "FAIL"));
    if (!(err <= tol)) std::exit(1);
}

std::vector<float> tile_rows(const std::vector<float>& base, int T_base, int cols, int mult) {
    std::vector<float> out(static_cast<std::size_t>(T_base) * mult * cols);
    for (int m = 0; m < mult; ++m) {
        std::memcpy(out.data() + static_cast<std::size_t>(m) * T_base * cols,
                    base.data(), base.size() * sizeof(float));
    }
    return out;
}

std::vector<__half> f32_to_f16_vec(const std::vector<float>& v) {
    std::vector<__half> h(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}

std::vector<float> f16_to_f32_vec(const std::vector<__half>& h) {
    std::vector<float> v(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) v[i] = __half2float(h[i]);
    return v;
}

std::vector<float> upload_and_read_tile_qkv_ref(const std::vector<float>& hf_qkv, int T, int rank, int world) {
    const int hk = 16, hv = 48, dk = 128, dv = 128;
    const int hk_l = hk / world, hv_l = hv / world;
    const int key_f = hk * dk, key_l = hk_l * dk;
    const int full_cols = 2 * key_f + hv * dv;
    const int loc_cols = 2 * key_l + hv_l * dv;
    std::vector<float> out(static_cast<std::size_t>(T) * loc_cols);
    for (int t = 0; t < T; ++t) {
        const float* src = hf_qkv.data() + static_cast<std::size_t>(t) * full_cols;
        float* dst = out.data() + static_cast<std::size_t>(t) * loc_cols;
        std::memcpy(dst, src + rank * key_l, key_l * sizeof(float));
        std::memcpy(dst + key_l, src + key_f + rank * key_l, key_l * sizeof(float));
        for (int hl = 0; hl < hv_l; ++hl) {
            int m = hl / hk_l;
            int j = hl % hk_l;
            int hhf = (rank * hk_l + j) * 3 + m;
            std::memcpy(dst + 2 * key_l + hl * dv, src + 2 * key_f + hhf * dv, dv * sizeof(float));
        }
    }
    return out;
}

std::vector<float> permute_in6144_to_local(const std::vector<float>& hf_in, int T, int rank, int world) {
    const int hk = 16, hv = 48, dv = 128;
    const int hk_l = hk / world, hv_l = hv / world;
    std::vector<float> out(static_cast<std::size_t>(T) * hv_l * dv);
    for (int t = 0; t < T; ++t) {
        const float* src = hf_in.data() + static_cast<std::size_t>(t) * hv * dv;
        float* dst = out.data() + static_cast<std::size_t>(t) * hv_l * dv;
        for (int hl = 0; hl < hv_l; ++hl) {
            int m = hl / hk_l;
            int j = hl % hk_l;
            int hhf = (rank * hk_l + j) * 3 + m;
            std::memcpy(dst + hl * dv, src + hhf * dv, dv * sizeof(float));
        }
    }
    return out;
}

}

int main(int argc, char** argv) {
    const char* ckpt_path = (argc > 1) ? argv[1] : "/media/alice/models/looped_qwen3_8_flash_next/ckpt_final.safetensors";
    const char* vec_path = (argc > 2) ? argv[2] : "/mnt/zethus-models/loop_ref_vectors.bin";

    std::ifstream vf(vec_path, std::ios::binary);
    if (!vf) {
        std::fprintf(stderr, "Cannot open reference vectors %s\n", vec_path);
        return 2;
    }
    char magic[8]{};
    vf.read(magic, 8);
    if (std::memcmp(magic, "LVEC1\0\0\0", 8) != 0) {
        std::fprintf(stderr, "Bad LVEC1 magic in %s\n", vec_path);
        return 2;
    }
    struct Header {
        std::uint32_t T, step_gdn, step_qsa, pass_idx, total_passes;
        float omega;
    } hdr{};
    vf.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const int T = static_cast<int>(hdr.T);
    const int D = 2560, HC = 4, HCD = HC * D;

    auto anchor = read_floats(vf, static_cast<std::size_t>(T) * HCD);
    auto m_prev = read_floats(vf, static_cast<std::size_t>(T) * HCD);
    auto x_cur = read_floats(vf, static_cast<std::size_t>(T) * HCD);
    auto x_tok = read_floats(vf, static_cast<std::size_t>(T) * D);
    auto in6144 = read_floats(vf, static_cast<std::size_t>(T) * 6144);
    auto in640 = read_floats(vf, static_cast<std::size_t>(T) * 640);

    auto ref_entry = read_floats(vf, static_cast<std::size_t>(T) * HCD);
    auto ref_mixer = read_floats(vf, static_cast<std::size_t>(T) * HCD);
    auto ref_qkv = read_floats(vf, static_cast<std::size_t>(T) * 10240);
    auto ref_gdn_out = read_floats(vf, static_cast<std::size_t>(T) * D);
    auto ref_qsa_q = read_floats(vf, static_cast<std::size_t>(T) * 12288);
    auto ref_gate = read_floats(vf, static_cast<std::size_t>(T) * 512);
    auto ref_sh_down = read_floats(vf, static_cast<std::size_t>(T) * D);
    auto ref_coda0_gate = read_floats(vf, static_cast<std::size_t>(T) * 512);
    auto ref_loopcd = read_floats(vf, static_cast<std::size_t>(T) * HCD);
    auto ref_bridge25 = read_floats(vf, static_cast<std::size_t>(T) * D);
    auto ref_bridge35 = read_floats(vf, static_cast<std::size_t>(T) * D);
    auto ref_bridge45 = read_floats(vf, static_cast<std::size_t>(T) * D);

    Config cfg{};
    cfg.D = 2560;
    cfg.L = 48;
    cfg.HC = 4;
    cfg.H = 24;
    cfg.KV = 2;
    cfg.hd = 256;
    cfg.rd = 64;
    cfg.interval = 4;
    cfg.NE = 512;
    cfg.K = 10;
    cfg.FF = 640;
    cfg.ssm_K = 4;
    cfg.ssm_dk = 128;
    cfg.ssm_Hk = 16;
    cfg.ssm_Hv = 48;
    cfg.ssm_dv = 128;
    LoopAdapter adapter;
    adapter.load(ckpt_path, cfg, nullptr);
    std::printf("Loaded TP1 LoopAdapter: weight_bytes=%.2f MiB, scratch=%.2f MiB\n",
                adapter.weight_bytes() / (1024.0 * 1024.0), adapter.scratch_bytes() / (1024.0 * 1024.0));

    auto run_vec_op = [&](auto fn, std::size_t out_floats) {
        DeviceBuffer d_out(out_floats * sizeof(float));
        TEST_CUDA(cudaMemset(d_out.data(), 0, d_out.size()));
        fn(d_out.as<float>());
        TEST_CUDA(cudaDeviceSynchronize());
        std::vector<float> h(out_floats);
        TEST_CUDA(cudaMemcpy(h.data(), d_out.data(), out_floats * sizeof(float), cudaMemcpyDeviceToHost));
        return h;
    };
    auto up_f32 = [&](const std::vector<float>& v) {
        DeviceBuffer db(v.size() * sizeof(float));
        TEST_CUDA(cudaMemcpy(db.data(), v.data(), db.size(), cudaMemcpyHostToDevice));
        return db;
    };

    auto d_anchor = up_f32(anchor);
    auto d_m_prev = up_f32(m_prev);
    auto d_x_cur = up_f32(x_cur);
    auto d_x_tok = up_f32(x_tok);
    auto d_in6144_tp1 = up_f32(permute_in6144_to_local(in6144, T, 0, 1));
    auto d_in640 = up_f32(in640);

    std::printf("[TP1 small-T (T=%d)]\n", T);
    check_close("workspace_entry", run_vec_op([&](float* out) {
        adapter.debug_workspace_entry(d_anchor.as<float>(), d_m_prev.as<float>(), out, hdr.pass_idx, hdr.total_passes, T, nullptr);
    }, ref_entry.size()), ref_entry, 1e-4f);

    check_close("cross_pass_mixer", run_vec_op([&](float* out) {
        adapter.debug_cross_pass_mixer(hdr.step_gdn, d_x_cur.as<float>(), d_m_prev.as<float>(), out, hdr.pass_idx, hdr.total_passes, T, nullptr);
    }, ref_mixer.size()), ref_mixer, 1e-4f);

    const int gdn_layer = adapter.core_start() + static_cast<int>(hdr.step_gdn);
    const int qsa_layer = adapter.core_start() + static_cast<int>(hdr.step_qsa);
    auto ref_qkv_tp1 = upload_and_read_tile_qkv_ref(ref_qkv, T, 0, 1);
    check_close("gdn_qkv_tp1_tiled", run_vec_op([&](float* out) {
        adapter.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::GdnQkv,
                         d_x_tok.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_qkv_tp1.size()), ref_qkv_tp1, 1e-4f);

    check_close("gdn_out_tp1", run_vec_op([&](float* out) {
        adapter.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::GdnOut,
                         d_in6144_tp1.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_gdn_out.size()), ref_gdn_out, 1e-4f);

    check_close("qsa_q", run_vec_op([&](float* out) {
        adapter.add_lora(qsa_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::QsaQ,
                         d_x_tok.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_qsa_q.size()), ref_qsa_q, 1e-4f);

    check_close("moe_gate", run_vec_op([&](float* out) {
        adapter.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::MoeGate,
                         d_x_tok.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_gate.size()), ref_gate, 1e-4f);

    check_close("sh_down", run_vec_op([&](float* out) {
        adapter.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::ShDown,
                         d_in640.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_sh_down.size()), ref_sh_down, 1e-4f);

    check_close("coda0_gate", run_vec_op([&](float* out) {
        adapter.add_lora(adapter.core_end(), 0, hdr.total_passes, LoopLoraSlot::MoeGate,
                         d_x_tok.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_coda0_gate.size()), ref_coda0_gate, 1e-4f);

    check_close("loop_cd_hidden", run_vec_op([&](float* out) {
        adapter.debug_loop_cd(d_x_cur.as<float>(), d_m_prev.as<float>(), out, hdr.omega, T, nullptr);
    }, ref_loopcd.size()), ref_loopcd, 1e-4f);

    for (auto [blayer, rvec, label] : std::vector<std::tuple<int, std::vector<float>, const char*>>{
             {25, ref_bridge25, "dflash_bridge_25"},
             {35, ref_bridge35, "dflash_bridge_35"},
             {45, ref_bridge45, "dflash_bridge_45"}}) {
        auto d_h = up_f32(x_tok);
        adapter.apply_dflash_bridge(blayer, d_h.as<float>(), T, nullptr);
        TEST_CUDA(cudaDeviceSynchronize());
        std::vector<float> got(rvec.size());
        TEST_CUDA(cudaMemcpy(got.data(), d_h.data(), d_h.size(), cudaMemcpyDeviceToHost));
        check_close(label, got, rvec, 1e-4f);
    }

    {
        auto x_h16 = f32_to_f16_vec(x_tok);
        DeviceBuffer d_x16(x_h16.size() * sizeof(__half));
        TEST_CUDA(cudaMemcpy(d_x16.data(), x_h16.data(), d_x16.size(), cudaMemcpyHostToDevice));
        DeviceBuffer d_y16(ref_qsa_q.size() * sizeof(__half));
        TEST_CUDA(cudaMemset(d_y16.data(), 0, d_y16.size()));
        adapter.add_lora(qsa_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::QsaQ,
                         d_x16.data(), LoopPrec::F16, d_y16.data(), LoopPrec::F16, T, nullptr);
        TEST_CUDA(cudaDeviceSynchronize());
        std::vector<__half> got16(ref_qsa_q.size());
        TEST_CUDA(cudaMemcpy(got16.data(), d_y16.data(), d_y16.size(), cudaMemcpyDeviceToHost));
        check_close("qsa_q_f16_io", f16_to_f32_vec(got16), ref_qsa_q, 2e-3f);
    }

    {
        const int mult = 16;
        const int T64 = T * mult;
        auto d_a64 = up_f32(tile_rows(anchor, T, HCD, mult));
        auto d_m64 = up_f32(tile_rows(m_prev, T, HCD, mult));
        auto d_x64 = up_f32(tile_rows(x_cur, T, HCD, mult));
        auto d_xt64 = up_f32(tile_rows(x_tok, T, D, mult));

        std::printf("[Prefill tiled GEMM (T=%d)]\n", T64);
        check_close("prefill_workspace_entry", run_vec_op([&](float* out) {
            adapter.debug_workspace_entry(d_a64.as<float>(), d_m64.as<float>(), out, hdr.pass_idx, hdr.total_passes, T64, nullptr);
        }, static_cast<std::size_t>(T64) * HCD), tile_rows(ref_entry, T, HCD, mult), 1e-4f);

        check_close("prefill_mixer", run_vec_op([&](float* out) {
            adapter.debug_cross_pass_mixer(hdr.step_gdn, d_x64.as<float>(), d_m64.as<float>(), out, hdr.pass_idx, hdr.total_passes, T64, nullptr);
        }, static_cast<std::size_t>(T64) * HCD), tile_rows(ref_mixer, T, HCD, mult), 1e-4f);

        check_close("prefill_qsa_q", run_vec_op([&](float* out) {
            adapter.add_lora(qsa_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::QsaQ,
                             d_xt64.data(), LoopPrec::F32, out, LoopPrec::F32, T64, nullptr);
        }, static_cast<std::size_t>(T64) * 12288), tile_rows(ref_qsa_q, T, 12288, mult), 1e-4f);
    }

    {
        const int mult = 256;
        const int T1024 = T * mult;
        const std::size_t sb0 = adapter.scratch_bytes();
        auto d_a1024 = up_f32(tile_rows(anchor, T, HCD, mult));
        auto d_m1024 = up_f32(tile_rows(m_prev, T, HCD, mult));
        auto d_x1024 = up_f32(tile_rows(x_cur, T, HCD, mult));
        auto d_xt1024 = up_f32(tile_rows(x_tok, T, D, mult));

        std::printf("[Prefill tiled GEMM + zero-growth (T=%d)]\n", T1024);
        check_close("prefill1024_workspace_entry", run_vec_op([&](float* out) {
            adapter.debug_workspace_entry(d_a1024.as<float>(), d_m1024.as<float>(), out, hdr.pass_idx, hdr.total_passes, T1024, nullptr);
        }, static_cast<std::size_t>(T1024) * HCD), tile_rows(ref_entry, T, HCD, mult), 1e-4f);

        check_close("prefill1024_mixer", run_vec_op([&](float* out) {
            adapter.debug_cross_pass_mixer(hdr.step_gdn, d_x1024.as<float>(), d_m1024.as<float>(), out, hdr.pass_idx, hdr.total_passes, T1024, nullptr);
        }, static_cast<std::size_t>(T1024) * HCD), tile_rows(ref_mixer, T, HCD, mult), 1e-4f);

        check_close("prefill1024_qsa_q", run_vec_op([&](float* out) {
            adapter.add_lora(qsa_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::QsaQ,
                             d_xt1024.data(), LoopPrec::F32, out, LoopPrec::F32, T1024, nullptr);
        }, static_cast<std::size_t>(T1024) * 12288), tile_rows(ref_qsa_q, T, 12288, mult), 1e-4f);

        if (adapter.scratch_bytes() != sb0) {
            std::fprintf(stderr, "RED: scratch grew during T=%d prefill (%zu -> %zu bytes)\n",
                         T1024, sb0, adapter.scratch_bytes());
            return 1;
        }
        std::printf("  %-32s PASS (scratch steady at %.1f MiB)\n", "prefill1024_zero_growth", sb0 / (1024.0 * 1024.0));
    }

    std::printf("[Native TP2 sharding equivalence]\n");
    TpShard tp0{0, 2, false, true}, tp1{1, 2, false, true};
    LoopAdapter ad0, ad1;
    ad0.load(ckpt_path, cfg, &tp0);
    ad1.load(ckpt_path, cfg, &tp1);
    auto d_in_r0 = up_f32(permute_in6144_to_local(in6144, T, 0, 2));
    auto d_in_r1 = up_f32(permute_in6144_to_local(in6144, T, 1, 2));

    auto qkv_r0 = run_vec_op([&](float* out) {
        ad0.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::GdnQkv, d_x_tok.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, static_cast<std::size_t>(T) * 5120);
    auto qkv_r1 = run_vec_op([&](float* out) {
        ad1.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::GdnQkv, d_x_tok.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, static_cast<std::size_t>(T) * 5120);
    check_close("tp2_gdn_qkv_r0", qkv_r0, upload_and_read_tile_qkv_ref(ref_qkv, T, 0, 2), 1e-4f);
    check_close("tp2_gdn_qkv_r1", qkv_r1, upload_and_read_tile_qkv_ref(ref_qkv, T, 1, 2), 1e-4f);

    auto out_r0 = run_vec_op([&](float* out) {
        ad0.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::GdnOut, d_in_r0.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_gdn_out.size());
    auto out_r1 = run_vec_op([&](float* out) {
        ad1.add_lora(gdn_layer, hdr.pass_idx, hdr.total_passes, LoopLoraSlot::GdnOut, d_in_r1.data(), LoopPrec::F32, out, LoopPrec::F32, T, nullptr);
    }, ref_gdn_out.size());
    std::vector<float> out_sum(out_r0.size());
    for (std::size_t i = 0; i < out_sum.size(); ++i) out_sum[i] = out_r0[i] + out_r1[i];
    check_close("tp2_gdn_out_r0+r1", out_sum, ref_gdn_out, 1e-4f);

    std::printf("ALL loop_adapter_test checks PASSED.\n");
    return 0;
}
