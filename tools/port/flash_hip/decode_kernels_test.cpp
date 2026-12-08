#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "artifact/gguf_reader.h"
#include "slgguf/kernels/native_mmvq.hpp"
#include "dense_decode.h"
#include "bench_flush.h"
#include "kernels.h"

namespace bk = slgguf::kernels;
namespace nf = starlight::flash_next;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

static void* g_flush = nullptr;
static const std::size_t kFlushBytes = std::size_t(256) << 20;

template <class F> static double time_cold(hipStream_t st, int reps, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(st);
        CK(hipEventRecord(e0, st));
        fn();
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(double(ms) * 1000.0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class P, class F> static double time_cold_x(hipStream_t st, int reps, P&& prep, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(st);
        prep();
        CK(hipEventRecord(e0, st));
        fn();
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(double(ms) * 1000.0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s GGUF_SHARD1 [--reps R] [--maxshapes N]\n", argv[0]); return 2; }
    int reps = 20, maxshapes = 12;
    double floor_inject = -1.0;
    double floor_router_tile = -1.0;
    double floor_ab = -1.0;
    std::string only;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--reps") reps = std::atoi(argv[i + 1]);
        else if (a == "--maxshapes") maxshapes = std::atoi(argv[i + 1]);
        else if (a == "--only") only = argv[i + 1];
        else if (a == "--floor-alpha-beta-us") floor_ab = std::atof(argv[i + 1]);
        else if (a == "--floor-router-tile-us") floor_router_tile = std::atof(argv[i + 1]);
        else if (a == "--floor-inject-us") floor_inject = std::atof(argv[i + 1]);
    }
    auto model = starlight::artifact::GgufModel::open_split(argv[1]);
    if (argc >= 4 && std::string(argv[2]) == "--list") {
        for (const auto& t : model.tensors())
            if (t.name.rfind(argv[3], 0) == 0) {
                std::printf("%-44s %-8s", t.name.c_str(), t.type_name.c_str());
                for (auto d : t.dims) std::printf(" %llu", (unsigned long long)d);
                std::printf("   %.2f MB\n", double(t.nbytes) / 1e6);
            }
        return 0;
    }
    hipStream_t st;
    CK(hipStreamCreate(&st));
    CK(hipMalloc(&g_flush, kFlushBytes));
    bench_flush_init();
    int fails = 0;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.f, 1.f);

    auto alphabeta_section = [&]() {
        const auto* ta = model.find("blk.0.ssm_alpha.weight");
        const auto* tb = model.find("blk.0.ssm_beta.weight");
        std::printf("== gdn alpha/beta fused vs two gemv_bf16\n");
        if (!ta || !tb) {
            std::printf("  blk.0.ssm_alpha/beta not found (names differ?)\n");
            for (const auto& t : model.tensors()) if (t.name.find("blk.0.") == 0) std::printf("    %s %s [%llu x %llu]\n", t.name.c_str(), t.type_name.c_str(), (unsigned long long)t.dims[0], t.dims.size() > 1 ? (unsigned long long)t.dims[1] : 1ULL);
        } else {
            const int D = int(ta->dims[0]), Hv = int(ta->rows());
            std::printf("  alpha %s [%d x %d]  beta %s\n", ta->type_name.c_str(), D, Hv, tb->type_name.c_str());
            auto* d_a = dalloc<std::uint16_t>(ta->nbytes / 2);
            auto* d_b = dalloc<std::uint16_t>(tb->nbytes / 2);
            CK(hipMemcpy(d_a, ta->data, ta->nbytes, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_b, tb->data, tb->nbytes, hipMemcpyHostToDevice));
            std::vector<float> xh(std::size_t(8) * D);
            for (auto& v : xh) v = nd(rng);
            auto* d_x = dalloc<float>(xh.size());
            CK(hipMemcpy(d_x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
            auto* d_ga0 = dalloc<float>(8 * Hv); auto* d_gb0 = dalloc<float>(8 * Hv);
            auto* d_ga1 = dalloc<float>(8 * Hv); auto* d_gb1 = dalloc<float>(8 * Hv);
            auto* d_ga2 = dalloc<float>(8 * Hv); auto* d_gb2 = dalloc<float>(8 * Hv);
            double t_at4 = -1.0;
            for (int T : {1, 2, 3, 4, 8}) {
                nf::k::gemv_bf16(d_a, d_x, d_ga0, D, Hv, T, 1.f, nf::k::Act::None, st);
                nf::k::gemv_bf16(d_b, d_x, d_gb0, D, Hv, T, 1.f, nf::k::Act::None, st);
                nf::k::gdn_alpha_beta_fused_bf16(d_a, d_b, d_x, d_ga1, d_gb1, D, Hv, T, st);
                CK(hipStreamSynchronize(st));
                std::vector<float> a0(std::size_t(T) * Hv), a1(a0.size()), b0(a0.size()), b1(a0.size());
                CK(hipMemcpy(a0.data(), d_ga0, a0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(a1.data(), d_ga1, a0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(b0.data(), d_gb0, a0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(b1.data(), d_gb1, a0.size() * 4, hipMemcpyDeviceToHost));
                double worst = 0;
                std::size_t bit = 0;
                for (std::size_t i = 0; i < a0.size(); ++i) {
                    worst = std::max({worst, std::fabs(double(a0[i]) - double(a1[i])) / (std::fabs(double(a0[i])) + 1e-3), std::fabs(double(b0[i]) - double(b1[i])) / (std::fabs(double(b0[i])) + 1e-3)});
                    if (std::memcmp(&a0[i], &a1[i], 4) || std::memcmp(&b0[i], &b1[i], 4)) ++bit;
                }
                const double t_old = time_cold(st, reps, [&] {
                    nf::k::gemv_bf16(d_a, d_x, d_ga0, D, Hv, T, 1.f, nf::k::Act::None, st);
                    nf::k::gemv_bf16(d_b, d_x, d_gb0, D, Hv, T, 1.f, nf::k::Act::None, st);
                });
                const double t_new = time_cold(st, reps, [&] { nf::k::gdn_alpha_beta_fused_bf16(d_a, d_b, d_x, d_ga1, d_gb1, D, Hv, T, st); });
                std::printf("  T=%d worst-rel %.2e bit-different %zu/%zu | two gemv %.1f us  fused %.1f us  x%.2f\n", T, worst, bit, 2 * a0.size(), t_old, t_new, t_old / t_new);
                if (worst > 1e-3) ++fails;
                if (T == 4) t_at4 = t_new;
                if (D == 2560) {
                    const bool launched = nf::k::dense_gemv_bf16_x2_2560(d_a, d_b, d_x, d_ga2, d_gb2, Hv, Hv, T, st);
                    CK(hipStreamSynchronize(st));
                    std::vector<float> a2(a0.size()), b2(a0.size());
                    CK(hipMemcpy(a2.data(), d_ga2, a0.size() * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(b2.data(), d_gb2, a0.size() * 4, hipMemcpyDeviceToHost));
                    std::size_t bitx = 0, bitf = 0;
                    for (std::size_t i = 0; i < a0.size(); ++i) {
                        if (std::memcmp(&a0[i], &a2[i], 4) || std::memcmp(&b0[i], &b2[i], 4)) ++bitx;
                        if (std::memcmp(&a1[i], &a2[i], 4) || std::memcmp(&b1[i], &b2[i], 4)) ++bitf;
                    }
                    const double t_x2 = time_cold(st, reps, [&] { nf::k::dense_gemv_bf16_x2_2560(d_a, d_b, d_x, d_ga2, d_gb2, Hv, Hv, T, st); });
                    std::printf("  T=%d x2 gemv (loads first) launched %d, bit-different from the two gemv %zu/%zu, from the fused kernel %zu/%zu | %.1f us  (fused %.1f us: x%.2f)\n", T, launched ? 1 : 0, bitx, 2 * a0.size(), bitf, 2 * a0.size(), t_x2, t_new, t_new / t_x2);
                    if (!launched || bitx != 0) ++fails;
                }
            }
            if (floor_ab > 0.0) {
                const bool good = t_at4 > 0.0 && t_at4 <= floor_ab;
                std::printf("  %s  SPEED FLOOR: the routed alpha/beta function at T = 4 takes %.1f us cold (floor %.1f us)\n", good ? "GREEN" : "RED  ", t_at4, floor_ab);
                if (!good) ++fails;
            }
        }
    
    };
    if (only == "alphabeta") {
        alphabeta_section();
        std::printf("RESULT %s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
        return fails ? 1 : 0;
    }

    {
        std::printf("== router_gemv_topk (K6): GEMV + top-k in one launch == the two launches, bits (NE 512, D 2560)\n");
        const int NE = 512, D = 2560;
        const bool fault = std::getenv("RFUSE_FAULT") != nullptr;
        auto bf16 = [](float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return static_cast<std::uint16_t>(u >> 16); };
        std::vector<std::uint16_t> wh(std::size_t(NE + 1) * D);
        for (auto& v : wh) v = bf16(nd(rng) * 0.04f);
        auto* d_W = dalloc<std::uint16_t>(wh.size());
        CK(hipMemcpy(d_W, wh.data(), wh.size() * 2, hipMemcpyHostToDevice));
        const std::uint16_t* W0 = d_W;
        const std::uint16_t* W1 = d_W + std::size_t(NE) * D;
        auto* d_done = dalloc<unsigned>(16);
        std::vector<unsigned> done_init(16, fault ? 0x7FFFFF00u : 0u);
        CK(hipMemcpy(d_done, done_init.data(), 64, hipMemcpyHostToDevice));
        auto* d_x = dalloc<float>(std::size_t(8) * D);
        auto* d_y0r = dalloc<float>(std::size_t(8) * NE); auto* d_y0f = dalloc<float>(std::size_t(8) * NE);
        auto* d_y1r = dalloc<float>(8); auto* d_y1f = dalloc<float>(8);
        auto* d_ir = dalloc<std::int32_t>(8 * 16); auto* d_if = dalloc<std::int32_t>(8 * 16);
        auto* d_wr = dalloc<float>(8 * 16); auto* d_wf = dalloc<float>(8 * 16);
        auto* d_hr = dalloc<std::int32_t>(8 * 16); auto* d_hf = dalloc<std::int32_t>(8 * 16);
        std::size_t cells = 0, bad_cells = 0, own_cells = 0, own_bad = 0;
        const bool own_fault = std::getenv("RFUSE_OWN_FAULT") != nullptr;
        std::vector<int> tile_arms = {0};
        const bool tile_mutant = std::getenv("RFUSE_TILE_MUTANT") != nullptr;
        std::size_t tile_cells = 0, tile_bad = 0, tile_mut_cells = 0, tile_mut_bad = 0;
        for (const int tsel : tile_arms) {
        for (int mode = 0; mode < 4; ++mode) {
            for (int T : {1, 2, 3, 4, 5, 8}) {
                for (int trial = 0; trial < 5; ++trial) {
                    const int K = mode >= 2 ? 6 : 10;
                    const bool x2 = mode < 2;
                    std::vector<float> xh(std::size_t(T) * D);
                    for (auto& v : xh) v = nd(rng) * (trial == 0 ? 0.5f : trial == 1 ? 1.f : trial == 2 ? 2.f : 4.f);
                    CK(hipMemcpy(d_x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
                    std::vector<std::uint32_t> bits(16, 0u);
                    for (int i = 0; i < NE; ++i) if (rng() % 3 == 0) bits[i >> 5] |= 1u << (i & 31);
                    const float beta = 1.f + 0.35f * float(1 + trial % 3);
                    const int keep = (trial + K) % 3 == 0 ? 0 : (trial + K) % 3 == 1 ? 3 : 20;
                    const std::int32_t tag = (0x2A5A + 7 * trial + T) << 12;
                    CK(hipMemset(d_hr, 0, 8 * 16 * 4));
                    if (x2) nf::k::dense_gemv_bf16_x2_2560(W0, W1, d_x, d_y0r, d_y1r, NE, 1, T, st);
                    else nf::k::dense_gemv_bf16_2560(W0, d_x, d_y0r, NE, T, st);
                    if (mode == 1) nf::k::router_topk_wave_car(d_y0r, d_ir, d_wr, T, NE, K, st, d_hr, tag, bits.data(), beta, keep);
                    else if (mode == 3) { static const std::uint32_t none[16] = {}; nf::k::router_topk_wave_car(d_y0r, d_ir, d_wr, T, NE, K, st, d_hr, tag, none, 1.f, K, nullptr, 1); }
                    else nf::k::router_topk_wave(d_y0r, d_ir, d_wr, T, NE, K, st, d_hr, tag);
                    bool ran = true;
                    for (int rep = 0; rep < 3; ++rep) {
                        CK(hipMemset(d_y0f, 0xFF, std::size_t(8) * NE * 4));
                        CK(hipMemset(d_y1f, 0xFF, 8 * 4));
                        CK(hipMemset(d_if, 0xFF, 8 * 16 * 4));
                        CK(hipMemset(d_wf, 0xFF, 8 * 16 * 4));
                        CK(hipMemset(d_hf, 0, 8 * 16 * 4));
                        ran = nf::k::router_gemv_topk(W0, x2 ? W1 : nullptr, d_x, d_y0f, x2 ? d_y1f : nullptr, NE, x2 ? 1 : 0, T, d_if, d_wf, K, st, d_hf, tag, mode == 1 ? bits.data() : nullptr, beta, keep, nullptr,
                                                      mode == 3 ? 1 : 0, d_done + (x2 ? 0 : 8)) && ran;
                        if (rep < 2) CK(hipStreamSynchronize(st));
                    }
                    CK(hipStreamSynchronize(st));
                    auto fetch = [&](const void* d, std::size_t n) { std::vector<std::uint8_t> v(n); CK(hipMemcpy(v.data(), d, n, hipMemcpyDeviceToHost)); return v; };
                    const std::size_t nl = std::size_t(T) * NE * 4, nk = std::size_t(T) * K * 4;
                    const bool b_logit = fetch(d_y0r, nl) != fetch(d_y0f, nl);
                    const bool b_gate = x2 && fetch(d_y1r, std::size_t(T) * 4) != fetch(d_y1f, std::size_t(T) * 4);
                    const bool b_ids = fetch(d_ir, nk) != fetch(d_if, nk);
                    const bool b_w = fetch(d_wr, nk) != fetch(d_wf, nk);
                    const bool b_host = fetch(d_hr, nk) != fetch(d_hf, nk);
                    const bool tiled = false, mutcell = false;
                    if (mutcell) {
                        ++tile_mut_cells;
                        tile_mut_bad += b_logit;
                    } else {
                        ++cells;
                        tile_cells += tiled;
                        if (!ran || b_logit || b_gate || b_ids || b_w || b_host) {
                            ++bad_cells;
                            tile_bad += tiled;
                            if (bad_cells <= 12) std::printf("  mode %d T=%d trial %d K=%d tile %d: ran %d | differ: logits %d gate %d ids %d weights %d host words %d\n", mode, T, trial, K, tsel, ran, b_logit, b_gate, b_ids, b_w, b_host);
                        }
                    }
                }
            }
        }
        }
        std::vector<unsigned> done_end(16);
        CK(hipMemcpy(done_end.data(), d_done, 64, hipMemcpyDeviceToHost));
        unsigned nonzero = 0;
        for (unsigned v : done_end) nonzero += v != 0;
        const bool dirty = !fault && nonzero;
        std::printf("  %zu cells, %zu differ; counters left non-zero: %u of 16%s\n", cells, bad_cells, nonzero, fault ? " (fault arm: not checked)" : "");
        std::printf("  ownership fold: %zu cells, %zu differ%s\n", own_cells, own_bad, own_fault ? " (RED arm: at least 90 % of the cells must differ)" : "");
        if (bad_cells || dirty) ++fails;
        if (own_fault ? own_bad * 10 < own_cells * 9 : own_bad) ++fails;
        hipFree(d_W); hipFree(d_done); hipFree(d_x); hipFree(d_y0r); hipFree(d_y0f); hipFree(d_y1r); hipFree(d_y1f); hipFree(d_ir); hipFree(d_if); hipFree(d_wr); hipFree(d_wf); hipFree(d_hr); hipFree(d_hf);
        if (only == "routerfuse") {
            std::printf("RESULT %s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
            return fails ? 1 : 0;
        }
    }



    {
        std::printf("== router_topk_wave_car: beta 1 / keep >= K == router_topk_wave (bits), beta > 1 vs a CPU greedy reference of the rule (NE 512)\n");
        const int NE = 512;
        std::size_t cells = 0, bad_cells = 0;
        for (int K : {10, 16, 1}) {
            for (int T : {1, 4, 8}) {
                for (int trial = 0; trial < 7; ++trial) {
                    std::vector<float> lg(std::size_t(T) * NE);
                    for (auto& v : lg) v = nd(rng) * (trial == 0 ? 0.5f : trial == 1 ? 1.f : trial == 2 ? 2.f : 4.f);
                    if (trial == 3) for (int t = 0; t < T; ++t) { lg[std::size_t(t) * NE + 7] = lg[std::size_t(t) * NE + 300] = 9.f; lg[std::size_t(t) * NE + 40] = lg[std::size_t(t) * NE + 41] = 9.f; }
                    if (trial == 4) for (auto& v : lg) v = 1.25f;
                    std::vector<std::uint8_t> res(NE);
                    for (int i = 0; i < NE; ++i) res[i] = (trial == 6) ? 0 : (rng() % 3 == 0);
                    auto* d_l = dalloc<float>(lg.size());
                    CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
                    auto pack_bits = [&](const std::vector<std::uint8_t>& m) {
                        std::vector<std::uint32_t> b(16, 0u);
                        for (int i = 0; i < NE; ++i) if (m[i]) b[i >> 5] |= 1u << (i & 31);
                        return b;
                    };
                    const std::vector<std::uint32_t> bits_true = pack_bits(res);
                    std::vector<std::uint8_t> res_seen = res;
                    if (std::getenv("CAR_FAULT")) for (auto& b : res_seen) b = b ? 0 : 1;
                    const std::vector<std::uint32_t> bits_seen = pack_bits(res_seen);
                    auto* d_i0 = dalloc<std::int32_t>(T * K);
                    auto* d_i1 = dalloc<std::int32_t>(T * K);
                    auto* d_i2 = dalloc<std::int32_t>(T * K);
                    auto* d_w0 = dalloc<float>(T * K);
                    auto* d_w1 = dalloc<float>(T * K);
                    auto* d_w2 = dalloc<float>(T * K);
                    auto* d_h = dalloc<std::int32_t>(T * K);
                    CK(hipMemset(d_h, 0, T * K * 4));
                    const float beta = 1.f + float(trial % 4) * 0.35f + (trial == 5 ? 3.f : 0.f);
                    const int keep = (trial + K) % 3 == 0 ? 0 : (trial + K) % 3 == 1 ? 3 : 20;
                    nf::k::router_topk_wave(d_l, d_i0, d_w0, T, NE, K, st);
                    const bool ran1 = nf::k::router_topk_wave_car(d_l, d_i1, d_w1, T, NE, K, st, d_h, 0x5A5A5 << 12, bits_true.data(), 1.f, keep);
                    const bool ran2 = nf::k::router_topk_wave_car(d_l, d_i2, d_w2, T, NE, K, st, nullptr, 0, bits_seen.data(), beta, keep);
                    CK(hipStreamSynchronize(st));
                    std::vector<std::int32_t> i0(T * K), i1(T * K), i2(T * K), ih(T * K);
                    std::vector<float> w0(T * K), w1(T * K), w2(T * K);
                    CK(hipMemcpy(i0.data(), d_i0, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(i1.data(), d_i1, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(i2.data(), d_i2, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(ih.data(), d_h, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w0.data(), d_w0, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w1.data(), d_w1, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w2.data(), d_w2, T * K * 4, hipMemcpyDeviceToHost));
                    int bad_a = 0, bad_set = 0, bad_w = 0, bad_h = 0;
                    for (int i = 0; i < T * K; ++i) {
                        bad_a += (i0[i] != i1[i]) || std::memcmp(&w0[i], &w1[i], 4) != 0;
                        bad_h += ih[i] != (i1[i] | (0x5A5A5 << 12));
                    }
                    for (int t = 0; t < T; ++t) {
                        double mx = -1e300;
                        for (int i = 0; i < NE; ++i) mx = std::max(mx, double(lg[std::size_t(t) * NE + i]));
                        std::vector<double> p(NE);
                        double sm = 0;
                        for (int i = 0; i < NE; ++i) { p[i] = std::exp(double(lg[std::size_t(t) * NE + i]) - mx); sm += p[i]; }
                        for (auto& v : p) v /= sm;
                        std::vector<char> chosen(NE, 0);
                        double psum = 0;
                        for (int k = 0; k < K; ++k) {
                            const int e = i2[std::size_t(t) * K + k];
                            if (e < 0 || e >= NE || chosen[e]) { ++bad_set; continue; }
                            auto score = [&](int i) { return (k < keep || !res[i]) ? p[i] : p[i] * double(beta); };
                            double best = -1.0;
                            for (int i = 0; i < NE; ++i) if (!chosen[i]) best = std::max(best, score(i));
                            if (score(e) < best * (1.0 - 2e-5)) ++bad_set;
                            chosen[e] = 1;
                            psum += p[e];
                        }
                        for (int k = 0; k < K; ++k) {
                            const int e = i2[std::size_t(t) * K + k];
                            if (e < 0 || e >= NE) continue;
                            const double want = p[e] / psum;
                            if (std::fabs(double(w2[std::size_t(t) * K + k]) - want) > 2e-5 * std::max(want, 1e-12) + 1e-30) ++bad_w;
                        }
                        if (trial == 6 || keep >= K) {
                            for (int k = 0; k < K; ++k) bad_a += (i0[std::size_t(t) * K + k] != i2[std::size_t(t) * K + k]) || std::memcmp(&w0[std::size_t(t) * K + k], &w2[std::size_t(t) * K + k], 4) != 0;
                        }
                    }
                    ++cells;
                    if (!ran1 || !ran2 || bad_a || bad_set || bad_w || bad_h) {
                        ++bad_cells;
                        std::printf("  K=%d T=%d trial %d beta %.2f: ran %d/%d | beta-1 bit differences %d host mirror wrong %d | chosen set wrong %d weights wrong %d\n", K, T, trial, double(beta), ran1, ran2, bad_a, bad_h, bad_set, bad_w);
                    }
                    hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_i2); hipFree(d_w0); hipFree(d_w1); hipFree(d_w2); hipFree(d_h);
                }
            }
        }
        std::printf("  %zu cells, %zu differ\n", cells, bad_cells);
        if (bad_cells) ++fails;
    }
    {
        std::printf("== router_topk_wave_car conf: ids == router_topk_wave, tag intact, bits 9..11 = the octave of the true probability (NE 512)\n");
        const int NE = 512;
        const bool fault = std::getenv("CONF_FAULT") != nullptr;
        std::size_t cells = 0, bad_cells = 0, checked = 0;
        const std::vector<std::uint32_t> zero_bits(16, 0u);
        for (int K : {8, 10, 16}) {
            for (int T : {1, 4}) {
                for (int trial = 0; trial < 5; ++trial) {
                    std::vector<float> lg(std::size_t(T) * NE);
                    for (auto& v : lg) v = nd(rng) * (trial == 0 ? 0.5f : trial == 1 ? 1.f : trial == 2 ? 2.f : trial == 3 ? 3.f : 4.f);
                    auto* d_l = dalloc<float>(lg.size());
                    CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
                    auto* d_i0 = dalloc<std::int32_t>(T * K);
                    auto* d_i1 = dalloc<std::int32_t>(T * K);
                    auto* d_w0 = dalloc<float>(T * K);
                    auto* d_w1 = dalloc<float>(T * K);
                    auto* d_h = dalloc<std::int32_t>(T * K);
                    CK(hipMemset(d_h, 0, T * K * 4));
                    const std::int32_t tag = 0x2C3C3;
                    nf::k::router_topk_wave(d_l, d_i0, d_w0, T, NE, K, st);
                    const bool ran = nf::k::router_topk_wave_car(d_l, d_i1, d_w1, T, NE, K, st, d_h, tag << 12, zero_bits.data(), 1.f, K, nullptr, fault ? 0 : 1);
                    CK(hipStreamSynchronize(st));
                    std::vector<std::int32_t> i0(T * K), i1(T * K), ih(T * K);
                    std::vector<float> w0(T * K), w1(T * K);
                    CK(hipMemcpy(i0.data(), d_i0, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(i1.data(), d_i1, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w0.data(), d_w0, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w1.data(), d_w1, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(ih.data(), d_h, T * K * 4, hipMemcpyDeviceToHost));
                    int bad_plain = 0, bad_word = 0, bad_oct = 0;
                    for (int t = 0; t < T; ++t) {
                        double mx = -1e300;
                        for (int i = 0; i < NE; ++i) mx = std::max(mx, double(lg[std::size_t(t) * NE + i]));
                        std::vector<double> p(NE);
                        double sm = 0;
                        for (int i = 0; i < NE; ++i) { p[i] = std::exp(double(lg[std::size_t(t) * NE + i]) - mx); sm += p[i]; }
                        for (auto& v : p) v /= sm;
                        for (int k = 0; k < K; ++k) {
                            const std::size_t i = std::size_t(t) * K + k;
                            bad_plain += (i0[i] != i1[i]) || std::memcmp(&w0[i], &w1[i], 4) != 0;
                            const std::int32_t wd = ih[i];
                            if ((wd & ~0xFFF) != (tag << 12) || (wd & 0x1FF) != i0[i]) { ++bad_word; continue; }
                            const double lp = -std::log2(p[std::size_t(i0[i])]);
                            const double fr = lp - std::floor(lp);
                            if (fr < 2e-4 || fr > 1.0 - 2e-4) continue;
                            const int want = std::min(7, std::max(0, int(std::floor(lp)) - 1));
                            ++checked;
                            if (((wd >> 9) & 7) != want) ++bad_oct;
                        }
                    }
                    ++cells;
                    if (!ran || bad_plain || bad_word || bad_oct) {
                        ++bad_cells;
                        std::printf("  K=%d T=%d trial %d: ran %d | ids/weights differ from the plain router %d, word (tag / id bits) wrong %d, octave wrong %d\n", K, T, trial, ran, bad_plain, bad_word, bad_oct);
                    }
                    hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_w0); hipFree(d_w1); hipFree(d_h);
                }
            }
        }
        std::printf("  %zu cells (%zu octave checks), %zu differ\n", cells, checked, bad_cells);
        if (bad_cells) ++fails;
    }
    if (std::getenv("DK_TIME")) {
        std::printf("== router launch timing (NE 512, K 10): router_topk_wave vs router_topk_wave_car, us per launch (chained = 2000 back-to-back; alone = median of one cold launch)\n");
        const int NE = 512, K = 10;
        std::vector<std::uint32_t> bits(16);
        for (auto& b : bits) b = std::uint32_t(rng());
        for (int T : {1, 2, 4}) {
            std::vector<float> lg(std::size_t(T) * NE);
            for (auto& v : lg) v = nd(rng) * 2.f;
            auto* d_l = dalloc<float>(lg.size());
            CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
            auto* d_i = dalloc<std::int32_t>(T * K);
            auto* d_w = dalloc<float>(T * K);
            auto chained = [&](auto&& launch) {
                hipEvent_t e0, e1;
                CK(hipEventCreate(&e0));
                CK(hipEventCreate(&e1));
                for (int i = 0; i < 300; ++i) launch();
                CK(hipStreamSynchronize(st));
                CK(hipEventRecord(e0, st));
                for (int i = 0; i < 2000; ++i) launch();
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float ms = 0;
                CK(hipEventElapsedTime(&ms, e0, e1));
                return double(ms) * 1000.0 / 2000.0;
            };
            auto plain = [&] { nf::k::router_topk_wave(d_l, d_i, d_w, T, NE, K, st); };
            auto car10 = [&] { nf::k::router_topk_wave_car(d_l, d_i, d_w, T, NE, K, st, nullptr, 0, bits.data(), 1.6487f, 10); };
            auto car3 = [&] { nf::k::router_topk_wave_car(d_l, d_i, d_w, T, NE, K, st, nullptr, 0, bits.data(), 1.6487f, 3); };
            double cp = 0, c10 = 0, c3 = 0;
            for (int round = 0; round < 3; ++round) { cp += chained(plain); c10 += chained(car10); c3 += chained(car3); }
            const double ap = time_cold(st, 60, plain), a10 = time_cold(st, 60, car10), a3 = time_cold(st, 60, car3);
            std::printf("  T=%d  chained: plain %.2f | car keep10 %.2f | car keep3 %.2f   alone: plain %.2f | car keep10 %.2f | car keep3 %.2f\n", T, cp / 3, c10 / 3, c3 / 3, ap, a10, a3);
            hipFree(d_l); hipFree(d_i); hipFree(d_w);
        }
    }
    if (std::getenv("DK_ONLY") && std::string(std::getenv("DK_ONLY")) == "car") {
        std::printf("%s\n", fails ? "CAR CELL: FAIL" : "CAR CELL: PASS");
        return fails ? 1 : 0;
    }

    {
        std::map<std::uint64_t, const starlight::artifact::GgufTensorInfo*> by_rows;
        for (const auto& t : model.tensors())
            if (t.type_id == 23 && t.dims.size() == 2 && t.dims[0] == 2560 && t.data) by_rows.emplace(t.rows(), &t);
        std::printf("== IQ4_XS (n_in 2560): %zu distinct shapes\n", by_rows.size());
        int shown = 0;
        double sum_old = 0, sum_new = 0;
        for (const auto& kv : by_rows) {
            if (shown++ >= maxshapes) break;
            const auto* t = kv.second;
            const int n_in = 2560, n_out = int(kv.first);
            const std::size_t wb = t->nbytes;
            auto* d_w = dalloc<std::uint8_t>(wb);
            CK(hipMemcpy(d_w, t->data, wb, hipMemcpyHostToDevice));
            std::vector<float> xh(std::size_t(8) * n_in);
            for (auto& v : xh) v = nd(rng);
            auto* d_x = dalloc<float>(xh.size());
            CK(hipMemcpy(d_x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
            const std::size_t q8b = bk::native_q8_1_bytes(n_in, 8);
            auto* d_q8 = dalloc<std::uint8_t>(q8b);
            auto* d_y0 = dalloc<float>(std::size_t(8) * n_out);
            auto* d_y1 = dalloc<float>(std::size_t(8) * n_out);
            for (int T : {1, 2, 4, 8}) {
                bk::native_quantize_q8_1(d_x, d_q8, n_in, T, st);
                CK(hipMemsetAsync(d_y0, 0, std::size_t(8) * n_out * 4, st));
                CK(hipMemsetAsync(d_y1, 0xff, std::size_t(8) * n_out * 4, st));
                bk::native_mmvq(23, d_w, d_q8, d_y0, n_in, n_out, T, st);
                const bool ok_launch = nf::k::dense_iq4_xs_mmvq(d_w, d_q8, d_y1, n_in, n_out, T, st);
                CK(hipStreamSynchronize(st));
                std::vector<float> y0(std::size_t(T) * n_out), y1(y0.size());
                CK(hipMemcpy(y0.data(), d_y0, y0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(y1.data(), d_y1, y1.size() * 4, hipMemcpyDeviceToHost));
                std::size_t bad = 0;
                double worst = 0;
                for (std::size_t i = 0; i < y0.size(); ++i) {
                    if (std::memcmp(&y0[i], &y1[i], 4) != 0) ++bad;
                    const double d = std::fabs(double(y0[i]) - double(y1[i])) / (std::fabs(double(y0[i])) + 1e-3);
                    worst = std::max(worst, d);
                }
                if (std::getenv("DK_DUMP") && T == 1 && shown == 1) {
                    for (int i = 0; i < 12; ++i) std::printf("    row %d  old % .6f  new % .6f\n", i, y0[i], y1[i]);
                }
                const double t_old = time_cold(st, reps, [&] { bk::native_mmvq(23, d_w, d_q8, d_y0, n_in, n_out, T, st); });
                const double t_new = time_cold(st, reps, [&] { nf::k::dense_iq4_xs_mmvq(d_w, d_q8, d_y1, n_in, n_out, T, st); });
                if (T == 1) { sum_old += t_old; sum_new += t_new; }
                std::printf("  n_out %6d T=%d  launch %s  bit-different %zu/%zu  worst-rel %.2e | old %7.1f us (%6.1f GB/s)  new %7.1f us (%6.1f GB/s)  x%.2f\n", n_out, T, ok_launch ? "ok" : "REFUSED", bad, y0.size(), worst,
                            t_old, double(wb) / t_old / 1e3, t_new, double(wb) / t_new / 1e3, t_old / t_new);
                if (worst > 1e-3 || !ok_launch) ++fails;
            }
            hipFree(d_w); hipFree(d_x); hipFree(d_q8); hipFree(d_y0); hipFree(d_y1);
        }
        std::printf("  T=1 sum over the shapes: old %.1f us  new %.1f us  x%.2f\n", sum_old, sum_new, sum_old / std::max(sum_new, 1e-9));
    }

    {
        std::map<std::pair<std::uint64_t, std::uint64_t>, const starlight::artifact::GgufTensorInfo*> shapes;
        for (const auto& t : model.tensors())
            if (t.type_id == 20 && t.dims.size() == 2 && t.dims[0] % 32 == 0 && t.dims[0] / 32 <= 64 && t.data) shapes.emplace(std::make_pair(std::uint64_t(t.dims[0]), t.rows()), &t);
        std::printf("== IQ4_NL dense mat-vec (n_in <= 2048): %zu distinct shapes  (STARLIGHT_FN_IQ4NL_RPW=%s)\n", shapes.size(), std::getenv("STARLIGHT_FN_IQ4NL_RPW") ? std::getenv("STARLIGHT_FN_IQ4NL_RPW") : "1");
        for (const auto& kv : shapes) {
            const auto* t = kv.second;
            const int n_in = int(kv.first.first), n_out = int(kv.first.second);
            const std::size_t wb = t->nbytes;
            auto* d_w = dalloc<std::uint8_t>(wb);
            CK(hipMemcpy(d_w, t->data, wb, hipMemcpyHostToDevice));
            std::vector<float> xh(std::size_t(8) * n_in);
            for (auto& v : xh) v = nd(rng) * 2.f;
            auto* d_x = dalloc<float>(xh.size());
            CK(hipMemcpy(d_x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
            auto* d_q8 = dalloc<std::uint8_t>(bk::native_q8_1_bytes(n_in, 8));
            auto* d_y0 = dalloc<float>(std::size_t(8) * n_out);
            auto* d_y1 = dalloc<float>(std::size_t(8) * n_out);
            for (int T = 1; T <= 8; ++T) {
                bk::native_quantize_q8_1(d_x, d_q8, n_in, T, st);
                CK(hipMemsetAsync(d_y0, 0, std::size_t(8) * n_out * 4, st));
                CK(hipMemsetAsync(d_y1, 0xff, std::size_t(8) * n_out * 4, st));
                bk::native_mmvq(20, d_w, d_q8, d_y0, n_in, n_out, T, st);
                const bool ok_launch = nf::k::dense_iq4_nl_mmvq(d_w, d_q8, d_y1, n_in, n_out, T, st);
                CK(hipStreamSynchronize(st));
                std::vector<float> y0(std::size_t(T) * n_out), y1(y0.size());
                CK(hipMemcpy(y0.data(), d_y0, y0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(y1.data(), d_y1, y1.size() * 4, hipMemcpyDeviceToHost));
                std::size_t bad = 0;
                for (std::size_t i = 0; i < y0.size(); ++i)
                    if (std::memcmp(&y0[i], &y1[i], 4) != 0) ++bad;
                const double t_old = time_cold(st, reps, [&] { bk::native_mmvq(20, d_w, d_q8, d_y0, n_in, n_out, T, st); });
                const double t_new = time_cold(st, reps, [&] { nf::k::dense_iq4_nl_mmvq(d_w, d_q8, d_y1, n_in, n_out, T, st); });
                std::printf("  n_in %5d n_out %6d T=%d  launch %s  bit-different %zu/%zu | old %7.1f us (%6.1f GB/s)  new %7.1f us (%6.1f GB/s)  x%.2f\n", n_in, n_out, T, ok_launch ? "ok" : "REFUSED", bad, y0.size(),
                            t_old, double(wb) / t_old / 1e3, t_new, double(wb) / t_new / 1e3, t_old / t_new);
                if (bad != 0 || !ok_launch) ++fails;
            }
            hipFree(d_w); hipFree(d_x); hipFree(d_q8); hipFree(d_y0); hipFree(d_y1);
        }
    }

    {
        std::printf("== router_topk_fast vs router_topk (NE 512, K 10)\n");
        const int NE = 512, K = 10;
        for (int T : {1, 4, 8}) {
            for (int trial = 0; trial < 4; ++trial) {
                std::vector<float> lg(std::size_t(T) * NE);
                for (auto& v : lg) v = nd(rng) * (trial == 0 ? 0.5f : trial == 1 ? 2.f : trial == 2 ? 4.f : 8.f);
                if (trial == 3) for (int t = 0; t < T; ++t) { lg[std::size_t(t) * NE + 7] = lg[std::size_t(t) * NE + 300] = 9.f; }
                auto* d_l = dalloc<float>(lg.size());
                CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
                auto* d_i0 = dalloc<std::int32_t>(T * K);
                auto* d_i1 = dalloc<std::int32_t>(T * K);
                auto* d_w0 = dalloc<float>(T * K);
                auto* d_w1 = dalloc<float>(T * K);
                nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st);
                nf::k::router_topk_fast(d_l, d_i1, d_w1, T, NE, K, st);
                CK(hipStreamSynchronize(st));
                std::vector<std::int32_t> i0(T * K), i1(T * K);
                std::vector<float> w0(T * K), w1(T * K);
                CK(hipMemcpy(i0.data(), d_i0, T * K * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(i1.data(), d_i1, T * K * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(w0.data(), d_w0, T * K * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(w1.data(), d_w1, T * K * 4, hipMemcpyDeviceToHost));
                int bad_i = 0, bit_w = 0;
                double worst_w = 0;
                for (int i = 0; i < T * K; ++i) {
                    if (i0[i] != i1[i]) ++bad_i;
                    if (std::memcmp(&w0[i], &w1[i], 4) != 0) ++bit_w;
                    worst_w = std::max(worst_w, std::fabs(double(w0[i]) - double(w1[i])));
                }
                double t_old = 0, t_new = 0;
                if (trial == 1) {
                    t_old = time_cold(st, reps, [&] { nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st); });
                    t_new = time_cold(st, reps, [&] { nf::k::router_topk_fast(d_l, d_i1, d_w1, T, NE, K, st); });
                }
                std::printf("  T=%d scale-trial %d: ids differ %d/%d  weights bit-different %d  worst |dw| %.2e", T, trial, bad_i, T * K, bit_w, worst_w);
                if (trial == 1) std::printf("   | old %.1f us  new %.1f us", t_old, t_new);
                std::printf("\n");
                if (bad_i > 0 || worst_w > 1e-6) ++fails;
                hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_w0); hipFree(d_w1);
            }
        }
    }

    {
        std::printf("== router_topk_wave vs router_topk_fast (bits; NE 512)\n");
        const int NE = 512;
        std::size_t cells = 0, bad_cells = 0;
        for (int K : {10, 16, 8, 1}) {
            for (int T : {1, 3, 8}) {
                for (int trial = 0; trial < 7; ++trial) {
                    std::vector<float> lg(std::size_t(T) * NE);
                    for (auto& v : lg) v = nd(rng) * (trial == 0 ? 0.5f : trial == 1 ? 2.f : trial == 2 ? 4.f : 8.f);
                    if (trial == 3) for (int t = 0; t < T; ++t) { lg[std::size_t(t) * NE + 7] = lg[std::size_t(t) * NE + 300] = 9.f; lg[std::size_t(t) * NE + 40] = lg[std::size_t(t) * NE + 41] = 9.f; }
                    if (trial == 4) for (auto& v : lg) v = 1.25f;
                    if (trial == 5) for (int t = 0; t < T; ++t) { for (int i = 0; i < NE; ++i) lg[std::size_t(t) * NE + i] = -300.f; lg[std::size_t(t) * NE + 211] = 0.f; lg[std::size_t(t) * NE + 5] = -1.f; }
                    if (trial == 6) for (int t = 0; t < T; ++t) for (int i = 0; i < NE; ++i) lg[std::size_t(t) * NE + i] = float((i * 37 + t * 11) % 23) * 0.5f;
                    auto* d_l = dalloc<float>(lg.size());
                    CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
                    auto* d_i0 = dalloc<std::int32_t>(T * K);
                    auto* d_i1 = dalloc<std::int32_t>(T * K);
                    auto* d_w0 = dalloc<float>(T * K);
                    auto* d_w1 = dalloc<float>(T * K);
                    auto* d_h = dalloc<std::int32_t>(T * K);
                    CK(hipMemset(d_h, 0, T * K * 4));
                    nf::k::router_topk_fast(d_l, d_i0, d_w0, T, NE, K, st);
                    const bool ran = nf::k::router_topk_wave(d_l, d_i1, d_w1, T, NE, K, st, d_h, 0x5A5A5 << 12);
                    CK(hipStreamSynchronize(st));
                    std::vector<std::int32_t> i0(T * K), i1(T * K), ih(T * K);
                    std::vector<float> w0(T * K), w1(T * K);
                    CK(hipMemcpy(i0.data(), d_i0, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(i1.data(), d_i1, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(ih.data(), d_h, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w0.data(), d_w0, T * K * 4, hipMemcpyDeviceToHost));
                    CK(hipMemcpy(w1.data(), d_w1, T * K * 4, hipMemcpyDeviceToHost));
                    int bad_i = 0, bad_w = 0, bad_h = 0;
                    for (int i = 0; i < T * K; ++i) {
                        bad_i += i0[i] != i1[i];
                        bad_w += std::memcmp(&w0[i], &w1[i], 4) != 0;
                        bad_h += ih[i] != (i1[i] | (0x5A5A5 << 12));
                    }
                    ++cells;
                    if (!ran || bad_i || bad_w || bad_h) {
                        ++bad_cells;
                        std::printf("  K=%d T=%d trial %d: ran %d ids differ %d weights bit-different %d host mirror wrong %d\n", K, T, trial, ran, bad_i, bad_w, bad_h);
                    }
                    hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_w0); hipFree(d_w1); hipFree(d_h);
                }
            }
        }
        std::printf("  %zu cells, %zu differ\n", cells, bad_cells);
        if (bad_cells) ++fails;
        for (int T : {1, 8}) {
            std::vector<float> lg(std::size_t(T) * NE);
            for (auto& v : lg) v = nd(rng) * 2.f;
            auto* d_l = dalloc<float>(lg.size());
            CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
            auto* d_i0 = dalloc<std::int32_t>(T * 10);
            auto* d_w0 = dalloc<float>(T * 10);
            auto* d_h = dalloc<std::int32_t>(T * 10);
            const double t_blk = time_cold(st, reps, [&] { nf::k::router_topk_fast(d_l, d_i0, d_w0, T, NE, 10, st); });
            const double t_blk_h = time_cold(st, reps, [&] { nf::k::router_topk_fast(d_l, d_i0, d_w0, T, NE, 10, st, d_h, 1 << 12); });
            const double t_old = time_cold(st, reps, [&] { nf::k::router_topk(d_l, d_i0, d_w0, T, NE, 10, st); });
            const double t_wav = time_cold(st, reps, [&] { nf::k::router_topk_wave(d_l, d_i0, d_w0, T, NE, 10, st); });
            const double t_wav_h = time_cold(st, reps, [&] { nf::k::router_topk_wave(d_l, d_i0, d_w0, T, NE, 10, st, d_h, 1 << 12); });
            std::printf("  T=%d K=10: router_topk %.1f us | fast (block) %.1f us, with host mirror %.1f us | wave %.1f us, with host mirror %.1f us\n", T, t_old, t_blk, t_blk_h, t_wav, t_wav_h);
            hipFree(d_l); hipFree(d_i0); hipFree(d_w0); hipFree(d_h);
        }
    }

    {
        const auto* tr = model.find("blk.1.ffn_gate_inp.weight");
        const auto* tg = model.find("blk.1.ffn_gate_inp_shexp.weight");
        std::printf("== gemv_bf16 (n_in 2560): hoisted-load kernel vs kernels.cu gemv_bf16 / gemv_bf16_x2\n");
        if (!tr || !tg || tr->type_id != 30 || tg->type_id != 30) {
            std::printf("  blk.1.ffn_gate_inp / _shexp missing or not BF16\n");
            ++fails;
        } else {
            const int D = int(tr->dims[0]), NE = int(tr->rows()), NG = int(tg->rows());
            std::printf("  router [%d x %d]  shared gate [%d x %d]\n", D, NE, int(tg->dims[0]), NG);
            auto* d_r = dalloc<std::uint16_t>(tr->nbytes / 2);
            auto* d_g = dalloc<std::uint16_t>(tg->nbytes / 2);
            CK(hipMemcpy(d_r, tr->data, tr->nbytes, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_g, tg->data, tg->nbytes, hipMemcpyHostToDevice));
            std::vector<float> xh(std::size_t(8) * D);
            for (auto& v : xh) v = nd(rng);
            auto* d_x = dalloc<float>(xh.size());
            CK(hipMemcpy(d_x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
            auto* d_y0 = dalloc<float>(8 * NE); auto* d_y1 = dalloc<float>(8 * NE);
            auto* d_s0 = dalloc<float>(8 * NG); auto* d_s1 = dalloc<float>(8 * NG);
            auto* d_x2 = dalloc<float>(xh.size());
            CK(hipMemcpy(d_x2, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
            for (int T = 1; T <= 8; ++T) {
                CK(hipMemsetAsync(d_y1, 0xff, std::size_t(8) * NE * 4, st));
                CK(hipMemsetAsync(d_s1, 0xff, std::size_t(8) * NG * 4, st));
                nf::k::gemv_bf16(d_r, d_x, d_y0, D, NE, T, 1.f, nf::k::Act::None, st);
                nf::k::gemv_bf16(d_g, d_x, d_s0, D, NG, T, 1.f, nf::k::Act::None, st);
                const bool ok1 = nf::k::dense_gemv_bf16_2560(d_r, d_x, d_y1, NE, T, st);
                CK(hipStreamSynchronize(st));
                std::vector<float> a0(std::size_t(T) * NE), a1(a0.size()), g0(std::size_t(T) * NG), g1(g0.size());
                CK(hipMemcpy(a0.data(), d_y0, a0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(a1.data(), d_y1, a1.size() * 4, hipMemcpyDeviceToHost));
                std::size_t bad = 0;
                for (std::size_t i = 0; i < a0.size(); ++i) if (std::memcmp(&a0[i], &a1[i], 4)) ++bad;
                CK(hipMemsetAsync(d_y1, 0xff, std::size_t(8) * NE * 4, st));
                const bool ok2 = nf::k::dense_gemv_bf16_x2_2560(d_r, d_g, d_x, d_y1, d_s1, NE, NG, T, st);
                CK(hipStreamSynchronize(st));
                CK(hipMemcpy(a1.data(), d_y1, a1.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(g0.data(), d_s0, g0.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(g1.data(), d_s1, g1.size() * 4, hipMemcpyDeviceToHost));
                std::size_t bad2 = 0;
                for (std::size_t i = 0; i < a0.size(); ++i) if (std::memcmp(&a0[i], &a1[i], 4)) ++bad2;
                for (std::size_t i = 0; i < g0.size(); ++i) if (std::memcmp(&g0[i], &g1[i], 4)) ++bad2;
                const auto touch_x = [&] { CK(hipMemcpyAsync(d_x, d_x2, std::size_t(T) * D * 4, hipMemcpyDeviceToDevice, st)); };
                const double t_old = time_cold_x(st, reps, touch_x, [&] { nf::k::gemv_bf16(d_r, d_x, d_y0, D, NE, T, 1.f, nf::k::Act::None, st); });
                const double t_new = time_cold_x(st, reps, touch_x, [&] { nf::k::dense_gemv_bf16_2560(d_r, d_x, d_y1, NE, T, st); });
                const double t_old2 = time_cold_x(st, reps, touch_x, [&] { nf::k::gemv_bf16_x2(d_r, d_g, d_x, d_y0, d_s0, D, NE, NG, T, st); });
                const double t_new2 = time_cold_x(st, reps, touch_x, [&] { nf::k::dense_gemv_bf16_x2_2560(d_r, d_g, d_x, d_y1, d_s1, NE, NG, T, st); });
                std::printf("  T=%d launch %s/%s  bit-different router %zu/%zu, x2 %zu/%zu | gemv %6.1f us -> %6.1f us (x%.2f)   x2 %6.1f us -> %6.1f us (x%.2f)\n", T, ok1 ? "ok" : "REFUSED", ok2 ? "ok" : "REFUSED", bad, a0.size(), bad2,
                            a0.size() + g0.size(), t_old, t_new, t_old / t_new, t_old2, t_new2, t_old2 / t_new2);
                if (bad || bad2 || !ok1 || !ok2) ++fails;
            }
            hipFree(d_r); hipFree(d_g); hipFree(d_x); hipFree(d_x2); hipFree(d_y0); hipFree(d_y1); hipFree(d_s0); hipFree(d_s1);
        }
    }

    if (only.empty()) alphabeta_section();
    std::printf("RESULT %s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
