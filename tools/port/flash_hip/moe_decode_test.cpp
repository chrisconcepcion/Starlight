#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "artifact/gguf_reader.h"
#include "slgguf/kernels/iq_kernels.hpp"
#include "starlight/kernels/trellis.hpp"
#include "moe_decode.h"
#include "bench_flush.h"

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

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s GGUF_SHARD1 [--layers a,b,c] [--reps R] [--seed S]\n", argv[0]); return 2; }
    std::vector<int> layers = {0, 1, 2, 12, 17, 21, 47};
    int reps = 20, seed = 1;
#line 70

    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
#line 72

        if (a == "--reps") reps = std::atoi(argv[i + 1]);
        else if (a == "--seed") seed = std::atoi(argv[i + 1]);
        else if (a == "--layers") {
            layers.clear();
            std::stringstream ss(argv[i + 1]);
            std::string tok;
            while (std::getline(ss, tok, ',')) layers.push_back(std::atoi(tok.c_str()));
        }
    }
    const int K = std::getenv("MDT_K") ? std::atoi(std::getenv("MDT_K")) : 10;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    auto model = starlight::artifact::GgufModel::open_split(argv[1]);
    hipStream_t st;
    CK(hipStreamCreate(&st));
    CK(hipMalloc(&g_flush, kFlushBytes));
    bench_flush_init();
    std::mt19937 rng(static_cast<unsigned>(seed));
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    bool rot_set = false;
    double tot_old1 = 0, tot_new1 = 0;
    int n1 = 0;

    for (int layer : layers) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const auto* tg = model.find(p + "ffn_gate_exps.weight");
        const auto* tu = model.find(p + "ffn_up_exps.weight");
        const auto* td = model.find(p + "ffn_down_exps.weight");
        if (!tg || !tu || !td || !tg->data || !tu->data || !td->data) { std::printf("layer %d: no routed experts in this file\n", layer); continue; }
        const std::int64_t D = static_cast<std::int64_t>(tg->dims[0]), FF = static_cast<std::int64_t>(tg->dims[1]), NE = static_cast<std::int64_t>(tg->dims[2]);
        const int gu_type = static_cast<int>(tg->type_id), d_type = static_cast<int>(td->type_id);
        const bk::NativeExpertLayout L = bk::native_expert_layout(gu_type, d_type, D, FF);
        const std::size_t gate_b = tg->nbytes / NE, up_b = tu->nbytes / NE, down_b = td->nbytes / NE;
        if (gate_b != L.up_off || up_b != L.down_off - L.up_off || gate_b + up_b + down_b != L.bytes) { std::fprintf(stderr, "layer %d: slab sizes do not match the blob layout\n", layer); return 2; }
        std::printf("== layer %d: gate/up %s (type %d)  down %s (type %d)  D=%lld FF=%lld  blob %.2f MB\n", layer, tg->type_name.c_str(), gu_type, td->type_name.c_str(), d_type, (long long)D,
                    (long long)FF, double(L.bytes) / 1e6);
        if (gu_type == 144 && !rot_set) {
            std::vector<float> s640(640), s2560(2560);
            for (auto& v : s640) v = (rng() & 1) ? 1.0f : -1.0f;
            for (auto& v : s2560) v = (rng() & 1) ? 1.0f : -1.0f;
            const int widths[2] = {640, 2560};
            const float* signs[2] = {s640.data(), s2560.data()};
            starlight::kernels::trellis_set_rotation(128, widths, signs, 2);
            rot_set = true;
            {
                const int rows = 37;
                std::vector<float> hx(static_cast<std::size_t>(rows) * 2560);
                for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = (i % 2560 == 5 ? 40.0f : 1.0f) * nd(rng);
                std::fill(hx.begin() + 2560 * 3, hx.begin() + 2560 * 3 + 128, 0.0f);
                float* dh = dalloc<float>(hx.size());
                CK(hipMemcpy(dh, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
                const std::size_t qbytes = static_cast<std::size_t>(rows) * 80 * 36;
                auto* dq = dalloc<std::uint8_t>(qbytes);
                CK(hipMemset(dq, 0xA5, qbytes));
                const bool ran = nf::k::tq_rot_q81(dh, 2560, rows, dq, st);
                CK(hipStreamSynchronize(st));
                std::vector<std::uint8_t> got(qbytes);
                CK(hipMemcpy(got.data(), dq, qbytes, hipMemcpyDeviceToHost));
                long bad_codes = 0, bad_d = 0, bad_s = 0;
                const float sc = 1.0f / std::sqrt(128.0f);
                for (int r = 0; r < rows && ran; ++r)
                    for (int blk = 0; blk < 20; ++blk) {
                        float v[128];
                        for (int i = 0; i < 128; ++i) v[i] = hx[static_cast<std::size_t>(r) * 2560 + blk * 128 + i] * s2560[static_cast<std::size_t>(blk) * 128 + i];
                        for (int len = 1; len < 128; len <<= 1)
                            for (int i = 0; i < 128; ++i)
                                if ((i & len) == 0) { const float a = v[i], c = v[i + len]; v[i] = a + c; v[i + len] = a - c; }
                        for (int i = 0; i < 128; ++i) v[i] *= sc;
                        for (int q = 0; q < 4; ++q) {
                            float amax = 0.0f, sum = 0.0f;
                            for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(v[32 * q + j])); sum += v[32 * q + j]; }
                            float d = amax / 127.0f;
                            if (std::fabs(d) > 65504.0f) d = std::copysign(65504.0f, d);
                            const std::uint8_t* b = got.data() + (static_cast<std::size_t>(r) * 80 + static_cast<std::size_t>(blk) * 4 + static_cast<std::size_t>(q)) * 36;
                            const __half hd = __float2half(d);
                            std::uint16_t hb = 0, gd = 0, gs = 0;
                            std::memcpy(&hb, &hd, 2); std::memcpy(&gd, b, 2); std::memcpy(&gs, b + 2, 2);
                            if (hb != gd) ++bad_d;
                            for (int j = 0; j < 32; ++j) {
                                float qq = amax == 0.0f ? 0.0f : std::round(v[32 * q + j] / d);
                                qq = std::min(127.0f, std::max(-127.0f, qq));
                                if (static_cast<std::int8_t>(qq) != static_cast<std::int8_t>(b[4 + j])) ++bad_codes;
                            }
                            const float gsum = __half2float(*reinterpret_cast<const __half*>(&gs));
                            if (std::fabs(gsum - sum) > 1e-2f * (1.0f + std::fabs(sum))) ++bad_s;
                        }
                    }
                std::printf("  layer-input rotation + Q8_1 in one launch (%d rows): %s  code mismatches %ld  d mismatches %ld  sum outliers %ld (all must be 0)\n", rows, ran ? "ran" : "DID NOT RUN", bad_codes, bad_d, bad_s);
                if (!ran || bad_codes != 0 || bad_d != 0 || bad_s != 0) ++fails;
                CK(hipFree(dh));
                CK(hipFree(dq));
            }
        }
        const bool claimed = nf::k::moe_decode_supported(L);
        if (!claimed) std::printf("  (layout not claimed by the decode kernels: the production call must give the donor kernel's exact bits)\n");

        for (int T : {1, 2, 4, 8}) {
            if (const char* ts = std::getenv("MDT_T")) { if (std::atoi(ts) != T) continue; }
            const int ncand = T == 1 ? K : 8 * T;
            std::vector<int> all(NE);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            std::vector<int> ex(all.begin(), all.begin() + ncand);
            std::vector<std::vector<std::pair<int, int>>> per(static_cast<std::size_t>(ncand));
            for (int t = 0; t < T; ++t) {
                std::vector<int> pick(ncand);
                std::iota(pick.begin(), pick.end(), 0);
                std::shuffle(pick.begin(), pick.end(), rng);
                for (int j = 0; j < K; ++j) per[static_cast<std::size_t>(pick[static_cast<std::size_t>(j)])].emplace_back(t, j);
            }
            std::vector<int> gstart(1, 0), etok, edst, gexp;
            for (int g = 0; g < ncand; ++g) {
                if (per[static_cast<std::size_t>(g)].empty()) continue;
                for (auto& tj : per[static_cast<std::size_t>(g)]) { etok.push_back(tj.first); edst.push_back(tj.first * K + tj.second); }
                gstart.push_back(static_cast<int>(etok.size()));
                gexp.push_back(ex[static_cast<std::size_t>(g)]);
            }
            const int G = static_cast<int>(gexp.size()), E = static_cast<int>(etok.size());

            const std::size_t stride = (L.bytes + 4095) / 4096 * 4096 + 4096;
            std::vector<std::uint8_t> blobs_h(static_cast<std::size_t>(G) * stride, 0);
            for (int g = 0; g < G; ++g) {
                std::uint8_t* b = blobs_h.data() + static_cast<std::size_t>(g) * stride;
                const std::size_t e = static_cast<std::size_t>(gexp[static_cast<std::size_t>(g)]);
                std::memcpy(b, tg->data + e * gate_b, gate_b);
                std::memcpy(b + L.up_off, tu->data + e * up_b, up_b);
                std::memcpy(b + L.down_off, td->data + e * down_b, down_b);
            }
            auto* d_blobs = dalloc<std::uint8_t>(blobs_h.size() + (std::getenv("MDT_PAD") ? (std::size_t(4) << 20) : 0));
            CK(hipMemcpy(d_blobs, blobs_h.data(), blobs_h.size(), hipMemcpyHostToDevice));
            std::vector<unsigned long long> gp(static_cast<std::size_t>(G));
            for (int g = 0; g < G; ++g) gp[static_cast<std::size_t>(g)] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<std::size_t>(g) * stride);
            auto* d_gp = dalloc<unsigned long long>(G);
            auto* d_gs = dalloc<std::int32_t>(G + 1);
            auto* d_ng = dalloc<std::int32_t>(2);
            auto* d_tok = dalloc<std::int32_t>(E);
            auto* d_dst = dalloc<std::int32_t>(E);
            CK(hipMemcpy(d_gp, gp.data(), gp.size() * sizeof(gp[0]), hipMemcpyHostToDevice));
            CK(hipMemcpy(d_gs, gstart.data(), gstart.size() * 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_ng, &G, 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_tok, etok.data(), std::size_t(E) * 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_dst, edst.data(), std::size_t(E) * 4, hipMemcpyHostToDevice));

            std::vector<float> h(static_cast<std::size_t>(T) * D);
            for (auto& v : h) v = nd(rng);
            auto* d_h = dalloc<float>(h.size());
            CK(hipMemcpy(d_h, h.data(), h.size() * 4, hipMemcpyHostToDevice));
            const std::size_t q8_row = std::size_t(D / 32) * 36;
            auto* d_q8 = dalloc<std::uint8_t>(q8_row * T);
            auto* d_rows_old = dalloc<float>(std::size_t(T) * K * D);
            auto* d_rows_new = dalloc<float>(std::size_t(T) * K * D);
            void* d_scr_old = nullptr;
            void* d_scr_new = nullptr;
            const std::size_t scr = bk::native_expert_scratch_bytes(std::max(E, T * K), FF);
            CK(hipMalloc(&d_scr_old, scr));
            CK(hipMalloc(&d_scr_new, scr));
            CK(hipMemset(d_rows_old, 0, std::size_t(T) * K * D * 4));
            CK(hipMemset(d_rows_new, 0xff, std::size_t(T) * K * D * 4));
            bk::quantize_q8_1_rows(d_h, T, D, d_q8, st);
            CK(hipDeviceSynchronize());

            auto run_old = [&] { bk::native_expert_grouped(L, d_gp, d_gs, d_ng, d_dst, d_tok, std::int64_t(T) * K, std::int64_t(T) * K, d_q8, d_scr_old, d_rows_old, st); };
            auto run_new = [&] { nf::k::moe_decode_grouped(L, d_gp, d_gs, d_ng, d_dst, d_tok, std::int64_t(T) * K, std::int64_t(T) * K, d_q8, d_scr_new, d_rows_new, st); };
            if (std::getenv("MDT_PTRS")) {
                auto pr = [](const char* n, const void* p, std::size_t b) { std::printf("    %-8s [%p, %p) %zu B\n", n, p, (const void*)((const char*)p + b), b); };
                pr("blobs", d_blobs, blobs_h.size()); pr("gp", d_gp, G * 8); pr("gs", d_gs, (G + 1) * 4); pr("tok", d_tok, E * 4); pr("dst", d_dst, E * 4); pr("q8", d_q8, q8_row * T);
                pr("scr_new", d_scr_new, scr); pr("rows_new", d_rows_new, std::size_t(T) * K * D * 4); std::printf("    groups(expert ids):"); for (int g = 0; g < G; ++g) std::printf(" %d(n=%d)", gexp[g], gstart[g + 1] - gstart[g]); std::printf("\n");
            }
            run_old();
            CK(hipStreamSynchronize(st));
            std::printf("  (T=%d: donor kernel ran)\n", T);
            run_new();
            CK(hipStreamSynchronize(st));

            std::vector<float> ro(static_cast<std::size_t>(T) * K * D), rn(ro.size());
            CK(hipMemcpy(ro.data(), d_rows_old, ro.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(rn.data(), d_rows_new, rn.size() * 4, hipMemcpyDeviceToHost));
            double num = 0, den = 0, worst = 0;
            std::size_t bit = 0, nonfinite = 0;
            for (int e = 0; e < E; ++e) {
                const float* a = &ro[std::size_t(edst[std::size_t(e)]) * D];
                const float* b = &rn[std::size_t(edst[std::size_t(e)]) * D];
                double n2 = 0, d2 = 0;
                for (std::int64_t i = 0; i < D; ++i) {
                    if (!std::isfinite(b[i])) ++nonfinite;
                    if (std::memcmp(&a[i], &b[i], 4) != 0) ++bit;
                    const double df = double(a[i]) - double(b[i]);
                    n2 += df * df;
                    d2 += double(a[i]) * double(a[i]);
                }
                num += n2;
                den += d2;
                worst = std::max(worst, std::sqrt(n2 / std::max(d2, 1e-30)));
            }
            std::uint64_t chk = 1469598103934665603ull;
            for (int e = 0; e < E; ++e) {
                const auto* p = reinterpret_cast<const unsigned char*>(&rn[std::size_t(edst[std::size_t(e)]) * D]);
                for (std::size_t i = 0; i < std::size_t(D) * 4; ++i) { chk ^= p[i]; chk *= 1099511628211ull; }
            }
            if (!claimed) {
                std::printf("      unclaimed layout: %zu of %zu output words differ from the donor kernel (must be 0)%s\n", bit, std::size_t(E) * std::size_t(D), nonfinite ? "  NON-FINITE OUTPUT" : "");
                if (bit != 0 || nonfinite != 0) ++fails;
                hipFree(d_blobs); hipFree(d_gp); hipFree(d_gs); hipFree(d_ng); hipFree(d_tok); hipFree(d_dst); hipFree(d_h); hipFree(d_q8); hipFree(d_rows_old); hipFree(d_rows_new); hipFree(d_scr_old); hipFree(d_scr_new);
                continue;
            }
            double t_val = 0;
            std::size_t val_bit = 0;
            const bool val_ok = G <= nf::k::kMoeTblMax && E <= nf::k::kMoeTblMax;
            if (val_ok) {
                nf::k::MoeTblV tv;
                std::memset(&tv, 0, sizeof tv);
                tv.n_groups = G;
                for (int g = 0; g < G; ++g) tv.grp_ptr[g] = gp[static_cast<std::size_t>(g)];
                for (int g = 0; g <= G; ++g) tv.grp_start[g] = gstart[static_cast<std::size_t>(g)];
                for (int e = 0; e < E; ++e) { tv.ent_tok[e] = static_cast<std::uint8_t>(etok[static_cast<std::size_t>(e)]); tv.ent_dst[e] = static_cast<std::uint8_t>(edst[static_cast<std::size_t>(e)]); }
                auto* d_rows_val = dalloc<float>(std::size_t(T) * K * D);
                void* d_scr_val = nullptr;
                CK(hipMalloc(&d_scr_val, scr));
                CK(hipMemset(d_rows_val, 0xff, std::size_t(T) * K * D * 4));
                auto run_val = [&] { if (!nf::k::moe_decode_grouped_v(L, tv, std::int64_t(T) * K, std::int64_t(T) * K, d_q8, d_scr_val, d_rows_val, st)) { std::fprintf(stderr, "moe_decode_grouped_v refused\n"); std::exit(1); } };
                run_val();
                CK(hipStreamSynchronize(st));
                std::vector<float> rv(ro.size());
                CK(hipMemcpy(rv.data(), d_rows_val, rv.size() * 4, hipMemcpyDeviceToHost));
                for (int e = 0; e < E; ++e) {
                    const float* a = &rn[std::size_t(edst[std::size_t(e)]) * D];
                    const float* b = &rv[std::size_t(edst[std::size_t(e)]) * D];
                    for (std::int64_t i = 0; i < D; ++i) if (std::memcmp(&a[i], &b[i], 4) != 0) ++val_bit;
                }
                t_val = time_cold(st, reps, run_val);
#line 243

                hipFree(d_rows_val); hipFree(d_scr_val);
                if (val_bit) ++fails;
            }
            std::size_t q2_bit = 0;
            double t_q2_old = 0, t_q2_new = 0;
            if (d_type == 42) {
                auto* d_rows_a = dalloc<float>(std::size_t(T) * K * D);
                auto* d_rows_b = dalloc<float>(std::size_t(T) * K * D);
                void* d_scr_q2 = nullptr;
                CK(hipMalloc(&d_scr_q2, scr));
                CK(hipMemset(d_rows_a, 0xff, std::size_t(T) * K * D * 4));
                CK(hipMemset(d_rows_b, 0xff, std::size_t(T) * K * D * 4));
                auto run_q2 = [&](int variant, float* rows) {
                    nf::k::moe_decode_set_q2_down_variant(variant);
                    nf::k::moe_decode_grouped(L, d_gp, d_gs, d_ng, d_dst, d_tok, std::int64_t(T) * K, std::int64_t(T) * K, d_q8, d_scr_q2, rows, st);
                };
                run_q2(1, d_rows_a);
                CK(hipStreamSynchronize(st));
                run_q2(0, d_rows_b);
                CK(hipStreamSynchronize(st));
                std::vector<float> qa(ro.size()), qb(ro.size());
                CK(hipMemcpy(qa.data(), d_rows_a, qa.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(qb.data(), d_rows_b, qb.size() * 4, hipMemcpyDeviceToHost));
                if (std::getenv("MDT_FAULT")) { std::uint32_t u; std::memcpy(&u, &qa[std::size_t(edst[0]) * D], 4); u ^= 1u; std::memcpy(&qa[std::size_t(edst[0]) * D], &u, 4); }
                for (int e = 0; e < E; ++e)
                    for (std::int64_t i = 0; i < D; ++i)
                        if (std::memcmp(&qa[std::size_t(edst[std::size_t(e)]) * D + i], &qb[std::size_t(edst[std::size_t(e)]) * D + i], 4) != 0) ++q2_bit;
                t_q2_old = time_cold(st, reps, [&] { run_q2(0, d_rows_b); });
                t_q2_new = time_cold(st, reps, [&] { run_q2(1, d_rows_a); });
                nf::k::moe_decode_set_q2_down_variant(-1);
                hipFree(d_rows_a); hipFree(d_rows_b); hipFree(d_scr_q2);
                if (q2_bit) ++fails;
            }
            std::size_t tq_bit = 0; std::int64_t tq_words = 0; int tq_w_block = -1, tq_w_persist = -1;
            if (gu_type == 144 && val_ok && !nf::k::moe_decode_tq_route_available(1)) {
                std::printf("      TQ route arm: route 1 is not this build's route (the launcher refuses it), so the arm did not run here\n");
            } else if (gu_type == 144 && val_ok) {
                nf::k::MoeTblV tv;
                std::memset(&tv, 0, sizeof tv);
                tv.n_groups = G;
                for (int g = 0; g < G; ++g) tv.grp_ptr[g] = gp[static_cast<std::size_t>(g)];
                for (int g = 0; g <= G; ++g) tv.grp_start[g] = gstart[static_cast<std::size_t>(g)];
                for (int e = 0; e < E; ++e) { tv.ent_tok[e] = static_cast<std::uint8_t>(etok[static_cast<std::size_t>(e)]); tv.ent_dst[e] = static_cast<std::uint8_t>(edst[static_cast<std::size_t>(e)]); }
                auto* d_rows_tb = dalloc<float>(std::size_t(T) * K * D);
                auto* d_rows_tp = dalloc<float>(std::size_t(T) * K * D);
                void* d_scr_tq = nullptr;
                CK(hipMalloc(&d_scr_tq, scr));
                CK(hipMemset(d_rows_tb, 0xff, std::size_t(T) * K * D * 4));
                CK(hipMemset(d_rows_tp, 0xff, std::size_t(T) * K * D * 4));
                auto run_tq = [&](int route, float* rows) {
                    nf::k::moe_decode_set_tq_route(route);
                    if (!nf::k::moe_decode_grouped_v(L, tv, std::int64_t(T) * K, std::int64_t(T) * K, d_q8, d_scr_tq, rows, st)) { std::fprintf(stderr, "moe_decode_grouped_v refused the TQ route arm\n"); std::exit(1); }
                    CK(hipStreamSynchronize(st));
                };
                run_tq(0, d_rows_tb); tq_w_block = nf::k::moe_decode_tq_route_witness();
                run_tq(1, d_rows_tp); tq_w_persist = nf::k::moe_decode_tq_route_witness();
                nf::k::moe_decode_set_tq_route(-1);
                std::vector<float> qb(ro.size()), qp(ro.size());
                CK(hipMemcpy(qb.data(), d_rows_tb, qb.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(qp.data(), d_rows_tp, qp.size() * 4, hipMemcpyDeviceToHost));
                if (std::getenv("MDT_TQ_FAULT")) { std::uint32_t u; std::memcpy(&u, &qp[std::size_t(edst[0]) * D], 4); u ^= 1u; std::memcpy(&qp[std::size_t(edst[0]) * D], &u, 4); }
                for (int e = 0; e < E; ++e)
                    for (std::int64_t i = 0; i < D; ++i) { ++tq_words; if (std::memcmp(&qb[std::size_t(edst[std::size_t(e)]) * D + i], &qp[std::size_t(edst[std::size_t(e)]) * D + i], 4) != 0) ++tq_bit; }
                hipFree(d_rows_tb); hipFree(d_rows_tp); hipFree(d_scr_tq);
                if (tq_bit) ++fails;
                if (!tq_w_persist) { ++fails; std::printf("      TQ ROUTE: the persistent route launched NEITHER persistent kernel (witness %d) -- the arm compared two runs of the same route\n", tq_w_persist); }
            }
            const double t_old = time_cold(st, reps, run_old);
            const double t_new = time_cold(st, reps, run_new);
            const double mb = double(G) * double(L.bytes) / 1e6;
            std::printf("  T=%d groups %2d entries %3d | rel-L2 %.2e worst %.2e bit-different %zu/%lld nonfinite %zu | old %7.1f us (%5.0f GB/s)  new %7.1f us (%5.0f GB/s)  x%.2f\n", T, G, E, std::sqrt(num / std::max(den, 1e-30)),
                        worst, bit, (long long)E * D, nonfinite, t_old, mb / t_old * 1e3, t_new, mb / t_new * 1e3, t_old / t_new);
            std::printf("      chk %016llx\n", static_cast<unsigned long long>(chk));
            if (val_ok) std::printf("      by-value tables: %zu bits differ from the pointer path (must be 0)  %7.1f us (ptr %7.1f)\n", val_bit, t_val, t_new);
            if (gu_type == 144 && val_ok && nf::k::moe_decode_tq_route_available(1)) std::printf("      TQ route bits: %zu of %lld words differ between the block kernels and the persistent route (witness block %d / persistent %d; must be 0 words, and the persistent witness must name a persistent kernel)\n", tq_bit, (long long) tq_words, tq_w_block, tq_w_persist);
            if (d_type == 42) std::printf("      Q2_0 down K12: %zu bits differ from the byte-wise kernel (must be 0)  whole chain %7.1f us (byte-wise %7.1f)  x%.3f\n", q2_bit, t_q2_new, t_q2_old, t_q2_old / t_q2_new);
            if (std::sqrt(num / std::max(den, 1e-30)) > 5e-4 || nonfinite) ++fails;
            if (T == 1) { tot_old1 += t_old; tot_new1 += t_new; ++n1; }
            hipFree(d_blobs); hipFree(d_gp); hipFree(d_gs); hipFree(d_ng); hipFree(d_tok); hipFree(d_dst); hipFree(d_h); hipFree(d_q8); hipFree(d_rows_old); hipFree(d_rows_new); hipFree(d_scr_old); hipFree(d_scr_new);
        }
    }
    if (n1) std::printf("T=1 mean over %d layers: old %.1f us  new %.1f us  x%.2f   (x48 layers: old %.2f ms  new %.2f ms per token)\n", n1, tot_old1 / n1, tot_new1 / n1, tot_old1 / tot_new1, tot_old1 / n1 * 48 / 1e3,
                tot_new1 / n1 * 48 / 1e3);
#line 293

    std::printf("RESULT %s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
