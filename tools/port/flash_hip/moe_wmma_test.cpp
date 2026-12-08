#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "artifact/gguf_reader.h"
#include "slgguf/kernels/iq_kernels.hpp"
#include "ops/kernel/ggml_quant_ref.h"

namespace starlight::flash_next {
bool moe_wmma_supported(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff);
void moe_wmma_pack_x(const float* h, std::uint16_t* xh, std::size_t n, void* stream);
int moe_wmma_make_tasks(const std::int32_t* gstart, int n_groups, int tpt, bool biggest_first, std::int32_t* out);
void moe_wmma_gate_up(int gu_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t gu_row, std::size_t up_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_tok, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* xh, std::uint16_t* hbuf, void* stream);
void moe_wmma_down(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                   const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* hbuf, float* out, void* stream);
}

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

static double fp16_to_d(std::uint16_t h) { return starlight::ggml_ref::fp16_to_fp32(h); }

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s GGUF_SHARD1 LAYER [--nexp N] [--tokens C] [--reps R] [--seed S] [--ref ENTRIES]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const int layer = std::atoi(argv[2]);
    int nexp = 24, C = 256, reps = 10, seed = 1, nref = 64, cl = -1, cb = 0, tpt = 0, nosort = 0;
    std::string counts_file;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--counts") { counts_file = argv[i + 1]; continue; }
        const int v = std::atoi(argv[i + 1]);
        if (a == "--tpt") tpt = v;
        else if (a == "--nosort") nosort = v;
        else if (a == "--cl") cl = v;
        else if (a == "--cb") cb = v;
        else if (a == "--nexp") nexp = v;
        else if (a == "--tokens") C = v;
        else if (a == "--reps") reps = v;
        else if (a == "--seed") seed = v;
        else if (a == "--ref") nref = v;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    constexpr int K = 10;
    std::vector<int> replay;
    if (!counts_file.empty() && cb >= 0) {
        std::ifstream f(counts_file);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream is(line);
            int l = -1, b = -1, ty = 0, ng = 0;
            is >> l >> b >> ty >> ng;
            if (l == cl && b == cb) {
                replay.resize(static_cast<std::size_t>(ng));
                for (auto& c : replay) is >> c;
                break;
            }
        }
        if (replay.empty()) { std::fprintf(stderr, "no batch (layer %d, batch %d) in %s\n", cl, cb, counts_file.c_str()); return 2; }
        nexp = static_cast<int>(replay.size());
        C = *std::max_element(replay.begin(), replay.end());
    }
    if (nexp < K && replay.empty()) nexp = K;

    auto model = starlight::artifact::GgufModel::open_split(path);
    const std::string p = "blk." + std::to_string(layer) + ".";
    const auto* tg = model.find(p + "ffn_gate_exps.weight");
    const auto* tu = model.find(p + "ffn_up_exps.weight");
    const auto* td = model.find(p + "ffn_down_exps.weight");
    if (!tg || !tu || !td || !tg->data || !tu->data || !td->data) { std::fprintf(stderr, "layer %d has no routed experts in this file\n", layer); return 2; }
    const std::int64_t D = static_cast<std::int64_t>(tg->dims[0]), FF = static_cast<std::int64_t>(tg->dims[1]), NE = static_cast<std::int64_t>(tg->dims[2]);
    const int gu_type = static_cast<int>(tg->type_id), d_type = static_cast<int>(td->type_id);
    std::printf("layer %d: gate/up %s  down %s  D=%lld FF=%lld NE=%lld\n", layer, tg->type_name.c_str(), td->type_name.c_str(), (long long)D, (long long)FF, (long long)NE);
    if (!nf::moe_wmma_supported(gu_type, d_type, D, FF)) { std::printf("moe_wmma: pair not supported\n"); return 3; }
    const bk::NativeExpertLayout L = bk::native_expert_layout(gu_type, d_type, D, FF);
    const std::size_t gate_b = tg->nbytes / NE, up_b = tu->nbytes / NE, down_b = td->nbytes / NE;
    if (gate_b != L.up_off || up_b != L.down_off - L.up_off || gate_b + up_b + down_b != L.bytes) { std::fprintf(stderr, "slab sizes do not match the native blob layout\n"); return 2; }

    std::mt19937 rng(static_cast<unsigned>(seed));
    if (!counts_file.empty() && cb < 0) {
        std::vector<std::vector<int>> batches;
        {
            std::ifstream f(counts_file);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream is(line);
                int l = -1, b = -1, ty = 0, ng = 0;
                is >> l >> b >> ty >> ng;
                if (l != cl) continue;
                std::vector<int> c(static_cast<std::size_t>(ng));
                for (auto& x : c) is >> x;
                batches.push_back(std::move(c));
            }
        }
        if (batches.empty()) { std::fprintf(stderr, "no batches of layer %d in %s\n", cl, counts_file.c_str()); return 2; }
        int Gmax = 0, Emax = 0, Cmax = 0;
        for (auto& c : batches) {
            int e = 0;
            for (int x : c) { e += x; Cmax = std::max(Cmax, x); }
            Gmax = std::max(Gmax, static_cast<int>(c.size()));
            Emax = std::max(Emax, e);
        }
        std::vector<std::uint8_t> blobs_h(static_cast<std::size_t>(Gmax) * L.bytes);
        for (int g = 0; g < Gmax; ++g) {
            std::uint8_t* b = blobs_h.data() + static_cast<std::size_t>(g) * L.bytes;
            const std::size_t e = static_cast<std::size_t>((g * 7 + 3) % NE);
            std::memcpy(b, tg->data + e * gate_b, gate_b);
            std::memcpy(b + L.up_off, tu->data + e * up_b, up_b);
            std::memcpy(b + L.down_off, td->data + e * down_b, down_b);
        }
        std::uint8_t* d_blobs = dalloc<std::uint8_t>(blobs_h.size());
        CK(hipMemcpy(d_blobs, blobs_h.data(), blobs_h.size(), hipMemcpyHostToDevice));
        std::vector<unsigned long long> gp(static_cast<std::size_t>(Gmax));
        for (int g = 0; g < Gmax; ++g) gp[static_cast<std::size_t>(g)] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<std::size_t>(g) * L.bytes);
        auto* d_gp = dalloc<unsigned long long>(Gmax);
        auto* d_gs = dalloc<std::int32_t>(Gmax + 1);
        auto* d_tok = dalloc<std::int32_t>(Emax);
        auto* d_dst = dalloc<std::int32_t>(Emax);
        auto* d_tasks = dalloc<std::int32_t>(2 * (std::size_t(Gmax) + std::size_t(Emax) / 16 + 64));
        CK(hipMemcpy(d_gp, gp.data(), gp.size() * sizeof(gp[0]), hipMemcpyHostToDevice));
        std::vector<float> h(static_cast<std::size_t>(Cmax) * D);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : h) v = nd(rng);
        auto* d_h = dalloc<float>(h.size());
        CK(hipMemcpy(d_h, h.data(), h.size() * 4, hipMemcpyHostToDevice));
        auto* d_xh = dalloc<std::uint16_t>(h.size());
        auto* d_hb = dalloc<std::uint16_t>(std::size_t(Emax) * FF);
        auto* d_rows = dalloc<float>(std::size_t(Emax) * D);
        hipStream_t st;
        CK(hipStreamCreate(&st));
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        nf::moe_wmma_pack_x(d_h, d_xh, h.size(), st);
        int n_tasks = 0;
        auto plan = [&](const std::vector<int>& cnt) {
            std::vector<int> gs(1, 0), tok, dst;
            for (int c : cnt) {
                std::vector<int> toks(Cmax);
                std::iota(toks.begin(), toks.end(), 0);
                std::shuffle(toks.begin(), toks.end(), rng);
                toks.resize(static_cast<std::size_t>(c));
                std::sort(toks.begin(), toks.end());
                for (int t : toks) { tok.push_back(t); dst.push_back(static_cast<int>(dst.size())); }
                gs.push_back(static_cast<int>(tok.size()));
            }
            std::vector<std::int32_t> tk(2 * (cnt.size() + tok.size() / 16 + 64));
            n_tasks = nf::moe_wmma_make_tasks(gs.data(), static_cast<int>(cnt.size()), tpt, !nosort, tk.data());
            CK(hipMemcpy(d_tasks, tk.data(), std::size_t(2) * n_tasks * 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_gs, gs.data(), gs.size() * 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_tok, tok.data(), tok.size() * 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_dst, dst.data(), dst.size() * 4, hipMemcpyHostToDevice));
        };
        auto time_pair = [&](int ng, double& t_gu, double& t_dn) {
            (void)ng;
            auto gu = [&] { nf::moe_wmma_gate_up(gu_type, D, FF, L.gu_row, L.up_off, d_gp, d_gs, d_tok, d_tasks, n_tasks, tpt, d_xh, d_hb, st); };
            auto dn = [&] { nf::moe_wmma_down(d_type, D, FF, L.d_row, L.down_off, d_gp, d_gs, d_dst, d_tasks, n_tasks, tpt, d_hb, d_rows, st); };
            auto timed = [&](auto&& fn) {
                for (int i = 0; i < 2; ++i) fn();
                CK(hipStreamSynchronize(st));
                CK(hipEventRecord(e0, st));
                for (int i = 0; i < reps; ++i) fn();
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float ms = 0;
                CK(hipEventElapsedTime(&ms, e0, e1));
                return double(ms) / reps;
            };
            t_gu = timed(gu);
            t_dn = timed(dn);
        };
        double s_gu = 0, s_dn = 0, s_bgu = 0, s_bdn = 0, s_ent = 0;
        std::printf("replay of layer %d (gate/up type %d, down type %d): %zu batches, %d reps each, tiles per task %d%s\n", cl, gu_type, d_type, batches.size(), reps, tpt, nosort ? " (group order)" : " (biggest first)");
        std::printf("batch ng entries maxcnt | real: gate/up ms  down ms | balanced: gate/up ms  down ms | gate/up TFLOPS real/balanced\n");
        int bi = 0;
        for (auto& cnt : batches) {
            const int ng = static_cast<int>(cnt.size());
            int E = 0, mx = 0;
            for (int x : cnt) { E += x; mx = std::max(mx, x); }
            std::vector<int> even(static_cast<std::size_t>(ng), E / ng);
            for (int i = 0; i < E % ng; ++i) ++even[static_cast<std::size_t>(i)];
            double gu_r, dn_r, gu_b, dn_b;
            plan(cnt);
            time_pair(ng, gu_r, dn_r);
            plan(even);
            time_pair(ng, gu_b, dn_b);
            const double fl = 2.0 * double(E) * 2.0 * double(D) * double(FF);
            std::printf("%3d %3d %6d %5d | %7.3f %7.3f | %7.3f %7.3f | %5.1f / %5.1f\n", bi++, ng, E, mx, gu_r, dn_r, gu_b, dn_b, fl / gu_r / 1e9, fl / gu_b / 1e9);
            s_gu += gu_r; s_dn += dn_r; s_bgu += gu_b; s_bdn += dn_b; s_ent += E;
        }
        std::printf("layer total: real gate/up %.3f down %.3f (sum %.3f ms)   balanced gate/up %.3f down %.3f (sum %.3f ms)   imbalance cost x%.2f   real %.1f TFLOPS (all three matrices)\n", s_gu, s_dn, s_gu + s_dn, s_bgu, s_bdn,
                    s_bgu + s_bdn, (s_gu + s_dn) / (s_bgu + s_bdn), 2.0 * s_ent * 3.0 * double(D) * double(FF) / (s_gu + s_dn) / 1e9);
        return 0;
    }
    std::vector<int> all(NE);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<int> ex(all.begin(), all.begin() + nexp);
    std::sort(ex.begin(), ex.end());
    std::vector<std::vector<std::pair<int, int>>> per(static_cast<std::size_t>(nexp));
    if (replay.empty()) {
        for (int t = 0; t < C; ++t) {
            std::vector<int> pick(nexp);
            std::iota(pick.begin(), pick.end(), 0);
            std::shuffle(pick.begin(), pick.end(), rng);
            for (int j = 0; j < K; ++j) per[static_cast<std::size_t>(pick[static_cast<std::size_t>(j)])].emplace_back(t, j);
        }
    } else {
        int run = 0;
        for (int g = 0; g < nexp; ++g) {
            std::vector<int> toks(C);
            std::iota(toks.begin(), toks.end(), 0);
            std::shuffle(toks.begin(), toks.end(), rng);
            toks.resize(static_cast<std::size_t>(replay[static_cast<std::size_t>(g)]));
            std::sort(toks.begin(), toks.end());
            for (int t : toks) per[static_cast<std::size_t>(g)].emplace_back(t, run++);
        }
    }
    std::vector<int> gstart(1, 0), etok, edst;
    int G = 0;
    std::vector<int> gexp;
    for (int g = 0; g < nexp; ++g) {
        if (per[static_cast<std::size_t>(g)].empty()) continue;
        for (auto& tj : per[static_cast<std::size_t>(g)]) { etok.push_back(tj.first); edst.push_back(replay.empty() ? tj.first * K + tj.second : tj.second); }
        gstart.push_back(static_cast<int>(etok.size()));
        gexp.push_back(ex[static_cast<std::size_t>(g)]);
        ++G;
    }
    const int E = static_cast<int>(etok.size());
    const std::size_t RR = std::max<std::size_t>(std::size_t(C) * K, std::size_t(E));
    std::size_t max_cnt = 0;
    for (auto& v : per) max_cnt = std::max(max_cnt, v.size());
    std::printf("plan: %d tokens x %d experts of %d chosen -> %d groups, %d entries (%.1f per group, max %zu)\n", C, K, nexp, G, E, double(E) / G, max_cnt);

    std::vector<std::uint8_t> blobs_h(static_cast<std::size_t>(G) * L.bytes);
    for (int g = 0; g < G; ++g) {
        std::uint8_t* b = blobs_h.data() + static_cast<std::size_t>(g) * L.bytes;
        const std::size_t e = static_cast<std::size_t>(gexp[static_cast<std::size_t>(g)]);
        std::memcpy(b, tg->data + e * gate_b, gate_b);
        std::memcpy(b + L.up_off, tu->data + e * up_b, up_b);
        std::memcpy(b + L.down_off, td->data + e * down_b, down_b);
    }
    std::uint8_t* d_blobs = dalloc<std::uint8_t>(blobs_h.size());
    CK(hipMemcpy(d_blobs, blobs_h.data(), blobs_h.size(), hipMemcpyHostToDevice));
    std::vector<unsigned long long> gp(static_cast<std::size_t>(G));
    for (int g = 0; g < G; ++g) gp[static_cast<std::size_t>(g)] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<std::size_t>(g) * L.bytes);
    auto* d_gp = dalloc<unsigned long long>(G);
    auto* d_gs = dalloc<std::int32_t>(G + 1);
    auto* d_ng = dalloc<std::int32_t>(1);
    std::vector<std::int32_t> tk_h(2 * (std::size_t(G) + std::size_t(E) / 16 + 64));
    const int n_tasks = nf::moe_wmma_make_tasks(gstart.data(), G, tpt, !nosort, tk_h.data());
    auto* d_tasks = dalloc<std::int32_t>(tk_h.size());
    CK(hipMemcpy(d_tasks, tk_h.data(), tk_h.size() * 4, hipMemcpyHostToDevice));
    auto* d_tok = dalloc<std::int32_t>(E);
    auto* d_dst = dalloc<std::int32_t>(E);
    CK(hipMemcpy(d_gp, gp.data(), gp.size() * sizeof(gp[0]), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_gs, gstart.data(), gstart.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_ng, &G, 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_tok, etok.data(), std::size_t(E) * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_dst, edst.data(), std::size_t(E) * 4, hipMemcpyHostToDevice));

    std::vector<float> h(static_cast<std::size_t>(C) * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : h) v = nd(rng);
    auto* d_h = dalloc<float>(h.size());
    CK(hipMemcpy(d_h, h.data(), h.size() * 4, hipMemcpyHostToDevice));
    const std::size_t q8_row = std::size_t(D / 32) * 36;
    auto* d_q8 = dalloc<std::uint8_t>(q8_row * C);
    auto* d_xh = dalloc<std::uint16_t>(h.size());
    auto* d_hb = dalloc<std::uint16_t>(std::size_t(E) * FF);
    auto* d_rows_old = dalloc<float>(RR * D);
    auto* d_rows_new = dalloc<float>(RR * D);
    void* d_scr = nullptr;
    CK(hipMalloc(&d_scr, bk::native_expert_scratch_bytes(E, FF)));
    CK(hipMemset(d_rows_old, 0, RR * D * 4));
    CK(hipMemset(d_rows_new, 0, RR * D * 4));
    hipStream_t st;
    CK(hipStreamCreate(&st));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));

    bk::quantize_q8_1_rows(d_h, C, D, d_q8, st);
    nf::moe_wmma_pack_x(d_h, d_xh, h.size(), st);
    auto run_old = [&] { bk::native_expert_grouped(L, d_gp, d_gs, d_ng, d_dst, d_tok, G, E, d_q8, d_scr, d_rows_old, st, G); };
    auto run_pack = [&] { nf::moe_wmma_pack_x(d_h, d_xh, h.size(), st); };
    auto run_gu = [&] { nf::moe_wmma_gate_up(gu_type, D, FF, L.gu_row, L.up_off, d_gp, d_gs, d_tok, d_tasks, n_tasks, tpt, d_xh, d_hb, st); };
    auto run_dn = [&] { nf::moe_wmma_down(d_type, D, FF, L.d_row, L.down_off, d_gp, d_gs, d_dst, d_tasks, n_tasks, tpt, d_hb, d_rows_new, st); };
    run_old();
    run_pack();
    run_gu();
    run_dn();
    CK(hipStreamSynchronize(st));

    std::vector<float> ro(RR * D), rn(ro.size());
    CK(hipMemcpy(ro.data(), d_rows_old, ro.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(rn.data(), d_rows_new, rn.size() * 4, hipMemcpyDeviceToHost));
    double num = 0, den = 0, worst_rel = 0;
    long bad_nan = 0;
    for (int e = 0; e < E; ++e) {
        const float* a = &ro[std::size_t(edst[std::size_t(e)]) * D];
        const float* b = &rn[std::size_t(edst[std::size_t(e)]) * D];
        double n2 = 0, d2 = 0;
        for (std::int64_t i = 0; i < D; ++i) {
            if (!std::isfinite(b[i])) ++bad_nan;
            const double df = double(a[i]) - double(b[i]);
            n2 += df * df;
            d2 += double(a[i]) * double(a[i]);
        }
        num += n2;
        den += d2;
        worst_rel = std::max(worst_rel, std::sqrt(n2 / std::max(d2, 1e-30)));
    }
    std::printf("new vs dp4a path, all %d entries: rel-L2 %.3e  worst entry %.3e  non-finite %ld\n", E, std::sqrt(num / std::max(den, 1e-30)), worst_rel, bad_nan);
    {
        std::vector<std::uint16_t> hb(std::size_t(E) * std::size_t(FF));
        CK(hipMemcpy(hb.data(), d_hb, hb.size() * 2, hipMemcpyDeviceToHost));
        std::uint64_t h1 = 1469598103934665603ull, h2 = h1;
        for (std::uint16_t v : hb) { h1 = (h1 ^ v) * 1099511628211ull; }
        for (int e = 0; e < E; ++e) {
            const float* b = &rn[std::size_t(edst[std::size_t(e)]) * D];
            for (std::int64_t i = 0; i < D; ++i) { std::uint32_t u; std::memcpy(&u, &b[i], 4); h2 = (h2 ^ u) * 1099511628211ull; }
        }
        std::printf("chk gu %016llx dn %016llx\n", (unsigned long long)h1, (unsigned long long)h2);
    }

    {
        namespace gr = starlight::ggml_ref;
        std::vector<int> pick;
        for (int i = 0; i < nref && i < E; ++i) pick.push_back(int((long long)i * E / std::min(nref, E)));
        std::vector<int> grp_of(E);
        for (int g = 0; g < G; ++g) for (int e = gstart[std::size_t(g)]; e < gstart[std::size_t(g) + 1]; ++e) grp_of[std::size_t(e)] = g;
        std::vector<int> need;
        for (int e : pick) need.push_back(grp_of[std::size_t(e)]);
        std::sort(need.begin(), need.end());
        need.erase(std::unique(need.begin(), need.end()), need.end());
        double s_old = 0, s_new = 0, w_old = 0, w_new = 0, s_oldn = 0, s_newn = 0;
        std::vector<float> Wg(std::size_t(FF) * D), Wu(Wg.size()), Wd(std::size_t(D) * FF);
        std::vector<double> hh(static_cast<std::size_t>(FF));
        std::vector<double> y(static_cast<std::size_t>(D));
        int n_done = 0;
        for (int g : need) {
            const std::uint8_t* b = blobs_h.data() + std::size_t(g) * L.bytes;
            gr::dequantize(gu_type, b, std::uint64_t(FF) * D, Wg.data());
            gr::dequantize(gu_type, b + L.up_off, std::uint64_t(FF) * D, Wu.data());
            gr::dequantize(d_type, b + L.down_off, std::uint64_t(D) * FF, Wd.data());
            for (int e : pick) {
                if (grp_of[std::size_t(e)] != g) continue;
                const float* x = &h[std::size_t(etok[std::size_t(e)]) * D];
                for (std::int64_t r = 0; r < FF; ++r) {
                    double a = 0, u = 0;
                    const float* wg = &Wg[std::size_t(r) * D];
                    const float* wu = &Wu[std::size_t(r) * D];
                    for (std::int64_t k = 0; k < D; ++k) { a += double(wg[k]) * x[k]; u += double(wu[k]) * x[k]; }
                    hh[std::size_t(r)] = a / (1.0 + std::exp(-a)) * u;
                }
                for (std::int64_t r = 0; r < D; ++r) {
                    double a = 0;
                    const float* wd = &Wd[std::size_t(r) * FF];
                    for (std::int64_t k = 0; k < FF; ++k) a += double(wd[k]) * hh[std::size_t(k)];
                    y[std::size_t(r)] = a;
                }
                const float* a = &ro[std::size_t(edst[std::size_t(e)]) * D];
                const float* bn = &rn[std::size_t(edst[std::size_t(e)]) * D];
                double dn = 0, dno = 0, rr = 0;
                for (std::int64_t r = 0; r < D; ++r) {
                    dno += (a[r] - y[std::size_t(r)]) * (a[r] - y[std::size_t(r)]);
                    dn += (bn[r] - y[std::size_t(r)]) * (bn[r] - y[std::size_t(r)]);
                    rr += y[std::size_t(r)] * y[std::size_t(r)];
                }
                const double ro_ = std::sqrt(dno / rr), rn_ = std::sqrt(dn / rr);
                s_old += ro_; s_new += rn_; w_old = std::max(w_old, ro_); w_new = std::max(w_new, rn_);
                ++n_done;
            }
        }
        (void)s_oldn; (void)s_newn;
        std::printf("vs fp64 reference on %d entries: dp4a path rel-L2 mean %.3e worst %.3e   |   WMMA path rel-L2 mean %.3e worst %.3e\n", n_done, s_old / n_done, w_old, s_new / n_done, w_new);
    }

    auto time_it = [&](auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        CK(hipStreamSynchronize(st));
        CK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) fn();
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        return double(ms) / reps;
    };
    const double flops = 2.0 * double(E) * 3.0 * double(D) * double(FF);
    const double t_old = time_it(run_old), t_pack = time_it(run_pack), t_gu = time_it(run_gu), t_dn = time_it(run_dn);
    std::printf("timings (ms per call, %d reps):  dp4a gate/up+swiglu+down %.3f (%.2f TFLOPS)\n", reps, t_old, flops / t_old / 1e9);
    std::printf("                                  WMMA pack_x %.3f  gate/up+swiglu %.3f (%.2f TFLOPS)  down %.3f (%.2f TFLOPS)  total %.3f (%.2f TFLOPS)   speedup x%.2f\n", t_pack, t_gu,
                flops * 2.0 / 3.0 / t_gu / 1e9, t_dn, flops / 3.0 / t_dn / 1e9, t_pack + t_gu + t_dn, flops / (t_pack + t_gu + t_dn) / 1e9, t_old / (t_pack + t_gu + t_dn));
    return 0;
}
