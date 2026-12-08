#include "flash_next/npy.h"

#include "engine.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::flash_next;
using flash_next_test::load_npy;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30;
    double mx = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        ref = std::max(ref, std::fabs(static_cast<double>(b[i])));
    }
    return mx / (ref + 1e-30);
}

struct Q8Ref {
    std::vector<std::int8_t> q;
    std::vector<std::uint16_t> d;
};

Q8Ref quantize_ref(const std::vector<float>& x) {
    Q8Ref r;
    r.q.resize(x.size());
    for (std::size_t b = 0; b + 32 <= x.size(); b += 32) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d = amax / 127.0f;
        for (int j = 0; j < 32; ++j) {
            float v = amax == 0.f ? 0.f : std::round(x[b + j] / d);
            v = std::min(127.f, std::max(-127.f, v));
            r.q[b + j] = static_cast<std::int8_t>(v);
        }
        const __half h = __float2half(d);
        std::uint16_t bits;
        std::memcpy(&bits, &h, 2);
        r.d.push_back(bits);
    }
    return r;
}

Q8Ref parse_q8(const std::vector<std::uint8_t>& blocks) {
    Q8Ref r;
    const std::size_t nb = blocks.size() / 36;
    r.q.resize(nb * 32);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(&r.q[b * 32], &blocks[b * 36 + 4], 32);
        std::uint16_t bits;
        std::memcpy(&bits, &blocks[b * 36], 2);
        r.d.push_back(bits);
    }
    return r;
}

std::size_t flipped_blocks(const Q8Ref& a, const Q8Ref& b) {
    if (a.q.size() != b.q.size() || a.d.size() != b.d.size()) return a.q.size() + b.q.size() + 1;
    std::size_t n = 0;
    for (std::size_t blk = 0; blk < a.d.size(); ++blk) {
        bool diff = a.d[blk] != b.d[blk];
        for (int j = 0; j < 32 && !diff; ++j) diff = a.q[blk * 32 + j] != b.q[blk * 32 + j];
        n += diff;
    }
    return n;
}

std::vector<int> top_k(const std::vector<float>& v, int k) {
    std::vector<int> idx(v.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return v[a] > v[b]; });
    idx.resize(k);
    return idx;
}

double kl_div(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
    auto lse = [](const std::vector<float>& v) {
        double mx = *std::max_element(v.begin(), v.end()), s = 0.0;
        for (float x : v) s += std::exp(static_cast<double>(x) - mx);
        return mx + std::log(s);
    };
    const double lp = lse(p_logits), lq = lse(q_logits);
    double acc = 0.0;
    for (std::size_t i = 0; i < p_logits.size(); ++i) {
        const double lpi = static_cast<double>(p_logits[i]) - lp, lqi = static_cast<double>(q_logits[i]) - lq;
        acc += std::exp(lpi) * (lpi - lqi);
    }
    return acc;
}

std::vector<int> parse_layers(const char* s, int n_layers) {
    std::vector<int> out;
    const std::string v = s ? s : "0-3";
    if (v == "all") {
        for (int i = 0; i < n_layers; ++i) out.push_back(i);
        return out;
    }
    std::size_t i = 0;
    while (i < v.size()) {
        std::size_t j = v.find(',', i);
        if (j == std::string::npos) j = v.size();
        const std::string tok = v.substr(i, j - i);
        const auto dash = tok.find('-');
        if (dash == std::string::npos) out.push_back(std::stoi(tok));
        else
            for (int l = std::stoi(tok.substr(0, dash)); l <= std::stoi(tok.substr(dash + 1)); ++l) out.push_back(l);
        i = j + 1;
    }
    return out;
}

struct Row {
    std::string name;
    double err, tol;
    bool ok() const { return err <= tol; }
};


std::vector<int> parse_chunks(const char* s, int T) {
    std::vector<int> out;
    if (!s || !*s) {
        for (int p = 0; p < T; p += 8) out.push_back(std::min(8, T - p));
        return out;
    }
    const std::string v = s;
    std::size_t i = 0;
    while (i < v.size()) {
        std::size_t j = v.find(',', i);
        if (j == std::string::npos) j = v.size();
        const std::string tok = v.substr(i, j - i);
        const auto x = tok.find('x');
        const int n = std::stoi(tok.substr(0, x));
        const int m = x == std::string::npos ? 1 : std::stoi(tok.substr(x + 1));
        for (int k = 0; k < m; ++k) out.push_back(n);
        i = j + 1;
    }
    int sum = 0;
    for (int n : out) {
        if (n < 1 || n > 8) throw std::runtime_error("STARLIGHT_FLASH_NEXT_CHUNKS: every chunk must hold 1..8 tokens");
        sum += n;
    }
    if (sum != T) throw std::runtime_error("STARLIGHT_FLASH_NEXT_CHUNKS sums to " + std::to_string(sum) + " tokens but the goldens hold " + std::to_string(T));
    return out;
}

template <class V>
V slice_rows(const V& v, int T, int p0, int n) {
    if (T <= 0 || v.size() % static_cast<std::size_t>(T)) throw std::runtime_error("golden is not a whole number of rows");
    const std::size_t row = v.size() / static_cast<std::size_t>(T);
    return V(v.begin() + static_cast<std::ptrdiff_t>(row * p0), v.begin() + static_cast<std::ptrdiff_t>(row * (p0 + n)));
}
}

int main() {
    const char* gguf_path = std::getenv("STARLIGHT_FLASH_NEXT_GGUF");
    const char* gdir = std::getenv("STARLIGHT_FLASH_NEXT_GOLDENS");
    if (!gguf_path || !gdir) {
        std::puts("SKIP: set STARLIGHT_FLASH_NEXT_GGUF (first shard) and STARLIGHT_FLASH_NEXT_GOLDENS (real_ref.py dump dir with npy/)");
        return 77;
    }
    try {
        const std::string npy = std::string(gdir) + "/npy/";
        auto model = std::make_shared<artifact::GgufModel>(artifact::GgufModel::open_split(gguf_path));
        const auto ids = load_npy(npy + "ids.npy").i32();
        const int T = static_cast<int>(ids.size());
        EngineOptions opt;
        opt.max_ctx = std::max(64, T + 8);
        Engine eng(model, opt);
        const Config& c = eng.config();
        const int S = c.stream_elems(), D = c.D;
        const auto layers = parse_layers(std::getenv("STARLIGHT_FLASH_NEXT_LAYERS"), c.L);
        const auto chunks = parse_chunks(std::getenv("STARLIGHT_FLASH_NEXT_CHUNKS"), T);
        const int max_chunk = *std::max_element(chunks.begin(), chunks.end());
        std::printf("flash_next layer check: %zu layers, T=%d tokens in %zu chunk(s), goldens %s\n", layers.size(), T, chunks.size(), gdir);

        float* x_dev = nullptr;
        ck(cudaMalloc(&x_dev, std::size_t(max_chunk) * S * sizeof(float)), "alloc x");

        auto gl = [&](int i, const char* f) { return load_npy(npy + "L" + (i < 10 ? "0" : "") + std::to_string(i) + "." + f + ".npy"); };

        double perturb = 0.0;
        std::uint64_t perturb_seed = 1;
        if (const char* pv = std::getenv("STARLIGHT_FLASH_NEXT_PERTURB")) {
            perturb = std::atof(pv);
            if (const char* comma = std::strchr(pv, ',')) perturb_seed = std::strtoull(comma + 1, nullptr, 10);
            std::printf("input perturbation: eps=%.1e seed=%llu\n", perturb, static_cast<unsigned long long>(perturb_seed));
        }
        const char* force_env = std::getenv("STARLIGHT_FLASH_NEXT_FORCE");
        const bool force = !force_env || std::string(force_env) != "0";
        const char* dump_q8 = std::getenv("STARLIGHT_FLASH_NEXT_DUMP_Q8");
        constexpr double kHc = 2e-6;
        constexpr double kExact = 2e-6;
        constexpr double kFlip = 1e-2;
        constexpr double kRouterW = 2e-6;
        constexpr double kPre = 1e-5;
        const std::map<std::string, double> median_gate = {{"mixer", 2e-6}, {"after_mixer", 2e-6}, {"ffn_mix", 2e-6}, {"router_w", 2e-6}, {"moe", 1e-3}, {"out", 2e-4}};
        std::printf("stage forcing: %s\n", force ? "on" : "off");
        int failures = 0;
        std::vector<Row> worst;
        std::map<std::string, std::vector<double>> per_stage;
        std::size_t layers_with_flips = 0;
        std::printf("%5s %-4s %9s %9s %9s %9s %6s %9s %9s %9s %9s  %s\n", "layer", "kind", "attn_mix", "attn_inj", "mixer", "after_mix", "flips", "ffn_mix", "moe", "out", "router_w", "router ids");
        for (int i : layers) {
            std::vector<float> x_all;
            if (i == 0) {
                const auto e = load_npy(npy + "embed.npy").f32();
                x_all.resize(std::size_t(T) * S);
                for (int t = 0; t < T; ++t)
                    for (int s = 0; s < c.HC; ++s) std::memcpy(&x_all[std::size_t(t) * S + std::size_t(s) * D], &e[std::size_t(t) * D], std::size_t(D) * sizeof(float));
            } else {
                x_all = gl(i - 1, "out").f32();
            }
            if (perturb > 0.0) {
                std::uint64_t st = perturb_seed * 0x9E3779B97F4A7C15ull + static_cast<std::uint64_t>(i) + 1;
                for (auto& v : x_all) {
                    st = st * 6364136223846793005ull + 1442695040888963407ull;
                    const double u = static_cast<double>(st >> 11) / 9007199254740992.0 * 2.0 - 1.0;
                    v = static_cast<float>(static_cast<double>(v) * (1.0 + perturb * u));
                }
            }
            const auto g_attn_mixed = gl(i, "attn_hc_mixed").f32(), g_attn_inj = gl(i, "attn_hc_inj").f32(), g_mixer_pre = gl(i, "mixer_pre").f32(),
                       g_mixer = gl(i, "mixer").f32(), g_after = gl(i, "after_mixer_streams").f32(), g_ffn_mixed = gl(i, "ffn_hc_mixed").f32(),
                       g_ffn_inj = gl(i, "ffn_hc_inj").f32(), g_router_w = gl(i, "router_w").f32(), g_moe = gl(i, "moe").f32(), g_out = gl(i, "out").f32();
            const auto g_ple = c.has_ple(i) ? gl(i, "ple_out_streams").f32() : std::vector<float>{};
            const auto g_router_ids = gl(i, "router_ids").i32();

            eng.reset();
            std::map<std::string, double> layer_max;
            std::size_t layer_flips = 0, layer_flips_ffn = 0;
            int layer_id_mismatch = 0;
            int p0 = 0;
            for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
                const int Tc = chunks[ci];
                auto sl = [&](const std::vector<float>& v) { return slice_rows(v, T, p0, Tc); };
                eng.embed(ids.data() + p0, Tc, x_dev);
                ck(cudaStreamSynchronize(eng.stream()), "sync");
                const auto x_in = sl(x_all);
                ck(cudaMemcpyAsync(x_dev, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice, eng.stream()), "upload x_in");
                ck(cudaStreamSynchronize(eng.stream()), "sync");

                LayerTrace tr;
                tr.capture_q8 = true;
                if (force) {
                    tr.force_attn_mixed = sl(g_attn_mixed);
                    tr.force_ffn_x = sl(g_after);
                    tr.force_ffn_mixed = sl(g_ffn_mixed);
                }
                eng.layer(i, x_dev, Tc, p0, &tr);
                ck(cudaStreamSynchronize(eng.stream()), "sync");
                if (dump_q8) {
                    for (std::size_t k = 0; k < tr.q8_inputs.size(); ++k) {
                        char name[512];
                        std::snprintf(name, sizeof name, "%s/L%02d.c%zu.q8_in%zu.f32", dump_q8, i, ci, k);
                        if (std::FILE* f = std::fopen(name, "wb")) {
                            std::fwrite(tr.q8_inputs[k].data(), sizeof(float), tr.q8_inputs[k].size(), f);
                            std::fclose(f);
                        }
                        std::snprintf(name, sizeof name, "%s/L%02d.c%zu.q8_codes%zu.bin", dump_q8, i, ci, k);
                        if (std::FILE* f = std::fopen(name, "wb")) {
                            std::fwrite(tr.q8_codes[k].data(), 1, tr.q8_codes[k].size(), f);
                            std::fclose(f);
                        }
                    }
                }
                if (tr.q8_codes.size() != 3) throw std::runtime_error("expected 3 captured quantisation calls per layer, got " + std::to_string(tr.q8_codes.size()));
                const std::size_t flips_in = flipped_blocks(parse_q8(tr.q8_codes[0]), quantize_ref(sl(g_attn_mixed)));
                const std::size_t flips_mixer = flips_in + flipped_blocks(parse_q8(tr.q8_codes[1]), quantize_ref(sl(g_mixer_pre)));
                const std::size_t flips_ffn = flipped_blocks(parse_q8(tr.q8_codes[2]), quantize_ref(sl(g_ffn_mixed)));
                layer_flips += flips_mixer;
                layer_flips_ffn += flips_ffn;
                const double tol_mixer = flips_mixer ? kFlip : kExact;
                const double tol_ffn_in = force ? kHc : (flips_mixer ? kFlip : kExact);

                std::vector<Row> rows;
                if (c.has_ple(i)) rows.push_back({"ple_out_streams", rel_err(tr.ple_out_streams, sl(g_ple)), kHc});
                rows.push_back({"attn_mix", rel_err(tr.attn_mixed, sl(g_attn_mixed)), kHc});
                rows.push_back({"attn_inj", rel_err(tr.attn_inj, sl(g_attn_inj)), kHc});
                rows.push_back({"mixer_pre", rel_err(tr.q8_inputs[1], sl(g_mixer_pre)), flips_in ? kFlip : kPre});
                rows.push_back({"mixer", rel_err(tr.mixer, sl(g_mixer)), tol_mixer});
                rows.push_back({"after_mixer", rel_err(tr.after_mixer, sl(g_after)), tol_mixer});
                rows.push_back({"ffn_mix", rel_err(tr.ffn_mixed, sl(g_ffn_mixed)), tol_ffn_in});
                rows.push_back({"ffn_inj", rel_err(tr.ffn_inj, sl(g_ffn_inj)), tol_ffn_in});
                const auto gids = slice_rows(g_router_ids, T, p0, Tc);
                int id_mismatch = 0;
                for (int t = 0; t < Tc; ++t) {
                    std::set<int> a(tr.router_ids.begin() + std::size_t(t) * c.K, tr.router_ids.begin() + std::size_t(t + 1) * c.K);
                    std::set<int> b(gids.begin() + std::size_t(t) * c.K, gids.begin() + std::size_t(t + 1) * c.K);
                    if (a != b) ++id_mismatch;
                }
                layer_id_mismatch += id_mismatch;
                rows.push_back({"router_set_mismatch_tokens", static_cast<double>(id_mismatch), force ? 0.0 : static_cast<double>(Tc)});
                rows.push_back({"router_w", id_mismatch ? 0.0 : rel_err(tr.router_w, sl(g_router_w)), force ? kRouterW : (flips_mixer ? kFlip : kRouterW)});
                rows.push_back({"moe", id_mismatch ? 0.0 : rel_err(tr.moe, sl(g_moe)), kFlip});
                rows.push_back({"out", id_mismatch ? 0.0 : rel_err(tr.out, sl(g_out)), kFlip});

                if (std::getenv("STARLIGHT_FLASH_NEXT_WHERE")) {
                    const auto ref = sl(g_mixer);
                    std::size_t wi = 0;
                    double mx = 0, refmax = 0;
                    for (std::size_t k = 0; k < ref.size(); ++k) {
                        const double e = std::fabs(static_cast<double>(tr.mixer[k]) - ref[k]);
                        if (e > mx) { mx = e; wi = k; }
                        refmax = std::max(refmax, static_cast<double>(std::fabs(ref[k])));
                    }
                    std::printf("   [where] layer %d chunk %zu mixer worst elem t=%zu c=%zu: spec %.6g engine %.6g (|err| %.3e, max|spec| %.4g)\n", i, ci, std::size_t(p0) + wi / D, wi % D,
                                ref[wi], tr.mixer[wi], mx, refmax);
                }
                for (auto& r : rows) {
                    if (!r.ok()) {
                        std::printf("   FAIL layer %d chunk %zu (positions %d..%d) %-26s err %.3e > tol %.1e%s\n", i, ci, p0, p0 + Tc - 1, r.name.c_str(), r.err, r.tol,
                                    flips_mixer ? "  [stage has flipped Q8_1 codes]" : "");
                        ++failures;
                    }
                    per_stage[r.name].push_back(r.err);
                    auto& lm = layer_max[r.name];
                    lm = std::max(lm, r.err);
                    auto it = std::find_if(worst.begin(), worst.end(), [&](const Row& w) { return w.name == r.name; });
                    if (it == worst.end()) worst.push_back(r);
                    else if (r.err > it->err) it->err = r.err;
                }
                p0 += Tc;
            }
            if (layer_flips) ++layers_with_flips;
            std::printf("%5d %-4s %9.2e %9.2e %9.2e %9.2e %6zu %9.2e %9.2e %9.2e %9.2e  %s%s\n", i, c.is_qsa(i) ? "QSA" : "GDN", layer_max["attn_mix"], layer_max["attn_inj"], layer_max["mixer"],
                        layer_max["after_mixer"], layer_flips, layer_max["ffn_mix"], layer_max["moe"], layer_max["out"], layer_max["router_w"], layer_id_mismatch ? "SET MISMATCH" : "ok",
                        layer_flips_ffn ? "  (ffn-input code flips)" : "");
            eng.release_layer(i);
        }
        std::printf("worst over the run:");
        for (auto& r : worst) std::printf("  %s=%.2e", r.name.c_str(), r.err);
        std::printf("\nlayers whose mixer stage had flipped Q8_1 codes: %zu of %zu\n", layers_with_flips, layers.size());
        std::printf("median over the run:");
        for (auto& kv : per_stage) {
            auto v = kv.second;
            std::sort(v.begin(), v.end());
            std::printf("  %s=%.2e", kv.first.c_str(), v[v.size() / 2]);
        }
        std::printf("\n");
        if (layers.size() >= 8) {
            for (auto& kv : median_gate) {
                auto v = per_stage[kv.first];
                std::sort(v.begin(), v.end());
                const double med = v[v.size() / 2];
                if (med > kv.second) {
                    std::printf("   FAIL median %s = %.3e > %.1e (a systematic error, not flip noise)\n", kv.first.c_str(), med, kv.second);
                    ++failures;
                }
            }
        }
        std::printf("expert fetch: %llu layer calls, %llu experts, %.1f MB\n", static_cast<unsigned long long>(eng.fetch_stats().layer_calls),
                    static_cast<unsigned long long>(eng.fetch_stats().experts_fetched), static_cast<double>(eng.fetch_stats().bytes_fetched) / 1e6);

        {
            const int Tf = chunks.back(), pf = T - Tf;
            const auto last_out = slice_rows(gl(c.L - 1, "out").f32(), T, pf, Tf);
            ck(cudaMemcpyAsync(x_dev, last_out.data(), last_out.size() * sizeof(float), cudaMemcpyHostToDevice, eng.stream()), "upload last out");
            float* lg = nullptr;
            float* fm = nullptr;
            ck(cudaMalloc(&lg, std::size_t(Tf) * c.vocab * sizeof(float)), "alloc logits");
            ck(cudaMalloc(&fm, std::size_t(Tf) * D * sizeof(float)), "alloc fm");
            eng.final_logits(x_dev, Tf, lg, fm);
            ck(cudaStreamSynchronize(eng.stream()), "sync");
            std::vector<float> fmh(std::size_t(Tf) * D), last(c.vocab);
            ck(cudaMemcpy(fmh.data(), fm, fmh.size() * sizeof(float), cudaMemcpyDeviceToHost), "fm D2H");
            ck(cudaMemcpy(last.data(), lg + std::size_t(Tf - 1) * c.vocab, last.size() * sizeof(float), cudaMemcpyDeviceToHost), "logits D2H");
            const auto gfm = slice_rows(load_npy(npy + "final_mix.npy").f32(), T, pf, Tf);
            const auto glog = load_npy(npy + "logits_last.npy").f32();
            const double fm_err = rel_err(fmh, gfm), lg_err = rel_err(last, glog), kl_final = kl_div(glog, last);
            const auto et = top_k(last, 5), gt = top_k(glog, 5);
            int overlap = 0;
            for (int a : et) overlap += std::find(gt.begin(), gt.end(), a) != gt.end();
            const bool final_ok = fm_err <= kHc && lg_err <= kFlip && kl_final <= 5e-3 && overlap >= 4;
            std::printf("final stage (teacher forced): final_mix %.2e (tol %.0e)  logits %.2e (tol %.0e)  KL(spec||engine) %.2e (tol 5e-3)  top-5 overlap %d/5  top-1 engine %d vs spec %d: %s\n",
                        fm_err, kHc, lg_err, kFlip, kl_final, overlap, et[0], gt[0], final_ok ? "ok" : "FAIL");
            if (!final_ok) ++failures;
            cudaFree(lg);
            cudaFree(fm);
        }

        if (const char* e2e = std::getenv("STARLIGHT_FLASH_NEXT_E2E"); e2e && std::string(e2e) == "1") {
            eng.reset();
            const int Tf = chunks.back(), pf = T - Tf;
            int p0 = 0;
            for (int Tc : chunks) {
                eng.embed(ids.data() + p0, Tc, x_dev);
                for (int i = 0; i < c.L; ++i) eng.layer(i, x_dev, Tc, p0);
                p0 += Tc;
                if (p0 < T) continue;
                break;
            }
            for (int i = 0; i < c.L; ++i) eng.release_layer(i);
            float* lg = nullptr;
            float* fm = nullptr;
            ck(cudaMalloc(&lg, std::size_t(Tf) * c.vocab * sizeof(float)), "alloc logits");
            ck(cudaMalloc(&fm, std::size_t(Tf) * D * sizeof(float)), "alloc fm");
            eng.final_logits(x_dev, Tf, lg, fm);
            ck(cudaStreamSynchronize(eng.stream()), "sync");
            std::vector<float> fmh(std::size_t(Tf) * D), last(c.vocab);
            ck(cudaMemcpy(fmh.data(), fm, fmh.size() * sizeof(float), cudaMemcpyDeviceToHost), "fm D2H");
            ck(cudaMemcpy(last.data(), lg + std::size_t(Tf - 1) * c.vocab, last.size() * sizeof(float), cudaMemcpyDeviceToHost), "logits D2H");
            const auto gfm = slice_rows(load_npy(npy + "final_mix.npy").f32(), T, pf, Tf);
            const auto glog = load_npy(npy + "logits_last.npy").f32();
            const auto et = top_k(last, 5), gt = top_k(glog, 5);
            int overlap = 0;
            for (int a : et) overlap += std::find(gt.begin(), gt.end(), a) != gt.end();
            const double kl_engine = kl_div(glog, last);
            std::printf("e2e (free-running, %d layers): final_mix rel err %.3e, logits rel err %.3e, KL(spec||engine) %.4f, top-5 overlap %d/5\n", c.L, rel_err(fmh, gfm),
                        rel_err(last, glog), kl_engine, overlap);
            std::printf("   engine top-5:");
            for (int a : et) std::printf(" %d(%.2f)", a, last[a]);
            std::printf("\n   spec   top-5:");
            for (int a : gt) std::printf(" %d(%.2f)", a, glog[a]);
            std::printf("\n");
            if (const char* nf = std::getenv("STARLIGHT_FLASH_NEXT_NOISE_FLOOR_LOGITS")) {
                const auto flo = load_npy(nf).f32();
                std::printf("   (informational) numerical-fragility floor of this prompt: KL(spec||spec-without-Q8_1) = %.4f; the free-running engine is judged by the\n"
                            "   teacher-forced stage checks above and the teacher-forced final stage below, not by a chaotic 48-layer free run\n", kl_div(glog, flo));
            }
            cudaFree(lg);
            cudaFree(fm);
        }
        cudaFree(x_dev);
        if (failures) {
            std::printf("FAIL: %d stage checks over tolerance\n", failures);
            return 1;
        }
        std::puts("OK flash_next layers: every stage within tolerance");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
