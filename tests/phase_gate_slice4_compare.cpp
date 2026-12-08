#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <openssl/sha.h>

#include "kvarn_slice4_cpu_ref.h"
#include "phase_gate_artifact_io.h"

using namespace slice4ref;

namespace {

std::string sha16(const void* d, std::size_t n) {
    std::uint8_t h[SHA256_DIGEST_LENGTH];
    SHA256(static_cast<const std::uint8_t*>(d), n, h);
    static const char* hx = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < 8; ++i) { s.push_back(hx[h[i] >> 4]); s.push_back(hx[h[i] & 0xF]); }
    return s;
}

struct Row {
    const char* id;
    bool pass = false;
    bool cascade = false;
    bool synth = false;
    std::string sha;
    std::string detail;
};

}

#include <immintrin.h>
static inline float pg_half_rne(float v) {
    return _cvtsh_ss(_cvtss_sh(v, 0x00 ));
}

int main(int argc, char** argv) {
    std::string dir, baseline_file, synth_list;
    std::string pos_mode = "mtp";
    std::string bt_mode = "identity";
    bool kernel_dumps = false;
    std::string tol_file;
    double g_scale = 1.0 / 16.0;
    int d1_layout = 0;
    RefConfig cfg;
    double tol = 1e-4;
    std::uint64_t expect_hi = 0x7cf4b3a65e26c1e8ULL;
    bool sha_gate = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h" || a == "--contract") {
            std::printf("usage: %s --dump-dir DIR [options]\n", argv[0]);
            std::printf("EXIT-CONTRACT: 0=PASS; 2=USAGE; 4=D4_FAIL; 5=D5_FAIL; 6=D6_FAIL; 7=D7_FAIL; 90=PARSE_FAIL\n");
            std::printf("PASS-SET: 0\n");
            return 0;
        }
        else if (a == "--dump-dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--tol" && i + 1 < argc) tol = std::atof(argv[++i]);
        else if (a == "--baseline" && i + 1 < argc) baseline_file = argv[++i];
        else if (a == "--expect-sha-hi" && i + 1 < argc) expect_hi = std::strtoull(argv[++i], nullptr, 16);
        else if (a == "--no-sha-gate") sha_gate = false;
        else if (a == "--synthetic" && i + 1 < argc) synth_list = argv[++i];
        else if (a == "--pos-mode" && i + 1 < argc) pos_mode = argv[++i];
        else if (a == "--block-table" && i + 1 < argc) bt_mode = argv[++i];
        else if (a == "--d1-interleaved") d1_layout = 1;
        else if (a == "--q-heads" && i + 1 < argc) cfg.q_heads = std::atoi(argv[++i]);
        else if (a == "--kv-heads" && i + 1 < argc) cfg.kv_heads = std::atoi(argv[++i]);
        else if (a == "--split-scale" && i + 1 < argc) cfg.decode_split_scale = std::atoi(argv[++i]);
        else if (a == "--split-count" && i + 1 < argc) cfg.split_count = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) cfg.token_tile = std::atoi(argv[++i]);
        else if (a == "--scale" && i + 1 < argc) g_scale = std::atof(argv[++i]);
        else if (a == "--kernel-dumps") kernel_dumps = true;
        else if (a == "--tolerances" && i + 1 < argc) tol_file = argv[++i];
        else { std::printf("usage: %s --dump-dir DIR [--tol R] [--baseline FILE] [--expect-sha-hi HEX] [--no-sha-gate]\n", argv[0]); return 2; }
    }
    if (dir.empty()) return 2;

    struct Gates {
        double d4_rel = 1e-4, d5_rel = 1e-5;
        double d6_vrms = 1.5e-3, d6_rel2 = 1e-3, d6_absfrac = 1e-2; long d6_ulp = 8;
        double d7_vrms = 1e-3, d7_rel2 = 1e-3; long d7_ulp = 8;
    } gates;
    if (!tol_file.empty()) {
        std::ifstream tf(tol_file);
        if (!tf) { std::printf("cannot open --tolerances %s\n", tol_file.c_str()); return 2; }
        std::string body((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        auto phase_block = [&](const std::string& id) {
            const std::size_t k = body.find("\"" + id + "\"");
            if (k == std::string::npos) return std::string();
            const std::size_t e = body.find("\"D", k + 3);
            return body.substr(k, e == std::string::npos ? std::string::npos : e - k);
        };
        auto get_num = [&](const std::string& blk, const std::string& key, double& out) {
            const std::size_t k = blk.find("\"" + key + "\"");
            if (k == std::string::npos) return false;
            const std::size_t c = blk.find(':', k);
            if (c == std::string::npos) return false;
            try { out = std::stod(blk.substr(c + 1)); } catch (...) { return false; }
            return true;
        };
        double v;
        const auto b4 = phase_block("D4"), b5 = phase_block("D5"), b6 = phase_block("D6"), b7 = phase_block("D7");
        if (get_num(b4, "max_rel", v)) gates.d4_rel = v;
        if (get_num(b5, "max_rel", v)) gates.d5_rel = v;
        if (get_num(b6, "vecRMS", v)) gates.d6_vrms = v;
        if (get_num(b6, "relL2", v)) gates.d6_rel2 = v;
        if (get_num(b6, "ulp_material", v)) gates.d6_ulp = static_cast<long>(v);
        if (get_num(b7, "vecRMS", v)) gates.d7_vrms = v;
        if (get_num(b7, "ulp_material", v)) gates.d7_ulp = static_cast<long>(v);
        std::printf("tolerances from %s: D4 %.2e D5 %.2e D6 vrms %.2e ulp %ld | D7 vrms %.2e ulp %ld\n",
                    tol_file.c_str(), gates.d4_rel, gates.d5_rel, gates.d6_vrms, gates.d6_ulp,
                    gates.d7_vrms, gates.d7_ulp);
    }

    auto load = [&](const char* name, phasegate::ArtDType want, phasegate::ArtifactFile& out) -> bool {
        if (!out.read(dir + "/phase_" + name + ".bin")) {
            std::printf("%-6s PARSE-FAIL  (missing or bad PHS1 header: phase_%s.bin)\n", name, name);
            return false;
        }
        if (out.dtype != want) {
            std::printf("%-6s PARSE-FAIL  (dtype %u != expected %u)\n", name,
                        static_cast<unsigned>(out.dtype), static_cast<unsigned>(want));
            return false;
        }
        return true;
    };

    phasegate::ArtifactFile fD1, fT, fQ, fD4, fD5, fD6, fD7;
    if (!load("D1", phasegate::ArtDType::u8, fD1) || !load("T", phasegate::ArtDType::fp32, fT) ||
        !load("Q", phasegate::ArtDType::bf16, fQ) || !load("D4", phasegate::ArtDType::fp32, fD4) ||
        !load("D5", phasegate::ArtDType::fp32, fD5) || !load("D6", phasegate::ArtDType::fp32, fD6) ||
        !load("D7", phasegate::ArtDType::bf16, fD7))
        return 90;

    phasegate::ArtifactFile fTail;
    const bool have_tail = fTail.read(dir + "/phase_tail.bin") &&
                           fTail.dtype == phasegate::ArtDType::bf16;

    if (sha_gate)
    for (auto* f : {&fD1, &fT, &fQ, &fD4, &fD5, &fD6, &fD7})
        if (f->prompt_sha256_hi != expect_hi) {
            std::printf("prompt_sha256_hi mismatch (got %016llx want %016llx) — artifacts from a different pinned input\n",
                        static_cast<unsigned long long>(f->prompt_sha256_hi),
                        static_cast<unsigned long long>(expect_hi));
            return 90;
        }

    const int rows = cfg.token_tile * cfg.group_size();
    const int tokens = cfg.token_tile;
    const std::size_t d4_elems = fD4.data.size() / sizeof(float);
    if (d4_elems % static_cast<std::size_t>(rows) != 0) {
        std::printf("D4 shape not divisible by rows=%d\n", rows); return 90;
    }
    const int window = static_cast<int>(d4_elems / rows);
    const int n_pages = static_cast<int>(fD1.data.size() / 12288);
    const int key_base = n_pages * kPageKeys;
    const int tail_count = window - key_base;
    if (tail_count < 0 || tail_count > kPageKeys || fT.data.size() != static_cast<std::size_t>(n_pages) * 1152 * 4) {
        std::printf("shape inconsistency: window=%d pages=%d tail=%d T_bytes=%zu\n",
                    window, n_pages, tail_count, fT.data.size()); return 90;
    }
    const std::size_t q_elems = fQ.data.size() / 2;
    if (q_elems != static_cast<std::size_t>(rows) * kD) {
        std::printf("phase_Q.bin must be [rows][256] bf16 (got %zu elems)\n", q_elems); return 90;
    }
    if (tail_count > 0) {
        if (!have_tail || fTail.data.size() != static_cast<std::size_t>(tail_count) * kD * 2 * 2) {
            std::printf("tail_count=%d requires phase_tail.bin bf16 [tail][%d]x2 (got %zu B)\n",
                        tail_count, kD, have_tail ? fTail.data.size() : 0); return 90;
        }
    }

    const auto* codes = fD1.data.data();
    std::vector<float> T_h(fT.data.size() / 4);
    {
        const auto* T_raw = reinterpret_cast<const float*>(fT.data.data());
        for (std::size_t i = 0; i < T_h.size(); ++i) T_h[i] = pg_half_rne(T_raw[i]);
    }
    const float* T = T_h.data();
    const auto* q_s = reinterpret_cast<const std::uint16_t*>(fQ.data.data());
    const auto* gpu_d4 = reinterpret_cast<const float*>(fD4.data.data());
    const auto* gpu_d5 = reinterpret_cast<const float*>(fD5.data.data());
    const auto* gpu_d6 = reinterpret_cast<const float*>(fD6.data.data());
    const auto* gpu_d7 = reinterpret_cast<const std::uint16_t*>(fD7.data.data());

    std::vector<std::uint16_t> K_all(window * kD), V_all(window * kD);
    const int n_tiles = pg_div_up(window, kBc);
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k0 = tile * kBc;
        std::uint16_t ks[kBc * kD], vs[kBc * kD];
        if (k0 >= key_base) {
            if (!have_tail) {
                for (int i = 0; i < kBc * kD; ++i) { ks[i] = 0; vs[i] = 0; }
            } else {
                const auto* tb = reinterpret_cast<const std::uint16_t*>(fTail.data.data());
                std::vector<float> tk(static_cast<std::size_t>(tail_count) * kD),
                    tv(static_cast<std::size_t>(tail_count) * kD);
                for (std::size_t i = 0; i < tk.size(); ++i) tk[i] = pg_bf16_to_f(tb[i]);
                for (std::size_t i = 0; i < tv.size(); ++i) tv[i] = pg_bf16_to_f(tb[tk.size() + i]);
                tail_rows_bf16(tk.data(), tv.data(), tail_count, k0, key_base, ks, vs);
            }
        } else {
            const int pg = k0 >> 6, poff = k0 & 63;
            const int phys = (bt_mode == "perm73") ? (pg * 7 + 3) % n_pages : pg;
            const std::size_t kbase = d1_layout ? static_cast<std::size_t>(phys) * 12288
                                                : static_cast<std::size_t>(phys) * kD * 32;
            const std::size_t vbase = d1_layout ? kbase + static_cast<std::size_t>(kD) * 32
                                                : static_cast<std::size_t>(n_pages) * kD * 32 +
                                                      static_cast<std::size_t>(phys) * kPageKeys * (kD / 4);
            dequant_k_tile(codes + kbase,
                           T + static_cast<std::size_t>(phys) * 1152, poff, ks);
            dequant_v_tile(codes + vbase,
                           T + static_cast<std::size_t>(phys) * 1152, poff, vs);
        }
        const int cnt = std::min(kBc, window - k0);
        std::memcpy(K_all.data() + static_cast<std::size_t>(k0) * kD, ks,
                    static_cast<std::size_t>(cnt) * kD * sizeof(std::uint16_t));
        std::memcpy(V_all.data() + static_cast<std::size_t>(k0) * kD, vs,
                    static_cast<std::size_t>(cnt) * kD * sizeof(std::uint16_t));
    }

    std::vector<int> row_pos(rows);
    for (int r = 0; r < rows; ++r) {
        int qh, tk; row_to_qt(cfg, r, 0, qh, tk);
        row_pos[r] = (pos_mode == "last") ? window - 1 : window - tokens + tk;
    }
    const float scale = static_cast<float>(g_scale);
    const auto sr = split_range(cfg, window, 0);

    const bool kd = kernel_dumps;
    D4View d4ref;
    std::vector<float> d5ref;
    std::vector<float> d6ref;
    D7View d7;
    double d5_tol = tol, d6_tol = tol;
    bool d6_dist = false;
    if (kd) {
        d4ref = d4_scores(q_s, K_all.data(), rows, window, row_pos.data(), sr.start, sr.end, scale);
        D4View s_gpu{rows, window, std::vector<float>(gpu_d4, gpu_d4 + static_cast<std::size_t>(rows) * window)};
        d5ref = d5_online_from_d4(s_gpu);
        d5_tol = 1e-5;
        d6ref = d6_chain_from_p(std::vector<float>(gpu_d5, gpu_d5 + static_cast<std::size_t>(rows) * window),
                                s_gpu, rows, window, V_all.data());
        d6_dist = true;
        const D5View d5 = d5_softmax(d4ref);
        const D6View d6 = d6_pv(d4ref, d5, V_all.data());
        d7 = d7_reduce_single_split(d6, d5);
    } else {
        d4ref = d4_scores(q_s, K_all.data(), rows, window, row_pos.data(), sr.start, sr.end, scale);
        const D5View d5 = d5_softmax(d4ref);
        d5ref.assign(d5.prob.begin(), d5.prob.end());
        const D6View d6 = d6_pv(d4ref, d5, V_all.data());
        d6ref = d6.acc;
        d7 = d7_reduce_single_split(d6, d5);
    }

    Row rD4{"D4"}, rD5{"D5"}, rD6{"D6"}, rD7{"D7"};
    auto fp_compare = [](Row& r, const float* gpu, const float* ref, std::size_t n,
                         double t, const char* unit) {
        double rms2 = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            if (std::isfinite(ref[i])) rms2 += static_cast<double>(ref[i]) * ref[i];
        const double floorv = 1e-2 * std::sqrt(rms2 / static_cast<double>(n));
        double worst = 0.0; std::size_t wi = 0; int mask_mismatch = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const bool gi = std::isinf(gpu[i]) && gpu[i] < 0;
            const bool ri = std::isinf(ref[i]) && ref[i] < 0;
            if (gi != ri) { ++mask_mismatch; continue; }
            if (gi) continue;
            const double den = std::max(static_cast<double>(std::fabs(ref[i])), floorv) + 1e-30;
            const double e = std::fabs(gpu[i] - ref[i]) / den;
            if (e > worst) { worst = e; wi = i; }
        }
        r.pass = worst <= t && mask_mismatch == 0;
        char buf[160];
        std::snprintf(buf, sizeof buf, "max_rel=%.3e@%zu (tol %.0e) mask_mismatch=%d", worst, wi, t, mask_mismatch);
        r.detail = buf;
    };
    fp_compare(rD4, gpu_d4, d4ref.score.data(), static_cast<std::size_t>(rows) * window, tol_file.empty() ? tol : gates.d4_rel, "rel");
    fp_compare(rD5, gpu_d5, d5ref.data(), static_cast<std::size_t>(rows) * window, tol_file.empty() ? d5_tol : gates.d5_rel, "rel");
    if (d6_dist) {
        auto mono = [](std::uint16_t b) -> std::int32_t {
            return (b & 0x8000u) ? static_cast<std::int32_t>(~b) : static_cast<std::int32_t>(b | 0x8000u);
        };
        long worst_ulp = 0; std::size_t wi = 0; double e2 = 0, n2 = 0; std::size_t exact = 0;
        double wabs = 0; std::size_t wai = 0;
        const std::size_t n = static_cast<std::size_t>(rows) * kD;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint16_t gb = pg_bf16_rne(gpu_d6[i]), rb = pg_bf16_rne(d6ref[i]);
            const long du = std::labs(mono(gb) - mono(rb));
            if (std::fabs(d6ref[i]) >= 1e-3f && du > worst_ulp) { worst_ulp = du; wi = i; }
            const double ad = std::fabs(static_cast<double>(gpu_d6[i]) - d6ref[i]);
            if (ad > wabs) { wabs = ad; wai = i; }
            e2 += ad * ad;
            n2 += static_cast<double>(d6ref[i]) * d6ref[i];
            if (gb == rb) ++exact;
        }
        const double vrms = std::sqrt(e2 / (n2 + 1e-30));
        const double vd = std::sqrt(e2) / (std::sqrt(n2) + 1e-30);
        const double scale_rms = std::sqrt(n2 / n);
        const double absfrac = tol_file.empty() ? 1e-2 : gates.d6_absfrac;
        const double vrms_tol = tol_file.empty() ? 1.5e-3 : gates.d6_vrms;
        const double vd_tol = tol_file.empty() ? 1e-3 : gates.d6_rel2;
        const long ulp_tol = tol_file.empty() ? 8 : gates.d6_ulp;
        const bool elem_ok = wabs <= absfrac * scale_rms;
        rD6.pass = vrms <= vrms_tol && vd <= vd_tol && worst_ulp <= ulp_tol && elem_ok;
        char buf[240];
        std::snprintf(buf, sizeof buf, "vecRMS=%.3e (tol %.0e) relL2=%.3e worstAbs=%.3e (tol %.0e·rms=%.3e)@%zu worstULP=%ld@%zu exact=%zu/%zu",
                      vrms, vrms_tol, vd, wabs, absfrac, absfrac * scale_rms, wai, worst_ulp, wi, exact, n);
        rD6.detail = buf;
    } else {
        fp_compare(rD6, gpu_d6, d6ref.data(), static_cast<std::size_t>(rows) * kD, tol, "rel");
    }
    {
        auto mono = [](std::uint16_t b) -> std::int32_t {
            return (b & 0x8000u) ? static_cast<std::int32_t>(~b) : static_cast<std::int32_t>(b | 0x8000u);
        };
        long worst_ulp = 0; std::size_t wi = 0;
        double e2 = 0.0, n2 = 0.0; std::size_t exact = 0;
        const std::size_t n = static_cast<std::size_t>(rows) * kD;
        for (std::size_t i = 0; i < n; ++i) {
            const double g = pg_bf16_to_f(gpu_d7[i]), r = pg_bf16_to_f(d7.out[i]);
            if (gpu_d7[i] == d7.out[i]) ++exact;
            const long du = std::labs(mono(gpu_d7[i]) - mono(d7.out[i]));
            if (std::fabs(r) >= 1e-3f && du > worst_ulp) { worst_ulp = du; wi = i; }
            e2 += (g - r) * (g - r);
            n2 += r * r;
        }
        const double vrms = std::sqrt(e2 / (n2 + 1e-30));
        const double vd7 = std::sqrt(e2) / (std::sqrt(n2) + 1e-30);
        const double vrms_tol7 = tol_file.empty() ? 1.5e-3 : gates.d7_vrms;
        const long ulp_tol7 = tol_file.empty() ? 8 : gates.d7_ulp;
        rD7.pass = vrms <= vrms_tol7 && vd7 <= gates.d7_rel2 && worst_ulp <= ulp_tol7;
        char buf[160];
        std::snprintf(buf, sizeof buf, "vecRMS=%.3e (tol %.0e) relL2=%.3e worstULP=%ld@%zu exact=%zu/%zu",
                      vrms, vrms_tol7, vd7, worst_ulp, wi, exact, n);
        rD7.detail = buf;
    }
    rD4.sha = sha16(fD4.data.data(), fD4.data.size());
    rD5.sha = sha16(fD5.data.data(), fD5.data.size());
    rD6.sha = sha16(fD6.data.data(), fD6.data.size());
    rD7.sha = sha16(fD7.data.data(), fD7.data.size());
    (void)kd;

    Row* rows_v[] = {&rD4, &rD5, &rD6, &rD7};
    auto is_synth = [&](const char* id) {
        return synth_list.find(id) != std::string::npos;
    };
    for (auto* r : rows_v) r->synth = is_synth(r->id);
    int first_fail = 0;
    for (int i = 0; i < 4; ++i) {
        if (rows_v[i]->synth) continue;
        if (first_fail) { rows_v[i]->cascade = true; continue; }
        if (!rows_v[i]->pass) first_fail = i + 4;
    }

    std::printf("starlight_phase_gate_slice4_compare  (production route, M1)\n");
    std::printf("window=%d pages=%d tail=%d rows=%d tol=%.0e\n", window, n_pages, tail_count, rows, tol);
    for (int i = 0; i < 4; ++i) {
        const Row& r = *rows_v[i];
        const char* st = r.synth ? "SYNTH" : (r.cascade ? "CASCADE" : (r.pass ? "PASS" : "FAIL"));
        std::printf("%-6s %-8s sha %s  %s%s%s\n", r.id, st, r.sha.c_str(), r.detail.c_str(),
                    r.cascade ? "  (upstream broken)" : "",
                    r.synth ? "  (host-fabricated, informational)" : "");
    }
    std::printf("exit=%d\n", first_fail);
    return first_fail;
}
