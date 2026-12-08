#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kvarn_slice4_cpu_ref.h"
#include "phase_gate_artifact_io.h"
#include "phase_gate_pinned_input.h"

using namespace slice4ref;

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "/tmp/pg_synth";
    const int n_pages = 2;
    const int tail_count = 10;
    const int window = n_pages * kPageKeys + tail_count;
    const int key_base = n_pages * kPageKeys;
    const int rows = 24, tokens = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    auto pin = phasegate::PinnedInputCpu::make(0x5eedu, 16, 16);

    std::mt19937 rng(0xF00Du);
    std::uniform_real_distribution<float> scl(0.01f, 0.05f), zpu(-0.05f, 0.05f);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(n_pages) * (kD * 32 + kPageKeys * (kD / 4)));
    for (auto& x : codes) x = static_cast<std::uint8_t>(rng());
    std::vector<float> T(static_cast<std::size_t>(n_pages) * 1152);
    for (int pg = 0; pg < n_pages; ++pg) {
        float* t = T.data() + pg * 1152;
        for (int d = 0; d < kD; ++d) { t[d] = scl(rng); t[256 + d] = zpu(rng); t[576 + d] = scl(rng); }
        for (int j = 0; j < kPageKeys; ++j) { t[512 + j] = scl(rng); t[832 + j] = zpu(rng); t[1088 + j] = scl(rng); }
    }

    std::vector<std::uint16_t> q_s(static_cast<std::size_t>(rows) * kD);
    for (int r = 0; r < rows; ++r) {
        int qh, tk; row_to_qt(RefConfig{}, r, 0, qh, tk);
        std::vector<float> q(kD);
        for (int d = 0; d < kD; ++d) q[d] = pin.q_f[(d + tk * 7) % kD];
        rot_q_bf16(q.data(), q_s.data() + r * kD);
    }

    std::vector<std::uint16_t> K_all(window * kD), V_all(window * kD);
    std::vector<std::uint16_t> tail_k(static_cast<std::size_t>(tail_count) * kD),
        tail_v(static_cast<std::size_t>(tail_count) * kD);
    for (std::size_t i = 0; i < tail_k.size(); ++i) tail_k[i] = pg_bf16_rne(pin.k_f[i % pin.k_f.size()]);
    for (std::size_t i = 0; i < tail_v.size(); ++i) tail_v[i] = pg_bf16_rne(pin.v_f[i % pin.v_f.size()]);
    for (int tile = 0; tile < pg_div_up(window, kBc); ++tile) {
        const int k0 = tile * kBc;
        if (k0 >= key_base) {
            std::vector<float> tk(static_cast<std::size_t>(tail_count) * kD),
                tv(static_cast<std::size_t>(tail_count) * kD);
            for (std::size_t i = 0; i < tk.size(); ++i) tk[i] = pg_bf16_to_f(tail_k[i]);
            for (std::size_t i = 0; i < tv.size(); ++i) tv[i] = pg_bf16_to_f(tail_v[i]);
            std::vector<std::uint16_t> ks(static_cast<std::size_t>(kBc) * kD),
                vs(static_cast<std::size_t>(kBc) * kD);
            tail_rows_bf16(tk.data(), tv.data(), tail_count, k0, key_base, ks.data(), vs.data());
            const int cnt = std::min(kBc, window - k0);
            std::memcpy(K_all.data() + static_cast<std::size_t>(k0) * kD, ks.data(),
                        static_cast<std::size_t>(cnt) * kD * sizeof(std::uint16_t));
            std::memcpy(V_all.data() + static_cast<std::size_t>(k0) * kD, vs.data(),
                        static_cast<std::size_t>(cnt) * kD * sizeof(std::uint16_t));
            continue;
        }
        const int pg = k0 >> 6, poff = k0 & 63;
        dequant_k_tile(codes.data() + static_cast<std::size_t>(pg) * kD * 32,
                       T.data() + pg * 1152, poff, K_all.data() + static_cast<std::size_t>(k0) * kD);
        dequant_v_tile(codes.data() + static_cast<std::size_t>(n_pages) * kD * 32 +
                       static_cast<std::size_t>(pg) * kPageKeys * (kD / 4),
                       T.data() + pg * 1152, poff, V_all.data() + static_cast<std::size_t>(k0) * kD);
    }

    std::vector<int> row_pos(rows);
    for (int r = 0; r < rows; ++r) { int qh, tk; row_to_qt(RefConfig{}, r, 0, qh, tk); row_pos[r] = window - tokens + tk; }
    const auto sr = split_range(RefConfig{}, window, 0);
    const D4View d4 = d4_scores(q_s.data(), K_all.data(), rows, window, row_pos.data(), sr.start, sr.end, scale);
    const D5View d5 = d5_softmax(d4);
    const D6View d6 = d6_pv(d4, d5, V_all.data());
    const D7View d7 = d7_reduce_single_split(d6, d5);

    auto dump = [&](const char* name, phasegate::ArtDType dt, const void* p, std::size_t bytes) {
        phasegate::ArtifactFile f;
        f.dtype = dt;
        f.prompt_sha256_hi = pin.sha_hi;
        f.data.assign(static_cast<const std::uint8_t*>(p), static_cast<const std::uint8_t*>(p) + bytes);
        if (!f.write(dir + "/phase_" + name + ".bin")) { std::printf("write fail %s\n", name); exit(1); }
    };
    dump("D1", phasegate::ArtDType::u8, codes.data(), codes.size());
    dump("T", phasegate::ArtDType::fp32, T.data(), T.size() * sizeof(float));
    dump("Q", phasegate::ArtDType::bf16, q_s.data(), q_s.size() * sizeof(std::uint16_t));
    {
        std::vector<std::uint8_t> tp(tail_k.size() * 2 + tail_v.size() * 2);
        std::memcpy(tp.data(), tail_k.data(), tail_k.size() * 2);
        std::memcpy(tp.data() + tail_k.size() * 2, tail_v.data(), tail_v.size() * 2);
        dump("tail", phasegate::ArtDType::bf16, tp.data(), tp.size());
    }
    dump("D4", phasegate::ArtDType::fp32, d4.score.data(), d4.score.size() * sizeof(float));
    dump("D5", phasegate::ArtDType::fp32, d5.prob.data(), d5.prob.size() * sizeof(float));
    dump("D6", phasegate::ArtDType::fp32, d6.acc.data(), d6.acc.size() * sizeof(float));
    dump("D7", phasegate::ArtDType::bf16, d7.out.data(), d7.out.size() * sizeof(std::uint16_t));
    std::printf("synthetic dumps written to %s (window=%d rows=%d, tail=%d)\n", dir.c_str(), window, rows, tail_count);
    return 0;
}
