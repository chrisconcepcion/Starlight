#include "ops/dflash2/dflash2_block.cuh"

#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;
namespace d2 = starlight::ops::dflash2;

namespace {

using u16 = std::uint16_t;
using u32 = std::uint32_t;

struct Shape { int top_k, n_pred, R; };

enum class Data { Uniform, WideCancel, Specials, AllEqual, Cancel };
const char* data_name(Data d) {
    switch (d) {
        case Data::Uniform:    return "uniform";
        case Data::WideCancel: return "wide_cancel";
        case Data::Specials:   return "specials";
        case Data::Cancel:     return "cancel";
        default:               return "all_equal";
    }
}

std::vector<u16> make(std::mt19937& g, std::size_t n, Data d) {
    std::vector<u16> v(n);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    switch (d) {
        case Data::Uniform:
            for (auto& x : v) { x = f32_to_bf16(u(g)); }
            break;
        case Data::WideCancel: {
            std::uniform_real_distribution<float> e(-4.0F, 4.0F);
            for (auto& x : v) { x = f32_to_bf16((g() & 1 ? 1.0F : -1.0F) * std::pow(10.0F, e(g)) * u(g)); }
            break;
        }
        case Data::Specials: {
            const u16 sp[10] = {0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x0000, 0x8000, 0x0001, 0x8001, 0x7f7f, 0xff7f};
            for (auto& x : v) { x = (g() % 5 == 0) ? sp[g() % 10] : f32_to_bf16(u(g)); }
            break;
        }
        case Data::Cancel:
            break;
        default:
            for (auto& x : v) { x = f32_to_bf16(0.5F); }
    }
    return v;
}

std::vector<u16> make_cancel(std::mt19937& g, int rows, int R, bool negate) {
    std::vector<u16> v(static_cast<std::size_t>(rows) * R, 0);
    std::normal_distribution<float> n(0.0F, 1.0F);
    const int h = R / 2;
    for (int r = 0; r < rows; ++r) {
        u16* row = v.data() + static_cast<std::size_t>(r) * R;
        for (int i = 0; i < h; ++i) {
            float x = n(g);
            if (x == 0.0F) { x = 1.0F; }
            row[i] = f32_to_bf16(x);
            row[i + h] = negate ? static_cast<u16>(row[i] ^ 0x8000u) : row[i];
        }
        if ((R & 1) != 0) { row[R - 1] = f32_to_bf16(n(g)); }
    }
    return v;
}

bool same_bits(u16 a, u16 b) {
    const bool an = (a & 0x7fff) > 0x7f80, bn = (b & 0x7fff) > 0x7f80;
    return an || bn ? (an && bn) : a == b;
}

std::vector<u16> run(const std::vector<u16>& next, const std::vector<u16>& prev, const std::vector<u16>& gate, const std::vector<u16>& unary,
                     const Shape& s, const char* pin, std::size_t byte_offset) {
    if (pin == nullptr || pin[0] == '\0') { ::unsetenv("STARLIGHT_DFLASH2_EDGE_SCORES"); } else { ::setenv("STARLIGHT_DFLASH2_EDGE_SCORES", pin, 1); }
    auto up = [&](const std::vector<u16>& h) {
        std::vector<u16> padded(h.size() + 8, 0x3f80);
        std::copy(h.begin(), h.end(), padded.begin() + byte_offset / 2);
        return to_device(padded);
    };
    DeviceBuffer dn = up(next), dp = up(prev), dg = up(gate), du = up(unary);
    const std::size_t out_n = static_cast<std::size_t>(s.top_k) * s.n_pred;
    DeviceBuffer ds((out_n + 8) * sizeof(u16));
    ds.fill(0xff);
    auto at = [&](DeviceBuffer& b) { return static_cast<char*>(b.p) + byte_offset; };
    d2::launch_edge_scores(reinterpret_cast<const __nv_bfloat16*>(at(dn)), reinterpret_cast<const __nv_bfloat16*>(at(dp)),
                           reinterpret_cast<const __nv_bfloat16*>(at(dg)), reinterpret_cast<const __nv_bfloat16*>(at(du)),
                           reinterpret_cast<__nv_bfloat16*>(ds.p), s.top_k, s.n_pred, s.R, nullptr);
    cuda_synchronize();
    ::unsetenv("STARLIGHT_DFLASH2_EDGE_SCORES");
    return from_device<u16>(ds, out_n);
}

int expect_route(const char* what, const void* p, const Shape& s, const char* pin, const char* want) {
    if (pin == nullptr || pin[0] == '\0') { ::unsetenv("STARLIGHT_DFLASH2_EDGE_SCORES"); } else { ::setenv("STARLIGHT_DFLASH2_EDGE_SCORES", pin, 1); }
    const char* got = d2::edge_scores_route(p, p, p, s.top_k, s.n_pred, s.R);
    ::unsetenv("STARLIGHT_DFLASH2_EDGE_SCORES");
    const bool ok = std::strcmp(got, want) == 0;
    if (!ok) { std::cout << "  FAIL route pin " << what << ": got " << got << ", want " << want << "\n"; }
    return ok ? 0 : 1;
}

int leg_a() {
    DeviceBuffer buf(4096);
    const void* a = buf.p;
    const void* m = static_cast<const char*>(buf.p) + 2;
    int f = 0;
    f += expect_route("served 16x16 R=256", a, {16, 16, 256}, "", "staged_smem");
    f += expect_route("served anchor 16x1 R=256", a, {16, 1, 256}, "", "staged_smem");
    f += expect_route("R=512 (33 KiB staged)", a, {16, 16, 512}, "", "staged_smem");
    f += expect_route("4x64 R=64 (256 outputs)", a, {4, 64, 64}, "", "staged_smem");
    f += expect_route("R=1024 (> 48 KiB staged) -> direct", a, {16, 16, 1024}, "", "direct");
    f += expect_route("17 preds (272 outputs) -> direct", a, {16, 17, 256}, "", "direct");
    f += expect_route("R=250 (R % 8 != 0) -> direct", a, {16, 16, 250}, "", "direct");
    f += expect_route("misaligned operands -> direct", m, {16, 16, 256}, "", "direct");
    f += expect_route("pin direct @served", a, {16, 16, 256}, "direct", "direct");
    std::cout << (f == 0 ? "  [PASS]" : "  [FAIL]") << " leg A: route pins and fallback envelope\n";
    return f;
}

int leg_b(long& cases, std::set<std::vector<u16>>& distinct, long& staged_cases, long& nonfinite, long& cancel_total, long& cancel_nonzero) {
    int failures = 0;
    const Shape shapes[] = {{16, 16, 256}, {16, 1, 256}, {16, 2, 256}, {16, 5, 256}, {16, 7, 128}, {8, 16, 256}, {3, 5, 8}, {1, 1, 8}, {16, 16, 512},
                            {4, 64, 64}, {2, 128, 32}, {16, 16, 1024}, {16, 17, 256}, {16, 16, 250}, {5, 3, 24}, {16, 16, 264}};
    const Data datas[] = {Data::Uniform, Data::WideCancel, Data::Specials, Data::AllEqual, Data::Cancel};
    for (const Shape& s : shapes) {
        for (const Data dk : datas) {
            for (int seed = 1; seed <= 3; ++seed) {
                std::mt19937 g(9001u * seed + 31u * s.R + s.n_pred);
                const bool cancel = dk == Data::Cancel;
                const auto next = cancel ? make_cancel(g, s.top_k, s.R, false) : make(g, std::size_t(s.top_k) * s.R, dk);
                const auto prev = cancel ? make_cancel(g, s.n_pred, s.R, false) : make(g, std::size_t(s.n_pred) * s.R, dk);
                const auto gate = cancel ? make_cancel(g, 1, s.R, true) : make(g, std::size_t(s.R), dk);
                const auto unary = make(g, std::size_t(s.top_k), dk == Data::Cancel ? Data::Cancel : dk);
                for (const std::size_t off : {std::size_t(0), std::size_t(2)}) {
                    const auto want = run(next, prev, gate, unary, s, "direct", off);
                    const auto got = run(next, prev, gate, unary, s, "", off);
                    ++cases;
                    bool ok = want.size() == got.size();
                    std::size_t first = 0;
                    for (std::size_t i = 0; ok && i < want.size(); ++i) { if (!same_bits(want[i], got[i])) { ok = false; first = i; } }
                    if (!ok) {
                        ++failures;
                        std::cout << "  MISMATCH shape=" << s.top_k << "x" << s.n_pred << " R=" << s.R << " data=" << data_name(dk) << " seed=" << seed
                                  << " offset=" << off << " slot " << first << ": got 0x" << std::hex << got[first] << " want 0x" << want[first] << std::dec << "\n";
                    }
                    if (off == 0) {
                        distinct.insert(want);
                        staged_cases += (s.top_k * s.n_pred <= 256 && s.R % 8 == 0 && (std::size_t(s.R) / 2 + std::size_t(s.top_k + s.n_pred) * (s.R / 2 + 1)) * 4 <= 48 * 1024) ? 1 : 0;
                        for (u16 v : want) { nonfinite += ((v & 0x7fff) >= 0x7f80) ? 1 : 0; }
                        if (dk == Data::Cancel) { for (u16 v : want) { ++cancel_total; cancel_nonzero += ((v & 0x7fff) != 0) ? 1 : 0; } }
                    }
                }
            }
        }
    }
    std::cout << (failures == 0 ? "  [PASS]" : "  [FAIL]") << " leg B: staged/production == direct, bf16 bits identical, " << cases << " comparisons\n";
    return failures;
}

int leg_c(const std::set<std::vector<u16>>& distinct, long staged_cases, long nonfinite, long cancel_total, long cancel_nonzero) {
    int f = 0;
    if (distinct.size() < 100) { std::cout << "  FAIL leg C: only " << distinct.size() << " distinct score patterns (vacuous comparator)\n"; ++f; }
    if (staged_cases < 100) { std::cout << "  FAIL leg C: only " << staged_cases << " sweep cases are staged-eligible\n"; ++f; }
    if (cancel_total == 0 || cancel_nonzero * 2 < cancel_total) { std::cout << "  FAIL leg C: cancel class residues are zero in " << (cancel_total - cancel_nonzero) << "/" << cancel_total << " scores (blind to order)\n"; ++f; }
    if (nonfinite < 50) { std::cout << "  FAIL leg C: only " << nonfinite << " non-finite scores exercised\n"; ++f; }
    std::cout << (f == 0 ? "  [PASS]" : "  [FAIL]") << " leg C: non-vacuity (" << distinct.size() << " distinct patterns, " << staged_cases << " staged-eligible cases, "
              << nonfinite << " non-finite scores, cancel-class nonzero residues " << cancel_nonzero << "/" << cancel_total << ")\n";
    return f;
}

}

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = leg_a();
        long cases = 0, staged = 0, nonfinite = 0, cancel_total = 0, cancel_nonzero = 0;
        std::set<std::vector<u16>> distinct;
        failures += leg_b(cases, distinct, staged, nonfinite, cancel_total, cancel_nonzero);
        failures += leg_c(distinct, staged, nonfinite, cancel_total, cancel_nonzero);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dflash2 edge scores identity (staged == direct, bit for bit)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dflash2 edge scores identity: " << error.what() << '\n';
        return 1;
    }
}
