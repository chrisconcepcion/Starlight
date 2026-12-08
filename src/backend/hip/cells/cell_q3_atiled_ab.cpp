#if !defined(K19_PRE_CAPTURE)
#define STARLIGHT_Q3_LUT_MUTANTS 1
#endif
#include "backend/hip/q3_linear_swiglu.cpp"
#include "cell_common.h"
#include "core/arena.h"
#include "core/tensor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;
namespace dd = starlight::ops::detail;

namespace {

constexpr int kRows = 34816;
constexpr int kHalfRows = 17408;
constexpr int kKdim = 5120;
constexpr int kGroupsPerRow = 80;
constexpr std::size_t kCodeBytes = static_cast<std::size_t>(kRows) * kGroupsPerRow * 24;
constexpr std::size_t kScaleBytes = static_cast<std::size_t>(kRows) * kGroupsPerRow * 2;

#if defined(K19_PRE_CAPTURE)
inline int dispatch_count() { return 0; }
#else
inline int dispatch_count() { return dd::q3_atiled_dispatch_count(); }
inline int lut_dispatch_count() { return dd::q3_lut_dispatch_count(); }
#endif

#if defined(STARLIGHT_GFX1100)
constexpr std::uint64_t kPinnedFiniteHash = 0x04be286482fe475bull;
constexpr std::uint64_t kPinnedPoisonedHash = 0x28df710abc88b551ull;
#else
constexpr std::uint64_t kPinnedFiniteHash = 0x5b1cc185f1b686d4ull;
constexpr std::uint64_t kPinnedPoisonedHash = 0xb71f2011532d231dull;
#endif

struct Fnv {
    std::uint64_t h = 1469598103934665603ull;
    void add(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, b + i, 8);
            h = (h ^ w) * 1099511628211ull;
        }
        for (; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ull; }
    }
};

enum Regime { kNormal = 0, kWild = 1, kPoisoned = 2 };

struct Pools {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales_ok;
    std::vector<std::uint16_t> scales_wild;
    std::vector<std::uint16_t> x;
};

Pools make_pools() {
    Rng r(0x19ab);
    Pools p;
    p.codes.resize(kCodeBytes + (8u << 20));
    for (auto& b : p.codes) { b = static_cast<std::uint8_t>(r.next()); }
    p.scales_ok.resize(kScaleBytes / 2 + (2u << 20));
    for (auto& v : p.scales_ok) {
        const std::uint32_t e = 7u + (r.next() % 5u);
        v = static_cast<std::uint16_t>((e << 10) | (r.next() & 0x3ffu));
    }
    p.scales_wild.resize(kScaleBytes / 2 + (2u << 20));
    for (auto& v : p.scales_wild) { v = static_cast<std::uint16_t>(r.next()); }
    p.x.resize(24u << 20);
    for (auto& v : p.x) {
        float f = r.pm1();
        if ((r.next() & 255) == 0) { f *= 180.0f; }
        v = f32_to_bf16(f);
    }
    return p;
}

constexpr std::size_t kGuard = 256;

struct Case {
    int T;
    Regime regime;
};

struct Result {
    std::vector<std::uint8_t> bytes;
    bool guard_ok = true;
};

struct Rig {
    Pools& pools;
    hipStream_t st = nullptr;
    starlight::DeviceArena ws{1024 * 1024};
    explicit Rig(Pools& p) : pools(p) { CELL_HIP(hipStreamCreate(&st)); }
};

struct Prepared {
    Case c{};
    std::uint8_t* d_codes_base = nullptr;
    std::uint8_t* d_scales_base = nullptr;
    int codes_off = 0;
    int scales_off = 0;
    std::uint16_t* d_x = nullptr;
    void release() {
        dfree(d_codes_base);
        dfree(d_scales_base);
        dfree(d_x);
        d_codes_base = nullptr;
        d_scales_base = nullptr;
        d_x = nullptr;
    }
};

Prepared prepare(Rig& rig, const Case& c, int serial, int codes_off = 0, int scales_off = 0) {
    Prepared p;
    p.c = c;
    p.codes_off = codes_off;
    p.scales_off = scales_off;
    Rng r(0x19c0de ^ static_cast<std::uint64_t>(serial) * 7919u);
    const std::size_t code_off = (static_cast<std::size_t>(r.next()) * 4u) % (rig.pools.codes.size() - kCodeBytes);
    CELL_HIP(hipMalloc(&p.d_codes_base, kCodeBytes + 16));
    CELL_HIP(hipMemcpy(p.d_codes_base + codes_off, rig.pools.codes.data() + code_off, kCodeBytes, hipMemcpyHostToDevice));
    const auto& sp = (c.regime == kWild) ? rig.pools.scales_wild : rig.pools.scales_ok;
    const std::size_t soff = (static_cast<std::size_t>(r.next()) * 2u) % (sp.size() - kScaleBytes / 2);
    CELL_HIP(hipMalloc(&p.d_scales_base, kScaleBytes + 16));
    CELL_HIP(hipMemcpy(p.d_scales_base + scales_off, sp.data() + soff, kScaleBytes, hipMemcpyHostToDevice));
    const std::size_t xe = static_cast<std::size_t>(c.T) * kKdim;
    std::vector<std::uint16_t> hx;
    const std::size_t xoff = (static_cast<std::size_t>(r.next()) * 64u) % (rig.pools.x.size() - xe);
    hx.assign(rig.pools.x.begin() + xoff, rig.pools.x.begin() + xoff + xe);
    if (c.regime == kPoisoned) {
        const int rows[5] = {0, 1, 2, c.T / 2, c.T - 1};
        for (int i = 0; i < 5; ++i) {
            const int t = rows[i];
            if (t >= c.T) { continue; }
            std::uint16_t* row = hx.data() + static_cast<std::size_t>(t) * kKdim;
            switch (i) {
                case 0: row[kKdim / 3] = 0x7fc0; break;
                case 1: row[1] = 0x7f80; row[kKdim / 2] = 0xff80; break;
                case 2: for (int k = 0; k < kKdim; ++k) { row[k] = 0; } break;
                case 3: for (int k = 0; k < kKdim; ++k) { row[k] = f32_to_bf16(1e-39f); } break;
                default: row[0] = 0x7f7f; row[kKdim - 1] = 0xff7f; break;
            }
        }
    }
    p.d_x = dev_upload(hx);
    return p;
}

Result run_one(Rig& rig, const Prepared& p, int arm, int mutant, bool* dispatched) {
    const Case& c = p.c;
    const std::size_t elems = static_cast<std::size_t>(c.T) * kHalfRows;
    const std::size_t bytes = elems * 2 + kGuard;
    std::uint16_t* d_out = nullptr;
    CELL_HIP(hipMalloc(&d_out, bytes));
    CELL_HIP(hipMemset(d_out, 0xA5, bytes));

    starlight::Tensor t_x{};
    t_x.data = p.d_x;
    t_x.dtype = starlight::DType::BF16;
    t_x.ne[0] = kKdim; t_x.ne[1] = c.T; t_x.ne[2] = 1; t_x.ne[3] = 1;
    starlight::Tensor t_out{};
    t_out.data = d_out;
    t_out.dtype = starlight::DType::BF16;
    t_out.ne[0] = kHalfRows; t_out.ne[1] = c.T; t_out.ne[2] = 1; t_out.ne[3] = 1;
    starlight::Weight w{};
    w.qdata = p.d_codes_base + p.codes_off;
    w.scales = p.d_scales_base + p.scales_off;
    w.n = kRows;
    w.k = kKdim;
    w.padded_shape[0] = kRows;
    w.padded_shape[1] = kKdim;
    w.group_size = 64;
    w.group = 64;

    ::setenv("STARLIGHT_HIP_Q3_BM256", "1", 1);
    ::setenv("STARLIGHT_HIP_Q3_BM256_LUT", arm ? "1" : "0", 1);
    ::setenv("STARLIGHT_HIP_Q3_ATILED", arm == 1 ? "1" : "0", 1);
    if (mutant != 0) {
        char m[16];
        std::snprintf(m, sizeof m, "%d", mutant);
        ::setenv("STARLIGHT_HIP_Q3_LUT_MUTANT", m, 1);
    } else {
        ::unsetenv("STARLIGHT_HIP_Q3_LUT_MUTANT");
    }
    const int before = dispatch_count();
    dd::q3_linear_swiglu_dispatch(t_x, w, t_out, rig.ws, rig.st);
    CELL_HIP(hipStreamSynchronize(rig.st));
    if (dispatched != nullptr) { *dispatched = dispatch_count() != before; }
    ::unsetenv("STARLIGHT_HIP_Q3_BM256");
    ::unsetenv("STARLIGHT_HIP_Q3_BM256_LUT");
    ::unsetenv("STARLIGHT_HIP_Q3_ATILED");
    ::unsetenv("STARLIGHT_HIP_Q3_LUT_MUTANT");

    Result r;
    r.bytes.resize(bytes);
    CELL_HIP(hipMemcpy(r.bytes.data(), d_out, bytes, hipMemcpyDeviceToHost));
    for (std::size_t b = elems * 2; b < bytes; ++b) {
        if (r.bytes[b] != 0xA5) { r.guard_ok = false; break; }
    }
    dfree(d_out);
    return r;
}

struct Tally {
    int cases = 0;
    int compared = 0;
    int bad = 0;
    int vacuous = 0;
    int guard_bad = 0;
};

const char* regime_name(Regime r) { return r == kNormal ? "normal" : (r == kWild ? "wild" : "poisoned"); }

void run_case(Rig& rig, const Case& c, int serial, Tally& tally, Fnv& hash) {
    Prepared p = prepare(rig, c, serial);
    ++tally.cases;
    bool legacy_dispatched = false;
    const Result ref = run_one(rig, p, 0, 0, &legacy_dispatched);
    hash.add(ref.bytes.data(), ref.bytes.size());
    if (!ref.guard_ok) { ++tally.guard_bad; std::printf("  GUARD  legacy T=%d: bytes past the payload were written\n", c.T); }
#if !defined(K19_PRE_CAPTURE)
    bool dispatched = false;
    const Result got = run_one(rig, p, 1, 0, &dispatched);
    ++tally.compared;
    if (got.bytes != ref.bytes) {
        ++tally.bad;
        std::size_t first = 0;
        while (first < got.bytes.size() && got.bytes[first] == ref.bytes[first]) { ++first; }
        std::size_t nd = 0;
        for (std::size_t i = 0; i < got.bytes.size(); ++i) { nd += got.bytes[i] != ref.bytes[i]; }
        std::printf("  MISMATCH T=%d regime=%s: %zu differing bytes, first at byte %zu\n", c.T, regime_name(c.regime), nd, first);
    }
    if (!got.guard_ok) { ++tally.guard_bad; std::printf("  GUARD  LUT T=%d: bytes past the payload were written\n", c.T); }
    if (!dispatched || legacy_dispatched) {
        ++tally.vacuous;
        std::printf("  VACUOUS T=%d: K31b arm ran=%d, rollback arm ran the A-tiled kernel=%d\n", c.T, dispatched ? 1 : 0, legacy_dispatched ? 1 : 0);
    }
#else
    (void)legacy_dispatched;
#endif
    p.release();
}

#if !defined(K19_PRE_CAPTURE)
constexpr int kMutants = 7;
struct MutantTally {
    int cases = 0;
    int base_ok = 0;
    int detected[kMutants + 1] = {};
};

void mutant_case(Rig& rig, const Case& c, int serial, MutantTally& t) {
    Prepared p = prepare(rig, c, serial);
    const Result ref = run_one(rig, p, 0, 0, nullptr);
    ++t.cases;
    if (run_one(rig, p, 1, 0, nullptr).bytes == ref.bytes) { ++t.base_ok; }
    for (int m = 1; m <= kMutants; ++m) {
        if (run_one(rig, p, 1, m, nullptr).bytes != ref.bytes) { ++t.detected[m]; }
    }
    p.release();
}
#endif

}

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::puts("no HIP device: SKIP");
        return 77;
    }
    ::unsetenv("STARLIGHT_HIP_Q3_BM256_LUT");
    ::unsetenv("STARLIGHT_HIP_Q3_ATILED");
    ::unsetenv("STARLIGHT_HIP_Q3_LUT_MUTANT");
    Pools pools = make_pools();
    Rig rig(pools);
    Tally finite_t, poison_t;
    Fnv finite_h, poison_h;
    int serial = 0;

    const int Ts[] = {256, 257, 300, 511, 512, 1000, 1018, 1024, 1025, 2048};
    for (int rep = 0; rep < 2; ++rep)
        for (int T : Ts) { run_case(rig, Case{T, kNormal}, ++serial, finite_t, finite_h); }
    for (int T : {256, 257, 300, 1000, 1025, 2048}) { run_case(rig, Case{T, kWild}, ++serial, poison_t, poison_h); }
    for (int T : {256, 257, 300, 1000, 1025, 2048}) { run_case(rig, Case{T, kPoisoned}, ++serial, poison_t, poison_h); }

#if defined(K19_PRE_CAPTURE)
    std::printf("PRE-K19 legacy hashes: finite 0x%016llx (%d cases)  poisoned/wild 0x%016llx (%d cases)\n",
                static_cast<unsigned long long>(finite_h.h), finite_t.cases, static_cast<unsigned long long>(poison_h.h),
                poison_t.cases);
    return 0;
#else
    char msg[320];
    std::snprintf(msg, sizeof msg, "finite stream: %d cases, K31b vs legacy: %d comparisons, %d byte-mismatches, %d guard violations",
                  finite_t.cases, finite_t.compared, finite_t.bad, finite_t.guard_bad);
    check(finite_t.bad == 0 && finite_t.guard_bad == 0, msg);
    std::snprintf(msg, sizeof msg, "wild/poisoned stream: %d cases: %d comparisons, %d byte-mismatches, %d guard violations",
                  poison_t.cases, poison_t.compared, poison_t.bad, poison_t.guard_bad);
    check(poison_t.bad == 0 && poison_t.guard_bad == 0, msg);
    std::snprintf(msg, sizeof msg, "no vacuous comparison: the K31b arm ran and the rollback arm did not in all %d + %d cases (%d + %d violations)",
                  finite_t.compared, poison_t.compared, finite_t.vacuous, poison_t.vacuous);
    check(finite_t.vacuous == 0 && poison_t.vacuous == 0, msg);
    std::snprintf(msg, sizeof msg, "pinned PRE-K19 golden, finite stream: legacy bytes hash 0x%016llx (pinned 0x%016llx)",
                  static_cast<unsigned long long>(finite_h.h), static_cast<unsigned long long>(kPinnedFiniteHash));
    check(finite_h.h == kPinnedFiniteHash, msg);
    std::snprintf(msg, sizeof msg, "pinned PRE-K19 golden, wild/poisoned stream: legacy bytes hash 0x%016llx (pinned 0x%016llx)",
                  static_cast<unsigned long long>(poison_h.h), static_cast<unsigned long long>(kPinnedPoisonedHash));
    check(poison_h.h == kPinnedPoisonedHash, msg);

    {
        const int shapes[] = {16, 17, 255, 256, 257, 300, 511, 1000, 1025};
        int bad = 0, scale_bad = 0, guard_bad = 0, n = 0;
        for (int T : shapes) {
            ++n;
            Rng r(0x31b0 + static_cast<std::uint64_t>(T));
            const std::size_t xe = static_cast<std::size_t>(T) * kKdim;
            const std::size_t xoff = (static_cast<std::size_t>(r.next()) * 64u) % (pools.x.size() - xe);
            std::vector<std::uint16_t> hx(pools.x.begin() + xoff, pools.x.begin() + xoff + xe);
            if (n % 2 == 1) {
                const int rows[5] = {0, 1, 2, T / 2, T - 1};
                for (int i = 0; i < 5; ++i) {
                    const int t = rows[i];
                    if (t >= T) { continue; }
                    std::uint16_t* row = hx.data() + static_cast<std::size_t>(t) * kKdim;
                    switch (i) {
                        case 0: row[kKdim / 3] = 0x7fc0; break;
                        case 1: row[1] = 0x7f80; row[kKdim / 2] = 0xff80; break;
                        case 2: for (int k = 0; k < kKdim; ++k) { row[k] = 0; } break;
                        case 3: for (int k = 0; k < kKdim; ++k) { row[k] = f32_to_bf16(1e-39f); } break;
                        default: row[0] = 0x7f7f; row[kKdim - 1] = 0xff7f; break;
                    }
                }
            }
            std::uint16_t* d_x = dev_upload(hx);
            const std::size_t frag_bytes = static_cast<std::size_t>((T + 15) & ~15) * kKdim;
            const std::size_t sbytes = static_cast<std::size_t>(T) * 4;
            std::uint8_t *d_row = nullptr, *d_ref = nullptr, *d_got = nullptr;
            float *d_sref = nullptr, *d_sgot = nullptr;
            CELL_HIP(hipMalloc(&d_row, static_cast<std::size_t>(T) * kKdim));
            CELL_HIP(hipMalloc(&d_ref, frag_bytes + kGuard));
            CELL_HIP(hipMalloc(&d_got, frag_bytes + kGuard));
            CELL_HIP(hipMalloc(&d_sref, sbytes + kGuard));
            CELL_HIP(hipMalloc(&d_sgot, sbytes + kGuard));
            CELL_HIP(hipMemset(d_ref, 0xA5, frag_bytes + kGuard));
            CELL_HIP(hipMemset(d_got, 0xA5, frag_bytes + kGuard));
            CELL_HIP(hipMemset(d_sref, 0xA5, sbytes + kGuard));
            CELL_HIP(hipMemset(d_sgot, 0xA5, sbytes + kGuard));
            hipLaunchKernelGGL((dd::q3_bf16_row_quant_fp8_kernel<0>), dim3(T), dim3(256), 0, rig.st, d_x, d_row, d_sref, T);
            dd::mxfp4_fp8_pack_a_fragments_launch(d_row, d_ref, T, kKdim, rig.st);
            dd::mxfp4_bf16_row_quant_fp8_frag_launch(d_x, d_got, d_sgot, T, kKdim, rig.st);
            CELL_HIP(hipStreamSynchronize(rig.st));
            std::vector<std::uint8_t> href(frag_bytes + kGuard), hgot(frag_bytes + kGuard), sref(sbytes + kGuard), sgot(sbytes + kGuard);
            CELL_HIP(hipMemcpy(href.data(), d_ref, href.size(), hipMemcpyDeviceToHost));
            CELL_HIP(hipMemcpy(hgot.data(), d_got, hgot.size(), hipMemcpyDeviceToHost));
            CELL_HIP(hipMemcpy(sref.data(), d_sref, sref.size(), hipMemcpyDeviceToHost));
            CELL_HIP(hipMemcpy(sgot.data(), d_sgot, sgot.size(), hipMemcpyDeviceToHost));
            if (std::memcmp(href.data(), hgot.data(), frag_bytes) != 0) {
                ++bad;
                std::size_t first = 0;
                while (first < frag_bytes && href[first] == hgot[first]) { ++first; }
                std::printf("  MISMATCH producer T=%d: fragment buffer differs at byte %zu\n", T, first);
            }
            if (std::memcmp(sref.data(), sgot.data(), sbytes) != 0) { ++scale_bad; std::printf("  MISMATCH producer T=%d: row scales differ\n", T); }
            for (std::size_t b = frag_bytes; b < hgot.size(); ++b) { if (hgot[b] != 0xA5) { ++guard_bad; break; } }
            for (std::size_t b = sbytes; b < sgot.size(); ++b) { if (sgot[b] != 0xA5) { ++guard_bad; break; } }
            dfree(d_x); dfree(d_row); dfree(d_ref); dfree(d_got); dfree(d_sref); dfree(d_sgot);
        }
        std::snprintf(msg, sizeof msg, "A: fused fragment producer (K=5120) == q3 scalar row quant + pack over %d ragged/poisoned shapes: %d fragment-buffer mismatches, %d scale mismatches, %d guard violations",
                      n, bad, scale_bad, guard_bad);
        check(bad == 0 && scale_bad == 0 && guard_bad == 0, msg);
    }

    {
        int bad = 0, vac = 0, cases = 0;
        for (int T : {256, 300, 1024}) {
            Prepared p = prepare(rig, Case{T, kNormal}, 8000 + T);
            const Result ref = run_one(rig, p, 0, 0, nullptr);
            const int at0 = dispatch_count(), lut0 = lut_dispatch_count();
            const Result got = run_one(rig, p, 2, 0, nullptr);
            ++cases;
            if (got.bytes != ref.bytes) { ++bad; std::printf("  MISMATCH rollback T=%d\n", T); }
            if (dispatch_count() != at0 || lut_dispatch_count() != lut0 + 1) { ++vac; std::printf("  VACUOUS rollback T=%d\n", T); }
            p.release();
        }
        std::snprintf(msg, sizeof msg, "rollback arm STARLIGHT_HIP_Q3_ATILED=0 runs the K19 LUT tile and matches legacy (%d cases: %d mismatches, %d vacuous)", cases, bad, vac);
        check(bad == 0 && vac == 0, msg);
    }

    {
        int guard_cases = 0, guard_bad = 0, guard_vacuous = 0, aligned_not_lut = 0;
        const int offs[4][2] = {{1, 0}, {2, 0}, {3, 0}, {0, 1}};
        for (int i = 0; i < 4; ++i) {
            Prepared p = prepare(rig, Case{300, kNormal}, 9000 + i, offs[i][0], offs[i][1]);
            bool disp = false;
            const Result ref = run_one(rig, p, 0, 0, nullptr);
            const Result got = run_one(rig, p, 1, 0, &disp);
            ++guard_cases;
            if (got.bytes != ref.bytes) { ++guard_bad; }
            if (disp) { ++guard_vacuous; }
            p.release();
        }
        {
            Prepared p = prepare(rig, Case{300, kNormal}, 9100, 4, 2);
            bool disp = false;
            (void)run_one(rig, p, 1, 0, &disp);
            if (!disp) { ++aligned_not_lut; }
            p.release();
        }
        std::snprintf(msg, sizeof msg, "alignment guard: %d misaligned-plane cases take the legacy tile (%d routed to the A-tiled kernel), output identical (%d mismatching)",
                      guard_cases, guard_vacuous, guard_bad);
        check(guard_bad == 0 && guard_vacuous == 0, msg);
        check(aligned_not_lut == 0, "alignment guard negative control: 4-byte / 2-byte aligned planes do run the A-tiled kernel");
    }

    {
        Fnv a, b;
        std::vector<std::uint8_t> v(4096);
        Rng r(77);
        for (auto& x : v) { x = static_cast<std::uint8_t>(r.next()); }
        a.add(v.data(), v.size());
        v[1234] ^= 0x01;
        b.add(v.data(), v.size());
        check(a.h != b.h, "witness: the pin hash sees a one-bit output flip");
    }
    MutantTally mt;
    int ms = 5000;
    mutant_case(rig, Case{300, kNormal}, ++ms, mt);
    mutant_case(rig, Case{1024, kNormal}, ++ms, mt);
    mutant_case(rig, Case{257, kWild}, ++ms, mt);
    mutant_case(rig, Case{256, kPoisoned}, ++ms, mt);
    std::snprintf(msg, sizeof msg, "mutant 0 through the same cell-only dispatch == legacy on all %d suite cases", mt.cases);
    check(mt.base_ok == mt.cases, msg);
    const char* mname[kMutants + 1] = {"", "M1 one LUT entry an fp8 step off", "M2 sign extension wrong (table halves swapped)",
                                       "M3 pack 2 assembled with the wrong shift", "M4 second half re-reads bytes of the first",
                                       "M5 gate and up staged into each other's tile", "M6 fourth selector byte lands on the third",
                                       "M7 last K tile dropped"};
    for (int m = 1; m <= kMutants; ++m) {
        std::snprintf(msg, sizeof msg, "mutant %s differs from legacy (%d of %d suite cases)", mname[m], mt.detected[m], mt.cases);
        check(mt.detected[m] >= 1, msg);
    }
    std::puts(g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
#endif
}
