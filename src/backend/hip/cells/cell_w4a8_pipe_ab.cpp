#if !defined(K18_PRE_CAPTURE)
#define STARLIGHT_W4A8_PIPE_MUTANTS 1
#endif
#include "backend/hip/mxfp4_quant.cpp"
#include "cell_common.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;
namespace dd = starlight::ops::detail;

namespace {

using EK = dd::Mxfp4Fp8EpilogueKind;

#if defined(K18_PRE_CAPTURE)
inline int dispatch_count() { return 0; }
#else
inline int dispatch_count() { return dd::w4a8_pipe_dispatch_count(); }
#endif

#if defined(STARLIGHT_GFX1100)
constexpr std::uint64_t kPinnedFiniteHash = 0xb693b40acc662c84ull;
constexpr std::uint64_t kPinnedPoisonedHash = 0x6d7ecdaee241dbc0ull;
#else
constexpr std::uint64_t kPinnedFiniteHash = 0x21db4c8b932f9eb2ull;
constexpr std::uint64_t kPinnedPoisonedHash = 0x6409baf8ee398238ull;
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
    std::vector<std::uint16_t> x;
    std::vector<std::uint8_t> sbytes;
};

Pools make_pools() {
    Rng r(0x18ab);
    Pools p;
    p.codes.resize(48u << 20);
    for (auto& b : p.codes) { b = static_cast<std::uint8_t>(r.next()); }
    p.x.resize(20u << 20);
    for (auto& v : p.x) {
        float f = r.pm1();
        if ((r.next() & 255) == 0) { f *= 180.0f; }
        v = f32_to_bf16(f);
    }
    p.sbytes.resize(8u << 20);
    for (auto& b : p.sbytes) { b = static_cast<std::uint8_t>(r.next()); }
    return p;
}

constexpr std::size_t kGuard = 256;
constexpr std::size_t kTailElems = 64;

struct Case {
    EK kind;
    int N, K, T, per32;
    Regime regime;
};

const char* kind_name(EK k) {
    switch (k) {
        case EK::Store: return "Store";
        case EK::AddResidual: return "AddRes";
        case EK::AttnInput: return "Attn";
        case EK::GdnInput: return "Gdn";
    }
    return "?";
}

struct Result {
    std::vector<std::uint8_t> bytes;
    bool guard_ok = true;
};

struct Rig {
    Pools& pools;
    hipStream_t st = nullptr;
    explicit Rig(Pools& p) : pools(p) { CELL_HIP(hipStreamCreate(&st)); }
};

template <EK E>
struct Prepared {
    Case c{};
    std::uint8_t* d_codes = nullptr;
    std::uint8_t* d_scales = nullptr;
    std::uint16_t* d_x = nullptr;
    float inv_div = 1.0f / 64.0f;
    std::vector<std::uint16_t> resid;
    void release() {
        dfree(d_codes);
        dfree(d_scales);
        dfree(d_x);
        d_codes = nullptr;
        d_scales = nullptr;
        d_x = nullptr;
    }
};

template <EK E>
Prepared<E> prepare(Rig& rig, const Case& c, int serial) {
    Prepared<E> p;
    p.c = c;
    Rng r(0x18c0de ^ static_cast<std::uint64_t>(serial) * 7919u);
    const int K = c.K, N = c.N, T = c.T;
    const std::size_t code_bytes = static_cast<std::size_t>(N) * (K / 2);
    const std::size_t code_off = (static_cast<std::size_t>(r.next()) * 256u) % (rig.pools.codes.size() - code_bytes);
    CELL_HIP(hipMalloc(&p.d_codes, code_bytes));
    CELL_HIP(hipMemcpy(p.d_codes, rig.pools.codes.data() + code_off, code_bytes, hipMemcpyHostToDevice));
    const int tiles = c.per32 ? K / 128 : K / 64;
    const std::size_t scale_bytes = static_cast<std::size_t>((N + 127) / 128) * tiles * 512;
    std::vector<std::uint8_t> hs(scale_bytes);
    p.inv_div = 1.0f / 64.0f;
    if (c.regime == kWild) {
        const std::size_t off = (static_cast<std::size_t>(r.next()) * 64u) % (rig.pools.sbytes.size() - scale_bytes);
        std::memcpy(hs.data(), rig.pools.sbytes.data() + off, scale_bytes);
        const float divs[6] = {1.0f / 64.0f, 1.0f, -1.0f / 64.0f, 0.0f, __builtin_inff(), __builtin_nanf("")};
        p.inv_div = divs[serial % 6];
    } else if (c.per32) {
        for (auto& b : hs) { b = static_cast<std::uint8_t>(118 + (r.next() % 20)); }
    } else {
        for (auto& b : hs) { b = static_cast<std::uint8_t>(0x30 + (r.next() % 0x19)); }
    }
    p.d_scales = dev_upload(hs);
    const std::size_t xe = static_cast<std::size_t>(T) * K;
    std::vector<std::uint16_t> hx;
    const std::size_t xoff = (static_cast<std::size_t>(r.next()) * 64u) % (rig.pools.x.size() - xe);
    hx.assign(rig.pools.x.begin() + xoff, rig.pools.x.begin() + xoff + xe);
    if (c.regime == kPoisoned) {
        const int rows[5] = {0, 1, 2, T / 2, T - 1};
        for (int i = 0; i < 5; ++i) {
            const int t = rows[i];
            if (t >= T) { continue; }
            std::uint16_t* row = hx.data() + static_cast<std::size_t>(t) * K;
            switch (i) {
                case 0: row[K / 3] = 0x7fc0; break;
                case 1: row[1] = 0x7f80; row[K / 2] = 0xff80; break;
                case 2: for (int k = 0; k < K; ++k) { row[k] = 0; } break;
                case 3: for (int k = 0; k < K; ++k) { row[k] = f32_to_bf16(1e-39f); } break;
                default: row[0] = 0x7f7f; row[K - 1] = 0xff7f; break;
            }
        }
    }
    p.d_x = dev_upload(hx);
    if constexpr (E == EK::AddResidual) {
        p.resid.resize(static_cast<std::size_t>(T) * N);
        for (auto& b : p.resid) { b = f32_to_bf16(r.pm1() * 3.0f); }
    }
    return p;
}

template <EK E>
Result run_one(Rig& rig, const Prepared<E>& p, int arm, int mutant, bool* dispatched) {
    const Case& c = p.c;
    std::size_t n0, n1 = 0, n2 = 0, n3 = 0;
    if constexpr (E == EK::AttnInput) {
        n0 = static_cast<std::size_t>(c.T) * 6144; n1 = static_cast<std::size_t>(c.T) * 6144;
        n2 = static_cast<std::size_t>(c.T) * 1024; n3 = static_cast<std::size_t>(c.T) * 1024;
    } else if constexpr (E == EK::GdnInput) {
        n0 = static_cast<std::size_t>(c.T) * 10240; n1 = static_cast<std::size_t>(c.T) * 6144;
    } else {
        n0 = static_cast<std::size_t>(c.T) * c.N;
    }
    struct Out { std::uint16_t* d = nullptr; std::size_t elems = 0; std::size_t tail = 0; };
    Out o[4];
    const std::size_t ne[4] = {n0, n1, n2, n3};
    for (int i = 0; i < 4; ++i) {
        if (ne[i] == 0) { continue; }
        o[i].elems = ne[i];
        o[i].tail = (i == 0 ? kTailElems * 2 : 0) + kGuard;
        CELL_HIP(hipMalloc(&o[i].d, ne[i] * 2 + o[i].tail));
        CELL_HIP(hipMemset(o[i].d, 0xA5, ne[i] * 2 + o[i].tail));
    }
    if constexpr (E == EK::AddResidual) {
        CELL_HIP(hipMemcpy(o[0].d, p.resid.data(), n0 * 2, hipMemcpyHostToDevice));
    }
    ::setenv("STARLIGHT_HIP_W4A8_PIPE", arm ? "1" : "0", 1);
    ::setenv("STARLIGHT_HIP_W4A8_K31", "0", 1);
    if (mutant != 0) {
        char m[16];
        std::snprintf(m, sizeof m, "%d", mutant);
        ::setenv("STARLIGHT_HIP_W4A8_PIPE_MUTANT", m, 1);
    } else {
        ::unsetenv("STARLIGHT_HIP_W4A8_PIPE_MUTANT");
    }
    const int before = dispatch_count();
    dd::launch_mxfp4_fp8_wmma<E>(p.d_codes, p.d_scales, p.d_x, p.inv_div, c.N, c.K, c.T, o[0].d, o[1].d, o[2].d, o[3].d,
                                 rig.st, c.per32);
    CELL_HIP(hipStreamSynchronize(rig.st));
    if (dispatched != nullptr) { *dispatched = dispatch_count() != before; }
    ::unsetenv("STARLIGHT_HIP_W4A8_PIPE");
    ::unsetenv("STARLIGHT_HIP_W4A8_K31");
    ::unsetenv("STARLIGHT_HIP_W4A8_PIPE_MUTANT");

    Result r;
    for (int i = 0; i < 4; ++i) {
        if (o[i].d == nullptr) { continue; }
        std::vector<std::uint8_t> h(o[i].elems * 2 + o[i].tail);
        CELL_HIP(hipMemcpy(h.data(), o[i].d, h.size(), hipMemcpyDeviceToHost));
        for (std::size_t b = o[i].elems * 2; b < h.size(); ++b) {
            if (h[b] != 0xA5) { r.guard_ok = false; break; }
        }
        r.bytes.insert(r.bytes.end(), h.begin(), h.end());
        dfree(o[i].d);
    }
    return r;
}

struct Tally {
    int cases = 0;
    int compared = 0;
    int bad = 0;
    int vacuous = 0;
    int guard_bad = 0;
};

template <EK E>
void run_case(Rig& rig, const Case& c, int serial, Tally& tally, Fnv& hash) {
    Prepared<E> p = prepare<E>(rig, c, serial);
    ++tally.cases;
    bool legacy_dispatched = false;
    const Result ref = run_one<E>(rig, p, 0, 0, &legacy_dispatched);
    hash.add(ref.bytes.data(), ref.bytes.size());
    if (!ref.guard_ok) { ++tally.guard_bad; std::printf("  GUARD  legacy %s N=%d K=%d T=%d: bytes past the payload were written\n", kind_name(E), c.N, c.K, c.T); }
#if !defined(K18_PRE_CAPTURE)
    bool dispatched = false;
    const Result got = run_one<E>(rig, p, 1, 0, &dispatched);
    ++tally.compared;
    if (got.bytes != ref.bytes) {
        ++tally.bad;
        std::size_t first = 0;
        while (first < got.bytes.size() && got.bytes[first] == ref.bytes[first]) { ++first; }
        std::printf("  MISMATCH %s N=%d K=%d T=%d per32=%d regime=%d at byte %zu\n", kind_name(E), c.N, c.K, c.T, c.per32,
                    static_cast<int>(c.regime), first);
    }
    if (!got.guard_ok) { ++tally.guard_bad; std::printf("  GUARD  pipe %s N=%d K=%d T=%d: bytes past the payload were written\n", kind_name(E), c.N, c.K, c.T); }
    if (!dispatched || legacy_dispatched) {
        ++tally.vacuous;
        std::printf("  VACUOUS %s N=%d K=%d T=%d: pipelined arm ran=%d, rollback arm ran the pipelined kernel=%d\n", kind_name(E), c.N,
                    c.K, c.T, dispatched ? 1 : 0, legacy_dispatched ? 1 : 0);
    }
#else
    (void)legacy_dispatched;
#endif
    p.release();
}

template <EK E>
void run_matrix(Rig& rig, const std::vector<int>& Ns, const std::vector<int>& Ks, const std::vector<int>& Ts, Regime regime,
                Tally& tally, Fnv& hash, int& serial) {
    for (int N : Ns)
        for (int K : Ks)
            for (int T : Ts)
                for (int per32 = 0; per32 < 2; ++per32) {
                    if (per32 && (K % 128) != 0) { continue; }
                    ++serial;
                    run_case<E>(rig, Case{E, N, K, T, per32, regime}, serial, tally, hash);
                }
}

#if !defined(K18_PRE_CAPTURE)
constexpr int kMutants = 6;
struct MutantTally {
    int cases = 0;
    int base_ok = 0;
    int detected[kMutants + 1] = {};
};

template <EK E>
void mutant_case(Rig& rig, const Case& c, int serial, MutantTally& t) {
    Prepared<E> p = prepare<E>(rig, c, serial);
    const Result ref = run_one<E>(rig, p, 0, 0, nullptr);
    ++t.cases;
    if (run_one<E>(rig, p, 1, 0, nullptr).bytes == ref.bytes) { ++t.base_ok; }
    for (int m = 1; m <= kMutants; ++m) {
        if (run_one<E>(rig, p, 1, m, nullptr).bytes != ref.bytes) { ++t.detected[m]; }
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
    ::unsetenv("STARLIGHT_HIP_W4A8_PIPE");
    ::unsetenv("STARLIGHT_HIP_W4A8_PIPE_MUTANT");
    Pools pools = make_pools();
    Rig rig(pools);
    Tally finite_t, poison_t;
    Fnv finite_h, poison_h;
    int serial = 0;

    const std::vector<int> Ts = {256, 257, 300, 511, 512, 1000, 1024, 1025};
    const std::vector<int> Ks = {64, 128, 192, 640, 5120, 6144};

    run_matrix<EK::Store>(rig, {64, 80, 5136, 14336}, Ks, Ts, kNormal, finite_t, finite_h, serial);
    run_matrix<EK::AddResidual>(rig, {64, 80, 5136, 5120}, Ks, Ts, kNormal, finite_t, finite_h, serial);
    run_matrix<EK::AttnInput>(rig, {14336}, {64, 192, 640, 5120}, {256, 257, 1000, 1024}, kNormal, finite_t, finite_h, serial);
    run_matrix<EK::GdnInput>(rig, {16384}, {64, 192, 640, 5120}, {256, 257, 1000, 1024}, kNormal, finite_t, finite_h, serial);
    run_matrix<EK::AddResidual>(rig, {5120}, {17408}, {256, 1024}, kNormal, finite_t, finite_h, serial);

    run_matrix<EK::Store>(rig, {80, 5136}, {128, 640, 5120}, {256, 300, 1025}, kWild, poison_t, poison_h, serial);
    run_matrix<EK::AddResidual>(rig, {80, 5120}, {128, 640, 5120}, {256, 300, 1025}, kWild, poison_t, poison_h, serial);
    run_matrix<EK::AttnInput>(rig, {14336}, {192, 640}, {257, 1024}, kWild, poison_t, poison_h, serial);
    run_matrix<EK::GdnInput>(rig, {16384}, {192, 640}, {257, 1024}, kWild, poison_t, poison_h, serial);
    run_matrix<EK::Store>(rig, {80, 5136}, {128, 640, 5120}, {256, 300, 1025}, kPoisoned, poison_t, poison_h, serial);
    run_matrix<EK::AddResidual>(rig, {80, 5120}, {128, 640, 5120}, {256, 300, 1025}, kPoisoned, poison_t, poison_h, serial);
    run_matrix<EK::AttnInput>(rig, {14336}, {192, 640}, {257, 1024}, kPoisoned, poison_t, poison_h, serial);
    run_matrix<EK::GdnInput>(rig, {16384}, {192, 640}, {257, 1024}, kPoisoned, poison_t, poison_h, serial);

#if defined(K18_PRE_CAPTURE)
    std::printf("PRE-K18 legacy hashes: finite 0x%016llx (%d cases)  poisoned/wild 0x%016llx (%d cases)\n",
                static_cast<unsigned long long>(finite_h.h), finite_t.cases, static_cast<unsigned long long>(poison_h.h),
                poison_t.cases);
    return 0;
#else
    char msg[320];
    std::snprintf(msg, sizeof msg, "finite stream: %d cases, pipelined vs legacy: %d comparisons, %d byte-mismatches, %d guard violations",
                  finite_t.cases, finite_t.compared, finite_t.bad, finite_t.guard_bad);
    check(finite_t.bad == 0 && finite_t.guard_bad == 0, msg);
    std::snprintf(msg, sizeof msg, "wild/poisoned stream: %d cases: %d comparisons, %d byte-mismatches, %d guard violations",
                  poison_t.cases, poison_t.compared, poison_t.bad, poison_t.guard_bad);
    check(poison_t.bad == 0 && poison_t.guard_bad == 0, msg);
    std::snprintf(msg, sizeof msg, "no vacuous comparison: the pipelined arm ran and the rollback arm did not in all %d + %d cases (%d + %d violations)",
                  finite_t.compared, poison_t.compared, finite_t.vacuous, poison_t.vacuous);
    check(finite_t.vacuous == 0 && poison_t.vacuous == 0, msg);
    std::snprintf(msg, sizeof msg, "pinned PRE-K18 golden, finite stream: legacy bytes hash 0x%016llx (pinned 0x%016llx)",
                  static_cast<unsigned long long>(finite_h.h), static_cast<unsigned long long>(kPinnedFiniteHash));
    check(finite_h.h == kPinnedFiniteHash, msg);
    std::snprintf(msg, sizeof msg, "pinned PRE-K18 golden, wild/poisoned stream: legacy bytes hash 0x%016llx (pinned 0x%016llx)",
                  static_cast<unsigned long long>(poison_h.h), static_cast<unsigned long long>(kPinnedPoisonedHash));
    check(poison_h.h == kPinnedPoisonedHash, msg);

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
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 0, kNormal}, ++ms, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 1, kNormal}, ++ms, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 128, 257, 0, kNormal}, ++ms, mt);
    for (int w = 0; w < 6; ++w) {
        mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 0, kWild}, 6000 + w, mt);
    }
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 1, kWild}, 6100, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 1, kWild}, 6101, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 0, kPoisoned}, ++ms, mt);
    mutant_case<EK::AddResidual>(rig, Case{EK::AddResidual, 80, 640, 300, 0, kNormal}, ++ms, mt);
    mutant_case<EK::AttnInput>(rig, Case{EK::AttnInput, 14336, 192, 257, 0, kNormal}, ++ms, mt);
    mutant_case<EK::GdnInput>(rig, Case{EK::GdnInput, 16384, 192, 257, 0, kNormal}, ++ms, mt);
    std::snprintf(msg, sizeof msg, "mutant 0 through the same cell-only dispatch == legacy on all %d suite cases", mt.cases);
    check(mt.base_ok == mt.cases, msg);
    const char* mname[kMutants + 1] = {"", "M1 one LUT entry an fp8 step off", "M2 sign by OR instead of XOR", "M3 even/odd interleave swapped",
                                       "M4 scale bytes 0x7F/0xFF decoded as numbers",
                                       "M5 stale prefetch (the staged tile is re-loaded)", "M6 last K tile dropped"};
    for (int m = 1; m <= kMutants; ++m) {
        std::snprintf(msg, sizeof msg, "mutant %s differs from legacy (%d of %d suite cases)", mname[m], mt.detected[m], mt.cases);
        check(mt.detected[m] >= 1, msg);
    }
    std::puts(g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
#endif
}
