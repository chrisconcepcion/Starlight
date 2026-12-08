#define STARLIGHT_W4A8_PIPE_MUTANTS 1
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

void set_arm_env(int arm, int mutant) {
    ::setenv("STARLIGHT_HIP_W4A8_PIPE", arm == 0 ? "0" : "1", 1);
    ::setenv("STARLIGHT_HIP_W4A8_K31", arm == 1 ? "1" : "0", 1);
    if (mutant != 0) {
        char m[16];
        std::snprintf(m, sizeof m, "%d", mutant);
        ::setenv("STARLIGHT_HIP_W4A8_K31_MUTANT", m, 1);
    } else {
        ::unsetenv("STARLIGHT_HIP_W4A8_K31_MUTANT");
    }
}
void clear_arm_env() {
    ::unsetenv("STARLIGHT_HIP_W4A8_PIPE");
    ::unsetenv("STARLIGHT_HIP_W4A8_K31");
    ::unsetenv("STARLIGHT_HIP_W4A8_K31_MUTANT");
}

std::vector<std::uint16_t> make_act(Pools& pools, int T, int K, int serial, bool poison) {
    Rng r(0x31a0 ^ static_cast<std::uint64_t>(serial) * 104729u);
    const std::size_t xe = static_cast<std::size_t>(T) * K;
    const std::size_t xoff = (static_cast<std::size_t>(r.next()) * 64u) % (pools.x.size() - xe);
    std::vector<std::uint16_t> hx(pools.x.begin() + xoff, pools.x.begin() + xoff + xe);
    if (poison) {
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
    return hx;
}

struct ProducerOut {
    std::vector<std::uint8_t> frag;
    std::vector<std::uint8_t> scales;
};

ProducerOut produce(Rig& rig, const std::uint16_t* d_x, int T, int K, bool fused, int mutant) {
    const std::size_t frag_bytes = static_cast<std::size_t>((T + 15) & ~15) * K;
    std::uint8_t* d_frag = nullptr;
    std::uint8_t* d_row = nullptr;
    float* d_scales = nullptr;
    CELL_HIP(hipMalloc(&d_frag, frag_bytes + kGuard));
    CELL_HIP(hipMemset(d_frag, 0xA5, frag_bytes + kGuard));
    CELL_HIP(hipMalloc(&d_scales, static_cast<std::size_t>(T) * 4 + kGuard));
    CELL_HIP(hipMemset(d_scales, 0xA5, static_cast<std::size_t>(T) * 4 + kGuard));
    if (fused) {
        if (mutant != 0) {
            char m[16];
            std::snprintf(m, sizeof m, "%d", mutant);
            ::setenv("STARLIGHT_HIP_W4A8_K31_MUTANT", m, 1);
        } else {
            ::unsetenv("STARLIGHT_HIP_W4A8_K31_MUTANT");
        }
        dd::mxfp4_bf16_row_quant_fp8_frag_launch(d_x, d_frag, d_scales, T, K, rig.st);
        ::unsetenv("STARLIGHT_HIP_W4A8_K31_MUTANT");
    } else {
        CELL_HIP(hipMalloc(&d_row, static_cast<std::size_t>(T) * K));
        dd::mxfp4_bf16_row_quant_fp8_launch(d_x, d_row, d_scales, T, K, rig.st);
        dd::mxfp4_fp8_pack_a_fragments_launch(d_row, d_frag, T, K, rig.st);
    }
    CELL_HIP(hipStreamSynchronize(rig.st));
    ProducerOut o;
    o.frag.resize(frag_bytes + kGuard);
    o.scales.resize(static_cast<std::size_t>(T) * 4 + kGuard);
    CELL_HIP(hipMemcpy(o.frag.data(), d_frag, o.frag.size(), hipMemcpyDeviceToHost));
    CELL_HIP(hipMemcpy(o.scales.data(), d_scales, o.scales.size(), hipMemcpyDeviceToHost));
    dfree(d_frag);
    dfree(d_row);
    dfree(d_scales);
    return o;
}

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

struct Witness {
    int k31 = 0;
    int pipe = 0;
};

template <EK E>
Result run_one(Rig& rig, const Prepared<E>& p, int arm, int mutant, Witness* w) {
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
    set_arm_env(arm, mutant);
    const int k31_before = dd::w4a8_k31_dispatch_count();
    const int pipe_before = dd::w4a8_pipe_dispatch_count();
    dd::launch_mxfp4_fp8_wmma<E>(p.d_codes, p.d_scales, p.d_x, p.inv_div, c.N, c.K, c.T, o[0].d, o[1].d, o[2].d, o[3].d,
                                 rig.st, c.per32);
    CELL_HIP(hipStreamSynchronize(rig.st));
    if (w != nullptr) {
        w->k31 = dd::w4a8_k31_dispatch_count() - k31_before;
        w->pipe = dd::w4a8_pipe_dispatch_count() - pipe_before;
    }
    clear_arm_env();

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
    Witness wl, wk;
    const Result ref = run_one<E>(rig, p, 0, 0, &wl);
    hash.add(ref.bytes.data(), ref.bytes.size());
    if (!ref.guard_ok) { ++tally.guard_bad; std::printf("  GUARD  legacy %s N=%d K=%d T=%d: bytes past the payload were written\n", kind_name(E), c.N, c.K, c.T); }
    const Result got = run_one<E>(rig, p, 1, 0, &wk);
    ++tally.compared;
    if (got.bytes != ref.bytes) {
        ++tally.bad;
        std::size_t first = 0;
        while (first < got.bytes.size() && got.bytes[first] == ref.bytes[first]) { ++first; }
        std::printf("  MISMATCH %s N=%d K=%d T=%d per32=%d regime=%d at byte %zu\n", kind_name(E), c.N, c.K, c.T, c.per32,
                    static_cast<int>(c.regime), first);
    }
    if (!got.guard_ok) { ++tally.guard_bad; std::printf("  GUARD  k31 %s N=%d K=%d T=%d: bytes past the payload were written\n", kind_name(E), c.N, c.K, c.T); }
    if (wk.k31 != 1 || wk.pipe != 0 || wl.k31 != 0 || wl.pipe != 0) {
        ++tally.vacuous;
        std::printf("  VACUOUS %s N=%d K=%d T=%d: K31 arm (k31 %d, pipe %d dispatches), legacy arm (k31 %d, pipe %d dispatches)\n", kind_name(E),
                    c.N, c.K, c.T, wk.k31, wk.pipe, wl.k31, wl.pipe);
    }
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

template <EK E>
void rollback_case(Rig& rig, const Case& c, int serial, int& bad, int& vacuous) {
    Prepared<E> p = prepare<E>(rig, c, serial);
    Witness wl, wr;
    const Result ref = run_one<E>(rig, p, 0, 0, &wl);
    const Result got = run_one<E>(rig, p, 2, 0, &wr);
    if (got.bytes != ref.bytes) { ++bad; std::printf("  MISMATCH rollback %s N=%d K=%d T=%d\n", kind_name(E), c.N, c.K, c.T); }
    if (wr.k31 != 0 || wr.pipe != 1) {
        ++vacuous;
        std::printf("  VACUOUS rollback %s: k31 %d pipe %d dispatches\n", kind_name(E), wr.k31, wr.pipe);
    }
    p.release();
}

constexpr int kMutants = 4;
constexpr int kGemmMutants = 3;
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
    for (int m = 1; m <= kGemmMutants; ++m) {
        if (run_one<E>(rig, p, 1, m, nullptr).bytes != ref.bytes) { ++t.detected[m]; }
    }
    p.release();
}

}

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::puts("no HIP device: SKIP");
        return 77;
    }
    clear_arm_env();
    Pools pools = make_pools();
    Rig rig(pools);
    char msg[360];

    {
        struct Shape { int T, K; bool poison; };
        const Shape shapes[] = {{16, 64, false}, {17, 64, false}, {255, 128, false}, {256, 640, false}, {257, 192, true},
                                {300, 5120, true}, {511, 640, true}, {1000, 6144, false}, {1025, 192, true}, {512, 17408, false},
                                {1024, 5120, true}};
        int bad = 0, n = 0, scale_bad = 0, guard_bad = 0;
        for (const Shape& s : shapes) {
            const std::vector<std::uint16_t> hx = make_act(pools, s.T, s.K, ++n, s.poison);
            std::uint16_t* d_x = dev_upload(hx);
            const ProducerOut ref = produce(rig, d_x, s.T, s.K, false, 0);
            const ProducerOut got = produce(rig, d_x, s.T, s.K, true, 0);
            const std::size_t frag_bytes = static_cast<std::size_t>((s.T + 15) & ~15) * s.K;
            if (std::memcmp(ref.frag.data(), got.frag.data(), frag_bytes) != 0) {
                ++bad;
                std::size_t first = 0;
                while (first < frag_bytes && ref.frag[first] == got.frag[first]) { ++first; }
                std::printf("  MISMATCH producer T=%d K=%d: fragment buffer differs at byte %zu\n", s.T, s.K, first);
            }
            if (std::memcmp(ref.scales.data(), got.scales.data(), static_cast<std::size_t>(s.T) * 4) != 0) {
                ++scale_bad;
                std::printf("  MISMATCH producer T=%d K=%d: row scales differ\n", s.T, s.K);
            }
            for (std::size_t b = frag_bytes; b < got.frag.size(); ++b) { if (got.frag[b] != 0xA5) { ++guard_bad; break; } }
            for (std::size_t b = static_cast<std::size_t>(s.T) * 4; b < got.scales.size(); ++b) { if (got.scales[b] != 0xA5) { ++guard_bad; break; } }
            dfree(d_x);
        }
        std::snprintf(msg, sizeof msg, "A: fused producer == row-major quant + pack over %d ragged/poisoned shapes: %d fragment-buffer mismatches, %d scale mismatches, %d guard violations",
                      n, bad, scale_bad, guard_bad);
        check(bad == 0 && scale_bad == 0 && guard_bad == 0, msg);
        int detected[kMutants + 1] = {};
        int m_ok = 0, m_cases = 0;
        const Shape msh[] = {{300, 640, false}, {257, 192, true}, {1024, 5120, false}};
        for (const Shape& s : msh) {
            const std::vector<std::uint16_t> hx = make_act(pools, s.T, s.K, 900 + s.T, s.poison);
            std::uint16_t* d_x = dev_upload(hx);
            const ProducerOut ref = produce(rig, d_x, s.T, s.K, false, 0);
            const std::size_t frag_bytes = static_cast<std::size_t>((s.T + 15) & ~15) * s.K;
            ++m_cases;
            {
                const ProducerOut z = produce(rig, d_x, s.T, s.K, true, 0);
                if (std::memcmp(ref.frag.data(), z.frag.data(), frag_bytes) == 0 &&
                    std::memcmp(ref.scales.data(), z.scales.data(), static_cast<std::size_t>(s.T) * 4) == 0) { ++m_ok; }
            }
            for (int m = 1; m <= kMutants; ++m) {
                const ProducerOut z = produce(rig, d_x, s.T, s.K, true, m);
                if (std::memcmp(ref.frag.data(), z.frag.data(), frag_bytes) != 0 ||
                    std::memcmp(ref.scales.data(), z.scales.data(), static_cast<std::size_t>(s.T) * 4) != 0) { ++detected[m]; }
            }
            dfree(d_x);
        }
        std::snprintf(msg, sizeof msg, "A: mutant 0 through the same hooks == reference on all %d suite shapes", m_cases);
        check(m_ok == m_cases, msg);
        const char* mname[kMutants + 1] = {"", "M1 fragment halves swapped", "M2 fragment index off by one", "M3 adjacent rows swapped", "M4 row scale never written"};
        for (int m = 1; m <= kMutants; ++m) {
            std::snprintf(msg, sizeof msg, "A: producer mutant %s differs from the reference (%d of %d suite shapes)", mname[m], detected[m], m_cases);
            check(detected[m] >= 1, msg);
        }
    }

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

    std::snprintf(msg, sizeof msg, "B: finite stream: %d cases, K31 vs legacy: %d comparisons, %d byte-mismatches, %d guard violations",
                  finite_t.cases, finite_t.compared, finite_t.bad, finite_t.guard_bad);
    check(finite_t.bad == 0 && finite_t.guard_bad == 0, msg);
    std::snprintf(msg, sizeof msg, "B: wild/poisoned stream: %d cases: %d comparisons, %d byte-mismatches, %d guard violations",
                  poison_t.cases, poison_t.compared, poison_t.bad, poison_t.guard_bad);
    check(poison_t.bad == 0 && poison_t.guard_bad == 0, msg);
    std::snprintf(msg, sizeof msg, "B: no vacuous comparison: the K31 arm ran (and neither the pipelined nor the K31 kernel ran in the legacy arm) in all %d + %d cases (%d + %d violations)",
                  finite_t.compared, poison_t.compared, finite_t.vacuous, poison_t.vacuous);
    check(finite_t.vacuous == 0 && poison_t.vacuous == 0, msg);
    std::snprintf(msg, sizeof msg, "B: pinned PRE-K18 golden, finite stream: legacy bytes hash 0x%016llx (pinned 0x%016llx)",
                  static_cast<unsigned long long>(finite_h.h), static_cast<unsigned long long>(kPinnedFiniteHash));
    check(finite_h.h == kPinnedFiniteHash, msg);
    std::snprintf(msg, sizeof msg, "B: pinned PRE-K18 golden, wild/poisoned stream: legacy bytes hash 0x%016llx (pinned 0x%016llx)",
                  static_cast<unsigned long long>(poison_h.h), static_cast<unsigned long long>(kPinnedPoisonedHash));
    check(poison_h.h == kPinnedPoisonedHash, msg);

    {
        int bad = 0, vacuous = 0, rs = 7000;
        rollback_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 0, kNormal}, ++rs, bad, vacuous);
        rollback_case<EK::AddResidual>(rig, Case{EK::AddResidual, 5120, 5120, 1024, 0, kNormal}, ++rs, bad, vacuous);
        rollback_case<EK::AttnInput>(rig, Case{EK::AttnInput, 14336, 192, 257, 0, kNormal}, ++rs, bad, vacuous);
        rollback_case<EK::GdnInput>(rig, Case{EK::GdnInput, 16384, 192, 257, 1, kNormal}, ++rs, bad, vacuous);
        std::snprintf(msg, sizeof msg, "B: rollback arm STARLIGHT_HIP_W4A8_K31=0 runs the pipelined tile and matches legacy (4 cases: %d mismatches, %d vacuous)", bad, vacuous);
        check(bad == 0 && vacuous == 0, msg);
    }

    {
        Fnv a, b;
        std::vector<std::uint8_t> v(4096);
        Rng r(77);
        for (auto& x : v) { x = static_cast<std::uint8_t>(r.next()); }
        a.add(v.data(), v.size());
        v[1234] ^= 0x01;
        b.add(v.data(), v.size());
        check(a.h != b.h, "C: witness: the pin hash sees a one-bit output flip");
    }
    MutantTally mt;
    int ms = 5000;
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 0, kNormal}, ++ms, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 1, kNormal}, ++ms, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 128, 257, 0, kNormal}, ++ms, mt);
    mutant_case<EK::Store>(rig, Case{EK::Store, 80, 640, 300, 0, kPoisoned}, ++ms, mt);
    mutant_case<EK::AddResidual>(rig, Case{EK::AddResidual, 80, 640, 300, 0, kNormal}, ++ms, mt);
    mutant_case<EK::AttnInput>(rig, Case{EK::AttnInput, 14336, 192, 257, 0, kNormal}, ++ms, mt);
    mutant_case<EK::GdnInput>(rig, Case{EK::GdnInput, 16384, 192, 257, 0, kNormal}, ++ms, mt);
    std::snprintf(msg, sizeof msg, "C: mutant 0 through the same hooks == legacy on all %d suite cases", mt.cases);
    check(mt.base_ok == mt.cases, msg);
    const char* mname[kMutants + 1] = {"", "M1 fragment halves swapped", "M2 fragment index off by one", "M3 adjacent rows swapped",
                                       "M4 row scale never written"};
    for (int m = 1; m <= kGemmMutants; ++m) {
        std::snprintf(msg, sizeof msg, "C: mutant %s changes the GEMM outputs vs legacy (%d of %d suite cases)", mname[m], mt.detected[m], mt.cases);
        check(mt.detected[m] >= 1, msg);
    }
    std::puts(g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
