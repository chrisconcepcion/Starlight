#ifndef K17_PRE_CAPTURE
#define STARLIGHT_GDN_K17_MUTANTS 1
#endif
#include "backend/hip/gated_delta_net_recurrent.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;

namespace starlight::ops::detail::gated_delta_net {
namespace k17cell {

constexpr std::uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr std::uint64_t kFnvPrime = 0x100000001b3ull;

constexpr std::uint64_t kPinnedFiniteHash = 0x6d4b5ace4808c130ull;
constexpr std::uint64_t kPinnedPoisonedHash = 0x52bbf29541c91d92ull;

void fnv_bytes(std::uint64_t& h, const void* p, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * kFnvPrime; }
}

enum Regime { kServed = 0, kStrongDecay, kGrowth, kZeroState, kWide, kRegimeCount };
const char* regime_name(int r) {
    static const char* n[] = {"served-like", "strong-decay", "growth", "zero-state", "wide-range"};
    return n[r];
}

struct Inputs {
    int tokens = 0;
    std::vector<std::uint16_t> q, k, v;
    std::vector<float> g, beta, state;
};

float gauss(Rng& r) {
    float s = 0.0f;
    for (int i = 0; i < 12; ++i) { s += r.uni(); }
    return s - 6.0f;
}

void fill_unit_rows(std::vector<std::uint16_t>& dst, int rows, Rng& r) {
    dst.resize(static_cast<std::size_t>(rows) * D);
    std::vector<float> row(D);
    for (int i = 0; i < rows; ++i) {
        float n2 = 0.0f;
        for (int d = 0; d < D; ++d) { row[d] = gauss(r); n2 += row[d] * row[d]; }
        const float inv = 1.0f / std::sqrt(n2 + 1.0e-6f);
        for (int d = 0; d < D; ++d) { dst[static_cast<std::size_t>(i) * D + d] = f32_to_bf16(row[d] * inv); }
    }
}

Inputs make_inputs(int tokens, int regime, std::uint64_t seed) {
    Rng r(seed * 7919ull + static_cast<std::uint64_t>(tokens) * 131ull + static_cast<std::uint64_t>(regime));
    Inputs in;
    in.tokens = tokens;
    fill_unit_rows(in.q, tokens * QK_HEADS, r);
    fill_unit_rows(in.k, tokens * QK_HEADS, r);
    in.v.resize(static_cast<std::size_t>(tokens) * V_HEADS * D);
    for (auto& x : in.v) {
        float val = gauss(r) * 0.7f;
        if (regime == kWide) { val *= std::exp2(static_cast<float>(static_cast<int>(r.next() % 17u) - 8)); }
        x = f32_to_bf16(val);
    }
    in.g.resize(static_cast<std::size_t>(tokens) * V_HEADS);
    in.beta.resize(in.g.size());
    for (std::size_t i = 0; i < in.g.size(); ++i) {
        switch (regime) {
            case kStrongDecay: in.g[i] = -(0.5f + 2.5f * r.uni()); break;
            case kGrowth:      in.g[i] = -0.02f + 0.05f * r.uni(); break;
            case kWide:        in.g[i] = -1.0f * r.uni(); break;
            default:           in.g[i] = -(0.001f + 0.3f * r.uni()); break;
        }
        in.beta[i] = 0.05f + 0.9f * r.uni();
    }
    in.state.resize(static_cast<std::size_t>(V_HEADS) * D * D);
    for (auto& x : in.state) {
        x = (regime == kZeroState) ? 0.0f : (regime == kWide ? gauss(r) * 300.0f : gauss(r) * 0.3f);
    }
    return in;
}

struct Dev {
    int max_tokens = 0;
    std::uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
    float *g = nullptr, *beta = nullptr, *state = nullptr;
    void* ws = nullptr;
    std::size_t ws_cap = 0;
};

Dev dev_alloc(int max_tokens) {
    Dev d;
    d.max_tokens = max_tokens;
    CELL_HIP(hipMalloc(&d.q, static_cast<std::size_t>(max_tokens) * QK_HEADS * D * 2));
    CELL_HIP(hipMalloc(&d.k, static_cast<std::size_t>(max_tokens) * QK_HEADS * D * 2));
    CELL_HIP(hipMalloc(&d.v, static_cast<std::size_t>(max_tokens) * V_HEADS * D * 2));
    CELL_HIP(hipMalloc(&d.out, static_cast<std::size_t>(max_tokens) * V_HEADS * D * 2));
    CELL_HIP(hipMalloc(&d.g, static_cast<std::size_t>(max_tokens) * V_HEADS * 4));
    CELL_HIP(hipMalloc(&d.beta, static_cast<std::size_t>(max_tokens) * V_HEADS * 4));
    CELL_HIP(hipMalloc(&d.state, static_cast<std::size_t>(V_HEADS) * D * D * 4));
    d.ws_cap = chunked_workspace_bytes(V_HEADS, max_tokens);
    CELL_HIP(hipMalloc(&d.ws, d.ws_cap));
    return d;
}

void dev_free(Dev& d) {
    for (void* p : {static_cast<void*>(d.q), static_cast<void*>(d.k), static_cast<void*>(d.v), static_cast<void*>(d.out),
                    static_cast<void*>(d.g), static_cast<void*>(d.beta), static_cast<void*>(d.state), d.ws}) {
        dfree(p);
    }
}

struct Result {
    std::vector<std::uint16_t> out;
    std::vector<float> state;
    std::vector<unsigned char> ws;
    ChunkedLayout layout;
};

struct Arm {
    const char* name;
    bool prepare, state, output;
};

struct Mutants {
    int prepare = 0, state = 0, output = 0;
};

void set_arm(const Arm& a, const Mutants& mu = Mutants{}) {
    setenv("STARLIGHT_HIP_GDN_CHUNK_LEGACY", "0", 1);
    setenv("STARLIGHT_HIP_GDN_PREPARE_V1", a.prepare ? "0" : "1", 1);
    setenv("STARLIGHT_HIP_GDN_STATE_V2", a.state ? "0" : "1", 1);
    setenv("STARLIGHT_HIP_GDN_OUTPUT_V1", a.output ? "0" : "1", 1);
    setenv("STARLIGHT_HIP_GDN_STATE_V1", "0", 1);
    setenv("STARLIGHT_HIP_GDN_OUTPUT_V2", "0", 1);
    setenv("STARLIGHT_HIP_GDN_WMMA", "0", 1);
    setenv("STARLIGHT_HIP_GDN_K17_MUTANT_PREPARE", std::to_string(mu.prepare).c_str(), 1);
    setenv("STARLIGHT_HIP_GDN_K17_MUTANT_STATE", std::to_string(mu.state).c_str(), 1);
    setenv("STARLIGHT_HIP_GDN_K17_MUTANT_OUTPUT", std::to_string(mu.output).c_str(), 1);
}

Result run_pipeline(Dev& d, const Inputs& in, const Arm& arm, const Mutants& mu = Mutants{}) {
    set_arm(arm, mu);
    const int T = in.tokens;
    CELL_HIP(hipMemcpy(d.q, in.q.data(), in.q.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.state, in.state.data(), in.state.size() * 4, hipMemcpyHostToDevice));
    const std::size_t out_n = static_cast<std::size_t>(T) * V_HEADS * D;
    CELL_HIP(hipMemset(d.out, 0xab, out_n * 2));
    const std::size_t ws_bytes = chunked_workspace_bytes(V_HEADS, T);
    CELL_HIP(hipMemset(d.ws, 0xcd, ws_bytes));
    Tensor q_t(d.q, DType::BF16, {D, QK_HEADS, T, 1});
    Tensor k_t(d.k, DType::BF16, {D, QK_HEADS, T, 1});
    Tensor v_t(d.v, DType::BF16, {D, V_HEADS, T, 1});
    Tensor g_t(d.g, DType::FP32, {V_HEADS, T});
    Tensor beta_t(d.beta, DType::FP32, {V_HEADS, T});
    Tensor state_t(d.state, DType::FP32, {D, D, V_HEADS});
    Tensor out_t(d.out, DType::BF16, {D, V_HEADS, T, 1});
    launch_chunked(q_t, k_t, v_t, g_t, beta_t, 1.0f / std::sqrt(static_cast<float>(D)), state_t, state_t, out_t, d.ws, ws_bytes,
                   nullptr);
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.out = dev_download(d.out, out_n);
    r.state = dev_download(d.state, static_cast<std::size_t>(V_HEADS) * D * D);
    r.ws = dev_download(static_cast<const unsigned char*>(d.ws), ws_bytes);
    r.layout = chunked_layout(V_HEADS, T);
    return r;
}

struct Diff {
    std::size_t out = 0, state = 0, g_cumsum = 0, W = 0, U = 0, v_new = 0, h_chunk = 0, other_ws = 0;
    std::size_t total() const { return out + state + g_cumsum + W + U + v_new + h_chunk + other_ws; }
};

template <typename T>
std::size_t diff_bytes_region(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b, const TensorRegion& reg,
                              std::size_t elem_bytes) {
    const std::size_t off = reg.region.offset, n = reg.region.bytes / sizeof(T);
    std::size_t c = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[off + i * elem_bytes], &b[off + i * elem_bytes], elem_bytes) != 0) { ++c; }
    }
    return c;
}

Diff diff_results(const Result& a, const Result& b) {
    Diff d;
    d.out = diff_count(a.out, b.out);
    d.state = diff_count(a.state, b.state);
    if (a.ws.size() != b.ws.size()) { d.other_ws = a.ws.size() + b.ws.size(); return d; }
    const auto& L = a.layout;
    d.g_cumsum = diff_bytes_region<float>(a.ws, b.ws, L.g_cumsum, 4);
    d.W = diff_bytes_region<std::uint16_t>(a.ws, b.ws, L.W, 2);
    d.U = diff_bytes_region<std::uint16_t>(a.ws, b.ws, L.U, 2);
    d.v_new = diff_bytes_region<std::uint16_t>(a.ws, b.ws, L.v_new, 2);
    d.h_chunk = diff_bytes_region<std::uint16_t>(a.ws, b.ws, L.h_chunk, 2);
    std::vector<char> covered(a.ws.size(), 0);
    for (const TensorRegion* reg : {&L.g_cumsum, &L.W, &L.U, &L.v_new, &L.h_chunk}) {
        std::fill(covered.begin() + static_cast<std::ptrdiff_t>(reg->region.offset),
                  covered.begin() + static_cast<std::ptrdiff_t>(reg->region.offset + reg->region.bytes), 1);
    }
    for (std::size_t i = 0; i < a.ws.size(); ++i) {
        if (!covered[i] && a.ws[i] != b.ws[i]) { ++d.other_ws; }
    }
    return d;
}

void hash_result(std::uint64_t& h, const Result& r) {
    fnv_bytes(h, r.out.data(), r.out.size() * 2);
    fnv_bytes(h, r.state.data(), r.state.size() * 4);
    fnv_bytes(h, r.ws.data(), r.ws.size());
}

std::string diff_text(const Diff& d) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "out %zu state %zu g_cumsum %zu W %zu U %zu v_new %zu h_chunk %zu ws-other %zu", d.out, d.state,
                  d.g_cumsum, d.W, d.U, d.v_new, d.h_chunk, d.other_ws);
    return buf;
}

std::size_t nonfinite_count(const std::vector<float>& v) {
    std::size_t c = 0;
    for (float x : v) { if (!std::isfinite(x)) { ++c; } }
    return c;
}
std::size_t nonfinite_count_bf16(const std::vector<std::uint16_t>& v) {
    std::size_t c = 0;
    for (std::uint16_t x : v) { if ((x & 0x7f80u) == 0x7f80u) { ++c; } }
    return c;
}


bool bf16_is_nan(std::uint16_t x) { return (x & 0x7f80u) == 0x7f80u && (x & 0x007fu) != 0; }
bool f32_is_nan(std::uint32_t x) { return (x & 0x7f800000u) == 0x7f800000u && (x & 0x007fffffu) != 0; }

struct CanonDiff {
    std::size_t real = 0, payload_only = 0;
};

template <typename T, bool (*IsNan)(T)>
void canon_region(const unsigned char* a, const unsigned char* b, std::size_t n, CanonDiff& cd) {
    for (std::size_t i = 0; i < n; ++i) {
        T x, y;
        std::memcpy(&x, a + i * sizeof(T), sizeof(T));
        std::memcpy(&y, b + i * sizeof(T), sizeof(T));
        if (x == y) { continue; }
        if (IsNan(x) && IsNan(y)) { ++cd.payload_only; } else { ++cd.real; }
    }
}

CanonDiff diff_results_canon(const Result& a, const Result& b) {
    CanonDiff cd;
    canon_region<std::uint16_t, bf16_is_nan>(reinterpret_cast<const unsigned char*>(a.out.data()),
                                              reinterpret_cast<const unsigned char*>(b.out.data()), a.out.size(), cd);
    canon_region<std::uint32_t, f32_is_nan>(reinterpret_cast<const unsigned char*>(a.state.data()),
                                             reinterpret_cast<const unsigned char*>(b.state.data()), a.state.size(), cd);
    const auto& L = a.layout;
    canon_region<std::uint32_t, f32_is_nan>(a.ws.data() + L.g_cumsum.region.offset, b.ws.data() + L.g_cumsum.region.offset,
                                             L.g_cumsum.region.bytes / 4, cd);
    for (const TensorRegion* reg : {&L.W, &L.U, &L.v_new, &L.h_chunk}) {
        canon_region<std::uint16_t, bf16_is_nan>(a.ws.data() + reg->region.offset, b.ws.data() + reg->region.offset, reg->region.bytes / 2, cd);
    }
    return cd;
}

struct Poison {
    int which;
    int token, head, d;
    int row;
    std::uint32_t bits;
    const char* name;
};

void apply_poison(Inputs& in, const Poison& p) {
    const std::uint16_t b16 = static_cast<std::uint16_t>(p.bits >> 16);
    switch (p.which) {
        case 0: in.v[(static_cast<std::size_t>(p.token) * V_HEADS + p.head) * D + p.d] = b16; break;
        case 1: in.k[(static_cast<std::size_t>(p.token) * QK_HEADS + p.head) * D + p.d] = b16; break;
        case 2: in.q[(static_cast<std::size_t>(p.token) * QK_HEADS + p.head) * D + p.d] = b16; break;
        case 3: std::memcpy(&in.g[static_cast<std::size_t>(p.token) * V_HEADS + p.head], &p.bits, 4); break;
        case 4: std::memcpy(&in.beta[static_cast<std::size_t>(p.token) * V_HEADS + p.head], &p.bits, 4); break;
        default: std::memcpy(&in.state[(static_cast<std::size_t>(p.head) * D + p.row) * D + p.d], &p.bits, 4); break;
    }
}

int cell_main() {
    std::puts("K17 GDN chunked-prefill kernels == pre-K17 kernels (launch_chunked, env arms, memcmp of out + state + the whole workspace)");
    const int kMaxT = 4096;
    Dev dev = dev_alloc(kMaxT);

    const Arm legacy{"legacy", false, false, false};
#ifdef K17_PRE_CAPTURE
    std::vector<Arm> arms;
#else
    std::vector<Arm> arms = {
        {"prepare", true, false, false},
        {"state", false, true, false},
        {"output", false, false, true},
        {"all", true, true, true},
    };
#endif

    std::uint64_t hash_finite = kFnvOffset;
    std::size_t cases = 0, bad_cases = 0, nonfin_out = 0, nonfin_state = 0, total_out = 0;
    auto run_case = [&](int T, int regime, std::uint64_t seed) {
        const Inputs in = make_inputs(T, regime, seed);
        const Result ref = run_pipeline(dev, in, legacy);
        hash_result(hash_finite, ref);
        nonfin_out += nonfinite_count_bf16(ref.out);
        nonfin_state += nonfinite_count(ref.state);
        total_out += ref.out.size();
        ++cases;
        for (const Arm& arm : arms) {
            const Result got = run_pipeline(dev, in, arm);
            const Diff d = diff_results(ref, got);
            if (d.total() != 0) {
                ++bad_cases;
                std::printf("  [FAIL] T=%d %s seed %llu arm %s: %s\n", T, regime_name(regime), static_cast<unsigned long long>(seed), arm.name,
                            diff_text(d).c_str());
            }
        }
    };
    const int token_counts[] = {64, 128, 192, 320, 576, 1024};
    for (int T : token_counts) {
        for (int regime = 0; regime < kRegimeCount; ++regime) {
            for (std::uint64_t seed = 1; seed <= 2; ++seed) { run_case(T, regime, seed); }
        }
    }
    run_case(2048, kServed, 3);
    run_case(2048, kZeroState, 4);
    run_case(4096, kServed, 5);
    std::printf("  finite stream: %zu cases x %zu arms, %zu mismatching; legacy results: %zu/%zu non-finite outputs, %zu non-finite state elements\n",
                cases, arms.size(), bad_cases, nonfin_out, total_out, nonfin_state);
    check(bad_cases == 0, "finite stream: every K17 arm is byte-identical to the all-legacy arm (out, state, whole workspace)");
    check(nonfin_out * 100 < total_out, "finite stream: the legacy results are overwhelmingly finite (the stream is not saturated)");
    std::printf("  finite legacy golden = 0x%016llx\n", static_cast<unsigned long long>(hash_finite));
    check(hash_finite == kPinnedFiniteHash, "finite legacy hash == the PRE-K17 pinned golden");

    {
        const std::uint32_t kInf = 0x7f800000u, kNegInf = 0xff800000u, kNaN = 0x7fc00001u;
        const std::vector<Poison> poisons = {
            {0, 70, 5, 17, 0, kInf, "v +Inf"},       {0, 130, 20, 60, 0, kNaN, "v NaN"},     {0, 40, 33, 100, 0, kNegInf, "v -Inf"},
            {1, 40, 2, 9, 0, kNegInf, "k -Inf"},     {1, 100, 7, 64, 0, kNaN, "k NaN"},      {1, 10, 0, 0, 0, kInf, "k +Inf"},
            {2, 100, 1, 3, 0, kNaN, "q NaN"},        {2, 150, 9, 90, 0, kInf, "q +Inf"},
            {3, 30, 7, 0, 0, kInf, "g +Inf"},        {3, 80, 40, 0, 0, kNegInf, "g -Inf"},   {3, 120, 3, 0, 0, kNaN, "g NaN"},
            {4, 90, 11, 0, 0, kNaN, "beta NaN"},     {4, 20, 25, 0, 0, kInf, "beta +Inf"},
            {5, 0, 3, 7, 5, kInf, "state +Inf"},     {5, 0, 10, 0, 100, kNaN, "state NaN"},  {5, 0, 47, 127, 127, kNegInf, "state -Inf"},
        };
        std::uint64_t hash_poison = kFnvOffset;
        std::size_t bad = 0, payload_only_total = 0, nonfin_out_p = 0, total_out_p = 0, saturated = 0;
        for (const Poison& p : poisons) {
            Inputs in = make_inputs(192, kServed, 21);
            apply_poison(in, p);
            const Result ref = run_pipeline(dev, in, legacy);
            hash_result(hash_poison, ref);
            const std::size_t nf = nonfinite_count_bf16(ref.out);
            nonfin_out_p += nf;
            total_out_p += ref.out.size();
            if (nf == ref.out.size()) { ++saturated; }
            for (const Arm& arm : arms) {
                const Result got = run_pipeline(dev, in, arm);
                const Diff d = diff_results(ref, got);
                if (d.total() != 0) {
                    const CanonDiff cd = diff_results_canon(ref, got);
                    ++bad;
                    payload_only_total += cd.payload_only;
                    std::printf("  [FAIL] poison '%s' arm %s: %s  [NaN-canonical: %zu real, %zu payload-only]\n", p.name, arm.name,
                                diff_text(d).c_str(), cd.real, cd.payload_only);
                }
            }
        }
        std::printf("  poisoned stream: %zu cases x %zu arms, %zu mismatching (%zu payload-only elements); legacy outputs %zu/%zu non-finite, %zu fully saturated cases\n",
                    poisons.size(), arms.size(), bad, payload_only_total, nonfin_out_p, total_out_p, saturated);
        check(bad == 0, "poisoned stream: every K17 arm is byte-identical to the all-legacy arm (RAW, no NaN tolerance)");
        check(nonfin_out_p > 0 && nonfin_out_p < total_out_p, "poisoned stream: the legacy results mix finite and non-finite outputs (not degenerate)");
        check(saturated == 0, "poisoned stream: no case saturates to all-non-finite");
        std::printf("  poisoned legacy golden = 0x%016llx\n", static_cast<unsigned long long>(hash_poison));
        check(hash_poison == kPinnedPoisonedHash, "poisoned legacy hash == the PRE-K17 pinned golden");
    }

#ifndef K17_PRE_CAPTURE
    {
        const Inputs in = make_inputs(1024, kServed, 5);
        const Result ref = run_pipeline(dev, in, legacy);
        Result flipped = ref;
        flipped.out[12345] ^= 0x0100;
        check(diff_results(ref, flipped).total() == 1, "W1: a flipped bit in out is seen as exactly 1 differing element");
        flipped = ref;
        flipped.state[777] = bf16_to_f32(f32_to_bf16(flipped.state[777])) + 1.0e-3f;
        check(diff_results(ref, flipped).state == 1, "W1: a changed state element is seen");
        flipped = ref;
        flipped.ws[ref.layout.v_new.region.offset + 4242] ^= 0x01;
        check(diff_results(ref, flipped).v_new == 1, "W1: a flipped bit in v_new is seen");
        {
            const auto& L = ref.layout;
            std::size_t covered_bytes = 0;
            bool edges_seen = true;
            for (const TensorRegion* reg : {&L.g_cumsum, &L.W, &L.U, &L.v_new, &L.h_chunk}) {
                covered_bytes += reg->region.bytes;
                for (const std::size_t at : {reg->region.offset, reg->region.offset + reg->region.bytes - 1}) {
                    flipped = ref;
                    flipped.ws[at] ^= 0x01;
                    edges_seen = edges_seen && diff_results(ref, flipped).total() == 1;
                }
            }
            check(edges_seen, "W1: a flipped bit in the first / last byte of every workspace region is seen exactly once");
            if (covered_bytes < ref.ws.size()) {
                std::vector<char> cov(ref.ws.size(), 0);
                for (const TensorRegion* reg : {&L.g_cumsum, &L.W, &L.U, &L.v_new, &L.h_chunk}) {
                    std::fill(cov.begin() + static_cast<std::ptrdiff_t>(reg->region.offset),
                              cov.begin() + static_cast<std::ptrdiff_t>(reg->region.offset + reg->region.bytes), 1);
                }
                std::size_t gap = 0;
                while (cov[gap]) { ++gap; }
                flipped = ref;
                flipped.ws[gap] ^= 0x01;
                check(diff_results(ref, flipped).other_ws == 1, "W1: a flipped bit in the workspace padding is seen");
            } else {
                check(covered_bytes == ref.ws.size(), "W1: the regions tile the whole workspace (no padding can hide a difference)");
            }
        }

        const Arm state_only{"state", false, true, false};
        const Arm output_only{"output", false, false, true};
        const Arm prepare_only{"prepare", true, false, false};
        for (int m = 0; m <= 5; ++m) {
            Mutants mu;
            mu.prepare = m;
            const Result got = run_pipeline(dev, in, prepare_only, mu);
            const Diff d = diff_results(ref, got);
            char what[220];
            if (m == 0) {
                std::snprintf(what, sizeof(what), "MP0: the served prepare-v3 dispatch with mutant 0 == legacy (%s)", diff_text(d).c_str());
                check(d.total() == 0, what);
            } else {
                std::snprintf(what, sizeof(what), "MP%d: prepare-v3 mutant %d differs from legacy (%zu g_cumsum, %zu W, %zu U)", m, m, d.g_cumsum, d.W, d.U);
                check(d.total() != 0, what);
            }
        }
        for (int m = 0; m <= 5; ++m) {
            Mutants mu;
            mu.state = m;
            const Result got = run_pipeline(dev, in, state_only, mu);
            const Diff d = diff_results(ref, got);
            char what[200];
            if (m == 0) {
                std::snprintf(what, sizeof(what), "MS0: the served state-v3 dispatch with mutant 0 == legacy (%s)", diff_text(d).c_str());
                check(d.total() == 0, what);
            } else {
                std::snprintf(what, sizeof(what), "MS%d: state-v3 mutant %d differs from legacy (%zu v_new, %zu h_chunk, %zu state, %zu out)", m, m,
                              d.v_new, d.h_chunk, d.state, d.out);
                check(d.total() != 0, what);
            }
        }
        for (int m = 0; m <= 5; ++m) {
            Mutants mu;
            mu.output = m;
            const Result got = run_pipeline(dev, in, output_only, mu);
            const Diff d = diff_results(ref, got);
            char what[200];
            if (m == 0) {
                std::snprintf(what, sizeof(what), "MO0: the served output-v3 dispatch with mutant 0 == legacy (%s)", diff_text(d).c_str());
                check(d.total() == 0, what);
            } else {
                std::snprintf(what, sizeof(what), "MO%d: output-v3 mutant %d differs from legacy (%zu out elements)", m, m, d.out);
                check(d.total() != 0, what);
            }
        }
    }
#endif
    dev_free(dev);
    return finish();
}

}
}

int main() { return starlight::ops::detail::gated_delta_net::k17cell::cell_main(); }
