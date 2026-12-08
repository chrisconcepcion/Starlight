#define STARLIGHT_GDN_K17_MUTANTS 1
#include "backend/hip/gated_delta_net_recurrent.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;

namespace starlight::ops::detail::gated_delta_net {
#ifdef CELL_PRE_K29
constexpr bool kK29DefaultOn = false;
#endif
namespace k29cell {

struct Bounds {
    double state_rms, vnew_flip, vnew_rms, h_flip, h_rms, out_rms, out_flip, out_bad;
};
constexpr Bounds kBounds = {2.0e-5, 3.0e-3, 5.0e-4, 1.5e-2, 1.0e-3, 6.0e-4, 1.6e-2, 1.0e-4};
constexpr double kParity = 1.10;
constexpr double kParityAbs = 1.0e-7;
constexpr double kPoisonExtra = 0.15;

enum Regime { kServed = 0, kStrongDecay, kMildGrowth, kZeroState, kWide, kRegimeCount, kRunaway = kRegimeCount };
bool direct_regime(int r) { return r == kServed || r == kStrongDecay || r == kZeroState || r == kWide; }
const char* regime_name(int r) {
    static const char* n[] = {"served-like", "strong-decay", "mild-growth", "zero-state", "wide-range", "runaway-growth"};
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
            case kMildGrowth:  in.g[i] = -0.012f + 0.016f * r.uni(); break;
            case kRunaway:     in.g[i] = -0.02f + 0.05f * r.uni(); break;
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
    int tokens = 0;
};

void set_env(int wmma, int ms, int mo) {
    for (const char* n : {"STARLIGHT_HIP_GDN_CHUNK_LEGACY", "STARLIGHT_HIP_GDN_PREPARE_V1", "STARLIGHT_HIP_GDN_STATE_V2", "STARLIGHT_HIP_GDN_OUTPUT_V1",
                          "STARLIGHT_HIP_GDN_STATE_V1", "STARLIGHT_HIP_GDN_OUTPUT_V2", "STARLIGHT_HIP_GDN_K17_MUTANT_PREPARE",
                          "STARLIGHT_HIP_GDN_K17_MUTANT_STATE", "STARLIGHT_HIP_GDN_K17_MUTANT_OUTPUT"}) {
        setenv(n, "0", 1);
    }
    if (wmma < 0) { unsetenv("STARLIGHT_HIP_GDN_WMMA"); } else { setenv("STARLIGHT_HIP_GDN_WMMA", wmma ? "1" : "0", 1); }
    setenv("STARLIGHT_HIP_GDN_K29_MUTANT_STATE", std::to_string(ms).c_str(), 1);
    setenv("STARLIGHT_HIP_GDN_K29_MUTANT_OUTPUT", std::to_string(mo).c_str(), 1);
}

Result run_pipeline(Dev& d, const Inputs& in, int wmma, int ms = 0, int mo = 0) {
    set_env(wmma, ms, mo);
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
    launch_chunked(q_t, k_t, v_t, g_t, beta_t, 1.0f / std::sqrt(static_cast<float>(D)), state_t, state_t, out_t, d.ws, ws_bytes, nullptr);
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.tokens = T;
    r.out = dev_download(d.out, out_n);
    r.state = dev_download(d.state, static_cast<std::size_t>(V_HEADS) * D * D);
    r.ws = dev_download(static_cast<const unsigned char*>(d.ws), ws_bytes);
    r.layout = chunked_layout(V_HEADS, T);
    return r;
}

struct Stat {
    double sum_d2 = 0.0, sum_r2 = 0.0, max_d = 0.0;
    std::size_t n = 0, flips = 0, nf_ref = 0, swallowed = 0, extra = 0, bad = 0;
    double rel_rms() const { return sum_r2 > 0.0 ? std::sqrt(sum_d2 / sum_r2) : 0.0; }
    double flip_frac() const { return n ? static_cast<double>(flips) / static_cast<double>(n) : 0.0; }
    double bad_frac() const { return n ? static_cast<double>(bad) / static_cast<double>(n) : 0.0; }
};

inline void acc1(Stat& s, float a, float b, float atol = -1.0f) {
    const bool fa = std::isfinite(a), fb = std::isfinite(b);
    if (!fa) { ++s.nf_ref; if (fb) { ++s.swallowed; } }
    if (fa && !fb) { ++s.extra; }
    if (!fa || !fb) { return; }
    ++s.n;
    const double d = static_cast<double>(a) - static_cast<double>(b);
    s.sum_d2 += d * d;
    s.sum_r2 += static_cast<double>(a) * static_cast<double>(a);
    s.max_d = std::max(s.max_d, std::fabs(d));
    if (a != b) { ++s.flips; }
    if (atol >= 0.0f && std::fabs(d) > 0.0078125 * std::fabs(static_cast<double>(a)) + static_cast<double>(atol)) { ++s.bad; }
}

struct Metrics {
    Stat out, state, vnew, h;
    std::size_t wg_bad = 0;
    std::size_t u_touched = 0;
};

std::size_t region_diff_bytes(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b, const TensorRegion& reg) {
    std::size_t c = 0;
    for (std::size_t i = 0; i < reg.region.bytes; ++i) {
        if (a[reg.region.offset + i] != b[reg.region.offset + i]) { ++c; }
    }
    return c;
}

Metrics measure(const Result& ref, const Result& got) {
    Metrics m;
    const int T = ref.tokens;
    const int chunks = T / CHUNK;
    float atol = 0.0f;
    {
        double r2 = 0.0;
        std::size_t rn = 0;
        for (std::uint16_t x : ref.out) {
            const float f = bf16_to_f32(x);
            if (std::isfinite(f)) { r2 += static_cast<double>(f) * f; ++rn; }
        }
        atol = rn ? 0.02f * static_cast<float>(std::sqrt(r2 / static_cast<double>(rn))) : 0.0f;
    }
    for (std::size_t i = 0; i < ref.out.size(); ++i) { acc1(m.out, bf16_to_f32(ref.out[i]), bf16_to_f32(got.out[i]), atol); }
    for (std::size_t i = 0; i < ref.state.size(); ++i) { acc1(m.state, ref.state[i], got.state[i]); }
    const auto* rv = reinterpret_cast<const std::uint16_t*>(ref.ws.data() + ref.layout.v_new.region.offset);
    const auto* gv = reinterpret_cast<const std::uint16_t*>(got.ws.data() + got.layout.v_new.region.offset);
    for (int c = 0; c < chunks; ++c) {
        for (int hv = 0; hv < V_HEADS; ++hv) {
            for (int od = 0; od < D; ++od) {
                for (int t = 0; t < CHUNK; ++t) {
                    const std::size_t ri = ((static_cast<std::size_t>(c) * CHUNK + t) * V_HEADS + hv) * D + od;
                    const std::size_t gi = (((static_cast<std::size_t>(c) * V_HEADS + hv) * D) + od) * CHUNK + t;
                    acc1(m.vnew, bf16_to_f32(rv[ri]), bf16_to_f32(gv[gi]));
                }
            }
        }
    }
    const auto* rh = reinterpret_cast<const std::uint16_t*>(ref.ws.data() + ref.layout.h_chunk.region.offset);
    const auto* gh = reinterpret_cast<const std::uint16_t*>(got.ws.data() + got.layout.h_chunk.region.offset);
    for (std::size_t i = 0; i < ref.layout.h_chunk.region.bytes / 2; ++i) { acc1(m.h, bf16_to_f32(rh[i]), bf16_to_f32(gh[i])); }
    m.wg_bad = region_diff_bytes(ref.ws, got.ws, ref.layout.g_cumsum) + region_diff_bytes(ref.ws, got.ws, ref.layout.W);
    for (std::size_t i = 0; i < ref.layout.U.region.bytes; ++i) {
        if (got.ws[ref.layout.U.region.offset + i] != 0xcd) { ++m.u_touched; }
    }
    return m;
}

std::string violations(const Metrics& m, const Bounds& b = kBounds) {
    std::string s;
    char buf[160];
    auto add = [&](const char* what, double got, double bound) {
        if (!(got <= bound)) {
            std::snprintf(buf, sizeof(buf), " %s %.3e>%.3e", what, got, bound);
            s += buf;
        }
    };
    add("state_rms", m.state.rel_rms(), b.state_rms);
    add("vnew_flip", m.vnew.flip_frac(), b.vnew_flip);
    add("vnew_rms", m.vnew.rel_rms(), b.vnew_rms);
    add("h_flip", m.h.flip_frac(), b.h_flip);
    add("h_rms", m.h.rel_rms(), b.h_rms);
    add("out_rms", m.out.rel_rms(), b.out_rms);
    add("out_flip", m.out.flip_frac(), b.out_flip);
    add("out_bad", m.out.bad_frac(), b.out_bad);
    if (m.wg_bad != 0) { std::snprintf(buf, sizeof(buf), " g_cumsum/W differ in %zu bytes", m.wg_bad); s += buf; }
    if (m.u_touched != 0) { std::snprintf(buf, sizeof(buf), " U region written (%zu bytes)", m.u_touched); s += buf; }
    const std::size_t nonfinite = m.out.nf_ref + m.out.extra + m.state.nf_ref + m.state.extra + m.vnew.nf_ref + m.vnew.extra + m.h.nf_ref + m.h.extra;
    if (nonfinite != 0) { std::snprintf(buf, sizeof(buf), " %zu non-finite elements on a finite stream", nonfinite); s += buf; }
    return s;
}

struct Worst {
    double state_rms = 0, vnew_flip = 0, vnew_rms = 0, h_flip = 0, h_rms = 0, out_rms = 0, out_flip = 0, out_bad = 0;
    void take(const Metrics& m) {
        state_rms = std::max(state_rms, m.state.rel_rms());
        vnew_flip = std::max(vnew_flip, m.vnew.flip_frac());
        vnew_rms = std::max(vnew_rms, m.vnew.rel_rms());
        h_flip = std::max(h_flip, m.h.flip_frac());
        h_rms = std::max(h_rms, m.h.rel_rms());
        out_rms = std::max(out_rms, m.out.rel_rms());
        out_flip = std::max(out_flip, m.out.flip_frac());
        out_bad = std::max(out_bad, m.out.bad_frac());
    }
};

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

std::size_t ut_layout_mismatches(Dev& d, const Inputs& in, int wrong_map) {
    const int T = in.tokens;
    CELL_HIP(hipMemcpy(d.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
    const std::size_t u_n = static_cast<std::size_t>(T) * V_HEADS * D;
    float* gc = nullptr;
    std::uint16_t *w1 = nullptr, *u = nullptr, *w2 = nullptr, *ut = nullptr;
    CELL_HIP(hipMalloc(&gc, static_cast<std::size_t>(T) * V_HEADS * 4));
    CELL_HIP(hipMalloc(&w1, u_n * 2));
    CELL_HIP(hipMalloc(&u, u_n * 2));
    CELL_HIP(hipMalloc(&w2, u_n * 2));
    CELL_HIP(hipMalloc(&ut, u_n * 2));
    CELL_HIP(hipMemset(u, 0xcd, u_n * 2));
    CELL_HIP(hipMemset(ut, 0xcd, u_n * 2));
    const int chunks = T / CHUNK;
#ifdef CELL_PRE_K29
    launch_prepare_v3<0>(d.k, d.v, d.g, d.beta, gc, w1, u, chunks, nullptr);
    CELL_HIP(hipMemcpy(ut, u, u_n * 2, hipMemcpyDeviceToDevice));
    CELL_HIP(hipMemcpy(w2, w1, u_n * 2, hipMemcpyDeviceToDevice));
#else
    launch_prepare_v3<0, false>(d.k, d.v, d.g, d.beta, gc, w1, u, chunks, nullptr);
    launch_prepare_v3<0, true>(d.k, d.v, d.g, d.beta, gc, w2, ut, chunks, nullptr);
#endif
    CELL_HIP(hipDeviceSynchronize());
    const auto hu = dev_download(u, u_n);
    const auto hut = dev_download(ut, u_n);
    const auto hw1 = dev_download(w1, u_n);
    const auto hw2 = dev_download(w2, u_n);
    std::size_t bad = (hw1 == hw2) ? 0 : 1;
    for (int c = 0; c < chunks; ++c) {
        for (int hv = 0; hv < V_HEADS; ++hv) {
            for (int od = 0; od < D; ++od) {
                for (int t = 0; t < CHUNK; ++t) {
                    const int tm = wrong_map ? (t ^ 1) : t;
                    const std::size_t ri = ((static_cast<std::size_t>(c) * CHUNK + tm) * V_HEADS + hv) * D + od;
                    const std::size_t gi = (((static_cast<std::size_t>(c) * V_HEADS + hv) * D) + od) * CHUNK + t;
                    if (hu[ri] != hut[gi]) { ++bad; }
                }
            }
        }
    }
    for (void* p : {static_cast<void*>(gc), static_cast<void*>(w1), static_cast<void*>(u), static_cast<void*>(w2), static_cast<void*>(ut)}) { dfree(p); }
    return bad;
}

Result run_sequence(Dev& d, const Inputs& in) {
    set_env(0, 0, 0);
    const int T = in.tokens;
    CELL_HIP(hipMemcpy(d.q, in.q.data(), in.q.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.state, in.state.data(), in.state.size() * 4, hipMemcpyHostToDevice));
    const std::size_t out_n = static_cast<std::size_t>(T) * V_HEADS * D;
    CELL_HIP(hipMemset(d.out, 0xab, out_n * 2));
    Tensor q_t(d.q, DType::BF16, {D, QK_HEADS, T, 1});
    Tensor k_t(d.k, DType::BF16, {D, QK_HEADS, T, 1});
    Tensor v_t(d.v, DType::BF16, {D, V_HEADS, T, 1});
    Tensor g_t(d.g, DType::FP32, {V_HEADS, T});
    Tensor beta_t(d.beta, DType::FP32, {V_HEADS, T});
    Tensor state_t(d.state, DType::FP32, {D, D, V_HEADS});
    Tensor out_t(d.out, DType::BF16, {D, V_HEADS, T, 1});
    launch_sequence<false>(q_t, k_t, v_t, g_t, beta_t, 1.0f / std::sqrt(static_cast<float>(D)), state_t, state_t, out_t, nullptr);
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.tokens = T;
    r.out = dev_download(d.out, out_n);
    r.state = dev_download(d.state, static_cast<std::size_t>(V_HEADS) * D * D);
    return r;
}

double rel_rms_f(const std::vector<float>& ref, const std::vector<float>& got) {
    double d2 = 0.0, r2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        d2 += d * d;
        r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
}
double rel_rms_b(const std::vector<std::uint16_t>& ref, const std::vector<std::uint16_t>& got) {
    double d2 = 0.0, r2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double x = bf16_to_f32(ref[i]), y = bf16_to_f32(got[i]);
        d2 += (x - y) * (x - y);
        r2 += x * x;
    }
    return r2 > 0.0 ? std::sqrt(d2 / r2) : 0.0;
}

struct Parity {
    double k17_state = 0, k29_state = 0, k17_out = 0, k29_out = 0;
    bool ok() const {
        return k29_state <= kParity * k17_state + kParityAbs && k29_out <= kParity * k17_out + kParityAbs;
    }
    double ratio() const { return std::max(k29_state / std::max(k17_state, 1e-30), k29_out / std::max(k17_out, 1e-30)); }
};
Parity parity_of(const Result& seq, const Result& k17, const Result& k29) {
    Parity p;
    p.k17_state = rel_rms_f(seq.state, k17.state);
    p.k29_state = rel_rms_f(seq.state, k29.state);
    p.k17_out = rel_rms_b(seq.out, k17.out);
    p.k29_out = rel_rms_b(seq.out, k29.out);
    return p;
}

int cell_main() {
    std::puts("K29 GDN chunked-prefill trio on WMMA (STARLIGHT_HIP_GDN_WMMA) vs the K17 trio (launch_chunked, tolerance contract, whole workspace inspected)");
    const int kMaxT = 4096;
    Dev dev = dev_alloc(kMaxT);

    check(kK29DefaultOn, "policy: the K29 trio is the served default (kK29DefaultOn)");

    Worst worst;
    std::size_t cases = 0, bad_cases = 0;
    double worst_ratio[kRegimeCount + 1] = {0, 0, 0, 0, 0, 0};
    double worst_direct_out[kRegimeCount + 1] = {0, 0, 0, 0, 0, 0};
    double worst_direct_state[kRegimeCount + 1] = {0, 0, 0, 0, 0, 0};
    auto run_case = [&](int T, int regime, std::uint64_t seed) {
        const Inputs in = make_inputs(T, regime, seed);
        const Result seq = run_sequence(dev, in);
        const Result ref = run_pipeline(dev, in, 0);
        const Result got = run_pipeline(dev, in, 1);
        const Metrics m = measure(ref, got);
        const Parity par = parity_of(seq, ref, got);
        worst_ratio[regime] = std::max(worst_ratio[regime], par.ratio());
        worst_direct_out[regime] = std::max(worst_direct_out[regime], m.out.rel_rms());
        worst_direct_state[regime] = std::max(worst_direct_state[regime], m.state.rel_rms());
        if (direct_regime(regime)) { worst.take(m); }
        ++cases;
        std::string why = direct_regime(regime) ? violations(m) : violations(m, Bounds{1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30});
        if (!par.ok()) {
            char buf[200];
            std::snprintf(buf, sizeof(buf), " PARITY state %.3e vs K17 %.3e, out %.3e vs K17 %.3e (ratio %.3f > %.2f)", par.k29_state, par.k17_state,
                          par.k29_out, par.k17_out, par.ratio(), kParity);
            why += buf;
        }
        if (!why.empty()) {
            ++bad_cases;
            std::printf("  [FAIL] T=%d %s seed %llu:%s\n", T, regime_name(regime), static_cast<unsigned long long>(seed), why.c_str());
        }
    };
    const int token_counts[] = {64, 128, 320, 576, 1024};
    for (int T : token_counts) {
        for (int regime = 0; regime < kRegimeCount; ++regime) {
            for (std::uint64_t seed = 1; seed <= 2; ++seed) { run_case(T, regime, seed); }
        }
    }
    run_case(2048, kZeroState, 4);
    run_case(4096, kServed, 5);
    run_case(4096, kMildGrowth, 6);
    for (int T : {64, 320, 1024, 2048}) { run_case(T, kRunaway, 1); }
    std::printf("  finite stream: %zu cases (incl. runaway growth), %zu outside the contract\n", cases, bad_cases);
    std::printf("  DIRECT bounds, worst case over served-like / strong-decay / zero-state / wide-range: state rms %.3e (bound %.1e) | v_new flips %.3e (%.1e) rms %.3e (%.1e) |\n"
                "      h_chunk flips %.3e (%.1e) rms %.3e (%.1e) | out rms %.3e (%.1e) flips %.3e (%.1e) beyond-1-ulp fraction %.3e (%.1e)\n",
                worst.state_rms, kBounds.state_rms, worst.vnew_flip, kBounds.vnew_flip, worst.vnew_rms, kBounds.vnew_rms, worst.h_flip, kBounds.h_flip,
                worst.h_rms, kBounds.h_rms, worst.out_rms, kBounds.out_rms, worst.out_flip, kBounds.out_flip, worst.out_bad, kBounds.out_bad);
    std::printf("  PARITY worst (K29 distance from the exact recurrence / K17 distance, bound %.2f) and K29-vs-K17 direct distance (state | out), per regime:\n", kParity);
    for (int r = 0; r <= kRegimeCount; ++r) {
        std::printf("      %-14s parity %.4f | direct state %.2e out %.2e %s\n", regime_name(r), worst_ratio[r], worst_direct_state[r], worst_direct_out[r],
                    direct_regime(r) ? "(gated)" : "(printed)");
    }
    check(bad_cases == 0, "finite stream: every case inside the contract (accuracy parity vs the exact recurrence in every regime; direct K29-vs-K17 bounds where the state is forgotten per chunk; g_cumsum + W byte-identical; U region untouched; all finite)");

    {
        const Inputs in = make_inputs(1024, kServed, 7);
        const Result k17 = run_pipeline(dev, in, 0);
        const Result a = run_pipeline(dev, in, 1);
        const Result b = run_pipeline(dev, in, 1);
        check(diff_count(a.out, b.out) == 0 && diff_count(a.state, b.state) == 0 && a.ws == b.ws,
              "determinism: the K29 arm run twice gives identical bits (out, state, whole workspace)");
        check(diff_count(k17.out, a.out) > 0 && diff_count(k17.state, a.state) > 0,
              "non-vacuous: the K29 arm really runs different kernels (out and state differ from the K17 trio in the last place)");
        const Result k17b = run_pipeline(dev, in, 0);
        check(diff_count(k17.out, k17b.out) == 0 && diff_count(k17.state, k17b.state) == 0 && k17.ws == k17b.ws,
              "rollback arm STARLIGHT_HIP_GDN_WMMA=0: the K17 trio is repeatable (identical bits)");
        const Result unset = run_pipeline(dev, in, -1);
        const Result& expect = kK29DefaultOn ? a : k17;
        check(diff_count(unset.out, expect.out) == 0 && diff_count(unset.state, expect.state) == 0 && unset.ws == expect.ws,
              "policy: STARLIGHT_HIP_GDN_WMMA unset == the pinned default arm (bit for bit)");
        setenv("STARLIGHT_HIP_GDN_CHUNK_LEGACY", "1", 1);
        unsetenv("STARLIGHT_HIP_GDN_WMMA");
        {
            const std::size_t ob = static_cast<std::size_t>(1024) * V_HEADS * D;
            CELL_HIP(hipMemcpy(dev.q, in.q.data(), in.q.size() * 2, hipMemcpyHostToDevice));
            CELL_HIP(hipMemcpy(dev.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
            CELL_HIP(hipMemcpy(dev.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
            CELL_HIP(hipMemcpy(dev.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
            CELL_HIP(hipMemcpy(dev.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
            CELL_HIP(hipMemcpy(dev.state, in.state.data(), in.state.size() * 4, hipMemcpyHostToDevice));
            CELL_HIP(hipMemset(dev.out, 0xab, ob * 2));
            const std::size_t wsb = chunked_workspace_bytes(V_HEADS, 1024);
            CELL_HIP(hipMemset(dev.ws, 0xcd, wsb));
            Tensor q_t(dev.q, DType::BF16, {D, QK_HEADS, 1024, 1});
            Tensor k_t(dev.k, DType::BF16, {D, QK_HEADS, 1024, 1});
            Tensor v_t(dev.v, DType::BF16, {D, V_HEADS, 1024, 1});
            Tensor g_t(dev.g, DType::FP32, {V_HEADS, 1024});
            Tensor beta_t(dev.beta, DType::FP32, {V_HEADS, 1024});
            Tensor state_t(dev.state, DType::FP32, {D, D, V_HEADS});
            Tensor out_t(dev.out, DType::BF16, {D, V_HEADS, 1024, 1});
            launch_chunked(q_t, k_t, v_t, g_t, beta_t, 1.0f / std::sqrt(static_cast<float>(D)), state_t, state_t, out_t, dev.ws, wsb, nullptr);
            CELL_HIP(hipDeviceSynchronize());
            const auto legacy_out = dev_download(dev.out, ob);
            check(diff_count(legacy_out, k17.out) == 0, "policy: STARLIGHT_HIP_GDN_CHUNK_LEGACY=1 (default env) selects the pre-K17 path, not K29 (out == the K17 trio bit for bit)");
        }
    }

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
        std::size_t swallowed_total = 0, bad = 0, ref_nf_total = 0, extra_total = 0, saturated = 0;
        for (const Poison& p : poisons) {
            Inputs in = make_inputs(192, kServed, 21);
            apply_poison(in, p);
            const Result ref = run_pipeline(dev, in, 0);
            const Result got = run_pipeline(dev, in, 1);
            Stat so, ss;
            for (std::size_t i = 0; i < ref.out.size(); ++i) { acc1(so, bf16_to_f32(ref.out[i]), bf16_to_f32(got.out[i])); }
            for (std::size_t i = 0; i < ref.state.size(); ++i) { acc1(ss, ref.state[i], got.state[i]); }
            const std::size_t swallowed = so.swallowed + ss.swallowed;
            const std::size_t ref_nf = so.nf_ref + ss.nf_ref;
            const std::size_t extra = so.extra + ss.extra;
            swallowed_total += swallowed;
            ref_nf_total += ref_nf;
            extra_total += extra;
            if (ref_nf + extra == ref.out.size() + ref.state.size()) { ++saturated; }
            const bool ok = swallowed == 0 && static_cast<double>(extra) <= kPoisonExtra * static_cast<double>(ref_nf) + 64.0;
            if (!ok) { ++bad; }
            std::printf("  poison %-10s: reference non-finite %zu (out %zu, state %zu), swallowed by K29 %zu, K29-only non-finite %zu (out %zu, state %zu)%s\n", p.name, ref_nf,
                        so.nf_ref, ss.nf_ref, swallowed, extra, so.extra, ss.extra, ok ? "" : "   <-- OUTSIDE THE CONTRACT");
        }
        std::printf("  poisoned stream: %zu cases, %zu outside the contract; reference non-finite %zu, swallowed %zu, K29-only non-finite %zu\n", poisons.size(), bad, ref_nf_total,
                    swallowed_total, extra_total);
        check(bad == 0, "poisoned stream: no poison is ever swallowed and the K29-only non-finite elements stay within the tile-granularity bound");
        check(ref_nf_total > 0, "poisoned stream: the reference results contain non-finite elements (the stream is not vacuous)");
        check(saturated == 0, "poisoned stream: no case saturates to all-non-finite");
    }

    {
        const Inputs in = make_inputs(1024, kServed, 5);
        const Result ref = run_pipeline(dev, in, 0);
        const Result got = run_pipeline(dev, in, 1);
        const Metrics base = measure(ref, got);
        check(violations(base).empty(), "W1: the untouched K29 result is accepted by the tolerance comparator");

        {
            Result f = got;
            f.ws[ref.layout.W.region.offset + 4242] ^= 0x01;
            check(measure(ref, f).wg_bad == 1, "W1: a flipped bit in W is seen as exactly 1 differing byte");
            f = got;
            f.ws[ref.layout.g_cumsum.region.offset + 77] ^= 0x01;
            check(measure(ref, f).wg_bad == 1, "W1: a flipped bit in g_cumsum is seen as exactly 1 differing byte");
            f = got;
            f.ws[ref.layout.U.region.offset + 1234] ^= 0x01;
            check(measure(ref, f).u_touched == 1, "W1: a byte written into the (must-stay-untouched) U region is seen");
        }
        {
            Result f = got;
            for (std::size_t i = 0; i < f.out.size(); i += 33) { f.out[i] = f32_to_bf16(bf16_to_f32(f.out[i]) * 1.06f); }
            check(!violations(measure(ref, f)).empty(), "W1: the tolerance comparator rejects a 6% scale error on 3% of the outputs");
            f = got;
            for (std::size_t i = 0; i < f.out.size(); i += 10) { f.out[i] ^= 0x0001; }
            check(!violations(measure(ref, f)).empty(), "W1: the tolerance comparator rejects a 1-ulp flip of 10% of the outputs");
            f = got;
            for (std::size_t i = 0; i < f.state.size(); ++i) { f.state[i] *= 1.0f + 1.0e-3f; }
            check(!violations(measure(ref, f)).empty(), "W1: the tolerance comparator rejects a 1e-3 relative error on the whole state");
            f = got;
            auto* hp = reinterpret_cast<std::uint16_t*>(f.ws.data() + f.layout.h_chunk.region.offset);
            for (std::size_t i = 0; i < f.layout.h_chunk.region.bytes / 2; i += 10) { hp[i] ^= 0x0001; }
            check(!violations(measure(ref, f)).empty(), "W1: the tolerance comparator rejects a 1-ulp flip of 10% of h_chunk");
            const Result seq = run_sequence(dev, in);
            check(parity_of(seq, ref, got).ok(), "W1: the parity comparator accepts the untouched K29 result");
            f = got;
            for (std::size_t i = 0; i < f.state.size(); ++i) { f.state[i] *= 1.03f; }
            check(!parity_of(seq, ref, f).ok(), "W1: the parity comparator rejects a 3% error on the whole state");
        }

        {
            const Inputs lin = make_inputs(1024, kServed, 9);
            const std::size_t good = ut_layout_mismatches(dev, lin, 0);
            const std::size_t wrong = ut_layout_mismatches(dev, lin, 1);
            std::printf("  U1: U^T vs U element mismatches: correct mapping %zu, wrong mapping %zu\n", good, wrong);
            check(good == 0, "U1: the prepare epilogue's token-contiguous U^T == the row-major U bit for bit (and W is untouched by the layout switch)");
            check(wrong > 0, "U1: the same comparison through a wrong token mapping fails (the layout check can go red)");
        }

        const int ms_n = 5, mo_n = 3;
        {
            const Result m0 = run_pipeline(dev, in, 1, 0, 0);
            check(violations(measure(ref, m0)).empty(), "MS0/MO0: the served K29 dispatch with mutants 0 is inside the contract");
        }
        static const char* ms_name[] = {"", "projection lo plane dropped", "update lo plane dropped", "vd without the per-token decay",
                                        "carried state not decayed by gamma", "h_chunk stored by truncation"};
        static const char* mo_name[] = {"", "intra-chunk Attn lo plane dropped", "causal mask off by one", "inter-chunk decay omitted"};
        const Result seq = run_sequence(dev, in);
        for (int m = 1; m <= ms_n; ++m) {
            const Result mut = run_pipeline(dev, in, 1, m, 0);
            const std::string why = violations(measure(ref, mut));
            const Parity par = parity_of(seq, ref, mut);
            char what[260];
            std::snprintf(what, sizeof(what), "MS%d (%s) violates the contract (parity ratio %.3f):%s", m, ms_name[m], par.ratio(),
                          why.empty() ? " NOTHING (comparator is blind)" : why.c_str());
            check(!why.empty(), what);
        }
        for (int m = 1; m <= mo_n; ++m) {
            const Result mut = run_pipeline(dev, in, 1, 0, m);
            const std::string why = violations(measure(ref, mut));
            const Parity par = parity_of(seq, ref, mut);
            char what[260];
            std::snprintf(what, sizeof(what), "MO%d (%s) violates the contract (parity ratio %.3f):%s", m, mo_name[m], par.ratio(),
                          why.empty() ? " NOTHING (comparator is blind)" : why.c_str());
            check(!why.empty(), what);
        }
    }
    dev_free(dev);
    return finish();
}

}
}

int main() { return starlight::ops::detail::gated_delta_net::k29cell::cell_main(); }
