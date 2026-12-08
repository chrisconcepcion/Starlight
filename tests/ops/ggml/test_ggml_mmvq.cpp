#include "slgguf/kernels/iq_kernels.hpp"
#include "slgguf/kernels/native_mmvq.hpp"

#include "ops/kernel/ggml_quant_ref.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace gr = starlight::ggml_ref;
namespace bk = slgguf::kernels;

namespace {

int g_failures = 0;
long g_checks  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

#define CUDA_OK(x)                                                                                     \
    do {                                                                                               \
        const cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                       \
            std::cerr << "CUDA error " << cudaGetErrorString(e_) << " at " << __FILE__ << ':' << __LINE__ << '\n'; \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    std::uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float uniform() { return static_cast<float>((next() >> 40) & 0xFFFFFF) / 16777216.0f; }
    float normal() {
        const float u1 = uniform() + 1e-7f, u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    }
};

template <class T>
struct Dev {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t count) : n(count) { CUDA_OK(cudaMalloc(&p, count * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const T* h) { CUDA_OK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void get(T* h) const { CUDA_OK(cudaMemcpy(h, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

enum class Contract { Plain, Iq3xxsTrunc, Iq2sTrunc };

struct Fmt {
    int type;
    const char* name;
    int block_elems;
    int d_off;
    int dmin_off;
    int code_from;
    Contract contract;
};
const Fmt kFmts[] = {
    {8, "Q8_0", 32, 0, -1, -1, Contract::Plain},          {12, "Q4_K", 256, 0, 2, 16, Contract::Plain},
    {13, "Q5_K", 256, 0, 2, 16, Contract::Plain},         {14, "Q6_K", 256, 208, -1, -1, Contract::Plain},
    {20, "IQ4_NL", 32, 0, -1, -1, Contract::Plain},       {23, "IQ4_XS", 256, 0, -1, -1, Contract::Plain},
    {42, "Q2_0", 64, 0, -1, -1, Contract::Plain},         {18, "IQ3_XXS", 256, 0, -1, -1, Contract::Iq3xxsTrunc},
    {21, "IQ3_S", 256, 0, -1, -1, Contract::Plain},       {22, "IQ2_S", 256, 0, -1, -1, Contract::Iq2sTrunc},
};

std::uint16_t random_half(Rng& r) {
    const std::uint32_t e = 9 + static_cast<std::uint32_t>(r.next() % 5);
    return static_cast<std::uint16_t>((e << 10) | static_cast<std::uint32_t>(r.next() & 0x3FF));
}

std::vector<std::uint8_t> make_weights(const Fmt& f, int n_in, int n_out, Rng& r) {
    const std::size_t row = gr::bytes_for_elements(f.type, n_in);
    const std::size_t bb  = row / (n_in / f.block_elems);
    std::vector<std::uint8_t> w(row * n_out);
    for (auto& b : w) { b = static_cast<std::uint8_t>(r.next() >> 24); }
    for (int rr = 0; rr < n_out; ++rr) {
        for (int b = 0; b < n_in / f.block_elems; ++b) {
            std::uint8_t* blk = &w[rr * row + b * bb];
            const std::uint16_t d = random_half(r);
            std::memcpy(blk + f.d_off, &d, 2);
            if (f.dmin_off >= 0) {
                const std::uint16_t dm = random_half(r);
                std::memcpy(blk + f.dmin_off, &dm, 2);
            }
        }
    }
    return w;
}

struct Q81 {
    float d, s;
    std::int8_t q[32];
    std::uint16_t d_bits, s_bits;
};
std::vector<Q81> parse_q81(const std::vector<std::uint8_t>& raw, std::size_t blocks) {
    std::vector<Q81> out(blocks);
    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* b = raw.data() + i * 36;
        std::memcpy(&out[i].d_bits, b, 2);
        std::memcpy(&out[i].s_bits, b + 2, 2);
        out[i].d = gr::fp16_to_fp32(out[i].d_bits);
        out[i].s = gr::fp16_to_fp32(out[i].s_bits);
        std::memcpy(out[i].q, b + 4, 32);
    }
    return out;
}

struct IntView {
    int g[256];
    int ls[16];
    double d;
    bool integral;
};
IntView int_view(const Fmt& f, const std::uint8_t* blk) {
    IntView v{};
    std::vector<std::uint8_t> z(blk, blk + gr::bytes_for_elements(f.type, 256));
    double c0 = 0.0;
    if (f.contract == Contract::Iq3xxsTrunc) {
        for (int j = 0; j < 8; ++j) {
            v.ls[j] = blk[2 + 64 + 4 * j + 3] >> 4;
            z[2 + 64 + 4 * j + 3] &= 0x0F;
        }
        c0 = 0.25;
    } else {
        for (int j = 0; j < 8; ++j) {
            v.ls[2 * j]     = blk[74 + j] & 0x0F;
            v.ls[2 * j + 1] = blk[74 + j] >> 4;
            z[74 + j]       = 0;
        }
        c0 = 0.125;
    }
    std::uint16_t dh;
    std::memcpy(&dh, blk, 2);
    v.d = gr::fp16_to_fp32(dh);
    float w0[256];
    gr::dequantize(f.type, z.data(), 256, w0);
    v.integral = true;
    for (int k = 0; k < 256; ++k) {
        const double x = static_cast<double>(w0[k]) / (c0 * v.d);
        v.g[k]         = static_cast<int>(std::llround(x));
        if (std::fabs(x - v.g[k]) > 1e-3) { v.integral = false; }
    }
    return v;
}

struct Model {
    double plain = 0.0;
    double contract = 0.0;
    double abs = 0.0;
    double trunc_bound = 0.0;
    bool integral = true;
};

Model model_row(const Fmt& f, const std::uint8_t* wrow, const Q81* xblk, int n_in) {
    const std::size_t row = gr::bytes_for_elements(f.type, n_in);
    std::vector<float> w(n_in);
    gr::dequantize(f.type, wrow, n_in, w.data());
    Model m;
    for (int b = 0; b < n_in / 32; ++b) {
        double dot = 0.0, adot = 0.0;
        for (int k = 0; k < 32; ++k) {
            const double t = static_cast<double>(w[b * 32 + k]) * xblk[b].q[k];
            dot += t;
            adot += std::fabs(t);
        }
        m.plain += static_cast<double>(xblk[b].d) * dot;
        m.abs += std::fabs(static_cast<double>(xblk[b].d)) * adot;
    }
    m.contract = m.plain;
    if (f.contract != Contract::Plain) {
        const std::size_t bb = row / (n_in / 256);
        double acc = 0.0, bound = 0.0;
        for (int sb = 0; sb < n_in / 256; ++sb) {
            const IntView v = int_view(f, wrow + sb * bb);
            m.integral = m.integral && v.integral;
            for (int j = 0; j < 8; ++j) {
                const int b = sb * 8 + j;
                int s0 = 0, s1 = 0;
                for (int k = 0; k < 32; ++k) { (k < 16 ? s0 : s1) += v.g[j * 32 + k] * static_cast<int>(xblk[b].q[k]); }
                int t;
                if (f.contract == Contract::Iq3xxsTrunc) {
                    const int s = s0 + s1;
                    t           = (v.ls[j] * s + s / 2) / 2;
                } else {
                    t = (s0 * v.ls[2 * j] + s1 * v.ls[2 * j + 1] + (s0 + s1) / 2) / 4;
                }
                const double dd = v.d * static_cast<double>(xblk[b].d);
                acc += dd * t;
                bound += 1.5 * std::fabs(dd);
            }
        }
        m.contract    = acc;
        m.trunc_bound = bound;
    }
    return m;
}

double model_with_s_for_min(const Fmt& f, const std::uint8_t* wrow, const Q81* xblk, int n_in) {
    const std::size_t row = gr::bytes_for_elements(f.type, n_in);
    std::vector<float> wd(n_in), w0(n_in);
    gr::dequantize(f.type, wrow, n_in, wd.data());
    std::vector<std::uint8_t> z(wrow, wrow + row);
    const std::size_t bb = row / (n_in / f.block_elems);
    for (int b = 0; b < n_in / f.block_elems; ++b) { std::memset(&z[b * bb + f.code_from], 0, bb - f.code_from); }
    gr::dequantize(f.type, z.data(), n_in, w0.data());
    double acc = 0.0;
    for (int b = 0; b < n_in / 32; ++b) {
        double dot = 0.0;
        for (int k = 0; k < 32; ++k) { dot += static_cast<double>(wd[b * 32 + k] - w0[b * 32 + k]) * xblk[b].q[k]; }
        acc += static_cast<double>(xblk[b].d) * dot + static_cast<double>(w0[b * 32]) * xblk[b].s;
    }
    return acc;
}

struct QAgree {
    long blocks = 0, identical = 0, d_differs = 0, s_differs = 0, q_differs = 0;
    int max_dq = 0;
};
QAgree g_qagree;

bool valid_q81(const std::vector<Q81>& q, const std::vector<float>& x, std::string* why) {
    for (std::size_t b = 0; b < q.size(); ++b) {
        float amax = 0.0f;
        double sum = 0.0, asum = 0.0;
        for (int k = 0; k < 32; ++k) {
            const float v = x[b * 32 + k];
            amax          = std::max(amax, std::fabs(v));
            sum += v;
            asum += std::fabs(v);
        }
        const double want_d = static_cast<double>(amax) / 127.0;
        if (std::fabs(q[b].d - want_d) > want_d * 1.0e-3 + 1e-30) { *why = "scale not within 1 fp16 ulp of amax/127 in block " + std::to_string(b); return false; }
        for (int k = 0; k < 32; ++k) {
            if (q[b].q[k] == -128) { *why = "code -128 in block " + std::to_string(b); return false; }
            if (std::fabs(static_cast<double>(q[b].d) * q[b].q[k] - x[b * 32 + k]) > 0.6 * q[b].d + 1e-30) {
                *why = "code reconstructs the input outside 0.6 scale in block " + std::to_string(b);
                return false;
            }
        }
        if (std::fabs(q[b].s - sum) > asum * 1.0e-3 + 1e-6) { *why = "sum field off in block " + std::to_string(b); return false; }
    }
    return true;
}

void compare_quantizers(const std::vector<Q81>& a, const std::vector<Q81>& b, const std::vector<float>& x, const std::string& tag) {
    bool within = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ++g_qagree.blocks;
        const bool d_same = a[i].d_bits == b[i].d_bits, s_same = a[i].s_bits == b[i].s_bits;
        const bool q_same = std::memcmp(a[i].q, b[i].q, 32) == 0;
        g_qagree.identical += d_same && s_same && q_same;
        g_qagree.d_differs += !d_same;
        g_qagree.s_differs += !s_same;
        g_qagree.q_differs += !q_same;
        for (int k = 0; k < 32; ++k) { g_qagree.max_dq = std::max(g_qagree.max_dq, std::abs(a[i].q[k] - b[i].q[k])); }
        double asum = 0.0;
        for (int k = 0; k < 32; ++k) { asum += std::fabs(x[i * 32 + k]); }
        within = within && std::abs(static_cast<int>(a[i].d_bits) - static_cast<int>(b[i].d_bits)) <= 1 &&
                 std::fabs(a[i].s - b[i].s) <= asum * 1.0e-3 + 1e-6;
        for (int k = 0; k < 32; ++k) { within = within && std::abs(a[i].q[k] - b[i].q[k]) <= 1; }
    }
    check(within, tag + ": the two Q8_1 quantizers agree to 1 code / 1 fp16 ulp");
}

struct Launch {
    bool native;
};

long g_plain_wrong[64] = {};

void run_one(const Fmt& f, const Launch& l, int n_in, int n_out, int ncols, std::uint64_t seed, cudaStream_t stream,
             double* worst_rel, const std::function<void(bool)>& set_mma = nullptr) {
    const bool mma_arm = static_cast<bool>(set_mma);
    Rng r(seed);
    const auto w_host = make_weights(f, n_in, n_out, r);
    std::vector<float> x_host(static_cast<std::size_t>(ncols) * n_in);
    for (int c = 0; c < ncols; ++c) {
        for (int k = 0; k < n_in; ++k) {
            float v = r.normal();
            if ((r.next() & 63) == 0) { v *= 6.0f; }
            x_host[static_cast<std::size_t>(c) * n_in + k] = v;
        }
    }
    Dev<std::uint8_t> w(w_host.size());
    w.put(w_host.data());
    Dev<float> x(x_host.size());
    x.put(x_host.data());
    const std::size_t q8_bytes = bk::native_q8_1_bytes(n_in, ncols);
    check(q8_bytes == static_cast<std::size_t>(ncols) * (n_in / 32) * 36, "native_q8_1_bytes is 36 B per 32 elements");
    Dev<std::uint8_t> q8(q8_bytes), q8b(q8_bytes);
    bk::native_quantize_q8_1(x.p, q8.p, n_in, ncols, stream);
    bk::quantize_q8_1_rows(x.p, ncols, n_in, q8b.p, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<std::uint8_t> q8_h(q8_bytes), q8b_h(q8_bytes);
    q8.get(q8_h.data());
    q8b.get(q8b_h.data());
    const auto xq  = parse_q81(q8_h, static_cast<std::size_t>(ncols) * (n_in / 32));
    const auto xqb = parse_q81(q8b_h, static_cast<std::size_t>(ncols) * (n_in / 32));
    {
        std::string why;
        const bool ok_native = valid_q81(xq, x_host, &why);
        check(ok_native, std::string(f.name) + ": native_quantize_q8_1 output is a valid Q8_1: " + why);
        why.clear();
        const bool ok_rows = valid_q81(xqb, x_host, &why);
        check(ok_rows, std::string(f.name) + ": quantize_q8_1_rows output is a valid Q8_1: " + why);
        compare_quantizers(xq, xqb, x_host, f.name);
    }

    Dev<float> y(static_cast<std::size_t>(ncols) * n_out);
    CUDA_OK(cudaMemset(y.p, 0xFF, y.n * sizeof(float)));
    if (l.native) {
        bk::native_mmvq(f.type, w.p, q8.p, y.p, n_in, n_out, ncols, stream);
    } else {
        bk::iq_mmvq(f.type, w.p, q8.p, y.p, n_in, n_out, ncols, stream);
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaGetLastError());
    std::vector<float> y_h(y.n);
    y.get(y_h.data());

    const std::size_t row = gr::bytes_for_elements(f.type, n_in);
    bool first_failure_reported = false;
    for (int c = 0; c < ncols; ++c) {
        for (int rr = 0; rr < n_out; ++rr) {
            const Model m     = model_row(f, &w_host[rr * row], &xq[static_cast<std::size_t>(c) * (n_in / 32)], n_in);
            const double got  = y_h[static_cast<std::size_t>(c) * n_out + rr];
            const double err  = std::fabs(got - m.contract);
            const double rel  = m.abs > 0 ? err / m.abs : err;
            if (rel > *worst_rel) { *worst_rel = rel; }
            const double perr = std::fabs(got - m.plain);
            if (perr > 3e-6 * m.abs + 1e-30) { ++g_plain_wrong[f.type]; }
            std::string bad;
            if (!m.integral) { bad = "integer view of the weight block is not integral (oracle assumption broken)"; }
            else if (!(err <= 3e-6 * m.abs + 1e-30)) { bad = "kernel disagrees with the CONTRACT model"; }
            else if (!(perr <= 3e-6 * m.abs + m.trunc_bound + 1e-30)) { bad = "kernel is outside the PLAIN model + truncation bound"; }
            if (!bad.empty() && !first_failure_reported) {
                first_failure_reported = true;
                check(false, std::string(f.name) + (l.native ? " native" : " iq") + " n_in=" + std::to_string(n_in) + " n_out=" +
                                 std::to_string(n_out) + " ncols=" + std::to_string(ncols) + " row " + std::to_string(rr) + " col " +
                                 std::to_string(c) + ": " + bad + ": got " + std::to_string(got) + " contract " +
                                 std::to_string(m.contract) + " plain " + std::to_string(m.plain));
            }
        }
    }
    if (!first_failure_reported) { check(true, "oracle"); }

    if (mma_arm) {
        set_mma(false);
        Dev<float> y_off(y.n);
        CUDA_OK(cudaMemset(y_off.p, 0xFF, y_off.n * sizeof(float)));
        if (l.native) { bk::native_mmvq(f.type, w.p, q8.p, y_off.p, n_in, n_out, ncols, stream); }
        else { bk::iq_mmvq(f.type, w.p, q8.p, y_off.p, n_in, n_out, ncols, stream); }
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<float> off_h(y.n);
        y_off.get(off_h.data());
        set_mma(true);
        check(std::memcmp(off_h.data(), y_h.data(), y.n * sizeof(float)) == 0,
              std::string(f.name) + ": tensor-core arm is bitwise the dp4a arm (n_in=" + std::to_string(n_in) + " ncols=" + std::to_string(ncols) + ")");
    }

    if (ncols > 1 && !mma_arm) {
        Dev<float> y1(static_cast<std::size_t>(n_out));
        for (int c = 0; c < ncols; ++c) {
            const std::uint8_t* qc = q8.p + static_cast<std::size_t>(c) * (n_in / 32) * 36;
            if (l.native) {
                bk::native_mmvq(f.type, w.p, qc, y1.p, n_in, n_out, 1, stream);
            } else {
                bk::iq_mmvq(f.type, w.p, qc, y1.p, n_in, n_out, 1, stream);
            }
            CUDA_OK(cudaStreamSynchronize(stream));
            std::vector<float> one(n_out);
            y1.get(one.data());
            check(std::memcmp(one.data(), &y_h[static_cast<std::size_t>(c) * n_out], n_out * sizeof(float)) == 0,
                  std::string(f.name) + (l.native ? " native" : " iq") + " n_in=" + std::to_string(n_in) + " ncols=" + std::to_string(ncols) +
                      ": column " + std::to_string(c) + " is bitwise the single-column result");
        }
    }
}

void sensitivity_leg(const Fmt& f, cudaStream_t stream) {
    const int n_in = 2 * f.block_elems > 512 ? 512 : 2 * f.block_elems, n_out = 3;
    Rng r(0xC0FFEEull + f.type);
    auto w_host = make_weights(f, n_in, n_out, r);
    std::vector<float> x_host(n_in);
    for (auto& v : x_host) { v = r.normal(); }
    Dev<std::uint8_t> w(w_host.size());
    w.put(w_host.data());
    Dev<float> x(n_in);
    x.put(x_host.data());
    Dev<std::uint8_t> q8(bk::native_q8_1_bytes(n_in, 1));
    bk::native_quantize_q8_1(x.p, q8.p, n_in, 1, stream);
    Dev<float> y(n_out);
    if (bk::native_mmvq_supported(f.type)) { bk::native_mmvq(f.type, w.p, q8.p, y.p, n_in, n_out, 1, stream); }
    else { bk::iq_mmvq(f.type, w.p, q8.p, y.p, n_in, n_out, 1, stream); }
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> y_h(n_out);
    y.get(y_h.data());
    std::vector<std::uint8_t> raw(bk::native_q8_1_bytes(n_in, 1));
    q8.get(raw.data());
    const auto xq = parse_q81(raw, n_in / 32);
    const std::size_t row = gr::bytes_for_elements(f.type, n_in);
    int caught = 0;
    for (int bit = 0; bit < 8; ++bit) {
        auto flipped = w_host;
        const std::size_t off = 1 * row + 8 + 5;
        flipped[off] ^= static_cast<std::uint8_t>(1u << bit);
        const Model m = model_row(f, &flipped[row], xq.data(), n_in);
        if (std::fabs(y_h[1] - m.contract) > 3e-6 * m.abs) { ++caught; }
    }
    check(caught >= 6, std::string(f.name) + ": the oracle rejects a single flipped code bit (" + std::to_string(caught) + "/8 bit positions)");

    if (f.code_from >= 0) {
        int rejected = 0;
        for (int rr = 0; rr < n_out; ++rr) {
            const Model m = model_row(f, &w_host[rr * row], xq.data(), n_in);
            const double wrong = model_with_s_for_min(f, &w_host[rr * row], xq.data(), n_in);
            if (std::fabs(y_h[rr] - wrong) > 3e-6 * m.abs) { ++rejected; }
        }
        check(rejected >= 2, std::string(f.name) + ": the K-quant model that uses the Q8_1 `s` field for the minimum is rejected (" +
                                 std::to_string(rejected) + "/" + std::to_string(n_out) + " rows)");
    }
}

}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_OK(cudaSetDevice(0));
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    for (const Fmt& f : kFmts) {
        const bool nat = bk::native_mmvq_supported(f.type), iq = bk::iq_supported(f.type);
        check(nat || iq, std::string(f.name) + ": at least one launcher supports the type");
        for (int n_in : {f.block_elems, 10 * f.block_elems}) {
            const std::size_t mine = gr::bytes_for_elements(f.type, n_in);
            if (nat) { check(bk::native_mmvq_weight_bytes(f.type, n_in, 1) == mine, std::string(f.name) + ": native_mmvq_weight_bytes == ggml_quant_ref"); }
            if (iq) { check(bk::iq_row_bytes(f.type, n_in) == mine, std::string(f.name) + ": iq_row_bytes == ggml_quant_ref"); }
        }
        const std::vector<int> n_ins = f.block_elems == 256 ? std::vector<int>{256, 2560, 5120}
                                                            : std::vector<int>{f.block_elems, 640, 2560};
        double worst = 0.0;
        int combos = 0;
        g_plain_wrong[f.type] = 0;
        for (int n_in : n_ins) {
            for (int n_out : {1, 37, 640}) {
                for (int ncols : {1, 2, 3, 5, 8}) {
                    if (nat) { run_one(f, Launch{true}, n_in, n_out, ncols, 1000u + combos, stream, &worst); }
                    if (iq) { run_one(f, Launch{false}, n_in, n_out, ncols, 2000u + combos, stream, &worst); }
                    ++combos;
                }
            }
        }
        sensitivity_leg(f, stream);
        if (f.contract != Contract::Plain) {
            check(g_plain_wrong[f.type] > 0, std::string(f.name) + ": the exact-math model is visibly wrong somewhere (" +
                                                 std::to_string(g_plain_wrong[f.type]) + " rows): the integer truncation is real");
        } else {
            check(g_plain_wrong[f.type] == 0, std::string(f.name) + ": exact formats never leave the exact-math model");
        }
        std::printf("  %-8s native=%d iq=%d  %2d shape/column combos  worst |err|/sum|terms| = %.2e  (exact-model misses: %ld)\n", f.name, nat, iq,
                    combos, worst, g_plain_wrong[f.type]);
    }

    {
        const Fmt* iq3s  = &kFmts[8];
        const Fmt* iq4xs = &kFmts[5];
        if (bk::iq_mmvq_mma_available()) {
            const long before = bk::iq_mmvq_mma_launches();
            const auto sw = [](bool on) { bk::iq_set_mmvq_mma(on); };
            bk::iq_set_mmvq_mma(true);
            double w = 0.0;
            run_one(*iq3s, Launch{false}, 2560, 640, 4, 77, stream, &w, sw);
            run_one(*iq3s, Launch{false}, 5120, 37, 8, 78, stream, &w, sw);
            bk::iq_set_mmvq_mma(false);
            check(bk::iq_mmvq_mma_launches() > before, "IQ3_S tensor-core arm actually ran");
        } else { std::printf("  (no int8-MMA IQ3_S arm on this device)\n"); }
        if (bk::native_mmvq_mma_available()) {
            const long before = bk::native_mmvq_mma_launches();
            const auto sw = [](bool on) { bk::native_mmvq_set_mma(on); };
            bk::native_mmvq_set_mma(true);
            double w = 0.0;
            run_one(*iq4xs, Launch{true}, 2560, 640, 4, 79, stream, &w, sw);
            bk::native_mmvq_set_mma(false);
            check(bk::native_mmvq_mma_launches() > before, "IQ4_XS tensor-core arm actually ran");
        } else { std::printf("  (no int8-MMA IQ4_XS arm on this device)\n"); }
    }

    std::printf("  Q8_1 quantizers (native_quantize_q8_1 vs quantize_q8_1_rows): %ld blocks, %ld byte-identical, d differs in %ld, s in %ld, codes in %ld "
                "(max |dcode| = %d)\n",
                g_qagree.blocks, g_qagree.identical, g_qagree.d_differs, g_qagree.s_differs, g_qagree.q_differs, g_qagree.max_dq);

    cudaStreamDestroy(stream);
    std::printf("%s ggml_mmvq: %ld checks, %d failures\n", g_failures == 0 ? "OK" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
