#include "backend/hip/gdn_replay.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace starlight {
std::uint32_t LinearAttentionStatePool::layer_count() const noexcept { std::abort(); }
GdnReplayRecordLayer GdnReplayRecords::layer(std::int32_t, std::int32_t) const { std::abort(); }
}

using namespace cell;
namespace ops = starlight::ops;

namespace {

constexpr int kQK = 16;
constexpr int kVH = 48;
constexpr int kSD = 128;
constexpr int kSlots = 8;
constexpr std::size_t kStateElems = std::size_t(kSD) * kSD * kVH;

struct Dev {
    std::uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr, *krec = nullptr, *vrec = nullptr;
    float *g = nullptr, *beta = nullptr, *grec = nullptr;
    std::int32_t *valid = nullptr, *slots = nullptr;
    std::size_t qk_n = 0, v_n = 0, gb_n = 0;
};

enum class Mode { Normal, ZeroNorm, Overflow, Underflow, PosGate, Mixed };

struct Case {
    int width, batch;
    Mode mode;
    bool null_valid;
    std::uint64_t seed;
};

struct Inputs {
    std::vector<std::uint16_t> q, k, v;
    std::vector<float> g, beta;
    std::vector<std::int32_t> valid, slots;
};

float gen_qk(Rng& r, Mode m, int token, int head) {
    switch (m) {
        case Mode::Normal:    return r.pm1() * 2.0f;
        case Mode::ZeroNorm:  return ((token + head) % 3 == 0) ? 0.0f : r.pm1() * 2.0f;
        case Mode::Overflow:  return ((token + head) % 2 == 0) ? r.pm1() * 1.0e19f : r.pm1() * 2.0f;
        case Mode::Underflow: return ((token + head) % 2 == 0) ? r.pm1() * 1.0e-20f : r.pm1() * 2.0f;
        case Mode::PosGate:   return r.pm1() * 3.0f;
        case Mode::Mixed:     return (r.next() & 7) == 0 ? 0.0f : r.pm1() * (1.0f + 3.0f * r.uni());
    }
    return 0.0f;
}

Inputs make_inputs(const Case& c) {
    Rng r(c.seed);
    const int W = c.width, B = c.batch;
    Inputs in;
    in.q.resize(std::size_t(kSD) * kQK * W * B);
    in.k.resize(in.q.size());
    in.v.resize(std::size_t(kSD) * kVH * W * B);
    in.g.resize(std::size_t(kVH) * W * B);
    in.beta.resize(in.g.size());
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < W; ++t) {
            for (int h = 0; h < kQK; ++h) {
                for (int d = 0; d < kSD; ++d) {
                    const std::size_t i = d + std::size_t(kSD) * (h + std::size_t(kQK) * (t + std::size_t(W) * b));
                    in.q[i] = f32_to_bf16(gen_qk(r, c.mode, t, h));
                    in.k[i] = f32_to_bf16(gen_qk(r, c.mode, t + 1, h));
                }
            }
            for (int h = 0; h < kVH; ++h) {
                for (int d = 0; d < kSD; ++d) {
                    const std::size_t i = d + std::size_t(kSD) * (h + std::size_t(kVH) * (t + std::size_t(W) * b));
                    in.v[i] = f32_to_bf16(r.pm1() * (c.mode == Mode::Mixed ? 3.0f : 1.0f));
                }
                const std::size_t gi = h + std::size_t(kVH) * (t + std::size_t(W) * b);
                in.g[gi] = c.mode == Mode::PosGate ? 2.0f * r.uni() - 0.5f : -3.0f * r.uni();
                in.beta[gi] = r.uni();
            }
        }
    }
    in.valid.resize(B);
    in.slots.resize(B);
    const int patterns[7] = {W, W - 1, 1, 0, W / 2, W + 5, -1};
    for (int b = 0; b < B; ++b) {
        in.valid[b] = patterns[(b + int(c.seed % 7)) % 7];
        in.slots[b] = static_cast<std::int32_t>((b * 3 + 1 + int(c.seed % 5)) % kSlots);
    }
    return in;
}

struct Outputs {
    std::vector<std::uint16_t> out, krec, vrec;
    std::vector<float> grec;
};

Dev alloc_dev(const Case& c) {
    Dev d;
    const int W = c.width, B = c.batch;
    d.qk_n = std::size_t(kSD) * kQK * W * B;
    d.v_n = std::size_t(kSD) * kVH * W * B;
    d.gb_n = std::size_t(kVH) * W * B;
    CELL_HIP(hipMalloc(&d.q, d.qk_n * 2));
    CELL_HIP(hipMalloc(&d.k, d.qk_n * 2));
    CELL_HIP(hipMalloc(&d.v, d.v_n * 2));
    CELL_HIP(hipMalloc(&d.out, d.v_n * 2));
    CELL_HIP(hipMalloc(&d.krec, d.qk_n * 2));
    CELL_HIP(hipMalloc(&d.vrec, d.v_n * 2));
    CELL_HIP(hipMalloc(&d.g, d.gb_n * 4));
    CELL_HIP(hipMalloc(&d.beta, d.gb_n * 4));
    CELL_HIP(hipMalloc(&d.grec, d.gb_n * 2 * 4));
    CELL_HIP(hipMalloc(&d.valid, B * 4));
    CELL_HIP(hipMalloc(&d.slots, B * 4));
    return d;
}
void free_dev(Dev& d) {
    for (void* p : {(void*)d.q, (void*)d.k, (void*)d.v, (void*)d.out, (void*)d.krec, (void*)d.vrec, (void*)d.g,
                    (void*)d.beta, (void*)d.grec, (void*)d.valid, (void*)d.slots}) {
        dfree(p);
    }
}
void upload(Dev& d, const Inputs& in) {
    CELL_HIP(hipMemcpy(d.q, in.q.data(), in.q.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.valid, in.valid.data(), in.valid.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.slots, in.slots.data(), in.slots.size() * 4, hipMemcpyHostToDevice));
}

template <typename Kernel>
void launch(Kernel kernel, Dev& d, const float* states, int width, int batch, bool null_valid, float scale) {
    hipLaunchKernelGGL(kernel, dim3(kVH, batch), dim3(kSD), 0, 0, d.q, d.k, d.v, d.g, d.beta, scale, states,
                       null_valid ? static_cast<const std::int32_t*>(nullptr) : d.valid, d.slots, d.krec,
                       d.vrec, d.grec, d.out, width, batch);
}

template <typename Kernel>
Outputs run(Kernel kernel, Dev& d, const float* states, const Case& c, float scale) {
    CELL_HIP(hipMemset(d.out, 0xA5, d.v_n * 2));
    CELL_HIP(hipMemset(d.krec, 0xA5, d.qk_n * 2));
    CELL_HIP(hipMemset(d.vrec, 0xA5, d.v_n * 2));
    CELL_HIP(hipMemset(d.grec, 0xA5, d.gb_n * 2 * 4));
    launch(kernel, d, states, c.width, c.batch, c.null_valid, scale);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    Outputs o;
    o.out = dev_download(d.out, d.v_n);
    o.krec = dev_download(d.krec, d.qk_n);
    o.vrec = dev_download(d.vrec, d.v_n);
    o.grec = dev_download(d.grec, d.gb_n * 2);
    return o;
}

std::size_t total_diff(const Outputs& a, const Outputs& b) {
    return diff_count(a.out, b.out) + diff_count(a.krec, b.krec) + diff_count(a.vrec, b.vrec) +
           diff_count(a.grec, b.grec);
}

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Normal: return "normal";
        case Mode::ZeroNorm: return "zero-norm";
        case Mode::Overflow: return "overflow";
        case Mode::Underflow: return "underflow";
        case Mode::PosGate: return "pos-gate";
        case Mode::Mixed: return "mixed";
    }
    return "?";
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}

int main() {
    const float scale = 1.0f / std::sqrt(128.0f);
    Rng sr(0x4b313300ull);
    std::vector<float> state0(kStateElems * kSlots);
    for (auto& s : state0) { s = sr.pm1() * 0.3f; }
    for (std::size_t i = 0; i < kStateElems; ++i) {
        state0[2 * kStateElems + i] *= (i % 7 == 0) ? 40.0f : 1.0f;
        state0[5 * kStateElems + i] *= (i % 5 == 0) ? 1.0e-8f : 1.0f;
    }
    float* d_states = nullptr;
    CELL_HIP(hipMalloc(&d_states, state0.size() * 4));
    CELL_HIP(hipMemcpy(d_states, state0.data(), state0.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> state1 = state0;
    for (auto& s : state1) {
        std::uint32_t b;
        std::memcpy(&b, &s, 4);
        b += 1;
        std::memcpy(&s, &b, 4);
    }
    float* d_states1 = nullptr;
    CELL_HIP(hipMalloc(&d_states1, state1.size() * 4));
    CELL_HIP(hipMemcpy(d_states1, state1.data(), state1.size() * 4, hipMemcpyHostToDevice));

    std::vector<Case> cases;
    for (int W : {2, 3, 4, 5, 7, 8, 9, 12, 15, 16}) {
        for (int B : {1, 2, 3, 8}) {
            for (Mode m : {Mode::Normal, Mode::ZeroNorm, Mode::Overflow, Mode::Underflow, Mode::PosGate,
                           Mode::Mixed}) {
                if ((W + B + int(m)) % 3 != 0) { continue; }
                cases.push_back({W, B, m, ((W + B) % 4 == 0), 0x13000ull + cases.size()});
            }
        }
    }
    {
        Rng pr(0x4b3133aaull);
        for (int i = 0; i < 1100; ++i) {
            const int W = 2 + int(pr.next() % 15);
            const int B = 1 + int(pr.next() % 8);
            const Mode m = (i % 2 == 0) ? Mode::Normal : Mode::Mixed;
            cases.push_back({W, B, m, (pr.next() % 6) == 0, 0x20000ull + i});
        }
    }

    std::size_t bad_cases = 0, outputs_total = 0, witness_flips = 0, witness_cases = 0;
    std::size_t first_bad = 0;
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        const Inputs in = make_inputs(c);
        Dev d = alloc_dev(c);
        upload(d, in);
        const Outputs A = run(ops::gdn_replay_record_kernel, d, d_states, c, scale);
        const Outputs F = run(ops::gdn_replay_record_fused_kernel, d, d_states, c, scale);
        const std::size_t diff = total_diff(A, F);
        outputs_total += A.out.size();
        if (diff != 0) {
            if (bad_cases == 0) { first_bad = ci; }
            ++bad_cases;
            std::printf("  MISMATCH case %zu W=%d B=%d mode=%s null_valid=%d: out %zu krec %zu vrec %zu grec %zu\n", ci,
                        c.width, c.batch, mode_name(c.mode), c.null_valid ? 1 : 0, diff_count(A.out, F.out),
                        diff_count(A.krec, F.krec), diff_count(A.vrec, F.vrec), diff_count(A.grec, F.grec));
        }
        if (ci % 4 == 0 && c.mode != Mode::Overflow) {
            const Outputs P = run(ops::gdn_replay_record_kernel, d, d_states1, c, scale);
            witness_flips += diff_count(A.out, P.out);
            ++witness_cases;
        }
        free_dev(d);
    }
    char msg[200];
    std::snprintf(msg, sizeof msg, "fused record kernel bit-identical to scalar over %zu cases (%zu bf16 outputs, %zu mismatching cases)",
                  cases.size(), outputs_total, bad_cases);
    check(bad_cases == 0, msg);
    if (bad_cases != 0) { std::printf("  first mismatching case index %zu\n", first_bad); }
    std::snprintf(msg, sizeof msg,
                  "WITNESS: state +1ulp everywhere flips %zu output bits over %zu sampled cases (comparator resolves 1-ulp state error)",
                  witness_flips, witness_cases);
    check(witness_flips >= 1, msg);

    {
        const Case c{8, 2, Mode::Normal, false, 0x777ull};
        const Inputs in = make_inputs(c);
        Dev d = alloc_dev(c);
        upload(d, in);
        const Outputs A = run(ops::gdn_replay_record_kernel, d, d_states, c, scale);
        const Outputs F2 = run(ops::gdn_replay_record_fused_kernel, d, d_states, c, scale * 1.0000001f);
        check(diff_count(A.out, F2.out) > 0, "WITNESS: fused kernel with scale*(1+1e-7) differs from scalar (compare is live)");
        free_dev(d);
    }
    {
        const Case c{8, 2, Mode::Normal, true, 0x778ull};
        const Inputs in = make_inputs(c);
        Dev d = alloc_dev(c);
        upload(d, in);
        const Outputs A = run(ops::gdn_replay_record_kernel, d, d_states, c, scale);
        std::size_t nz = 0;
        for (auto h : A.out) { nz += (h != 0 && h != 0xA5A5) ? 1 : 0; }
        check(nz > A.out.size() / 2, "cell not vacuous: >50% of scalar outputs are non-zero data");
        free_dev(d);
    }

    for (int W : {4, 8}) {
        const Case c{W, 1, Mode::Normal, true, 0x990ull + W};
        const Inputs in = make_inputs(c);
        Dev d = alloc_dev(c);
        upload(d, in);
        constexpr int kBufs = 24;
        std::vector<float*> bufs(kBufs);
        for (auto& b : bufs) {
            CELL_HIP(hipMalloc(&b, kStateElems * 4));
            CELL_HIP(hipMemcpy(b, state0.data(), kStateElems * 4, hipMemcpyHostToDevice));
        }
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0));
        CELL_HIP(hipEventCreate(&e1));
        std::vector<std::int32_t> zero_slot(1, 0);
        CELL_HIP(hipMemcpy(d.slots, zero_slot.data(), 4, hipMemcpyHostToDevice));
        auto time_it = [&](auto kernel, bool cold) {
            const int iters = 192;
            CELL_HIP(hipDeviceSynchronize());
            CELL_HIP(hipEventRecord(e0, 0));
            for (int i = 0; i < iters; ++i) {
                launch(kernel, d, cold ? bufs[i % kBufs] : bufs[0], W, 1, true, scale);
            }
            CELL_HIP(hipEventRecord(e1, 0));
            CELL_HIP(hipEventSynchronize(e1));
            float ms = 0.0f;
            CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
            return double(ms) * 1000.0 / iters;
        };
        std::vector<double> sw, fw, sc, fc;
        (void)time_it(ops::gdn_replay_record_kernel, false);
        (void)time_it(ops::gdn_replay_record_fused_kernel, false);
        for (int rep = 0; rep < 3; ++rep) {
            sw.push_back(time_it(ops::gdn_replay_record_kernel, false));
            fw.push_back(time_it(ops::gdn_replay_record_fused_kernel, false));
            sc.push_back(time_it(ops::gdn_replay_record_kernel, true));
            fc.push_back(time_it(ops::gdn_replay_record_fused_kernel, true));
        }
        std::printf("  K13-TIMING W=%d (us/call, median of 3): scalar warm %.2f fused warm %.2f | scalar cold %.2f fused cold %.2f\n",
                    W, median(sw), median(fw), median(sc), median(fc));
        for (auto b : bufs) { dfree(b); }
        free_dev(d);
    }
    dfree(d_states);
    dfree(d_states1);
    return finish();
}
