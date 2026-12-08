#include "core/arena.h"
#include "core/device.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/q3/q3_swiglu_small_t_mma.cuh"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace dt = starlight::ops::detail;
namespace emb = starlight::ops::detail::q3_mma_embed;
namespace tst = starlight::test;

constexpr int kN            = 17408;
constexpr int kInter        = kN / 2;
constexpr int kK            = 5120;
constexpr int kGroups       = kK / 64;
constexpr std::size_t kCodeRow  = static_cast<std::size_t>(kGroups) * 24;
constexpr std::size_t kScaleRow = static_cast<std::size_t>(kGroups) * 2;

#define CK(expr) tst::cuda_check((expr), #expr)

__device__ __forceinline__ int sext3(std::uint32_t f) { return static_cast<int>((f ^ 4u)) - 4; }

__device__ __forceinline__ std::uint32_t bf16_pair_bits(int lo, int hi) {
    emb::Bf16x2Bits u;
    u.pair = __floats2bfloat162_rn(static_cast<float>(lo), static_cast<float>(hi));
    return u.bits;
}

__global__ void exhaustive_decode_kernel(unsigned long long* bad, std::uint64_t first, std::uint64_t count,
                                         int unsigned_reference) {
    unsigned long long local = 0;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t w = static_cast<std::uint32_t>(first + i);
        const std::uint32_t d[4] = {emb::decode_pair<0>(w), emb::decode_pair<1>(w), emb::decode_pair<2>(w),
                                    emb::decode_pair<3>(w)};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const std::uint32_t flo = (w >> (3 * s)) & 7u;
            const std::uint32_t fhi = (w >> (3 * s + 12)) & 7u;
            const int lo = unsigned_reference ? static_cast<int>(flo) : sext3(flo);
            const int hi = unsigned_reference ? static_cast<int>(fhi) : sext3(fhi);
            local += (d[s] != bf16_pair_bits(lo, hi)) ? 1ull : 0ull;
        }
    }
    if (local != 0) { atomicAdd(bad, local); }
}

unsigned long long run_exhaustive(std::uint64_t first, std::uint64_t count, int unsigned_reference) {
    starlight::DeviceBuffer dbad(sizeof(unsigned long long));
    dbad.fill(0);
    const std::uint64_t chunk = 1ull << 28;
    for (std::uint64_t base = 0; base < count; base += chunk) {
        const std::uint64_t n = std::min(chunk, count - base);
        exhaustive_decode_kernel<<<4096, 256>>>(static_cast<unsigned long long*>(dbad.p), first + base, n,
                                                unsigned_reference);
        CK(cudaGetLastError());
    }
    tst::cuda_synchronize();
    unsigned long long bad = 0;
    dbad.copy_to_host(&bad, sizeof(bad));
    return bad;
}

__global__ void extraction_kernel(const std::uint32_t* w01, unsigned long long* bad, int n) {
    unsigned long long local = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const std::uint32_t w0 = w01[2 * i], w1 = w01[2 * i + 1];
        std::uint8_t b[8];
        for (int j = 0; j < 4; ++j) {
            b[j]     = static_cast<std::uint8_t>(w0 >> (8 * j));
            b[4 + j] = static_cast<std::uint8_t>(w1 >> (8 * j));
        }
        for (int lid = 0; lid < 4; ++lid) {
            const int a = (6 * lid) & 3;
            std::uint32_t sel0, sel1;
            emb::pack_selectors(a, sel0, sel1);
            std::uint32_t p0, p1;
            emb::extract_packs(w0, w1, sel0, sel1, p0, p1);
            const std::uint32_t r0 = b[a] | (static_cast<std::uint32_t>(b[a + 1]) << 8) |
                                     (static_cast<std::uint32_t>(b[a + 2]) << 16);
            const std::uint32_t r1 = b[a + 3] | (static_cast<std::uint32_t>(b[a + 4]) << 8) |
                                     (static_cast<std::uint32_t>(b[a + 5]) << 16);
            local += ((p0 & 0xffffffu) != r0) + ((p1 & 0xffffffu) != r1);
        }
    }
    if (local != 0) { atomicAdd(bad, local); }
}

struct RawEpilogue {
    float* gate;
    float* up;
    int intermediate;
    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 p) const {
        if (col0 < ActiveCols) {
            gate[static_cast<std::int64_t>(col0) * intermediate + row] = p.x;
            up[static_cast<std::int64_t>(col0) * intermediate + row]   = p.z;
        }
        if (col0 + 1 < ActiveCols) {
            gate[static_cast<std::int64_t>(col0 + 1) * intermediate + row] = p.y;
            up[static_cast<std::int64_t>(col0 + 1) * intermediate + row]   = p.w;
        }
    }
};

using R16S1 = dt::Q3SwiGluMmaSchedule<1, 1, 4>;
using R16S2 = dt::Q3SwiGluMmaSchedule<1, 2, 3>;
using R32S1 = dt::Q3SwiGluMmaSchedule<2, 1, 3>;
using R32S2 = dt::Q3SwiGluMmaSchedule<2, 2, 2>;

template <class Sched, int Cols>
void launch_raw(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales, float* gate,
                float* up) {
    const RawEpilogue epi{gate, up, kInter};
    dt::q3_swiglu_small_t_mma_kernel<Sched, Cols, RawEpilogue>
        <<<kInter / Sched::kOutputRows, Sched::kThreads>>>(x, codes, scales, kK, kInter, epi);
    CK(cudaGetLastError());
}

template <class Sched, int Cols>
void launch_raw_wide(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales, float* gate,
                     float* up) {
    if constexpr (Sched::kStages == 1) {
        launch_raw<Sched, Cols>(x, codes, scales, gate, up);
    } else {
        (void)x; (void)codes; (void)scales; (void)gate; (void)up;
        throw std::invalid_argument("three N-tiles need a one-stage schedule");
    }
}

template <class Sched>
void launch_raw_cols(int cols, const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales,
                     float* gate, float* up) {
    switch (cols) {
    case 2: launch_raw<Sched, 2>(x, codes, scales, gate, up); break;
    case 3: launch_raw<Sched, 3>(x, codes, scales, gate, up); break;
    case 4: launch_raw<Sched, 4>(x, codes, scales, gate, up); break;
    case 5: launch_raw<Sched, 5>(x, codes, scales, gate, up); break;
    case 6: launch_raw<Sched, 6>(x, codes, scales, gate, up); break;
    case 7: launch_raw<Sched, 7>(x, codes, scales, gate, up); break;
    case 8: launch_raw<Sched, 8>(x, codes, scales, gate, up); break;
    case 9: launch_raw<Sched, 9>(x, codes, scales, gate, up); break;
    case 12: launch_raw<Sched, 12>(x, codes, scales, gate, up); break;
    case 16: launch_raw<Sched, 16>(x, codes, scales, gate, up); break;
    case 17: launch_raw_wide<Sched, 17>(x, codes, scales, gate, up); break;
    case 24: launch_raw_wide<Sched, 24>(x, codes, scales, gate, up); break;
    default: throw std::invalid_argument("cols");
    }
}

void launch_raw_variant(int sched, int cols, const __nv_bfloat16* x, const std::uint8_t* codes,
                        const std::uint8_t* scales, float* gate, float* up) {
    switch (sched) {
    case 0: launch_raw_cols<R16S1>(cols, x, codes, scales, gate, up); break;
    case 1: launch_raw_cols<R16S2>(cols, x, codes, scales, gate, up); break;
    case 2: launch_raw_cols<R32S1>(cols, x, codes, scales, gate, up); break;
    default: launch_raw_cols<R32S2>(cols, x, codes, scales, gate, up); break;
    }
}
const char* kSchedName[4] = {"r16s1", "r16s2", "r32s1", "r32s2"};
const int kSchedRows[4]   = {16, 16, 32, 32};
const int kSchedStages[4] = {1, 2, 1, 2};

struct WildWeight {
    std::vector<std::uint8_t> host;
    std::size_t scale_off = 0;
    starlight::DeviceBuffer dev;
    Weight weight{};
};

WildWeight make_wild_weight(std::uint32_t seed, int n_rows = kN) {
    WildWeight ww;
    const std::size_t code_bytes = static_cast<std::size_t>(n_rows) * kCodeRow;
    ww.scale_off                 = (code_bytes + 255) / 256 * 256;
    const std::size_t scale_bytes = static_cast<std::size_t>(n_rows) * kScaleRow;
    ww.host.assign(ww.scale_off + scale_bytes, 0);
    std::mt19937 rng(seed);
    for (std::size_t i = 0; i < code_bytes; ++i) { ww.host[i] = static_cast<std::uint8_t>(rng() & 0xffu); }
    for (std::size_t i = 0; i < static_cast<std::size_t>(n_rows) * kGroups; ++i) {
        std::uint16_t s;
        const std::uint32_t pick = rng() % 64u;
        if (pick == 0) {
            s = static_cast<std::uint16_t>((rng() & 1u) << 15);
        } else if (pick == 1) {
            s = static_cast<std::uint16_t>(((rng() & 1u) << 15) | (1u + rng() % 1023u));
        } else {
            const std::uint32_t e = 1u + rng() % 17u;
            s = static_cast<std::uint16_t>(((rng() & 1u) << 15) | (e << 10) | (rng() & 0x3ffu));
        }
        std::memcpy(ww.host.data() + ww.scale_off + i * 2, &s, 2);
    }
    ww.dev = starlight::DeviceBuffer(ww.host.size());
    ww.dev.copy_from_host(ww.host.data(), ww.host.size());
    Weight& w          = ww.weight;
    w.qtype            = QType::Q3G64_F16S;
    w.layout           = QuantLayout::RowSplit;
    w.scale_dtype      = DType::FP16;
    w.payload          = ww.dev.p;
    w.payload_bytes    = ww.host.size();
    w.high_plane_bytes = 0;
    w.qdata            = ww.dev.p;
    w.qhigh            = nullptr;
    w.scales           = static_cast<std::uint8_t*>(ww.dev.p) + ww.scale_off;
    w.group_size       = 64;
    w.group            = 64;
    w.ndim             = 2;
    w.shape[0]         = n_rows;
    w.shape[1]         = kK;
    w.shape[2]         = 1;
    w.shape[3]         = 1;
    w.padded_shape[0]  = n_rows;
    w.padded_shape[1]  = kK;
    w.padded_shape[2]  = 1;
    w.padded_shape[3]  = 1;
    w.n                = n_rows;
    w.k                = kK;
    return ww;
}

inline float host_weight(const WildWeight& ww, int row, int col) {
    const int g    = col >> 6;
    const int lane = col & 63;
    const std::size_t gi = static_cast<std::size_t>(row) * kGroups + g;
    std::uint16_t sh;
    std::memcpy(&sh, ww.host.data() + ww.scale_off + gi * 2, 2);
    const float scale = __half2float(__ushort_as_half(sh));
    return dt::q3_decode_one(ww.host.data() + gi * 24, lane, scale);
}

int bf16_ulp_distance(std::uint16_t a, std::uint16_t b) {
    const auto key = [](std::uint16_t v) -> int {
        return (v & 0x8000u) ? -static_cast<int>(v & 0x7fffu) : static_cast<int>(v & 0x7fffu);
    };
    return std::abs(key(a) - key(b));
}

int fail_count = 0;
void report(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) { ++fail_count; }
}

}

int main() {
    if (tst::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        tst::cuda_check(cudaSetDevice(0), "cudaSetDevice");

        {
            const unsigned long long bad = run_exhaustive(0, 1ull << 32, 0);
            report(bad == 0, "part1 decode_pair<0..3> == sign-extended field pair on all 2^32 words (mismatches " +
                                 std::to_string(bad) + ")");
            const unsigned long long red = run_exhaustive(0, 1ull << 20, 1);
            report(red > 0, "part1 falsifier: unsigned-field reference is REJECTED (mismatches " + std::to_string(red) + ")");
        }

        {
            const int n = 1 << 22;
            std::vector<std::uint32_t> h(2 * static_cast<std::size_t>(n));
            std::mt19937 rng(20261010);
            for (auto& v : h) { v = rng(); }
            for (int i = 0; i < 1024; ++i) {
                const std::uint32_t base = (i * 37u) & 0xffu;
                std::uint8_t b[8];
                for (int j = 0; j < 8; ++j) { b[j] = static_cast<std::uint8_t>(base + 0x11 * (j + 1) + i); }
                std::memcpy(&h[2 * static_cast<std::size_t>(i)], b, 8);
            }
            starlight::DeviceBuffer dw(h.size() * 4), dbad(sizeof(unsigned long long));
            dw.copy_from_host(h.data(), h.size() * 4);
            dbad.fill(0);
            extraction_kernel<<<2048, 256>>>(static_cast<const std::uint32_t*>(dw.p),
                                             static_cast<unsigned long long*>(dbad.p), n);
            CK(cudaGetLastError());
            tst::cuda_synchronize();
            unsigned long long bad = 0;
            dbad.copy_to_host(&bad, sizeof(bad));
            report(bad == 0, "part2 pack extraction (4 lanes x 4M windows) equals the reference bytes (mismatches " +
                                 std::to_string(bad) + ")");
        }

        WildWeight ww = make_wild_weight(1234567u);
        {
            constexpr int kMaxCols = 24;
            const std::size_t gate_elems = static_cast<std::size_t>(kMaxCols) * kInter;
            starlight::DeviceBuffer dx(static_cast<std::size_t>(kK) * kMaxCols * 2);
            starlight::DeviceBuffer dgate(gate_elems * 4), dup(gate_elems * 4);
            std::vector<float> hg(gate_elems), hu(gate_elems);
            const std::uint16_t one = tst::f32_to_bf16(1.0f);
            for (int sched = 0; sched < 4; ++sched) {
                for (const int cols : {24, 17, 16, 12, 9, 8, 5, 2}) {
                    if (cols > 16 && (kSchedStages[sched] == 2)) { continue; }
                    const bool full_sweep = (cols == 8) || (cols == 16 && sched == 2) || (cols == 24 && sched == 2);
                    const int stride = 8;
                    const int launches = full_sweep ? ((cols == 8) ? kK / 8 : kK / 8 - (cols / 8 - 1))
                                                    : 48;
                    long long wrong = 0, observed = 0;
                    for (int li = 0; li < launches; ++li) {
                        const int c0 = full_sweep ? li * stride : (li * (kK - cols)) / (launches - 1);
                        std::vector<std::uint16_t> hx(static_cast<std::size_t>(kK) * kMaxCols, 0);
                        for (int t = 0; t < cols; ++t) { hx[static_cast<std::size_t>(t) * kK + c0 + t] = one; }
                        dx.copy_from_host(hx.data(), hx.size() * 2);
                        dgate.fill(0xff);
                        dup.fill(0xff);
                        launch_raw_variant(sched, cols, static_cast<const __nv_bfloat16*>(dx.p),
                                           static_cast<const std::uint8_t*>(ww.dev.p),
                                           static_cast<const std::uint8_t*>(ww.weight.scales),
                                           static_cast<float*>(dgate.p), static_cast<float*>(dup.p));
                        tst::cuda_synchronize();
                        dgate.copy_to_host(hg.data(), static_cast<std::size_t>(cols) * kInter * 4);
                        dup.copy_to_host(hu.data(), static_cast<std::size_t>(cols) * kInter * 4);
                        for (int t = 0; t < cols; ++t) {
                            for (int r = 0; r < kInter; ++r) {
                                const float wg = host_weight(ww, r, c0 + t);
                                const float wu = host_weight(ww, r + kInter, c0 + t);
                                const float gg = hg[static_cast<std::size_t>(t) * kInter + r];
                                const float uu = hu[static_cast<std::size_t>(t) * kInter + r];
                                wrong += (gg != wg) + (uu != wu);
                                observed += 2;
                            }
                        }
                    }
                    report(wrong == 0, std::string("part3 one-hot ") + kSchedName[sched] + " T=" + std::to_string(cols) +
                                           ": " + std::to_string(observed) + " weight observations, mismatches " +
                                           std::to_string(wrong));
                }
            }
        }

        {
            constexpr int kT = 16;
            std::mt19937 rng(777);
            std::normal_distribution<float> dist(0.f, 1.f);
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(kK) * kT);
            std::vector<float> xf(hx.size());
            for (std::size_t i = 0; i < hx.size(); ++i) {
                hx[i] = tst::f32_to_bf16(dist(rng));
                xf[i] = tst::bf16_to_f32(hx[i]);
            }
            starlight::DeviceBuffer dx(hx.size() * 2);
            dx.copy_from_host(hx.data(), hx.size() * 2);

            std::vector<double> gate(static_cast<std::size_t>(kInter) * kT), up(gate.size());
            std::vector<float> wrow(kK);
            for (int r = 0; r < kInter; ++r) {
                for (int half = 0; half < 2; ++half) {
                    const int row = r + half * kInter;
                    for (int c = 0; c < kK; ++c) { wrow[c] = host_weight(ww, row, c); }
                    for (int t = 0; t < kT; ++t) {
                        double s = 0.0;
                        const float* xc = &xf[static_cast<std::size_t>(t) * kK];
                        for (int c = 0; c < kK; ++c) { s += static_cast<double>(wrow[c]) * xc[c]; }
                        (half == 0 ? gate : up)[static_cast<std::size_t>(t) * kInter + r] = s;
                    }
                }
            }
            std::vector<double> want(gate.size());
            double sumsq = 0;
            for (std::size_t i = 0; i < want.size(); ++i) {
                want[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
                sumsq += want[i] * want[i];
            }
            const double rms = std::sqrt(sumsq / want.size());

            starlight::DeviceBuffer dout(static_cast<std::size_t>(kInter) * kT * 2);
            std::vector<std::uint16_t> legacy(static_cast<std::size_t>(kInter) * kT);
            std::vector<std::vector<std::uint16_t>> legacy_t(kT + 1), new_t(kT + 1);
            for (int t = 2; t <= kT; ++t) {
                Tensor x(dx.p, DType::BF16, {kK, t});
                Tensor out(dout.p, DType::BF16, {kInter, t});
                dout.fill(0xff);
                dt::q3_linear_swiglu_small_t_legacy_launch(x, ww.weight, out, nullptr);
                tst::cuda_synchronize();
                legacy_t[t].resize(static_cast<std::size_t>(kInter) * t);
                dout.copy_to_host(legacy_t[t].data(), legacy_t[t].size() * 2);
            }
            for (int sched = 0; sched < 4; ++sched) {
                std::vector<std::uint16_t> full8;
                bool invariant = true;
                for (int t = 2; t <= kT; ++t) {
                    Tensor x(dx.p, DType::BF16, {kK, t});
                    Tensor out(dout.p, DType::BF16, {kInter, t});
                    dout.fill(0xff);
                    dt::launch_q3_swiglu_small_t_mma_variant(x, ww.weight, out, nullptr, kSchedRows[sched],
                                                             kSchedStages[sched]);
                    tst::cuda_synchronize();
                    std::vector<std::uint16_t> got(static_cast<std::size_t>(kInter) * t);
                    dout.copy_to_host(got.data(), got.size() * 2);
                    if (t == kT) { full8 = got; }
                    new_t[t] = got;

                    long long oracle_bad = 0, differ = 0, over_ulp = 0;
                    for (int c = 0; c < t; ++c) {
                        for (int r = 0; r < kInter; ++r) {
                            const std::size_t i = static_cast<std::size_t>(c) * kInter + r;
                            const double g = tst::bf16_to_f32(got[i]);
                            if (std::fabs(g - want[i]) > std::fabs(want[i]) * (1.0 / 128.0) + 1e-5 * rms) {
                                ++oracle_bad;
                            }
                            const int ud = bf16_ulp_distance(got[i], legacy_t[t][i]);
                            differ += (ud != 0);
                            over_ulp += (ud > 1);
                        }
                    }
                    const double frac = static_cast<double>(differ) / (static_cast<double>(kInter) * t);
                    report(oracle_bad == 0 && over_ulp == 0 && frac < 0.01,
                           std::string("part4 ") + kSchedName[sched] + " T=" + std::to_string(t) +
                               ": oracle-bad " + std::to_string(oracle_bad) + ", >1ulp vs legacy " +
                               std::to_string(over_ulp) + ", differing vs legacy " + std::to_string(100.0 * frac) + "%");
                }
                for (int t = 2; t < kT; ++t) {
                    for (int c = 0; c < t && invariant; ++c) {
                        for (int r = 0; r < kInter; ++r) {
                            if (new_t[t][static_cast<std::size_t>(c) * kInter + r] !=
                                full8[static_cast<std::size_t>(c) * kInter + r]) {
                                invariant = false;
                                break;
                            }
                        }
                    }
                }
                report(invariant, std::string("part4 ") + kSchedName[sched] + " column invariance (T=2..15 prefix == T=16, across the T=8/9 tile boundary)");
            }

            for (const int tp : {8, 12, 16}) {
                Tensor x(dx.p, DType::BF16, {kK, tp});
                Tensor out(dout.p, DType::BF16, {kInter, tp});
                dout.fill(0xff);
                dt::q3_linear_swiglu_small_t_launch(x, ww.weight, out, nullptr);
                tst::cuda_synchronize();
                std::vector<std::uint16_t> pub(static_cast<std::size_t>(kInter) * tp);
                dout.copy_to_host(pub.data(), pub.size() * 2);
                const bool on = dt::q3_swiglu_small_t_mma_switch_on() && tp <= starlight::ops::small_t_mma_max_t();
                const auto v  = dt::q3_swiglu_small_t_mma_serve_variant(kInter, tp);
                bool same     = true;
                if (on) {
                    dout.fill(0xff);
                    dt::launch_q3_swiglu_small_t_mma_variant(x, ww.weight, out, nullptr, v.rows, v.stages);
                    tst::cuda_synchronize();
                    std::vector<std::uint16_t> direct(pub.size());
                    dout.copy_to_host(direct.data(), direct.size() * 2);
                    same = (pub == direct);
                } else {
                    same = (pub == legacy_t[tp]);
                }
                report(same, std::string("part4 public launcher T=") + std::to_string(tp) + " routes to the " +
                                 (on ? "swiglu MMA arm" : "legacy kernel") + " (STARLIGHT_Q3_SWIGLU_SMALL_T_MMA " +
                                 (dt::q3_swiglu_small_t_mma_switch_on() ? "on" : "off") + ", band edge T<=" +
                                 std::to_string(starlight::ops::small_t_mma_max_t()) + ")");
            }
        }

        {
            constexpr int kT = 24;
            const bool wide24 = dt::q3_swiglu_small_t_mma_switch_on() && starlight::ops::q3_swiglu_wide24_switch_on();
            std::mt19937 rng(2468);
            std::normal_distribution<float> dist(0.f, 1.f);
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(kK) * kT);
            std::vector<float> xf(hx.size());
            for (std::size_t i = 0; i < hx.size(); ++i) {
                hx[i] = tst::f32_to_bf16(dist(rng));
                xf[i] = tst::bf16_to_f32(hx[i]);
            }
            starlight::DeviceBuffer dx(hx.size() * 2);
            dx.copy_from_host(hx.data(), hx.size() * 2);
            starlight::DeviceBuffer dout(static_cast<std::size_t>(kInter) * kT * 2);

            std::vector<int> rows;
            for (int i = 0; i < 160; ++i) { rows.push_back((i * (kInter - 1)) / 159); }
            std::vector<double> want(rows.size() * kT);
            std::vector<float> wrow(kK);
            double sumsq = 0;
            for (std::size_t ri = 0; ri < rows.size(); ++ri) {
                std::vector<double> g(kT, 0.0), u(kT, 0.0);
                for (int c = 0; c < kK; ++c) {
                    const float wg = host_weight(ww, rows[ri], c);
                    const float wu = host_weight(ww, rows[ri] + kInter, c);
                    for (int t = 0; t < kT; ++t) {
                        const double xv = xf[static_cast<std::size_t>(t) * kK + c];
                        g[t] += static_cast<double>(wg) * xv;
                        u[t] += static_cast<double>(wu) * xv;
                    }
                }
                for (int t = 0; t < kT; ++t) {
                    want[ri * kT + t] = (g[t] / (1.0 + std::exp(-g[t]))) * u[t];
                    sumsq += want[ri * kT + t] * want[ri * kT + t];
                }
            }
            const double rms = std::sqrt(sumsq / want.size());

            const auto download = [&](int t) {
                std::vector<std::uint16_t> got(static_cast<std::size_t>(kInter) * t);
                tst::cuda_synchronize();
                dout.copy_to_host(got.data(), got.size() * 2);
                return got;
            };
            const auto run_slices8 = [&](int t) {
                dout.fill(0xff);
                int off = 0;
                while (off < t) {
                    const int left = t - off;
                    const int cnt  = left >= 10 ? 8 : left;
                    Tensor xs(static_cast<char*>(dx.p) + static_cast<std::size_t>(off) * kK * 2, DType::BF16, {kK, cnt});
                    Tensor os(static_cast<char*>(dout.p) + static_cast<std::size_t>(off) * kInter * 2, DType::BF16, {kInter, cnt});
                    dt::launch_q3_swiglu_small_t_mma_variant(xs, ww.weight, os, nullptr, 32, 2);
                    off += cnt;
                }
                return download(t);
            };
            long long cells = 0;
            for (int t = 17; t <= kT; ++t) {
                const std::vector<std::uint16_t> ref = run_slices8(t);
                for (const int rows_per_cta : {16, 32}) {
                    Tensor x(dx.p, DType::BF16, {kK, t});
                    Tensor out(dout.p, DType::BF16, {kInter, t});
                    dout.fill(0xff);
                    dt::launch_q3_swiglu_small_t_mma_variant(x, ww.weight, out, nullptr, rows_per_cta, 1);
                    const std::vector<std::uint16_t> got = download(t);
                    const bool same = (got == ref);
                    long long oracle_bad = 0;
                    for (std::size_t ri = 0; ri < rows.size(); ++ri) {
                        for (int c = 0; c < t; ++c) {
                            const double g = tst::bf16_to_f32(got[static_cast<std::size_t>(c) * kInter + rows[ri]]);
                            const double w = want[ri * kT + c];
                            if (std::fabs(g - w) > std::fabs(w) * (1.0 / 128.0) + 1e-5 * rms) { ++oracle_bad; }
                        }
                    }
                    ++cells;
                    report(same && oracle_bad == 0,
                           std::string("part6 r") + std::to_string(rows_per_cta) + "s1 T=" + std::to_string(t) +
                               ": bitwise == eight-column slices of the in-band arm " + (same ? "yes" : "NO") +
                               ", oracle-bad " + std::to_string(oracle_bad));
                }
                if (t == kT) {
                    Tensor x(dx.p, DType::BF16, {kK, t});
                    Tensor out(dout.p, DType::BF16, {kInter, t});
                    bool threw = false;
                    try {
                        dt::launch_q3_swiglu_small_t_mma_variant(x, ww.weight, out, nullptr, 32, 2);
                    } catch (const std::invalid_argument&) {
                        threw = true;
                    }
                    report(threw, "part6 two-stage schedule at T=24 is refused (invalid_argument)");
                }
            }
            std::printf("part6: %lld three-tile identity cells\n", cells);

            for (const int tp : {17, 24}) {
                Tensor x(dx.p, DType::BF16, {kK, tp});
                Tensor out(dout.p, DType::BF16, {kInter, tp});
                dout.fill(0xff);
                dt::q3_linear_swiglu_small_t_legacy_launch(x, ww.weight, out, nullptr);
                const std::vector<std::uint16_t> legacy = download(tp);
                dout.fill(0xff);
                dt::q3_linear_swiglu_small_t_launch(x, ww.weight, out, nullptr);
                const std::vector<std::uint16_t> outside = download(tp);
                report(outside == legacy, "part6 public launcher T=" + std::to_string(tp) + " outside a scope == the legacy kernel (bitwise)");
                const auto v = dt::q3_swiglu_small_t_mma_serve_variant(kInter, tp);
                dout.fill(0xff);
                dt::launch_q3_swiglu_small_t_mma_variant(x, ww.weight, out, nullptr, v.rows, v.stages);
                const std::vector<std::uint16_t> direct = download(tp);
                dout.fill(0xff);
                {
                    const starlight::ops::SmallTBandScope band_scope;
                    dt::q3_linear_swiglu_small_t_launch(x, ww.weight, out, nullptr);
                }
                const std::vector<std::uint16_t> inside = download(tp);
                report(wide24 ? inside == direct : inside == legacy,
                       "part6 public launcher T=" + std::to_string(tp) + " inside a scope == " +
                           (wide24 ? "the serve variant" : "the legacy kernel (wide24 off)") + " (bitwise)");
            }
            {
                Tensor x25(dx.p, DType::BF16, {kK, 25});
                Tensor out25(dout.p, DType::BF16, {kInter, 25});
                const starlight::ops::SmallTBandScope band_scope;
                report(!dt::try_q3_swiglu_small_t_mma(x25, ww.weight, out25, nullptr), "part6 T=25 refused inside a scope");
            }
        }

        {
            constexpr int kN1 = 34816, kInter1 = kN1 / 2, kTmax = 16;
            WildWeight w1 = make_wild_weight(0x7e57c0deu, kN1);
            std::mt19937 rng(4242);
            std::normal_distribution<float> dist(0.f, 1.f);
            std::vector<std::uint16_t> hx(static_cast<std::size_t>(kK) * kTmax);
            std::vector<float> xf(hx.size());
            for (std::size_t i = 0; i < hx.size(); ++i) {
                hx[i] = tst::f32_to_bf16(dist(rng));
                xf[i] = tst::bf16_to_f32(hx[i]);
            }
            starlight::DeviceBuffer dx(hx.size() * 2);
            dx.copy_from_host(hx.data(), hx.size() * 2);

            std::vector<int> rows;
            for (int r = 0; r < 40; ++r) {
                rows.push_back(r);
                rows.push_back(kInter1 - 1 - r);
            }
            for (int seam = 2048; seam < kInter1; seam += 2048) {
                rows.push_back(seam - 1);
                rows.push_back(seam);
            }
            std::mt19937 rr(99);
            for (int i = 0; i < 400; ++i) { rows.push_back(static_cast<int>(rr() % kInter1)); }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

            std::vector<double> want(rows.size() * kTmax);
            std::vector<float> wrow(kK);
            double sumsq = 0;
            for (std::size_t ri = 0; ri < rows.size(); ++ri) {
                std::vector<double> g(kTmax, 0.0), u(kTmax, 0.0);
                for (int half = 0; half < 2; ++half) {
                    const int row = rows[ri] + half * kInter1;
                    for (int c = 0; c < kK; ++c) { wrow[c] = host_weight(w1, row, c); }
                    for (int t = 0; t < kTmax; ++t) {
                        double acc = 0.0;
                        const float* xc = &xf[static_cast<std::size_t>(t) * kK];
                        for (int c = 0; c < kK; ++c) { acc += static_cast<double>(wrow[c]) * xc[c]; }
                        (half == 0 ? g : u)[t] = acc;
                    }
                }
                for (int t = 0; t < kTmax; ++t) {
                    want[ri * kTmax + t] = (g[t] / (1.0 + std::exp(-g[t]))) * u[t];
                    sumsq += want[ri * kTmax + t] * want[ri * kTmax + t];
                }
            }
            const double rms = std::sqrt(sumsq / want.size());

            starlight::DeviceBuffer dout(static_cast<std::size_t>(kInter1) * kTmax * 2);
            for (const int t : {2, 3, 5, 8, 9, 13, 16}) {
                Tensor x(dx.p, DType::BF16, {kK, t});
                Tensor out(dout.p, DType::BF16, {kInter1, t});
                dout.fill(0xff);
                dt::q3_linear_swiglu_small_t_legacy_launch(x, w1.weight, out, nullptr);
                tst::cuda_synchronize();
                std::vector<std::uint16_t> legacy(static_cast<std::size_t>(kInter1) * t);
                dout.copy_to_host(legacy.data(), legacy.size() * 2);
                for (int sched = 0; sched < 4; ++sched) {
                    dout.fill(0xff);
                    dt::launch_q3_swiglu_small_t_mma_variant(x, w1.weight, out, nullptr, kSchedRows[sched],
                                                             kSchedStages[sched]);
                    tst::cuda_synchronize();
                    std::vector<std::uint16_t> got(legacy.size());
                    dout.copy_to_host(got.data(), got.size() * 2);
                    long long oracle_bad = 0, differ = 0, over_ulp = 0;
                    for (int c = 0; c < t; ++c) {
                        for (std::size_t ri = 0; ri < rows.size(); ++ri) {
                            const double g = tst::bf16_to_f32(got[static_cast<std::size_t>(c) * kInter1 + rows[ri]]);
                            const double w = want[ri * kTmax + c];
                            if (std::fabs(g - w) > std::fabs(w) * (1.0 / 128.0) + 1e-5 * rms) { ++oracle_bad; }
                        }
                        for (int r = 0; r < kInter1; ++r) {
                            const std::size_t i = static_cast<std::size_t>(c) * kInter1 + r;
                            const int ud = bf16_ulp_distance(got[i], legacy[i]);
                            differ += (ud != 0);
                            over_ulp += (ud > 1);
                        }
                    }
                    const double frac = static_cast<double>(differ) / (static_cast<double>(kInter1) * t);
                    report(oracle_bad == 0 && over_ulp == 0 && frac < 0.01,
                           std::string("part5 TP1 shape ") + kSchedName[sched] + " T=" + std::to_string(t) +
                               ": oracle-bad " + std::to_string(oracle_bad) + " of " +
                               std::to_string(rows.size() * static_cast<std::size_t>(t)) + ", >1ulp vs legacy " +
                               std::to_string(over_ulp) + ", differing vs legacy " + std::to_string(100.0 * frac) + "%");
                }
            }

            for (const int tp : {4, 8, 16}) {
                Tensor x(dx.p, DType::BF16, {kK, tp});
                Tensor out(dout.p, DType::BF16, {kInter1, tp});
                dout.fill(0xff);
                dt::q3_linear_swiglu_small_t_launch(x, w1.weight, out, nullptr);
                tst::cuda_synchronize();
                std::vector<std::uint16_t> pub(static_cast<std::size_t>(kInter1) * tp);
                dout.copy_to_host(pub.data(), pub.size() * 2);
                const bool on = dt::q3_swiglu_small_t_mma_switch_on() && tp <= starlight::ops::small_t_mma_max_t();
                const auto v  = dt::q3_swiglu_small_t_mma_serve_variant(kInter1, tp);
                std::vector<std::uint16_t> ref(pub.size());
                dout.fill(0xff);
                if (on) {
                    dt::launch_q3_swiglu_small_t_mma_variant(x, w1.weight, out, nullptr, v.rows, v.stages);
                } else {
                    dt::q3_linear_swiglu_small_t_legacy_launch(x, w1.weight, out, nullptr);
                }
                tst::cuda_synchronize();
                dout.copy_to_host(ref.data(), ref.size() * 2);
                report(pub == ref, std::string("part5 TP1 shape public launcher T=") + std::to_string(tp) +
                                       " routes to the " + (on ? "swiglu MMA arm" : "legacy kernel") +
                                       " (STARLIGHT_Q3_SWIGLU_SMALL_T_MMA " +
                                       (dt::q3_swiglu_small_t_mma_switch_on() ? "on" : "off") + ", band edge T<=" +
                                       std::to_string(starlight::ops::small_t_mma_max_t()) + ")");
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_q3_swiglu_small_t_mma: %s\n", e.what());
        return 2;
    }
    std::printf("\n%s (%d failing checks)\n", fail_count == 0 ? "ALL PASS" : "FAILED", fail_count);
    return fail_count == 0 ? 0 : 1;
}
