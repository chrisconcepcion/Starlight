#include "ops/linear/q3/q3_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace detail = starlight::ops::detail;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,         \
                         cudaGetErrorString(e_));                                                \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr int kN = 34816;
constexpr int kK = 5120;
constexpr int kI = 17408;
constexpr int kGroups = kK / 64;
constexpr int kRowBytes = kK * 3 / 8;

struct Geo {
    static constexpr int kInputRows    = kK;
    static constexpr int kGroupsPerRow = kGroups;
};
struct Rows {
    static constexpr int kOutputRowsPerCta = 8;
    int intermediate;
    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        return output_row0 + (local_row & 7) + (local_row >= 8 ? intermediate : 0);
    }
};
struct Epi {
    __nv_bfloat16* out;
    int intermediate;
    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 projected) const {
        const auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * intermediate + row] =
                __float2bfloat16_rn(silu(projected.x) * projected.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * intermediate + row] =
                __float2bfloat16_rn(silu(projected.y) * projected.w);
        }
    }
};

template <class Atom, int Cols>
void launch(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales, __nv_bfloat16* out,
            cudaStream_t stream) {
    constexpr int TileCols = Cols <= 8 ? 8 : (Cols <= 16 ? 16 : (Cols <= 24 ? 24 : 32));
    const int blocks = kI / Rows::kOutputRowsPerCta;
    detail::q3_small_t_mma_kernel<Geo, TileCols, Cols, Epi, Rows, Atom>
        <<<blocks, detail::Q3SmallTMmaSchedule::kThreads, 0, stream>>>(x, codes, scales, out, Epi{out, kI},
                                                                       Rows{kI});
}

using LaunchFn = void (*)(const __nv_bfloat16*, const std::uint8_t*, const std::uint8_t*, __nv_bfloat16*,
                          cudaStream_t);

struct Arm {
    const char* name;
    LaunchFn fn;
};

template <int Cols>
void arms_for(std::vector<Arm>& v) {
    v.push_back({"bytes", &launch<detail::Q3SmallTAtomBytes, Cols>});
    v.push_back({"magic", &launch<detail::Q3SmallTAtomMagic, Cols>});
}

std::vector<Arm> arms_at(int cols) {
    std::vector<Arm> v;
    switch (cols) {
    case 2: arms_for<2>(v); break;
    case 3: arms_for<3>(v); break;
    case 4: arms_for<4>(v); break;
    case 5: arms_for<5>(v); break;
    case 6: arms_for<6>(v); break;
    case 7: arms_for<7>(v); break;
    case 8: arms_for<8>(v); break;
    case 16: arms_for<16>(v); break;
    default: std::fprintf(stderr, "unsupported T=%d\n", cols); std::exit(2);
    }
    return v;
}

struct AtomFalsifySign {
    using Lane = detail::Q3SmallTAtomMagic::Lane;
    static __device__ __forceinline__ Lane make_lane(int lid) { return detail::Q3SmallTAtomMagic::make_lane(lid); }
    static __device__ __forceinline__ void decode(const std::uint8_t* g, int ks, int lid, const Lane& lane,
                                                  unsigned& a_lo, unsigned& a_hi) {
        detail::Q3SmallTAtomMagic::decode(g, ks, lid, lane, a_lo, a_hi);
        a_lo ^= 0x00008000u;
    }
};
struct AtomFalsifyNoMask {
    using Lane = detail::Q3SmallTAtomMagic::Lane;
    static __device__ __forceinline__ Lane make_lane(int lid) { return detail::Q3SmallTAtomMagic::make_lane(lid); }
    static __device__ __forceinline__ void decode(const std::uint8_t* row_group, int ks, int, const Lane& lane,
                                                  unsigned& a_lo, unsigned& a_hi) {
        const bool odd = (ks & 1) != 0;
        const int word = (ks >> 1) * 3 + (odd ? 1 + lane.odd_word_extra : 0);
        const unsigned lo = *reinterpret_cast<const unsigned*>(row_group + 4 * word);
        const unsigned hi = *reinterpret_cast<const unsigned*>(row_group + 4 * (word + 1));
        const unsigned f  = __funnelshift_r(lo, hi, odd ? lane.n_odd : lane.n_even);
        a_lo = detail::Q3SmallTAtomMagic::fields_to_bf16x2(f);
        a_hi = detail::Q3SmallTAtomMagic::fields_to_bf16x2(f >> 24);
    }
};

__device__ __forceinline__ unsigned oracle_pair(int q0, int q1) {
    auto bf = [](int q) -> unsigned {
        switch (q) {
        case 0: return 0x0000u;
        case 1: return 0x3F80u;
        case 2: return 0x4000u;
        case 3: return 0x4040u;
        case -1: return 0xBF80u;
        case -2: return 0xC000u;
        case -3: return 0xC040u;
        case -4: return 0xC080u;
        }
        return 0xDEADu;
    };
    return bf(q0) | (bf(q1) << 16);
}

__device__ __forceinline__ int sext3(unsigned c) { return (c & 4u) ? static_cast<int>(c) - 8 : static_cast<int>(c); }

__device__ __forceinline__ void put_bits(std::uint8_t* buf, int pos, int nbits, unsigned value) {
    for (int b = 0; b < nbits; ++b) {
        const int p = pos + b;
        const std::uint8_t mask = static_cast<std::uint8_t>(1u << (p & 7));
        if ((value >> b) & 1u) { buf[p >> 3] |= mask; } else { buf[p >> 3] &= static_cast<std::uint8_t>(~mask); }
    }
}

template <class Atom>
__global__ void atom_cell_kernel(unsigned long long* bad, unsigned* first_bad, int seeds, int poison_mode) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4096u * static_cast<unsigned>(seeds)) { return; }
    const unsigned a6 = idx & 63u, b6 = (idx >> 6) & 63u, seed = idx >> 12;
    alignas(16) std::uint8_t buf[48];
    for (int lid = 0; lid < 4; ++lid) {
        for (int ks = 0; ks < 4; ++ks) {
            unsigned h = (seed * 2654435761u) ^ (a6 * 40503u) ^ (b6 * 9973u) ^ (lid * 131u + ks * 17u + 1u);
            for (int i = 0; i < 48; ++i) {
                h = h * 1664525u + 1013904223u;
                std::uint8_t byte = static_cast<std::uint8_t>(h >> 24);
                if (poison_mode == 1) { byte = 0xFF; }
                if (poison_mode == 2) { byte = 0x00; }
                if (poison_mode == 3) { byte = 0xA5; }
                buf[i] = byte;
            }
            const int base = 48 * ks + 6 * lid;
            put_bits(buf, base, 6, a6);
            put_bits(buf, base + 24, 6, b6);
            const typename Atom::Lane lane = Atom::make_lane(lid);
            unsigned lo, hi;
            Atom::decode(buf, ks, lid, lane, lo, hi);
            const unsigned want_lo = oracle_pair(sext3(a6 & 7u), sext3(a6 >> 3));
            const unsigned want_hi = oracle_pair(sext3(b6 & 7u), sext3(b6 >> 3));
            if (lo != want_lo || hi != want_hi) {
                if (atomicAdd(bad, 1ull) == 0ull) {
                    first_bad[0] = (static_cast<unsigned>(lid) << 24) | (static_cast<unsigned>(ks) << 16) | (a6 << 8) | b6;
                    first_bad[1] = lo; first_bad[2] = want_lo; first_bad[3] = hi; first_bad[4] = want_hi;
                }
            }
        }
    }
}

template <class Atom>
bool run_atom_cell(const char* name, bool expect_red = false) {
    unsigned long long* d_bad = nullptr;
    unsigned* d_first = nullptr;
    CK(cudaMalloc(&d_bad, sizeof(unsigned long long)));
    CK(cudaMalloc(&d_first, 5 * sizeof(unsigned)));
    unsigned long long total_bad = 0;
    const int seeds = 16;
    for (int mode = 0; mode < 4; ++mode) {
        CK(cudaMemset(d_bad, 0, sizeof(unsigned long long)));
        CK(cudaMemset(d_first, 0, 5 * sizeof(unsigned)));
        const unsigned total = 4096u * seeds;
        atom_cell_kernel<Atom><<<(total + 255) / 256, 256>>>(d_bad, d_first, seeds, mode);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        unsigned long long bad = 0;
        unsigned first[5] = {};
        CK(cudaMemcpy(&bad, d_bad, sizeof bad, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(first, d_first, sizeof first, cudaMemcpyDeviceToHost));
        if (bad && !expect_red) {
            std::printf("  ATOM %-6s mode=%d: %llu mismatches; first lid=%u ks=%u a6=%u b6=%u got lo=%08x want %08x hi=%08x want %08x\n",
                        name, mode, bad, first[0] >> 24, (first[0] >> 16) & 0xff, (first[0] >> 8) & 0xff, first[0] & 0xff,
                        first[1], first[2], first[3], first[4]);
        }
        total_bad += bad;
    }
    cudaFree(d_bad);
    cudaFree(d_first);
    const char* verdict = expect_red ? (total_bad != 0 ? "DETECTED (falsifier, expected)" : "MISSED (falsifier not seen!)")
                                     : (total_bad == 0 ? "GREEN" : "RED");
    std::printf("ATOM CELL %-14s: %llu mismatches over 4096 field pairs x 4 lanes x 4 k-steps x %d fills x 4 neighbour modes  %s\n",
                name, total_bad, seeds, verdict);
    return total_bad == 0;
}

template <int RowChunk>
__global__ __launch_bounds__(256, 6) void load_only_kernel(const std::uint8_t* __restrict__ codes,
                                                           const std::uint8_t* __restrict__ scales,
                                                           unsigned* __restrict__ sink) {
    static_assert(kRowBytes % RowChunk == 0 && RowChunk % 16 == 0);
    constexpr int kIters  = kRowBytes / RowChunk;
    constexpr int kChunks = RowChunk / 16;
    constexpr int kScaleBytesPerIter = (RowChunk / 24) * 2;
    __shared__ __align__(16) std::uint8_t sm_codes[16][RowChunk + 16];
    __shared__ __align__(16) std::uint8_t sm_scales[16][kScaleBytesPerIter + 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * 8;
    unsigned acc = 0;
    for (int it = 0; it < kIters; ++it) {
#pragma unroll
        for (int row_item = 0; row_item < 2; ++row_item) {
            const int row = warp * 2 + row_item;
            const int weight_row = row0 + (row & 7) + (row >= 8 ? kI : 0);
            const std::int64_t base = static_cast<std::int64_t>(weight_row) * kRowBytes + static_cast<std::int64_t>(it) * RowChunk;
            for (int chunk = lane; chunk < kChunks; chunk += 32) {
                starlight::ops::cp_async<16, starlight::ops::Cache::cg>(&sm_codes[row][chunk * 16], codes + base + chunk * 16);
            }
        }
        for (int row = tid; row < 16; row += 256) {
            const int weight_row = row0 + (row & 7) + (row >= 8 ? kI : 0);
            const std::int64_t base = static_cast<std::int64_t>(weight_row) * kGroups * 2 + static_cast<std::int64_t>(it) * kScaleBytesPerIter;
            for (int off = 0; off < kScaleBytesPerIter; off += 16) { starlight::ops::cp_async<16>(&sm_scales[row][off], scales + base + off); }
        }
        starlight::ops::cp_commit();
        starlight::ops::cp_wait<0>();
        __syncthreads();
        acc += *reinterpret_cast<const unsigned*>(&sm_codes[warp][(lane & 7) * 4]) + *reinterpret_cast<const unsigned*>(&sm_scales[warp][0]);
        __syncthreads();
    }
    if (acc == 0x12345678u) { sink[blockIdx.x] = acc; }
}

float f16_to_f32(std::uint16_t h) { return __half2float(__ushort_as_half(h)); }
float bf16_to_f32(std::uint16_t b) { return __bfloat162float(__ushort_as_bfloat16(b)); }
std::uint16_t f32_to_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

int sext3_host(unsigned c) { return (c & 4u) ? static_cast<int>(c) - 8 : static_cast<int>(c); }

float weight_at(const std::vector<std::uint8_t>& codes, const std::vector<std::uint16_t>& scales, int row, int k) {
    const std::uint8_t* p = codes.data() + static_cast<std::size_t>(row) * kRowBytes + (k >> 3) * 3;
    const unsigned v = p[0] | (static_cast<unsigned>(p[1]) << 8) | (static_cast<unsigned>(p[2]) << 16);
    const int q = sext3_host((v >> ((k & 7) * 3)) & 7u);
    return static_cast<float>(q) * f16_to_f32(scales[static_cast<std::size_t>(row) * kGroups + k / 64]);
}

struct Opts {
    bool rates = false;
    int reps = 9;
    int device = 0;
    int only_t = 0;
    std::string single_arm;
    int single_t = 0;
    bool probe = false;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}

int main(int argc, char** argv) {
    Opts opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rates") { opt.rates = true; }
        else if (a == "--reps" && i + 1 < argc) { opt.reps = std::atoi(argv[++i]); }
        else if (a == "--device" && i + 1 < argc) { opt.device = std::atoi(argv[++i]); }
        else if (a == "--probe") { opt.probe = true; }
        else if (a == "--only-t" && i + 1 < argc) { opt.only_t = std::atoi(argv[++i]); }
        else if (a == "--single" && i + 2 < argc) { opt.single_arm = argv[++i]; opt.single_t = std::atoi(argv[++i]); }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= opt.device) {
        std::printf("SKIP bench_q3_smallt_decode: no CUDA device %d\n", opt.device);
        return 77;
    }
    CK(cudaSetDevice(opt.device));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, opt.device));
    std::printf("DEV %d %s SMs=%d L2=%.1f MiB\n", opt.device, prop.name, prop.multiProcessorCount,
                prop.l2CacheSize / 1048576.0);

    bool ok = true;
    if (opt.single_arm.empty()) {
        ok &= run_atom_cell<detail::Q3SmallTAtomBytes>("bytes");
        ok &= run_atom_cell<detail::Q3SmallTAtomMagic>("magic");
        if (!ok) { std::printf("RED: atom cell failed -- no rates are printed\n"); return 1; }
        const bool see_sign   = !run_atom_cell<AtomFalsifySign>("falsify-sign", true);
        const bool see_nomask = !run_atom_cell<AtomFalsifyNoMask>("falsify-nomask", true);
        if (!see_sign || !see_nomask) {
            std::printf("RED: atom-cell falsifier(s) NOT detected (sign %s, nomask %s) -- the cell is blind\n",
                        see_sign ? "seen" : "MISSED", see_nomask ? "seen" : "MISSED");
            return 1;
        }
    }

    std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(kN) * kRowBytes);
    std::vector<std::uint16_t> h_scales(static_cast<std::size_t>(kN) * kGroups);
    unsigned seed = 20261009u;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    for (auto& b : h_codes) { b = static_cast<std::uint8_t>(rnd()); }
    for (auto& s : h_scales) { s = static_cast<std::uint16_t>(0x3800u + (rnd() & 0x3FFu)); }
    const int tmax = 16;
    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(kK) * tmax);
    for (auto& v : h_x) { v = f32_to_bf16(static_cast<float>(static_cast<int>(rnd() & 0xFF) - 128) / 128.0f); }

    const int nbuf = 4;
    std::uint8_t* d_codes[nbuf];
    std::uint8_t* d_scales[nbuf];
    for (int b = 0; b < nbuf; ++b) {
        CK(cudaMalloc(&d_codes[b], h_codes.size()));
        CK(cudaMalloc(&d_scales[b], h_scales.size() * 2));
        CK(cudaMemcpy(d_codes[b], h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_scales[b], h_scales.data(), h_scales.size() * 2, cudaMemcpyHostToDevice));
    }
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_out = nullptr;
    __nv_bfloat16* d_ref = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * 2));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, static_cast<std::size_t>(kI) * tmax * 2));
    CK(cudaMalloc(&d_ref, static_cast<std::size_t>(kI) * tmax * 2));

    const std::vector<int> ts = opt.only_t ? std::vector<int>{opt.only_t} : std::vector<int>{2, 4, 5, 8, 16};

    if (!opt.single_arm.empty()) {
        std::vector<Arm> arms = arms_at(opt.single_t);
        for (auto& a : arms) {
            if (opt.single_arm == a.name) {
                a.fn(d_x, d_codes[0], d_scales[0], d_out, nullptr);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                std::printf("single launch %s T=%d done\n", a.name, opt.single_t);
                return 0;
            }
        }
        std::fprintf(stderr, "unknown arm %s\n", opt.single_arm.c_str());
        return 2;
    }

    if (opt.probe) {
        unsigned* d_sink = nullptr;
        CK(cudaMalloc(&d_sink, 4096 * 4));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        const double bytes = (static_cast<double>(kN) * kRowBytes + static_cast<double>(kN) * kGroups * 2);
        struct Probe { const char* name; void (*fn)(const std::uint8_t*, const std::uint8_t*, unsigned*, cudaStream_t); };
        const Probe probes[] = {
            {"served pattern: 16 rows x 192 B / iter (10 iters)",
             [](const std::uint8_t* c, const std::uint8_t* s_, unsigned* k, cudaStream_t st) { load_only_kernel<192><<<kI / 8, 256, 0, st>>>(c, s_, k); }},
            {"16 rows x 384 B / iter (5 iters)",
             [](const std::uint8_t* c, const std::uint8_t* s_, unsigned* k, cudaStream_t st) { load_only_kernel<384><<<kI / 8, 256, 0, st>>>(c, s_, k); }},
            {"16 rows x 960 B / iter (2 iters)",
             [](const std::uint8_t* c, const std::uint8_t* s_, unsigned* k, cudaStream_t st) { load_only_kernel<960><<<kI / 8, 256, 0, st>>>(c, s_, k); }},
        };
        std::printf("FLOOR PROBE (weight staging only; %.1f MB/call incl. scales; NBUF=%d rotating; %d reps x 40 launches):\n", bytes / 1e6, nbuf, opt.reps);
        for (const Probe& p : probes) {
            std::vector<double> us;
            for (int rep = 0; rep < opt.reps; ++rep) {
                for (int i = 0; i < 4; ++i) { p.fn(d_codes[i % nbuf], d_scales[i % nbuf], d_sink, nullptr); }
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0, nullptr));
                for (int i = 0; i < 40; ++i) { p.fn(d_codes[i % nbuf], d_scales[i % nbuf], d_sink, nullptr); }
                CK(cudaEventRecord(e1, nullptr));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us.push_back(1000.0 * ms / 40);
            }
            const double m = median(us);
            std::printf("   %-52s %7.1f us/call  %6.1f GB/s  (%.1f%% of 846.6 burst)\n", p.name, m, bytes / m / 1e3, 100.0 * bytes / m / 1e3 / 846.6);
        }
        return 0;
    }

    for (const int t : ts) {
        std::vector<Arm> arms = arms_at(t);
        std::vector<std::vector<std::uint16_t>> outs;
        for (auto& a : arms) {
            CK(cudaMemset(d_out, 0xff, static_cast<std::size_t>(kI) * tmax * 2));
            a.fn(d_x, d_codes[0], d_scales[0], d_out, nullptr);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            std::vector<std::uint16_t> h(static_cast<std::size_t>(kI) * t);
            CK(cudaMemcpy(h.data(), d_out, h.size() * 2, cudaMemcpyDeviceToHost));
            outs.push_back(std::move(h));
        }
        double worst = 0.0, energy = 0.0;
        const int sample_rows = 96;
        for (int s = 0; s < sample_rows; ++s) {
            const int r = static_cast<int>((static_cast<long long>(s) * 2654435761LL + 17) % kI);
            for (int c = 0; c < t; ++c) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < kK; ++k) {
                    const double xv = bf16_to_f32(h_x[static_cast<std::size_t>(c) * kK + k]);
                    g += static_cast<double>(weight_at(h_codes, h_scales, r, k)) * xv;
                    u += static_cast<double>(weight_at(h_codes, h_scales, r + kI, k)) * xv;
                }
                const double ref = (g / (1.0 + std::exp(-g))) * u;
                energy += std::fabs(ref);
                for (std::size_t ai = 0; ai < arms.size(); ++ai) {
                    const double got = bf16_to_f32(outs[ai][static_cast<std::size_t>(c) * kI + r]);
                    worst = std::max(worst, std::fabs(got - ref) / std::max(1.0, std::fabs(ref)));
                }
            }
        }
        bool identical = true;
        for (std::size_t ai = 1; ai < arms.size(); ++ai) { identical &= (outs[ai] == outs[0]); }
        const bool class_ok = worst < 0.03 && energy > 1.0;
        std::printf("KERNEL T=%-2d: arms=%zu | all arms bit-identical to the fixture: %s | fp64 oracle worst rel %.5f energy %.1f  %s\n",
                    t, arms.size(), identical ? "YES" : "NO", worst, energy, (identical && class_ok) ? "GREEN" : "RED");
        ok &= identical && class_ok;
    }
    if (!ok) { std::printf("RED: kernel numerics failed -- no rates are printed\n"); return 1; }
    if (!opt.rates) { std::printf("DONE bench_q3_smallt_decode (numerics only) GREEN\n"); return 0; }

    const double bytes = static_cast<double>(kN) * kRowBytes + static_cast<double>(kN) * kGroups * 2;
    for (const int t : ts) {
        std::vector<Arm> arms = arms_at(t);
        std::vector<std::vector<double>> times(arms.size());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        const int iters = 40;
        for (int rep = 0; rep < opt.reps + 1; ++rep) {
            for (std::size_t ai = 0; ai < arms.size(); ++ai) {
                CK(cudaEventRecord(e0));
                for (int it = 0; it < iters; ++it) {
                    const int b = it % nbuf;
                    arms[ai].fn(d_x, d_codes[b], d_scales[b], d_out, nullptr);
                }
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (rep > 0) { times[ai].push_back(ms * 1000.0 / iters); }
            }
        }
        std::printf("RATE T=%-2d (bytes/call %.1f MB, NBUF=%d, %d reps x %d launches, arms interleaved):\n", t, bytes / 1e6,
                    nbuf, opt.reps, iters);
        const double base = median(times[0]);
        for (std::size_t ai = 0; ai < arms.size(); ++ai) {
            const double m = median(times[ai]);
            std::printf("   %-6s %8.2f us/call  %7.1f GB/s  (%.1f%% of 846.6 burst)  vs fixture %.3fx  [min %.2f max %.2f]\n",
                        arms[ai].name, m, bytes / (m * 1e3), 100.0 * bytes / (m * 1e3) / 846.6, base / m,
                        *std::min_element(times[ai].begin(), times[ai].end()),
                        *std::max_element(times[ai].begin(), times[ai].end()));
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    std::printf("DONE bench_q3_smallt_decode (rates) GREEN\n");
    return 0;
}
