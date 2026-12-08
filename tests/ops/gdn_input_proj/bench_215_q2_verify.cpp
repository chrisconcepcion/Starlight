#include "core/tensor.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace a5e5 {
struct GroupedJobRaw {
    const unsigned char* codes;
    const unsigned char* high;
    const unsigned char* scales;
    unsigned short* out;
    int rows;
    int out_ld;
    int out_row_offset;
    int q5;
};
extern "C" void launch_grouped_arm(const unsigned short* x, GroupedJobRaw j0, GroupedJobRaw j1,
                                   GroupedJobRaw j2, int k, int t, int padded_k,
                                   cudaStream_t stream);
}
namespace a215 {
extern "C" int ship_threads();
extern "C" int ship_block_rows();
extern "C" int ship_block_cols();
extern "C" void launch_q2_c16_arm(const unsigned short* x, const unsigned char* codes,
                                  const unsigned short* scales, unsigned short* out, int rows,
                                  int k, int cols, int padded_k, cudaStream_t stream);
extern "C" int cand_threads();
extern "C" int cand_block_rows();
extern "C" int cand_block_cols();
extern "C" void launch_candidate_arm(const unsigned short* x, const unsigned char* codes,
                                     const unsigned short* scales, unsigned short* out, int rows,
                                     int k, int cols, int padded_k, cudaStream_t stream);
}

namespace {

using namespace starlight;
using starlight::test::quantized_weight::make_patterned_weight;
using starlight::test::quantized_weight::materialize_rows_fp32;
using starlight::test::quantized_weight::PackedWeight;

constexpr std::int32_t kK        = 5120;
constexpr std::int32_t kPrimaryM = 4096;
constexpr std::int32_t kSecondM  = 2048;
constexpr int kWarm = 2, kReps = 11;

#define BENCH_CHECK(call)                                                                        \
    do {                                                                                         \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,                          \
                         cudaGetErrorString(_e));                                                \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

float bf16_f32(std::uint16_t h) {
    std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::uint16_t f32_bf16_rn(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

struct DeviceBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
    DeviceBuf() = default;
    explicit DeviceBuf(std::size_t b) { reset(b); }
    ~DeviceBuf() { reset(0); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    void reset(std::size_t b) {
        if (p) { cudaFree(p); }
        p = nullptr;
        bytes = 0;
        if (b) { BENCH_CHECK(cudaMalloc(&p, b)); }
        bytes = b;
    }
    void from_host(const void* h, std::size_t b) {
        BENCH_CHECK(cudaMemcpy(p, h, b, cudaMemcpyHostToDevice));
    }
};

struct Fixture {
    PackedWeight packed;
    DeviceBuf dev;
    Weight w;
    void build(QType t, std::int32_t n, std::int32_t k, std::uint32_t seed) {
        packed = make_patterned_weight(t, n, k, seed);
        dev.reset(packed.payload.size());
        dev.from_host(packed.payload.data(), packed.payload.size());
        w = packed.device_weight(dev.p);
    }
    a5e5::GroupedJobRaw job(std::int32_t row_off, std::int32_t rows, unsigned short* out,
                            std::int32_t out_ld, std::int32_t out_row_off) const {
        const std::int64_t groups = w.padded_shape[1] / w.group;
        a5e5::GroupedJobRaw r{};
        r.codes  = static_cast<const unsigned char*>(w.qdata) + row_off * groups * 32;
        r.high   = w.qtype == QType::Q5G64_F16S
                       ? static_cast<const unsigned char*>(w.qhigh) + row_off * groups * 8
                       : nullptr;
        r.scales = static_cast<const unsigned char*>(w.scales) + row_off * groups * 2;
        r.out = out; r.rows = rows; r.out_ld = out_ld; r.out_row_offset = out_row_off;
        r.q5 = w.qtype == QType::Q5G64_F16S ? 1 : 0;
        return r;
    }
};

a5e5::GroupedJobRaw empty_job() { return a5e5::GroupedJobRaw{}; }

void launch_grouped_geometry(const Fixture& qk_f, const Fixture& vz_f, std::int32_t n_sel,
                             std::int32_t m, const unsigned short* x, unsigned short* qkv,
                             unsigned short* zbuf, cudaStream_t s) {
    using namespace a5e5;
    if (n_sel == 4096) {
        launch_grouped_arm(x, qk_f.job(0, 4096, qkv, 10240, 0), empty_job(), empty_job(), kK, m,
                           kK, s);
    } else if (n_sel == 12288) {
        launch_grouped_arm(x, empty_job(), vz_f.job(0, 6144, qkv, 10240, 4096),
                           vz_f.job(6144, 6144, zbuf, 6144, 0), kK, m, kK, s);
    } else if (n_sel == 2048) {
        launch_grouped_arm(x, qk_f.job(0, 2048, qkv, 2048, 0), empty_job(), empty_job(), kK, m,
                           kK, s);
    } else {
        launch_grouped_arm(x, empty_job(), vz_f.job(0, 3072, qkv, 6144, 3072),
                           vz_f.job(3072, 3072, zbuf, 3072, 0), kK, m, kK, s);
    }
}

double median_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct CellResult {
    std::string route;
    std::int32_t n, m, k = kK;
    int thr;
    double ms_med, ms_min, ms_max, ms_per_tile, tflops;
    long long class_tiles;
};

void emit(const CellResult& c) {
    std::printf("215-ROW route=%-46s threads_per_block=%3d N=%5d K=%5d M=%4d class_tiles=%8lld "
                "med_ms=%9.4f min_ms=%9.4f max_ms=%9.4f ms_per_class_tile=%9.5f tflops=%6.2f\n",
                c.route.c_str(), c.thr, c.n, c.k, c.m, c.class_tiles, c.ms_med, c.ms_min, c.ms_max,
                c.ms_per_tile, c.tflops);
    std::fflush(stdout);
}

std::vector<float> timed(const std::function<void(cudaStream_t)>& launch) {
    for (int i = 0; i < kWarm; ++i) { launch(0); }
    BENCH_CHECK(cudaDeviceSynchronize());
    std::vector<float> times;
    cudaEvent_t e0, e1;
    BENCH_CHECK(cudaEventCreate(&e0));
    BENCH_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < kReps; ++i) {
        BENCH_CHECK(cudaEventRecord(e0));
        launch(0);
        BENCH_CHECK(cudaEventRecord(e1));
        BENCH_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        BENCH_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        times.push_back(ms);
    }
    BENCH_CHECK(cudaEventDestroy(e0));
    BENCH_CHECK(cudaEventDestroy(e1));
    return times;
}

}

int main() {
    const char* grant  = getenv("A2_215_GRANT");
    const char* bstate = getenv("A2_215_GATES");
    const bool grant_ok = grant && strncmp(grant, "granted:", 8) == 0 && grant[8] != '\0';
    const bool b_ok     = bstate && (strcmp(bstate, "green") == 0 || strcmp(bstate, "red") == 0);
    if (!grant_ok || !b_ok) {
        std::printf("215 CELL ARMED, NOT FIRED: requires A2_215_GRANT=granted:<token> "
                    "(written grant, coord seq pending) AND A2_215_GATES=green|red (prereg 215 "
                    "§4 gate-2 landed: gate-1 k5120 canary green UNMODIFIED + OFF-arm host "
                    "proofs recorded). No CUDA call was made. exit=3\n");
        return 3;
    }

    BENCH_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    BENCH_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("FIRED under grant=%s gates=%s\n", grant, bstate);
    std::printf("device: %s sm_%d%d mem=%lld MiB; candidate threads=%d block=%dx%d\n", prop.name,
                prop.major, prop.minor, static_cast<long long>(prop.totalGlobalMem >> 20),
                a215::cand_threads(), a215::cand_block_rows(), a215::cand_block_cols());
    std::printf("population: SYNTHETIC patterned fixtures (make_patterned_weight), seeds "
                "q4=4091 q5=4191 q2=4291 (fixture seeds SAME as 199-E; tier token corrected "
                "by the 234-FIRE strike-forward -- this bench's low fixture IS Q2G64, the "
                "199-E string said q3); single card, zero server, zero "
                "prompt; MTP state: N/A (kernel-level act); no re-bake, no served-config "
                "change (the .VERIFY door was default-OFF at this bench's birth and is "
                "DEFAULT-ON since ACT-260; either way this bench bypasses it by "
                "direct instantiation of the SAME product alias)\n");
    std::printf("verdict rule (PRE-REGISTERED in header, printed before data): r=aggCand/aggA "
                "over N={4096,12288,2048,6144} M=4096 same-BIN; r<=1.15 COLLAPSE | r>=2.50 "
                "SURVIVES | else TIE-BAND rho=(3.0057-r)/2.0057\n");
    std::fflush(stdout);

    Fixture q4_4096, q5_12288, q2_12288;
    q4_4096.build(QType::Q4G64_F16S, 4096, kK, 4091u);
    q5_12288.build(QType::Q5G64_F16S, 12288, kK, 4191u);
    q2_12288.build(QType::Q2G64_F16S, 12288, kK, 4291u);

    const std::int32_t mmax = kPrimaryM;
    std::mt19937 gen(777u);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(kK) * mmax);
    std::vector<float> xvals(xbits.size());
    for (std::size_t i = 0; i < xbits.size(); ++i) {
        const std::uint16_t h = f32_bf16_rn(dist(gen));
        xbits[i]              = h;
        xvals[i]              = bf16_f32(h);
    }
    DeviceBuf dx(xbits.size() * 2);
    dx.from_host(xbits.data(), xbits.size() * 2);
    const auto* x = static_cast<const unsigned short*>(dx.p);
    DeviceBuf dqkv(static_cast<std::size_t>(10240 + 6144) * mmax * 2),
              dz(static_cast<std::size_t>(10240 + 6144) * mmax * 2);
    auto* qkv  = static_cast<unsigned short*>(dqkv.p);
    auto* zbuf = static_cast<unsigned short*>(dz.p);

    {
        const std::int32_t m = 256;
        const std::int32_t cols_sel[3] = {0, m / 2, m - 1};
        std::vector<std::uint16_t> h_q3c(static_cast<std::size_t>(12288) * m);
        int fails = 0, checked = 0;
        double worst = 0.0;
        for (std::int32_t n : {4096, 12288}) {
            a215::launch_candidate_arm(x, static_cast<const unsigned char*>(q2_12288.w.qdata),
                                      static_cast<const unsigned short*>(q2_12288.w.scales), qkv,
                                      n, kK, m, q2_12288.w.padded_shape[1], 0);
            BENCH_CHECK(cudaDeviceSynchronize());
            BENCH_CHECK(cudaMemcpy(h_q3c.data(), qkv, static_cast<std::size_t>(n) * m * 2,
                                   cudaMemcpyDeviceToHost));
            for (std::int32_t r : {0, n / 2, n - 1}) {
                std::vector<std::int32_t> rl{r};
                std::vector<float> wr = materialize_rows_fp32(q2_12288.packed, rl);
                for (std::int32_t c : cols_sel) {
                    double acc = 0.0;
                    const float* xr = &xvals[static_cast<std::size_t>(c) * kK];
                    for (std::int32_t kk = 0; kk < kK; ++kk) {
                        acc += static_cast<double>(wr[kk]) * xr[kk];
                    }
                    const double got = bf16_f32(h_q3c[static_cast<std::size_t>(c) * n + r]);
                    const double rel = std::fabs(got - acc) / std::max(1.0, std::fabs(acc));
                    worst = std::max(worst, rel);
                    if (rel > 2e-2) { ++fails; }
                    ++checked;
                }
            }
        }
        std::printf("SANITY-CANDIDATE checks=%d worst_rel_err=%.3e -> %s\n", checked, worst,
                    fails ? "FAIL" : "OK");
        std::fflush(stdout);
        if (fails) { std::printf("215 ABORT: candidate wiring failed, NO verdict issued\n"); return 1; }
    }

    std::vector<CellResult> results;
    const std::int32_t ms_arr[2] = {kPrimaryM, kSecondM};
    const std::int32_t ns_arr[4] = {4096, 12288, 2048, 6144};
    for (std::int32_t m : ms_arr) {
        for (std::int32_t n : ns_arr) {
            const long long class_tiles = (static_cast<long long>(n) / 64) * (m / 128);
            for (int arm = 0; arm < 3; ++arm) {
                auto launch = [&](cudaStream_t s) {
                    if (arm == 0) {
                        launch_grouped_geometry(q4_4096, q5_12288, n, m, x, qkv, zbuf, s);
                    } else if (arm == 1) {
                        a215::launch_q2_c16_arm(x, static_cast<const unsigned char*>(q2_12288.w.qdata),
                                            static_cast<const unsigned short*>(q2_12288.w.scales),
                                            qkv, n, kK, m, q2_12288.w.padded_shape[1], s);
                    } else {
                        a215::launch_candidate_arm(
                            x, static_cast<const unsigned char*>(q2_12288.w.qdata),
                            static_cast<const unsigned short*>(q2_12288.w.scales), qkv, n, kK, m,
                            q2_12288.w.padded_shape[1], s);
                    }
                };
                const auto times = timed(launch);
                const double med = median_of(times);
                const int thr = arm == 0 ? 256 : arm == 1 ? 128 : a215::cand_threads();
                CellResult c{arm == 0 ? "A.gdn.q4_q5.grouped_mixed.mma.r64.c128"
                             : arm == 1 ? "B.linear.q2.mma_r64c16_s2.pingpong.store"
                                        : "C.q2.mma_r64c128_w64n16_s2.serial.b2.VERIFY",
                              n, m, kK, thr, med, *std::min_element(times.begin(), times.end()),
                              *std::max_element(times.begin(), times.end()), med / class_tiles,
                              2.0 * n * kK * m / (med / 1000.0) / 1e12, class_tiles};
                results.push_back(c);
                emit(c);
            }
            const CellResult& a = results[results.size() - 3];
            const CellResult& b = results[results.size() - 2];
            const CellResult& cc = results.back();
            std::printf("215-RATIO N=%5d M=%4d threads_per_block A/B/C=%d/%d/%d A=%9.5f B=%9.5f "
                        "C=%9.5f ms/tile  r_CA=%6.3f r_CB=%6.3f  "
                        "rule=[r_CA<=1.15 COLLAPSE | >=2.50 SURVIVES | tie rho]\n",
                        n, m, a.thr, b.thr, cc.thr, a.ms_per_tile, b.ms_per_tile, cc.ms_per_tile,
                        cc.ms_per_tile / a.ms_per_tile, cc.ms_per_tile / b.ms_per_tile);
            std::fflush(stdout);
        }
    }

    {
        const std::int32_t n = 5120, kk = 6144, m = kPrimaryM;
        std::vector<std::uint16_t> xb2(static_cast<std::size_t>(kk) * m);
        for (auto& v : xb2) { v = f32_bf16_rn(dist(gen)); }
        DeviceBuf dx2(xb2.size() * 2);
        dx2.from_host(xb2.data(), xb2.size() * 2);
        const auto* x2 = static_cast<const unsigned short*>(dx2.p);
        Fixture q2_served;
        q2_served.build(QType::Q2G64_F16S, n, kk, 4391u);
        const long long tiles = (static_cast<long long>(n) / 64) * (m / 128);
        double ms[2] = {0, 0};
        for (int arm = 0; arm < 2; ++arm) {
            auto launch = [&](cudaStream_t s) {
                if (arm == 0) {
                    a215::launch_q2_c16_arm(x2, static_cast<const unsigned char*>(q2_served.w.qdata),
                                        static_cast<const unsigned short*>(q2_served.w.scales), qkv,
                                        n, kk, m, q2_served.w.padded_shape[1], s);
                } else {
                    a215::launch_candidate_arm(
                        x2, static_cast<const unsigned char*>(q2_served.w.qdata),
                        static_cast<const unsigned short*>(q2_served.w.scales), qkv, n, kk, m,
                        q2_served.w.padded_shape[1], s);
                }
            };
            ms[arm] = median_of(timed(launch));
        }
        std::printf("215-CONTROL served-shape {5120,6144} M=4096: C16_ms=%.4f CandC128_ms=%.4f "
                    "swap_ratio(C/B)=%.4f (pure schedule swap, same codec/serving door)\n", ms[0],
                    ms[1], ms[1] / ms[0]);
        std::fflush(stdout);
    }

    for (std::int32_t m : ms_arr) {
        double qa = 0, qb = 0, qc = 0;
        long long tiles = 0;
        for (const CellResult& c : results) {
            if (c.m != m) { continue; }
            if (c.route[0] == 'A') { qa += c.ms_med; tiles += c.class_tiles; }
            if (c.route[0] == 'B') { qb += c.ms_med; }
            if (c.route[0] == 'C') { qc += c.ms_med; }
        }
        const double r = (qc / tiles) / (qa / tiles);
        const double rBA = (qb / tiles) / (qa / tiles);
        const double rho = (rBA - r) / (rBA - 1.0);
        const std::string verdict = m != kPrimaryM
                                        ? "consistency-only (not the verdict)"
                                        : (r <= 1.15
                                               ? "COLLAPSE-TOWARD-PARITY: schedule finding CROSSES TIERS; "
                                                 "q2 mirror proceeds as wiring act, parity committed"
                                               : r >= 2.50
                                                     ? "SURVIVES: q2 residual is CODEC-PATH-dominated at this "
                                                       "tile width; mirror proceeds only with q2 unpack priced"
                                                     : "TIE-BAND (q3-shaped): proceed with measured r + in-cell rho; "
                                                       "unpack stays priced as its own question");
        std::printf("215-VERDICT M=%4d A_ms/tile=%.5f C_ms/tile=%.5f r_CA=%.4f r_BA=%.4f rho=%.3f "
                    "rule=[<=1.15 COLLAPSE | >=2.50 SURVIVES | tie] verdict=[%s]\n",
                    m, qa / tiles, qc / tiles, r, rBA, rho, verdict.c_str());
    }
    std::printf("215 CELL DONE\n");
    return 0;
}
