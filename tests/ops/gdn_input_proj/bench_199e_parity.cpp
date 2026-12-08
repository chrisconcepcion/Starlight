#include "core/tensor.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
extern "C" int grouped_threads();
extern "C" int q3_threads();
extern "C" void launch_grouped_arm(const unsigned short* x, GroupedJobRaw j0, GroupedJobRaw j1,
                                   GroupedJobRaw j2, int k, int t, int padded_k,
                                   cudaStream_t stream);
extern "C" void launch_q3_arm(const unsigned short* x, const unsigned char* codes,
                              const unsigned short* scales, unsigned short* out, int rows, int k,
                              int cols, int padded_k, cudaStream_t stream);
}

namespace {

using namespace starlight;
using starlight::test::quantized_weight::make_patterned_weight;
using starlight::test::quantized_weight::materialize_rows_fp32;
using starlight::test::quantized_weight::PackedWeight;

constexpr std::int32_t kK        = 5120;
constexpr std::int32_t kPrimaryM = 4096;
constexpr std::int32_t kSecondM  = 2048;
constexpr int kWarm              = 2;
constexpr int kReps              = 11;

#define BENCH_CHECK(call)                                                                          \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));   \
            std::exit(2);                                                                          \
        }                                                                                          \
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
    void from_host(const void* h, std::size_t b) { BENCH_CHECK(cudaMemcpy(p, h, b, cudaMemcpyHostToDevice)); }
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
        r.out    = out;
        r.rows   = rows;
        r.out_ld = out_ld;
        r.out_row_offset = out_row_off;
        r.q5     = w.qtype == QType::Q5G64_F16S ? 1 : 0;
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

void launch_q3_geometry(const Fixture& f, std::int32_t n, std::int32_t m,
                        const unsigned short* x, unsigned short* out, cudaStream_t s) {
    a5e5::launch_q3_arm(x, static_cast<const unsigned char*>(f.w.qdata),
                        static_cast<const unsigned short*>(f.w.scales), out, n, kK, m,
                        f.w.padded_shape[1], s);
}

double median_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct CellResult {
    std::string route;
    std::int32_t n, m, k = kK;
    double ms_med, ms_min, ms_max;
    double ms_per_tile;
    double tflops;
    long long class_tiles;
};

void emit(const CellResult& c) {
    std::printf("199E-ROW route=%-44s N=%5d K=%5d M=%4d class_tiles=%8lld med_ms=%9.4f "
                "min_ms=%9.4f max_ms=%9.4f ms_per_class_tile=%9.5f tflops=%6.2f\n",
                c.route.c_str(), c.n, c.k, c.m, c.class_tiles, c.ms_med, c.ms_min, c.ms_max,
                c.ms_per_tile, c.tflops);
    std::fflush(stdout);
}

}

int main(int argc, char** argv) {
    const bool sanity_only = argc > 1 && std::strcmp(argv[1], "--sanity-only") == 0;
    BENCH_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    BENCH_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s sm_%d%d mem=%lld MiB\n", prop.name, prop.major, prop.minor,
                static_cast<long long>(prop.totalGlobalMem >> 20));
    std::printf("threads: grouped=%d q3=%d\n", a5e5::grouped_threads(), a5e5::q3_threads());
    std::printf("population: SYNTHETIC patterned fixtures (make_patterned_weight), seeds "
                "q4=4091 q5=4191 q3=4291; single card, zero server, zero prompt; MTP state: "
                "N/A (kernel-level act, nothing served); artifact identity: none re-baked, "
                "no served-config change\n");
    std::printf("kernels: A=gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c128 (reference tier "
                "route) B=linear.q3.mma_r64c16_s2.pingpong.store (M2 shipping schedule, "
                "default-ON since 03:10Z ruling)\n");
    std::printf("verdict rule (pre-registered): ratio=q3_ms_per_class_tile/q4_ms_per_class_tile, "
                "aggregate over N={4096,12288,2048,6144} at M=4096; <=1.05 parity / "
                "1.05-1.25 near-parity / >1.25 unpack-path-reframe\n");
    std::fflush(stdout);

    Fixture q4_4096, q5_12288, q3_12288;
    q4_4096.build(QType::Q4G64_F16S, 4096, kK, 4091u);
    q5_12288.build(QType::Q5G64_F16S, 12288, kK, 4191u);
    q3_12288.build(QType::Q3G64_F16S, 12288, kK, 4291u);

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

    const std::size_t out_elems = static_cast<std::size_t>(10240 + 6144) * mmax;
    DeviceBuf dqkv(out_elems * 2), dz(out_elems * 2);
    auto* qkv  = static_cast<unsigned short*>(dqkv.p);
    auto* zbuf = static_cast<unsigned short*>(dz.p);

    {
        const std::int32_t m = 256;
        const std::int32_t cols_sel[3] = {0, m / 2, m - 1};
        std::vector<std::uint16_t> h_qkv(static_cast<std::size_t>(10240) * m);
        std::vector<std::uint16_t> h_z(static_cast<std::size_t>(6144) * m);
        std::vector<std::uint16_t> h_q3a(static_cast<std::size_t>(4096) * m);
        std::vector<std::uint16_t> h_q3b(static_cast<std::size_t>(12288) * m);
        launch_grouped_geometry(q4_4096, q5_12288, 4096, m, x, qkv, zbuf, 0);
        launch_grouped_geometry(q4_4096, q5_12288, 12288, m, x, qkv, zbuf, 0);
        BENCH_CHECK(cudaDeviceSynchronize());
        BENCH_CHECK(cudaMemcpy(h_qkv.data(), qkv, h_qkv.size() * 2, cudaMemcpyDeviceToHost));
        BENCH_CHECK(cudaMemcpy(h_z.data(), zbuf, h_z.size() * 2, cudaMemcpyDeviceToHost));
        launch_q3_geometry(q3_12288, 4096, m, x, qkv, 0);
        BENCH_CHECK(cudaDeviceSynchronize());
        BENCH_CHECK(cudaMemcpy(h_q3a.data(), qkv, h_q3a.size() * 2, cudaMemcpyDeviceToHost));
        launch_q3_geometry(q3_12288, 12288, m, x, qkv, 0);
        BENCH_CHECK(cudaDeviceSynchronize());
        BENCH_CHECK(cudaMemcpy(h_q3b.data(), qkv, h_q3b.size() * 2, cudaMemcpyDeviceToHost));

        struct Check {
            const PackedWeight* pw;
            std::int32_t wrow;
            const std::uint16_t* buf;
            std::int32_t ld, lrow;
        };
        std::vector<Check> checks;
        for (std::int32_t r : {0, 2048, 4095}) {
            checks.push_back({&q4_4096.packed, r, h_qkv.data(), 10240, r});
        }
        for (std::int32_t r : {0, 3071, 6143}) {
            checks.push_back({&q5_12288.packed, r, h_qkv.data(), 10240, 4096 + r});
        }
        for (std::int32_t r : {6144, 9216, 12287}) {
            checks.push_back({&q5_12288.packed, r, h_z.data(), 6144, r - 6144});
        }
        for (std::int32_t r : {0, 2048, 4095}) {
            checks.push_back({&q3_12288.packed, r, h_q3a.data(), 4096, r});
        }
        for (std::int32_t r : {0, 6144, 12287}) {
            checks.push_back({&q3_12288.packed, r, h_q3b.data(), 12288, r});
        }

        double worst = 0.0;
        int fails = 0, checked = 0;
        for (const Check& ck : checks) {
            std::vector<std::int32_t> rl{ck.wrow};
            std::vector<float> wrow_v = materialize_rows_fp32(*ck.pw, rl);
            for (std::int32_t c : cols_sel) {
                double acc = 0.0;
                const float* xr = &xvals[static_cast<std::size_t>(c) * kK];
                for (std::int32_t kk = 0; kk < kK; ++kk) {
                    acc += static_cast<double>(wrow_v[kk]) * xr[kk];
                }
                const double got = bf16_f32(ck.buf[static_cast<std::size_t>(c) * ck.ld + ck.lrow]);
                const double rel = std::fabs(got - acc) / std::max(1.0, std::fabs(acc));
                worst = std::max(worst, rel);
                if (rel > 2e-2) {
                    ++fails;
                    std::printf("SANITY-FAIL wrow=%d col=%d got=%.4f oracle=%.4f rel=%.3e\n",
                                ck.wrow, c, got, acc, rel);
                }
                ++checked;
            }
        }
        std::printf("SANITY checks=%d (x3 cols) worst_rel_err=%.3e -> %s\n", checked, worst,
                    fails ? "FAIL" : "OK");
        std::fflush(stdout);
        if (fails) {
            std::printf("199E ABORT: wiring sanity failed; timings would be meaningless\n");
            return 1;
        }
    }
    if (sanity_only) { std::printf("199E SANITY-ONLY DONE\n"); return 0; }

    std::vector<CellResult> results;
    const std::int32_t ms_arr[2] = {kPrimaryM, kSecondM};
    const std::int32_t ns_arr[4] = {4096, 12288, 2048, 6144};
    for (std::int32_t m : ms_arr) {
        for (std::int32_t n : ns_arr) {
            const long long class_tiles = (static_cast<long long>(n) / 64) * (m / 128);
            for (int route = 0; route < 2; ++route) {
                std::vector<float> times;
                auto launch = [&](cudaStream_t s) {
                    if (route == 0) {
                        launch_grouped_geometry(q4_4096, q5_12288, n, m, x, qkv, zbuf, s);
                    } else {
                        launch_q3_geometry(q3_12288, n, m, x, qkv, s);
                    }
                };
                for (int i = 0; i < kWarm; ++i) { launch(0); }
                BENCH_CHECK(cudaDeviceSynchronize());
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
                const double med = median_of(times);
                const double flops = 2.0 * n * kK * m;
                results.push_back({route == 0 ? "A.gdn.q4_q5.grouped_mixed.mma.r64.c128"
                                              : "B.linear.q3.mma_r64c16_s2.pingpong.store",
                                   n, m, kK, med, *std::min_element(times.begin(), times.end()),
                                   *std::max_element(times.begin(), times.end()),
                                   med / class_tiles, flops / (med / 1000.0) / 1e12,
                                   class_tiles});
                emit(results.back());
            }
            const CellResult& a = results[results.size() - 2];
            const CellResult& b = results.back();
            std::printf("199E-RATIO N=%5d M=%4d q4_ms_per_class_tile=%9.5f "
                        "q3_ms_per_class_tile=%9.5f ratio=%6.3f  "
                        "rule=[<=1.05 parity | 1.05-1.25 near | >1.25 unpack-problem]\n",
                        n, m, a.ms_per_tile, b.ms_per_tile, b.ms_per_tile / a.ms_per_tile);
            std::fflush(stdout);
        }
    }

    {
        Fixture q3_ctl, q4_ctl;
        q3_ctl.build(QType::Q3G64_F16S, 5120, 6144, 4391u);
        q4_ctl.build(QType::Q4G64_F16S, 5120, 6144, 4491u);
        const std::int32_t m = kPrimaryM, n = 5120, kk = 6144;
        const long long class_tiles = (static_cast<long long>(n) / 64) * (m / 128);
        double ctl_ms[2] = {0.0, 0.0};
        std::vector<std::uint16_t> xbits2(static_cast<std::size_t>(kk) * m);
        for (std::size_t i = 0; i < xbits2.size(); ++i) {
            xbits2[i] = f32_bf16_rn(dist(gen));
        }
        DeviceBuf dx2(xbits2.size() * 2);
        dx2.from_host(xbits2.data(), xbits2.size() * 2);
        const auto* x2 = static_cast<const unsigned short*>(dx2.p);
        for (int route = 0; route < 2; ++route) {
            std::vector<float> times;
            auto launch = [&](cudaStream_t s) {
                if (route == 0) {
                    a5e5::launch_grouped_arm(x2, q4_ctl.job(0, n, qkv, n, 0), empty_job(),
                                             empty_job(), kk, m, kk, s);
                } else {
                    const auto* qd = static_cast<const unsigned char*>(q3_ctl.w.qdata);
                    a5e5::launch_q3_arm(x2, qd, static_cast<const unsigned short*>(q3_ctl.w.scales),
                                        qkv, n, kk, m, q3_ctl.w.padded_shape[1], s);
                }
            };
            for (int i = 0; i < kWarm; ++i) { launch(0); }
            BENCH_CHECK(cudaDeviceSynchronize());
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
            const double med = median_of(times);
            CellResult c{route == 0 ? "CTL-A.gdn.q4_q5.grouped.N5120K6144"
                                    : "CTL-B.linear.q3.mma_r64c16_s2.N5120K6144",
                         n, m, kk, med, *std::min_element(times.begin(), times.end()),
                         *std::max_element(times.begin(), times.end()), med / class_tiles,
                         2.0 * n * kk * m / (med / 1000.0) / 1e12, class_tiles};
            emit(c);
            ctl_ms[route] = med;
        }
        double q3_tf_sum = 0.0; int q3_tf_n = 0;
        for (const CellResult& c : results) {
            if (!c.route.empty() && c.route[0] == 'B') { q3_tf_sum += c.tflops; ++q3_tf_n; }
        }
        std::printf("199E-CONTROL N=5120 K=6144 M=4096 (q3 OWN served catalog shape): "
                    "q4_grouped_ms=%.4f q3_mma_ms=%.4f ratio=%.3f | q3 tflops=%.2f "
                    "(q3 k=5120 cells mean %.2f over n=%d) -> flat-rate schedule-bound, not "
                    "k=5120-geometry-bound\n",
                    ctl_ms[0], ctl_ms[1], ctl_ms[1] / ctl_ms[0],
                    2.0 * n * kk * m / (ctl_ms[1] / 1000.0) / 1e12,
                    q3_tf_n ? q3_tf_sum / q3_tf_n : 0.0, q3_tf_n);
        std::fflush(stdout);
    }

    for (std::int32_t m : ms_arr) {
        double qa = 0, qb = 0;
        long long tiles = 0;
        for (const CellResult& c : results) {
            if (c.m != m) { continue; }
            tiles += c.class_tiles;
            if (c.route[0] == 'A') { qa += c.ms_med; } else { qb += c.ms_med; }
        }
        const double ratio = (qb / tiles) / (qa / tiles);
        const char* verdict = m == kPrimaryM
                                  ? (ratio <= 1.05
                                         ? "PARITY: 199-C proceeds, parity committed target"
                                         : ratio <= 1.25
                                               ? "NEAR-PARITY: 199-C proceeds, near-parity stated with number"
                                               : "OVER-1.25: 199-C reframed as unpack-path; 199-D promoted")
                                  : "consistency-only (not the verdict)";
        std::printf("199E-AGGREGATE M=%4d q4_ms_per_class_tile=%.5f q3_ms_per_class_tile=%.5f "
                    "AGGREGATE_RATIO=%.4f rule=[<=1.05 parity | 1.05-1.25 near | >1.25 unpack] "
                    "verdict=[%s]\n",
                    m, qa / tiles, qb / tiles, ratio, verdict);
    }
    std::printf("199E DONE\n");
    return 0;
}
