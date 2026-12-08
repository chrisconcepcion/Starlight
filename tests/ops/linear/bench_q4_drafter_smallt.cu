#include "ops/linear/q4/q4_gateup_rows32.cuh"
#include "ops/linear/q4/q4_rowsplit_gemm_simt.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;
namespace opsns  = starlight::ops;

using SimtC8 = detail::Q4RowSplitSimtGemmSchedule<8, 8, 16, 3, opsns::Cache::ca, 1>;
using SimtC4 = detail::Q4RowSplitSimtGemmSchedule<8, 4, 16, 3, opsns::Cache::ca, 1>;

constexpr int kGroupK     = 64;
constexpr int kCodeBytes  = 32;
constexpr int kScaleBytes = 2;

struct Shape {
    int n;
    int k;
    int calls;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {17408, 5120, 10, "mlp gate/up (2 x 5 blocks)"},
    {5120, 17408, 5, "mlp down"},
    {5120, 25600, 1, "fc (feature fuse)"},
    {4096, 5120, 5, "attn q"},
    {5120, 4096, 5, "attn o"},
    {1024, 5120, 10, "attn k/v (control: already MMA-served)"},
};

std::size_t plane_bytes(int rows, int k) {
    const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
    return groups * (kCodeBytes + kScaleBytes);
}

void fill_weights(std::vector<std::uint8_t>& codes, std::vector<std::uint16_t>& scales,
                  std::mt19937& rng) {
    for (auto& b : codes) { b = static_cast<std::uint8_t>(rng()); }
    for (auto& s : scales) {
        const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
        s = __half_as_ushort(__float2half_rn(f));
    }
}

void fill_x(std::vector<__nv_bfloat16>& xh, std::mt19937& rng) {
    for (auto& v : xh) {
        v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
    }
}

template <class Call>
float steady_ms(const Call& call, int iters) {
    for (int i = 0; i < 3; ++i) { call(); }
    cudaDeviceSynchronize();
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    cudaEventRecord(beg);
    for (int i = 0; i < iters; ++i) { call(); }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, beg, end);
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    return ms;
}

int g_red = 0;

long long bitdiff(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    long long diffs = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 2) != 0) { ++diffs; }
    }
    return diffs;
}

double oracle_max_rel_err(const std::vector<std::uint8_t>& codes,
                          const std::vector<std::uint16_t>& scales,
                          const std::vector<__nv_bfloat16>& xh,
                          const std::vector<__nv_bfloat16>& out, int rows, int k, int t) {
    const std::size_t gpr = static_cast<std::size_t>(k) / kGroupK;
    double worst          = 0.0;
    for (int c = 0; c < t; ++c) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            const std::uint8_t* row_codes =
                codes.data() + static_cast<std::size_t>(r) * gpr * kCodeBytes;
            const std::uint16_t* row_scales = scales.data() + static_cast<std::size_t>(r) * gpr;
            for (std::size_t g = 0; g < gpr; ++g) {
                const double scale = __half2float(__ushort_as_half(row_scales[g]));
                const std::uint8_t* gcodes = row_codes + g * kCodeBytes;
                const std::size_t xbase    = static_cast<std::size_t>(c) * k + g * kGroupK;
                double gsum                = 0.0;
                for (int i = 0; i < kGroupK; ++i) {
                    const std::uint8_t packed = gcodes[i / 2];
                    const int q  = (i % 2 == 0) ? (packed & 0x0fu) : (packed >> 4);
                    const int qs = (q ^ 0x08) - 0x08;
                    gsum += static_cast<double>(qs) *
                            static_cast<double>(__bfloat162float(xh[xbase + i]));
                }
                acc += scale * gsum;
            }
            const double got = static_cast<double>(
                __bfloat162float(out[static_cast<std::size_t>(c) * rows + r]));
            const double e = std::fabs(got - acc) / std::max(1.0, std::fabs(acc));
            worst          = std::max(worst, e);
        }
    }
    return worst;
}

template <class Schedule, bool Full>
void launch_simt_sched(const __nv_bfloat16* x, const std::uint8_t* c, const std::uint8_t* s,
                       __nv_bfloat16* o, int rows, int k, int t) {
    const dim3 grid(static_cast<unsigned>((rows + Schedule::kRowsPerCta - 1) / Schedule::kRowsPerCta),
                    static_cast<unsigned>((t + Schedule::kColsPerTile - 1) / Schedule::kColsPerTile),
                    1u);
    detail::q4_rowsplit_gemm_simt_kernel<Schedule, Full>
        <<<grid, Schedule::kThreads, 0, 0>>>(x, c, s, o, nullptr, rows, 0, rows, k, t, k);
}

void launch_simt(const __nv_bfloat16* x, const std::uint8_t* c, const std::uint8_t* s,
                 __nv_bfloat16* o, int rows, int k, int t) {
    if (t <= 4) {
        const bool full = (rows % SimtC4::kRowsPerCta) == 0 &&
                          ((k / kGroupK) % SimtC4::kGroupsPerStage) == 0 && (t % SimtC4::kColsPerTile) == 0;
        full ? launch_simt_sched<SimtC4, true>(x, c, s, o, rows, k, t)
             : launch_simt_sched<SimtC4, false>(x, c, s, o, rows, k, t);
    } else {
        const bool full = (rows % SimtC8::kRowsPerCta) == 0 &&
                          ((k / kGroupK) % SimtC8::kGroupsPerStage) == 0 && (t % SimtC8::kColsPerTile) == 0;
        full ? launch_simt_sched<SimtC8, true>(x, c, s, o, rows, k, t)
             : launch_simt_sched<SimtC8, false>(x, c, s, o, rows, k, t);
    }
}

template <int K, int T>
void launch_mma16_kt(const __nv_bfloat16* x, const std::uint8_t* c, const std::uint8_t* s,
                     __nv_bfloat16* o, int rows) {
    using Geo = detail::Q4SmallTMmaServeGeometry<K>;
    const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{o, static_cast<std::int64_t>(rows)};
    detail::q4_small_t_mma_kernel<Geo, 8, T>
        <<<rows / detail::Q4DraftSmallTSchedule::kRowsPerCta, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
            x, c, s, o, ep);
}

template <int K, int T>
void launch_mma32_kt(const __nv_bfloat16* x, const std::uint8_t* c, const std::uint8_t* s,
                     __nv_bfloat16* o, int rows) {
    using Geo = detail::Q4SmallTMmaServeGeometry<K>;
    const detail::Q4SmallTMmaRuntimeRowsEpilogue ep{o, static_cast<std::int64_t>(rows)};
    detail::q4_gateup_rows32_kernel<Geo, 8, T>
        <<<rows / detail::Q4GateUpRows32Schedule::kRowsPerCta, detail::Q4DraftSmallTSchedule::kThreads, 0, 0>>>(
            x, c, s, ep);
}

template <int K>
bool launch_mma_k(int arm, const __nv_bfloat16* x, const std::uint8_t* c, const std::uint8_t* s,
                  __nv_bfloat16* o, int rows, int t) {
    switch (t) {
    case 4: arm == 1 ? launch_mma16_kt<K, 4>(x, c, s, o, rows) : launch_mma32_kt<K, 4>(x, c, s, o, rows); return true;
    case 8: arm == 1 ? launch_mma16_kt<K, 8>(x, c, s, o, rows) : launch_mma32_kt<K, 8>(x, c, s, o, rows); return true;
    default: return false;
    }
}

bool launch_arm(int arm, const __nv_bfloat16* x, const std::uint8_t* c, const std::uint8_t* s,
                __nv_bfloat16* o, int rows, int k, int t) {
    if (arm == 0) { launch_simt(x, c, s, o, rows, k, t); return true; }
    if (arm == 2 && (rows % 32) != 0) { return false; }
    switch (k) {
    case 4096:  return launch_mma_k<4096>(arm, x, c, s, o, rows, t);
    case 5120:  return launch_mma_k<5120>(arm, x, c, s, o, rows, t);
    case 17408: return launch_mma_k<17408>(arm, x, c, s, o, rows, t);
    case 25600: return launch_mma_k<25600>(arm, x, c, s, o, rows, t);
    default: return false;
    }
}

const char* kArmName[3] = {"SIMT", "MMA16", "MMA32"};

}

int main(int argc, char** argv) {
    int device       = 0;
    int reps         = 6;
    int t            = 8;
    bool oracle_only = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rates") { oracle_only = false; }
        else if (a == "--oracle-only") { oracle_only = true; }
        else if (a == "--device" && i + 1 < argc) { device = std::atoi(argv[++i]); }
        else if (a == "--reps" && i + 1 < argc) { reps = std::atoi(argv[++i]); }
        else if (a == "--t" && i + 1 < argc) { t = std::atoi(argv[++i]); }
    }
    if (t != 4 && t != 8) { std::printf("RED unsupported --t %d (4 or 8)\n", t); return 1; }
    if (cudaSetDevice(device) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    std::printf("DEV %d %s SMs=%d L2=%.1f MiB T=%d\n", device, prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20), t);
    std::fflush(stdout);

    std::mt19937 rng(314159u);

    for (const Shape& sh : kShapes) {
        const int rows = sh.n, k = sh.k;
        if (rows % 16 != 0 || k % 512 != 0) {
            std::printf("RED shape %dx%d violates the small-t laws (16|rows, 512|k)\n", rows, k);
            return 1;
        }
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
        std::vector<std::uint8_t> codes(groups * kCodeBytes);
        std::vector<std::uint16_t> scales(groups);
        fill_weights(codes, scales, rng);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
        fill_x(xh, rng);

        void *w = nullptr, *x = nullptr;
        if (cudaMalloc(&w, plane_bytes(rows, k) + 256) != cudaSuccess ||
            cudaMalloc(&x, xh.size() * 2) != cudaSuccess) {
            std::printf("OOM\n");
            return 1;
        }
        cudaMemcpy(w, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(w) + codes.size(), scales.data(), scales.size() * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        const auto* cp = static_cast<const std::uint8_t*>(w);
        const auto* sp = cp + codes.size();

        std::vector<__nv_bfloat16> outs[3];
        bool ran[3] = {false, false, false};
        for (int arm = 0; arm < 3; ++arm) {
            void* o = nullptr;
            const std::size_t obytes = static_cast<std::size_t>(rows) * t * 2;
            cudaMalloc(&o, obytes);
            cudaMemset(o, 0xEE, obytes);
            ran[arm] = launch_arm(arm, xp, cp, sp, static_cast<__nv_bfloat16*>(o), rows, k, t);
            if (ran[arm]) {
                if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                    std::printf("RED %s %dx%d T=%d: launch/run error: %s\n", kArmName[arm], rows, k, t,
                                cudaGetErrorString(cudaGetLastError()));
                    return 1;
                }
                outs[arm].resize(static_cast<std::size_t>(rows) * t);
                cudaMemcpy(outs[arm].data(), o, obytes, cudaMemcpyDeviceToHost);
            }
            cudaFree(o);
        }
        std::size_t zeros = 0;
        const __nv_bfloat16 z = __float2bfloat16_rn(0.f);
        for (const auto& v : outs[0]) { zeros += (std::memcmp(&v, &z, 2) == 0) ? 1 : 0; }
        const double zf = static_cast<double>(zeros) / outs[0].size();
        if (zf > 0.05) {
            std::printf("RED %s %dx%d: nonzero-witness FAILED (zero frac %.4f) — blind cell\n", sh.tag, rows, k, zf);
            ++g_red;
        }
        double err[3] = {0, 0, 0};
        for (int arm = 0; arm < 3; ++arm) {
            if (!ran[arm]) { continue; }
            err[arm] = oracle_max_rel_err(codes, scales, xh, outs[arm], rows, k, t);
            if (err[arm] >= 0.02) { ++g_red; }
        }
        std::printf("ORACLE %-38s %5dx%-5d T=%d: fp64 rel err SIMT=%.5f MMA16=%.5f MMA32=%s%.5f | "
                    "cross-arm bitdiff SIMT~MMA16=%lld/%zu MMA16~MMA32=%s%lld  %s\n",
                    sh.tag, rows, k, t, err[0], err[1], ran[2] ? "" : "n/a:", ran[2] ? err[2] : 0.0,
                    bitdiff(outs[0], outs[1]), outs[0].size(), ran[2] ? "" : "n/a:",
                    ran[2] ? bitdiff(outs[1], outs[2]) : 0LL,
                    (err[0] < 0.02 && err[1] < 0.02 && (!ran[2] || err[2] < 0.02)) ? "GREEN" : "RED");
        std::fflush(stdout);
        cudaFree(w);
        cudaFree(x);
    }
    if (g_red != 0) {
        std::printf("NUMERICS RED (%d) — rates suppressed (numerics are the first verdict)\n", g_red);
        return 1;
    }
    if (oracle_only) {
        std::printf("DONE bench_q4_drafter_smallt (oracle-only) GREEN\n");
        return 0;
    }

    const std::size_t l2     = static_cast<std::size_t>(prop.l2CacheSize);
    const std::size_t target = std::max<std::size_t>(16 * l2, 512u << 20);
    double sum_us[3]         = {0, 0, 0};
    for (const Shape& sh : kShapes) {
        const int rows = sh.n, k = sh.k;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / kGroupK);
        const std::size_t wsize  = groups * (kCodeBytes + kScaleBytes) + 256;
        const int nbuf           = static_cast<int>(std::max<std::size_t>(2, (target + wsize - 1) / wsize));
        void *x = nullptr, *o = nullptr;
        cudaMalloc(&x, static_cast<std::size_t>(k) * t * 2);
        cudaMalloc(&o, static_cast<std::size_t>(rows) * t * 2);
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * t);
        fill_x(xh, rng);
        cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const auto* xp = static_cast<const __nv_bfloat16*>(x);
        auto* op       = static_cast<__nv_bfloat16*>(o);

        std::vector<void*> wbufs(nbuf, nullptr);
        std::vector<std::uint8_t> codes(groups * kCodeBytes);
        std::vector<std::uint16_t> scales(groups);
        for (int b = 0; b < nbuf; ++b) {
            if (cudaMalloc(&wbufs[b], wsize) != cudaSuccess) {
                std::printf("OOM weight buffer %d/%d (allocator is the gate)\n", b, nbuf);
                return 1;
            }
            fill_weights(codes, scales, rng);
            cudaMemcpy(wbufs[b], codes.data(), codes.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(static_cast<std::uint8_t*>(wbufs[b]) + codes.size(), scales.data(),
                       scales.size() * 2, cudaMemcpyHostToDevice);
        }
        const double ws_gb = nbuf * static_cast<double>(plane_bytes(rows, k)) / 1e9;
        const bool arm2_ok = (rows % 32) == 0;
        auto cycle = [&](int arm) {
            return steady_ms(
                [&] {
                    for (int b = 0; b < nbuf; ++b) {
                        const auto* c = static_cast<const std::uint8_t*>(wbufs[b]);
                        launch_arm(arm, xp, c, c + groups * kCodeBytes, op, rows, k, t);
                    }
                },
                1);
        };
        for (int arm = 0; arm < 3; ++arm) { if (arm != 2 || arm2_ok) { cycle(arm); } }
        cudaDeviceSynchronize();
        std::vector<double> gbs[3];
        for (int rep = 0; rep < reps; ++rep) {
            for (int arm = 0; arm < 3; ++arm) {
                if (arm == 2 && !arm2_ok) { continue; }
                gbs[arm].push_back(ws_gb / (cycle(arm) / 1e3));
            }
        }
        auto med = [](std::vector<double> v) {
            if (v.empty()) { return 0.0; }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double m[3] = {med(gbs[0]), med(gbs[1]), med(gbs[2])};
        const double pb   = static_cast<double>(plane_bytes(rows, k));
        double us[3];
        for (int a = 0; a < 3; ++a) { us[a] = m[a] > 0 ? pb / (m[a] * 1e9) * 1e6 : 0.0; }
        std::printf("RATE %-38s %5dx%-5d T=%d nbuf=%d ws=%.2fGB | GB/s SIMT=%.1f MMA16=%.1f MMA32=%s%.1f"
                    " | us SIMT=%.1f MMA16=%.1f MMA32=%.1f | MMA16/SIMT=%.3f MMA32/SIMT=%.3f x%d/round\n",
                    sh.tag, rows, k, t, nbuf, ws_gb, m[0], m[1], arm2_ok ? "" : "n/a:", m[2], us[0],
                    us[1], us[2], m[1] / m[0], m[2] > 0 ? m[2] / m[0] : 0.0, sh.calls);
        std::fflush(stdout);
        for (int a = 0; a < 3; ++a) {
            const int best = (a == 2 && !arm2_ok) ? 0 : 1;
            (void)best;
            sum_us[a] += (us[a] > 0 ? us[a] : us[1]) * sh.calls;
        }
        for (void* w : wbufs) { cudaFree(w); }
        cudaFree(x);
        cudaFree(o);
    }
    std::printf("ROUND-SUM (all drafter q4 GEMMs, calls/round weighted): SIMT=%.1f us MMA16=%.1f us "
                "MMA32(or MMA16 where n%%32!=0)=%.1f us  -> saving MMA16 %.1f us, MMA32 %.1f us\n",
                sum_us[0], sum_us[1], sum_us[2], sum_us[0] - sum_us[1], sum_us[0] - sum_us[2]);
    std::printf("DONE bench_q4_drafter_smallt (oracle-class swap; serve acceptance is the decider)\n");
    return 0;
}
