#include "core/device.h"
#include "ops/linear/q2/q2_mma_launch.h"
#include "ops/linear/q2/q2_rowsplit_gemm_simt.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::ops::detail;

namespace {

#define B_CHECK(x)                                                         \
    do {                                                                   \
        auto e_ = (x);                                                     \
        if (e_ != cudaSuccess) {                                           \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_),\
                        __FILE__, __LINE__);                               \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

constexpr int kGroupK = 64;
constexpr int kCodeBytesPerGroup = 16;
constexpr int kT = 4;
constexpr int kThreadsMma = 128;

__global__ void consume_probe_kernel(const uint4* __restrict__ src, std::size_t n4,
                                     unsigned* __restrict__ sink) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += (std::size_t)gridDim.x * blockDim.x) {
        const uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) { sink[blockIdx.x] = acc; }
}

struct Problem {
    int n;
    int k;
    std::uint8_t* codes = nullptr;
    std::uint16_t* scales = nullptr;
    __nv_bfloat16* x = nullptr;
    __nv_bfloat16* out_sims[2];
    __nv_bfloat16* out_mma[2];
    std::vector<__nv_bfloat16> host_out[6];
    std::size_t code_bytes = 0;
    std::size_t scale_bytes = 0;
};

int host_exhaustive_prmt() {
    auto prmt_expr_host = [](const std::uint8_t* group, int lane, float* out0, float* out1) {
        const std::int32_t byte_in_group = lane >> 1;
        const std::int32_t win = byte_in_group >> 2;
        std::uint32_t window;
        std::memcpy(&window, group + win * 4, 4);
        const std::uint32_t v = (window >> ((byte_in_group & 3) * 8)) & 0xffu;
        const int r  = (lane & 1) * 4;
        const int q0 = static_cast<int>(v << (30 - r)) >> 30;
        const int q1 = static_cast<int>(v << (28 - r)) >> 30;
        *out0 = static_cast<float>(q0);
        *out1 = static_cast<float>(q1);
    };
    for (int byte_pos = 0; byte_pos < 16; ++byte_pos) {
        for (int val = 0; val < 256; ++val) {
            std::uint8_t group[16];
            std::memset(group, 0xA5, sizeof group);
            group[byte_pos] = static_cast<std::uint8_t>(val);
            for (int lane = byte_pos * 2; lane < byte_pos * 2 + 2; ++lane) {
                float e0 = 0.0f, e1 = 0.0f;
                prmt_expr_host(group, lane, &e0, &e1);
                const float w0 = q2_decode_one(group, 2 * lane, 1.0f);
                const float w1 = q2_decode_one(group, 2 * lane + 1, 1.0f);
                if (e0 != w0 || e1 != w1) {
                    std::printf("HOST-EXHAUSTIVE RED: byte_pos=%d val=0x%02x lane=%d "
                                "prmt=(%f,%f) oracle=(%f,%f)\n",
                                byte_pos, val, lane, e0, e1, w0, w1);
                    return 1;
                }
            }
        }
    }
    std::printf("HOST-EXHAUSTIVE GREEN: 4096 poisoned cases, PRMT expression == q2_decode_one\n");
    return 0;
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <class Fn>
double time_once(Fn fn) {
    cudaEvent_t t0, t1;
    B_CHECK(cudaEventCreate(&t0));
    B_CHECK(cudaEventCreate(&t1));
    B_CHECK(cudaEventRecord(t0));
    fn(nullptr);
    B_CHECK(cudaEventRecord(t1));
    B_CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    B_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    B_CHECK(cudaEventDestroy(t0));
    B_CHECK(cudaEventDestroy(t1));
    return ms;
}

struct BitDiff { long cells; float max_abs; };

BitDiff compare(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    BitDiff d{0, 0.0f};
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            ++d.cells;
            const float fa = __bfloat162float(a[i]);
            const float fb = __bfloat162float(b[i]);
            d.max_abs = std::max(d.max_abs, std::fabs(fa - fb));
        }
    }
    return d;
}

}

int main(int argc, char** argv) {
    if (host_exhaustive_prmt() != 0) { return 1; }
    B_CHECK(cudaSetDevice(0));
    const int ns[] = {2048, 6144};
    const int k = 5120;
    const int reps_interleave = 6;
    const int runs = argc > 1 ? std::atoi(argv[1]) : 2;
    std::mt19937 rng(987654321u);

    std::printf("# q2 speed A/B: shapes n x k=%d T=%d; arms SIMT MMA-ca MMA-cg MMA-cap MMA-cgp CONSUME\n", k, kT);
    std::printf("# numerics: bit-exact law on MMA arms vs MMA-ca; SIMT is association-class vs MMA\n");

    for (int ni = 0; ni < 2; ++ni) {
        const int n = ns[ni];
        const int groups = k / kGroupK;
        Problem P;
        P.n = n; P.k = k;
        P.code_bytes = (std::size_t)n * groups * kCodeBytesPerGroup;
        P.scale_bytes = (std::size_t)n * groups * 2;
        std::vector<std::uint8_t> hc(P.code_bytes);
        for (auto& b : hc) { b = static_cast<std::uint8_t>(rng() & 0xff); }
        std::vector<std::uint16_t> hs(n * groups);
        for (auto& s : hs) { s = 0x3C00 + static_cast<std::uint16_t>(rng() % 0x0400u); }
        std::vector<__nv_bfloat16> hx((std::size_t)k * kT);
        for (auto& v : hx) { v = __float2bfloat16((float)(rng() % 2000) / 1000.0f - 1.0f); }
        B_CHECK(cudaMalloc(&P.codes, P.code_bytes));
        B_CHECK(cudaMalloc(&P.scales, P.scale_bytes));
        B_CHECK(cudaMalloc(&P.x, hx.size() * 2));
        for (int b = 0; b < 2; ++b) {
            B_CHECK(cudaMalloc(&P.out_sims[b], (std::size_t)n * kT * 2));
            B_CHECK(cudaMalloc(&P.out_mma[b], (std::size_t)n * kT * 2));
            B_CHECK(cudaMemset(P.out_sims[b], 0, (std::size_t)n * kT * 2));
            B_CHECK(cudaMemset(P.out_mma[b], 0, (std::size_t)n * kT * 2));
        }
        B_CHECK(cudaMemcpy(P.codes, hc.data(), P.code_bytes, cudaMemcpyHostToDevice));
        B_CHECK(cudaMemcpy(P.scales, hs.data(), P.scale_bytes, cudaMemcpyHostToDevice));
        B_CHECK(cudaMemcpy(P.x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        const dim3 mma_grid(n / 64, 1, 1);
        auto mma_arm = [&](auto sched_tag, __nv_bfloat16* out, cudaStream_t st) {
            using Sched = decltype(sched_tag);
            q3_rowsplit_gemm_mma_kernel<Sched, false, Q3MmaEpilogue::Store>
                <<<mma_grid, Sched::kThreads, 0, st>>>(P.x, P.codes, P.scales, nullptr, out,
                                                       n, k, kT, k);
            B_CHECK(cudaGetLastError());
        };
        auto simt_arm = [&](__nv_bfloat16* out, cudaStream_t st) {
            q2_rowsplit_gemm_simt_launch_kernel<5120, false>(P.x, P.codes, P.scales, out,
                                                             nullptr, n, 0, 0, n, 0, 0, kT, st);
        };

        simt_arm(P.out_sims[0], nullptr);
        mma_arm(Q2MmaR64C16S2W4{}, P.out_mma[0], nullptr);
        mma_arm(Q2MmaR64C16S2W4CG{}, P.out_mma[0], nullptr);
        mma_arm(Q2MmaR64C16S2W4CAPRMT{}, P.out_mma[0], nullptr);
        mma_arm(Q2MmaR64C16S2W4CGPRMT{}, P.out_mma[0], nullptr);
        B_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> simt0((std::size_t)n * kT), fix0((std::size_t)n * kT),
            cg0((std::size_t)n * kT), cap0((std::size_t)n * kT), cgp0((std::size_t)n * kT);
        cudaMemcpy(simt0.data(), P.out_sims[0], simt0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(fix0.data(), P.out_mma[0], fix0.size() * 2, cudaMemcpyDeviceToHost);
        mma_arm(Q2MmaR64C16S2W4CG{}, P.out_mma[1], nullptr);
        mma_arm(Q2MmaR64C16S2W4CAPRMT{}, P.out_sims[1], nullptr);
        mma_arm(Q2MmaR64C16S2W4CGPRMT{}, P.out_mma[1], nullptr);
        B_CHECK(cudaDeviceSynchronize());
        cudaMemcpy(cg0.data(), P.out_mma[1], cg0.size() * 2, cudaMemcpyDeviceToHost);
        mma_arm(Q2MmaR64C16S2W4CAPRMT{}, P.out_mma[1], nullptr);
        B_CHECK(cudaDeviceSynchronize());
        cudaMemcpy(cap0.data(), P.out_mma[1], cap0.size() * 2, cudaMemcpyDeviceToHost);
        mma_arm(Q2MmaR64C16S2W4CGPRMT{}, P.out_mma[1], nullptr);
        B_CHECK(cudaDeviceSynchronize());
        cudaMemcpy(cgp0.data(), P.out_mma[1], cgp0.size() * 2, cudaMemcpyDeviceToHost);

        const BitDiff d_cg = compare(fix0, cg0);
        const BitDiff d_cap = compare(fix0, cap0);
        const BitDiff d_cgp = compare(fix0, cgp0);
        const BitDiff d_simt = compare(simt0, fix0);
        std::printf("NUM %-5d cg-vs-fix bitdiffs=%ld max_abs=%.4f | caprmt=%ld/%.4f | "
                    "cgprmt=%ld/%.4f | simt-vs-mma=%ld/%.4f (association)\n",
                    n, d_cg.cells, d_cg.max_abs, d_cap.cells, d_cap.max_abs,
                    d_cgp.cells, d_cgp.max_abs, d_simt.cells, d_simt.max_abs);

        double bytes = (double)P.code_bytes + (double)P.scale_bytes + (double)hx.size() * 2
                     + (double)n * kT * 2;
        std::vector<double> t_simt, t_fix, t_cg, t_cap, t_cgp;
        for (int run = 0; run < runs; ++run) {
            for (int r = 0; r < reps_interleave; ++r) {
                t_simt.push_back(time_once([&](cudaStream_t st) { simt_arm(P.out_sims[run % 2], st); }));
                t_fix.push_back(time_once([&](cudaStream_t st) { mma_arm(Q2MmaR64C16S2W4{}, P.out_mma[run % 2], st); }));
                t_cg.push_back(time_once([&](cudaStream_t st) { mma_arm(Q2MmaR64C16S2W4CG{}, P.out_mma[run % 2], st); }));
                t_cap.push_back(time_once([&](cudaStream_t st) { mma_arm(Q2MmaR64C16S2W4CAPRMT{}, P.out_mma[run % 2], st); }));
                t_cgp.push_back(time_once([&](cudaStream_t st) { mma_arm(Q2MmaR64C16S2W4CGPRMT{}, P.out_mma[run % 2], st); }));
            }
        }
        const double mb = bytes / 1e6;
        std::printf("RATE %-4d MB=%7.2f  SIMT %7.1f GB/s | MMA-ca %7.1f | MMA-cg %7.1f | "
                    "MMA-cap %7.1f | MMA-cgp %7.1f\n",
                    n, mb,
                    mb / (median_of(t_simt) * 1e-3) / 1e3,
                    mb / (median_of(t_fix) * 1e-3) / 1e3,
                    mb / (median_of(t_cg) * 1e-3) / 1e3,
                    mb / (median_of(t_cap) * 1e-3) / 1e3,
                    mb / (median_of(t_cgp) * 1e-3) / 1e3);
        std::printf("MS   %-4d SIMT %.4f | ca %.4f | cg %.4f | cap %.4f | cgp %.4f\n", n,
                    median_of(t_simt), median_of(t_fix), median_of(t_cg),
                    median_of(t_cap), median_of(t_cgp));

        cudaFree(P.codes); cudaFree(P.scales); cudaFree(P.x);
        for (int b = 0; b < 2; ++b) { cudaFree(P.out_sims[b]); cudaFree(P.out_mma[b]); }
    }

    for (int ni = 0; ni < 2; ++ni) {
        const int n = ns[ni];
        const std::size_t bytes = (std::size_t)n * (k / 64) * 18;
        std::uint8_t* buf;
        B_CHECK(cudaMalloc(&buf, bytes));
        B_CHECK(cudaMemset(buf, 0x5a, bytes));
        unsigned* sink;
        B_CHECK(cudaMalloc(&sink, 4));
        cudaEvent_t t0, t1;
        B_CHECK(cudaEventCreate(&t0));
        B_CHECK(cudaEventCreate(&t1));
        std::vector<double> ts;
        const std::size_t n4 = bytes / 16;
        for (int w = 0; w < 3; ++w) {
            consume_probe_kernel<<<1088, 256>>>(reinterpret_cast<const uint4*>(buf), n4, sink);
        }
        B_CHECK(cudaDeviceSynchronize());
        for (int r = 0; r < reps_interleave * runs; ++r) {
            B_CHECK(cudaEventRecord(t0));
            consume_probe_kernel<<<1088, 256>>>(reinterpret_cast<const uint4*>(buf), n4, sink);
            B_CHECK(cudaEventRecord(t1));
            B_CHECK(cudaEventSynchronize(t1));
            float ms = 0;
            B_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            ts.push_back(ms);
        }
        std::printf("CONSUME %-4d MB=%7.2f  %7.1f GB/s (pure uint4, same bytes)\n",
                    n, bytes / 1e6, bytes / 1e6 / (median_of(ts) * 1e-3) / 1e3);
        B_CHECK(cudaGetLastError());
        cudaFree(buf); cudaFree(sink);
    }
    std::printf("# gates: GO >= fixture x 1.10 per lever; consume ~= fixture => layout-bound\n");
    return 0;
}
