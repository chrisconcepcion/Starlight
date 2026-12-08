#include "core/tensor.h"
#include "ops/linear/q3/q3_mma_launch.h"
#include "ops/linear/q3/q3_mma_decode_atom.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;

struct Shape { int rows; int k; const char* tag; };
constexpr Shape kShapes[] = {
    {5120, 17408, "GATE mlp/down"},
    {5120, 8704, "gate/up-class"},
    {5120, 3072, "gdn/value_z-class"},
};
constexpr int kT = 4;
constexpr int kOracleRows = 16;
constexpr int kTsweep[] = {4, 32, 48, 280};

int g_red = 0;
double g_worst_overall = -1.0;

double oracle_one(const std::vector<std::uint8_t>& codes,
                  const std::vector<std::uint16_t>& scales,
                  const std::vector<__nv_bfloat16>& xh, int row, int col, int k) {
    const std::size_t gpr = static_cast<std::size_t>(k) / 64;
    double acc = 0.0;
    for (std::size_t g = 0; g < gpr; ++g) {
        const float scale = __half2float(__ushort_as_half(
            scales[static_cast<std::size_t>(row) * gpr + g]));
        const std::uint8_t* cg =
            codes.data() + (static_cast<std::size_t>(row) * gpr + g) * 24;
        for (int i = 0; i < 64; ++i) {
            acc += static_cast<double>(detail::q3_decode_one(cg, i, scale)) *
                   static_cast<double>(xh[static_cast<std::size_t>(col) * k + g * 64 + i]);
        }
    }
    return acc;
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    std::mt19937 rng(314159u);

    for (Shape sh : kShapes) {
    for (int cols : kTsweep) {
        if (sh.rows == 17408 && cols > 4) { continue; }
        const int rows = sh.rows, k = sh.k;
        const std::size_t groups = static_cast<std::size_t>(rows) * (k / 64);
        std::vector<std::uint8_t> codes(groups * 24);
        std::vector<std::uint16_t> scales(groups);
        for (auto& b : codes) { b = static_cast<std::uint8_t>(rng()); }
        for (auto& s : scales) {
            const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
            s = __half_as_ushort(__float2half_rn(f));
        }
        std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(k) * cols);
        for (auto& v : xh) {
            v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
        }

        void *wbuf = nullptr, *xbuf = nullptr, *obuf = nullptr;
        const std::size_t wsize = codes.size() + scales.size() * 2;
        if (cudaMalloc(&wbuf, wsize) != cudaSuccess ||
            cudaMalloc(&xbuf, xh.size() * 2) != cudaSuccess ||
            cudaMalloc(&obuf, static_cast<std::size_t>(rows) * cols * 2) != cudaSuccess) {
            std::printf("OOM rows=%d k=%d (allocator is the gate)\n", rows, k);
            return 1;
        }
        cudaMemcpy(wbuf, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(wbuf) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(xbuf, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);

        starlight::Tensor x(xbuf, starlight::DType::BF16, {k, cols});
        starlight::Tensor out(obuf, starlight::DType::BF16, {rows, cols});
        starlight::Weight w{};
        w.qdata  = wbuf;
        w.scales = static_cast<const std::uint8_t*>(wbuf) + codes.size();
        w.n      = rows;
        w.k      = k;
        w.padded_shape[0] = rows;
        w.padded_shape[1] = k;

        std::vector<__nv_bfloat16> outs[2];
        const char* names[2] = {"SERIAL", "KSC4"};
        for (int arm = 0; arm < 2; ++arm) {
            setenv("STARLIGHT_Q3_WIDE_KSPLIT", arm == 1 ? "1" : "0", 1);
            cudaMemset(obuf, 0xEE, static_cast<std::size_t>(rows) * cols * 2);
            detail::launch_q3_mma_prefill_wide(x, w, out, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess ||
                cudaGetLastError() != cudaSuccess) {
                std::printf("RED rows=%d k=%d arm=%s: launcher run error: %s\n", rows, k,
                            names[arm], cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            outs[arm].resize(static_cast<std::size_t>(rows) * cols);
            cudaMemcpy(outs[arm].data(), obuf, outs[arm].size() * 2, cudaMemcpyDeviceToHost);
            std::printf("LAUNCH rows=%d k=%d T=%d arm=%s: served launcher ran clean\n",
                        rows, k, cols, names[arm]);
        }
        unsetenv("STARLIGHT_Q3_WIDE_KSPLIT");

        for (int arm = 0; arm < 2; ++arm) {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.f);
            std::size_t zeros = 0;
            for (const auto& v : outs[arm]) {
                if (std::memcmp(&v, &zero_bf16, 2) == 0) { ++zeros; }
            }
            const double zf = static_cast<double>(zeros) / outs[arm].size();
            std::printf("WITNESS rows=%d k=%d arm=%s: zero-outputs=%zu/%zu (%.4f)\n",
                        rows, k, names[arm], zeros, outs[arm].size(), zf);
            if (zf > 0.05) { std::printf("RED witness blind (%s)\n", names[arm]); ++g_red; }
        }

        {
            long long diffs = 0;
            double max_abs = 0.0;
            for (std::size_t i = 0; i < outs[0].size(); ++i) {
                if (std::memcmp(&outs[0][i], &outs[1][i], 2) != 0) {
                    ++diffs;
                    max_abs = std::max(max_abs, static_cast<double>(
                        std::fabs(__bfloat162float(outs[0][i]) -
                                  __bfloat162float(outs[1][i]))));
                }
            }
            std::printf("%s rows=%d k=%d: SERIAL-vs-KSC4 bitdiffs=%lld/%zu (%.2f%% of "
                        "outputs, EXPECTED>0: fp32 add association) max_abs=%.4f\n",
                        diffs == 0 ? "NOTE" : "DIFF", rows, k, diffs, outs[0].size(),
                        100.0 * static_cast<double>(diffs) / outs[0].size(), max_abs);
        }

        {
            int reds = 0;
            double worst = -1.0; int worst_arm = 0;
            for (int s = 0; s < kOracleRows; ++s) {
                const int r = static_cast<int>(rng() % static_cast<unsigned>(rows));
                const int c = static_cast<int>(rng() % static_cast<unsigned>(cols));
                const double acc = oracle_one(codes, scales, xh, r, c, k);
                const double denom = std::max(1.0, std::fabs(acc));
                for (int arm = 0; arm < 2; ++arm) {
                    const double e = std::fabs(static_cast<double>(__bfloat162float(
                        outs[arm][static_cast<std::size_t>(c) * rows + r])) - acc) /
                                     denom;
                    if (e > worst) { worst = e; worst_arm = arm; }
                    if (e >= 0.05) { ++reds; }
                }
            }
            if (worst > g_worst_overall) { g_worst_overall = worst; }
            const bool ok = worst < 0.05 && reds < 200;
            std::printf("ORACLE rows=%d k=%d T=%d: worst sampled fp64 rel err %.5f "
                        "(arm %s) reds=%d %s\n",
                        rows, k, cols, worst, names[worst_arm], reds, ok ? "GREEN" : "RED");
            if (!ok) { ++g_red; }
        }
        cudaFree(wbuf); cudaFree(xbuf); cudaFree(obuf);
        std::fflush(stdout);
    }
    }

    if (g_red != 0) {
        std::printf("NUMERICS RED through the served launcher — serve cell suppressed "
                    "(numerics are the first verdict)\n");
        return 1;
    }
    std::printf("DONE bench_q3_wide_ksplit_serve: ALL GREEN, max divergence %.5f "
                "(bank this line)\n", g_worst_overall);
    return 0;
}
