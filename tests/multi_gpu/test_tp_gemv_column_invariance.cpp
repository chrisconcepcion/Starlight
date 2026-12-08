#include "core/arena.h"
#include "core/multi_gpu/tp_kernel.h"
#include "core/tensor.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace lt = starlight::test::linear;

constexpr int kBand = 16;

struct Case {
    const char* fmt;
    lt::WeightGenerator gen;
    int n;
    int k;
    bool asserted;
    std::uint32_t seed;
    int band = kBand;
};

struct Result {
    long long compared = 0;
    long long mismatched = 0;
    int bad_windows = 0;
    int windows = 0;
    int blocks = 0;
    long long per_t_mismatch[kBand + 1] = {};
};

int blocks_for(int n) { return std::clamp(65536 / std::max(n, 1), 3, 24); }

Result run_case(const Case& c) {
    auto packed = c.gen(c.n, c.k, c.seed);
    const std::size_t payload = packed.payload.size();
    DeviceBuffer wbuf(payload);
    wbuf.copy_from_host(packed.payload.data(), payload);
    const Weight w = packed.device_weight(wbuf.p);

    const std::size_t col_bytes_x = static_cast<std::size_t>(c.k) * 2;
    const std::size_t col_bytes_y = static_cast<std::size_t>(c.n) * 2;
    DeviceBuffer dx(col_bytes_x * kBand);
    DeviceBuffer dref(col_bytes_y * kBand);
    DeviceBuffer dout(col_bytes_y * kBand);
    DeviceArena ws(16u << 20);

    auto call = [&](int s, int t, DeviceBuffer& dst) {
        Tensor x(static_cast<char*>(dx.p) + s * col_bytes_x, DType::BF16, {c.k, t});
        Tensor out(static_cast<char*>(dst.p) + s * col_bytes_y, DType::BF16, {c.n, t});
        ws.reset();
        multi_gpu::tp_gemv(x, w, out, nullptr, &ws);
    };

    Result r;
    r.blocks = blocks_for(c.n);
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(c.k) * kBand);
    std::vector<std::uint16_t> href(static_cast<std::size_t>(c.n) * kBand);
    std::vector<std::uint16_t> hout(href.size());
    for (int b = 0; b < r.blocks; ++b) {
        std::mt19937 rng(c.seed * 2654435761u + 17u + static_cast<std::uint32_t>(b) * 40503u);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& v : xbits) { v = starlight::test::f32_to_bf16(dist(rng)); }
        dx.copy_from_host(xbits.data(), dx.bytes);

        dref.fill(0xff);
        for (int s = 0; s < c.band; s += 2) { call(s, 2, dref); }
        starlight::test::cuda_synchronize();
        dref.copy_to_host(href.data(), href.size() * 2);

        for (int s = 0; s < c.band; ++s) {
            for (int t = 2; s + t <= c.band; ++t) {
                dout.fill(0xff);
                call(s, t, dout);
                starlight::test::cuda_synchronize();
                dout.copy_to_host(hout.data(), hout.size() * 2);
                long long mism = 0;
                for (int j = s; j < s + t; ++j) {
                    const std::size_t off = static_cast<std::size_t>(j) * c.n;
                    for (int i = 0; i < c.n; ++i) { mism += (hout[off + i] != href[off + i]); }
                }
                r.compared += static_cast<long long>(t) * c.n;
                r.mismatched += mism;
                r.per_t_mismatch[t] += mism;
                r.windows += 1;
                r.bad_windows += (mism != 0);
            }
        }
    }
    return r;
}

}

int main() {
    if (!lt::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        starlight::test::cuda_check(cudaSetDevice(0), "cudaSetDevice");
        const std::vector<Case> cases{
            {"Q4", lt::make_q4g64_f16s_weight, 17408, 5120, true, 11U},
            {"Q4", lt::make_q4g64_f16s_weight, 2048, 5120, true, 12U},
            {"Q4", lt::make_q4g64_f16s_weight, 896, 5120, true, 13U},
            {"Q4", lt::make_q4g64_f16s_weight, 2064, 5120, true, 14U, 8},
            {"Q5", lt::make_q5g64_f16s_weight, 3072, 5120, true, 21U},
            {"Q5", lt::make_q5g64_f16s_weight, 5120, 3072, true, 22U},
            {"Q5", lt::make_q5g64_f16s_weight, 5120, 8704, true, 23U},
            {"Q5", lt::make_q5g64_f16s_weight, 3584, 5120, true, 24U},
            {"NVFP4", lt::make_nvfp4_weight, 17408, 5120, true, 31U},
            {"NVFP4", lt::make_nvfp4_weight, 5120, 8704, true, 32U},
            {"NVFP4", lt::make_nvfp4_weight, 8192, 5120, true, 33U},
            {"NVFP4", lt::make_nvfp4_weight, 5120, 3072, true, 34U},
        };

        int failures = 0;
        std::printf("%-6s %6s %6s %-7s %6s %8s %8s  mismatches by window size T=2..16\n", "fmt", "n",
                    "k", "mode", "blocks", "windows", "bad_win");
        for (const auto& c : cases) {
            const Result r = run_case(c);
            std::string perT;
            for (int t = 2; t <= kBand; ++t) {
                perT += (t == 2 ? "" : " ") + (t <= c.band ? std::to_string(r.per_t_mismatch[t]) : std::string("-"));
            }
            const bool ok = (r.mismatched == 0);
            std::printf("%-6s %6d %6d %-7s %6d %8d %8d  %s  => %s\n", c.fmt, c.n, c.k,
                        c.asserted ? "ASSERT" : "INFO", r.blocks, r.windows, r.bad_windows,
                        perT.c_str(), ok ? "invariant" : "NOT INVARIANT");
            if (c.asserted && !ok) { ++failures; }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL")
                  << " TP2 verify-band (T=2..16) column invariance (tp_gemv)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "tp_gemv column invariance: " << e.what() << '\n';
        return 1;
    }
}
