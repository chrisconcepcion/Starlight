#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.h"

#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;
namespace dt = starlight::ops::detail;

namespace {

constexpr std::int32_t kHidden = 5120;
constexpr std::int32_t kHeads  = 48;

Weight bf16_weight(void* data) {
    Weight weight{};
    weight.qtype           = QType::BF16_CTRL;
    weight.layout          = QuantLayout::Contiguous;
    weight.payload         = data;
    weight.payload_bytes   = static_cast<std::uint64_t>(kHeads) * kHidden * sizeof(std::uint16_t);
    weight.qdata           = data;
    weight.ndim            = 2;
    weight.shape[0]        = kHeads;
    weight.shape[1]        = kHidden;
    weight.padded_shape[0] = kHeads;
    weight.padded_shape[1] = kHidden;
    weight.n               = kHeads;
    weight.k               = kHidden;
    return weight;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::uint32_t bits_of(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) { out.push_back(std::atoi(item.c_str())); }
    return out;
}

struct Route {
    std::string name;
    int tmin;
    int tmax;
    bool gemv_class;
    std::function<void(const Tensor&, const Weight&, const Weight&, const Tensor&, const Tensor&,
                       Tensor&, Tensor&, cudaStream_t)>
        fn;
};

}

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::vector<int> ts = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 24};
    int iters = 200, reps = 7, pool = 80;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next           = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--t") { ts = parse_list(next()); }
        else if (a == "--iters") { iters = std::atoi(next().c_str()); }
        else if (a == "--reps") { reps = std::atoi(next().c_str()); }
        else if (a == "--pool") { pool = std::atoi(next().c_str()); }
        else { std::cerr << "unknown arg " << a << "\n"; return 2; }
    }

    try {
        std::vector<float> a_w(static_cast<std::size_t>(kHeads) * kHidden), b_w(a_w.size());
        std::vector<float> a_log(kHeads), dt_bias(kHeads);
        fill_uniform(a_w, 0x7101u, -0.015F, 0.015F);
        fill_uniform(b_w, 0x7102u, -0.015F, 0.015F);
        fill_uniform(a_log, 0x7103u, -2.0F, 1.0F);
        fill_uniform(dt_bias, 0x7104u, -1.0F, 1.0F);
        round_to_bf16(a_w);
        round_to_bf16(b_w);
        const std::vector<std::uint16_t> a_bits = bf16_bits(a_w), b_bits = bf16_bits(b_w);

        std::vector<DeviceBuffer> pool_a, pool_b;
        for (int i = 0; i < pool; ++i) {
            pool_a.emplace_back(to_device(a_bits));
            pool_b.emplace_back(to_device(b_bits));
        }
        DeviceBuffer d_a_log = to_device(a_log), d_dt_bias = to_device(dt_bias);
        const Tensor t_a_log(d_a_log.p, DType::FP32, {kHeads});
        const Tensor t_dt_bias(d_dt_bias.p, DType::FP32, {kHeads});

        std::vector<float> x(static_cast<std::size_t>(kHidden) * 24);
        fill_uniform(x, 0x7105u, -1.0F, 1.0F);
        round_to_bf16(x);
        DeviceBuffer d_x = to_device(bf16_bits(x));
        DeviceBuffer d_g(static_cast<std::size_t>(kHeads) * 24 * sizeof(float));
        DeviceBuffer d_beta(static_cast<std::size_t>(kHeads) * 24 * sizeof(float));

        const std::vector<Route> routes = {
            {"smallt_gemv", 2, 8, true,
             [](const Tensor& xx, const Weight& wa, const Weight& wb, const Tensor& al,
                const Tensor& db, Tensor& g, Tensor& b, cudaStream_t s) {
                 dt::bf16_gdn_gating_proj_smallt_gemv_launch(xx, wa, wb, al, db, g, b, s);
             }},
            {"mma_unsplit", 2, 24, false,
             [](const Tensor& xx, const Weight& wa, const Weight& wb, const Tensor& al,
                const Tensor& db, Tensor& g, Tensor& b, cudaStream_t s) {
                 dt::bf16_gdn_gating_proj_mma_unsplit_launch(
                     (xx.ne[1] % 128) == 0 ? dt::Bf16GdnGatingTokenVariant::Full
                                           : dt::Bf16GdnGatingTokenVariant::Predicated,
                     xx, wa, wb, al, db, g, b, s);
             }},
            {"tokpar_g1", 2, 24, true,
             [](const Tensor& xx, const Weight& wa, const Weight& wb, const Tensor& al,
                const Tensor& db, Tensor& g, Tensor& b, cudaStream_t s) {
                 dt::bf16_gdn_gating_proj_tokpar_gemv_launch_g(1, xx, wa, wb, al, db, g, b, s);
             }},
            {"tokpar_g2", 2, 24, true,
             [](const Tensor& xx, const Weight& wa, const Weight& wb, const Tensor& al,
                const Tensor& db, Tensor& g, Tensor& b, cudaStream_t s) {
                 dt::bf16_gdn_gating_proj_tokpar_gemv_launch_g(2, xx, wa, wb, al, db, g, b, s);
             }},
            {"tokpar_g4", 2, 24, true,
             [](const Tensor& xx, const Weight& wa, const Weight& wb, const Tensor& al,
                const Tensor& db, Tensor& g, Tensor& b, cudaStream_t s) {
                 dt::bf16_gdn_gating_proj_tokpar_gemv_launch_g(4, xx, wa, wb, al, db, g, b, s);
             }},
            {"tokpar_g8", 2, 24, true,
             [](const Tensor& xx, const Weight& wa, const Weight& wb, const Tensor& al,
                const Tensor& db, Tensor& g, Tensor& b, cudaStream_t s) {
                 dt::bf16_gdn_gating_proj_tokpar_gemv_launch_g(8, xx, wa, wb, al, db, g, b, s);
             }},
        };

        cudaStream_t stream;
        cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
        cudaEvent_t e0, e1;
        cuda_check(cudaEventCreate(&e0), "event");
        cuda_check(cudaEventCreate(&e1), "event");

        std::vector<float> ref_g(static_cast<std::size_t>(kHeads) * 16), ref_beta(ref_g.size());
        {
            const Weight wa = bf16_weight(pool_a[0].p), wb = bf16_weight(pool_b[0].p);
            for (int c = 0; c < 16; ++c) {
                Tensor xc(static_cast<char*>(d_x.p) + static_cast<std::size_t>(c) * kHidden * 2,
                          DType::BF16, {kHidden, 1});
                Tensor g(d_g.p, DType::FP32, {kHeads, 1});
                Tensor b(d_beta.p, DType::FP32, {kHeads, 1});
                dt::bf16_gdn_gating_proj_gemv_launch(xc, wa, wb, t_a_log, t_dt_bias, g, b, stream);
                cuda_synchronize(stream);
                const auto hg = from_device<float>(d_g, kHeads);
                const auto hb = from_device<float>(d_beta, kHeads);
                std::copy(hg.begin(), hg.end(), ref_g.begin() + static_cast<std::ptrdiff_t>(c) * kHeads);
                std::copy(hb.begin(), hb.end(), ref_beta.begin() + static_cast<std::ptrdiff_t>(c) * kHeads);
            }
        }

        int hard_failures = 0;
        std::printf("pool=%d pairs (%.0f MB) iters=%d reps=%d; per-call us (median of reps), mismatches = bitwise "
                    "g/beta elements vs the T=1 reference\n",
                    pool, pool * 0.98, iters, reps);
        std::printf("%-3s", "T");
        for (const Route& r : routes) { std::printf(" %14s", r.name.c_str()); }
        std::printf("\n");
        for (int t : ts) {
            std::vector<std::vector<double>> samples(routes.size());
            std::vector<long long> mism(routes.size(), -1);
            Tensor xt(d_x.p, DType::BF16, {kHidden, t});
            Tensor g(d_g.p, DType::FP32, {kHeads, t});
            Tensor b(d_beta.p, DType::FP32, {kHeads, t});
            for (std::size_t ri = 0; ri < routes.size(); ++ri) {
                const Route& r = routes[ri];
                if (t < r.tmin || t > r.tmax) { continue; }
                const Weight wa = bf16_weight(pool_a[0].p), wb = bf16_weight(pool_b[0].p);
                cuda_check(cudaMemset(d_g.p, 0xff, d_g.bytes), "memset");
                cuda_check(cudaMemset(d_beta.p, 0xff, d_beta.bytes), "memset");
                r.fn(xt, wa, wb, t_a_log, t_dt_bias, g, b, stream);
                cuda_synchronize(stream);
                const auto hg = from_device<float>(d_g, static_cast<std::size_t>(kHeads) * t);
                const auto hb = from_device<float>(d_beta, static_cast<std::size_t>(kHeads) * t);
                long long m = 0;
                for (std::size_t i = 0; i < hg.size(); ++i) {
                    m += (bits_of(hg[i]) != bits_of(ref_g[i]));
                    m += (bits_of(hb[i]) != bits_of(ref_beta[i]));
                }
                mism[ri] = m;
                if (r.gemv_class && m != 0) { ++hard_failures; }
            }
            for (int rep = 0; rep < reps; ++rep) {
                for (std::size_t ri = 0; ri < routes.size(); ++ri) {
                    const Route& r = routes[ri];
                    if (t < r.tmin || t > r.tmax) { continue; }
                    for (int w = 0; w < 16; ++w) {
                        const Weight wa = bf16_weight(pool_a[w % pool].p), wb = bf16_weight(pool_b[w % pool].p);
                        r.fn(xt, wa, wb, t_a_log, t_dt_bias, g, b, stream);
                    }
                    cuda_synchronize(stream);
                    cuda_check(cudaEventRecord(e0, stream), "record");
                    for (int it = 0; it < iters; ++it) {
                        const Weight wa = bf16_weight(pool_a[it % pool].p), wb = bf16_weight(pool_b[it % pool].p);
                        r.fn(xt, wa, wb, t_a_log, t_dt_bias, g, b, stream);
                    }
                    cuda_check(cudaEventRecord(e1, stream), "record");
                    cuda_check(cudaEventSynchronize(e1), "sync");
                    float ms = 0.f;
                    cuda_check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    samples[ri].push_back(1000.0 * ms / iters);
                }
            }
            std::printf("%-3d", t);
            for (std::size_t ri = 0; ri < routes.size(); ++ri) {
                if (samples[ri].empty()) { std::printf(" %14s", "-"); continue; }
                std::sort(samples[ri].begin(), samples[ri].end());
                char cell[64];
                std::snprintf(cell, sizeof(cell), "%.2f(%lld)", samples[ri][samples[ri].size() / 2], mism[ri]);
                std::printf(" %14s", cell);
            }
            std::printf("\n");
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(stream);
        std::cout << (hard_failures == 0 ? "OK" : "FAIL")
                  << " gdn gating routes (gemv-class routes bit-identical to the T=1 reference)\n";
        return hard_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "bench_gdn_gating_routes: " << e.what() << "\n";
        return 1;
    }
}
