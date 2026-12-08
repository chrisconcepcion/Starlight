#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "starlight/ops/linear.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/q3/q3_linear_small_t_mma.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q5/q5_launch.h"
#include "ops/linear/w8/w8_launch.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

double bench_read_anchor_gbs(std::size_t bytes);

namespace {

using namespace starlight;
namespace lt = starlight::test::linear;
namespace dt = starlight::ops::detail;

using RouteFn = std::function<void(const Tensor&, const Weight&, Tensor&, cudaStream_t)>;

struct Route {
    std::string name;
    RouteFn fn;
    int tmin;
    int tmax;
    bool needs_tp2_k = false;
};

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(item); }
    }
    return out;
}

struct Args {
    std::string fmt = "q5";
    int n           = 5120;
    int k           = 8704;
    std::vector<int> ts{4, 8};
    std::vector<std::string> routes;
    std::string ref = "served";
    int pool_mib    = 768;
    int iters       = 40;
    int reps        = 5;
    std::uint32_t seed = 7;
    bool list       = false;
    bool anchor     = true;
    bool wild       = false;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto next             = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + key); }
            return argv[++i];
        };
        if (key == "--fmt") {
            a.fmt = next();
        } else if (key == "--n") {
            a.n = std::stoi(next());
        } else if (key == "--k") {
            a.k = std::stoi(next());
        } else if (key == "--t") {
            a.ts.clear();
            for (const auto& s : split_csv(next())) { a.ts.push_back(std::stoi(s)); }
        } else if (key == "--routes") {
            a.routes = split_csv(next());
        } else if (key == "--ref") {
            a.ref = next();
        } else if (key == "--pool-mib") {
            a.pool_mib = std::stoi(next());
        } else if (key == "--iters") {
            a.iters = std::stoi(next());
        } else if (key == "--reps") {
            a.reps = std::stoi(next());
        } else if (key == "--seed") {
            a.seed = static_cast<std::uint32_t>(std::stoul(next()));
        } else if (key == "--list") {
            a.list = true;
        } else if (key == "--no-anchor") {
            a.anchor = false;
        } else if (key == "--wild") {
            a.wild = true;
        } else {
            throw std::invalid_argument("unknown argument " + key);
        }
    }
    return a;
}

std::vector<Route> make_routes(const std::string& fmt, const Weight& probe_weight, int n, int k) {
    std::vector<Route> r;
    if (fmt == "q4") {
        r.push_back({"q4_r8c4(env)", dt::launch_q4_simt_r8_c4, 1, 4});
        r.push_back({"q4_r8c8(env)", dt::launch_q4_simt_r8_c8, 1, 16});
        r.push_back({"q4_small_t", dt::launch_q4_small_t_serve, 2, 16});
        r.push_back({"q4_rows32", dt::launch_q4_gateup_rows32_serve, 2, 16});
        if (k == 5120) {
            for (const int rows : {16, 32}) {
                for (const int stages : {1, 2}) {
                    r.push_back({"q4_sv_r" + std::to_string(rows) + "s" + std::to_string(stages),
                                 [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                                     dt::launch_q4_serve_mma_variant(x, w, o, st, rows, stages);
                                 },
                                 2, 16});
                }
            }
            r.push_back({"q4_sv_serve", dt::launch_q4_serve_mma, 2, 16});
        }
        r.push_back({"q4_sv_wide", dt::launch_q4_serve_mma_wide, 17, 24});
        r.push_back({"q4_st_slices8",
                     [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                         const std::int32_t t = static_cast<std::int32_t>(x.ne[1]);
                         std::int32_t off     = 0;
                         while (off < t) {
                             const std::int32_t left = t - off;
                             const std::int32_t cnt  = left >= 10 ? 8 : left;
                             const Tensor xs         = x.slice(1, off, cnt);
                             Tensor os               = o.slice(1, off, cnt);
                             dt::launch_q4_small_t_serve(xs, w, os, st);
                             off += cnt;
                         }
                     },
                     2, 100000});
        r.push_back({"q4_r8c8_swap", dt::launch_q4_simt_r8_c8_swap, 1, 100000});
        r.push_back({"q4_mma_c32", dt::launch_q4_mma_r64_c32, 1, 100000});
        r.push_back({"q4_mma_c48", dt::launch_q4_mma_r64_c48, 1, 100000});
        r.push_back({"q4_mma_c64", dt::launch_q4_mma_r64_c64, 1, 100000});
        r.push_back({"q4_mma_c128", dt::launch_q4_mma_r64_c128, 1, 100000});
    } else if (fmt == "w8") {
        r.push_back({"w8_r8c4", dt::launch_w8_simt_r8_c4, 1, 4});
        r.push_back({"w8_r8c8", dt::launch_w8_simt_r8_c8, 1, 16});
        r.push_back({"w8_small_t", dt::launch_w8_small_t, 5, 16});
    } else if (fmt == "q5") {
        r.push_back({"q5_r8c4", dt::launch_q5_simt_r8_c4, 1, 4});
        r.push_back({"q5_r8c5", dt::launch_q5_simt_r8_c5, 1, 5});
        r.push_back({"q5_r8c8", dt::launch_q5_simt_r8_c8, 1, 16});
        r.push_back({"q5_split2", dt::launch_q5_simt_split2_exact, 2, 6});
        r.push_back({"q5_split4", dt::launch_q5_simt_split4_exact, 2, 6});
        r.push_back({"q5_mma_c64", dt::launch_q5_mma_r64_c64, 1, 4096});
        for (const int rows : {16, 32}) {
            for (const int stages : {1, 2}) {
                r.push_back({"q5_st_r" + std::to_string(rows) + "s" + std::to_string(stages),
                             [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                                 dt::launch_q5_small_t_variant(x, w, o, st, rows, stages);
                             },
                             2, 16});
            }
        }
        r.push_back({"q5_st_serve", dt::launch_q5_small_t_serve, 2, 16});
    } else if (fmt == "q3") {
        for (const int rows : {16, 32}) {
            for (const int stages : {1, 2}) {
                r.push_back({"q3lin_mma_r" + std::to_string(rows) + "s" + std::to_string(stages),
                             [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                                 dt::launch_q3_linear_small_t_mma_variant(x, w, o, st, rows, stages);
                             },
                             2, 16});
            }
        }
        r.push_back({"q3lin_mma_serve",
                     [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                         const auto v = dt::q3_linear_small_t_mma_serve_variant(static_cast<int>(w.n),
                                                                                static_cast<int>(w.k), x.ne[1]);
                         dt::launch_q3_linear_small_t_mma_variant(x, w, o, st, v.rows, v.stages);
                     },
                     2, 16});
    } else if (fmt == "q3swiglu") {
        r.push_back({"q3sw_legacy", dt::q3_linear_swiglu_small_t_legacy_launch, 2, 32});
        r.push_back({"q3sw_public(env)", dt::q3_linear_swiglu_small_t_launch, 2, 32});
        for (const int rows : {16, 32}) {
            for (const int stages : {1, 2}) {
                r.push_back({"q3sw_mma_r" + std::to_string(rows) + "s" + std::to_string(stages),
                             [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                                 dt::launch_q3_swiglu_small_t_mma_variant(x, w, o, st, rows, stages);
                             },
                             2, stages == 1 ? 24 : 16});
            }
        }
        r.push_back({"q3sw_mma_serve",
                     [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                         const auto v = dt::q3_swiglu_small_t_mma_serve_variant(static_cast<int>(w.n) / 2, x.ne[1]);
                         dt::launch_q3_swiglu_small_t_mma_variant(x, w, o, st, v.rows, v.stages);
                     },
                     2, 24});
        r.push_back({"q3sw_mma_slices8",
                     [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                         const std::int32_t t = static_cast<std::int32_t>(x.ne[1]);
                         std::int32_t off     = 0;
                         while (off < t) {
                             const std::int32_t left = t - off;
                             const std::int32_t cnt  = left >= 10 ? 8 : left;
                             const Tensor xs         = x.slice(1, off, cnt);
                             Tensor os               = o.slice(1, off, cnt);
                             dt::launch_q3_swiglu_small_t_mma_variant(xs, w, os, st, 32, 2);
                             off += cnt;
                         }
                     },
                     2, 100000});
    } else if (fmt == "nvfp4") {
        r.push_back({"nvfp4_small_t(env)", dt::launch_nvfp4_small_t, 2, 32});
        r.push_back({"nvfp4_decode", dt::launch_nvfp4_decode, 1, 1});
        for (const int rows : {16, 32}) {
            for (const int stages : {1, 2}) {
                r.push_back({"nvfp4_mma_r" + std::to_string(rows) + "s" + std::to_string(stages),
                             [rows, stages](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                                 dt::launch_nvfp4_small_t_mma_variant(x, w, o, st, rows, stages);
                             },
                             2, stages == 1 ? 24 : 16});
            }
        }
        r.push_back({"nvfp4_mma_serve",
                     [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                         const auto v = dt::nvfp4_small_t_mma_serve_variant(w.n, x.ne[1]);
                         dt::launch_nvfp4_small_t_mma_variant(x, w, o, st, v.rows, v.stages);
                     },
                     2, 24});
        r.push_back({"nvfp4_mma_slices8",
                     [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t st) {
                         const std::int32_t t = static_cast<std::int32_t>(x.ne[1]);
                         std::int32_t off     = 0;
                         while (off < t) {
                             const std::int32_t left = t - off;
                             const std::int32_t cnt  = left >= 10 ? 8 : left;
                             const Tensor xs         = x.slice(1, off, cnt);
                             Tensor os               = o.slice(1, off, cnt);
                             dt::launch_nvfp4_small_t_mma_variant(xs, w, os, st, 32, 2);
                             off += cnt;
                         }
                     },
                     2, 100000});
    }
    (void)probe_weight;
    (void)n;
    (void)k;
    return r;
}

struct Pool {
    std::vector<std::unique_ptr<starlight::DeviceBuffer>> bufs;
    std::vector<Weight> weights;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}

int main(int argc, char** argv) {
    try {
        Args args = parse(argc, argv);
        if (!lt::cuda_available()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        starlight::test::cuda_check(cudaSetDevice(0), "cudaSetDevice");

        lt::WeightGenerator gen = nullptr;
        if (args.fmt == "q4") {
            gen = lt::make_q4g64_f16s_weight;
        } else if (args.fmt == "w8") {
            gen = lt::make_w8g32_f16s_weight;
        } else if (args.fmt == "q5") {
            gen = lt::make_q5g64_f16s_weight;
        } else if (args.fmt == "nvfp4") {
            gen = lt::make_nvfp4_weight;
        } else if (args.fmt == "q3swiglu" || args.fmt == "q3") {
            gen = lt::make_q3g64_f16s_weight;
        } else {
            throw std::invalid_argument("--fmt must be q4|q5|w8|nvfp4|q3|q3swiglu");
        }
        auto packed = gen(args.n, args.k, args.seed);
        if (args.wild) {
            if (args.fmt != "nvfp4") { throw std::invalid_argument("--wild applies to --fmt nvfp4"); }
            std::mt19937 wr(args.seed * 40503u + 99u);
            for (std::uint64_t i = 0; i < packed.code_plane_bytes; ++i) {
                packed.payload[i] = static_cast<std::uint8_t>(wr() & 0xffu);
            }
            for (std::uint64_t i = 0; i < packed.scale_plane_bytes; ++i) {
                packed.payload[packed.scale_plane_offset + i] = static_cast<std::uint8_t>(wr() % 127u);
            }
            const float divisor = 0.4317F;
            std::uint32_t bits;
            std::memcpy(&bits, &divisor, sizeof(bits));
            for (int b = 0; b < 4; ++b) {
                packed.payload[packed.weight_divisor_offset + b] = static_cast<std::uint8_t>((bits >> (8 * b)) & 0xffu);
            }
            packed.weight.weight_scale_divisor = divisor;
        }
        const std::size_t payload = packed.payload.size();
        const int tmax = *std::max_element(args.ts.begin(), args.ts.end());
        const bool swiglu = (args.fmt == "q3swiglu");
        const int n_out   = swiglu ? args.n / 2 : args.n;
        if (swiglu && args.ref == "served") { args.ref = "q3sw_legacy"; }

        const std::size_t pool_bytes = static_cast<std::size_t>(args.pool_mib) << 20;
        const int copies = static_cast<int>(std::max<std::size_t>(3, (pool_bytes + payload - 1) / payload));
        Pool pool;
        for (int c = 0; c < copies; ++c) {
            auto buf = std::make_unique<starlight::DeviceBuffer>(payload);
            buf->copy_from_host(packed.payload.data(), payload);
            pool.weights.push_back(packed.device_weight(buf->p));
            pool.bufs.push_back(std::move(buf));
        }

        std::vector<Route> routes = make_routes(args.fmt, pool.weights[0], args.n, args.k);
        if (!swiglu) {
            const starlight::QType qt = pool.weights[0].qtype;
            const int n = args.n, k = args.k;
            routes.insert(routes.begin(),
                          {"served",
                           [qt, n, k](const Tensor& x, const Weight& w, Tensor& out, cudaStream_t st) {
                               const std::size_t cap = ops::linear_workspace_capacity_bytes(
                                   qt, n, k, ops::LinearPolicy::A16Only, x.ne[1], x.ne[1]);
                               static std::unique_ptr<starlight::DeviceArena> ws;
                               static std::size_t ws_cap = 0;
                               if (!ws || ws_cap < std::max<std::size_t>(cap, 256)) {
                                   ws_cap = std::max<std::size_t>(cap, 256);
                                   ws     = std::make_unique<starlight::DeviceArena>(ws_cap);
                               }
                               ws->reset();
                               ops::linear(x, w, out, ops::LinearPolicy::A16Only, *ws, st);
                           },
                           1, 100000});
        }
        if (args.fmt == "nvfp4") {
            const starlight::QType qt = pool.weights[0].qtype;
            const int n = args.n, k = args.k;
            routes.push_back(
                {"nvfp4_w4a4(AllowA4)",
                 [qt, n, k](const Tensor& x, const Weight& w, Tensor& out, cudaStream_t st) {
                     const std::size_t cap = ops::linear_workspace_capacity_bytes(
                         qt, n, k, ops::LinearPolicy::AllowA4, x.ne[1], x.ne[1]);
                     static std::unique_ptr<starlight::DeviceArena> ws;
                     static std::size_t ws_cap = 0;
                     if (!ws || ws_cap < std::max<std::size_t>(cap, 256)) {
                         ws_cap = std::max<std::size_t>(cap, 256);
                         ws     = std::make_unique<starlight::DeviceArena>(ws_cap);
                     }
                     ws->reset();
                     ops::linear(x, w, out, ops::LinearPolicy::AllowA4, *ws, st);
                 },
                 1, 100000});
        }
        if (args.list) {
            for (const auto& r : routes) { std::printf("%s (T %d..%d)\n", r.name.c_str(), r.tmin, r.tmax); }
            return 0;
        }
        if (!args.routes.empty()) {
            std::vector<Route> keep;
            for (const auto& name : args.routes) {
                auto it = std::find_if(routes.begin(), routes.end(),
                                       [&](const Route& r) { return r.name == name; });
                if (it == routes.end()) { throw std::invalid_argument("unknown route " + name); }
                keep.push_back(*it);
            }
            if (std::none_of(keep.begin(), keep.end(), [&](const Route& r) { return r.name == args.ref; })) {
                auto it = std::find_if(routes.begin(), routes.end(),
                                       [&](const Route& r) { return r.name == args.ref; });
                if (it != routes.end()) { keep.insert(keep.begin(), *it); }
            }
            routes = keep;
        }

        std::mt19937 rng(args.seed * 2654435761u + 1u);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<std::uint16_t> xbits(static_cast<std::size_t>(args.k) * tmax);
        std::vector<float> xf(xbits.size());
        for (std::size_t i = 0; i < xbits.size(); ++i) {
            xbits[i] = starlight::test::f32_to_bf16(dist(rng));
            xf[i]    = starlight::test::bf16_to_f32(xbits[i]);
        }
        starlight::DeviceBuffer dx(xbits.size() * 2);
        dx.copy_from_host(xbits.data(), dx.bytes);

        std::vector<std::int32_t> rows;
        for (int i = 0; i < 96; ++i) {
            rows.push_back(static_cast<std::int32_t>((static_cast<std::int64_t>(n_out - 1) * i) / 95));
        }
        std::vector<double> oracle(static_cast<std::size_t>(tmax) * rows.size());
        if (!swiglu) {
            const std::vector<float> wrows = starlight::test::quantized_weight::materialize_rows_fp32(packed, rows);
            lt::cpu_linear_gemm_fp64(wrows.data(), xf.data(), oracle.data(), static_cast<std::int32_t>(rows.size()),
                                     args.k, tmax);
        } else {
            std::vector<std::int32_t> up_rows;
            for (const auto r : rows) { up_rows.push_back(r + n_out); }
            const std::vector<float> gw = starlight::test::quantized_weight::materialize_rows_fp32(packed, rows);
            const std::vector<float> uw = starlight::test::quantized_weight::materialize_rows_fp32(packed, up_rows);
            std::vector<double> go(oracle.size()), uo(oracle.size());
            lt::cpu_linear_gemm_fp64(gw.data(), xf.data(), go.data(), static_cast<std::int32_t>(rows.size()), args.k, tmax);
            lt::cpu_linear_gemm_fp64(uw.data(), xf.data(), uo.data(), static_cast<std::int32_t>(rows.size()), args.k, tmax);
            for (std::size_t i = 0; i < oracle.size(); ++i) {
                oracle[i] = (go[i] / (1.0 + std::exp(-go[i]))) * uo[i];
            }
        }

        double anchor = 0.0;
        if (args.anchor) { anchor = bench_read_anchor_gbs(std::min<std::size_t>(pool_bytes, 512u << 20)); }

        std::printf("# fmt=%s n=%d k=%d payload=%.2f MiB pool=%d copies (%.0f MiB) read-anchor=%.0f GB/s\n",
                    args.fmt.c_str(), args.n, args.k, payload / 1048576.0, copies,
                    copies * payload / 1048576.0, anchor);

        starlight::DeviceBuffer dout(static_cast<std::size_t>(n_out) * tmax * 2);
        starlight::DeviceBuffer dref(static_cast<std::size_t>(n_out) * tmax * 2);
        std::vector<std::uint16_t> hout(static_cast<std::size_t>(n_out) * tmax);
        std::vector<std::uint16_t> href(hout.size());
        cudaStream_t stream = nullptr;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

        int bad = 0;
        for (const int t : args.ts) {
            std::printf("\n== T=%d ==\n", t);
            std::printf("%-16s %9s %9s %8s %8s %12s %12s\n", "route", "med_us", "min_us", "GB/s", "%anch",
                        "relL2/oracle", "mism/ref(bf16)");
            bool have_ref = false;
            for (const auto& r : routes) {
                if (r.name != args.ref) { continue; }
                if (t < r.tmin || t > r.tmax) { continue; }
                Tensor x(dx.p, DType::BF16, {args.k, t});
                Tensor out(dref.p, DType::BF16, {n_out, t});
                dref.fill(0xff);
                r.fn(x, pool.weights[0], out, stream);
                starlight::test::cuda_synchronize();
                dref.copy_to_host(href.data(), static_cast<std::size_t>(n_out) * t * 2);
                have_ref = true;
            }
            struct Row {
                std::string name;
                bool ok = false;
                std::vector<double> samples;
                double rel = 0;
                long long mism = -1;
                std::string err;
            };
            std::vector<Row> rowsr(routes.size());
            for (std::size_t ri = 0; ri < routes.size(); ++ri) {
                const auto& r = routes[ri];
                rowsr[ri].name = r.name;
                if (t < r.tmin || t > r.tmax) { rowsr[ri].err = "n/a"; continue; }
                try {
                    Tensor x(dx.p, DType::BF16, {args.k, t});
                    Tensor out(dout.p, DType::BF16, {n_out, t});
                    dout.fill(0xff);
                    r.fn(x, pool.weights[0], out, stream);
                    starlight::test::cuda_synchronize();
                    dout.copy_to_host(hout.data(), static_cast<std::size_t>(n_out) * t * 2);
                    double num = 0, den = 0;
                    for (int c = 0; c < t; ++c) {
                        for (std::size_t i = 0; i < rows.size(); ++i) {
                            const double got = starlight::test::bf16_to_f32(
                                hout[static_cast<std::size_t>(c) * n_out + rows[i]]);
                            const double want = oracle[static_cast<std::size_t>(c) * rows.size() + i];
                            num += (got - want) * (got - want);
                            den += want * want;
                        }
                    }
                    rowsr[ri].rel = std::sqrt(num / std::max(den, 1e-30));
                    if (have_ref) {
                        long long mism = 0;
                        const std::size_t cnt = static_cast<std::size_t>(n_out) * t;
                        for (std::size_t i = 0; i < cnt; ++i) { mism += (hout[i] != href[i]); }
                        rowsr[ri].mism = mism;
                    }
                    rowsr[ri].ok = true;
                } catch (const std::exception& e) {
                    rowsr[ri].err = std::string("refused: ") + e.what();
                    cudaGetLastError();
                }
            }
            for (int rep = 0; rep < args.reps; ++rep) {
                for (std::size_t ri = 0; ri < routes.size(); ++ri) {
                    if (!rowsr[ri].ok) { continue; }
                    const auto& r = routes[ri];
                    Tensor x(dx.p, DType::BF16, {args.k, t});
                    Tensor out(dout.p, DType::BF16, {n_out, t});
                    for (int w = 0; w < 3; ++w) { r.fn(x, pool.weights[w % copies], out, stream); }
                    cudaEventRecord(e0, stream);
                    for (int i = 0; i < args.iters; ++i) { r.fn(x, pool.weights[i % copies], out, stream); }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    rowsr[ri].samples.push_back(ms * 1e3 / args.iters);
                }
            }
            for (const auto& row : rowsr) {
                if (!row.ok) {
                    std::printf("%-16s %s\n", row.name.c_str(), row.err.c_str());
                    continue;
                }
                const double med = median(row.samples);
                const double mn  = *std::min_element(row.samples.begin(), row.samples.end());
                const double gbs = payload / (med * 1e-6) / 1e9;
                std::printf("%-16s %9.2f %9.2f %8.1f %7.1f%% %12.3e %12lld%s\n", row.name.c_str(), med, mn, gbs,
                            anchor > 0 ? 100.0 * gbs / anchor : 0.0, row.rel, row.mism,
                            row.rel > 0.01 ? "  <-- ORACLE FAIL" : "");
                if (row.rel > 0.01) { ++bad; }
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_linear_routes: %s\n", e.what());
        return 2;
    }
}
