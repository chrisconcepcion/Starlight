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

namespace a5e6 {
extern "C" {
void arm_q3_served_door(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q3_gemv_t1(const void* x, const starlight::Weight& w, void* out, cudaStream_t s);
int  admits_c128(int n, int k);
int  admits_c16(int n, int k);
void arm_q3_c128_product(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q3_c16_product(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_twin_c16(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_twin_c128(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q4_gemv(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q4_c4(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q4_c5(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q4_c8(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q5_c4(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
void arm_q5_c8(const void* x, const starlight::Weight& w, void* out, int T, cudaStream_t s);
int threads_c16(); int threads_c128();
}
}

namespace {
using starlight::test::quantized_weight::make_patterned_weight;
using starlight::test::quantized_weight::materialize_rows_fp32;
using starlight::test::quantized_weight::PackedWeight;
using starlight::QType;

constexpr int kWarm = 2, kReps = 11;
constexpr int kMaxM = 64;

#define BENCH_CHECK(call)                                                                        \
    do {                                                                                         \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__,                          \
                         cudaGetErrorString(_e));                                                \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

std::uint16_t f32_bf16_rn(float f) {
    std::uint32_t u; std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}
float bf16_f32(std::uint16_t h) {
    std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

struct DevBuf {
    void* p = nullptr; std::size_t bytes = 0;
    void reset(std::size_t b) { if (p) cudaFree(p); p = nullptr; bytes = 0;
        if (b) { BENCH_CHECK(cudaMalloc(&p, b)); } }
    void zero() { BENCH_CHECK(cudaMemset(p, 0, bytes)); }
};

struct Fixture {
    PackedWeight packed;
    DevBuf dev;
    starlight::Weight w;
    void build(QType t, std::int32_t n, std::int32_t k, std::uint32_t seed) {
        packed = make_patterned_weight(t, n, k, seed);
        dev.reset(packed.payload.size());
        BENCH_CHECK(cudaMemcpy(dev.p, packed.payload.data(), packed.payload.size(),
                               cudaMemcpyHostToDevice));
        w = packed.device_weight(dev.p);
    }
};

DevBuf xbuf, obuf;

void fill_x(std::int32_t k, std::int32_t m, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::uint16_t> h(static_cast<std::size_t>(k) * m);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (auto& v : h) v = f32_bf16_rn(d(rng));
    BENCH_CHECK(cudaMemcpy(xbuf.p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
}

using ArmFn = void (*)(const void*, const starlight::Weight&, void*, int, cudaStream_t);

bool oracle_check(const Fixture& f, ArmFn arm, const char* route, int T) {
    const std::int32_t n = f.w.n, k = static_cast<std::int32_t>(f.w.k);
    fill_x(k, T, 1234);
    obuf.zero();
    arm(xbuf.p, f.w, obuf.p, T, 0);
    BENCH_CHECK(cudaDeviceSynchronize());
    std::vector<std::int32_t> rows = {0, 1, n / 2, n - 1};
    const auto wrows = materialize_rows_fp32(f.packed, rows);
    std::vector<std::uint16_t> xh(static_cast<std::size_t>(k) * T);
    BENCH_CHECK(cudaMemcpy(xh.data(), xbuf.p, xh.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * T);
    BENCH_CHECK(cudaMemcpy(out.data(), obuf.p, out.size() * 2, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        for (int t = 0; t < T; ++t) {
            double acc = 0;
            const float* wr = wrows.data() + ri * static_cast<std::size_t>(k);
            for (int kk = 0; kk < k; ++kk)
                acc += static_cast<double>(wr[kk]) * bf16_f32(xh[static_cast<std::size_t>(t) * k + kk]);
            const double got = bf16_f32(out[static_cast<std::size_t>(t) * n + rows[ri]]);
            const double denom = std::max(1e-3, std::fabs(acc));
            worst = std::max(worst, std::fabs(got - acc) / denom);
        }
    }
    std::printf("227-SANITY route=%-22s N=%6d K=%6d M=%3d worst_rel=%9.2e %s\n", route, n, k, T,
                worst, worst < 2e-2 ? "PASS" : "FAIL");
    std::fflush(stdout);
    return worst < 2e-2;
}

struct Row { const char* route; int thr; double med, mn, mx; };


Row time_arm(const std::function<void(cudaStream_t)>& launch) {
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < kWarm; ++i) launch(0);
    BENCH_CHECK(cudaDeviceSynchronize());
    std::vector<float> ts;
    for (int i = 0; i < kReps; ++i) {
        cudaEventRecord(e0, 0); launch(0); cudaEventRecord(e1, 0);
        BENCH_CHECK(cudaEventSynchronize(e1));
        float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return {nullptr, 0, ts[ts.size()/2]*1e3, ts.front()*1e3, ts.back()*1e3};
}

void curve(const char* route, const Fixture& f, ArmFn fn, int thr,
           const std::vector<int>& Ms, int sanity_M = 4) {
    const std::int32_t n = f.w.n, k = static_cast<std::int32_t>(f.w.k);
    xbuf.reset(static_cast<std::size_t>(k) * kMaxM * 2);
    obuf.reset(static_cast<std::size_t>(n) * kMaxM * 2);
    if (!oracle_check(f, fn, route, sanity_M)) {
        std::fprintf(stderr, "ABORT: %s failed its oracle sanity at M=%d — NO CURVE\n", route,
                     sanity_M);
        std::exit(1);
    }
    for (int M : Ms) {
        fill_x(k, M, 77 + M);
        Row r = time_arm([&](cudaStream_t s){ fn(xbuf.p, f.w, obuf.p, M, s); });
        const double tflops = 2.0 * n * k * M / (r.med * 1e6);
        std::printf("227-ROW route=%-22s thr=%3d N=%6d K=%6d M=%3d med_us=%9.2f min_us=%9.2f "
                    "max_us=%9.2f tflops=%5.2f\n", route, thr, n, k, M, r.med, r.mn, r.mx, tflops);
        std::fflush(stdout);
    }
}

struct Spec {
    const char* name;
    QType qtype; int n, k;
    std::vector<std::pair<std::string, ArmFn>> arms;
    std::vector<int> Ms;
};

}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    BENCH_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{}; BENCH_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("227-HDR cell=ACT-227-Mcurve device=%s sm_%d%d reps=%d warm=%d basis=cudaEvent-per-launch-single\n",
                prop.name, prop.major, prop.minor, kReps, kWarm);
    std::printf("227-HDR population=SYNTHETIC patterned fixtures at SERVED TP2 shapes; no "
                "served-bytes claim; readings (a)/(b)/(c) pre-registered in 226 doc and header\n");
    std::fflush(stdout);

    const std::vector<int> MsQ3{1, 2, 4, 8, 16, 32, 64};
    const std::vector<int> MsAll{1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64};

    for (auto [nm, n, k] : std::vector<std::tuple<const char*, int, int>>{
             {"gdn-qk-TP2", 2048, 5120}, {"gdn-vz-view-TP2", 3072, 5120},
             {"gdn-value_z-TP2", 6144, 5120}}) {
        Fixture f; f.build(QType::Q3G64_F16S, n, k, 4242);
        curve("q3served_door", f, a5e6::arm_q3_served_door, 0, MsQ3);
        if (a5e6::admits_c128(n, k)) {
            curve("C128product_belowFloor", f, a5e6::arm_q3_c128_product, a5e6::threads_c128(), MsQ3);
        } else {
            curve("C128twin_offCatalog", f, a5e6::arm_twin_c128, a5e6::threads_c128(), MsQ3);
        }
        curve("C16twin_offCatalog", f, a5e6::arm_twin_c16, a5e6::threads_c16(), MsQ3);
    }
    for (auto [nm, n, k] : std::vector<std::tuple<const char*, int, int>>{
             {"mlp-down-TP2", 5120, 8704}, {"outproj-TP2", 5120, 3072}}) {
        Fixture f; f.build(QType::Q3G64_F16S, n, k, 5353);
        curve("q3served_door", f, a5e6::arm_q3_served_door, 0, MsQ3);
        curve("C128twin_leakGuarded", f, a5e6::arm_twin_c128, a5e6::threads_c128(), MsQ3);
    }
    for (auto [nm, n, k] : std::vector<std::tuple<const char*, int, int>>{
             {"mlp-gate_up-TP2", 17408, 5120}, {"attn-query_key-TP2", 3584, 5120}}) {
        Fixture f; f.build(QType::Q4G64_F16S, n, k, 6464);
        curve("q4gemv_r1(servedT1)", f, a5e6::arm_q4_gemv, 0, {1}, 1);
        curve("q4simt_r8c4", f, a5e6::arm_q4_c4, 0, MsAll);
        curve("q4simt_r8c8", f, a5e6::arm_q4_c8, 0, MsAll);
    }
    {
        Fixture f; f.build(QType::Q5G64_F16S, 3584, 5120, 7575);
        curve("q5simt_r8c4(CONTROL)", f, a5e6::arm_q5_c4, 0, MsAll);
        curve("q5simt_r8c8", f, a5e6::arm_q5_c8, 0, MsAll);
    }
    std::printf("227-DONE arms=product-doors-and-launchers+named-twins; twins are PROBE ONLY, "
                "no catalog edit rides this cell; zero doors touched\n");
    return 0;
}
