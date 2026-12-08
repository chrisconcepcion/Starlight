#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <vector>

#include "core/tensor.h"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_requant.h"
#include "backend/hip/ops/q3_swiglu_decode.cuh"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_plan.h"

#define HIP_CHECK(call)                                                                  \
    do {                                                                                 \
        hipError_t err = (call);                                                         \
        if (err != hipSuccess) {                                                         \
            std::cerr << "HIP error: " << hipGetErrorString(err) << " at " << __FILE__   \
                      << ":" << __LINE__ << std::endl;                                   \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

std::uint16_t fp32_to_bf16_host(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_float_host(std::uint16_t x) {
    std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bench(std::function<void()> body, hipStream_t stream, int warm = 3, int reps = 20) {
    for (int i = 0; i < warm; ++i) { body(); }
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0, stream));
    for (int i = 0; i < reps; ++i) { body(); }
    HIP_CHECK(hipEventRecord(t1, stream));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0.f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    return ms / reps;
}

}

int main() {
    int gpu_count = 0;
    if (hipGetDeviceCount(&gpu_count) != hipSuccess || gpu_count == 0) {
        std::cout << "[RATE] no HIP GPU — SKIP (77)\n";
        return 77;
    }
    HIP_CHECK(hipSetDevice(0));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte_rng(0, 255);
    std::uniform_real_distribution<float> x_rng(-0.5f, 0.5f);

    {
        constexpr int K = 5120;
        constexpr int N = 34816;
        constexpr int HalfRows = N / 2;
        constexpr int Groups = K / 64;
        constexpr int T = 1018;

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_qdata(static_cast<std::size_t>(N) * Groups * 24);
        for (auto& v : h_qdata) v = static_cast<std::uint8_t>(byte_rng(rng));
        std::vector<std::uint8_t> h_scales(static_cast<std::size_t>(N) * Groups * 2);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_qdata = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_qdata, h_qdata.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * HalfRows * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qdata, h_qdata.data(), h_qdata.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        starlight::Tensor t_x{};
        t_x.data = d_x;
        t_x.dtype = starlight::DType::BF16;
        t_x.ne[0] = K; t_x.ne[1] = T; t_x.ne[2] = 1; t_x.ne[3] = 1;
        starlight::Tensor t_out{};
        t_out.data = d_out;
        t_out.dtype = starlight::DType::BF16;
        t_out.ne[0] = HalfRows; t_out.ne[1] = T; t_out.ne[2] = 1; t_out.ne[3] = 1;
        starlight::Weight w{};
        w.qdata = d_qdata;
        w.scales = d_scales;
        w.n = N;
        w.k = K;
        w.padded_shape[0] = N;
        w.padded_shape[1] = K;
        w.group_size = 64;
        w.group = 64;
        starlight::DeviceArena ws(64u * 1024 * 1024);

        ::setenv("STARLIGHT_HIP_Q3_VPERM", "0", 1);
        const float ms = bench(
            [&] { starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream); },
            stream);
        const double tf = static_cast<double>(N) * K * T * 2.0 / (ms * 1e-3) / 1e12;
        std::printf("[K1] q3 gate_up fp8 rad T=%d: %.3f ms/call  %.1f GFLOP  %.2f TF/s\n", T, ms,
                    static_cast<double>(N) * K * T * 2.0 / 1e9, tf);
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_qdata));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
    }

    {
        constexpr int N = 14336;
        constexpr int K = 5120;
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);
        const float inv_div = 1.0f / 64.0f;

        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(1024) * N * 2));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        for (int T : {255, 256}) {
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
            for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
            std::uint16_t* d_x = nullptr;
            HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
            HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));

            const float ms = bench(
                [&] {
                    starlight::ops::detail::launch_mxfp4_fp8_wmma<
                        starlight::ops::detail::Mxfp4Fp8EpilogueKind::Store>(
                        d_codes, d_scales, d_x, inv_div, N, K, T,
                        d_out, nullptr, nullptr, nullptr, stream);
                },
                stream);
            const double tf =
                static_cast<double>(N) * K * T * 2.0 / (ms * 1e-3) / 1e12;
            std::printf("[K%d] mxfp4 fp8 T=%d: %.3f ms/call  %.2f TF/s\n",
                        T == 255 ? 2 : 3, T, ms, tf);
            HIP_CHECK(hipFree(d_x));
        }
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
    }

    {
        ::setenv("STARLIGHT_HIP_MXFP4_DECODE", "1", 1);
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
        ::setenv("STARLIGHT_HIP_TTILE", "0", 1);
        const int shapes[][2] = {{5120, 5120}, {14336, 5120}, {5120, 17408}};
        for (const auto& sh : shapes) {
            const int N = sh[0];
            const int K = sh[1];
            constexpr float kDiv = 64.0f;

            std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
            for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
            const std::size_t scale_bytes =
                static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
            std::vector<std::uint8_t> h_scales(scale_bytes);
            for (auto& v : h_scales) v = static_cast<std::uint8_t>(8 + (rng() % 48) * 2);
            std::vector<std::uint8_t> mx_codes(h_codes.size());
            std::vector<std::uint8_t> ws(static_cast<std::size_t>(K / 32) * N);
            std::vector<std::uint8_t> wref(N);
            starlight::ops::detail::requant_nvfp4_to_mxfp4_host(
                h_codes.data(), h_scales.data(), N, K, kDiv, mx_codes.data(), ws.data(),
                wref.data());

            std::uint8_t *d_codes = nullptr, *d_ws = nullptr, *d_wref = nullptr,
                         *d_sc = nullptr;
            std::uint16_t *d_x = nullptr, *d_out = nullptr, *d_out_ref = nullptr;
            HIP_CHECK(hipMalloc(&d_codes, mx_codes.size()));
            HIP_CHECK(hipMalloc(&d_ws, ws.size()));
            HIP_CHECK(hipMalloc(&d_wref, wref.size()));
            HIP_CHECK(hipMalloc(&d_sc, h_scales.size()));
            HIP_CHECK(hipMalloc(&d_x, static_cast<std::size_t>(8) * K * 2));
            HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(8) * N * 2));
            HIP_CHECK(hipMalloc(&d_out_ref, static_cast<std::size_t>(8) * N * 2));
            HIP_CHECK(hipMemcpy(d_codes, mx_codes.data(), mx_codes.size(),
                                hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_ws, ws.data(), ws.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_wref, wref.data(), wref.size(), hipMemcpyHostToDevice));
            HIP_CHECK(
                hipMemcpy(d_sc, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

            {
                std::vector<std::uint16_t> h_x(K);
                for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
                HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * 2, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu), N / 2));
                starlight::ops::detail::Mxfp4StoreEpilogue dec_ep{d_out, N};
                starlight::ops::detail::launch_mxfp4_mxfp4_decode(d_codes, d_ws, d_wref, nullptr, d_x,
                                                               N, K, 1, dec_ep, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<std::uint16_t> h_out(N);
                HIP_CHECK(hipMemcpy(h_out.data(), d_out, N * 2, hipMemcpyDeviceToHost));
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    const std::uint8_t byte = mx_codes[k / 2];
                    const std::uint8_t nib = (k % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                    const float w = starlight::ops::detail::e2m1_mag_host(nib & 7) *
                                    ((nib & 8) ? -1.0f : 1.0f) *
                                    std::ldexp(1.0f, ws[static_cast<std::size_t>(k / 32) * N] -
                                                         127);
                    const float xv = bf16_to_float_host(h_x[k]);
                    ref += static_cast<double>(w) * xv;
                }
                const double got = bf16_to_float_host(h_out[0]);
                const double denom = std::abs(ref) + 1e-3;
                const double rel = std::abs(got - ref) / denom;
                std::printf("[K4] sanity N=%d K=%d: host_ref=%.4f kernel=%.4f rel=%.3e\n", N, K,
                            ref, got, rel);
            }

            for (int T : {1, 4}) {
                std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
                for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
                HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));

                const float ms_ref = bench(
                    [&] {
                        starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out_ref, N};
                        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_sc, d_x, 1.0f / kDiv,
                                                               N, K, T, ep, stream);
                    },
                    stream);
                const float ms_mx = bench(
                    [&] {
                        starlight::ops::detail::Mxfp4StoreEpilogue dec_ep{d_out, N};
                        starlight::ops::detail::launch_mxfp4_mxfp4_decode(d_codes, d_ws, d_wref, nullptr,
                                                                       d_x, N, K, T, dec_ep,
                                                                       stream);
                    },
                    stream);
                std::printf(
                    "[K4] N=%d K=%d T=%d: scalar %.1f us | mxfp4-decode %.1f us  (%.2fx)\n", N,
                    K, T, ms_ref * 1e3, ms_mx * 1e3, ms_ref / ms_mx);
            }
            HIP_CHECK(hipFree(d_codes));
            HIP_CHECK(hipFree(d_ws));
            HIP_CHECK(hipFree(d_wref));
            HIP_CHECK(hipFree(d_sc));
            HIP_CHECK(hipFree(d_x));
            HIP_CHECK(hipFree(d_out));
            HIP_CHECK(hipFree(d_out_ref));
        }
        ::setenv("STARLIGHT_HIP_MXFP4_DECODE", "0", 1);
    }

    {
        constexpr int K = 5120;
        constexpr int N = 34816;
        constexpr int HalfRows = N / 2;
        constexpr int Groups = K / 64;

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(32) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_qdata(static_cast<std::size_t>(N) * Groups * 24);
        for (auto& v : h_qdata) v = static_cast<std::uint8_t>(byte_rng(rng));
        std::vector<std::uint8_t> h_scales(static_cast<std::size_t>(N) * Groups * 2);
        for (std::size_t si = 0; si < h_scales.size(); si += 2) {
            h_scales[si] = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);
            h_scales[si + 1] = static_cast<std::uint8_t>(0x10u | (byte_rng(rng) & 0x0Fu));
        }

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_qdata = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_qdata, h_qdata.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(32) * HalfRows * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qdata, h_qdata.data(), h_qdata.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        ::setenv("STARLIGHT_HIP_Q3_DECODE", "1", 1);
        starlight::Tensor t_x{};
        t_x.data = d_x;
        t_x.dtype = starlight::DType::BF16;
        t_x.ne[0] = K; t_x.ne[1] = 32; t_x.ne[2] = 1; t_x.ne[3] = 1;
        starlight::Tensor t_out{};
        t_out.data = d_out;
        t_out.dtype = starlight::DType::BF16;
        t_out.ne[0] = HalfRows; t_out.ne[1] = 32; t_out.ne[2] = 1; t_out.ne[3] = 1;
        starlight::Weight w{};
        w.qdata = d_qdata;
        w.scales = d_scales;
        w.n = N;
        w.k = K;
        w.padded_shape[0] = N;
        w.padded_shape[1] = K;
        w.group_size = 64;
        w.group = 64;
        starlight::DeviceArena ws(64u * 1024 * 1024);

        struct Q3Arm {
            const char* name;
            const char* prec;
        };
        const Q3Arm arms[] = {{"legacy", "off"}, {"bf16", nullptr}, {"fp8", "fp8"}};
        for (const auto& arm : arms) {
            if (arm.prec != nullptr && std::strcmp(arm.prec, "off") == 0) {
                ::setenv("STARLIGHT_HIP_Q3_DECODE", "0", 1);
            } else {
                ::setenv("STARLIGHT_HIP_Q3_DECODE", "1", 1);
                if (arm.prec == nullptr) { ::unsetenv("STARLIGHT_HIP_Q3_DECODE_PREC"); }
                else { ::setenv("STARLIGHT_HIP_Q3_DECODE_PREC", arm.prec, 1); }
            }
            for (int T : {1, 3, 4}) {
                t_x.ne[1] = T;
                t_out.ne[1] = T;
                const float ms = bench(
                    [&] { starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream); },
                    stream);
                std::printf("[K5] %s T=%d: %.1f us\n", arm.name, T, ms * 1e3);
            }
        }
        ::unsetenv("STARLIGHT_HIP_Q3_DECODE_PREC");
        ::setenv("STARLIGHT_HIP_Q3_DECODE_PREC", "fp8", 1);
        ::setenv("STARLIGHT_HIP_Q3_DECODE", "1", 1);
        {
            std::vector<std::uint16_t> h_f8;
            for (int T : {1, 3, 4}) {
                t_x.ne[1] = T;
                t_out.ne[1] = T;
                const std::size_t bytes = static_cast<std::size_t>(T) * HalfRows * 2;
                float tf8 = 0.f, ti8 = 0.f;
                std::vector<std::uint16_t> h_i8;
                for (int arm = 0; arm < 2; ++arm) {
                    ::setenv("STARLIGHT_HIP_Q3_I8", arm == 1 ? "1" : "0", 1);
                    const float ms = bench(
                        [&] { starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream); },
                        stream);
                    if (arm == 0) {
                        tf8 = ms * 1e3f;
                        h_f8.resize(bytes / 2);
                        HIP_CHECK(hipMemcpy(h_f8.data(), t_out.data, bytes,
                                            hipMemcpyDeviceToHost));
                    } else {
                        ti8 = ms * 1e3f;
                        h_i8.resize(bytes / 2);
                        HIP_CHECK(hipMemcpy(h_i8.data(), t_out.data, bytes,
                                            hipMemcpyDeviceToHost));
                    }
                }
                ::setenv("STARLIGHT_HIP_Q3_I8", "0", 1);
                auto bf = [](std::uint16_t x) {
                    std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
                    float f; std::memcpy(&f, &u, 4); return f;
                };
                double maxabs = 0.0;
                std::size_t nan_ct = 0;
                for (std::size_t i = 0; i < h_f8.size(); ++i) {
                    const float a = bf(h_f8[i]), b = bf(h_i8[i]);
                    if (std::isnan(a) || std::isnan(b)) { ++nan_ct; continue; }
                    const double d = std::fabs(static_cast<double>(a) - b);
                    if (d > maxabs) { maxabs = d; }
                }
                std::printf("[K5] i8-vs-fp8 T=%d: fp8 %.1f us | i8 %.1f us (%+.1f%%) "
                            "maxabs=%.5f nan=%zu/%zu\n",
                            T, tf8, ti8, (ti8 - tf8) / (tf8 > 0.f ? tf8 : 1.f) * 100.0f,
                            maxabs, nan_ct, h_f8.size());
            }
        }

        {
            const char* kv = std::getenv("STARLIGHT_Q3_PAIRK");
            const bool pairk_env = kv != nullptr && kv[0] == '1';
            std::uint16_t* d_out2 = nullptr;
            HIP_CHECK(hipMalloc(&d_out2, static_cast<std::size_t>(32) * HalfRows * 2));
            std::vector<std::uint16_t> h_a(static_cast<std::size_t>(4) * HalfRows);
            std::vector<std::uint16_t> h_b(h_a.size());
            int total_bad = 0;
            for (int fill = 0; fill < 2; ++fill) {
                if (fill == 1) {
                    for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
                    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
                }
                for (int T : {1, 3, 4}) {
                    const std::size_t bytes = static_cast<std::size_t>(T) * HalfRows * 2;
                    HIP_CHECK(hipMemset(d_out, 0xEE, bytes));
                    HIP_CHECK(hipMemset(d_out2, 0xDD, bytes));
                    HIP_CHECK(hipDeviceSynchronize());
                    const bool ok0 = starlight::ops::detail::launch_q3_swiglu_decode(
                        d_x, d_qdata, d_scales, d_out, T, stream, 0);
                    const bool ok1 = starlight::ops::detail::launch_q3_swiglu_decode(
                        d_x, d_qdata, d_scales, d_out2, T, stream, 1);
                    HIP_CHECK(hipMemcpy(h_a.data(), d_out, bytes, hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(h_b.data(), d_out2, bytes, hipMemcpyDeviceToHost));
                    HIP_CHECK(hipDeviceSynchronize());
                    const int bad = (ok0 && ok1) ? std::memcmp(h_a.data(), h_b.data(), bytes) : 1;
                    if (bad != 0) { ++total_bad; }
                    std::printf("[K5] pairk-vs-orig tensor T=%d fill=%d: %s%s\n", T, fill,
                                bad == 0 ? "EXACT" : "MISMATCH-FAIL",
                                (ok0 && ok1) ? "" : " LAUNCH-FAIL");
                }
            }
            for (int T : {1, 3, 4}) {
                const float ms0 = bench(
                    [&] {
                        starlight::ops::detail::launch_q3_swiglu_decode(d_x, d_qdata, d_scales,
                                                                     d_out, T, stream, 0);
                    },
                    stream);
                const float ms1 = bench(
                    [&] {
                        starlight::ops::detail::launch_q3_swiglu_decode(d_x, d_qdata, d_scales,
                                                                     d_out2, T, stream, 1);
                    },
                    stream);
                std::printf("[K5] q3-kernel-boundary T=%d: orig %.1f us | pairk %.1f us | %+.1f%%\n",
                            T, ms0 * 1e3, ms1 * 1e3, ms0 > 0.f ? (ms1 - ms0) / ms0 * 1e2 : 0.f);
            }
            std::printf("[K5] pairk oracle verdict: %s (env STARLIGHT_Q3_PAIRK=%d; in-process force governs)\n",
                        total_bad == 0 ? "ALL-EXACT" : "MISMATCH-FAIL", pairk_env ? 1 : 0);
            HIP_CHECK(hipFree(d_out2));
        }
        {
            std::uint16_t* d_out_reg = nullptr;
            HIP_CHECK(hipMalloc(&d_out_reg, static_cast<std::size_t>(32) * HalfRows * 2));
            int reg_total_bad = 0;
            std::vector<std::uint16_t> h_orig(static_cast<std::size_t>(4) * HalfRows);
            std::vector<std::uint16_t> h_reg(h_orig.size());
            for (int fill = 0; fill < 2; ++fill) {
                if (fill == 1) {
                    for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
                    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
                }
                for (int T : {1, 3, 4}) {
                    const std::size_t bytes = static_cast<std::size_t>(T) * HalfRows * 2;
                    HIP_CHECK(hipMemset(d_out, 0xEE, bytes));
                    HIP_CHECK(hipMemset(d_out_reg, 0xDD, bytes));
                    HIP_CHECK(hipDeviceSynchronize());
                    const bool ok0 = starlight::ops::detail::launch_q3_swiglu_decode(
                        d_x, d_qdata, d_scales, d_out, T, stream, 0, 0);
                    const bool ok1 = starlight::ops::detail::launch_q3_swiglu_decode(
                        d_x, d_qdata, d_scales, d_out_reg, T, stream, 0, 1);
                    HIP_CHECK(hipMemcpy(h_orig.data(), d_out, bytes, hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(h_reg.data(), d_out_reg, bytes, hipMemcpyDeviceToHost));
                    HIP_CHECK(hipDeviceSynchronize());
                    const int bad = (ok0 && ok1) ? std::memcmp(h_orig.data(), h_reg.data(), bytes) : 1;
                    if (bad != 0) { ++reg_total_bad; }
                    std::printf("[K5] regfed-vs-orig tensor T=%d fill=%d: %s%s\n", T, fill,
                                bad == 0 ? "EXACT" : "MISMATCH-FAIL",
                                (ok0 && ok1) ? "" : " LAUNCH-FAIL");
                }
            }
            for (int T : {1, 3, 4}) {
                const float ms0 = bench(
                    [&] {
                        starlight::ops::detail::launch_q3_swiglu_decode(d_x, d_qdata, d_scales,
                                                                     d_out, T, stream, 0, 0);
                    },
                    stream);
                const float ms1 = bench(
                    [&] {
                        starlight::ops::detail::launch_q3_swiglu_decode(d_x, d_qdata, d_scales,
                                                                     d_out_reg, T, stream, 0, 1);
                    },
                    stream);
                std::printf("[K5] q3-regfed-boundary T=%d: orig %.1f us | regfed %.1f us | %+.1f%%\n",
                            T, ms0 * 1e3, ms1 * 1e3, ms0 > 0.f ? (ms1 - ms0) / ms0 * 1e2 : 0.f);
            }
            std::printf("[K5] regfed oracle verdict: %s\n",
                        reg_total_bad == 0 ? "ALL-EXACT" : "MISMATCH-FAIL");
            HIP_CHECK(hipFree(d_out_reg));
        }
        {
            const int Tc = 3;
            t_x.ne[1] = Tc;
            t_out.ne[1] = Tc;
            std::vector<std::uint16_t> h_ref(static_cast<std::size_t>(Tc) * HalfRows);
            std::vector<std::uint16_t> h_xpd(h_ref.size());
            std::uint16_t* d_out2 = nullptr;
            HIP_CHECK(hipMalloc(&d_out2, h_ref.size() * 2));
            HIP_CHECK(hipDeviceSynchronize());
            if (std::getenv("STARLIGHT_HIP_Q3_EXPAND_MODE") == nullptr) {
                ::setenv("STARLIGHT_HIP_Q3_EXPAND_MODE", "2", 1);
            }
            starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream);
            HIP_CHECK(hipMemcpy(h_ref.data(), d_out, h_ref.size() * 2, hipMemcpyDeviceToHost));
            starlight::ops::detail::q3_dec_expand_at_load(
                d_qdata, d_scales, static_cast<std::size_t>(N), static_cast<std::size_t>(K));
            starlight::Tensor t_out2 = t_out;
            t_out2.data = d_out2;
            starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out2, ws, stream);
            HIP_CHECK(hipMemcpy(h_xpd.data(), d_out2, h_xpd.size() * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(d_out2));
            const int bad = std::memcmp(h_ref.data(), h_xpd.data(), h_ref.size() * 2);
            const int fmt =
                starlight::ops::detail::q3_expanded_get(d_qdata).fmt;
            const bool reg_ok = fmt != 0;
            std::printf("[K5] packed-vs-expanded (fmt=%d) bit-exact T=%d: %s%s\n", fmt, Tc,
                        bad == 0 ? "EXACT" : "MISMATCH-FAIL",
                        reg_ok ? "" : " REGISTRY-MISS-FAIL");
            if (bad != 0 || !reg_ok) {
                std::printf("[K5] FAIL: nibble staging diverged or registry missed\n");
            }
        }
        const char* xname =
            starlight::ops::detail::q3_expanded_get(d_qdata).fmt == 0 ? "fp8-x-PACKED-FALLBACK"
                                                                   : "fp8-x";
        for (int T : {1, 3, 4}) {
            t_x.ne[1] = T;
            t_out.ne[1] = T;
            const float ms = bench(
                [&] { starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream); },
                stream);
            std::printf("[K5] %s T=%d: %.1f us\n", xname, T, ms * 1e3);
        }
        ::unsetenv("STARLIGHT_HIP_Q3_EXPAND_MODE");
        {
            std::vector<std::uint8_t> h_q2 = h_qdata;
            std::uint8_t* d_q2 = nullptr;
            HIP_CHECK(hipMalloc(&d_q2, h_q2.size()));
            HIP_CHECK(hipMemcpy(d_q2, h_q2.data(), h_q2.size(), hipMemcpyHostToDevice));
            starlight::Weight w2 = w;
            w2.qdata = d_q2;
            const int Tc = 3;
            t_x.ne[1] = Tc;
            t_out.ne[1] = Tc;
            std::vector<std::uint16_t> h_ref8(static_cast<std::size_t>(Tc) * HalfRows);
            std::vector<std::uint16_t> h_dwn4(h_ref8.size());
            ::unsetenv("STARLIGHT_Q3_DWN");
            starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w2, t_out, ws, stream);
            HIP_CHECK(hipMemcpy(h_ref8.data(), d_out, h_ref8.size() * 2,
                                hipMemcpyDeviceToHost));
            ::setenv("STARLIGHT_Q3_DWN", "4", 1);
            starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w2, t_out, ws, stream);
            HIP_CHECK(hipMemcpy(h_dwn4.data(), d_out, h_dwn4.size() * 2,
                                hipMemcpyDeviceToHost));
            const int bad = std::memcmp(h_ref8.data(), h_dwn4.data(), h_ref8.size() * 2);
            std::printf("[K5] dwn8-vs-dwn4 packed bit-exact T=%d: %s\n", Tc,
                        bad == 0 ? "EXACT" : "MISMATCH-FAIL");
            for (int T : {1, 3, 4}) {
                t_x.ne[1] = T;
                t_out.ne[1] = T;
                const float ms = bench(
                    [&] { starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w2, t_out, ws, stream); },
                    stream);
                std::printf("[K5] fp8-dwn4 T=%d: %.1f us\n", T, ms * 1e3);
            }
            ::unsetenv("STARLIGHT_Q3_DWN");
            HIP_CHECK(hipFree(d_q2));
        }
        ::unsetenv("STARLIGHT_HIP_Q3_DECODE_PREC");
        ::setenv("STARLIGHT_HIP_Q3_DECODE", "0", 1);
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_qdata));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
    }

    {
        constexpr int K = 5120;
        constexpr int HEADS = 48;
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(8) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint16_t> h_w(static_cast<std::size_t>(HEADS) * K);
        for (auto& v : h_w) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<float> h_bias(HEADS);
        for (auto& v : h_bias) v = x_rng(rng);

        std::uint16_t* d_x = nullptr;
        std::uint16_t* d_aw = nullptr;
        std::uint16_t* d_bw = nullptr;
        float* d_abias = nullptr;
        float* d_g = nullptr;
        float* d_beta = nullptr;
        float* d_g2 = nullptr;
        float* d_beta2 = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_aw, h_w.size() * 2));
        HIP_CHECK(hipMalloc(&d_bw, h_w.size() * 2));
        HIP_CHECK(hipMalloc(&d_abias, h_bias.size() * 4));
        HIP_CHECK(hipMalloc(&d_g, static_cast<std::size_t>(HEADS) * 8 * 4));
        HIP_CHECK(hipMalloc(&d_beta, static_cast<std::size_t>(HEADS) * 8 * 4));
        HIP_CHECK(hipMalloc(&d_g2, static_cast<std::size_t>(HEADS) * 8 * 4));
        HIP_CHECK(hipMalloc(&d_beta2, static_cast<std::size_t>(HEADS) * 8 * 4));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_aw, h_w.data(), h_w.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_bw, h_w.data(), h_w.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_abias, h_bias.data(), h_bias.size() * 4, hipMemcpyHostToDevice));

        starlight::Tensor t_x{};
        t_x.data = d_x;
        t_x.dtype = starlight::DType::BF16;
        t_x.ne[0] = K; t_x.ne[1] = 8; t_x.ne[2] = 1; t_x.ne[3] = 1;
        starlight::Weight w{};
        w.qtype = starlight::QType::BF16_CTRL;
        w.layout = starlight::QuantLayout::Contiguous;
        w.qdata = d_aw;
        w.n = HEADS; w.k = K;
        w.padded_shape[0] = HEADS; w.padded_shape[1] = K;
        starlight::Weight wb = w;
        wb.qdata = d_bw;
        starlight::Tensor t_alog{};
        t_alog.data = d_abias;
        t_alog.dtype = starlight::DType::FP32;
        t_alog.ne[0] = HEADS; t_alog.ne[1] = 1; t_alog.ne[2] = 1; t_alog.ne[3] = 1;
        starlight::Tensor t_g{}, t_beta{};
        t_g.data = d_g; t_g.dtype = starlight::DType::FP32;
        t_g.ne[0] = HEADS; t_g.ne[1] = 8; t_g.ne[2] = 1; t_g.ne[3] = 1;
        t_beta = t_g;
        t_beta.data = d_beta;
        starlight::DeviceArena ws6(16u * 1024 * 1024);

        struct GdnArm {
            const char* name;
            int ks;
        };
        const GdnArm arms[] = {{"gdn-ks0", 0}, {"gdn-ks2", 2}, {"gdn-ks4", 4}, {"gdn-ks8", 8}};
        for (const auto& arm : arms) {
            char ksenv[2] = {static_cast<char>('0' + arm.ks), 0};
            ::setenv("STARLIGHT_HIP_GDN_GATING_KS", arm.ks == 0 ? "0" : ksenv, 1);
            for (int T : {1, 3, 4, 8}) {
                t_x.ne[1] = T;
                t_g.ne[1] = T;
                t_beta.ne[1] = T;
                const float ms = bench([&] {
                    starlight::ops::detail::bf16_gdn_gating_dispatch(
                        t_x, w, wb, t_alog, t_alog, ws6, t_g, t_beta, stream);
                }, stream);
                std::printf("[K6] %s T=%d: %.1f us\n", arm.name, T, ms * 1e3);
            }
        }
        {
            t_x.ne[1] = 4;
            t_g.ne[1] = 4;
            t_beta.ne[1] = 4;
            std::vector<float> g0(HEADS * 4), b0(HEADS * 4), g8(HEADS * 4), b8(HEADS * 4);
            ::setenv("STARLIGHT_HIP_GDN_GATING_KS", "0", 1);
            starlight::ops::detail::bf16_gdn_gating_dispatch(
                t_x, w, wb, t_alog, t_alog, ws6, t_g, t_beta, stream);
            HIP_CHECK(hipMemcpy(g0.data(), d_g, g0.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(b0.data(), d_beta, b0.size() * 4, hipMemcpyDeviceToHost));
            ::setenv("STARLIGHT_HIP_GDN_GATING_KS", "8", 1);
            t_g.data = d_g2;
            t_beta.data = d_beta2;
            starlight::ops::detail::bf16_gdn_gating_dispatch(
                t_x, w, wb, t_alog, t_alog, ws6, t_g, t_beta, stream);
            t_g.data = d_g;
            t_beta.data = d_beta;
            HIP_CHECK(hipMemcpy(g8.data(), d_g2, g8.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(b8.data(), d_beta2, b8.size() * 4, hipMemcpyDeviceToHost));
            float mg = 0.f, mb = 0.f;
            for (std::size_t i = 0; i < g0.size(); ++i) {
                mg = std::max(mg, std::fabs(g0[i] - g8[i]));
                mb = std::max(mb, std::fabs(b0[i] - b8[i]));
            }
            std::printf("[K6] ks0-vs-ks8 max_abs g=%.3e beta=%.3e (order-shift witness)\n", mg,
                        mb);
        }
        ::unsetenv("STARLIGHT_HIP_GDN_GATING_KS");
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_aw));
        HIP_CHECK(hipFree(d_bw));
        HIP_CHECK(hipFree(d_abias));
        HIP_CHECK(hipFree(d_g));
        HIP_CHECK(hipFree(d_beta));
        HIP_CHECK(hipFree(d_g2));
        HIP_CHECK(hipFree(d_beta2));
    }

    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
