#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "core/tensor.h"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_requant.h"
#include "backend/hip/ops/q3_swiglu_decode.cuh"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_plan.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#define HIP_CHECK(call)                                                                     \
    do {                                                                                    \
        hipError_t err = (call);                                                            \
        if (err != hipSuccess) {                                                            \
            std::cerr << "HIP error: " << hipGetErrorString(err) << " at " << __FILE__       \
                      << ":" << __LINE__ << std::endl;                                     \
            std::exit(1);                                                                   \
        }                                                                                   \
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

std::uint8_t fp8_e4m3_host(float v) {
    if (v == 0.0f) { return 0x80u & 0x0u; }
    const bool neg = v < 0.0f;
    float a = neg ? -v : v;
    std::uint8_t out;
    if (a >= 448.0f) {
        out = 0x7E;
    } else {
        int e = 0;
        std::frexp(a, &e);
        e -= 1;
        if (e < -6) {
            const float scaled = a * 512.0f;
            out = static_cast<std::uint8_t>(std::lrint(scaled) & 0x07);
        } else {
            const float q = a / std::ldexp(1.0f, e - 3);
            int m = static_cast<int>(std::lrint(q));
            if (m == 16) { m = 8; ++e; }
            if (e > 8) { out = 0x7E; }
            else { out = static_cast<std::uint8_t>(((e + 7) << 3) | (m & 7)); }
        }
    }
    return neg ? (out | 0x80) : out;
}

float fp8_e4m3_decode_host(std::uint8_t b) {
    const bool neg = (b & 0x80) != 0;
    const int exp = (b >> 3) & 0x0F;
    const int man = b & 0x07;
    float v;
    if (exp == 0) { v = std::ldexp(static_cast<float>(man), -9); }
    else if (exp == 15 && man == 7) { v = 448.0f; }
    else { v = std::ldexp(static_cast<float>(man | 0x08), exp - 10); }
    return neg ? -v : v;
}

bool buffers_identical(const std::vector<std::uint16_t>& a,
                       const std::vector<std::uint16_t>& b,
                       const char* label) {
    if (a.size() != b.size()) {
        std::cout << "[EQUIV] " << label << ": SIZE MISMATCH (" << a.size() << " vs "
                  << b.size() << ")\n";
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::cout << "[EQUIV] " << label << ": first diff at element " << i << " (0x"
                      << std::hex << a[i] << " vs 0x" << b[i] << std::dec << ")\n";
            return false;
        }
    }
    return true;
}

}

int main(int argc, char** argv) {
    bool mutate = false;
    bool e11_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mutate") == 0) mutate = true;
        if (std::strcmp(argv[i], "--e11-only") == 0) e11_only = true;
    }

    int gpu_count = 0;
    if (hipGetDeviceCount(&gpu_count) != hipSuccess || gpu_count == 0) {
        std::cout << "[EQUIV] no HIP GPU — SKIP (77)\n";
        return 77;
    }
    HIP_CHECK(hipSetDevice(0));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_rng(0, 255);
    std::uniform_real_distribution<float> x_rng(-0.5f, 0.5f);

    if (e11_only) { goto e11; }

    {
        constexpr int K = 5120;
        constexpr int N = 34816;
        constexpr int HalfRows = N / 2;
        constexpr int Groups = K / 64;
        constexpr int T = 37;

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

        starlight::DeviceArena ws(1024 * 1024);

        std::vector<std::uint16_t> out_ref(static_cast<std::size_t>(T) * HalfRows);
        std::vector<std::uint16_t> out_arm(static_cast<std::size_t>(T) * HalfRows);

        ::setenv("STARLIGHT_HIP_Q3_TTILE", "0", 1);
        starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out, out_ref.size() * 2, hipMemcpyDeviceToHost));

        ::setenv("STARLIGHT_HIP_Q3_TTILE", "1", 1);
        starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_arm.data(), d_out, out_arm.size() * 2, hipMemcpyDeviceToHost));
        ::setenv("STARLIGHT_HIP_Q3_TTILE", "0", 1);

        if (mutate) out_arm[out_arm.size() / 2] ^= 0x0001;
        const bool ok = buffers_identical(out_ref, out_arm, "E1 q3_linear_swiglu T=37");
        std::cout << "[E1] q3_linear_swiglu T-tile equivalence (T=37): "
                  << (ok ? "PASS (bit-identical)" : "FAIL") << "\n";

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_qdata));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
        if (!ok) {
            if (!mutate) return 1;
            std::cout << "[mutate] cell exit-1: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
        if (mutate) {
            std::cout << "[E1] mutate mode: expected FAIL but compare passed — self-check broken\n";
            return 4;
        }
    }

    {
        constexpr int N = 16384;
        constexpr int K = 5120;
        constexpr int T = 37;

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * N * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> out_ref(static_cast<std::size_t>(T) * N);
        std::vector<std::uint16_t> out_arm(static_cast<std::size_t>(T) * N);

        const float inv_divisor = 1.0f / 64.0f;

        ::setenv("STARLIGHT_HIP_TTILE", "0", 1);
        starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out, N};
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out, out_ref.size() * 2, hipMemcpyDeviceToHost));

        ::setenv("STARLIGHT_HIP_TTILE", "1", 1);
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_arm.data(), d_out, out_arm.size() * 2, hipMemcpyDeviceToHost));
        ::unsetenv("STARLIGHT_HIP_TTILE");
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);

        if (mutate) out_arm[7] ^= 0x8000;
        const bool ok = buffers_identical(out_ref, out_arm, "E2 mxfp4_gemv T=37");
        std::cout << "[E2] mxfp4_gemv T-tile equivalence (T=37): "
                  << (ok ? "PASS (bit-identical)" : "FAIL") << "\n";

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
        if (!ok) {
            if (!mutate) return 2;
            std::cout << "[mutate] cell exit-2: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
        if (mutate) {
            std::cout << "[E2] mutate mode: expected FAIL but compare passed — self-check broken\n";
            return 4;
        }
    }

    {
        constexpr int N = 1024;
        constexpr int K = 2048;
        constexpr int T = 1;

        std::vector<std::uint16_t> h_x(K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_x, K * 2));
        HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * N * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> out_ref(N), out_arm(N);
        const float inv_divisor = 1.0f / 64.0f;
        starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out, N};

        ::setenv("STARLIGHT_HIP_TTILE", "0", 1);
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out, N * 2, hipMemcpyDeviceToHost));

        ::setenv("STARLIGHT_HIP_TTILE", "1", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_arm.data(), d_out, N * 2, hipMemcpyDeviceToHost));
        ::setenv("STARLIGHT_HIP_TTILE", "0", 1);

        const bool ok = buffers_identical(out_ref, out_arm, "E3 mxfp4_gemv T=1 control");
        std::cout << "[E3] T=1 control (env arm set, T=1 path unchanged): "
                  << (ok ? "PASS (bit-identical)" : "FAIL") << "\n";

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
        if (!ok) return 3;
    }

    {
        constexpr int K = 5120;
        constexpr int N = 34816;
        constexpr int HalfRows = N / 2;
        constexpr int Groups = K / 64;
        constexpr int T = 77;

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

        starlight::DeviceArena ws(1024 * 1024);

        std::vector<std::uint16_t> out_ref(static_cast<std::size_t>(T) * HalfRows);
        std::vector<std::uint16_t> out_arm(static_cast<std::size_t>(T) * HalfRows);

        ::setenv("STARLIGHT_HIP_Q3_FP8", "1", 1);
        ::setenv("STARLIGHT_HIP_Q3_VPERM", "0", 1);
        starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out, out_ref.size() * 2, hipMemcpyDeviceToHost));

        ::setenv("STARLIGHT_HIP_Q3_VPERM", "1", 1);
        HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu), out_arm.size() / 2));
        starlight::ops::detail::q3_linear_swiglu_dispatch(t_x, w, t_out, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_arm.data(), d_out, out_arm.size() * 2, hipMemcpyDeviceToHost));
        ::setenv("STARLIGHT_HIP_Q3_VPERM", "0", 1);
        ::setenv("STARLIGHT_HIP_Q3_FP8", "0", 1);

        if (mutate) out_arm[out_arm.size() / 3] ^= 0x0001;
        const bool ok = buffers_identical(out_ref, out_arm, "E4 q3 fp8 rad vperm T=77");
        std::cout << "[E4] q3 fp8 rad vperm equivalence (T=77): "
                  << (ok ? "PASS (bit-identical)" : "FAIL") << "\n";

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_qdata));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_out));
        if (!ok) {
            if (!mutate) return 5;
            std::cout << "[mutate] cell exit-5: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
        if (mutate) {
            std::cout << "[E4] mutate mode: expected FAIL but compare passed — self-check broken\n";
            return 4;
        }
    }

    {
        constexpr int N = 5120;
        constexpr int K = 5120;

        std::vector<std::uint16_t> h_x(K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(N) * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> out_ref(N), out_arm(N);
        const float inv_divisor = 1.0f / 64.0f;
        starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out, N};

        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, 1, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out, N * 2, hipMemcpyDeviceToHost));

        HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu), N / 2));
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "2", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, 1, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_arm.data(), d_out, N * 2, hipMemcpyDeviceToHost));
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);

        int mismatches = 0;
        double max_abs = 0.0;
        double ref_sq = 0.0;
        for (int i = 0; i < N; ++i) {
            const float a = bf16_to_float_host(out_ref[i]);
            const float b = bf16_to_float_host(out_arm[i]);
            if (out_ref[i] != out_arm[i]) { ++mismatches; }
            const double d = std::abs(static_cast<double>(a) - b);
            if (d > max_abs) { max_abs = d; }
            ref_sq += static_cast<double>(a) * a;
        }
        const double rel_rms =
            std::sqrt(max_abs * max_abs) / (std::sqrt(ref_sq / N) + 1e-30);
        std::printf("[E5] wide T=1 GEMV: %d/%d outputs differ, max_abs=%.3e, max_abs/rms=%.2e\n",
                    mismatches, N, max_abs, rel_rms);
        const bool ok = rel_rms < 1e-2;
        if (!ok) {
            if (!mutate) return 6;
            std::cout << "[mutate] cell exit-6: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
    }

    {
        constexpr int N = 5120;
        constexpr int K = 5120;
        constexpr int T = 4;

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * N * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> out_ref(static_cast<std::size_t>(T) * N);
        std::vector<std::uint16_t> out_arm(static_cast<std::size_t>(T) * N);
        const float inv_divisor = 1.0f / 64.0f;
        starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out, N};

        ::setenv("STARLIGHT_HIP_TTILE", "1", 1);
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out, out_ref.size() * 2, hipMemcpyDeviceToHost));

        HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu),
                               static_cast<std::size_t>(out_arm.size()) * 2 / 4));
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "2", 1);
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_arm.data(), d_out, out_arm.size() * 2, hipMemcpyDeviceToHost));
        ::unsetenv("STARLIGHT_HIP_TTILE");
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);

        int mismatches = 0;
        double max_abs = 0.0;
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            if (out_ref[i] != out_arm[i]) { ++mismatches; }
            const double d = std::abs(static_cast<double>(bf16_to_float_host(out_ref[i])) -
                                      bf16_to_float_host(out_arm[i]));
            if (d > max_abs) { max_abs = d; }
        }
        std::printf("[E6] wide-ttile T=4: %d/%zu outputs differ, max_abs=%.3e\n", mismatches,
                    out_ref.size(), max_abs);
    }

    {
        constexpr int N = 5120;
        constexpr int K = 5120;
        constexpr int TMax = 33;
        const int t_cases[] = {2, 3, 4, 32, 33};

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(TMax) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(byte_rng(rng) & 0x7B);

        std::uint16_t* d_x = nullptr;
        std::uint8_t* d_codes = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint16_t* d_ref = nullptr;
        std::uint16_t* d_arm = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_ref, static_cast<std::size_t>(TMax) * N * 2));
        HIP_CHECK(hipMalloc(&d_arm, static_cast<std::size_t>(TMax) * N * 2));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));

        const float inv_divisor = 1.0f / 64.0f;
        std::vector<std::uint16_t> out_ref(static_cast<std::size_t>(TMax) * N);
        std::vector<std::uint16_t> out_arm(static_cast<std::size_t>(TMax) * N);

        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "2", 1);
        for (int t = 0; t < TMax; ++t) {
            starlight::ops::detail::Mxfp4StoreEpilogue ep{
                d_ref + static_cast<std::int64_t>(t) * N, N};
            starlight::ops::detail::launch_mxfp4_gemv(
                d_codes, d_scales, d_x + static_cast<std::int64_t>(t) * K, inv_divisor, N, K, 1,
                ep, stream);
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_ref, out_ref.size() * 2, hipMemcpyDeviceToHost));

        bool e7_ok = true;
        for (int tk : t_cases) {
            HIP_CHECK(hipMemsetD32(d_arm, static_cast<int>(0xDEADBEEFu),
                                   static_cast<std::size_t>(TMax) * N / 2));
            ::setenv("STARLIGHT_HIP_TTILE", "1", 1);
            starlight::ops::detail::Mxfp4StoreEpilogue ep{d_arm, N};
            starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, tk,
                                                   ep, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(out_arm.data(), d_arm, static_cast<std::size_t>(tk) * N * 2,
                                hipMemcpyDeviceToHost));
            ::unsetenv("STARLIGHT_HIP_TTILE");

            if (mutate && tk == 4) { out_arm[static_cast<std::size_t>(N)] ^= 0x8000; }

            int mismatches = 0;
            std::size_t first_bad = 0;
            int first_bad_tok = -1;
            for (int t = 0; t < tk; ++t) {
                for (int n = 0; n < N; ++n) {
                    const std::size_t i = static_cast<std::size_t>(t) * N + n;
                    if (out_ref[i] != out_arm[i]) {
                        ++mismatches;
                        if (first_bad_tok < 0) { first_bad = i; first_bad_tok = t; }
                    }
                }
            }
            std::printf("[E7] wide2 vs wide-ttile T=%d: %d/%d elements differ%s", tk, mismatches,
                        tk * N, mismatches ? "" : " (bit-identical per token)");
            if (mismatches != 0) {
                std::printf(", first at token %d elem %zu (0x%x vs 0x%x)", first_bad_tok,
                            first_bad, out_ref[first_bad], out_arm[first_bad]);
                e7_ok = false;
            }
            std::printf("\n");
        }
        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        HIP_CHECK(hipFree(d_ref));
        HIP_CHECK(hipFree(d_arm));
        if (!e7_ok) {
            if (!mutate) return 7;
            std::cout << "[mutate] cell exit-7: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
        if (mutate) {
            std::cout << "[E7] mutate mode: expected FAIL but compare passed — self-check broken\n";
            return 4;
        }
    }

    {
        std::normal_distribution<float> act_rng(0.0f, 0.6f);
        auto realistic_scale_byte = [&rng]() {
            const int e = 8 + static_cast<int>(rng() % 6);
            const int m = static_cast<int>(rng() % 8);
            return static_cast<std::uint8_t>((e << 3) | m);
        };

        const int shapes[][2] = {{5120, 5120}, {25600, 5120}, {5200, 5120}};
        bool e8_link_ok = true;
        for (const auto& shape : shapes) {
            const int N = shape[0];
            const int K = shape[1];
            constexpr int T = 4;

            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
            for (auto& v : h_x) v = fp32_to_bf16_host(act_rng(rng));
            std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
            for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
            const std::size_t scale_bytes =
                static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
            std::vector<std::uint8_t> h_scales(scale_bytes);
            for (auto& v : h_scales) v = realistic_scale_byte();

            std::uint16_t* d_x = nullptr;
            std::uint8_t* d_codes = nullptr;
            std::uint8_t* d_scales = nullptr;
            std::uint16_t* d_out = nullptr;
            HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
            HIP_CHECK(hipMalloc(&d_codes, h_codes.size()));
            HIP_CHECK(hipMalloc(&d_scales, h_scales.size()));
            HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * N * 2));
            HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_scales, h_scales.data(), h_scales.size(),
                                hipMemcpyHostToDevice));

            std::vector<std::uint16_t> a_t1(N), b_t1(N);
            std::vector<std::uint16_t> a_t4(static_cast<std::size_t>(T) * N);
            std::vector<std::uint16_t> b_t4(static_cast<std::size_t>(T) * N);
            const float inv_divisor = 1.0f / 64.0f;
            starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out, N};

            ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
            ::setenv("STARLIGHT_HIP_TTILE", "1", 1);
            starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, 1,
                                                   ep, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(a_t1.data(), d_out, N * 2, hipMemcpyDeviceToHost));
            starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T,
                                                   ep, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(a_t4.data(), d_out, a_t4.size() * 2, hipMemcpyDeviceToHost));

            ::setenv("STARLIGHT_HIP_GEMV_WIDE", "2", 1);
            HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu), N / 2));
            starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, 1,
                                                   ep, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(b_t1.data(), d_out, N * 2, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu),
                                   static_cast<std::size_t>(a_t4.size()) * 2 / 4));
            starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_scales, d_x, inv_divisor, N, K, T,
                                                   ep, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(b_t4.data(), d_out, b_t4.size() * 2, hipMemcpyDeviceToHost));
            ::unsetenv("STARLIGHT_HIP_TTILE");
            ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);

            auto census = [](const std::vector<std::uint16_t>& r,
                             const std::vector<std::uint16_t>& w) {
                std::size_t flips = 0;
                double max_abs = 0.0;
                for (std::size_t i = 0; i < r.size(); ++i) {
                    if (r[i] != w[i]) { ++flips; }
                    const double d = std::abs(static_cast<double>(bf16_to_float_host(r[i])) -
                                              bf16_to_float_host(w[i]));
                    if (d > max_abs) { max_abs = d; }
                }
                return std::make_pair(flips, max_abs);
            };
            const auto c_t1 = census(a_t1, b_t1);
            const auto c_t4 = census(a_t4, b_t4);
            std::size_t link_flips = 0;
            for (std::size_t i = 0; i < b_t1.size(); ++i) {
                if (b_t1[i] != b_t4[i]) { ++link_flips; }
            }
            if (link_flips != 0) { e8_link_ok = false; }

            std::printf(
                "[E8] N=%d K=%d: wide2-vs-scalar T=1 %zu/%zu flips (%.3f%%, max_abs=%.3e) | "
                "wide-ttile-vs-scalar-ttile T=4 %zu/%zu (%.3f%%) | wide2-vs-wide-ttile[t0] "
                "%zu (must be 0)\n",
                N, K, c_t1.first, N, 100.0 * static_cast<double>(c_t1.first) / N, c_t1.second,
                c_t4.first, a_t4.size(), 100.0 * static_cast<double>(c_t4.first) / a_t4.size(),
                link_flips);

            HIP_CHECK(hipFree(d_x));
            HIP_CHECK(hipFree(d_codes));
            HIP_CHECK(hipFree(d_scales));
            HIP_CHECK(hipFree(d_out));
        }
        if (!e8_link_ok) {
            if (!mutate) return 8;
            std::cout << "[mutate] cell exit-8: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
        if (mutate) {
            std::cout << "[E8] mutate mode: link leg covered by E7 mutate; census legs are "
                         "reports\n";
        }
    }

    {
        constexpr int N = 5120;
        constexpr int K = 5120;
        constexpr float kDiv = 64.0f;
        constexpr int T = 4;

        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
        for (auto& v : h_x) v = fp32_to_bf16_host(x_rng(rng));
        std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(N) * (K / 2));
        for (auto& v : h_codes) v = static_cast<std::uint8_t>(byte_rng(rng));
        const std::size_t scale_bytes =
            static_cast<std::size_t>((N + 127) / 128) * (K / 64) * 512;
        std::vector<std::uint8_t> h_scales(scale_bytes);
        for (auto& v : h_scales) v = static_cast<std::uint8_t>(8 + (rng() % 48) * 2);

        std::vector<std::uint8_t> mx_codes(h_codes.size());
        std::vector<std::uint8_t> ws(static_cast<std::size_t>(K / 32) * N);
        std::vector<std::uint8_t> wref(N);
        starlight::ops::detail::requant_nvfp4_to_mxfp4_host(h_codes.data(), h_scales.data(), N, K,
                                                         kDiv, mx_codes.data(), ws.data(),
                                                         wref.data());
        starlight::ops::detail::emit_e4m3_view_from_ws(ws.data(), N, K, h_scales.data());

        std::uint16_t *d_x = nullptr, *d_out = nullptr;
        std::uint8_t *d_codes = nullptr, *d_plane = nullptr, *d_ws = nullptr,
                     *d_wref = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * N * 2));
        HIP_CHECK(hipMalloc(&d_codes, mx_codes.size()));
        HIP_CHECK(hipMalloc(&d_plane, h_scales.size()));
        HIP_CHECK(hipMalloc(&d_ws, ws.size()));
        HIP_CHECK(hipMalloc(&d_wref, wref.size()));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, mx_codes.data(), mx_codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_plane, h_scales.data(), h_scales.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ws, ws.data(), ws.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wref, wref.data(), wref.size(), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> ref(static_cast<std::size_t>(T) * N);
        std::vector<std::uint16_t> arm(static_cast<std::size_t>(T) * N);
        const float inv_div = 1.0f / kDiv;

        ::setenv("STARLIGHT_HIP_GEMV_WIDE", "0", 1);
        ::setenv("STARLIGHT_HIP_TTILE", "0", 1);
        starlight::ops::detail::Mxfp4StoreEpilogue ep{d_out, N};
        starlight::ops::detail::launch_mxfp4_gemv(d_codes, d_plane, d_x, inv_div, N, K, T, ep,
                                               stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(ref.data(), d_out, ref.size() * 2, hipMemcpyDeviceToHost));

        HIP_CHECK(hipMemsetD32(d_out, static_cast<int>(0xDEADBEEFu),
                               static_cast<std::size_t>(T) * N / 2));
        ::setenv("STARLIGHT_HIP_MXFP4_DECODE", "1", 1);
        starlight::ops::detail::Mxfp4StoreEpilogue dec_ep{d_out, N};
        starlight::ops::detail::launch_mxfp4_mxfp4_decode(d_codes, d_ws, d_wref, d_x, N, K, T,
                                                        dec_ep, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(arm.data(), d_out, arm.size() * 2, hipMemcpyDeviceToHost));
        ::setenv("STARLIGHT_HIP_MXFP4_DECODE", "0", 1);

        double max_rel = 0.0;
        double max_abs = 0.0;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double a = bf16_to_float_host(ref[i]);
            const double b = bf16_to_float_host(arm[i]);
            const double scale = std::abs(a) + std::abs(b) + 1e-3;
            const double rel = std::abs(a - b) / scale;
            if (rel > max_rel) { max_rel = rel; }
            if (std::abs(a - b) > max_abs) { max_abs = std::abs(a - b); }
            sum_sq += a * a;
        }
        double host_ref = 0.0;
        for (int k = 0; k < K; ++k) {
            const std::uint8_t byte = mx_codes[static_cast<std::size_t>(k / 2)];
            const std::uint8_t nib = (k % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
            const float w = starlight::ops::detail::e2m1_mag_host(nib & 7) *
                            ((nib & 8) ? -1.0f : 1.0f) *
                            std::ldexp(1.0f, static_cast<int>(
                                                 ws[static_cast<std::size_t>(k / 32) * N]) -
                                              127);
            host_ref += static_cast<double>(w) * bf16_to_float_host(h_x[k]);
        }
        std::printf("[E10] row0: scalar=%.4f decode=%.4f host=%.4f\n",
                    bf16_to_float_host(ref[0]), bf16_to_float_host(arm[0]), host_ref);
        for (int t = 1; t < T; ++t) {
            std::printf("[E10] token %d first5: scalar", t);
            for (int n = 0; n < 5; ++n) {
                std::printf(" %.3f", bf16_to_float_host(ref[static_cast<std::size_t>(t) * N + n]));
            }
            std::printf(" | decode");
            for (int n = 0; n < 5; ++n) {
                std::printf(" %.3f", bf16_to_float_host(arm[static_cast<std::size_t>(t) * N + n]));
            }
            std::printf("\n");
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(ref.size()));
        std::printf("[E10] mxfp4-decode vs scalar (requantized): %zu elems, rms=%.3e, "
                    "max_abs=%.3e, max_abs/rms=%.3e\n",
                    ref.size(), rms, max_abs, max_abs / (rms + 1e-30));
        const bool ok = max_abs < 0.15 * (rms + 1e-30);
        std::cout << "[E10] mxfp4 decode integration: " << (ok ? "PASS" : "FAIL") << "\n";

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_out));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_plane));
        HIP_CHECK(hipFree(d_ws));
        HIP_CHECK(hipFree(d_wref));
        if (!ok) {
            if (!mutate) return 9;
            std::cout << "[mutate] cell exit-9: corruption DETECTED (red ok)\n";
        }
        else if (mutate) { return 4; }
        if (mutate) {
            std::cout
                << "[E10] mutate mode: tolerance cell — covered by E7 mutate; report only\n";
        }
    }

e11:
    for (int e11_leg = 0; e11_leg < 2; ++e11_leg) {
        const bool e11_bf16 = e11_leg == 0;
        if (e11_bf16) { ::unsetenv("STARLIGHT_HIP_Q3_DECODE_PREC"); }
        else { ::setenv("STARLIGHT_HIP_Q3_DECODE_PREC", "fp8", 1); }
        std::printf("[E11] leg %d: %s arm\n", e11_leg, e11_bf16 ? "bf16" : "fp8");
        constexpr int NI = 17408;
        constexpr int N = 2 * NI;
        constexpr int K = 5120;
        constexpr int T = 4;
        constexpr int GROUPS = K / 64;

        std::mt19937_64 rng(0x513decULL);
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(N) * GROUPS * 24);
        for (auto& b : codes) { b = static_cast<std::uint8_t>(rng() & 0xFF); }
        std::vector<std::uint8_t> scales(static_cast<std::size_t>(N) * GROUPS * 2);
        std::vector<float> scale_val(static_cast<std::size_t>(N) * GROUPS);
        for (std::size_t g = 0; g < scale_val.size(); ++g) {
            const std::uint32_t k = 16 + (rng() % 1009);
            const int p = 31 - __builtin_clz(k);
            const std::uint16_t bits =
                static_cast<std::uint16_t>(((p - 6 + 15) << 10) | ((k - (1 << p)) << (10 - p)));
            scales[g * 2] = static_cast<std::uint8_t>(bits & 0xFF);
            scales[g * 2 + 1] = static_cast<std::uint8_t>(bits >> 8);
            scale_val[g] = static_cast<float>(k) / 64.0f;
        }
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(T) * K);
        for (auto& v : h_x) {
            v = fp32_to_bf16_host(static_cast<float>(rng() % 4097) / 1024.0f - 2.0f);
        }

        std::uint16_t *d_x = nullptr, *d_out = nullptr;
        std::uint8_t *d_codes = nullptr, *d_scales = nullptr;
        HIP_CHECK(hipMalloc(&d_x, h_x.size() * 2));
        HIP_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(T) * NI * 2));
        HIP_CHECK(hipMalloc(&d_codes, codes.size()));
        HIP_CHECK(hipMalloc(&d_scales, scales.size()));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_codes, codes.data(), codes.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_scales, scales.data(), scales.size(), hipMemcpyHostToDevice));

        std::vector<std::uint16_t> arm(static_cast<std::size_t>(T) * NI, 0xBEEF);
        HIP_CHECK(hipMemcpy(d_out, arm.data(), arm.size() * 2, hipMemcpyHostToDevice));
        ::setenv("STARLIGHT_HIP_Q3_DECODE", "1", 1);
        const bool launched = starlight::ops::detail::launch_q3_swiglu_decode(
            d_x, d_codes, d_scales, d_out, T, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        if (!launched) {
            std::cout << "[E11] launcher refused — FAIL\n";
            return mutate ? 0 : 11;
        }
        HIP_CHECK(hipMemcpy(arm.data(), d_out, arm.size() * 2, hipMemcpyDeviceToHost));
        if (mutate) {
            std::size_t big = 0;
            double bigv = -1.0;
            for (std::size_t i = 0; i < arm.size(); ++i) {
                const double v = std::abs(bf16_to_float_host(arm[i]));
                if (v > bigv) { bigv = v; big = i; }
            }
            arm[big] ^= 0x8000;
            std::printf("[E11] mutate: flipped sign of out[%zu] (|v|=%.3e)\n", big, bigv);
        }

        double max_abs_fp8 = 0.0;
        double sum_sq_fp8 = 0.0;
        auto fp16_to_float_host = [](std::uint16_t h) {
            const int sign = (h >> 15) & 1;
            const int exp = (h >> 10) & 0x1F;
            const int man = h & 0x3FF;
            float v;
            if (exp == 0) { v = std::ldexp(static_cast<float>(man), -24); }
            else { v = std::ldexp(static_cast<float>(man | 0x400), exp - 25); }
            return sign ? -v : v;
        };
        for (int s = 0; s < 8; ++s) {
            std::printf("[E11][dbg] out[%d]=0x%08x\n", s, arm[s]);
        }
        {
            auto fp16h = [](std::uint16_t h) {
                const int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
                float v = exp == 0 ? std::ldexp(static_cast<float>(man), -24)
                                   : std::ldexp(static_cast<float>(man | 0x400), exp - 25);
                return sign ? -v : v;
            };
            for (int n = 0; n < 8; ++n) {
                const float gs = fp16h(static_cast<std::uint16_t>(
                    scales[static_cast<std::size_t>(n) * 160] |
                    (scales[static_cast<std::size_t>(n) * 160 + 1] << 8)));
                const float w0 = starlight::ops::detail::q3_decode_one(
                    &codes[static_cast<std::size_t>(n) * 1920], 0, gs);
                const std::uint16_t wb = fp32_to_bf16_host(w0);
                const float w1 = starlight::ops::detail::q3_decode_one(
                    &codes[static_cast<std::size_t>(n) * 1920], 1, gs);
                const std::uint16_t wb1 = fp32_to_bf16_host(w1);
                std::printf("[E11][dbg] host row%d: e0=0x%04x e1=0x%04x\n", n, wb, wb1);
            }
        }
        double max_abs = 0.0;
        double sum_sq = 0.0;
        std::size_t n_vals = 0;
        for (int t = 0; t < T; ++t) {
            const auto* x_t = &h_x[static_cast<std::size_t>(t) * K];
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                amax = std::max(amax, std::abs(bf16_to_float_host(x_t[k])));
            }
            const float a_scale = amax > 0.0f ? amax / 448.0f : 1.0f;
            for (int n = 0; n < NI; ++n) {
                double gate = 0.0;
                double up = 0.0;
                double gate8 = 0.0;
                double up8 = 0.0;
                for (int g = 0; g < GROUPS; ++g) {
                    const auto* gc = &codes[(static_cast<std::size_t>(n) * GROUPS + g) * 24];
                    const auto* uc =
                        &codes[(static_cast<std::size_t>(n + NI) * GROUPS + g) * 24];
                    const float gs = fp16_to_float_host(static_cast<std::uint16_t>(
                        scales[(static_cast<std::size_t>(n) * GROUPS + g) * 2] |
                        (scales[(static_cast<std::size_t>(n) * GROUPS + g) * 2 + 1] << 8)));
                    const float us = fp16_to_float_host(static_cast<std::uint16_t>(
                        scales[(static_cast<std::size_t>(n + NI) * GROUPS + g) * 2] |
                        (scales[(static_cast<std::size_t>(n + NI) * GROUPS + g) * 2 + 1]
                         << 8)));
                    const int k0 = g * 64;
                    for (int j = 0; j < 64; ++j) {
                        const float xv = bf16_to_float_host(x_t[k0 + j]);
                        const float wg =
                            starlight::ops::detail::q3_decode_one(gc, j, gs);
                        const float wu =
                            starlight::ops::detail::q3_decode_one(uc, j, us);
                        gate += static_cast<double>(wg) * xv;
                        up += static_cast<double>(wu) * xv;
                        double wgq, wuq, aq;
                        if (e11_bf16) {
                            wgq = static_cast<double>(bf16_to_float_host(
                                fp32_to_bf16_host(wg)));
                            wuq = static_cast<double>(bf16_to_float_host(
                                fp32_to_bf16_host(wu)));
                            aq = static_cast<double>(xv);
                        } else {
                            wgq = static_cast<double>(fp8_e4m3_decode_host(fp8_e4m3_host(wg)));
                            wuq = static_cast<double>(fp8_e4m3_decode_host(fp8_e4m3_host(wu)));
                            aq = static_cast<double>(
                                fp8_e4m3_decode_host(fp8_e4m3_host(xv / a_scale)));
                        }
                        gate8 += wgq * aq;
                        up8 += wuq * aq;
                    }
                }
                const double sg = gate / (1.0 + std::exp(-gate));
                const double ref = sg * up;
                const double sg8 = e11_bf16 ? gate8 : gate8 * a_scale;
                const double su8 = e11_bf16 ? up8 : up8 * a_scale;
                const double ref8 = (sg8 / (1.0 + std::exp(-sg8))) * su8;
                const double got = bf16_to_float_host(
                    arm[static_cast<std::size_t>(t) * NI + n]);
                if (!std::isfinite(ref8) || !std::isfinite(got)) {
                    std::printf("[E11] NON-FINITE output at t=%d n=%d ref8=%.6e got=%.6e "
                                "(0x%04x)\n",
                                t, n, ref8, got, arm[static_cast<std::size_t>(t) * NI + n]);
                    max_abs_fp8 = std::numeric_limits<double>::infinity();
                    break;
                }
                const double d8 = std::abs(ref8 - got);
                if (d8 > max_abs_fp8) { max_abs_fp8 = d8; }
                sum_sq_fp8 += ref8 * ref8;
                const double d = std::abs(ref - got);
                if (d > max_abs) { max_abs = d; }
                sum_sq += ref * ref;
                ++n_vals;
            }
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(n_vals));
        const double rms8 = std::sqrt(sum_sq_fp8 / static_cast<double>(n_vals));
        std::printf("[E11] q3 decode vs exact: rms=%.3e max_abs/rms=%.3e (fp8 noise class)\n",
                    rms, max_abs / (rms + 1e-30));
        std::printf("[E11] q3 decode vs host-fp8: %zu elems, rms=%.3e, max_abs=%.3e, "
                    "max_abs/rms=%.3e\n",
                    n_vals, rms8, max_abs_fp8, max_abs_fp8 / (rms8 + 1e-30));
        bool ok = std::isfinite(max_abs_fp8) && max_abs_fp8 < 0.05 * (rms8 + 1e-30);
        std::cout << "[E11] " << (e11_bf16 ? "bf16" : "fp8")
                  << " decode band: " << (ok ? "PASS" : "FAIL") << "\n";

        if (ok) {
            std::vector<std::uint16_t> x1(h_x.begin(), h_x.begin() + K);
            std::uint16_t *d_x1 = nullptr, *d_out1 = nullptr;
            HIP_CHECK(hipMalloc(&d_x1, x1.size() * 2));
            HIP_CHECK(hipMalloc(&d_out1, NI * 2));
            HIP_CHECK(hipMemcpy(d_x1, x1.data(), x1.size() * 2, hipMemcpyHostToDevice));
            std::vector<std::uint16_t> out1(NI, 0xBEEF);
            HIP_CHECK(hipMemcpy(d_out1, out1.data(), out1.size() * 2, hipMemcpyHostToDevice));
            (void)starlight::ops::detail::launch_q3_swiglu_decode(d_x1, d_codes, d_scales, d_out1,
                                                               1, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(out1.data(), d_out1, out1.size() * 2, hipMemcpyDeviceToHost));
            std::size_t diffs = 0;
            std::size_t first = SIZE_MAX;
            for (int n = 0; n < NI; ++n) {
                if (out1[n] != arm[n]) {
                    if (first == SIZE_MAX) { first = n; }
                    ++diffs;
                }
            }
            std::printf("[E11b] T1-vs-T4 row0 link: %zu/%d differ", diffs, NI);
            if (diffs) {
                std::printf(" (first n=%zu: T1=0x%04x T4=0x%04x)", first, out1[first],
                            arm[first]);
            }
            std::printf("\n");
            const bool link_ok = diffs == 0;
            std::cout << "[E11b] draft/verify link: " << (link_ok ? "PASS" : "FAIL") << "\n";
            HIP_CHECK(hipFree(d_x1));
            HIP_CHECK(hipFree(d_out1));
            if (!link_ok) { ok = false; }
        }

        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_out));
        HIP_CHECK(hipFree(d_codes));
        HIP_CHECK(hipFree(d_scales));
        if (!ok) return mutate ? 0 : 11 + e11_leg;
    }
    ::unsetenv("STARLIGHT_HIP_Q3_DECODE_PREC");

    HIP_CHECK(hipStreamDestroy(stream));
    std::cout << "[EQUIV] all cells PASS\n";
    return 0;
}
