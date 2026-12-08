#include "core/device.h"
#include "backend/hip/ops/q4g64_gemv.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using starlight::Weight;
using starlight::QType;
using starlight::QuantLayout;
using starlight::DType;
using starlight::hip_backend::ops::q4g64_gemv_batch;

namespace {

constexpr int kGroup = 64;

template <typename F>
float time_us(F&& fn, hipStream_t stream, int iters = 60) {
    for (int i = 0; i < 8; ++i) fn(stream);
    hipEvent_t a{}, b{};
    hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a, stream);
    for (int i = 0; i < iters; ++i) fn(stream);
    hipEventRecord(b, stream);
    hipEventSynchronize(b);
    float us = 0.f;
    hipEventElapsedTime(&us, a, b);
    hipEventDestroy(a); hipEventDestroy(b);
    return (us * 1000.f) / iters;
}

}

int main(int argc, char** argv) {
    const int n_rows = argc > 1 ? std::atoi(argv[1]) : 16384;
    const int kK = argc > 2 ? std::atoi(argv[2]) : 5120;
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));

    const std::int64_t groups = kK / kGroup;
    const std::int64_t code_bytes = (std::int64_t)n_rows * groups * (kGroup / 2);
    const std::int64_t scale_bytes = (std::int64_t)n_rows * groups * 2;
    std::vector<std::uint8_t> payload(static_cast<std::size_t>(code_bytes + scale_bytes));
    std::mt19937 rng(20261110u);
    for (std::size_t i = 0; i < static_cast<std::size_t>(code_bytes); ++i)
        payload[i] = static_cast<std::uint8_t>(rng() & 0xff);
    for (std::int64_t i = 0; i < scale_bytes / 2; ++i) {
        const float s = 0.001f * (1.0f + static_cast<float>(rng() % 200));
        _Float16 h = static_cast<_Float16>(s);
        std::uint16_t bits;
        std::memcpy(&bits, &h, 2);
        std::memcpy(&payload[code_bytes + i * 2], &bits, 2);
    }

    std::uint8_t* d_payload = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_payload, payload.size()));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_payload, payload.data(), payload.size(),
                                  hipMemcpyHostToDevice));
    Weight w{};
    w.payload = d_payload;
    w.payload_bytes = static_cast<std::uint64_t>(payload.size());
    w.qtype = QType::Q4G64_F16S;
    w.group_size = kGroup;
    w.ndim = 2;
    w.shape[0] = n_rows; w.shape[1] = kK;
    w.padded_shape[0] = n_rows; w.padded_shape[1] = kK;
    w.qdata = d_payload;
    w.qhigh = nullptr;
    w.scales = d_payload + code_bytes;
    w.n = n_rows; w.k = kK; w.group = kGroup;
    w.layout = QuantLayout::RowSplit;
    w.scale_dtype = DType::FP16;
    w.scale_ne[0] = kK / kGroup; w.scale_ne[1] = n_rows;

    const double gb = (code_bytes + scale_bytes) / 1e9;
    std::printf("payload %.3f GB  N=%d K=%d\n", gb, n_rows, kK);

    struct Arm { const char* name; const char* ring; const char* xhalf; const char* f16; bool tol; };
    Arm arms[2] = {
        {"f16", nullptr, nullptr, "1", true},
        {"default", nullptr, nullptr, nullptr, false},
    };
    if (const char* only = std::getenv("ARM_ONLY")) {
        if (std::strcmp(only, "f16") == 0) arms[1].name = "skip";
        else arms[0].name = "skip";
    }

    int rc = 0;
    for (int tokens = 1; tokens <= 8; tokens <<= 1) {
        std::vector<std::uint16_t> hx((std::size_t)tokens * kK);
        for (std::size_t i = 0; i < hx.size(); ++i)
            hx[i] = static_cast<std::uint16_t>(0x3c00 ^ (i * 2654435761u & 0x03ff));
        std::uint16_t* d_x = nullptr;
        std::uint16_t* d_out = nullptr;
        std::uint16_t* d_ref = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_x, hx.size() * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_out, (std::size_t)tokens * n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_ref, (std::size_t)tokens * n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));

        q4g64_gemv_batch(reinterpret_cast<const std::uint8_t*>(w.qdata),
                          reinterpret_cast<const std::uint16_t*>(w.scales), d_x, d_out, n_rows, kK, tokens, stream);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
        std::vector<std::uint16_t> ref((std::size_t)tokens * n_rows);
        STARLIGHT_GPU_CHECK(hipMemcpy(ref.data(), d_out, ref.size() * 2, hipMemcpyDeviceToHost));
        if (const char* of = std::getenv("DUMP_REF")) {
            char path[256];
            std::snprintf(path, sizeof(path), "%s_T%d.bin", of, tokens);
            FILE* f = std::fopen(path, "wb");
            std::fwrite(ref.data(), 2, ref.size(), f);
            std::fclose(f);
        }

        for (auto& arm : arms) {
            if (std::strcmp(arm.name, "skip") == 0) continue;
            if (arm.ring) setenv("STARLIGHT_HIP_Q4_RING", arm.ring, 1);
            else unsetenv("STARLIGHT_HIP_Q4_RING");
            if (arm.xhalf) setenv("STARLIGHT_HIP_Q4_XHALF", arm.xhalf, 1);
            else unsetenv("STARLIGHT_HIP_Q4_XHALF");
            if (arm.f16) setenv("STARLIGHT_HIP_Q4_F16OPS", arm.f16, 1);
            else unsetenv("STARLIGHT_HIP_Q4_F16OPS");
            const float us = time_us([&](hipStream_t s) {
                q4g64_gemv_batch(reinterpret_cast<const std::uint8_t*>(w.qdata),
                                 reinterpret_cast<const std::uint16_t*>(w.scales),
                                 d_x, d_out, n_rows, kK, tokens, s);
            }, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            q4g64_gemv_batch(reinterpret_cast<const std::uint8_t*>(w.qdata),
                          reinterpret_cast<const std::uint16_t*>(w.scales), d_x, d_out, n_rows, kK, tokens, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            std::vector<std::uint16_t> got(ref.size());
            STARLIGHT_GPU_CHECK(hipMemcpy(got.data(), d_out, got.size() * 2, hipMemcpyDeviceToHost));
            int diffs = 0;
            double max_rel = 0.0;
            int tol_bad = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                if (got[i] == ref[i]) continue;
                ++diffs;
                if (arm.tol) {
                    std::uint32_t a = (std::uint32_t)ref[i] << 16, b = (std::uint32_t)got[i] << 16;
                    float fa, fb; std::memcpy(&fa, &a, 4); std::memcpy(&fb, &b, 4);
                    const double den = std::fabs(fa) > 1e-30 ? std::fabs(fa) : 1e-30;
                    const double rel = std::fabs(fb - fa) / den;
                    if (rel > max_rel) max_rel = rel;
                    if (rel > 0.02) ++tol_bad;
                }
            }
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s  diffs=%d%s\n",
                        tokens, arm.name, us, gb / (us / 1e6), diffs,
                        arm.tol ? " (tolerance arm)" : "");
            if (arm.tol) { if (tol_bad) { std::printf("  TOL-FAIL: %d beyond 2%%, max_rel=%f\n", tol_bad, max_rel); rc = 1; } }
            else if (diffs) rc = 1;
        }
        STARLIGHT_GPU_CHECK(hipFree(d_x));
        STARLIGHT_GPU_CHECK(hipFree(d_out));
        STARLIGHT_GPU_CHECK(hipFree(d_ref));
    }
    unsetenv("STARLIGHT_HIP_Q4_RING");
    unsetenv("STARLIGHT_HIP_Q4_XHALF");
    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
    std::printf("%s q4_gemv_thru_bench\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
