#include "backend/hip/ops/qgemm_wmma.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstring>
#include <random>
#include <vector>

using starlight::DType;
using starlight::QType;
using starlight::QuantLayout;
using starlight::Weight;
using starlight::hip_backend::ops::qgemm_wmma;
using starlight::hip_backend::ops::qgemm_wmma_t16_attributes;

namespace {

constexpr int kN = 141312;
constexpr int kK = 5120;
constexpr int kGroup = 64;

std::uint16_t f32_to_bf16_host(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

template <typename F>
float run_bench(F&& func, hipStream_t stream) {
    constexpr int warmup = 20;
    constexpr int iters = 100;
    for (int i = 0; i < warmup; ++i) func(stream);

    hipEvent_t start{}, stop{};
    STARLIGHT_GPU_CHECK(hipEventCreate(&start));
    STARLIGHT_GPU_CHECK(hipEventCreate(&stop));
    STARLIGHT_GPU_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) func(stream);
    STARLIGHT_GPU_CHECK(hipEventRecord(stop, stream));
    STARLIGHT_GPU_CHECK(hipEventSynchronize(stop));

    float ms = 0.0f;
    STARLIGHT_GPU_CHECK(hipEventElapsedTime(&ms, start, stop));
    STARLIGHT_GPU_CHECK(hipEventDestroy(start));
    STARLIGHT_GPU_CHECK(hipEventDestroy(stop));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "race") == 0) {
        hipStream_t stream;
        STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));
        const int n_rows = kN;
        std::mt19937 rng(20261105u);
        const std::int64_t cb = (std::int64_t)n_rows * (kK / 2);
        const std::int64_t hb = (std::int64_t)n_rows * (kK / 8);
        const std::int64_t sb = (std::int64_t)n_rows * (kK / kGroup) * 2;
        std::vector<std::uint8_t> payload(static_cast<std::size_t>(cb + hb + sb));
        for (auto& b : payload) b = static_cast<std::uint8_t>(rng() & 0xff);
        std::uint8_t* d_payload = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_payload, payload.size()));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_payload, payload.data(), payload.size(), hipMemcpyHostToDevice));
        Weight w{};
        w.payload = d_payload; w.payload_bytes = static_cast<std::uint64_t>(payload.size());
        w.qtype = QType::Q5G64_F16S; w.group_size = kGroup; w.ndim = 2;
        w.shape[0] = n_rows; w.shape[1] = kK; w.padded_shape[0] = n_rows; w.padded_shape[1] = kK;
        w.qdata = d_payload; w.qhigh = d_payload + cb; w.scales = d_payload + cb + hb;
        w.n = n_rows; w.k = kK; w.group = kGroup; w.layout = QuantLayout::RowSplit;
        w.scale_dtype = DType::FP16; w.scale_ne[0] = kK / kGroup; w.scale_ne[1] = n_rows;
        std::vector<std::uint16_t> hx(kK);
        for (auto& v : hx) v = f32_to_bf16_host(float((rng() % 251) - 125) * 0.0031f);
        std::uint16_t* d_x = nullptr;
        std::uint16_t* d_out = nullptr;
        std::uint16_t* d_ref = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_x, hx.size() * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_out, (std::size_t)n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_ref, (std::size_t)n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        const char* arms[][2] = {{"0","0"}, {"1","1"}, {"1","2"}, {"1","4"}};
        for (auto& arm : arms) {
            setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", arm[0], 1);
            setenv("STARLIGHT_HIP_QGEMM_T16_AS", arm[1], 1);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            qgemm_wmma(w, d_x, d_ref, 1, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            int bad = 0;
            for (int it = 0; it < 200; ++it) {
                qgemm_wmma(w, d_x, d_out, 1, stream);
                STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
                std::vector<std::uint16_t> got(n_rows), ref(n_rows);
                STARLIGHT_GPU_CHECK(hipMemcpy(got.data(), d_out, n_rows * 2, hipMemcpyDeviceToHost));
                STARLIGHT_GPU_CHECK(hipMemcpy(ref.data(), d_ref, n_rows * 2, hipMemcpyDeviceToHost));
                for (int i = 0; i < n_rows; ++i) if (got[i] != ref[i]) ++bad;
            }
            std::printf("race arm wide=%s as=%s: %d mismatching elements over 50 runs\n", arm[0], arm[1], bad);
        }
        STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
        return 0;
    }
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));
    const bool q4_leg = argc > 1 && std::strcmp(argv[1], "q4") == 0;
    const int n_rows = q4_leg ? 16384 : kN;

    const std::int64_t code_bytes =
        static_cast<std::int64_t>(n_rows) * (kK / 2);
    const std::int64_t high_bytes =
        static_cast<std::int64_t>(n_rows) * (kK / 8);
    const std::int64_t scale_bytes =
        static_cast<std::int64_t>(n_rows) * (kK / kGroup) * 2;

    std::vector<std::uint8_t> payload(
        static_cast<std::size_t>(code_bytes + high_bytes + scale_bytes));
    std::mt19937 rng(20261105u);
    for (std::size_t i = 0; i < payload.size(); ++i)
        payload[i] = static_cast<std::uint8_t>(rng() & 0xff);

    std::uint8_t* d_payload = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_payload, payload.size()));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_payload, payload.data(), payload.size(),
                                  hipMemcpyHostToDevice));

    Weight w{};
    w.payload = d_payload;
    w.payload_bytes = static_cast<std::uint64_t>(payload.size());
    w.qtype = q4_leg ? QType::Q4G64_F16S : QType::Q5G64_F16S;
    w.group_size = kGroup;
    w.ndim = 2;
    w.shape[0] = n_rows;
    w.shape[1] = kK;
    w.padded_shape[0] = n_rows;
    w.padded_shape[1] = kK;
    w.qdata = d_payload;
    w.qhigh = d_payload + code_bytes;
    w.scales = d_payload + code_bytes + high_bytes;
    w.n = n_rows;
    w.k = kK;
    w.group = kGroup;
    w.layout = QuantLayout::RowSplit;
    w.scale_dtype = DType::FP16;
    w.scale_ne[0] = kK / kGroup;
    w.scale_ne[1] = n_rows;

    const double gb = (code_bytes + high_bytes + scale_bytes) / 1e9;

    for (int mb : {2, 4}) {
        int regs = 0, local = 0, shared = 0;
        qgemm_wmma_t16_attributes(mb, &regs, &local, &shared);
        std::printf("t16 arm min_blocks=%d: %d regs, %d B scratch, %d B LDS\n",
                    mb, regs, local, shared);
    }

    int rc = 0;
    for (int tokens : {1, 7, 8, 16}) {
        std::vector<std::uint16_t> hx(static_cast<std::size_t>(tokens) * kK);
        for (std::size_t i = 0; i < hx.size(); ++i)
            hx[i] = f32_to_bf16_host(
                float((i * 37 + 11) % 251 - 125) * 0.0031f);

        std::uint16_t* d_x = nullptr;
        std::uint16_t* d_out_a = nullptr;
        std::uint16_t* d_out_b = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_x, hx.size() * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_out_a,
                                      static_cast<std::size_t>(tokens) * n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_out_b,
                                      static_cast<std::size_t>(tokens) * n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMemcpy(d_x, hx.data(), hx.size() * 2,
                                      hipMemcpyHostToDevice));

        setenv("STARLIGHT_HIP_QGEMM_T16_LB4", "0", 1);
        setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", "0", 1);
        const float us_a = run_bench([&](hipStream_t s) {
            qgemm_wmma(w, d_x, d_out_a, tokens, s);
        }, stream);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
        qgemm_wmma(w, d_x, d_out_a, tokens, stream);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));

        setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", "1", 1);
        const float us_b = run_bench([&](hipStream_t s) {
            qgemm_wmma(w, d_x, d_out_b, tokens, s);
        }, stream);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
        qgemm_wmma(w, d_x, d_out_b, tokens, stream);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));

        setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", "0", 1);

        std::vector<std::uint16_t> out_a(static_cast<std::size_t>(tokens) * n_rows);
        std::vector<std::uint16_t> out_b(static_cast<std::size_t>(tokens) * n_rows);
        STARLIGHT_GPU_CHECK(hipMemcpy(out_a.data(), d_out_a, out_a.size() * 2,
                                      hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(out_b.data(), d_out_b, out_b.size() * 2,
                                      hipMemcpyDeviceToHost));
        int diffs = 0;
        for (std::size_t i = 0; i < out_a.size(); ++i)
            if (out_a[i] != out_b[i]) ++diffs;

        float us_as2 = 0.0f, us_as4 = 0.0f;
        int diffs_as2 = -1, diffs_as4 = -1;
        {
            setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", "1", 1);
            setenv("STARLIGHT_HIP_QGEMM_T16_AS", "2", 1);
            us_as2 = run_bench([&](hipStream_t s) {
                qgemm_wmma(w, d_x, d_out_b, tokens, s);
            }, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            qgemm_wmma(w, d_x, d_out_b, tokens, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            std::vector<std::uint16_t> out_as(static_cast<std::size_t>(tokens) * n_rows);
            STARLIGHT_GPU_CHECK(hipMemcpy(out_as.data(), d_out_b, out_as.size() * 2,
                                          hipMemcpyDeviceToHost));
            diffs_as2 = 0;
            for (std::size_t i = 0; i < out_a.size(); ++i)
                if (out_a[i] != out_as[i]) ++diffs_as2;

            setenv("STARLIGHT_HIP_QGEMM_T16_AS", "4", 1);
            us_as4 = run_bench([&](hipStream_t s) {
                qgemm_wmma(w, d_x, d_out_b, tokens, s);
            }, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            qgemm_wmma(w, d_x, d_out_b, tokens, stream);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(stream));
            STARLIGHT_GPU_CHECK(hipMemcpy(out_as.data(), d_out_b, out_as.size() * 2,
                                          hipMemcpyDeviceToHost));
            diffs_as4 = 0;
            for (std::size_t i = 0; i < out_a.size(); ++i)
                if (out_a[i] != out_as[i]) ++diffs_as4;
            setenv("STARLIGHT_HIP_QGEMM_T16_AS", "1", 1);
            setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", "0", 1);
        }
        std::printf("T=%2d: base=%.1f us (%.0f GB/s)  wide=%.1f us (%.0f GB/s, %.2fx, d=%d)  "
                    "as2=%.1f us (%.2fx, d=%d)  as4=%.1f us (%.2fx, d=%d)\n",
                    tokens, us_a, gb / (us_a / 1e6),
                    us_b, gb / (us_b / 1e6), us_a / us_b, diffs,
                    us_as2, us_a / us_as2, diffs_as2,
                    us_as4, us_a / us_as4, diffs_as4);
        if (diffs_as2 || diffs_as4) rc = 1;
        if (diffs) rc = 1;
        setenv("STARLIGHT_HIP_QGEMM_T16_WIDE", "0", 1);

        STARLIGHT_GPU_CHECK(hipFree(d_x));
        STARLIGHT_GPU_CHECK(hipFree(d_out_a));
        STARLIGHT_GPU_CHECK(hipFree(d_out_b));
    }

    STARLIGHT_GPU_CHECK(hipFree(d_payload));
    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
    std::printf("%s qgemm_t16_bench leg=%s\n", rc == 0 ? "PASS" : "FAIL", q4_leg ? "q4" : "q5");
    return rc;
}
