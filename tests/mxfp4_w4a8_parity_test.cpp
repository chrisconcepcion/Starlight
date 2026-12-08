#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_requant.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

std::uint64_t g_state = 0xA5A5A5A5DEADBEEFull;

std::uint8_t next_byte() {
    g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint8_t>(g_state >> 56);
}

#define HIP_CHECK(expr)                                                            \
    do {                                                                           \
        const hipError_t e_ = (expr);                                              \
        if (e_ != hipSuccess) {                                                    \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), \
                         __FILE__, __LINE__);                                      \
            return 2;                                                              \
        }                                                                          \
    } while (0)

int run_shape(int R, int C, int T) {
    const std::size_t codes_bytes = static_cast<std::size_t>(R) * (C / 2);
    const std::size_t plane16_bytes = static_cast<std::size_t>(R) * (C / 16);
    const std::size_t plane32_bytes = static_cast<std::size_t>(R) * (C / 32);
    const int groups32 = C / 32;

    std::vector<std::uint8_t> codes_in(codes_bytes), scales_in(plane16_bytes);
    for (auto& b : codes_in) { b = next_byte(); }
    for (auto& b : scales_in) { b = next_byte() & 0x7F; }
    std::vector<std::uint8_t> mx(codes_bytes);
    std::vector<std::uint8_t> ws(static_cast<std::size_t>(groups32) * R);
    std::vector<std::uint8_t> wref(R);
    (void)starlight::ops::detail::requant_nvfp4_to_mxfp4_host(
        codes_in.data(), scales_in.data(), R, C, 10000.0f, mx.data(), ws.data(), wref.data());

    std::vector<std::uint8_t> view16(plane16_bytes);
    starlight::ops::detail::emit_e4m3_view_from_ws(ws.data(), R, C, view16.data());
    std::vector<std::uint8_t> plane32(plane32_bytes);
    starlight::ops::detail::emit_ue8m0_plane_from_ws(ws.data(), R, C, plane32.data());

    std::vector<std::uint16_t> x(static_cast<std::size_t>(T) * C);
    for (auto& b : x) { b = next_byte() | (next_byte() << 8); }

    std::uint8_t *d_codes = nullptr, *d_view = nullptr, *d_plane = nullptr;
    std::uint16_t *d_x = nullptr, *d_out_v1 = nullptr, *d_out_v2 = nullptr;
    HIP_CHECK(hipMalloc(&d_codes, codes_bytes));
    HIP_CHECK(hipMalloc(&d_view, plane16_bytes));
    HIP_CHECK(hipMalloc(&d_plane, plane32_bytes));
    HIP_CHECK(hipMalloc(&d_x, x.size() * 2));
    HIP_CHECK(hipMalloc(&d_out_v1, static_cast<std::size_t>(R) * T * 2));
    HIP_CHECK(hipMalloc(&d_out_v2, static_cast<std::size_t>(R) * T * 2));
    HIP_CHECK(hipMemcpy(d_codes, mx.data(), codes_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_view, view16.data(), plane16_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_plane, plane32.data(), plane32_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    starlight::ops::detail::Mxfp4StoreEpilogue ep1{d_out_v1, R};
    starlight::ops::detail::Mxfp4StoreEpilogue ep2{d_out_v2, R};
    starlight::ops::detail::launch_mxfp4_fp8_wmma<
        starlight::ops::detail::Mxfp4Fp8EpilogueKind::Store>(
        d_codes, d_view, d_x, 1.0f / 64.0f, R, C, T, d_out_v1, nullptr, nullptr, nullptr,
        stream, 0);
    starlight::ops::detail::launch_mxfp4_fp8_wmma<
        starlight::ops::detail::Mxfp4Fp8EpilogueKind::Store>(
        d_codes, d_plane, d_x, 1.0f, R, C, T, d_out_v2, nullptr, nullptr, nullptr, stream,
        1);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<std::uint16_t> o1(static_cast<std::size_t>(R) * T), o2 = o1;
    HIP_CHECK(hipMemcpy(o1.data(), d_out_v1, o1.size() * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(o2.data(), d_out_v2, o2.size() * 2, hipMemcpyDeviceToHost));
    std::size_t mismatches = 0;
    int first_r = -1, first_t = -1;
    std::uint16_t first_a = 0, first_b = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            const std::size_t i = static_cast<std::size_t>(t) * R + r;
            if (o1[i] != o2[i]) {
                if (mismatches == 0) { first_r = r; first_t = t; first_a = o1[i]; first_b = o2[i]; }
                ++mismatches;
            }
        }
    }
    HIP_CHECK(hipFree(d_codes)); HIP_CHECK(hipFree(d_view)); HIP_CHECK(hipFree(d_plane));
    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_out_v1)); HIP_CHECK(hipFree(d_out_v2));
    HIP_CHECK(hipStreamDestroy(stream));

    if (mismatches != 0) {
        std::fprintf(stderr,
                     "RED: R=%d C=%d T=%d mismatches=%zu/%zu first(r=%d t=%d) v1=%04x v2=%04x "
                     "— per-32 W4A8 output diverges from per-16 on identical weight values\n",
                     R, C, T, mismatches, o1.size(), first_r, first_t, first_a, first_b);
        return 1;
    }
    std::fprintf(stderr, "green: R=%d C=%d T=%d bit-identical across encodings\n", R, C, T);
    return 0;
}

}

int main() {
    int rc = 0;
    rc |= run_shape(16384, 5120, 8);
    rc |= run_shape(14336, 5120, 8);
    rc |= run_shape(5120, 17408, 8);
    rc |= run_shape(16384, 5120, 300);
    if (rc == 0) { std::fprintf(stderr, "[w4a8-parity] PASS\n"); }
    else { std::fprintf(stderr, "[w4a8-parity] FAIL — see RED lines above\n"); }
    return rc;
}
