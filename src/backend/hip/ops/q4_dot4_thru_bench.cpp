#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/q4_dot4_gemv.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int kGroup = 64;

std::uint16_t f32_to_bf16(float x) {
    std::uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((b >> 16) | 0x0040U);
    b += 0x7fffU + ((b >> 16) & 1U);
    return static_cast<std::uint16_t>(b >> 16);
}

float bf16_to_f32(std::uint16_t v) {
    const std::uint32_t b = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

void host_rotate128(float* x, int k) {
    for (int b0 = 0; b0 < k; b0 += 128) {
        float* v = x + b0;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], b = v[j + len];
                    v[j] = a + b;
                    v[j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) v[i] *= (1.0f / 11.3137085f);
    }
}

template <typename F>
float time_us(F&& fn, hipStream_t st, int iters = 50) {
    for (int i = 0; i < 10; ++i) fn(st);
    hipEvent_t a, b;
    hipEventCreate(&a);
    hipEventCreate(&b);
    hipEventRecord(a, st);
    for (int i = 0; i < iters; ++i) fn(st);
    hipEventRecord(b, st);
    hipEventSynchronize(b);
    float ms = 0.f;
    hipEventElapsedTime(&ms, a, b);
    hipEventDestroy(a);
    hipEventDestroy(b);
    return ms * 1000.f / iters;
}
}

using starlight::hip_backend::ops::q4_dot4_gemv_batch;

int main(int argc, char** argv) {
    const int n_rows = std::getenv("ROWS") ? std::atoi(std::getenv("ROWS")) : (argc > 1 ? std::atoi(argv[1]) : 16384);
    const int kK = argc > 2 ? std::atoi(argv[2]) : 5120;
    hipStream_t st;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&st));

    const std::int64_t groups = kK / kGroup;
    const std::int64_t cb = static_cast<std::int64_t>(n_rows) * groups * 32;
    const std::int64_t sb = static_cast<std::int64_t>(n_rows) * groups * 2;
    std::vector<std::uint8_t> payload(static_cast<std::size_t>(cb + sb));
    if (const char* pf = std::getenv("PAYLOAD_FILE")) {
        std::FILE* f = std::fopen(pf, "rb");
        if (f == nullptr) { std::printf("PAYLOAD_FILE open failed\n"); return 1; }
        std::fread(payload.data(), 1, payload.size(), f);
        std::fclose(f);
        std::printf("payload from %s\n", pf);
    } else {
        std::mt19937 rng(20261112u);
        for (std::size_t i = 0; i < static_cast<std::size_t>(cb); ++i)
            payload[i] = static_cast<std::uint8_t>(rng() & 0xff);
        for (std::int64_t i = 0; i < sb / 2; ++i) {
            const float s = 0.002f * (1.0f + static_cast<float>(rng() % 150));
            _Float16 h = static_cast<_Float16>(s);
            std::uint16_t bits;
            std::memcpy(&bits, &h, 2);
            std::memcpy(&payload[cb + i * 2], &bits, 2);
        }
    }
    std::uint8_t* d_p = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_p, payload.size()));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_p, payload.data(), payload.size(), hipMemcpyHostToDevice));

    const char* only = std::getenv("ARM_ONLY");

    {
        const int tn = 16, tk = 128, tt = 2;
        std::vector<std::uint8_t> pl(static_cast<std::size_t>(tn * 2 * 32 + tn * 2 * 2));
        std::mt19937 r2(99u);
        for (std::size_t i = 0; i < static_cast<std::size_t>(tn) * 2 * 32; ++i)
            pl[i] = static_cast<std::uint8_t>(r2());
        for (std::int64_t i = 0; i < tn * 2; ++i) {
            _Float16 h = static_cast<_Float16>(0.01f);
            std::uint16_t bits;
            std::memcpy(&bits, &h, 2);
            std::memcpy(&pl[static_cast<std::size_t>(tn) * 2 * 32 + i * 2], &bits, 2);
        }
        std::vector<float> xf(static_cast<std::size_t>(tt) * tk);
        for (std::size_t i = 0; i < xf.size(); ++i) {
            xf[i] = bf16_to_f32(f32_to_bf16(0.01f * (1.0f + static_cast<float>((i * 53) % 97))));
        }

        std::uint8_t* dq = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&dq, pl.size()));
        STARLIGHT_GPU_CHECK(hipMemcpy(dq, pl.data(), pl.size(), hipMemcpyHostToDevice));
        std::vector<std::uint16_t> hx(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) hx[i] = f32_to_bf16(xf[i]);
        std::uint16_t *dx = nullptr, *dout = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&dx, hx.size() * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&dout, static_cast<std::size_t>(tt) * tn * 2));
        STARLIGHT_GPU_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        starlight::hip_backend::ops::q4_dot4_gemv_batch(
            dq, reinterpret_cast<const std::uint16_t*>(dq + static_cast<std::int64_t>(tn) * 2 * 32),
            dx, dout, tn, tk, tt, st);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
        std::vector<std::uint16_t> out(static_cast<std::size_t>(tt) * tn);
        STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));

        auto hrotate = [&](std::vector<float>& v) {
            for (int b0 = 0; b0 < tk; b0 += 128) {
                float* w = v.data() + b0;
                for (int len = 1; len < 128; len <<= 1)
                    for (int i = 0; i < 128; i += 2 * len)
                        for (int j = i; j < i + len; ++j) {
                            const float a = w[j], b = w[j + len];
                            w[j] = a + b;
                            w[j + len] = a - b;
                        }
                for (int i = 0; i < 128; ++i) w[i] *= (1.0f / 11.3137085f);
            }
        };
        int bad = 0;
        double worst = 0.0;
        for (int t = 0; t < tt; ++t) {
            std::vector<float> xr(xf.begin() + static_cast<std::ptrdiff_t>(t) * tk,
                                  xf.begin() + static_cast<std::ptrdiff_t>(t + 1) * tk);
            hrotate(xr);
            std::vector<int> q8(tk);
            std::vector<float> s_a(2);
            for (int g = 0; g < 2; ++g) {
                float amax = 0.f;
                for (int j = 0; j < 64; ++j) amax = std::fmax(amax, std::fabs(xr[g * 64 + j]));
                float sc = amax / 127.0f;
                if (sc <= 0.f) sc = 1e-30f;
                _Float16 h = static_cast<_Float16>(sc);
                s_a[g] = static_cast<float>(h);
                for (int j = 0; j < 64; ++j) {
                    int q = static_cast<int>(std::lrint(xr[g * 64 + j] / s_a[g]));
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    q8[g * 64 + j] = q;
                }
            }
            for (int row = 0; row < tn; ++row) {
                double y = 0.0;
                for (int g = 0; g < 2; ++g) {
                    long p = 0;
                    for (int j = 0; j < 64; ++j) {
                        const std::size_t byte = static_cast<std::size_t>(row) * 64 + g * 32 + j / 2;
                        const int nib_u = ((pl[byte] >> (4 * (j % 2))) & 0xf) ^ 8;
                        const int w8 = nib_u - 8;
                        p += static_cast<long>(w8) * q8[g * 64 + j];
                    }
                    _Float16 hw = static_cast<_Float16>(0.01f);
                    y += static_cast<double>(hw) * static_cast<double>(s_a[g]) * static_cast<double>(p);
                }
                const double got = bf16_to_f32(out[static_cast<std::size_t>(t) * tn + row]);
                const double rel = std::fabs(got - y) / (std::fabs(y) + 1e-9);
                if (rel > worst) worst = rel;
                if (rel > 0.03 && std::fabs(got - y) > 0.05) {
                    if (bad < 4) std::printf("  row %d t%d: gpu %f cpu %f rel %f\n", row, t, got, y, rel);
                    ++bad;
                }
            }
        }
            std::printf("oracle: %d/%d beyond 3%%, worst rel %f\n", bad, tt * tn, worst);
        if (bad) std::printf("ORACLE FAIL\n");
        else std::printf("ORACLE PASS\n");
        STARLIGHT_GPU_CHECK(hipFree(dq));
        STARLIGHT_GPU_CHECK(hipFree(dx));
        STARLIGHT_GPU_CHECK(hipFree(dout));
    }

    const double gb = (cb + sb) / 1e9;
    for (int tokens : {1, 2, 4, 8, 16}) {
        std::vector<float> xf(static_cast<std::size_t>(tokens) * kK);
        for (std::size_t i = 0; i < xf.size(); ++i) {
            xf[i] = 0.005f * (1.0f + static_cast<float>((i * 37) % 400));
        }
        if (std::getenv("HOST_NO_ROT") == nullptr) {
            for (int t = 0; t < tokens; ++t) host_rotate128(xf.data() + static_cast<std::ptrdiff_t>(t) * kK, kK);
        }
        std::vector<std::uint16_t> hx(xf.size());
        for (std::size_t i = 0; i < xf.size(); ++i) hx[i] = f32_to_bf16(xf[i]);
        std::uint16_t *dx = nullptr, *dout = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&dx, hx.size() * 2));
        STARLIGHT_GPU_CHECK(hipMalloc(&dout, static_cast<std::size_t>(tokens) * n_rows * 2));
        STARLIGHT_GPU_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));

        const bool run_dot4 = !only || std::strcmp(only, "dot4") == 0;
        const bool run_ref = !only || std::strcmp(only, "ref") == 0;
        const bool run_stream = !only || std::strcmp(only, "stream") == 0;
        const bool run_nibble = !only || std::strcmp(only, "nibble") == 0;
        const bool run_nibnt = std::strcmp(only ? only : "", "nibnt") == 0;
        const bool run_fdot2 = std::strcmp(only ? only : "", "fdot2") == 0;

        if (run_ref) {
            const float us = time_us([&](hipStream_t s) {
                starlight::hip_backend::ops::q4g64_gemv_batch(
                    d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb), dx, dout,
                    n_rows, kK, tokens, s);
            }, st);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
            if (const char* of = std::getenv("DUMP_REF")) {
                char path[256];
                std::snprintf(path, sizeof(path), "%s_T%d.bin", of, tokens);
                std::FILE* f = std::fopen(path, "wb");
                std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * n_rows);
                STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
                std::fwrite(out.data(), 2, out.size(), f);
                std::fclose(f);
            }
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s\n", tokens, "ref", us, gb / (us / 1e6));
        }
        if (run_dot4) {
            if (tokens >= 1) {
                std::vector<float> xf0(kK);
                for (int i = 0; i < kK; ++i)
                    xf0[i] = bf16_to_f32(f32_to_bf16(0.005f * (1.0f + static_cast<float>((i * 37) % 400))));
                for (int b0 = 0; b0 < kK; b0 += 128) {
                    float* v = xf0.data() + b0;
                    for (int len = 1; len < 128; len <<= 1)
                        for (int i = b0 == 0 ? 0 : 0, _ = 0; i < 128; i += 2 * len)
                            for (int j = i; j < i + len; ++j) {
                                const float a = v[j], b = v[j + len];
                                v[j] = a + b; v[j + len] = a - b;
                            }
                    for (int i = 0; i < 128; ++i) v[i] *= (1.0f / 11.3137085f);
                }
                std::vector<int> q8(kK);
                std::vector<float> sa_c(kK / 64);
                for (int g = 0; g < kK / 64; ++g) {
                    float amax = 0.f;
                    for (int j = 0; j < 64; ++j) amax = fmaxf(amax, fabsf(xf0[g * 64 + j]));
                    float sc = amax / 127.0f;
                    if (sc <= 0) sc = 1e-30f;
                    _Float16 h16 = static_cast<_Float16>(sc);
                    sc = static_cast<float>(h16);
                    sa_c[g] = sc;
                    for (int j = 0; j < 64; ++j) {
                        int q = lrintf(xf0[g * 64 + j] / sc);
                        q8[g * 64 + j] = q < -127 ? -127 : (q > 127 ? 127 : q);
                    }
                }
                for (int g = 0; g < 80; ++g) {
                    for (int half = 0; half < 2; ++half) {
                        int wusum = 0, asum = 0; long pu = 0;
                        for (int j = 0; j < 32; ++j) {
                            const std::size_t byte = static_cast<std::size_t>(0) * 80 * 32 + g * 32 + half * 16 + j / 2;
                            const int nib = (payload[byte] >> (4 * (j % 2))) & 0xf;
                            const int wu = nib ^ 8;
                            const int au = q8[g * 64 + half * 32 + j] + 128;
                            wusum += wu; asum += au; pu += static_cast<long>(wu) * au;
                        }
                        const int ptrue = static_cast<int>(pu - 128L * (wusum - 256) - 8L * (asum - 4096) - 32768L);
                        if (g < 2)
                            std::printf("PC g=%d half=%d ptrue=%d wusum=%d asum=%d w0=%02x%02x%02x%02x\n",
                                        g, half, ptrue, wusum, asum,
                                        payload[g * 32 + half * 16 + 3], payload[g * 32 + half * 16 + 2],
                                        payload[g * 32 + half * 16 + 1], payload[g * 32 + half * 16 + 0]);
                    }
                }
            }
            float us = 0.f;
            if (std::getenv("PG_ONCE")) {
                starlight::hip_backend::ops::q4_dot4_gemv_batch_h(d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb),
                                     dx, dout, n_rows, kK, tokens, st, 0);
                hipStreamSynchronize(st);
                us = 0.f;
            } else {
            us = time_us([&](hipStream_t s) {
                starlight::hip_backend::ops::q4_dot4_gemv_batch_h(d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb),
                                     dx, dout, n_rows, kK, tokens, s, 0);
            }, st);
            }
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
            if (const char* of = std::getenv("DUMP_REF")) {
                char path[256];
                std::snprintf(path, sizeof(path), "%s_T%d.bin", of, tokens);
                std::FILE* f = std::fopen(path, "wb");
                std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * n_rows);
                STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
                std::fwrite(out.data(), 2, out.size(), f);
                std::fclose(f);
            }
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s\n", tokens, "dot4", us, gb / (us / 1e6));
        }
        if (run_stream) {
            const float us = time_us([&](hipStream_t s) {
                starlight::hip_backend::ops::q4_dot4_gemv_stream_h(d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb),
                                     dx, dout, n_rows, kK, tokens, s, 0);
            }, st);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
            if (const char* of = std::getenv("DUMP_REF")) {
                char path[256];
                std::snprintf(path, sizeof(path), "%s_T%d.bin", of, tokens);
                std::FILE* f = std::fopen(path, "wb");
                std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * n_rows);
                STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
                std::fwrite(out.data(), 2, out.size(), f);
                std::fclose(f);
            }
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s\n", tokens, "stream", us, gb / (us / 1e6));
        }
        if (run_nibble) {
            const float us = time_us([&](hipStream_t s) {
                starlight::hip_backend::ops::q4_dot4_gemv_nibble_h(d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb),
                                     dx, dout, n_rows, kK, tokens, s, 0);
            }, st);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
            if (const char* of = std::getenv("DUMP_REF")) {
                char path[256];
                std::snprintf(path, sizeof(path), "%s_T%d.bin", of, tokens);
                std::FILE* f = std::fopen(path, "wb");
                std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * n_rows);
                STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
                std::fwrite(out.data(), 2, out.size(), f);
                std::fclose(f);
            }
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s\n", tokens, "nibble", us, gb / (us / 1e6));
        }
        if (run_nibnt) {
            const float us = time_us([&](hipStream_t s) {
                starlight::hip_backend::ops::q4_dot4_gemv_nibble_h(d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb),
                                     dx, dout, n_rows, kK, tokens, s, 0, 1);
            }, st);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s\n", tokens, "nibnt", us, gb / (us / 1e6));
        }
        if (run_fdot2) {
            const float us = time_us([&](hipStream_t s) {
                starlight::hip_backend::ops::q4_dot4_gemv_fdot2_h(d_p, reinterpret_cast<const std::uint16_t*>(d_p + cb),
                                     dx, dout, n_rows, kK, tokens, s, 0);
            }, st);
            STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
            if (const char* of = std::getenv("DUMP_REF")) {
                char path[256];
                std::snprintf(path, sizeof(path), "%s_T%d.bin", of, tokens);
                std::FILE* f = std::fopen(path, "wb");
                std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * n_rows);
                STARLIGHT_GPU_CHECK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
                std::fwrite(out.data(), 2, out.size(), f);
                std::fclose(f);
            }
            std::printf("T=%d %-8s %8.1f us  %6.0f GB/s\n", tokens, "fdot2", us, gb / (us / 1e6));
        }

        if (run_dot4 && run_ref) {
            std::vector<std::uint16_t> a(static_cast<std::size_t>(tokens) * n_rows);
            STARLIGHT_GPU_CHECK(hipMemcpy(a.data(), dout, a.size() * 2, hipMemcpyDeviceToHost));
            std::vector<std::uint16_t> r(static_cast<std::size_t>(tokens) * n_rows);
            STARLIGHT_GPU_CHECK(hipMemcpy(r.data(), dout, r.size() * 2, hipMemcpyDeviceToHost));
            (void)a;
            (void)r;
        }
        STARLIGHT_GPU_CHECK(hipFree(dx));
        STARLIGHT_GPU_CHECK(hipFree(dout));
    }
    std::printf("DONE q4_dot4_thru_bench\n");
    return 0;
}
