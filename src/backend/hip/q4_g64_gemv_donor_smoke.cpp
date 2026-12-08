#include "backend/hip/q4_g64_gemv_donor.h"

#include "core/tensor.h"
#include "core/weight.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) { return uint16_t((u >> 16) | 0x40U); }
    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float fp16_at(const std::vector<uint16_t>& s, size_t i) {
    __half h;
    uint16_t b = s[i];
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

static int q4_at(const uint8_t* p, int i) {
    uint8_t b = p[i >> 1];
    unsigned u = (i & 1) ? (b >> 4) : (b & 15);
    return (u & 8) ? int(u) - 16 : int(u);
}

static void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

static double time_kernel_ms(const char* label, int warmup, int repeats,
                             const std::function<void()>& launch) {
    hipEvent_t start{};
    hipEvent_t stop{};
    hip_check(hipEventCreate(&start), "hipEventCreate start");
    hip_check(hipEventCreate(&stop), "hipEventCreate stop");
    for (int i = 0; i < warmup; ++i) { launch(); }
    hip_check(hipDeviceSynchronize(), "warmup sync");
    hip_check(hipEventRecord(start, nullptr), "record start");
    for (int i = 0; i < repeats; ++i) { launch(); }
    hip_check(hipEventRecord(stop, nullptr), "record stop");
    hip_check(hipEventSynchronize(stop), "event sync");
    float ms = 0.0f;
    hip_check(hipEventElapsedTime(&ms, start, stop), "elapsed");
    hip_check(hipEventDestroy(start), "destroy start");
    hip_check(hipEventDestroy(stop), "destroy stop");
    const double per = double(ms) / double(repeats);
    std::cout << label << " repeats=" << repeats << " total_ms=" << ms << " mean_ms=" << per
              << "\n";
    return per;
}

int main() {
    constexpr int K  = 5120;
    constexpr int G  = 64;
    constexpr int NG = K / G;
    constexpr int N  = 4096;
    constexpr int QKV_ROWS = 10240;

    std::vector<uint16_t> hx(K);
    for (int k = 0; k < K; ++k) {
        hx[k] = f32_to_bf16(float((k * 7 + 5) % 37 - 18) * 0.017f);
    }

    std::vector<uint8_t> q4(size_t(N) * NG * 32);
    std::vector<uint16_t> s4(size_t(N) * NG);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < NG; ++g) {
            const float sf = 0.001f * float(1 + ((r * 3 + g * 5) % 19));
            __half h       = __float2half(sf);
            std::memcpy(&s4[size_t(r) * NG + g], &h, 2);
            uint8_t* dst = &q4[(size_t(r) * NG + g) * 32];
            for (int j = 0; j < G; ++j) {
                const int q   = ((r * 11 + g * 7 + j * 5) % 16) - 8;
                const uint8_t u = uint8_t(q & 15);
                if (j & 1) {
                    dst[j >> 1] |= uint8_t(u << 4);
                } else {
                    dst[j >> 1] |= u;
                }
            }
        }
    }

    std::vector<float> oracle(N);
    for (int r = 0; r < N; ++r) {
        long double acc = 0.0L;
        for (int k = 0; k < K; ++k) {
            const int g     = k / G;
            const int gi    = k % G;
            const int q     = q4_at(&q4[(size_t(r) * NG + g) * 32], gi);
            const float sc  = fp16_at(s4, size_t(r) * NG + g);
            acc += static_cast<long double>(bf16_to_f32(hx[k])) * static_cast<long double>(q) *
                   static_cast<long double>(sc);
        }
        oracle[r] = static_cast<float>(acc);
    }

    uint16_t *dx = nullptr, *ds4 = nullptr, *dqkv = nullptr, *dout = nullptr;
    uint8_t* dq4 = nullptr;
    hip_check(hipMalloc(&dx, hx.size() * 2), "malloc x");
    hip_check(hipMalloc(&dq4, q4.size()), "malloc q4");
    hip_check(hipMalloc(&ds4, s4.size() * 2), "malloc scales");
    hip_check(hipMalloc(&dqkv, size_t(QKV_ROWS) * 2), "malloc qkv");
    hip_check(hipMalloc(&dout, size_t(N) * 2), "malloc donor out");
    hip_check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
    hip_check(hipMemcpy(dq4, q4.data(), q4.size(), hipMemcpyHostToDevice), "copy q4");
    hip_check(hipMemcpy(ds4, s4.data(), s4.size() * 2, hipMemcpyHostToDevice), "copy scales");
    hip_check(hipMemset(dqkv, 0, size_t(QKV_ROWS) * 2), "zero qkv");
    hip_check(hipMemset(dout, 0, size_t(N) * 2), "zero donor");

    Tensor x(dx, DType::BF16, {K, 1});
    Tensor qkv(dqkv, DType::BF16, {QKV_ROWS, 1});
    Tensor donor_out(dout, DType::BF16, {N, 1});
    Weight w4{};
    w4.qtype          = QType::Q4G64_F16S;
    w4.layout         = QuantLayout::RowSplit;
    w4.group          = w4.group_size = 64;
    w4.scale_dtype    = DType::FP16;
    w4.n              = N;
    w4.k              = K;
    w4.padded_shape[1] = K;
    w4.qdata          = dq4;
    w4.scales         = ds4;

    ops::detail::q4_gdn_qk_t1_current_launch(x, w4, qkv, nullptr);
    ops::detail::q4_g64_gemv_donor_t1_launch(x, w4, donor_out, nullptr);
    hip_check(hipDeviceSynchronize(), "numeric sync");

    std::vector<uint16_t> got_current(QKV_ROWS);
    std::vector<uint16_t> got_donor(N);
    hip_check(hipMemcpy(got_current.data(), dqkv, QKV_ROWS * 2, hipMemcpyDeviceToHost),
              "copy current");
    hip_check(hipMemcpy(got_donor.data(), dout, N * 2, hipMemcpyDeviceToHost), "copy donor");

    auto check_kernel = [&](const char* name, const std::vector<uint16_t>& got, bool qkv_layout) {
        size_t bad     = 0;
        float max_abs  = 0.0f;
        float max_rel  = 0.0f;
        for (int r = 0; r < N; ++r) {
            const uint16_t bits = qkv_layout ? got[r] : got[r];
            const float got_f   = bf16_to_f32(bits);
            const float ref     = oracle[r];
            const float abs_e   = std::abs(got_f - ref);
            const float rel_e   = abs_e / std::max(std::abs(ref), 0.25f);
            max_abs             = std::max(max_abs, abs_e);
            max_rel             = std::max(max_rel, rel_e);
            const float tol     = std::max(0.03125f, 0.004f * std::abs(ref));
            if (!std::isfinite(got_f) || abs_e > tol) {
                if (bad < 8) {
                    std::cerr << "mismatch " << name << " row=" << r << " got=" << got_f
                              << " ref=" << ref << " abs=" << abs_e << " tol=" << tol << "\n";
                }
                ++bad;
            }
        }
        std::cout << (bad == 0 ? "PASS" : "FAIL") << " " << name << " Q4 GDN QK T=1 4096x5120"
                  << " mismatches=" << bad << " max_abs=" << max_abs << " max_rel=" << max_rel
                  << "\n";
        return bad;
    };

    const size_t current_bad = check_kernel("current", got_current, true);
    const size_t donor_bad   = check_kernel("donor-style", got_donor, false);

    constexpr int kWarmup  = 10;
    constexpr int kRepeats = 50;
    const double current_ms = time_kernel_ms("BENCH current", kWarmup, kRepeats, [&] {
        ops::detail::q4_gdn_qk_t1_current_launch(x, w4, qkv, nullptr);
    });
    const double donor_ms = time_kernel_ms("BENCH donor-style", kWarmup, kRepeats, [&] {
        ops::detail::q4_g64_gemv_donor_t1_launch(x, w4, donor_out, nullptr);
    });

    const double unique_bytes =
        double(K) * 2.0 + double(N) * NG * 32.0 + double(N) * NG * 2.0 + double(N) * 2.0;
    const double x_reload_bytes =
        double(N) * K * 2.0 + double(N) * NG * 32.0 + double(N) * NG * 2.0 + double(N) * 2.0;
    auto gbps = [](double bytes, double ms) { return (bytes / 1.0e9) / (ms / 1.0e3); };
    std::cout << "BANDWIDTH unique_bytes=" << unique_bytes
              << " current_gbps=" << gbps(unique_bytes, current_ms)
              << " donor_gbps=" << gbps(unique_bytes, donor_ms) << "\n";
    std::cout << "BANDWIDTH x_reload_bytes=" << x_reload_bytes
              << " current_gbps=" << gbps(x_reload_bytes, current_ms)
              << " donor_gbps=" << gbps(x_reload_bytes, donor_ms) << "\n";

    hipDeviceProp_t prop{};
    hip_check(hipGetDeviceProperties(&prop, 0), "device props");
    const auto cur_attr = ops::detail::q4_gdn_qk_t1_current_attrs();
    const auto don_attr = ops::detail::q4_g64_gemv_donor_t1_attrs();
    auto print_attr     = [&](const char* name, const ops::detail::GemvKernelAttrs& a, int block) {
        const int threads_per_cu = a.occupancy_blocks_per_cu * block;
        const double occ =
            prop.maxThreadsPerMultiProcessor > 0
                ? double(threads_per_cu) / double(prop.maxThreadsPerMultiProcessor)
                : 0.0;
        std::cout << "ATTR " << name << " regs=" << a.registers << " lds=" << a.shared_bytes
                  << " local=" << a.local_memory_bytes
                  << " max_threads=" << a.max_threads_per_block
                  << " occ_blocks_per_cu=" << a.occupancy_blocks_per_cu
                  << " occ_frac=" << occ << " cu=" << prop.multiProcessorCount
                  << " max_threads_per_cu=" << prop.maxThreadsPerMultiProcessor << "\n";
    };
    print_attr("current", cur_attr, 256);
    print_attr("donor-style", don_attr, 256);

    std::cout << "SUMMARY current_ms=" << current_ms << " donor_ms=" << donor_ms
              << " speedup=" << (donor_ms > 0.0 ? current_ms / donor_ms : 0.0) << "\n";

    (void)hipFree(dx);
    (void)hipFree(dq4);
    (void)hipFree(ds4);
    (void)hipFree(dqkv);
    (void)hipFree(dout);

    if (current_bad != 0 || donor_bad != 0) { return 1; }
    return 0;
}
