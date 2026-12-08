#include <hip/hip_runtime.h>

#ifndef FLASH_HIP_ARCH_NAME
#define FLASH_HIP_ARCH_NAME "gfx1201"
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                                                    \
    do {                                                                                                                         \
        hipError_t e_ = (x);                                                                                                     \
        if (e_ != hipSuccess) {                                                                                                  \
            std::fprintf(stderr, "FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));                        \
            return 3;                                                                                                            \
        }                                                                                                                        \
    } while (0)

static int g_pass = 0, g_fail = 0;
static void report(bool ok, const std::string& name, const std::string& detail = "") {
    std::printf("  %s  %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    (ok ? g_pass : g_fail)++;
}

__global__ void probe_noop(int* p) { if (p && threadIdx.x == 0 && blockIdx.x == 0) p[0] = 1; }

__global__ void probe_clock(unsigned long long* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = wall_clock64();
}

__global__ void probe_swar(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, const uint32_t* __restrict__ c, uint32_t* __restrict__ vsub4,
                           uint32_t* __restrict__ vsubss4, uint32_t* __restrict__ vcmpne4, uint32_t* __restrict__ sgn, int32_t* __restrict__ dp_s,
                           uint32_t* __restrict__ dp_u, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = a[i], y = b[i], z = c[i];
    vsub4[i] = __vsub4(x, y);
    vsubss4[i] = __vsubss4(x, y);
    vcmpne4[i] = __vcmpne4(x, y);
    sgn[i] = ((x >> 7) & 0x01010101u) * 0xffu;
    dp_s[i] = __dp4a((int) x, (int) y, (int) z);
    dp_u[i] = __dp4a(x, y, z);
}

static uint32_t ref_vsub4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int k = 0; k < 4; k++) r |= (uint32_t) (uint8_t) (((a >> 8 * k) & 0xff) - ((b >> 8 * k) & 0xff)) << 8 * k;
    return r;
}
static uint32_t ref_vsubss4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int k = 0; k < 4; k++) {
        int d = (int) (int8_t) ((a >> 8 * k) & 0xff) - (int) (int8_t) ((b >> 8 * k) & 0xff);
        d = d > 127 ? 127 : (d < -128 ? -128 : d);
        r |= (uint32_t) (uint8_t) d << 8 * k;
    }
    return r;
}
static uint32_t ref_vcmpne4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int k = 0; k < 4; k++) r |= (((a >> 8 * k) & 0xff) != ((b >> 8 * k) & 0xff) ? 0xffu : 0u) << 8 * k;
    return r;
}
static uint32_t ref_sign(uint32_t a) {
    uint32_t r = 0;
    for (int k = 0; k < 4; k++) r |= (((a >> 8 * k) & 0x80) ? 0xffu : 0u) << 8 * k;
    return r;
}
static int32_t ref_dp_s(uint32_t a, uint32_t b, int32_t c) {
    int64_t s = c;
    for (int k = 0; k < 4; k++) s += (int64_t) (int8_t) ((a >> 8 * k) & 0xff) * (int64_t) (int8_t) ((b >> 8 * k) & 0xff);
    return (int32_t) (uint32_t) s;
}
static uint32_t ref_dp_u(uint32_t a, uint32_t b, uint32_t c) {
    uint64_t s = c;
    for (int k = 0; k < 4; k++) s += (uint64_t) ((a >> 8 * k) & 0xff) * (uint64_t) ((b >> 8 * k) & 0xff);
    return (uint32_t) s;
}

static uint64_t xs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return (uint32_t) (xs >> 16); }

int main(int argc, char** argv) {
    const bool falsify = argc > 1 && std::strcmp(argv[1], "--falsify") == 0;
    int dev = 0;
    CK(hipGetDevice(&dev));
    hipDeviceProp_t p;
    CK(hipGetDeviceProperties(&p, dev));
    std::printf("hip_probe_cell: device \"%s\" %s pci %04x:%02x:%02x.0 vram %zu MiB cus %d%s\n", p.name, p.gcnArchName, p.pciDomainID, p.pciBusID,
                p.pciDeviceID, p.totalGlobalMem >> 20, p.multiProcessorCount, falsify ? "  [FALSIFY: one device result will be corrupted]" : "");

    report(std::strncmp(p.gcnArchName, FLASH_HIP_ARCH_NAME, 7) == 0, "P1 device is " FLASH_HIP_ARCH_NAME, p.gcnArchName);
    if (std::strncmp(p.gcnArchName, FLASH_HIP_ARCH_NAME, 7) != 0) { std::printf("result: refusing to continue on a non-" FLASH_HIP_ARCH_NAME " device\n"); return 3; }

    int* d_flag = nullptr;
    CK(hipMalloc(&d_flag, sizeof(int)));
    CK(hipMemset(d_flag, 0, sizeof(int)));
    hipLaunchKernelGGL(probe_noop, dim3(1), dim3(64), 0, 0, d_flag);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    int h_flag = 0;
    CK(hipMemcpy(&h_flag, d_flag, sizeof(int), hipMemcpyDeviceToHost));
    report(h_flag == 1, "P5 a trivial kernel round-trips (launch, sync, result written)", "flag=" + std::to_string(h_flag));
    CK(hipFree(d_flag));

    {
        hipFuncAttributes raw{};
        const hipError_t e0 = hipFuncGetAttributes(&raw, reinterpret_cast<const void*>(probe_noop));
        hipFuncAttributes wrapped{};
        const hipError_t e1 = cudaFuncGetAttributes(&wrapped, probe_noop);
        char buf[200];
        std::snprintf(buf, sizeof buf, "raw hipFuncGetAttributes: rc=%d numRegs=%d ptxVersion=%d binaryVersion=%d | shim wrapper: rc=%d ptxVersion=%d binaryVersion=%d", (int) e0,
                      raw.numRegs, raw.ptxVersion, raw.binaryVersion, (int) e1, wrapped.ptxVersion, wrapped.binaryVersion);
        report(e0 == hipSuccess && e1 == hipSuccess && raw.numRegs > 0 && wrapped.ptxVersion == 0 && wrapped.binaryVersion == 0,
               "P3 the shim wrapper answers ptxVersion = binaryVersion = 0 for a real kernel (donor feature gates answer NO)", buf);
    }

    {
        int attr_khz = 0;
        CK(hipDeviceGetAttribute(&attr_khz, hipDeviceAttributeWallClockRate, dev));
        unsigned long long* d_t = nullptr;
        CK(hipMalloc(&d_t, sizeof(unsigned long long)));
        unsigned long long ta = 0, tb = 0;
        hipLaunchKernelGGL(probe_clock, dim3(1), dim3(64), 0, 0, d_t);
        CK(hipDeviceSynchronize());
        const auto h0 = std::chrono::steady_clock::now();
        CK(hipMemcpy(&ta, d_t, sizeof ta, hipMemcpyDeviceToHost));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        hipLaunchKernelGGL(probe_clock, dim3(1), dim3(64), 0, 0, d_t);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(&tb, d_t, sizeof tb, hipMemcpyDeviceToHost));
        const auto h1 = std::chrono::steady_clock::now();
        CK(hipFree(d_t));
        const double host_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
        const double meas_khz = (double) (tb - ta) / host_ms;
        char buf[200];
        std::snprintf(buf, sizeof buf, "shim constant %llu kHz, hipDeviceAttributeWallClockRate %d kHz, measured %.0f kHz over %.1f ms", (unsigned long long) HIP_COMPAT_WALLCLOCK_KHZ,
                      attr_khz, meas_khz, host_ms);
        report((unsigned long long) attr_khz == (unsigned long long) HIP_COMPAT_WALLCLOCK_KHZ, "P2a shim HIP_COMPAT_WALLCLOCK_KHZ == hipDeviceAttributeWallClockRate", buf);
        const double rel = (meas_khz - (double) attr_khz) / (double) attr_khz;
        report(rel > -0.01 && rel < 0.01, "P2b the rate measured against the host clock agrees with the attribute within 1%", buf);
    }

    {
        std::vector<uint32_t> A, B, C;
        for (int lane = 0; lane < 4; lane++)
            for (int ab = 0; ab < 256; ab++)
                for (int bb = 0; bb < 256; bb++) {
                    uint32_t a = rnd(), b = rnd();
                    a = (a & ~(0xffu << 8 * lane)) | ((uint32_t) ab << 8 * lane);
                    b = (b & ~(0xffu << 8 * lane)) | ((uint32_t) bb << 8 * lane);
                    A.push_back(a); B.push_back(b); C.push_back(rnd());
                }
        const size_t n_exh = A.size();
        for (size_t i = 0; i < (1u << 22); i++) { A.push_back(rnd()); B.push_back(rnd()); C.push_back(rnd()); }
        const size_t n = A.size();
        uint32_t *dA, *dB, *dC, *d1, *d2, *d3, *d4, *d6;
        int32_t* d5;
        const size_t bytes = n * sizeof(uint32_t);
        CK(hipMalloc(&dA, bytes)); CK(hipMalloc(&dB, bytes)); CK(hipMalloc(&dC, bytes));
        CK(hipMalloc(&d1, bytes)); CK(hipMalloc(&d2, bytes)); CK(hipMalloc(&d3, bytes)); CK(hipMalloc(&d4, bytes)); CK(hipMalloc(&d5, bytes)); CK(hipMalloc(&d6, bytes));
        CK(hipMemcpy(dA, A.data(), bytes, hipMemcpyHostToDevice));
        CK(hipMemcpy(dB, B.data(), bytes, hipMemcpyHostToDevice));
        CK(hipMemcpy(dC, C.data(), bytes, hipMemcpyHostToDevice));
        hipLaunchKernelGGL(probe_swar, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, 0, dA, dB, dC, d1, d2, d3, d4, d5, d6, n);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        std::vector<uint32_t> g1(n), g2(n), g3(n), g4(n), g6(n);
        std::vector<int32_t> g5(n);
        CK(hipMemcpy(g1.data(), d1, bytes, hipMemcpyDeviceToHost)); CK(hipMemcpy(g2.data(), d2, bytes, hipMemcpyDeviceToHost));
        CK(hipMemcpy(g3.data(), d3, bytes, hipMemcpyDeviceToHost)); CK(hipMemcpy(g4.data(), d4, bytes, hipMemcpyDeviceToHost));
        CK(hipMemcpy(g5.data(), d5, bytes, hipMemcpyDeviceToHost)); CK(hipMemcpy(g6.data(), d6, bytes, hipMemcpyDeviceToHost));
        CK(hipFree(dA)); CK(hipFree(dB)); CK(hipFree(dC)); CK(hipFree(d1)); CK(hipFree(d2)); CK(hipFree(d3)); CK(hipFree(d4)); CK(hipFree(d5)); CK(hipFree(d6));
        if (falsify) g1[12345] ^= 1u;
        size_t bad[6] = {0, 0, 0, 0, 0, 0};
        size_t first[6] = {(size_t) -1, (size_t) -1, (size_t) -1, (size_t) -1, (size_t) -1, (size_t) -1};
        auto note = [&](int k, size_t i) { if (!bad[k]++) first[k] = i; };
        for (size_t i = 0; i < n; i++) {
            if (g1[i] != ref_vsub4(A[i], B[i])) note(0, i);
            if (g2[i] != ref_vsubss4(A[i], B[i])) note(1, i);
            if (g3[i] != ref_vcmpne4(A[i], B[i])) note(2, i);
            if (g4[i] != ref_sign(A[i])) note(3, i);
            if (g5[i] != ref_dp_s(A[i], B[i], (int32_t) C[i])) note(4, i);
            if (g6[i] != ref_dp_u(A[i], B[i], C[i])) note(5, i);
        }
        const char* names[6] = {"P4a __vsub4", "P4b __vsubss4", "P4c __vcmpne4", "P4d per-byte sign mask (P11 patch)", "P4e __dp4a signed (v_dot4_i32_iu8)", "P4f __dp4a unsigned (v_dot4_u32_u8)"};
        for (int k = 0; k < 6; k++) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "%zu cases (%zu exhaustive per-lane + %zu random), %zu mismatches%s", n, n_exh, n - n_exh, bad[k],
                          bad[k] ? (" first at index " + std::to_string(first[k])).c_str() : "");
            report(bad[k] == 0, std::string(names[k]) + " == independent per-lane reference on the device", buf);
        }
    }
    std::printf("result: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
