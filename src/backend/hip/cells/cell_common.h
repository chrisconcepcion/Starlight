#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CELL_HIP(x)                                                                              \
    do {                                                                                         \
        hipError_t e_ = (x);                                                                     \
        if (e_ != hipSuccess) {                                                                  \
            std::printf("CELL HIP ERROR %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::puts("FAIL");                                                                   \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace cell {

inline int g_fail = 0;
inline void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) { ++g_fail; }
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    std::uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<std::uint32_t>(s >> 16);
    }
    float uni() { return static_cast<float>(next() & 0xffffff) / 16777216.0f; }
    float pm1() { return uni() * 2.0f - 1.0f; }
};

inline std::uint16_t f32_to_bf16(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return static_cast<std::uint16_t>(b >> 16);
}
inline float bf16_to_f32(std::uint16_t h) {
    std::uint32_t b = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

template <typename T>
std::size_t diff_count(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) { return a.size() + b.size(); }
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) { ++n; }
    }
    return n;
}

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    CELL_HIP(hipMalloc(&d, h.size() * sizeof(T)));
    CELL_HIP(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}
template <typename T>
std::vector<T> dev_download(const T* d, std::size_t n) {
    std::vector<T> h(n);
    CELL_HIP(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

inline void dfree(void* p) { (void)hipFree(p); }

inline int finish() {
    if (g_fail == 0) { std::puts("PASS"); return 0; }
    std::printf("FAIL (%d checks)\n", g_fail);
    return 1;
}

}
