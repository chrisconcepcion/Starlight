#include "starlight/kernels/trellis.hpp"
#include "starlight/kernels/trellis_internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace starlight::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template<typename T>
__device__ __forceinline__ float ld_f(const T* p) {
    return (float)*p;
}
template<>
__device__ __forceinline__ float ld_f<__half>(const __half* p) {
    return __half2float(*p);
}
template<typename T>
__device__ __forceinline__ void st_f(T* p, float v) {
    *p = v;
}
template<>
__device__ __forceinline__ void st_f<__half>(__half* p, float v) {
    *p = __float2half(v);
}

template<typename T>
__global__ void hadamard_rows_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t width,
                                     const float* __restrict__ signs, float scale) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t)blockIdx.x * n + i, at = (int64_t)blockIdx.y * width + col;
    float v = ld_f<T>(x + at);
    if (signs) v *= signs[col];
    hbuf[i] = v;
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    __syncthreads();
    st_f<T>(y + at, hbuf[i] * scale);
}

__global__ void hadamard_rows_f32_h16_kernel(const float* __restrict__ x, __half* __restrict__ y, int64_t width,
                                             const float* __restrict__ signs, float scale) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t)blockIdx.x * n + i, at = (int64_t)blockIdx.y * width + col;
    float v = x[at];
    if (signs) v *= signs[col];
    hbuf[i] = v;
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    __syncthreads();
    y[at] = __float2half(hbuf[i] * scale);
}

constexpr int64_t kHadamardMaxRows = 65535;

bool hadamard_block_ok(int block, int64_t width) {
    return block >= 2 && block <= 1024 && (block & (block - 1)) == 0 && width % block == 0;
}

void hadamard_bad_block(const char* what, int block, int64_t width) {
    std::fprintf(stderr, "%s: Hadamard block %d must divide row width %lld\n", what, block, (long long)width);
    std::exit(1);
}

const float* device_signs_copy(const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    static std::mutex mu;
    static std::map<std::tuple<int, const float*, int>, float*> table;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    float*& d = table[std::make_tuple(dev, host, width)];
    if (d == nullptr) {
        if (cudaMalloc((void**)&d, (size_t)width * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d, host, (size_t)width * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "trellis_set_rotation: %s\n", cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
    }
    return d;
}

struct HostRotation {
    int block = 0;
    std::vector<float> signs640;
    std::vector<float> signs2560;
    const float* dev640 = nullptr;
    const float* dev2560 = nullptr;
};

HostRotation g_rot;
std::atomic<int> g_dropped_card{-1};

const float* signs_for_width(int64_t width);

const detail::TrellisRotation& rotation_for_current_device() noexcept {
    static std::mutex mu;
    static std::map<int, detail::TrellisRotation> per_dev;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    detail::TrellisRotation& r = per_dev[dev];
    r.block = g_rot.block;
    if (g_dropped_card.load(std::memory_order_relaxed) == dev) {
        r.signs_640 = nullptr;
        r.signs_2560 = nullptr;
        return r;
    }
    const float* d640 =
        g_rot.signs640.empty() ? nullptr : device_signs_copy(g_rot.signs640.data(), static_cast<int>(g_rot.signs640.size()));
    const float* d2560 =
        g_rot.signs2560.empty() ? nullptr : device_signs_copy(g_rot.signs2560.data(), static_cast<int>(g_rot.signs2560.size()));
    r.signs_640 = d640 ? d640 : g_rot.dev640;
    r.signs_2560 = d2560 ? d2560 : g_rot.dev2560;
    return r;
}

const float* signs_for_width(int64_t width) {
    const detail::TrellisRotation& r = rotation_for_current_device();
    if (width == 640) return r.signs_640;
    if (width == 2560) return r.signs_2560;
    return nullptr;
}

}

namespace detail {

const TrellisRotation& trellis_rotation() noexcept {
    return rotation_for_current_device();
}

void trellis_drop_card_signs(int card) noexcept { g_dropped_card.store(card, std::memory_order_relaxed); }

void trellis_hadamard_rows(float* x, float* y, int64_t rows, int64_t width, const float* signs, void* stream) {
    if (rows <= 0) return;
    const int block = g_rot.block;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("trellis_rotate_rows", block, width);
    const float scale = 1.0f / std::sqrt((float)block);
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
        hadamard_rows_kernel<float><<<dim3((unsigned)(width / block), (unsigned)n), block, block * sizeof(float),
                                      (cudaStream_t)stream>>>(x + r0 * width, y + r0 * width, width, signs, scale);
    }
    check("trellis_rotate_rows");
}

}

bool trellis_type(int ggml_type) noexcept { return ggml_type == 144; }

void trellis_set_rotation(int block, const int* widths, const float* const* signs, int n_widths) {
    g_rot = HostRotation{};
    g_rot.block = block;
    for (int i = 0; i < n_widths; ++i) {
        if (widths[i] == 640 && signs[i]) {
            g_rot.signs640.assign(signs[i], signs[i] + 640);
            g_rot.dev640 = device_signs_copy(g_rot.signs640.data(), 640);
        } else if (widths[i] == 2560 && signs[i]) {
            g_rot.signs2560.assign(signs[i], signs[i] + 2560);
            g_rot.dev2560 = device_signs_copy(g_rot.signs2560.data(), 2560);
        }
    }
    (void)n_widths;
    if (block > 0 && g_rot.dev640 == nullptr && g_rot.dev2560 == nullptr) {
        std::fprintf(stderr, "trellis_set_rotation: no sign vectors for widths 640 or 2560\n");
        std::exit(1);
    }
}

void trellis_rotate_rows(const float* x, float* y, int64_t rows, int64_t width, void* stream) {
    detail::trellis_hadamard_rows(const_cast<float*>(x), y, rows, width, signs_for_width(width), stream);
}

void trellis_rotate_rows_h16(const float* x, std::uint16_t* y, int64_t rows, int64_t width, void* stream) {
    if (rows <= 0) return;
    const int block = g_rot.block;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("trellis_rotate_rows_h16", block, width);
    const float scale = 1.0f / std::sqrt((float)block);
    const float* signs = signs_for_width(width);
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
        hadamard_rows_f32_h16_kernel<<<dim3((unsigned)(width / block), (unsigned)n), block, block * sizeof(float), (cudaStream_t)stream>>>(
            x + r0 * width, reinterpret_cast<__half*>(y) + r0 * width, width, signs, scale);
    }
    check("trellis_rotate_rows_h16");
}

}
