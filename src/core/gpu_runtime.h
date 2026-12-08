#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
#include <cstdio>
#endif

#if defined(STARLIGHT_USE_HIP)

#include <hip/hip_runtime.h>

namespace starlight {

#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
void gpu_diagnostic_arena_alloc(const char* name, int device, std::size_t bytes) noexcept;
void gpu_diagnostic_dump_arena_accounting() noexcept;
#endif

using GpuStream    = hipStream_t;
using GpuEvent     = hipEvent_t;
using GpuGraph     = hipGraph_t;
using GpuGraphExec = hipGraphExec_t;
using GpuGraphNode = hipGraphNode_t;

using GpuError      = hipError_t;
using GpuMemcpyKind = hipMemcpyKind;

inline constexpr GpuError gpuSuccess = hipSuccess;

inline constexpr GpuMemcpyKind GpuMemcpyHostToDevice   = hipMemcpyHostToDevice;
inline constexpr GpuMemcpyKind GpuMemcpyDeviceToHost   = hipMemcpyDeviceToHost;
inline constexpr GpuMemcpyKind GpuMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;

inline const char* gpu_error_string(GpuError error) noexcept {
    return hipGetErrorString(error);
}

inline GpuError gpu_memcpy_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuMemcpyKind kind,
    GpuStream stream) noexcept {
    return hipMemcpyAsync(dst, src, bytes, kind, stream);
}

inline GpuError gpu_memcpy(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuMemcpyKind kind) noexcept {
    return hipMemcpy(dst, src, bytes, kind);
}

inline GpuError gpu_set_device(int device) noexcept { return hipSetDevice(device); }
inline GpuError gpu_enable_peer_access(int peer) noexcept {
    const GpuError err = hipDeviceEnablePeerAccess(peer, 0);
    return err == hipErrorPeerAccessAlreadyEnabled ? hipSuccess : err;
}
inline GpuError gpu_can_access_peer(int* can, int device, int peer) noexcept {
    return hipDeviceCanAccessPeer(can, device, peer);
}
inline GpuError gpu_get_device_count(int* count) noexcept { return hipGetDeviceCount(count); }
inline int gpu_current_device() noexcept {
    int device = -1;
    return hipGetDevice(&device) == hipSuccess ? device : -1;
}
inline GpuError gpu_memset(void* dst, int value, std::size_t bytes) noexcept {
    return hipMemset(dst, value, bytes);
}
inline GpuError gpu_memset2d(void* dst, std::size_t pitch, int value, std::size_t width,
                             std::size_t height) noexcept {
    return hipMemset2D(dst, pitch, value, width, height);
}
inline int gpu_pointer_device(const void* ptr) noexcept {
    hipPointerAttribute_t attributes{};
    return hipPointerGetAttributes(&attributes, ptr) == hipSuccess ? attributes.device : -1;
}


#if defined(__HIP__)
namespace detail {
static __global__ void hip_copy2d_kernel(char* __restrict__ dst, std::size_t dst_pitch,
                                         const char* __restrict__ src, std::size_t src_pitch,
                                         std::size_t width_bytes, std::size_t height) {
    const std::size_t col0 = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16ULL;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x * 16ULL;
    for (std::size_t row = blockIdx.y; row < height; row += gridDim.y) {
        char* const drow       = dst + row * dst_pitch;
        const char* const srow = src + row * src_pitch;
        const bool vec_aligned =
            (((reinterpret_cast<std::uintptr_t>(drow) | reinterpret_cast<std::uintptr_t>(srow)) & 15ULL) == 0ULL);
        for (std::size_t col = col0; col < width_bytes; col += step) {
            if (vec_aligned && col + 16ULL <= width_bytes) {
                *reinterpret_cast<uint4*>(drow + col) =
                    *reinterpret_cast<const uint4*>(srow + col);
            } else {
                for (std::size_t i = 0; i < 16ULL && col + i < width_bytes; ++i) {
                    drow[col + i] = srow[col + i];
                }
            }
        }
    }
}
}
#endif

inline GpuError gpu_memcpy2d_async(
    void* dst,
    std::size_t dst_pitch,
    const void* src,
    std::size_t src_pitch,
    std::size_t width_bytes,
    std::size_t height,
    GpuMemcpyKind kind,
    GpuStream stream) noexcept {
    if (width_bytes == 0 || height == 0) { return hipSuccess; }
    if (dst == nullptr || src == nullptr || dst_pitch < width_bytes || src_pitch < width_bytes) {
        return hipErrorInvalidValue;
    }
    if (dst_pitch == width_bytes && src_pitch == width_bytes) {
        return hipMemcpyAsync(dst, src, width_bytes * height, kind, stream);
    }
#if defined(__HIP__)
    if (kind == hipMemcpyDeviceToDevice) {
        const std::size_t col_vecs = (width_bytes + 15ULL) / 16ULL;
        const std::size_t gx_full  = (col_vecs + 255ULL) / 256ULL;
        const unsigned gx          = static_cast<unsigned>(gx_full > 4096ULL ? 4096ULL : gx_full);
        const unsigned gy          = static_cast<unsigned>(height > 65535ULL ? 65535ULL : height);
        detail::hip_copy2d_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
            static_cast<char*>(dst), dst_pitch, static_cast<const char*>(src), src_pitch,
            width_bytes, height);
        return hipGetLastError();
    }
#endif
    const hipError_t err = hipMemcpy2DAsync(
        dst, dst_pitch, src, src_pitch, width_bytes, height, kind, stream);
    if (err == hipErrorInvalidValue && height > 1) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap) == hipSuccess && cap == hipStreamCaptureStatusNone) {
            auto* d       = static_cast<char*>(dst);
            const auto* s = static_cast<const char*>(src);
            for (std::size_t r = 0; r < height; ++r) {
                const hipError_t re = hipMemcpyAsync(
                    d + r * dst_pitch, s + r * src_pitch, width_bytes, kind, stream);
                if (re != hipSuccess) { return re; }
            }
            return hipSuccess;
        }
    }
    return err;
}

inline GpuError gpu_stream_synchronize(
    GpuStream stream) noexcept {
    return hipStreamSynchronize(stream);
}


inline GpuError gpu_memset_async(
    void* dst,
    int value,
    std::size_t bytes,
    GpuStream stream) noexcept {
    return hipMemsetAsync(dst, value, bytes, stream);
}


inline GpuError gpu_memset2d_async(
    void* dst,
    std::size_t pitch,
    int value,
    std::size_t width_bytes,
    std::size_t height,
    GpuStream stream) noexcept {
    return hipMemset2DAsync(
        dst, pitch, value, width_bytes, height, stream);
}

inline GpuError gpu_mem_get_info(
    std::size_t* free_bytes,
    std::size_t* total_bytes) noexcept {
    return hipMemGetInfo(free_bytes, total_bytes);
}

#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
inline void gpu_diagnostic_memory_checkpoint(const char* label) noexcept {
    int previous = 0;
    if (hipGetDevice(&previous) != hipSuccess) { previous = 0; }
    for (int device = 0; device < 2; ++device) {
        if (hipSetDevice(device) != hipSuccess) { continue; }
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
            std::fprintf(stderr,
                         "MEM checkpoint=%s device=%d free=%zu total=%zu used=%zu\n",
                         label, device, free_bytes, total_bytes, total_bytes - free_bytes);
        }
    }
    (void)hipSetDevice(previous);
}
#endif


inline void gpu_memcpy_h2d_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuStream stream) {

    const hipError_t err =
        hipMemcpyAsync(
            dst,
            src,
            bytes,
            hipMemcpyHostToDevice,
            stream);

    if (err != hipSuccess) {
        throw std::runtime_error(
            hipGetErrorString(err));
    }
}

inline void gpu_memcpy_d2d_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuStream stream) {

    const hipError_t err =
        hipMemcpyAsync(
            dst,
            src,
            bytes,
            hipMemcpyDeviceToDevice,
            stream);

    if (err != hipSuccess) {
        throw std::runtime_error(
            hipGetErrorString(err));
    }
}

}

#else

#include <cuda_runtime.h>

namespace starlight {

using GpuStream    = cudaStream_t;
using GpuEvent     = cudaEvent_t;
using GpuGraph     = cudaGraph_t;
using GpuGraphExec = cudaGraphExec_t;
using GpuGraphNode = cudaGraphNode_t;

using GpuError      = cudaError_t;
using GpuMemcpyKind = cudaMemcpyKind;

inline constexpr GpuError gpuSuccess = cudaSuccess;

inline constexpr GpuMemcpyKind GpuMemcpyHostToDevice   = cudaMemcpyHostToDevice;
inline constexpr GpuMemcpyKind GpuMemcpyDeviceToHost   = cudaMemcpyDeviceToHost;
inline constexpr GpuMemcpyKind GpuMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;

inline const char* gpu_error_string(GpuError error) noexcept {
    return cudaGetErrorString(error);
}

inline GpuError gpu_memcpy_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuMemcpyKind kind,
    GpuStream stream) noexcept {
    return cudaMemcpyAsync(dst, src, bytes, kind, stream);
}

inline GpuError gpu_memcpy(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuMemcpyKind kind) noexcept {
    return cudaMemcpy(dst, src, bytes, kind);
}

inline GpuError gpu_set_device(int device) noexcept { return cudaSetDevice(device); }
inline GpuError gpu_enable_peer_access(int peer) noexcept {
    const GpuError err = cudaDeviceEnablePeerAccess(peer, 0);
    return err == cudaErrorPeerAccessAlreadyEnabled ? cudaSuccess : err;
}
inline GpuError gpu_can_access_peer(int* can, int device, int peer) noexcept {
    return cudaDeviceCanAccessPeer(can, device, peer);
}
inline GpuError gpu_get_device_count(int* count) noexcept { return cudaGetDeviceCount(count); }
inline int gpu_current_device() noexcept {
    int device = -1;
    return cudaGetDevice(&device) == cudaSuccess ? device : -1;
}
inline GpuError gpu_memset(void* dst, int value, std::size_t bytes) noexcept {
    return cudaMemset(dst, value, bytes);
}
inline GpuError gpu_memset2d(void* dst, std::size_t pitch, int value, std::size_t width,
                             std::size_t height) noexcept {
    return cudaMemset2D(dst, pitch, value, width, height);
}
inline int gpu_pointer_device(const void* ptr) noexcept {
    cudaPointerAttributes attributes{};
    return cudaPointerGetAttributes(&attributes, ptr) == cudaSuccess ? attributes.device : -1;
}


inline GpuError gpu_memcpy2d_async(
    void* dst,
    std::size_t dst_pitch,
    const void* src,
    std::size_t src_pitch,
    std::size_t width_bytes,
    std::size_t height,
    GpuMemcpyKind kind,
    GpuStream stream) noexcept {
    return cudaMemcpy2DAsync(
        dst,
        dst_pitch,
        src,
        src_pitch,
        width_bytes,
        height,
        kind,
        stream);
}

inline GpuError gpu_stream_synchronize(
    GpuStream stream) noexcept {
    return cudaStreamSynchronize(stream);
}


inline GpuError gpu_memset_async(
    void* dst,
    int value,
    std::size_t bytes,
    GpuStream stream) noexcept {
    return cudaMemsetAsync(dst, value, bytes, stream);
}


inline GpuError gpu_memset2d_async(
    void* dst,
    std::size_t pitch,
    int value,
    std::size_t width_bytes,
    std::size_t height,
    GpuStream stream) noexcept {
    return cudaMemset2DAsync(
        dst, pitch, value, width_bytes, height, stream);
}

inline GpuError gpu_mem_get_info(
    std::size_t* free_bytes,
    std::size_t* total_bytes) noexcept {
    return cudaMemGetInfo(free_bytes, total_bytes);
}


inline void gpu_memcpy_h2d_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuStream stream) {

    const cudaError_t err =
        cudaMemcpyAsync(
            dst,
            src,
            bytes,
            cudaMemcpyHostToDevice,
            stream);

    if (err != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(err));
    }
}

inline void gpu_memcpy_d2d_async(
    void* dst,
    const void* src,
    std::size_t bytes,
    GpuStream stream) {

    const cudaError_t err =
        cudaMemcpyAsync(
            dst,
            src,
            bytes,
            cudaMemcpyDeviceToDevice,
            stream);

    if (err != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(err));
    }
}

}

#endif


#ifndef STARLIGHT_GPU_CHECK
#define STARLIGHT_GPU_CHECK(expr)                                             \
    do {                                                                   \
        const ::starlight::GpuError _starlight_gpu_error = (expr);              \
        if (_starlight_gpu_error != ::starlight::gpuSuccess) {                   \
            throw std::runtime_error(                                      \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +   \
                ": " + #expr + " failed: " +                              \
                ::starlight::gpu_error_string(_starlight_gpu_error));            \
        }                                                                  \
    } while (false)
#endif
