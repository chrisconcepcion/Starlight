#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace starlight {

inline bool vram_trace_enabled() {
    static const bool on = std::getenv("STARLIGHT_VRAM_TRACE") != nullptr;
    return on;
}

inline void vram_trace_site(const char* site, std::size_t bytes) {
    if (!vram_trace_enabled()) { return; }
    std::size_t free_b = 0, total_b = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "[VRAM] site=%s bytes=%zu MiB=%.1f | dev%d free=%.0f MiB\n",
                 site, bytes, static_cast<double>(bytes) / (1024.0 * 1024.0),
                 dev, static_cast<double>(free_b) / (1024.0 * 1024.0));
    std::fflush(stderr);
}

inline void vram_trace_phase(const char* label) {
    if (!vram_trace_enabled()) { return; }
    int cur = 0;
    cudaGetDevice(&cur);
    std::fprintf(stderr, "[VRAM] phase=%s", label);
    for (int d = 0; d < 2; ++d) {
        std::size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            std::fprintf(stderr, " | dev%d free=%.0f used=%.0f",
                         d, static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(total_b - free_b) / (1024.0 * 1024.0));
        }
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    cudaSetDevice(cur);
}

}
