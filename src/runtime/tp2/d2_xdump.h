#pragma once

#include "core/gpu_runtime.h"
#include "core/tensor.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::d2x {

inline const char* dir() {
    static const char* v = [] {
        const char* e = std::getenv("STARLIGHT_D2_XDUMP");
        return (e != nullptr && e[0] != '\0') ? e : nullptr;
    }();
    return v;
}

inline bool on() { return dir() != nullptr; }

inline std::string path(const std::string& name) { return std::string(dir()) + "/" + name; }

inline void write_bytes(const std::string& name, const void* data, std::size_t bytes) {
    if (!on()) { return; }
    if (std::FILE* f = std::fopen(path(name).c_str(), "wb")) {
        std::fwrite(data, 1, bytes, f);
        std::fclose(f);
    } else {
        std::fprintf(stderr, "[d2-xdump] cannot open %s\n", path(name).c_str());
    }
}

inline void append_line(const std::string& name, const std::string& line) {
    if (!on()) { return; }
    if (std::FILE* f = std::fopen(path(name).c_str(), "a")) {
        std::fwrite(line.data(), 1, line.size(), f);
        std::fputc('\n', f);
        std::fclose(f);
    }
}

inline void write_tensor(const std::string& name, const Tensor& t, GpuStream stream,
                         std::size_t bytes = 0) {
    if (!on()) { return; }
    if (!t.is_contiguous()) {
        std::fprintf(stderr, "[d2-xdump] %s skipped: tensor is not contiguous\n", name.c_str());
        return;
    }
    const std::size_t n = bytes != 0 ? bytes : t.bytes();
    std::vector<std::uint8_t> host(n);
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(host.data(), t.data, n, GpuMemcpyDeviceToHost, stream));
    STARLIGHT_GPU_CHECK(gpu_stream_synchronize(stream));
    write_bytes(name, host.data(), n);
}

inline const std::array<int, 5>& tap_layers(const std::array<int, 5>& canonical) {
    static const std::array<int, 5> v = [&canonical] {
        std::array<int, 5> out = canonical;
        const char* e = std::getenv("STARLIGHT_D2_TAPS");
        if (e != nullptr && e[0] != '\0') {
            std::array<int, 5> parsed{};
            int n = 0;
            const char* p = e;
            while (*p != '\0' && n < 5) {
                char* end = nullptr;
                const long x = std::strtol(p, &end, 10);
                if (end == p) { break; }
                parsed[static_cast<std::size_t>(n++)] = static_cast<int>(x);
                p = (*end == ',') ? end + 1 : end;
            }
            if (n == 5) {
                out = parsed;
                std::fprintf(stderr, "[d2-taps] STARLIGHT_D2_TAPS override: %d,%d,%d,%d,%d\n", out[0],
                             out[1], out[2], out[3], out[4]);
            } else {
                std::fprintf(stderr, "[d2-taps] STARLIGHT_D2_TAPS=%s ignored (need 5 ints)\n", e);
            }
        }
        return out;
    }();
    return v;
}

}
