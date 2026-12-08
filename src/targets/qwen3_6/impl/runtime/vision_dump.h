#pragma once

#include "core/gpu_runtime.h"
#include "core/tensor.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

class VisionDump {
public:
    VisionDump() {
        const char* dir = std::getenv("STARLIGHT_VISION_DUMP_DIR");
        if (dir != nullptr && dir[0] != '\0') {
            dir_ = dir;
            static std::atomic<int> counter{0};
            seq_ = counter.fetch_add(1);
        }
    }

    [[nodiscard]] bool active() const noexcept { return !dir_.empty(); }

    void host(const char* name, const void* data, std::size_t bytes, const char* dtype, std::int32_t ne0, std::int32_t ne1) const {
        if (!active()) { return; }
        write(name, data, bytes, dtype, ne0, ne1, 1, 1);
    }

    void tap(const char* name, const Tensor& t, GpuStream stream) const {
        if (!active()) { return; }
        const std::size_t bytes = t.bytes();
        std::vector<unsigned char> host_copy(bytes);
        STARLIGHT_GPU_CHECK(gpu_stream_synchronize(stream));
        STARLIGHT_GPU_CHECK(gpu_memcpy(host_copy.data(), t.data, bytes, GpuMemcpyDeviceToHost));
        const char* dtype = t.dtype == DType::BF16 ? "bf16" : t.dtype == DType::I32 ? "i32" : t.dtype == DType::FP32 ? "f32" : "other";
        write(name, host_copy.data(), bytes, dtype, t.ne[0], t.ne[1], t.ne[2], t.ne[3]);
    }

private:
    void write(const char* name, const void* data, std::size_t bytes, const char* dtype, std::int32_t ne0, std::int32_t ne1, std::int32_t ne2,
               std::int32_t ne3) const {
        const std::string stem = dir_ + "/e" + std::to_string(seq_) + "_" + name;
        std::FILE* f = std::fopen((stem + ".bin").c_str(), "wb");
        if (f == nullptr) { throw std::runtime_error("STARLIGHT_VISION_DUMP_DIR: cannot write " + stem + ".bin"); }
        const std::size_t wrote = std::fwrite(data, 1, bytes, f);
        std::fclose(f);
        if (wrote != bytes) { throw std::runtime_error("STARLIGHT_VISION_DUMP_DIR: short write " + stem + ".bin"); }
        std::FILE* m = std::fopen((dir_ + "/e" + std::to_string(seq_) + "_meta.txt").c_str(), "ab");
        if (m != nullptr) {
            std::fprintf(m, "%s %s %d %d %d %d %zu\n", name, dtype, ne0, ne1, ne2, ne3, bytes);
            std::fclose(m);
        }
    }

    std::string dir_;
    int seq_ = 0;
};

}
