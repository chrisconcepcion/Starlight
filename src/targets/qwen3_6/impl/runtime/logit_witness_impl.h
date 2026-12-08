#include "core/gpu_runtime.h"

#if !defined(STARLIGHT_USE_HIP)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

inline bool logit_witness_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STARLIGHT_LOGIT_WITNESS");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline void logit_witness(const char* site, const Tensor& logits, std::int32_t valid_rows,
                          std::int32_t max_columns, GpuStream stream) {
    if (!logit_witness_enabled()) { return; }
#if defined(STARLIGHT_USE_HIP)
    (void)site; (void)logits; (void)valid_rows; (void)max_columns; (void)stream;
    return;
#else
    if (logits.dtype != DType::BF16) { return; }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        static bool noticed = false;
        if (!noticed) {
            noticed = true;
            std::fprintf(stderr, "[LOGIT-WITNESS] skipped: stream is capturing (use --no-cuda-graph)\n");
        }
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::int32_t columns = std::min<std::int32_t>(logits.ne[1], max_columns);
    const std::int32_t rows    = std::min<std::int32_t>(logits.ne[0], valid_rows);
    std::vector<std::uint16_t> host(static_cast<std::size_t>(logits.ne[0]));
    for (std::int32_t column = 0; column < columns; ++column) {
        CUDA_CHECK(cudaMemcpy(host.data(),
                              static_cast<const char*>(logits.data) + column * logits.nb[1],
                              host.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
        std::int32_t id[3] = {-1, -1, -1};
        float value[3]     = {-1e30f, -1e30f, -1e30f};
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::uint32_t bits = static_cast<std::uint32_t>(host[row]) << 16;
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            for (int slot = 0; slot < 3; ++slot) {
                if (f > value[slot]) {
                    for (int move = 2; move > slot; --move) {
                        value[move] = value[move - 1];
                        id[move]    = id[move - 1];
                    }
                    value[slot] = f;
                    id[slot]    = row;
                    break;
                }
            }
        }
        std::fprintf(stderr,
                     "[LOGIT-WITNESS] %s col=%d top3: %d=%.4f %d=%.4f %d=%.4f gap12=%.4f\n", site,
                     column, id[0], value[0], id[1], value[1], id[2], value[2],
                     value[0] - value[1]);
    }
#endif
}

}
