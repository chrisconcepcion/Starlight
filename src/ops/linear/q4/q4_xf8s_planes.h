#pragma once
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace starlight {
class DeviceArena;
using WorkspaceArena = DeviceArena;
}

namespace starlight::ops::detail {

struct Xf8sPlanes {
    Tensor e0, e1, xb;
    const void* src = nullptr;
    std::int32_t k = 0, cols = 0;
    bool staged = false;

    bool matches(const void* x, std::int32_t kk, std::int32_t cc) const noexcept {
        return staged && src == x && k == kk && cols == cc;
    }
    void reset() noexcept { *this = Xf8sPlanes{}; }
};

void xf8s_ensure_planes(const Tensor& x, WorkspaceArena* workspace, cudaStream_t stream,
                        Xf8sPlanes& planes);

}
