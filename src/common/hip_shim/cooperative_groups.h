#pragma once

#if defined(__HIP__)

#include <cstdio>
#include <cstdlib>

namespace cooperative_groups {

__device__ __forceinline__ void fail_loud_grid_sync() {
    printf("[hip_shim][cooperative_groups] this_grid().sync() hit on the HIP lane: "
           "mma split-K grid barrier is unsupported on this architecture (no mfma; route "
           "large-T gdn_gating to the SIMT/gemv variants) — trapping.\n");
    __builtin_trap();
}

struct grid_group {
    __device__ __forceinline__ void sync() const {
        fail_loud_grid_sync();
    }
};

__device__ __forceinline__ grid_group this_grid() { return grid_group{}; }

}

#endif
