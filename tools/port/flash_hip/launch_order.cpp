#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include "launch_order.h"
#include "pdl_chain.h"

namespace {
thread_local bool g_any_order = false;
}

namespace starlight::flash_next::k {
bool launch_any_order_set(bool on) {
    const bool prev = g_any_order;
    g_any_order = on;
    return prev;
}
}

extern "C" hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks, void** args, size_t sharedMemBytes, hipStream_t stream) {
    starlight::flash_next::pdl::note_launch();
    return hipExtLaunchKernel(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream, nullptr, nullptr, g_any_order ? hipExtAnyOrderLaunch : 0u);
}
