#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::flash_next::k {

bool hc_upc_supported(int R, int D, int HC);

void hc_upc(const uint16_t* x2, const uint16_t* wup, const float* x, const float* scale, const float* inv, float* mixed, float* g_dbg, int T, hipStream_t s);

}
