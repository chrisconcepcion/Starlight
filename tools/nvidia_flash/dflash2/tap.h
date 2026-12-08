#pragma once
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace starlight::flash_next::dflash2 {

bool tap_on();
void tap_rows(int layer, const float* x_streams, int T, int pos0, int HC, int D, const std::vector<std::int64_t>& hist, int hist_off, cudaStream_t s);

}
