#pragma once

#include "artifact/gguf_reader.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <vector>

#include <starlight/kernels/trellis.hpp>

namespace starlight::flash_next::trellis {

inline bool type_id(int ggml_type) noexcept { return starlight::kernels::trellis_type(ggml_type); }

void register_rotation_from_gguf(const artifact::GgufModel& g);

void validate_boot(const artifact::GgufModel& base, int tp_world, int layer_begin, int layer_end, int model_layers);

void requantize_routed_input(const float* h, int D, int T, void* q8_out, bool vendored_quant, cudaStream_t stream, void* rot_scratch, int max_rows);

}
