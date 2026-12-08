#include "ops/launcher/gqa_attention.h"

#include <stdexcept>

namespace starlight::ops::detail {

void gqa_attention_prompt_attention_launch(const Tensor&, const Tensor&, float,
                                           const PagedKVLayerView&, Tensor&, GpuStream) {
    throw std::runtime_error("HIP cached GQA prompt attention is not implemented");
}

}
