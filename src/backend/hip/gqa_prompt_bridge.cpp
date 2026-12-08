#include "ops/launcher/gqa_attention.h"

#include <stdexcept>

namespace starlight::ops::detail {

void gqa_attention_prompt_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& positions, const Tensor& valid_columns,
                                 const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                                 Tensor& out, GpuStream stream) {
    if (q.ne[2] <= 0 || q.ne[3] != 1) {
        throw std::invalid_argument("HIP GQA prompt launch requires batch=1");
    }
    Tensor partial_acc{};
    Tensor partial_m{};
    Tensor partial_l{};
    GqaExecutionEnvelope envelope{};
    gqa_attention_small_t_launch(q, k, v, positions, valid_columns, table_rows, scale, cache,
                                 envelope, 0, q.ne[2], partial_acc, partial_m, partial_l, out,
                                 stream);
}

}
