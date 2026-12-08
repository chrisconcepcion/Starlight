#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);

int argmax_logit_dump_commit(int count);

struct LogitDumpMerged {
    std::int32_t chosen_tok;
    float chosen_val;
    std::int32_t rival_tok;
    float rival_val;
};
int argmax_logit_dump_stage_merged(const LogitDumpMerged* rows, int cols);

void argmax_logit_dump_maybe(const Tensor& logits, const Tensor& out, std::int32_t valid_rows,
                             cudaStream_t stream);

}
