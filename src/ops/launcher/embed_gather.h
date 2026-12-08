#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

enum class W8EmbedRoute {
    Auto,
    Grouped,
    Row,
};

void embed_gather_dense_launch(const Tensor& ids, const Tensor& table, Tensor& out,
                               GpuStream stream);
void embed_gather_q6_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream);
void embed_gather_q5_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream);
void embed_gather_w8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream);
void embed_gather_q2_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream);
void embed_gather_q3_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream);
void embed_gather_q4_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream);
void embed_gather_fp8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             GpuStream stream);
void embed_gather_w8_2048_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 W8EmbedRoute route, GpuStream stream);
const char* w8_embed_route_name(W8EmbedRoute route);

}
