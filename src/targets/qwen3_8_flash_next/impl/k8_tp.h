#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::flash_next::k8 {

struct Excl {
    int n = 0;
    int id[8] = {};
};

bool supported(int n_in, int n_out);
std::size_t shadow_bytes(int n_in, int n_out);
void build_shadow(const void* q6k_rows, void* shadow, int n_in, int n_out, cudaStream_t s);
void scan(const void* shadow, const void* x_q8_1, float* scores, unsigned long long* gmax, unsigned epoch, int n_in, int n_out, const unsigned char* valid, const Excl& excl, cudaStream_t s);
void rescore(const void* q6k_rows, const void* x_q8_1, float* logits, const unsigned long long* gmax, unsigned epoch, float delta, int n_in, int n_out, cudaStream_t s);

}
