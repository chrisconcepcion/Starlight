#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::flash_next::k {

struct K8Excl {
    int n = 0;
    int id[8] = {};
};

bool k8_supported(int n_in, int n_out);
std::size_t k8_shadow_bytes(int n_in, int n_out);
void k8_build_shadow(const void* q6k_rows, void* shadow, int n_in, int n_out, hipStream_t s);
void k8_scan(const void* shadow, const void* x_q8_1, float* scores, unsigned long long* gmax, unsigned epoch, int n_in, int n_out, const unsigned char* valid, const K8Excl& excl, hipStream_t s);
void k8_rescore(const void* q6k_rows, const void* x_q8_1, float* logits, const unsigned long long* gmax, unsigned epoch, float delta, int n_in, int n_out, hipStream_t s);

}
