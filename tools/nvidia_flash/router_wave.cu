#include "../port/flash_hip/router_wave.cpp"

namespace starlight::flash_next {
namespace {
__global__ void __launch_bounds__(256) router_ids_publish_k(const int4* __restrict__ src4, int4* __restrict__ dst4, const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n4, int n) {
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    for (int i = n4 * 4 + threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}

void router_ids_publish(const int32_t* ids, int32_t* ids_host, int n_words, void* stream) {
    if (n_words <= 0) return;
    const bool aligned = (reinterpret_cast<std::uintptr_t>(ids) & 15u) == 0 && (reinterpret_cast<std::uintptr_t>(ids_host) & 15u) == 0;
    const int n4 = aligned ? n_words / 4 : 0;
    router_ids_publish_k<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const int4*>(ids), reinterpret_cast<int4*>(ids_host), ids, ids_host, n4, n_words);
}
}
