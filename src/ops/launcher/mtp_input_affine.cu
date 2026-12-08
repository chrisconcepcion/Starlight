#include "ops/launcher/mtp_input_affine.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::ops::detail {
namespace {

__global__ void mtp_input_affine_kernel(const __nv_bfloat16* __restrict__ x,
                                        const float* __restrict__ scale,
                                        const float* __restrict__ shift,
                                        __nv_bfloat16* __restrict__ y, int rows,
                                        long long total) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const int d = static_cast<int>(i % static_cast<long long>(rows));
    y[i] = __float2bfloat16_rn(scale[d] * __bfloat162float(x[i]) + shift[d]);
}

struct AffineDeviceState {
    bool armed         = false;
    float* scale_dev   = nullptr;
    float* shift_dev   = nullptr;
    int rows           = 0;
};

constexpr int kMaxDevices = 16;
AffineDeviceState g_devices[kMaxDevices];
std::mutex g_load_mu;
std::string g_path;
bool g_env_checked = false;

void load_affine_for(AffineDeviceState& st, int rows, int device) {
    FILE* f = std::fopen(g_path.c_str(), "rb");
    if (f == nullptr) {
        throw std::runtime_error("mtp_input_affine: cannot open STARLIGHT_MTP_INPUT_AFFINE file: " +
                                 g_path);
    }
    const long long want = static_cast<long long>(rows) * 2;
    std::vector<float> host(want);
    const size_t got = std::fread(host.data(), sizeof(float), host.size(), f);
    std::fclose(f);
    if (static_cast<long long>(got) != want) {
        throw std::runtime_error("mtp_input_affine: file holds " + std::to_string(got) +
                                 " floats, want " + std::to_string(want) +
                                 " (2 x hidden): " + g_path);
    }
    CUDA_CHECK(cudaMalloc(&st.scale_dev, static_cast<size_t>(rows) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.shift_dev, static_cast<size_t>(rows) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(st.scale_dev, host.data(), static_cast<size_t>(rows) * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.shift_dev, host.data() + rows,
                          static_cast<size_t>(rows) * sizeof(float), cudaMemcpyHostToDevice));
    st.rows  = rows;
    st.armed = true;
    std::fprintf(stderr,
                 "[mtp-affine] LOADED per-dim scale+shift rows=%d dev=%d from %s (bridge input "
                 "will be corrected)\n",
                 rows, device, g_path.c_str());
    std::fflush(stderr);
}

AffineDeviceState& state_for_current_device(int rows) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("mtp_input_affine: device id out of range: " +
                                 std::to_string(device));
    }
    AffineDeviceState& st = g_devices[device];
    if (!st.armed) {
        std::lock_guard<std::mutex> lock(g_load_mu);
        if (!st.armed) { load_affine_for(st, rows, device); }
    }
    return st;
}

}

bool mtp_input_affine_armed() {
    const char* p = std::getenv("STARLIGHT_MTP_INPUT_AFFINE");
    return p != nullptr && p[0] != '\0';
}

const Tensor& mtp_input_affine_apply(const Tensor& hidden, Tensor& scratch, cudaStream_t stream) {
    if (!mtp_input_affine_armed()) { return hidden; }
    if (!g_env_checked) {
        std::lock_guard<std::mutex> lock(g_load_mu);
        if (!g_env_checked) {
            const char* p = std::getenv("STARLIGHT_MTP_INPUT_AFFINE");
            g_path        = p ? p : "";
            g_env_checked = true;
        }
    }
    AffineDeviceState& st = state_for_current_device(hidden.ne[0]);
    if (hidden.ne[0] != st.rows) {
        throw std::runtime_error("mtp_input_affine: hidden rows " + std::to_string(hidden.ne[0]) +
                                 " != loaded rows " + std::to_string(st.rows));
    }
    if (hidden.dtype != DType::BF16 || scratch.dtype != DType::BF16) {
        throw std::runtime_error("mtp_input_affine: hidden/scratch must be BF16");
    }
    if (scratch.ne[0] != st.rows || hidden.numel() != scratch.numel()) {
        throw std::runtime_error("mtp_input_affine: scratch shape mismatch");
    }
    if (!hidden.is_contiguous() || !scratch.is_contiguous()) {
        throw std::runtime_error("mtp_input_affine: tensors must be contiguous");
    }
    const int rows        = st.rows;
    const long long total = hidden.numel();
    const int block       = 256;
    const long long grid  = (total + block - 1) / block;
    mtp_input_affine_kernel<<<static_cast<int>(grid), block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data), st.scale_dev, st.shift_dev,
        static_cast<__nv_bfloat16*>(scratch.data), rows, total);
    CUDA_CHECK(cudaGetLastError());
    return scratch;
}

}
