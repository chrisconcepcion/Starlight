#include "tp_kernels.h"

#include "tp_xchg.cuh"

namespace starlight::flash_next::tp {

static_assert(kChunkCap % tpx::kBlockElems == 0, "tp_kernels.h kChunkCap is a whole number of tiles");
static_assert(tpx::kBlockHalves == 2 * tpx::kBlockElems, "a tile is the same 8 KiB for the fp32 and the fp16 payload");

struct Channel::Impl {
    tpx::Channel ch;
};

std::unique_ptr<Channel> Channel::create(int dev0, int dev1, int cap_floats, std::string* why) {
    std::unique_ptr<Channel> c(new Channel());
    c->p_ = std::make_unique<Impl>();
    if (!c->p_->ch.init(dev0, dev1, cap_floats, why)) return nullptr;
    c->cap_ = cap_floats;
    c->dev_[0] = dev0;
    c->dev_[1] = dev1;
    return c;
}

Channel::~Channel() {
    if (p_) p_->ch.destroy();
}

cudaError_t Channel::xchg_sum(int rank, float* buf, int n, std::uint32_t seq, cudaStream_t s) {
    if (n <= 0 || n % 4 != 0 || n > cap_) return cudaErrorInvalidValue;
    if (reinterpret_cast<std::uintptr_t>(buf) % 16 != 0) return cudaErrorInvalidValue;
    return tpx::tp_xchg_sum<0>(buf, buf, n, seq, rank, p_->ch.link(rank), s);
}

cudaError_t Channel::xchg_sum_h(int rank, const std::uint16_t* mine, float* out, int n, std::uint32_t seq, cudaStream_t s) {
    if (n <= 0 || n % 8 != 0 || n > 2 * cap_) return cudaErrorInvalidValue;
    if (reinterpret_cast<std::uintptr_t>(mine) % 16 != 0 || reinterpret_cast<std::uintptr_t>(out) % 16 != 0) return cudaErrorInvalidValue;
    return tpx::tp_xchg_sum_h<0>(mine, out, n, seq, rank, p_->ch.link(rank), s);
}

void Channel::set_long_wait(bool long_wait) { p_->ch.select_path(long_wait); }

std::uint32_t Channel::error_word(int rank) const {
    std::uint32_t e = 0;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_[rank]);
    if (cudaMemcpy(&e, p_->ch.err[rank], sizeof e, cudaMemcpyDeviceToHost) != cudaSuccess) e = 0xFFFFFFFFu;
    cudaSetDevice(prev);
    return e;
}

void Channel::clear_error() { p_->ch.clear_error(); }

void Channel::prof_report() { p_->ch.prof_report(stderr); }

__global__ void own_mask_k(const std::int32_t* __restrict__ ids, float* __restrict__ rw, int n, const std::uint8_t* __restrict__ own, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && static_cast<int>(own[ids[i]]) != rank) rw[i] = 0.f;
}

void own_mask(const std::int32_t* ids, float* rw, int n, const std::uint8_t* own, int rank, cudaStream_t s) {
    own_mask_k<<<(n + 127) / 128, 128, 0, s>>>(ids, rw, n, own, rank);
}

__device__ __forceinline__ float sat_f16(float x) { return x > 65504.f ? 65504.f : (x < -65504.f ? -65504.f : x); }

__global__ void to_half_sat_k(const float4* __restrict__ in, uint2* __restrict__ out, std::size_t n4) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = in[i];
    const __half2 a = __floats2half2_rn(sat_f16(v.x), sat_f16(v.y));
    const __half2 b = __floats2half2_rn(sat_f16(v.z), sat_f16(v.w));
    uint2 o;
    o.x = *reinterpret_cast<const unsigned*>(&a);
    o.y = *reinterpret_cast<const unsigned*>(&b);
    out[i] = o;
}

void to_half_sat(const float* in, std::uint16_t* out, std::size_t n, cudaStream_t s) {
    const std::size_t n4 = n / 4;
    if (n4 == 0) return;
    to_half_sat_k<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(reinterpret_cast<const float4*>(in), reinterpret_cast<uint2*>(out), n4);
}

}
