#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace starlight::flash_next::tp {

constexpr int kChunkCap = 1048576;

class Channel {
public:
    static std::unique_ptr<Channel> create(int dev0, int dev1, int cap_floats, std::string* why);
    ~Channel();
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    cudaError_t xchg_sum(int rank, float* buf, int n, std::uint32_t seq, cudaStream_t s);
    cudaError_t xchg_sum_h(int rank, const std::uint16_t* mine, float* out, int n, std::uint32_t seq, cudaStream_t s);
    void set_long_wait(bool long_wait);
    std::uint32_t error_word(int rank) const;
    void clear_error();
    void prof_report();
    int cap() const { return cap_; }
    int device(int rank) const { return dev_[rank]; }

private:
    Channel() = default;
    struct Impl;
    std::unique_ptr<Impl> p_;
    int cap_ = 0;
    int dev_[2] = {-1, -1};
};

void own_mask(const std::int32_t* ids, float* rw, int n, const std::uint8_t* own, int rank, cudaStream_t s);

void to_half_sat(const float* in, std::uint16_t* out, std::size_t n, cudaStream_t s);

}
