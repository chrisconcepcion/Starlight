#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace starlight::flash_next::dfdraft {

constexpr int kD = 2560, kNH = 32, kNKV = 8, kHD = 128, kNL = 5, kFF = 7680, kRank = 256;
constexpr int kWin = 2048;
constexpr int kBlock = 8, kSlots = 7;
constexpr int kTopk = 16;
constexpr int kNTap = 5, kFeat = kNTap * kD;
constexpr int kTapCap = kWin + 16;
constexpr int kTapLayer[kNTap] = {5, 15, 25, 35, 45};
inline int tap_slot(int layer) {
    for (int i = 0; i < kNTap; ++i)
        if (kTapLayer[i] == layer) return i;
    return -1;
}

std::uint64_t vocab_hash(const std::vector<std::int64_t>& old_ids);

struct Select {
    bool coupled = false;
    float temperature = 1.f, top_p = 1.f;
    int top_k = 20;
    bool gumbel = true;
    unsigned long long seed = 0, index0 = 0;
    double u[kSlots] = {};
};

class Drafter {
public:
    Drafter(const std::string& sidecar, std::uint64_t vocab_hash, int vocab_rows, cudaStream_t stream);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    std::size_t device_bytes() const;
    int vocab_rows() const;

    void tap_rows(int slot, const float* x, int rows, int pos0, int HC, const float* pend_y, const float* pend_inj, const float* abl_r);

    int prepare(int P);
    void forget();

    void block(const float* anchor_row, int P, int lo);
    const float* slots() const;

    void select(const unsigned long long* keys, int key_stride, int anchor_id, const Select& sel, int* out);

    struct Stats {
        std::uint64_t taps = 0, ctx_rows = 0, blocks = 0, selects = 0;
    };
    Stats stats() const;
    void state(int* tap_lo, int* tap_hi, int* ctx_lo, int* ctx_end) const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

}
