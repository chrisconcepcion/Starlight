#pragma once

#include "core/multi_gpu/argmax_reduce.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace starlight::multi_gpu {

static_assert(sizeof(ArgmaxChampion) == 12,
              "R1 wire = ArgmaxChampion {float val; int tok; float sumexp} — if this fires, the "
              "wire shape changed and EVERY byte derivation + the device kernels must be re-read");

inline constexpr std::size_t kR1MaxTokens = 32;
inline constexpr int         kR1MaxWorld  = 8;
inline constexpr std::size_t kR1ConfSlots = 32;

constexpr std::size_t r1_send_bytes(std::size_t T) { return T * sizeof(ArgmaxChampion); }
constexpr std::size_t r1_recv_bytes(std::size_t T, int world) {
    return r1_send_bytes(T) * static_cast<std::size_t>(world);
}

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIP_DEVICE_COMPILE__)
constexpr __host__ __device__ std::size_t r1_gather_index(std::size_t T, int r, std::size_t t) {
#else
constexpr std::size_t r1_gather_index(std::size_t T, int r, std::size_t t) {
#endif
    return static_cast<std::size_t>(r) * T + static_cast<std::size_t>(t);
}

inline void require_r1_shape(int world, std::size_t T, int n_rows) {
    if (world < 2 || world > kR1MaxWorld) {
        throw std::invalid_argument(
            "R1 argmax: world=" + std::to_string(world) + " outside [2," +
            std::to_string(kR1MaxWorld) + "] — fixed-wire capability bound (a constant), not a"
            " capacity verdict");
    }
    if (T == 0 || T > kR1MaxTokens) {
        throw std::invalid_argument("R1 argmax: T=" + std::to_string(T) +
                                    " outside [1," + std::to_string(kR1MaxTokens) +
                                    "] (kR1MaxTokens) — same bound the ring throws at");
    }
    if (n_rows <= 0) {
        throw std::invalid_argument("R1 argmax: shard rows = " + std::to_string(n_rows) +
                                    " — mis-sized logits tensor, refusing before any gather");
    }
}

inline float r1_conf_at(const float* conf_ring, std::uint64_t step, int world) {
    if (conf_ring == nullptr) {
        throw std::runtime_error(
            "TpGroup argmax conf at world=" + std::to_string(world) +
            ": NO R1 TRANSPORT (null conf ring). Refusing rather than returning 0.0f — 0.0f is"
            " the no-data sentinel, and an absent transport is not absent data.");
    }
    return conf_ring[static_cast<std::size_t>(step % kR1ConfSlots)];
}

inline ArgmaxChampion r1_shard_champion(const float* row, int n_rows, int rank) {
    ArgmaxChampion c{0.0f, 0, 0.0f};
    if (n_rows <= 0) return c;
    float max_v = -1e30f; int max_idx = -1;
    float m = -1e30f, s = 0.0f;
    for (int i = 0; i < n_rows; ++i) {
        const float v = row[i];
        if (v > max_v || (v == max_v && i < max_idx)) { max_v = v; max_idx = i; }
        if (v > m) { s = s * std::exp(m - v) + 1.0f; m = v; }
        else       { s += std::exp(v - m); }
    }
    c.val    = max_v;
    c.tok    = max_idx + rank * n_rows;
    c.sumexp = s;
    return c;
}

inline bool r1_transport_ready(bool comms_all, bool staging_all, bool world_in_wire) {
    return comms_all && staging_all && world_in_wire;
}

}
