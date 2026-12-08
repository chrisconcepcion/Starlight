#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <openssl/sha.h>

namespace phasegate {

inline constexpr int kPgD = 256;
inline constexpr int kPgG = 64;
inline constexpr int kPgDraftHidden = 5120;

inline std::uint16_t pg_bf16_rne(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float pg_bf16_to_f(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct PinnedInputCpu {
    std::vector<float> k_f;
    std::vector<float> v_f;
    std::vector<float> q_f;
    std::vector<float> h_f;
    std::vector<std::uint16_t> k_bf, v_bf, q_bf, h_bf;
    std::uint64_t sha_hi = 0;
    std::string sha_hex;

    static std::string sha_hex_of(const std::uint8_t* d) {
        static const char* hx = "0123456789abcdef";
        std::string s;
        s.reserve(64);
        for (int i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
            s.push_back(hx[d[i] >> 4]);
            s.push_back(hx[d[i] & 0x0F]);
        }
        return s;
    }

    static PinnedInputCpu make(std::uint32_t seed, int ntiles_k, int ntiles_v) {
        PinnedInputCpu p;
        p.k_f.resize(static_cast<std::size_t>(ntiles_k) * kPgD * kPgG);
        p.v_f.resize(static_cast<std::size_t>(ntiles_v) * kPgG * kPgD);
        p.q_f.resize(static_cast<std::size_t>(kPgD));
        p.h_f.resize(static_cast<std::size_t>(kPgDraftHidden));

        std::uint64_t s = seed ? seed : 1u;
        auto next = [&s]() -> float {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                      (2.0 / 16777216.0) - 1.0);
        };
        for (auto& x : p.k_f) x = next();
        for (auto& x : p.v_f) x = next();
        for (auto& x : p.q_f) x = next();
        for (auto& x : p.h_f) x = next();

        for (std::size_t i = 0; i < p.k_f.size(); i += static_cast<std::size_t>(kPgD) * 7)
            p.k_f[i] *= 6.0f;
        for (std::size_t i = 0; i < p.v_f.size(); i += static_cast<std::size_t>(kPgD) * 11)
            p.v_f[i] *= 5.0f;
        for (std::size_t i = 0; i < p.q_f.size(); i += 32) p.q_f[i] *= 3.0f;
        for (std::size_t i = 0; i < p.h_f.size(); i += 128) p.h_f[i] *= 4.0f;

        p.k_bf.resize(p.k_f.size());
        p.v_bf.resize(p.v_f.size());
        p.q_bf.resize(p.q_f.size());
        p.h_bf.resize(p.h_f.size());
        for (std::size_t i = 0; i < p.k_f.size(); ++i) {
            p.k_bf[i] = pg_bf16_rne(p.k_f[i]);
            p.k_f[i] = pg_bf16_to_f(p.k_bf[i]);
        }
        for (std::size_t i = 0; i < p.v_f.size(); ++i) {
            p.v_bf[i] = pg_bf16_rne(p.v_f[i]);
            p.v_f[i] = pg_bf16_to_f(p.v_bf[i]);
        }
        for (std::size_t i = 0; i < p.q_f.size(); ++i) {
            p.q_bf[i] = pg_bf16_rne(p.q_f[i]);
            p.q_f[i] = pg_bf16_to_f(p.q_bf[i]);
        }
        for (std::size_t i = 0; i < p.h_f.size(); ++i) {
            p.h_bf[i] = pg_bf16_rne(p.h_f[i]);
            p.h_f[i] = pg_bf16_to_f(p.h_bf[i]);
        }

        std::vector<std::uint8_t> buf(p.k_bf.size() * 2 + p.v_bf.size() * 2);
        std::memcpy(buf.data(), p.k_bf.data(), p.k_bf.size() * 2);
        std::memcpy(buf.data() + p.k_bf.size() * 2, p.v_bf.data(), p.v_bf.size() * 2);
        std::uint8_t d[SHA256_DIGEST_LENGTH];
        SHA256(buf.data(), buf.size(), d);
        p.sha_hex = sha_hex_of(d);
        p.sha_hi = 0;
        for (int i = 0; i < 8; ++i) p.sha_hi = (p.sha_hi << 8) | d[i];
        return p;
    }
};

}
