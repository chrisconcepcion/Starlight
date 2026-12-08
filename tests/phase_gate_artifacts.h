#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <openssl/sha.h>

namespace phasegate {

class Sha256 {
public:
    static constexpr std::size_t kDigestBytes = SHA256_DIGEST_LENGTH;

    static std::array<std::uint8_t, kDigestBytes> hash(const void* data, std::size_t n) {
        std::array<std::uint8_t, kDigestBytes> out{};
        SHA256(static_cast<const unsigned char*>(data), n, out.data());
        return out;
    }
    static std::array<std::uint8_t, kDigestBytes> hash2(const void* a, std::size_t na,
                                                        const void* b, std::size_t nb) {
        std::vector<std::uint8_t> tmp(na + nb);
        if (na) std::memcpy(tmp.data(), a, na);
        if (nb) std::memcpy(tmp.data() + na, b, nb);
        return hash(tmp.data(), tmp.size());
    }

    static std::string hex(const std::array<std::uint8_t, kDigestBytes>& d) {
        static const char* kHex = "0123456789abcdef";
        std::string s;
        s.reserve(64);
        for (auto b : d) {
            s.push_back(kHex[b >> 4]);
            s.push_back(kHex[b & 0x0F]);
        }
        return s;
    }

    static int self_test() {
        const std::uint8_t abc[3] = {'a', 'b', 'c'};
        const auto d = hash(abc, 3);
        const std::string expected =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        const std::string got = hex(d);
        if (got != expected) {
            std::fprintf(stderr, "[sha256] self-test FAILED: got %s\n", got.c_str());
            return 1;
        }
        return 0;
    }
};

enum class DTypeCode : std::uint16_t {
    u8 = 0,
    i8 = 1,
    fp16 = 2,
    bf16 = 3,
    fp32 = 4,
    u32codes = 5,
};

struct PhaseArtifact {
    static constexpr std::uint32_t kMagic = 0x31534850;
    static constexpr std::uint32_t kVersion = 1;

    DTypeCode dtype = DTypeCode::u8;
    std::uint64_t prompt_sha256_hi = 0;
    std::vector<std::uint8_t> data;

    bool write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        std::uint32_t magic = kMagic, version = kVersion, elem = static_cast<std::uint32_t>(data.size());
        std::uint16_t dt = static_cast<std::uint16_t>(dtype);
        std::uint64_t hi = prompt_sha256_hi;
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&dt), 2);
        f.write(reinterpret_cast<const char*>(&hi), 8);
        f.write(reinterpret_cast<const char*>(&elem), 4);
        if (!data.empty()) f.write(reinterpret_cast<const char*>(data.data()), data.size());
        return bool(f);
    }
    static bool read(const std::string& path, PhaseArtifact& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::uint32_t magic = 0, version = 0, elem = 0;
        std::uint16_t dt = 0;
        std::uint64_t hi = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&dt), 2);
        f.read(reinterpret_cast<char*>(&hi), 8);
        f.read(reinterpret_cast<char*>(&elem), 4);
        if (!f) return false;
        if (magic != kMagic || version != kVersion) return false;
        out.dtype = static_cast<DTypeCode>(dt);
        out.prompt_sha256_hi = hi;
        out.data.resize(elem);
        if (elem) f.read(reinterpret_cast<char*>(out.data.data()), elem);
        return bool(f);
    }
};

inline long fp32_ulp_distance(float a, float b) {
    std::uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    const auto ia = (ua & 0x80000000u) ? (0x80000000u ^ ua) : (ua | 0x80000000u);
    const auto ib = (ub & 0x80000000u) ? (0x80000000u ^ ub) : (ub | 0x80000000u);
    const std::uint64_t A = ia, B = ib;
    return static_cast<long>(A > B ? A - B : B - A);
}

inline long bf16_ulp_distance(std::uint16_t ua, std::uint16_t ub) {
    const auto ia = (ua & 0x8000u) ? (0x8000u ^ ua) : (ua | 0x8000u);
    const auto ib = (ub & 0x8000u) ? (0x8000u ^ ub) : (ub | 0x8000u);
    const std::uint32_t A = ia, B = ib;
    return static_cast<long>(A > B ? A - B : B - A);
}

inline std::uint16_t bf16_bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    std::uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return static_cast<std::uint16_t>(r >> 16);
}

}
