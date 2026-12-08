#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace phasegate {

enum class ArtDType : std::uint16_t { u8 = 0, i8 = 1, fp16 = 2, bf16 = 3, fp32 = 4, u32codes = 5 };

struct ArtifactFile {
    static constexpr std::uint32_t kMagic = 0x31534850;
    static constexpr std::uint32_t kVersion = 1;

    ArtDType dtype = ArtDType::u8;
    std::uint64_t prompt_sha256_hi = 0;
    std::vector<std::uint8_t> data;

    bool read(const std::string& path) {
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
        if (!f || magic != kMagic || version != kVersion || dt > 5) return false;
        dtype = static_cast<ArtDType>(dt);
        prompt_sha256_hi = hi;
        data.resize(elem);
        if (elem && !f.read(reinterpret_cast<char*>(data.data()), elem)) return false;
        return true;
    }

    bool write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const std::uint32_t magic = kMagic, version = kVersion;
        const std::uint32_t elem = static_cast<std::uint32_t>(data.size());
        const std::uint16_t dt = static_cast<std::uint16_t>(dtype);
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&dt), 2);
        f.write(reinterpret_cast<const char*>(&prompt_sha256_hi), 8);
        f.write(reinterpret_cast<const char*>(&elem), 4);
        if (elem) f.write(reinterpret_cast<const char*>(data.data()), elem);
        return static_cast<bool>(f);
    }
};

}
