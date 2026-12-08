#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace starlight::test::artifact_fixture {

using Json = nlohmann::json;

inline constexpr std::array<std::uint8_t, 8> kV1Magic = {
    0x4E, 0x49, 0x4E, 0x46, 0x45, 0x52, 0, 1,
};
inline constexpr std::array<std::uint8_t, 8> kMagic = {
    'S', 'T', 'A', 'R', 'L', 'T', 0, 2,
};
inline constexpr std::array<std::uint8_t, 8> kLegacyMagic = {
    0x4E, 0x49, 0x4E, 0x46, 0x45, 0x52, 0, 2,
};

inline std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

inline void write_u64_le(std::byte* output, std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) { output[i] = std::byte((value >> (i * 8)) & 0xff); }
}

struct TemporaryArtifact {
    std::filesystem::path path;

    ~TemporaryArtifact() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

inline TemporaryArtifact write_fixture(const Json& directory, std::string_view suffix,
                                       const std::array<std::uint8_t, 8>& magic = kMagic) {
    const std::string json         = directory.dump();
    const auto payload_offset      = align_up(16 + json.size(), 4096);
    const auto nonnegative_integer = [](const Json& value) {
        return value.is_number_unsigned() ||
               (value.is_number_integer() && value.get<std::int64_t>() >= 0);
    };
    std::uint64_t payload_bytes = 0;
    for (const auto& object : directory.at("objects")) {
        if (object.contains("offset") && object.contains("bytes") &&
            nonnegative_integer(object.at("offset")) && nonnegative_integer(object.at("bytes"))) {
            payload_bytes = std::max(payload_bytes, object.at("offset").get<std::uint64_t>() +
                                                        object.at("bytes").get<std::uint64_t>());
        }
    }

    std::vector<std::byte> file(payload_offset + payload_bytes, std::byte{0});
    for (std::size_t i = 0; i < magic.size(); ++i) { file[i] = std::byte{magic[i]}; }
    write_u64_le(file.data() + 8, json.size());
    std::memcpy(file.data() + 16, json.data(), json.size());

    std::uint8_t marker = 1;
    for (const auto& object : directory.at("objects")) {
        if (object.contains("offset") && object.contains("bytes") &&
            nonnegative_integer(object.at("offset")) && nonnegative_integer(object.at("bytes"))) {
            const auto offset = object.at("offset").get<std::uint64_t>();
            const auto bytes  = object.at("bytes").get<std::uint64_t>();
            std::fill_n(file.data() + payload_offset + offset, bytes, std::byte{marker++});
        }
    }

    auto path = std::filesystem::temp_directory_path() /
                ("starlight_artifact_" + std::string(suffix) + ".starlight");
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(file.data()),
                 static_cast<std::streamsize>(file.size()));
    if (!output) { throw std::runtime_error("failed to write artifact fixture"); }
    return {std::move(path)};
}

inline TemporaryArtifact write_fixture_with_payloads(
    const Json& directory, std::string_view suffix,
    const std::vector<std::pair<std::string, std::string>>& payloads,
    const std::array<std::uint8_t, 8>& magic = kMagic) {
    const std::string json         = directory.dump();
    const auto payload_offset      = align_up(16 + json.size(), 4096);
    std::uint64_t payload_bytes    = 0;
    for (const auto& object : directory.at("objects")) {
        if (object.contains("bytes") &&
            (object.at("bytes").is_number_unsigned() ||
             (object.at("bytes").is_number_integer() &&
              object.at("bytes").get<std::int64_t>() >= 0))) {
            payload_bytes =
                std::max(payload_bytes,
                         object.at("offset").get<std::uint64_t>() +
                             object.at("bytes").get<std::uint64_t>());
        }
    }
    std::vector<std::byte> file(payload_offset + payload_bytes, std::byte{0});
    for (std::size_t i = 0; i < magic.size(); ++i) { file[i] = std::byte{magic[i]}; }
    write_u64_le(file.data() + 8, json.size());
    std::memcpy(file.data() + 16, json.data(), json.size());
    for (const auto& [name, data] : payloads) {
        const auto offset = [&] {
            for (const auto& object : directory.at("objects")) {
                if (object.at("name").get<std::string>() == name) {
                    return object.at("offset").get<std::uint64_t>();
                }
            }
            throw std::runtime_error("payload named an absent object: " + name);
        }();
        if (offset + data.size() > payload_bytes) {
            throw std::runtime_error("payload exceeds declared geometry: " + name);
        }
        std::memcpy(file.data() + payload_offset + offset, data.data(), data.size());
    }
    auto path = std::filesystem::temp_directory_path() /
                ("starlight_artifact_" + std::string(suffix) + ".starlight");
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(file.data()),
                 static_cast<std::streamsize>(file.size()));
    if (!output) { throw std::runtime_error("failed to write payload artifact fixture"); }
    return {std::move(path)};
}

}
