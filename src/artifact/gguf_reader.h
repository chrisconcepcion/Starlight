#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace starlight::artifact {

class GgufError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class GgufValueType : std::uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7, String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12,
};

struct GgufValue {
    GgufValueType type = GgufValueType::U8;
    std::uint64_t u = 0;
    double f = 0.0;
    std::string s;
    GgufValueType elem_type = GgufValueType::U8;
    std::uint64_t array_size = 0;
    std::vector<std::uint64_t> au;
    std::vector<double> af;
    std::vector<std::string> as;

    bool is_array() const noexcept { return type == GgufValueType::Array; }
    std::int64_t i() const noexcept { return static_cast<std::int64_t>(u); }
};

struct GgufTensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type_id = 0;
    std::string type_name;
    std::uint64_t offset = 0;
    std::uint64_t n_elements = 0;
    std::uint64_t nbytes = 0;
    std::size_t shard = 0;
    const std::uint8_t* data = nullptr;
    bool available = false;

    std::uint64_t rows() const noexcept { return dims.empty() || dims[0] == 0 ? 0 : n_elements / dims[0]; }
    std::uint64_t row_bytes() const;
};

struct GgufOpenOptions {
    bool allow_truncated = false;
};

class GgufModel {
public:
    static GgufModel open(const std::vector<std::filesystem::path>& shards, const GgufOpenOptions& options = {});
    static GgufModel open_split(const std::filesystem::path& first_shard, const GgufOpenOptions& options = {});

    std::uint32_t version() const;
    std::size_t shard_count() const;
    const std::filesystem::path& shard_path(std::size_t shard) const;
    std::uint64_t file_bytes(std::size_t shard) const;
    std::uint64_t data_start(std::size_t shard) const;
    std::uint64_t alignment(std::size_t shard) const;

    const GgufValue* meta(std::string_view key) const;
    std::uint64_t meta_u64(std::string_view key, std::uint64_t fallback) const;
    std::string meta_str(std::string_view key, std::string fallback = {}) const;
    const std::vector<std::string>& meta_keys() const;

    const std::vector<GgufTensorInfo>& tensors() const;
    const GgufTensorInfo* find(std::string_view name) const;

    enum class Advice { WillNeed, DontNeed, Random, Sequential };
    void advise(const GgufTensorInfo& tensor, Advice advice) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}
