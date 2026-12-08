#include "artifact/gguf_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <regex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "ops/kernel/ggml_quant_ref.h"

namespace starlight::artifact {
namespace {

static_assert(std::endian::native == std::endian::little, "GGUF is little-endian; this reader memcpy()s scalars");

thread_local bool g_overlay_open = false;

constexpr std::uint32_t kMagic = 0x46554747u;
constexpr int kMaxDims = 8;
constexpr int kMaxArrayDepth = 4;
constexpr std::uint64_t kMaxStringBytes = std::uint64_t{1} << 28;
constexpr std::uint64_t kMaxArrayElems = std::uint64_t{1} << 28;

std::string errno_text() { return std::strerror(errno); }

class Cursor {
public:
    Cursor(const std::uint8_t* base, std::uint64_t size, std::string what) : base_(base), size_(size), what_(std::move(what)) {}

    std::uint64_t pos() const noexcept { return pos_; }
    std::uint64_t remaining() const noexcept { return size_ - pos_; }

    void need(std::uint64_t n) const {
        if (n > size_ - pos_) throw GgufError(what_ + ": header truncated or corrupt at byte " + std::to_string(pos_));
    }
    template <class T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string read_string() {
        const std::uint64_t n = read<std::uint64_t>();
        need(n);
        if (n > kMaxStringBytes) throw GgufError(what_ + ": implausible string length " + std::to_string(n) + " at byte " + std::to_string(pos_));
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<std::size_t>(n));
        pos_ += n;
        return s;
    }

private:
    const std::uint8_t* base_;
    std::uint64_t size_;
    std::string what_;
    std::uint64_t pos_ = 0;
};

std::uint64_t fixed_width(GgufValueType t) {
    switch (t) {
        case GgufValueType::U8: case GgufValueType::I8: case GgufValueType::Bool: return 1;
        case GgufValueType::U16: case GgufValueType::I16: return 2;
        case GgufValueType::U32: case GgufValueType::I32: case GgufValueType::F32: return 4;
        case GgufValueType::U64: case GgufValueType::I64: case GgufValueType::F64: return 8;
        default: return 0;
    }
}

bool known_value_type(std::uint32_t t) { return t <= static_cast<std::uint32_t>(GgufValueType::F64); }

void read_scalar(Cursor& c, GgufValueType t, std::uint64_t& u, double& f) {
    switch (t) {
        case GgufValueType::U8: u = c.read<std::uint8_t>(); break;
        case GgufValueType::I8: u = static_cast<std::uint64_t>(static_cast<std::int64_t>(c.read<std::int8_t>())); break;
        case GgufValueType::U16: u = c.read<std::uint16_t>(); break;
        case GgufValueType::I16: u = static_cast<std::uint64_t>(static_cast<std::int64_t>(c.read<std::int16_t>())); break;
        case GgufValueType::U32: u = c.read<std::uint32_t>(); break;
        case GgufValueType::I32: u = static_cast<std::uint64_t>(static_cast<std::int64_t>(c.read<std::int32_t>())); break;
        case GgufValueType::U64: u = c.read<std::uint64_t>(); break;
        case GgufValueType::I64: u = static_cast<std::uint64_t>(c.read<std::int64_t>()); break;
        case GgufValueType::F32: f = static_cast<double>(c.read<float>()); break;
        case GgufValueType::F64: f = c.read<double>(); break;
        case GgufValueType::Bool: u = c.read<std::uint8_t>() != 0 ? 1u : 0u; break;
        default: throw GgufError("internal: read_scalar on a non-scalar type");
    }
}

GgufValue read_value(Cursor& c, GgufValueType t, int depth, bool keep) {
    GgufValue v;
    v.type = t;
    if (t == GgufValueType::String) {
        std::string s = c.read_string();
        if (keep) v.s = std::move(s);
        return v;
    }
    if (t != GgufValueType::Array) {
        read_scalar(c, t, v.u, v.f);
        return v;
    }
    if (depth >= kMaxArrayDepth) throw GgufError("GGUF array nesting deeper than " + std::to_string(kMaxArrayDepth));
    const std::uint32_t et = c.read<std::uint32_t>();
    if (!known_value_type(et)) throw GgufError("GGUF array with unknown element type " + std::to_string(et));
    const std::uint64_t n = c.read<std::uint64_t>();
    if (n > kMaxArrayElems) throw GgufError("GGUF array with implausible length " + std::to_string(n));
    v.elem_type = static_cast<GgufValueType>(et);
    v.array_size = n;
    const std::uint64_t width = fixed_width(v.elem_type);
    if (width != 0) {
        if (n > c.remaining() / width) throw GgufError("GGUF array of " + std::to_string(n) + " elements does not fit the header");
        if (keep) {
            const bool is_float = v.elem_type == GgufValueType::F32 || v.elem_type == GgufValueType::F64;
            if (is_float) v.af.reserve(static_cast<std::size_t>(n)); else v.au.reserve(static_cast<std::size_t>(n));
            for (std::uint64_t k = 0; k < n; ++k) {
                std::uint64_t u = 0;
                double f = 0.0;
                read_scalar(c, v.elem_type, u, f);
                if (is_float) v.af.push_back(f); else v.au.push_back(u);
            }
        } else {
            c.need(n * width);
            for (std::uint64_t k = 0; k < n; ++k) { std::uint64_t u = 0; double f = 0.0; read_scalar(c, v.elem_type, u, f); }
        }
    } else if (v.elem_type == GgufValueType::String) {
        if (n > c.remaining() / 8) throw GgufError("GGUF string array of " + std::to_string(n) + " elements does not fit the header");
        if (keep) v.as.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t k = 0; k < n; ++k) {
            std::string s = c.read_string();
            if (keep) v.as.push_back(std::move(s));
        }
    } else {
        for (std::uint64_t k = 0; k < n; ++k) (void)read_value(c, GgufValueType::Array, depth + 1, false);
    }
    return v;
}

std::uint64_t align_up(std::uint64_t x, std::uint64_t a) { return (x + a - 1) / a * a; }

constexpr std::string_view kNewPrefix = "starlight.";
constexpr std::string_view kLegacyPrefix = "ninfer.";

bool legacy_twin(std::string_view name, std::string& twin) {
    if (name.size() < kNewPrefix.size() || name.substr(0, kNewPrefix.size()) != kNewPrefix) return false;
    twin.assign(kLegacyPrefix);
    twin.append(name.substr(kNewPrefix.size()));
    return true;
}

}

struct GgufModel::Impl {
    struct Shard {
        std::filesystem::path path;
        const std::uint8_t* base = nullptr;
        std::uint64_t size = 0;
        std::uint64_t data_start = 0;
        std::uint64_t alignment = 32;
        std::uint32_t version = 0;
    };
    std::vector<Shard> shards;
    std::unordered_map<std::string, GgufValue> meta;
    std::vector<std::string> meta_keys;
    std::vector<GgufTensorInfo> tensors;
    std::unordered_map<std::string, std::size_t> by_name;
    std::vector<GgufModel> overlays;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl() {
        for (const Shard& s : shards) {
            if (s.base != nullptr) ::munmap(const_cast<std::uint8_t*>(s.base), static_cast<std::size_t>(s.size));
        }
    }
};

std::uint64_t GgufTensorInfo::row_bytes() const {
    if (dims.empty()) throw GgufError(name + ": scalar tensor has no rows");
    try {
        return ggml_ref::bytes_for_elements(static_cast<int>(type_id), dims[0]);
    } catch (const std::invalid_argument& e) {
        throw GgufError(name + ": " + e.what());
    }
}

GgufModel GgufModel::open(const std::vector<std::filesystem::path>& shard_paths, const GgufOpenOptions& options) {
    if (shard_paths.empty()) throw GgufError("GgufModel::open: no shard paths");
    auto impl = std::make_shared<Impl>();
    impl->shards.reserve(shard_paths.size());
    std::unordered_set<std::string> seen_names;

    for (std::size_t si = 0; si < shard_paths.size(); ++si) {
        const std::filesystem::path& path = shard_paths[si];
        const std::string what = path.filename().string();

        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw GgufError(what + ": cannot open: " + errno_text());
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            const std::string err = errno_text();
            ::close(fd);
            throw GgufError(what + ": fstat failed: " + err);
        }
        if (st.st_size < 24) {
            ::close(fd);
            throw GgufError(what + ": file too small to be a GGUF (" + std::to_string(st.st_size) + " bytes)");
        }
        void* addr = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        const std::string map_err = errno_text();
        ::close(fd);
        if (addr == MAP_FAILED) throw GgufError(what + ": mmap failed: " + map_err);

        Impl::Shard shard;
        shard.path = path;
        shard.base = static_cast<const std::uint8_t*>(addr);
        shard.size = static_cast<std::uint64_t>(st.st_size);
        impl->shards.push_back(shard);
        Impl::Shard& sh = impl->shards.back();

        Cursor c(sh.base, sh.size, what);
        if (c.read<std::uint32_t>() != kMagic) throw GgufError(what + ": not a GGUF file (bad magic)");
        sh.version = c.read<std::uint32_t>();
        if (sh.version < 2 || sh.version > 3) throw GgufError(what + ": unsupported GGUF version " + std::to_string(sh.version));
        const std::uint64_t n_tensors = c.read<std::uint64_t>();
        const std::uint64_t n_kv = c.read<std::uint64_t>();
        if (n_kv > c.remaining() / 12) throw GgufError(what + ": implausible metadata count " + std::to_string(n_kv));
        if (n_tensors > c.remaining() / 24) throw GgufError(what + ": implausible tensor count " + std::to_string(n_tensors));

        std::unordered_map<std::string, GgufValue> shard_meta;
        std::unordered_set<std::string> shard_keys;
        for (std::uint64_t k = 0; k < n_kv; ++k) {
            std::string key = c.read_string();
            if (!shard_keys.insert(key).second) throw GgufError(what + ": duplicate metadata key '" + key + "'");
            const std::uint32_t vt = c.read<std::uint32_t>();
            if (!known_value_type(vt)) throw GgufError(what + ": metadata '" + key + "' has unknown value type " + std::to_string(vt));
            GgufValue v = read_value(c, static_cast<GgufValueType>(vt), 0, true);
            if (!v.is_array() && v.type != GgufValueType::String) shard_meta.emplace(key, v);
            if (impl->meta.find(key) == impl->meta.end()) {
                impl->meta_keys.push_back(key);
                impl->meta.emplace(std::move(key), std::move(v));
            }
        }

        if (shard_paths.size() > 1) {
            if (const auto it = shard_meta.find("split.no"); it != shard_meta.end() && it->second.u != si) {
                throw GgufError(what + ": split.no is " + std::to_string(it->second.u) + " but the file is shard " + std::to_string(si));
            }
            if (const auto it = shard_meta.find("split.count"); it != shard_meta.end() && it->second.u != shard_paths.size()) {
                throw GgufError(what + ": split.count is " + std::to_string(it->second.u) + " but " + std::to_string(shard_paths.size()) + " shards were given");
            }
        }

        struct RawTensor { std::string name; std::vector<std::uint64_t> dims; std::uint32_t type_id; std::uint64_t offset; };
        std::vector<RawTensor> raw;
        raw.reserve(static_cast<std::size_t>(n_tensors));
        for (std::uint64_t k = 0; k < n_tensors; ++k) {
            RawTensor r;
            r.name = c.read_string();
            const std::uint32_t nd = c.read<std::uint32_t>();
            if (nd == 0 || nd > static_cast<std::uint32_t>(kMaxDims)) throw GgufError(what + ": tensor '" + r.name + "' has " + std::to_string(nd) + " dims");
            r.dims.resize(nd);
            for (std::uint32_t d = 0; d < nd; ++d) r.dims[d] = c.read<std::uint64_t>();
            r.type_id = c.read<std::uint32_t>();
            r.offset = c.read<std::uint64_t>();
            raw.push_back(std::move(r));
        }

        std::uint64_t alignment = 32;
        if (const auto it = shard_meta.find("general.alignment"); it != shard_meta.end() && !it->second.is_array() &&
                                                                  it->second.type != GgufValueType::String) {
            alignment = it->second.u;
        }
        if (alignment == 0) throw GgufError(what + ": general.alignment is 0");
        sh.alignment = alignment;
        sh.data_start = align_up(c.pos(), alignment);

        for (RawTensor& r : raw) {
            GgufTensorInfo t;
            t.name = std::move(r.name);
            t.dims = std::move(r.dims);
            t.type_id = r.type_id;
            t.offset = r.offset;
            t.shard = si;
            t.n_elements = 1;
            for (const std::uint64_t d : t.dims) {
                if (d != 0 && t.n_elements > std::numeric_limits<std::uint64_t>::max() / d) throw GgufError(what + ": tensor '" + t.name + "' element count overflows");
                t.n_elements *= d;
            }
            const ggml_ref::TypeInfo* ti = ggml_ref::find_type(static_cast<int>(t.type_id));
            if (ti != nullptr) {
                t.type_name = ti->name;
                if (t.dims[0] % static_cast<std::uint64_t>(ti->block_elems) != 0) {
                    throw GgufError(what + ": tensor '" + t.name + "' (" + t.type_name + ") row length " + std::to_string(t.dims[0]) +
                                    " is not a whole number of " + std::to_string(ti->block_elems) + "-element blocks");
                }
                t.nbytes = t.n_elements / static_cast<std::uint64_t>(ti->block_elems) * static_cast<std::uint64_t>(ti->block_bytes);
            } else {
                t.type_name = "type" + std::to_string(t.type_id);
            }
            if (t.nbytes != 0) {
                const std::uint64_t abs = sh.data_start + t.offset;
                const bool inside = abs <= sh.size && t.nbytes <= sh.size - abs;
                if (inside) {
                    t.data = sh.base + abs;
                    t.available = true;
                } else if (!options.allow_truncated) {
                    throw GgufError(what + ": tensor '" + t.name + "' (" + std::to_string(t.nbytes) + " bytes at data+" + std::to_string(t.offset) +
                                    ") extends past the end of the file (" + std::to_string(sh.size) + " bytes): truncated download?");
                }
            }
            if (!seen_names.insert(t.name).second) throw GgufError("tensor '" + t.name + "' appears in more than one shard (or twice in " + what + ")");
            impl->by_name.emplace(t.name, impl->tensors.size());
            impl->tensors.push_back(std::move(t));
        }

    }
    if (const auto it = impl->meta.find("split.tensors.count"); it != impl->meta.end() && it->second.u != impl->tensors.size()) {
        throw GgufError("split.tensors.count is " + std::to_string(it->second.u) + " but the shards hold " + std::to_string(impl->tensors.size()) + " tensors");
    }

    if (!g_overlay_open) {
        if (const char* ov = std::getenv("STARLIGHT_FN_GGUF_OVERLAY"); ov != nullptr && *ov != '\0') {
            g_overlay_open = true;
            GgufModel overlay;
            try {
                overlay = GgufModel::open({std::filesystem::path(ov)}, GgufOpenOptions{});
            } catch (...) {
                g_overlay_open = false;
                throw;
            }
            g_overlay_open = false;
            const std::string what = std::string("STARLIGHT_FN_GGUF_OVERLAY ") + ov;
            std::size_t replaced = 0;
            for (const GgufTensorInfo& ot : overlay.tensors()) {
                const auto it = impl->by_name.find(ot.name);
                if (it == impl->by_name.end()) throw GgufError(what + ": the tensor '" + ot.name + "' is not in the model file");
                GgufTensorInfo& mt = impl->tensors[it->second];
                if (!mt.available || mt.type_id != ot.type_id || mt.dims != ot.dims || mt.nbytes != ot.nbytes || ot.data == nullptr || !ot.available) {
                    throw GgufError(what + ": the tensor '" + ot.name + "' differs from the model file's in type / shape / byte count (" + ot.type_name + " " + std::to_string(ot.nbytes) +
                                    " bytes against " + mt.type_name + " " + std::to_string(mt.nbytes) + ")");
                }
                mt.data = ot.data;
                ++replaced;
            }
            std::fprintf(stderr, "gguf: %s: %zu tensors replace the model file's\n", what.c_str(), replaced);
            impl->overlays.push_back(std::move(overlay));
        }
    }

    GgufModel model;
    model.impl_ = std::move(impl);
    return model;
}

GgufModel GgufModel::open_split(const std::filesystem::path& first_shard, const GgufOpenOptions& options) {
    static const std::regex pattern(R"(^(.*)-(\d{5})-of-(\d{5})$)");
    const std::string stem = first_shard.stem().string();
    std::smatch m;
    if (!std::regex_match(stem, m, pattern)) return open({first_shard}, options);
    const int index = std::stoi(m[2].str());
    const int count = std::stoi(m[3].str());
    if (index != 1) throw GgufError(first_shard.filename().string() + ": open_split() wants the FIRST shard (…-00001-of-" + m[3].str() + ")");
    std::vector<std::filesystem::path> shards;
    for (int k = 1; k <= count; ++k) {
        char suffix[32];
        std::snprintf(suffix, sizeof suffix, "-%05d-of-%05d", k, count);
        shards.push_back(first_shard.parent_path() / (m[1].str() + suffix + first_shard.extension().string()));
        if (!std::filesystem::exists(shards.back())) throw GgufError("missing shard " + shards.back().string());
    }
    return open(shards, options);
}

std::uint32_t GgufModel::version() const { return impl_->shards.front().version; }
std::size_t GgufModel::shard_count() const { return impl_->shards.size(); }
const std::filesystem::path& GgufModel::shard_path(std::size_t shard) const { return impl_->shards.at(shard).path; }
std::uint64_t GgufModel::file_bytes(std::size_t shard) const { return impl_->shards.at(shard).size; }
std::uint64_t GgufModel::data_start(std::size_t shard) const { return impl_->shards.at(shard).data_start; }
std::uint64_t GgufModel::alignment(std::size_t shard) const { return impl_->shards.at(shard).alignment; }

const GgufValue* GgufModel::meta(std::string_view key) const {
    const auto it = impl_->meta.find(std::string(key));
    if (it != impl_->meta.end()) return &it->second;
    std::string twin;
    if (legacy_twin(key, twin)) {
        const auto old = impl_->meta.find(twin);
        if (old != impl_->meta.end()) return &old->second;
    }
    return nullptr;
}

std::uint64_t GgufModel::meta_u64(std::string_view key, std::uint64_t fallback) const {
    const GgufValue* v = meta(key);
    if (v == nullptr || v->is_array() || v->type == GgufValueType::String || v->type == GgufValueType::F32 || v->type == GgufValueType::F64) return fallback;
    return v->u;
}

std::string GgufModel::meta_str(std::string_view key, std::string fallback) const {
    const GgufValue* v = meta(key);
    return (v != nullptr && v->type == GgufValueType::String) ? v->s : fallback;
}

const std::vector<std::string>& GgufModel::meta_keys() const { return impl_->meta_keys; }
const std::vector<GgufTensorInfo>& GgufModel::tensors() const { return impl_->tensors; }

const GgufTensorInfo* GgufModel::find(std::string_view name) const {
    const auto it = impl_->by_name.find(std::string(name));
    if (it != impl_->by_name.end()) return &impl_->tensors[it->second];
    std::string twin;
    if (legacy_twin(name, twin)) {
        const auto old = impl_->by_name.find(twin);
        if (old != impl_->by_name.end()) return &impl_->tensors[old->second];
    }
    return nullptr;
}

void GgufModel::advise(const GgufTensorInfo& tensor, Advice advice) const {
    if (!tensor.available || tensor.data == nullptr || tensor.nbytes == 0) return;
    const std::uintptr_t page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(tensor.data) & ~(page - 1);
    const std::size_t len = static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(tensor.data) + tensor.nbytes - begin);
    int flag = MADV_NORMAL;
    switch (advice) {
        case Advice::WillNeed: flag = MADV_WILLNEED; break;
        case Advice::DontNeed: flag = MADV_DONTNEED; break;
        case Advice::Random: flag = MADV_RANDOM; break;
        case Advice::Sequential: flag = MADV_SEQUENTIAL; break;
    }
    (void)::madvise(reinterpret_cast<void*>(begin), len, flag);
}

}
