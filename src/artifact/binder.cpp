#include "artifact/binder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace starlight::artifact {
namespace {

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    const std::uint64_t mask = alignment - 1;
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
        throw ArtifactError("materialization plan size overflows u64");
    }
    return (value + mask) & ~mask;
}

bool is_hex_chars(std::string_view s) {
    const auto is_hex = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    };
    return std::ranges::all_of(s, is_hex);
}

bool is_hex_n(std::string_view s, std::size_t n) {
    return s.size() == n && is_hex_chars(s);
}

std::string verify_law_pin(const nlohmann::json& cert, std::string_view cls) {
    const auto law_it = cert.find("law");
    const auto sha_it = cert.find("tree_sha");
    if (law_it == cert.end() || !law_it->is_string()) {
        throw ArtifactError("provenance certificate has no string law= pin: " +
                            std::string(cls));
    }
    const std::string law  = law_it->get<std::string>();
    const auto at          = law.rfind('@');
    if (at == std::string::npos || !is_hex_n(std::string_view(law).substr(at + 1), 40)) {
        throw ArtifactError("provenance law= pin is not '<word>@<40-hex>': " + law);
    }
    const std::string law_sha = law.substr(at + 1);
    if (sha_it == cert.end() || !sha_it->is_string() ||
        sha_it->get<std::string>() != law_sha) {
        throw ArtifactError("provenance certificate law pin diverges from its own tree_sha: " +
                            law + " vs " +
                            (sha_it != cert.end() && sha_it->is_string()
                                 ? sha_it->get<std::string>()
                                 : std::string("<missing or not a string>")));
    }
    return law_sha;
}

std::string verify_weights_id_claim(const nlohmann::json& cert, std::string_view cls,
                                    const ArtifactIdentity& identity) {
    const auto claim_it = cert.find("weights_id");
    if (claim_it != cert.end()) {
        if (!claim_it->is_string()) {
            throw ArtifactError("provenance weights_id claim is not a string: " +
                                std::string(cls));
        }
        if (claim_it->get<std::string>() != identity.weights_id) {
            throw ArtifactError("provenance weights_id claim DIVERGES from container identity: '" +
                                claim_it->get<std::string>() + "' != '" + identity.weights_id +
                                "'");
        }
        return "weights_id=VERIFIED";
    }
    const auto& wid     = identity.weights_id;
    const auto at       = wid.rfind('@');
    const bool has_rev8 = at != std::string::npos &&
                          is_hex_n(std::string_view(wid).substr(at + 1), 8);
    const auto src_it   = cert.find("source");
    if (src_it != cert.end() && src_it->is_object()) {
        const auto rev_it = src_it->find("rev");
        if (rev_it != src_it->end() && rev_it->is_string() &&
            is_hex_n(rev_it->get<std::string>(), 40)) {
            if (!has_rev8 || std::string_view(rev_it->get<std::string>()).substr(0, 8) !=
                                 std::string_view(wid).substr(at + 1)) {
                throw ArtifactError(
                    "provenance source.rev diverges from container weights_id rev8: '" + wid +
                    "'");
            }
            return "weights_id=VERIFIED-BY-REV8";
        }
    }
    return "weights_id=ABSENT-MUST-LABEL";
}

}

Binder::Binder(const Reader& reader)
    : reader_(reader), consumed_(reader.objects().size(), false),
      planned_(reader.objects().size(), false) {
    materialization_.object_count = reader.objects().size();
}

ObjectHandle Binder::find_unconsumed(std::string_view name) {
    const auto& objects            = reader_.objects();
    const ObjectDescriptor* object = reader_.find(name);
    if (object == nullptr) {
        throw ArtifactError("required artifact object is missing: " + std::string(name));
    }
    const auto index = static_cast<std::size_t>(object - objects.data());
    if (consumed_[index]) {
        throw ArtifactError("artifact object was bound more than once: " + std::string(name));
    }
    consumed_[index] = true;
    return ObjectHandle{index};
}

bool Binder::has_tensor(std::string_view name) const {
    const ObjectDescriptor* object = reader_.find(name);
    if (object == nullptr) {
        return false;
    }
    const auto index = static_cast<std::size_t>(object - reader_.objects().data());
    return !consumed_[index];
}

bool Binder::tensor_has_format(std::string_view name, NumericFormat format, StorageLayout layout,
                               std::span<const std::uint64_t> shape) const {
    const ObjectDescriptor* object = reader_.find(name);
    if (object == nullptr) {
        return false;
    }
    const auto* tensor = std::get_if<TensorDescriptor>(object);
    if (tensor == nullptr) {
        return false;
    }
    return tensor->format == format && tensor->layout == layout &&
           std::ranges::equal(tensor->shape, shape);
}

std::vector<std::uint64_t> Binder::tensor_shape(std::string_view name) const {
    const ObjectDescriptor* object = reader_.find(name);
    if (object == nullptr) {
        return {};
    }
    const auto* tensor = std::get_if<TensorDescriptor>(object);
    if (tensor == nullptr) {
        return {};
    }
    return tensor->shape;
}

ObjectHandle Binder::require_tensor(std::string_view name, NumericFormat format,
                                    StorageLayout layout, std::span<const std::uint64_t> shape) {
    const ObjectHandle handle = find_unconsumed(name);
    const auto* tensor        = std::get_if<TensorDescriptor>(&descriptor(handle));
    if (tensor == nullptr) {
        throw ArtifactError("required tensor is a resource: " + std::string(name));
    }
    if (tensor->format != format || tensor->layout != layout ||
        !std::ranges::equal(tensor->shape, shape)) {
        throw ArtifactError("tensor descriptor does not match target contract: " +
                            std::string(name));
    }
    return handle;
}

ObjectHandle Binder::require_weight_tensor(std::string_view name,
                                           std::span<const std::uint64_t> shape,
                                           NumericFormat& resolved_format) {
    const ObjectHandle handle = find_unconsumed(name);
    const auto* tensor        = std::get_if<TensorDescriptor>(&descriptor(handle));
    if (tensor == nullptr) {
        throw ArtifactError("required tensor is a resource: " + std::string(name));
    }
    if (!std::ranges::equal(tensor->shape, shape)) {
        throw ArtifactError("tensor shape does not match target contract: " + std::string(name));
    }
    resolved_format = tensor->format;
    return handle;
}

ObjectHandle Binder::require_resource(std::string_view name, ResourceEncoding encoding) {
    const ObjectHandle handle = find_unconsumed(name);
    const auto* resource      = std::get_if<ResourceDescriptor>(&descriptor(handle));
    if (resource == nullptr) {
        throw ArtifactError("required resource is a tensor: " + std::string(name));
    }
    if (resource->encoding != encoding) {
        throw ArtifactError("resource encoding does not match target contract: " +
                            std::string(name));
    }
    return handle;
}

const ObjectDescriptor& Binder::descriptor(ObjectHandle handle) const {
    if (handle.index >= reader_.objects().size()) {
        throw ArtifactError("artifact object handle is out of range");
    }
    return reader_.objects()[handle.index];
}

PayloadSpan Binder::payload(ObjectHandle handle) const {
    return reader_.payload(descriptor(handle));
}

void Binder::materialize_on_device(ObjectHandle handle) {
    const auto* tensor = std::get_if<TensorDescriptor>(&descriptor(handle));
    if (tensor == nullptr) {
        throw ArtifactError("resource cannot be materialized as a device tensor");
    }
    if (planned_[handle.index]) {
        throw ArtifactError("artifact object has more than one materialization placement: " +
                            std::string(tensor->name));
    }
    const std::uint64_t alignment = tensor_alignment(tensor->layout);
    const std::uint64_t offset    = align_up(materialization_.device_capacity_bytes, alignment);
    if (tensor->bytes > std::numeric_limits<std::uint64_t>::max() - offset) {
        throw ArtifactError("materialization plan size overflows u64");
    }
    materialization_.device_objects.push_back(
        DeviceMaterialization{handle, offset, tensor->bytes, alignment});
    materialization_.device_capacity_bytes = offset + tensor->bytes;
    planned_[handle.index]                 = true;
}

void Binder::materialize_mapped_host(ObjectHandle handle) {
    const auto* tensor = std::get_if<TensorDescriptor>(&descriptor(handle));
    if (tensor == nullptr) {
        throw ArtifactError("resource cannot be materialized as a mapped host tensor");
    }
    if (planned_[handle.index]) {
        throw ArtifactError("artifact object has more than one materialization placement: " +
                            std::string(tensor->name));
    }
    materialization_.host_mapped_objects.push_back(
        HostMappedMaterialization{handle, tensor->bytes});
    planned_[handle.index] = true;
}

void Binder::retain_on_host(ObjectHandle handle) {
    const auto* resource = std::get_if<ResourceDescriptor>(&descriptor(handle));
    if (resource == nullptr) {
        throw ArtifactError("tensor cannot be retained as a host resource");
    }
    if (planned_[handle.index]) {
        throw ArtifactError("artifact object has more than one materialization placement: " +
                            std::string(resource->name));
    }
    materialization_.host_objects.push_back(HostMaterialization{handle});
    planned_[handle.index] = true;
}

void Binder::validate_only(ObjectHandle handle) {
    const ObjectDescriptor& object = descriptor(handle);
    if (planned_[handle.index]) {
        throw ArtifactError("artifact object has more than one materialization placement: " +
                            std::string(object_name(object)));
    }
    planned_[handle.index] = true;
}

MaterializationPlan Binder::finish() {
    static constexpr std::string_view kProvenanceNamespace{"provenance/"};
    std::vector<std::string_view> seen_classes;
    for (std::size_t index = 0; index < reader_.objects().size(); ++index) {
        const auto& object = reader_.objects()[index];
        const auto* resource = std::get_if<ResourceDescriptor>(&object);
        if (resource == nullptr || consumed_[index]) {
            continue;
        }
        const auto name = std::string_view(object_name(object));
        if (name.size() < kProvenanceNamespace.size() ||
            name.compare(0, kProvenanceNamespace.size(), kProvenanceNamespace) != 0) {
            continue;
        }
        const auto cls = name.substr(kProvenanceNamespace.size());
        if (cls.empty()) {
            throw ArtifactError("provenance namespace object has empty class name: " +
                                std::string(name));
        }
        if (std::find(seen_classes.begin(), seen_classes.end(), cls) != seen_classes.end()) {
            throw ArtifactError("provenance count law violated: more than one certificate of "
                                "class: " +
                                std::string(cls));
        }
        seen_classes.push_back(cls);

        const PayloadSpan span = reader_.payload(object);
        nlohmann::json cert;
        try {
            cert = nlohmann::json::parse(span.data.begin(), span.data.end());
        } catch (const nlohmann::json::exception& e) {
            throw ArtifactError("provenance certificate does not parse: " + std::string(cls) +
                                ": " + e.what());
        }
        const std::string law_sha = verify_law_pin(cert, cls);
        const std::string id_verdict = verify_weights_id_claim(cert, cls, reader_.identity());

        consumed_[index] = true;
        planned_[index]  = true;
        consumed_provenance_.push_back(
            ConsumedProvenance{name,
                               "consumed law=" + law_sha.substr(0, 8) + " " + id_verdict});
    }
    const auto it = std::find(consumed_.begin(), consumed_.end(), false);
    if (it != consumed_.end()) {
        const auto index = static_cast<std::size_t>(it - consumed_.begin());
        throw ArtifactError("artifact object was not consumed by the selected target: " +
                            std::string(object_name(reader_.objects()[index])));
    }
    const auto unplanned = std::find(planned_.begin(), planned_.end(), false);
    if (unplanned != planned_.end()) {
        const auto index = static_cast<std::size_t>(unplanned - planned_.begin());
        throw ArtifactError("artifact object has no materialization placement: " +
                            std::string(object_name(reader_.objects()[index])));
    }
    return std::move(materialization_);
}

}
