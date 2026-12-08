#include "ops/linear/iq/iq_format.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace starlight::ops::detail {

std::uint32_t iq_block_bytes(QType qtype) {
    if (!is_iq_qtype(qtype)) { throw std::invalid_argument("iq_block_bytes: not an IQ qtype"); }
    return qtype_ggml_block_geometry(qtype).block_bytes;
}

void validate_iq_weight(const Weight& weight, const char* operation) {
    const std::string op = operation != nullptr ? operation : "iq";
    if (!is_iq_qtype(weight.qtype)) {
        throw std::invalid_argument(op + ": weight is not an IQ qtype");
    }
    if (weight.layout != QuantLayout::GgmlBlocks && weight.layout != QuantLayout::GgmlBlocksTiledV) {
        throw std::invalid_argument(op + ": IQ weight must use a ggml-blocks layout");
    }
    const GgmlBlockGeometry geometry = qtype_ggml_block_geometry(weight.qtype);
    if (weight.group_size != geometry.block_weights ||
        weight.group != static_cast<std::int32_t>(geometry.block_weights)) {
        throw std::invalid_argument(op + ": IQ weight group must be 256");
    }
    if (weight.n <= 0 || weight.k <= 0 || weight.k % static_cast<std::int32_t>(geometry.block_weights) != 0) {
        throw std::invalid_argument(op + ": IQ weight k must be a positive multiple of 256");
    }
    if (weight.qdata == nullptr) { throw std::invalid_argument(op + ": IQ weight has no payload"); }
    const std::uint64_t need = static_cast<std::uint64_t>(weight.n) *
                               static_cast<std::uint64_t>(weight.k / geometry.block_weights) *
                               geometry.block_bytes;
    if (weight.payload_bytes < need) {
        throw std::invalid_argument(op + ": IQ weight payload is smaller than n*k blocks");
    }
    if ((reinterpret_cast<std::uintptr_t>(weight.qdata) & 7U) != 0) {
        throw std::invalid_argument(op + ": IQ weight payload must be 8-byte aligned");
    }
}

}
