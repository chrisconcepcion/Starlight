#pragma once

#include "core/dtype.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace starlight {

struct Tensor {
    void* data         = nullptr;
    DType dtype        = DType::BF16;
    std::int32_t ne[4] = {1, 1, 1, 1};
    std::int64_t nb[4] = {0, 0, 0, 0};

    Tensor() noexcept = default;
    Tensor(void* data, DType dtype, std::initializer_list<std::int32_t> shape);

    std::int64_t numel() const;
    std::size_t bytes() const;
    bool is_contiguous() const;

    Tensor view(std::initializer_list<std::int32_t> shape) const;
    Tensor reshape(std::initializer_list<std::int32_t> shape) const;
    Tensor slice(int dim, std::int32_t start, std::int32_t len) const;
    Tensor permute(std::initializer_list<int> order) const;
};

enum class QType : std::uint16_t {
    Q3G64_F16S           = 9,
    Q2G64_F16S           = 10,
    Q1G64_F16S           = 11,
    Q4G64_F16S           = 0,
    Q5G64_F16S           = 1,
    Q6G64_F16S           = 2,
    W8G32_F16S           = 3,
    BF16_CTRL            = 4,
    FP32_CTRL            = 5,
    I32_CTRL             = 6,
    NVFP4                = 7,
    FP8_E4M3FN_ROW_BF16S = 8,
    IQ4_XS  = 12,
    IQ3_S   = 13,
    IQ3_XXS = 14,
};

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    GgmlBlocks          = 4,
    GgmlBlocksTiledV    = 5,
};

struct GgmlBlockGeometry {
    std::uint32_t block_weights;
    std::uint32_t block_bytes;
};

inline GgmlBlockGeometry qtype_ggml_block_geometry(QType qtype) {
    switch (qtype) {
    case QType::IQ4_XS:  return {256, 136};
    case QType::IQ3_S:   return {256, 110};
    case QType::IQ3_XXS: return {256, 98};
    default:
        throw std::invalid_argument("ggml block geometry: qtype is not a ggml-block class");
    }
}

inline bool qtype_is_ggml_block(QType qtype) noexcept {
    return qtype == QType::IQ4_XS || qtype == QType::IQ3_S || qtype == QType::IQ3_XXS;
}

struct RowSplitPlaneGeometry {
    std::uint64_t code_bytes_per_group;
    std::uint64_t high_bytes_per_group;
};

inline RowSplitPlaneGeometry qtype_rowsplit_plane_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q2G64_F16S:
        return {16, 0};
    case QType::Q1G64_F16S:
        return {8, 0};
    case QType::Q3G64_F16S:
        return {24, 0};
    case QType::Q4G64_F16S:
        return {32, 0};
    case QType::Q5G64_F16S:
        return {32, 8};
    case QType::Q6G64_F16S:
        return {32, 16};
    case QType::W8G32_F16S:
        return {32, 0};
    default:
        throw std::invalid_argument(
            "row-split plane geometry: qtype is not a row-split grouped class");
    }
}

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4G64_F16S;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
};

}
