#pragma once

#include "artifact/gguf_reader.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace starlight::flash_next::plequant {

struct Layout {
    std::string type;
    int row_elems = 160;
    int rows_per_group = 1;
    std::size_t group_bytes = 0;
    int block_elems = 256;
    std::size_t sb_bytes = 0;
    using DeqFn = void (*)(const std::uint8_t* block, float* out);
    DeqFn deq = nullptr;
    bool grouped() const { return rows_per_group > 1; }
};

void deq_tq2_t_block(const std::uint8_t* block, float* out128);
void deq_tqp5_block(const std::uint8_t* block, float* out128);
void deq_tqp6_block(const std::uint8_t* block, float* out128);
void deq_tqp7_block(const std::uint8_t* block, float* out128);

bool layout_for(const std::string& type_name, int row_elems, Layout* out);

void decode_grouped_row(const Layout& L, const std::uint8_t* data, std::uint64_t row, float* out);

inline std::size_t group_begin(const Layout& L, std::uint64_t row) { return static_cast<std::size_t>(row / static_cast<std::uint64_t>(L.rows_per_group)) * L.group_bytes; }

class Table {
public:
    struct Seg {
        std::uint64_t first = 0, nrows = 0;
        const artifact::GgufTensorInfo* t = nullptr;
        Layout layout;
        std::shared_ptr<std::uint8_t[]> pin;
        const std::uint8_t* datap = nullptr;
        std::size_t pin_n = 0;
    };
    static Table open(const artifact::GgufModel& m, int row_elems);
    std::uint64_t rows() const { return nrows_; }
    int row_elems() const { return row_elems_; }
    const std::vector<Seg>& segs() const { return segs_; }
    const Seg& seg_of(std::uint64_t row) const {
        std::size_t i = segs_.size() - 1;
        while (i > 0 && row < segs_[i].first) --i;
        return segs_[i];
    }
    void decode(std::uint64_t row, float* out) const;
    void span(std::uint64_t row, const std::uint8_t** p, std::size_t* n) const;
    const std::uint8_t* iq4nl_row(std::uint64_t row) const;

private:
    std::vector<Seg> segs_;
    std::uint64_t nrows_ = 0;
    int row_elems_ = 160;
};

}
