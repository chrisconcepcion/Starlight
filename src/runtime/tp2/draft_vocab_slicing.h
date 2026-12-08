#pragma once

#include "artifact/reader.h"
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline constexpr bool draft_slicing_applicable(artifact::NumericFormat output_head_format) noexcept {
    return output_head_format == artifact::NumericFormat::W8G32_F16S;
}

inline bool enforce_draft_slicing_fallback(artifact::NumericFormat output_head_format,
                                          std::vector<int>& draft_vocab_ids) noexcept {
    if (!draft_slicing_applicable(output_head_format)) {
        draft_vocab_ids.clear();
        return false;
    }
    return !draft_vocab_ids.empty();
}

}
