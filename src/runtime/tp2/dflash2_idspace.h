#pragma once

namespace starlight::runtime::tp2 {

inline constexpr int kDFlash2PrunedVocabRows = 141312;

inline constexpr int kDFlash2PrunedMaskTokenId = 141141;

[[nodiscard]] constexpr int dflash2_effective_mask_id(int vocab_rows, int original_mask_token_id) noexcept {
    return (vocab_rows > 0 && vocab_rows <= kDFlash2PrunedVocabRows) ? kDFlash2PrunedMaskTokenId
                                                                      : original_mask_token_id;
}

}
