#include "targets/qwen3_6_27b/impl/config.h"
#include <starlight/targets/qwen3_6/hybrid_topology.h>
#include "ops/dflash2/dflash2_attention.cuh"

#include <cstdio>

namespace {

using namespace starlight::targets::qwen3_6_27b::detail;

static_assert(DFlash2Config::target_feature_layers ==
                  std::array<int, 5>{5, 19, 33, 47, 61},
              "tap set must equal Neroued trunk block ids {5,19,33,47,61}");
static_assert([] constexpr {
    for (const int layer : DFlash2Config::target_feature_layers) {
        if (layer < 0 || layer >= TextConfig::layers) { return false; }
    }
    return true;
}(), "tap layers must be valid 0-indexed target block ids");

static_assert([] constexpr {
    for (std::size_t i = 1; i < DFlash2Config::target_feature_layers.size(); ++i) {
        if (DFlash2Config::target_feature_layers[i] <=
            DFlash2Config::target_feature_layers[i - 1]) {
            return false;
        }
    }
    return true;
}(), "tap layers must be strictly ascending");
static_assert(DFlash2Config::target_feature_layers.back() < TextConfig::layers,
              "tap layers must be inside the 64-layer target");
static_assert(DFlash2Config::target_feature_layers.size() == 5 &&
                  DFlash2Config::block_count == 5,
              "one tap per drafter block (fc fuses 5 x hidden)");

static_assert(DFlash2Config::feature_rows ==
                  DFlash2Config::block_count * DFlash2Config::hidden,
              "feature_rows must equal block_count x hidden (fc fusion)");
static_assert(DFlash2Config::feature_rows == 25600, "artifact feature_rows");

static_assert(DFlash2Config::block_size - 1 == 7,
              "dflash2 draft window is block_size - 1 (n_max semantics)");

static_assert(DFlash2Config::mask_token_id == 248070, "27B mask token id");
static_assert(DFlash2Config::mask_token_id < TextConfig::output_rows,
              "mask token inside the token domain");

static_assert(DFlash2Config::heads_kv == 8, "drafter KV heads are replicated, not TP-sharded");
static_assert(DFlash2Config::block_count * 2 * DFlash2Config::heads_kv *
                      DFlash2Config::head_dim * DFlash2Config::sliding_window * 2 ==
                  41943040,
              "per-lane draft KV == 40 MiB (the (f)/(e) budget line's provenance)");

static_assert(DFlash2Config::selector_rank == 256 && DFlash2Config::selector_top_k == 16,
              "selector geometry from the artifact");

static_assert(DFlash2Config::rms_eps == 1e-6f,
              "rms_eps must equal the artifact's dflash.attention.layer_norm_rms_epsilon");

static_assert(DFlash2Config::rope_rotary_dim == 128, "drafter rotary width (2*sum(sections))");
static_assert(DFlash2Config::rope_rotary_dim == DFlash2Config::head_dim,
              "drafter rope is FULL-HEAD: no untouched tail at artifact geometry");
static_assert(DFlash2Config::rope_rotary_dim != TextConfig::rotary_dim,
              "the drafter's rotary width is NOT the target's — do not share the constant");
static_assert(DFlash2Config::head_dim == 128 && DFlash2Config::rope_freq_base == 1.0e7F &&
                  DFlash2Config::heads_q == 32 && DFlash2Config::heads_kv == 8,
              "drafter geometry stays on rope.cu's fixed DflashText1D path");

static_assert(starlight::ops::dflash2::kDFlash2Window == DFlash2Config::sliding_window,
              "attention window must equal the artifact's sliding_window (2048)");
static_assert(starlight::ops::dflash2::kDFlash2HeadDim == DFlash2Config::head_dim,
              "attention head_dim must equal the artifact's key_length (128)");
static_assert(starlight::ops::dflash2::kDFlash2HeadsQ == DFlash2Config::heads_q &&
                  starlight::ops::dflash2::kDFlash2HeadsKV == DFlash2Config::heads_kv,
              "attention head counts must equal the artifact's 32q/8kv");
static_assert(starlight::ops::dflash2::kDFlash2MaxBlock == DFlash2Config::block_size,
              "the attention's max T is the artifact's block_size (8), not the "
              "verify width — §22.30: the block pass is always 8 columns per lane");
static_assert((starlight::ops::dflash2::kDFlash2Window &
               (starlight::ops::dflash2::kDFlash2Window - 1)) == 0,
              "window must be a power of two for the cyclic slot mask");
static_assert((32 + 2 * 32) * 128 * 2 <= 48 * 1024,
              "attention smem stays under the 48 KiB default (no attribute call)");
static_assert((256 * 16) * 8 + 8 * 8 + 8 <= 48 * 1024,
              "top-k smem (slots + warp partials + round max) stays under 48 KiB");

}

int main() {
    std::printf("dflash2 config + tap contract: all static_asserts hold\n");
    std::printf("  tap layers: GDN capture site (post-mlp_tail), %d layers\n",
                static_cast<int>(DFlash2Config::target_feature_layers.size()));
    std::printf("  feature_rows=%d block=%d window=%d mask=%d draft_kv_per_lane=40MiB\n",
                DFlash2Config::feature_rows, DFlash2Config::block_size,
                DFlash2Config::block_size - 1, DFlash2Config::mask_token_id);
    return 0;
}
