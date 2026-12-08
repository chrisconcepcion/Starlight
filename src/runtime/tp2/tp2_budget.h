#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "starlight/types.h"

namespace starlight::runtime::tp2 {

enum class DrafterBudgetBackend { None, Mtp, DFlash2 };

struct Budget {
    std::uint64_t static_weights_bytes = 9059ULL * 1024 * 1024;
    static constexpr std::uint64_t kDecoderFixedBaseBytes      = 512ULL * 1024 * 1024;
    static constexpr std::uint64_t kGdnPrefixCkptChargeBytes   = 80ULL * 1024 * 1024;
    std::uint64_t decoder_fixed_bytes  = kDecoderFixedBaseBytes + kGdnPrefixCkptChargeBytes;
    std::uint64_t workspace_bytes      = 2ULL * 1024 * 1024 * 1024;
    std::uint64_t staging_bytes        = 200ULL * 1024 * 1024;
    std::uint64_t arena_padding_bytes  = 160ULL * 1024 * 1024;
    std::uint64_t kv_bytes_per_token   = 18496;
    std::uint64_t kv_bytes_per_token_check = 0;
    std::uint64_t prefix_cache_capacity = starlight::kPrefixCacheCapacityUnclamped;

    static constexpr std::uint64_t kTp2RuntimeReserveBytes = 1536ULL * 1024 * 1024;
    std::uint64_t tp2_runtime_reserve_bytes = 0;

    static constexpr std::uint64_t kHiddenStateBytesPerToken = 5120ULL * 2;
    std::uint64_t prefill_chunk = 0;
    [[nodiscard]] std::uint64_t fixed_bytes() const {
        return static_weights_bytes + decoder_fixed_bytes + workspace_bytes +
               staging_bytes + arena_padding_bytes + tp2_runtime_reserve_bytes;
    }
    [[nodiscard]] std::uint64_t hidden_state_bytes(std::uint64_t max_context) const {
        return std::min(max_context, prefill_chunk) * kHiddenStateBytesPerToken;
    }

    struct FeatureCharge {
        const char* name;
        std::uint64_t bytes;
    };
    static constexpr std::size_t kFeatureChargeCount = 7;
    [[nodiscard]] std::uint64_t drafter_charge_bytes() const {
        const std::uint64_t named =
            kDecoderFixedBaseBytes + (gdn_ckpt_charged ? kGdnPrefixCkptChargeBytes : 0ULL);
        return decoder_fixed_bytes > named ? decoder_fixed_bytes - named : 0ULL;
    }
    [[nodiscard]] std::array<FeatureCharge, kFeatureChargeCount> feature_charges() const {
        return {{
            {"decoder_state_base", kDecoderFixedBaseBytes},
            {"gdn_prefix_ckpt", gdn_ckpt_charged ? kGdnPrefixCkptChargeBytes : 0ULL},
            {"drafter", drafter_charge_bytes()},
            {"workspace", workspace_bytes},
            {"staging", staging_bytes},
            {"arena_padding", arena_padding_bytes},
            {"tp2_runtime_reserve", tp2_runtime_reserve_bytes},
        }};
    }
    [[nodiscard]] std::uint64_t displaced_tokens(std::uint64_t feature_bytes) const {
        return feature_bytes / std::max<std::uint64_t>(kv_bytes_per_token, 1);
    }
    [[nodiscard]] std::uint64_t kv_unit_bytes() const {
        return kv_bytes_per_token;
    }
    [[nodiscard]] std::uint64_t bytes_per_token() const {
        return kv_unit_bytes();
    }
    [[nodiscard]] static bool kvarn_k4v4_fp8_on() {
        static const bool on = [] {
            const char* e = std::getenv("STARLIGHT_KVARN_K4V4_FP8");
            return e != nullptr && e[0] == '1';
        }();
        return on;
    }
    [[nodiscard]] static std::uint64_t kvarn_kv_bytes_per_token(int k_bits, int v_bits) {
        const std::uint64_t scale_table =
            (k_bits == 4 && v_bits == 4 && kvarn_k4v4_fp8_on()) ? 1944ULL : 4608ULL;
        const std::uint64_t page_bytes =
            static_cast<std::uint64_t>(256 * 64) * static_cast<std::uint64_t>(k_bits + v_bits) / 8 +
            scale_table;
        return 18496ULL * page_bytes / 34816ULL;
    }

    [[nodiscard]] static std::uint64_t dflash2_drafter_bytes(
        std::uint64_t lanes, std::uint64_t measured_weights_bytes) {
        if (measured_weights_bytes == 0) {
            throw std::logic_error(
                "TP2 budget: DFlash2 proposal requires MEASURED sidecar backing bytes "
                "(ACT-255 measure-then-subtract); 0 means the measurement inlet was "
                "skipped — the retired 1134 MiB class estimate must not be restored.");
        }
        const std::uint64_t l = lanes == 0 ? 1 : lanes;
        return measured_weights_bytes + l * (40ULL * 1024 * 1024 + 5ULL * 1024 * 1024);
    }

    [[nodiscard]] static Budget build(DrafterBudgetBackend backend,
                                      std::uint64_t mtp_k, std::uint64_t lanes,
                                      std::uint64_t kv_bytes_per_token,
                                      std::uint64_t workspace_bytes,
                                      std::uint64_t prefix_cache_capacity,
                                      std::uint64_t measured_drafter_weights_bytes = 0,
                                      std::uint64_t prefill_chunk = 0,
                                      bool prefix_cache_resident = true) {
        Budget b;
        b.kv_bytes_per_token = kv_bytes_per_token;
        b.kv_bytes_per_token_check = kv_bytes_per_token;
        b.workspace_bytes = workspace_bytes;
        b.prefix_cache_capacity = prefix_cache_capacity;
        b.prefill_chunk = prefill_chunk;
        b.set_prefix_cache_resident(prefix_cache_resident);
        b.decoder_fixed_bytes += drafter_fixed_bytes(backend, mtp_k, lanes,
                                                     measured_drafter_weights_bytes);
        return b;
    }

    [[nodiscard]] static constexpr bool is_prefix_cache_resident(
        bool engine_prefix_cache, std::uint64_t prefix_cache_capacity) {
        return engine_prefix_cache && prefix_cache_capacity > 0;
    }
    void set_prefix_cache_resident(bool resident) {
        if (resident == gdn_ckpt_charged) { return; }
        gdn_ckpt_charged = resident;
        if (resident) {
            decoder_fixed_bytes += kGdnPrefixCkptChargeBytes;
        } else {
            decoder_fixed_bytes -= std::min(decoder_fixed_bytes, kGdnPrefixCkptChargeBytes);
        }
    }
    bool gdn_ckpt_charged = true;

    [[nodiscard]] static std::uint64_t drafter_fixed_bytes(
        DrafterBudgetBackend backend, std::uint64_t mtp_k,
        std::uint64_t lanes, std::uint64_t measured_drafter_weights_bytes = 0) {
        switch (backend) {
        case DrafterBudgetBackend::Mtp:
            return mtp_k > 0 ? 768ULL * 1024 * 1024 : 0;
        case DrafterBudgetBackend::DFlash2:
            return dflash2_drafter_bytes(lanes, measured_drafter_weights_bytes);
        case DrafterBudgetBackend::None:
            return 0;
        }
        return 0;
    }

    void verify_no_divergence() const {
        if (kv_bytes_per_token_check != 0 &&
            kv_bytes_per_token != kv_bytes_per_token_check) {
            throw std::logic_error(
                "TP2 budget divergence: preflight kv_bytes_per_token " +
                std::to_string(kv_bytes_per_token) + " != probe figure " +
                std::to_string(kv_bytes_per_token_check) + "");
        }
    }

    [[nodiscard]] static std::uint64_t kv_bytes_for_tier(
        KvCacheStorage storage, int cache_k_bits, int cache_v_bits) {
        if (const auto widths = starlight::kvarn_tier_widths(storage)) {
            const int kb = cache_k_bits > 0 ? cache_k_bits : widths->k_bits;
            const int vb = cache_v_bits > 0 ? cache_v_bits : widths->v_bits;
            return kvarn_kv_bytes_per_token(kb, vb);
        }
        if (storage == KvCacheStorage::Int8Group64) { return 18496ULL; }
        if (storage == KvCacheStorage::Int4Group64) { return int4_kv_bytes_per_token(); }
        if (storage == KvCacheStorage::Nvfp4Group16) { return nvfp4_kv_bytes_per_token(); }
        return 34ULL * 1024ULL;
    }

    static void validate_cache_type_widths(KvCacheStorage storage,
                                           int cache_k_bits, int cache_v_bits) {
        const auto w = kvarn_tier_widths(storage);
        if (!w) { return; }
        if (cache_k_bits > 0 && cache_k_bits != w->k_bits) {
            throw std::invalid_argument(
                "kvarn k" + std::to_string(cache_k_bits) +
                " does not match this tier's k width (serves k" + std::to_string(w->k_bits) +
                "); the decode path is width-specific");
        }
        if (cache_v_bits > 0 && cache_v_bits != w->v_bits) {
            throw std::invalid_argument(
                "kvarn v" + std::to_string(cache_v_bits) +
                " does not match this tier's v width (serves v" + std::to_string(w->v_bits) +
                "); the decode path is width-specific");
        }
    }

    [[nodiscard]] static std::uint64_t int4_kv_bytes_per_token() {
        return 34ULL * (256ULL + 32ULL);
    }

    [[nodiscard]] static std::uint64_t nvfp4_kv_bytes_per_token() {
        return 34ULL * (256ULL + 32ULL);
    }

    std::uint64_t kv_lanes         = 1;
    std::uint64_t lane_state_bytes = 0;
    [[nodiscard]] std::uint64_t lanes_or_one() const { return kv_lanes == 0 ? 1ULL : kv_lanes; }

    std::uint64_t decoder_excess_bytes = 0;

    std::uint64_t lane_boot_fixed_bytes = 0;
    std::uint64_t park_bytes_per_token  = 0;

    [[nodiscard]] std::uint64_t required_bytes(std::uint64_t max_context, int mtp_k) const {
        return fixed_bytes() + lane_state_bytes + decoder_excess_bytes + lane_boot_fixed_bytes +
               hidden_state_bytes(max_context) +
               lanes_or_one() * (max_context + static_cast<std::uint64_t>(mtp_k) + 4) *
                   (kv_unit_bytes() + park_bytes_per_token);
    }
    [[nodiscard]] std::uint64_t max_context_fitting(std::uint64_t usable_bytes, int mtp_k) const {
        const std::uint64_t kv_unit = (kv_unit_bytes() + park_bytes_per_token) * lanes_or_one();
        const std::uint64_t fixed_total =
            fixed_bytes() + lane_state_bytes + decoder_excess_bytes + lane_boot_fixed_bytes +
            (static_cast<std::uint64_t>(mtp_k) + 4) * kv_unit;
        if (usable_bytes <= fixed_total) { return 0; }
        const auto fits = [&](std::uint64_t c) {
            return required_bytes(c, mtp_k) <= usable_bytes;
        };
        std::uint64_t lo = 0;
        std::uint64_t hi = (usable_bytes - fixed_total) / std::max<std::uint64_t>(kv_unit, 1) + 1;
        while (lo + 1 < hi) {
            const std::uint64_t mid = lo + (hi - lo) / 2;
            if (fits(mid)) { lo = mid; } else { hi = mid; }
        }
        return lo;
    }
};

}
