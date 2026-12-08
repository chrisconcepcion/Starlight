#include "runtime/tp2/tp2_budget.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
    }
}

std::uint64_t compute_tp2_reserve_bytes(starlight::KvCacheStorage storage, int max_concurrency,
                                        bool mutate_conc1 = false, bool mutate_i8 = false) {
    const bool is_kvarn = starlight::is_kvarn_storage(storage);
    const bool is_i8_kv = storage == starlight::KvCacheStorage::Int8Group64;
    const bool is_i4_kv = storage == starlight::KvCacheStorage::Int4Group64;
    const bool is_bf16_kv = !is_kvarn && !is_i8_kv && !is_i4_kv;

    if (mutate_conc1 && is_bf16_kv && max_concurrency == 1) {
        return starlight::runtime::tp2::Budget::kTp2RuntimeReserveBytes;
    }
    if (mutate_i8 && is_i8_kv && max_concurrency >= 2) {
        return starlight::runtime::tp2::Budget::kTp2RuntimeReserveBytes;
    }

    if (is_bf16_kv && max_concurrency >= 2) {
        return starlight::runtime::tp2::Budget::kTp2RuntimeReserveBytes;
    }
    return 0;
}

struct ItemizedConcurrencyOverhead {
    std::uint64_t kv_bytes = 0;
    std::uint64_t gdn_bytes = 0;
    std::uint64_t staging_bytes = 0;
    [[nodiscard]] std::uint64_t total_bytes() const {
        return kv_bytes + gdn_bytes + staging_bytes;
    }
};

ItemizedConcurrencyOverhead derive_bf16_mtp_overhead(int max_context, int lanes) {
    if (lanes <= 1) {
        return {};
    }
    const std::uint64_t extra_lanes = static_cast<std::uint64_t>(lanes - 1);
    constexpr int k_buf = 3;
    const int cap = max_context + k_buf + 4;
    const std::uint32_t pages_per_lane = 1U + static_cast<std::uint32_t>(cap - 1) / 64U;

    const std::uint64_t kv_bytes = extra_lanes * static_cast<std::uint64_t>(pages_per_lane) * 2228224ULL;

    const std::uint64_t gdn_bytes = extra_lanes * 2ULL * 76972032ULL;

    constexpr int nv_l = 124160;
    constexpr int n_prop_vocab = 20480;
    constexpr int T = 4;
    const std::uint64_t staging_per_lane =
        (5120ULL * T * 2) +
        (5120ULL * T * 2) +
        (nv_l * T * 2) +
        (2ULL * nv_l * T * 2) +
        (n_prop_vocab * 2) +
        (4ULL * 5120 * 2) +
        (6ULL * T * 4) +
        (3ULL * 4) +
        (20ULL * 4);
    const std::uint64_t staging_bytes = extra_lanes * staging_per_lane;

    return {kv_bytes, gdn_bytes, staging_bytes};
}

std::uint64_t physical_allocator_bytes_per_token(starlight::KvCacheStorage storage) {
    constexpr std::uint64_t layers = 17;
    constexpr std::uint64_t kv_heads = 2;
    constexpr std::uint64_t head_dim = 256;

    if (storage == starlight::KvCacheStorage::BFloat16) {
        return layers * 2ULL * head_dim * kv_heads * 2ULL;
    }
    if (storage == starlight::KvCacheStorage::Int8Group64) {
        return layers * 1056ULL;
    }
    if (storage == starlight::KvCacheStorage::Int4Group64) {
        return layers * 544ULL;
    }
    if (storage == starlight::KvCacheStorage::KvarnK4V2) {
        return (layers * 384ULL) + 2448ULL;
    }
    if (storage == starlight::KvCacheStorage::KvarnK5V4) {
        return (layers * 576ULL) + 2448ULL;
    }
    return 34816ULL;
}

}

int main(int argc, char* argv[]) {
    using starlight::runtime::tp2::Budget;
    using starlight::runtime::tp2::DrafterBudgetBackend;
    using starlight::KvCacheStorage;

    bool mutate_conc1 = false;
    bool mutate_i8 = false;
    bool mutate_line_s = false;
    bool mutate_line_m = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mutate-conc1") {
            mutate_conc1 = true;
        } else if (arg == "--mutate-i8") {
            mutate_i8 = true;
        } else if (arg == "--mutate-line-s") {
            mutate_line_s = true;
        } else if (arg == "--mutate-line-m") {
            mutate_line_m = true;
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            return 2;
        }
    }

    constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
    constexpr std::uint64_t usable = 16310ULL * MiB;

    std::cout << "=== Running Cell C1: TP2 Concurrency Budget Model Test ===\n";

    {
        const std::uint64_t bf16_budget = Budget::kv_bytes_for_tier(KvCacheStorage::BFloat16, 0, 0);
        const std::uint64_t bf16_phys = physical_allocator_bytes_per_token(KvCacheStorage::BFloat16);
        check(bf16_budget == bf16_phys, "BF16 budget must match physical allocator (34816 B)");

        const std::uint64_t k4v2_budget = Budget::kv_bytes_for_tier(KvCacheStorage::KvarnK4V2, 0, 0);
        const std::uint64_t k4v2_phys = physical_allocator_bytes_per_token(KvCacheStorage::KvarnK4V2);
        check(k4v2_budget == k4v2_phys, "KVarN k4v2 budget must match physical allocator (8976 B)");

        const std::uint64_t i8_budget = Budget::kv_bytes_for_tier(KvCacheStorage::Int8Group64, 0, 0);
        const std::uint64_t i8_phys = physical_allocator_bytes_per_token(KvCacheStorage::Int8Group64);
        check(i8_budget >= i8_phys, "I8 budget (18496 B) must safely cover physical allocation (17952 B)");

        Budget test_b;
        test_b.kv_bytes_per_token = bf16_budget;
        check(test_b.kv_unit_bytes() == bf16_budget,
              "kv_unit_bytes() must return kv_bytes_per_token without double-count multiplication");
    }

    const std::vector<KvCacheStorage> all_tiers = {
        KvCacheStorage::BFloat16,
        KvCacheStorage::Int8Group64,
        KvCacheStorage::Int4Group64,
        KvCacheStorage::KvarnK4V2,
        KvCacheStorage::KvarnK5V4,
    };

    for (const auto tier : all_tiers) {
        const std::uint64_t reserve = compute_tp2_reserve_bytes(tier, 1, mutate_conc1, mutate_i8);
        check(reserve == 0,
              "conc=1 must pay 0 runtime reserve for tier storage " + std::to_string(static_cast<int>(tier)));
    }

    for (int conc = 2; conc <= 8; ++conc) {
        const std::uint64_t bf16_reserve = compute_tp2_reserve_bytes(KvCacheStorage::BFloat16, conc, mutate_conc1, mutate_i8);
        check(bf16_reserve == Budget::kTp2RuntimeReserveBytes,
              "conc=" + std::to_string(conc) + " for BF16 must pay kTp2RuntimeReserveBytes (1536 MiB)");

        for (const auto tier : all_tiers) {
            if (tier == KvCacheStorage::BFloat16) continue;
            const std::uint64_t non_bf16_reserve = compute_tp2_reserve_bytes(tier, conc, mutate_conc1, mutate_i8);
            check(non_bf16_reserve == 0,
                  "conc=" + std::to_string(conc) + " for non-BF16 tier " +
                  std::to_string(static_cast<int>(tier)) + " must pay 0 reserve (no false refusal)");
        }
    }

    {
        const auto overhead_40k = derive_bf16_mtp_overhead(40000, 2);
        check(overhead_40k.kv_bytes == 1394868224ULL, "40k conc=2 KV overhead must be 626 pages * 2,228,224 B = 1,394,868,224 B (~1,330.25 MiB)");
        check(overhead_40k.gdn_bytes == 153944064ULL, "40k conc=2 GDN overhead must be 146.813 MiB (153,944,064 B)");
        check(overhead_40k.staging_bytes > 2ULL * MiB && overhead_40k.staging_bytes < 5ULL * MiB,
              "40k conc=2 MTP staging overhead ~3 MiB");
        const std::uint64_t total_40k_overhead = overhead_40k.total_bytes();
        check(total_40k_overhead <= Budget::kTp2RuntimeReserveBytes,
              "Total conc=2 overhead at 40k (~1480 MiB) fits within kTp2RuntimeReserveBytes (1536 MiB)");

        const auto overhead_60k = derive_bf16_mtp_overhead(60000, 2);
        check(overhead_60k.kv_bytes == 2090074112ULL, "60k conc=2 KV overhead must be 938 pages * 2,228,224 B = 2,090,074,112 B (~1,993.25 MiB)");
        const std::uint64_t absorbed = (768ULL + 279ULL) * MiB;
        check(overhead_60k.total_bytes() > absorbed,
              "60k conc=2 physical overhead (~2143 MiB) exceeds absorbed capacity (1047 MiB) by >1047 MiB deficit");
    }

    std::cout << "=== Running Cell C2: Corrected Required-MiB Assertions ===\n";

    {
        const std::uint64_t reserve_line_s = compute_tp2_reserve_bytes(KvCacheStorage::BFloat16, 1, mutate_conc1, mutate_i8);
        Budget b_line_s = Budget::build(
            DrafterBudgetBackend::Mtp, 3, 1,
            34ULL * 1024ULL, 1024ULL * MiB,
            16384, 0,
            512);
        b_line_s.tp2_runtime_reserve_bytes = reserve_line_s;

        if (mutate_line_s) {
            b_line_s.arena_padding_bytes += 2000ULL * MiB;
        }

        const std::uint64_t req_line_s = b_line_s.required_bytes(68000, 3);
        const std::uint64_t req_line_s_mib = req_line_s / MiB;

        std::cout << "[Line S] conc=1 ctx=68000 BF16 -> required: " << req_line_s_mib
                  << " MiB / usable: " << (usable / MiB) << " MiB\n";

        check(req_line_s <= usable,
              "Line S (conc=1, 68000) must FIT in usable VRAM (got " + std::to_string(req_line_s_mib) + " MiB)");

        if (req_line_s <= usable) {
            const std::uint64_t slack_line_s = (usable - req_line_s) / MiB;
            check(slack_line_s >= 2240 && slack_line_s <= 2248,
                  "Line S slack post-item-3 must be ~+2243 MiB (was ~+2084 with the retained plane, ~+1928 with a second context-sized plane, ~+905 at headroom 1024) (got +" + std::to_string(slack_line_s) + " MiB)");
        }

        Budget b_line_s_flat = b_line_s;
        b_line_s_flat.tp2_runtime_reserve_bytes = Budget::kTp2RuntimeReserveBytes;
        const std::uint64_t req_line_s_flat_96k = b_line_s_flat.required_bytes(96000, 3);
        check(b_line_s.required_bytes(96000, 3) <= usable,
              "Line S shape @96000 conc=1 must FIT without the reserve");
        check(req_line_s_flat_96k > usable,
              "Line S shape @96000 with flat 1536 MiB reserve must FAIL preflight (>16310 MiB; proves non-vacuous guard)");
    }

    {
        const std::uint64_t reserve_line_m = compute_tp2_reserve_bytes(KvCacheStorage::BFloat16, 2, mutate_conc1, mutate_i8);
        Budget b_line_m = Budget::build(
            DrafterBudgetBackend::Mtp, 3, 2,
            34ULL * 1024ULL, 1024ULL * MiB,
            16384, 0,
            512);
        b_line_m.tp2_runtime_reserve_bytes = reserve_line_m;

        if (mutate_line_m) {
            b_line_m.arena_padding_bytes += 2000ULL * MiB;
        }

        const std::uint64_t req_line_m = b_line_m.required_bytes(40960, 3);
        const std::uint64_t req_line_m_mib = req_line_m / MiB;

        std::cout << "[Line M] conc=2 ctx=40960 BF16 -> required: " << req_line_m_mib
                  << " MiB / usable: " << (usable / MiB) << " MiB\n";

        check(req_line_m <= usable,
              "Line M (conc=2, 40960) must FIT in usable VRAM with reserve charged (got " +
              std::to_string(req_line_m_mib) + " MiB)");

        if (req_line_m <= usable) {
            const std::uint64_t slack_line_m = (usable - req_line_m) / MiB;
            check(slack_line_m >= 1601 && slack_line_m <= 1610,
                  "Line M slack post-item-3 must be ~+1605 MiB (was ~+1446 with the retained plane, ~+1290 with a second context-sized plane, ~+267 at headroom 1024) (got +" + std::to_string(slack_line_m) + " MiB)");
        }
    }

    {
        Budget b_i8_c1 = Budget::build(
            DrafterBudgetBackend::Mtp, 3, 1,
            18496ULL, 1024ULL * MiB,
            16384, 0,
            512);
        b_i8_c1.tp2_runtime_reserve_bytes = compute_tp2_reserve_bytes(KvCacheStorage::Int8Group64, 1);
        const std::uint64_t req_i8_c1 = b_i8_c1.required_bytes(200000, 3) / MiB;
        std::cout << "[INT8 200k conc=1] required: " << req_i8_c1 << " MiB (calibrated 18496 B/t)\n";

        Budget b_i8_c2 = Budget::build(
            DrafterBudgetBackend::Mtp, 3, 2,
            18496ULL, 1024ULL * MiB,
            16384, 0,
            512);
        b_i8_c2.tp2_runtime_reserve_bytes = compute_tp2_reserve_bytes(KvCacheStorage::Int8Group64, 2);
        const std::uint64_t req_i8_c2 = b_i8_c2.required_bytes(200000, 3) / MiB;
        std::cout << "[INT8 200k conc=2] required: " << req_i8_c2 << " MiB (calibrated 18496 B/t, 0 reserve)\n";
    }

    if (failures == 0) {
        std::cout << "tp2_concurrency_budget: all checks passed (clean exit 0)\n";
        return 0;
    }
    std::cerr << "tp2_concurrency_budget: " << failures << " check(s) failed\n";
    return 1;
}
