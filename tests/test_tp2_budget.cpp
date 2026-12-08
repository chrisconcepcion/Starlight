#include "starlight/types.h"
#include "runtime/tp2/tp2_budget.h"

#include <cstdint>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
        return;
    }
    std::cout << "  ok: " << msg << '\n';
}

}

int main() {
    using starlight::runtime::tp2::Budget;
    constexpr std::uint64_t MiB = 1024 * 1024;
    constexpr std::uint64_t usable = 16310 * MiB;

    Budget i8;

    check(Budget::kv_bytes_for_tier(starlight::KvCacheStorage::BFloat16, 0, 0) == 34816ULL,
          "LITH: BF16 per-token must stay 34816 (measured per-rank; no phantom tax)");
    check(Budget::kv_bytes_for_tier(starlight::KvCacheStorage::Int8Group64, 0, 0) == 18496ULL,
          "LITH: I8 per-token must stay 18496 (measured per-rank; no phantom tax)");
    check(i8.kv_unit_bytes() == i8.kv_bytes_per_token,
          "LITH: kv_unit_bytes() must equal kv_bytes_per_token (no hidden multiplier)");
    {
        Budget bf16lith;
        bf16lith.kv_bytes_per_token = 34 * 1024;
        check(bf16lith.kv_unit_bytes() == 34816ULL,
              "LITH: BF16 kv_unit_bytes() must be exactly 34816 (no hidden multiplier)");
    }

    const std::uint64_t req80 = i8.required_bytes(80000, 3);
    check(req80 < usable, "I8 80k must fit (model says " + std::to_string(req80 / MiB) + " MiB)");

    Budget i8_uncapped;
    i8_uncapped.prefix_cache_capacity = 200000;
    check(i8_uncapped.required_bytes(250000, 3) > usable, "I8 uncapped 250k must not fit");
    check(i8_uncapped.required_bytes(260000, 3) > usable, "I8 uncapped 260k must not fit");
    check(i8_uncapped.required_bytes(240000, 3) <= usable,
          "I8 uncapped 240k now FITS (it was refused from 160k on while cached_ph was context-keyed)");
    for (const std::uint64_t cap : {0ULL, 1ULL, 16384ULL, 200000ULL, 100000000ULL}) {
        Budget bcap;
        bcap.prefix_cache_capacity = cap;
        for (const std::uint64_t c : {1ULL, 100ULL, 512ULL, 16384ULL, 80000ULL, 240000ULL}) {
            check(bcap.required_bytes(c, 3) == i8.required_bytes(c, 3),
                  "prefix_cache_capacity sizes NO buffer: required_bytes(" + std::to_string(c) +
                      ") independent of cap " + std::to_string(cap));
        }
    }

    Budget bf16_uncapped;
    bf16_uncapped.prefix_cache_capacity = 200000;
    bf16_uncapped.kv_bytes_per_token = 34 * 1024;
    check(bf16_uncapped.bytes_per_token() > i8_uncapped.bytes_per_token() * 1.3, "BF16 per-token must be >1.3x I8");
    check(bf16_uncapped.required_bytes(130000, 3) > usable, "BF16 130k uncapped must not fit");
    check(bf16_uncapped.required_bytes(120000, 3) <= usable,
          "BF16 120k uncapped now FITS (item 3: the cap sizes nothing; it was refused at 100k after item 2)");

    const std::uint64_t fitting = i8.max_context_fitting(usable, 3);
    check(fitting > 235000 && fitting < 245000,
          "auto I8 with 16k prefix cap resolves ~241k post-item-3 (got " + std::to_string(fitting) + ")");
    check(i8.required_bytes(fitting, 3) <= usable, "fitting must fit");
    check(i8.required_bytes(fitting + 1, 3) > usable, "fitting + 1 must not fit");

    const std::uint64_t fitting_uncapped = i8_uncapped.max_context_fitting(usable, 3);
    check(fitting_uncapped == fitting,
          "auto I8 uncapped resolves exactly the capped capacity post-item-3 (got " +
              std::to_string(fitting_uncapped) + " vs " + std::to_string(fitting) + ")");
    check(i8_uncapped.required_bytes(fitting_uncapped, 3) <= usable, "fitting uncapped must fit");
    check(i8_uncapped.required_bytes(fitting_uncapped + 1, 3) > usable, "fitting uncapped + 1 must not fit");

    Budget kvarn;
    kvarn.kv_bytes_per_token = 8000;
    const std::uint64_t req200_kvarn = kvarn.required_bytes(200000, 3);
    check(req200_kvarn < usable, "KVarN 200k must fit (model says " + std::to_string(req200_kvarn / MiB) + " MiB)");
    const std::uint64_t fitting_kvarn = kvarn.max_context_fitting(usable, 3);
    check(fitting_kvarn > 250000, "auto KVarN with 16k prefix cap should resolve >250k (got " + std::to_string(fitting_kvarn) + ")");

    check(i8.max_context_fitting(i8.fixed_bytes(), 3) == 0, "no slack -> 0");
    check(i8.max_context_fitting(i8.fixed_bytes() - 1, 3) == 0, "one byte under fixed -> 0");
    {
        const std::uint64_t measured_live_free = 8500ULL * MiB;
        Budget auto_cell = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::None, 0, 2,
                                         34ULL * 1024ULL, 96ULL * MiB, 16384);
        auto_cell.static_weights_bytes = 7447410688ULL;
        const std::uint64_t fixed_new = auto_cell.fixed_bytes();
        const std::uint64_t fixed_old_era = fixed_new + 1024ULL * MiB;
        check(fixed_old_era > measured_live_free,
              "the OLD constant stack REFUSES this near-capacity seat (witness the death: " +
              std::to_string(fixed_old_era / MiB) + " > " + std::to_string(measured_live_free / MiB) + ")");
        check(fixed_new <= measured_live_free,
              "the live-composed stack FITS it (" + std::to_string(fixed_new / MiB) + " MiB)");
        const std::uint64_t fitting_cell = auto_cell.max_context_fitting(measured_live_free, 0);
        check(fitting_cell > 0,
              "near-capacity cell LAUNCHES (proposes " + std::to_string(fitting_cell) + " tokens), never refuses");
        check(auto_cell.required_bytes(fitting_cell, 0) <= measured_live_free,
              "near-capacity proposal respects the live read round-trip");
        check(auto_cell.required_bytes(fitting_cell + 1, 0) > measured_live_free,
              "near-capacity boundary is tight (one more token crosses the live gate)");
    }
    check(i8.max_context_fitting(i8.fixed_bytes() - 1, 3) == 0, "one byte under fixed -> 0");
    {
        Budget probe = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::None, 0, 1,
                                     18496ULL, 1024ULL * MiB, 16384);
        check(probe.fixed_bytes() ==
                  probe.static_weights_bytes + probe.decoder_fixed_bytes + probe.workspace_bytes +
                  probe.staging_bytes + probe.arena_padding_bytes + probe.tp2_runtime_reserve_bytes,
              "fixed_bytes == named itemized sum (no unnamed constant term)");
    }
    check(i8.max_context_fitting(0, 3) == 0, "zero usable -> 0");

    check(Budget::kHiddenStateBytesPerToken == 10240, "hidden-state column = ONE {5120} BF16 plane");

    {
        Budget hb;
        hb.prefill_chunk = 512;
        const std::uint64_t col = Budget::kHiddenStateBytesPerToken;
        check(hb.hidden_state_bytes(80000) == 512ULL * col,
              "hidden_state = the chunk plane ONLY, exactly the backend's one allocation (5 MiB)");
        check(hb.hidden_state_bytes(80000) == 5ULL * MiB,
              "defaults: chunk plane 5 MiB total (was 165 MiB after item 2, 320 MiB before)");
        check(hb.hidden_state_bytes(20000) == hb.hidden_state_bytes(900000),
              "no hidden-state term grows with context past the chunk clamp");
        for (const std::uint64_t cap : {0ULL, 16384ULL, 100000000ULL}) {
            Budget hbc = hb;
            hbc.prefix_cache_capacity = cap;
            check(hbc.hidden_state_bytes(80000) == hb.hidden_state_bytes(80000) &&
                      hbc.hidden_state_bytes(100) == hb.hidden_state_bytes(100),
                  "hidden_state_bytes independent of prefix_cache_capacity (cap " + std::to_string(cap) + ")");
        }
        Budget hb2 = hb;
        hb2.prefill_chunk = 1024;
        check(hb2.hidden_state_bytes(80000) - hb.hidden_state_bytes(80000) == 512ULL * col,
              "doubling the chunk adds exactly 512 columns, independent of context");
        check(hb2.hidden_state_bytes(900000) - hb.hidden_state_bytes(900000) == 512ULL * col,
              "...and the same 512 columns at 900k context (cost does not follow context)");
        check(hb.hidden_state_bytes(100) == 100ULL * col, "tiny context: the chunk plane clamps to context");
        const std::uint64_t kv_u  = hb.kv_unit_bytes();
        const std::uint64_t fit_h = hb.max_context_fitting(usable, 3);
        check(fit_h > 0 && hb.required_bytes(fit_h, 3) <= usable && hb.required_bytes(fit_h + 1, 3) > usable,
              "chunk-plane model: required(fit) <= usable < required(fit+1)");
        const std::uint64_t fixed_total = hb.fixed_bytes() + (3 + 4) * kv_u;
        const std::uint64_t seat100 = fixed_total + 100ULL * (col + kv_u);
        check(hb.max_context_fitting(seat100, 3) == 100,
              "tiny-slack seat resolves exactly (the chunk plane is still context-sized at 100)");
        check(hb.max_context_fitting(seat100 - 1, 3) == 99, "one byte under the tiny seat -> 99");
    }
    {
        using BB = starlight::runtime::tp2::DrafterBudgetBackend;
        check(Budget::kDecoderFixedBaseBytes + Budget::kGdnPrefixCkptChargeBytes == 592ULL * MiB,
              "item 4: base 512 + ckpt 80 == the calibrated 592 MiB (resident default byte-identical)");
        check(Budget{}.decoder_fixed_bytes == 592ULL * MiB,
              "item 4: a directly constructed Budget keeps the calibrated 592 MiB");
        check(Budget::is_prefix_cache_resident(true, 16384), "resident: switch on, default backstop");
        check(Budget::is_prefix_cache_resident(true, 1), "resident: any non-zero backstop keeps it");
        check(Budget::is_prefix_cache_resident(true, 100000000ULL), "resident: a huge backstop is still just a backstop");
        check(!Budget::is_prefix_cache_resident(false, 16384),
              "NOT resident: --no-prefix-cache / --no-prefix-reuse (engine switch off)");
        check(!Budget::is_prefix_cache_resident(true, 0), "NOT resident: --prefix-cache-capacity 0 is the off-switch");
        check(!Budget::is_prefix_cache_resident(false, 0), "NOT resident: both off");
        for (const std::uint64_t lanes : {1ULL, 2ULL, 8ULL}) {
            const Budget on  = Budget::build(BB::Mtp, 3, lanes, 18496ULL, 1024ULL * MiB, 16384, 0, 512, true);
            const Budget off = Budget::build(BB::Mtp, 3, lanes, 18496ULL, 1024ULL * MiB, 16384, 0, 512, false);
            check(on.decoder_fixed_bytes - off.decoder_fixed_bytes == Budget::kGdnPrefixCkptChargeBytes,
                  "item 4: not-resident drops EXACTLY the checkpoint term (lanes " + std::to_string(lanes) + ")");
            check(on.fixed_bytes() - off.fixed_bytes() == Budget::kGdnPrefixCkptChargeBytes,
                  "item 4: fixed_bytes moves by exactly the checkpoint term");
            check(on.max_context_fitting(usable, 3) <= off.max_context_fitting(usable, 3),
                  "item 4: dropping the charge NEVER lowers the proposed capacity (bar: KV capacity never decreases)");
            check(off.max_context_fitting(usable, 3) > on.max_context_fitting(usable, 3),
                  "item 4: ...and it raises it (the freed bytes buy KV)");
        }
        const Budget dflash_on  = Budget::build(BB::DFlash2, 5, 2, 8976ULL, 1024ULL * MiB, 16384, 1950ULL * MiB, 512, true);
        const Budget dflash_off = Budget::build(BB::DFlash2, 5, 2, 8976ULL, 1024ULL * MiB, 16384, 1950ULL * MiB, 512, false);
        check(dflash_on.decoder_fixed_bytes - dflash_off.decoder_fixed_bytes == Budget::kGdnPrefixCkptChargeBytes,
              "item 4: DFlash2 drafter charge is untouched by residency");
        Budget t;
        t.set_prefix_cache_resident(false);
        t.set_prefix_cache_resident(false);
        check(t.decoder_fixed_bytes == Budget::kDecoderFixedBaseBytes, "item 4: set(false) twice drops the term once");
        t.set_prefix_cache_resident(true);
        t.set_prefix_cache_resident(true);
        check(t.decoder_fixed_bytes == 592ULL * MiB, "item 4: set(true) twice restores the term once");
        const Budget c1 = Budget::build(BB::None, 0, 1, 18496ULL, 1024ULL * MiB, 1, 0, 512, true);
        const Budget c2 = Budget::build(BB::None, 0, 1, 18496ULL, 1024ULL * MiB, 100000000ULL, 0, 512, true);
        check(c1.fixed_bytes() == c2.fixed_bytes() && c1.required_bytes(50000, 3) == c2.required_bytes(50000, 3),
              "item 4: any non-zero prefix_cache_capacity charges the same bytes");
        const Budget cu = Budget::build(BB::None, 0, 1, 18496ULL, 1024ULL * MiB,
                                        starlight::kPrefixCacheCapacityUnclamped, 0, 512, true);
        check(cu.fixed_bytes() == c2.fixed_bytes() && cu.required_bytes(200000, 3) == c2.required_bytes(200000, 3),
              "item 7: the unclamped default backstop charges the same bytes as any capacity");
        check(Budget::is_prefix_cache_resident(true, starlight::kPrefixCacheCapacityUnclamped),
              "item 7: default (unclamped) backstop is RESIDENT — prefix cache default ON");
        check(Budget{}.prefix_cache_capacity == starlight::kPrefixCacheCapacityUnclamped,
              "item 7: a directly constructed Budget carries the unclamped default");
    }
    {
        using BB = starlight::runtime::tp2::DrafterBudgetBackend;
        const auto sum_rows = [](const Budget& b) {
            std::uint64_t s = 0;
            for (const auto& fc : b.feature_charges()) { s += fc.bytes; }
            return s;
        };
        for (const std::uint64_t lanes : {1ULL, 2ULL, 8ULL}) {
            for (const bool resident : {true, false}) {
                const Budget b = Budget::build(BB::Mtp, 3, lanes, 8976ULL, 1024ULL * MiB, 16384, 0, 512, resident);
                check(sum_rows(b) + b.static_weights_bytes == b.fixed_bytes(),
                      "item 8: feature rows + weights == fixed_bytes (MTP, lanes " + std::to_string(lanes) +
                          (resident ? ", resident" : ", not resident") + ")");
            }
        }
        const Budget d = Budget::build(BB::DFlash2, 5, 2, 8976ULL, 1024ULL * MiB, 16384, 1950ULL * MiB, 512, true);
        check(sum_rows(d) + d.static_weights_bytes == d.fixed_bytes(), "item 8: rows sum to fixed_bytes (DFlash2)");
        const Budget n = Budget::build(BB::None, 0, 1, 8976ULL, 1024ULL * MiB, 16384, 0, 512, true);
        check(n.drafter_charge_bytes() == 0 && sum_rows(n) + n.static_weights_bytes == n.fixed_bytes(),
              "item 8: no drafter -> a zero drafter row, rows still sum");
        Budget r;
        r.tp2_runtime_reserve_bytes = Budget::kTp2RuntimeReserveBytes;
        check(sum_rows(r) + r.static_weights_bytes == r.fixed_bytes(), "item 8: the runtime-reserve row participates");
        for (const std::uint64_t kv : {8976ULL, 9737ULL, 18496ULL, 34816ULL}) {
            Budget on  = Budget::build(BB::Mtp, 3, 1, kv, 1024ULL * MiB, 16384, 0, 512, true);
            Budget off = Budget::build(BB::Mtp, 3, 1, kv, 1024ULL * MiB, 16384, 0, 512, false);
            const std::uint64_t usable_p = 15738ULL * MiB;
            const std::uint64_t gained = off.max_context_fitting(usable_p, 3) - on.max_context_fitting(usable_p, 3);
            const std::uint64_t expect = Budget::kGdnPrefixCkptChargeBytes / kv;
            check(gained + 1 >= expect && gained <= expect + 1,
                  "item 8: switching the checkpoint feature off buys exactly its displaced tokens (kv " +
                      std::to_string(kv) + " B/tok: gained " + std::to_string(gained) + " vs " +
                      std::to_string(expect) + ")");
            check(on.displaced_tokens(Budget::kGdnPrefixCkptChargeBytes) == expect,
                  "item 8: displaced_tokens == bytes / per-token KV");
        }
        Budget a = Budget::build(BB::Mtp, 3, 1, 8976ULL, 1024ULL * MiB, 16384, 0, 512, true);
        Budget b2 = Budget::build(BB::Mtp, 3, 1, 8976ULL, 1024ULL * MiB, 16384, 0, 512, false);
        bool only_ckpt = true;
        const auto ra = a.feature_charges();
        const auto rb = b2.feature_charges();
        for (std::size_t i = 0; i < ra.size(); ++i) {
            const bool is_ckpt = std::string(ra[i].name) == "gdn_prefix_ckpt";
            only_ckpt = only_ckpt && ((ra[i].bytes != rb[i].bytes) == is_ckpt);
        }
        check(only_ckpt, "item 8: residency toggles ONLY the gdn_prefix_ckpt row");
    }
    check(i8.bytes_per_token() == i8.kv_bytes_per_token,
          "bytes/token == text KV: no hidden-state column is per-context-token any more");
    check(i8.required_bytes(100001, 3) - i8.required_bytes(100000, 3) == i8.kv_unit_bytes(),
          "marginal context token costs exactly the KV unit (no hidden/plane/reserve term grows with context)");
    check(i8.required_bytes(80000, 3) > i8.required_bytes(70000, 3), "monotonic in max_context");
    check(i8.required_bytes(80000, 3) > i8.required_bytes(80000, 0), "monotonic in mtp_k");

    {
        Budget kvb;
        const std::uint64_t legacy = 18496ULL * 16896ULL / 34816ULL;
        for (int kb = 2; kb <= 8; ++kb) {
            for (int vb = 2; vb <= 8; ++vb) {
                const std::uint64_t bpt = Budget::kvarn_kv_bytes_per_token(kb, vb);
                if (kb == 4 && vb == 2) {
                    check(bpt == legacy, "kvarn_kv_bytes_per_token(4,2) matches legacy 8,972");
                }
                const std::uint64_t scale_table =
                    (kb == 4 && vb == 4 && Budget::kvarn_k4v4_fp8_on()) ? 1944ULL : 4608ULL;
                const std::uint64_t page_bytes =
                    static_cast<std::uint64_t>(256 * 64) * static_cast<uint64_t>(kb + vb) / 8 +
                    scale_table;
                check(bpt == 18496ULL * page_bytes / 34816ULL,
                      "kvarn bytes/token exact at k" + std::to_string(kb) + "/v" +
                          std::to_string(vb));
                if (kb < 8) {
                    if (!(Budget::kvarn_k4v4_fp8_on() && kb + 1 == 4 && vb == 4)) {
                        check(Budget::kvarn_kv_bytes_per_token(kb + 1, vb) >= bpt,
                              "bytes/token monotone in K bits");
                    }
                }
                if (vb < 8) {
                    if (!(Budget::kvarn_k4v4_fp8_on() && kb == 4 && vb + 1 == 4)) {
                        check(Budget::kvarn_kv_bytes_per_token(kb, vb + 1) >= bpt,
                              "bytes/token monotone in V bits");
                    }
                }
            }
        }
    }

    {
        using BB = starlight::runtime::tp2::DrafterBudgetBackend;
        constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
        constexpr std::uint64_t kW = 2044951296ULL;
        check(Budget::drafter_fixed_bytes(BB::Mtp, 3, 1) == 768 * MiB,
              "MTP with mtp_k>0 is charged the calibrated 768 MiB bisect");
        check(Budget::drafter_fixed_bytes(BB::Mtp, 0, 1) == 0,
              "MTP with mtp_k=0 is not charged");
        check(Budget::drafter_fixed_bytes(BB::DFlash2, 7, 1, kW) ==
                  Budget::dflash2_drafter_bytes(1, kW),
              "DFlash2 with mtp_k>0 is charged the DRAFTER figure, not MTP's 768");
        check(Budget::drafter_fixed_bytes(BB::DFlash2, 7, 1, kW) != 768 * MiB,
              "DFlash2 is NOT charged MTP's 768 MiB");
        check(Budget::drafter_fixed_bytes(BB::None, 3, 1) == 0,
              "no backend, no drafter charge");
        check(Budget::drafter_fixed_bytes(BB::DFlash2, 0, 1, kW) ==
                  Budget::dflash2_drafter_bytes(1, kW),
              "DFlash2 charge does not depend on mtp_k (decoupled from capacity)");
        check(Budget::drafter_fixed_bytes(BB::Mtp, 3, 1, kW) == 768 * MiB &&
                  Budget::drafter_fixed_bytes(BB::None, 3, 1, kW) == 0,
              "measured weights pass into MTP/None changes nothing (arms ignore the inlet)");
        check(Budget::dflash2_drafter_bytes(1, kW) == kW + (40 + 5) * MiB,
              "lanes=1: MEASURED weights + 40 KV + 5 staging");
        check(Budget::dflash2_drafter_bytes(8, kW) == kW + 8 * 45 * MiB,
              "lanes=8: measured weights once + 8 x (40 KV + 5 staging)");
        check(Budget::dflash2_drafter_bytes(0, kW) == Budget::dflash2_drafter_bytes(1, kW),
              "lanes=0 clamps to 1");
        check(Budget::drafter_fixed_bytes(BB::DFlash2, 7, 8, kW) ==
                  kW + 8 * 45 * MiB,
              "DFlash2 @8 lanes charged the lane-scaled figure on MEASURED weights");
        try {
            Budget::dflash2_drafter_bytes(2, 0);
            check(false, "dflash2_drafter_bytes(lanes, 0) THROWS (estimate re-entry blocked)");
        } catch (const std::logic_error&) {
            check(true, "dflash2_drafter_bytes(lanes, 0) THROWS (estimate re-entry blocked)");
        }
        try {
            Budget::drafter_fixed_bytes(BB::DFlash2, 5, 2, 0);
            check(false, "drafter_fixed_bytes(DFlash2, ..., 0) THROWS via the seam too");
        } catch (const std::logic_error&) {
            check(true, "drafter_fixed_bytes(DFlash2, ..., 0) THROWS via the seam too");
        }
        {
            const std::uint64_t free_measured = 15708ULL * MiB;
            auto build249 = [&](std::uint64_t weights) {
                Budget b = Budget::build(BB::DFlash2, 5, 2, 8976, 1024ULL * MiB, 16384,
                                         weights);
                b.static_weights_bytes = 8818ULL * MiB;
                return b;
            };
            const Budget old_est = build249(1134ULL * MiB);
            const std::uint64_t est_fit =
                (old_est.max_context_fitting(free_measured, 5) / 64) * 64;
            const Budget with_measured = build249(kW);
            const std::uint64_t meas_fit =
                (with_measured.max_context_fitting(free_measured, 5) / 64) * 64;
            check(est_fit > 0 && meas_fit > 0,
                  "near-capacity synthetic cell LAUNCHES-and-measures: BOTH proposals non-zero, no refusal");
            check(meas_fit < est_fit,
                  "the measurement TRIMS the proposal (the headroom the drafter actually needs)");
            check(est_fit == 431040ULL,
                  "era anchor: class-estimate replay = 249c's 274,048 + 119,616 headroom delta + 2 x 18,688 plane deltas (got " +
                      std::to_string(est_fit) + ")");
            check(meas_fit == 335680ULL,
                  "measured replay = 249c-era 178,688 + 119,616 + the same 2 x 18,688 plane deltas (got " +
                      std::to_string(meas_fit) + ")");
            check(with_measured.required_bytes(est_fit, 5) > free_measured,
                  "249c replay convicts the ESTIMATE: its proposed capacity under MEASURED charge over-demands the measured free (the OOM, reproduced as arithmetic)");
            const std::uint64_t req_new = with_measured.required_bytes(meas_fit, 5);
            const std::uint64_t slop = req_new > free_measured ? req_new - free_measured
                                                               : free_measured - req_new;
            check(slop < MiB,
                  "measured proposal sits on the live-free wire (sub-MiB model slop; allocator still the gate)");
        }
        const std::uint64_t k4v2_unit2 = 8976ULL * 17 / 16;
        const double cell1 = 13148.9 + (16384.0 * 20480.0) / MiB +
                             k4v2_unit2 * 164847.0 / MiB + 1179.0;
        const double cell8 = cell1 + 8 * 45 * MiB - 45 * MiB;
        check(cell1 < 16310.0, "[era: class-estimate] k4v2@163,840 + drafter @1 lane fits (slack ~494)");
        check(cell8 > 16310.0, "[era: class-estimate] k4v2@163,840 + drafter @8 lanes OVER (~117) — ladder cells carry the lanes axis");
        const double cell1_meas = cell1 - 1179.0 + (double)(kW + 45 * MiB) / (double)MiB;
        check(cell1_meas - cell1 > 800.0,
              "[measured twin] switching 1 lane to the measured container adds ~816 MiB of TRUTH (the 249c deficit, as arithmetic)");
        for (const auto tier : {starlight::KvCacheStorage::BFloat16, starlight::KvCacheStorage::Int8Group64,
                                starlight::KvCacheStorage::Int4Group64, starlight::KvCacheStorage::Nvfp4Group16,
                                starlight::KvCacheStorage::KvarnK4V2,
                                starlight::KvCacheStorage::KvarnK5V4,
                                starlight::KvCacheStorage::KvarnK3V3}) {
            const bool is_kvarn = is_kvarn_storage(tier);
            const auto widths = kvarn_tier_widths(tier);
            const int kb = is_kvarn ? widths->k_bits : 0;
            const int vb = is_kvarn ? widths->v_bits : 0;

            std::uint64_t expected = 34ULL * 1024ULL;
            if (is_kvarn) {
                expected = Budget::kvarn_kv_bytes_per_token(kb, vb);
            } else if (tier == starlight::KvCacheStorage::Int8Group64) {
                expected = 18496ULL;
            } else if (tier == starlight::KvCacheStorage::Int4Group64) {
                expected = Budget::int4_kv_bytes_per_token();
            } else if (tier == starlight::KvCacheStorage::Nvfp4Group16) {
                expected = Budget::nvfp4_kv_bytes_per_token();
            }

            const std::uint64_t actual =
                Budget::kv_bytes_for_tier(tier, 0, 0);
            check(actual == expected, "kv_bytes_for_tier matches tier-table expectation");
        }

        check(Budget::kv_bytes_for_tier(starlight::KvCacheStorage::KvarnK3V3, 0, 0) ==
                  Budget::kv_bytes_for_tier(starlight::KvCacheStorage::KvarnK4V2, 0, 0),
              "kvarn_k3v3 provisions exactly the k4v2 footprint (equal bit sum)");
        check(Budget::kv_bytes_for_tier(starlight::KvCacheStorage::KvarnK3V3, 0, 0) == 8976ULL,
              "kvarn_k3v3 provisions 8976 B/token/rank");

        {
            Budget diverged = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::None,
                                            0, 1, 0, 0, 16384);
            diverged.kv_bytes_per_token = 11152ULL;
            diverged.kv_bytes_per_token_check = 8976ULL;
            bool threw = false;
            try { diverged.verify_no_divergence(); }
            catch (const std::logic_error&) { threw = true; }
            check(threw, "verify_no_divergence THROWS on real divergence");
            Budget agreed = diverged;
            agreed.kv_bytes_per_token_check = agreed.kv_bytes_per_token;
            threw = false;
            try { agreed.verify_no_divergence(); }
            catch (const std::logic_error&) { threw = true; }
            check(!threw, "verify_no_divergence silent on agreement");
        }

        bool threw_k = false;
        try {
            Budget::validate_cache_type_widths(starlight::KvCacheStorage::KvarnK4V2, 5, 0);
        } catch (const std::invalid_argument&) { threw_k = true; }
        check(threw_k, "kvarn_k4v2 + cache-type-k 5 THROWS (tier mismatch)");
        bool threw_v = false;
        try {
            Budget::validate_cache_type_widths(starlight::KvCacheStorage::KvarnK5V4, 0, 2);
        } catch (const std::invalid_argument&) { threw_v = true; }
        check(threw_v, "kvarn_k5v4 + cache-type-v 2 THROWS (tier mismatch)");
        bool threw_range = false;
        try {
            Budget::validate_cache_type_widths(starlight::KvCacheStorage::KvarnK4V2, 99, 0);
        } catch (const std::invalid_argument&) { threw_range = true; }
        check(threw_range, "cache-type-k 99 THROWS (range guard)");
        bool pass_ok = true;
        try {
            Budget::validate_cache_type_widths(starlight::KvCacheStorage::KvarnK4V2, 4, 2);
            Budget::validate_cache_type_widths(starlight::KvCacheStorage::KvarnK5V4, 5, 4);
            Budget::validate_cache_type_widths(starlight::KvCacheStorage::BFloat16, 0, 0);
        } catch (const std::invalid_argument&) { pass_ok = false; }
        check(pass_ok, "matching overrides + width-less tiers pass silently");
        const std::uint64_t k4v2_unit = 8976ULL * 17 / 16;
        const double cell = 13148.9 + (16384.0 * 20480.0) / MiB +
                            k4v2_unit * 164847.0 / MiB + 1179.0;
        check(cell < 16310.0, "k4v2@163,840 + drafter fits (ladder cell, slack ~494)");
    }

    {
        const std::uint64_t free_a = 15738ULL * MiB;
        Budget one = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::Mtp, 3, 1,
                                   Budget::kv_bytes_for_tier(starlight::KvCacheStorage::Int4Group64, 0, 0),
                                   1024ULL * MiB, starlight::kPrefixCacheCapacityUnclamped, 0, 512, true);
        one.static_weights_bytes = 9059ULL * MiB;

        check(one.kv_lanes == 1 && one.lane_state_bytes == 0 && one.lanes_or_one() == 1,
              "lanes: defaults are one lane, no lane state");
        for (const std::uint64_t c : {1ULL, 512ULL, 4096ULL, 100000ULL, 262144ULL, 420736ULL}) {
            check(one.required_bytes(c, 3) ==
                      one.fixed_bytes() + one.hidden_state_bytes(c) + (c + 3 + 4) * one.kv_unit_bytes(),
                  "lanes: one-lane required_bytes unchanged at c=" + std::to_string(c));
        }
        const std::uint64_t fit1 = (one.max_context_fitting(free_a, 3) / 64) * 64;
        check(fit1 >= 420736ULL && fit1 <= 420800ULL,
              "lanes: one-lane proposal matches the measured v61 line (420,736), got " + std::to_string(fit1));

        const std::uint64_t lane_state[] = {0, 0, 146 * MiB, 440 * MiB, 807 * MiB};
        for (std::uint64_t lanes = 2; lanes <= 4; ++lanes) {
            Budget b = one;
            b.kv_lanes         = lanes;
            b.lane_state_bytes = lane_state[lanes];
            const std::uint64_t c = 100000;
            check(b.required_bytes(c, 3) ==
                      b.fixed_bytes() + lane_state[lanes] + b.hidden_state_bytes(c) +
                          lanes * (c + 3 + 4) * b.kv_unit_bytes(),
                  "lanes: required_bytes = fixed + lane state + hidden + lanes x KV, lanes=" +
                      std::to_string(lanes));
            check(b.fixed_bytes() == one.fixed_bytes(),
                  "lanes: fixed_bytes() is NOT lane-scaled (the preflight gate's term is unchanged)");
            for (const std::uint64_t cc : {1000ULL, 50000ULL, 100000ULL, 200000ULL}) {
                const std::uint64_t req = b.required_bytes(cc, 3);
                check(b.max_context_fitting(req, 3) == cc &&
                          b.max_context_fitting(req - 1, 3) == cc - 1,
                      "lanes: max_context_fitting is the exact inverse, lanes=" + std::to_string(lanes) +
                          " c=" + std::to_string(cc));
            }
            check(b.required_bytes(fit1, 3) > free_a,
                  "lanes: RED — the one-lane proposal (" + std::to_string(fit1) +
                      ") does not fit at lanes=" + std::to_string(lanes));
            const std::uint64_t fitl = b.max_context_fitting(free_a, 3);
            check(b.required_bytes(fitl, 3) <= free_a && b.required_bytes(fitl + 1, 3) > free_a,
                  "lanes: GREEN — the lane-aware proposal fits and is maximal, lanes=" +
                      std::to_string(lanes));
            const std::uint64_t measured_ceiling[] = {0, 0, 239744, 148672, 100992};
            check(fitl < measured_ceiling[lanes],
                  "lanes: proposal " + std::to_string(fitl) + " is below the measured allocator ceiling " +
                      std::to_string(measured_ceiling[lanes]) + " at lanes=" + std::to_string(lanes));
            check(fitl < fit1, "lanes: per-lane proposal shrinks with lanes, lanes=" + std::to_string(lanes));
        }
        {
            Budget z = one;
            z.kv_lanes = 0;
            check(z.required_bytes(100000, 3) == one.required_bytes(100000, 3),
                  "lanes: kv_lanes=0 reads as one lane");
        }
    }

    {
        Budget b = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::Mtp, 3, 4,
                                 Budget::kv_bytes_for_tier(starlight::KvCacheStorage::Nvfp4Group16, 0, 0),
                                 1024ULL * MiB, starlight::kPrefixCacheCapacityUnclamped, 0, 512, true);
        b.static_weights_bytes = 6325ULL * MiB;
        b.kv_lanes             = 4;
        b.lane_state_bytes     = 807ULL * MiB;
        const std::uint64_t free_c = 15738ULL * MiB;

        check(b.lane_boot_fixed_bytes == 0 && b.park_bytes_per_token == 0,
              "boot cache: defaults are zero (the gate's figures do not move)");
        const std::uint64_t fit_old = (b.max_context_fitting(free_c, 3) / 64) * 64;
        check(fit_old == 156736ULL, "boot cache: pre-fix proposal reproduces the measured 156,736, got " +
                                        std::to_string(fit_old));

        Budget p = b;
        p.lane_boot_fixed_bytes = 262ULL * MiB;
        p.park_bytes_per_token  = 576;
        for (const std::uint64_t c : {1ULL, 4096ULL, 100000ULL, 156736ULL}) {
            check(p.required_bytes(c, 3) ==
                      b.required_bytes(c, 3) + 262ULL * MiB + 4ULL * (c + 3 + 4) * 576ULL,
                  "boot cache: required_bytes = pre-fix + fixed + lanes x ring x park, c=" + std::to_string(c));
        }
        check(p.fixed_bytes() == b.fixed_bytes(), "boot cache: fixed_bytes() is NOT touched (gate term)");

        check(p.required_bytes(fit_old, 3) > free_c, "boot cache: RED — the pre-fix proposal does not fit once priced");
        const std::uint64_t fit_new = (p.max_context_fitting(free_c, 3) / 64) * 64;
        check(p.required_bytes(fit_new, 3) <= free_c && p.required_bytes(fit_new + 64, 3) > free_c,
              "boot cache: GREEN — the priced proposal fits and is maximal");
        check(fit_new == 141440ULL, "boot cache: priced proposal is 141,440 (pinned), got " + std::to_string(fit_new));

        for (const std::uint64_t cc : {1000ULL, 50000ULL, 141440ULL, 200000ULL}) {
            const std::uint64_t req = p.required_bytes(cc, 3);
            check(p.max_context_fitting(req, 3) == cc && p.max_context_fitting(req - 1, 3) == cc - 1,
                  "boot cache: max_context_fitting is the exact inverse, c=" + std::to_string(cc));
        }
        Budget only_fixed = b;
        only_fixed.lane_boot_fixed_bytes = 262ULL * MiB;
        Budget only_park = b;
        only_park.park_bytes_per_token = 576;
        check(only_fixed.max_context_fitting(free_c, 3) < b.max_context_fitting(free_c, 3) &&
                  only_park.max_context_fitting(free_c, 3) < b.max_context_fitting(free_c, 3) &&
                  p.max_context_fitting(free_c, 3) < only_fixed.max_context_fitting(free_c, 3),
              "boot cache: each term shrinks the proposal");
        Budget one_lane = Budget::build(starlight::runtime::tp2::DrafterBudgetBackend::Mtp, 3, 1,
                                        Budget::kv_bytes_for_tier(starlight::KvCacheStorage::Nvfp4Group16, 0, 0),
                                        1024ULL * MiB, starlight::kPrefixCacheCapacityUnclamped, 0, 512, true);
        one_lane.static_weights_bytes = 6325ULL * MiB;
        Budget one_priced = one_lane;
        one_priced.lane_boot_fixed_bytes = 10ULL * MiB;
        one_priced.park_bytes_per_token  = 576;
        check(one_priced.required_bytes(262144, 3) ==
                  one_lane.required_bytes(262144, 3) + 10ULL * MiB + (262144ULL + 3 + 4) * 576ULL,
              "boot cache: one lane prices sidecar + park tensors + park bytes, not a second slab");
    }

    if (failures == 0) {
        std::cout << "tp2_budget: all checks passed\n";
        return 0;
    }
    std::cerr << failures << " check(s) failed\n";
    return 1;
}
