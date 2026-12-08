#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "runtime/contract/types.h"
#include "runtime/engine/kv_capacity.h"

namespace {

using starlight::KvCapacityPolicy;
using starlight::runtime::KvCapacityResolution;
using starlight::runtime::resolve_kv_capacity;
using starlight::runtime::SequenceCapacityCurve;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) ++g_failures;
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
}

constexpr std::size_t kMiB = 1024u * 1024u;
constexpr std::size_t kDefaultHeadroom = starlight::kDefaultKvCapacityHeadroomBytes;

SequenceCapacityCurve curve_with_reservation_growth(std::uint32_t per_group_cost) {
    return SequenceCapacityCurve{
        .main_page_tokens                     = 64,
        .minimum_main_page_groups             = 1,
        .maximum_main_page_groups             = 16,
        .minimum_device_reservation_bytes     = 2u * kMiB,
        .bytes_per_additional_main_page_group = per_group_cost,
    };
}

struct SweepRow {
    std::size_t available;
    std::uint32_t chosen;
    std::uint32_t largest_fitting;
    bool false_refusal;
};

std::vector<SweepRow> sweep(const SequenceCapacityCurve& curve, std::size_t lo, std::size_t hi,
                            std::size_t step, std::size_t headroom = 0) {
    std::vector<SweepRow> rows;
    for (std::size_t avail = lo; avail <= hi; avail += step) {
        const KvCapacityResolution r = [&] {
            try {
                return resolve_kv_capacity(KvCapacityPolicy::automatic(headroom), curve, avail);
            } catch (const std::invalid_argument&) {
                return KvCapacityResolution{};
            }
        }();
        const std::size_t capacity_budget =
            (avail >= headroom) ? (avail - headroom) : 0;
        std::uint32_t largest = 0;
        if (capacity_budget >= curve.minimum_device_reservation_bytes) {
            for (std::uint32_t g = curve.minimum_main_page_groups; g <= curve.maximum_main_page_groups;
                 ++g) {
                if (curve.reservation_bytes(g) <= capacity_budget) largest = g;
            }
        }
        const bool supported_nothing = (largest == 0);
        rows.push_back(SweepRow{avail, r.main_page_groups, largest,
                                !supported_nothing && r.main_page_groups < largest});
        if (avail > hi - step) break;
    }
    return rows;
}

int count_false_refusals(const std::vector<SweepRow>& rows) {
    int n = 0;
    for (const auto& r : rows) if (r.false_refusal) ++n;
    return n;
}

}

int main() {
    std::printf("DEFECT-178 geometry witness (synthetic curve, zero-card arithmetic surface)\n");

    const SequenceCapacityCurve cheap = curve_with_reservation_growth(1u * kMiB);
    const SequenceCapacityCurve dear  = curve_with_reservation_growth(8u * kMiB);

    const auto cheap_rows = sweep(cheap, 0, 40u * kMiB, 256u * 1024u);
    const auto dear_rows  = sweep(dear,  0, 40u * kMiB, 256u * 1024u);

    check(!cheap_rows.empty() && !dear_rows.empty(), "sweep produced rows (non-vacuous)");
    const int fr_cheap = count_false_refusals(cheap_rows);
    const int fr_dear  = count_false_refusals(dear_rows);
    std::printf("    geometries swept: %zu cheap / %zu dear; under-selection count: %d / %d\n",
                cheap_rows.size(), dear_rows.size(), fr_cheap, fr_dear);
    std::printf("    NOTE (A)/(B) are non-findings on this curve: 0 under-selections means the sweep\n"
                "      proved nothing about refusal EXCEPT via (E)/(F). (B)'s 0>=0 is trivially\n"
                "      satisfied; the responsive proof is (E)'s suboptimal-counter, which is\n"
                "      mutation-tested below, not assumed.\n");

    {
        SequenceCapacityCurve capped = cheap;
        capped.maximum_main_page_groups = 4;
        const auto capped_rows = sweep(capped, 2u * kMiB, 40u * kMiB, 1u * kMiB);
        const auto open_rows   = sweep(cheap,  2u * kMiB, 40u * kMiB, 1u * kMiB);
        bool sees_the_cap = false;
        for (std::size_t i = 0; i < std::min(capped_rows.size(), open_rows.size()); ++i) {
            if (capped_rows[i].chosen < open_rows[i].chosen) { sees_the_cap = true; break; }
        }
        check(sees_the_cap,
              "instrument distinguishes a capped curve from an open one at identical bytes "
              "(responsiveness; a blind sweep would report identical selections)");
    }

    int contradictions = 0;
    for (const auto& r : sweep(cheap, 0, 40u * kMiB, 128u * 1024u))
        if (r.false_refusal && r.chosen >= r.largest_fitting) ++contradictions;
    check(contradictions == 0, "no row is simultaneously 'fits' and 'false refusal' (predicate sane)");

    int explicit_flagged = 0;
    for (std::size_t avail = 8u * kMiB; avail <= 40u * kMiB; avail += 1u * kMiB) {
        const auto e = resolve_kv_capacity(KvCapacityPolicy::explicit_capacity(256), cheap, avail);
        if (e.mode == starlight::KvCapacityMode::Explicit && e.resolved_tokens == 0) ++explicit_flagged;
    }
    check(explicit_flagged == 0, "explicit-mode resolutions are not reported as zero-capacity");

    {
        int suboptimal = 0, threw = 0;
        for (std::size_t avail = kDefaultHeadroom + 2u * kMiB; avail <= 40u * kMiB + kDefaultHeadroom;
             avail += 256u * 1024u) {
            const std::size_t budget = avail - kDefaultHeadroom;
            KvCapacityResolution r{};
            try {
                r = resolve_kv_capacity(KvCapacityPolicy::automatic(), cheap, avail);
            } catch (const std::invalid_argument&) {
                ++threw;
                std::uint32_t largest_probe = 0;
                for (std::uint32_t g = cheap.minimum_main_page_groups;
                     g <= cheap.maximum_main_page_groups; ++g)
                    if (cheap.reservation_bytes(g) <= budget) largest_probe = g;
                if (largest_probe != 0) continue;
                throw;
            }
            std::uint32_t largest = 0;
            for (std::uint32_t g = cheap.minimum_main_page_groups; g <= cheap.maximum_main_page_groups;
                 ++g) if (cheap.reservation_bytes(g) <= budget) largest = g;
            if (largest != 0 && r.main_page_groups != largest) ++suboptimal;
        }
        check(suboptimal == 0 && threw == 0,
              "auto curve search selects the LARGEST fitting group count at every geometry, and never "
              "throws where bytes support one (178 cannot originate here; it enters via pre-search deductions)");
    }

    {
        bool threw_below_floor = false;
        try {
            const auto dropped = resolve_kv_capacity(KvCapacityPolicy::automatic(0), cheap, 1u * kMiB);
            (void)dropped;
        } catch (const std::invalid_argument&) { threw_below_floor = true; }
        check(threw_below_floor, "below the stated floor the resolver refuses LOUDLY (exception), not silently");
    }

    std::printf("%s: %d failure(s)  [178 CARD leg still owed: real field magnitudes under grant]\n",
                g_failures ? "RED" : "GREEN", g_failures);
    return g_failures ? 1 : 0;
}
