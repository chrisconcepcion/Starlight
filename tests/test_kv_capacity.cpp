#include "runtime/engine/kv_capacity.h"

#include <iostream>
#include <string>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

}

int main() {
    int failures = 0;
    const starlight::runtime::SequenceCapacityCurve curve{
        .main_page_tokens                     = 64,
        .minimum_main_page_groups             = 2,
        .maximum_main_page_groups             = 6,
        .minimum_device_reservation_bytes     = 1000,
        .bytes_per_additional_main_page_group = 128,
    };

    const auto automatic =
        starlight::runtime::resolve_kv_capacity(starlight::KvCapacityPolicy::automatic(50), curve, 1360);
    failures +=
        check(automatic.main_page_groups == 4 && automatic.resolved_tokens == 256 &&
                  automatic.runtime_reservation_bytes == 1256 &&
                  automatic.automatic_headroom_bytes == 50 && automatic.planned_slack_bytes == 104,
              "automatic KV capacity did not select the largest fitting page count");

    const auto capped =
        starlight::runtime::resolve_kv_capacity(starlight::KvCapacityPolicy::automatic(50), curve, 10000);
    failures += check(capped.main_page_groups == 6 && capped.resolved_tokens == 384,
                      "automatic KV capacity exceeded or missed the target maximum");

    const auto explicit_capacity = starlight::runtime::resolve_kv_capacity(
        starlight::KvCapacityPolicy::explicit_capacity(129), curve, 1200);
    failures +=
        check(explicit_capacity.main_page_groups == 3 && explicit_capacity.resolved_tokens == 192 &&
                  explicit_capacity.runtime_reservation_bytes == 1128,
              "explicit KV capacity did not use page-aligned token semantics");

    const auto tight =
        starlight::runtime::resolve_kv_capacity(starlight::KvCapacityPolicy::automatic(50), curve, 1049);
    failures += check(tight.main_page_groups == 2 && tight.resolved_tokens == 128 &&
                          tight.runtime_reservation_bytes == 1000 &&
                          tight.automatic_headroom_bytes == 49 && tight.planned_slack_bytes == 49,
                      "tight-but-fitting automatic capacity must launch with clipped headroom");

    const starlight::runtime::SequenceCapacityCurve field_curve{
        .main_page_tokens                     = 64,
        .minimum_main_page_groups             = 1,
        .maximum_main_page_groups             = 1,
        .minimum_device_reservation_bytes     = 1071552768ULL,
        .bytes_per_additional_main_page_group = 1ULL,
    };
    const auto recovered = starlight::runtime::resolve_kv_capacity(
        starlight::KvCapacityPolicy::automatic(1073741824ULL), field_curve, 1719630848ULL);
    failures += check(recovered.automatic_headroom_bytes == 1719630848ULL - 1071552768ULL &&
                          recovered.runtime_reservation_bytes == 1071552768ULL &&
                          recovered.planned_slack_bytes == 1719630848ULL - 1071552768ULL,
                      "letter-(d2) field shape must launch with headroom clipped to 618.1 MiB spare");

    bool insufficient_rejected = false;
    std::string rejection;
    try {
        (void)starlight::runtime::resolve_kv_capacity(starlight::KvCapacityPolicy::automatic(50), curve,
                                                   999);
    } catch (const std::invalid_argument& e) {
        insufficient_rejected = true;
        rejection             = e.what();
    }
    failures += check(insufficient_rejected,
                      "automatic KV capacity accepted less than the minimum reservation");
    failures += check(rejection.find("999") != std::string::npos &&
                          rejection.find("1000") != std::string::npos &&
                          rejection.find("short by 1 bytes") != std::string::npos,
                      "refusal must state measured floor, measured free and the shortfall");
    failures += check(rejection.find("was clipped, not charged") != std::string::npos,
                      "refusal must say the headroom preference did not cause it");

    {
        constexpr std::size_t MiB = 1048576;
        const starlight::runtime::KvHostTierDeviceBytes plan = [&](std::uint32_t pages, std::uint32_t host) {
            return 100 * MiB + static_cast<std::size_t>(pages) * MiB + (host > 0 ? 16 * MiB : 0) -
                   static_cast<std::size_t>(host) * MiB;
        };
        starlight::runtime::KvHostTierPolicy policy;
        policy.main_page_groups = 2048;
        policy.headroom_bytes   = 128 * MiB;

        const auto fits = starlight::runtime::resolve_kv_host_tier(policy, 2400 * MiB, plan);
        failures += check(fits.host_page_groups == 0 && fits.device_reservation_bytes == 2148 * MiB && !fits.headroom_clipped,
                          "host tier: a capacity that fits with headroom must not spill");

        const auto spill = starlight::runtime::resolve_kv_host_tier(policy, 2000 * MiB, plan);
        failures += check(spill.host_page_groups % 64 == 0 && spill.host_page_groups >= 64 &&
                              spill.device_reservation_bytes + 128 * MiB <= 2000 * MiB &&
                              spill.device_reservation_bytes == plan(2048, spill.host_page_groups) && !spill.headroom_clipped,
                          "host tier: spill must be a multiple of the quantum and keep the headroom");
        failures += check(spill.host_page_groups == 64 ||
                              plan(2048, spill.host_page_groups - 64) + 128 * MiB > 2000 * MiB,
                          "host tier: spill must be the smallest that keeps the headroom");
        failures += check(spill.headroom_applied_bytes == 2000 * MiB - spill.device_reservation_bytes,
                          "host tier: headroom_applied is measured free minus the device reservation");

        starlight::runtime::KvHostTierPolicy huge = policy;
        huge.headroom_bytes = 4096 * MiB;
        const auto clipped = starlight::runtime::resolve_kv_host_tier(huge, 2400 * MiB, plan);
        failures += check(clipped.host_page_groups == 0 && clipped.headroom_clipped,
                          "host tier: an unattainable headroom preference must be clipped, not refused");

        starlight::runtime::KvHostTierPolicy forced = policy;
        forced.forced_host_page_groups = 512;
        const auto f = starlight::runtime::resolve_kv_host_tier(forced, 4000 * MiB, plan);
        failures += check(f.host_page_groups == 512 && f.device_reservation_bytes == plan(2048, 512),
                          "host tier: a forced host page count must be used exactly");

        const auto rejects = [&](const starlight::runtime::KvHostTierPolicy& p, std::size_t free_bytes, const char* needle) {
            try {
                (void)starlight::runtime::resolve_kv_host_tier(p, free_bytes, plan);
            } catch (const std::invalid_argument& e) { return std::string(e.what()).find(needle) != std::string::npos; }
            return false;
        };
        failures += check(rejects(policy, 100 * MiB, "even with the maximum host tier"),
                          "host tier: less than the device part's floor must refuse with its arithmetic");
        starlight::runtime::KvHostTierPolicy bad_forced = policy;
        bad_forced.forced_host_page_groups = 100;
        failures += check(rejects(bad_forced, 4000 * MiB, "multiple of 64"), "host tier: forced H must be a multiple of the quantum");
        starlight::runtime::KvHostTierPolicy too_many = policy;
        too_many.forced_host_page_groups = 2048;
        failures += check(rejects(too_many, 4000 * MiB, "at most"), "host tier: forced H must leave the minimum device part");
        starlight::runtime::KvHostTierPolicy ragged = policy;
        ragged.main_page_groups = 2000;
        failures += check(rejects(ragged, 4000 * MiB, "multiple of the quantum"), "host tier: P must be a multiple of the quantum");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
