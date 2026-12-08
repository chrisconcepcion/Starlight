#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight::runtime {
namespace {

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

void validate_curve(const SequenceCapacityCurve& curve) {
    if (curve.main_page_tokens == 0 || curve.minimum_main_page_groups == 0 ||
        curve.minimum_main_page_groups > curve.maximum_main_page_groups ||
        curve.minimum_device_reservation_bytes == 0) {
        throw std::invalid_argument("sequence capacity curve is invalid");
    }
    if (curve.minimum_main_page_groups < curve.maximum_main_page_groups &&
        curve.bytes_per_additional_main_page_group == 0) {
        throw std::invalid_argument("expandable sequence capacity curve has zero byte stride");
    }
}

std::uint32_t explicit_page_groups(const KvCapacityPolicy& policy,
                                   const SequenceCapacityCurve& curve) {
    if (policy.explicit_tokens == 0) {
        throw std::invalid_argument("explicit KV capacity must be positive");
    }
    const std::uint64_t pages =
        1ULL + (static_cast<std::uint64_t>(policy.explicit_tokens) - 1ULL) / curve.main_page_tokens;
    if (pages > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("explicit KV page count exceeds uint32");
    }
    return static_cast<std::uint32_t>(pages);
}

}

std::size_t SequenceCapacityCurve::reservation_bytes(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::size_t additional =
        static_cast<std::size_t>(main_page_groups - minimum_main_page_groups);
    return checked_add(minimum_device_reservation_bytes,
                       checked_mul(additional, bytes_per_additional_main_page_group,
                                   "sequence capacity increment overflows size_t"),
                       "sequence capacity reservation overflows size_t");
}

std::uint32_t SequenceCapacityCurve::resolved_tokens(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::uint64_t tokens = static_cast<std::uint64_t>(main_page_groups) * main_page_tokens;
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("resolved KV token capacity exceeds uint32");
    }
    return static_cast<std::uint32_t>(tokens);
}

KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                         const SequenceCapacityCurve& curve,
                                         std::size_t available_runtime_bytes) {
    validate_curve(curve);

    std::uint32_t pages                = curve.minimum_main_page_groups;
    std::size_t capacity_budget        = available_runtime_bytes;
    std::size_t automatic_headroom_applied = 0;
    switch (policy.mode) {
    case KvCapacityMode::Explicit:
        if (policy.automatic_headroom_bytes != 0) {
            throw std::invalid_argument("explicit KV capacity must not carry automatic headroom");
        }
        pages = explicit_page_groups(policy, curve);
        break;
    case KvCapacityMode::Automatic: {
        if (available_runtime_bytes < curve.minimum_device_reservation_bytes) {
            throw std::invalid_argument(
                "minimum Engine runtime reservation requires " +
                std::to_string(curve.minimum_device_reservation_bytes) +
                " bytes but only " + std::to_string(available_runtime_bytes) +
                " bytes are available after weights (short by " +
                std::to_string(curve.minimum_device_reservation_bytes - available_runtime_bytes) +
                " bytes); automatic headroom of " +
                std::to_string(policy.automatic_headroom_bytes) +
                " bytes is a sizing preference and was clipped, not charged, against this"
                " decision");
        }
        const std::size_t spare_above_floor =
            available_runtime_bytes - curve.minimum_device_reservation_bytes;
        const std::size_t effective_headroom =
            std::min(policy.automatic_headroom_bytes, spare_above_floor);
        capacity_budget -= effective_headroom;
        if (curve.minimum_main_page_groups < curve.maximum_main_page_groups) {
            const std::size_t additional =
                (capacity_budget - curve.minimum_device_reservation_bytes) /
                curve.bytes_per_additional_main_page_group;
            const std::uint64_t candidate =
                static_cast<std::uint64_t>(curve.minimum_main_page_groups) + additional;
            pages = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(candidate, curve.maximum_main_page_groups));
        }
        automatic_headroom_applied = effective_headroom;
        break;
    }
    default:
        throw std::invalid_argument("unknown KV capacity policy");
    }

    const std::size_t reservation = curve.reservation_bytes(pages);
    if (reservation > capacity_budget) {
        throw std::invalid_argument("requested Engine runtime reservation requires " +
                                    std::to_string(reservation) + " bytes, but only " +
                                    std::to_string(capacity_budget) +
                                    " bytes are available for runtime capacity");
    }

    return KvCapacityResolution{
        .mode                                 = policy.mode,
        .main_page_groups                     = pages,
        .maximum_main_page_groups             = curve.maximum_main_page_groups,
        .resolved_tokens                      = curve.resolved_tokens(pages),
        .minimum_runtime_reservation_bytes    = curve.minimum_device_reservation_bytes,
        .bytes_per_additional_main_page_group = curve.bytes_per_additional_main_page_group,
        .runtime_reservation_bytes            = reservation,
        .available_after_weights_bytes        = available_runtime_bytes,
        .automatic_headroom_bytes             = automatic_headroom_applied,
        .planned_slack_bytes                  = available_runtime_bytes - reservation,
    };
}

KvHostTierResolution resolve_kv_host_tier(const KvHostTierPolicy& policy, std::size_t available_runtime_bytes,
                                          const KvHostTierDeviceBytes& device_bytes) {
    if (policy.main_page_groups == 0 || policy.quantum == 0 || policy.main_page_groups % policy.quantum != 0 ||
        policy.minimum_device_page_groups == 0 || !device_bytes) {
        throw std::invalid_argument("KV host tier policy is invalid (page groups must be a positive multiple of the quantum)");
    }
    const std::uint32_t pages = policy.main_page_groups;
    const std::uint32_t max_host =
        pages > policy.minimum_device_page_groups
            ? static_cast<std::uint32_t>((pages - policy.minimum_device_page_groups) / policy.quantum) * policy.quantum
            : 0;

    const auto describe = [&](std::uint32_t host, std::size_t need) {
        return "device reservation for " + std::to_string(pages) + " page groups with " + std::to_string(host) +
               " host-backed is " + std::to_string(need) + " bytes, but only " + std::to_string(available_runtime_bytes) +
               " bytes are free";
    };
    const auto make = [&](std::uint32_t host, std::size_t need, bool clipped) {
        return KvHostTierResolution{.host_page_groups       = host,
                                    .device_reservation_bytes = need,
                                    .headroom_applied_bytes = available_runtime_bytes - need,
                                    .headroom_clipped       = clipped};
    };

    if (policy.forced_host_page_groups != 0) {
        const std::uint32_t forced = policy.forced_host_page_groups;
        if (forced % policy.quantum != 0 || forced > max_host) {
            throw std::invalid_argument("forced KV host page groups " + std::to_string(forced) + " must be a multiple of " +
                                        std::to_string(policy.quantum) + " and at most " + std::to_string(max_host));
        }
        const std::size_t need = device_bytes(pages, forced);
        if (need > available_runtime_bytes) { throw std::invalid_argument(describe(forced, need)); }
        return make(forced, need, false);
    }

    const auto attainable = [&](std::uint32_t host, std::size_t headroom) {
        const std::size_t need = device_bytes(pages, host);
        return need <= available_runtime_bytes && available_runtime_bytes - need >= headroom;
    };
    const auto smallest_host = [&](std::size_t headroom) -> std::uint32_t {
        if (max_host == 0 || !attainable(max_host, headroom)) { return 0; }
        std::uint32_t lo = 1, hi = max_host / policy.quantum;
        while (lo < hi) {
            const std::uint32_t mid = lo + (hi - lo) / 2;
            if (attainable(mid * policy.quantum, headroom)) { hi = mid; } else { lo = mid + 1; }
        }
        return lo * policy.quantum;
    };

    if (attainable(0, policy.headroom_bytes)) {
        return make(0, device_bytes(pages, 0), false);
    }
    if (const std::uint32_t host = smallest_host(policy.headroom_bytes); host != 0) {
        return make(host, device_bytes(pages, host), false);
    }
    if (attainable(0, 0)) { return make(0, device_bytes(pages, 0), true); }
    if (const std::uint32_t host = smallest_host(0); host != 0) {
        return make(host, device_bytes(pages, host), true);
    }
    throw std::invalid_argument(describe(max_host, device_bytes(pages, max_host)) +
                                " even with the maximum host tier (the device part keeps " +
                                std::to_string(pages - max_host) + " page groups)");
}

}
