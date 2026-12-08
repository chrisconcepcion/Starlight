#pragma once

#include "starlight/types.h"

#include <cstddef>
#include <cstdint>

namespace starlight::runtime::tp2::detail {

struct Tp2KvTelemetryInputs {
    KvCapacityMode requested_mode = KvCapacityMode::Explicit;
    KvCapacityMode effective_mode  = KvCapacityMode::Explicit;
    std::uint64_t free_after_weights_bytes = 0;
    bool free_measured = false;
    std::uint64_t engine_charge_bytes = 0;
    std::uint64_t policy_reserve_bytes = 0;
    std::uint64_t placement_weights_per_rank_bytes = 0;
    bool placement_basis_measured = false;
    std::uint64_t kv_bytes_per_token = 0;
    std::uint32_t resolved_tokens = 0;
    std::uint32_t max_context_tokens = 0;
};

struct Tp2KvTelemetry {
    KvCapacityMode requested_mode = KvCapacityMode::Explicit;
    KvCapacityMode effective_mode = KvCapacityMode::Explicit;
    std::uint64_t free_after_weights_bytes = 0;
    bool free_measured                = false;
    std::uint64_t engine_charge_bytes = 0;
    std::uint64_t policy_reserve_bytes = 0;
    std::uint64_t placement_weights_per_rank_bytes = 0;
    bool placement_basis_measured     = false;
    std::uint64_t kv_bytes_per_token  = 0;
    std::uint32_t resolved_tokens     = 0;
    std::uint32_t max_context_tokens  = 0;
    std::uint64_t accounted_bytes = 0;
    std::int64_t planned_slack_bytes = 0;
    bool slack_negative              = false;
    bool mode_rewritten = false;
};

inline Tp2KvTelemetry build_tp2_kv_telemetry(const Tp2KvTelemetryInputs& in) noexcept {
    Tp2KvTelemetry out;
    out.requested_mode                   = in.requested_mode;
    out.effective_mode                   = in.effective_mode;
    out.mode_rewritten                   = in.requested_mode != in.effective_mode;
    out.free_after_weights_bytes         = in.free_after_weights_bytes;
    out.free_measured                    = in.free_measured;
    out.engine_charge_bytes              = in.engine_charge_bytes;
    out.policy_reserve_bytes             = in.policy_reserve_bytes;
    out.placement_weights_per_rank_bytes = in.placement_weights_per_rank_bytes;
    out.placement_basis_measured         = in.placement_basis_measured;
    out.kv_bytes_per_token               = in.kv_bytes_per_token;
    out.resolved_tokens                  = in.resolved_tokens;
    out.max_context_tokens               = in.max_context_tokens;
    out.accounted_bytes                  = in.engine_charge_bytes +
                                    in.kv_bytes_per_token * static_cast<std::uint64_t>(in.resolved_tokens);
    out.planned_slack_bytes = static_cast<std::int64_t>(in.free_after_weights_bytes) -
                              static_cast<std::int64_t>(out.accounted_bytes);
    out.slack_negative = out.planned_slack_bytes < 0;
    return out;
}

}
