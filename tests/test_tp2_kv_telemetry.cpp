#include "runtime/tp2/tp_kv_telemetry.h"

#include <cstdio>
#include <string>

namespace {

using namespace starlight;
using starlight::runtime::tp2::detail::build_tp2_kv_telemetry;
using Inputs = starlight::runtime::tp2::detail::Tp2KvTelemetryInputs;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

constexpr std::uint64_t MiB = 1024ULL * 1024ULL;

}

int main() {
    {
        Inputs in;
        in.requested_mode                   = KvCapacityMode::Automatic;
        in.effective_mode                   = KvCapacityMode::Explicit;
        in.free_after_weights_bytes         = 8192ULL * MiB;
        in.free_measured                    = true;
        in.engine_charge_bytes              = 7102ULL * MiB;
        in.placement_weights_per_rank_bytes = 7102ULL * MiB;
        in.placement_basis_measured         = true;
        in.kv_bytes_per_token               = 34816;
        in.resolved_tokens                  = 160064;
        in.max_context_tokens               = 160064;
        const auto t = build_tp2_kv_telemetry(in);
        check(t.requested_mode == KvCapacityMode::Automatic,
              "requested-auto stays Automatic even though the live policy was rewritten (179 core)");
        check(t.effective_mode == KvCapacityMode::Explicit,
              "effective reading reports the post-rewrite policy");
        check(t.mode_rewritten, "requested != effective is flagged as a rewrite");
        check(t.accounted_bytes == 7102ULL * MiB + 34816ULL * 160064ULL,
              "accounted = measured charge + kv_bytes_per_token * resolved tokens");
        check(t.free_after_weights_bytes == 8192ULL * MiB && t.free_measured,
              "live min-of-both-ranks free propagates verbatim");
        check(t.placement_basis_measured, "loud manifest basis survives into telemetry");
    }

    {
        Inputs in;
        in.requested_mode       = KvCapacityMode::Explicit;
        in.effective_mode       = KvCapacityMode::Explicit;
        in.free_measured        = false;
        in.engine_charge_bytes  = 1000ULL * MiB;
        in.resolved_tokens      = 4096;
        in.kv_bytes_per_token   = 34816;
        in.max_context_tokens   = 4096;
        const auto t = build_tp2_kv_telemetry(in);
        check(!t.mode_rewritten, "explicit launch reports no rewrite");
        check(t.requested_mode == KvCapacityMode::Explicit &&
                  t.effective_mode == KvCapacityMode::Explicit,
              "both readings agree on a plain explicit launch");
        check(!t.free_measured && t.free_after_weights_bytes == 0,
              "unsampled free stays documented-zero, never invented");
    }

    {
        Inputs in;
        in.requested_mode      = KvCapacityMode::Automatic;
        in.effective_mode      = KvCapacityMode::Explicit;
        in.free_measured       = true;
        in.free_after_weights_bytes = 1000ULL * MiB;
        in.engine_charge_bytes      = 1500ULL * MiB;
        in.kv_bytes_per_token       = 0;
        in.resolved_tokens          = 0;
        const auto t = build_tp2_kv_telemetry(in);
        check(t.slack_negative, "over-commitment flagged, not hidden");
        check(t.planned_slack_bytes == -500LL * static_cast<std::int64_t>(MiB),
              "slack stays signed: -500 MiB reported as -500 MiB");
    }

    {
        Inputs in;
        in.requested_mode             = KvCapacityMode::Automatic;
        in.effective_mode             = KvCapacityMode::Explicit;
        in.free_measured              = true;
        in.free_after_weights_bytes   = 1640ULL * MiB;
        in.engine_charge_bytes        = 11126ULL * MiB;
        in.kv_bytes_per_token         = 0;
        in.resolved_tokens            = 0;
        const auto t = build_tp2_kv_telemetry(in);
        check(t.accounted_bytes == 11126ULL * MiB, "charge passes through unmodified");
        check(t.slack_negative &&
                  t.planned_slack_bytes == -9486LL * static_cast<std::int64_t>(MiB),
              "1640 MiB free vs 11126 MiB charge reports the true -9486 MiB, no clamping here");
    }

    {
        Inputs in;
        in.requested_mode       = KvCapacityMode::Automatic;
        in.effective_mode       = KvCapacityMode::Explicit;
        in.free_measured        = true;
        in.free_after_weights_bytes = 8192ULL * MiB;
        in.engine_charge_bytes  = 11126ULL * MiB;
        in.policy_reserve_bytes = 1024ULL * MiB;
        in.kv_bytes_per_token   = 34816;
        in.resolved_tokens      = 0;
        const auto t = build_tp2_kv_telemetry(in);
        check(t.accounted_bytes == 11126ULL * MiB,
              "naming the reserve must NOT add a second charge (accounted == charge)");
        check(t.policy_reserve_bytes == 1024ULL * MiB &&
                  t.policy_reserve_bytes < t.engine_charge_bytes,
              "reserve reported as a component, strictly smaller than the charge");
        const std::uint64_t delta = t.policy_reserve_bytes / 34816ULL;
        check(delta == 30840ULL,
              "1 GiB / 34,816 B-tok^-1 == +30,840 tokens (the stated removable-reserve prediction)");
    }

    if (failures == 0) { std::printf("OK TP2_KV_TELEMETRY_HOST\n"); return 0; }
    std::printf("FAIL TP2_KV_TELEMETRY_HOST (%d)\n", failures);
    return 1;
}
