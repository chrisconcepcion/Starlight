#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"

#include "core/layout.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_config.h"

#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr std::int32_t kFp8GdnChannels = 10240;

enum class Fp8GdnConvScheduleId : std::uint8_t {
    FusedA16,
    MaterializedA16,
    MaterializedA8,
};

struct Fp8GdnConvPlan {
    Fp8GdnConvScheduleId schedule;
};

void require_fp8_gdn_policy(LinearPolicy policy, const char* operation) {
    if (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA8) {
        throw std::invalid_argument(std::string(operation) + " admits only A16 or A8");
    }
}

Fp8GdnConvPlan fp8_gdn_b1_a16_plan(std::int32_t width) {
    const bool fused = width <= 3 || (width >= 7 && width <= 10);
    return {fused ? Fp8GdnConvScheduleId::FusedA16 : Fp8GdnConvScheduleId::MaterializedA16};
}

bool fp8_gdn_materialized(Fp8GdnConvPlan plan) {
    return plan.schedule != Fp8GdnConvScheduleId::FusedA16;
}

Fp8GdnConvPlan fp8_gdn_snapshot_resolve_plan(LinearPolicy policy, std::int32_t width,
                                             std::int32_t batch_size) {
    require_fp8_gdn_policy(policy, "HIP FP8 GDN snapshot");
    if (width <= 0 || batch_size <= 0 || batch_size > 8 || (batch_size > 1 && width > 16)) {
        throw std::invalid_argument("HIP FP8 GDN snapshot: invalid B/W domain");
    }
    if (batch_size == 1) {
        if (policy == LinearPolicy::AllowA8 && width >= 10) {
            return {Fp8GdnConvScheduleId::MaterializedA8};
        }
        return fp8_gdn_b1_a16_plan(width);
    }
    if (policy == LinearPolicy::AllowA8 && width * batch_size >= 9) {
        return {Fp8GdnConvScheduleId::MaterializedA8};
    }
    return {Fp8GdnConvScheduleId::MaterializedA16};
}

Fp8GdnConvPlan fp8_gdn_record_resolve_plan(LinearPolicy policy, std::int32_t width,
                                           std::int32_t batch_size) {
    require_fp8_gdn_policy(policy, "HIP FP8 GDN record");
    if (width < 2 || width > 16 || batch_size <= 0 || batch_size > 8) {
        throw std::invalid_argument("HIP FP8 GDN record: invalid B/W domain");
    }
    if (batch_size == 1) {
        if (policy == LinearPolicy::AllowA8 && width >= 10) {
            return {Fp8GdnConvScheduleId::MaterializedA8};
        }
        return fp8_gdn_b1_a16_plan(width);
    }
    if (policy == LinearPolicy::AllowA8 && width * batch_size >= 8) {
        return {Fp8GdnConvScheduleId::MaterializedA8};
    }
    return {Fp8GdnConvScheduleId::MaterializedA16};
}

template <class Allocator>
void allocate_fp8_gdn_projected(Allocator& allocator, std::int32_t columns) {
    (void)allocator.alloc(DType::BF16, {kFp8GdnChannels, columns}, 256);
}

std::size_t fp8_gdn_snapshot_capacity(Fp8GdnConvPlan maximum_plan,
                                      std::int32_t materialized_columns,
                                      std::int32_t maximum_columns) {
    if (materialized_columns == 0) { return 0; }
    WorkspaceLayoutBuilder layout;
    allocate_fp8_gdn_projected(layout, materialized_columns);
    if (maximum_plan.schedule == Fp8GdnConvScheduleId::MaterializedA8) {
        (void)allocate_fp8_a8_workspace(layout, maximum_columns, Fp8GdnInputGeometry::kInputRows);
    }
    return layout.peak_bytes(1);
}

std::size_t fp8_gdn_record_capacity(Fp8GdnConvPlan plan, std::int32_t aggregate_columns) {
    if (plan.schedule != Fp8GdnConvScheduleId::MaterializedA8) { return 0; }
    return fp8_a8_workspace_capacity_bytes(aggregate_columns, Fp8GdnInputGeometry::kInputRows);
}

}

std::size_t fp8_gdn_input_workspace_capacity_bytes(LinearPolicy policy, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("HIP FP8 gdn_input workspace: invalid token interval");
    }
    if (policy == LinearPolicy::A16Only) { return 0; }
    if (policy != LinearPolicy::AllowA8) {
        throw std::invalid_argument("HIP FP8 gdn_input workspace: unsupported policy");
    }
    return max_tokens >= 8 ? fp8_a8_workspace_capacity_bytes(max_tokens,
                                                             Fp8GdnInputGeometry::kInputRows)
                           : 0;
}

std::size_t fp8_gdn_snapshot_workspace_capacity_bytes(LinearPolicy policy, std::int32_t batch_size,
                                                      std::int32_t min_width,
                                                      std::int32_t max_width) {
    if (min_width <= 0 || max_width < min_width) {
        throw std::invalid_argument("HIP FP8 GDN snapshot workspace: invalid width interval");
    }
    (void)fp8_gdn_snapshot_resolve_plan(policy, min_width, batch_size);
    const Fp8GdnConvPlan maximum = fp8_gdn_snapshot_resolve_plan(policy, max_width, batch_size);
    std::int32_t largest_materialized_width = 0;
    if (batch_size > 1 || max_width > kFp8LinearSmallTMax<Fp8GdnInputGeometry>) {
        largest_materialized_width = max_width;
    } else {
        for (std::int32_t width = min_width; width <= max_width; ++width) {
            if (fp8_gdn_materialized(fp8_gdn_snapshot_resolve_plan(policy, width, batch_size))) {
                largest_materialized_width = width;
            }
        }
    }
    return fp8_gdn_snapshot_capacity(maximum, batch_size * largest_materialized_width,
                                     batch_size * max_width);
}

std::size_t fp8_gdn_record_workspace_capacity_bytes(LinearPolicy policy, std::int32_t batch_size,
                                                    std::int32_t min_width,
                                                    std::int32_t max_width) {
    if (min_width < 2 || max_width < min_width) {
        throw std::invalid_argument("HIP FP8 GDN record workspace: invalid width interval");
    }
    (void)fp8_gdn_record_resolve_plan(policy, min_width, batch_size);
    const Fp8GdnConvPlan maximum = fp8_gdn_record_resolve_plan(policy, max_width, batch_size);
    return fp8_gdn_record_capacity(maximum, batch_size * max_width);
}

void fp8_gdn_input_dispatch(const Tensor&, const Weight&, Tensor&, Tensor&, LinearPolicy,
                            WorkspaceArena*, GpuStream) {
    throw std::runtime_error("HIP FP8 gdn_input dispatch is unsupported for this build profile");
}

void fp8_gdn_snapshot_dispatch(const Tensor&, const Weight&, const Tensor&, Tensor&, const Tensor&,
                               const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                               LinearPolicy, WorkspaceArena&, GpuStream) {
    throw std::runtime_error("HIP FP8 gdn snapshot is unsupported for this build profile");
}

void fp8_gdn_record_dispatch(const Tensor&, const Weight&, const Tensor&, const Tensor&,
                             const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                             Tensor&, LinearPolicy, WorkspaceArena&, GpuStream) {
    throw std::runtime_error("HIP FP8 gdn record is unsupported for this build profile");
}

}
