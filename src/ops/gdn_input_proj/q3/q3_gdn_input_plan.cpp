#include "ops/gdn_input_proj/q3/q3_gdn_input_plan.h"

#include "ops/gdn_input_proj/q3/q3_gdn_input_kernels.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr std::int32_t kAnyCols = std::numeric_limits<std::int32_t>::max();

struct ColsSet {
    std::int32_t first;
    std::int32_t last;

    constexpr bool contains(std::int32_t cols) const noexcept {
        return cols >= first && cols <= last;
    }
};

struct RouteSpec {
    ColsSet cols;
    Q3GdnInputScheduleId schedule;
};

constexpr std::array<RouteSpec, 2> kRoutes{{
    {{1, 16}, Q3GdnInputScheduleId::IndependentDirect},
    {{17, kAnyCols}, Q3GdnInputScheduleId::SimtChunked},
}};

constexpr bool catalog_is_closed() noexcept {
    return kRoutes[0].cols.first == 1 && kRoutes[0].cols.last + 1 == kRoutes[1].cols.first &&
           kRoutes[1].cols.last == kAnyCols;
}

static_assert(catalog_is_closed(), "Q3 GDN input routes must be exact and closed");

bool supported_shape(const Q3GdnInputProblem& problem) noexcept {
    return problem.input_rows == 5120 && problem.qk_rows == 4096 &&
           problem.value_z_rows == 12288 && problem.qkv_rows == 10240 && problem.z_rows == 6144 &&
           problem.padded_k == 5120;
}

}

const char* q3_gdn_input_schedule_name(Q3GdnInputScheduleId schedule) noexcept {
    switch (schedule) {
    case Q3GdnInputScheduleId::IndependentDirect:
        return "gdn_input_proj.q3.independent_direct";
    case Q3GdnInputScheduleId::SimtChunked:
        return "gdn_input_proj.q3.simt_chunked.correctness_class";
    }
    return "gdn_input_proj.q3.unknown";
}

bool q3_gdn_input_admits(const Q3GdnInputProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols >= 1;
}

Q3GdnInputPlan q3_gdn_input_resolve_plan(const Q3GdnInputProblem& problem) {
    if (!q3_gdn_input_admits(problem)) {
        throw std::invalid_argument(
            "Q3 GDN input: exact problem or column count is not admitted");
    }

    for (const RouteSpec& route : kRoutes) {
        if (!route.cols.contains(problem.cols)) { continue; }
        return {route.schedule};
    }
    throw std::logic_error("Q3 GDN input: admitted problem has no covering route");
}

void q3_gdn_input_execute_plan(const Q3GdnInputPlan& plan, const Tensor& x,
                               const Weight& qk_weight, const Weight& value_z_weight,
                               Tensor& qkv, Tensor& z, cudaStream_t stream,
                               WorkspaceArena* workspace) {
    const Q3GdnInputProblem problem{x.ne[0],   qk_weight.n, value_z_weight.n,
                                    qkv.ne[0], z.ne[0],     qk_weight.padded_shape[1],
                                    x.ne[1]};
    const Q3GdnInputPlan resolved = q3_gdn_input_resolve_plan(problem);
    if (resolved.schedule != plan.schedule) {
        throw std::invalid_argument("Q3 GDN input: plan does not match exact problem");
    }

    switch (plan.schedule) {
    case Q3GdnInputScheduleId::IndependentDirect: {
        Tensor qk    = qkv.slice(0, 0, problem.qk_rows);
        Tensor value = qkv.slice(0, problem.qk_rows, problem.z_rows);
        q3_gdn_input_independent_launch(x, qk_weight, value_z_weight, qk, value, z, stream,
                                        workspace);
        return;
    }
    case Q3GdnInputScheduleId::SimtChunked:
        q3_gdn_input_simt_launch(x, qk_weight, value_z_weight, qkv, z, stream, workspace);
        return;
    }
    throw std::logic_error("Q3 GDN input: unknown schedule");
}

void q3_gdn_input_dispatch(const Tensor& x, const Weight& qk_weight,
                           const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                           cudaStream_t stream, WorkspaceArena* workspace) {
    const Q3GdnInputProblem problem{x.ne[0],   qk_weight.n, value_z_weight.n,
                                    qkv.ne[0], z.ne[0],     qk_weight.padded_shape[1],
                                    x.ne[1]};
    const Q3GdnInputPlan plan = q3_gdn_input_resolve_plan(problem);
    q3_gdn_input_execute_plan(plan, x, qk_weight, value_z_weight, qkv, z, stream, workspace);
}

}
