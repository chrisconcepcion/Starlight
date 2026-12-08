#include "ops/linear/nvfp4/nvfp4_launch.h"

#include "core/device.h"
#include "core/route_print.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_small_t.cuh"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace starlight::ops::detail {
namespace {

using Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

template <class Geometry, int ActiveTokens>
void launch_exact_split(const Tensor& x, const Weight& weight, Tensor& out_hi, Tensor& out_lo,
                        cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kBlocks     = (Geometry::kOutputRows / Schedule::kRowsPerCta) * kTokenTiles;

    const Nvfp4SplitOutputBf16<ActiveTokens> output{
        static_cast<__nv_bfloat16*>(out_hi.data), static_cast<__nv_bfloat16*>(out_lo.data),
        Geometry::kOutputRows};
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
            Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

inline bool nvfp4_small_t_generic_pinned() {
    const char* v = std::getenv("STARLIGHT_NVFP4_SMALL_T_SCHEDULE");
    return v != nullptr && std::strcmp(v, "generic") == 0;
}

template <class Geometry, int ActiveTokens, class Schedule>
void launch_exact_with(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);

template <class Geometry, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Production = typename Nvfp4LinearSmallTProductionSchedule<Geometry, ActiveTokens>::Type;
    using Generic    = typename Nvfp4GenericSmallTSchedule<Geometry, ActiveTokens>::Type;
    if constexpr (!std::is_same_v<Production, Generic>) {
        constexpr bool kShift     = Production::kActUnpack == Nvfp4ActUnpack::Shift;
        const bool generic_pinned = nvfp4_small_t_generic_pinned();
        const bool cvt_pinned     = kShift && nvfp4_act_unpack_cvt_pinned();
        const char* unpack = generic_pinned || !kShift ? "cvt" : (cvt_pinned ? "cvt(pinned)" : "shift");
        starlight::route_print_once(
            "nvfp4 small_t %dx%d T=%d: schedule=%s unpack=%s (warps=%d rows_per_warp=%d phase_unroll=%d)",
            Geometry::kOutputRows, Geometry::kInputRows, ActiveTokens,
            generic_pinned ? "generic(pinned)" : "tuned", unpack,
            generic_pinned ? Generic::kWarpsPerCta : Production::kWarpsPerCta,
            generic_pinned ? Generic::kRowsPerWarp : Production::kRowsPerWarp,
            generic_pinned ? Generic::kPhaseUnroll : Production::kPhaseUnroll);
        if (generic_pinned) {
            launch_exact_with<Geometry, ActiveTokens, Generic>(x, weight, out, stream);
            return;
        }
    }
    nvfp4_with_unpack_arm<Production>([&](auto schedule) {
        launch_exact_with<Geometry, ActiveTokens, typename decltype(schedule)::type>(x, weight, out,
                                                                                     stream);
    });
}

template <class Geometry, int ActiveTokens, class Schedule>
void launch_exact_with(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr int kTokenTiles = (ActiveTokens + Schedule::kTokenTile - 1) / Schedule::kTokenTile;
    constexpr int kBlocks     = (Geometry::kOutputRows / Schedule::kRowsPerCta) * kTokenTiles;

    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                       Geometry::kOutputRows};
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_small_t_kernel<Geometry, ActiveTokens, Schedule>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
            Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, kNvfp4FirstSmallT + static_cast<int>(Offsets)>...};
}

using SplitLaunch = void (*)(const Tensor&, const Weight&, Tensor&, Tensor&, cudaStream_t);

template <class Geometry, std::size_t... Offsets>
constexpr auto make_launchers_split(std::index_sequence<Offsets...>) {
    return std::array<SplitLaunch, sizeof...(Offsets)>{
        &launch_exact_split<Geometry, kNvfp4FirstSmallT + static_cast<int>(Offsets)>...};
}

template <class Geometry>
const auto& launchers_split() {
    static constexpr auto kLaunchers = make_launchers_split<Geometry>(
        std::make_index_sequence<kNvfp4LastSmallT - kNvfp4FirstSmallT + 1>{});
    return kLaunchers;
}

template <class Geometry>
const auto& launchers() {
    static constexpr auto kLaunchers = make_launchers<Geometry>(
        std::make_index_sequence<kNvfp4LastSmallT - kNvfp4FirstSmallT + 1>{});
    return kLaunchers;
}

}

void launch_nvfp4_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (try_nvfp4_small_t_mma(x, weight, out, stream)) { return; }
    const std::size_t index = static_cast<std::size_t>(x.ne[1] - kNvfp4FirstSmallT);
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::AttnInput:
        launchers<Nvfp4AttnInputGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInput:
        launchers<Nvfp4GdnInputGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnK:
        launchers<Nvfp4GdnKGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::ValueZ:
        launchers<Nvfp4ValueZGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnKLocal:
        launchers<Nvfp4GdnKLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::ValueZLocal:
        launchers<Nvfp4ValueZLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUp:
        launchers<Nvfp4MlpGateUpGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144:
        launchers<Nvfp4Residual6144Geometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launchers<Nvfp4Residual17408Geometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::AttnInputLocal:
        launchers<Nvfp4AttnInputLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInputLocal:
        launchers<Nvfp4GdnInputLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUpLocal:
        launchers<Nvfp4MlpGateUpLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144Local:
        launchers<Nvfp4Residual6144LocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408Local:
        launchers<Nvfp4Residual17408LocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpInputProjection:
        launchers<Nvfp4MtpInputProjectionGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpQPart:
        launchers<Nvfp4MtpQPartGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpKvPart:
        launchers<Nvfp4MtpKvPartGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHead:
        launchers<Nvfp4OutputHeadGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHeadLocal:
        launchers<Nvfp4OutputHeadLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHeadFull:
        launchers<Nvfp4OutputHeadFullGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHeadFullLocal:
        launchers<Nvfp4OutputHeadFullLocalGeometry>()[index](x, weight, out, stream);
        return;
    case Nvfp4Problem::DraftHead:
        launchers<Nvfp4DraftHeadGeometry>()[index](x, weight, out, stream);
        return;
    default:
        throw std::invalid_argument(
            "nvfp4 linear small_t: unhandled Nvfp4Problem value (window-#7 silent-no-op class)");
    }
}

void launch_nvfp4_small_t_split(const Tensor& x, const Weight& weight, Tensor& out_hi,
                                Tensor& out_lo, cudaStream_t stream) {
    if (try_nvfp4_small_t_mma_split(x, weight, out_hi, out_lo, stream)) { return; }
    const std::size_t index = static_cast<std::size_t>(x.ne[1] - kNvfp4FirstSmallT);
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::Residual17408Local:
        launchers_split<Nvfp4Residual17408LocalGeometry>()[index](x, weight, out_hi, out_lo,
                                                                  stream);
        return;
    default:
        throw std::invalid_argument(
            "nvfp4 small_t split: problem not registered (§24 arms the TP2 down shard only)");
    }
}

}
