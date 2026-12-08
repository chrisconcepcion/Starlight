#pragma once

#include "starlight/ops/linear.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace starlight::ops::detail {

enum class Nvfp4ScaleAccess : std::uint8_t {
    StagedRaw,
    Direct,
};

enum class Nvfp4CodeCache : std::uint8_t {
    Default,
    Streaming,
};

enum class Nvfp4SmallTActivationAccess : std::uint8_t {
    PairStream,
    TokenPacked,
    SharedPhase,
};

enum class Nvfp4SmallTBlockOrder : std::uint8_t {
    RowsContiguous,
    TokenTilesContiguous,
};

enum class Nvfp4ActUnpack : std::uint8_t {
    Cvt,
    Shift,
};

template <std::int32_t OutputRows, std::int32_t InputRows>
struct Nvfp4GemvGeometry {
    static_assert(OutputRows > 0 && InputRows > 0);
    static_assert((OutputRows % 128) == 0);
    static_assert((InputRows % 64) == 0);

    static constexpr std::int32_t kOutputRows       = OutputRows;
    static constexpr std::int32_t kInputRows        = InputRows;
    static constexpr std::int32_t kGroupsPerRow     = InputRows / 16;
    static constexpr std::int32_t kScaleTilesPerRow = InputRows / 64;
    static constexpr std::int32_t kCodeBytesPerRow  = InputRows / 2;
};

template <std::int32_t InputRows>
struct Nvfp4ActivationGeometry {
    static_assert(InputRows > 0);
    static_assert((InputRows % 64) == 0);

    static constexpr std::int32_t kInputRows       = InputRows;
    static constexpr std::int32_t kGroupsPerRow    = InputRows / 16;
    static constexpr std::int32_t kCodeBytesPerRow = InputRows / 2;
};

template <int WarpsPerCta, int RowsPerWarp, int ValuesPerLane, int AccumulatorChains,
          Nvfp4ScaleAccess ScaleAccess, Nvfp4CodeCache CodeCache, int MinBlocksPerSm>
struct Nvfp4GemvSchedule {
    static_assert(WarpsPerCta > 0 && WarpsPerCta <= 32);
    static_assert(RowsPerWarp > 0 && RowsPerWarp <= 8);
    static_assert(ValuesPerLane == 8 || ValuesPerLane == 16 || ValuesPerLane == 32);
    static_assert(AccumulatorChains > 0 && (AccumulatorChains & (AccumulatorChains - 1)) == 0);
    static_assert(AccumulatorChains <= ValuesPerLane / 2);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kWarpsPerCta       = WarpsPerCta;
    static constexpr int kRowsPerWarp       = RowsPerWarp;
    static constexpr int kValuesPerLane     = ValuesPerLane;
    static constexpr int kAccumulatorChains = AccumulatorChains;
    static constexpr auto kScaleAccess      = ScaleAccess;
    static constexpr auto kCodeCache        = CodeCache;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr int kThreads           = WarpsPerCta * 32;
    static constexpr int kRowsPerCta        = WarpsPerCta * RowsPerWarp;
    static constexpr int kPairsPerLane      = ValuesPerLane / 2;
};

template <int WarpsPerCta, int WarpsPerRow, int RowsPerWarp, int ValuesPerLane, int TokenTile,
          int AccumulatorChains, Nvfp4SmallTActivationAccess ActivationAccess,
          Nvfp4ScaleAccess ScaleAccess, Nvfp4CodeCache CodeCache, int PhaseUnroll,
          Nvfp4SmallTBlockOrder BlockOrder, int MinBlocksPerSm,
          Nvfp4ActUnpack ActUnpack = Nvfp4ActUnpack::Cvt>
struct Nvfp4SmallTSchedule {
    static_assert(WarpsPerCta > 0 && WarpsPerCta <= 32);
    static_assert(WarpsPerRow > 0 && WarpsPerRow <= WarpsPerCta);
    static_assert((WarpsPerCta % WarpsPerRow) == 0);
    static_assert(RowsPerWarp > 0 && RowsPerWarp <= 8);
    static_assert(ValuesPerLane == 8 || ValuesPerLane == 16 || ValuesPerLane == 32);
    static_assert(TokenTile > 0);
    static_assert(AccumulatorChains > 0 && (AccumulatorChains & (AccumulatorChains - 1)) == 0);
    static_assert(AccumulatorChains <= ValuesPerLane / 2);
    static_assert(PhaseUnroll == 1 || PhaseUnroll == 2 || PhaseUnroll == 4);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kWarpsPerCta       = WarpsPerCta;
    static constexpr int kWarpsPerRow       = WarpsPerRow;
    static constexpr int kRowsPerWarp       = RowsPerWarp;
    static constexpr int kValuesPerLane     = ValuesPerLane;
    static constexpr int kTokenTile         = TokenTile;
    static constexpr int kAccumulatorChains = AccumulatorChains;
    static constexpr auto kActivationAccess = ActivationAccess;
    static constexpr auto kScaleAccess      = ScaleAccess;
    static constexpr auto kCodeCache        = CodeCache;
    static constexpr int kPhaseUnroll       = PhaseUnroll;
    static constexpr auto kBlockOrder       = BlockOrder;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr auto kActUnpack        = ActUnpack;
    static constexpr int kThreads           = WarpsPerCta * 32;
    static constexpr int kRowGroupsPerCta   = WarpsPerCta / WarpsPerRow;
    static constexpr int kRowsPerCta        = kRowGroupsPerCta * RowsPerWarp;
    static constexpr int kPairsPerLane      = ValuesPerLane / 2;
};

template <class Schedule, Nvfp4ActUnpack ActUnpack>
using Nvfp4WithActUnpack =
    Nvfp4SmallTSchedule<Schedule::kWarpsPerCta, Schedule::kWarpsPerRow, Schedule::kRowsPerWarp,
                        Schedule::kValuesPerLane, Schedule::kTokenTile, Schedule::kAccumulatorChains,
                        Schedule::kActivationAccess, Schedule::kScaleAccess, Schedule::kCodeCache,
                        Schedule::kPhaseUnroll, Schedule::kBlockOrder, Schedule::kMinBlocksPerSm, ActUnpack>;

inline bool nvfp4_act_unpack_cvt_pinned() {
    const char* v = std::getenv("STARLIGHT_NVFP4_ACT_UNPACK");
    return v != nullptr && std::strcmp(v, "cvt") == 0;
}

template <class Production, class Launch>
inline void nvfp4_with_unpack_arm(Launch&& launch) {
    if constexpr (Production::kActUnpack == Nvfp4ActUnpack::Shift) {
        if (nvfp4_act_unpack_cvt_pinned()) {
            launch(std::type_identity<Nvfp4WithActUnpack<Production, Nvfp4ActUnpack::Cvt>>{});
            return;
        }
    }
    launch(std::type_identity<Production>{});
}

using Nvfp4AttnInputGeometry     = Nvfp4GemvGeometry<14336, 5120>;
using Nvfp4GdnInputGeometry      = Nvfp4GemvGeometry<16384, 5120>;
using Nvfp4GdnKGeometry          = Nvfp4GemvGeometry<1024, 5120>;
using Nvfp4MlpGateUpGeometry     = Nvfp4GemvGeometry<34816, 5120>;
using Nvfp4Residual6144Geometry  = Nvfp4GemvGeometry<5120, 6144>;
using Nvfp4Residual17408Geometry = Nvfp4GemvGeometry<5120, 17408>;
using Nvfp4ValueZGeometry        = Nvfp4GemvGeometry<6144, 5120>;
using Nvfp4GdnKLocalGeometry     = Nvfp4GemvGeometry<512, 5120>;
using Nvfp4ValueZLocalGeometry   = Nvfp4GemvGeometry<3072, 5120>;

using Nvfp4AttnInputLocalGeometry     = Nvfp4GemvGeometry<7168, 5120>;
using Nvfp4GdnInputLocalGeometry      = Nvfp4GemvGeometry<8192, 5120>;
using Nvfp4MlpGateUpLocalGeometry     = Nvfp4GemvGeometry<17408, 5120>;
using Nvfp4Residual6144LocalGeometry  = Nvfp4GemvGeometry<5120, 3072>;
using Nvfp4Residual17408LocalGeometry = Nvfp4GemvGeometry<5120, 8704>;
using Nvfp4MtpInputProjectionGeometry = Nvfp4GemvGeometry<5120, 10240>;
using Nvfp4MtpQPartGeometry  = Nvfp4GemvGeometry<3072, 5120>;
using Nvfp4MtpKvPartGeometry = Nvfp4GemvGeometry<512, 5120>;
using Nvfp4OutputHeadGeometry      = Nvfp4GemvGeometry<141312, 5120>;
using Nvfp4OutputHeadLocalGeometry = Nvfp4GemvGeometry<70656, 5120>;
using Nvfp4OutputHeadFullGeometry = Nvfp4GemvGeometry<248320, 5120>;
using Nvfp4OutputHeadFullLocalGeometry = Nvfp4GemvGeometry<124160, 5120>;
using Nvfp4DraftHeadGeometry = Nvfp4GemvGeometry<131072, 5120>;

using Nvfp4Activation5120Geometry  = Nvfp4ActivationGeometry<5120>;
using Nvfp4Activation6144Geometry  = Nvfp4ActivationGeometry<6144>;
using Nvfp4Activation17408Geometry = Nvfp4ActivationGeometry<17408>;
using Nvfp4Activation3072Geometry  = Nvfp4ActivationGeometry<3072>;
using Nvfp4Activation8704Geometry  = Nvfp4ActivationGeometry<8704>;

enum class Nvfp4Problem : std::uint8_t {
    AttnInput,
    GdnInput,
    GdnK,
    MlpGateUp,
    ValueZ,
    GdnKLocal,
    ValueZLocal,
    OutputHeadFullLocal,
    Residual6144,
    Residual17408,
    AttnInputLocal,
    GdnInputLocal,
    MlpGateUpLocal,
    Residual6144Local,
    Residual17408Local,
    MtpInputProjection,
    MtpQPart,
    MtpKvPart,
    OutputHead,
    OutputHeadLocal,
    OutputHeadFull,
    DraftHead,
    Nvfp4ProblemSentinel,
};

enum class Nvfp4LinearRoute : std::uint8_t {
    A16,
    W4A4,
};

inline Nvfp4LinearRoute resolve_nvfp4_route(Nvfp4Problem problem, LinearPolicy policy,
                                            std::int32_t tokens) {
    static_assert(static_cast<int>(Nvfp4Problem::Nvfp4ProblemSentinel) == 22,
                  "new Nvfp4Problem value: add the route arm here AND an arm (or throw) in "
                  "launch_nvfp4_decode / launch_nvfp4_small_t / launch_nvfp4_w4a4 / "
                  "launch_nvfp4_w4a4_tma_linear");
    if (policy == LinearPolicy::A16Only) { return Nvfp4LinearRoute::A16; }
    if (policy != LinearPolicy::AllowA4) {
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    }
    switch (problem) {
    case Nvfp4Problem::AttnInput:
    case Nvfp4Problem::AttnInputLocal:
        return tokens >= 4 ? Nvfp4LinearRoute::W4A4 : Nvfp4LinearRoute::A16;
    case Nvfp4Problem::GdnInput:
    case Nvfp4Problem::GdnInputLocal:
        return Nvfp4LinearRoute::W4A4;
    case Nvfp4Problem::GdnK:
    case Nvfp4Problem::ValueZ:
    case Nvfp4Problem::GdnKLocal:
    case Nvfp4Problem::ValueZLocal:
        return Nvfp4LinearRoute::A16;
    case Nvfp4Problem::MlpGateUp:
    case Nvfp4Problem::MlpGateUpLocal:
        return tokens >= 5 ? Nvfp4LinearRoute::W4A4 : Nvfp4LinearRoute::A16;
    case Nvfp4Problem::Residual6144:
    case Nvfp4Problem::Residual6144Local:
    case Nvfp4Problem::Residual17408:
    case Nvfp4Problem::Residual17408Local:
    case Nvfp4Problem::OutputHead:
    case Nvfp4Problem::OutputHeadLocal:
    case Nvfp4Problem::OutputHeadFull:
    case Nvfp4Problem::OutputHeadFullLocal:
    case Nvfp4Problem::DraftHead:
        return tokens >= 8 ? Nvfp4LinearRoute::W4A4 : Nvfp4LinearRoute::A16;
    case Nvfp4Problem::MtpInputProjection:
        return Nvfp4LinearRoute::A16;
    case Nvfp4Problem::MtpQPart:
    case Nvfp4Problem::MtpKvPart:
        return Nvfp4LinearRoute::A16;
    default:
        throw std::invalid_argument("nvfp4 linear: unhandled problem (route table)");
    }
}

inline constexpr bool is_nvfp4_linear_problem(std::int32_t output_rows, std::int32_t input_rows) {
    return (output_rows == Nvfp4AttnInputGeometry::kOutputRows &&
            input_rows == Nvfp4AttnInputGeometry::kInputRows) ||
           (output_rows == Nvfp4GdnInputGeometry::kOutputRows &&
            input_rows == Nvfp4GdnInputGeometry::kInputRows) ||
           (output_rows == Nvfp4GdnKGeometry::kOutputRows &&
            input_rows == Nvfp4GdnKGeometry::kInputRows) ||
           (output_rows == Nvfp4ValueZGeometry::kOutputRows &&
            input_rows == Nvfp4ValueZGeometry::kInputRows) ||
           (output_rows == Nvfp4GdnKLocalGeometry::kOutputRows &&
            input_rows == Nvfp4GdnKLocalGeometry::kInputRows) ||
           (output_rows == Nvfp4ValueZLocalGeometry::kOutputRows &&
            input_rows == Nvfp4ValueZLocalGeometry::kInputRows) ||
           (output_rows == Nvfp4MlpGateUpGeometry::kOutputRows &&
            input_rows == Nvfp4MlpGateUpGeometry::kInputRows) ||
           (output_rows == Nvfp4Residual6144Geometry::kOutputRows &&
            input_rows == Nvfp4Residual6144Geometry::kInputRows) ||
           (output_rows == Nvfp4Residual17408Geometry::kOutputRows &&
            input_rows == Nvfp4Residual17408Geometry::kInputRows) ||
           (output_rows == Nvfp4AttnInputLocalGeometry::kOutputRows &&
            input_rows == Nvfp4AttnInputLocalGeometry::kInputRows) ||
           (output_rows == Nvfp4GdnInputLocalGeometry::kOutputRows &&
            input_rows == Nvfp4GdnInputLocalGeometry::kInputRows) ||
           (output_rows == Nvfp4MlpGateUpLocalGeometry::kOutputRows &&
            input_rows == Nvfp4MlpGateUpLocalGeometry::kInputRows) ||
           (output_rows == Nvfp4Residual6144LocalGeometry::kOutputRows &&
            input_rows == Nvfp4Residual6144LocalGeometry::kInputRows) ||
           (output_rows == Nvfp4Residual17408LocalGeometry::kOutputRows &&
            input_rows == Nvfp4Residual17408LocalGeometry::kInputRows) ||
           (output_rows == Nvfp4MtpInputProjectionGeometry::kOutputRows &&
            input_rows == Nvfp4MtpInputProjectionGeometry::kInputRows) ||
           (output_rows == Nvfp4MtpQPartGeometry::kOutputRows &&
            input_rows == Nvfp4MtpQPartGeometry::kInputRows) ||
            (output_rows == Nvfp4MtpKvPartGeometry::kOutputRows &&
             input_rows == Nvfp4MtpKvPartGeometry::kInputRows) ||
            (output_rows == Nvfp4OutputHeadGeometry::kOutputRows &&
             input_rows == Nvfp4OutputHeadGeometry::kInputRows) ||
            (output_rows == Nvfp4OutputHeadLocalGeometry::kOutputRows &&
             input_rows == Nvfp4OutputHeadLocalGeometry::kInputRows) ||
            (output_rows == Nvfp4OutputHeadFullGeometry::kOutputRows &&
             input_rows == Nvfp4OutputHeadFullGeometry::kInputRows) ||
            (output_rows == Nvfp4OutputHeadFullLocalGeometry::kOutputRows &&
             input_rows == Nvfp4OutputHeadFullLocalGeometry::kInputRows) ||
            (output_rows == Nvfp4DraftHeadGeometry::kOutputRows &&
             input_rows == Nvfp4DraftHeadGeometry::kInputRows);
}

inline Nvfp4Problem resolve_nvfp4_problem(std::int32_t output_rows, std::int32_t input_rows) {
    if (output_rows == Nvfp4AttnInputGeometry::kOutputRows &&
        input_rows == Nvfp4AttnInputGeometry::kInputRows) {
        return Nvfp4Problem::AttnInput;
    }
    if (output_rows == Nvfp4GdnInputGeometry::kOutputRows &&
        input_rows == Nvfp4GdnInputGeometry::kInputRows) {
        return Nvfp4Problem::GdnInput;
    }
    if (output_rows == Nvfp4GdnKGeometry::kOutputRows &&
        input_rows == Nvfp4GdnKGeometry::kInputRows) {
        return Nvfp4Problem::GdnK;
    }
    if (output_rows == Nvfp4ValueZGeometry::kOutputRows &&
        input_rows == Nvfp4ValueZGeometry::kInputRows) {
        return Nvfp4Problem::ValueZ;
    }
    if (output_rows == Nvfp4GdnKLocalGeometry::kOutputRows &&
        input_rows == Nvfp4GdnKLocalGeometry::kInputRows) {
        return Nvfp4Problem::GdnKLocal;
    }
    if (output_rows == Nvfp4ValueZLocalGeometry::kOutputRows &&
        input_rows == Nvfp4ValueZLocalGeometry::kInputRows) {
        return Nvfp4Problem::ValueZLocal;
    }
    if (output_rows == Nvfp4MlpGateUpGeometry::kOutputRows &&
        input_rows == Nvfp4MlpGateUpGeometry::kInputRows) {
        return Nvfp4Problem::MlpGateUp;
    }
    if (output_rows == Nvfp4Residual6144Geometry::kOutputRows &&
        input_rows == Nvfp4Residual6144Geometry::kInputRows) {
        return Nvfp4Problem::Residual6144;
    }
    if (output_rows == Nvfp4Residual17408Geometry::kOutputRows &&
        input_rows == Nvfp4Residual17408Geometry::kInputRows) {
        return Nvfp4Problem::Residual17408;
    }
    if (output_rows == Nvfp4AttnInputLocalGeometry::kOutputRows &&
        input_rows == Nvfp4AttnInputLocalGeometry::kInputRows) {
        return Nvfp4Problem::AttnInputLocal;
    }
    if (output_rows == Nvfp4GdnInputLocalGeometry::kOutputRows &&
        input_rows == Nvfp4GdnInputLocalGeometry::kInputRows) {
        return Nvfp4Problem::GdnInputLocal;
    }
    if (output_rows == Nvfp4MlpGateUpLocalGeometry::kOutputRows &&
        input_rows == Nvfp4MlpGateUpLocalGeometry::kInputRows) {
        return Nvfp4Problem::MlpGateUpLocal;
    }
    if (output_rows == Nvfp4Residual6144LocalGeometry::kOutputRows &&
        input_rows == Nvfp4Residual6144LocalGeometry::kInputRows) {
        return Nvfp4Problem::Residual6144Local;
    }
    if (output_rows == Nvfp4Residual17408LocalGeometry::kOutputRows &&
        input_rows == Nvfp4Residual17408LocalGeometry::kInputRows) {
        return Nvfp4Problem::Residual17408Local;
    }
    if (output_rows == Nvfp4MtpInputProjectionGeometry::kOutputRows &&
        input_rows == Nvfp4MtpInputProjectionGeometry::kInputRows) {
        return Nvfp4Problem::MtpInputProjection;
    }
    if (output_rows == Nvfp4MtpQPartGeometry::kOutputRows &&
        input_rows == Nvfp4MtpQPartGeometry::kInputRows) {
        return Nvfp4Problem::MtpQPart;
    }
    if (output_rows == Nvfp4MtpKvPartGeometry::kOutputRows &&
        input_rows == Nvfp4MtpKvPartGeometry::kInputRows) {
        return Nvfp4Problem::MtpKvPart;
    }
    if (output_rows == Nvfp4OutputHeadGeometry::kOutputRows &&
        input_rows == Nvfp4OutputHeadGeometry::kInputRows) {
        return Nvfp4Problem::OutputHead;
    }
    if (output_rows == Nvfp4OutputHeadLocalGeometry::kOutputRows &&
        input_rows == Nvfp4OutputHeadLocalGeometry::kInputRows) {
        return Nvfp4Problem::OutputHeadLocal;
    }
    if (output_rows == Nvfp4OutputHeadFullGeometry::kOutputRows &&
        input_rows == Nvfp4OutputHeadFullGeometry::kInputRows) {
        return Nvfp4Problem::OutputHeadFull;
    }
    if (output_rows == Nvfp4OutputHeadFullLocalGeometry::kOutputRows &&
        input_rows == Nvfp4OutputHeadFullLocalGeometry::kInputRows) {
        return Nvfp4Problem::OutputHeadFullLocal;
    }
    if (output_rows == Nvfp4DraftHeadGeometry::kOutputRows &&
        input_rows == Nvfp4DraftHeadGeometry::kInputRows) {
        return Nvfp4Problem::DraftHead;
    }
    throw std::invalid_argument("unsupported NVFP4 problem");
}

template <class Geometry>
struct Nvfp4LinearDecodeProductionSchedule {
    using Type =
        Nvfp4GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
};

inline constexpr std::int32_t kNvfp4FirstSmallT = 2;
inline constexpr std::int32_t kNvfp4LastSmallT  = 32;

template <class Geometry, int ActiveTokens>
struct Nvfp4GenericSmallTSchedule {
    static_assert(ActiveTokens >= kNvfp4FirstSmallT);
    static_assert(ActiveTokens <= kNvfp4LastSmallT);
    static constexpr int kWarpsPerCta   = ActiveTokens >= 17 ? 4 : (ActiveTokens >= 13 ? 16 : 8);
    static constexpr int kValuesPerLane = ActiveTokens >= 17 && ActiveTokens <= 20 ? 8 : 16;
    static constexpr auto kActivationAccess = ActiveTokens <= 4
                                                  ? Nvfp4SmallTActivationAccess::SharedPhase
                                                  : Nvfp4SmallTActivationAccess::TokenPacked;
    using Type =
        Nvfp4SmallTSchedule<kWarpsPerCta, 1, 2, kValuesPerLane, ActiveTokens, 1, kActivationAccess,
                            Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                            Nvfp4SmallTBlockOrder::RowsContiguous, 1>;
};

template <class Geometry, int ActiveTokens>
struct Nvfp4LinearSmallTProductionSchedule : Nvfp4GenericSmallTSchedule<Geometry, ActiveTokens> {};

template <int ActiveTokens>
struct Nvfp4LinearSmallTProductionSchedule<Nvfp4OutputHeadGeometry, ActiveTokens> {
    using Generic = typename Nvfp4GenericSmallTSchedule<Nvfp4OutputHeadGeometry, ActiveTokens>::Type;
    static constexpr bool kTuned = ActiveTokens >= 5 && ActiveTokens <= 8;
    static constexpr auto kUnpack = ActiveTokens >= 4 && ActiveTokens <= 6 ? Nvfp4ActUnpack::Shift : Nvfp4ActUnpack::Cvt;
    using Tuned = Nvfp4SmallTSchedule<4, 1, 4, 16, ActiveTokens, 1, Nvfp4SmallTActivationAccess::TokenPacked,
                                      Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2,
                                      Nvfp4SmallTBlockOrder::RowsContiguous, 1, kUnpack>;
    using Type = std::conditional_t<kTuned, Tuned, Nvfp4WithActUnpack<Generic, kUnpack>>;
};

template <int ActiveTokens>
struct Nvfp4LinearSmallTProductionSchedule<Nvfp4GdnInputGeometry, ActiveTokens> {
    static_assert(ActiveTokens >= kNvfp4FirstSmallT);
    static_assert(ActiveTokens <= kNvfp4LastSmallT);
    static constexpr int kWarpsPerCta       = 4;
    static constexpr int kValuesPerLane     = ActiveTokens >= 17 && ActiveTokens <= 20 ? 8 : 16;
    static constexpr auto kActivationAccess = ActiveTokens == 2
                                                  ? Nvfp4SmallTActivationAccess::SharedPhase
                                                  : Nvfp4SmallTActivationAccess::TokenPacked;
    static constexpr auto kUnpack = ActiveTokens <= 4 ? Nvfp4ActUnpack::Shift : Nvfp4ActUnpack::Cvt;
    using Type =
        Nvfp4SmallTSchedule<kWarpsPerCta, 1, 2, kValuesPerLane, ActiveTokens, 1, kActivationAccess,
                            Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                            Nvfp4SmallTBlockOrder::RowsContiguous, 1, kUnpack>;
};

template <int ActiveTokens>
struct Nvfp4LinearSmallTProductionSchedule<Nvfp4Residual6144Geometry, ActiveTokens> {
    static_assert(ActiveTokens >= kNvfp4FirstSmallT);
    static_assert(ActiveTokens <= kNvfp4LastSmallT);
    static constexpr int kWarpsPerCta   = ActiveTokens <= 16 ? (ActiveTokens >= 14 ? 16 : 4) : 4;
    static constexpr int kValuesPerLane = ActiveTokens >= 17 && ActiveTokens <= 20 ? 8 : 16;
    static constexpr auto kActivationAccess = Nvfp4SmallTActivationAccess::TokenPacked;
    static constexpr auto kUnpack = ActiveTokens <= 4 ? Nvfp4ActUnpack::Shift : Nvfp4ActUnpack::Cvt;
    using Type =
        Nvfp4SmallTSchedule<kWarpsPerCta, 1, 2, kValuesPerLane, ActiveTokens, 1, kActivationAccess,
                            Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                            Nvfp4SmallTBlockOrder::RowsContiguous, 1, kUnpack>;
};

template <int ActiveTokens>
struct Nvfp4LinearSmallTProductionSchedule<Nvfp4Residual17408Geometry, ActiveTokens> {
    static_assert(ActiveTokens >= kNvfp4FirstSmallT);
    static_assert(ActiveTokens <= kNvfp4LastSmallT);
    static constexpr int kWarpsPerCta       = ActiveTokens <= 16 ? (ActiveTokens >= 8 ? 16 : 4) : 4;
    static constexpr int kValuesPerLane     = ActiveTokens >= 17 && ActiveTokens <= 20 ? 8 : 16;
    static constexpr auto kActivationAccess = Nvfp4SmallTActivationAccess::TokenPacked;
    static constexpr auto kUnpack = ActiveTokens <= 4 ? Nvfp4ActUnpack::Shift : Nvfp4ActUnpack::Cvt;
    using Type =
        Nvfp4SmallTSchedule<kWarpsPerCta, 1, 2, kValuesPerLane, ActiveTokens, 1, kActivationAccess,
                            Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                            Nvfp4SmallTBlockOrder::RowsContiguous, 1, kUnpack>;
};

}
