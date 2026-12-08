#include "core/device.h"
#include "product/speculative_options.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#define STARLIGHT_QWEN36_VARIANT    ::starlight::targets::qwen3_6_27b::detail::Variant
#define STARLIGHT_QWEN36_RUNTIME_NS qwen3_6_27b_runtime
#include "targets/qwen3_6/impl/runtime/layouts.h"

#include <starlight/targets/qwen3_6_27b/package.h>
#include <starlight/targets/qwen3_6_35b_a3b/package.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using Variant  = starlight::targets::qwen3_6_27b::detail::Variant;
using WeightsProfile = starlight::targets::qwen3_6_27b::detail::WeightsProfile;
using RuntimeModelView = starlight::targets::qwen3_6_27b::detail::RuntimeModelView;

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++failures;
        return;
    }
    std::cout << "  ok: " << msg << '\n';
}

template <typename Fn>
bool throws_with(Fn&& fn, const std::string& needle) {
    try {
        fn();
    } catch (const std::invalid_argument& error) {
        return std::string(error.what()).find(needle) != std::string::npos;
    } catch (const std::logic_error& error) {
        return std::string(error.what()).find(needle) != std::string::npos;
    }
    return false;
}

const char* backend_name_guard(starlight::SpeculativeBackend backend) {
    switch (backend) {
    case starlight::SpeculativeBackend::None:
        return "none";
    case starlight::SpeculativeBackend::Mtp:
        return "mtp";
    case starlight::SpeculativeBackend::DFlash:
        return "dflash";
    case starlight::SpeculativeBackend::DFlash2:
        return "dflash2";
    }
    return "unreachable";
}

struct BackendCase {
    starlight::SpeculativeBackend backend;
    const char* name;
};

constexpr BackendCase kBackends[] = {
    {starlight::SpeculativeBackend::None, "none"},
    {starlight::SpeculativeBackend::Mtp, "mtp"},
    {starlight::SpeculativeBackend::DFlash, "dflash"},
    {starlight::SpeculativeBackend::DFlash2, "dflash2"},
};

int part1_cli_surface() {
    std::cout << "[Part 1] CLI surface: parse / name / validate for EVERY backend\n";
    for (const auto& entry : kBackends) {
        const std::string label = backend_name_guard(entry.backend);
        if (entry.backend == starlight::SpeculativeBackend::None) {
            check(throws_with([] { (void)starlight::product::parse_speculative_backend("none"); },
                              "invalid speculative backend"),
                  "parse has no \"none\" arm (None is the default, not selectable)");
        } else {
            check(starlight::product::parse_speculative_backend(entry.name) == entry.backend,
                  "parse(\"" + std::string(entry.name) + "\") round-trips");
        }
        const char* named = starlight::product::speculative_backend_name(entry.backend);
        check(std::string(named) == entry.name,
              "name(" + label + ") == \"" + entry.name + "\" (request_log + cli labeling)");
        check(std::string(backend_name_guard(entry.backend)) == std::string(named),
              "guard table covers " + label);
    }
    check(throws_with([] { (void)starlight::product::parse_speculative_backend("mtp2"); },
                      "invalid speculative backend"),
          "near-miss string \"mtp2\" is refused");

    starlight::SpeculativeOptions opts;
    opts.backend = starlight::SpeculativeBackend::None;
    check(!throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, ""),
          "None + draft_tokens=0 validates");
    opts.draft_tokens = 1;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); },
                      "--draft-tokens and --lm-head-draft require"),
          "None + draft_tokens>0 refused");

    opts.backend               = starlight::SpeculativeBackend::Mtp;
    opts.draft_tokens          = 3;
    opts.mtp_adaptive          = false;
    opts.mtp_ngram_mod         = false;
    check(!throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, ""),
          "Mtp + draft_tokens=3 validates");
    opts.draft_tokens = 6;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, "[1,5]"),
          "Mtp + draft_tokens=6 refused (non-adaptive window [1,5])");

    opts.backend      = starlight::SpeculativeBackend::DFlash;
    opts.draft_tokens = 15;
    check(!throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, ""),
          "DFlash + draft_tokens=15 validates");
    opts.draft_tokens = 16;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, "[1,15]"),
          "DFlash + draft_tokens=16 refused");

    opts.backend      = starlight::SpeculativeBackend::DFlash2;
    opts.draft_tokens = 7;
    check(!throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, ""),
          "DFlash2 + draft_tokens=7 validates (block 8 -> 7 draft positions)");
    opts.draft_tokens = 8;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, "[1,7]"),
          "DFlash2 + draft_tokens=8 refused (n_max=7 semantics)");
    opts.draft_tokens = 0;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); }, "[1,7]"),
          "DFlash2 + draft_tokens=0 refused");
    opts.draft_tokens  = 3;
    opts.mtp_adaptive  = true;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); },
                      "does not support --mtp-adaptive"),
          "DFlash2 + mtp_adaptive refused (MTP-only machinery)");
    opts.mtp_adaptive = false;
    opts.mtp_ngram_mod = true;
    check(throws_with([&] { starlight::product::validate_speculative_cli_options(opts); },
                      "does not support"),
          "DFlash2 + mtp_ngram_mod refused");
    opts.mtp_ngram_mod = false;
    return failures == 0 ? 0 : 1;
}

int part2_runtime_wired_state() {
    std::cout << "[Part 2] 27B runtime wired state per backend (make_sequence_planner)\n";
    starlight::DeviceContext device(0);
    for (const auto& entry : kBackends) {
        starlight::EngineOptions options;
        options.max_context    = 128;
        options.kv_capacity    = starlight::KvCapacityPolicy::explicit_capacity(128);
        options.prefill_chunk  = 128;
        options.use_cuda_graph = false;
        options.speculative.backend = entry.backend;
        options.speculative.draft_tokens = entry.backend == starlight::SpeculativeBackend::None
                                               ? 0
                                               : 1;
        const std::string label = entry.name;
        if (entry.backend == starlight::SpeculativeBackend::None ||
            entry.backend == starlight::SpeculativeBackend::Mtp ||
            entry.backend == starlight::SpeculativeBackend::DFlash2) {
            bool built = false;
            try {
                (void)starlight::targets::qwen3_6_27b::Package::make_sequence_planner(
                    device, options, starlight::targets::qwen3_6_27b::detail::WeightsProfile::
                                         Qwen36GroupwiseInt,
                    248320u);
                built = true;
            } catch (const std::exception& error) {
                std::cerr << "  planner threw for " << label << ": " << error.what() << '\n';
            }
            check(built, label + " builds a planner (wired)");
        } else {
            const std::string needle = "DFlash is not supported by this target";
            check(throws_with(
                      [&] {
                          (void)starlight::targets::qwen3_6_27b::Package::make_sequence_planner(
                              device, options,
                              starlight::targets::qwen3_6_27b::detail::WeightsProfile::
                                  Qwen36GroupwiseInt,
                              248320u);
                      },
                      needle),
                  label + " fails loudly on 27B (\"" + needle + "\")");
        }
    }

    {
        starlight::EngineOptions options;
        options.max_context    = 128;
        options.kv_capacity    = starlight::KvCapacityPolicy::explicit_capacity(128);
        options.prefill_chunk  = 128;
        options.use_cuda_graph = false;
        options.speculative.backend      = starlight::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 1;
        check(throws_with(
                  [&] {
                      (void)starlight::targets::qwen3_6_35b_a3b::Package::make_sequence_planner(
                          device, options,
                          starlight::targets::qwen3_6_35b_a3b::detail::WeightsProfile::GroupwiseInt,
                          248320u);
                  },
                  "DFlash2 is not supported by this target"),
              "DFlash2 fails loudly on the 35B zero-struct target (per-target ceiling gate)");
    }

    return failures == 0 ? 0 : 1;
}

int part3_program_impl_io_guard() {
    std::cout << "[Part 3] program_impl drafter-bound gate (hand-built DFlash2 plan)\n";
    starlight::DeviceContext device(0);
    auto impl = std::make_unique<
        starlight::targets::qwen3_6::detail::SequencePlanImpl<Variant>>();
    impl->weights_profile =
        starlight::targets::qwen3_6_27b::detail::WeightsProfile::Qwen36GroupwiseInt;
    impl->speculative_backend = starlight::SpeculativeBackend::DFlash2;

    const auto weights_profile = impl->weights_profile;
    starlight::targets::qwen3_6_27b::detail::RuntimeModelView empty_model;

    check(throws_with(
              [&] {
                  std::cout << "  step: entering create_program\n" << std::flush;
                  try {
                      (void)starlight::targets::qwen3_6::create_program<Variant>(
                          empty_model, weights_profile,
                          starlight::targets::qwen3_6::SequencePlan<Variant>(std::move(impl)),
                          device);
                      std::cout << "  step: create_program RETURNED (no throw!)\n" << std::flush;
                  } catch (const std::exception& error) {
                      std::cout << "  step: create_program threw: " << error.what() << "\n"
                                << std::flush;
                      throw;
                  }
              },
              "DFlash2 backend requires a sidecar-bound model view (--dflash2-sidecar)"),
          "hand-built DFlash2 plan with no bound drafter fails LOUDLY in program_impl (pinned msg)");
    return failures == 0 ? 0 : 1;
}

}

int main() {
    if (const int rc = part1_cli_surface(); rc != 0) { return rc; }
    try {
        starlight::DeviceContext probe(0);
    } catch (const std::exception& error) {
        std::cout << "skip parts 2+3: no CUDA device (" << error.what() << ")\n";
        return failures == 0 ? 77 : 1;
    }
    if (const int rc = part2_runtime_wired_state(); rc != 0) { return rc; }
    return part3_program_impl_io_guard();
}
