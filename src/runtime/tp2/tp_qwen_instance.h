#pragma once

#include "runtime/engine/concurrent_executor.h"
#include "runtime/tp2/tp_program.h"
#include "runtime/tp2/tp_qwen_model.h"

#include <starlight/targets/qwen3_6/frontend.h>
#include <starlight/targets/qwen3_6/prepared_prompt.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace starlight::runtime::tp2 {

struct TpQwenReader {
    [[nodiscard]] static TpPromptFacts facts(const starlight::targets::qwen3_6::PreparedPrompt& prompt) {
        return prompt_facts_of(starlight::targets::qwen3_6::PreparedPromptAccess::view(prompt));
    }
};

using TpQwenModel = TpQwenModelOf<starlight::targets::qwen3_6::PreparedPrompt, TpQwenReader>;

struct TpQwenTypes {
    using PreparedPrompt  = starlight::targets::qwen3_6::PreparedPrompt;
    using RequestBasePlan = TpQwenPlan;
    using RequestPlan     = TpQwenPlan;
};

using TpQwenProgram = TpProgram<TpQwenTypes, TpQwenModel>;

struct TpQwenPackage {
    using Program         = TpQwenProgram;
    using PreparedPrompt  = starlight::targets::qwen3_6::PreparedPrompt;
    using RequestBasePlan = TpQwenPlan;
    using RequestPlan     = TpQwenPlan;
    using OutputSession   = starlight::targets::qwen3_6::OutputSession;
    using PublishedOutput = starlight::targets::qwen3_6::PublishedOutput;
};

struct TpNullRequestMemory {
    void activate(std::size_t bytes, std::size_t alignment) {
        if (bytes != 0 || alignment != 1) { throw std::logic_error("the two-card engine lends no transient region: its ranks own their staging arenas"); }
    }
    void deactivate() noexcept {}
    [[nodiscard]] TransientRegion region() const noexcept { return {}; }
    [[nodiscard]] ArenaMemorySummary summary() const noexcept { return {}; }
    void reset_peak() noexcept {}
};

struct TpQwenInstance {
    using Package = TpQwenPackage;
    struct Loaded {
        starlight::targets::qwen3_6::Frontend& frontend;
    };
    std::unique_ptr<Loaded> loaded;
    KvCapacityResolution kv_capacity_resolution;
    std::optional<SchedulerConfig> share;
    [[nodiscard]] std::optional<SchedulerConfig> share_config() const { return share; }
    void request_waits(const AdmissionResources& needs, const AdmissionResources& capacity, std::uint32_t held) const {
        if (capacity.main_kv_pages == 0 || needs.main_kv_pages == 0) { return; }
        std::fprintf(stderr, "[pool] a request that needs %u of the pool's %u pages waits: the chats that write hold %u (it starts when one of them is done)\n", needs.main_kv_pages, capacity.main_kv_pages, held);
    }
    TpNullRequestMemory request_memory;
    std::unique_ptr<TpQwenProgram> program;
    void bind_worker_thread(int) const noexcept {}
};

class TpQwenRoute {
public:
    TpQwenRoute(starlight::targets::qwen3_6::Frontend& frontend, TpQwenPlanner planner, UnitPort& port, TpProgramGeometry geometry, const EngineOptions& options, TpQwenModelHooks hooks,
                KvCapacityResolution resolution = {}, std::optional<SchedulerConfig> share = std::nullopt)
        : mirror_(geometry.lanes), reports_(geometry.lanes, planner.mtp_k, options.speculative.backend), model_(with_mirror(std::move(planner), mirror_), reports_, std::move(hooks)) {
        instance_.loaded                 = std::make_unique<TpQwenInstance::Loaded>(TpQwenInstance::Loaded{frontend});
        instance_.share                  = share;
        instance_.kv_capacity_resolution = resolution;
        instance_.program = std::make_unique<TpQwenProgram>(model_, port, geometry);
        executor_         = std::make_unique<ConcurrentExecutor<TpQwenInstance>>(instance_, options);
    }

    ~TpQwenRoute() { executor_.reset(); }

    TpQwenRoute(const TpQwenRoute&)            = delete;
    TpQwenRoute& operator=(const TpQwenRoute&) = delete;

    [[nodiscard]] ConcurrentExecutor<TpQwenInstance>& executor() noexcept { return *executor_; }
    [[nodiscard]] TpLaneMirror& mirror() noexcept { return mirror_; }
    [[nodiscard]] TpLaneReports& reports() noexcept { return reports_; }
    [[nodiscard]] TpQwenProgram& program() noexcept { return *instance_.program; }

private:
    static TpQwenPlanner with_mirror(TpQwenPlanner planner, const TpLaneMirror& mirror) {
        planner.mirror = &mirror;
        return planner;
    }

    TpLaneMirror mirror_;
    TpLaneReports reports_;
    TpQwenModel model_;
    TpQwenInstance instance_;
    std::unique_ptr<ConcurrentExecutor<TpQwenInstance>> executor_;
};

}
