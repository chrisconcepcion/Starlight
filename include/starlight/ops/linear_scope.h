#pragma once

namespace starlight::ops {

namespace detail {
[[nodiscard]] inline int& linear_throughput_depth_ref() {
    thread_local int depth = 0;
    return depth;
}
}

[[nodiscard]] inline bool linear_throughput_scope_active() {
    return detail::linear_throughput_depth_ref() > 0;
}

class LinearThroughputScope {
  public:
    LinearThroughputScope() { ++detail::linear_throughput_depth_ref(); }
    ~LinearThroughputScope() { --detail::linear_throughput_depth_ref(); }
    LinearThroughputScope(const LinearThroughputScope&)            = delete;
    LinearThroughputScope& operator=(const LinearThroughputScope&) = delete;
};

}
