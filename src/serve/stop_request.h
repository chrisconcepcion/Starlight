#pragma once

#include <atomic>

namespace starlight::serve {

inline std::atomic<bool> g_process_stop_requested{false};

static_assert(std::atomic<bool>::is_always_lock_free, "the stop flag is set from a signal handler: it must be lock free");

inline void request_process_stop() noexcept { g_process_stop_requested.store(true, std::memory_order_relaxed); }

[[nodiscard]] inline bool process_stop_requested() noexcept { return g_process_stop_requested.load(std::memory_order_relaxed); }

inline void clear_process_stop_for_tests() noexcept { g_process_stop_requested.store(false, std::memory_order_relaxed); }

}
