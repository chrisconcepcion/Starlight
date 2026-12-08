#include "starlight/ops/weight_prefetch.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace starlight::ops {
namespace {

__device__ unsigned g_weight_prefetch_sink;

__global__ void weight_touch_kernel(const uint4* __restrict__ p, std::size_t n16) {
    unsigned acc = 0;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n16;
         i += stride) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345679u) {
        g_weight_prefetch_sink = acc;
    }
}

int env_int(const char* name, int fallback, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) {
        return fallback;
    }
    if (parsed < lo) {
        return lo;
    }
    if (parsed > hi) {
        return hi;
    }
    return static_cast<int>(parsed);
}

struct Config {
    bool enabled   = false;
    int ctas       = 32;
    int threads    = 256;
    int max_tokens = 32;
    int low_prio   = 0;
    int site_mask  = 7;
    std::size_t min_bytes = 1u << 20;
    std::size_t site_cap_bytes[3] = {0, 0, 0};
};

const Config& config() {
    static const Config cfg = [] {
        Config c;
        const char* gate = std::getenv("STARLIGHT_HIP_WEIGHT_PREFETCH");
        c.enabled        = gate != nullptr && gate[0] == '1' && gate[1] == '\0';
        c.ctas           = env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_CTAS", 32, 1, 1024);
        c.threads        = env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_THREADS", 256, 64, 1024) / 64 * 64;
        c.max_tokens     = env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_MAXT", 32, 1, 1 << 20);
        c.low_prio       = env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_LOWPRIO", 0, 0, 1);
        c.site_mask      = env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_SITES", 7, 0, 7);
        c.site_cap_bytes[0] =
            static_cast<std::size_t>(env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_GDN_MB", 0, 0, 4096)) << 20;
        c.site_cap_bytes[1] =
            static_cast<std::size_t>(env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_GQA_MB", 0, 0, 4096)) << 20;
        c.site_cap_bytes[2] =
            static_cast<std::size_t>(env_int("STARLIGHT_HIP_WEIGHT_PREFETCH_MLP_MB", 0, 0, 4096)) << 20;
        return c;
    }();
    return cfg;
}

constexpr int kMaxDevices = 16;

struct DeviceState {
    std::atomic<bool> ready{false};
    bool failed          = false;
    hipStream_t side     = nullptr;
    hipEvent_t fork      = nullptr;
};

DeviceState* state_for_current_device() {
    static std::mutex mu;
    static DeviceState states[kMaxDevices];
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= kMaxDevices) {
        (void)hipGetLastError();
        return nullptr;
    }
    DeviceState& st = states[device];
    if (st.ready.load(std::memory_order_acquire)) {
        return st.failed ? nullptr : &st;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (!st.ready.load(std::memory_order_relaxed)) {
        bool ok = true;
        if (config().low_prio != 0) {
            int least = 0;
            int greatest = 0;
            ok = hipDeviceGetStreamPriorityRange(&least, &greatest) == hipSuccess &&
                 hipStreamCreateWithPriority(&st.side, hipStreamNonBlocking, least) == hipSuccess;
        } else {
            ok = hipStreamCreateWithFlags(&st.side, hipStreamNonBlocking) == hipSuccess;
        }
        ok = ok && hipEventCreateWithFlags(&st.fork, hipEventDisableTiming) == hipSuccess;
        if (!ok) {
            (void)hipGetLastError();
            st.failed = true;
        }
        st.ready.store(true, std::memory_order_release);
    }
    return st.failed ? nullptr : &st;
}

}

bool weight_prefetch(const Weight& weight, std::int32_t tokens, GpuStream stream,
                     std::size_t max_bytes) {
    const Config& cfg = config();
    if (!cfg.enabled || tokens > cfg.max_tokens) {
        return false;
    }
    if (weight.payload == nullptr || weight.payload_bytes == 0 || weight.qdata != weight.payload ||
        (reinterpret_cast<std::uintptr_t>(weight.payload) & 15u) != 0) {
        return false;
    }
    std::size_t bytes = static_cast<std::size_t>(weight.payload_bytes);
    if (max_bytes > 0) {
        bytes = bytes < max_bytes ? bytes : max_bytes;
    }
    bytes &= ~static_cast<std::size_t>(15);
    if (bytes < cfg.min_bytes) {
        return false;
    }
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone) {
        (void)hipGetLastError();
        return false;
    }
    DeviceState* st = state_for_current_device();
    if (st == nullptr) {
        return false;
    }
    if (hipEventRecord(st->fork, stream) != hipSuccess ||
        hipStreamWaitEvent(st->side, st->fork, 0) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    hipLaunchKernelGGL(weight_touch_kernel, dim3(static_cast<unsigned>(cfg.ctas)),
                       dim3(static_cast<unsigned>(cfg.threads)), 0, st->side,
                       static_cast<const uint4*>(weight.payload), bytes / 16);
    if (hipGetLastError() != hipSuccess) {
        return false;
    }
    return true;
}

bool weight_prefetch(const Weight& weight, std::int32_t tokens, GpuStream stream, PrefetchSite site) {
    const Config& cfg = config();
    if (!cfg.enabled) {
        return false;
    }
    if ((cfg.site_mask & (1 << static_cast<int>(site))) == 0) {
        return false;
    }
    const std::size_t cap = cfg.site_cap_bytes[static_cast<int>(site)];
    if (site == PrefetchSite::GqaMlp && cap == 0) {
        return false;
    }
    return weight_prefetch(weight, tokens, stream, cap);
}

}
