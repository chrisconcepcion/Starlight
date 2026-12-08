#include "backend/hip/ops/iq_gemm.cuh"
#include "backend/hip/ops/iq_gemm_fp8t.cuh"
#include "backend/hip/ops/iq_gemv.cuh"
#include "backend/hip/ops/iq_wmma8.cuh"
#include "ops/linear/iq/iq_format.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::ops::detail {
namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxInputRows = 17408;
constexpr std::size_t kActScratchBytes = iq::act_scratch_bytes(iq::kWmma8Columns, kMaxInputRows);

constexpr int kGdnKHeads = 16;

struct DeviceScratch {
    std::uint8_t* act = nullptr;
    int cus           = 0;
    std::uint8_t* fp8_act     = nullptr;
    std::size_t fp8_act_bytes = 0;
    float* fp8_scales         = nullptr;
    std::size_t fp8_scale_n   = 0;
};

std::array<DeviceScratch, kMaxDevices> g_scratch;
std::mutex g_scratch_mutex;

DeviceScratch& ensure_scratch() {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("iq linear: cannot resolve the current device");
    }
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    DeviceScratch& s = g_scratch[static_cast<std::size_t>(device)];
    if (s.act == nullptr) {
        void* mem = nullptr;
        if (hipMalloc(&mem, kActScratchBytes) != hipSuccess) {
            throw std::runtime_error("iq linear: activation scratch hipMalloc failed");
        }
        s.act = static_cast<std::uint8_t*>(mem);
        int cus = 0;
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device) !=
                hipSuccess ||
            cus <= 0) {
            cus = 32;
        }
        s.cus = cus;
    }
    return s;
}

int format_of(QType qtype) {
    switch (qtype) {
    case QType::IQ4_XS:
        return iq::kFmtIq4Xs;
    case QType::IQ3_S:
        return iq::kFmtIq3S;
    case QType::IQ3_XXS:
        return iq::kFmtIq3Xxs;
    default:
        break;
    }
    throw std::invalid_argument("iq linear: unsupported weight qtype");
}

void require_bf16_matrix(const Tensor& t, std::int32_t rows, const char* what) {
    if (t.dtype != DType::BF16 || t.ne[0] != rows || t.ne[1] <= 0 || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous() || t.data == nullptr) {
        throw std::invalid_argument(std::string("iq linear: invalid ") + what);
    }
}

bool gemm_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STARLIGHT_IQ_PREFILL_GEMM");
        return v == nullptr || v[0] != '0';
    }();
    return enabled;
}

std::atomic<int> g_gemm_min_override{0};

int gemm_min_tokens(int fmt) {
    const int forced = g_gemm_min_override.load(std::memory_order_relaxed);
    if (forced > 0) { return forced; }
    (void)fmt;
    return iq::kGemmMinTokens;
}

bool wmma8_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STARLIGHT_IQ_WMMA8");
        return v == nullptr || v[0] != '0';
    }();
    return enabled;
}

int wmma8_min_tokens(int fmt) {
    static const int forced = [] {
        const char* e = std::getenv("STARLIGHT_IQ_WMMA8_MIN");
        const int n   = e ? std::atoi(e) : 0;
        return n >= 1 && n <= 16 ? n : 0;
    }();
    return forced > 0 ? forced : (fmt == iq::kFmtIq3Xxs ? 3 : 5);
}

bool use_wmma8(int t, int fmt, bool fused = false) {
    const int min_t = fused ? std::max(wmma8_min_tokens(fmt), 5) : wmma8_min_tokens(fmt);
    return wmma8_enabled() && t >= min_t && t <= iq::kWmma8Columns;
}

constexpr float kFp8WeightScale = 32.0f;
std::atomic<int> g_fp8_mode{-1};
std::atomic<int> g_fp8_min_override{0};

bool fp8_env_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STARLIGHT_IQ_PREFILL_FP8");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

int fp8_min_tokens() {
    const int forced = g_fp8_min_override.load(std::memory_order_relaxed);
    if (forced > 0) { return forced; }
    static const int env_min = [] {
        const char* v = std::getenv("STARLIGHT_IQ_PREFILL_FP8_MIN");
        const int n   = v != nullptr ? std::atoi(v) : 0;
        return n > 0 ? n : 256;
    }();
    return env_min;
}

bool use_fp8_gemm(const void* x, int t, int k) {
    const int mode = g_fp8_mode.load(std::memory_order_relaxed);
    const bool on  = mode < 0 ? fp8_env_enabled() : mode > 0;
    return on && gemm_enabled() && t >= fp8_min_tokens() && (k % 64) == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15U) == 0;
}

std::vector<void*> g_retired_fp8_scratch;

void* alloc_fp8_scratch(std::size_t bytes) {
    void* mem = nullptr;
    if (hipMalloc(&mem, bytes) != hipSuccess) {
        throw std::runtime_error("iq linear: fp8 activation scratch hipMalloc failed");
    }
    return mem;
}

struct Fp8Act {
    const std::uint8_t* frag;
    const float* scales;
};

Fp8Act quantize_fp8_frag(const std::uint16_t* x, int t, int k, hipStream_t stream) {
    DeviceScratch& s = ensure_scratch();
    const std::size_t tokens_cap = static_cast<std::size_t>((t + 255) / 256) * 256;
    const std::size_t need_a     = tokens_cap * static_cast<std::size_t>(kMaxInputRows);
    const std::size_t need_s     = tokens_cap;
    {
        std::lock_guard<std::mutex> lock(g_scratch_mutex);
        if (need_a > s.fp8_act_bytes) {
            if (s.fp8_act != nullptr) { g_retired_fp8_scratch.push_back(s.fp8_act); }
            s.fp8_act       = static_cast<std::uint8_t*>(alloc_fp8_scratch(need_a));
            s.fp8_act_bytes = need_a;
        }
        if (need_s > s.fp8_scale_n) {
            if (s.fp8_scales != nullptr) { g_retired_fp8_scratch.push_back(s.fp8_scales); }
            s.fp8_scales  = static_cast<float*>(alloc_fp8_scratch(need_s * sizeof(float)));
            s.fp8_scale_n = need_s;
        }
    }
    iq::launch_quant_fp8_frag(x, s.fp8_act, s.fp8_scales, t, k, stream);
    return {s.fp8_act, s.fp8_scales};
}

bool use_gemm(const void* x, int t, int fmt) {
    const int forced = g_gemm_min_override.load(std::memory_order_relaxed);
    const int min_t  = forced > 0 ? forced : (wmma8_enabled() ? iq::kWmma8Columns + 1 : gemm_min_tokens(fmt));
    return t >= min_t && gemm_enabled() && (reinterpret_cast<std::uintptr_t>(x) & 15U) == 0;
}

void check_launch(const char* what) {
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("iq linear: ") + what +
                                 " launch failed: " + hipGetErrorString(error));
    }
}

template <class MakeEpilogue>
void run_gemv(const Tensor& x, const Weight& w, hipStream_t stream, MakeEpilogue&& make_epilogue) {
    const int n   = w.n;
    const int k   = w.k;
    const int t   = x.ne[1];
    const int fmt = format_of(w.qtype);
    if (k > kMaxInputRows) { throw std::invalid_argument("iq linear: K exceeds the scratch"); }
    DeviceScratch& s = ensure_scratch();
    const bool tiled = w.layout == QuantLayout::GgmlBlocksTiledV;
    const auto* xp   = static_cast<const std::uint16_t*>(x.data);
    const auto* wp   = static_cast<const std::uint8_t*>(w.qdata);
    if (use_fp8_gemm(xp, t, k)) {
        const Fp8Act a = quantize_fp8_frag(xp, t, k, stream);
        iq::launch_gemm8t_fmt(fmt, tiled, wp, a.frag, a.scales, n, k, t, kFp8WeightScale, make_epilogue(0), stream);
        check_launch("gemm_fp8");
        return;
    }
    if (use_gemm(xp, t, fmt)) {
        iq::launch_gemm(fmt, tiled, wp, xp, n, k, t, make_epilogue(0), stream);
        check_launch("gemm");
        return;
    }
    if (use_wmma8(t, fmt)) {
        iq::launch_quantize(xp, s.act, k, t, iq::kWmma8Columns, tiled, kGdnKHeads, stream);
        iq::launch_wmma8(fmt, wp, s.act, n, k, t, s.cus, make_epilogue(0), stream);
        check_launch("wmma8");
        return;
    }
    for (int c0 = 0; c0 < t; c0 += iq::kMaxColumns) {
        const int tc = std::min(iq::kMaxColumns, t - c0);
        const int tp = iq::pad_columns(tc);
        iq::launch_quantize(xp + static_cast<std::size_t>(c0) * k, s.act, k, tc, tp, tiled,
                            kGdnKHeads, stream);
        iq::launch_gemv(fmt, tp, tc, wp, s.act, n, k, s.cus, make_epilogue(c0), stream);
    }
    check_launch("gemv");
}

}

void iq_prewarm() { (void)ensure_scratch(); }

void iq_set_gemm_min_tokens(int tokens) { g_gemm_min_override.store(tokens, std::memory_order_relaxed); }
void iq_set_gemm_tile_tokens(int tokens) { iq::g_gemm_bn_force.store(tokens, std::memory_order_relaxed); }
void iq_set_fp8_prefill(int mode, int min_tokens) {
    g_fp8_mode.store(mode, std::memory_order_relaxed);
    g_fp8_min_override.store(min_tokens, std::memory_order_relaxed);
}

void iq_linear_dispatch(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream) {
    validate_iq_weight(w, "iq_linear");
    require_bf16_matrix(x, w.k, "x");
    require_bf16_matrix(out, w.n, "out");
    if (out.ne[1] != x.ne[1]) { throw std::invalid_argument("iq linear: out/x token mismatch"); }
    auto* base = static_cast<std::uint16_t*>(out.data);
    const int n = w.n;
    run_gemv(x, w, stream, [&](int c0) {
        return Mxfp4StoreEpilogue{base + static_cast<std::size_t>(c0) * n, n};
    });
}

void iq_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual, GpuStream stream) {
    validate_iq_weight(w, "iq_linear_add");
    require_bf16_matrix(x, w.k, "x");
    require_bf16_matrix(residual, w.n, "residual");
    if (residual.ne[1] != x.ne[1]) { throw std::invalid_argument("iq linear_add: token mismatch"); }
    auto* base = static_cast<std::uint16_t*>(residual.data);
    const int n = w.n;
    run_gemv(x, w, stream, [&](int c0) {
        return Mxfp4AddResidualEpilogue{base + static_cast<std::size_t>(c0) * n, n};
    });
}

void iq_attn_input_dispatch(const Tensor& x, const Weight& w, Tensor& q, Tensor& gate, Tensor& k,
                            Tensor& v, GpuStream stream) {
    constexpr int kQRows  = 6144;
    constexpr int kKvRows = 1024;
    validate_iq_weight(w, "iq_attn_input");
    if (w.n != 2 * kQRows + 2 * kKvRows) {
        throw std::invalid_argument("iq attn_input: parent must have 14336 rows");
    }
    require_bf16_matrix(x, w.k, "x");
    require_bf16_matrix(q, kQRows, "q");
    require_bf16_matrix(gate, kQRows, "gate");
    require_bf16_matrix(k, kKvRows, "k");
    require_bf16_matrix(v, kKvRows, "v");
    auto* qp = static_cast<std::uint16_t*>(q.data);
    auto* gp = static_cast<std::uint16_t*>(gate.data);
    auto* kp = static_cast<std::uint16_t*>(k.data);
    auto* vp = static_cast<std::uint16_t*>(v.data);
    run_gemv(x, w, stream, [&](int c0) {
        const std::size_t cq = static_cast<std::size_t>(c0) * kQRows;
        const std::size_t ck = static_cast<std::size_t>(c0) * kKvRows;
        return Mxfp4AttnInputEpilogue{qp + cq, gp + cq, kp + ck, vp + ck};
    });
}

void iq_gdn_input_dispatch(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z,
                           GpuStream stream) {
    constexpr int kQkvRows = 10240;
    constexpr int kZRows   = 6144;
    validate_iq_weight(w, "iq_gdn_input");
    if (w.n != kQkvRows + kZRows) {
        throw std::invalid_argument("iq gdn_input: parent must have 16384 rows");
    }
    require_bf16_matrix(x, w.k, "x");
    require_bf16_matrix(qkv, kQkvRows, "qkv");
    require_bf16_matrix(z, kZRows, "z");
    auto* qp = static_cast<std::uint16_t*>(qkv.data);
    auto* zp = static_cast<std::uint16_t*>(z.data);
    run_gemv(x, w, stream, [&](int c0) {
        return Mxfp4GdnInputEpilogue{qp + static_cast<std::size_t>(c0) * kQkvRows,
                                     zp + static_cast<std::size_t>(c0) * kZRows};
    });
}

void iq_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream) {
    validate_iq_weight(w, "iq_linear_swiglu");
    if (w.n <= 0 || (w.n & 1) != 0) {
        throw std::invalid_argument("iq linear_swiglu: gate_up rows must be even");
    }
    const int ni = w.n / 2;
    require_bf16_matrix(x, w.k, "x");
    require_bf16_matrix(out, ni, "out");
    if (out.ne[1] != x.ne[1]) { throw std::invalid_argument("iq linear_swiglu: token mismatch"); }
    const int t   = x.ne[1];
    const int k   = w.k;
    const int fmt = format_of(w.qtype);
    if (k > kMaxInputRows) { throw std::invalid_argument("iq linear_swiglu: K exceeds scratch"); }
    DeviceScratch& s = ensure_scratch();
    const auto* xp   = static_cast<const std::uint16_t*>(x.data);
    const auto* wp   = static_cast<const std::uint8_t*>(w.qdata);
    auto* op         = static_cast<std::uint16_t*>(out.data);
    if (use_fp8_gemm(xp, t, k) && (ni % (iq::kT8Rows / 2)) == 0) {
        const Fp8Act a = quantize_fp8_frag(xp, t, k, stream);
        iq::launch_gemm8t_swiglu_fmt(fmt, wp, a.frag, a.scales, ni, k, t, kFp8WeightScale, op, stream);
        check_launch("gemm_fp8_swiglu");
        return;
    }
    if (use_gemm(xp, t, fmt) && (ni % (iq::kGemmBM / 2)) == 0) {
        iq::launch_gemm_swiglu(fmt, wp, xp, ni, k, t, op, stream);
        check_launch("gemm_swiglu");
        return;
    }
    if (use_wmma8(t, fmt, true)) {
        iq::launch_quantize(xp, s.act, k, t, iq::kWmma8Columns, false, kGdnKHeads, stream);
        iq::launch_wmma8_swiglu(fmt, wp, s.act, ni, k, t, s.cus, op, stream);
        check_launch("wmma8_swiglu");
        return;
    }
    for (int c0 = 0; c0 < t; c0 += iq::kMaxColumns) {
        const int tc = std::min(iq::kMaxColumns, t - c0);
        const int tp = iq::pad_columns(tc);
        iq::launch_quantize(xp + static_cast<std::size_t>(c0) * k, s.act, k, tc, tp, false,
                            kGdnKHeads, stream);
        iq::launch_swiglu(fmt, tp, tc, wp, s.act, ni, k, s.cus, op + static_cast<std::size_t>(c0) * ni,
                          stream);
    }
    check_launch("swiglu");
}

}
