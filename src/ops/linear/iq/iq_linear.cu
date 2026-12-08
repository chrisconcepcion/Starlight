#include "ops/linear/iq/iq_format.h"
#include "ops/linear/iq/iq_gemv.cuh"
#include "ops/linear/iq/iq_mma.cuh"
#include "ops/linear/iq/iq_wide.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace starlight::ops::detail {
namespace {

constexpr int kMaxDevices = 16;
constexpr int kMaxInputRows = 17408;
constexpr std::size_t kActScratchBytes = [] {
    std::size_t m = iq::act_scratch_bytes(iq::kMaxColumns, kMaxInputRows);
    const std::size_t mma = iq::mma_act_bytes(iq::kWideMaxColumns, kMaxInputRows);
    if (mma > m) { m = mma; }
    const std::size_t slabs = static_cast<std::size_t>(iq::kWideMaxSlabs) * iq::wide_act_bytes(iq::kWideMaxColumns, kMaxInputRows);
    return slabs > m ? slabs : m;
}();

int mma_min_tokens(int fmt, bool fused_swiglu = false) {
    static const int forced = [] {
        const char* off = std::getenv("STARLIGHT_IQ_MMA");
        if (off != nullptr && std::strcmp(off, "0") == 0) { return 1 << 30; }
        const char* lo = std::getenv("STARLIGHT_IQ_MMA_MIN_T");
        return lo != nullptr ? std::max(1, std::atoi(lo)) : 0;
    }();
    if (forced != 0) { return forced; }
    return iq::mma_min_tokens_for(fmt, iq::plan_sms(), fused_swiglu);
}

constexpr int kGdnKHeads = 16;
constexpr int kGdnVPerK  = 3;
inline int gdn_k_heads(int k) { return (k >> 7) / kGdnVPerK; }

constexpr std::size_t kWsBytes      = std::size_t{24} << 20;
constexpr std::size_t kWsAllocBytes = std::size_t{48} << 20;

struct DeviceScratch {
    std::uint8_t* act = nullptr;
    float* ws         = nullptr;
    int sms           = 0;
};

std::array<DeviceScratch, kMaxDevices> g_scratch;
std::mutex g_scratch_mutex;

DeviceScratch& ensure_scratch() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("iq linear: cannot resolve the current device");
    }
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    DeviceScratch& s = g_scratch[static_cast<std::size_t>(device)];
    if (s.act == nullptr) {
        void* mem = nullptr;
        if (cudaMalloc(&mem, kActScratchBytes) != cudaSuccess) {
            throw std::runtime_error("iq linear: activation scratch cudaMalloc failed");
        }
        s.act = static_cast<std::uint8_t*>(mem);
        void* wmem = nullptr;
        if (cudaMalloc(&wmem, kWsAllocBytes) != cudaSuccess) {
            throw std::runtime_error("iq linear: split-K workspace cudaMalloc failed");
        }
        s.ws = static_cast<float*>(wmem);
        s.sms = iq::device_sms();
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
    if (t.dtype != DType::BF16 || t.ne[0] != rows || t.ne[1] <= 0 || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous() || t.data == nullptr) {
        throw std::invalid_argument(std::string("iq linear: invalid ") + what);
    }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("iq linear: ") + what + " launch failed: " + cudaGetErrorString(error));
    }
}

template <class MakeEpilogue>
void run_gemv(const Tensor& x, const Weight& w, cudaStream_t stream, MakeEpilogue&& make_epilogue) {
    const int n   = w.n;
    const int k   = w.k;
    const int t   = x.ne[1];
    const int fmt = format_of(w.qtype);
    if (k > kMaxInputRows) { throw std::invalid_argument("iq linear: K exceeds the scratch"); }
    DeviceScratch& s = ensure_scratch();
    const bool tiled = w.layout == QuantLayout::GgmlBlocksTiledV;
    const auto* xp   = static_cast<const std::uint16_t*>(x.data);
    const auto* wp   = static_cast<const std::uint8_t*>(w.qdata);
    const int mmin   = mma_min_tokens(fmt);
    const int plan   = iq::wide_plan(1, n, k, iq::plan_sms());
    const int slice  = plan > 0 ? iq::kWideMaxColumns : iq::kMmaMaxColumns;
    const int max_slabs = iq::wide_slab_limit();
    for (int c0 = 0; c0 < t;) {
        const int tc = std::min(slice, t - c0);
        int step     = tc;
        if (tc >= mmin && plan > 0 && tc > 32) {
            int ks = plan;
            while (ks > 1 && iq::wide_ws_bytes(ks, tc, n) > kWsBytes) { --ks; }
            const int ns = tc == iq::kWideMaxColumns ? iq::wide_slab_group(t - c0, max_slabs, ks, n, kWsAllocBytes) : 1;
            iq::launch_quantize_wide(xp + static_cast<std::size_t>(c0) * k, s.act, k, tc, tiled, gdn_k_heads(k), fmt, stream, ns);
            iq::launch_wide<1>(fmt, wp, s.act, n, k, tc, make_epilogue(c0), stream, s.ws, ks, ns);
            step = tc * ns;
        } else if (tc >= mmin && iq::mma_supported(fmt, n, k, tc)) {
            const int tp = iq::mma_tokpad(tc);
            iq::launch_quantize_mma(xp + static_cast<std::size_t>(c0) * k, s.act, k, tc, tp, tiled, gdn_k_heads(k), fmt, stream);
            iq::launch_mma<1>(fmt, tp, wp, s.act, n, k, tc, make_epilogue(c0), stream);
        } else {
            for (int c1 = c0; c1 < c0 + tc; c1 += iq::kMaxColumns) {
                const int tg = std::min(iq::kMaxColumns, c0 + tc - c1);
                const int tp = iq::pad_columns(tg);
                iq::launch_quantize(xp + static_cast<std::size_t>(c1) * k, s.act, k, tg, tp, tiled, gdn_k_heads(k), stream);
                iq::launch_gemv(fmt, tp, tg, wp, s.act, n, k, s.sms, make_epilogue(c1), stream);
            }
        }
        c0 += step;
    }
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
        throw std::runtime_error("iq linear: launch failed (fmt=" + std::to_string(fmt) + " n=" + std::to_string(n) + " k=" +
                                 std::to_string(k) + " t=" + std::to_string(t) + " tiled=" + std::to_string(tiled ? 1 : 0) +
                                 "): " + cudaGetErrorString(error));
    }
}

}

void iq_prewarm() {
    (void)ensure_scratch();
    iq::mma_configure_all();
    iq::wide_configure_all();
}

void iq_set_gemm_min_tokens(int forced) {
    iq::wide_force(forced == 1);
    iq::wide_force_split(forced == 2 ? 3 : (forced == 3 ? 7 : 0));
}
void iq_set_gemm_tile_tokens(int) {}
void iq_set_wide_slabs(int slabs) { iq::wide_force_slabs(slabs); }

void iq_linear_dispatch(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream) {
    validate_iq_weight(w, "iq_linear");
    require_bf16_matrix(x, w.k, "x");
    require_bf16_matrix(out, w.n, "out");
    if (out.ne[1] != x.ne[1]) { throw std::invalid_argument("iq linear: out/x token mismatch"); }
    auto* base = static_cast<std::uint16_t*>(out.data);
    const int n = w.n;
    run_gemv(x, w, stream, [&](int c0) {
        return iq::StoreEpilogue{base + static_cast<std::size_t>(c0) * n, n};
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
        return iq::AddResidualEpilogue{base + static_cast<std::size_t>(c0) * n, n};
    });
}

void iq_attn_input_dispatch(const Tensor& x, const Weight& w, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                            GpuStream stream) {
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
        return iq::AttnInputEpilogue{qp + cq, gp + cq, kp + ck, vp + ck};
    });
}

void iq_gdn_input_dispatch(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z, GpuStream stream) {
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
        return iq::GdnInputEpilogue{qp + static_cast<std::size_t>(c0) * kQkvRows,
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
    const int mmin  = mma_min_tokens(fmt, true);
    const int plan  = iq::wide_plan(2, ni, k, iq::plan_sms());
    const int slice = plan > 0 ? iq::kWideMaxColumns : iq::kMmaMaxColumns;
    const int max_slabs = iq::wide_slab_limit();
    for (int c0 = 0; c0 < t;) {
        const int tc = std::min(slice, t - c0);
        int step     = tc;
        if (tc >= mmin && plan > 0 && tc > 32) {
            const int ns = tc == iq::kWideMaxColumns ? iq::wide_slab_group(t - c0, max_slabs, 1, ni, kWsAllocBytes) : 1;
            iq::launch_quantize_wide(xp + static_cast<std::size_t>(c0) * k, s.act, k, tc, false, kGdnKHeads, fmt, stream, ns);
            iq::launch_wide<2>(fmt, wp, s.act, ni, k, tc, iq::SwigluMmaEpilogue{op + static_cast<std::size_t>(c0) * ni, ni}, stream,
                               nullptr, 1, ns);
            step = tc * ns;
        } else if (tc >= mmin && iq::mma_supported(fmt, ni, k, tc)) {
            const int tp = iq::mma_tokpad(tc);
            iq::launch_quantize_mma(xp + static_cast<std::size_t>(c0) * k, s.act, k, tc, tp, false, kGdnKHeads, fmt, stream);
            iq::launch_mma<2>(fmt, tp, wp, s.act, ni, k, tc, iq::SwigluMmaEpilogue{op + static_cast<std::size_t>(c0) * ni, ni},
                              stream);
        } else {
            for (int c1 = c0; c1 < c0 + tc; c1 += iq::kMaxColumns) {
                const int tg = std::min(iq::kMaxColumns, c0 + tc - c1);
                const int tp = iq::pad_columns(tg);
                iq::launch_quantize(xp + static_cast<std::size_t>(c1) * k, s.act, k, tg, tp, false, kGdnKHeads, stream);
                iq::launch_swiglu(fmt, tp, tg, wp, s.act, ni, k, s.sms, op + static_cast<std::size_t>(c1) * ni, stream);
            }
        }
        c0 += step;
    }
    check_launch("swiglu");
}

}
