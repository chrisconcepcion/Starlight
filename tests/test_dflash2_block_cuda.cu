#include "ops/dflash2/dflash2_block.cuh"
#include "ops/dflash2/dflash2_attention.cuh"
#include "ops/dflash2/dflash2_topk.cuh"
#include "ops/dflash2/dflash2_block_ref.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static constexpr double kBf16RelTol = 8.0e-3;

using starlight::Tensor;
using starlight::DType;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) { ++failures; }
}

[[nodiscard]] static std::array<std::int64_t, 4> tensor_strides(
    std::initializer_list<std::int32_t> shape) {
    const Tensor t(nullptr, DType::BF16, shape);
    if (!t.is_contiguous()) {
        throw std::logic_error("fixture: the shape asked for is not contiguous, so its "
                               "strides cannot define the layout");
    }
    const std::int64_t elem = static_cast<std::int64_t>(starlight::dtype_size(DType::BF16));
    std::array<std::int64_t, 4> out{};
    for (int i = 0; i < 4; ++i) {
        if (t.nb[i] % elem != 0) {
            throw std::logic_error("fixture: stride " + std::to_string(t.nb[i]) +
                                   " is not a whole number of elements");
        }
        out[i] = t.nb[i] / elem;
    }
    return out;
}

template <class T, class F>
[[nodiscard]] static std::vector<T> pack_2d(int rows, int cols, F&& sem) {
    const auto nb = tensor_strides({rows, cols});
    std::vector<T> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            buf[static_cast<size_t>(col) * nb[1] + static_cast<size_t>(row) * nb[0]] =
                static_cast<T>(sem(row, col));
        }
    }
    return buf;
}

[[nodiscard]] static std::size_t at_2d(std::initializer_list<std::int32_t> shape, int row,
                                       int col) {
    const auto nb = tensor_strides(shape);
    return static_cast<size_t>(col) * nb[1] + static_cast<size_t>(row) * nb[0];
}

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        const cudaError_t e_ = (call);                                            \
        if (e_ != cudaSuccess) {                                                  \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_),       \
                        __FILE__, __LINE__);                                      \
            throw std::runtime_error("CUDA failure");                             \
        }                                                                         \
    } while (0)

namespace {

struct DevBuf {
    __nv_bfloat16* ptr = nullptr;
    void alloc(size_t n_elems) { CUDA_CHECK(cudaMalloc(&ptr, n_elems * sizeof(__nv_bfloat16))); }
    void upload(const std::vector<double>& host) {
        std::vector<__nv_bfloat16> h(host.size());
        for (size_t i = 0; i < host.size(); ++i) { h[i] = __float2bfloat16_rn((float)host[i]); }
        CUDA_CHECK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& f, size_t n) const {
        std::vector<__nv_bfloat16> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), ptr, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        f.resize(n);
        for (size_t i = 0; i < n; ++i) { f[i] = __bfloat162float(h[i]); }
    }
    ~DevBuf() { if (ptr) { cudaFree(ptr); } }
};

static std::vector<double> represent(const std::vector<double>& v) {
    std::vector<double> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<double>(__bfloat162float(__float2bfloat16_rn((float)v[i])));
    }
    return out;
}

struct DevI32 {
    std::int32_t* ptr = nullptr;
    void alloc(size_t n) { CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(std::int32_t))); }
    void upload(const std::vector<int>& host) {
        CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
    }
    ~DevI32() { if (ptr) { cudaFree(ptr); } }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    double pm1() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<double>((s >> 40) & 0xFFFFFF) / 16777216.0) * 2.0 - 1.0;
    }
};

struct TopkRun {
    bool ok = true;
    std::string why;
};

static TopkRun topk_on_current_device(int V, int C, int iters, bool caller_ws, std::uint64_t seed) {
    TopkRun r;
    __nv_bfloat16* d_lg = nullptr;
    std::int32_t* d_ids = nullptr;
    __nv_bfloat16* d_un = nullptr;
    void* d_ws = nullptr;
    const auto fail = [&](const std::string& why) { r.ok = false; if (r.why.empty()) { r.why = why; } };
    try {
        constexpr int K = starlight::ops::dflash2::kTopK;
        std::vector<float> vals(static_cast<std::size_t>(V) * C);
        Rng rng(seed);
        for (auto& v : vals) {
            v = std::floor(static_cast<float>(rng.pm1()) * 24.0f) * 0.5f;
        }
        std::vector<__nv_bfloat16> h_bf(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) {
            h_bf[i] = __float2bfloat16_rn(vals[i]);
            vals[i] = __bfloat162float(h_bf[i]);
        }
        std::vector<std::vector<int>> want(static_cast<std::size_t>(C));
        for (int col = 0; col < C; ++col) {
            const float* src = vals.data() + static_cast<std::size_t>(col) * V;
            std::vector<int> idx(static_cast<std::size_t>(V));
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                return src[a] > src[b] || (src[a] == src[b] && a < b);
            });
            idx.resize(K);
            want[static_cast<std::size_t>(col)] = std::move(idx);
        }
        CUDA_CHECK(cudaMalloc(&d_lg, h_bf.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids, static_cast<std::size_t>(K) * C * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(&d_un, static_cast<std::size_t>(K) * C * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_lg, h_bf.data(), h_bf.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
#ifdef STARLIGHT_DFLASH2_TOPK_CALLER_WORKSPACE
        std::size_t ws_bytes = 0;
        if (caller_ws) {
            ws_bytes = starlight::ops::dflash2::top_candidates_workspace_capacity_bytes(V, C);
            if (ws_bytes != 0) { CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes)); }
        }
#else
        (void)caller_ws;
#endif
        for (int it = 0; it < iters && r.ok; ++it) {
            CUDA_CHECK(cudaMemset(d_ids, 0xff, static_cast<std::size_t>(K) * C * sizeof(std::int32_t)));
#ifdef STARLIGHT_DFLASH2_TOPK_CALLER_WORKSPACE
            starlight::ops::dflash2::launch_top_candidates(d_lg, d_ids, d_un, V, C, 0, d_ws, ws_bytes);
#else
            starlight::ops::dflash2::launch_top_candidates(d_lg, d_ids, d_un, V, C, 0);
#endif
            CUDA_CHECK(cudaStreamSynchronize(0));
            std::vector<std::int32_t> ids(static_cast<std::size_t>(K) * C);
            std::vector<__nv_bfloat16> un(static_cast<std::size_t>(K) * C);
            CUDA_CHECK(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(un.data(), d_un, un.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            for (int col = 0; col < C; ++col) {
                for (int s = 0; s < K; ++s) {
                    const int got = ids[static_cast<std::size_t>(col) * K + s];
                    const int exp = want[static_cast<std::size_t>(col)][static_cast<std::size_t>(s)];
                    if (got != exp) {
                        fail("iter " + std::to_string(it) + " col " + std::to_string(col) + " slot " +
                             std::to_string(s) + ": id " + std::to_string(got) + " != oracle " +
                             std::to_string(exp));
                        break;
                    }
                    const float gu = __bfloat162float(un[static_cast<std::size_t>(col) * K + s]);
                    if (gu != vals[static_cast<std::size_t>(col) * V + exp]) {
                        fail("unary mismatch at col " + std::to_string(col) + " slot " + std::to_string(s));
                        break;
                    }
                }
                if (!r.ok) { break; }
            }
        }
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    if (d_ws) { cudaFree(d_ws); }
    if (d_un) { cudaFree(d_un); }
    if (d_ids) { cudaFree(d_ids); }
    if (d_lg) { cudaFree(d_lg); }
    return r;
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        CUDA_CHECK(cudaSetDevice(0));

        const int C = 128, GS = 16, G = C / GS, K = 2, SIDES = 2, P = 8, NB = 2;
        const int T = P * NB;
        const int R = 256, TK = 16;

        Rng rnd(0xd1a2f1a5ull);
        std::vector<double> x = pack_2d<double>(C, T, [&](int c, int tok) {
            (void)tok; return rnd.pm1();
        });
        const int proj_rows = SIDES * K * G;
        std::vector<double> proj = pack_2d<double>(proj_rows, T, [&](int r, int tok) {
            (void)tok; return rnd.pm1();
        });
        std::vector<double> base(static_cast<size_t>(C) * K * SIDES);
        for (auto& v : base) { v = rnd.pm1(); }
        x    = represent(x);
        base = represent(base);
        proj = represent(proj);

        auto out_oracle0 = dflash2_ref::conv(x, base, proj, C, T, G, K, GS, 0, P);
        auto out_oracle1 = dflash2_ref::conv(x, base, proj, C, T, G, K, GS, 1, P);

        DevBuf d_x, d_base, d_proj, d_out;
        d_x.alloc(x.size());
        d_base.alloc(base.size());
        d_proj.alloc(proj.size());
        d_out.alloc(x.size());
        d_x.upload(x);
        d_base.upload(base);
        d_proj.upload(proj);

        std::printf("[Test 1] device conv vs FP64 oracle (side 0 + side 1)\n");
        for (int side = 0; side < SIDES; ++side) {
            starlight::ops::dflash2::launch_conv(d_x.ptr, d_base.ptr, d_proj.ptr, d_out.ptr,
                                              C, T, G, K, GS, side, P, 0);
            std::vector<float> out_dev;
            d_out.download(out_dev, static_cast<size_t>(C) * T);
            const auto& oracle = side == 0 ? out_oracle0 : out_oracle1;
            double max_abs = 0.0, scale = 0.0;
            for (size_t i = 0; i < oracle.size(); ++i) {
                const double err = std::fabs(static_cast<double>(out_dev[i]) - oracle[i]);
                max_abs = std::max(max_abs, err);
                scale = std::max(scale, std::fabs(oracle[i]));
            }
            const double tol = kBf16RelTol * scale + 1e-6;
            std::printf("  side %d: max|err| = %.3e (tol %.3e, BF16 storage)\n", side, max_abs, tol);
            check(max_abs < tol, side == 0 ? "conv side-0 within BF16-storage tolerance"
                                           : "conv side-1 within BF16-storage tolerance");
        }

        std::printf("[Test 2] conv block-boundary causality on device (side 0 relaunch)\n");
        {
            starlight::ops::dflash2::launch_conv(d_x.ptr, d_base.ptr, d_proj.ptr, d_out.ptr,
                                              C, T, G, K, GS, 0, P, 0);
            std::vector<float> out_dev;
            d_out.download(out_dev, static_cast<size_t>(C) * T);
            const double w00 =
                base[0 * K * 2 + 0 * 2 + 0] + proj[at_2d({proj_rows, T}, 0, P)];
            const double expect = w00 * x[at_2d({C, T}, 0, P)];
            const double got = static_cast<double>(out_dev[at_2d({C, T}, 0, P)]);
            check(std::fabs(got - expect) < kBf16RelTol * std::fabs(expect) + 1e-6,
                  "block 1 pos 0 = k=0 term only");
        }

        std::printf("[Test 3] device edge scores vs FP64 oracle (n_pred=1 + repeat_4d)\n");
        std::vector<double> next_rows(static_cast<size_t>(TK) * R);
        std::vector<double> gate(R);
        std::vector<double> unary(TK);
        std::vector<double> prev_anchor(R);
        {
            Rng rnd(0x5e1ec707ull);
            for (auto& v : next_rows) { v = rnd.pm1(); }
            for (auto& v : gate) { v = rnd.pm1(); }
            for (auto& v : unary) { v = rnd.pm1(); }
            for (auto& v : prev_anchor) { v = rnd.pm1(); }
        }
        next_rows   = represent(next_rows);
        gate        = represent(gate);
        unary       = represent(unary);
        prev_anchor = represent(prev_anchor);
        std::vector<double> scores_oracle(TK);
        for (int cand = 0; cand < TK; ++cand) {
            double acc = 0.0;
            for (int r = 0; r < R; ++r) {
                acc += next_rows[static_cast<size_t>(cand) * R + r] * prev_anchor[r] * gate[r];
            }
            scores_oracle[cand] = acc + unary[cand];
        }

        DevBuf d_next, d_prev, d_gate, d_unary, d_scores;
        d_next.alloc(next_rows.size());
        d_prev.alloc(prev_anchor.size());
        d_gate.alloc(gate.size());
        d_unary.alloc(unary.size());
        d_scores.alloc(static_cast<size_t>(TK) * TK);
        d_next.upload(next_rows);
        d_prev.upload(prev_anchor);
        d_gate.upload(gate);
        d_unary.upload(unary);

        starlight::ops::dflash2::launch_edge_scores(d_next.ptr, d_prev.ptr, d_gate.ptr,
                                                 d_unary.ptr, d_scores.ptr, TK, 1, R, 0);
        starlight::ops::dflash2::launch_repeat_single_pred(d_scores.ptr,
                                                        static_cast<size_t>(TK) * TK, TK, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> scores_dev;
        d_scores.download(scores_dev, static_cast<size_t>(TK) * TK);

        double max_abs = 0.0;
        double score_scale = 0.0;
        for (int cand = 0; cand < TK; ++cand) {
            max_abs = std::max(max_abs,
                               std::fabs(static_cast<double>(scores_dev[cand]) - scores_oracle[cand]));
            score_scale = std::max(score_scale, std::fabs(scores_oracle[cand]));
        }
        std::printf("  max|err| = %.3e (tol %.3e, BF16 storage)\n", max_abs,
                    kBf16RelTol * score_scale);
        check(max_abs < kBf16RelTol * score_scale + 1e-6,
              "edge scores within BF16-storage tolerance (FP32 accumulator)");
        bool repeated = true;
        for (int pi = 1; pi < TK && repeated; ++pi) {
            for (int i = 0; i < TK; ++i) {
                if (scores_dev[static_cast<size_t>(pi) * TK + i] != scores_dev[i]) { repeated = false; break; }
            }
        }
        check(repeated, "repeat_4d semantics: all pred blocks identical on device");

        std::printf("[Test 3b] edge scores n_pred>1 (multi-predecessor coverage)\n");
        {
            const int NP = 3;
            std::vector<double> prev_rows3(static_cast<size_t>(NP) * R);
            {
                Rng rnd(0x77aa11bbull);
                for (auto& v : prev_rows3) { v = rnd.pm1(); }
            }
            prev_rows3 = represent(prev_rows3);
            DevBuf d_prev3;
            d_prev3.alloc(prev_rows3.size());
            d_prev3.upload(prev_rows3);
            std::vector<float> scores_dev3;
            d_scores.upload(std::vector<double>(static_cast<size_t>(TK) * NP, 0.0));
            starlight::ops::dflash2::launch_edge_scores(d_next.ptr, d_prev3.ptr, d_gate.ptr,
                                                     d_unary.ptr, d_scores.ptr, TK, NP, R, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            d_scores.download(scores_dev3, static_cast<size_t>(TK) * NP);
            bool ok = true;
            double max_abs3 = 0.0;
            double scale3 = 0.0;
            for (int p = 0; p < NP; ++p) {
                for (int c = 0; c < TK; ++c) {
                    double acc = 0.0;
                    for (int r = 0; r < R; ++r) {
                        acc += next_rows[static_cast<size_t>(c) * R + r] *
                               prev_rows3[static_cast<size_t>(p) * R + r] * gate[r];
                    }
                    acc += unary[c];
                    scale3 = std::max(scale3, std::fabs(acc));
                    const double err = std::fabs(static_cast<double>(scores_dev3[static_cast<size_t>(p) * TK + c]) - acc);
                    max_abs3 = std::max(max_abs3, err);
                    if (err > kBf16RelTol * scale3 + 1e-6) { ok = false; }
                }
            }
            std::printf("  max|err| = %.3e (tol %.3e, BF16 storage)\n", max_abs3,
                        kBf16RelTol * scale3);
            check(ok, "multi-pred edge scores within BF16-storage tolerance (FP32 accumulator)");
        }

        std::printf("[Test 4] BLOCKER 1: capacity contract throws on short buffer\n");
        {
            bool threw = false;
            try {
                std::vector<__nv_bfloat16> short_buf(TK);
                starlight::ops::dflash2::launch_repeat_single_pred(short_buf.data(),
                                                                short_buf.size(), TK, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "short scores capacity throws invalid_argument (no OOB write)");
        }

        std::printf("[Test 5] capture-safety: launches run inside graph capture\n");
        {
            cudaStream_t cap_stream;
            CUDA_CHECK(cudaStreamCreate(&cap_stream));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            starlight::ops::dflash2::launch_conv(d_x.ptr, d_base.ptr, d_proj.ptr, d_out.ptr,
                                              C, T, G, K, GS, 1, P, cap_stream);
            starlight::ops::dflash2::launch_edge_scores(d_next.ptr, d_prev.ptr, d_gate.ptr,
                                                     d_unary.ptr, d_scores.ptr, TK, 1, R, cap_stream);
            CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
            check(graph != nullptr, "capture completes with stream-pure launchers");
            if (graph) { CUDA_CHECK(cudaGraphDestroy(graph)); }
            CUDA_CHECK(cudaStreamDestroy(cap_stream));
        }

        std::printf("[Test 6] should-fix 4/5: zero-size + precondition contracts\n");
        {
            bool threw = false;
            starlight::ops::dflash2::launch_conv(nullptr, nullptr, nullptr, nullptr, 0, 0,
                                              0, K, GS, 0, P, 0);
            starlight::ops::dflash2::launch_edge_scores(d_next.ptr, d_prev.ptr, d_gate.ptr,
                                                     d_unary.ptr, d_scores.ptr, TK, 0, R, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            check(true, "zero-size launches return cleanly (no launch error)");
            try {
                starlight::ops::dflash2::launch_conv(nullptr, nullptr, nullptr,
                                                  nullptr, 130, T, G, K, GS, 0, P, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "C != n_groups*group_size throws (OOB-read guard)");
            threw = false;
            try {
                starlight::ops::dflash2::launch_conv(nullptr, nullptr, nullptr,
                                                  nullptr, C, T, G, K, GS, 2, P, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "side out of [0,kConvSides) throws");
            threw = false;
            try {
                starlight::ops::dflash2::launch_conv(nullptr, nullptr, nullptr,
                                                  nullptr, C, T - 1, G, K, GS, 0, P, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "T % block_size != 0 throws");
        }

        std::printf("[Test 7] drafter block attention vs FP64 oracle (window-edge fixture)\n");
        {
            using namespace starlight::ops::dflash2;
            const int HDa = kDFlash2HeadDim, HQa = kDFlash2HeadsQ, KVa = kDFlash2HeadsKV;
            const int Ta = 6, La = 2, Wa = kDFlash2Window;
            const int cola = Ta * La;
            const long long lo[2] = {0, 50}, hi[2] = {100, 130};
            std::vector<int> pos(cola);
            for (int t = 0; t < Ta; ++t) {
                pos[t] = 2048 + t;
                pos[Ta + t] = 100 + t;
            }
            std::vector<double> qh(static_cast<size_t>(HDa) * HQa * cola);
            std::vector<double> kbh(static_cast<size_t>(HDa) * KVa * cola);
            std::vector<double> vbh(static_cast<size_t>(HDa) * KVa * cola);
            std::vector<double> kh(static_cast<size_t>(HDa) * Wa * KVa * La);
            std::vector<double> vh(static_cast<size_t>(HDa) * Wa * KVa * La);
            {
                Rng rnd(0x0a77e11ull);
                for (auto& v : qh) { v = rnd.pm1(); }
                for (auto& v : kbh) { v = rnd.pm1(); }
                for (auto& v : vbh) { v = rnd.pm1(); }
            }
            for (int lane = 0; lane < La; ++lane) {
                for (long long pa = lo[lane]; pa < hi[lane]; ++pa) {
                    for (int h = 0; h < KVa; ++h) {
                        for (int d = 0; d < HDa; ++d) {
                            const size_t off = static_cast<size_t>(d) +
                                               static_cast<size_t>(HDa) * (static_cast<size_t>(pa % Wa) +
                                                   static_cast<size_t>(Wa) * (h + KVa * lane));
                            Rng r2(static_cast<uint64_t>(0x9e37u + 7919ull * (pa + 1) +
                                                         31ull * h + d));
                            kh[off] = r2.pm1();
                            vh[off] = r2.pm1();
                        }
                    }
                }
            }
            qh = represent(qh); kbh = represent(kbh); vbh = represent(vbh);
            kh = represent(kh);  vh = represent(vh);

            std::vector<double> oracle_out = dflash2_ref::block_attention(
                qh, kbh, vbh, [&] { dflash2_ref::AttnHistory h; h.k = kh; h.v = vh;
                                    h.lo = {0, 0}; h.hi = {100, 100}; return h; }(),
                pos, HDa, HQa, KVa, Ta, La, Wa, 0.08838834764831844055);
            const std::vector<int> hi_eff{100, 100};

            DevBuf d_q, d_kb, d_vb, d_hk, d_hv, d_out;
            d_q.alloc(qh.size()); d_kb.alloc(kbh.size()); d_vb.alloc(vbh.size());
            d_hk.alloc(kh.size()); d_hv.alloc(vh.size());
            d_out.alloc(static_cast<size_t>(HDa) * HQa * cola);
            d_q.upload(qh); d_kb.upload(kbh); d_vb.upload(vbh);
            d_hk.upload(kh); d_hv.upload(vh);
            DevI32 d_pos, d_lo, d_hi;
            d_pos.alloc(pos.size()); d_lo.alloc(La); d_hi.alloc(La);
            d_pos.upload(pos);
            d_lo.upload({0, 0});
            d_hi.upload({100, 100});

            launch_block_attention(
                d_q.ptr, d_kb.ptr, d_vb.ptr, d_hk.ptr, d_hv.ptr,
                d_pos.ptr, d_lo.ptr, d_hi.ptr,
                0.08838834764831844055f, d_out.ptr, Ta, La, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> dev;
            d_out.download(dev, static_cast<size_t>(HDa) * HQa * cola);
            double mx = 0.0, sc = 0.0;
            for (size_t i = 0; i < oracle_out.size(); ++i) {
                mx = std::max(mx, std::fabs(static_cast<double>(dev[i]) - oracle_out[i]));
                sc = std::max(sc, std::fabs(oracle_out[i]));
            }
            std::printf("  max|err| = %.3e (tol %.3e, BF16 storage, %d cols)\n", mx,
                        kBf16RelTol * sc, cola);
            check(mx < kBf16RelTol * sc + 1e-6,
                  "block attention matches the FP64 oracle at the window edge");
            if (mx >= kBf16RelTol * sc + 1e-6) {
                std::printf("  per-column max|err| (col = lane*T + t):\n   ");
                for (int col = 0; col < cola; ++col) {
                    double ce = 0.0;
                    for (int h = 0; h < HQa; ++h) {
                        for (int d = 0; d < HDa; ++d) {
                            const size_t i = static_cast<size_t>(d) +
                                             static_cast<size_t>(HDa) *
                                                 (h + HQa * col);
                            ce = std::max(ce, std::fabs(static_cast<double>(dev[i]) -
                                                        oracle_out[i]));
                        }
                    }
                    std::printf(" %d:%.2e", col, ce);
                    if (col == Ta - 1) { std::printf("\n   (lane 0 above | lane 1 below)\n   "); }
                }
                std::printf("\n");
                int wcol = 0; double wv = 0.0;
                for (int col = 0; col < cola; ++col) {
                    double ce = 0.0;
                    for (size_t i = static_cast<size_t>(HDa) * HQa * col;
                         i < static_cast<size_t>(HDa) * HQa * (col + 1); ++i) {
                        ce = std::max(ce, std::fabs(static_cast<double>(dev[i]) - oracle_out[i]));
                    }
                    if (ce > wv) { wv = ce; wcol = col; }
                }
                std::printf("  worst col %d, per-head err:\n   ", wcol);
                for (int h = 0; h < HQa; ++h) {
                    double he = 0.0;
                    for (int d = 0; d < HDa; ++d) {
                        const size_t i = static_cast<size_t>(d) +
                                         static_cast<size_t>(HDa) * (h + HQa * wcol);
                        he = std::max(he, std::fabs(static_cast<double>(dev[i]) - oracle_out[i]));
                    }
                    if (h < 8 || h % 8 == 0) { std::printf(" h%d:%.2e", h, he); }
                }
                std::printf("\n");
            }
            {
                std::vector<int> pos_ctl = pos;
                for (int tt = 0; tt < Ta; ++tt) { pos_ctl[tt] = 3000; }
                DevI32 d_posc; d_posc.alloc(pos_ctl.size()); d_posc.upload(pos_ctl);
                DevBuf d_outc; d_outc.alloc(static_cast<size_t>(HDa) * HQa * cola);
                launch_block_attention(
                    d_q.ptr, d_kb.ptr, d_vb.ptr, d_hk.ptr, d_hv.ptr,
                    d_posc.ptr, d_lo.ptr, d_hi.ptr,
                    0.08838834764831844055f, d_outc.ptr, Ta, La, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> devc;
                d_outc.download(devc, static_cast<size_t>(HDa) * HQa * cola);
                auto oracle_ctl = dflash2_ref::block_attention(
                    qh, kbh, vbh, [&] { dflash2_ref::AttnHistory h; h.k = kh; h.v = vh;
                                        h.lo = {0, 0}; h.hi = {100, 100}; return h; }(),
                    pos_ctl, HDa, HQa, KVa, Ta, La, Wa, 0.08838834764831844055);
                double mxc = 0.0, scc = 0.0;
                for (size_t i = 0; i < oracle_ctl.size(); ++i) {
                    mxc = std::max(mxc, std::fabs(static_cast<double>(devc[i]) - oracle_ctl[i]));
                    scc = std::max(scc, std::fabs(oracle_ctl[i]));
                }
                std::printf("  control (no key excluded): max|err| = %.3e (tol %.3e)\n",
                            mxc, kBf16RelTol * scc);
                check(mxc < kBf16RelTol * scc + 1e-6,
                      "CONTROL: with nothing excluded the kernel matches the oracle "
                      "(so the red above is the exclusion predicate, not the kernel's values)");
            }

            {
                DevI32 d_cnt; d_cnt.alloc(2 * cola + KVa + 1);
                CUDA_CHECK(cudaMemset(d_cnt.ptr, 0,
                                       (2 * cola + KVa + 1) * sizeof(std::int32_t)));
                launch_block_attention(
                    d_q.ptr, d_kb.ptr, d_vb.ptr, d_hk.ptr, d_hv.ptr,
                    d_pos.ptr, d_lo.ptr, d_hi.ptr,
                    0.08838834764831844055f, d_out.ptr, Ta, La, 0, d_cnt.ptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int> diag(2 * cola);
                CUDA_CHECK(cudaMemcpy(diag.data(), d_cnt.ptr, 2 * cola * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost));
                std::printf("  admitted set fingerprint (kernel vs oracle, /heads_q):\n   ");
                int bad_n = 0, bad_s = 0;
                for (int lane = 0; lane < La; ++lane) {
                    const long long bf = pos[lane * Ta];
                    for (int tt = 0; tt < Ta; ++tt) {
                        const int col = lane * Ta + tt;
                        const long long q = pos[col];
                        long long n = Ta, sm = 0;
                        for (int j = 0; j < Ta; ++j) { sm += pos[lane * Ta + j]; }
                        for (long long pa = 0; pa < 100; ++pa) {
                            if (pa > q - Wa && pa < bf) { ++n; sm += pa; }
                        }
                        const int want_n = (int)n * HQa, want_s = (int)sm * HQa;
                        if (diag[col] != want_n) { ++bad_n; }
                        if (diag[cola + col] != want_s) { ++bad_s; }
                        std::printf(" c%d:%d/%d,%d/%d", col, diag[col], want_n,
                                    diag[cola + col], want_s);
                    }
                }
                std::printf("\n");
                check(bad_n == 0,
                      "kernel and oracle admit the SAME number of keys per column "
                      "(count fingerprint)");
                check(bad_s == 0,
                      "kernel and oracle admit keys whose positions SUM to the same "
                      "value per column (content fingerprint: a differing set would "
                      "almost certainly change the sum, so this separates 'which keys' "
                      "from 'what values')");

                std::vector<int> diag2(2 * cola + KVa, 0);
                CUDA_CHECK(cudaMemcpy(diag2.data(), d_cnt.ptr, diag2.size() * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost));
                long long den_oracle = 0;
                {
                    const int col = 0;
                    const long long q = pos[col];
                    const long long bf = pos[0];
                    std::vector<double> sc;
                    for (int kvh = 0; kvh < KVa; ++kvh) {
                        const int h = kvh * 4;
                        sc.clear();
                        for (int j = 0; j < Ta; ++j) {
                            double s = 0.0;
                            for (int d = 0; d < HDa; ++d) {
                                s += qh[static_cast<size_t>(d) + static_cast<size_t>(HDa) *
                                                (h + HQa * col)] *
                                     kbh[static_cast<size_t>(d) + static_cast<size_t>(HDa) *
                                                 (kvh + KVa * j)];
                            }
                            sc.push_back(s * 0.08838834764831844055);
                        }
                        for (long long pa = 0; pa < 100; ++pa) {
                            if (!(pa > q - Wa && pa < bf)) { continue; }
                            double s = 0.0;
                            for (int d = 0; d < HDa; ++d) {
                                const size_t qi = static_cast<size_t>(d) +
                                                  static_cast<size_t>(HDa) *
                                                      (h + HQa * col);
                                const size_t ki = static_cast<size_t>(d) +
                                                  static_cast<size_t>(HDa) *
                                                      (static_cast<size_t>(pa % Wa) +
                                                       static_cast<size_t>(Wa) *
                                                           (kvh + KVa * 0));
                                s += qh[qi] * kh[ki];
                            }
                            sc.push_back(s * 0.08838834764831844055);
                        }
                        double mx = -1e300;
                        for (double v : sc) { mx = std::max(mx, v); }
                        double l = 0.0;
                        for (size_t i = 0; i < sc.size(); ++i) { l += std::exp(sc[i] - mx); }
                        den_oracle += (long long)(l * 1000.0);
                    }
                }
                long long den_kernel = 0;
                for (int kvh = 0; kvh < KVa; ++kvh) { den_kernel += diag2[2 * cola + kvh]; }
                std::printf("  column-0 softmax denominator: kernel %lld vs oracle %lld\n",
                            den_kernel, den_oracle);

                check(std::llabs(den_kernel - den_oracle) <= 8 * (long long)(0.01 * den_oracle) + 8,
                      "column-0 softmax DENOMINATOR matches (scores are right; if this "
                      "passes while the output is wrong, the bug is in the value "
                      "accumulation, not the scores)");
            }

            const long long edge0 = pos[0] - Wa;
            check(edge0 >= lo[0] && edge0 < hi[0] - 1,
                  "fixture: lane 0's window edge lands INSIDE its populated range "
                  "(some keys excluded, some admitted — a real straddle)");

            {
                auto dirty_overlap = [&](const std::vector<double>& src) {
                    std::vector<double> out = src;
                    for (int lane = 1; lane < 2; ++lane) {
                        for (long long pa = 100; pa < 103; ++pa) {
                            for (int h = 0; h < KVa; ++h) {
                                for (int d = 0; d < HDa; ++d) {
                                    const size_t off = static_cast<size_t>(d) +
                                        static_cast<size_t>(HDa) * (static_cast<size_t>(pa % Wa) +
                                            static_cast<size_t>(Wa) * (h + KVa * lane));
                                    out[off] = 3.5 * (d + 1);
                                }
                            }
                        }
                    }
                    return out;
                };
                const std::vector<double> dirty_k = dirty_overlap(kh);
                const std::vector<double> dirty_v = dirty_overlap(vh);
                DevBuf d_dk, d_dv;
                d_dk.alloc(dirty_k.size()); d_dk.upload(dirty_k);
                d_dv.alloc(dirty_v.size()); d_dv.upload(dirty_v);
                DevBuf d_out2; d_out2.alloc(static_cast<size_t>(HDa) * HQa * cola);
                std::vector<int> hi_wide{100, 103};
                DevI32 d_hi2; d_hi2.alloc(La);
                d_hi2.upload(hi_wide);
                launch_block_attention(
                    d_q.ptr, d_kb.ptr, d_vb.ptr, d_dk.ptr, d_dv.ptr,
                    d_pos.ptr, d_lo.ptr, d_hi2.ptr,
                    0.08838834764831844055f, d_out2.ptr, Ta, La, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> dev2;
                d_out2.download(dev2, static_cast<size_t>(HDa) * HQa * cola);
                bool identical = dev.size() == dev2.size();
                for (size_t i = 0; identical && i < dev.size(); ++i) {
                    identical = (dev[i] == dev2[i]);
                }
                check(identical,
                      "widening hist_hi INTO the block changes nothing (C2 guard is a "
                      "property of the kernel, not only of the reference)");
            }

            bool threw = false;
            try {
                launch_block_attention(d_q.ptr, d_kb.ptr, d_vb.ptr, d_hk.ptr, d_hv.ptr,
                                       reinterpret_cast<const std::int32_t*>(d_pos.ptr),
                                       reinterpret_cast<const std::int32_t*>(d_lo.ptr),
                                       reinterpret_cast<const std::int32_t*>(d_hi.ptr),
                                       0.08838834764831844055f, d_out.ptr, 9, La, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "T above block_size refuses loudly (envelope, not a fallback)");
            threw = false;
            try {
                launch_block_attention(d_q.ptr, d_kb.ptr, d_vb.ptr, d_hk.ptr, d_hv.ptr,
                                       reinterpret_cast<const std::int32_t*>(d_pos.ptr),
                                       reinterpret_cast<const std::int32_t*>(d_lo.ptr),
                                       reinterpret_cast<const std::int32_t*>(d_hi.ptr),
                                       0.125f, d_out.ptr, Ta, La, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "a scale that is not 1/sqrt(head_dim) refuses ([I6] is a contract)");
            threw = false;
            try {
                launch_block_attention(d_q.ptr, d_kb.ptr, d_vb.ptr, d_hk.ptr, d_hv.ptr,
                                       reinterpret_cast<const std::int32_t*>(d_pos.ptr),
                                       reinterpret_cast<const std::int32_t*>(d_lo.ptr),
                                       reinterpret_cast<const std::int32_t*>(d_hi.ptr),
                                       0.08838834764831844055f, d_out.ptr, Ta, starlight::ops::dflash2::kDFlash2MaxLanes + 1, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "lanes above the admitted envelope (kDFlash2MaxLanes) refuses");
        }

        std::printf("[Test 8] selector top-k vs FP64 contract (tie fixture)\n");
        {
            using namespace starlight::ops::dflash2;
            const int V8 = 248320, C8 = 2;
            std::vector<double> lg(static_cast<size_t>(V8) * C8, 0.0);
            const auto put = [&](int v, int col, double val) {
                lg[static_cast<std::size_t>(col) * V8 + v] = val;
            };
            for (int col = 0; col < C8; ++col) {
                for (int v = 0; v < V8; ++v) { put(v, col, -static_cast<double>(v)); }
                put(3, col, 1000.0);
                put(7, col, 1000.0);
                put(15, col, -14.5);
                put(16, col, -14.5);
            }
            lg = represent(lg);
            std::vector<double> lg_oracle(static_cast<size_t>(V8) * C8, 0.0);
            for (int col = 0; col < C8; ++col) {
                for (int v = 0; v < V8; ++v) {
                    lg_oracle[static_cast<std::size_t>(v) * C8 + col] =
                        lg[static_cast<std::size_t>(col) * V8 + v];
                }
            }
            DevBuf d_lg; d_lg.alloc(lg.size()); d_lg.upload(lg);
            std::int32_t* d_ids = nullptr;
            const size_t ids_n = static_cast<size_t>(kTopK) * C8;
            CUDA_CHECK(cudaMalloc(&d_ids, ids_n * sizeof(std::int32_t)));
            DevBuf d_un; d_un.alloc(ids_n);
            launch_top_candidates(d_lg.ptr, d_ids, d_un.ptr, V8, C8, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> un_dev;
            d_un.download(un_dev, ids_n);
            std::vector<int> ids_dev(ids_n);
            CUDA_CHECK(cudaMemcpy(ids_dev.data(), d_ids, ids_n * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            cudaFree(d_ids);
            for (int col = 0; col < C8; ++col) {
                const auto want = dflash2_ref::top_candidates(lg_oracle, V8, C8, col, kTopK);
                bool same = true;
                const auto id_at = [&](int slot, int c) {
                    return ids_dev[at_2d({kTopK, C8}, slot, c)];
                };
                for (int i = 0; i < kTopK; ++i) {
                    if (id_at(i, col) != want[i]) { same = false; }
                }
                check(same, "top-k matches the FP64 contract EXACTLY, set AND order");
                check(id_at(0, col) == 3 && id_at(1, col) == 7,
                      "tie at the TOP resolves to the lower id first (3 before 7)");
                bool has15 = false, has16 = false;
                for (int i = 0; i < kTopK; ++i) {
                    const int id = id_at(i, col);
                    if (id == 15) { has15 = true; }
                    if (id == 16) { has16 = true; }
                }
                check(has15 && !has16,
                      "tie AT THE k BOUNDARY: 15 is IN, 16 is the first EXCLUDED "
                      "(the cell a wrong tie direction fails; needs the eviction path)");
                bool unary_ok = true;
                for (int i = 0; i < kTopK; ++i) {
                    const int id = id_at(i, col);
                    if (id < 0 || id >= V8) { unary_ok = false; break; }
                    const double want_u = lg_oracle[static_cast<size_t>(id) * C8 + col];
                    const double got_u = static_cast<double>(un_dev[at_2d({kTopK, C8}, i, col)]);
                    if (std::fabs(got_u - want_u) > kBf16RelTol * std::max(1.0, std::fabs(want_u))) {
                        unary_ok = false;
                    }
                }
                check(unary_ok, "unary[i] is candidate i's own logit (no id/value mispairing)");
            }
            bool threw = false;
            try { launch_top_candidates(d_lg.ptr, nullptr, d_un.ptr, V8, 0, 0); }
            catch (const std::invalid_argument&) { threw = true; }
            check(threw, "C=0 refuses loudly (envelope, A1 condition 3)");
            threw = false;
            try { launch_top_candidates(d_lg.ptr, nullptr, d_un.ptr, 4, 1, 0); }
            catch (const std::invalid_argument&) { threw = true; }
            check(threw, "a token domain below kTopK refuses instead of padding with token 0");
        }

        std::printf("[Test 8b] selector top-k on the TP2 rank-thread pattern (two devices, concurrent)\n");
        {
            using namespace starlight::ops::dflash2;
            int ndev = 0;
            CUDA_CHECK(cudaGetDeviceCount(&ndev));
            struct Geo { int V, C; const char* what; };
            const Geo geos[] = {{248320, 8, "V=248320 (full vocab) C=8 (1 lane)"},
                                {141312, 8, "V=141312 (pruned P2 vocab) C=8 (1 lane)"},
                                {141312, 16, "V=141312 C=16 (2 lanes)"}};
            for (const Geo& g : geos) {
                for (int mode = 0; mode < 2; ++mode) {
#ifndef STARLIGHT_DFLASH2_TOPK_CALLER_WORKSPACE
                    if (mode == 1) { continue; }
#endif
                    const bool ws = (mode == 1);
                    const std::string label = std::string(g.what) +
                        (ws ? " [caller workspace -> split path]" : " [no workspace argument]");
                    CUDA_CHECK(cudaSetDevice(0));
                    const TopkRun solo = topk_on_current_device(g.V, g.C, 3, ws, 0x1234u + g.C);
                    check(solo.ok, (label + ": device 0 alone matches the oracle").c_str());
                    if (!solo.ok) { std::printf("    %s\n", solo.why.c_str()); }
                    if (ndev >= 2) {
                        TopkRun res[2];
                        std::atomic<int> ready{0};
                        std::vector<std::thread> th;
                        for (int d = 0; d < 2; ++d) {
                            th.emplace_back([&, d] {
                                cudaSetDevice(d);
                                ready.fetch_add(1);
                                while (ready.load() < 2) { std::this_thread::yield(); }
                                res[d] = topk_on_current_device(g.V, g.C, 12, ws,
                                                                0x9000u + 17u * static_cast<unsigned>(d) +
                                                                    static_cast<unsigned>(g.C));
                            });
                        }
                        for (auto& t : th) { t.join(); }
                        CUDA_CHECK(cudaSetDevice(0));
                        for (int d = 0; d < 2; ++d) {
                            check(res[d].ok, (label + ": device " + std::to_string(d) +
                                              " concurrent with the other rank").c_str());
                            if (!res[d].ok) { std::printf("    %s\n", res[d].why.c_str()); }
                        }
                    } else {
                        std::printf("  SKIP (only 1 device visible): two-device leg for %s\n",
                                    label.c_str());
                    }
                }
            }
#ifdef STARLIGHT_DFLASH2_TOPK_CALLER_WORKSPACE
            {
                CUDA_CHECK(cudaSetDevice(0));
                DevBuf lg; lg.alloc(static_cast<size_t>(141312) * 8);
                std::int32_t* ids = nullptr; CUDA_CHECK(cudaMalloc(&ids, 16 * 8 * 4));
                DevBuf un; un.alloc(16 * 8);
                void* small_ws = nullptr; CUDA_CHECK(cudaMalloc(&small_ws, 1024));
                bool threw = false;
                try { launch_top_candidates(lg.ptr, ids, un.ptr, 141312, 8, 0, small_ws, 1024); }
                catch (const std::invalid_argument&) { threw = true; }
                const char* split_pin = std::getenv("STARLIGHT_DFLASH2_SPLIT_TOPK");
                const bool single_pinned = split_pin != nullptr && split_pin[0] == '0';
                if (single_pinned) {
                    check(!threw, "SPLIT_TOPK=0 (single-CTA kernel): a tiny caller workspace is never consulted (no refusal)");
                    check(top_candidates_workspace_capacity_bytes(141312, 8) == 0,
                          "SPLIT_TOPK=0 (single-CTA kernel): workspace capacity is 0");
                } else {
                    check(threw, "a caller workspace smaller than the split path needs refuses loudly");
                    check(top_candidates_workspace_capacity_bytes(141312, 8) == 8u * 69 * 16 * 8,
                          "workspace capacity is exactly C*69 chunks*16 keys*8 B (the v2 arm; no phantom constant)");
                }
                check(top_candidates_workspace_capacity_bytes(1024, 8) == 0,
                      "a narrow domain needs no workspace (single-CTA kernel)");
                cudaFree(small_ws); cudaFree(ids);
            }
#endif
        }

        std::printf("[Test 9] block-input assembly (frontier column 0 + mask 1..7)\n");
        {
            using namespace starlight::ops::dflash2;
            const int C9 = 128, TAPS = 6, L9 = 2, BLK = 8;
            std::vector<double> fused = pack_2d<double>(C9, TAPS * L9,
                                                        [&](int d, int col) {
                return static_cast<double>(static_cast<size_t>(col) * C9 + d) * 0.5;
            });
            std::vector<double> anchor(C9 * L9);
            for (int d = 0; d < C9; ++d) {
                anchor[d] = 100.0 + d;
                anchor[C9 + d] = 200.0 + d;
            }
            anchor = represent(anchor);
            std::vector<double> mask(C9);
            for (int d = 0; d < C9; ++d) { mask[d] = 1000.0 + d; }
            mask = represent(mask);
            DevBuf d_a, d_m, d_out;
            d_a.alloc(anchor.size()); d_a.upload(anchor);
            d_m.alloc(mask.size());  d_m.upload(mask);
            d_out.alloc(static_cast<size_t>(C9) * BLK * L9);
            launch_block_input_assemble(d_a.ptr, d_m.ptr, d_out.ptr, C9, L9, BLK, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> o;
            d_out.download(o, static_cast<size_t>(C9) * BLK * L9);
            const auto at = [&](int d, int col) {
                return static_cast<double>(o[at_2d({C9, BLK * L9}, d, col)]);
            };
            const double want0_l0 = anchor[0];
            const double want0_l1 = anchor[C9];
            check(at(0, 0) == want0_l0 && at(0, BLK) == want0_l1,
                  "each lane's column 0 is ITS OWN anchor token's embedding (FIX-C)");
            check(at(0, 0) != at(0, BLK),
                  "the two lanes' column 0 DIFFER (non-vacuous: lane-blind fails here)");
            check(at(3, 1) == mask[3] && at(3, BLK - 1) == mask[3] &&
                  at(3, BLK + 1) == mask[3],
                  "columns 1..7 are the mask row for both lanes");
            bool threw = false;
            try {
                launch_block_input_assemble(d_a.ptr, d_m.ptr, d_out.ptr, C9,
                                            starlight::ops::dflash2::kDFlash2MaxLanes + 1, BLK, 0);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "lanes above the admitted envelope (kDFlash2MaxLanes) refuses");
        }

        std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 1;
    }
}
