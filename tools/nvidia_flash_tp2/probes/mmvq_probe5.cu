#include "native_mmvq.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));          \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)


namespace slgguf::kernels {
size_t iq_row_bytes(int, int64_t) noexcept { abort(); }
void iq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { abort(); }
}

using namespace slgguf::kernels;

struct Cell {
    const char* name;
    int type;
    int n_in, n_out;
};

static uint64_t g_rng = 88172645463325252ull;
static inline uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return uint32_t(g_rng >> 16);
}

static void put_half(uint8_t* p, float v) {
    __half h = __float2half(v);
    memcpy(p, &h, 2);
}
static void fill_weights(std::vector<uint8_t>& h, int type, size_t nblocks, size_t bb) {
    for (auto& b : h) b = uint8_t(rnd());
    for (size_t i = 0; i < nblocks; ++i) {
        uint8_t* b = h.data() + i * bb;
        float d = 0.004f + 0.0005f * float(rnd() % 16);
        switch (type) {
            case 12:
            case 13: put_half(b, d); put_half(b + 2, 0.5f * d); break;
            case 14: put_half(b + 208, d); break;
            case 23: put_half(b, d); break;
            case 20: put_half(b, d); break;
            case 8: put_half(b, d); break;
            default: break;
        }
    }
}

static size_t block_bytes(int type) {
    switch (type) {
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 23: return 136;
        case 20: return 18;
        case 8: return 34;
    }
    return 0;
}
static int block_elems(int type) { return (type == 20 || type == 8) ? 32 : 256; }

__global__ void __launch_bounds__(256) stream_k(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t acc = 0;
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t step = size_t(gridDim.x) * 256;
    for (; i + 3 * step < n; i += 4 * step) {
        uint4 a = p[i], b = p[i + step], c = p[i + 2 * step], d = p[i + 3 * step];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n; i += step) {
        uint4 a = p[i];
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}


namespace slgguf::kernels {
namespace {
template <typename F, int NCOLS, int NW, int ROWS, int U, int MINB, int FLAGS>
__launch_bounds__(NW * WARP, MINB)
__global__ void mmvq_v_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                              float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = F::BPI * NW / WARPS;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    pdl_wait();
    const int x_stride = (FLAGS & 1) ? 0 : n_in / Q8K;
    float tmp[NCOLS][ROWS] = {};
    if constexpr (U == 1) {
        for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
            const int kby = (FLAGS & 1) ? 0 : kbx * F::KBY;
            const int kqs = F::kqs(tid);
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if ((FLAGS & 4) || row0 + i < n_out) {
                    const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                    const typename F::W wv = F::load(w + block, kqs);
                    if constexpr (FLAGS & 2) {
                        unsigned acc = 0;
                        const unsigned* wp = reinterpret_cast<const unsigned*>(&wv);
#pragma unroll
                        for (int k = 0; k < int(sizeof(wv) / 4); ++k) acc ^= wp[k];
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) tmp[j][i] += __uint_as_float(0x3f800000u | (acc & 0x7fffff)) + j;
                    } else {
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                    }
                }
            }
        }
    } else {
        const int kqs = F::kqs(tid);
        for (int kb0 = tid / F::T; kb0 < blocks_per_row; kb0 += BPI * U) {
            typename F::W wv[U][ROWS];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int kbx = kb0 + u * BPI;
#pragma unroll
                for (int i = 0; i < ROWS; ++i)
                    if (kbx < blocks_per_row && row0 + i < n_out)
                        wv[u][i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int kbx = kb0 + u * BPI;
                const int kby = kbx * F::KBY;
#pragma unroll
                for (int i = 0; i < ROWS; ++i)
                    if (kbx < blocks_per_row && row0 + i < n_out)
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            tmp[j][i] += F::apply(wv[u][i], x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template <typename F, int NCOLS, int ROWS, int U, int MINB, int FLAGS>
void launch_v(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
    launch_pdl(mmvq_v_kernel<F, NCOLS, WARPS, ROWS, U, MINB, FLAGS>, dim3(blocks), dim3(WARP, WARPS), 0, s, w, x, y,
               n_in, n_out);
}
}
}


namespace slgguf::kernels {
namespace {
template <typename F, int NCOLS, int NW, int ROWS, int U, int MINB, bool NG>
__launch_bounds__(NW * WARP, MINB)
__global__ void mmvq_p_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                              float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = F::BPI * NW / WARPS;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int kqs = F::kqs(tid);
    int kb0 = tid / F::T;
    typename F::W wv[U][ROWS];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int kbx = kb0 + u * BPI;
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            if (kbx < blocks_per_row && (NG || row0 + i < n_out))
                wv[u][i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
    }
    pdl_wait();
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int kbx = kb0 + u * BPI;
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            if (kbx < blocks_per_row && (NG || row0 + i < n_out))
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)
                    tmp[j][i] += F::apply(wv[u][i], x + std::size_t(j) * x_stride + kby, kqs);
    }
    for (kb0 += BPI * U; kb0 < blocks_per_row; kb0 += BPI * U) {
        typename F::W wn[U][ROWS];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kbx = kb0 + u * BPI;
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (kbx < blocks_per_row && (NG || row0 + i < n_out))
                    wn[u][i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kbx = kb0 + u * BPI;
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (kbx < blocks_per_row && (NG || row0 + i < n_out))
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(wn[u][i], x + std::size_t(j) * x_stride + kby, kqs);
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && (NG || row0 + i < n_out)) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template <typename F, int NCOLS, int ROWS, int U, int MINB, bool NG>
void launch_p(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
    launch_pdl(mmvq_p_kernel<F, NCOLS, WARPS, ROWS, U, MINB, NG>, dim3(blocks), dim3(WARP, WARPS), 0, s, w, x, y, n_in,
               n_out);
}
}
}

struct Variant {
    const char* name;
    int kind;
    int rows, u, minb, ng;
};
static const Variant kVariants[] = {
    {"V R1U1m4 control", 0, 1, 1, 4, 0},
    {"V R2U1m8  noguard", 0, 2, 1, 8, 1},
    {"V R2U1m4  noguard", 0, 2, 1, 4, 1},
    {"V R2U1m6  noguard", 0, 2, 1, 6, 1},
    {"V R2U1m10 noguard", 0, 2, 1, 10, 1},
    {"V R4U1m4  noguard", 0, 4, 1, 4, 1},
    {"V R4U1m6  noguard", 0, 4, 1, 6, 1},
    {"V R4U1m8  noguard", 0, 4, 1, 8, 1},
    {"V R4U1m10 noguard", 0, 4, 1, 10, 1},
    {"P R1U1m8  noguard", 1, 1, 1, 8, 1},
    {"P R2U1m8  noguard", 1, 2, 1, 8, 1},
    {"P R2U1m6  noguard", 1, 2, 1, 6, 1},
    {"P R2U1m10 noguard", 1, 2, 1, 10, 1},
    {"P R2U2m6  noguard", 1, 2, 2, 6, 1},
    {"P R2U2m8  noguard", 1, 2, 2, 8, 1},
    {"P R1U2m8  noguard", 1, 1, 2, 8, 1},
    {"P R1U3m8  noguard", 1, 1, 3, 8, 1},
    {"P R4U1m6  noguard", 1, 4, 1, 6, 1},
    {"P R4U1m8  noguard", 1, 4, 1, 8, 1}};

template <typename F, int NC>
static bool launch_variant(const Variant& v, const void* w, const void* x, float* y, int n_in, int n_out,
                           cudaStream_t s) {
#define VV(R, U, M, FL)                                                                          \
    if (v.kind == 0 && v.rows == R && v.u == U && v.minb == M && v.ng == ((FL) >> 2)) {          \
        launch_v<F, NC, R, U, M, FL>(w, x, y, n_in, n_out, s);                                   \
        return true;                                                                             \
    }
    VV(1, 1, 4, 0) VV(2, 1, 8, 4) VV(2, 1, 4, 4) VV(2, 1, 6, 4)
    if constexpr (NC == 4) { VV(2, 1, 10, 4) VV(4, 1, 4, 4) VV(4, 1, 6, 4) VV(4, 1, 8, 4) VV(4, 1, 10, 4) }
#undef VV
#define PV(R, U, M)                                                                              \
    if (v.kind == 1 && v.rows == R && v.u == U && v.minb == M) {                                 \
        launch_p<F, NC, R, U, M, true>(w, x, y, n_in, n_out, s);                                 \
        return true;                                                                             \
    }
    if constexpr (NC == 4) { PV(1, 1, 8) PV(2, 1, 8) PV(2, 1, 6) PV(2, 1, 10) PV(2, 2, 6) PV(2, 2, 8) PV(1, 2, 8) PV(1, 3, 8) PV(4, 1, 6)
    PV(4, 1, 8) }
#undef PV
    return false;
}

static bool launch_variant_type(int type, int ncols, const Variant& v, const void* w, const void* x, float* y,
                                int n_in, int n_out, cudaStream_t s) {
    using namespace slgguf::kernels;
#define BYTYPE(NC)                                                                               \
    if (ncols == NC) {                                                                           \
        if (type == 12) return launch_variant<Q4KTraits, NC>(v, w, x, y, n_in, n_out, s);        \
        if (type == 13) return launch_variant<Q5KTraits, NC>(v, w, x, y, n_in, n_out, s);        \
        if (type == 14) return launch_variant<Q6KTraits, NC>(v, w, x, y, n_in, n_out, s);        \
    }
    BYTYPE(2) BYTYPE(3) BYTYPE(4) BYTYPE(5)
#undef BYTYPE
    return false;
}

typedef void (*Launch)(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                       int type);

static void launch_shipped(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                           int type) {
    native_mmvq(type, w, x, y, n_in, n_out, ncols, s);
}

struct Timing {
    double us_med, us_min;
};

template <class F>
static Timing time_graph(cudaStream_t s, int launches, int reps, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < launches; ++i) body(i);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<double> v;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        v.push_back(double(ms) * 1000.0 / launches);
    }
    std::sort(v.begin(), v.end());
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return {v[v.size() / 2], v[0]};
}

int main(int argc, char** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 1;
    const int ncols = argc > 2 ? atoi(argv[2]) : 4;
    const std::string only = argc > 3 ? argv[3] : "";
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    printf("device %d %s, %d SMs, L2 %d MB; ncols %d\n", dev, pr.name, pr.multiProcessorCount,
           int(pr.l2CacheSize >> 20), ncols);
    native_mmvq_set_mma(true);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    const Cell cells[] = {
        {"qkv   Q6_K   2560->5120", 14, 2560, 5120},  {"qkv   Q5_K   2560->5120", 13, 2560, 5120},
        {"qkv   Q4_K   2560->5120", 12, 2560, 5120},  {"gate  Q4_K   2560->3072", 12, 2560, 3072},
        {"gate  Q6_K   2560->3072", 14, 2560, 3072},  {"gate  Q5_K   2560->3072", 13, 2560, 3072},
        {"gate  IQ4_XS 2560->3072", 23, 2560, 3072},  {"sout  Q6_K   3072->2560", 14, 3072, 2560},
        {"sout  Q5_K   3072->2560", 13, 3072, 2560},  {"sout  Q4_K   3072->2560", 12, 3072, 2560},
        {"aout  Q6_K   6144->2560", 14, 6144, 2560},  {"aq    Q6_K   2560->12288", 14, 2560, 12288},
        {"aq    Q5_K   2560->12288", 13, 2560, 12288}, {"aq    IQ4_XS 2560->12288", 23, 2560, 12288},
        {"shg   Q4_K   2560->640", 12, 2560, 640},    {"shg   IQ4_XS 2560->640", 23, 2560, 640},
        {"shg   Q6_K   2560->640", 14, 2560, 640},    {"shd   IQ4_NL 640->2560", 20, 640, 2560},
        {"ak    Q6_K   2560->512", 14, 2560, 512},
    };
    printf("%-26s %8s %9s %8s | %9s %8s | %6s\n", "cell", "MB", "us/launch", "GB/s", "ceil us", "GB/s", "ratio");
    for (const Cell& c : cells) {
        if (!only.empty() && std::string(c.name).find(only) == std::string::npos) continue;
        const size_t bb = block_bytes(c.type);
        const size_t nblk = size_t(c.n_in / block_elems(c.type)) * c.n_out;
        const size_t wbytes = nblk * bb;
        const size_t ring_bytes = 256u << 20;
        const int R = int(std::max<size_t>(4, (ring_bytes + wbytes - 1) / wbytes));
        std::vector<uint8_t> hw(wbytes);
        fill_weights(hw, c.type, nblk, bb);
        uint8_t* dw;
        CK(cudaMalloc(&dw, wbytes * R));
        for (int r = 0; r < R; ++r) CK(cudaMemcpy(dw + size_t(r) * wbytes, hw.data(), wbytes, cudaMemcpyHostToDevice));
        std::vector<float> hx(size_t(c.n_in) * ncols);
        for (auto& v : hx) v = (float(rnd() % 2001) - 1000.f) / 1000.f;
        float* dx;
        CK(cudaMalloc(&dx, hx.size() * 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        void* dq;
        const size_t qb = native_q8_1_bytes(c.n_in, ncols);
        CK(cudaMalloc(&dq, qb));
        native_quantize_q8_1(dx, dq, c.n_in, ncols, s);
        float* dy;
        CK(cudaMalloc(&dy, size_t(c.n_out) * ncols * 4));
        uint32_t* dsink;
        CK(cudaMalloc(&dsink, 4));
        CK(cudaStreamSynchronize(s));

        const int N = 64;
        Timing t = time_graph(s, N, 15, [&](int i) {
            launch_shipped(dw + size_t((i * 7) % R) * wbytes, dq, dy, c.n_in, c.n_out, ncols, s, c.type);
        });
        Timing tc = time_graph(s, N, 15, [&](int i) {
            const uint4* p = reinterpret_cast<const uint4*>(dw + size_t((i * 7) % R) * wbytes);
            const size_t n = wbytes / 16;
            const unsigned blocks = unsigned(std::min<size_t>(pr.multiProcessorCount * 8, (n + 255) / 256));
            stream_k<<<blocks, 256, 0, s>>>(p, n, dsink);
        });
        const double mb = double(wbytes) / 1e6;
        printf("%-26s %8.2f %9.2f %8.1f | %9.2f %8.1f | %6.2f\n", c.name, mb, t.us_med, wbytes / t.us_med / 1e3,
               tc.us_med, wbytes / tc.us_med / 1e3, t.us_med / tc.us_med);

        if (c.type == 12 || c.type == 13 || c.type == 14) {
            std::vector<float> yref(size_t(c.n_out) * ncols), yv(size_t(c.n_out) * ncols);
            launch_shipped(dw, dq, dy, c.n_in, c.n_out, ncols, s, c.type);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(yref.data(), dy, yref.size() * 4, cudaMemcpyDeviceToHost));
            printf("    variants (us/launch, speed vs shipped, bit mismatches):");
            for (const Variant& v : kVariants) {
                CK(cudaMemset(dy, 0xff, yref.size() * 4));
                if (!launch_variant_type(c.type, ncols, v, dw, dq, dy, c.n_in, c.n_out, s)) {
                    printf(" %s=n/a", v.name);
                    continue;
                }
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(yv.data(), dy, yv.size() * 4, cudaMemcpyDeviceToHost));
                size_t bad = 0;
                for (size_t k = 0; k < yv.size(); ++k)
                    if (memcmp(&yv[k], &yref[k], 4) != 0) ++bad;
                Timing tv = time_graph(s, N, 15, [&](int i) {
                    launch_variant_type(c.type, ncols, v, dw + size_t((i * 7) % R) * wbytes, dq, dy, c.n_in, c.n_out, s);
                });
                printf("\n      %-22s %7.2f us  %5.2fx  %zu", v.name, tv.us_med, t.us_med / tv.us_med, bad);
            }
            printf("\n");
        }
        fflush(stdout);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dq);
        cudaFree(dy);
        cudaFree(dsink);
    }
    return 0;
}
