#include "ops/linear/iq/iq_gemv.cuh"
#include "ops/linear/iq/iq_mma.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace starlight::ops::detail::iq;

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        const cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } \
    } while (0)

__global__ void fill_bytes(std::uint8_t* p, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U + seed;
        h ^= h >> 15; h *= 2246822519U; h ^= h >> 13; h *= 3266489917U; h ^= h >> 16;
        p[i] = static_cast<std::uint8_t>(h);
    }
}
__global__ void fix_scales(std::uint8_t* p, std::size_t nblocks, int bs) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < nblocks; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        p[i * bs] = 0x00; p[i * bs + 1] = 0x3C;
    }
}
__global__ void fill_bf16(std::uint16_t* p, std::size_t n) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U;
        h ^= h >> 15; h *= 2246822519U; h ^= h >> 13;
        const float v = (static_cast<int>(h & 0xFFFFU) - 32768) * (1.0f / 16384.0f);
        p[i] = static_cast<std::uint16_t>(__float_as_uint(v) >> 16);
    }
}

__global__ __launch_bounds__(256) void spin_kernel(long long cycles, const std::uint8_t* pf, unsigned pf_bytes, int mode, unsigned chunk) {
    if (pf_bytes != 0 && blockIdx.x == 0) {
        if (mode == 1) {
            if (threadIdx.x == 0) {
                for (unsigned off = 0; off < pf_bytes; off += chunk) {
                    const unsigned n = (pf_bytes - off) < chunk ? (pf_bytes - off) : chunk;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pf + off), "r"(n) : "memory");
                }
            }
        } else if (mode == 2) {
            for (unsigned off = threadIdx.x * 128U; off < pf_bytes; off += 256U * 128U) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + off));
            }
        }
    }
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

__global__ __launch_bounds__(1024) void ar_helpers_kernel(long long cycles, const std::uint8_t* pf, unsigned lines) {
    if (blockIdx.x != 0) {
        const unsigned helper_threads = (gridDim.x - 1u) * blockDim.x;
        for (unsigned line = (blockIdx.x - 1u) * blockDim.x + threadIdx.x; line < lines; line += helper_threads) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + static_cast<std::size_t>(line) * 128u));
        }
        return;
    }
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

__global__ __launch_bounds__(256) void prefetch_lines_kernel(const std::uint8_t* p, unsigned bytes) {
    const unsigned lines = bytes >> 7;
    for (unsigned i = blockIdx.x * 256U + threadIdx.x; i < lines; i += gridDim.x * 256U) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + static_cast<std::size_t>(i) * 128));
    }
}
__global__ __launch_bounds__(256) void prefetch_paced_kernel(const std::uint8_t* p, unsigned bytes, unsigned ns) {
    const unsigned lines = bytes >> 7;
    for (unsigned i = blockIdx.x * 256U + threadIdx.x; i < lines; i += gridDim.x * 256U) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + static_cast<std::size_t>(i) * 128));
        if (ns != 0) { __nanosleep(ns); }
    }
}
__global__ __launch_bounds__(32) void prefetch_bulk_kernel(const std::uint8_t* p, unsigned bytes, unsigned chunk) {
    const unsigned nchunks = (bytes + chunk - 1) / chunk;
    if (threadIdx.x != 0) { return; }
    for (unsigned c = blockIdx.x; c < nchunks; c += gridDim.x) {
        const unsigned off = c * chunk;
        const unsigned n   = (bytes - off) < chunk ? (bytes - off) : chunk;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p + off), "r"(n) : "memory");
    }
}

__global__ void flush_kernel(const uint4* p, std::size_t n16, unsigned* sink) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n16; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678U) { *sink = acc; }
}

struct Shape { int fmt, n, k; const char* name; };
static const Shape kG[4] = {{kFmtIq3S, 8192, 5120, "g1 GDN-in  IQ3_S  8192x5120"},
                            {kFmtIq3S, 5120, 3072, "g2 GDN-out IQ3_S  5120x3072"},
                            {kFmtIq4Xs, 17408, 5120, "g3 gate_up IQ4_XS 17408x5120"},
                            {kFmtIq3S, 5120, 8704, "g4 down    IQ3_S  5120x8704"}};

int main(int argc, char** argv) {
    int layers = 24, sets = 6, reps = 60;
    std::string variant = "full", mode_s = "bulk";
    double pf_mb[4] = {0, 0, 0, 0};
    unsigned chunk_kb = 64;
    double spin_scale = 1.0;
    std::string exp = "chain";
    int side_grid = 36;
    unsigned pace_ns = 0;
    bool join_late = false;
    int iso_g = 2;
    int helper_blocks = 8;
    bool no_quant = false;
    double lead_us = 30.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--layers") { layers = std::atoi(next()); }
        else if (a == "--sets") { sets = std::atoi(next()); }
        else if (a == "--reps") { reps = std::atoi(next()); }
        else if (a == "--variant") { variant = next(); }
        else if (a == "--mode") { mode_s = next(); }
        else if (a == "--chunk-kb") { chunk_kb = static_cast<unsigned>(std::atoi(next())); }
        else if (a == "--spin-scale") { spin_scale = std::atof(next()); }
        else if (a == "--pf") { std::sscanf(next(), "%lf,%lf,%lf,%lf", &pf_mb[0], &pf_mb[1], &pf_mb[2], &pf_mb[3]); }
        else if (a == "--exp") { exp = next(); }
        else if (a == "--noquant") { no_quant = true; }
        else if (a == "--side-grid") { side_grid = std::atoi(next()); }
        else if (a == "--pace-ns") { pace_ns = static_cast<unsigned>(std::atoi(next())); }
        else if (a == "--join-late") { join_late = std::atoi(next()) != 0; }
        else if (a == "--g") { iso_g = std::atoi(next()); }
        else if (a == "--helper-blocks") { helper_blocks = std::atoi(next()); }
        else if (a == "--lead-us") { lead_us = std::atof(next()); }
        else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    const int mode = mode_s == "bulk" ? 1 : (mode_s == "lines" ? 2 : (mode_s == "helpers" ? 3 : 0));
    const int side = mode_s == "side" ? 1 : (mode_s == "sidebulk" ? 2 : 0);
    const bool do_gemm = variant != "spin", do_spin = variant != "gemm";
    int sms = 0, clk_khz = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
    mma_configure_all();

    std::vector<std::uint8_t*> w(static_cast<std::size_t>(sets) * 4);
    std::size_t wbytes[4];
    for (int g = 0; g < 4; ++g) { wbytes[g] = static_cast<std::size_t>(kG[g].n) * (kG[g].k / 256) * block_bytes(kG[g].fmt); }
    for (int s = 0; s < sets; ++s) {
        for (int g = 0; g < 4; ++g) {
            CK(cudaMalloc(&w[s * 4 + g], wbytes[g]));
            fill_bytes<<<1024, 256>>>(w[s * 4 + g], wbytes[g], 17 + s * 4 + g);
            fix_scales<<<1024, 256>>>(w[s * 4 + g], static_cast<std::size_t>(kG[g].n) * (kG[g].k / 256), block_bytes(kG[g].fmt));
        }
    }
    constexpr int T = 8;
    std::uint16_t* x[4];
    std::uint8_t* act[4];
    std::uint16_t* out[4];
    for (int g = 0; g < 4; ++g) {
        CK(cudaMalloc(&x[g], static_cast<std::size_t>(T) * kG[g].k * 2));
        CK(cudaMalloc(&act[g], mma_act_bytes(64, kG[g].k)));
        CK(cudaMalloc(&out[g], static_cast<std::size_t>(T) * kG[g].n * 2));
        fill_bf16<<<256, 256>>>(x[g], static_cast<std::size_t>(T) * kG[g].k);
    }
    CK(cudaDeviceSynchronize());

    const double cyc_per_us = clk_khz / 1000.0 * spin_scale;
    auto spin = [&](cudaStream_t s, double us, int grid, const std::uint8_t* pf, double pf_mbytes) {
        if (!do_spin) { return; }
        unsigned pfb = static_cast<unsigned>(pf_mbytes * 1048576.0) & ~15U;
        if (mode == 3) {
            if (grid == 2 && pfb >= 128U) {
                ar_helpers_kernel<<<1 + helper_blocks, 1024, 0, s>>>(static_cast<long long>(us * cyc_per_us), pf, pfb >> 7);
            } else {
                spin_kernel<<<grid, 256, 0, s>>>(static_cast<long long>(us * cyc_per_us), nullptr, 0U, 0, chunk_kb * 1024U);
            }
            return;
        }
        spin_kernel<<<grid, 256, 0, s>>>(static_cast<long long>(us * cyc_per_us), pfb ? pf : nullptr, mode == 0 ? 0U : pfb, mode, chunk_kb * 1024U);
    };
    auto quant = [&](cudaStream_t s, int g) { if (no_quant) { return; } launch_quantize_mma(x[g], act[g], kG[g].k, T, 8, false, 16, kG[g].fmt, s); };
    auto gemm = [&](cudaStream_t s, int set, int g) {
        if (!do_gemm) { return; }
        launch_mma<1>(kG[g].fmt, 8, w[set * 4 + g], act[g], kG[g].n, kG[g].k, T, StoreEpilogue{out[g], kG[g].n}, s);
    };

    cudaStream_t s, s2;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> evs;
    auto new_event = [&]() { cudaEvent_t e; cudaEventCreateWithFlags(&e, cudaEventDisableTiming); evs.push_back(e); return e; };
    auto fork_prefetch = [&](cudaStream_t st, const std::uint8_t* ptr, double mbytes) -> cudaEvent_t {
        if (side == 0 || mbytes <= 0) { return nullptr; }
        const unsigned pfb = static_cast<unsigned>(mbytes * 1048576.0) & ~127U;
        cudaEvent_t f = new_event(), j = new_event();
        cudaEventRecord(f, st);
        cudaStreamWaitEvent(s2, f, 0);
        if (side == 1) {
            if (pace_ns != 0) { prefetch_paced_kernel<<<side_grid, 256, 0, s2>>>(ptr, pfb, pace_ns); }
            else { prefetch_lines_kernel<<<side_grid, 256, 0, s2>>>(ptr, pfb); }
        }
        else { prefetch_bulk_kernel<<<side_grid, 32, 0, s2>>>(ptr, pfb, chunk_kb * 1024U); }
        cudaEventRecord(j, s2);
        return j;
    };
    auto join = [&](cudaStream_t st, cudaEvent_t j) { if (j != nullptr) { cudaStreamWaitEvent(st, j, 0); } };
    auto chain = [&](cudaStream_t st) {
        cudaEvent_t j1_prev = nullptr;
        for (int l = 0; l < layers; ++l) {
            const int set = l % sets, nset = (l + 1) % sets;
            spin(st, 3.0, 8, nullptr, 0);
            if (!join_late) { join(st, j1_prev); }
            if (do_gemm) { quant(st, 0); }
            gemm(st, set, 0);
            if (join_late) { join(st, j1_prev); }
            cudaEvent_t j2 = fork_prefetch(st, w[set * 4 + 1], pf_mb[1]);
            spin(st, 7.5, 8, w[set * 4 + 1], pf_mb[1]);
            spin(st, 16.0, 4, nullptr, 0);
            spin(st, 2.0, 8, nullptr, 0);
            if (!join_late) { join(st, j2); }
            if (do_gemm) { quant(st, 1); }
            gemm(st, set, 1);
            if (join_late) { join(st, j2); }
            cudaEvent_t j3 = fork_prefetch(st, w[set * 4 + 2], pf_mb[2]);
            spin(st, 17.0, 2, w[set * 4 + 2], pf_mb[2]);
            spin(st, 3.0, 8, nullptr, 0);
            if (!join_late) { join(st, j3); }
            if (do_gemm) { quant(st, 2); }
            gemm(st, set, 2);
            if (join_late) { join(st, j3); }
            cudaEvent_t j4 = fork_prefetch(st, w[set * 4 + 3], pf_mb[3]);
            spin(st, 1.8, 8, w[set * 4 + 3], pf_mb[3]);
            if (!join_late) { join(st, j4); }
            if (do_gemm) { quant(st, 3); }
            gemm(st, set, 3);
            if (join_late) { join(st, j4); }
            cudaEvent_t j1 = fork_prefetch(st, w[nset * 4 + 0], pf_mb[0]);
            spin(st, 17.0, 2, w[nset * 4 + 0], pf_mb[0]);
            j1_prev = j1;
        }
        join(st, j1_prev);
    };

    if (exp == "isolate") {
        std::uint8_t* flush_buf = nullptr;
        unsigned* sink = nullptr;
        const std::size_t flush_bytes = std::size_t{192} << 20;
        CK(cudaMalloc(&flush_buf, flush_bytes));
        CK(cudaMalloc(&sink, 4));
        fill_bytes<<<1024, 256>>>(flush_buf, flush_bytes, 99);
        CK(cudaDeviceSynchronize());
        launch_quantize_mma(x[iso_g], act[iso_g], kG[iso_g].k, T, 8, false, 16, kG[iso_g].fmt, s);
        CK(cudaStreamSynchronize(s));
        cudaEvent_t i0, i1;
        CK(cudaEventCreate(&i0)); CK(cudaEventCreate(&i1));
        double tot = 0;
        const int iters = 200;
        for (int it = 0; it < iters + 10; ++it) {
            const int set = it % sets;
            flush_kernel<<<sms * 4, 256, 0, s>>>(reinterpret_cast<const uint4*>(flush_buf), flush_bytes / 16, sink);
            spin(s, lead_us, 2, w[set * 4 + iso_g], pf_mb[iso_g]);
            CK(cudaEventRecord(i0, s));
            launch_mma<1>(kG[iso_g].fmt, 8, w[set * 4 + iso_g], act[iso_g], kG[iso_g].n, kG[iso_g].k, T, StoreEpilogue{out[iso_g], kG[iso_g].n}, s);
            CK(cudaEventRecord(i1, s));
            CK(cudaEventSynchronize(i1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, i0, i1));
            if (it >= 10) { tot += ms * 1000.0; }
        }
        std::printf("isolate %-30s lead=%.0f us mode=%-5s pf=%.1f MB chunk=%uKB : GEMM %8.2f us (%.1f MB weights)\n", kG[iso_g].name, lead_us, mode_s.c_str(), pf_mb[iso_g], chunk_kb, tot / iters, wbytes[iso_g] / 1e6);
        return 0;
    }

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    chain(s);
    CK(cudaStreamEndCapture(s, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 4; ++i) { CK(cudaGraphLaunch(exec, s)); }
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double best = 1e30, sum = 0;
    for (int rep = 0; rep < reps; ++rep) {
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(exec, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1000.0 / layers;
        best = std::min(best, us);
        sum += us;
    }
    CK(cudaGetLastError());
    std::printf("variant=%-4s mode=%-5s pf=[%.1f,%.1f,%.1f,%.1f] MB chunk=%uKB layers=%d sets=%d : per layer  mean %8.2f us   best %8.2f us   [%d SMs, %.0f MHz]\n", variant.c_str(), mode_s.c_str(),
                pf_mb[0], pf_mb[1], pf_mb[2], pf_mb[3], chunk_kb, layers, sets, sum / reps, best, sms, clk_khz / 1000.0);
    return 0;
}
