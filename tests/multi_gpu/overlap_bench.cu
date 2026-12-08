#include "ops/linear/iq/iq_wide.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace starlight::ops::detail::iq;

#define CK(x)                                                                                            \
    do {                                                                                                 \
        const cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } \
    } while (0)
#define NK(x)                                                                                            \
    do {                                                                                                 \
        const ncclResult_t e_ = (x);                                                                     \
        if (e_ != ncclSuccess) { std::printf("NCCL error %s at %s:%d\n", ncclGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } \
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

struct Mat { int fmt, ns, n, k; std::vector<std::uint8_t*> w; int copies; int plan; };

struct Dev {
    int id = 0;
    cudaStream_t sc{}, sm{};
    ncclComm_t comm{};
    std::vector<Mat> mats;
    std::uint16_t *x = nullptr, *out = nullptr;
    std::uint8_t* act = nullptr;
    float* ws = nullptr;
    __nv_bfloat16* arb = nullptr;
    cudaEvent_t ev_c{}, ev_m{};
};

static Mat make_mat(int fmt, int ns, int n, int k) {
    Mat m{fmt, ns, n, k, {}, 0, 0};
    const std::size_t rows = static_cast<std::size_t>(n) * ns;
    const std::size_t bytes = rows * (k / 256) * block_bytes(fmt);
    m.copies = static_cast<int>((std::size_t{80} << 20) / bytes + 2);
    m.copies = m.copies > 3 ? 3 : m.copies;
    for (int c = 0; c < m.copies; ++c) {
        std::uint8_t* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        fill_bytes<<<1024, 256>>>(p, bytes, 17 + c);
        fix_scales<<<1024, 256>>>(p, rows * (k / 256), block_bytes(fmt));
        m.w.push_back(p);
    }
    m.plan = wide_plan(ns, n, k, plan_sms());
    return m;
}

static void enqueue_compute(Dev& d, int rep, cudaStream_t s) {
    CK(cudaSetDevice(d.id));
    for (Mat& m : d.mats) {
        for (int slice = 0; slice < 4; ++slice) {
            const std::uint8_t* w = m.w[(rep + slice) % m.copies];
            launch_quantize_wide(d.x, d.act, m.k, 128, false, 16, m.fmt, s);
            if (m.ns == 2) {
                launch_wide<2>(m.fmt, w, d.act, m.n, m.k, 128, SwigluMmaEpilogue{d.out, m.n}, s, d.ws, 1);
            } else {
                int ks = m.plan > 1 ? m.plan : 1;
                while (ks > 1 && wide_ws_bytes(ks, 128, m.n) > (std::size_t{24} << 20)) { --ks; }
                launch_wide<1>(m.fmt, w, d.act, m.n, m.k, 128, StoreEpilogue{d.out, m.n}, s, d.ws, ks);
            }
        }
    }
}

int main(int argc, char** argv) {
    int layers = 24, reps = 3, ar_tokens = 512, ars = 2, blocks = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layers" && i + 1 < argc) { layers = std::atoi(argv[++i]); }
        else if (a == "--reps" && i + 1 < argc) { reps = std::atoi(argv[++i]); }
        else if (a == "--ar-tokens" && i + 1 < argc) { ar_tokens = std::atoi(argv[++i]); }
        else if (a == "--ars" && i + 1 < argc) { ars = std::atoi(argv[++i]); }
        else if (a == "--blocks" && i + 1 < argc) { blocks = std::atoi(argv[++i]); }
    }
    (void)blocks;
    int n_dev = 0;
    CK(cudaGetDeviceCount(&n_dev));
    if (n_dev < 2) { std::printf("needs two cards\n"); return 2; }
    int devs[2] = {0, 1};
    ncclComm_t comms[2];
    NK(ncclCommInitAll(comms, 2, devs));
    int lo = 0, hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    Dev dv[2];
    const std::size_t ar_elems = static_cast<std::size_t>(ar_tokens) * 5120;
    for (int r = 0; r < 2; ++r) {
        Dev& d = dv[r];
        d.id = r;
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithPriority(&d.sc, cudaStreamNonBlocking, lo));
        CK(cudaStreamCreateWithPriority(&d.sm, cudaStreamNonBlocking, hi));
        CK(cudaEventCreateWithFlags(&d.ev_c, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&d.ev_m, cudaEventDisableTiming));
        d.comm = comms[r];
        d.mats.push_back(make_mat(kFmtIq4Xs, 2, 8704, 5120));
        d.mats.push_back(make_mat(kFmtIq3S, 1, 5120, 8704));
        d.mats.push_back(make_mat(kFmtIq3S, 1, 8192, 5120));
        CK(cudaMalloc(&d.x, static_cast<std::size_t>(128) * 8704 * 2));
        CK(cudaMalloc(&d.out, static_cast<std::size_t>(128) * 17408 * 2));
        CK(cudaMalloc(&d.act, static_cast<std::size_t>(2) * 8704 * 128 + 8192));
        CK(cudaMalloc(&d.ws, std::size_t{24} << 20));
        CK(cudaMalloc(&d.arb, ar_elems * 2));
        fill_bf16<<<256, 256>>>(d.x, static_cast<std::size_t>(128) * 8704);
        CK(cudaMemset(d.arb, 0, ar_elems * 2));
        wide_configure_all();
        CK(cudaDeviceSynchronize());
    }
    std::printf("planner on %d SMs: ", plan_sms());
    for (const Mat& m : dv[0].mats) { std::printf("[fmt %d ns %d %dx%d plan %d] ", m.fmt, m.ns, m.n, m.k, m.plan); }
    std::printf("\n");

    auto enqueue_ar = [&](cudaStream_t s0, cudaStream_t s1) {
        NK(ncclGroupStart());
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            for (int a = 0; a < ars; ++a) { NK(ncclAllReduce(dv[r].arb, dv[r].arb, ar_elems, ncclBfloat16, ncclSum, dv[r].comm, r == 0 ? s0 : s1)); }
        }
        NK(ncclGroupEnd());
    };
    auto sync_all = [&] { for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaDeviceSynchronize()); } };
    auto wall = [&](auto&& body) {
        sync_all();
        const auto t0 = std::chrono::steady_clock::now();
        body();
        sync_all();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };

    for (const char* mode : {"compute", "comm", "serial", "overlap"}) {
        double best = 1e18;
        for (int rep = 0; rep < reps + 1; ++rep) {
            const double us = wall([&] {
                if (std::string(mode) == "compute") {
                    for (int l = 0; l < layers; ++l) { for (int r = 0; r < 2; ++r) { enqueue_compute(dv[r], l, dv[r].sc); } }
                } else if (std::string(mode) == "comm") {
                    for (int l = 0; l < layers; ++l) { enqueue_ar(dv[0].sm, dv[1].sm); }
                } else if (std::string(mode) == "serial") {
                    for (int l = 0; l < layers; ++l) {
                        for (int r = 0; r < 2; ++r) { enqueue_compute(dv[r], l, dv[r].sc); }
                        enqueue_ar(dv[0].sc, dv[1].sc);
                    }
                } else {
                    for (int l = 0; l < layers; ++l) {
                        for (int r = 0; r < 2; ++r) {
                            enqueue_compute(dv[r], l, dv[r].sc);
                            CK(cudaEventRecord(dv[r].ev_c, dv[r].sc));
                        }
                        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamWaitEvent(dv[r].sm, dv[r].ev_c, 0)); }
                        enqueue_ar(dv[0].sm, dv[1].sm);
                    }
                }
            });
            if (rep > 0 && us < best) { best = us; }
        }
        std::printf("%-8s %9.1f us total   %8.1f us per layer  (layers %d, %d x %d-token all-reduces per layer)\n", mode, best, best / layers, layers, ars, ar_tokens);
    }
    return 0;
}
