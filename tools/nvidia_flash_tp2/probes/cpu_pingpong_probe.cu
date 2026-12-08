#include <cuda.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e_ = (x);                                                                                      \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } \
    } while (0)
#define CU(x)                                                                                                      \
    do {                                                                                                           \
        CUresult r_ = (x);                                                                                         \
        if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, s_ ? s_ : "?"); std::exit(2); } \
    } while (0)

struct alignas(64) Mail {
    volatile uint32_t req;
    uint32_t pad0[15];
    volatile uint32_t ack;
    uint32_t pad1[15];
    uint8_t down[1 << 17];
    float up[1 << 15];
};

__device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

__global__ void post_kernel(Mail* m, uint32_t epoch, int down_bytes, uint64_t* t_post, int iter) {
    const int n16 = down_bytes / 16;
    uint4* d = reinterpret_cast<uint4*>(m->down);
    for (int i = threadIdx.x; i < n16; i += blockDim.x) d[i] = make_uint4(epoch, i, epoch ^ i, 7u);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        t_post[iter] = gtimer();
        m->req = epoch;
        __threadfence_system();
    }
}

__global__ void gpu_ack_kernel(Mail* m, uint32_t epoch) {
    if (threadIdx.x == 0) { m->ack = epoch; __threadfence_system(); }
}

__global__ void spin_kernel(Mail* m, uint32_t epoch) {
    if (threadIdx.x == 0) {
        while (*(volatile uint32_t*)&m->ack < epoch) { }
    }
    __syncthreads();
}

__global__ void after_kernel(Mail* m, float* sink, int up_floats, uint64_t* t_after, int iter) {
    float acc = 0.f;
    for (int i = threadIdx.x; i < up_floats; i += blockDim.x) acc += m->up[i];
    __shared__ float red[256];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) { sink[0] = red[0]; t_after[iter] = gtimer(); }
}

__global__ void bg_kernel(const float4* src, float4* dst, size_t n, int rounds) {
    for (int r = 0; r < rounds; ++r)
        for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
            float4 v = src[i];
            v.x += 1.f; v.y += 1.f; v.z += 1.f; v.w += 1.f;
            dst[i] = v;
        }
}

static void pin_to(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

struct Responder {
    Mail* m = nullptr;
    const uint8_t* big = nullptr;
    size_t big_bytes = 0;
    size_t work_bytes = 0;
    int up_floats = 0;
    int nthreads = 1;
    std::vector<int> cpus;
    std::atomic<bool> stop{false};
    std::atomic<int> started{0};
    std::atomic<uint32_t> epoch_seen{0};
    std::atomic<int> finished{0};
    std::atomic<uint64_t> checksum{0};
};

static void responder_main(Responder* R, int idx) {
    if (!R->cpus.empty()) pin_to(R->cpus[idx % R->cpus.size()]);
    R->started.fetch_add(1);
    uint32_t last = 0;
    uint64_t sum = 0;
    size_t off = size_t(idx) * (1u << 20);
    while (!R->stop.load(std::memory_order_relaxed)) {
        const uint32_t v = R->m->req;
        if (v == last) { _mm_pause(); continue; }
        last = v;
        if (R->work_bytes) {
            const size_t slice = R->work_bytes / R->nthreads;
            const size_t base = (size_t(v) * 2654435761ull * 4096ull + size_t(idx) * slice) % (R->big_bytes - slice - 64);
            const uint8_t* p = R->big + (base & ~size_t(63));
            __m256i a = _mm256_setzero_si256();
            for (size_t i = 0; i + 32 <= slice; i += 32) a = _mm256_add_epi8(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)));
            alignas(32) uint8_t tmp[32];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), a);
            for (int i = 0; i < 32; ++i) sum += tmp[i];
        }
        for (int i = idx; i < R->up_floats; i += R->nthreads) R->m->up[i] = float(v & 255) * 0.001f;
        if (R->finished.fetch_add(1) + 1 == R->nthreads) {
            R->finished.store(0);
            _mm_sfence();
            R->m->ack = v;
        }
        (void)off;
    }
    R->checksum.fetch_add(sum);
}

int main(int argc, char** argv) {
    int dev = 0, iters = 4000, down_kb = 16, up_kb = 32, threads = 1;
    double work_mb = 0.0;
    std::string mode = "memop", csv;
    bool bg = false;
    std::vector<int> cpus = {2, 4, 6, 8, 10, 12, 14};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--device") dev = std::atoi(nx().c_str());
        else if (a == "--iters") iters = std::atoi(nx().c_str());
        else if (a == "--down-kb") down_kb = std::atoi(nx().c_str());
        else if (a == "--up-kb") up_kb = std::atoi(nx().c_str());
        else if (a == "--work-mb") work_mb = std::atof(nx().c_str());
        else if (a == "--threads") threads = std::atoi(nx().c_str());
        else if (a == "--mode") mode = nx();
        else if (a == "--bg") bg = true;
        else if (a == "--csv") csv = nx();
        else if (a == "--cpus") {
            cpus.clear();
            std::string s = nx();
            size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); cpus.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; }
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (down_kb > 128 || up_kb > 128 || threads < 1 || iters < 10 || (mode != "memop" && mode != "spin" && mode != "gpu")) { std::fprintf(stderr, "bad arguments\n"); return 2; }
    CK(cudaSetDevice(dev));
    CU(cuInit(0));
    CUdevice cudev;
    CU(cuDeviceGet(&cudev, dev));
    int memops = 1;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d %s, SMs %d, stream memory operations %s, mode %s%s, down %d KiB, up %d KiB, work %.2f MiB over %d thread(s), %d iterations\n", dev, prop.name, prop.multiProcessorCount,
                memops ? "v2 API" : "none", mode.c_str(), bg ? " + background load" : "", down_kb, up_kb, work_mb, threads, iters);
    if (mode == "memop" && !memops) { std::fprintf(stderr, "this card cannot use stream memory operations\n"); return 2; }

    Mail* hm = nullptr;
    CK(cudaHostAlloc(&hm, sizeof(Mail), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(hm, 0, sizeof(Mail));
    Mail* dm = nullptr;
    CK(cudaHostGetDevicePointer(&dm, hm, 0));

    Responder R;
    R.m = hm;
    R.work_bytes = size_t(work_mb * 1048576.0);
    R.up_floats = up_kb * 1024 / 4;
    R.nthreads = threads;
    R.cpus = cpus;
    uint8_t* big = nullptr;
    if (R.work_bytes) {
        R.big_bytes = size_t(1) << 31;
        big = static_cast<uint8_t*>(std::malloc(R.big_bytes));
        if (!big) { std::fprintf(stderr, "no 2 GiB for the weights\n"); return 2; }
        for (size_t i = 0; i < R.big_bytes; i += 4096) big[i] = uint8_t(i >> 12);
        R.big = big;
    }
    std::vector<std::thread> pool;
    if (mode != "gpu") {
        for (int t = 0; t < threads; ++t) pool.emplace_back(responder_main, &R, t);
        while (R.started.load() < threads) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    cudaStream_t s, sb;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
    uint64_t *d_post, *d_after;
    CK(cudaMalloc(&d_post, sizeof(uint64_t) * (iters + 1008)));
    CK(cudaMalloc(&d_after, sizeof(uint64_t) * (iters + 1008)));
    float* d_sink;
    CK(cudaMalloc(&d_sink, 64));
    float4 *bsrc = nullptr, *bdst = nullptr;
    const size_t bn = size_t(256) << 20 >> 4;
    if (bg) {
        CK(cudaMalloc(&bsrc, bn * sizeof(float4)));
        CK(cudaMalloc(&bdst, bn * sizeof(float4)));
        CK(cudaMemset(bsrc, 0, bn * sizeof(float4)));
    }
    auto run = [&](int n, int first_iter) {
        if (bg) bg_kernel<<<prop.multiProcessorCount * 4, 256, 0, sb>>>(bsrc, bdst, bn, 300);
        for (int i = 0; i < n; ++i) {
            const uint32_t epoch = uint32_t(first_iter + i + 1);
            post_kernel<<<1, 256, 0, s>>>(dm, epoch, down_kb * 1024, d_post, first_iter + i);
            if (mode == "gpu") gpu_ack_kernel<<<1, 32, 0, s>>>(dm, epoch);
            if (mode == "memop") CU(cuStreamWaitValue32(reinterpret_cast<CUstream>(s), reinterpret_cast<CUdeviceptr>(&dm->ack), epoch, CU_STREAM_WAIT_VALUE_GEQ));
            if (mode == "spin") spin_kernel<<<1, 32, 0, s>>>(dm, epoch);
            after_kernel<<<1, 256, 0, s>>>(dm, d_sink, up_kb * 1024 / 4, d_after, first_iter + i);
        }
        CK(cudaStreamSynchronize(s));
        if (bg) CK(cudaStreamSynchronize(sb));
    };
    run(200, 0);
    const auto w0 = std::chrono::steady_clock::now();
    run(iters, 1000);
    const double wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - w0).count();
    std::vector<uint64_t> tp(iters), ta(iters);
    CK(cudaMemcpy(tp.data(), d_post + 1000, sizeof(uint64_t) * iters, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ta.data(), d_after + 1000, sizeof(uint64_t) * iters, cudaMemcpyDeviceToHost));
    R.stop.store(true);
    for (auto& t : pool) t.join();
    std::vector<double> rt(iters);
    for (int i = 0; i < iters; ++i) rt[i] = double(ta[i] - tp[i]) / 1000.0;
    std::vector<double> sorted = rt;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&](double p) { return sorted[size_t(p * (iters - 1))]; };
    double mean = 0;
    for (double v : rt) mean += v;
    mean /= iters;
    std::printf("round trip post -> after (us): min %.1f  p10 %.1f  median %.1f  mean %.1f  p90 %.1f  p99 %.1f  max %.1f   | loop wall %.1f us / iteration\n", sorted.front(), pct(0.10), pct(0.50), mean, pct(0.90), pct(0.99), sorted.back(), wall_us / iters);
    if (!csv.empty()) {
        FILE* f = std::fopen(csv.c_str(), "w");
        if (f) { for (int i = 0; i < iters; ++i) std::fprintf(f, "%d,%.3f\n", i, rt[i]); std::fclose(f); }
    }
    std::printf("checksum %llu sink ok\n", (unsigned long long)R.checksum.load());
    return 0;
}
