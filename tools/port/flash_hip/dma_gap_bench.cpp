#include <hip/hip_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        const hipError_t e_ = (x);                                                                   \
        if (e_ != hipSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

__global__ void tiny(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 1.0001f + 1.0f;
}

__global__ void mid(const float4* __restrict__ w, float* out, int n4) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float acc = 0.f;
    for (int i = t; i < n4; i += stride) {
        const float4 v = w[i];
        acc += v.x + v.y + v.z + v.w;
    }
    out[t] = out[t] * 0.5f + acc * 1e-30f;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    int n = 4000, depth = 4, every = 32, gnodes = 0, with_mid = 0;
    std::size_t mib = 2, region_mib = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--n") n = std::atoi(argv[i + 1]);
        else if (a == "--depth") depth = std::atoi(argv[i + 1]);
        else if (a == "--mib") mib = static_cast<std::size_t>(std::atol(argv[i + 1]));
        else if (a == "--every") every = std::atoi(argv[i + 1]);
        else if (a == "--graph") gnodes = std::atoi(argv[i + 1]);
        else if (a == "--region-mib") region_mib = static_cast<std::size_t>(std::atol(argv[i + 1]));
        else if (a == "--mid") with_mid = std::atoi(argv[i + 1]);
        else {
            std::fprintf(stderr, "dma_gap_bench: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (n < 1 || depth < 1 || mib < 1 || every < 1 || gnodes < 0) {
        std::fprintf(stderr, "dma_gap_bench: --n, --depth, --mib and --every must be at least 1, --graph at least 0\n");
        return 2;
    }
    const std::size_t bytes = mib << 20;
    const std::size_t unit = (bytes % (std::size_t(2) << 20) == 0) ? bytes : bytes * 2;
    std::size_t region = std::max(region_mib << 20, bytes * 8);
    region = ((region + unit - 1) / unit) * unit;
    const std::size_t slots = region / bytes;
    float* x;
    CK(hipMalloc(&x, 4096 * sizeof(float)));
    CK(hipMemset(x, 0, 4096 * sizeof(float)));
    char *dev, *dev2, *pin, *pageable;
    CK(hipMalloc(&dev, bytes * 8));
    CK(hipMalloc(&dev2, bytes * 8));
    CK(hipHostMalloc(reinterpret_cast<void**>(&pin), region, 0));
    pageable = static_cast<char*>(std::malloc(region));
    if (!pageable) {
        std::fprintf(stderr, "dma_gap_bench: cannot allocate %zu MiB of pageable memory\n", region >> 20);
        return 1;
    }
    std::memset(pin, 1, region);
    std::memset(pageable, 1, region);
    char* huge = static_cast<char*>(std::aligned_alloc(std::size_t(2) << 20, region));
    if (!huge) {
        std::fprintf(stderr, "dma_gap_bench: cannot allocate %zu MiB of 2 MiB aligned memory\n", region >> 20);
        return 1;
    }
    ::madvise(huge, region, MADV_HUGEPAGE);
    std::memset(huge, 1, region);
    CK(hipHostRegister(huge, region, 0));
    {
        std::FILE* f = std::fopen("/proc/self/smaps_rollup", "r");
        char line[256];
        while (f && std::fgets(line, sizeof line, f))
            if (!std::strncmp(line, "AnonHugePages:", 14)) std::printf("%s", line);
        if (f) std::fclose(f);
        std::printf("host regions: %zu MiB each (pinned, pageable, THP-registered), %zu copy slots of %zu MiB\n", region >> 20, slots, mib);
    }
    const std::size_t mid_bytes = std::size_t(2) << 20;
    const int mid_n4 = static_cast<int>(mid_bytes / sizeof(float4));
    float4* mbuf = nullptr;
    float* mout = nullptr;
    if (with_mid) {
        CK(hipMalloc(reinterpret_cast<void**>(&mbuf), mid_bytes * 8));
        CK(hipMemset(mbuf, 0, mid_bytes * 8));
        CK(hipMalloc(reinterpret_cast<void**>(&mout), 64 * 256 * sizeof(float)));
        CK(hipMemset(mout, 0, 64 * 256 * sizeof(float)));
    }
    hipStream_t sk, sc;
    CK(hipStreamCreateWithFlags(&sk, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&sc, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<hipEvent_t> done(static_cast<std::size_t>(depth));
    for (auto& e : done) CK(hipEventCreateWithFlags(&e, hipEventDisableTiming));

    hipGraph_t graph = nullptr;
    hipGraphExec_t gexec = nullptr;
    if (gnodes > 0) {
        CK(hipStreamBeginCapture(sk, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < gnodes; ++i) tiny<<<1, 64, 0, sk>>>(x, 64);
        CK(hipStreamEndCapture(sk, &graph));
        CK(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        for (int i = 0; i < 20; ++i) CK(hipGraphLaunch(gexec, sk));
        CK(hipStreamSynchronize(sk));
    }
    int rep_now = 0;
    auto launch_one = [&](int kind, int i) {
        if (kind == 0) tiny<<<1, 64, 0, sk>>>(x, 64);
        else mid<<<64, 256, 0, sk>>>(mbuf + (static_cast<std::size_t>(i) % 8) * (mid_bytes / sizeof(float4)), mout, mid_n4);
    };
    auto chain = [&](int count, int mode, int kind) -> double {
        for (int i = 0; i < 200; ++i) launch_one(kind, i);
        CK(hipStreamSynchronize(sk));
        std::atomic<bool> stop{false};
        std::atomic<long> copies{0};
        std::thread th;
        const int bm = mode >= 10 ? mode - 10 : mode;
        const bool traffic = bm == 1 || bm == 2 || bm == 3 || bm == 5;
        if (traffic) {
            th = std::thread([&] {
                int k = 0;
                std::mt19937_64 rng(0x5eed0000ull + static_cast<unsigned long long>(bm));
                std::vector<bool> inflight(static_cast<std::size_t>(depth), false);
                while (!stop.load(std::memory_order_relaxed)) {
                    const std::size_t s = static_cast<std::size_t>(k % depth);
                    if (inflight[s]) CK(hipEventSynchronize(done[s]));
                    const std::size_t off = (rng() % slots) * bytes;
                    const std::size_t doff = (static_cast<std::size_t>(k) % 8) * bytes;
                    if (bm == 1) CK(hipMemcpyAsync(dev + doff, pin + off, bytes, hipMemcpyHostToDevice, sc));
                    else if (bm == 2) CK(hipMemcpyAsync(dev + doff, pageable + off, bytes, hipMemcpyHostToDevice, sc));
                    else if (bm == 5) CK(hipMemcpyAsync(dev + doff, huge + off, bytes, hipMemcpyHostToDevice, sc));
                    else CK(hipMemcpyAsync(dev + doff, dev2 + doff, bytes, hipMemcpyDeviceToDevice, sc));
                    CK(hipEventRecord(done[s], sc));
                    inflight[s] = true;
                    ++k;
                    copies.fetch_add(1);
                }
                CK(hipStreamSynchronize(sc));
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        const long c0 = copies.load();
        CK(hipEventRecord(e0, sk));
        const double t0 = now();
        int ik = 0;
        std::mt19937_64 rng1(0x5eed1000ull);
        const bool use_graph = mode >= 10;
        if (use_graph) mode -= 10;
        if (use_graph) {
            for (int i = 0; i < count / gnodes; ++i) CK(hipGraphLaunch(gexec, sk));
            count = (count / gnodes) * gnodes;
        } else
        for (int i = 0; i < count; ++i) {
            launch_one(kind, i);
            if (mode == 4 && (i % every) == 0) {
                const std::size_t off = (rng1() % slots) * bytes;
                const std::size_t doff = (static_cast<std::size_t>(ik) % 8) * bytes;
                CK(hipMemcpyAsync(dev + doff, pin + off, bytes, hipMemcpyHostToDevice, sc));
                ++ik;
            }
        }
        CK(hipEventRecord(e1, sk));
        CK(hipEventSynchronize(e1));
        const double wall = now() - t0;
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        const long c1 = copies.load();
        stop.store(true);
        if (th.joinable()) th.join();
        CK(hipStreamSynchronize(sc));
        std::printf("  mode %d%s: %d dependent %s kernels in %.2f ms (event) / %.2f ms (wall) = %.2f us per kernel%s", mode, use_graph ? " graph" : "", count, kind ? "mid" : "tiny", ms,
                    wall * 1e3, ms * 1e3 / count, traffic ? "" : "\n");
        const double gbs = traffic ? double(c1 - c0) * double(bytes) / wall / 1e9 : 0.0;
        if (traffic) std::printf("; %ld copies of %zu MiB overlapped = %.1f GB/s\n", c1 - c0, mib, gbs);
        std::printf("ROW,%s%s,%d,%d,%d,%.4f,%.4f,%.4f,%ld,%zu,%.3f\n", kind ? "mid" : "tiny", use_graph ? "_graph" : "", rep_now, mode, count, ms, wall * 1e3, ms * 1e3 / count, c1 - c0, mib, gbs);
        return ms * 1e3 / count;
    };
    static const char* names[] = {"none", "h2d pinned (thread)", "h2d pageable (thread)", "d2d (thread)", "h2d pinned (same thread, every N)", "h2d THP-registered (thread)"};
    for (int rep = 0; rep < 2; ++rep) {
        rep_now = rep;
        std::printf("--- rep %d\n", rep);
        for (int mode = 0; mode < 6; ++mode) {
            if (gnodes > 0 && mode != 0 && mode != 1 && mode != 3) continue;
            std::printf("%-34s", names[mode]);
            chain(n, mode, 0);
            if (gnodes > 0 && (mode == 0 || mode == 1 || mode == 3)) {
                std::printf("%-34s", (std::string(names[mode]) + " [graph]").c_str());
                chain(n, mode + 10, 0);
            }
            if (with_mid) {
                std::printf("%-34s", (std::string(names[mode]) + " [mid kernel]").c_str());
                chain(std::max(1, n / 2), mode, 1);
            }
        }
    }
    std::printf("dma_gap_bench: done\n");
    return 0;
}
