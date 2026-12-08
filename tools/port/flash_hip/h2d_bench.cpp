#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); std::exit(2); } } while (0)

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    double mb = 2.0;
    int n = 4000, max_streams = 4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mb") && i + 1 < argc) mb = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-streams") && i + 1 < argc) max_streams = std::atoi(argv[++i]);
    }
    const std::size_t bytes = static_cast<std::size_t>(mb * 1048576.0);
    const int slots = 64;
    std::vector<void*> src(slots), dst(slots);
    for (int i = 0; i < slots; ++i) {
        CK(hipHostMalloc(&src[i], bytes, hipHostMallocPortable));
        std::memset(src[i], i + 1, bytes);
        CK(hipMalloc(&dst[i], bytes));
    }
    for (int ns = 1; ns <= max_streams; ++ns) {
        std::vector<hipStream_t> st(ns);
        for (auto& s : st) CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        for (int rep = 0; rep < 3; ++rep) {
            CK(hipDeviceSynchronize());
            const double t0 = now_ms();
            for (int i = 0; i < n; ++i) CK(hipMemcpyAsync(dst[i % slots], src[i % slots], bytes, hipMemcpyHostToDevice, st[i % ns]));
            CK(hipDeviceSynchronize());
            const double ms = now_ms() - t0;
            std::printf("streams %d  rep %d  %d x %.2f MB in %.1f ms = %.2f GB/s  (%.1f us per copy)\n", ns, rep, n, mb, ms, double(n) * bytes / 1e9 / (ms / 1e3), ms * 1e3 / n);
        }
        for (auto& s : st) CK(hipStreamDestroy(s));
    }
    return 0;
}
