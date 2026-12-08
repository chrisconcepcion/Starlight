#include <cuda_runtime.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static volatile std::sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

int main(int argc, char** argv) {
    int dev = 0;
    double leave_gib = -1, gib = -1, seconds = 3600;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--leave-gib") && i + 1 < argc) leave_gib = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--gib") && i + 1 < argc) gib = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = std::atof(argv[++i]);
        else { std::fprintf(stderr, "vram_hog: unknown argument %s\n", argv[i]); return 2; }
    }
    if ((leave_gib < 0) == (gib < 0)) { std::fprintf(stderr, "vram_hog: give exactly one of --leave-gib L or --gib G\n"); return 2; }
    std::signal(SIGTERM, on_sig);
    std::signal(SIGINT, on_sig);
    if (cudaSetDevice(dev) != cudaSuccess) { std::fprintf(stderr, "vram_hog: cannot use device %d\n", dev); return 3; }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { std::fprintf(stderr, "vram_hog: cudaMemGetInfo failed\n"); return 3; }
    const std::size_t chunk = std::size_t(128) << 20;
    std::size_t want = leave_gib >= 0 ? (free_b > std::size_t(leave_gib * 1073741824.0) ? free_b - std::size_t(leave_gib * 1073741824.0) : 0) : std::size_t(gib * 1073741824.0);
    std::vector<void*> held;
    std::size_t got = 0;
    while (got + chunk <= want) {
        void* p = nullptr;
        if (cudaMalloc(&p, chunk) != cudaSuccess) {
            (void)cudaGetLastError();
            if (gib >= 0) { std::fprintf(stderr, "vram_hog: the card gave %.2f GiB of the %.2f GiB asked (cudaMalloc said no)\n", got / 1073741824.0, want / 1073741824.0); return 4; }
            break;
        }
        held.push_back(p);
        got += chunk;
    }
    (void)cudaMemGetInfo(&free_b, &total_b);
    std::printf("READY device=%d held_bytes=%zu free_bytes=%zu total_bytes=%zu\n", dev, got, free_b, total_b);
    std::fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    while (!g_stop && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (void* p : held) (void)cudaFree(p);
    return 0;
}
