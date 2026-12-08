#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        const hipError_t e_ = (x);                                                                   \
        if (e_ != hipSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            return 1;                                                                                \
        }                                                                                            \
    } while (0)

static long vm_kb(const char* key) {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    const std::size_t kl = std::strlen(key);
    while (f && std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, kl)) v = std::atol(line + kl);
    if (f) std::fclose(f);
    return v;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static double copy_rate(const char* base, std::size_t blk, int n, int ns, char* dev, hipStream_t* st) {
    const double t0 = now();
    for (int i = 0; i < n; ++i) CK(hipMemcpyAsync(dev + std::size_t(i % 64) * blk, base + std::size_t(i) * blk, blk, hipMemcpyHostToDevice, st[i % ns]));
    for (int s = 0; s < ns; ++s) CK(hipStreamSynchronize(st[s]));
    return double(n) * double(blk) / (now() - t0) / 1e9;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: hostreg_bench FILE [--off-gib G] [--gib G] [--flags F] [--prot r|rw] [--n N]\n");
        return 2;
    }
    const char* path = argv[1];
    double off_gib = 4, gib = 1;
    unsigned flags = 0;
    bool rw = false;
    int n = 400;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--off-gib") off_gib = std::atof(argv[i + 1]);
        else if (a == "--gib") gib = std::atof(argv[i + 1]);
        else if (a == "--flags") flags = unsigned(std::atoi(argv[i + 1]));
        else if (a == "--prot") rw = std::string(argv[i + 1]) == "rw";
        else if (a == "--n") n = std::atoi(argv[i + 1]);
    }
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { std::perror("open"); return 1; }
    struct stat sb;
    fstat(fd, &sb);
    const std::size_t blk = 2u << 20, len = std::size_t(gib * double(1ull << 30)) / blk * blk, off = std::size_t(off_gib * double(1ull << 30)) / 4096 * 4096;
    if (off + len > std::size_t(sb.st_size)) { std::fprintf(stderr, "window beyond the file (%zu)\n", std::size_t(sb.st_size)); return 1; }
    void* m = mmap(nullptr, std::size_t(sb.st_size), rw ? (PROT_READ | PROT_WRITE) : PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { std::perror("mmap"); return 1; }
    char* win = static_cast<char*>(m) + off;
    const int n_blocks = int(len / blk);
    if (n > n_blocks) n = n_blocks;

    {
        std::vector<unsigned char> vec(len / 4096);
        mincore(win, len, vec.data());
        std::size_t res = 0;
        for (unsigned char c : vec) res += c & 1;
        const double t0 = now();
        volatile unsigned long sink = 0;
        for (std::size_t p = 0; p < len; p += 4096) sink += static_cast<unsigned char>(win[p]);
        std::printf("window %.2f GiB at +%.2f GiB: %.1f%% resident before the touch, touched in %.3f s\n", double(len) / (1 << 30), off_gib, 100.0 * double(res) / double(len / 4096), now() - t0);
    }

    char* dev = nullptr;
    CK(hipMalloc(&dev, 64 * blk));
    hipStream_t st[2];
    CK(hipStreamCreate(&st[0]));
    CK(hipStreamCreate(&st[1]));

    char* pin = nullptr;
    CK(hipHostMalloc(reinterpret_cast<void**>(&pin), std::size_t(n) * blk, 0));
    std::memcpy(pin, win, std::size_t(n) * blk);
    for (int ns = 1; ns <= 2; ++ns) std::printf("control   hipHostMalloc pinned, %d stream(s): %.2f GB/s\n", ns, copy_rate(pin, blk, n, ns, dev, st));
    for (int ns = 1; ns <= 2; ++ns) std::printf("pageable  the mapping, unregistered, %d stream(s): %.2f GB/s\n", ns, copy_rate(win, blk, std::min(n, 100), ns, dev, st));

    const double t0 = now();
    const hipError_t e = hipHostRegister(win, len, flags);
    const double t1 = now();
    std::printf("hipHostRegister(%.2f GiB, flags %u, prot %s): %s in %.3f s = %.1f ms per GiB\n", double(len) / (1 << 30), flags, rw ? "rw" : "r", hipGetErrorString(e), t1 - t0, 1e3 * (t1 - t0) / (double(len) / (1 << 30)));
    if (e == hipSuccess) {
        void* dp = nullptr;
        std::printf("device pointer of the registered window: %s\n", hipHostGetDevicePointer(&dp, win, 0) == hipSuccess ? "ok" : "none");
        for (int ns = 1; ns <= 2; ++ns) std::printf("registered file pages, %d stream(s): %.2f GB/s\n", ns, copy_rate(win, blk, n, ns, dev, st));
        std::printf("VmPin while registered: %ld MiB\n", vm_kb("VmPin:") / 1024);
        const double u0 = now();
        const hipError_t eu = hipHostUnregister(win);
        std::printf("hipHostUnregister: %s in %.3f s = %.1f ms per GiB; VmPin after: %ld MiB\n", hipGetErrorString(eu), now() - u0, 1e3 * (now() - u0) / (double(len) / (1 << 30)), vm_kb("VmPin:") / 1024);
    } else {
        (void)hipGetLastError();
    }
    {
        const std::size_t wlen = 1u << 30, nwin = std::size_t(gib * double(1ull << 30)) / wlen;
        double treg = 0, tun = 0, tcopy = 0, bytes = 0;
        std::mt19937 rng(5);
        for (std::size_t w = 0; w < nwin; ++w) {
            char* wp = win + w * wlen;
            const double a = now();
            if (hipHostRegister(wp, wlen, hipHostRegisterReadOnly) != hipSuccess) { std::printf("window register failed\n"); break; }
            const double b = now();
            const std::size_t piece[3] = {560u << 10, 560u << 10, 900u << 10};
            const double c0 = now();
            for (int i = 0; i < 400; ++i)
                for (int p = 0; p < 3; ++p) {
                    const std::size_t o = (std::size_t(rng()) % ((wlen - piece[p]) / 4096)) * 4096;
                    CK(hipMemcpyAsync(dev + std::size_t((i % 20) * 3 + p) * (1u << 20), wp + o, piece[p], hipMemcpyHostToDevice, st[i & 1]));
                    bytes += double(piece[p]);
                }
            CK(hipStreamSynchronize(st[0]));
            CK(hipStreamSynchronize(st[1]));
            tcopy += now() - c0;
            const double d = now();
            hipHostUnregister(wp);
            tun += now() - d;
            treg += b - a;
        }
        std::printf("sliding 1 GiB windows (%zu): register %.1f ms each, unregister %.1f ms each, 3-piece random-offset copies %.2f GB/s (issue+DMA), VmPin after %ld MiB\n", nwin, 1e3 * treg / double(nwin),
                    1e3 * tun / double(nwin), bytes / tcopy / 1e9, vm_kb("VmPin:") / 1024);
    }
    {
        const int nb = std::min(n_blocks, 512);
        const double a = now();
        int ok = 0;
        for (int i = 0; i < nb; ++i) ok += hipHostRegister(win + std::size_t(i) * blk, blk, hipHostRegisterReadOnly) == hipSuccess;
        const double b = now();
        std::printf("%d per-blob registrations (2 MB each): %d ok, %.1f us each; VmPin %ld MiB\n", nb, ok, 1e6 * (b - a) / nb, vm_kb("VmPin:") / 1024);
        for (int i = 0; i < nb; ++i) hipHostUnregister(win + std::size_t(i) * blk);
        std::printf("per-blob unregistrations: %.1f us each; VmPin after %ld MiB\n", 1e6 * (now() - b) / nb, vm_kb("VmPin:") / 1024);
    }
    hipHostFree(pin);
    hipFree(dev);
    munmap(m, std::size_t(sb.st_size));
    close(fd);
    return 0;
}
