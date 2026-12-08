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
#include <numeric>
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

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: zc_pieces_bench FILE [--piece-kib K] [--blobs N] [--batch B] [--streams S]\n");
        return 2;
    }
    const char* path = argv[1];
    std::size_t piece = 700u << 10;
    int n = 4096, batch = 32, ns = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--piece-kib") piece = static_cast<std::size_t>(std::atol(argv[i + 1])) << 10;
        else if (a == "--blobs") n = std::atoi(argv[i + 1]);
        else if (a == "--batch") batch = std::atoi(argv[i + 1]);
        else if (a == "--streams") ns = std::atoi(argv[i + 1]);
    }
    const int E = 512;
    const std::size_t win = piece * E;
    const int fd = ::open(path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || ::fstat(fd, &sb) != 0) { std::perror("open"); return 1; }
    const std::size_t need = 3 * win + (4ull << 30);
    if (std::size_t(sb.st_size) < need + (3ull << 30)) { std::fprintf(stderr, "file too small\n"); return 1; }
    const std::size_t off[3] = {4ull << 30, (4ull << 30) + win + (1ull << 30), (4ull << 30) + 2 * (win + (1ull << 30))};
    char* src[3];
    for (int k = 0; k < 3; ++k) {
        void* m = ::mmap(nullptr, win, PROT_READ, MAP_PRIVATE, fd, off[k]);
        if (m == MAP_FAILED) { std::perror("mmap"); return 1; }
        src[k] = static_cast<char*>(m);
        volatile char sink = 0;
        for (std::size_t o = 0; o < win; o += 4096) sink += src[k][o];
        (void)sink;
        const double t0 = now();
        CK(hipHostRegister(m, win, 0x08));
        std::printf("slab %d: registered %.1f MiB in %.1f ms\n", k, double(win) / 1048576.0, (now() - t0) * 1e3);
    }
    std::vector<hipStream_t> st(static_cast<std::size_t>(ns));
    for (auto& s : st) CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    const int slots = 64;
    char* dev;
    CK(hipMalloc(&dev, std::size_t(slots) * 3 * piece));
    char* pin;
    CK(hipHostMalloc(reinterpret_cast<void**>(&pin), std::size_t(slots) * 3 * piece, 0));
    std::memset(pin, 0x5a, std::size_t(slots) * 3 * piece);
    std::vector<int> perm(static_cast<std::size_t>(n));
    std::mt19937 rng(7);
    for (int i = 0; i < n; ++i) perm[static_cast<std::size_t>(i)] = static_cast<int>(rng() % E);
    const double bytes = double(n) * 3.0 * double(piece);
    auto sync = [&]() -> int { for (auto s : st) CK(hipStreamSynchronize(s)); return 0; };
    auto report = [&](const char* name, double t) {
        std::printf("%-44s %8.2f ms  %7.2f us/blob  %6.2f GB/s\n", name, t * 1e3, t * 1e6 / n, bytes / t / 1e9);
    };
    for (int rep = 0; rep < 2; ++rep) {
        std::printf("--- rep %d: %d blobs of 3 x %zu KiB, %d stream(s)\n", rep, n, piece >> 10, ns);
        {
            const double t0 = now();
            for (int i = 0; i < n; ++i) CK(hipMemcpyAsync(dev + std::size_t(i % slots) * 3 * piece, pin + std::size_t(i % slots) * 3 * piece, 3 * piece, hipMemcpyHostToDevice, st[std::size_t(i % ns)]));
            sync();
            report("A pinned, 1 copy per blob", now() - t0);
        }
        {
            const double t0 = now();
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < 3; ++k)
                    CK(hipMemcpyAsync(dev + std::size_t(i % slots) * 3 * piece + std::size_t(k) * piece, pin + std::size_t(i % slots) * 3 * piece + std::size_t(k) * piece, piece, hipMemcpyHostToDevice, st[std::size_t(i % ns)]));
            sync();
            report("E pinned, 3 copies per blob", now() - t0);
        }
        {
            const double t0 = now();
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < 3; ++k)
                    CK(hipMemcpyAsync(dev + std::size_t(i % slots) * 3 * piece + std::size_t(k) * piece, src[k] + std::size_t(perm[static_cast<std::size_t>(i)]) * piece, piece, hipMemcpyHostToDevice, st[std::size_t(i % ns)]));
            sync();
            report("B registered, 3 copies per blob", now() - t0);
        }
        {
            std::vector<void*> d, s;
            std::vector<std::size_t> sz;
            const double t0 = now();
            for (int i0 = 0; i0 < n; i0 += batch) {
                d.clear(); s.clear(); sz.clear();
                for (int i = i0; i < std::min(n, i0 + batch); ++i)
                    for (int k = 0; k < 3; ++k) {
                        d.push_back(dev + std::size_t(i % slots) * 3 * piece + std::size_t(k) * piece);
                        s.push_back(src[k] + std::size_t(perm[static_cast<std::size_t>(i)]) * piece);
                        sz.push_back(piece);
                    }
                std::size_t fail = 0;
                CK(hipMemcpyBatchAsync(d.data(), s.data(), sz.data(), d.size(), nullptr, nullptr, 0, &fail, st[std::size_t((i0 / batch) % ns)]));
            }
            sync();
            char nm[64];
            std::snprintf(nm, sizeof nm, "C registered, batch API, %d blobs per call", batch);
            report(nm, now() - t0);
        }
    }
    return 0;
}
