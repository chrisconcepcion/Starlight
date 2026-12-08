#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double psi_some_avg10() {
    std::FILE* f = std::fopen("/proc/pressure/memory", "r");
    if (!f) return -1;
    char line[256];
    double v = -1;
    if (std::fgets(line, sizeof line, f)) { const char* p = std::strstr(line, "avg10="); if (p) v = std::atof(p + 6); }
    std::fclose(f);
    return v;
}
static double memfree_mib() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    double v = -1;
    while (std::fgets(line, sizeof line, f)) if (!std::strncmp(line, "MemFree:", 8)) { v = std::atof(line + 8) / 1024.0; break; }
    std::fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 5) { std::printf("usage: pin_fill FILE GIB THREADS alloc|anon|anonh [region_mib=900] [dontneed=1]\n"); return 2; }
    const char* path = argv[1];
    const double gib = std::atof(argv[2]);
    const int nth = std::max(1, std::atoi(argv[3]));
    const std::string mode = argv[4];
    const size_t region = size_t(argc > 5 ? std::atoi(argv[5]) : 900) << 20;
    const bool dn = argc > 6 ? std::atoi(argv[6]) != 0 : true;
    const int fd0 = open(path, O_RDONLY);
    if (fd0 < 0) { std::perror("open"); return 1; }
    struct stat st; fstat(fd0, &st);
    close(fd0);
    const size_t fsz = size_t(st.st_size);
    const int n = int(gib * 1073741824.0 / double(region));
    CK(cudaSetDevice(0));
    CK(cudaFree(nullptr));
    std::vector<void*> reg(n, nullptr);
    std::atomic<int> next{0}, failed{0};
    std::atomic<bool> stop{false};
    double psi_max = 0, free_min = 1e12;
    std::thread sampler([&] {
        while (!stop.load()) {
            psi_max = std::max(psi_max, psi_some_avg10());
            free_min = std::min(free_min, memfree_mib());
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });
    const double t0 = now();
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t) th.emplace_back([&] {
        CK(cudaSetDevice(0));
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        const size_t step = size_t(32) << 20;
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n || failed.load()) break;
            const size_t off = (size_t(4096) + size_t(i) * region) % (fsz - region);
            void* p = nullptr;
            if (mode == "alloc") {
                const cudaError_t e = cudaHostAlloc(&p, region, cudaHostAllocPortable);
                if (e != cudaSuccess) { std::printf("cudaHostAlloc: %s\n", cudaGetErrorString(e)); failed = 1; break; }
            } else {
                p = mmap(nullptr, region, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (p == MAP_FAILED) { std::perror("mmap"); failed = 1; break; }
                if (mode == "anonh") madvise(p, region, MADV_HUGEPAGE);
            }
            auto* d = static_cast<unsigned char*>(p);
            for (size_t o = 0; o < region; o += step) {
                const size_t len = std::min(step, region - o);
                size_t got = 0;
                while (got < len) { const ssize_t r = pread(fd, d + o + got, len - got, off_t(off + o + got)); if (r <= 0) { std::printf("pread failed\n"); failed = 1; break; } got += size_t(r); }
                if (failed) break;
                if (dn) posix_fadvise(fd, off_t(off + o), off_t(len), POSIX_FADV_DONTNEED);
            }
            if (failed) break;
            if (mode != "alloc") {
                const cudaError_t e = cudaHostRegister(p, region, cudaHostRegisterPortable);
                if (e != cudaSuccess) { std::printf("cudaHostRegister: %s\n", cudaGetErrorString(e)); failed = 1; break; }
            }
            reg[i] = p;
        }
        close(fd);
    });
    for (auto& x : th) x.join();
    const double fill = now() - t0;
    stop = true;
    sampler.join();
    int ok = 0;
    for (void* p : reg) ok += p != nullptr;
    std::printf("PINFILL mode=%s threads=%d regions=%d/%d (%.2f GiB): fill %.2f s, %.2f GB/s, memory PSI some avg10 max %.2f, MemFree min %.0f MiB\n", mode.c_str(), nth, ok, n, double(ok) * double(region) / 1073741824.0, fill,
                double(ok) * double(region) / 1e9 / fill, psi_max, free_min);
    std::fflush(stdout);
    if (ok > 0) {
        const size_t blob = size_t(1970) << 10;
        char* dev; CK(cudaMalloc(&dev, blob * 64));
        cudaStream_t s[2];
        for (auto& x : s) CK(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
        std::mt19937_64 rng(77);
        const int count = 4000;
        std::vector<const unsigned char*> src(count);
        for (int i = 0; i < count; ++i) { void* r = nullptr; while (!r) r = reg[rng() % reg.size()]; src[i] = static_cast<const unsigned char*>(r) + (rng() % ((region - blob) / 4096)) * 4096; }
        for (int rep = 0; rep < 2; ++rep) {
            const double a = now();
            for (int i = 0; i < count; ++i) CK(cudaMemcpyAsync(dev + size_t(i % 32) * blob, src[i], blob, cudaMemcpyHostToDevice, s[i & 1]));
            CK(cudaStreamSynchronize(s[0])); CK(cudaStreamSynchronize(s[1]));
            const double w = now() - a;
            if (rep == 1) std::printf("PINH2D mode=%s: %.1f GB/s (%d blobs of %zu KiB, 2 streams, random places)\n", mode.c_str(), double(count) * double(blob) / w / 1e9, count, blob >> 10);
        }
    }
    for (void* p : reg) {
        if (!p) continue;
        if (mode == "alloc") cudaFreeHost(p);
        else { cudaHostUnregister(p); munmap(p, region); }
    }
    std::printf("PINPROBE_DONE\n");
    return 0;
}
