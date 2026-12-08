#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long smaps_kb(const char* key, uintptr_t a0) {
    FILE* f = fopen("/proc/self/smaps", "r"); char line[512]; bool in = false; long v = -1;
    while (fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        if (std::sscanf(line, "%lx-%lx ", &lo, &hi) == 2) in = (a0 >= lo && a0 < hi);
        else if (in && std::strncmp(line, key, std::strlen(key)) == 0) { std::sscanf(line + std::strlen(key), " %ld", &v); break; }
    }
    fclose(f); return v;
}
int main(int argc, char** argv) {
    const char* path = argv[1]; size_t off = size_t(std::atol(argv[2])) << 20, len = size_t(std::atol(argv[3])) << 20;
    int fd = open(path, O_RDONLY); struct stat st; fstat(fd, &st);
    cudaSetDevice(0); cudaFree(0);
    void* m = mmap(nullptr, size_t(st.st_size), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    uintptr_t a0 = (uintptr_t(m) + off) & ~uintptr_t(4095);
    volatile unsigned long long sum = 0; for (size_t i = 0; i < len; i += 4096) sum += reinterpret_cast<uint8_t*>(a0)[i];
    std::printf("before register: Rss %ld kB, Private_Dirty %ld kB, Anonymous %ld kB (whole VMA, 4 KiB-touched %zu MiB)\n", smaps_kb("Rss:", a0), smaps_kb("Private_Dirty:", a0), smaps_kb("Anonymous:", a0), len >> 20);
    double t0 = now_ms();
    cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(a0), len, cudaHostRegisterPortable);
    double t = now_ms() - t0;
    std::printf("cudaHostRegister(%zu MiB, Portable) -> %s in %.1f ms\n", len >> 20, cudaGetErrorString(e), t);
    std::printf("after  register: Rss %ld kB, Private_Dirty %ld kB, Anonymous %ld kB\n", smaps_kb("Rss:", a0), smaps_kb("Private_Dirty:", a0), smaps_kb("Anonymous:", a0));
    void* dev = nullptr; cudaMalloc(&dev, len); cudaStream_t s; cudaStreamCreate(&s);
    for (int r = 0; r < 3; ++r) { double t1 = now_ms(); cudaMemcpyAsync(dev, reinterpret_cast<void*>(a0), len, cudaMemcpyHostToDevice, s); double issue = now_ms() - t1; cudaStreamSynchronize(s); double ms = now_ms() - t1; std::printf("DMA from the registered private mapping: issue %.3f ms, total %.1f ms = %.2f GB/s\n", issue, ms, double(len) / 1e6 / ms); }
    if (e == cudaSuccess) cudaHostUnregister(reinterpret_cast<void*>(a0));
    return 0;
}
