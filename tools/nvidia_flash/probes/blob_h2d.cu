#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <immintrin.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu_s() { rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6; }

static void stage_copy(void* dst, const void* src, size_t n) {
    auto* d = static_cast<unsigned char*>(dst);
    const auto* s = static_cast<const unsigned char*>(src);
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        __m128i a0 = _mm_loadu_si128((const __m128i*)(s + i)), a1 = _mm_loadu_si128((const __m128i*)(s + i + 16)), a2 = _mm_loadu_si128((const __m128i*)(s + i + 32)), a3 = _mm_loadu_si128((const __m128i*)(s + i + 48));
        __m128i a4 = _mm_loadu_si128((const __m128i*)(s + i + 64)), a5 = _mm_loadu_si128((const __m128i*)(s + i + 80)), a6 = _mm_loadu_si128((const __m128i*)(s + i + 96)), a7 = _mm_loadu_si128((const __m128i*)(s + i + 112));
        _mm_stream_si128((__m128i*)(d + i), a0); _mm_stream_si128((__m128i*)(d + i + 16), a1); _mm_stream_si128((__m128i*)(d + i + 32), a2); _mm_stream_si128((__m128i*)(d + i + 48), a3);
        _mm_stream_si128((__m128i*)(d + i + 64), a4); _mm_stream_si128((__m128i*)(d + i + 80), a5); _mm_stream_si128((__m128i*)(d + i + 96), a6); _mm_stream_si128((__m128i*)(d + i + 112), a7);
        if ((i & 1023u) == 0) _mm_prefetch((const char*)(s + i + 2048), _MM_HINT_NTA);
    }
    if (i < n) std::memcpy(d + i, s + i, n - i);
    _mm_sfence();
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: blob_h2d FILE [threads,list] [blob_kib] [count]\n"); return 2; }
    const char* path = argv[1];
    std::vector<int> tl;
    { std::string s = argc > 2 ? argv[2] : "1,2,3,4"; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); tl.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
    const size_t blob = (argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1970) * 1024;
    const int count = argc > 4 ? std::atoi(argv[4]) : 4000;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { std::perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    const size_t fsz = size_t(st.st_size);
    void* map = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { std::perror("mmap"); return 1; }
    const size_t span = std::min<size_t>(fsz - blob - 4096, size_t(24) << 30);
    const char* base = static_cast<const char*>(map);
    const int kRing = 16;
    char* dev; CK(cudaMalloc(&dev, size_t(kRing) * blob * 8));
    for (const char* mode : {"pageable", "staged", "pinned"}) {
        for (int nt : tl) {
            double best_gbps = 0, best_us = 0, best_cpu = 0, best_wall = 0;
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<std::thread> th;
                std::atomic<double> us_total{0};
                std::vector<double> us(nt, 0.0);
                const double c0 = cpu_s(), t0 = now();
                for (int t = 0; t < nt; ++t) th.emplace_back([&, t] {
                    CK(cudaSetDevice(0));
                    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                    std::vector<char*> ring(kRing);
                    for (auto& r : ring) CK(cudaHostAlloc((void**)&r, blob, cudaHostAllocDefault));
                    if (std::string(mode) == "pinned") for (auto* r : ring) std::memset(r, 1, blob);
                    char* d = dev + size_t(t) * kRing * blob;
                    std::mt19937_64 rng(1234 + t + 977 * rep);
                    const int mine = count / nt;
                    double acc = 0;
                    for (int i = 0; i < mine; ++i) {
                        const size_t off = (rng() % (span / 4096)) * 4096;
                        char* dst = d + size_t(i % kRing) * blob;
                        const double a = now();
                        if (mode[0] == 'p' && mode[1] == 'a') CK(cudaMemcpyAsync(dst, base + off, blob, cudaMemcpyHostToDevice, s));
                        else if (mode[0] == 's') { stage_copy(ring[i % kRing], base + off, blob); CK(cudaMemcpyAsync(dst, ring[i % kRing], blob, cudaMemcpyHostToDevice, s)); }
                        else CK(cudaMemcpyAsync(dst, ring[i % kRing], blob, cudaMemcpyHostToDevice, s));
                        acc += now() - a;
                        if (i % kRing == kRing - 1) CK(cudaStreamSynchronize(s));
                    }
                    CK(cudaStreamSynchronize(s));
                    us[t] = acc / mine * 1e6;
                    for (auto* r : ring) cudaFreeHost(r);
                    cudaStreamDestroy(s);
                });
                for (auto& x : th) x.join();
                const double wall = now() - t0, cpu = cpu_s() - c0;
                double mean_us = 0; for (double u : us) mean_us += u; mean_us /= nt;
                const double gbps = double(count / nt * nt) * blob / wall / 1e9;
                if (rep == 1) { best_gbps = gbps; best_us = mean_us; best_cpu = cpu; best_wall = wall; }
            }
            std::printf("BLOB mode=%s threads=%d blob_kib=%zu: %.1f GB/s, %.1f host us per blob, cpu %.2f s user+sys, wall %.2f s\n", mode, nt, blob >> 10, best_gbps, best_us, best_cpu, best_wall);
            std::fflush(stdout);
        }
    }
    std::printf("BLOBPROBE_DONE\n");
    return 0;
}
