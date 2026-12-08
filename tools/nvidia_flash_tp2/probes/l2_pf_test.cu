#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

static const size_t kBytes = 6850000 / 16 * 16;
static const int kBufs = 12;

__global__ void spin_k(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}

__global__ void pf_k(const char* base, size_t bytes, int variant, int stride) {
    const size_t nb = gridDim.x, b = blockIdx.x;
    const size_t b0 = (bytes * b / nb) & ~size_t(127), b1 = (b + 1 == nb) ? bytes : ((bytes * (b + 1) / nb) & ~size_t(127));
    if (variant == 0) {
        if (threadIdx.x == 0 && b1 > b0) {
            const char* a = base + b0;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(static_cast<unsigned>((b1 - b0) & ~size_t(15))) : "memory");
        }
        return;
    }
    unsigned sink = 0;
    if (variant == 4) {
        for (size_t o = b0 + threadIdx.x * 16; o < b1; o += size_t(blockDim.x) * 16) {
            unsigned v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(base + o) : "memory");
            sink += v;
        }
    } else {
        for (size_t o = b0 + size_t(threadIdx.x) * stride; o < b1; o += size_t(blockDim.x) * stride) {
            const char* a = base + o;
            if (variant == 1) asm volatile("prefetch.global.L2 [%0];" ::"l"(a) : "memory");
            else if (variant == 2) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a) : "memory");
            else {
                unsigned v;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
                sink += v;
            }
        }
    }
    if (sink == 0x12345678u) *const_cast<char*>(base) = 0;
}

__global__ void read_k(const uint4* p, size_t n16, unsigned* out) {
    unsigned s = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0xdeadbeef) out[0] = s;
}

int main(int argc, char** argv) {
    int gap_us = 100, reps = 40;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gap" && i + 1 < argc) gap_us = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    int khz = 0;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev));
    const long long gap_cycles = static_cast<long long>(gap_us) * khz / 1000;
    std::vector<char*> buf(kBufs);
    for (auto& b : buf) {
        CK(cudaMalloc(&b, kBytes));
        CK(cudaMemset(b, 0, kBytes));
    }
    unsigned* out;
    CK(cudaMalloc(&out, 64));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("l2_pf_test: gap %d us, buffer %.2f MB, %d buffers in rotation\n", gap_us, kBytes / 1e6, kBufs);
    struct V { const char* name; int kind; int stride; };
    const V vs[] = {{"none (cold read)", -1, 0}, {"bulk prefetch", 0, 0}, {"prefetch.global.L2 every 128 B", 1, 128}, {"prefetch.global.L2 every 64 B", 1, 64}, {"prefetch.global.L2 every 32 B", 1, 32},
                    {"prefetch ::evict_last every 32 B", 2, 32}, {"load a word every 128 B", 3, 128}, {"load a word every 64 B", 3, 64}, {"load a word every 32 B", 3, 32}, {"load every 16 bytes", 4, 16}, {"read again (warm)", -2, 0}};
    for (int v = 0; v < int(sizeof(vs) / sizeof(vs[0])); ++v) {
        std::vector<double> t;
        for (int r = 0; r < reps + 4; ++r) {
            char* b = buf[r % kBufs];
            for (int f = 1; f <= 8; ++f) read_k<<<144, 256, 0, st>>>(reinterpret_cast<const uint4*>(buf[(r + f) % kBufs]), kBytes / 16, out);
            if (vs[v].kind == -2) read_k<<<144, 256, 0, st>>>(reinterpret_cast<const uint4*>(b), kBytes / 16, out);
            else if (vs[v].kind >= 0) pf_k<<<144, 256, 0, st>>>(b, kBytes, vs[v].kind, vs[v].stride);
            spin_k<<<1, 32, 0, st>>>(gap_cycles);
            CK(cudaEventRecord(e0, st));
            read_k<<<144, 256, 0, st>>>(reinterpret_cast<const uint4*>(b), kBytes / 16, out);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 4) t.push_back(ms * 1000.0);
        }
        std::sort(t.begin(), t.end());
        std::printf("  %-36s read of the buffer: median %7.2f us  (min %7.2f)\n", vs[v].name, t[t.size() / 2], t[0]);
    }
    return 0;
}
