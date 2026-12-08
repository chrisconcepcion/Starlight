#include <cstdio>
#include <cuda_runtime.h>
#include <chrono>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    size_t total = 1ull << 30;
    void *h, *d0, *d1;
    CK(cudaHostAlloc(&h, total, cudaHostAllocDefault));
    CK(cudaMalloc(&d0, total)); CK(cudaMalloc(&d1, total));
    for (size_t i = 0; i < total; i += 4096) ((char*)h)[i] = 1;
    cudaStream_t s0, s1; CK(cudaStreamCreate(&s0)); CK(cudaStreamCreate(&s1));
    double one_stream[3] = {0, 0, 0};
    for (int rep = 0; rep < 2; ++rep) {
        int cell = 0;
        for (size_t piece : {size_t(512) << 10, size_t(2) << 20, size_t(64) << 20}) {
            for (int ns : {1, 2}) {
                cudaDeviceSynchronize();
                double t0 = now();
                int iters = 4;
                for (int it = 0; it < iters; ++it)
                    for (size_t off = 0; off < total; off += piece) CK(cudaMemcpyAsync((char*)((ns == 2 && ((off / piece) & 1)) ? d1 : d0) + off, (char*)h + off, piece, cudaMemcpyHostToDevice, (ns == 2 && ((off / piece) & 1)) ? s1 : s0));
                cudaDeviceSynchronize();
                double gbps = double(total) * iters / (now() - t0) / 1e9;
                if (rep == 1) printf("H2D piece %8zu KiB streams %d: %.1f GB/s\n", piece >> 10, ns, gbps);
                if (rep == 1 && ns == 1) one_stream[cell] = gbps;
            }
            ++cell;
        }
    }
    cudaDeviceSynchronize();
    double t0 = now();
    for (int it = 0; it < 4; ++it) CK(cudaMemcpyAsync(h, d0, total, cudaMemcpyDeviceToHost, s0));
    cudaDeviceSynchronize();
    double d2h = 4.0 * total / (now() - t0) / 1e9;
    printf("D2H 1 GiB: %.1f GB/s\n", d2h);
    printf("LINK_GBPS h2d_512k=%.1f h2d_2m=%.1f h2d_64m=%.1f d2h=%.1f\n", one_stream[0], one_stream[1], one_stream[2], d2h);
    return 0;
}
