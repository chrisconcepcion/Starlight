#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

__global__ void store_k(uint4* dst, const uint4* src, size_t n16) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}

struct Ctx {
    void* buf[2]; void* peer_in[2]; cudaStream_t s[2]; cudaStream_t up[2]; void* host[2]; void* up_dst[2];
    cudaEvent_t e0[2], e1[2];
};

static void run_dirs(Ctx& c, int mode, size_t bytes, int iters, int dirs, int blocks, bool h2d, double out[2]) {
    out[0] = out[1] = 0;
    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(c.s[d])); CK(cudaStreamSynchronize(c.up[d])); }
    for (int pass = 0; pass < 2; ++pass) {
        const int m = pass == 0 ? 4 : iters;
        for (int d = 0; d < 2; ++d) {
            if (!(dirs >> d & 1)) continue;
            CK(cudaSetDevice(d));
            CK(cudaEventRecord(c.e0[d], c.s[d]));
            if (h2d) for (int k = 0; k < m; ++k) CK(cudaMemcpyAsync(c.up_dst[d], c.host[d], 64u << 20, cudaMemcpyHostToDevice, c.up[d]));
            for (int k = 0; k < m; ++k) {
                const int o = 1 - d;
                if (mode == 0) CK(cudaMemcpyPeerAsync(c.peer_in[o], o, c.buf[d], d, bytes, c.s[d]));
                else if (mode == 1) store_k<<<blocks, 256, 0, c.s[d]>>>((uint4*)c.peer_in[o], (const uint4*)c.buf[d], bytes / 16);
                else store_k<<<blocks, 256, 0, c.s[d]>>>((uint4*)c.buf[d], (const uint4*)c.peer_in[o], bytes / 16);
            }
            CK(cudaEventRecord(c.e1[d], c.s[d]));
        }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(c.s[d])); CK(cudaStreamSynchronize(c.up[d])); }
        if (pass == 1) {
            for (int d = 0; d < 2; ++d) {
                if (!(dirs >> d & 1)) continue;
                float ms = 0;
                CK(cudaSetDevice(d));
                CK(cudaEventElapsedTime(&ms, c.e0[d], c.e1[d]));
                out[d] = (double)bytes * m / (ms * 1e-3) / 1e9;
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string sizes_s = "524288,2097152,8388608,33554432";
    int iters = 40, h2d = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") sizes_s = next();
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--h2d") h2d = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    std::vector<size_t> sizes;
    for (size_t i = 0; i < sizes_s.size();) {
        size_t j = sizes_s.find(',', i);
        sizes.push_back((size_t)std::atoll(sizes_s.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { std::fprintf(stderr, "p2p_bw_probe: needs two devices\n"); return 2; }
    int can01 = 0, can10 = 0;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (!can01 || !can10) { std::fprintf(stderr, "p2p_bw_probe: no peer access\n"); return 2; }
    const size_t maxb = *std::max_element(sizes.begin(), sizes.end());
    Ctx c{};
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaDeviceEnablePeerAccess(1 - d, 0));
        CK(cudaMalloc(&c.buf[d], maxb));
        CK(cudaMalloc(&c.peer_in[d], maxb));
        CK(cudaMemset(c.buf[d], 1, maxb));
        CK(cudaMalloc(&c.up_dst[d], 64u << 20));
        CK(cudaMallocHost(&c.host[d], 64u << 20));
        std::fill((char*)c.host[d], (char*)c.host[d] + (64u << 20), 3);
        CK(cudaStreamCreateWithFlags(&c.s[d], cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&c.up[d], cudaStreamNonBlocking));
        CK(cudaEventCreate(&c.e0[d]));
        CK(cudaEventCreate(&c.e1[d]));
    }
    const char* names[3] = {"copy", "store", "load"};
    for (size_t b : sizes) {
        for (int mode = 0; mode < 3; ++mode) {
            const int grids[3] = {64, 256, 1024};
            const int ng = mode == 0 ? 1 : 3;
            for (int gi = 0; gi < ng; ++gi) {
                const int blocks = grids[gi];
                double a[2], bb[2], both[2];
                run_dirs(c, mode, b, iters, 1, blocks, h2d != 0, a);
                run_dirs(c, mode, b, iters, 2, blocks, h2d != 0, bb);
                run_dirs(c, mode, b, iters, 3, blocks, h2d != 0, both);
                std::printf("{\"cell\":\"p2p_bw\",\"mode\":\"%s\",\"bytes\":%zu,\"blocks\":%d,\"h2d\":%d,\"gbs_one_way\":%.2f,\"gbs_0to1_alone\":%.2f,\"gbs_1to0_alone\":%.2f,\"gbs_0to1_when_both\":%.2f,\"gbs_1to0_when_both\":%.2f,\"gbs_each_when_both\":%.2f}\n", names[mode], b, mode == 0 ? 0 : blocks, h2d, a[0], a[0], bb[1], both[0], both[1], 0.5 * (both[0] + both[1]));
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
