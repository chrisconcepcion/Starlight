#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

__host__ __device__ static inline uint32_t pat(size_t i) { return (uint32_t)(i * 2654435761u) ^ 0x9E3779B9u; }

__global__ void fill_k(uint32_t* p, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = pat(i);
}

template <int MODE>
__global__ void pull_k(const uint32_t* __restrict__ src, uint32_t* dst, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        if (MODE == 0) v = src[i];
        else if (MODE == 1) v = __ldcg(src + i);
        else if (MODE == 2) { asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(src + i) : "memory"); }
        else { const uint4 q = reinterpret_cast<const uint4*>(src)[i >> 2]; const unsigned k = (unsigned)(i & 3); v = k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w; }
        dst[i] = v;
    }
}

static const char* kFlavour[4] = {"const_restrict_nc", "ldcg", "plain_ld_u32", "ld_16B"};

static int g_bad_cases = 0;

static void judge(const char* what, int reader, int owner, const char* when, const char* flavour, const std::vector<uint32_t>& got, size_t n) {
    size_t wrong = 0, ones = 0, zeros = 0, first = (size_t)-1;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != pat(i)) {
            ++wrong;
            if (first == (size_t)-1) first = i;
            if (got[i] == 0xFFFFFFFFu) ++ones;
            if (got[i] == 0) ++zeros;
        }
    }
    std::printf("{\"case\":\"%s\",\"reader\":%d,\"owner\":%d,\"buffer\":\"%s\",\"flavour\":\"%s\",\"words\":%zu,\"wrong\":%zu,\"all_ones\":%zu,\"zeros\":%zu,\"first_wrong\":%lld,\"first_got\":\"0x%08x\",\"first_want\":\"0x%08x\",\"ok\":%s}\n",
                what, reader, owner, when, flavour, n, wrong, ones, zeros, first == (size_t)-1 ? -1LL : (long long)first, first == (size_t)-1 ? 0u : got[first], first == (size_t)-1 ? 0u : pat(first), wrong == 0 ? "true" : "false");
    if (wrong) ++g_bad_cases;
}

int main(int argc, char** argv) {
    size_t mib = 64;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--mib") && i + 1 < argc) mib = (size_t)std::atoi(argv[++i]);
    const size_t n = (mib << 20) / 4;
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { std::fprintf(stderr, "p2p_read_verify: needs two visible devices\n"); return 2; }
    uint32_t* before[2] = {nullptr, nullptr};
    uint32_t* after[2] = {nullptr, nullptr};
    uint32_t* land[2] = {nullptr, nullptr};
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&before[d], n * 4));
        CK(cudaMalloc(&land[d], n * 4));
        fill_k<<<1024, 256>>>(before[d], n);
        CK(cudaDeviceSynchronize());
    }
    for (int d = 0; d < 2; ++d) {
        int can = 0;
        CK(cudaDeviceCanAccessPeer(&can, d, 1 - d));
        std::printf("{\"case\":\"can_access_peer\",\"from\":%d,\"to\":%d,\"value\":%d}\n", d, 1 - d, can);
        CK(cudaSetDevice(d));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { std::fprintf(stderr, "enable peer %d->%d: %s\n", d, 1 - d, cudaGetErrorString(e)); return 2; }
        (void)cudaGetLastError();
    }
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&after[d], n * 4));
        fill_k<<<1024, 256>>>(after[d], n);
        CK(cudaDeviceSynchronize());
    }
    std::vector<uint32_t> host(n);
    for (int r = 0; r < 2; ++r) {
        const int o = 1 - r;
        for (int buf = 0; buf < 2; ++buf) {
            const uint32_t* src = buf == 0 ? before[o] : after[o];
            const char* when = buf == 0 ? "before_peer_enable" : "after_peer_enable";
            CK(cudaSetDevice(r));
            for (int f = 0; f < 4; ++f) {
                CK(cudaMemset(land[r], 0xA5, n * 4));
                if (f == 0) pull_k<0><<<1024, 256>>>(src, land[r], n);
                else if (f == 1) pull_k<1><<<1024, 256>>>(src, land[r], n);
                else if (f == 2) pull_k<2><<<1024, 256>>>(src, land[r], n);
                else pull_k<3><<<1024, 256>>>(src, land[r], n);
                const cudaError_t le = cudaDeviceSynchronize();
                if (le != cudaSuccess) { std::printf("{\"case\":\"pull\",\"reader\":%d,\"owner\":%d,\"buffer\":\"%s\",\"flavour\":\"%s\",\"error\":\"%s\",\"ok\":false}\n", r, o, when, kFlavour[f], cudaGetErrorString(le)); return 1; }
                CK(cudaMemcpy(host.data(), land[r], n * 4, cudaMemcpyDeviceToHost));
                judge("pull", r, o, when, kFlavour[f], host, n);
            }
            CK(cudaMemset(land[r], 0xA5, n * 4));
            CK(cudaMemcpyPeer(land[r], r, src, o, n * 4));
            CK(cudaMemcpy(host.data(), land[r], n * 4, cudaMemcpyDeviceToHost));
            judge("copy_engine_control", r, o, when, "cudaMemcpyPeer", host, n);
        }
    }
    for (int r = 0; r < 2; ++r) {
        const int o = 1 - r;
        for (int buf = 0; buf < 2; ++buf) {
            uint32_t* dst = buf == 0 ? before[o] : after[o];
            const char* when = buf == 0 ? "before_peer_enable" : "after_peer_enable";
            CK(cudaSetDevice(o));
            CK(cudaMemset(dst, 0xA5, n * 4));
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(r));
            fill_k<<<1024, 256>>>(dst, n);
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(o));
            CK(cudaMemcpy(host.data(), dst, n * 4, cudaMemcpyDeviceToHost));
            judge("push", r, o, when, "st.global", host, n);
        }
    }
    {
        uint32_t* pin = nullptr;
        CK(cudaHostAlloc(reinterpret_cast<void**>(&pin), n * 4, cudaHostAllocPortable | cudaHostAllocMapped));
        for (size_t i = 0; i < n; ++i) pin[i] = pat(i);
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            uint32_t* dp = nullptr;
            CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp), pin, 0));
            for (int f = 0; f < 4; ++f) {
                CK(cudaMemset(land[r], 0xA5, n * 4));
                if (f == 0) pull_k<0><<<1024, 256>>>(dp, land[r], n);
                else if (f == 1) pull_k<1><<<1024, 256>>>(dp, land[r], n);
                else if (f == 2) pull_k<2><<<1024, 256>>>(dp, land[r], n);
                else pull_k<3><<<1024, 256>>>(dp, land[r], n);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(host.data(), land[r], n * 4, cudaMemcpyDeviceToHost));
                judge("host_zero_copy_pull", r, -1, "page_locked_host", kFlavour[f], host, n);
            }
        }
        CK(cudaFreeHost(pin));
    }
    std::printf("{\"case\":\"summary\",\"bad_cases\":%d,\"ok\":%s}\n", g_bad_cases, g_bad_cases == 0 ? "true" : "false");
    return g_bad_cases == 0 ? 0 : 1;
}
