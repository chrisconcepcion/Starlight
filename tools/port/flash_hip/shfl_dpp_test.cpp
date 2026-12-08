#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

constexpr int kThreads = 128;
constexpr int kBlocks = 64;
constexpr int kN = kThreads * kBlocks;

__device__ __forceinline__ uint32_t lds_partner(uint32_t* sh, uint32_t bits, int laneMask, int width) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    sh[w * 32 + lane] = bits;
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_amdgcn_wave_barrier();
    const int base = lane / width * width, src = lane ^ laneMask;
    const bool in_group = (laneMask < width) && (src >= base) && (src < base + width);
    const uint32_t r = in_group ? sh[w * 32 + src] : bits;
    __builtin_amdgcn_wave_barrier();
    return r;
}

template <class T> __device__ __forceinline__ uint32_t to_bits(T v) { return __builtin_bit_cast(uint32_t, v); }
template <class T> __device__ __forceinline__ T from_bits(uint32_t b) { return __builtin_bit_cast(T, b); }

template <bool SAB, int M, class T>
__device__ __forceinline__ T shfl_const(T v) {
    if constexpr (SAB && M == 1) return __builtin_bit_cast(T, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x4E, 0xF, 0xF, false));
    else return __shfl_xor_sync(0xffffffffu, v, M);
}
template <bool SAB, int M, class T>
__device__ __forceinline__ T shfl_const4(T v) {
    if constexpr (SAB && M == 1) return __builtin_bit_cast(T, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x4E, 0xF, 0xF, false));
    else return __shfl_xor_sync(0xffffffffu, v, M, 32);
}

template <bool SAB>
__global__ void __launch_bounds__(kThreads) const_cell(const uint32_t* __restrict__ in, uint32_t* __restrict__ bad) {
    __shared__ uint32_t sh[kThreads];
    const int tid = blockIdx.x * kThreads + threadIdx.x;
    const uint32_t b = in[tid];
    uint32_t nbad[6] = {0, 0, 0, 0, 0, 0};
#define CELL(M)                                                                                                                                  \
    {                                                                                                                                            \
        const uint32_t want = lds_partner(sh, b, M, 32);                                                                                         \
        nbad[0] += to_bits(shfl_const<SAB, M>(from_bits<float>(b))) != want;                                                                     \
        nbad[1] += to_bits(shfl_const<SAB, M>(from_bits<int>(b))) != want;                                                                       \
        nbad[2] += to_bits(shfl_const<SAB, M>(from_bits<unsigned>(b))) != want;                                                                  \
        nbad[3] += to_bits(shfl_const4<SAB, M>(from_bits<float>(b))) != want;                                                                    \
        nbad[4] += to_bits(shfl_const4<SAB, M>(from_bits<int>(b))) != want;                                                                      \
        nbad[5] += to_bits(shfl_const4<SAB, M>(from_bits<unsigned>(b))) != want;                                                                 \
    }
    CELL(1) CELL(2) CELL(4) CELL(8) CELL(16)
#undef CELL
    uint32_t t = 0;
    for (int i = 0; i < 6; ++i) t += nbad[i];
    bad[tid] = t;
}

__global__ void __launch_bounds__(kThreads) butterfly_cell(const uint32_t* __restrict__ in, uint32_t* __restrict__ bad) {
    const int tid = blockIdx.x * kThreads + threadIdx.x;
    const float f = static_cast<float>(static_cast<int>(in[tid] & 0xffffff) - 0x800000) * (1.0f / 65536.0f);
    uint32_t nb = 0;
    {
        float a = f, b = f;
#pragma unroll
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
#pragma unroll
        for (int o = 16; o; o >>= 1) b += __shfl_xor(b, o, 32);
        nb += to_bits(a) != to_bits(b);
    }
    {
        float a = f, b = f;
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a = a * 0.25f + 1.0f;
        a += __shfl_xor_sync(0xffffffffu, a, 8);
        a += __shfl_xor_sync(0xffffffffu, a, 16);
        b += __shfl(b, (threadIdx.x & 31) ^ 1, 32);
        b += __shfl(b, (threadIdx.x & 31) ^ 2, 32);
        b += __shfl(b, (threadIdx.x & 31) ^ 4, 32);
        b = b * 0.25f + 1.0f;
        b += __shfl(b, (threadIdx.x & 31) ^ 8, 32);
        b += __shfl(b, (threadIdx.x & 31) ^ 16, 32);
        nb += to_bits(a) != to_bits(b);
    }
    {
        float a = f, b = f;
#pragma unroll
        for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
#pragma unroll
        for (int o = 16; o; o >>= 1) b = fmaxf(b, __shfl_xor(b, o, 32));
        nb += to_bits(a) != to_bits(b);
    }
    {
        float va = f, vb = f;
        int ia = static_cast<int>(in[tid] >> 24), ib = ia;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ova = __shfl_xor_sync(0xffffffffu, va, o);
            const int oia = __shfl_xor_sync(0xffffffffu, ia, o);
            if (ova > va || (ova == va && oia < ia)) { va = ova; ia = oia; }
            const float ovb = __shfl_xor(vb, o, 32);
            const int oib = __shfl_xor(ib, o, 32);
            if (ovb > vb || (ovb == vb && oib < ib)) { vb = ovb; ib = oib; }
        }
        nb += (to_bits(va) != to_bits(vb)) + (ia != ib);
    }
    bad[tid] = nb;
}

__global__ void __launch_bounds__(kThreads) runtime_cell(const uint32_t* __restrict__ in, uint32_t* __restrict__ bad, int laneMask, int width) {
    __shared__ uint32_t sh[kThreads];
    const int tid = blockIdx.x * kThreads + threadIdx.x;
    const uint32_t b = in[tid];
    const uint32_t want = lds_partner(sh, b, laneMask, width);
    uint32_t nb = 0;
    nb += to_bits(__shfl_xor_sync(0xffffffffu, from_bits<float>(b), laneMask, width)) != want;
    nb += to_bits(__shfl_xor_sync(0xffffffffu, from_bits<int>(b), laneMask, width)) != want;
    nb += to_bits(__shfl_xor_sync(0xffffffffu, from_bits<unsigned>(b), laneMask, width)) != want;
    if (width == 32) nb += to_bits(__shfl_xor_sync(0xffffffffu, from_bits<float>(b), laneMask)) != want;
    bad[tid] = nb;
}

static uint64_t sum_bad(const std::vector<uint32_t>& v) {
    uint64_t s = 0;
    for (uint32_t x : v) s += x;
    return s;
}

int main(int argc, char** argv) {
    const bool fault = argc > 1 && std::strcmp(argv[1], "--fault") == 0;
    hipStream_t st;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    std::mt19937_64 rng(0x5eed5eed5eed5eedULL);
    std::vector<uint32_t> hin(kN);
    for (auto& x : hin) x = static_cast<uint32_t>(rng());
    const uint32_t special[] = {0x7fc00001u, 0xffc12345u, 0x7f800000u, 0xff800000u, 0x00000000u, 0x80000000u, 0x00000001u, 0x807fffffu, 0xffffffffu, 0x7fffffffu};
    for (int i = 0; i < kN; ++i) if (i % 7 == 0) hin[i] = special[(i / 7) % 10];
    uint32_t *din, *dbad;
    CK(hipMalloc(&din, kN * 4));
    CK(hipMalloc(&dbad, kN * 4));
    CK(hipMemcpy(din, hin.data(), kN * 4, hipMemcpyHostToDevice));
    std::vector<uint32_t> hbad(kN);
    auto run = [&](auto&& launch) {
        CK(hipMemsetAsync(dbad, 0xff, kN * 4, st));
        launch();
        CK(hipGetLastError());
        CK(hipStreamSynchronize(st));
        CK(hipMemcpy(hbad.data(), dbad, kN * 4, hipMemcpyDeviceToHost));
        return sum_bad(hbad);
    };
    int fails = 0;
    const uint64_t c = fault ? run([&] { const_cell<true><<<kBlocks, kThreads, 0, st>>>(din, dbad); }) : run([&] { const_cell<false><<<kBlocks, kThreads, 0, st>>>(din, dbad); });
    std::printf("  %s  const cell: masks 1/2/4/8/16 x {float,int,unsigned} x {3-arg,4-arg}: %llu mismatching words of %d\n", c == 0 ? "GREEN" : "RED  ", static_cast<unsigned long long>(c), kN * 30);
    if (c != 0) ++fails;
    if (!fault) {
        const uint64_t sab = run([&] { const_cell<true><<<kBlocks, kThreads, 0, st>>>(din, dbad); });
        std::printf("  %s  RED capture: the sabotaged M=1 move differs in %llu words (must be > 0)\n", sab > 0 ? "GREEN" : "RED  ", static_cast<unsigned long long>(sab));
        if (sab == 0) ++fails;
    }
    const uint64_t bf = run([&] { butterfly_cell<<<kBlocks, kThreads, 0, st>>>(din, dbad); });
    std::printf("  %s  butterfly idioms (sum 16..1, sum 1,2,4,8,16 with an interleaved multiply, max, (value,index) pair): %llu mismatches\n", bf == 0 ? "GREEN" : "RED  ", static_cast<unsigned long long>(bf));
    if (bf != 0) ++fails;
    uint64_t rt = 0;
    int ncase = 0;
    for (int m = 0; m <= 40; ++m) { rt += run([&] { runtime_cell<<<kBlocks, kThreads, 0, st>>>(din, dbad, m, 32); }); ++ncase; }
    for (int w : {16, 8, 4})
        for (int m = 0; m <= 20; ++m) { rt += run([&] { runtime_cell<<<kBlocks, kThreads, 0, st>>>(din, dbad, m, w); }); ++ncase; }
    std::printf("  %s  runtime mask / width (generic path): %d cases, %llu mismatches\n", rt == 0 ? "GREEN" : "RED  ", ncase, static_cast<unsigned long long>(rt));
    if (rt != 0) ++fails;
    if (fault) {
        std::printf("SHFL_DPP_TEST %s (--fault: the sabotaged control must FAIL the cell)\n", fails > 0 ? "FAILED AS REQUIRED" : "NO-RED");
        return fails > 0 ? 1 : 2;
    }
    std::printf("SHFL_DPP_TEST %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
