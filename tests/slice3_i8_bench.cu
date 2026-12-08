#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/device.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_decode_slice3_i8.cuh"
#include "ops/kernel/gqa_decode_slice3_i8_v2.cuh"
#include "ops/kernel/gqa_attention_decode_i8.cuh"

using namespace starlight::ops;
using G = Gqa27TpGeometry;

namespace {

constexpr int D         = kGqaHeadDim;
constexpr int KVHeads   = G::KVHeads;
constexpr int QHeads    = G::QHeads;
constexpr int PageKeys  = 64;
constexpr int Context   = 160256;
constexpr int NumPages  = Context / PageKeys;
constexpr int Capacity  = NumPages * PageKeys;
constexpr int Splits    = 170;
constexpr int Warmup    = 20;
constexpr int Reps      = 100;

std::uint64_t g_s = 0x9E3779B97F4A7C15ull;
std::uint32_t lcg() {
    g_s = g_s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(g_s >> 40);
}

struct Data {
    std::vector<std::int8_t> ck, cv;
    std::vector<__half> ks, vs;
    std::vector<std::int32_t> bt;
    std::vector<__nv_bfloat16> q;
    std::vector<std::int32_t> pos, trows;
    starlight::DeviceBuffer dck, dcv, dks, dvs, dbt, dq, dpos, dtrows;
    std::vector<__nv_bfloat16> acc;
    std::vector<float> m, l;
    starlight::DeviceBuffer dac, dm, dl;
};

void make_data(Data& d, std::int32_t tokens) {
    const std::size_t ncodes = static_cast<std::size_t>(NumPages) * KVHeads * PageKeys * D;
    const std::size_t nscale = static_cast<std::size_t>(NumPages) * KVHeads * PageKeys * 4;
    d.ck.assign(ncodes, 0);
    d.cv.assign(ncodes, 0);
    for (std::size_t i = 0; i < ncodes; ++i) {
        d.ck[i] = static_cast<std::int8_t>(lcg() % 251) - 127;
        d.cv[i] = static_cast<std::int8_t>(lcg() % 251) - 127;
    }
    d.ks.assign(nscale, 0);
    d.vs.assign(nscale, 0);
    for (std::size_t i = 0; i < nscale; ++i) {
        d.ks[i] = __float2half(0.5f + (lcg() % 1000) / 1000.0f);
        d.vs[i] = __float2half(0.5f + (lcg() % 1000) / 1000.0f);
    }
    d.bt.assign(static_cast<std::size_t>(NumPages), 0);
    for (std::int32_t p = 0; p < NumPages; ++p) d.bt[p] = p;
    d.q.assign(static_cast<std::size_t>(QHeads) * tokens * D, 0);
    for (auto& x : d.q) x = __float2bfloat16((static_cast<float>(lcg() % 2001) - 1000.0f) / 1000.0f);
    d.pos.assign(tokens, Context - 1);
    d.trows.assign(1, 0);

    d.dck = starlight::DeviceBuffer(d.ck.size() * sizeof(std::int8_t));
    d.dcv = starlight::DeviceBuffer(d.cv.size() * sizeof(std::int8_t));
    d.dks = starlight::DeviceBuffer(d.ks.size() * sizeof(__half));
    d.dvs = starlight::DeviceBuffer(d.vs.size() * sizeof(__half));
    d.dbt = starlight::DeviceBuffer(d.bt.size() * sizeof(std::int32_t));
    d.dq  = starlight::DeviceBuffer(d.q.size() * sizeof(__nv_bfloat16));
    d.dpos = starlight::DeviceBuffer(d.pos.size() * sizeof(std::int32_t));
    d.dtrows = starlight::DeviceBuffer(d.trows.size() * sizeof(std::int32_t));
    d.dck.copy_from_host(d.ck.data(), d.ck.size() * sizeof(std::int8_t));
    d.dcv.copy_from_host(d.cv.data(), d.cv.size() * sizeof(std::int8_t));
    d.dks.copy_from_host(d.ks.data(), d.ks.size() * sizeof(__half));
    d.dvs.copy_from_host(d.vs.data(), d.vs.size() * sizeof(__half));
    d.dbt.copy_from_host(d.bt.data(), d.bt.size() * sizeof(std::int32_t));
    d.dq.copy_from_host(d.q.data(), d.q.size() * sizeof(__nv_bfloat16));
    d.dpos.copy_from_host(d.pos.data(), d.pos.size() * sizeof(std::int32_t));
    d.dtrows.copy_from_host(d.trows.data(), d.trows.size() * sizeof(std::int32_t));

    d.acc.assign(static_cast<std::size_t>(QHeads) * tokens * Splits * D, __float2bfloat16(0.0f));
    d.m.assign(static_cast<std::size_t>(QHeads) * tokens * Splits, 1e30f);
    d.l.assign(static_cast<std::size_t>(QHeads) * tokens * Splits, -1e30f);
    d.dac = starlight::DeviceBuffer(d.acc.size() * sizeof(__nv_bfloat16));
    d.dm  = starlight::DeviceBuffer(d.m.size() * sizeof(float));
    d.dl  = starlight::DeviceBuffer(d.l.size() * sizeof(float));
    d.dac.copy_from_host(d.acc.data(), d.acc.size() * sizeof(__nv_bfloat16));
    d.dm.copy_from_host(d.m.data(), d.m.size() * sizeof(float));
    d.dl.copy_from_host(d.l.data(), d.l.size() * sizeof(float));
}

template <typename F>
float bench(F&& f) {
    for (int i = 0; i < Warmup; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < Reps; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / Reps;
}

const double kBytes = static_cast<double>(Context) * D * 2 * KVHeads +
                      static_cast<double>(Context) * 4 * 4 * KVHeads;
}

int main() {
    int dev = 0;
    cudaSetDevice(dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    std::printf("[i8-bench] %s sm_%d%d ctx=%d splits=%d reps=%d KV+scale bytes=%.1f MB\n",
                prop.name, prop.major, prop.minor, Context, Splits, Reps, kBytes / 1e6);

    Data d1, d4;
    make_data(d1, 1);
    make_data(d4, 4);
    const float scale = 0.088f;

    {
        float ms = bench([&] {
            gqa_attention_decode_i8_tiled_kernel<G, 1, 8, 2, 32, false, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 256>>>(
                    static_cast<const __nv_bfloat16*>(d1.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d1.dpos.p),
                    static_cast<std::int8_t*>(d1.dck.p), static_cast<std::int8_t*>(d1.dcv.p),
                    static_cast<__half*>(d1.dks.p), static_cast<__half*>(d1.dvs.p),
                    static_cast<const std::int32_t*>(d1.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d1.dtrows.p), NumPages, 1, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d1.dac.p), static_cast<float*>(d1.dm.p),
                    static_cast<float*>(d1.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T1 shipped: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T1  shipped Wc=8 : %8.3f ms  %7.1f GB/s\n", ms, kBytes / (ms * 1e6) / 1e3);
    }
    {
        constexpr int kSmem = kI8UnifiedSmemBytes<32, 32, 2, 64>;
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<G, 1, 2, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        float ms = bench([&] {
            gqa_decode_slice3_i8_kernel<G, 1, 2, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 64, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(d1.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d1.dpos.p),
                    static_cast<std::int8_t*>(d1.dck.p), static_cast<std::int8_t*>(d1.dcv.p),
                    static_cast<__half*>(d1.dks.p), static_cast<__half*>(d1.dvs.p),
                    static_cast<const std::int32_t*>(d1.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d1.dtrows.p), NumPages, 1, 1, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d1.dac.p), static_cast<float*>(d1.dm.p),
                    static_cast<float*>(d1.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T1 unified Wc=2: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T1  unified Wc=2 : %8.3f ms  %7.1f GB/s\n", ms, kBytes / (ms * 1e6) / 1e3);
    }
    {
        constexpr int kSmem = kI8V2SmemBytes<G, 1, 32, 64>;
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_v2_kernel<G, 1, 8, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, &gqa_decode_slice3_i8_v2_kernel<G, 1, 8, false, false, GqaCachedInput>, 256,
            kSmem);
        float ms = bench([&] {
            gqa_decode_slice3_i8_v2_kernel<G, 1, 8, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 256, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(d1.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d1.dpos.p),
                    static_cast<std::int8_t*>(d1.dck.p), static_cast<std::int8_t*>(d1.dcv.p),
                    static_cast<__half*>(d1.dks.p), static_cast<__half*>(d1.dvs.p),
                    static_cast<const std::int32_t*>(d1.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d1.dtrows.p), NumPages, 1, 1, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d1.dac.p), static_cast<float*>(d1.dm.p),
                    static_cast<float*>(d1.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T1 v2 Wc=8 Dsplit: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T1  v2 Dsplit Wc=8 : %8.3f ms  %7.1f GB/s  (occ=%d blk/SM)\n", ms,
                    kBytes / (ms * 1e6) / 1e3, occ);
    }
    {
        constexpr int kSmem = kI8UnifiedSmemBytes<64, 32, 4, 64>;
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<G, 1, 4, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        float ms = bench([&] {
            gqa_decode_slice3_i8_kernel<G, 1, 4, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 128, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(d1.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d1.dpos.p),
                    static_cast<std::int8_t*>(d1.dck.p), static_cast<std::int8_t*>(d1.dcv.p),
                    static_cast<__half*>(d1.dks.p), static_cast<__half*>(d1.dvs.p),
                    static_cast<const std::int32_t*>(d1.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d1.dtrows.p), NumPages, 1, 1, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d1.dac.p), static_cast<float*>(d1.dm.p),
                    static_cast<float*>(d1.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T1 unified Wc=4: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T1  unified Wc=4 : %8.3f ms  %7.1f GB/s\n", ms, kBytes / (ms * 1e6) / 1e3);
    }

    {
        constexpr int kSmem = kI8UnifiedSmemBytes<128, 32, 8, 64>;
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<G, 1, 8, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, &gqa_decode_slice3_i8_kernel<G, 1, 8, false, false, GqaCachedInput>, 256, kSmem);
        float ms = bench([&] {
            gqa_decode_slice3_i8_kernel<G, 1, 8, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 256, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(d1.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d1.dpos.p),
                    static_cast<std::int8_t*>(d1.dck.p), static_cast<std::int8_t*>(d1.dcv.p),
                    static_cast<__half*>(d1.dks.p), static_cast<__half*>(d1.dvs.p),
                    static_cast<const std::int32_t*>(d1.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d1.dtrows.p), NumPages, 1, 1, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d1.dac.p), static_cast<float*>(d1.dm.p),
                    static_cast<float*>(d1.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T1 unified Wc=8: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T1  unified Wc=8 : %8.3f ms  (occ=%d blk/SM)\n", ms, occ);
    }

    {
        float ms = bench([&] {
            gqa_attention_decode_i8_tiled_kernel<G, 4, 8, 2, 32, false, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 256>>>(
                    static_cast<const __nv_bfloat16*>(d4.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d4.dpos.p),
                    static_cast<std::int8_t*>(d4.dck.p), static_cast<std::int8_t*>(d4.dcv.p),
                    static_cast<__half*>(d4.dks.p), static_cast<__half*>(d4.dvs.p),
                    static_cast<const std::int32_t*>(d4.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d4.dtrows.p), NumPages, 4, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d4.dac.p), static_cast<float*>(d4.dm.p),
                    static_cast<float*>(d4.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T4 shipped: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T4  shipped Wc=8 : %8.3f ms  %7.1f GB/s\n", ms, kBytes / (ms * 1e6) / 1e3);
    }
    {
        constexpr int kSmem = kI8UnifiedSmemBytes<64, 32, 4, 64>;
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_kernel<G, 4, 4, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        float ms = bench([&] {
            gqa_decode_slice3_i8_kernel<G, 4, 4, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 128, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(d4.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d4.dpos.p),
                    static_cast<std::int8_t*>(d4.dck.p), static_cast<std::int8_t*>(d4.dcv.p),
                    static_cast<__half*>(d4.dks.p), static_cast<__half*>(d4.dvs.p),
                    static_cast<const std::int32_t*>(d4.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d4.dtrows.p), NumPages, 4, 4, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d4.dac.p), static_cast<float*>(d4.dm.p),
                    static_cast<float*>(d4.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T4 unified Wc=4: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T4  unified Wc=4 : %8.3f ms  %7.1f GB/s\n", ms, kBytes / (ms * 1e6) / 1e3);
    }
    {
        constexpr int kSmem = kI8V2SmemBytes<G, 4, 32, 64>;
        cudaFuncSetAttribute(
            &gqa_decode_slice3_i8_v2_kernel<G, 4, 8, false, false, GqaCachedInput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, &gqa_decode_slice3_i8_v2_kernel<G, 4, 8, false, false, GqaCachedInput>, 256,
            kSmem);
        float ms = bench([&] {
            gqa_decode_slice3_i8_v2_kernel<G, 4, 8, false, false, GqaCachedInput>
                <<<dim3(KVHeads, Splits, 1), 256, kSmem>>>(
                    static_cast<const __nv_bfloat16*>(d4.dq.p), GqaCachedInput{},
                    static_cast<const std::int32_t*>(d4.dpos.p),
                    static_cast<std::int8_t*>(d4.dck.p), static_cast<std::int8_t*>(d4.dcv.p),
                    static_cast<__half*>(d4.dks.p), static_cast<__half*>(d4.dvs.p),
                    static_cast<const std::int32_t*>(d4.dbt.p),
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(d4.dtrows.p), NumPages, 4, 4, 0, Capacity,
                    scale, static_cast<__nv_bfloat16*>(d4.dac.p), static_cast<float*>(d4.dm.p),
                    static_cast<float*>(d4.dl.p));
        });
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("T4 v2 Dsplit: FAIL %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::printf("T4  v2 Dsplit Wc=8: %8.3f ms  %7.1f GB/s  (occ=%d blk/SM)\n", ms,
                    kBytes / (ms * 1e6) / 1e3, occ);
    }
    std::printf("[i8-bench] done\n");
    return 0;
}
