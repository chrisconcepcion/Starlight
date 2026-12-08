#include "core/host_tier_backing.h"
#include "core/gpu_runtime.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using starlight::HostBackedRange;
using starlight::HostTierBacking;

int g_fail = 0;
void report(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) { ++g_fail; }
}

#define CUDA_OK(expr)                                                                                       \
    do {                                                                                                    \
        const cudaError_t e_ = (expr);                                                                      \
        if (e_ != cudaSuccess) {                                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                                   \
        }                                                                                                   \
    } while (0)

__host__ __device__ inline std::uint32_t word_pattern(std::uint64_t byte_offset, std::uint32_t salt) {
    const std::uint64_t w = byte_offset >> 2;
    std::uint32_t x = static_cast<std::uint32_t>(w * 2654435761ull) ^ static_cast<std::uint32_t>(w >> 20) ^ salt;
    x ^= x >> 15;
    x *= 0x2c1b3c6dU;
    x ^= x >> 12;
    return x;
}

__global__ void fill_kernel(std::uint32_t* base, std::uint64_t words, std::uint32_t salt) {
    for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        base[i] = word_pattern(i * 4, salt);
    }
}

__global__ void verify_kernel(const std::uint32_t* base, std::uint64_t words, std::uint32_t salt, unsigned long long* bad) {
    unsigned long long local = 0;
    for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
        if (base[i] != word_pattern(i * 4, salt)) { ++local; }
    }
    if (local != 0) { atomicAdd(bad, local); }
}

__global__ void store_edges_kernel(std::uint8_t* base, const std::uint64_t* at, int n, std::uint32_t salt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    uint4 v;
    v.x = word_pattern(at[i] + 0, salt);
    v.y = word_pattern(at[i] + 4, salt);
    v.z = word_pattern(at[i] + 8, salt);
    v.w = word_pattern(at[i] + 12, salt);
    *reinterpret_cast<uint4*>(base + at[i]) = v;
}
__global__ void load_edges_kernel(const std::uint8_t* base, const std::uint64_t* at, int n, uint4* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    out[i] = *reinterpret_cast<const uint4*>(base + at[i]);
}

std::size_t free_vram() {
    std::size_t free_b = 0, total_b = 0;
    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    return free_b;
}

unsigned long long verify_all(const HostTierBacking& b, std::uint32_t salt) {
    unsigned long long* bad = nullptr;
    CUDA_OK(cudaMalloc(&bad, sizeof(*bad)));
    CUDA_OK(cudaMemset(bad, 0, sizeof(*bad)));
    verify_kernel<<<280, 256>>>(static_cast<const std::uint32_t*>(b.base()), b.bytes() / 4, salt, bad);
    CUDA_OK(cudaGetLastError());
    unsigned long long h = 0;
    CUDA_OK(cudaMemcpy(&h, bad, sizeof(h), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(bad));
    return h;
}

void fill_all(const HostTierBacking& b, std::uint32_t salt) {
    fill_kernel<<<280, 256>>>(static_cast<std::uint32_t*>(b.base()), b.bytes() / 4, salt);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
}

bool throws_invalid(std::size_t bytes, const std::vector<HostBackedRange>& r) {
    try {
        HostTierBacking b(bytes, r);
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void part_a(std::size_t g) {
    report(g >= 4096 && (g & (g - 1)) == 0, "A  granularity() = " + std::to_string(g) + " bytes (a power of two >= 4 KiB)");
    {
        HostTierBacking b(3 * g + 1, {});
        report(b.bytes() == 4 * g && b.host_bytes() == 0 && b.device_bytes() == 4 * g,
               "A  size rounds UP to whole granules (3g+1 -> 4g); no ranges = all device");
    }
    {
        const std::vector<HostBackedRange> r{{g, 2 * g}, {5 * g, g}};
        HostTierBacking b(8 * g, r);
        report(b.bytes() == 8 * g && b.host_bytes() == 3 * g && b.device_bytes() == 5 * g,
               "A  host/device byte accounting for two ranges (3g host of 8g)");
    }
    report(throws_invalid(8 * g, {{g + 4, g}}), "A  refuses an unaligned range offset");
    report(throws_invalid(8 * g, {{g, g + 4}}), "A  refuses an unaligned range size");
    report(throws_invalid(8 * g, {{g, 0}}), "A  refuses a zero-size range");
    report(throws_invalid(8 * g, {{4 * g, g}, {g, g}}), "A  refuses unsorted ranges");
    report(throws_invalid(8 * g, {{g, 2 * g}, {2 * g, g}}), "A  refuses overlapping ranges");
    report(throws_invalid(8 * g, {{7 * g, 2 * g}}), "A  refuses a range past the end");
    report(throws_invalid(0, {}), "A  refuses a zero-byte backing");
#if defined(STARLIGHT_USE_HIP)
    const std::size_t max = std::numeric_limits<std::size_t>::max();
    report(throws_invalid(max, {}), "A  refuses rounded-size arithmetic overflow");
    report(throws_invalid(max - g + 1, {}), "A  refuses unrepresentable guarded reservation size");
    report(throws_invalid(8 * g, {{max - g + 1, 2 * g}}), "A  refuses wrapped range endpoint before touching the driver");
#endif
}

void part_b_c(std::size_t g) {
    struct Case {
        const char* name;
        std::size_t granules;
        std::vector<HostBackedRange> ranges;
    };
    const std::vector<Case> cases{
        {"host range in the middle", 16, {{4 * g, 6 * g}}},
        {"host range at the very start", 8, {{0, 3 * g}}},
        {"host range at the very end", 8, {{5 * g, 3 * g}}},
        {"touching host ranges, a device island, then a host range and one trailing device granule", 12, {{2 * g, 2 * g}, {4 * g, g}, {7 * g, 4 * g}}},
        {"alternating device/host granules", 10, {{1 * g, g}, {3 * g, g}, {5 * g, g}, {7 * g, g}, {9 * g, g}}},
    };
    for (const Case& c : cases) {
        HostTierBacking b(c.granules * g, c.ranges);
        fill_all(b, 0x5eed1234u);
        const unsigned long long bad = verify_all(b, 0x5eed1234u);
        report(bad == 0, std::string("B  kernel write + kernel verify of every word, ") + c.name + " (" +
                             std::to_string(b.bytes() >> 20) + " MiB, " + std::to_string(b.host_bytes() >> 20) + " MiB host): " +
                             std::to_string(bad) + " mismatches");
        fill_all(b, 0xa5a5a5a5u);
        const unsigned long long bad2 = verify_all(b, 0xa5a5a5a5u);
        const unsigned long long stale = verify_all(b, 0x5eed1234u);
        report(bad2 == 0 && stale > 0, std::string("B  rewrite is visible (new salt 0 mismatches, old salt ") + (stale > 0 ? "no longer matches" : "STILL MATCHES") + "), " + c.name);

        std::vector<std::uint64_t> at;
        for (const HostBackedRange& r : c.ranges) {
            for (const std::uint64_t edge : {static_cast<std::uint64_t>(r.offset), static_cast<std::uint64_t>(r.offset + r.bytes)}) {
                for (const std::int64_t d : {-32, -16, 0, 16}) {
                    const std::int64_t o = static_cast<std::int64_t>(edge) + d;
                    if (o >= 0 && static_cast<std::uint64_t>(o) + 16 <= b.bytes()) { at.push_back(static_cast<std::uint64_t>(o)); }
                }
            }
        }
        std::uint64_t* d_at = nullptr;
        uint4* d_out = nullptr;
        CUDA_OK(cudaMalloc(&d_at, at.size() * sizeof(std::uint64_t)));
        CUDA_OK(cudaMalloc(&d_out, at.size() * sizeof(uint4)));
        CUDA_OK(cudaMemcpy(d_at, at.data(), at.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice));
        store_edges_kernel<<<1, 256>>>(static_cast<std::uint8_t*>(b.base()), d_at, static_cast<int>(at.size()), 0xe0e0e0e0u);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaDeviceSynchronize());
        load_edges_kernel<<<1, 256>>>(static_cast<const std::uint8_t*>(b.base()), d_at, static_cast<int>(at.size()), d_out);
        CUDA_OK(cudaGetLastError());
        std::vector<uint4> got(at.size());
        CUDA_OK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        std::size_t wrong = 0;
        for (std::size_t i = 0; i < at.size(); ++i) {
            if (got[i].x != word_pattern(at[i] + 0, 0xe0e0e0e0u) || got[i].y != word_pattern(at[i] + 4, 0xe0e0e0e0u) ||
                got[i].z != word_pattern(at[i] + 8, 0xe0e0e0e0u) || got[i].w != word_pattern(at[i] + 12, 0xe0e0e0e0u)) {
                ++wrong;
            }
        }
        CUDA_OK(cudaFree(d_at));
        CUDA_OK(cudaFree(d_out));
        report(wrong == 0 && !at.empty(), std::string("C  ") + std::to_string(at.size()) + " 16-byte stores across the device<->host edges read back intact, " + c.name);
    }
}

void part_d(std::size_t g) {
    const std::size_t total = 64 * g;
    const std::size_t slack = 40ull << 20;
    CUDA_OK(cudaDeviceSynchronize());
    const std::size_t free0 = free_vram();
    std::size_t consumed_mixed = 0;
    {
        HostTierBacking mixed(total, std::vector<HostBackedRange>{{16 * g, 32 * g}});
        consumed_mixed = free0 - std::min(free0, free_vram());
        report(mixed.host_bytes() == 32 * g, "D  mixed backing: half of the granules are host-backed");
        report(consumed_mixed + slack >= mixed.device_bytes() && consumed_mixed <= mixed.device_bytes() + slack,
               "D  the mixed backing consumed ~its DEVICE bytes (" + std::to_string(consumed_mixed >> 20) + " MiB measured, " +
                   std::to_string(mixed.device_bytes() >> 20) + " MiB device of " + std::to_string(total >> 20) + " MiB total)");
    }
    const std::size_t free1 = free_vram();
    report(free1 + slack >= free0, "D  destruction returns the memory (free " + std::to_string(free0 >> 20) + " -> " + std::to_string(free1 >> 20) + " MiB)");
    std::size_t consumed_all = 0;
    {
        HostTierBacking all_dev(total, {});
        consumed_all = free1 - std::min(free1, free_vram());
    }
    report(consumed_all + slack >= total && consumed_all > consumed_mixed + 8 * g,
           "D  falsifier: the all-device control consumed ~its TOTAL (" + std::to_string(consumed_all >> 20) + " MiB), clearly more than the mixed backing (" +
               std::to_string(consumed_mixed >> 20) + " MiB): the measurement can see the difference");
}

void part_e(std::size_t g) {
    const std::vector<HostBackedRange> r{{2 * g, 3 * g}};
    HostTierBacking a(8 * g, r);
    fill_all(a, 0x11112222u);
    void* const base = a.base();
    HostTierBacking b(std::move(a));
    report(a.base() == nullptr && a.bytes() == 0 && b.base() == base && b.bytes() == 8 * g && b.host_bytes() == 3 * g,
           "E  move construction: the source is empty, the target owns the same mapping");
    report(verify_all(b, 0x11112222u) == 0, "E  the moved-to backing still reads back what was written through the source");
    HostTierBacking c(4 * g, {});
    c = std::move(b);
    report(b.base() == nullptr && c.base() == base && verify_all(c, 0x11112222u) == 0,
           "E  move assignment releases the old mapping and takes the new one intact");
}

void part_f(std::size_t g) {
    const std::vector<HostBackedRange> r{{3 * g, g}};
    HostTierBacking backing(4 * g, r);
    char* const base = static_cast<char*>(backing.base());
    const std::size_t offset = g - 4096;
    const std::size_t dpitch = 51200;
    const std::size_t spitch = 10240;
    const std::size_t width  = 10240;
    const std::size_t rows   = 53;
    const std::size_t sbytes = spitch * rows;

    std::vector<std::uint32_t> hsrc(sbytes / 4);
    for (std::size_t i = 0; i < hsrc.size(); ++i) {
        hsrc[i] = word_pattern(i * 4, 0xD3FACE01u);
    }
    void* dsrc = nullptr;
    CUDA_OK(cudaMalloc(&dsrc, sbytes));
    CUDA_OK(cudaMemcpy(dsrc, hsrc.data(), sbytes, cudaMemcpyHostToDevice));

    starlight::GpuStream stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    const starlight::GpuError e = starlight::gpu_memcpy2d_async(
        base + offset, dpitch, dsrc, spitch, width, rows, starlight::GpuMemcpyDeviceToDevice, stream);
    bool data_ok = false;
    if (e == starlight::gpuSuccess && cudaStreamSynchronize(stream) == cudaSuccess) {
        std::vector<std::uint32_t> hrow(width / 4);
        data_ok = true;
        for (std::size_t row = 0; row < rows && data_ok; ++row) {
            CUDA_OK(cudaMemcpy(hrow.data(), base + offset + row * dpitch, width, cudaMemcpyDeviceToHost));
            for (std::size_t col = 0; col < hrow.size(); ++col) {
                if (hrow[col] != hsrc[row * (spitch / 4) + col]) {
                    data_ok = false;
                    break;
                }
            }
        }
    }
    report(e == starlight::gpuSuccess && data_ok,
           "F  pitched gpu_memcpy2d_async across VMM granule boundary succeeds and preserves every word (err=" +
               std::to_string(static_cast<int>(e)) + ")");

    std::vector<std::uint32_t> hsrc2(hsrc.size());
    for (std::size_t i = 0; i < hsrc2.size(); ++i) {
        hsrc2[i] = word_pattern(i * 4, 0xCAFEBEEFu);
    }
    CUDA_OK(cudaMemcpy(dsrc, hsrc2.data(), sbytes, cudaMemcpyHostToDevice));
    bool cap_ok = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
#if defined(STARLIGHT_USE_HIP)
    if (cudaStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == cudaSuccess) {
        const starlight::GpuError ce = starlight::gpu_memcpy2d_async(
            base + offset, dpitch, dsrc, spitch, width, rows, starlight::GpuMemcpyDeviceToDevice, stream);
        if (ce == starlight::gpuSuccess && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
            cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
#else
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
        const starlight::GpuError ce = starlight::gpu_memcpy2d_async(
            base + offset, dpitch, dsrc, spitch, width, rows, starlight::GpuMemcpyDeviceToDevice, stream);
        if (ce == starlight::gpuSuccess && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
#endif
            cudaGraphLaunch(exec, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            std::vector<std::uint32_t> hrow(width / 4);
            cap_ok = true;
            for (std::size_t row = 0; row < rows && cap_ok; ++row) {
                CUDA_OK(cudaMemcpy(hrow.data(), base + offset + row * dpitch, width, cudaMemcpyDeviceToHost));
                for (std::size_t col = 0; col < hrow.size(); ++col) {
                    if (hrow[col] != hsrc2[row * (spitch / 4) + col]) {
                        cap_ok = false;
                        break;
                    }
                }
            }
        }
    }
    if (exec) { (void)cudaGraphExecDestroy(exec); }
    if (graph) { (void)cudaGraphDestroy(graph); }
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(dsrc));
    report(cap_ok, "F  captured graph gpu_memcpy2d_async across VMM granule boundary succeeds and matches");
}

}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    std::size_t g = 0;
    try {
        g = HostTierBacking::granularity();
    } catch (const std::exception& e) {
        std::printf("SKIP: %s\n", e.what());
        return 77;
    }
    try {
        part_a(g);
        part_b_c(g);
        part_d(g);
        part_e(g);
        part_f(g);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        report(false, "an exception escaped a part");
    }
    std::printf("%s HOST_TIER_BACKING (%d failure%s)\n", g_fail == 0 ? "OK" : "FAIL", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
