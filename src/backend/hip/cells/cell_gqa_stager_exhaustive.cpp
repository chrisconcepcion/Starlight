#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <cstdlib>
#include <cstring>

using namespace cell;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

namespace {

constexpr int kTasks = 65536;
constexpr int kRowBytes = HD / 2;
static_assert(kQuantGroups == 4 && HD == 256, "cell assumes 4 groups of 64 dims per 256-dim head");

__device__ __forceinline__ std::uint16_t ref_bf16(unsigned nib, float scale) {
    const float v = static_cast<float>(static_cast<int>((nib & 0xFu) ^ 0x8u) - 8) * scale;
    std::uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7fffffffU) > 0x7f800000U) { return static_cast<std::uint16_t>((bits >> 16) | 0x0040U); }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ unsigned nib_of(int e, int rep) { return static_cast<unsigned>((e + rep) & 15); }

__global__ void fill_kernel(std::uint8_t* codes, std::uint16_t* scales_raw, int d0, int rep) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= kTasks) { return; }
    std::uint8_t* c = codes + static_cast<std::size_t>(task) * kRowBytes;
    for (int j = 0; j < kRowBytes; ++j) {
        c[j] = static_cast<std::uint8_t>((task * 131 + j * 29 + 7) ^ (task >> 3));
    }
    for (int j = 0; j < 32; ++j) {
        c[d0 / 2 + j] = static_cast<std::uint8_t>(nib_of(2 * j, rep) | (nib_of(2 * j + 1, rep) << 4));
    }
    std::uint16_t* s = scales_raw + static_cast<std::size_t>(task) * kQuantGroups;
    for (int g = 0; g < kQuantGroups; ++g) {
        s[g] = static_cast<std::uint16_t>(g == d0 / 64 ? task : (task ^ (0x1234 * (g + 1))));
    }
}

struct ShippedKey {
    __device__ void operator()(const void* pages, const __half* scales, std::uint16_t* dst, int d0, int task) const {
        gqa_stage_key_quarter<2>(pages, scales, dst, d0, task % PAGE, 0, task / PAGE, 1);
    }
};

template <int kVariant>
struct MutantKey {
    __device__ void operator()(const void* pages, const __half* scales, std::uint16_t* dst16, int d0, int task) const {
        const int tip = task % PAGE, page = task / PAGE;
        const float scale = __half2float(scales[cache_scale_offset(d0 / kQuantGroup, tip, 0, page, 1)]);
        const std::uint8_t* src =
            static_cast<const std::uint8_t*>(pages) + cache_i4_code_offset(d0 / 2, tip, 0, page, 1);
        std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(dst16);
        const bool use_fast = (kVariant == 0) ? true : gqa_scale_finite(scale);
        for (int j = 0; j < 32; ++j) {
            const std::uint8_t byte = src[j];
            std::uint32_t rlo, rhi;
            if (use_fast) {
                auto code = [&](unsigned nib) -> int {
                    return kVariant == 3 ? static_cast<int>(nib) - 8
                                         : static_cast<int>((nib & 0xFu) ^ 0x8u) - 8;
                };
                const float flo = static_cast<float>(code(byte & 0x0Fu)) * scale;
                const float fhi = static_cast<float>(code(byte >> 4)) * scale;
                auto rne = [&](float x) {
                    const std::uint32_t bits = __float_as_uint(x);
                    return bits + 0x7fffU + (kVariant == 1 ? 0U : ((bits >> 16) & 1U));
                };
                rlo = rne(flo);
                rhi = rne(fhi);
                dst[j] = kVariant == 2 ? __builtin_amdgcn_perm(rlo, rhi, 0x07060302U)
                                       : __builtin_amdgcn_perm(rhi, rlo, 0x07060302U);
            } else {
                const float flo = static_cast<float>(static_cast<int>((byte & 0x0Fu) ^ 0x8u) - 8) * scale;
                const float fhi = static_cast<float>(static_cast<int>((byte >> 4) ^ 0x8u) - 8) * scale;
                dst[j] = static_cast<std::uint32_t>(float_to_bf16_rne(fhi)) << 16 | float_to_bf16_rne(flo);
            }
        }
    }
};

struct ShippedVSw {
    __device__ void operator()(const void* pages, const __half* scales, std::uint16_t* kv, int d0, int task, int key) const {
        gqa_stage_v_transposed_quarter_sw<2>(pages, scales, kv, d0, task % PAGE, 0, task / PAGE, 1, key);
    }
};
struct ShippedV1 {
    __device__ void operator()(const void* pages, const __half* scales, std::uint16_t* kv, int d0, int task, int key) const {
        gqa_stage_v_transposed_quarter<2>(pages, scales, kv, d0, task % PAGE, 0, task / PAGE, 1, key, kKeyTile);
    }
};

__device__ __forceinline__ void record(unsigned long long bad, int task, unsigned long long* bad_total, unsigned* first_bad) {
    for (int off = 16; off > 0; off >>= 1) { bad += __shfl_down(bad, off); }
    if ((threadIdx.x & 31) == 0 && bad != 0) { atomicAdd(bad_total, bad); }
    (void)task; (void)first_bad;
}

template <class K>
__global__ void check_key(K stager, const std::uint8_t* codes, const __half* scales, std::uint16_t* out, int d0, int rep,
                          unsigned long long* bad_total, unsigned* first_bad) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint16_t* dst = out + static_cast<std::size_t>(task) * 64;
    stager(static_cast<const void*>(codes), scales, dst, d0, task);
    const float scale = __half2float(scales[static_cast<std::size_t>(task) * kQuantGroups + d0 / 64]);
    unsigned long long bad = 0;
    for (int e = 0; e < 64; ++e) {
        if (dst[e] != ref_bf16(nib_of(e, rep), scale)) {
            ++bad;
            atomicMin(first_bad, static_cast<unsigned>(task));
        }
    }
    record(bad, task, bad_total, first_bad);
}

template <class V, bool kSwizzled>
__global__ void check_v(V stager, const std::uint8_t* codes, const __half* scales, std::uint16_t* vbuf, int d0, int rep,
                        unsigned long long* bad_total, unsigned* first_bad) {
    const int task = blockIdx.x * 64 + threadIdx.x;
    const int key = threadIdx.x;
    std::uint16_t* kv = vbuf + static_cast<std::size_t>(blockIdx.x) * (HD * kKeyTile);
    stager(static_cast<const void*>(codes), scales, kv, d0, task, key);
    __syncthreads();
    const float scale = __half2float(scales[static_cast<std::size_t>(task) * kQuantGroups + d0 / 64]);
    unsigned long long bad = 0;
    for (int e = 0; e < 64; ++e) {
        const int d = d0 + e;
        const std::uint16_t got = kSwizzled ? kv[gqa_vt_idx(d, key)] : kv[d * kKeyTile + key];
        if (got != ref_bf16(nib_of(e, rep), scale)) {
            ++bad;
            atomicMin(first_bad, static_cast<unsigned>(task));
        }
    }
    record(bad, task, bad_total, first_bad);
}

struct Bufs {
    std::uint8_t* codes = nullptr;
    std::uint16_t* scales = nullptr;
    std::uint16_t* out = nullptr;
    unsigned long long* bad = nullptr;
    unsigned* first = nullptr;
};

Bufs make_bufs(std::size_t out_u16) {
    Bufs b;
    CELL_HIP(hipMalloc(&b.codes, static_cast<std::size_t>(kTasks) * kRowBytes));
    CELL_HIP(hipMalloc(&b.scales, static_cast<std::size_t>(kTasks) * kQuantGroups * 2));
    CELL_HIP(hipMalloc(&b.out, out_u16 * 2));
    CELL_HIP(hipMalloc(&b.bad, sizeof(unsigned long long)));
    CELL_HIP(hipMalloc(&b.first, sizeof(unsigned)));
    return b;
}
void free_bufs(Bufs& b) { dfree(b.codes); dfree(b.scales); dfree(b.out); dfree(b.bad); dfree(b.first); }

template <class LaunchFn>
unsigned long long sweep(Bufs& b, LaunchFn launch, unsigned* first_out) {
    CELL_HIP(hipMemset(b.bad, 0, sizeof(unsigned long long)));
    const unsigned ff = 0xffffffffu;
    CELL_HIP(hipMemcpy(b.first, &ff, sizeof(ff), hipMemcpyHostToDevice));
    for (int d0 = 0; d0 < HD; d0 += 64) {
        for (int rep = 0; rep < 16; ++rep) {
            hipLaunchKernelGGL(fill_kernel, dim3(kTasks / 256), dim3(256), 0, 0, b.codes, b.scales, d0, rep);
            CELL_HIP(hipGetLastError());
            launch(d0, rep);
            CELL_HIP(hipGetLastError());
            CELL_HIP(hipDeviceSynchronize());
        }
    }
    unsigned long long bad = 0;
    CELL_HIP(hipMemcpy(&bad, b.bad, sizeof(bad), hipMemcpyDeviceToHost));
    CELL_HIP(hipMemcpy(first_out, b.first, sizeof(unsigned), hipMemcpyDeviceToHost));
    return bad;
}

template <class K>
unsigned long long sweep_key(Bufs& b, K stager, unsigned* first) {
    return sweep(b, [&](int d0, int rep) {
        hipLaunchKernelGGL(check_key<K>, dim3(kTasks / 256), dim3(256), 0, 0, stager, b.codes,
                           reinterpret_cast<const __half*>(b.scales), b.out, d0, rep, b.bad, b.first);
    }, first);
}
template <class V, bool kSw>
unsigned long long sweep_v(Bufs& b, V stager, unsigned* first) {
    return sweep(b, [&](int d0, int rep) {
        hipLaunchKernelGGL((check_v<V, kSw>), dim3(kTasks / 64), dim3(64), 0, 0, stager, b.codes,
                           reinterpret_cast<const __half*>(b.scales), b.out, d0, rep, b.bad, b.first);
    }, first);
}

}

int main() {
    std::printf("K11 I4 KV stagers: all 65536 fp16 scale patterns x 16 codes x 4 quarters x both nibble slots\n");
    std::printf("  non-finite scale patterns (Inf/NaN, generic path): 2048 of 65536\n");
    unsigned first = 0;
    {
        Bufs b = make_bufs(static_cast<std::size_t>(kTasks) * 64);
        const unsigned long long bad = sweep_key(b, ShippedKey{}, &first);
        std::printf("  gqa_stage_key_quarter<2>              : %llu disagreements", bad);
        if (bad) { std::printf(" (first scale pattern 0x%04x)", first); }
        std::printf("\n");
        check(bad == 0, "shipped K stager == frozen pre-K10 reference for every (scale16, code)");
        free_bufs(b);
    }
    {
        Bufs b = make_bufs(static_cast<std::size_t>(kTasks / 64) * HD * kKeyTile);
        const unsigned long long bad = sweep_v<ShippedVSw, true>(b, ShippedVSw{}, &first);
        std::printf("  gqa_stage_v_transposed_quarter_sw<2>  : %llu disagreements", bad);
        if (bad) { std::printf(" (first scale pattern 0x%04x)", first); }
        std::printf("\n");
        check(bad == 0, "shipped V stager (served swizzled layout) == frozen reference for every (scale16, code)");
        const unsigned long long bad1 = sweep_v<ShippedV1, false>(b, ShippedV1{}, &first);
        std::printf("  gqa_stage_v_transposed_quarter<2>     : %llu disagreements", bad1);
        if (bad1) { std::printf(" (first scale pattern 0x%04x)", first); }
        std::printf("\n");
        check(bad1 == 0, "shipped V stager (legacy v1 layout) == frozen reference for every (scale16, code)");
        free_bufs(b);
    }
    std::printf("witnesses (the same harness must catch each wrong stager):\n");
    {
        Bufs b = make_bufs(static_cast<std::size_t>(kTasks) * 64);
        const unsigned long long ma = sweep_key(b, MutantKey<0>{}, &first);
        std::printf("  MA guard removed (fast path on NaN/Inf scales) : %llu disagreements (first scale 0x%04x)\n", ma, first);
        check(ma > 0, "MA caught: the fast path applied to a non-finite scale is rejected");
        const unsigned long long mb = sweep_key(b, MutantKey<1>{}, &first);
        std::printf("  MB tie bit dropped                             : %llu disagreements\n", mb);
        check(mb > 0, "MB caught: dropping the round-to-even tie bit is rejected");
        const unsigned long long mc = sweep_key(b, MutantKey<2>{}, &first);
        std::printf("  MC pair halves swapped                         : %llu disagreements\n", mc);
        check(mc > 0, "MC caught: swapped lo/hi element order is rejected");
        const unsigned long long md = sweep_key(b, MutantKey<3>{}, &first);
        std::printf("  MD code not sign-extended                      : %llu disagreements\n", md);
        check(md > 0, "MD caught: a non-sign-extended code is rejected");
        free_bufs(b);
    }
    return finish();
}
