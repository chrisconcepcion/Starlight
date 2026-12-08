#include "ops/common/mma.cuh"

using starlight::ops::mma_fp8_e4m3;

#include <cstdio>
#include <cstdint>
#include <vector>

namespace {

constexpr double E4M3_UNIT = 0.125;

std::uint8_t e4m3_exact(int odd, int exp) {
    return static_cast<std::uint8_t>(((exp + 7) << 3) | odd);
}
double e4m3_decode_host(std::uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    return std::ldexp(double(8 + m), e - 10);
}

std::uint8_t a_fill(int m, int k) { return e4m3_exact(m & 7, (k >> 3)); }
std::uint8_t b_fill(int k, int n) { return e4m3_exact((k + n) & 7, ((k & 7) >> 2) + (n & 1)); }

struct Dump {
    unsigned a0[32], a1[32], a2[32], a3[32];
    unsigned b0[32], b1[32];
    float c0[32], c1[32], c2[32], c3[32];
};

__global__ void fence_elder_compose(const std::uint8_t* pa, const std::uint8_t* pb, Dump* out) {
    __shared__ std::uint8_t sa[16 * 32];
    __shared__ std::uint8_t sb[16 * 32];
    for (int i = threadIdx.x; i < 16 * 32; i += 32) { sa[i] = pa[i]; sb[i] = pb[i]; }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int a_matrix   = lane >> 3;
    const int a_row_off  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_col_byte = (a_matrix >> 1) * 16;
    const int b_row_off  = lane & 7;
    const int b_col_byte = ((lane >> 3) & 1) * 16;
    unsigned af0, af1, af2, af3, bf0, bf1;
    {
        const unsigned addr_a = static_cast<unsigned>(
            __cvta_generic_to_shared(&sa[a_row_off * 32 + a_col_byte]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af0), "=r"(af1), "=r"(af2), "=r"(af3) : "r"(addr_a));
        const unsigned addr_b = static_cast<unsigned>(
            __cvta_generic_to_shared(&sb[b_row_off * 32 + b_col_byte]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(bf0), "=r"(bf1) : "r"(addr_b));
    }
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    mma_fp8_e4m3(c0, c1, c2, c3, af0, af1, af2, af3, bf0, bf1);
    out->a0[lane] = af0; out->a1[lane] = af1; out->a2[lane] = af2; out->a3[lane] = af3;
    out->b0[lane] = bf0; out->b1[lane] = bf1;
    out->c0[lane] = c0; out->c1[lane] = c1; out->c2[lane] = c2; out->c3[lane] = c3;
}

int probe(const char* tag, const std::vector<std::uint8_t>& pa,
          const std::vector<std::uint8_t>& pb, Dump* d_dev, std::uint8_t* dpa,
          std::uint8_t* dpb) {
    cudaMemcpy(dpa, pa.data(), pa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dpb, pb.data(), pb.size(), cudaMemcpyHostToDevice);
    fence_elder_compose<<<1, 32>>>(dpa, dpb, d_dev);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("266 FENCE %s: LAUNCH-FAIL %s\n", tag, cudaGetErrorString(err));
        return -1;
    }
    Dump h;
    cudaMemcpy(&h, d_dev, sizeof(Dump), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            double ref = 0.0;
            for (int k = 0; k < 32; ++k) {
                ref += e4m3_decode_host(pa[m * 32 + k]) * e4m3_decode_host(pb[n * 32 + k]);
            }
            const int cl = (m & 7) * 4 + (n >> 1);
            const int ci = (m >> 3) * 2 + (n & 1);
            const float* cs[4] = {h.c0, h.c1, h.c2, h.c3};
            const float hw = cs[ci][cl];
            if (std::fabs(double(hw) - ref) != 0.0) {
                if (bad < 6) std::printf("  MISMATCH m=%2d n=%d ref=%.6f hw=%.6f\n", m, n, ref, double(hw));
                ++bad;
            }
        }
    }
    std::printf("266 FENCE probe %s: %s (%d/128 C entries exact-by-bit)\n", tag,
                bad == 0 ? "COMPOSES: elder math + canonical layout hold at this tile"
                         : "BROKEN: see print — consume-stage may NOT inherit, hi/lo path fires",
                128 - bad);
    return bad;
}

}

int main() {
    std::vector<std::uint8_t> wa(16 * 32), wb(16 * 32), ta(16 * 32), tb(16 * 32);
    for (int m = 0; m < 16; ++m)
        for (int k = 0; k < 32; ++k) { wa[m * 32 + k] = a_fill(m, k); }
    for (int n = 0; n < 8; ++n)
        for (int k = 0; k < 32; ++k) { wb[n * 32 + k] = b_fill(k, n); }
    for (int m = 0; m < 16; ++m)
        for (int k = 0; k < 32; ++k) { ta[m * 32 + k] = a_fill(m ^ 3, k ^ 5); }
    for (int n = 0; n < 8; ++n)
        for (int k = 0; k < 32; ++k) { tb[n * 32 + k] = b_fill(k ^ 1, n ^ 2); }
    Dump* d;
    std::uint8_t *da, *db;
    cudaMalloc(&d, sizeof(Dump));
    cudaMalloc(&da, 16 * 32);
    cudaMalloc(&db, 16 * 32);
    int bad0 = probe("A=w-rows/B=t-cols", wa, wb, d, da, db);
    int bad1 = probe("A=t-mixed/B=w-mixed", ta, tb, d, da, db);
    const int rc = (bad0 == 0 && bad1 == 0) ? 0 : 1;
    std::printf("266 FENCE VERDICT: %s — %s\n",
                rc == 0 ? "e4m3 FRAGMENT PATH GREEN" : "e4m3 FRAGMENT PATH RED",
                rc == 0 ? "16:00 checkpoint: consume-stage proceeds on the elder composition"
                        : "drop-rule: hi/lo-dp4a measures at T=6, print routes the investigation");
    cudaFree(d); cudaFree(da); cudaFree(db);
    return rc;
}
