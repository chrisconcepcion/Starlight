#include "backend/hip/gated_delta_net_recurrent.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace cell;
namespace gdn = starlight::ops::detail::gated_delta_net;

template <typename Kernel>
double median_us(Kernel kernel, int chunks, std::size_t extra_lds, const std::uint16_t* k, const std::uint16_t* v, const float* g, const float* beta, float* gcum,
                 std::uint16_t* W, std::uint16_t* U) {
    std::vector<double> t;
    hipEvent_t a, b;
    CELL_HIP(hipEventCreate(&a));
    CELL_HIP(hipEventCreate(&b));
    for (int rep = 0; rep < 31; ++rep) {
        CELL_HIP(hipEventRecord(a));
        for (int i = 0; i < 4; ++i) {
            hipLaunchKernelGGL(kernel, dim3(chunks, gdn::V_HEADS), dim3(256), extra_lds, 0, k, v, g, beta, gcum, W, U, chunks);
        }
        CELL_HIP(hipEventRecord(b));
        CELL_HIP(hipEventSynchronize(b));
        float ms = 0;
        CELL_HIP(hipEventElapsedTime(&ms, a, b));
        t.push_back(ms * 1000.0 / 4.0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main() {
    const int chunks = 16;
    const std::size_t tokens = chunks * gdn::CHUNK;
    Rng r(5);
    std::vector<std::uint16_t> kh(tokens * gdn::QK_HEADS * gdn::D), vh(tokens * gdn::V_HEADS * gdn::D);
    std::vector<float> gh(tokens * gdn::V_HEADS), bh(tokens * gdn::V_HEADS);
    for (auto& x : kh) { x = f32_to_bf16(r.pm1() * 0.1f); }
    for (auto& x : vh) { x = f32_to_bf16(r.pm1()); }
    for (auto& x : gh) { x = -(0.001f + r.uni() * 3.0f); }
    for (auto& x : bh) { x = 0.05f + 0.9f * r.uni(); }
    auto* k = dev_upload(kh);
    auto* v = dev_upload(vh);
    auto* g = dev_upload(gh);
    auto* beta = dev_upload(bh);
    float* gcum = nullptr;
    std::uint16_t *W = nullptr, *U = nullptr;
    CELL_HIP(hipMalloc(&gcum, tokens * gdn::V_HEADS * 4));
    CELL_HIP(hipMalloc(&W, tokens * gdn::V_HEADS * gdn::D * 2));
    CELL_HIP(hipMalloc(&U, tokens * gdn::V_HEADS * gdn::D * 2));
    std::printf("prepare kernel at 16 chunks (1,024 tokens, K29 layout): median us over 5 rotating passes of 31 x 4 launches, extra dynamic LDS on every CTA\n");
    std::printf("static LDS: v3 50,176 B, v4 25,744 B (a 64 KB cap per CTA; '-' = does not fit)\n");
    for (int i = 0; i < 6; ++i) {
        (void)median_us(gdn::gdn_chunk_prepare_kernel_v3<0, true>, chunks, 0, k, v, g, beta, gcum, W, U);
        (void)median_us(gdn::gdn_chunk_prepare_kernel_v4<0, true>, chunks, 0, k, v, g, beta, gcum, W, U);
    }
    const std::size_t pads[] = {0, 4096, 8192, 12288, 16384, 20480, 24576, 30000};
    constexpr int kPads = 8;
    std::vector<double> t3[kPads], t4[kPads];
    for (int pass = 0; pass < 5; ++pass) {
        for (int ii = 0; ii < kPads; ++ii) {
            const int i = (ii + pass * 3) % kPads;
            if (50176 + pads[i] <= 65536) { t3[i].push_back(median_us(gdn::gdn_chunk_prepare_kernel_v3<0, true>, chunks, pads[i], k, v, g, beta, gcum, W, U)); }
            if (25744 + pads[i] <= 65536) { t4[i].push_back(median_us(gdn::gdn_chunk_prepare_kernel_v4<0, true>, chunks, pads[i], k, v, g, beta, gcum, W, U)); }
        }
    }
    auto med = [](std::vector<double> x) { if (x.empty()) { return -1.0; } std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
    std::printf("%12s | %8s %8s | %s\n", "extra LDS", "v3 us", "v4 us", "CTA footprint v3 / v4 (co-resident CTAs per WGP by LDS: <=32768 B 4, <=43690 B 3, else 2)");
    for (int i = 0; i < kPads; ++i) {
        std::printf("%12zu | %8.1f %8.1f | %zu / %zu B\n", pads[i], med(t3[i]), med(t4[i]), 50176 + pads[i], 25744 + pads[i]);
    }
    return 0;
}
