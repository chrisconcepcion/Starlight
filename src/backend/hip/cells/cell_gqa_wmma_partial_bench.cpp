#define STARLIGHT_GQA_WMMA_ABLATE 1
#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdlib>
#include <random>

using namespace cell;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

namespace {
constexpr int kLayers = 16;
const char* kPhase[] = {"served (no ablation)", "no K stage", "no QK^T WMMA", "no softmax", "no V stage", "no PV WMMA"};

struct Layer {
    std::uint8_t *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
};
}

int main(int argc, char** argv) {
    std::vector<int> windows;
    for (int i = 1; i < argc; ++i) { windows.push_back(std::atoi(argv[i])); }
    if (windows.empty()) { windows = {10000, 40000}; }
    const int tokens = std::getenv("TOK") ? std::atoi(std::getenv("TOK")) : 4;
    const int reps = 160;

    for (int window : windows) {
        const int logical_pages = (window + PAGE - 1) / PAGE;
        const int phys_pages = logical_pages + 3;
        const int splits = std::min(64, std::max(4, (window + 63) / 64));
        const std::size_t plane = std::size_t(phys_pages) * PAGE * HD * kKvHeads;
        const std::size_t sc_n = std::size_t(phys_pages) * PAGE * kQuantGroups * kKvHeads;

        Rng r(0x9a0e5ull + window);
        std::vector<std::uint16_t> q(std::size_t(HD) * kQHeads * tokens);
        for (auto& v : q) { v = f32_to_bf16(r.pm1()); }
        std::vector<std::uint8_t> codes(plane / 2);
        std::vector<__half> sc(sc_n);
        std::vector<std::int32_t> bt(logical_pages), tr(1, 0), pos(tokens);
        for (int i = 0; i < logical_pages; ++i) { bt[i] = (i * 7 + 3) % phys_pages; }
        for (int t = 0; t < tokens; ++t) { pos[t] = window - tokens + t; }

        std::vector<Layer> layers(kLayers);
        for (auto& L : layers) {
            for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
            L.kq = dev_upload(codes);
            for (auto& v : codes) { v = static_cast<std::uint8_t>(r.next() & 0xff); }
            L.vq = dev_upload(codes);
            for (auto& h : sc) { h = __float2half(0.004f + 0.002f * r.uni()); }
            L.ks = dev_upload(sc);
            for (auto& h : sc) { h = __float2half(0.004f + 0.002f * r.uni()); }
            L.vs = dev_upload(sc);
        }
        auto* d_q = dev_upload(q);
        auto* d_bt = dev_upload(bt);
        auto* d_tr = dev_upload(tr);
        auto* d_pos = dev_upload(pos);
        std::uint16_t* d_acc = nullptr;
        float *d_m = nullptr, *d_l = nullptr;
        CELL_HIP(hipMalloc(&d_acc, std::size_t(HD) * kQHeads * tokens * splits * 2));
        CELL_HIP(hipMalloc(&d_m, std::size_t(kQHeads) * tokens * splits * 4));
        CELL_HIP(hipMalloc(&d_l, std::size_t(kQHeads) * tokens * splits * 4));
        const int zero = 0;
        CELL_HIP(hipMemcpyToSymbol(HIP_SYMBOL(gqa_wmma_qkonly), &zero, sizeof(int)));

        const dim3 grid(kKvHeads, splits, 1);
        const double kv_mb = double(window) * kKvHeads * HD * 2 * 0.5 / 1e6;
        std::printf("window=%d tokens=%d splits=%d  CTAs=%d  KV codes/layer=%.1f MB (floor @629GB/s = %.0f us)\n", window,
                    tokens, splits, 4 * splits, kv_mb, kv_mb * 1.125 / 629.0 * 1e3);
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0));
        CELL_HIP(hipEventCreate(&e1));
        for (int abl = 0; abl <= 5; ++abl) {
            CELL_HIP(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_ablate), &abl, sizeof(int)));
            auto kern = std::getenv("V1") ? gqa_small_t_partial_wmma_kernel<2> : gqa_small_t_partial_wmma_kernel_v2<2>;
            auto run = [&](int li) {
                const Layer& L = layers[li];
                hipLaunchKernelGGL(kern, grid, dim3(256), 0, 0, d_q, d_pos, d_tr, d_bt,
                                   logical_pages, L.kq, L.vq, L.ks, L.vs, 0.0625f, tokens, tokens, 0, window, splits,
                                   static_cast<const std::int32_t*>(nullptr), d_acc, d_m, d_l, 0, tokens);
            };
            for (int i = 0; i < 300; ++i) { run(i % kLayers); }
            CELL_HIP(hipDeviceSynchronize());
            CELL_HIP(hipEventRecord(e0));
            for (int i = 0; i < reps; ++i) { run(i % kLayers); }
            CELL_HIP(hipEventRecord(e1));
            CELL_HIP(hipEventSynchronize(e1));
            float ms = 0;
            CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
            std::printf("  abl=%d  %-22s %8.1f us/call\n", abl, kPhase[abl], ms * 1e3 / reps);
        }
        for (auto& L : layers) { dfree(L.kq); dfree(L.vq); dfree(L.ks); dfree(L.vs); }
        dfree(d_q); dfree(d_bt); dfree(d_tr); dfree(d_pos); dfree(d_acc); dfree(d_m); dfree(d_l);
    }
    return 0;
}
