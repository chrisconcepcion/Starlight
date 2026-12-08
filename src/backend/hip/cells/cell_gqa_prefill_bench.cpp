#ifndef K14_BENCH_PROD
#define STARLIGHT_GQA_WMMA_ABLATE 1
#endif
#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>

using namespace cell;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

namespace {
constexpr int kLayers = 16;
const char* kPhase[] = {"served (no ablation)", "no K stage",     "no QK^T WMMA",     "no softmax",
                        "no V stage",           "no PV WMMA",     "no Q global loads"};

struct Layer {
    std::uint8_t *kq = nullptr, *vq = nullptr;
    __half *ks = nullptr, *vs = nullptr;
};

using PrefillKernel = void (*)(const std::uint16_t*, const std::int32_t*, const std::int32_t*, const std::int32_t*, int,
                               const void*, const void*, const __half*, const __half*, int, int, float, std::uint16_t*, int,
                               int, int, int, float*, float*);
struct Variant {
    const char* name;
    PrefillKernel fn;
};
const std::vector<Variant> variants = {
    {"legacy", gqa_prefill_grouped_wmma_kernel<2>},
    {"v2", gqa_prefill_grouped_wmma_kernel_v2<2, false>},
    {"v2+swz", gqa_prefill_grouped_wmma_kernel_v2<2, true>},
    {"v2+swz+hm", gqa_prefill_grouped_wmma_kernel_v2<2, true, true>},
    {"v2+swz+dpp", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true>},
    {"v2+swz+hm+dpp", gqa_prefill_grouped_wmma_kernel_v2<2, true, true, true>},
    {"v2+swz+hm+dpp+qbf", gqa_prefill_grouped_wmma_kernel_v2<2, true, true, true, true>},
    {"v2+swz+dpp+qbf", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, true>},
    {"swz+dpp+p264", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, false, true>},
    {"swz+dpp+remap", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, false, false, true>},
    {"swz+dpp+p264+remap", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, false, true, true>},
    {"swz+dpp+qbf+p264+remap", gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true, true, true, true>},
    {"v3 (served)", gqa_prefill_grouped_wmma_kernel_v3<>},
    {"v3 + Q at block top", gqa_prefill_grouped_wmma_kernel_v3<true>},
    {"v3 + balanced QK", gqa_prefill_grouped_wmma_kernel_v3<false, 1>},
    {"v3 + hack LDS 42.7KB", gqa_prefill_grouped_wmma_kernel_v3<false, 0, true>},
};
}

int main(int argc, char** argv) {
    std::vector<int> windows;
    for (int i = 1; i < argc; ++i) { windows.push_back(std::atoi(argv[i])); }
    if (windows.empty()) { windows = {10240, 40960}; }
    const int width = std::getenv("WIDTH") ? std::atoi(std::getenv("WIDTH")) : 1024;
    const int n_split = std::getenv("SPLITS") ? std::atoi(std::getenv("SPLITS")) : 4;
    std::vector<int> kv_sel;
    if (const char* e = std::getenv("KV")) {
        std::stringstream ss(e);
        std::string tok;
        while (std::getline(ss, tok, ',')) { kv_sel.push_back(std::atoi(tok.c_str())); }
    }
    const int reps_env = std::getenv("REPS") ? std::atoi(std::getenv("REPS")) : 0;
    const std::size_t lds_pad = std::getenv("PAD") ? static_cast<std::size_t>(std::atoi(std::getenv("PAD"))) : 0;
#ifdef K14_BENCH_PROD
    const int max_abl = 0;
#else
    const int max_abl = std::getenv("MAXABL") ? std::atoi(std::getenv("MAXABL")) : 6;
#endif

    for (int window : windows) {
        const int logical_pages = (window + PAGE - 1) / PAGE;
        const int phys_pages = logical_pages + 3;
        const std::size_t plane = std::size_t(phys_pages) * PAGE * HD * kKvHeads;
        const std::size_t sc_n = std::size_t(phys_pages) * PAGE * kQuantGroups * kKvHeads;

        Rng r(0x14a0e5ull + window);
        std::vector<std::uint16_t> q(std::size_t(width) * kQHeads * HD);
        for (auto& v : q) { v = f32_to_bf16(r.pm1()); }
        std::vector<std::uint8_t> codes(plane / 2);
        std::vector<__half> sc(sc_n);
        std::vector<std::int32_t> bt(logical_pages), tr(1, 0), pos(width);
        for (int i = 0; i < logical_pages; ++i) { bt[i] = (i * 7 + 3) % phys_pages; }
        for (int t = 0; t < width; ++t) { pos[t] = window - width + t; }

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
        std::uint16_t* d_out = nullptr;
        float *d_acc = nullptr, *d_ml = nullptr;
        CELL_HIP(hipMalloc(&d_out, std::size_t(width) * kQHeads * HD * 2));
        if (n_split > 1) {
            CELL_HIP(hipMalloc(&d_acc, std::size_t(n_split) * width * kQHeads * HD * 4));
            CELL_HIP(hipMalloc(&d_ml, std::size_t(n_split) * width * kQHeads * 2 * 4));
        }

        double visited = 0.0;
        for (int t0 = 0; t0 < width; t0 += 16) {
            const int last = std::min(t0 + 15, width - 1);
            visited += double(((pos[last] + 64) / 64) * 64) * (last - t0 + 1);
        }
        const double flops = 4.0 * kQHeads * HD * visited;

        const dim3 grid(static_cast<unsigned>((width + 15) / 16), 4u, static_cast<unsigned>(n_split));
        std::printf("window=%d width=%d n_split=%d  CTAs=%d  visited-key work=%.2f TFLOP/call\n", window, width, n_split,
                    int(grid.x * grid.y * grid.z), flops / 1e12);
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0));
        CELL_HIP(hipEventCreate(&e1));
        for (std::size_t vi = 0; vi < variants.size(); ++vi) {
            const int kv = static_cast<int>(vi) + 1;
            if (!kv_sel.empty() && std::find(kv_sel.begin(), kv_sel.end(), kv) == kv_sel.end()) { continue; }
            for (int abl = 0; abl <= max_abl; ++abl) {
#ifndef K14_BENCH_PROD
                CELL_HIP(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_prefill_ablate), &abl, sizeof(int)));
#endif
                const PrefillKernel kern = variants[vi].fn;
                auto run = [&](int li) {
                    const Layer& L = layers[li];
                    hipLaunchKernelGGL(kern, grid, dim3(256), lds_pad, 0, d_q, d_pos, d_tr, d_bt, logical_pages,
                                       static_cast<const void*>(L.kq), static_cast<const void*>(L.vq), L.ks, L.vs, 24, 4,
                                       0.0625f, d_out, width, 0, width, n_split, d_acc, d_ml);
                };
                const int reps = reps_env > 0 ? reps_env : (window > 20000 ? 32 : 96);
                for (int i = 0; i < (window > 20000 ? 8 : 24); ++i) { run(i % kLayers); }
                CELL_HIP(hipDeviceSynchronize());
                CELL_HIP(hipEventRecord(e0));
                for (int i = 0; i < reps; ++i) { run(i % kLayers); }
                CELL_HIP(hipEventRecord(e1));
                CELL_HIP(hipEventSynchronize(e1));
                float ms = 0;
                CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                CELL_HIP(hipGetLastError());
                const double us = ms * 1e3 / reps;
                std::printf("  [%d] %-20s abl=%d  %-22s %10.1f us/call   %6.1f TFLOP/s\n", kv, variants[vi].name, abl,
                            kPhase[abl], us, flops / (us * 1e-6) / 1e12);
                std::fflush(stdout);
            }
        }
        for (auto& L : layers) { dfree(L.kq); dfree(L.vq); dfree(L.ks); dfree(L.vs); }
        dfree(d_q); dfree(d_bt); dfree(d_tr); dfree(d_pos); dfree(d_out); dfree(d_acc); dfree(d_ml);
    }
    return 0;
}
