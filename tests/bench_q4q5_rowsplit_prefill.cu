#include "starlight/ops/linear.h"
#include "ops/linear/q4/q4_dispatch.h"
using starlight::ops::detail::q4_dispatch;
#include "ops/linear/q5/q5_dispatch.h"
using starlight::ops::detail::q5_dispatch;

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

namespace {

using starlight::DType;
using starlight::ops::LinearPolicy;
using starlight::QType;
using starlight::QuantLayout;
using starlight::Tensor;
using starlight::Weight;

constexpr std::uint64_t kKAlignment      = 128;
constexpr std::uint64_t kTensorAlignment = 256;

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

struct RowSplit {
    std::uint64_t low_plane = 0, high_plane = 0, high_off = 0, scale_off = 0, encoded = 0;
};

RowSplit geometry(QType qtype, std::uint64_t rows, std::uint64_t cols) {
    RowSplit g;
    const std::uint64_t groups_per_row = align_up(cols, kKAlignment) / 64;
    const std::uint64_t groups         = rows * groups_per_row;
    g.low_plane  = groups * 32;
    g.high_plane = (qtype == QType::Q5G64_F16S) ? groups * 8 : 0;
    g.high_off   = align_up(g.low_plane, kTensorAlignment);
    g.scale_off  = align_up(g.high_plane, kTensorAlignment) + g.high_off;
    g.encoded    = g.scale_off + groups * 2;
    return g;
}

}

int main() {
    const struct {
        const char* name;
        bool        is_q5;
        std::uint32_t n, k;
    } shapes[] = {
        {"mlp/fc1 5120->17408 (q4)", false, 17408, 5120},
        {"mlp/fc2 17408->5120 (q5)", true, 5120, 17408},
        {"attn/qkv 5120->4096 (q4)", false, 4096, 5120},
    };
    const int Ms[] = {256, 512, 1024, 2048, 4096};

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    for (const auto& s : shapes) {
        const QType qt   = s.is_q5 ? QType::Q5G64_F16S : QType::Q4G64_F16S;
        const RowSplit g = geometry(qt, s.n, s.k);
        std::uint8_t* payload = nullptr;
        if (cudaMalloc(&payload, g.encoded) != cudaSuccess || payload == nullptr) {
            std::printf("cudaMalloc(payload) failed\n");
            return 1;
        }
        cudaMemset(payload, 0, g.encoded);

        Weight w{};
        w.payload      = payload;
        w.payload_bytes = g.encoded;
        w.high_plane_bytes = g.high_plane;
        w.qtype  = qt;
        w.group_size = 64;
        w.shape[0] = static_cast<std::int32_t>(s.n);
        w.shape[1] = static_cast<std::int32_t>(s.k);
        w.padded_shape[0] = w.shape[0];
        w.padded_shape[1] = w.shape[1];
        w.ndim   = 2;
        w.qdata  = payload;
        w.qhigh  = (s.is_q5) ? payload + g.high_off : nullptr;
        w.scales = payload + g.scale_off;
        w.n      = static_cast<std::int32_t>(s.n);
        w.k      = static_cast<std::int32_t>(s.k);
        w.group  = 64;
        w.layout = QuantLayout::RowSplit;
        w.scale_dtype = DType::FP16;

        std::printf("== %s payload=%.1f MB\n", s.name, g.encoded / 1048576.0);
        for (int M : Ms) {
            void *x = nullptr, *out = nullptr;
            const std::uint64_t xb = std::uint64_t(s.k) * M * 2;
            const std::uint64_t ob = std::uint64_t(s.n) * M * 2;
            if (cudaMalloc(&x, xb) != cudaSuccess || cudaMalloc(&out, ob) != cudaSuccess) {
                std::printf("cudaMalloc(x/out) failed\n");
                return 1;
            }
            cudaMemset(x, 0x3C, xb);

            Tensor xt(x, DType::BF16, {static_cast<std::int32_t>(s.k), M});
            Tensor ot(out, DType::BF16, {static_cast<std::int32_t>(s.n), M});

            (s.is_q5 ? q5_dispatch : q4_dispatch)(xt, w, ot, LinearPolicy::A16Only, 0);

            const int reps = 10;
            cudaEventRecord(ev0);
            for (int r = 0; r < reps; ++r) {
                if (s.is_q5) {
                    q5_dispatch(xt, w, ot, LinearPolicy::A16Only, 0);
                } else {
                    q4_dispatch(xt, w, ot, LinearPolicy::A16Only, 0);
                }
            }
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            ms /= reps;
            const double tflops = 2.0 * M * s.n * s.k / (double)ms / 1e9;
            std::printf("  M=%5d  %8.3f ms  %7.1f TFLOPS\n", M, ms, tflops);

            cudaFree(x);
            cudaFree(out);
        }
        cudaFree(payload);
    }
    std::puts("BENCH DONE");
    return 0;
}
