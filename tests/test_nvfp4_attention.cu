#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"
#include "ops/kernel/gqa_decode_slice7_nvfp4.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "starlight/targets/qwen3_6/decoder_state.h"
#include "ops/kernel/nvfp4_kv_codec_ref.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::targets::qwen3_6;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr int kD            = 256;
constexpr int kQHeads       = 12;
constexpr int kKVHeads      = 2;
constexpr int kGroupSize    = kQHeads / kKVHeads;
constexpr int kHistory      = 64;
constexpr int kPrefillT     = 64;
constexpr int kTokens       = kHistory + kPrefillT;
constexpr int kPagesTotal   = 8;
constexpr float kAttnScale  = 0.0625f;

struct H256Table {
    int v[256][256];
    H256Table() {
        v[0][0] = 1;
        for (int n = 1; n < 256; n <<= 1) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    v[i + n][j]     = v[i][j];
                    v[i][j + n]     = v[i][j];
                    v[i + n][j + n] = -v[i][j];
                }
            }
        }
    }
};
const H256Table kH;

std::size_t plane_row(std::size_t leading, int heads, int page, int head, int page_off) {
    return leading * 64 * (static_cast<std::size_t>(head) + heads * page) +
           leading * page_off;
}

void cpu_dequant_row(const std::vector<std::uint8_t>& codes, const std::vector<std::uint8_t>& scales,
                     std::size_t code_row, std::vector<float>& out) {
    out.resize(kD);
    for (int g = 0; g < 16; ++g) {
        nvfp4::dequantize_k16(codes.data() + code_row + 8 * g, scales[code_row / 8 + g],
                              out.data() + 16 * g);
    }
}

double row_cosine(const std::vector<float>& a, const float* b) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < kD; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(na * nb + 1e-30);
}

struct Runner {
    LayoutBuilder builder;
    DecoderStateLayout layout;
    DeviceBuffer backing;
    std::unique_ptr<PagedKVCache> cache;
    std::unique_ptr<PagedKVAllocation> alloc;

    explicit Runner(std::size_t tokens_capacity)
        : layout(plan_decoder_state(
              builder,
              DecoderStateSpec{.full_attention_layers = 1,
                               .mtp_layers            = 0,
                               .capacity              = static_cast<std::uint32_t>(tokens_capacity),
                               .kv_heads              = kKVHeads,
                               .attention_head_dim    = kD,
                               .kv_dtype              = DType::NVFP4_G16,
                               .kv_quant_group        = 16,
                               .enable_mtp            = false,
                               .kv_table_rows         = 1,
                               .text_physical_page_groups = kPagesTotal,
                               .linear_attention = {.layers         = 1,
                                                    .conv_channels  = 64,
                                                    .conv_width     = 3,
                                                    .value_heads    = 2,
                                                    .value_head_dim = 64,
                                                    .key_head_dim   = 64,
                                                    .slot_count     = 2,
                                                    .conv_dtype     = DType::BF16,
                                                    .recurrent_dtype = DType::FP32}})),
          backing(builder.finish(256)),
          cache(std::make_unique<PagedKVCache>(DeviceSpan{backing.p, backing.bytes},
                                               layout.text_kv)) {
        alloc = std::make_unique<PagedKVAllocation>(cache->pool().reserve(2));
        alloc->materialize_pages(2);
        alloc->bind_row(0);
        alloc->publish_mapping();
    }
};

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device — skip\n");
        return 77;
    }

    Runner runner(kTokens);
    PagedKVCache& cache = *runner.cache;
    PagedKVAllocation& alloc = *runner.alloc;

    std::mt19937 rng(20260906u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<__nv_bfloat16> k_host(static_cast<std::size_t>(kTokens) * kKVHeads * kD);
    std::vector<__nv_bfloat16> v_host(static_cast<std::size_t>(kTokens) * kKVHeads * kD);
    for (std::size_t i = 0; i < k_host.size(); ++i) {
        k_host[i] = __float2bfloat16(dist(rng));
        v_host[i] = __float2bfloat16(dist(rng));
    }

    {
        const int hist = kHistory;
        std::vector<__nv_bfloat16> kh(k_host.begin(), k_host.begin() + hist * kKVHeads * kD);
        std::vector<__nv_bfloat16> vh(v_host.begin(), v_host.begin() + hist * kKVHeads * kD);
        DeviceBuffer dk(kh.size() * 2), dv(vh.size() * 2), dpos(sizeof(std::int32_t));
        dk.copy_from_host(kh.data(), kh.size() * 2);
        dv.copy_from_host(vh.data(), vh.size() * 2);
        const std::int32_t pos0 = 0;
        dpos.copy_from_host(&pos0, sizeof(pos0));
        PagedKVCacheView view = cache.execution_view(alloc);
        const PagedKVLayerView layer = view.layer_view(0);
        Tensor tk(dk.p, DType::BF16, {kD, kKVHeads, hist, 1});
        Tensor tv(dv.p, DType::BF16, {kD, kKVHeads, hist, 1});
        Tensor tp(dpos.p, DType::I32, {hist, 1, 1, 1});
        detail::gqa_kv_append_launch(tk, tv, tp, layer, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "history append ran");
    }

    {
        const int t = kHistory;
        std::vector<__nv_bfloat16> q1(kD * kQHeads);
        for (auto& v : q1) v = __float2bfloat16(dist(rng));
        DeviceBuffer dq(q1.size() * 2), dk(kD * kKVHeads * 2), dv(kD * kKVHeads * 2),
            dpos(sizeof(std::int32_t)), dout(q1.size() * 2), drow(sizeof(std::int32_t));
        dq.copy_from_host(q1.data(), q1.size() * 2);
        dk.copy_from_host(&k_host[static_cast<std::size_t>(t) * kKVHeads * kD],
                          kD * kKVHeads * 2);
        dv.copy_from_host(&v_host[static_cast<std::size_t>(t) * kKVHeads * kD],
                          kD * kKVHeads * 2);
        const std::int32_t pos0 = t;
        dpos.copy_from_host(&pos0, sizeof(pos0));
        const std::int32_t row0 = 0;
        drow.copy_from_host(&row0, sizeof(row0));
        std::vector<std::uint16_t> canary(q1.size(), 0x7fc0);
        dout.copy_from_host(canary.data(), canary.size() * 2);

        Tensor tq(dq.p, DType::BF16, {kD, kQHeads, 1, 1});
        Tensor tk(dk.p, DType::BF16, {kD, kKVHeads, 1, 1});
        Tensor tv(dv.p, DType::BF16, {kD, kKVHeads, 1, 1});
        Tensor tp(dpos.p, DType::I32, {1, 1, 1, 1});
        Tensor trow(drow.p, DType::I32, {1, 1, 1, 1});
        Tensor tout(dout.p, DType::BF16, {kD, kQHeads, 1, 1});
        const GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(t + 1),
                                            static_cast<std::uint32_t>(kTokens)};
        const std::size_t ws_bytes = ops::gqa_attention_workspace_capacity_bytes(
            kQHeads, DType::NVFP4_G16, envelope, 1, 1, 1);
        DeviceBuffer ws(std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena workspace(DeviceSpan{ws.p, ws.bytes});

        ops::gqa_attention(tq, tk, tv, tp, Tensor{}, trow, kAttnScale,
                           cache.batch_layer_view(0), envelope, workspace, tout, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "decode ran");

        const std::size_t code_elems  = 128ULL * 64 * kKVHeads * kPagesTotal;
        const std::size_t scale_elems = 16ULL * 64 * kKVHeads * kPagesTotal;
        std::vector<std::uint8_t> kc(code_elems), vc(code_elems), ks(scale_elems), vs(scale_elems);
        const PagedKVLayerView layer = cache.execution_view(alloc).layer_view(0);
        cudaMemcpy(kc.data(), layer.k_pages.data, code_elems, cudaMemcpyDeviceToHost);
        cudaMemcpy(vc.data(), layer.v_pages.data, code_elems, cudaMemcpyDeviceToHost);
        cudaMemcpy(ks.data(), layer.k_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);
        cudaMemcpy(vs.data(), layer.v_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);

        std::vector<std::vector<float>> krot(kTokens), vraw(kTokens);
        for (int tok = 0; tok <= t; ++tok) {
            const int page = tok >> 6, off = tok & 63;
            for (int h = 0; h < kKVHeads; ++h) {
                std::vector<float> kd, vd;
                cpu_dequant_row(kc, ks, plane_row(128, kKVHeads, page, h, off), kd);
                cpu_dequant_row(vc, vs, plane_row(128, kKVHeads, page, h, off), vd);
                (void)kd;
                (void)vd;
            }
        }

        std::vector<std::uint16_t> out_bits(q1.size());
        cudaMemcpy(out_bits.data(), dout.p, out_bits.size() * 2, cudaMemcpyDeviceToHost);

        int bad = 0;
        for (int qh = 0; qh < kQHeads && bad == 0; ++qh) {
            const int kvh = qh / kGroupSize;
            std::vector<double> qr(kD, 0.0);
            for (int d = 0; d < kD; ++d) {
                double acc = 0;
                for (int c = 0; c < kD; ++c) {
                    acc += double(kH.v[d][c]) * double(__bfloat162float(q1[c + kD * qh]));
                }
                qr[d] = acc / 16.0;
            }
            if (kUseNvfp4Fp4QK) {
                for (int g = 0; g < kD / 16; ++g) {
                    float grp[16];
                    for (int j = 0; j < 16; ++j) {
                        grp[j] = __bfloat162float(
                            __float2bfloat16(static_cast<float>(qr[16 * g + j])));
                    }
                    const auto q4 = nvfp4::quantize_k16(grp);
                    std::uint8_t codes[8];
                    std::memcpy(codes, &q4.codes_lo, 4);
                    std::memcpy(codes + 4, &q4.codes_hi, 4);
                    float back[16];
                    nvfp4::dequantize_k16(codes, q4.scale, back);
                    for (int j = 0; j < 16; ++j) qr[16 * g + j] = back[j];
                }
            }
            std::vector<double> scores(t + 1);
            double maxv = -1e300;
            std::vector<std::vector<float>> kd(t + 1), vd(t + 1);
            for (int key = 0; key <= t; ++key) {
                const int page = key >> 6, off = key & 63;
                cpu_dequant_row(kc, ks, plane_row(128, kKVHeads, page, kvh, off), kd[key]);
                cpu_dequant_row(vc, vs, plane_row(128, kKVHeads, page, kvh, off), vd[key]);
                double s = 0;
                for (int d = 0; d < kD; ++d) s += qr[d] * double(kd[key][d]);
                scores[key] = s * double(kAttnScale);
                maxv = std::max(maxv, scores[key]);
            }
            std::vector<double> w(t + 1);
            double sum = 0;
            for (int key = 0; key <= t; ++key) {
                w[key] = std::exp(scores[key] - maxv);
                sum += w[key];
            }
            for (int d = 0; d < kD; ++d) {
                double o = 0;
                for (int key = 0; key <= t; ++key) o += w[key] * double(vd[key][d]);
                const float got = __bfloat162float(
                    *reinterpret_cast<const __nv_bfloat16*>(&out_bits[d + kD * qh]));
                const double ref = o / sum;
                if (std::fabs(got - ref) > 0.02 + 0.01 * std::fabs(ref)) {
                    if (bad < 4) {
                        std::printf("DBG dec qh=%d d=%d got=%.6f ref=%.6f\n", qh, d, (double)got, ref);
                    }
                    ++bad;
                }
            }
        }
        {
            std::vector<float> k64;
            const int page = t >> 6, off = t & 63;
            cpu_dequant_row(kc, ks, plane_row(128, kKVHeads, page, 0, off), k64);
            float want[256];
            for (int d = 0; d < kD; ++d) {
                double acc = 0;
                for (int c = 0; c < 256; ++c) {
                    acc += double(kH.v[d][c]) *
                           double(__bfloat162float(k_host[c + (std::size_t)kD * kKVHeads * t]));
                }
                want[d] = (float)(acc / 16.0);
            }
            double cosv = 0, na = 0, nb = 0;
            for (int d = 0; d < 256; ++d) {
                cosv += (double)k64[d] * want[d];
                na += (double)k64[d] * k64[d];
                nb += (double)want[d] * want[d];
            }
            std::printf("DBG stored k64 cos vs quantize(H*k64) = %.6f\n",
                        cosv / std::sqrt(na * nb + 1e-30));
        }
        check(bad == 0, "decode output matches CPU reference (dequantized planes)");
        std::printf("decode gate done (bad=%d)\n", bad);

        {
            const std::size_t row64c = plane_row(128, kKVHeads, 1, 0, 0);
            const std::size_t row64s = plane_row(16, kKVHeads, 1, 0, 0);
            cudaMemset(static_cast<std::uint8_t*>(layer.k_pages.data) + row64c, 0, 128);
            cudaMemset(static_cast<std::uint8_t*>(layer.v_pages.data) + row64c, 0, 128);
            cudaMemset(static_cast<std::uint8_t*>(layer.k_scale_pages.data) + row64s, 0, 16);
            cudaMemset(static_cast<std::uint8_t*>(layer.v_scale_pages.data) + row64s, 0, 16);

            float* pm = nullptr;
            float* pl = nullptr;
            __nv_bfloat16* pacc_mem = nullptr;
            cudaMalloc(&pacc_mem, 256 * 12 * 2);
            cudaMalloc(&pm, 12 * 4);
            cudaMalloc(&pl, 12 * 4);

            GqaAppendInput input{static_cast<const __nv_bfloat16*>(dk.p),
                                 static_cast<const __nv_bfloat16*>(dv.p)};
            constexpr int Wc = 2;
            const int smem = kUseNvfp4Fp4QK
                                 ? kNvfp4DecodeFp4SmemBytes<32, 32, Wc, 64>
                                 : kNvfp4UnifiedSmemBytes<32, 32, Wc, 64>;
            cudaFuncSetAttribute(gqa_decode_slice7_nvfp4_kernel<Gqa27TpGeometry, 1, Wc, false,
                                                                 false, GqaAppendInput>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            const PagedKVBatchLayerView bview = cache.batch_layer_view(0);
            const std::int32_t stride = bview.block_tables.ne[0];
            gqa_decode_slice7_nvfp4_kernel<Gqa27TpGeometry, 1, Wc, false, false, GqaAppendInput>
                <<<dim3(kKVHeads, 1, 1), Wc * 32, smem, nullptr>>>(
                    static_cast<const __nv_bfloat16*>(dq.p), input,
                    static_cast<const std::int32_t*>(dpos.p),
                    static_cast<std::uint8_t*>(layer.k_pages.data),
                    static_cast<std::uint8_t*>(layer.v_pages.data),
                    static_cast<std::uint8_t*>(layer.k_scale_pages.data),
                    static_cast<std::uint8_t*>(layer.v_scale_pages.data),
                    static_cast<const std::int32_t*>(bview.block_tables.data), nullptr,
                    static_cast<const std::int32_t*>(drow.p),
                    stride, 1, 1, 0, 65, kAttnScale, pacc_mem, pm, pl);
            cudaDeviceSynchronize();
            float hm = 0;
            cudaMemcpy(&hm, pm, 4, cudaMemcpyDeviceToHost);
            std::vector<std::uint8_t> probe(128);
            cudaMemcpy(probe.data(), static_cast<std::uint8_t*>(layer.k_pages.data) + row64c,
                       128, cudaMemcpyDeviceToHost);
            int nz = 0;
            for (int i = 0; i < 128; ++i) { if (probe[i] != 0) ++nz; }
            std::printf("DBG raw probe: m0=%.4f row64 nonzero=%d/128\n", (double)hm, nz);
            cudaFree(pacc_mem);
            cudaFree(pm);
            cudaFree(pl);
        }
        if (std::getenv("NVFP4_SCAN") != nullptr) {
            int nz = 0;
            for (std::size_t i = 0; i < code_elems; ++i) { if (kc[i] != 0) ++nz; }
            std::printf("DBG nonzero code bytes after decode = %d (history expect %d)\n",
                        nz, (kHistory + 1) * kKVHeads * 128);
        }
    }

    {
        std::vector<__nv_bfloat16> q2(kD * kQHeads * kPrefillT);
        for (auto& v : q2) v = __float2bfloat16(dist(rng));
        DeviceBuffer dq(q2.size() * 2), dout(q2.size() * 2);
        dq.copy_from_host(q2.data(), q2.size() * 2);
        std::vector<std::uint16_t> canary(q2.size(), 0x7fc0);
        dout.copy_from_host(canary.data(), canary.size() * 2);
        std::vector<std::int32_t> pos2(kPrefillT);
        for (int i = 0; i < kPrefillT; ++i) pos2[i] = kHistory + i;
        DeviceBuffer dpos(pos2.size() * sizeof(std::int32_t));
        dpos.copy_from_host(pos2.data(), pos2.size() * 4);

        Tensor tq(dq.p, DType::BF16, {kD, kQHeads, kPrefillT, 1});
        Tensor tp(dpos.p, DType::I32, {kPrefillT, 1, 1, 1});
        Tensor tout(dout.p, DType::BF16, {kD, kQHeads, kPrefillT, 1});
        const GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(kHistory + 1),
                                            static_cast<std::uint32_t>(kTokens)};
        const std::size_t ws_bytes = ops::gqa_attention_workspace_capacity_bytes(
            kQHeads, DType::NVFP4_G16, envelope, 1, kPrefillT, kPrefillT);
        DeviceBuffer ws(std::max<std::size_t>(ws_bytes, 256));
        WorkspaceArena workspace(DeviceSpan{ws.p, ws.bytes});

        {
            const int first = kHistory + 1;
            const int count = kTokens - first;
            std::vector<__nv_bfloat16> kh(k_host.begin() + (std::size_t)first * kKVHeads * kD,
                                          k_host.begin() + (std::size_t)kTokens * kKVHeads * kD);
            std::vector<__nv_bfloat16> vh(v_host.begin() + (std::size_t)first * kKVHeads * kD,
                                          v_host.begin() + (std::size_t)kTokens * kKVHeads * kD);
            std::vector<std::int32_t> p2(count);
            for (int i = 0; i < count; ++i) p2[i] = first + i;
            DeviceBuffer dk2(kh.size() * 2), dv2(vh.size() * 2), dp2(p2.size() * 4);
            dk2.copy_from_host(kh.data(), kh.size() * 2);
            dv2.copy_from_host(vh.data(), vh.size() * 2);
            dp2.copy_from_host(p2.data(), p2.size() * 4);
            Tensor tk2(dk2.p, DType::BF16, {kD, kKVHeads, count, 1});
            Tensor tv2(dv2.p, DType::BF16, {kD, kKVHeads, count, 1});
            Tensor tp2(dp2.p, DType::I32, {count, 1, 1, 1});
            PagedKVCacheView v2 = cache.execution_view(alloc);
            detail::gqa_kv_append_launch(tk2, tv2, tp2, v2.layer_view(0), nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess, "prefill rows appended");
        }
        PagedKVCacheView view = cache.execution_view(alloc);
        ops::gqa_attention_cached(tq, tp, kAttnScale, view.layer_view(0), envelope, workspace,
                                  tout, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "prefill ran");

        const std::size_t code_elems  = 128ULL * 64 * kKVHeads * kPagesTotal;
        const std::size_t scale_elems = 16ULL * 64 * kKVHeads * kPagesTotal;
        std::vector<std::uint8_t> kc(code_elems), vc(code_elems), ks(scale_elems), vs(scale_elems);
        const PagedKVLayerView layer = cache.execution_view(alloc).layer_view(0);
        cudaMemcpy(kc.data(), layer.k_pages.data, code_elems, cudaMemcpyDeviceToHost);
        cudaMemcpy(vc.data(), layer.v_pages.data, code_elems, cudaMemcpyDeviceToHost);
        cudaMemcpy(ks.data(), layer.k_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);
        cudaMemcpy(vs.data(), layer.v_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);

        std::vector<std::uint16_t> out_bits(q2.size());
        cudaMemcpy(out_bits.data(), dout.p, out_bits.size() * 2, cudaMemcpyDeviceToHost);

        int bad = 0;
        for (int qh = 0; qh < kQHeads && bad == 0; ++qh) {
            const int kvh = qh / kGroupSize;
            std::vector<std::vector<float>> kd(kTokens), vd(kTokens);
            for (int tok = 0; tok < kTokens; ++tok) {
                const int page = tok >> 6, off = tok & 63;
                cpu_dequant_row(kc, ks, plane_row(128, kKVHeads, page, kvh, off), kd[tok]);
                cpu_dequant_row(vc, vs, plane_row(128, kKVHeads, page, kvh, off), vd[tok]);
            }
            for (int tq_ = 0; tq_ < kPrefillT && bad == 0; ++tq_) {
                const int tok = kHistory + tq_;
                std::vector<double> qr(kD, 0.0);
                for (int d = 0; d < kD; ++d) {
                    double acc = 0;
                    for (int c = 0; c < kD; ++c) {
                        acc += double(kH.v[d][c]) *
                               double(__bfloat162float(q2[c + kD * (qh + kQHeads * tq_)]));
                    }
                    qr[d] = acc / 16.0;
                }
                std::vector<double> scores(tok + 1);
                double maxv = -1e300;
                for (int key = 0; key <= tok; ++key) {
                    double s = 0;
                    for (int d = 0; d < kD; ++d) s += qr[d] * double(kd[key][d]);
                    scores[key] = s * double(kAttnScale);
                    maxv = std::max(maxv, scores[key]);
                }
                std::vector<double> w(tok + 1);
                double sum = 0;
                for (int key = 0; key <= tok; ++key) {
                    w[key] = std::exp(scores[key] - maxv);
                    sum += w[key];
                }
                for (int d = 0; d < kD; ++d) {
                    double o = 0;
                    for (int key = 0; key <= tok; ++key) o += w[key] * double(vd[key][d]);
                    const float got = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                        &out_bits[d + kD * (qh + kQHeads * tq_)]));
                    const double ref = o / sum;
                    if (std::fabs(got - ref) > 0.02 + 0.01 * std::fabs(ref)) { ++bad; }
                }
            }
        }
        check(bad == 0, "prefill output matches CPU reference (dequantized planes)");
        std::printf("prefill gate done (bad=%d)\n", bad);
    }

    if (failures == 0) {
        std::printf("nvfp4_attention: ALL PASS\n");
        return 0;
    }
    std::printf("nvfp4_attention: %d FAILURES\n", failures);
    return 1;
}
