#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/targets/qwen3_6/decoder_state.h"
#include "ops/kernel/gqa_attention_kv_quant_nvfp4.cuh"
#include "ops/kernel/nvfp4_kv_codec_ref.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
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

constexpr int kD          = 256;
constexpr int kPagesTotal = 8;
constexpr int kTokens     = 4 * kPagedKVPageSize;
constexpr int kQuantGroups = kD / 16;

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

std::vector<__nv_bfloat16> hadamard_to_bf16_row(const std::vector<float>& wanted) {
    std::vector<__nv_bfloat16> row(256);
    for (int d = 0; d < 256; ++d) {
        long long acc = 0;
        for (int c = 0; c < 256; ++c) {
            if (wanted[c] != 0.0f) {
                acc += static_cast<long long>(kH.v[d][c]) *
                       static_cast<long long>(std::llround(wanted[c]));
            }
        }
        row[d] = __float2bfloat16(static_cast<float>(static_cast<double>(acc) / 16.0));
    }
    return row;
}

std::vector<float> hadamard_rotate_ref(const std::vector<__nv_bfloat16>& row) {
    std::vector<float> out(256);
    for (int d = 0; d < 256; ++d) {
        double acc = 0.0;
        for (int c = 0; c < 256; ++c) {
            acc += static_cast<double>(kH.v[d][c]) *
                   static_cast<double>(__bfloat162float(row[c]));
        }
        out[d] = static_cast<float>(acc / 16.0);
    }
    return out;
}

float snr_db(const float* a, const float* b, int n) {
    double sig = 0, noise = 0;
    for (int i = 0; i < n; ++i) {
        sig += double(a[i]) * double(a[i]);
        noise += double(a[i] - b[i]) * double(a[i] - b[i]);
    }
    return static_cast<float>(10.0 * std::log10(sig / (noise + 1e-30)));
}

double cosine(const float* a, const float* b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(na * nb + 1e-30);
}

std::size_t plane_row(std::size_t leading, int heads, int page, int head, int page_off) {
    return leading * 64 * (static_cast<std::size_t>(head) + heads * page) +
           leading * page_off;
}

__global__ void dequant_one_row(const std::uint8_t* codes, const std::uint8_t* scales,
                                float* out) {
    if (threadIdx.x == 0) {
        for (int chunk = 0; chunk < 32; ++chunk) {
            const int d0 = chunk * 8;
            const int4 packed =
                nvfp4_dequant_e2m1x8_from(codes + d0 / 2, scales[d0 / 16]);
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __bfloat1622float2(b2[j]);
                out[d0 + 2 * j]     = f2.x;
                out[d0 + 2 * j + 1] = f2.y;
            }
        }
    }
}

template <typename Geometry>
int run_case() {
    constexpr int kv_heads = Geometry::KVHeads;

    LayoutBuilder builder;
    const DecoderStateLayout layout = plan_decoder_state(
        builder,
        DecoderStateSpec{.full_attention_layers = 1,
                         .mtp_layers            = 0,
                         .capacity              = kTokens,
                         .kv_heads              = kv_heads,
                         .attention_head_dim    = kD,
                         .kv_dtype              = DType::NVFP4_G16,
                         .kv_quant_group        = 16,
                         .enable_mtp            = false,
                         .kv_table_rows         = 2,
                         .text_physical_page_groups = kPagesTotal,
                         .linear_attention = {
                             .layers         = 1,
                             .conv_channels  = 64,
                             .conv_width     = 3,
                             .value_heads    = 2,
                             .value_head_dim = 64,
                             .key_head_dim   = 64,
                             .slot_count     = 2,
                             .conv_dtype     = DType::BF16,
                             .recurrent_dtype = DType::FP32,
                         }});
    DeviceBuffer backing(builder.finish(256));
    PagedKVCache cache(DeviceSpan{backing.p, backing.bytes}, layout.text_kv);

    PagedKVAllocation alloc = cache.pool().reserve(4);
    alloc.materialize_pages(4);
    alloc.bind_row(0);
    alloc.publish_mapping();
    PagedKVAllocation alloc2 = cache.pool().reserve(4);
    alloc2.materialize_pages(4);
    alloc2.bind_row(1);
    alloc2.publish_mapping();
    check(alloc2.page_ids()[0] != alloc.page_ids()[0], "rows map independent pages");

    PagedKVCacheView exec_view = cache.execution_view(alloc);
    const PagedKVLayerView view = exec_view.layer_view(0);

    std::mt19937 rng(20260906u);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<__nv_bfloat16> k_host(static_cast<std::size_t>(kTokens) * kv_heads * kD);
    std::vector<__nv_bfloat16> v_host(static_cast<std::size_t>(kTokens) * kv_heads * kD);
    for (int t = 0; t < kTokens; ++t) {
        for (int h = 0; h < kv_heads; ++h) {
            for (int d = 0; d < kD; ++d) {
                const std::size_t idx = static_cast<std::size_t>(d) + kD * (h + kv_heads * t);
                k_host[idx] = __float2bfloat16(dist(rng));
                v_host[idx] = __float2bfloat16(dist(rng));
            }
        }
    }
    std::vector<float> wanted_a(256, 0.0f), wanted_b(256, 0.0f), wanted_c(256, 0.0f);
    wanted_a[0] = 6.0f;  wanted_a[1] = -4.0f;
    wanted_b[5] = 3.0f;  wanted_b[7] = 2.0f;  wanted_b[9] = -6.0f;
    wanted_c[2] = 0.5f;  wanted_c[3] = -1.0f;
    {
        const auto ra = hadamard_to_bf16_row(wanted_a);
        const auto rb = hadamard_to_bf16_row(wanted_b);
        const auto rc = hadamard_to_bf16_row(wanted_c);
        const auto ra_rot = hadamard_rotate_ref(ra);
        for (int d = 0; d < 256; ++d) {
            if (std::fabs(ra_rot[d] - wanted_a[d]) > 1e-3f) {
                check(false, "crafted row A rotation not exact");
                break;
            }
        }
        const std::size_t tok_stride = static_cast<std::size_t>(kD) * kv_heads;
        for (int d = 0; d < kD; ++d) {
            k_host[d + tok_stride * 0] = ra[d];
            k_host[d + tok_stride * 1] = rb[d];
            k_host[d + tok_stride * 2] = rc[d];
        }
    }

    if (std::getenv("NVFP4_DBG") != nullptr) {
        for (int h = 0; h < kv_heads; ++h) {
            for (int d = 0; d < kD; ++d) {
                v_host[static_cast<std::size_t>(d) + kD * h] = __float2bfloat16(1.0f);
                k_host[static_cast<std::size_t>(d) + kD * h] = __float2bfloat16(1.0f);
            }
        }
    }

    DeviceBuffer k_dev(k_host.size() * sizeof(__nv_bfloat16));
    DeviceBuffer v_dev(v_host.size() * sizeof(__nv_bfloat16));
    k_dev.copy_from_host(k_host.data(), k_host.size() * sizeof(__nv_bfloat16));
    v_dev.copy_from_host(v_host.data(), v_host.size() * sizeof(__nv_bfloat16));
    std::vector<std::int32_t> pos_host{0};
    DeviceBuffer pos_dev(sizeof(std::int32_t));
    pos_dev.copy_from_host(pos_host.data(), sizeof(std::int32_t));

    Tensor k_tensor(k_dev.p, DType::BF16, {kD, kv_heads, kTokens, 1});
    Tensor v_tensor(v_dev.p, DType::BF16, {kD, kv_heads, kTokens, 1});
    Tensor pos_tensor(pos_dev.p, DType::I32, {1, 1, 1, 1});
    (void)k_tensor;
    (void)v_tensor;
    (void)pos_tensor;

    const GqaPrefillDirectMetadata metadata{
        static_cast<const std::int32_t*>(view.block_table.data)};

    const int units = kTokens * kv_heads;
    gqa_attention_prefill_fill_nvfp4_kernel<Geometry>
        <<<div_up(units, 8), 256, 0, nullptr>>>(
            static_cast<const __nv_bfloat16*>(k_dev.p),
            static_cast<const __nv_bfloat16*>(v_dev.p),
            static_cast<const std::int32_t*>(pos_dev.p), metadata,
            static_cast<std::uint8_t*>(view.k_pages.data),
            static_cast<std::uint8_t*>(view.v_pages.data),
            static_cast<std::uint8_t*>(view.k_scale_pages.data),
            static_cast<std::uint8_t*>(view.v_scale_pages.data), kTokens);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("kernel launch failed: %s\n", cudaGetErrorString(err));
        ++failures;
        return failures;
    }

    const std::size_t code_elems  = 128ULL * 64 * kv_heads * 4;
    const std::size_t scale_elems = 16ULL * 64 * kv_heads * 4;
    std::vector<std::uint8_t> kc(code_elems), vc(code_elems), ks(scale_elems), vs(scale_elems);
    cudaMemcpy(kc.data(), view.k_pages.data, code_elems, cudaMemcpyDeviceToHost);
    cudaMemcpy(vc.data(), view.v_pages.data, code_elems, cudaMemcpyDeviceToHost);
    cudaMemcpy(ks.data(), view.k_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);
    cudaMemcpy(vs.data(), view.v_scale_pages.data, scale_elems, cudaMemcpyDeviceToHost);
    const cudaError_t err2 = cudaGetLastError();
    if (err2 != cudaSuccess) {
        std::printf("plane copy failed: %s\n", cudaGetErrorString(err2));
        ++failures;
        return failures;
    }

    if (std::getenv("NVFP4_DBG") != nullptr) {
        const std::size_t dbg_vbase = plane_row(128, kv_heads, 0, 0, 0);
        const std::size_t dbg_vsbase = plane_row(16, kv_heads, 0, 0, 0);
        std::printf("DBG v_scales row0 (want 0x23 all): ");
        for (int g = 0; g < 16; ++g) { std::printf("%02x ", vs[dbg_vsbase + g]); }
        std::printf("\nDBG v_codes row0 first 32 (want 0x77 all): ");
        for (int j = 0; j < 32; ++j) { std::printf("%02x ", vc[dbg_vbase + j]); }
        std::printf("\nDBG v_scales row1 tok1 (want 0x23 all): ");
        const std::size_t v1 = plane_row(128, kv_heads, 0, 0, 1);
        const std::size_t vs1 = plane_row(16, kv_heads, 0, 0, 1);
        for (int g = 0; g < 16; ++g) { std::printf("%02x ", vs[vs1 + g]); }
        std::printf("\nDBG v_codes tok1 first 8: ");
        for (int j = 0; j < 8; ++j) { std::printf("%02x ", vc[v1 + j]); }
        int found77 = 0, found23 = 0;
        for (std::size_t i = 0; i < code_elems; ++i) { if (vc[i] == 0x77) ++found77; }
        for (std::size_t i = 0; i < scale_elems; ++i) { if (vs[i] == 0x23) ++found23; }
        std::printf("\nDBG count 0x77 in v_codes=%d (expect %d), 0x23 in v_scales=%d (expect %d)\n",
                    found77, kTokens * kv_heads * 128, found23, kTokens * kv_heads * 16);
    }

    int v_byte_mismatch = 0, k_mismatch = 0;
    for (int t = 0; t < kTokens; ++t) {
        const int page = t >> 6, page_off = t & 63;
        for (int h = 0; h < kv_heads; ++h) {
            const std::size_t vbase = plane_row(128, kv_heads, page, h, page_off);
            const std::size_t vsbase = plane_row(16, kv_heads, page, h, page_off);
            float src[256];
            for (int d = 0; d < kD; ++d) {
                src[d] = __bfloat162float(
                    v_host[static_cast<std::size_t>(d) + kD * (h + kv_heads * t)]);
            }
            for (int g = 0; g < kQuantGroups; ++g) {
                const auto q = nvfp4::quantize_k16(src + 16 * g);
                const std::size_t coff = vbase + 8 * g;
                const auto lo = static_cast<std::uint32_t>(vc[coff]) |
                                (static_cast<std::uint32_t>(vc[coff + 1]) << 8) |
                                (static_cast<std::uint32_t>(vc[coff + 2]) << 16) |
                                (static_cast<std::uint32_t>(vc[coff + 3]) << 24);
                const auto hi = static_cast<std::uint32_t>(vc[coff + 4]) |
                                (static_cast<std::uint32_t>(vc[coff + 5]) << 8) |
                                (static_cast<std::uint32_t>(vc[coff + 6]) << 16) |
                                (static_cast<std::uint32_t>(vc[coff + 7]) << 24);
                if (lo != q.codes_lo || hi != q.codes_hi || vs[vsbase + g] != q.scale) {
                    if (v_byte_mismatch < 3) {
                        std::printf("DBG V mismatch t=%d h=%d g=%d: dev lo=%08x hi=%08x sc=%02x | "
                                    "cpu lo=%08x hi=%08x sc=%02x | src[0..3]=%.4f %.4f %.4f %.4f\n",
                                    t, h, g, lo, hi, vs[vsbase + g], q.codes_lo, q.codes_hi,
                                    q.scale, src[16 * g], src[16 * g + 1], src[16 * g + 2],
                                    src[16 * g + 3]);
                    }
                    ++v_byte_mismatch;
                }
            }
        }
    }
    check(v_byte_mismatch == 0, "V codes+scales byte-exact vs CPU reference (all rows)");

    for (int t = 0; t < 3; ++t) {
        const int page = t >> 6, page_off = t & 63;
        const std::size_t kbase = plane_row(128, kv_heads, page, 0, page_off);
        const std::size_t ksbase = plane_row(16, kv_heads, page, 0, page_off);
        float rot[256];
        {
            const std::size_t tok_stride = static_cast<std::size_t>(kD) * kv_heads;
            const auto row = hadamard_rotate_ref(
                std::vector<__nv_bfloat16>(k_host.begin() + static_cast<long>(tok_stride * t),
                                           k_host.begin() + static_cast<long>(tok_stride * (t + 1))));
            for (int d = 0; d < 256; ++d) { rot[d] = row[d]; }
        }
        for (int g = 0; g < kQuantGroups; ++g) {
            const auto q = nvfp4::quantize_k16(rot + 16 * g);
            const std::size_t coff = kbase + 8 * g;
            const auto lo = static_cast<std::uint32_t>(kc[coff]) |
                            (static_cast<std::uint32_t>(kc[coff + 1]) << 8) |
                            (static_cast<std::uint32_t>(kc[coff + 2]) << 16) |
                            (static_cast<std::uint32_t>(kc[coff + 3]) << 24);
            const auto hi = static_cast<std::uint32_t>(kc[coff + 4]) |
                            (static_cast<std::uint32_t>(kc[coff + 5]) << 8) |
                            (static_cast<std::uint32_t>(kc[coff + 6]) << 16) |
                            (static_cast<std::uint32_t>(kc[coff + 7]) << 24);
            if (lo != q.codes_lo || hi != q.codes_hi || ks[ksbase + g] != q.scale) {
                if (k_mismatch < 2) {
                    std::printf("DBG K mismatch t=%d g=%d: dev lo=%08x hi=%08x sc=%02x | "
                                "cpu lo=%08x hi=%08x sc=%02x | rot[0..3]=%.4f %.4f %.4f %.4f\n",
                                t, g, lo, hi, ks[ksbase + g], q.codes_lo, q.codes_hi, q.scale,
                                rot[16 * g], rot[16 * g + 1], rot[16 * g + 2], rot[16 * g + 3]);
                }
                ++k_mismatch;
            }
        }
    }
    check(k_mismatch == 0, "crafted K rows byte-exact after H256 rotation");

    int stat_bad = 0;
    for (int t = 4; t < kTokens; ++t) {
        const int page = t >> 6, page_off = t & 63;
        for (int h = 0; h < kv_heads; ++h) {
            const std::size_t vbase = plane_row(128, kv_heads, page, h, page_off);
            const std::size_t vsbase = plane_row(16, kv_heads, page, h, page_off);
            float deq[256];
            for (int g = 0; g < kQuantGroups; ++g) {
                nvfp4::dequantize_k16(vc.data() + vbase + 8 * g, vs[vsbase + g],
                                      deq + 16 * g);
            }
            float src[256];
            for (int d = 0; d < kD; ++d) {
                src[d] = __bfloat162float(
                    v_host[static_cast<std::size_t>(d) + kD * (h + kv_heads * t)]);
            }
            if (!(cosine(src, deq, 256) >= 0.99 && snr_db(src, deq, 256) >= 12.0f)) {
                if (stat_bad < 3) {
                    std::printf("DBG stat t=%d h=%d: cos=%.6f snr=%.2f\n", t, h,
                                cosine(src, deq, 256), snr_db(src, deq, 256));
                }
                ++stat_bad;
            }
        }
    }
    check(stat_bad == 0, "random V rows within NVFP4 envelope (cos>=0.99, SNR>=12dB)");

    {
        float* dev_out = nullptr;
        cudaMalloc(&dev_out, 256 * sizeof(float));
        const std::size_t vbase = plane_row(128, kv_heads, 0, 0, 0);
        const std::size_t vsbase = plane_row(16, kv_heads, 0, 0, 0);
        dequant_one_row<<<1, 32>>>(
            static_cast<const std::uint8_t*>(view.v_pages.data) + vbase,
            static_cast<const std::uint8_t*>(view.v_scale_pages.data) + vsbase, dev_out);
        float host_out[256];
        cudaMemcpy(host_out, dev_out, 256 * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(dev_out);
        const cudaError_t err3 = cudaGetLastError();
        if (err3 != cudaSuccess) {
            std::printf("dequant helper failed: %s\n", cudaGetErrorString(err3));
            ++failures;
        }
        float cpu_out[256];
        for (int g = 0; g < kQuantGroups; ++g) {
            nvfp4::dequantize_k16(vc.data() + vbase + 8 * g, vs[vsbase + g], cpu_out + 16 * g);
        }
        bool same = true;
        for (int d = 0; d < 256; ++d) {
            if (std::memcmp(&host_out[d], &cpu_out[d], 4) != 0) { same = false; break; }
        }
        check(same, "device dequant == CPU dequant (bitwise) on stored bytes");
    }

    std::printf("GEOM kv_heads=%d: gates done\n", kv_heads);
    return failures;
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("no CUDA device — skip\n");
        return 77;
    }
    run_case<Gqa27TpGeometry>();
    run_case<Gqa27Geometry>();
    if (failures == 0) {
        std::printf("nvfp4_kv_append: ALL PASS\n");
        return 0;
    }
    std::printf("nvfp4_kv_append: %d FAILURES\n", failures);
    return 1;
}
