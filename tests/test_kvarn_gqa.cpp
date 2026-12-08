#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/ops/kvarn_workspace.h"
#include "ops/kvarn/kvarn_codec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;
using namespace starlight::ops::kvarn;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr int kD      = 256;
constexpr int kG      = 64;
constexpr int kQHeads = 12;
constexpr int kKVHeads = 2;
constexpr int kPages   = 2;
constexpr int kLayer   = 0;
constexpr float kScale = 0.0625f;

float rel_l2(const float* a, const float* b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(a[i]) * double(a[i]);
    }
    return static_cast<float>(std::sqrt(num / (den + 1e-30)));
}

void random_bf16(std::mt19937& rng, std::vector<__nv_bfloat16>& out, int n) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    out.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) { out[static_cast<std::size_t>(i)] = __float2bfloat16(dist(rng)); }
}

void to_float(const std::vector<__nv_bfloat16>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) { out[i] = __bfloat162float(in[i]); }
}

void gather_k(const std::vector<float>& k_f, int tokens, int head, int base, std::vector<float>& tile) {
    tile.assign(kD * kG, 0.0f);
    for (int t = 0; t < kG && base + t < tokens; ++t) {
        for (int d = 0; d < kD; ++d) {
            tile[static_cast<std::size_t>(d * kG + t)] =
                k_f[static_cast<std::size_t>(d + kD * (head + kKVHeads * (base + t)))];
        }
    }
}

void gather_v(const std::vector<float>& v_f, int tokens, int head, int base, std::vector<float>& tile) {
    tile.assign(kG * kD, 0.0f);
    for (int t = 0; t < kG && base + t < tokens; ++t) {
        for (int d = 0; d < kD; ++d) {
            tile[static_cast<std::size_t>(t * kD + d)] =
                v_f[static_cast<std::size_t>(d + kD * (head + kKVHeads * (base + t)))];
        }
    }
}

}

int main() {
    const bool dbg = std::getenv("STARLIGHT_KVARN_DEBUG") != nullptr;
    int n = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n));
    if (n <= 0) {
        std::printf("kvarn_gqa: no GPU, skipping\n");
        return 0;
    }

    std::mt19937 rng(11);
    const int tokens = kG;
    std::vector<__nv_bfloat16> k_bf, v_bf, q_bf;
    random_bf16(rng, k_bf, kD * kKVHeads * tokens);
    random_bf16(rng, v_bf, kD * kKVHeads * tokens);
    random_bf16(rng, q_bf, kD * kQHeads * 1);
    std::vector<float> k_f, v_f;
    to_float(k_bf, k_f);
    to_float(v_bf, v_f);

    DeviceBuffer k_in(k_bf.size() * 2);
    DeviceBuffer v_in(v_bf.size() * 2);
    DeviceBuffer q_in(q_bf.size() * 2);
    DeviceBuffer pos(sizeof(std::int32_t));
    k_in.copy_from_host(k_bf.data(), k_bf.size() * 2);
    v_in.copy_from_host(v_bf.data(), v_bf.size() * 2);
    q_in.copy_from_host(q_bf.data(), q_bf.size() * 2);
    const std::int32_t host_pos = tokens - 1;
    pos.copy_from_host(&host_pos, sizeof(host_pos));

    DeviceBuffer k_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages);
    DeviceBuffer v_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages);
    DeviceBuffer scales(static_cast<std::size_t>(1 * kKVHeads * kPages * kKvarnScalesPerTile) *
                        sizeof(__half));
    DeviceBuffer block_table(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    k_codes.fill(0);
    v_codes.fill(0);
    scales.fill(0);
    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) { table[static_cast<std::size_t>(i)] = i; }
    block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    WorkspaceArena arena(8ULL * 1024 * 1024);
    KvarnSequenceWorkspace ws;
    kvarn_bind_sequence_workspace(ws, arena, 1, kKVHeads, false);

    Tensor k(k_in.p, DType::BF16, {kD, kKVHeads, tokens});
    Tensor v(v_in.p, DType::BF16, {kD, kKVHeads, tokens});
    Tensor p(pos.p, DType::I32, {1});
    DeviceBuffer kv_pos(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    std::vector<std::int32_t> kv_host(tokens);
    for (int i = 0; i < tokens; ++i) { kv_host[static_cast<std::size_t>(i)] = i; }
    kv_pos.copy_from_host(kv_host.data(), kv_host.size() * sizeof(std::int32_t));
    Tensor kv_p(kv_pos.p, DType::I32, {tokens});

    PagedKVLayerView kvarn_view;
    kvarn_view.k_pages           = Tensor(k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    kvarn_view.v_pages           = Tensor(v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    kvarn_view.kvarn_scale_pages = Tensor(scales.p, DType::FP16, {1, kKVHeads, kPages, kKvarnScalesPerTile});
    kvarn_view.block_table       = Tensor(block_table.p, DType::I32, {kPages});
    kvarn_view.head_dim          = kD;
    kvarn_view.num_kv_heads      = kKVHeads;
    kvarn_view.dtype             = DType::KVARN_K4V2;
    kvarn_view.quant_group       = 64;
    kvarn_view.kvarn_layer       = kLayer;

    gqa_kv_append_kvarn_and_commit(k, v, kv_p, ws.text[0], ws, kvarn_view, kLayer, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    DeviceBuffer k_bf16_pages(static_cast<std::size_t>(kD * kG * kKVHeads * kPages) * 2);
    DeviceBuffer v_bf16_pages(static_cast<std::size_t>(kD * kG * kKVHeads * kPages) * 2);
    k_bf16_pages.fill(0);
    v_bf16_pages.fill(0);
    std::vector<__nv_bfloat16> k_page(static_cast<std::size_t>(kD * kG * kKVHeads * kPages),
                                      __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> v_page(static_cast<std::size_t>(kD * kG * kKVHeads * kPages),
                                      __float2bfloat16(0.0f));

    std::vector<std::vector<float>> kd_h(kKVHeads, std::vector<float>(kD * kG));
    std::vector<std::vector<float>> vd_h(kKVHeads, std::vector<float>(kG * kD));

    for (int h = 0; h < kKVHeads; ++h) {
        std::vector<std::uint8_t> qk(kKvarnKCodeBytes), qv(kKvarnVCodeBytes);
        k_codes.copy_to_host(qk.data(), kKvarnKCodeBytes,
                             (static_cast<std::size_t>(h)) * kKvarnKCodeBytes);
        v_codes.copy_to_host(qv.data(), kKvarnVCodeBytes,
                             (static_cast<std::size_t>(h)) * kKvarnVCodeBytes);
        std::vector<__half> scale_host(static_cast<std::size_t>(1 * kKVHeads * kPages * kKvarnScalesPerTile));
        scales.copy_to_host(scale_host.data(), scale_host.size() * sizeof(__half));
        auto sc = [&](int field) {
            return __half2float(scale_host[static_cast<std::size_t>(
                field + kKvarnScalesPerTile * (kLayer + h + kKVHeads * 0))]);
        };
        KvarnKTile kt;
        kt.D = kD;
        kt.G = kG;
        kt.q_packed = qk;
        kt.s_col_K.resize(kD);
        kt.zp_K.resize(kD);
        kt.s_row_K.resize(kG);
        for (int i = 0; i < kD; ++i) {
            kt.s_col_K[static_cast<std::size_t>(i)] = sc(i);
            kt.zp_K[static_cast<std::size_t>(i)]    = sc(256 + i);
        }
        for (int i = 0; i < kG; ++i) { kt.s_row_K[static_cast<std::size_t>(i)] = sc(512 + i); }
        KvarnVTile vt;
        vt.G = kG;
        vt.D = kD;
        vt.q_packed = qv;
        vt.s_col_V.resize(kD);
        vt.zp_V.resize(kG);
        vt.s_row_V.resize(kG);
        for (int i = 0; i < kD; ++i) { vt.s_col_V[static_cast<std::size_t>(i)] = sc(576 + i); }
        for (int i = 0; i < kG; ++i) {
            vt.zp_V[static_cast<std::size_t>(i)]    = sc(832 + i);
            vt.s_row_V[static_cast<std::size_t>(i)] = sc(1088 + i);
        }
        auto& kd = kd_h[static_cast<std::size_t>(h)];
        auto& vd = vd_h[static_cast<std::size_t>(h)];
        dequantize_k_tile(kt, kd.data());
        dequantize_v_tile(vt, vd.data());
        for (int t = 0; t < kG; ++t) {
            for (int d = 0; d < kD; ++d) {
                const std::size_t idx =
                    static_cast<std::size_t>(d + kD * (t + kG * (h + kKVHeads * 0)));
                k_page[idx] = __float2bfloat16(kd[static_cast<std::size_t>(d * kG + t)]);
                v_page[idx] = __float2bfloat16(vd[static_cast<std::size_t>(t * kD + d)]);
            }
        }
    }
    k_bf16_pages.copy_from_host(k_page.data(), k_page.size() * 2);
    v_bf16_pages.copy_from_host(v_page.data(), v_page.size() * 2);
    if (dbg) {
        float mkd = 0, mvd = 0;
        for (auto& hv : kd_h) for (float x : hv) mkd = std::max(mkd, std::fabs(x));
        for (auto& hv : vd_h) for (float x : hv) mvd = std::max(mvd, std::fabs(x));
        std::printf("DEBUG ref-inputs: max|kd_h|=%.4e max|vd_h|=%.4e\n", mkd, mvd);
    }

    PagedKVLayerView bf16_view;
    bf16_view.k_pages      = Tensor(k_bf16_pages.p, DType::BF16, {kD, kG, kKVHeads, kPages});
    bf16_view.v_pages      = Tensor(v_bf16_pages.p, DType::BF16, {kD, kG, kKVHeads, kPages});
    bf16_view.block_table  = Tensor(block_table.p, DType::I32, {kPages});
    bf16_view.head_dim     = kD;
    bf16_view.num_kv_heads = kKVHeads;
    bf16_view.dtype        = DType::BF16;
    bf16_view.quant_group  = 0;

    DeviceBuffer out_k(static_cast<std::size_t>(kD * kQHeads) * 2);
    DeviceBuffer out_b(static_cast<std::size_t>(kD * kQHeads) * 2);
    out_k.fill(0);
    out_b.fill(0);
    Tensor q(q_in.p, DType::BF16, {kD, kQHeads, 1});
    Tensor o_k(out_k.p, DType::BF16, {kD, kQHeads, 1});
    Tensor o_b(out_b.p, DType::BF16, {kD, kQHeads, 1});
    WorkspaceArena work(16ULL * 1024 * 1024);
    GqaExecutionEnvelope env{64, 64};

    gqa_attention_cached(q, p, kScale, kvarn_view, env, work, o_k, nullptr);
    gqa_attention_cached(q, p, kScale, bf16_view, env, work, o_b, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hk(kD * kQHeads), hb(kD * kQHeads);
    out_k.copy_to_host(hk.data(), hk.size() * 2);
    out_b.copy_to_host(hb.data(), hb.size() * 2);
    std::vector<float> fk(hk.size()), fb(hb.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        fk[i] = __bfloat162float(hk[i]);
        fb[i] = __bfloat162float(hb[i]);
    }
    const float err_bf16 = rel_l2(fb.data(), fk.data(), static_cast<int>(fk.size()));
    if (dbg) std::printf("isolation rel_l2 vs BF16-on-dequant = %.6f\n", err_bf16);

    std::vector<float> ref(kD * kQHeads, 0.0f);
    for (int qh = 0; qh < kQHeads; ++qh) {
        const int kvh = (qh * kKVHeads) / kQHeads;
        std::vector<double> scores(kG, 0.0);
        for (int j = 0; j < kG; ++j) {
            double s = 0.0;
            for (int d = 0; d < kD; ++d) {
                s += double(q_bf[static_cast<std::size_t>(d + kD * qh)]) *
                     double(kd_h[static_cast<std::size_t>(kvh)][static_cast<std::size_t>(d * kG + j)]);
            }
            scores[static_cast<std::size_t>(j)] = s * kScale;
        }
        double mx = -1e300;
        for (double s : scores) { mx = std::max(mx, s); }
        double sum = 0.0;
        for (double& s : scores) { s = std::exp(s - mx); sum += s; }
        for (int d = 0; d < kD; ++d) {
            double o = 0.0;
            for (int j = 0; j < kG; ++j) {
                o += scores[static_cast<std::size_t>(j)] *
                     double(vd_h[static_cast<std::size_t>(kvh)][static_cast<std::size_t>(j * kD + d)]);
            }
            ref[static_cast<std::size_t>(d + kD * qh)] = static_cast<float>(o / sum);
        }
    }
    std::vector<float> ref_bf(kD * kQHeads);
    for (std::size_t i = 0; i < ref.size(); ++i) {
        ref_bf[i] = __bfloat162float(__float2bfloat16(ref[i]));
    }
    const float err_fp32 = rel_l2(ref_bf.data(), fk.data(), static_cast<int>(fk.size()));
    if (dbg) {
        float maxfk = 0, maxref = 0, nrmfk = 0, nrmref = 0;
        for (std::size_t i = 0; i < fk.size(); ++i) {
            maxfk = std::max(maxfk, std::fabs(fk[i])); maxref = std::max(maxref, std::fabs(ref_bf[i]));
            nrmfk += fk[i] * fk[i]; nrmref += ref_bf[i] * ref_bf[i];
        }
        std::printf("DEBUG first-block: max|fk|=%.4e max|ref|=%.4e ||fk||/||ref||=%.4f\n",
                    maxfk, maxref, std::sqrt(nrmfk / (nrmref + 1e-30)));
        {
            std::size_t am = 0;
            for (std::size_t i = 1; i < fk.size(); ++i)
                if (std::fabs(fk[i]) > std::fabs(fk[am])) am = i;
            const int d = (int)(am % kD), qh = (int)(am / kD);
            std::printf("DEBUG argmax fk: head=%d dim=%d fk=%.4f ref=%.4f\n", qh, d, fk[am], ref_bf[am]);
            for (int h = 0; h < kQHeads; ++h) {
                float mh = 0, mr = 0;
                for (int dd = 0; dd < kD; ++dd) {
                    mh = std::max(mh, std::fabs(fk[h * kD + dd]));
                    mr = std::max(mr, std::fabs(ref_bf[h * kD + dd]));
                }
                std::printf("  head %2d (kv=%d g=%d): max|fk|=%.3f max|ref|=%.3f\n", h, h / 6, h % 6, mh, mr);
            }
        }
        std::printf("DEBUG head0 dims0-7 fk: ");
        for (int i = 0; i < 8; ++i) std::printf("%.4f ", fk[i]);
        std::printf("\nDEBUG head0 dims0-7 ref: ");
        for (int i = 0; i < 8; ++i) std::printf("%.4f ", ref_bf[i]);
        std::printf("\n");
    }
    if (dbg) std::printf("isolation rel_l2 vs fp32-CPU-reference (bf16-rounded) = %.6f\n", err_fp32);
    check(err_fp32 < 1.0e-2f, "kvarn GQA vs fp32 CPU reference exceeds 1e-2 (kernel bug)");
    check(err_bf16 < 6.0e-3f, "kvarn GQA vs BF16-dequant relative L2 exceeds 6e-3 (A2 rotated-domain floor)");

    DeviceBuffer out_k2(static_cast<std::size_t>(kD * kQHeads) * 2);
    out_k2.fill(0);
    Tensor o_k2(out_k2.p, DType::BF16, {kD, kQHeads, 1});
    gqa_attention_cached(q, p, kScale, kvarn_view, env, work, o_k2, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hk2(kD * kQHeads);
    out_k2.copy_to_host(hk2.data(), hk2.size() * 2);
    check(std::memcmp(hk.data(), hk2.data(), hk.size() * 2) == 0, "kvarn GQA is not deterministic");

    {
        const int q_tokens = 8;
        std::vector<__nv_bfloat16> q_multi;
        random_bf16(rng, q_multi, kD * kQHeads * q_tokens);
        DeviceBuffer q_multi_in(q_multi.size() * 2);
        q_multi_in.copy_from_host(q_multi.data(), q_multi.size() * 2);
        DeviceBuffer pos_multi(static_cast<std::size_t>(q_tokens) * sizeof(std::int32_t));
        std::vector<std::int32_t> pos_host(q_tokens);
        for (int t = 0; t < q_tokens; ++t) { pos_host[static_cast<std::size_t>(t)] = t; }
        pos_multi.copy_from_host(pos_host.data(), pos_host.size() * sizeof(std::int32_t));

        DeviceBuffer out_m(static_cast<std::size_t>(kD * kQHeads * q_tokens) * 2);
        DeviceBuffer out_m2(static_cast<std::size_t>(kD * kQHeads * q_tokens) * 2);
        out_m.fill(0);
        out_m2.fill(0);
        Tensor q_m(q_multi_in.p, DType::BF16, {kD, kQHeads, q_tokens});
        Tensor p_m(pos_multi.p, DType::I32, {q_tokens});
        Tensor o_m(out_m.p, DType::BF16, {kD, kQHeads, q_tokens});
        Tensor o_m2(out_m2.p, DType::BF16, {kD, kQHeads, q_tokens});
        GqaExecutionEnvelope env_m{static_cast<std::uint32_t>(tokens),
                                   static_cast<std::uint32_t>(tokens)};

        gqa_attention_cached(q_m, p_m, kScale, kvarn_view, env_m, work, o_m, nullptr);
        gqa_attention_cached(q_m, p_m, kScale, kvarn_view, env_m, work, o_m2, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hm(kD * kQHeads * q_tokens), hm2(kD * kQHeads * q_tokens);
        out_m.copy_to_host(hm.data(), hm.size() * 2);
        out_m2.copy_to_host(hm2.data(), hm2.size() * 2);
        check(std::memcmp(hm.data(), hm2.data(), hm.size() * 2) == 0,
              "kvarn q-block GQA is not deterministic");

        std::vector<float> ref_m(static_cast<std::size_t>(kD * kQHeads * q_tokens), 0.0f);
        for (int tq = 0; tq < q_tokens; ++tq) {
            const int pos = tq;
            for (int qh = 0; qh < kQHeads; ++qh) {
                const int kvh = (qh * kKVHeads) / kQHeads;
                std::vector<double> scores(kG, 0.0);
                for (int j = 0; j < kG; ++j) {
                    if (j > pos) {
                        scores[static_cast<std::size_t>(j)] = -1e300;
                        continue;
                    }
                    double s = 0.0;
                    for (int d = 0; d < kD; ++d) {
                        s += double(q_multi[static_cast<std::size_t>(
                                 d + kD * (qh + kQHeads * tq))]) *
                             double(kd_h[static_cast<std::size_t>(kvh)]
                                        [static_cast<std::size_t>(d * kG + j)]);
                    }
                    scores[static_cast<std::size_t>(j)] = s * kScale;
                }
                double mx = -1e300;
                for (int j = 0; j <= pos && j < kG; ++j) {
                    mx = std::max(mx, scores[static_cast<std::size_t>(j)]);
                }
                double sum = 0.0;
                for (int j = 0; j < kG; ++j) {
                    if (j > pos) {
                        scores[static_cast<std::size_t>(j)] = 0.0;
                    } else {
                        scores[static_cast<std::size_t>(j)] =
                            std::exp(scores[static_cast<std::size_t>(j)] - mx);
                        sum += scores[static_cast<std::size_t>(j)];
                    }
                }
                for (int d = 0; d < kD; ++d) {
                    double o = 0.0;
                    for (int j = 0; j <= pos && j < kG; ++j) {
                        o += scores[static_cast<std::size_t>(j)] *
                             double(vd_h[static_cast<std::size_t>(kvh)]
                                        [static_cast<std::size_t>(j * kD + d)]);
                    }
                    ref_m[static_cast<std::size_t>(d + kD * (qh + kQHeads * tq))] =
                        static_cast<float>(o / sum);
                }
            }
        }
        std::vector<float> ref_m_bf(ref_m.size()), fm(hm.size());
        for (std::size_t i = 0; i < ref_m.size(); ++i) {
            ref_m_bf[i] = __bfloat162float(__float2bfloat16(ref_m[i]));
            fm[i]       = __bfloat162float(hm[i]);
        }
        const float err_qb = rel_l2(ref_m_bf.data(), fm.data(), static_cast<int>(fm.size()));
        if (dbg) std::printf("q-block isolation rel_l2 vs fp32-CPU-reference = %.6f\n", err_qb);
        check(err_qb < 5.0e-3f, "kvarn q-block GQA vs fp32 CPU reference exceeds 5e-3");
    }

    {
        constexpr int kT2 = 192;
        constexpr int kStageCap = 1;
        constexpr int kTailTok = 32;
        constexpr int kQ2 = 8;
        constexpr int kQ0 = 152;

        std::vector<__nv_bfloat16> k2_bf, v2_bf, q2_bf;
        random_bf16(rng, k2_bf, kD * kKVHeads * kT2);
        random_bf16(rng, v2_bf, kD * kKVHeads * kT2);
        random_bf16(rng, q2_bf, kD * kQHeads * kQ2);

        DeviceBuffer k2_in(k2_bf.size() * 2), v2_in(v2_bf.size() * 2), q2_in(q2_bf.size() * 2);
        k2_in.copy_from_host(k2_bf.data(), k2_bf.size() * 2);
        v2_in.copy_from_host(v2_bf.data(), v2_bf.size() * 2);
        q2_in.copy_from_host(q2_bf.data(), q2_bf.size() * 2);

        DeviceBuffer k2_codes(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * 3);
        DeviceBuffer v2_codes(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * 3);
        DeviceBuffer s2_scales(sizeof(__half) * kKVHeads * 3 * kKvarnScalesPerTile);
        DeviceBuffer bt2(sizeof(std::int32_t) * 3);
        k2_codes.fill(0);
        v2_codes.fill(0);
        s2_scales.fill(0);
        std::vector<std::int32_t> t2(3);
        for (int i = 0; i < 3; ++i) t2[static_cast<std::size_t>(i)] = i;
        bt2.copy_from_host(t2.data(), t2.size() * sizeof(std::int32_t));

        DeviceArena arena2(32ULL * 1024 * 1024);
        KvarnSequenceWorkspace ws2;
        kvarn_bind_sequence_workspace(ws2, arena2, 1, kKVHeads, false);
        kvarn_bind_staged_shadow(ws2, arena2, 1, kKVHeads, kStageCap, false);

        PagedKVLayerView kv2;
        kv2.k_pages           = Tensor(k2_codes.p, DType::U8, {kD / 2, kG, kKVHeads, 3});
        kv2.v_pages           = Tensor(v2_codes.p, DType::U8, {kD / 4, kG, kKVHeads, 3});
        kv2.kvarn_scale_pages = Tensor(s2_scales.p, DType::FP16, {1, kKVHeads, 3, kKvarnScalesPerTile});
        kv2.block_table       = Tensor(bt2.p, DType::I32, {3});
        kv2.head_dim          = kD;
        kv2.num_kv_heads      = kKVHeads;
        kv2.dtype             = DType::KVARN_K4V2;
        kv2.quant_group       = 64;
        kv2.kvarn_layer       = kLayer;

        const std::size_t token_bytes = static_cast<std::size_t>(kD * kKVHeads) * 2;
        auto slice_tensors = [&](int tok0, int count) -> std::pair<Tensor, Tensor> {
            const std::size_t off = static_cast<std::size_t>(tok0) * token_bytes;
            Tensor k_t(static_cast<char*>(k2_in.p) + off, DType::BF16,
                       {kD, kKVHeads, count});
            Tensor v_t(static_cast<char*>(v2_in.p) + off, DType::BF16,
                       {kD, kKVHeads, count});
            return {k_t, v_t};
        };
        auto make_pos = [&](int tok0, int count) -> DeviceBuffer {
            DeviceBuffer pos(static_cast<std::size_t>(count) * sizeof(std::int32_t));
            std::vector<std::int32_t> hv(count);
            for (int i = 0; i < count; ++i) hv[static_cast<std::size_t>(i)] = tok0 + i;
            pos.copy_from_host(hv.data(), hv.size() * sizeof(std::int32_t));
            return pos;
        };

        for (int p = 0; p < 2; ++p) {
            auto [k_t, v_t] = slice_tensors(p * kG, kG);
            DeviceBuffer pos = make_pos(p * kG, kG);
            gqa_kv_append_kvarn_and_commit(k_t, v_t, Tensor(pos.p, DType::I32, {kG}),
                                           ws2.text[0], ws2, kv2, kLayer, nullptr);
        }
        {
            auto [k_t, v_t] = slice_tensors(2 * kG, kTailTok);
            DeviceBuffer pos = make_pos(2 * kG, kTailTok);
            gqa_kv_append_kvarn(k_t, v_t, Tensor(pos.p, DType::I32, {kTailTok}),
                                ws2.text[0], nullptr);
        }

        GqaKvarnTail tail2;
        tail2.k_tile       = ws2.text[0].k_tile.data;
        tail2.v_tile       = ws2.text[0].v_tile.data;
        tail2.tail_count   = ws2.text[0].tail_count;
        tail2.packed_pages = ws2.text[0].tile_page >= 0 ? ws2.text[0].tile_page
                                                       : ws2.text[0].committed_pages;
        tail2.staged_k     = ws2.staged_text[0].k_pages.data;
        tail2.staged_v     = ws2.staged_text[0].v_pages.data;
        tail2.staged_pages = 0;
        check(tail2.tail_count == kTailTok, "expected 32-token tail in workspace");
        check(tail2.packed_pages == 2, "expected 2 packed pages in workspace");

        DeviceBuffer pos2(sizeof(std::int32_t) * kQ2);
        std::vector<std::int32_t> qpos(kQ2);
        for (int i = 0; i < kQ2; ++i) qpos[static_cast<std::size_t>(i)] = kQ0 + i;
        pos2.copy_from_host(qpos.data(), qpos.size() * sizeof(std::int32_t));

        DeviceBuffer ok2(static_cast<std::size_t>(kD * kQHeads * kQ2) * 2),
            ob2(static_cast<std::size_t>(kD * kQHeads * kQ2) * 2);
        ok2.fill(0);
        ob2.fill(0);
        Tensor q2(q2_in.p, DType::BF16, {kD, kQHeads, kQ2});
        Tensor okk2(ok2.p, DType::BF16, {kD, kQHeads, kQ2});
        Tensor obb2(ob2.p, DType::BF16, {kD, kQHeads, kQ2});
        Tensor pos2t(pos2.p, DType::I32, {kQ2});
        GqaExecutionEnvelope env2{64, 64};
        WorkspaceArena work2(64ULL * 1024 * 1024);
        gqa_attention_cached(q2, pos2t, kScale, kv2, env2, work2, okk2, nullptr, tail2);

        std::vector<__nv_bfloat16> kref(static_cast<std::size_t>(kD * kG * kKVHeads * 3),
                                       __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> vref(kref.size(), __float2bfloat16(0.0f));
        for (int t = 0; t < kG; ++t) {
            for (int h = 0; h < kKVHeads; ++h) {
                for (int d = 0; d < kD; ++d) {
                    const std::size_t src = d + kD * (h + kKVHeads * t);
                    const std::size_t idx = d + kD * (t + kG * (h + kKVHeads * 0));
                    kref[idx] = k2_bf[src];
                    vref[idx] = v2_bf[src];
                }
            }
        }
        std::vector<__half> scale_host(kKVHeads * 3 * kKvarnScalesPerTile);
        s2_scales.copy_to_host(scale_host.data(), scale_host.size() * sizeof(__half));
        auto dequant_page_to = [&](int p, std::vector<__nv_bfloat16>& KA,
                                   std::vector<__nv_bfloat16>& VA) {
            for (int h = 0; h < kKVHeads; ++h) {
                std::vector<std::uint8_t> qk(kKvarnKCodeBytes), qv(kKvarnVCodeBytes);
                k2_codes.copy_to_host(qk.data(), kKvarnKCodeBytes,
                                      (p * kKVHeads + h) * kKvarnKCodeBytes);
                v2_codes.copy_to_host(qv.data(), kKvarnVCodeBytes,
                                      (p * kKVHeads + h) * kKvarnVCodeBytes);
                auto sc = [&](int field) {
                    return __half2float(scale_host[static_cast<std::size_t>(
                        field + kKvarnScalesPerTile * (kLayer + h + kKVHeads * p))]);
                };
                KvarnKTile kt;
                kt.D = kD; kt.G = kG; kt.q_packed = qk;
                kt.s_col_K.resize(kD); kt.zp_K.resize(kD); kt.s_row_K.resize(kG);
                for (int i = 0; i < kD; ++i) {
                    kt.s_col_K[static_cast<std::size_t>(i)] = sc(i);
                    kt.zp_K[static_cast<std::size_t>(i)]   = sc(256 + i);
                }
                for (int i = 0; i < kG; ++i) kt.s_row_K[static_cast<std::size_t>(i)] = sc(512 + i);
                KvarnVTile vt;
                vt.G = kG; vt.D = kD; vt.q_packed = qv;
                vt.s_col_V.resize(kD); vt.zp_V.resize(kG); vt.s_row_V.resize(kG);
                for (int i = 0; i < kD; ++i) vt.s_col_V[static_cast<std::size_t>(i)] = sc(576 + i);
                for (int i = 0; i < kG; ++i) {
                    vt.zp_V[static_cast<std::size_t>(i)]    = sc(832 + i);
                    vt.s_row_V[static_cast<std::size_t>(i)] = sc(1088 + i);
                }
                std::vector<float> kd(kD * kG), vd(kG * kD);
                dequantize_k_tile(kt, kd.data());
                dequantize_v_tile(vt, vd.data());
                for (int t = 0; t < kG; ++t) {
                    for (int d = 0; d < kD; ++d) {
                        const std::size_t idx =
                            d + kD * (t + kG * (h + kKVHeads * p));
                        KA[idx] = __float2bfloat16(kd[static_cast<std::size_t>(d * kG + t)]);
                        VA[idx] = __float2bfloat16(vd[static_cast<std::size_t>(t * kD + d)]);
                    }
                }
            }
        };
        dequant_page_to(1, kref, vref);
        for (int t = 0; t < kTailTok; ++t) {
            for (int h = 0; h < kKVHeads; ++h) {
                for (int d = 0; d < kD; ++d) {
                    const std::size_t src =
                        d + kD * (h + kKVHeads * (128 + t));
                    const std::size_t idx =
                        d + kD * (t + kG * (h + kKVHeads * 2));
                    kref[idx] = k2_bf[src];
                    vref[idx] = v2_bf[src];
                }
            }
        }
        std::vector<__nv_bfloat16> kref_c = kref, vref_c = vref;
        dequant_page_to(0, kref_c, vref_c);

        DeviceBuffer kref_d(kref.size() * 2), vref_d(vref.size() * 2);
        kref_d.copy_from_host(kref.data(), kref.size() * 2);
        vref_d.copy_from_host(vref.data(), vref.size() * 2);
        PagedKVLayerView ref_view;
        ref_view.k_pages      = Tensor(kref_d.p, DType::BF16, {kD, kG, kKVHeads, 3});
        ref_view.v_pages      = Tensor(vref_d.p, DType::BF16, {kD, kG, kKVHeads, 3});
        ref_view.block_table  = Tensor(bt2.p, DType::I32, {3});
        ref_view.head_dim     = kD;
        ref_view.num_kv_heads = kKVHeads;
        ref_view.dtype        = DType::BF16;
        ref_view.quant_group  = 0;
        DeviceBuffer kref_cd(kref_c.size() * 2), vref_cd(vref_c.size() * 2);
        kref_cd.copy_from_host(kref_c.data(), kref_c.size() * 2);
        vref_cd.copy_from_host(vref_c.data(), vref_c.size() * 2);
        PagedKVLayerView ref_view_c;
        ref_view_c.k_pages      = Tensor(kref_cd.p, DType::BF16, {kD, kG, kKVHeads, 3});
        ref_view_c.v_pages      = Tensor(vref_cd.p, DType::BF16, {kD, kG, kKVHeads, 3});
        ref_view_c.block_table  = Tensor(bt2.p, DType::I32, {3});
        ref_view_c.head_dim     = kD;
        ref_view_c.num_kv_heads = kKVHeads;
        ref_view_c.dtype        = DType::BF16;
        ref_view_c.quant_group  = 0;
        gqa_attention_cached(q2, pos2t, kScale, ref_view, env2, work2, obb2, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hk2(kD * kQHeads * kQ2), hb2(kD * kQHeads * kQ2);
        ok2.copy_to_host(hk2.data(), hk2.size() * 2);
        ob2.copy_to_host(hb2.data(), hb2.size() * 2);
        std::vector<float> fk2(hk2.size()), fb2(hb2.size());
        for (std::size_t i = 0; i < hk2.size(); ++i) {
            fk2[i] = __bfloat162float(hk2[i]);
            fb2[i] = __bfloat162float(hb2[i]);
        }
        const float err_st = rel_l2(fb2.data(), fk2.data(), static_cast<int>(fk2.size()));
        if (dbg) {
            float mk = 0, mb = 0;
            for (std::size_t i = 0; i < fk2.size(); ++i) { mk = std::max(mk, std::fabs(fk2[i])); mb = std::max(mb, std::fabs(fb2[i])); }
            std::printf("DEBUG shadow: max|fk2(kvarn prefill)|=%.4e max|fb2(bf16ref)|=%.4e\n", mk, mb);
        }
        if (dbg) std::printf("shadow+code+tail rel_l2 vs BF16-reference = %.6f\n", err_st);
        check(err_st < 5.0e-3f,
              "kvarn shadow+code+tail GQA vs BF16 reference exceeds 5e-3 (layout bug)");

        {
            const std::int32_t qpos1 = 159;
            DeviceBuffer pos1(sizeof(qpos1));
            pos1.copy_from_host(&qpos1, sizeof(qpos1));
            Tensor q1(q2_in.p, DType::BF16, {kD, kQHeads, 1});
            Tensor p1(pos1.p, DType::I32, {1});
            DeviceBuffer op1(static_cast<std::size_t>(kD * kQHeads) * 2);
            DeviceBuffer ob1(static_cast<std::size_t>(kD * kQHeads) * 2);
            op1.fill(0);
            ob1.fill(0);
            Tensor o1(op1.p, DType::BF16, {kD, kQHeads, 1});
            Tensor o1b(ob1.p, DType::BF16, {kD, kQHeads, 1});
            GqaExecutionEnvelope env1{160, 160};
            gqa_attention_cached(q1, p1, kScale, kv2, env1, work2, o1, nullptr, tail2);
            gqa_attention_cached(q1, p1, kScale, ref_view_c, env1, work2, o1b, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hp(kD * kQHeads), hr(kD * kQHeads);
            op1.copy_to_host(hp.data(), hp.size() * 2);
            ob1.copy_to_host(hr.data(), hr.size() * 2);
            std::vector<float> fp(hp.size()), fr(hr.size());
            for (std::size_t i = 0; i < hp.size(); ++i) {
                fp[i] = __bfloat162float(hp[i]);
                fr[i] = __bfloat162float(hr[i]);
            }
            const float err_tail = rel_l2(fr.data(), fp.data(), static_cast<int>(fp.size()));
            if (dbg) {
                float mf = 0, mr = 0;
                for (std::size_t i = 0; i < fp.size(); ++i) { mf = std::max(mf, std::fabs(fp[i])); mr = std::max(mr, std::fabs(fr[i])); }
                std::printf("DEBUG F5: max|packed+tail|=%.4e max|bf16ref|=%.4e\n", mf, mr);
            }
            if (dbg) {
                const int nkeys = 160;
                std::vector<float> refcpu(kD * kQHeads, 0.0f);
                for (int qh = 0; qh < kQHeads; ++qh) {
                    const int kvh = (qh * kKVHeads) / kQHeads;
                    std::vector<double> sc(nkeys);
                    double mx = -1e300;
                    for (int j = 0; j < nkeys; ++j) {
                        const int pg = j / kG, gg = j % kG;
                        double s = 0;
                        for (int d = 0; d < kD; ++d) {
                            const float qv = __bfloat162float(q2_bf[d + kD * qh]);
                            const float kv = __bfloat162float(kref_c[d + kD * (gg + kG * (kvh + kKVHeads * pg))]);
                            s += double(qv) * double(kv);
                        }
                        sc[j] = s * kScale; mx = std::max(mx, sc[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < nkeys; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (int d = 0; d < kD; ++d) {
                        double o = 0;
                        for (int j = 0; j < nkeys; ++j) {
                            const int pg = j / kG, gg = j % kG;
                            const float vv = __bfloat162float(vref_c[d + kD * (gg + kG * (kvh + kKVHeads * pg))]);
                            o += sc[j] * double(vv);
                        }
                        refcpu[d + kD * qh] = (float)(o / sum);
                    }
                }
                const float e_pk = rel_l2(refcpu.data(), fp.data(), (int)fp.size());
                const float e_bf = rel_l2(refcpu.data(), fr.data(), (int)fr.size());
                std::printf("DEBUG F5 cpu: rel(packed,cpu)=%.4f rel(bf16ref,cpu)=%.4f\n", e_pk, e_bf);
                for (int h = 0; h < kQHeads; ++h) {
                    float num = 0, den = 0;
                    for (int d = 0; d < kD; ++d) {
                        const float a = refcpu[h * kD + d], b = fp[h * kD + d];
                        num += (a - b) * (a - b); den += a * a;
                    }
                    std::printf("  F5 head %2d (kv=%d g=%d): rel=%.4f\n", h, h / 6, h % 6, std::sqrt(num / (den + 1e-30)));
                }
            }
            if (dbg) std::printf("packed-decode+tail rel_l2 vs BF16-reference = %.6f\n", err_tail);
            check(err_tail < 6.0e-3f,
                  "F5: packed decode tail K staged in wrong domain (rel_l2 vs BF16 ref > 6e-3)");

            if (dbg) {
                const std::int32_t qpos2 = 127;
                DeviceBuffer pos2(sizeof(qpos2));
                pos2.copy_from_host(&qpos2, sizeof(qpos2));
                Tensor q2d(q2_in.p, DType::BF16, {kD, kQHeads, 1});
                Tensor p2d(pos2.p, DType::I32, {1});
                DeviceBuffer op2(static_cast<std::size_t>(kD * kQHeads) * 2);
                op2.fill(0);
                Tensor o2(op2.p, DType::BF16, {kD, kQHeads, 1});
                GqaExecutionEnvelope env2b{128, 128};
                gqa_attention_cached(q2d, p2d, kScale, kv2, env2b, work2, o2, nullptr, tail2);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> hp2(kD * kQHeads);
                op2.copy_to_host(hp2.data(), hp2.size() * 2);
                std::vector<float> fp2(hp2.size());
                for (std::size_t i = 0; i < hp2.size(); ++i) fp2[i] = __bfloat162float(hp2[i]);
                const int nkeys = 128;
                std::vector<float> rc(kD * kQHeads, 0.0f);
                for (int qh = 0; qh < kQHeads; ++qh) {
                    const int kvh = (qh * kKVHeads) / kQHeads;
                    std::vector<double> sc(nkeys);
                    double mx = -1e300;
                    for (int j = 0; j < nkeys; ++j) {
                        const int pg = j / kG, gg = j % kG;
                        double s = 0;
                        for (int d = 0; d < kD; ++d) {
                            const float qv = __bfloat162float(q2_bf[d + kD * qh]);
                            const float kv = __bfloat162float(kref_c[d + kD * (gg + kG * (kvh + kKVHeads * pg))]);
                            s += double(qv) * double(kv);
                        }
                        sc[j] = s * kScale; mx = std::max(mx, sc[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < nkeys; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (int d = 0; d < kD; ++d) {
                        double o = 0;
                        for (int j = 0; j < nkeys; ++j) {
                            const int pg = j / kG, gg = j % kG;
                            const float vv = __bfloat162float(vref_c[d + kD * (gg + kG * (kvh + kKVHeads * pg))]);
                            o += sc[j] * double(vv);
                        }
                        rc[d + kD * qh] = (float)(o / sum);
                    }
                }
                std::printf("ISOLATE 2-page-no-tail: rel(packed,cpu)=%.4f\n",
                            rel_l2(rc.data(), fp2.data(), (int)fp2.size()));
            }
        }
    }

    if (failures == 0) {
        std::printf("kvarn_gqa: all checks passed\n");
        return 0;
    }
    std::printf("kvarn_gqa: %d failures\n", failures);
    return 1;
}
