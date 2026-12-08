#include "ops/linear/linear_test_common.h"

#include "ops/common/small_t_mma_band.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace lt = starlight::test::linear;
namespace qw = starlight::test::quantized_weight;
namespace dt = starlight::ops::detail;

constexpr std::uint16_t kBf16One = 0x3f80;

std::size_t scale_offset(const qw::PackedWeight& packed, int row, int group, int k) {
    const int row_tile    = row / 128;
    const int row_inner   = row % 128;
    const int scale_tile  = group / 4;
    const int scale_lane  = group % 4;
    const int k_tiles     = k / 64;
    return packed.scale_plane_offset + static_cast<std::size_t>(row_tile * k_tiles + scale_tile) * 512U +
           static_cast<std::size_t>(row_inner % 32) * 16U + static_cast<std::size_t>(row_inner / 32) * 4U +
           static_cast<std::size_t>(scale_lane);
}

void set_code(qw::PackedWeight& packed, int row, int col, int k, std::uint8_t code) {
    std::uint8_t& b = packed.payload[static_cast<std::size_t>(row) * k / 2 + static_cast<std::size_t>(col / 2)];
    b               = static_cast<std::uint8_t>((col & 1) == 0 ? ((b & 0xf0U) | code) : ((b & 0x0fU) | (code << 4)));
}

std::vector<std::uint8_t> finite_scale_bytes() {
    std::vector<std::uint8_t> v;
    for (int b = 0; b < 256; ++b) {
        if ((b & 0x7f) != 0x7f) { v.push_back(static_cast<std::uint8_t>(b)); }
    }
    return v;
}

std::uint8_t exhaustive_code(int row, int col) {
    return static_cast<std::uint8_t>((col & 15) ^ ((row * 7 + (col >> 4) * 3) & 15));
}

qw::PackedWeight make_exhaustive_weight(int n, int k, std::vector<std::uint8_t>& scale_of_group_out) {
    qw::PatternedWeightOptions options;
    options.weight_scale_divisor = 1.0F;
    options.input_scale_divisor  = 1.0F;
    qw::PackedWeight packed      = qw::make_patterned_weight(QType::NVFP4, n, k, 1U, options);
    const std::vector<std::uint8_t> bytes = finite_scale_bytes();
    const int groups = k / 16;
    scale_of_group_out.assign(static_cast<std::size_t>(n) * groups, 0);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col) { set_code(packed, row, col, k, exhaustive_code(row, col)); }
        for (int g = 0; g < groups; ++g) {
            const std::uint8_t s = bytes[static_cast<std::size_t>((row * 37 + g * 11) % static_cast<int>(bytes.size()))];
            packed.payload[scale_offset(packed, row, g, k)]       = s;
            scale_of_group_out[static_cast<std::size_t>(row) * groups + g] = s;
        }
    }
    return packed;
}

qw::PackedWeight make_wild_weight(int n, int k, std::uint32_t seed, float divisor) {
    qw::PatternedWeightOptions options;
    options.weight_scale_divisor = divisor;
    options.input_scale_divisor  = 1.0F;
    qw::PackedWeight packed      = qw::make_patterned_weight(QType::NVFP4, n, k, seed, options);
    std::mt19937 rng(seed * 2654435761u + 17u);
    const std::vector<std::uint8_t> bytes = finite_scale_bytes();
    for (std::uint64_t i = 0; i < packed.code_plane_bytes; ++i) {
        packed.payload[i] = static_cast<std::uint8_t>(rng() & 0xffu);
    }
    const int groups = k / 16;
    for (int row = 0; row < n; ++row) {
        for (int g = 0; g < groups; ++g) {
            std::uint8_t s;
            do { s = bytes[rng() % bytes.size()]; } while ((s & 0x7f) > 0x6f);
            packed.payload[scale_offset(packed, row, g, k)] = s;
        }
    }
    return packed;
}

struct Device {
    std::unique_ptr<DeviceBuffer> weight_buf;
    Weight weight;
};

Device upload(const qw::PackedWeight& packed) {
    Device d;
    d.weight_buf = std::make_unique<DeviceBuffer>(packed.payload.size());
    d.weight_buf->copy_from_host(packed.payload.data(), packed.payload.size());
    d.weight = packed.device_weight(d.weight_buf->p);
    return d;
}

int g_failures = 0;

void fail(const std::string& what) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
}

void run_exhaustive() {
    constexpr int n = 256;
    constexpr int k = 1024;
    std::vector<std::uint8_t> scale_of_group;
    const qw::PackedWeight packed = make_exhaustive_weight(n, k, scale_of_group);

    {
        std::vector<char> seen(16 * 256, 0);
        const int groups = k / 16;
        for (int row = 0; row < n; ++row) {
            for (int g = 0; g < groups; ++g) {
                const std::uint8_t s = scale_of_group[static_cast<std::size_t>(row) * groups + g];
                for (int lane = 0; lane < 16; ++lane) {
                    seen[exhaustive_code(row, g * 16 + lane) * 256 + s] = 1;
                }
            }
        }
        int missing = 0;
        for (const std::uint8_t s : finite_scale_bytes()) {
            for (int code = 0; code < 16; ++code) { missing += seen[code * 256 + s] ? 0 : 1; }
        }
        if (missing != 0) { fail("exhaustive payload misses " + std::to_string(missing) + " (code, scale) pairs"); }
    }

    std::vector<float> ref(static_cast<std::size_t>(n) * k);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col) {
            ref[static_cast<std::size_t>(row) * k + col] =
                static_cast<float>(qw::logical_weight_fp64(packed, row, col));
        }
    }

    Device dev = upload(packed);
    constexpr int kMaxCols = 24;
    DeviceBuffer dx(static_cast<std::size_t>(k) * kMaxCols * 2);
    DeviceBuffer dout(static_cast<std::size_t>(n) * kMaxCols * 2);
    DeviceBuffer dlo(static_cast<std::size_t>(n) * kMaxCols * 2);
    std::vector<std::uint16_t> hx;
    std::vector<std::uint16_t> hout(static_cast<std::size_t>(n) * kMaxCols);
    std::vector<std::uint16_t> hlo(static_cast<std::size_t>(n) * kMaxCols);
    cudaStream_t stream = nullptr;

    struct Variant {
        int rows, stages;
    };
    const std::array<Variant, 4> variants{{{16, 1}, {16, 2}, {32, 1}, {32, 2}}};
    long long checked = 0;
    int reported      = 0;
    for (int t = 2; t <= kMaxCols; ++t) {
        const bool also_split = (t == 2 || t == 4 || t == 8 || t == 9 || t == 12 || t == 16);
        const int stride = (t > 8) ? 8 : t;
        for (const Variant v : variants) {
            if (t > 16 && v.stages == 2) { continue; }
            long long bad = 0;
            for (int c0 = 0; c0 < k; c0 += stride) {
                hx.assign(static_cast<std::size_t>(k) * t, 0);
                for (int tc = 0; tc < t; ++tc) {
                    const int pos = c0 + tc;
                    if (pos < k) { hx[static_cast<std::size_t>(tc) * k + pos] = kBf16One; }
                }
                dx.copy_from_host(hx.data(), hx.size() * 2);
                Tensor x(dx.p, DType::BF16, {k, t});
                Tensor out(dout.p, DType::BF16, {n, t});
                dout.fill(0xff);
                dt::launch_nvfp4_small_t_mma_variant(x, dev.weight, out, stream, v.rows, v.stages);
                starlight::test::cuda_synchronize();
                dout.copy_to_host(hout.data(), static_cast<std::size_t>(n) * t * 2);
                for (int tc = 0; tc < t; ++tc) {
                    const int pos = c0 + tc;
                    for (int row = 0; row < n; ++row) {
                        const float got  = starlight::test::bf16_to_f32(hout[static_cast<std::size_t>(tc) * n + row]);
                        const float want = pos < k ? ref[static_cast<std::size_t>(row) * k + pos] : 0.0F;
                        ++checked;
                        if (!(got == want)) {
                            ++bad;
                            if (reported < 12) {
                                ++reported;
                                const int g = pos / 16;
                                std::fprintf(stderr,
                                             "  MISMATCH rows=%d stages=%d T=%d row=%d col=%d code=0x%x scale_byte=0x%02x "
                                             "got=%.9g want=%.9g\n",
                                             v.rows, v.stages, t, row, pos, exhaustive_code(row, pos),
                                             scale_of_group[static_cast<std::size_t>(row) * (k / 16) + g], got, want);
                            }
                        }
                    }
                }
                if (also_split) {
                    Tensor hi(dout.p, DType::BF16, {n, t});
                    Tensor lo(dlo.p, DType::BF16, {n, t});
                    dout.fill(0xff);
                    dlo.fill(0xff);
                    dt::launch_nvfp4_small_t_mma_split_variant(x, dev.weight, hi, lo, stream, v.rows, v.stages);
                    starlight::test::cuda_synchronize();
                    dout.copy_to_host(hout.data(), static_cast<std::size_t>(n) * t * 2);
                    dlo.copy_to_host(hlo.data(), static_cast<std::size_t>(n) * t * 2);
                    for (int tc = 0; tc < t; ++tc) {
                        const int pos = c0 + tc;
                        for (int row = 0; row < n; ++row) {
                            const float hi_v = starlight::test::bf16_to_f32(hout[static_cast<std::size_t>(tc) * n + row]);
                            const float lo_v = starlight::test::bf16_to_f32(hlo[static_cast<std::size_t>(tc) * n + row]);
                            const float want = pos < k ? ref[static_cast<std::size_t>(row) * k + pos] : 0.0F;
                            ++checked;
                            if (!(hi_v == want) || !(lo_v == 0.0F)) {
                                ++bad;
                                if (reported < 12) {
                                    ++reported;
                                    std::fprintf(stderr,
                                                 "  SPLIT MISMATCH rows=%d stages=%d T=%d row=%d col=%d hi=%.9g lo=%.9g want=%.9g\n",
                                                 v.rows, v.stages, t, row, pos, hi_v, lo_v, want);
                                }
                            }
                        }
                    }
                }
            }
            if (bad != 0) {
                fail("one-hot decode mismatches rows=" + std::to_string(v.rows) + " stages=" + std::to_string(v.stages) +
                     " T=" + std::to_string(t) + ": " + std::to_string(bad));
            }
        }
    }
    std::printf("part1 one-hot exhaustive: %lld weight observations, %d failing schedule/T cells\n", checked,
                g_failures);
}

double rel_l2_vs_oracle(const std::vector<float>& wrows, const std::vector<float>& xf, int n, int k, int t,
                        const std::vector<float>& got , const std::vector<int>& rows) {
    std::vector<double> oracle(static_cast<std::size_t>(t) * rows.size());
    lt::cpu_linear_gemm_fp64(wrows.data(), xf.data(), oracle.data(), static_cast<std::int32_t>(rows.size()), k, t);
    double num = 0.0;
    double den = 0.0;
    for (int c = 0; c < t; ++c) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const double want = oracle[static_cast<std::size_t>(c) * rows.size() + i];
            const double diff = static_cast<double>(got[static_cast<std::size_t>(c) * n + rows[i]]) - want;
            num += diff * diff;
            den += want * want;
        }
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

void run_random(const char* label, int n, int k, std::uint32_t seed, float divisor) {
    const bool split_available = dt::nvfp4_small_t_mma_switch_on() || (n == 5120 && k == 8704);
    const qw::PackedWeight packed = make_wild_weight(n, k, seed, divisor);
    Device dev                    = upload(packed);
    std::mt19937 rng(seed + 12345u);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    constexpr int kSplitMaxT = 16;
    const bool wide24 = dt::nvfp4_small_t_mma_switch_on() && starlight::ops::nvfp4_wide24_switch_on();
    const int kMaxT   = wide24 ? 24 : 16;
    const starlight::ops::SmallTBandScope band_scope;
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(k) * kMaxT);
    std::vector<float> xf(xbits.size());
    for (std::size_t i = 0; i < xbits.size(); ++i) {
        xbits[i] = starlight::test::f32_to_bf16(dist(rng));
        xf[i]    = starlight::test::bf16_to_f32(xbits[i]);
    }
    DeviceBuffer dx(xbits.size() * 2);
    dx.copy_from_host(xbits.data(), xbits.size() * 2);
    DeviceBuffer dout(static_cast<std::size_t>(n) * kMaxT * 2);
    DeviceBuffer dlo(static_cast<std::size_t>(n) * kMaxT * 2);
    std::vector<std::uint16_t> hout(static_cast<std::size_t>(n) * kMaxT);
    std::vector<std::uint16_t> hlo(hout.size());
    std::vector<int> rows;
    for (int i = 0; i < 96; ++i) { rows.push_back(static_cast<int>((static_cast<long long>(i) * (n - 1)) / 95)); }
    cudaStream_t stream = nullptr;
    const std::vector<float> wrows = qw::materialize_rows_fp32(packed, rows);

    std::vector<std::uint16_t> full_out, full_hi, full_lo;
    {
        Tensor x(dx.p, DType::BF16, {k, kMaxT});
        Tensor out(dout.p, DType::BF16, {n, kMaxT});
        dt::launch_nvfp4_small_t(x, dev.weight, out, stream);
        starlight::test::cuda_synchronize();
        full_out.resize(static_cast<std::size_t>(n) * kMaxT);
        dout.copy_to_host(full_out.data(), full_out.size() * 2);
        if (split_available) {
            Tensor xs(dx.p, DType::BF16, {k, kSplitMaxT});
            Tensor hi(dout.p, DType::BF16, {n, kSplitMaxT});
            Tensor lo(dlo.p, DType::BF16, {n, kSplitMaxT});
            dt::launch_nvfp4_small_t_split(xs, dev.weight, hi, lo, stream);
            starlight::test::cuda_synchronize();
            full_hi.resize(static_cast<std::size_t>(n) * kSplitMaxT);
            full_lo.resize(full_hi.size());
            dout.copy_to_host(full_hi.data(), full_hi.size() * 2);
            dlo.copy_to_host(full_lo.data(), full_lo.size() * 2);
        }
    }

    for (int t = 2; t <= kMaxT; ++t) {
        Tensor x(dx.p, DType::BF16, {k, t});
        Tensor out(dout.p, DType::BF16, {n, t});
        dout.fill(0xff);
        dt::launch_nvfp4_small_t(x, dev.weight, out, stream);
        starlight::test::cuda_synchronize();
        dout.copy_to_host(hout.data(), static_cast<std::size_t>(n) * t * 2);
        if (std::memcmp(hout.data(), full_out.data(), static_cast<std::size_t>(n) * t * 2) != 0) {
            fail(std::string(label) + " contiguous T=" + std::to_string(t) + ": columns differ from the T=" +
                 std::to_string(kMaxT) + " launch");
        }
        std::vector<float> got(static_cast<std::size_t>(n) * t);
        for (std::size_t i = 0; i < got.size(); ++i) { got[i] = starlight::test::bf16_to_f32(hout[i]); }
        const double rel = rel_l2_vs_oracle(wrows, xf, n, k, t, got, rows);
        if (!(rel < 4e-3)) { fail(std::string(label) + " contiguous T=" + std::to_string(t) + " relL2=" + std::to_string(rel)); }

        if (!split_available || t > kSplitMaxT) {
            std::printf("part2 %-22s T=%d relL2 contiguous=%.3e\n", label, t, rel);
            continue;
        }
        Tensor hi(dout.p, DType::BF16, {n, t});
        Tensor lo(dlo.p, DType::BF16, {n, t});
        dout.fill(0xff);
        dlo.fill(0xff);
        dt::launch_nvfp4_small_t_split(x, dev.weight, hi, lo, stream);
        starlight::test::cuda_synchronize();
        dout.copy_to_host(hout.data(), static_cast<std::size_t>(n) * t * 2);
        dlo.copy_to_host(hlo.data(), static_cast<std::size_t>(n) * t * 2);
        if (std::memcmp(hout.data(), full_hi.data(), static_cast<std::size_t>(n) * t * 2) != 0 ||
            std::memcmp(hlo.data(), full_lo.data(), static_cast<std::size_t>(n) * t * 2) != 0) {
            fail(std::string(label) + " split T=" + std::to_string(t) + ": columns differ from the T=16 launch");
        }
        for (std::size_t i = 0; i < got.size(); ++i) {
            got[i] = starlight::test::bf16_to_f32(hout[i]) + starlight::test::bf16_to_f32(hlo[i]);
        }
        const double rel_split = rel_l2_vs_oracle(wrows, xf, n, k, t, got, rows);
        if (!(rel_split < 5e-5)) {
            fail(std::string(label) + " split T=" + std::to_string(t) + " relL2=" + std::to_string(rel_split));
        }
        std::printf("part2 %-22s T=%d relL2 contiguous=%.3e split(hi+lo)=%.3e\n", label, t, rel, rel_split);
    }
}

void run_admission() {
    if (!dt::nvfp4_small_t_mma_switch_on()) {
        std::printf("part3 admission: arm switched off (STARLIGHT_NVFP4_SMALL_T_MMA=0), skipped\n");
        return;
    }
    const qw::PackedWeight ok_pack = make_wild_weight(256, 2048, 21U, 0.5F);
    const qw::PackedWeight k576    = make_wild_weight(256, 576, 22U, 0.5F);
    Device ok_dev                  = upload(ok_pack);
    Device k576_dev                = upload(k576);
    DeviceBuffer dx(static_cast<std::size_t>(2048) * 26 * 2 + 64);
    DeviceBuffer dout(static_cast<std::size_t>(256) * 26 * 2);
    DeviceBuffer dlo(static_cast<std::size_t>(256) * 26 * 2);
    cudaStream_t stream = nullptr;
    const auto expect = [&](const char* what, bool want, bool got) {
        if (want != got) { fail(std::string("admission: ") + what + (want ? " must be admitted" : " must be refused")); }
    };
    {
        Tensor x(dx.p, DType::BF16, {2048, 4});
        Tensor out(dout.p, DType::BF16, {256, 4});
        expect("n=256 k=2048 T=4", true, dt::try_nvfp4_small_t_mma(x, ok_dev.weight, out, stream));
        starlight::test::cuda_synchronize();
    }
    {
        Tensor x(dx.p, DType::BF16, {2048, 1});
        Tensor out(dout.p, DType::BF16, {256, 1});
        expect("T=1 (decode owns it)", false, dt::try_nvfp4_small_t_mma(x, ok_dev.weight, out, stream));
    }
    {
        const bool wide = starlight::ops::nvfp4_small_t_mma_max_t() >= 9;
        Tensor x(dx.p, DType::BF16, {2048, 9});
        Tensor out(dout.p, DType::BF16, {256, 9});
        expect(wide ? "T=9 (wide band on)" : "T=9 (above the narrow verify band)", wide,
               dt::try_nvfp4_small_t_mma(x, ok_dev.weight, out, stream));
        starlight::test::cuda_synchronize();
        Tensor x16(dx.p, DType::BF16, {2048, 16});
        Tensor out16(dout.p, DType::BF16, {256, 16});
        expect(wide ? "T=16 (wide band edge)" : "T=16 (above the narrow verify band)", wide,
               dt::try_nvfp4_small_t_mma(x16, ok_dev.weight, out16, stream));
        starlight::test::cuda_synchronize();
        Tensor x17(dx.p, DType::BF16, {2048, 17});
        Tensor out17(dout.p, DType::BF16, {256, 17});
        expect("T=17 outside a band scope (above the wide verify band)", false,
               dt::try_nvfp4_small_t_mma(x17, ok_dev.weight, out17, stream));
        const bool wide24 = starlight::ops::nvfp4_wide24_switch_on();
        {
            const starlight::ops::SmallTBandScope band_scope;
            expect(wide24 ? "T=17 inside a band scope" : "T=17 inside a band scope (wide24 off)", wide24,
                   dt::try_nvfp4_small_t_mma(x17, ok_dev.weight, out17, stream));
            starlight::test::cuda_synchronize();
            Tensor x24(dx.p, DType::BF16, {2048, 24});
            Tensor out24(dout.p, DType::BF16, {256, 24});
            expect(wide24 ? "T=24 inside a band scope (the edge)" : "T=24 inside a band scope (wide24 off)", wide24,
                   dt::try_nvfp4_small_t_mma(x24, ok_dev.weight, out24, stream));
            starlight::test::cuda_synchronize();
            Tensor x25(dx.p, DType::BF16, {2048, 25});
            Tensor out25(dout.p, DType::BF16, {256, 25});
            expect("T=25 inside a band scope (above the three-tile band)", false,
                   dt::try_nvfp4_small_t_mma(x25, ok_dev.weight, out25, stream));
            Tensor lo24(dlo.p, DType::BF16, {256, 24});
            expect("T=24 split door inside a band scope", false,
                   dt::try_nvfp4_small_t_mma_split(x24, ok_dev.weight, out24, lo24, stream));
        }
        expect("T=17 after the scope closed", false, dt::try_nvfp4_small_t_mma(x17, ok_dev.weight, out17, stream));
    }
    {
        Tensor x(dx.p, DType::BF16, {576, 4});
        Tensor out(dout.p, DType::BF16, {256, 4});
        expect("K=576 (not a whole 512-column stage)", false,
               dt::try_nvfp4_small_t_mma(x, k576_dev.weight, out, stream));
    }
    {
        Tensor x(static_cast<char*>(dx.p) + 2, DType::BF16, {2048, 4});
        Tensor out(dout.p, DType::BF16, {256, 4});
        expect("x not 16-byte aligned", false, dt::try_nvfp4_small_t_mma(x, ok_dev.weight, out, stream));
    }
    {
        Tensor x(dx.p, DType::BF16, {2048, 4});
        Tensor hi(dout.p, DType::BF16, {256, 4});
        Tensor lo(dlo.p, DType::BF16, {256, 3});
        expect("split lo shape mismatch", false, dt::try_nvfp4_small_t_mma_split(x, ok_dev.weight, hi, lo, stream));
    }
    std::printf("part3 admission: %s\n", g_failures == 0 ? "ok" : "FAILED");
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        run_exhaustive();
        run_random("n5120_k3072_div0.4317", 5120, 3072, 11U, 0.4317F);
        run_random("n8192_k5120_div3.5", 8192, 5120, 12U, 3.5F);
        run_random("n5120_k8704_div1.7_down", 5120, 8704, 14U, 1.7F);
        run_admission();
    } catch (const std::exception& error) {
        std::cerr << "nvfp4 small-T MMA decode cell: " << error.what() << '\n';
        return 1;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAIL") << " nvfp4_small_t_mma_decode (" << g_failures << " failing checks)\n";
    return g_failures == 0 ? 0 : 1;
}
