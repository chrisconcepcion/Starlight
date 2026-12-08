#include "ops/linear/linear_test_common.h"

#include "ops/common/small_t_mma_band.h"
#include "ops/linear/q5/q5_launch.h"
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
constexpr int kGroup             = 64;
constexpr int kNibbleBytes       = 32;
constexpr int kHighBytes         = 8;

int g_failures = 0;

void fail(const std::string& what) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
}

void set_u5(qw::PackedWeight& p, std::size_t group_index, int lane, std::uint32_t u) {
    std::uint8_t& nib = p.payload[group_index * kNibbleBytes + (lane >> 1)];
    const std::uint8_t low = static_cast<std::uint8_t>(u & 0x0fU);
    nib = static_cast<std::uint8_t>((lane & 1) == 0 ? ((nib & 0xf0U) | low) : ((nib & 0x0fU) | (low << 4)));
    std::uint8_t& hi = p.payload[p.high_plane_offset + group_index * kHighBytes + (lane >> 3)];
    const std::uint8_t bit = static_cast<std::uint8_t>(1U << (lane & 7));
    hi = static_cast<std::uint8_t>(((u >> 4) & 1U) != 0 ? (hi | bit) : (hi & ~bit));
}

void set_scale(qw::PackedWeight& p, std::size_t group_index, std::uint16_t bits) {
    const std::size_t o = p.scale_plane_offset + group_index * 2;
    p.payload[o]     = static_cast<std::uint8_t>(bits & 0xffU);
    p.payload[o + 1] = static_cast<std::uint8_t>(bits >> 8);
}

std::vector<std::uint16_t> exact_scales() {
    std::vector<std::uint16_t> v;
    for (int sign = 0; sign < 2; ++sign) {
        for (int e = -8; e <= 4; ++e) {
            for (int m = 0; m < 4; ++m) {
                v.push_back(static_cast<std::uint16_t>((sign << 15) | ((e + 15) << 10) | (m << 8)));
            }
        }
    }
    return v;
}

std::uint32_t exhaustive_u5(int row, int g, int lane) {
    return static_cast<std::uint32_t>((lane + row * 5 + g * 7) & 31);
}

int signed_of_u5(std::uint32_t u) {
    return (u & 16U) != 0 ? static_cast<int>(u) - 32 : static_cast<int>(u);
}

qw::PackedWeight make_exhaustive_weight(int n, int k, std::vector<std::uint16_t>& scale_of_group) {
    qw::PatternedWeightOptions options;
    qw::PackedWeight packed = qw::make_patterned_weight(QType::Q5G64_F16S, n, k, 1U, options);
    const std::vector<std::uint16_t> scales = exact_scales();
    const int groups = k / kGroup;
    scale_of_group.assign(static_cast<std::size_t>(n) * groups, 0);
    for (int row = 0; row < n; ++row) {
        for (int g = 0; g < groups; ++g) {
            const std::size_t gi = static_cast<std::size_t>(row) * groups + g;
            for (int lane = 0; lane < kGroup; ++lane) { set_u5(packed, gi, lane, exhaustive_u5(row, g, lane)); }
            const std::uint16_t s = scales[static_cast<std::size_t>((row * 37 + g * 11) % static_cast<int>(scales.size()))];
            set_scale(packed, gi, s);
            scale_of_group[gi] = s;
        }
    }
    return packed;
}

qw::PackedWeight make_wild_weight(int n, int k, std::uint32_t seed) {
    qw::PatternedWeightOptions options;
    qw::PackedWeight packed = qw::make_patterned_weight(QType::Q5G64_F16S, n, k, seed, options);
    std::mt19937 rng(seed * 2654435761u + 17u);
    for (std::uint64_t i = 0; i < packed.code_plane_bytes; ++i) {
        packed.payload[i] = static_cast<std::uint8_t>(rng() & 0xffU);
    }
    for (std::uint64_t i = 0; i < packed.high_plane_bytes; ++i) {
        packed.payload[packed.high_plane_offset + i] = static_cast<std::uint8_t>(rng() & 0xffU);
    }
    const std::size_t groups = static_cast<std::size_t>(n) * (k / kGroup);
    for (std::size_t gi = 0; gi < groups; ++gi) {
        const std::uint16_t sign = static_cast<std::uint16_t>((rng() & 1U) << 15);
        const std::uint16_t exp  = static_cast<std::uint16_t>(8 + (rng() % 9));
        const std::uint16_t man  = static_cast<std::uint16_t>(rng() & 0x3ffU);
        set_scale(packed, gi, static_cast<std::uint16_t>(sign | (exp << 10) | man));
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

void run_exhaustive() {
    constexpr int n = 256;
    constexpr int k = 1536;
    std::vector<std::uint16_t> scale_of_group;
    const qw::PackedWeight packed = make_exhaustive_weight(n, k, scale_of_group);

    {
        const std::vector<std::uint16_t> scales = exact_scales();
        std::vector<char> seen(32 * 65536, 0);
        const int groups = k / kGroup;
        for (int row = 0; row < n; ++row) {
            for (int g = 0; g < groups; ++g) {
                const std::uint16_t s = scale_of_group[static_cast<std::size_t>(row) * groups + g];
                for (int lane = 0; lane < kGroup; ++lane) { seen[exhaustive_u5(row, g, lane) * 65536 + s] = 1; }
            }
        }
        int missing = 0;
        for (const std::uint16_t s : scales) {
            for (int u = 0; u < 32; ++u) { missing += seen[u * 65536 + s] ? 0 : 1; }
        }
        if (missing != 0) { fail("exhaustive payload misses " + std::to_string(missing) + " (code, scale) pairs"); }
    }

    std::vector<float> ref(static_cast<std::size_t>(n) * k);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col) {
            ref[static_cast<std::size_t>(row) * k + col] = static_cast<float>(qw::logical_weight_fp64(packed, row, col));
        }
    }
    {
        const int groups = k / kGroup;
        int disagree     = 0;
        for (int row = 0; row < n; row += 7) {
            for (int col = 0; col < k; col += 3) {
                const int g    = col / kGroup;
                const int lane = col % kGroup;
                const std::uint16_t s = scale_of_group[static_cast<std::size_t>(row) * groups + g];
                const float scale = qw::detail::f16_to_f32(s);
                const float want  = static_cast<float>(signed_of_u5(exhaustive_u5(row, g, lane))) * scale;
                if (!(want == ref[static_cast<std::size_t>(row) * k + col])) { ++disagree; }
            }
        }
        if (disagree != 0) { fail("payload writer and fixture decoder disagree on " + std::to_string(disagree) + " samples"); }
    }

    Device dev = upload(packed);
    constexpr int kMaxCols = 16;
    DeviceBuffer dx(static_cast<std::size_t>(k) * kMaxCols * 2);
    DeviceBuffer dout(static_cast<std::size_t>(n) * kMaxCols * 2);
    std::vector<std::uint16_t> hx;
    std::vector<std::uint16_t> hout(static_cast<std::size_t>(n) * kMaxCols);
    cudaStream_t stream = nullptr;

    struct Variant {
        int rows, stages;
    };
    const std::array<Variant, 4> variants{{{16, 1}, {16, 2}, {32, 1}, {32, 2}}};
    long long checked = 0;
    int reported      = 0;
    for (int t = 2; t <= kMaxCols; ++t) {
        const int stride = (t > 8) ? 8 : t;
        for (const Variant v : variants) {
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
                dt::launch_q5_small_t_variant(x, dev.weight, out, stream, v.rows, v.stages);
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
                                const int g = pos / kGroup;
                                std::fprintf(stderr,
                                             "  MISMATCH rows=%d stages=%d T=%d row=%d col=%d u5=0x%02x scale=0x%04x got=%.9g want=%.9g\n",
                                             v.rows, v.stages, t, row, pos, exhaustive_u5(row, g, pos % kGroup),
                                             scale_of_group[static_cast<std::size_t>(row) * (k / kGroup) + g], got, want);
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
    std::printf("part1 one-hot exhaustive: %lld weight observations, %d failing schedule/T cells\n", checked, g_failures);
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

void launch_door(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int t = x.ne[1];
    if (t <= 4) {
        dt::launch_q5_simt_r8_c4(x, w, out, stream);
    } else if (t == 5) {
        dt::launch_q5_simt_r8_c5(x, w, out, stream);
    } else {
        dt::launch_q5_simt_r8_c8(x, w, out, stream);
    }
}

void run_random(const char* label, int n, int k, std::uint32_t seed, bool expect_arm) {
    const qw::PackedWeight packed = make_wild_weight(n, k, seed);
    Device dev                    = upload(packed);
    std::mt19937 rng(seed + 12345u);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    constexpr int kMaxT = 16;
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(k) * kMaxT);
    std::vector<float> xf(xbits.size());
    for (std::size_t i = 0; i < xbits.size(); ++i) {
        xbits[i] = starlight::test::f32_to_bf16(dist(rng));
        xf[i]    = starlight::test::bf16_to_f32(xbits[i]);
    }
    DeviceBuffer dx(xbits.size() * 2);
    dx.copy_from_host(xbits.data(), xbits.size() * 2);
    DeviceBuffer dout(static_cast<std::size_t>(n) * kMaxT * 2);
    DeviceBuffer dmma(static_cast<std::size_t>(n) * kMaxT * 2);
    std::vector<std::uint16_t> hout(static_cast<std::size_t>(n) * kMaxT);
    std::vector<std::uint16_t> hmma(hout.size());
    std::vector<int> rows;
    for (int i = 0; i < 96; ++i) { rows.push_back(static_cast<int>((static_cast<long long>(i) * (n - 1)) / 95)); }
    cudaStream_t stream = nullptr;
    const std::vector<float> wrows = qw::materialize_rows_fp32(packed, rows);

    std::vector<std::uint16_t> full_out(static_cast<std::size_t>(n) * kMaxT);
    {
        Tensor x(dx.p, DType::BF16, {k, kMaxT});
        Tensor out(dout.p, DType::BF16, {n, kMaxT});
        launch_door(x, dev.weight, out, stream);
        starlight::test::cuda_synchronize();
        dout.copy_to_host(full_out.data(), full_out.size() * 2);
    }

    for (int t = 2; t <= kMaxT; ++t) {
        Tensor x(dx.p, DType::BF16, {k, t});
        Tensor out(dout.p, DType::BF16, {n, t});
        dout.fill(0xff);
        launch_door(x, dev.weight, out, stream);
        starlight::test::cuda_synchronize();
        dout.copy_to_host(hout.data(), static_cast<std::size_t>(n) * t * 2);
        if (expect_arm && std::memcmp(hout.data(), full_out.data(), static_cast<std::size_t>(n) * t * 2) != 0) {
            fail(std::string(label) + " T=" + std::to_string(t) + ": columns differ from the T=16 launch (column invariance)");
        }
        std::vector<float> got(static_cast<std::size_t>(n) * t);
        for (std::size_t i = 0; i < got.size(); ++i) { got[i] = starlight::test::bf16_to_f32(hout[i]); }
        const double rel = rel_l2_vs_oracle(wrows, xf, n, k, t, got, rows);
        if (!(rel < 4e-3)) { fail(std::string(label) + " T=" + std::to_string(t) + " relL2=" + std::to_string(rel)); }

        if (expect_arm) {
            Tensor mma(dmma.p, DType::BF16, {n, t});
            dmma.fill(0xff);
            dt::launch_q5_small_t_serve(x, dev.weight, mma, stream);
            starlight::test::cuda_synchronize();
            dmma.copy_to_host(hmma.data(), static_cast<std::size_t>(n) * t * 2);
            if (std::memcmp(hout.data(), hmma.data(), static_cast<std::size_t>(n) * t * 2) != 0) {
                fail(std::string(label) + " T=" + std::to_string(t) +
                     ": the Q5 door did not run the small-T MMA arm (STARLIGHT_Q5_DECODE_MMA off or admission refused)");
            }
        }
        std::printf("part2 %-26s T=%-2d relL2=%.3e%s\n", label, t, rel, expect_arm ? " door==mma" : " (simt door)");
    }
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        run_exhaustive();
        run_random("n3072_k5120_gdn_in", 3072, 5120, 31U, true);
        run_random("n5120_k3072_out", 5120, 3072, 32U, true);
        run_random("n3584_k5120_gate_value", 3584, 5120, 33U, true);
        run_random("n5120_k8704_down", 5120, 8704, 34U, true);
        run_random("n1000_k5120_n_not_x16", 1000, 5120, 35U, false);
        run_random("n1024_k5184_k_not_x512", 1024, 5184, 36U, false);
    } catch (const std::exception& error) {
        std::cerr << "q5 small-T MMA decode cell: " << error.what() << '\n';
        return 1;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAIL") << " q5_small_t_mma_decode (" << g_failures << " failing checks)\n";
    return g_failures == 0 ? 0 : 1;
}
