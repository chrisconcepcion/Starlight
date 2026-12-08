#include "core/tensor.h"
#include "starlight/ops/gdn_input_proj.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;

namespace {

constexpr int kHidden = 5120;
constexpr int kGroup  = 64;
constexpr int kGroups = kHidden / kGroup;
constexpr int kQkRows = 4096;
constexpr int kValueRows = 6144;
constexpr int kZRows = 6144;
constexpr int kParentRows = kValueRows + kZRows;
constexpr int kQueryRows = 2048, kKeyRows = 2048;
constexpr int kChannels = kQueryRows + kKeyRows + kValueRows;
constexpr int kStateSlots = 8;

constexpr std::array<float, 4> kConvTaps{1.0f, 0.5f, -0.25f, 0.125f};

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return uint16_t((u >> 16) | 0x40U);
    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fp16_at(const std::vector<uint16_t>& s, size_t i) {
    __half h;
    uint16_t b = s[i];
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

void hip_check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

std::vector<uint8_t> make_q4_codes(int rows, uint32_t seed) {
    std::vector<uint8_t> codes(size_t(rows) * kGroups * 32, 0);
    uint32_t r = seed;
    for (int row = 0; row < rows; ++row) {
        for (int g = 0; g < kGroups; ++g) {
            uint8_t* out = &codes[(size_t(row) * kGroups + g) * 32];
            for (int j = 0; j < 64; ++j) {
                r = r * 1664525U + 1013904223U;
                const uint8_t u = uint8_t((r >> 16) & 15);
                if (j & 1) out[j >> 1] |= uint8_t(u << 4);
                else       out[j >> 1] |= u;
            }
        }
    }
    return codes;
}

void make_q5_codes(int rows, uint32_t seed, std::vector<uint8_t>& low, std::vector<uint8_t>& high) {
    low.assign(size_t(rows) * kGroups * 32, 0);
    high.assign(size_t(rows) * kGroups * 8, 0);
    uint32_t r = seed;
    for (int row = 0; row < rows; ++row) {
        for (int g = 0; g < kGroups; ++g) {
            uint8_t* lo = &low[(size_t(row) * kGroups + g) * 32];
            uint8_t* hi = &high[(size_t(row) * kGroups + g) * 8];
            for (int j = 0; j < 64; ++j) {
                r = r * 1664525U + 1013904223U;
                const uint8_t u = uint8_t((r >> 16) & 31);
                if (j & 1) lo[j >> 1] |= uint8_t((u & 15) << 4);
                else       lo[j >> 1] |= uint8_t(u & 15);
                if (u & 16) hi[j >> 3] |= uint8_t(1u << (j & 7));
            }
        }
    }
}

int q4_at(const uint8_t* p, int i) {
    const uint8_t b = p[i >> 1];
    const unsigned u = (i & 1) ? (b >> 4) : (b & 15);
    return (u & 8) ? int(u) - 16 : int(u);
}

int q5_at(const uint8_t* lo, const uint8_t* hi, int i) {
    const uint8_t b = lo[i >> 1];
    const unsigned l = (i & 1) ? (b >> 4) : (b & 15);
    const unsigned h = (hi[i >> 3] >> (i & 7)) & 1;
    const unsigned u = l | (h << 4);
    return (u & 16) ? int(u) - 32 : int(u);
}

std::vector<uint16_t> make_scales(int rows, uint32_t seed) {
    std::vector<uint16_t> scales(size_t(rows) * kGroups);
    uint32_t r = seed;
    for (size_t i = 0; i < scales.size(); ++i) {
        r = r * 1664525U + 1013904223U;
        const float value = 0.004f + float(r % 4096U) / 100000.0f;
        __half h = __float2half(value);
        std::memcpy(&scales[i], &h, 2);
    }
    return scales;
}

double reference_row_q4(const std::vector<uint8_t>& codes, const std::vector<uint16_t>& scales,
                        int row, const std::vector<float>& x_column) {
    long double acc = 0.0L;
    for (int g = 0; g < kGroups; ++g) {
        const float scale = fp16_at(scales, size_t(row) * kGroups + g);
        const uint8_t* group = &codes[(size_t(row) * kGroups + g) * 32];
        for (int j = 0; j < 64; ++j) {
            const int signed_code = q4_at(group, j);
            acc += static_cast<long double>(signed_code) * static_cast<long double>(scale) *
                   static_cast<long double>(x_column[size_t(g) * kGroup + j]);
        }
    }
    return double(acc);
}

double reference_row_q5(const std::vector<uint8_t>& low, const std::vector<uint8_t>& high,
                        const std::vector<uint16_t>& scales, int row,
                        const std::vector<float>& x_column) {
    long double acc = 0.0L;
    for (int g = 0; g < kGroups; ++g) {
        const float scale = fp16_at(scales, size_t(row) * kGroups + g);
        const uint8_t* lo = &low[(size_t(row) * kGroups + g) * 32];
        const uint8_t* hi = &high[(size_t(row) * kGroups + g) * 8];
        for (int j = 0; j < 64; ++j) {
            const int signed_code = q5_at(lo, hi, j);
            acc += static_cast<long double>(signed_code) * static_cast<long double>(scale) *
                   static_cast<long double>(x_column[size_t(g) * kGroup + j]);
        }
    }
    return double(acc);
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

int compare_rows(const std::string& label, const std::vector<uint16_t>& actual,
                 const std::vector<double>& expected, double atol, double rtol) {
    int bad = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double got = bf16_to_f32(actual[i]);
        if (!(std::abs(got - expected[i]) <= atol + rtol * std::abs(expected[i]))) {
            if (bad < 4) {
                std::cout << label << " index " << i << ": got " << got << " expected "
                          << expected[i] << "\n";
            }
            ++bad;
        }
    }
    if (bad) { std::cout << label << ": " << bad << " mismatching element(s)\n"; }
    return bad ? 1 : 0;
}

struct Device {
    uint16_t* x = nullptr;
    uint8_t* q4 = nullptr;
    uint16_t* s4 = nullptr;
    uint8_t* q5 = nullptr;
    uint8_t* q5h = nullptr;
    uint16_t* s5 = nullptr;
    uint16_t* conv_w = nullptr;
    uint16_t* states = nullptr;
    int32_t* slots = nullptr;
    uint16_t* record = nullptr;
    uint16_t* query = nullptr;
    uint16_t* key = nullptr;
    uint16_t* value = nullptr;
    uint16_t* z = nullptr;
    void free_all() {
        hipFree(x); hipFree(q4); hipFree(s4); hipFree(q5); hipFree(q5h); hipFree(s5);
        hipFree(conv_w); hipFree(states); hipFree(slots); hipFree(record); hipFree(query);
        hipFree(key); hipFree(value); hipFree(z);
    }
    ~Device() { free_all(); }
};

template <class T>
T* alloc(std::size_t elements) {
    T* p = nullptr;
    hip_check(hipMalloc(&p, elements * sizeof(T)), "hipMalloc");
    return p;
}

int run_width(int width, const std::array<float, 4>& taps) {
    const std::string tag = "conv_record width " + std::to_string(width) +
                      " taps " + std::to_string(taps[0]) + "," + std::to_string(taps[1]) + "," +
                      std::to_string(taps[2]) + "," + std::to_string(taps[3]);
    const std::size_t columns = size_t(width);

    const std::vector<uint8_t> q4_codes = make_q4_codes(kQkRows, 0x409u);
    const std::vector<uint16_t> q4_scales = make_scales(kQkRows, 0x445u);
    std::vector<uint8_t> q5_low, q5_high;
    make_q5_codes(kParentRows, 0x517u, q5_low, q5_high);
    const std::vector<uint16_t> q5_scales = make_scales(kParentRows, 0x553u);

    std::vector<float> x_host(columns * size_t(kHidden));
    for (size_t c = 0; c < columns; ++c) {
        for (int k = 0; k < kHidden; ++k) {
            x_host[c * size_t(kHidden) + size_t(k)] =
                float(((k * 7 + int(c) * 13) % 251) - 125) / 256.0f;
        }
    }
    std::vector<uint16_t> x_bits(x_host.size());
    for (size_t i = 0; i < x_host.size(); ++i) { x_bits[i] = f32_to_bf16(x_host[i]); }

    std::vector<uint16_t> conv_bits(size_t(kChannels) * 4);
    for (int channel = 0; channel < kChannels; ++channel) {
        for (int tap = 0; tap < 4; ++tap) {
            conv_bits[size_t(tap) * size_t(kChannels) + size_t(channel)] =
                f32_to_bf16(taps[size_t(tap)]);
        }
    }
    std::vector<uint16_t> state_bits(size_t(kChannels) * 3 * kStateSlots, 0);
    std::vector<int32_t> slot{0};

    Device d;
    d.x = alloc<uint16_t>(x_bits.size());
    d.q4 = alloc<uint8_t>(q4_codes.size());
    d.s4 = alloc<uint16_t>(q4_scales.size());
    d.q5 = alloc<uint8_t>(q5_low.size());
    d.q5h = alloc<uint8_t>(q5_high.size());
    d.s5 = alloc<uint16_t>(q5_scales.size());
    d.conv_w = alloc<uint16_t>(conv_bits.size());
    d.states = alloc<uint16_t>(state_bits.size());
    d.slots = alloc<int32_t>(1);
    d.record = alloc<uint16_t>(size_t(kChannels) * columns);
    d.query = alloc<uint16_t>(size_t(kQueryRows) * columns);
    d.key = alloc<uint16_t>(size_t(kKeyRows) * columns);
    d.value = alloc<uint16_t>(size_t(kValueRows) * columns);
    d.z = alloc<uint16_t>(size_t(kZRows) * columns);
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
        kQueryRows, kKeyRows, kValueRows, 1, width, width);

    hip_check(hipMemcpy(d.x, x_bits.data(), x_bits.size() * 2, hipMemcpyHostToDevice), "copy x");
    hip_check(hipMemcpy(d.q4, q4_codes.data(), q4_codes.size(), hipMemcpyHostToDevice), "copy q4 codes");
    hip_check(hipMemcpy(d.s4, q4_scales.data(), q4_scales.size() * 2, hipMemcpyHostToDevice), "copy q4 scales");
    hip_check(hipMemcpy(d.q5, q5_low.data(), q5_low.size(), hipMemcpyHostToDevice), "copy q5 low");
    hip_check(hipMemcpy(d.q5h, q5_high.data(), q5_high.size(), hipMemcpyHostToDevice), "copy q5 high");
    hip_check(hipMemcpy(d.s5, q5_scales.data(), q5_scales.size() * 2, hipMemcpyHostToDevice), "copy q5 scales");
    hip_check(hipMemcpy(d.conv_w, conv_bits.data(), conv_bits.size() * 2, hipMemcpyHostToDevice), "copy conv weight");
    hip_check(hipMemcpy(d.states, state_bits.data(), state_bits.size() * 2, hipMemcpyHostToDevice), "copy states");
    hip_check(hipMemcpy(d.slots, slot.data(), sizeof(int32_t), hipMemcpyHostToDevice), "copy slot");
    for (uint16_t* p : {d.record, d.query, d.key, d.value, d.z}) {
        const std::size_t elements =
            (p == d.record) ? size_t(kChannels) * columns
            : (p == d.query) ? size_t(kQueryRows) * columns
            : (p == d.key) ? size_t(kKeyRows) * columns
            : (p == d.value) ? size_t(kValueRows) * columns
                             : size_t(kZRows) * columns;
        hip_check(hipMemset(p, 0, elements * 2), "zero output");
    }

    Weight w4{};
    w4.qtype = QType::Q4G64_F16S;
    w4.layout = QuantLayout::RowSplit;
    w4.group = w4.group_size = kGroup;
    w4.scale_dtype = DType::FP16;
    w4.ndim = 2;
    w4.n = kQkRows; w4.k = kHidden;
    w4.shape[0] = kQkRows; w4.shape[1] = kHidden;
    w4.padded_shape[0] = kQkRows; w4.padded_shape[1] = kHidden;
    w4.qdata = d.q4;
    w4.scales = d.s4;

    Weight w5{};
    w5.qtype = QType::Q5G64_F16S;
    w5.layout = QuantLayout::RowSplit;
    w5.group = w5.group_size = kGroup;
    w5.scale_dtype = DType::FP16;
    w5.ndim = 2;
    w5.n = kParentRows; w5.k = kHidden;
    w5.shape[0] = kParentRows; w5.shape[1] = kHidden;
    w5.padded_shape[0] = kParentRows; w5.padded_shape[1] = kHidden;
    w5.qdata = d.q5;
    w5.qhigh = d.q5h;
    w5.high_plane_bytes = q5_high.size();
    w5.scales = d.s5;

    Tensor x(d.x, DType::BF16, {kHidden, width, 1});
    Tensor conv_weight(d.conv_w, DType::BF16, {kChannels, 4});
    Tensor conv_states(d.states, DType::BF16, {kChannels, 3, kStateSlots, 1});
    Tensor valid_columns{};
    Tensor initial_state_slots(d.slots, DType::I32, {1, 1, 1, 1});
    Tensor conv_record(d.record, DType::BF16, {kChannels, width, 1});
    Tensor query(d.query, DType::BF16, {kQueryRows, width, 1});
    Tensor key(d.key, DType::BF16, {kKeyRows, width, 1});
    Tensor value(d.value, DType::BF16, {kValueRows, width, 1});
    Tensor z(d.z, DType::BF16, {kZRows, width, 1});
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    ops::gdn_input_proj_conv_record(x, w4, w5, conv_weight, conv_states, valid_columns,
                                    initial_state_slots, conv_record, query, key, value, z,
                                    workspace, nullptr);
    hip_check(hipDeviceSynchronize(), "synchronize after conv_record");

    std::vector<uint16_t> got_record(size_t(kChannels) * columns), got_query(size_t(kQueryRows) * columns),
        got_key(size_t(kKeyRows) * columns), got_value(size_t(kValueRows) * columns),
        got_z(size_t(kZRows) * columns);
    hip_check(hipMemcpy(got_record.data(), d.record, got_record.size() * 2, hipMemcpyDeviceToHost), "read record");
    hip_check(hipMemcpy(got_query.data(), d.query, got_query.size() * 2, hipMemcpyDeviceToHost), "read query");
    hip_check(hipMemcpy(got_key.data(), d.key, got_key.size() * 2, hipMemcpyDeviceToHost), "read key");
    hip_check(hipMemcpy(got_value.data(), d.value, got_value.size() * 2, hipMemcpyDeviceToHost), "read value");
    hip_check(hipMemcpy(got_z.data(), d.z, got_z.size() * 2, hipMemcpyDeviceToHost), "read z");

    std::vector<std::vector<float>> x_columns(columns, std::vector<float>(kHidden));
    for (size_t c = 0; c < columns; ++c) {
        for (int k = 0; k < kHidden; ++k) {
            x_columns[c][size_t(k)] = bf16_to_f32(x_bits[c * size_t(kHidden) + size_t(k)]);
        }
    }
    std::vector<double> projected(size_t(kChannels) * columns);
    for (int row = 0; row < kChannels; ++row) {
        for (size_t c = 0; c < columns; ++c) {
            double value_ref = (row < kQkRows)
                ? reference_row_q4(q4_codes, q4_scales, row, x_columns[c])
                : reference_row_q5(q5_low, q5_high, q5_scales, row - kQkRows, x_columns[c]);
            projected[size_t(row) * columns + c] = value_ref;
        }
    }
    std::vector<double> expected_z(size_t(kZRows) * columns);
    for (int row = 0; row < kZRows; ++row) {
        for (size_t c = 0; c < columns; ++c) {
            expected_z[size_t(row) * columns + c] =
                reference_row_q5(q5_low, q5_high, q5_scales, kValueRows + row, x_columns[c]);
        }
    }

    int failures = 0;
    const auto at = [](int channel, int t, int rows) { return size_t(channel) + size_t(rows) * size_t(t); };

    std::vector<double> expected_record(size_t(kChannels) * columns);
    for (int row = 0; row < kChannels; ++row) {
        for (int t = 0; t < width; ++t) {
            expected_record[at(row, t, kChannels)] = projected[size_t(row) * columns + size_t(t)];
        }
    }
    failures += compare_rows(tag + ": conv_record holds the projection column", got_record,
                             expected_record, 1.0 / 128.0, 1.0 / 256.0);

    std::vector<double> projected_bf16(projected.size());
    for (std::size_t i = 0; i < projected.size(); ++i) {
        projected_bf16[i] = double(bf16_to_f32(f32_to_bf16(float(projected[i]))));
    }
    const auto plane_expect = [&](int first_channel, int plane_rows) {
        std::vector<double> plane(size_t(plane_rows) * columns, 0.0);
        for (int row = 0; row < plane_rows; ++row) {
            const int channel = first_channel + row;
            for (int t = 0; t < width; ++t) {
                double acc = 0.0;
                for (int lag = 0; lag < 4; ++lag) {
                    const int src = t - lag;
                    if (src >= 0) {
                        acc += projected_bf16[size_t(channel) * columns + size_t(src)] *
                               double(taps[size_t(3 - lag)]);
                    }
                }
                plane[size_t(row) + size_t(plane_rows) * size_t(t)] = silu(acc);
            }
        }
        return plane;
    };
    const std::vector<double> expected_query = plane_expect(0, kQueryRows);
    const std::vector<double> expected_key = plane_expect(kQueryRows, kKeyRows);
    const std::vector<double> expected_value = plane_expect(kQkRows, kValueRows);
    failures += compare_rows(tag + ": query rows are the convolved head", got_query,
                             expected_query, 1.0 / 128.0, 1.0 / 128.0);
    failures += compare_rows(tag + ": key rows are the next plane", got_key, expected_key,
                             1.0 / 128.0, 1.0 / 128.0);
    failures += compare_rows(tag + ": value rows are the third plane", got_value, expected_value,
                             1.0 / 128.0, 1.0 / 128.0);

    std::vector<double> expected_z_flat(size_t(kZRows) * columns);
    for (int row = 0; row < kZRows; ++row) {
        for (int t = 0; t < width; ++t) {
            expected_z_flat[at(row, t, kZRows)] = expected_z[size_t(row) * columns + size_t(t)];
        }
    }
    failures += compare_rows(tag + ": z is projected, not convolved", got_z, expected_z_flat,
                             1.0 / 128.0, 1.0 / 256.0);

    std::vector<double> mutant = plane_expect(kQkRows + 1, kValueRows);
    const int mutant_mismatches =
        compare_rows(tag + ": mutant, the value plane one channel off (this MUST report mismatches)",
                     got_value, mutant, 1.0 / 128.0, 1.0 / 128.0);
    if (mutant_mismatches == 0) {
        std::cout << tag << ": FALSIFIER FAILED - the value plane one row off was accepted, "
                     "so this cell cannot see the row offset\n";
        ++failures;
    }

    return failures;
}

std::vector<float> read_back_probe(const uint16_t* device, std::size_t elements) {
    std::vector<uint16_t> bits(elements);
    hip_check(hipMemcpy(bits.data(), device, elements * 2, hipMemcpyDeviceToHost), "probe readback");
    std::vector<float> values(elements);
    for (std::size_t i = 0; i < elements; ++i) { values[i] = bf16_to_f32(bits[i]); }
    return values;
}

int probe_query_layout() {
    constexpr int width = 4;
    const std::size_t columns = size_t(width);
    const std::vector<uint8_t> q4_codes = make_q4_codes(kQkRows, 0x409u);
    const std::vector<uint16_t> q4_scales = make_scales(kQkRows, 0x445u);
    std::vector<uint8_t> q5_low, q5_high;
    make_q5_codes(kParentRows, 0x517u, q5_low, q5_high);
    const std::vector<uint16_t> q5_scales = make_scales(kParentRows, 0x553u);

    std::vector<uint16_t> x_bits(columns * size_t(kHidden));
    for (size_t c = 0; c < columns; ++c) {
        for (int k = 0; k < kHidden; ++k) {
            x_bits[c * size_t(kHidden) + size_t(k)] =
                f32_to_bf16(float(((k * 7 + int(c) * 13) % 251) - 125) / 256.0f);
        }
    }
    std::vector<uint16_t> conv_bits(size_t(kChannels) * 4, 0);
    for (int tap = 0; tap < 4; ++tap) {
        for (int channel = 0; channel < kChannels; ++channel) {
            conv_bits[size_t(tap) * size_t(kChannels) + size_t(channel)] =
                f32_to_bf16(kConvTaps[size_t(tap)]);
        }
    }

    Device d;
    d.x = alloc<uint16_t>(x_bits.size());
    d.q4 = alloc<uint8_t>(q4_codes.size());
    d.s4 = alloc<uint16_t>(q4_scales.size());
    d.q5 = alloc<uint8_t>(q5_low.size());
    d.q5h = alloc<uint8_t>(q5_high.size());
    d.s5 = alloc<uint16_t>(q5_scales.size());
    d.conv_w = alloc<uint16_t>(conv_bits.size());
    d.states = alloc<uint16_t>(size_t(kChannels) * 3 * kStateSlots);
    d.slots = alloc<int32_t>(1);
    d.record = alloc<uint16_t>(size_t(kChannels) * columns);
    d.query = alloc<uint16_t>(size_t(kQueryRows) * columns);
    d.key = alloc<uint16_t>(size_t(kKeyRows) * columns);
    d.value = alloc<uint16_t>(size_t(kValueRows) * columns);
    d.z = alloc<uint16_t>(size_t(kZRows) * columns);
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
        kQueryRows, kKeyRows, kValueRows, 1, width, width);
    hip_check(hipMemcpy(d.x, x_bits.data(), x_bits.size() * 2, hipMemcpyHostToDevice), "copy x");
    hip_check(hipMemcpy(d.q4, q4_codes.data(), q4_codes.size(), hipMemcpyHostToDevice), "copy q4");
    hip_check(hipMemcpy(d.s4, q4_scales.data(), q4_scales.size() * 2, hipMemcpyHostToDevice), "copy s4");
    hip_check(hipMemcpy(d.q5, q5_low.data(), q5_low.size(), hipMemcpyHostToDevice), "copy q5");
    hip_check(hipMemcpy(d.q5h, q5_high.data(), q5_high.size(), hipMemcpyHostToDevice), "copy q5h");
    hip_check(hipMemcpy(d.s5, q5_scales.data(), q5_scales.size() * 2, hipMemcpyHostToDevice), "copy s5");
    hip_check(hipMemcpy(d.conv_w, conv_bits.data(), conv_bits.size() * 2, hipMemcpyHostToDevice), "copy cw");
    hip_check(hipMemset(d.states, 0, size_t(kChannels) * 3 * kStateSlots * 2), "zero states");
    const std::array<int32_t, 1> slot{0};
    hip_check(hipMemcpy(d.slots, slot.data(), sizeof(int32_t), hipMemcpyHostToDevice), "copy slot");
    const std::array<std::pair<uint16_t*, std::size_t>, 5> outs{{
        {d.record, size_t(kChannels) * columns}, {d.query, size_t(kQueryRows) * columns},
        {d.key, size_t(kKeyRows) * columns}, {d.value, size_t(kValueRows) * columns},
        {d.z, size_t(kZRows) * columns}}};
    for (const auto& [pointer, elements] : outs) {
        hip_check(hipMemset(pointer, 0, elements * 2), "zero out");
    }

    Weight w4{};
    w4.qtype = QType::Q4G64_F16S; w4.layout = QuantLayout::RowSplit;
    w4.group = w4.group_size = kGroup; w4.scale_dtype = DType::FP16; w4.ndim = 2;
    w4.n = kQkRows; w4.k = kHidden;
    w4.shape[0] = kQkRows; w4.shape[1] = kHidden;
    w4.padded_shape[0] = kQkRows; w4.padded_shape[1] = kHidden;
    w4.qdata = d.q4; w4.scales = d.s4;
    Weight w5{};
    w5.qtype = QType::Q5G64_F16S; w5.layout = QuantLayout::RowSplit;
    w5.group = w5.group_size = kGroup; w5.scale_dtype = DType::FP16; w5.ndim = 2;
    w5.n = kParentRows; w5.k = kHidden;
    w5.shape[0] = kParentRows; w5.shape[1] = kHidden;
    w5.padded_shape[0] = kParentRows; w5.padded_shape[1] = kHidden;
    w5.qdata = d.q5; w5.qhigh = d.q5h; w5.high_plane_bytes = q5_high.size(); w5.scales = d.s5;

    Tensor x(d.x, DType::BF16, {kHidden, width, 1});
    Tensor conv_weight(d.conv_w, DType::BF16, {kChannels, 4});
    Tensor conv_states(d.states, DType::BF16, {kChannels, 3, kStateSlots, 1});
    Tensor valid_columns{};
    Tensor initial_state_slots(d.slots, DType::I32, {1, 1, 1, 1});
    Tensor conv_record(d.record, DType::BF16, {kChannels, width, 1});
    Tensor query(d.query, DType::BF16, {kQueryRows, width, 1});
    Tensor key(d.key, DType::BF16, {kKeyRows, width, 1});
    Tensor value(d.value, DType::BF16, {kValueRows, width, 1});
    Tensor z(d.z, DType::BF16, {kZRows, width, 1});
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));
    ops::gdn_input_proj_conv_record(x, w4, w5, conv_weight, conv_states, valid_columns,
                                    initial_state_slots, conv_record, query, key, value, z,
                                    workspace, nullptr);
    hip_check(hipDeviceSynchronize(), "probe synchronize");

    const std::vector<float> got_query = read_back_probe(d.query, size_t(kQueryRows) * columns);
    const std::vector<float> got_record = read_back_probe(d.record, size_t(kChannels) * columns);

    std::vector<double> conv_expected(size_t(kChannels) * columns, 0.0);
    for (int channel = 0; channel < kChannels; ++channel) {
        for (int t = 0; t < width; ++t) {
            double acc = 0.0;
            for (int tap = 0; tap < 4; ++tap) {
                const int src = t - tap;
                if (src >= 0) {
                    acc += double(got_record[size_t(channel) + size_t(kChannels) * size_t(src)]) *
                           double(kConvTaps[size_t(tap)]);
                }
            }
            conv_expected[size_t(channel) * columns + size_t(t)] = silu(acc);
        }
    }

    auto silu_inv = [](double y) {
        double lo = -60.0, hi = 60.0;
        for (int it = 0; it < 200; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (silu(mid) < y) lo = mid; else hi = mid;
        }
        return 0.5 * (lo + hi);
    };
    std::vector<double> r(4), xin(4);
    for (int t = 0; t < 4; ++t) {
        r[t] = double(got_record[size_t(0) + size_t(kChannels) * size_t(t)]);
        xin[t] = silu_inv(double(got_query[size_t(0) + size_t(kQueryRows) * size_t(t)]));
    }
    std::cout << "probe raw query channel 0 (t=0..3): "<< got_query[0] << " " << got_query[kQueryRows] << " " << got_query[2*kQueryRows] << " " << got_query[3*kQueryRows] << "\n";
    std::cout << "probe record channel 0: " << r[0] << " " << r[1] << " " << r[2] << " " << r[3] << "\n";
    std::cout << "probe silu^-1(query channel 0): " << xin[0] << " " << xin[1] << " " << xin[2] << " " << xin[3] << "\n";
    const double w3 = xin[0] / r[0];
    const double w2 = (xin[1] - w3 * r[1]) / r[0];
    const double w1 = (xin[2] - w2 * r[1] - w3 * r[2]) / r[0];
    const double w0 = (xin[3] - w1 * r[1] - w2 * r[2] - w3 * r[3]) / r[0];
    std::cout << "recovered conv weight columns 0,1,2,3 for channel 0: " << w0 << " " << w1 << " "
              << w2 << " " << w3 << "  (the fixture wrote 1, 0.5, -0.25, 0.125 at columns 0,1,2,3)\n";

    struct Mapping { const char* name; int channel_shift; int index_mode; int tap_reverse; };
    const std::vector<Mapping> candidates{
        {"query = channels 0..2047, channel-fastest index", 0, 0, 0},
        {"query = channels 0..2047, column-fastest index", 0, 1, 0},
        {"query = channels 2048..4095 (shifted planes)", 2048, 0, 0},
        {"query = channels 4096..6143 (value head first)", 4096, 0, 0},
    };
    int bad = 0; 
    for (const auto& candidate : candidates) {
        int mismatches = 0;
        for (int channel = 0; channel < kQueryRows; ++channel) {
            for (int t = 0; t < width; ++t) {
                const size_t got_index = candidate.index_mode == 0
                    ? size_t(channel) + size_t(kQueryRows) * size_t(t)
                    : size_t(t) * size_t(kQueryRows) + size_t(channel);
                const double want = conv_expected[size_t(channel + candidate.channel_shift) * columns + size_t(t)];
                if (std::abs(double(got_query[got_index]) - want) > 1.0 / 32.0 + 1.0 / 32.0 * std::abs(want)) {
                    ++mismatches;
                }
            }
        }
        std::cout << "probe: " << candidate.name << " -> " << mismatches << " mismatches\n";
    }
    return bad;
}

}

int run_delta_case(int width, int conv_column) {
    const std::string tag = "delta conv weight column " + std::to_string(conv_column) +
                            ", width " + std::to_string(width);
    std::array<float, 4> taps{0.0f, 0.0f, 0.0f, 0.0f};
    taps[size_t(conv_column)] = 1.0f;
    const int lag = 3 - conv_column;

    const std::size_t columns = size_t(width);
    const std::vector<uint8_t> q4_codes = make_q4_codes(kQkRows, 0x409u);
    const std::vector<uint16_t> q4_scales = make_scales(kQkRows, 0x445u);
    std::vector<uint8_t> q5_low, q5_high;
    make_q5_codes(kParentRows, 0x517u, q5_low, q5_high);
    const std::vector<uint16_t> q5_scales = make_scales(kParentRows, 0x553u);

    std::vector<uint16_t> x_bits(columns * size_t(kHidden));
    for (size_t c = 0; c < columns; ++c) {
        for (int k = 0; k < kHidden; ++k) {
            x_bits[c * size_t(kHidden) + size_t(k)] =
                f32_to_bf16(float(((k * 7 + int(c) * 13) % 251) - 125) / 256.0f);
        }
    }
    std::vector<uint16_t> conv_bits(size_t(kChannels) * 4);
    for (int tap = 0; tap < 4; ++tap) {
        for (int channel = 0; channel < kChannels; ++channel) {
            conv_bits[size_t(tap) * size_t(kChannels) + size_t(channel)] =
                f32_to_bf16(taps[size_t(tap)]);
        }
    }

    Device d;
    d.x = alloc<uint16_t>(x_bits.size());
    d.q4 = alloc<uint8_t>(q4_codes.size());
    d.s4 = alloc<uint16_t>(q4_scales.size());
    d.q5 = alloc<uint8_t>(q5_low.size());
    d.q5h = alloc<uint8_t>(q5_high.size());
    d.s5 = alloc<uint16_t>(q5_scales.size());
    d.conv_w = alloc<uint16_t>(conv_bits.size());
    d.states = alloc<uint16_t>(size_t(kChannels) * 3 * kStateSlots);
    d.slots = alloc<int32_t>(1);
    d.record = alloc<uint16_t>(size_t(kChannels) * columns);
    d.query = alloc<uint16_t>(size_t(kQueryRows) * columns);
    d.key = alloc<uint16_t>(size_t(kKeyRows) * columns);
    d.value = alloc<uint16_t>(size_t(kValueRows) * columns);
    d.z = alloc<uint16_t>(size_t(kZRows) * columns);
    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
        kQueryRows, kKeyRows, kValueRows, 1, width, width);

    hip_check(hipMemcpy(d.x, x_bits.data(), x_bits.size() * 2, hipMemcpyHostToDevice), "copy x");
    hip_check(hipMemcpy(d.q4, q4_codes.data(), q4_codes.size(), hipMemcpyHostToDevice), "copy codes");
    hip_check(hipMemcpy(d.s4, q4_scales.data(), q4_scales.size() * 2, hipMemcpyHostToDevice), "copy scales");
    hip_check(hipMemcpy(d.q5, q5_low.data(), q5_low.size(), hipMemcpyHostToDevice), "copy q5 low");
    hip_check(hipMemcpy(d.q5h, q5_high.data(), q5_high.size(), hipMemcpyHostToDevice), "copy q5 high");
    hip_check(hipMemcpy(d.s5, q5_scales.data(), q5_scales.size() * 2, hipMemcpyHostToDevice), "copy q5 scales");
    hip_check(hipMemcpy(d.conv_w, conv_bits.data(), conv_bits.size() * 2, hipMemcpyHostToDevice), "copy conv weight");
    hip_check(hipMemset(d.states, 0, size_t(kChannels) * 3 * kStateSlots * 2), "zero states");
    const std::array<int32_t, 1> slot{0};
    hip_check(hipMemcpy(d.slots, slot.data(), sizeof(int32_t), hipMemcpyHostToDevice), "copy slot");
    const std::array<std::pair<uint16_t*, std::size_t>, 5> outs{{
        {d.record, size_t(kChannels) * columns}, {d.query, size_t(kQueryRows) * columns},
        {d.key, size_t(kKeyRows) * columns}, {d.value, size_t(kValueRows) * columns},
        {d.z, size_t(kZRows) * columns}}};
    for (const auto& [pointer, elements] : outs) {
        hip_check(hipMemset(pointer, 0, elements * 2), "zero output");
    }

    Weight w4{};
    w4.qtype = QType::Q4G64_F16S; w4.layout = QuantLayout::RowSplit;
    w4.group = w4.group_size = kGroup; w4.scale_dtype = DType::FP16; w4.ndim = 2;
    w4.n = kQkRows; w4.k = kHidden;
    w4.shape[0] = kQkRows; w4.shape[1] = kHidden;
    w4.padded_shape[0] = kQkRows; w4.padded_shape[1] = kHidden;
    w4.qdata = d.q4; w4.scales = d.s4;
    Weight w5{};
    w5.qtype = QType::Q5G64_F16S; w5.layout = QuantLayout::RowSplit;
    w5.group = w5.group_size = kGroup; w5.scale_dtype = DType::FP16; w5.ndim = 2;
    w5.n = kParentRows; w5.k = kHidden;
    w5.shape[0] = kParentRows; w5.shape[1] = kHidden;
    w5.padded_shape[0] = kParentRows; w5.padded_shape[1] = kHidden;
    w5.qdata = d.q5; w5.qhigh = d.q5h; w5.high_plane_bytes = q5_high.size(); w5.scales = d.s5;

    Tensor x(d.x, DType::BF16, {kHidden, width, 1});
    Tensor conv_weight(d.conv_w, DType::BF16, {kChannels, 4});
    Tensor conv_states(d.states, DType::BF16, {kChannels, 3, kStateSlots, 1});
    Tensor valid_columns{};
    Tensor initial_state_slots(d.slots, DType::I32, {1, 1, 1, 1});
    Tensor conv_record(d.record, DType::BF16, {kChannels, width, 1});
    Tensor query(d.query, DType::BF16, {kQueryRows, width, 1});
    Tensor key(d.key, DType::BF16, {kKeyRows, width, 1});
    Tensor value(d.value, DType::BF16, {kValueRows, width, 1});
    Tensor z(d.z, DType::BF16, {kZRows, width, 1});
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));
    ops::gdn_input_proj_conv_record(x, w4, w5, conv_weight, conv_states, valid_columns,
                                    initial_state_slots, conv_record, query, key, value, z,
                                    workspace, nullptr);
    hip_check(hipDeviceSynchronize(), "delta case synchronize");

    const std::vector<float> record_values = read_back_probe(d.record, size_t(kChannels) * columns);
    const std::vector<float> query_values = read_back_probe(d.query, size_t(kQueryRows) * columns);
    const std::vector<float> value_values = read_back_probe(d.value, size_t(kValueRows) * columns);

    int failures = 0;
    int mismatches = 0;
    for (int row = 0; row < kQueryRows; ++row) {
        for (int t = 0; t < width; ++t) {
            const double src = (t - lag >= 0)
                ? double(record_values[size_t(row) + size_t(kChannels) * size_t(t - lag)])
                : 0.0;
            const double want = silu(src);
            const double got = double(query_values[size_t(row) + size_t(kQueryRows) * size_t(t)]);
            if (std::abs(got - want) > 1.0 / 128.0 + 1.0 / 128.0 * std::abs(want)) { ++mismatches; }
        }
    }
    if (mismatches) {
        std::cout << tag << ": " << mismatches << " of " << size_t(kQueryRows) * columns
                  << " query elements do not equal silu(record[t-" << lag << "])\n";
        ++failures;
    }
    int value_mismatches = 0;
    for (int row = 0; row < kValueRows; ++row) {
        for (int t = 0; t < width; ++t) {
            const double src = (t - lag >= 0)
                ? double(record_values[size_t(kQkRows + row) + size_t(kChannels) * size_t(t - lag)])
                : 0.0;
            const double want = silu(src);
            const double got = double(value_values[size_t(row) + size_t(kValueRows) * size_t(t)]);
            if (std::abs(got - want) > 1.0 / 128.0 + 1.0 / 128.0 * std::abs(want)) { ++value_mismatches; }
        }
    }
    if (value_mismatches) {
        std::cout << tag << ": " << value_mismatches << " value elements do not equal "
                     "silu(record[channel, t-" << lag << "])\n";
        ++failures;
    }
    return failures;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--probe") {
        return probe_query_layout();
    }
    int failures = 0;
    for (const int conv_column : {0, 1, 2, 3}) {
        const int case_failures = run_delta_case(4, conv_column);
        std::cout << (case_failures ? "RED   " : "GREEN ") << "X063 delta conv weight column "
                  << conv_column << "\n";
        failures += case_failures;
    }
    for (const int width : {2, 8, 16}) {
        const int case_failures = run_width(width, kConvTaps);
        std::cout << (case_failures ? "RED   " : "GREEN ") << "X063 conv_record width " << width
                  << "\n";
        failures += case_failures;
    }
    if (failures) {
        std::cout << "X063 RED: " << failures << " failing case(s) in the record arm\n";
        return 1;
    }
    std::cout << "X063 GREEN: gdn_input_proj_conv_record (Q4 q/k [4096,5120] + Q5 value/z "
                 "[12288,5120], batch 1, widths 2, 8 and 16): the record column and z match the host "
                 "oracle from the same codes and scales, the four delta cases name the lag the shipped "
                 "arm applies, and the row-offset mutant is refused\n";
    return 0;
}
