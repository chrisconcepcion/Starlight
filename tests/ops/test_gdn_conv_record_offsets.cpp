#include "starlight/ops/gdn_input_proj.h"

#include "ops/input_projection_test_common.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;
using namespace starlight::test::input_projection;

namespace {

constexpr ReductionCriterion kRecordCriterion{1.0 / 128.0, 1.0 / 256.0, 2.0 / 128.0};

constexpr std::int32_t kHidden      = 5120;
constexpr std::int32_t kQkRows      = 4096;
constexpr std::int32_t kValueRows   = 6144;
constexpr std::int32_t kZRows       = 6144;
constexpr std::int32_t kQueryRows   = 2048;
constexpr std::int32_t kKeyRows     = 2048;
constexpr std::int32_t kChannels    = kQueryRows + kKeyRows + kValueRows;
constexpr std::int32_t kParentRows  = kValueRows + kZRows;

constexpr std::array<float, 4> kConvTaps{1.0f, 0.5f, -0.25f, 0.125f};

double silu(double x) { return x / (1.0 + std::exp(-x)); }

std::vector<double> expected_conv(const std::vector<double>& projected, std::int32_t width) {
    std::vector<double> out(static_cast<std::size_t>(width), 0.0);
    for (std::int32_t t = 0; t < width; ++t) {
        double acc = 0.0;
        for (std::int32_t tap = 0; tap < 4; ++tap) {
            const std::int32_t src = t - tap;
            if (src >= 0) { acc += projected[static_cast<std::size_t>(src)] * kConvTaps[static_cast<std::size_t>(tap)]; }
        }
        out[static_cast<std::size_t>(t)] = silu(acc);
    }
    return out;
}

std::vector<float> read_back(const DeviceBuffer& buffer, std::size_t elements) {
    std::vector<std::uint16_t> bits(elements);
    buffer.copy_to_host(bits.data(), bits.size());
    std::vector<float> values(elements);
    for (std::size_t i = 0; i < elements; ++i) { values[i] = bf16_to_f32(bits[i]); }
    return values;
}

DeviceBuffer write_bf16(const std::vector<float>& values) {
    const std::vector<std::uint16_t> bits = bf16_bits(std::span<const float>(values));
    DeviceBuffer buffer(bits.size() * sizeof(std::uint16_t));
    buffer.copy_from_host(bits.data(), bits.size());
    return buffer;
}

int run_record_case(std::int32_t width) {
    const std::string tag = "conv_record width " + std::to_string(width);
    DevicePackedWeight query_key(
        quantized_weight::make_patterned_weight(QType::Q4G64_F16S, kQkRows, kHidden, 409U));
    DevicePackedWeight value_z_weight(
        quantized_weight::make_patterned_weight(QType::Q5G64_F16S, kParentRows, kHidden, 419U));

    const std::vector<float> activation = make_bf16_activation(kHidden, width, 401U + width);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(std::span<const float>(activation));
    DeviceBuffer x_device(activation_bits.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(activation_bits.data(), activation_bits.size());

    std::vector<float> conv_weight_values(static_cast<std::size_t>(kChannels) * 4);
    for (std::int32_t channel = 0; channel < kChannels; ++channel) {
        for (std::int32_t tap = 0; tap < 4; ++tap) {
            conv_weight_values[static_cast<std::size_t>(channel) * 4 + static_cast<std::size_t>(tap)] =
                kConvTaps[static_cast<std::size_t>(tap)];
        }
    }
    DeviceBuffer conv_weight_device = write_bf16(conv_weight_values);
    DeviceBuffer conv_states_device(static_cast<std::size_t>(kChannels) * 3 * 8 * sizeof(std::uint16_t));
    {
        std::vector<std::uint16_t> zeros(static_cast<std::size_t>(kChannels) * 3 * 8, 0);
        conv_states_device.copy_from_host(zeros.data(), zeros.size());
    }
    std::vector<std::int32_t> selector{0};
    DeviceBuffer initial_state_slots(sizeof(std::int32_t));
    initial_state_slots.copy_from_host(selector.data(), selector.size());

    const std::size_t record_elements   = static_cast<std::size_t>(kChannels) * width;
    const std::size_t query_elements    = static_cast<std::size_t>(kQueryRows) * width;
    const std::size_t key_elements      = static_cast<std::size_t>(kKeyRows) * width;
    const std::size_t value_elements    = static_cast<std::size_t>(kValueRows) * width;
    const std::size_t z_elements        = static_cast<std::size_t>(kZRows) * width;
    DeviceBuffer record_device(record_elements * sizeof(std::uint16_t));
    DeviceBuffer query_device(query_elements * sizeof(std::uint16_t));
    DeviceBuffer key_device(key_elements * sizeof(std::uint16_t));
    DeviceBuffer value_device(value_elements * sizeof(std::uint16_t));
    DeviceBuffer z_device(z_elements * sizeof(std::uint16_t));
    for (DeviceBuffer* buffer : {&record_device, &query_device, &key_device, &value_device, &z_device}) {
        std::vector<std::uint16_t> zeros(buffer->bytes / sizeof(std::uint16_t), 0);
        buffer->copy_from_host(zeros.data(), zeros.size());
    }

    const std::size_t workspace_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
        kQueryRows, kKeyRows, kValueRows, 1, width, width);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    Tensor x(x_device.p, DType::BF16, {kHidden, width, 1});
    Tensor conv_weight(conv_weight_device.p, DType::BF16, {kChannels, 4});
    Tensor conv_states(conv_states_device.p, DType::BF16, {kChannels, 3, 8, 1});
    Tensor valid_columns(nullptr, DType::I32, {0});
    Tensor initial_state_slots(initial_state_slots.p, DType::I32, {1, 1, 1, 1});
    Tensor conv_record(record_device.p, DType::BF16, {kChannels, width, 1});
    Tensor query(query_device.p, DType::BF16, {kQueryRows, width, 1});
    Tensor key(key_device.p, DType::BF16, {kKeyRows, width, 1});
    Tensor value(value_device.p, DType::BF16, {kValueRows, width, 1});
    Tensor z(z_device.p, DType::BF16, {kZRows, width, 1});

    ops::gdn_input_proj_conv_record(x, query_key.view(), value_z_weight.view(), conv_weight,
                                    conv_states, valid_columns, initial_state_slots, conv_record,
                                    query, key, value, z, workspace, nullptr);
    cuda_synchronize();

    const std::vector<double> projected_qk =
        projection_oracle(query_key.host, 0, kQkRows, activation, kHidden, width);
    const std::vector<double> projected_value =
        projection_oracle(value_z_weight.host, 0, kValueRows, activation, kHidden, width);
    const std::vector<double> projected_z =
        projection_oracle(value_z_weight.host, kValueRows, kZRows, activation, kHidden, width);

    const std::vector<float> actual_record = read_back(record_device, record_elements);
    const std::vector<float> actual_query  = read_back(query_device, query_elements);
    const std::vector<float> actual_key    = read_back(key_device, key_elements);
    const std::vector<float> actual_value  = read_back(value_device, value_elements);
    const std::vector<float> actual_z      = read_back(z_device, z_elements);

    int failures = 0;

    std::vector<double> expected_record(record_elements);
    for (std::int32_t row = 0; row < kChannels; ++row) {
        const std::vector<double>& source = (row < kQkRows)
            ? projected_qk
            : projected_value;
        const std::int32_t source_row = (row < kQkRows) ? row : (row - kQkRows);
        for (std::int32_t t = 0; t < width; ++t) {
            expected_record[static_cast<std::size_t>(row) * width + t] =
                source[static_cast<std::size_t>(source_row) * width + t];
        }
    }
    failures += compare(tag + ": conv_record holds the projection column",
                        std::vector<double>(actual_record.begin(), actual_record.end()),
                        expected_record, kRecordCriterion);

    std::vector<double> expected_convolved;
    expected_convolved.reserve(record_elements);
    for (std::int32_t row = 0; row < kChannels; ++row) {
        std::vector<double> column(static_cast<std::size_t>(width));
        for (std::int32_t t = 0; t < width; ++t) {
            column[static_cast<std::size_t>(t)] =
                expected_record[static_cast<std::size_t>(row) * width + t];
        }
        const std::vector<double> convolved = expected_conv(column, width);
        expected_convolved.insert(expected_convolved.end(), convolved.begin(), convolved.end());
    }
    failures += compare(tag + ": query rows",
                        std::vector<double>(actual_query.begin(), actual_query.end()),
                        std::vector<double>(expected_convolved.begin(),
                                            expected_convolved.begin() + query_elements),
                        kRecordCriterion);
    failures += compare(tag + ": key rows",
                        std::vector<double>(actual_key.begin(), actual_key.end()),
                        std::vector<double>(expected_convolved.begin() + query_elements,
                                            expected_convolved.begin() + query_elements + key_elements),
                        kRecordCriterion);
    failures += compare(tag + ": value rows",
                        std::vector<double>(actual_value.begin(), actual_value.end()),
                        std::vector<double>(expected_convolved.begin() + kQkRows * width,
                                            expected_convolved.end()),
                        kRecordCriterion);

    failures += compare(tag + ": z rows are projected, not convolved",
                        std::vector<double>(actual_z.begin(), actual_z.end()), projected_z,
                        kRecordCriterion);

    std::vector<double> mutant_value(expected_convolved.begin() + (kQkRows + 1) * width,
                                     expected_convolved.begin() + (kQkRows + 1) * width + value_elements);
    const int mutant_failures =
        compare(tag + ": the value plane read one row off",
                std::vector<double>(actual_value.begin(), actual_value.end()), mutant_value,
                kRecordCriterion);
    if (mutant_failures == 0) {
        std::cout << "X063 FALSIFIER FAILED (" << tag
                  << "): the value plane one row off was ACCEPTED - the cell cannot see the offset\n";
        failures += 1;
    } else {
        std::cout << "X063 falsifier ok (" << tag << "): the value plane one row off is refused\n";
    }

    failures += verify_preserved(tag + ": x", x_device, activation_bits);
    failures += query_key.verify_preserved(tag + ": q/k weight");
    failures += value_z_weight.verify_preserved(tag + ": value/z weight");
    return failures;
}

}

int main() {
    int failures = 0;
    for (const std::int32_t width : {2, 8, 16}) { failures += run_record_case(width); }
    if (failures == 0) {
        std::cout << "X063 GREEN: gdn_input_proj_conv_record (Q4 q/k [4096,5120] + Q5 value/z "
                     "[12288,5120], batch 1, widths 2, 8 and 16) matches the Op contract and the "
                     "offset mutant is refused\n";
        return 0;
    }
    std::cout << "X063 RED: " << failures << " failure(s) in the record arm\n";
    return 1;
}
