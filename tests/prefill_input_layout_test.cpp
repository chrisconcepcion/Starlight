#include "targets/qwen3_6/impl/runtime/prefill_input_layout.h"

#include "core/dtype.h"
#include "core/tensor.h"
#include "starlight/ops/rope.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace d = starlight::targets::qwen3_6::detail;

int g_failures = 0;
int g_checks   = 0;

void expect(bool ok, const char* what, std::size_t chunk, std::size_t len, std::size_t slot) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << " (chunk=" << chunk << " len=" << len << " slot=" << slot << ")\n";
    }
}

struct Caller {
    const char* name;
    std::size_t slot;
    std::size_t rows;
};

constexpr Caller kCallers[] = {
    {"ids", 0, 1},
    {"positions", 1, 1},
    {"rope (text, rope delta)", 2, 1},
    {"rope (multimodal, M-RoPE 3 axes)", 2, 3},
};

bool fits(std::size_t total_ints, std::size_t stride, std::size_t slot, std::size_t ints) {
    return slot * stride + ints <= total_ints;
}

void check_chunk(std::size_t chunk) {
    const std::size_t stride       = d::prefill_input_stride_ints(chunk);
    const std::size_t total        = d::prefill_input_total_ints(chunk);
    const std::size_t legacy_total = d::kPrefillInputSlots * stride;

    for (std::size_t slot = 0; slot + 1 < d::kPrefillInputSlots; ++slot) {
        expect(d::prefill_input_slot_offset_ints(slot, chunk) + d::prefill_input_slot_capacity_ints(slot, chunk) <=
                   d::prefill_input_slot_offset_ints(slot + 1, chunk),
               "slot capacity runs into the next slot", chunk, 0, slot);
    }
    expect(d::prefill_input_slot_offset_ints(d::kPrefillInputRopeSlot, chunk) +
                   d::prefill_input_slot_capacity_ints(d::kPrefillInputRopeSlot, chunk) ==
               total,
           "last slot does not end the allocation", chunk, 0, d::kPrefillInputRopeSlot);
    expect(d::prefill_input_slot_offset_ints(0, chunk) == 0, "slot 0 does not start the buffer", chunk, 0, 0);

    const std::size_t lens[] = {1, 2, chunk / 3, chunk / 3 + 1, stride / 3, stride / 3 + 1, chunk / 2, chunk - 1, chunk};
    for (const std::size_t len : lens) {
        if (len == 0 || len > chunk) { continue; }
        for (const Caller& c : kCallers) {
            const std::size_t need = c.rows * len;
            expect(need <= d::prefill_input_slot_capacity_ints(c.slot, chunk), c.name, chunk, len, c.slot);
            expect(fits(total, stride, c.slot, need), c.name, chunk, len, c.slot);
        }
        const std::size_t need = 3 * len;
        const bool legacy_fits = fits(legacy_total, stride, d::kPrefillInputRopeSlot, need);
        const bool legacy_expected = need <= stride;
        expect(legacy_fits == legacy_expected, "legacy-layout predicate disagrees with its own arithmetic", chunk, len,
               d::kPrefillInputRopeSlot);
        if (chunk >= 512 && len == chunk) {
            expect(!legacy_fits, "legacy layout should REJECT a full-chunk multimodal prefill (the RED)", chunk, len,
                   d::kPrefillInputRopeSlot);
        }
    }
}

std::string rope_refusal(std::int32_t tokens, std::array<std::int32_t, 2> positions_ne) {
    std::vector<std::int32_t> storage(static_cast<std::size_t>(positions_ne[0]) * static_cast<std::size_t>(positions_ne[1]));
    starlight::Tensor positions(storage.data(), starlight::DType::I32, {positions_ne[0], positions_ne[1]});
    starlight::Tensor q(nullptr, starlight::DType::BF16, {256, 24, tokens});
    starlight::Tensor k(nullptr, starlight::DType::BF16, {256, 4, tokens});
    try {
        starlight::ops::rope(positions, 64, 10'000'000.0f, q, k, nullptr);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(no exception)";
}

void check_rope_positions_shape() {
    constexpr const char* kShapeRefusal = "positions must have shape";
    for (const std::int32_t len : {1, 2, 5, 171, 172, 385, 511, 512, 2048}) {
        const auto good = d::prefill_rope_positions_ne(len, 3);
        expect(good[0] == len && good[1] == 3, "prefill_rope_positions_ne is not {tokens, axes}", 0, static_cast<std::size_t>(len), 0);
        const std::string accepted = rope_refusal(len, good);
        expect(accepted.find(kShapeRefusal) == std::string::npos,
               ("ops::rope refuses the prefill's rope positions shape: " + accepted).c_str(), 0, static_cast<std::size_t>(len), 0);
        expect(accepted.find("q/k data must be non-null") != std::string::npos,
               ("ops::rope did not get past the positions check: " + accepted).c_str(), 0, static_cast<std::size_t>(len), 0);
        const std::string refused = rope_refusal(len, {3, len});
        expect(refused.find(kShapeRefusal) != std::string::npos,
               ("ops::rope accepted the transposed {3, len} rope positions (the checker has no teeth): " + refused).c_str(), 0,
               static_cast<std::size_t>(len), 0);
    }
}

}

int main() {
    constexpr std::size_t chunks[] = {1, 2, 3, 127, 128, 255, 256, 511, 512, 513, 1024, 2048, 4096, 8192};
    for (const std::size_t chunk : chunks) { check_chunk(chunk); }

    constexpr std::size_t chunk = 512;
    expect(3 * 385 <= d::prefill_input_slot_capacity_ints(d::kPrefillInputRopeSlot, chunk),
           "385-token multimodal first chunk does not fit the rope slot", chunk, 385, d::kPrefillInputRopeSlot);
    expect(!(3 * 385 <= d::kPrefillInputSlots * d::prefill_input_stride_ints(chunk) - 2 * d::prefill_input_stride_ints(chunk)),
           "legacy rope slot would have held the 385-token multimodal first chunk (it did not: that is the RED)", chunk,
           385, d::kPrefillInputRopeSlot);
    expect(d::prefill_input_total_ints(chunk) == 5 * (chunk + 1), "total ints changed (5 * (chunk + 1) expected)", chunk, 0, 0);

    check_rope_positions_shape();

    std::cerr << (g_failures == 0 ? "OK" : "FAILED") << ": " << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
