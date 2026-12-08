#include "backend/hip/gdn_replay.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace starlight {
std::uint32_t LinearAttentionStatePool::layer_count() const noexcept { std::abort(); }
GdnReplayRecordLayer GdnReplayRecords::layer(std::int32_t, std::int32_t) const { std::abort(); }
}

using namespace cell;
namespace ops = starlight::ops;

static void k24_batched_fold_cell() {
    constexpr int kVH = 48, kQK = 16, kSD = 128, kLayers = 48, kConvC = 10240;
    constexpr int kWidth = 8, kCap = 8, kSlots = 4;
    std::puts("K24: layer-batched fold vs 48 per-layer launches");
    Rng r(0x24f01d0ull);
    const size_t outer = size_t(kLayers) * kCap, pad_rows = size_t(kLayers) + kCap;
    const size_t cols = (outer + pad_rows) * kWidth;
    std::vector<std::uint16_t> key(cols * kQK * kSD), val(cols * kVH * kSD), crec(cols * kConvC);
    std::vector<float> gate(cols * kVH * 2);
    for (auto& v : key) { v = f32_to_bf16(r.pm1() * 2.0f); }
    for (auto& v : val) { v = f32_to_bf16(r.pm1()); }
    for (auto& v : crec) { v = f32_to_bf16(r.pm1()); }
    for (size_t i = 0; i < gate.size(); i += 2) { gate[i] = -0.3f * r.uni(); gate[i + 1] = r.uni(); }
    const size_t st_elems = size_t(kSlots) * kVH * kSD * kSD, cv_elems = size_t(kSlots) * 3 * kConvC;
    std::vector<std::vector<float>> state0(kLayers, std::vector<float>(st_elems));
    std::vector<std::vector<std::uint16_t>> conv0(kLayers, std::vector<std::uint16_t>(cv_elems));
    for (auto& l : state0) { for (auto& v : l) { v = r.pm1() * 0.2f; } }
    for (auto& l : conv0) { for (auto& v : l) { v = f32_to_bf16(r.pm1()); } }

    auto* d_key = dev_upload(key); auto* d_val = dev_upload(val); auto* d_crec = dev_upload(crec);
    auto* d_gate = dev_upload(gate);
    std::vector<float*> d_state(kLayers); std::vector<std::uint16_t*> d_conv(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        CELL_HIP(hipMalloc(&d_state[l], st_elems * 4));
        CELL_HIP(hipMalloc(&d_conv[l], cv_elems * 2));
    }
    ops::FoldGeometry geo{kLayers, kQK, kVH, kConvC};
    ops::FoldRecordStrides st{std::int64_t(kCap) * kWidth * kQK * kSD, std::int64_t(kCap) * kWidth * kVH * kSD,
                              std::int64_t(kCap) * kWidth * kVH * 2, std::int64_t(kCap) * kWidth * kConvC};
    ops::FoldLayerPtrs ptrs{};
    for (int l = 0; l < kLayers; ++l) { ptrs.recurrent[l] = d_state[l]; ptrs.conv[l] = d_conv[l]; }

    auto reset = [&] {
        for (int l = 0; l < kLayers; ++l) {
            CELL_HIP(hipMemcpy(d_state[l], state0[l].data(), st_elems * 4, hipMemcpyHostToDevice));
            CELL_HIP(hipMemcpy(d_conv[l], conv0[l].data(), cv_elems * 2, hipMemcpyHostToDevice));
        }
    };
    struct Snap { std::vector<std::vector<float>> s; std::vector<std::vector<std::uint16_t>> c; };
    auto snap = [&] {
        Snap o;
        for (int l = 0; l < kLayers; ++l) {
            o.s.push_back(dev_download(d_state[l], st_elems));
            o.c.push_back(dev_download(d_conv[l], cv_elems));
        }
        return o;
    };
    auto layer_diff = [&](const Snap& a, const Snap& b, std::vector<int>* which = nullptr) {
        size_t total = 0;
        for (int l = 0; l < kLayers; ++l) {
            const size_t d = diff_count(a.s[l], b.s[l]) + diff_count(a.c[l], b.c[l]);
            total += d;
            if (d != 0 && which != nullptr) { which->push_back(l); }
        }
        return total;
    };
    constexpr int kConvBlock = 256;
    const int conv_blocks = (kConvC + kConvBlock - 1) / kConvBlock;
    auto per_layer = [&](bool lds, const ops::FoldRowsDevice& rows, int active, const float* gate_ptr) {
        for (int l = 0; l < kLayers; ++l) {
            auto launch = [&](auto kernel) {
                hipLaunchKernelGGL(kernel, dim3(kVH, active), dim3(kSD), 0, 0, d_key + std::int64_t(l) * st.key,
                                   d_val + std::int64_t(l) * st.value, gate_ptr + std::int64_t(l) * st.gate, d_state[l], kCap,
                                   kWidth, rows, active, geo);
            };
            if (lds) { launch(ops::gdn_replay_fold_state_lds_kernel); } else { launch(ops::gdn_replay_fold_state_kernel); }
            hipLaunchKernelGGL(ops::gdn_replay_fold_conv_kernel, dim3(conv_blocks, active), dim3(kConvBlock), 0, 0,
                               d_crec + std::int64_t(l) * st.conv, d_conv[l], kWidth, rows, active, geo);
        }
    };
    auto batched = [&](const ops::FoldLayerPtrs& pt, const ops::FoldRecordStrides& s, const ops::FoldRowsDevice& rows,
                       int active, const float* gate_ptr) {
        hipLaunchKernelGGL(ops::gdn_replay_fold_state_lds_batched_kernel, dim3(kVH, active, kLayers), dim3(kSD), 0, 0,
                           d_key, d_val, gate_ptr, pt, s, kWidth, rows, active, geo);
        hipLaunchKernelGGL(ops::gdn_replay_fold_conv_batched_kernel, dim3(conv_blocks, active, kLayers), dim3(kConvBlock), 0,
                           0, d_crec, pt, s, kWidth, rows, active, geo);
    };
    auto make_rows = [&](int active, int commit) {
        ops::FoldRowsDevice rows{};
        for (int i = 0; i < active; ++i) {
            rows.row[i].linear_state_slot = (i * 3 + 1) % kSlots;
            rows.row[i].commit_columns = (commit + i) % (kWidth + 1);
        }
        return rows;
    };

    Snap init;
    reset(); init = snap();
    for (int active : {1, 2, 4}) {
        for (int commit : {0, 1, 3, 8}) {
            const ops::FoldRowsDevice rows = make_rows(active, commit);
            reset(); per_layer(false, rows, active, d_gate); CELL_HIP(hipDeviceSynchronize());
            const Snap ref = snap();
            reset(); batched(ptrs, st, rows, active, d_gate); CELL_HIP(hipDeviceSynchronize());
            const Snap bat = snap();
            const size_t d = layer_diff(ref, bat);
            char msg[160];
            std::snprintf(msg, sizeof msg, "rows=%d commit~%d batched fold bit-identical to 48 per-layer scalar+conv launches (%zu diff)",
                          active, commit, d);
            check(d == 0, msg);
            if (active == 4 && commit == 3) {
                check(layer_diff(ref, init) > 0, "fold actually moved the state (cell not vacuous)");
                reset(); per_layer(true, rows, active, d_gate); CELL_HIP(hipDeviceSynchronize());
                check(layer_diff(snap(), bat) == 0, "batched == per-layer LDS path (the STARLIGHT_HIP_GDN_FOLD_BATCHED=0 arm)");

                auto gp = gate; gp[((size_t(17 * kCap + 0) * kWidth + 0) * kVH + 3) * 2] += 1e-3f;
                auto* d_gp = dev_upload(gp);
                reset(); batched(ptrs, st, rows, active, d_gp); CELL_HIP(hipDeviceSynchronize());
                std::vector<int> which;
                const size_t dw = layer_diff(snap(), bat, &which);
                check(dw > 0 && which.size() == 1 && which[0] == 17,
                      "WITNESS W1: perturbing layer 17's gate record changes exactly layer 17's state");
                dfree(d_gp);

                struct Mut { const char* name; ops::FoldRecordStrides s; };
                const Mut muts[] = {
                    {"key stride + 1 row",   {st.key + std::int64_t(kWidth) * kQK * kSD, st.value, st.gate, st.conv}},
                    {"value stride + 1 row", {st.key, st.value + std::int64_t(kWidth) * kVH * kSD, st.gate, st.conv}},
                    {"gate stride + 1 row",  {st.key, st.value, st.gate + std::int64_t(kWidth) * kVH * 2, st.conv}},
                    {"conv stride + 1 row",  {st.key, st.value, st.gate, st.conv + std::int64_t(kWidth) * kConvC}},
                };
                for (const Mut& m : muts) {
                    reset(); batched(ptrs, m.s, rows, active, d_gate); CELL_HIP(hipDeviceSynchronize());
                    char mm[120];
                    std::snprintf(mm, sizeof mm, "WITNESS W2: mutant '%s' differs from the reference", m.name);
                    check(layer_diff(ref, snap()) > 0, mm);
                }
                ops::FoldLayerPtrs swapped = ptrs;
                std::swap(swapped.recurrent[3], swapped.recurrent[4]);
                reset(); batched(swapped, st, rows, active, d_gate); CELL_HIP(hipDeviceSynchronize());
                check(layer_diff(ref, snap()) > 0, "WITNESS W2: mutant 'layers 3/4 state pointers swapped' differs from the reference");
            }
        }
    }

    {
        const ops::FoldRowsDevice rows = make_rows(1, 5);
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0)); CELL_HIP(hipEventCreate(&e1));
        auto time_ms = [&](auto&& fn) {
            reset();
            for (int i = 0; i < 5; ++i) { fn(); }
            CELL_HIP(hipDeviceSynchronize());
            CELL_HIP(hipEventRecord(e0, 0));
            for (int i = 0; i < 30; ++i) { fn(); }
            CELL_HIP(hipEventRecord(e1, 0));
            CELL_HIP(hipEventSynchronize(e1));
            float ms = 0; CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
            return ms / 30.0f;
        };
        const float per = time_ms([&] { per_layer(true, rows, 1, d_gate); });
        const float bat = time_ms([&] { batched(ptrs, st, rows, 1, d_gate); });
        std::printf("  K24 timing (1 row, commit 5, 48 layers, back-to-back launches): per-layer %.3f ms  batched %.3f ms  (x%.2f)\n", per, bat, per / bat);
        check(bat <= per, "SPEED GATE: batched fold is not slower than the 96 per-layer launches");
    }
    for (int l = 0; l < kLayers; ++l) { dfree(d_state[l]); dfree(d_conv[l]); }
    dfree(d_key); dfree(d_val); dfree(d_crec); dfree(d_gate);
}

int main() {
    constexpr int kVH = 48, kQK = 16, kSD = 128;
    constexpr int kWidth = 8, kCap = 8, kSlots = 8;
    Rng r(0x506ee9f8bull);
    const size_t cols = size_t(kCap) * kWidth;
    std::vector<std::uint16_t> key(cols * kQK * kSD), val(cols * kVH * kSD);
    std::vector<float> gate(cols * kVH * 2);
    for (auto& v : key) { v = f32_to_bf16(r.pm1() * 2.0f); }
    for (auto& v : val) { v = f32_to_bf16(r.pm1()); }
    for (size_t i = 0; i < gate.size(); i += 2) { gate[i] = -0.3f * r.uni(); gate[i + 1] = r.uni(); }
    std::vector<float> state0(size_t(kSlots) * kVH * kSD * kSD);
    for (auto& v : state0) { v = r.pm1() * 0.2f; }

    auto* d_key = dev_upload(key); auto* d_val = dev_upload(val); auto* d_gate = dev_upload(gate);
    ops::FoldGeometry geo{48, kQK, kVH, 10240};

    auto run = [&](bool lds, const ops::FoldRowsDevice& rows, int active, const float* gate_ptr, float* d_state) {
        CELL_HIP(hipMemcpy(d_state, state0.data(), state0.size() * 4, hipMemcpyHostToDevice));
        auto launch = [&](auto kernel) {
            hipLaunchKernelGGL(kernel, dim3(kVH, active), dim3(kSD), 0, 0, d_key, d_val, gate_ptr, d_state, kCap,
                               kWidth, rows, active, geo);
        };
        if (lds) { launch(ops::gdn_replay_fold_state_lds_kernel); } else { launch(ops::gdn_replay_fold_state_kernel); }
        CELL_HIP(hipDeviceSynchronize());
        return dev_download(d_state, state0.size());
    };

    float* d_state = nullptr;
    CELL_HIP(hipMalloc(&d_state, state0.size() * 4));
    for (int active : {1, 2, 4, 8}) {
        for (int commit : {0, 1, 2, 3, 5, 8}) {
            ops::FoldRowsDevice rows{};
            for (int i = 0; i < active; ++i) {
                rows.row[i].linear_state_slot = (i * 3 + 1) % kSlots;
                rows.row[i].commit_columns = (commit + i) % (kWidth + 1);
            }
            auto A = run(false, rows, active, d_gate, d_state);
            auto B = run(true, rows, active, d_gate, d_state);
            char msg[100];
            std::snprintf(msg, sizeof msg, "rows=%d commit~%d lds fold bit-identical to scalar (%zu diff of %zu)",
                          active, commit, diff_count(A, B), A.size());
            check(diff_count(A, B) == 0, msg);
            if (active == 2 && commit == 5) {
                check(diff_count(A, state0) > 0, "fold actually moved the state (cell not vacuous)");
                auto gp = gate; gp[(0 * kVH + 3) * 2] += 1e-3f;
                auto* d_gp = dev_upload(gp);
                auto C = run(true, rows, active, d_gp, d_state);
                check(diff_count(B, C) > 0, "WITNESS: perturbed gate changes state bits (comparator sensitive)");
                dfree(d_gp);
            }
        }
    }
    dfree(d_state);
    k24_batched_fold_cell();
    return finish();
}
