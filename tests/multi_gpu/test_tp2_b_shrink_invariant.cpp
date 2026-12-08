#include "runtime/tp2/batched_round_prep.h"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace starlight::runtime::tp2;

struct MockLaneState {
    int cur_anchor = 0;
    int cur_F = 0;
    int extents = 0;
    std::vector<int> history;
    int cur_slot = 0;
    std::vector<int> generated;
};

static void test_t6_live_0_2_pin() {
    std::cout << "[T6] Running live=[0,2] of N=3 regression pin test...\n";
    const std::size_t N = 3;
    std::vector<MockLaneState> lanes(N);

    lanes[0].cur_anchor = 101;
    lanes[0].cur_F = 1000;
    lanes[0].extents = 1;
    lanes[0].history.resize(5);
    lanes[0].cur_slot = 0;
    lanes[0].generated.resize(2);

    lanes[1].cur_anchor = 202;
    lanes[1].cur_F = 2000;
    lanes[1].extents = 2;
    lanes[1].history.resize(10);
    lanes[1].cur_slot = 1;
    lanes[1].generated.resize(4);

    lanes[2].cur_anchor = 303;
    lanes[2].cur_F = 3000;
    lanes[2].extents = 3;
    lanes[2].history.resize(15);
    lanes[2].cur_slot = 2;
    lanes[2].generated.resize(6);

    const std::vector<std::size_t> live = {0, 2};
    const int B = static_cast<int>(live.size());
    assert(B == 2);

    auto inputs = compute_batched_round_inputs(live, lanes);

    if (inputs.rows_h[0] != 0 || inputs.rows_h[1] != 2) {
        std::cerr << "FAIL [T6]: rows_h improperly keyed! rows_h[0]="
                  << inputs.rows_h[0] << ", rows_h[1]=" << inputs.rows_h[1] << " (expected 0 and 2)\n";
        std::exit(1);
    }
    if (inputs.slot_h[0] != 0 || inputs.slot_h[1] != 2) {
        std::cerr << "FAIL [T6]: slot_h improperly keyed! slot_h[0]="
                  << inputs.slot_h[0] << ", slot_h[1]=" << inputs.slot_h[1] << " (expected 0 and 2)\n";
        std::exit(1);
    }
    if (inputs.F_h[0] != 1000 || inputs.F_h[1] != 3000) {
        std::cerr << "FAIL [T6]: F_h improperly keyed! F_h[0]="
                  << inputs.F_h[0] << ", F_h[1]=" << inputs.F_h[1] << " (expected 1000 and 3000)\n";
        std::exit(1);
    }

    const int ring0 = static_cast<int>(N);
    const int T = 4;

    auto fills_step1 = compute_batched_round_verify_fills(
        live, lanes, inputs.rows_h, inputs.F_h, inputs.slot_h, 1, ring0, T);

    if (fills_step1.win_h2[0] != 1000 + T || fills_step1.win_h2[1] != 3000 + T) {
        std::cerr << "FAIL [T6]: win_h2 improperly keyed! win_h2[0]="
                  << fills_step1.win_h2[0] << ", win_h2[1]=" << fills_step1.win_h2[1]
                  << " (expected " << (1000 + T) << " and " << (3000 + T) << ")\n";
        std::exit(1);
    }

    if (fills_step1.slt2_h[B + 0] != 3 || fills_step1.slt2_h[B + 1] != 11) {
        std::cerr << "FAIL [T6]: slt2_h ring base improperly keyed! slt2_h[B+0]="
                  << fills_step1.slt2_h[B + 0] << ", slt2_h[B+1]=" << fills_step1.slt2_h[B + 1]
                  << " (expected 3 and 11, got stale compacted 7 if regressed)\n";
        std::exit(1);
    }

    if (fills_step1.slt2_h[0] != 0 || fills_step1.slt2_h[1] != 2) {
        std::cerr << "FAIL [T6]: slt2_h step 1 committed slot improperly keyed! slt2_h[0]="
                  << fills_step1.slt2_h[0] << ", slt2_h[1]=" << fills_step1.slt2_h[1]
                  << " (expected 0 and 2)\n";
        std::exit(1);
    }

    auto fills_step2 = compute_batched_round_verify_fills(
        live, lanes, inputs.rows_h, inputs.F_h, inputs.slot_h, 2, ring0, T);

    if (fills_step2.slt2_h[0] != 3 || fills_step2.slt2_h[1] != 13) {
        std::cerr << "FAIL [T6]: slt2_h step 2 ring slot improperly keyed! slt2_h[0]="
                  << fills_step2.slt2_h[0] << ", slt2_h[1]=" << fills_step2.slt2_h[1]
                  << " (expected 3 and 13)\n";
        std::exit(1);
    }

    std::cout << "[T6] live=[0,2] pin PASSED cleanly.\n";
}

static void test_t6_property_sweep() {
    std::cout << "[T6] Running combinatorial property sweep over N, T, and live subsets...\n";
    int cases_tested = 0;

    for (std::size_t N = 1; N <= 6; ++N) {
        std::vector<MockLaneState> lanes(N);
        for (std::size_t i = 0; i < N; ++i) {
            lanes[i].cur_anchor = static_cast<int>(100 + i);
            lanes[i].cur_F = static_cast<int>(1000 * (i + 1));
            lanes[i].extents = static_cast<int>(i % 4);
            lanes[i].history.resize(i * 3 + 1);
            lanes[i].cur_slot = static_cast<int>(i);
            lanes[i].generated.resize(i * 2);
        }

        const std::size_t max_mask = (1ULL << N);
        for (std::size_t mask = 1; mask < max_mask; ++mask) {
            std::vector<std::size_t> live;
            for (std::size_t i = 0; i < N; ++i) {
                if ((mask >> i) & 1ULL) {
                    live.push_back(i);
                }
            }
            const int B = static_cast<int>(live.size());
            const int ring0 = static_cast<int>(N);

            for (int T : {2, 4, 6}) {
                for (int step : {1, 2, 5}) {
                    auto inputs = compute_batched_round_inputs(live, lanes);
                    auto fills = compute_batched_round_verify_fills(
                        live, lanes, inputs.rows_h, inputs.F_h, inputs.slot_h, step, ring0, T);

                    for (int j = 0; j < B; ++j) {
                        const std::size_t b = live[static_cast<std::size_t>(j)];

                        assert(inputs.rows_h[j] == static_cast<int>(b));
                        assert(inputs.slot_h[j] == lanes[b].cur_slot);
                        assert(fills.win_h2[j] == lanes[b].cur_F + T);
                        assert(fills.slt2_h[B + j] == ring0 + static_cast<int>(b) * T);

                        const int expected_slt = (step == 1)
                            ? static_cast<int>(b)
                            : (ring0 + static_cast<int>(b) * T + lanes[b].cur_slot);
                        assert(fills.slt2_h[j] == expected_slt);

                        if (static_cast<std::size_t>(j) != b) {
                            assert(inputs.rows_h[j] != j);
                        }
                    }
                    cases_tested++;
                }
            }
        }
    }
    std::cout << "[T6] Property sweep PASSED (" << cases_tested << " combinations tested).\n";
}

int main() {
    test_t6_live_0_2_pin();
    test_t6_property_sweep();
    std::cout << "=== [T6] PASS: B-shrink invariant canary GREEN ===\n";
    return 0;
}
