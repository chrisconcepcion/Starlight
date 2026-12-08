#include "runtime/tp2/mtp_adaptive.h"

#undef NDEBUG

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <vector>

using starlight::runtime::tp2::MtpAdaptiveController;

static constexpr int kD21MaxDraftDepth = 7;

static int run_round(MtpAdaptiveController* ctrl, int n_max, int n_floor,
                     int n_draft, int n_accepted) {
    ctrl->update(n_draft, n_accepted, n_max, n_floor);
    return ctrl->n_cur;
}

static void test_controller_never_exceeds_cap(void) {
    for (int n_max = 1; n_max <= 12; ++n_max) {
        MtpAdaptiveController c;
        c.reset(n_max, std::min(3, n_max));
        assert(c.n_cur <= n_max);
        for (int i = 0; i < 2000; ++i) {
            run_round(&c, n_max, std::min(3, n_max), 3,
                      3);
            assert(c.n_cur <= n_max);
        }
        assert(c.n_cur <= n_max);
    }
}

static void test_d21_clamp_keeps_depth_le_7(void) {
    for (int raw_ceiling = 1; raw_ceiling <= 64; ++raw_ceiling) {
        const int n_max = std::min(raw_ceiling, kD21MaxDraftDepth);
        MtpAdaptiveController c;
        c.reset(n_max, std::min(3, n_max));
        for (int i = 0; i < 3000; ++i) {
            run_round(&c, n_max, std::min(3, n_max), 3,
                      3);
            assert(c.n_cur <= kD21MaxDraftDepth);
        }
        assert(c.n_cur <= kD21MaxDraftDepth);
        for (int i = 0; i < 3000; ++i) {
            run_round(&c, n_max, std::min(3, n_max), 3,
                      0);
            assert(c.n_cur >= 1 && c.n_cur <= kD21MaxDraftDepth);
        }
    }
}

static void test_depth_t7_reachable(void) {
    const int n_max = kD21MaxDraftDepth;
    MtpAdaptiveController c;
    c.reset(n_max, 3);
    int guard = 0;
    while (c.n_cur < n_max && guard++ < 100000) {
        run_round(&c, n_max, 3, 3, 3);
    }
    assert(guard < 100000 && c.n_cur == n_max);
    std::printf("[ok] adaptive controller reaches depth %d (verify T=%d)\n",
                c.n_cur, c.n_cur + 1);
}

static void test_determinism(void) {
    MtpAdaptiveController a, b;
    a.reset(7, 3);
    b.reset(7, 3);
    const std::vector<std::pair<int, int>> feed = {
        {3, 3}, {3, 3}, {3, 3}, {3, 1}, {3, 3}, {3, 0}, {3, 3},
        {3, 3}, {3, 3}, {3, 3}, {3, 3}, {3, 2},
    };
    for (auto [d, acc] : feed) {
        run_round(&a, 7, 3, d, acc);
        run_round(&b, 7, 3, d, acc);
    }
    assert(a.n_cur == b.n_cur);
    assert(a.n_climb == b.n_climb);
    assert(a.n_drop == b.n_drop);
    std::printf("[ok] controller deterministic at depth %d\n", a.n_cur);
}

int main() {
    test_controller_never_exceeds_cap();
    test_d21_clamp_keeps_depth_le_7();
    test_depth_t7_reachable();
    test_determinism();
    std::printf("starlight_mtp_d21_depth_test: all checks passed\n");
    return 0;
}
