#include "runtime/tp2/mtp_confidence_break.h"
#include "runtime/tp2/mtp_adaptive.h"

#undef NDEBUG

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cmath>

using starlight::runtime::tp2::FirstMissHistogram;
using starlight::runtime::tp2::MtpAdaptiveController;
using starlight::runtime::tp2::MtpConfidenceBreak;
using starlight::runtime::tp2::clamp_accepted;

static bool near(double a, double b) { return std::fabs(a - b) < 1e-12; }


static void test_ulp_sensitivity_vs_desync(void) {
    MtpConfidenceBreak a, b;
    a.tau = 0.5; b.tau = 0.5;
    const double base = 0.5;
    const double down = std::nextafter(0.5, 0.0);
    a.observe(base); b.observe(down);
    assert(!a.should_break());
    assert(b.should_break());
    assert(a.drafts_produced() == 2 && b.drafts_produced() == 2);
}

static void test_observe_and_break(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.35;

    assert(cb.prod_conf.load(std::memory_order_relaxed) == 1.0);
    assert(cb.steps_run.load(std::memory_order_relaxed) == 0);
    assert(!cb.should_break());
    assert(cb.drafts_produced() == 1);

    cb.observe(0.8);
    assert(near(cb.prod_conf.load(std::memory_order_relaxed), 0.8));
    assert(cb.steps_run.load(std::memory_order_relaxed) == 1);
    assert(!cb.should_break());
    assert(cb.drafts_produced() == 2);

    cb.observe(0.4);
    assert(near(cb.prod_conf.load(std::memory_order_relaxed), 0.32));
    assert(cb.should_break());
    assert(cb.drafts_produced() == 3);
}

static void test_boundary_is_keep(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.35;
    cb.observe(0.7);
    cb.observe(0.5);
    assert(near(cb.prod_conf.load(std::memory_order_relaxed), 0.35));
    assert(!cb.should_break());

    MtpConfidenceBreak cb2;
    cb2.tau = 0.35;
    cb2.observe(0.7);
    cb2.observe(0.49999999999999994);
    assert(cb2.prod_conf < 0.35);
    assert(cb2.should_break());
}

static void test_conf_clamping(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.35;
    cb.observe(-1.0);
    assert(cb.prod_conf.load(std::memory_order_relaxed) == 0.0);
    assert(cb.should_break());

    MtpConfidenceBreak cb2;
    cb2.tau = 0.35;
    cb2.observe(1.7);
    assert(cb2.prod_conf == 1.0);
    assert(!cb2.should_break());
}

static void test_saved_steps(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.35;
    cb.observe(0.9);
    assert(cb.saved_steps(7) == 5);
    cb.observe(0.9);
    assert(cb.saved_steps(7) == 4);
    cb.observe(0.5);
    assert(cb.saved_steps(7) == 3);

    for (int i = 0; i < 3; ++i) cb.observe(0.99);
    assert(cb.steps_run.load(std::memory_order_relaxed) == 6);
    assert(cb.saved_steps(7) == 0);

    MtpConfidenceBreak cb3;
    cb3.tau = 0.35;
    cb3.observe(0.1);
    assert(cb3.should_break());
    assert(cb3.saved_steps(3) == 1);

    assert(cb3.saved_steps(1) == 0);
}

static void test_reset(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.2;
    cb.observe(0.1);
    assert(cb.should_break());
    cb.reset();
    assert(cb.prod_conf.load(std::memory_order_relaxed) == 1.0);
    assert(cb.steps_run.load(std::memory_order_relaxed) == 0);
    assert(!cb.should_break());
    assert(cb.tau == 0.2);
}

static void test_monotonic_in_tau(void) {
    const double seq[] = {0.9, 0.5, 0.8, 0.4, 0.7, 0.95};
    const int rk = 7;
    int prev_break = -1;
    for (double tau : {0.9, 0.7, 0.5, 0.35, 0.2, 0.05}) {
        MtpConfidenceBreak cb;
        cb.tau = tau;
        int brk = -1;
        for (int i = 0; i < rk - 1; ++i) {
            cb.observe(seq[i]);
            if (cb.should_break()) {
                brk = cb.steps_run.load(std::memory_order_relaxed);
                break;
            }
        }
        if (brk >= 0) {
            assert(prev_break < 0 || brk >= prev_break);
            prev_break = brk;
        }
    }
}

static void test_clamp_accepted(void) {
    assert(clamp_accepted(3, 5) == 3);
    assert(clamp_accepted(5, 5) == 5);
    assert(clamp_accepted(6, 5) == 5);
    assert(clamp_accepted(-1, 5) == 0);
    assert(clamp_accepted(0, 0) == 0);
    assert(clamp_accepted(7, 0) == 0);
}

static void test_histogram_basic(void) {
    FirstMissHistogram h;
    assert(h.mtp_rounds == 0);
    assert(h.rounds_at(3) == 0);
    assert(h.p_full(3) == 0.0);
    assert(h.mean_a(3) == 0.0);
    assert(h.e_saved(3) == 0.0);

    for (int i = 0; i < 4; ++i) h.add(3, 0);
    for (int i = 0; i < 3; ++i) h.add(3, 1);
    for (int i = 0; i < 2; ++i) h.add(3, 2);
    h.add(3, 3);
    assert(h.mtp_rounds == 10);
    assert(h.rounds_at(3) == 10);
    assert(h.rounds_at(2) == 0);
    assert(near(h.p_full(3), 0.1));
    assert(near(h.mean_a(3), 1.0));
    assert(near(h.e_saved(3), 1.1));
}

static void test_histogram_replay_bound_consistency(void) {
    FirstMissHistogram h;
    const int n_at[] = {5, 4, 3, 2, 2, 2, 1, 1};
    for (int a = 0; a <= 7; ++a)
        for (int i = 0; i < n_at[a]; ++i) h.add(7, a);
    assert(h.rounds_at(7) == 20);

    double m = 0, p_k = 0, e = 0;
    for (int a = 0; a <= 7; ++a) {
        const double f = n_at[a] / 20.0;
        m += a * f;
        p_k += (a == 7) ? f : 0.0;
        if (a < 7) e += (7 - 1 - a) * f;
    }
    assert(near(h.mean_a(7), m));
    assert(near(h.p_full(7), p_k));
    assert(near(h.e_saved(7), e));
    assert(near(h.e_saved(7), (7 - 1) - m + p_k));
}

static void test_histogram_reset(void) {
    FirstMissHistogram h;
    h.add(3, 0);
    h.add(3, 3);
    h.reset();
    assert(h.mtp_rounds == 0);
    assert(h.rounds_at(3) == 0);
}

static void test_controller_feed_after_break(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.35;
    cb.observe(0.9);
    cb.observe(0.9);
    cb.observe(0.4);
    assert(cb.should_break());
    const int n_draft = cb.drafts_produced();
    assert(n_draft == 4);
    assert(cb.saved_steps(7) == 3);

    MtpAdaptiveController ctrl;
    ctrl.reset(7, 1);
    const int n_acc_raw = 4;
    const int n_acc = clamp_accepted(n_acc_raw, n_draft);
    assert(n_acc == 4 && n_acc <= n_draft);
    ctrl.update(n_draft, n_acc, 7, 1);
    assert(ctrl.n_drop == 0);
    assert(ctrl.n_climb == 1);
}

static void test_controller_feed_partial_after_break(void) {
    MtpConfidenceBreak cb;
    cb.tau = 0.35;
    cb.observe(0.9);
    cb.observe(0.3);
    assert(cb.should_break());
    const int n_draft = cb.drafts_produced();
    assert(n_draft == 3);
    MtpAdaptiveController ctrl;
    ctrl.reset(7, 1);
    const int n_acc = clamp_accepted(1, n_draft);
    assert(n_acc == 1);
    ctrl.update(n_draft, n_acc, 7, 1);
    assert(ctrl.n_drop == 0);
    assert(ctrl.n_cur == 1);

    MtpAdaptiveController ctrl2;
    ctrl2.reset(7, 1);
    ctrl2.n_cur = 3;
    ctrl2.update(n_draft, n_acc, 7, 1);
    assert(ctrl2.n_drop == 2);
    assert(ctrl2.n_cur == 3);
}

int main(void) {
    test_observe_and_break();
    test_boundary_is_keep();
    test_conf_clamping();
    test_saved_steps();
    test_reset();
    test_monotonic_in_tau();
    test_clamp_accepted();
    test_histogram_basic();
    test_histogram_replay_bound_consistency();
    test_histogram_reset();
    test_controller_feed_after_break();
    test_controller_feed_partial_after_break();

    std::printf("test-mtp-confidence-break: all tests OK\n\n");
    return 0;
}
