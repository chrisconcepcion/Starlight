#include "multi_gpu/paired_event_stats.h"

#include <cstdio>
#include <limits>
#include <vector>

int main() {
    using starlight::test::paired_block_mean_median;
    int checks = 0, bad = 0;
    const auto check = [&](bool ok, const char* name) {
        ++checks;
        if (!ok) { ++bad; std::fprintf(stderr, "FAIL %s\n", name); }
    };
    const auto close = [](double a, double b) { return std::abs(a - b) < 1e-10; };
    std::vector<double> control(80, 8.192), treatment(80);
    for (std::size_t i = 0; i < treatment.size(); ++i) {
        treatment[i] = control[i] + (i % 16 < 10 ? 2.048 : 4.096);
    }
    auto sorted = treatment;
    std::sort(sorted.begin(), sorted.end());
    check(sorted[40] - control[40] < 2.5, "single-event median loses the known coarse-clock effect");
    check(close(paired_block_mean_median(control, treatment), 2.816), "all80 paired samples retained");
    check(paired_block_mean_median(control, treatment) > 2.5, "same2.5 limit catches the real mean effect");
    for (std::size_t i = 0; i < treatment.size(); ++i) { treatment[i] = control[i] + 0.2; }
    check(close(paired_block_mean_median(control, treatment), 0.2), "healthy arm");
    for (std::size_t i = 0; i < 16; ++i) { treatment[i] += 100; }
    check(close(paired_block_mean_median(control, treatment), 0.2), "one disturbed block cannot select the result");
    for (std::size_t i = 0; i < treatment.size(); ++i) { control[i] = double(i) * 100; treatment[i] = control[i] + 4; }
    check(close(paired_block_mean_median(control, treatment), 4), "paired drift cancels");
    const auto rejects = [&](std::vector<double> a, std::vector<double> b, std::size_t n) {
        try { (void)paired_block_mean_median(a, b, n); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejects({}, {}, 5), "empty rejected");
    check(rejects(control, {1}, 5), "unpaired sizes rejected");
    check(rejects(control, treatment, 4), "even blocks rejected");
    check(rejects(control, treatment, 3), "incomplete blocks rejected");
    treatment[0] = std::numeric_limits<double>::quiet_NaN();
    check(rejects(control, treatment, 5), "NaN rejected");
    std::printf("paired-event-statistics: %d checks, %d failures\n", checks, bad);
    return bad == 0 ? 0 : 1;
}
