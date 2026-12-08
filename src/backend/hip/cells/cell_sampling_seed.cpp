#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/sampling.h"
#include "starlight/ops/speculative_round.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

using namespace starlight;
namespace ops = starlight::ops;

namespace {

#define HC(x)                                                                                  \
    do {                                                                                       \
        hipError_t e_ = (x);                                                                   \
        if (e_ != hipSuccess) {                                                                \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__,   \
                         __LINE__);                                                            \
            std::abort();                                                                      \
        }                                                                                      \
    } while (0)

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++g_fail; }
}

std::uint16_t bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>(u >> 16);
}

template <typename T> T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    HC(hipMalloc(reinterpret_cast<void**>(&d), h.size() * sizeof(T)));
    HC(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}
template <typename T> std::vector<T> dev_download(const T* d, std::size_t n) {
    std::vector<T> h(n);
    HC(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

constexpr std::int32_t kSentinel = -7777;

std::vector<std::int32_t> run_sample(const std::vector<std::vector<float>>& rows, int domain,
                                     const std::vector<ops::SamplingConfig>& cfgs,
                                     const std::vector<std::int32_t>& pos) {
    const int B = static_cast<int>(rows.size());
    const int phys = domain;
    std::vector<std::uint16_t> lg(static_cast<std::size_t>(phys) * B);
    for (int b = 0; b < B; ++b) {
        for (int v = 0; v < domain; ++v) { lg[static_cast<std::size_t>(b) * phys + v] = bf16(rows[b][v]); }
    }
    auto* d_lg  = dev_upload(lg);
    auto* d_pos = dev_upload(pos);
    auto* d_cfg = dev_upload(cfgs);
    std::vector<std::int32_t> init(B, kSentinel);
    auto* d_out = dev_upload(init);
    Tensor t_lg(d_lg, DType::BF16, {phys, B});
    Tensor t_out(d_out, DType::I32, {B});
    Tensor t_pos(d_pos, DType::I32, {B});
    WorkspaceArena ws(ops::sampling_workspace_capacity_bytes(domain, B, B) + 4096);
    ops::sample(t_lg, t_out, domain, d_cfg, t_pos, 0, ws, nullptr);
    HC(hipDeviceSynchronize());
    auto out = dev_download(d_out, B);
    HC(hipFree(d_lg)); HC(hipFree(d_pos)); HC(hipFree(d_cfg)); HC(hipFree(d_out));
    return out;
}

ops::SamplingConfig cfg_of(float temp, int top_k, unsigned long long seed) {
    ops::SamplingConfig c{};
    c.temperature = temp;
    c.top_k       = top_k;
    c.top_p       = 1.0f;
    c.seed        = seed;
    return c;
}

struct SampleStats {
    bool all_written, all_in_domain;
    int distinct;
    int differ_between_seeds;
};
SampleStats stats_of(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b,
                     int domain) {
    SampleStats s{true, true, 0, 0};
    std::set<int> uniq;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] == kSentinel) { s.all_written = false; }
        if (a[i] < 0 || a[i] >= domain) { s.all_in_domain = false; }
        uniq.insert(a[i]);
        if (a[i] != b[i]) { ++s.differ_between_seeds; }
    }
    s.distinct = static_cast<int>(uniq.size());
    return s;
}
bool sampler_ok(const SampleStats& s, int rows) {
    return s.all_written && s.all_in_domain && s.distinct >= 15 && s.differ_between_seeds >= rows / 2;
}

void sample_cell(int domain) {
    std::printf("== ops::sample, token_domain=%d (%s route)\n", domain,
                domain > 256 ? "multi-block" : "single-block");
    constexpr int B = 512;
    std::vector<std::vector<float>> flat(B, std::vector<float>(domain, 0.0f));
    std::vector<std::int32_t> pos(B);
    for (int b = 0; b < B; ++b) { pos[b] = 100 + b; }

    std::vector<ops::SamplingConfig> c1(B, cfg_of(1.0f, 20, 1)), c2(B, cfg_of(1.0f, 20, 2));
    const auto o1  = run_sample(flat, domain, c1, pos);
    const auto o1b = run_sample(flat, domain, c1, pos);
    const auto o2  = run_sample(flat, domain, c2, pos);
    const SampleStats s = stats_of(o1, o2, domain);
    std::printf("  seed1 vs seed2: distinct=%d differ=%d/%d written=%d\n", s.distinct,
                s.differ_between_seeds, B, s.all_written);
    check(s.all_written, "every temperature>0 row is WRITTEN (no stale output)");
    check(s.all_in_domain, "sampled ids inside [0, token_domain)");
    check(o1 == o1b, "same seed + same positions => identical draws (pure function)");
    check(s.differ_between_seeds >= B / 2, "different seed => different draws (seed reaches the sampler)");
    check(s.distinct >= 15, "flat top-20 distribution covers >=15 of 20 candidates");
    {
        bool top20 = true;
        for (auto t : o1) { top20 = top20 && t < 20; }
        check(top20, "support truncated to top_k=20 candidates");
    }
    check(sampler_ok(s, B), "composite sampler predicate");

    std::vector<std::vector<float>> peak(B, std::vector<float>(domain, 0.0f));
    for (auto& r : peak) { r[7] = 20.0f; }
    const auto op = run_sample(peak, domain, c1, pos);
    int sevens    = 0;
    for (auto t : op) { sevens += (t == 7); }
    check(sevens >= B * 98 / 100, "peaked logits (+20) sample the peak >=98% of rows");

    std::vector<std::vector<float>> mixed(B, std::vector<float>(domain, 0.0f));
    for (int b = 0; b < B; ++b) { mixed[b][(b * 13) % domain] = 3.0f; }
    std::vector<ops::SamplingConfig> cm(B);
    for (int b = 0; b < B; ++b) {
        cm[b] = (b % 3 == 0) ? cfg_of(0.0f, 0, 5) : (b % 3 == 1) ? cfg_of(1.0f, 1, 5) : cfg_of(1.0f, 20, 5);
    }
    const auto om = run_sample(mixed, domain, cm, pos);
    bool greedy_exact = true, written = true;
    for (int b = 0; b < B; ++b) {
        written = written && om[b] != kSentinel;
        if (b % 3 != 2 && om[b] != (b * 13) % domain) { greedy_exact = false; }
    }
    check(written, "mixed greedy/top_k=1/sampled batch: every row written");
    check(greedy_exact, "greedy (temp<=0) and top_k=1 rows are exactly argmax inside a mixed batch");

    std::vector<std::int32_t> stale(B, kSentinel), constant(B, 0);
    check(!sampler_ok(stats_of(stale, stale, domain), B), "FALSIFIER: stale-output stub rejected");
    check(!sampler_ok(stats_of(constant, constant, domain), B), "FALSIFIER: constant/seed-blind sampler rejected");
}

struct AcceptOut {
    std::vector<std::int32_t> accepted, licensed, counts, anchors, lengths;
};
AcceptOut run_accept(int domain, int B, int k, int draft, const std::vector<ops::SamplingConfig>& cfgs) {
    const int cols = k + 1;
    std::vector<std::uint16_t> lg(static_cast<std::size_t>(domain) * cols * B, bf16(-30.0f));
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < cols; ++c) {
            auto* col = &lg[(static_cast<std::size_t>(b) * cols + c) * domain];
            col[0] = bf16(0.0f);
            col[1] = bf16(0.0f);
        }
    }
    std::vector<std::int32_t> targets(static_cast<std::size_t>(cols) * B, 0);
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k) * B, draft);
    std::vector<std::int32_t> extents(B, k), lengths(B), anchors(B, 0);
    for (int b = 0; b < B; ++b) { lengths[b] = 100 + 7 * b; }
    std::vector<std::int32_t> lic(static_cast<std::size_t>(cols) * B, kSentinel), cnt(B, kSentinel),
        acc(B, kSentinel);
    auto* d_lg = dev_upload(lg);  auto* d_t = dev_upload(targets); auto* d_d = dev_upload(drafts);
    auto* d_e = dev_upload(extents); auto* d_len = dev_upload(lengths); auto* d_a = dev_upload(anchors);
    auto* d_l = dev_upload(lic); auto* d_c = dev_upload(cnt); auto* d_acc = dev_upload(acc);
    auto* d_cfg = dev_upload(cfgs);
    Tensor t_lg(d_lg, DType::BF16, {domain, cols, B});
    Tensor t_t(d_t, DType::I32, {cols, B});
    Tensor t_d(d_d, DType::I32, {k, B});
    Tensor t_e(d_e, DType::I32, {B});
    Tensor t_len(d_len, DType::I32, {B});
    Tensor t_a(d_a, DType::I32, {B});
    Tensor t_l(d_l, DType::I32, {cols, B});
    Tensor t_c(d_c, DType::I32, {B});
    Tensor t_acc(d_acc, DType::I32, {B});
    WorkspaceArena ws(ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(domain, k, k, B, B) + 4096);
    ops::speculative_accept_greedy_drafts(t_t, t_lg, t_d, t_e, t_len, t_a, t_l, t_c, t_acc, domain,
                                          d_cfg, ws, nullptr);
    HC(hipDeviceSynchronize());
    AcceptOut o{dev_download(d_acc, B), dev_download(d_l, static_cast<std::size_t>(cols) * B),
                dev_download(d_c, B), dev_download(d_a, B), dev_download(d_len, B)};
    for (void* p : {(void*)d_lg, (void*)d_t, (void*)d_d, (void*)d_e, (void*)d_len, (void*)d_a,
                    (void*)d_l, (void*)d_c, (void*)d_acc, (void*)d_cfg}) { HC(hipFree(p)); }
    return o;
}

bool accept_ok(const AcceptOut& o, int B) {
    int a0 = 0;
    for (int b = 0; b < B; ++b) { a0 += (o.accepted[b] >= 1); }
    return a0 >= B * 30 / 100 && a0 <= B * 70 / 100;
}

void accept_cell(int domain) {
    std::printf("== speculative_accept (sampled rejection), token_domain=%d\n", domain);
    constexpr int B = 512, k = 3;
    std::vector<ops::SamplingConfig> cs1(B, cfg_of(1.0f, 2, 11)), cs2(B, cfg_of(1.0f, 2, 12)),
        cg(B, cfg_of(0.0f, 0, 11));
    const auto g  = run_accept(domain, B, k, 1, cg);
    const auto s1 = run_accept(domain, B, k, 1, cs1);
    const auto s1b = run_accept(domain, B, k, 1, cs1);
    const auto s2 = run_accept(domain, B, k, 1, cs2);

    int g_acc = 0, same_seed_diff = 0, seed_diff = 0, wrote = 0, support_ok = 0, rej_corr_ok = 0, rej = 0;
    for (int b = 0; b < B; ++b) {
        g_acc += (g.accepted[b] != 0);
        wrote += (s1.accepted[b] != kSentinel && s1.counts[b] != kSentinel &&
                  s1.counts[b] == s1.accepted[b] + 1 && s1.lengths[b] == 100 + 7 * b + s1.counts[b]);
        same_seed_diff += (s1.accepted[b] != s1b.accepted[b] || s1.licensed != s1b.licensed);
        seed_diff += (s1.accepted[b] != s2.accepted[b]);
        const int a = s1.accepted[b];
        if (a >= 0 && a <= k) {
            const int t = s1.licensed[static_cast<std::size_t>(b) * (k + 1) + a];
            support_ok += (t == 0 || t == 1);
            if (a < k) { ++rej; rej_corr_ok += (t == 0); }
        }
    }
    const int a0_count = [&] { int n = 0; for (int b = 0; b < B; ++b) { n += (s1.accepted[b] >= 1); } return n; }();
    std::printf("  greedy-accepts=%d sampled(a>=1)=%d/%d seed-differ=%d\n", g_acc, a0_count, B, seed_diff);
    check(g_acc == 0, "greedy rows: draft 1 != argmax 0 => never accepted (unchanged semantics)");
    check(wrote == B, "sampled rows: accepted/count/lengths all written and consistent");
    check(accept_ok(s1, B), "sampled rows accept draft=1 with p~0.5 (30-70% of rows; greedy stub gives 0%)");
    check(same_seed_diff == 0, "same seed => identical accept trajectory");
    check(seed_diff >= B / 4, "different seed => different accept trajectory");
    check(support_ok == B, "every corrected/bonus token lies inside the truncated support {0,1}");
    check(rej > 0 && rej_corr_ok == rej, "rejected draft=1 is corrected to the residual support {0}");

    check(!accept_ok(g, B), "FALSIFIER: greedy-only accept (a=0 always) rejected by the rate predicate");
    check(!(s1.accepted == std::vector<std::int32_t>(B, 0)), "FALSIFIER: sampled accept vector is not the all-zero greedy vector");
}

}

int main() {
    sample_cell(200);
    sample_cell(4096);
    accept_cell(200);
    accept_cell(4096);
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
