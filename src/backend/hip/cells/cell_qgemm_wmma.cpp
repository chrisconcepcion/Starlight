#include "backend/hip/ops/qgemm_wmma.h"
#include "cell_common.h"
#include "core/tensor.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/linear_scope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace cell;
using starlight::DType;
using starlight::QType;
using starlight::QuantLayout;
using starlight::Tensor;
using starlight::Weight;

namespace starlight::ops::detail {
void w8_dispatch(const Tensor&, const Weight&, Tensor&, LinearPolicy, hipStream_t) {
    throw std::logic_error("cell_qgemm_wmma: the cell reached the decode-band W8 dispatcher");
}
}

namespace {

struct Case {
    std::string name;
    int bits = 0, n = 0, k = 0, k_pad = 0, group = 0, tokens = 0;
    std::int64_t high_off = 0, scale_off = 0, payload_bytes = 0, garbage = 0;
    std::vector<std::uint8_t> payload;
    std::vector<std::uint16_t> x;
    std::vector<float> ref, l1;
};

bool load_case(const std::string& path, Case& c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { return false; }
    std::int64_t h[11];
    f.read(reinterpret_cast<char*>(h), sizeof h);
    std::int64_t magic = 0;
    std::memcpy(&magic, "QGEMMFX1", 8);
    if (!f || h[0] != magic) { return false; }
    c.bits = static_cast<int>(h[1]);
    c.n = static_cast<int>(h[2]);
    c.k = static_cast<int>(h[3]);
    c.k_pad = static_cast<int>(h[4]);
    c.group = static_cast<int>(h[5]);
    c.tokens = static_cast<int>(h[6]);
    c.high_off = h[7];
    c.scale_off = h[8];
    c.payload_bytes = h[9];
    c.garbage = h[10];
    auto skip_pad = [&](std::int64_t bytes) { f.seekg((8 - bytes % 8) % 8, std::ios::cur); };
    c.payload.resize(static_cast<std::size_t>(c.payload_bytes));
    f.read(reinterpret_cast<char*>(c.payload.data()), c.payload_bytes);
    skip_pad(c.payload_bytes);
    c.x.resize(static_cast<std::size_t>(c.tokens) * c.k);
    f.read(reinterpret_cast<char*>(c.x.data()), static_cast<std::streamsize>(c.x.size() * 2));
    skip_pad(static_cast<std::int64_t>(c.x.size()) * 2);
    c.ref.resize(static_cast<std::size_t>(c.tokens) * c.n);
    c.l1.resize(c.ref.size());
    f.read(reinterpret_cast<char*>(c.ref.data()), static_cast<std::streamsize>(c.ref.size() * 4));
    f.read(reinterpret_cast<char*>(c.l1.data()), static_cast<std::streamsize>(c.l1.size() * 4));
    return static_cast<bool>(f);
}

QType qtype_of(int bits) {
    switch (bits) {
    case 4: return QType::Q4G64_F16S;
    case 5: return QType::Q5G64_F16S;
    case 6: return QType::Q6G64_F16S;
    default: return QType::W8G32_F16S;
    }
}

Weight make_weight(const Case& c, const std::uint8_t* dpayload) {
    Weight w{};
    w.payload = dpayload;
    w.payload_bytes = static_cast<std::uint64_t>(c.payload_bytes);
    w.qtype = qtype_of(c.bits);
    w.group_size = static_cast<std::uint32_t>(c.group);
    w.ndim = 2;
    w.shape[0] = c.n;
    w.shape[1] = c.k;
    w.padded_shape[0] = c.n;
    w.padded_shape[1] = c.k_pad;
    w.qdata = dpayload;
    w.qhigh = dpayload + c.high_off;
    w.scales = dpayload + c.scale_off;
    w.n = c.n;
    w.k = c.k;
    w.group = c.group;
    w.layout = QuantLayout::RowSplit;
    w.scale_dtype = DType::FP16;
    w.scale_ne[0] = c.k_pad / c.group;
    w.scale_ne[1] = c.n;
    return w;
}

struct Dev {
    std::uint8_t* payload = nullptr;
    std::uint16_t* x = nullptr;
    Weight w{};
    Dev(const Case& c, const std::vector<std::uint8_t>& payload_bytes) {
        payload = dev_upload(payload_bytes);
        x = dev_upload(c.x);
        w = make_weight(c, payload);
    }
    ~Dev() {
        dfree(payload);
        dfree(x);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

constexpr std::uint16_t kPoison = 0xA5A5u;
constexpr int kGuardTokens = 16;

struct Run {
    std::vector<std::uint16_t> out;
    bool guard_ok = true;
    bool threw = false;
    bool invalid_argument = false;
    std::string what;
};

enum class Mode { Direct, Public, PublicScoped };

Run run(const Case& c, const Weight& w, const void* x, int tokens, Mode mode, std::uint16_t* out_override = nullptr, DType x_dtype = DType::BF16, int k_override = -1) {
    const std::size_t n = static_cast<std::size_t>(c.n);
    const std::size_t total = n * (static_cast<std::size_t>(std::max(tokens, 0)) + kGuardTokens);
    std::vector<std::uint16_t> init(total, kPoison);
    std::uint16_t* dy = dev_upload(init);
    Run r;
    try {
        if (mode == Mode::Direct) {
            starlight::hip_backend::ops::qgemm_wmma(w, x, dy, tokens, static_cast<hipStream_t>(nullptr));
        } else {
            Tensor xt(const_cast<void*>(x), x_dtype, {k_override > 0 ? k_override : c.k, tokens});
            Tensor ot(out_override ? out_override : dy, DType::BF16, {c.n, out_override ? tokens + 1 : tokens});
            if (mode == Mode::PublicScoped) {
                const starlight::ops::LinearThroughputScope scope;
                starlight::ops::linear(xt, w, ot, static_cast<hipStream_t>(nullptr));
            } else {
                starlight::ops::linear(xt, w, ot, static_cast<hipStream_t>(nullptr));
            }
        }
        CELL_HIP(hipDeviceSynchronize());
    } catch (const std::invalid_argument& e) {
        r.threw = true;
        r.invalid_argument = true;
        r.what = e.what();
    } catch (const std::exception& e) {
        r.threw = true;
        r.what = e.what();
    }
    const auto all = dev_download(dy, total);
    const std::size_t live = n * static_cast<std::size_t>(std::max(tokens, 0));
    r.out.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(live));
    for (std::size_t i = live; i < total; ++i) { r.guard_ok = r.guard_ok && all[i] == kPoison; }
    dfree(dy);
    return r;
}

std::size_t outside(const Run& r, const Case& c, double* worst, std::set<int>* rows = nullptr) {
    std::size_t bad = 0;
    *worst = 0.0;
    if (r.out.size() != c.ref.size()) { return c.ref.size(); }
    for (std::size_t i = 0; i < r.out.size(); ++i) {
        const double got = bf16_to_f32(r.out[i]);
        const double ref = c.ref[i];
        const double allowed = std::ldexp(std::fabs(ref), -8) * 1.01 + 1e-6 * c.l1[i] + 1e-30;
        const double err = std::fabs(got - ref);
        if (!(err <= allowed)) {
            ++bad;
            if (rows) { rows->insert(static_cast<int>(i % static_cast<std::size_t>(c.n))); }
        }
        *worst = std::max(*worst, err / allowed);
    }
    return bad;
}

float time_ms(const Case& c, const Weight& w, const void* x) {
    const std::size_t total = static_cast<std::size_t>(c.n) * c.tokens;
    std::uint16_t* dy = nullptr;
    CELL_HIP(hipMalloc(&dy, total * 2));
    hipEvent_t a, b;
    CELL_HIP(hipEventCreate(&a));
    CELL_HIP(hipEventCreate(&b));
    for (int i = 0; i < 3; ++i) { starlight::hip_backend::ops::qgemm_wmma(w, x, dy, c.tokens, static_cast<hipStream_t>(nullptr)); }
    CELL_HIP(hipDeviceSynchronize());
    const int iters = 20;
    CELL_HIP(hipEventRecord(a));
    for (int i = 0; i < iters; ++i) { starlight::hip_backend::ops::qgemm_wmma(w, x, dy, c.tokens, static_cast<hipStream_t>(nullptr)); }
    CELL_HIP(hipEventRecord(b));
    CELL_HIP(hipEventSynchronize(b));
    float ms = 0.0f;
    CELL_HIP(hipEventElapsedTime(&ms, a, b));
    CELL_HIP(hipEventDestroy(a));
    CELL_HIP(hipEventDestroy(b));
    dfree(dy);
    return ms / iters;
}

std::string fmt_name(int bits) { return bits == 8 ? "W8G32" : "Q" + std::to_string(bits) + "G64"; }

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::puts("usage: cell_qgemm_wmma <fixture-dir> [name-filter]   (generate with: python3 tools/ops/qgemm_fixture.py <dir>)");
        return 2;
    }
    const std::string dir = argv[1];
    const std::string filter = argc > 2 ? argv[2] : "";
    std::puts("qgemm_wmma cell (HIP): Q4G64 / Q5G64 / Q6G64 / W8G32 WMMA throughput GEMM vs the artifact tools' encoder / decoder + FP64 oracle");

    std::vector<std::string> names;
    {
        std::ifstream idx(dir + "/index.txt");
        if (!idx) {
            std::printf("FAIL: no %s/index.txt (run tools/ops/qgemm_fixture.py first)\n", dir.c_str());
            return 2;
        }
        std::string line;
        while (std::getline(idx, line)) {
            std::istringstream ss(line);
            std::string nm;
            ss >> nm;
            if (!nm.empty() && nm.find(filter) != std::string::npos) { names.push_back(nm); }
        }
    }
    if (names.empty()) { std::puts("FAIL: no fixture cases selected"); return 2; }

    struct Perf { std::string label; double ms; double tflops; };
    std::vector<Perf> perfs;
    std::size_t cases = 0;

    for (const auto& nm : names) {
        Case c;
        if (!load_case(dir + "/" + nm + ".bin", c)) {
            std::printf("  [FAIL] cannot load fixture %s\n", nm.c_str());
            ++g_fail;
            continue;
        }
        ++cases;
        Dev dev(c, c.payload);
        char msg[320];
        const std::string label = nm + " (" + fmt_name(c.bits) + " N=" + std::to_string(c.n) + " K=" + std::to_string(c.k) + " T=" + std::to_string(c.tokens) +
                                  (c.garbage ? ", garbage padding" : "") + ")";

        const Run d1 = run(c, dev.w, dev.x, c.tokens, Mode::Direct);
        double worst = 0.0;
        const std::size_t bad = d1.threw ? c.ref.size() : outside(d1, c, &worst);
        std::snprintf(msg, sizeof msg, "%s direct: within tolerance of the FP64 oracle (%zu of %zu outside, worst error / allowed = %.3f)%s%s", label.c_str(), bad,
                      c.ref.size(), worst, d1.threw ? " THREW: " : "", d1.threw ? d1.what.c_str() : "");
        check(!d1.threw && bad == 0, msg);
        check(d1.guard_ok, (label + " direct: no element past the [N,T] output was written").c_str());

        const Run d2 = run(c, dev.w, dev.x, c.tokens, Mode::Direct);
        check(!d2.threw && diff_count(d1.out, d2.out) == 0, (label + " direct: two runs, same bits").c_str());

        if (c.tokens <= 16) {
            ::setenv("STARLIGHT_HIP_QGEMM_SMALL_T", "0", 1);
            const Run d_big = run(c, dev.w, dev.x, c.tokens, Mode::Direct);
            ::unsetenv("STARLIGHT_HIP_QGEMM_SMALL_T");
            const std::size_t diff_small = d_big.threw ? c.ref.size() : diff_count(d1.out, d_big.out);
            std::snprintf(msg, sizeof msg, "%s small-T specialization: bit-identical to 128x128 tile (%zu differ)", label.c_str(), diff_small);
            check(!d_big.threw && diff_small == 0 && d_big.guard_ok, msg);
        }

        if (c.tokens > 16) {
            ::setenv("STARLIGHT_HIP_QGEMM_OCC2", "1", 1);
            const Run d_occ2 = run(c, dev.w, dev.x, c.tokens, Mode::Direct);
            ::setenv("STARLIGHT_HIP_QGEMM_OCC2", "0", 1);
            const Run d_big = run(c, dev.w, dev.x, c.tokens, Mode::Direct);
            ::unsetenv("STARLIGHT_HIP_QGEMM_OCC2");
            const std::size_t diff_occ2 = (d_big.threw || d_occ2.threw) ? c.ref.size() : diff_count(d_occ2.out, d_big.out);
            std::snprintf(msg, sizeof msg, "%s high-occupancy specialization: bit-identical to 128x128 tile (%zu differ)", label.c_str(), diff_occ2);
            check(!d_big.threw && !d_occ2.threw && diff_occ2 == 0 && d_occ2.guard_ok && d_big.guard_ok, msg);
        }

        const bool q56 = c.bits == 5 || c.bits == 6;
        if (q56 || c.tokens > 16) {
            const Run p = run(c, dev.w, dev.x, c.tokens, q56 ? Mode::Public : Mode::PublicScoped);
            const std::size_t pbad = p.threw ? c.ref.size() : outside(p, c, &worst);
            const std::size_t same = p.threw ? c.ref.size() : diff_count(p.out, d1.out);
            std::snprintf(msg, sizeof msg, "%s ops::linear%s: within tolerance (%zu outside), same bits as the direct entry (%zu differ)%s%s", label.c_str(),
                          q56 ? "" : " in a throughput scope", pbad, same, p.threw ? " THREW: " : "", p.threw ? p.what.c_str() : "");
            check(!p.threw && pbad == 0 && same == 0 && p.guard_ok, msg);
        }

        if (c.tokens >= 1024 && !d1.threw) {
            const float ms = time_ms(c, dev.w, dev.x);
            const double tflops = 2.0 * c.n * static_cast<double>(c.k) * c.tokens / (ms * 1e-3) / 1e12;
            perfs.push_back({label, ms, tflops});
        }
    }
    std::printf("%zu fixture cases checked\n", cases);
    for (const auto& p : perfs) { std::printf("  PERF %s: %.3f ms  (%.1f TFLOP/s effective, device-resident weights)\n", p.label.c_str(), p.ms, p.tflops); }

    auto find_case = [&](int bits, int n, int k, int tokens, Case& out) {
        for (const auto& nm : names) {
            const std::string want = "q" + std::to_string(bits) + "_";
            if (nm.rfind(want, 0) != 0) { continue; }
            if (nm.find("_n" + std::to_string(n) + "_k" + std::to_string(k) + "_t" + std::to_string(tokens)) == std::string::npos) { continue; }
            return load_case(dir + "/" + nm + ".bin", out);
        }
        return false;
    };

    {
        Case c300, c16;
        if (find_case(4, 1152, 1152, 300, c300) && find_case(4, 1152, 1152, 16, c16)) {
            Dev d300(c300, c300.payload), d16(c16, c16.payload);
            double worst = 0.0;
            const Run unscoped = run(c300, d300.w, d300.x, 300, Mode::Public);
            const std::size_t bad = unscoped.threw ? 1 : outside(unscoped, c300, &worst);
            char msg[260];
            std::snprintf(msg, sizeof msg, "B1: Q4G64 T=300 OUTSIDE a scope keeps its decode-band route and is within tolerance (%zu outside)%s%s", bad,
                          unscoped.threw ? " THREW: " : "", unscoped.threw ? unscoped.what.c_str() : "");
            check(!unscoped.threw && bad == 0, msg);
            const Run s16 = run(c16, d16.w, d16.x, 16, Mode::PublicScoped);
            const Run u16 = run(c16, d16.w, d16.x, 16, Mode::Public);
            const std::size_t d = (s16.threw || u16.threw) ? 1 : diff_count(s16.out, u16.out);
            std::snprintf(msg, sizeof msg, "B2: Q4G64 T=16 INSIDE a scope is byte-identical to the unscoped call (%zu elements differ)", d);
            check(!s16.threw && !u16.threw && d == 0, msg);
            const Run s300 = run(c300, d300.w, d300.x, 300, Mode::PublicScoped);
            const std::size_t sbad = s300.threw ? 1 : outside(s300, c300, &worst);
            const std::size_t differs = (s300.threw || unscoped.threw) ? 0 : diff_count(s300.out, unscoped.out);
            std::snprintf(msg, sizeof msg, "B3: Q4G64 T=300 INSIDE a scope takes the GEMM and is within tolerance (%zu outside; %zu of %zu elements differ from the decode-band route)",
                          sbad, differs, s300.out.size());
            check(!s300.threw && sbad == 0, msg);
        } else {
            check(false, "B: fixture cases q4 1152x1152 T=300 / T=16 not found");
        }
        check(!starlight::ops::linear_throughput_scope_active(), "B4: no scope active outside any scope");
        {
            const starlight::ops::LinearThroughputScope a;
            const bool outer = starlight::ops::linear_throughput_scope_active();
            bool inner = false, after_inner = false;
            {
                const starlight::ops::LinearThroughputScope b;
                inner = starlight::ops::linear_throughput_scope_active();
            }
            after_inner = starlight::ops::linear_throughput_scope_active();
            bool other_thread = true;
            std::thread t([&] { other_thread = starlight::ops::linear_throughput_scope_active(); });
            t.join();
            check(outer && inner && after_inner, "B5: the scope is active inside, nests, and an inner exit does not close the outer scope");
            check(!other_thread, "B6: the scope is thread-local (another thread does not see it)");
        }
        check(!starlight::ops::linear_throughput_scope_active(), "B7: the scope is restored on exit");
    }

    {
        Case c;
        if (find_case(5, 1152, 1152, 17, c)) {
            Dev dev(c, c.payload);
            auto expect_refusal = [&](const char* what, const Run& r) {
                const bool untouched = std::all_of(r.out.begin(), r.out.end(), [](std::uint16_t v) { return v == kPoison; });
                char msg[200];
                std::snprintf(msg, sizeof msg, "D: %s is refused with std::invalid_argument and the output is untouched (threw=%d invalid_argument=%d untouched=%d)%s%s", what,
                              r.threw, r.invalid_argument, untouched, r.threw ? " : " : "", r.threw ? r.what.c_str() : "");
                check(r.invalid_argument && untouched && r.guard_ok, msg);
            };
            expect_refusal("a 2-byte-misaligned x", run(c, dev.w, reinterpret_cast<const std::uint8_t*>(dev.x) + 2, 17, Mode::Public));
            expect_refusal("an FP32 x", run(c, dev.w, dev.x, 17, Mode::Public, nullptr, DType::FP32));
            expect_refusal("an x whose K differs from the weight's", run(c, dev.w, dev.x, 17, Mode::Public, nullptr, DType::BF16, c.k - 8));
            {
                std::uint16_t* big = nullptr;
                CELL_HIP(hipMalloc(&big, static_cast<std::size_t>(c.n) * 32 * 2));
                expect_refusal("an out whose token count differs from x", run(c, dev.w, dev.x, 17, Mode::Public, big));
                dfree(big);
            }
            {
                Weight w = dev.w;
                w.qhigh = nullptr;
                expect_refusal("a Q5G64 weight with a null high plane", run(c, w, dev.x, 17, Mode::Direct));
            }
            {
                Weight w = dev.w;
                w.scale_dtype = DType::FP32;
                expect_refusal("FP32 scales", run(c, w, dev.x, 17, Mode::Direct));
            }
            {
                Weight w = dev.w;
                w.layout = QuantLayout::BlockScaleK16M128x4;
                expect_refusal("a non-RowSplit layout", run(c, w, dev.x, 17, Mode::Direct));
            }
            expect_refusal("T = 0", run(c, dev.w, dev.x, 0, Mode::Direct));
        } else {
            check(false, "D: fixture case q5 1152x1152 T=17 not found");
        }
    }

    {
        for (int bits : {4, 5, 6, 8}) {
            Case c;
            if (!find_case(bits, 1152, 1152, 300, c)) {
                check(false, ("W: fixture case " + fmt_name(bits) + " 1152x1152 T=300 not found").c_str());
                continue;
            }
            const int groups = c.k_pad / c.group;
            const std::int64_t code_row = static_cast<std::int64_t>(groups) * 32;
            const std::int64_t high_row = static_cast<std::int64_t>(groups) * (bits == 5 ? 8 : bits == 6 ? 16 : 0);
            const std::int64_t scale_row = static_cast<std::int64_t>(groups) * 2;
            auto run_mut = [&](const std::vector<std::uint8_t>& payload, std::set<int>& rows) {
                Dev dev(c, payload);
                const Run r = run(c, dev.w, dev.x, c.tokens, Mode::Direct);
                double worst = 0.0;
                const std::size_t bad = r.threw ? c.ref.size() : outside(r, c, &worst, &rows);
                return bad;
            };
            char msg[260];
            {
                auto p = c.payload;
                const int row = 5;
                for (std::int64_t i = 0; i < code_row; ++i) { p[static_cast<std::size_t>(row * code_row + i)] ^= 0x55u; }
                std::set<int> rows;
                const std::size_t bad = run_mut(p, rows);
                std::snprintf(msg, sizeof msg, "W1 %s: all code bytes of row 5 flipped -> %zu offenders, in %zu row(s), exactly {5}: %d", fmt_name(bits).c_str(), bad, rows.size(),
                              rows == std::set<int>{5});
                check(bad > 0 && rows == std::set<int>{5}, msg);
            }
            {
                auto p = c.payload;
                const int row = 6;
                for (std::int64_t g = 0; g < groups; ++g) { p[static_cast<std::size_t>(c.scale_off + row * scale_row + g * 2 + 1)] ^= 0x04u; }
                std::set<int> rows;
                const std::size_t bad = run_mut(p, rows);
                std::snprintf(msg, sizeof msg, "W2 %s: the scale exponents of row 6 shifted -> %zu offenders, in %zu row(s), exactly {6}: %d", fmt_name(bits).c_str(), bad, rows.size(),
                              rows == std::set<int>{6});
                check(bad > 0 && rows == std::set<int>{6}, msg);
            }
            if (high_row > 0) {
                auto p = c.payload;
                const int row = 7;
                for (std::int64_t i = 0; i < high_row; ++i) { p[static_cast<std::size_t>(c.high_off + row * high_row + i)] ^= 0xFFu; }
                std::set<int> rows;
                const std::size_t bad = run_mut(p, rows);
                std::snprintf(msg, sizeof msg, "W3 %s: the high plane of row 7 inverted -> %zu offenders, in %zu row(s), exactly {7}: %d", fmt_name(bits).c_str(), bad, rows.size(),
                              rows == std::set<int>{7});
                check(bad > 0 && rows == std::set<int>{7}, msg);
            }
        }
    }

    std::printf("%d failing checks\n", g_fail);
    return finish();
}
