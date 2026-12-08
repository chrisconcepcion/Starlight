#include "cell_common.h"
#include "core/tensor.h"
#include "starlight/ops/vision_pos_embed.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

using namespace cell;
using starlight::DType;
using starlight::Tensor;

namespace {

struct Case {
    std::vector<std::uint16_t> table;
    std::vector<std::int32_t> indices;
    std::vector<float> weights;
    std::vector<std::uint16_t> x;
    int d = 0, rows = 0, patches = 0;
};

void bilinear_controls(int grid_h, int grid_w, int side, std::vector<std::int32_t>& idx, std::vector<float>& wt) {
    auto linspace = [&](int n, int i) { return n == 1 ? 0.0f : static_cast<float>(side - 1) * static_cast<float>(i) / static_cast<float>(n - 1); };
    for (int h = 0; h < grid_h; ++h) {
        for (int w = 0; w < grid_w; ++w) {
            const float hg = linspace(grid_h, h), wg = linspace(grid_w, w);
            const int hf = static_cast<int>(hg), wf = static_cast<int>(wg);
            const int hc = std::min(hf + 1, side - 1), wc = std::min(wf + 1, side - 1);
            const float hfr = hg - static_cast<float>(hf), wfr = wg - static_cast<float>(wf);
            idx.push_back(hf * side + wf);
            idx.push_back(hf * side + wc);
            idx.push_back(hc * side + wf);
            idx.push_back(hc * side + wc);
            wt.push_back((1 - hfr) * (1 - wfr));
            wt.push_back((1 - hfr) * wfr);
            wt.push_back(hfr * (1 - wfr));
            wt.push_back(hfr * wfr);
        }
    }
}

Case make_case(int d, int rows, int patches, Rng& r, bool grid_controls, int grid_h = 0, int grid_w = 0) {
    Case c;
    c.d = d;
    c.rows = rows;
    c.patches = patches;
    c.table.resize(std::size_t(rows) * d);
    for (auto& v : c.table) { v = f32_to_bf16(r.pm1() * 3.0f); }
    c.x.resize(std::size_t(patches) * d);
    for (auto& v : c.x) { v = f32_to_bf16(r.pm1() * 6.0f); }
    if (grid_controls) {
        bilinear_controls(grid_h, grid_w, 48, c.indices, c.weights);
        c.patches = static_cast<int>(c.indices.size() / 4);
        c.x.resize(std::size_t(c.patches) * d);
        for (auto& v : c.x) { v = f32_to_bf16(r.pm1() * 6.0f); }
    } else {
        c.indices.resize(std::size_t(patches) * 4);
        c.weights.resize(std::size_t(patches) * 4);
        for (auto& i : c.indices) { i = static_cast<std::int32_t>(r.next() % static_cast<unsigned>(rows)); }
        for (auto& w : c.weights) { w = r.uni(); }
    }
    return c;
}

std::vector<std::uint16_t> reference(const Case& c, bool swap01 = false, bool shift_index = false, bool drop_residual = false) {
    std::vector<std::uint16_t> out(c.x.size());
    for (int p = 0; p < c.patches; ++p) {
        for (int d = 0; d < c.d; ++d) {
            float position = 0.0f;
            for (int corner = 0; corner < 4; ++corner) {
                const int cc = swap01 ? (corner == 0 ? 1 : corner == 1 ? 0 : corner) : corner;
                std::int32_t idx = c.indices[std::size_t(p) * 4 + corner];
                if (shift_index) { idx += 1; }
                const float w = c.weights[std::size_t(p) * 4 + cc];
                if (idx >= 0 && idx < c.rows) { position = std::fmaf(bf16_to_f32(c.table[std::size_t(idx) * c.d + d]), w, position); }
            }
            const float base = drop_residual ? 0.0f : bf16_to_f32(c.x[std::size_t(p) * c.d + d]);
            out[std::size_t(p) * c.d + d] = f32_to_bf16(base + position);
        }
    }
    return out;
}

std::vector<std::uint16_t> run(const Case& c, bool* threw, std::string* what, DType idx_dtype = DType::I32) {
    auto* d_table = dev_upload(c.table);
    auto* d_idx = dev_upload(c.indices);
    auto* d_w = dev_upload(c.weights);
    auto* d_x = dev_upload(c.x);
    Tensor table(d_table, DType::BF16, {c.d, c.rows});
    Tensor idx(d_idx, idx_dtype, {4, c.patches});
    Tensor w(d_w, DType::FP32, {4, c.patches});
    Tensor x(d_x, DType::BF16, {c.d, c.patches});
    *threw = false;
    try {
        starlight::ops::vision_pos_embed_add(table, idx, w, x, static_cast<hipStream_t>(nullptr));
        CELL_HIP(hipDeviceSynchronize());
    } catch (const std::exception& e) {
        *threw = true;
        *what = e.what();
    }
    auto out = dev_download(d_x, c.x.size());
    dfree(d_table);
    dfree(d_idx);
    dfree(d_w);
    dfree(d_x);
    return out;
}

void one(const char* label, const Case& c) {
    char msg[240];
    bool th = false;
    std::string why;
    const auto dev = run(c, &th, &why);
    const auto want = reference(c);
    const std::size_t diff = th ? c.x.size() : diff_count(dev, want);
    std::snprintf(msg, sizeof msg, "%s: device == host fp32 recipe, bit for bit (%zu of %zu elements differ)%s%s", label, diff, c.x.size(), th ? " THREW: " : "",
                  th ? why.c_str() : "");
    check(!th && diff == 0, msg);
}

}

int main() {
    Rng r(0x706f'7345'6d62ull);
    std::puts("vision_pos_embed cell (HIP): four-corner positional-embedding add, bit-exact vs the fp32 recipe");

    one("tower geometry D=1152, 64x64 patch grid (P=4096), real bilinear controls", make_case(1152, 2304, 0, r, true, 64, 64));
    one("tower geometry D=1152, 30x46 grid (P=1380)", make_case(1152, 2304, 0, r, true, 30, 46));
    one("tower geometry D=1152, P=1", make_case(1152, 2304, 1, r, false));
    one("tower geometry D=1152, P=7 (tail)", make_case(1152, 2304, 7, r, false));
    one("tower geometry D=1152, P=1025 (block tail)", make_case(1152, 2304, 1025, r, false));
    one("non-1152 D=96, P=33 (scalar route of the contract)", make_case(96, 100, 33, r, false));
    one("odd D=77, P=5", make_case(77, 40, 5, r, false));

    {
        Case c = make_case(1152, 2304, 9, r, false);
        c.indices[1] = -1;
        c.indices[6] = 2304;
        c.indices[20] = 1 << 30;
        one("out-of-range corner indices (-1, R, 2^30) contribute nothing", c);
    }
    {
        Case c = make_case(1152, 2304, 6, r, false);
        for (std::size_t i = 0; i < c.weights.size(); i += 3) { c.weights[i] = 0.0f; }
        for (std::size_t i = 0; i < c.table.size(); i += 5) { c.table[i] = 0x8000u; }
        c.weights[5] = 3.0e4f;
        for (std::size_t i = 0; i < c.x.size(); i += 7) { c.x[i] = 0x8000u; }
        one("zero weights, negative-zero table / residual entries, large weight", c);
    }

    {
        Case c = make_case(1152, 2304, 4, r, false);
        bool th = false;
        std::string why;
        const auto before = c.x;
        const auto after = run(c, &th, &why, DType::FP32);
        check(th && diff_count(after, before) == 0, "D1: indices of the wrong dtype are refused and x is untouched");
    }

    {
        Case c = make_case(1152, 2304, 64, r, false);
        bool th = false;
        std::string why;
        const auto dev = run(c, &th, &why);
        const std::size_t d1 = diff_count(dev, reference(c, true));
        const std::size_t d2 = diff_count(dev, reference(c, false, true));
        const std::size_t d3 = diff_count(dev, reference(c, false, false, true));
        char msg[200];
        std::snprintf(msg, sizeof msg, "W1 falsifier: corner weights 0/1 swapped differs from the device in %zu elements", d1);
        check(!th && d1 > 0, msg);
        std::snprintf(msg, sizeof msg, "W2 falsifier: table row index off by one differs from the device in %zu elements", d2);
        check(!th && d2 > 0, msg);
        std::snprintf(msg, sizeof msg, "W3 falsifier: a residual-less add differs from the device in %zu elements", d3);
        check(!th && d3 > 0, msg);
    }
    std::printf("%d failing checks\n", g_fail);
    return finish();
}
