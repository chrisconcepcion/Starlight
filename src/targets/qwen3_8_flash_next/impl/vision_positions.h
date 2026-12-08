#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace starlight::flash_next::vision {

struct Span {
    int begin = 0;
    int n = 0;
    int nx = 0, ny = 0;
};

struct Pos3 {
    int t = 0, h = 0, w = 0;
};

inline int pair_stream(int j, int sec_h, int sec_w) { return (j % 3 == 1 && j < 3 * sec_h) ? 1 : (j % 3 == 2 && j < 3 * sec_w) ? 2 : 0; }

inline std::vector<Pos3> row_positions(const std::vector<Span>& spans, int first, int end) {
    if (end < first) throw std::invalid_argument("row_positions: end before first");
    std::vector<Pos3> out(static_cast<std::size_t>(end - first));
    int at = first, delta = 0;
    auto text = [&](int from, int to) {
        for (int r = from; r < to; ++r) {
            const int p = r - delta;
            out[static_cast<std::size_t>(r - first)] = Pos3{p, p, p};
        }
    };
    for (const Span& s : spans) {
        if (s.n < 1 || s.nx < 1 || s.ny < 1 || static_cast<long long>(s.nx) * s.ny != s.n) throw std::invalid_argument("row_positions: a picture needs n = nx * ny > 0");
        if (s.begin < at || s.begin + s.n > end) throw std::invalid_argument("row_positions: pictures overlap, are out of order, or lie outside the range");
        text(at, s.begin);
        const int v = s.begin - delta;
        for (int i = 0; i < s.n; ++i) out[static_cast<std::size_t>(s.begin + i - first)] = Pos3{v, v + i / s.nx, v + i % s.nx};
        delta += s.n - std::max(s.nx, s.ny);
        at = s.begin + s.n;
    }
    text(at, end);
    return out;
}

}
