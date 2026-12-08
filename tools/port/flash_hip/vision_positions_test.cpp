#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "vision_positions.h"

using namespace starlight::flash_next::vision;

static int g_fail = 0, g_n = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        ++g_n;                                                        \
        if (!(cond)) {                                                \
            ++g_fail;                                                 \
            std::printf("FAIL  line %d: %s   ", __LINE__, #cond);     \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
        }                                                             \
    } while (0)

struct Item {
    int text = 0;
    int nx = 0, ny = 0;
};

static std::vector<Pos3> reference(const std::vector<Item>& layout, std::vector<Span>* spans_out) {
    std::vector<Pos3> out;
    int next = 0;
    for (const Item& it : layout) {
        if (it.text > 0) {
            for (int i = 0; i < it.text; ++i) {
                out.push_back({next, next, next});
                ++next;
            }
        } else {
            const int v = next;
            if (spans_out) spans_out->push_back({static_cast<int>(out.size()), it.nx * it.ny, it.nx, it.ny});
            for (int r = 0; r < it.ny; ++r)
                for (int c = 0; c < it.nx; ++c) out.push_back({v, v + r, v + c});
            next = v + std::max(it.nx, it.ny);
        }
    }
    return out;
}

static bool same(const std::vector<Pos3>& a, const std::vector<Pos3>& b, std::size_t offset) {
    if (a.size() + offset != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].t != b[i + offset].t || a[i].h != b[i + offset].h || a[i].w != b[i + offset].w) return false;
    return true;
}

static void layout_case(const char* name, const std::vector<Item>& layout, int tail_text = 7) {
    std::vector<Item> l = layout;
    l.push_back({tail_text, 0, 0});
    std::vector<Span> spans;
    const std::vector<Pos3> ref = reference(l, &spans);
    const int total = static_cast<int>(ref.size());
    std::vector<Pos3> got;
    bool threw = false;
    try {
        got = row_positions(spans, spans.empty() ? 0 : spans.front().begin, total);
    } catch (const std::exception& e) {
        threw = true;
        std::printf("      %s: threw %s\n", name, e.what());
    }
    const std::size_t off = spans.empty() ? 0 : static_cast<std::size_t>(spans.front().begin);
    CHECK(!threw && same(got, ref, off), "%s: positions differ from the sequential reference", name);
}

int main() {
    {
        std::vector<int> t, h, w;
        for (int j = 0; j < 32; ++j) {
            const int s = pair_stream(j, 11, 10);
            (s == 0 ? t : s == 1 ? h : w).push_back(j);
        }
        CHECK(t.size() == 11 && h.size() == 11 && w.size() == 10, "stream sizes %zu %zu %zu", t.size(), h.size(), w.size());
        CHECK(h.front() == 1 && h.back() == 31 && w.front() == 2 && w.back() == 29 && t.front() == 0 && t.back() == 30, "ends");
        bool ok = true;
        for (std::size_t i = 0; i + 1 < h.size(); ++i) ok = ok && h[i + 1] - h[i] == 3;
        for (std::size_t i = 0; i + 1 < w.size(); ++i) ok = ok && w[i + 1] - w[i] == 3;
        CHECK(ok, "stride 3");
    }

    layout_case("no picture", {{5, 0, 0}});
    layout_case("a picture first", {{0, 4, 3}, {6, 0, 0}});
    layout_case("a picture in the middle", {{10, 0, 0}, {0, 20, 15}, {12, 0, 0}});
    layout_case("a picture last (prompt ends with it)", {{10, 0, 0}, {0, 5, 5}}, 1);
    layout_case("a wide, one-row picture", {{3, 0, 0}, {0, 9, 1}, {2, 0, 0}});
    layout_case("a tall, one-column picture", {{3, 0, 0}, {0, 1, 9}, {2, 0, 0}});
    layout_case("a 1 x 1 picture", {{3, 0, 0}, {0, 1, 1}, {2, 0, 0}});
    layout_case("two pictures with the markers between them", {{4, 0, 0}, {0, 6, 4}, {2, 0, 0}, {0, 3, 8}, {5, 0, 0}});
    layout_case("two pictures one right after the other", {{4, 0, 0}, {0, 6, 4}, {0, 3, 8}, {5, 0, 0}});
    layout_case("three pictures", {{1, 0, 0}, {0, 2, 2}, {3, 0, 0}, {0, 7, 5}, {3, 0, 0}, {0, 4, 6}, {9, 0, 0}});
    layout_case("a 1024-row picture", {{20, 0, 0}, {0, 32, 32}, {30, 0, 0}});

    {
        const std::vector<Span> spans = {{3, 8, 4, 2}};
        const std::vector<Pos3> p = row_positions(spans, 3, 13);
        CHECK(p.size() == 10, "size");
        CHECK(p[0].t == 3 && p[0].h == 3 && p[0].w == 3, "first picture row is at the picture's start");
        CHECK(p[3].t == 3 && p[3].h == 3 && p[3].w == 6, "row 0, column 3: width + 3");
        CHECK(p[4].t == 3 && p[4].h == 4 && p[4].w == 3, "row 1, column 0: height + 1");
        CHECK(p[7].t == 3 && p[7].h == 4 && p[7].w == 6, "row 1, column 3");
        CHECK(p[8].t == 7 && p[8].h == 7 && p[8].w == 7, "the text after the picture continues at start + max(4, 2) = 7");
        CHECK(p[9].t == 8, "and goes on by one");
    }

    auto throws = [](const std::vector<Span>& s, int first, int end) {
        try {
            (void)row_positions(s, first, end);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(throws({{3, 7, 4, 2}}, 3, 20), "n != nx * ny is refused");
    CHECK(throws({{3, 8, 4, 2}, {5, 8, 4, 2}}, 3, 30), "overlapping pictures are refused");
    CHECK(throws({{10, 8, 4, 2}, {3, 8, 4, 2}}, 3, 30), "out-of-order pictures are refused");
    CHECK(throws({{3, 8, 4, 2}}, 3, 8), "a picture past the end is refused");
    CHECK(throws({{3, 8, 4, 2}}, 4, 30), "a picture before `first` is refused");
    CHECK(throws({}, 5, 3), "end before first is refused");

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "OK", g_n, g_fail);
    return g_fail ? 1 : 0;
}
