#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "tool_loop_guard.h"

using namespace starlight::flash_next::serve;

static int g_fail = 0;
static void check(bool ok, const char* name, const std::string& detail = "") {
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : ": ", detail.c_str());
    if (!ok) ++g_fail;
}

static std::string repeat(const std::string& unit, std::size_t total) {
    std::string s;
    while (s.size() < total) s += unit;
    s.resize(total);
    return s;
}

static std::string varied(std::size_t n, std::size_t seed) {
    static const char* words[] = {"alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"};
    std::string out;
    std::size_t st = seed;
    while (out.size() < n) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        out += words[(st >> 33) % 12];
        out += ' ';
        out += std::to_string((st >> 40) % 10000);
        out += ' ';
    }
    out.resize(n);
    return out;
}

int main() {
    {
        const std::string loop4 = "head " + repeat("\\x80", 9000);
        check(tail_period(loop4, 4096) == 4, "G1a the period of a \\x80 loop is 4", std::to_string(tail_period(loop4, 4096)));
        check(tail_is_periodic(loop4, 4096, 512), "G1b a \\x80 loop is periodic");
        check(!tail_is_periodic(varied(9000, 1), 4096, 512), "G1c ordinary text is not periodic");
        check(tail_is_periodic(repeat(varied(512, 2), 8192), 4096, 512), "G1d a 512-byte unit repeated 16 times is periodic (period 512 = the limit)");
        check(!tail_is_periodic(repeat(varied(600, 3), 8192), 4096, 512), "G1e a 600-byte unit is over the period limit");
        check(!tail_is_periodic(repeat(varied(1100, 4), 8192), 4096, 2000), "G1f a unit that repeats fewer than four times in the span is not a loop");
        check(!tail_is_periodic(repeat("ab", 100), 4096, 512), "G1g a text shorter than the span is not periodic");
        check(!tail_is_periodic(loop4, 0, 512), "G1h span 0 is never periodic");
        check(tail_is_periodic(varied(5000, 5) + repeat("xyz", 4200), 4096, 512), "G1i a loop that starts after other text is found");
        check(!tail_is_periodic(repeat("xyz", 4200) + varied(300, 6), 4096, 512), "G1j a loop followed by 300 bytes of other text is not (the tail is what repeats)");
    }
    {
        const std::string before = "Writing now.";
        const std::string held = "\n<tool_call>\n<function=write>\n<parameter=content>\n" + repeat("\\x80", 20000);
        const std::string whole = before + held;
        std::string first_released;
        bool same = true, all_released = true;
        for (std::size_t chunk : {std::size_t(1), std::size_t(7), std::size_t(64), std::size_t(1000), std::size_t(5000)}) {
            ToolLoopGuard g(4096);
            std::string out_total, visible_total;
            std::size_t fed = 0;
            std::size_t release_at = 0;
            while (fed < whole.size()) {
                const std::string piece = whole.substr(fed, chunk);
                std::string visible;
                if (fed < before.size()) visible = piece.substr(0, std::min(piece.size(), before.size() - fed));
                fed += piece.size();
                visible_total += visible;
                const std::string out = g.feed(piece, visible);
                if (!out.empty() && release_at == 0) {
                    release_at = fed;
                    out_total = out;
                }
                if (g.released()) break;
            }
            all_released = all_released && g.released();
            const bool prefix_ok = (visible_total + out_total) == whole.substr(0, visible_total.size() + out_total.size());
            if (!prefix_ok) same = false;
            if (chunk == 1) first_released = out_total.substr(0, 60);
            char buf[200];
            std::snprintf(buf, sizeof(buf), "chunk %zu: released at %zu bytes fed, released text %zu bytes, prefix intact %d", chunk, release_at, out_total.size(), prefix_ok ? 1 : 0);
            check(g.released() && prefix_ok && release_at >= before.size() + 4096 && release_at <= before.size() + 4096 + 1024 + chunk + 60, "G2 release point and text, whatever the chunking", buf);
        }
        check(same && all_released, "G2z every chunking released and the text before the marker was not repeated in the released text");
    }
    {
        ToolLoopGuard g(4096);
        const std::string plain = varied(300000, 7);
        bool ever = false;
        for (std::size_t off = 0; off < plain.size(); off += 97) {
            const std::string piece = plain.substr(off, 97);
            if (!g.feed(piece, piece).empty()) ever = true;
        }
        check(!ever && !g.released() && g.held_bytes() == 0, "G3a plain text (nothing held) never releases and holds nothing");
        ToolLoopGuard h(4096);
        const std::string held = "<tool_call>\n<function=write>\n<parameter=content>\n" + varied(120000, 8);
        bool ever2 = false;
        for (std::size_t off = 0; off < held.size(); off += 61) ever2 = !h.feed(held.substr(off, 61), "").empty() || ever2;
        check(!ever2 && !h.released() && h.held_bytes() == held.size(), "G3b 120 KB of ordinary held text never releases");
        ToolLoopGuard z(0);
        const std::string lp = repeat("\\x80", 40000);
        bool ever3 = false;
        for (std::size_t off = 0; off < lp.size(); off += 64) ever3 = !z.feed(lp.substr(off, 64), "").empty() || ever3;
        check(!ever3 && !z.on(), "G3c span 0 is off");
    }
    std::printf("%s: %d cell(s) failed\n", g_fail == 0 ? "ALL PASS" : "NOT GREEN", g_fail);
    return g_fail == 0 ? 0 : 1;
}
