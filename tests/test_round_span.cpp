#include "runtime/tp2/round_span.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using starlight::runtime::tp2::RoundSpans;
using Clock = std::chrono::steady_clock;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++failures; }
}

bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

Clock::time_point at(int ms) { return Clock::time_point{} + std::chrono::milliseconds(ms); }

}

int main() {
    {
        RoundSpans s;
        for (int i = 0; i < 10; ++i) { s.note(1, at(i * 25), at(i * 25 + 20), 4); }
        check(s.lines().empty(), "one lane: no line");
        check(s.best(1).rounds == 10 && s.best(1).tokens == 40, "one lane: its own stretch is kept (for a reader that wants it)");
    }
    {
        RoundSpans s;
        for (int i = 0; i < 10; ++i) { s.note(2, at(100 + i * 25), at(100 + i * 25 + 20), 7); }
        const auto& b = s.best(2);
        check(b.rounds == 10 && b.tokens == 70, "two lanes: rounds and words are summed");
        check(near(b.span_ms(), 245.0), "two lanes: the span is first start to last end");
        check(near(b.tokens_per_second(), 70.0 * 1000.0 / 245.0, 1e-3), "two lanes: words per second = words / span");
        check(s.lines().find("[MB-SPAN] lanes=2 rounds=10 tokens=70 span_ms=245.0 tok_per_s=285.7") == 0, "two lanes: the line says it in the harness's words");
    }
    {
        RoundSpans s;
        int t = 0;
        for (int i = 0; i < 12; ++i, t += 22) { s.note(1, at(t), at(t + 20), 3); }
        for (int i = 0; i < 14; ++i, t += 26) { s.note(2, at(t), at(t + 24), 7); }
        const auto& b = s.best(2);
        check(b.rounds == 14 && b.tokens == 98, "stagger: the one-lane rounds are not in the two-lane stretch");
        check(near(b.span_ms(), 13 * 26 + 24.0), "stagger: the span starts at the first round with two lanes");
    }
    {
        RoundSpans s;
        int t = 0;
        for (int i = 0; i < 5; ++i, t += 25) { s.note(2, at(t), at(t + 20), 6); }
        s.note(3, at(t), at(t + 30), 9); t += 30;
        for (int i = 0; i < 8; ++i, t += 25) { s.note(2, at(t), at(t + 20), 6); }
        s.note(1, at(t), at(t + 20), 3); t += 25;
        for (int i = 0; i < 4; ++i, t += 25) { s.note(2, at(t), at(t + 20), 6); }
        const auto& b = s.best(2);
        check(b.rounds == 8 && b.tokens == 48, "broken stretches: the one with the most words is the one reported");
        check(near(b.span_ms(), 7 * 25 + 20.0), "broken stretches: the span is that stretch's own, not from the first round of the run");
        check(s.best(3).rounds == 1 && s.best(1).rounds == 1, "broken stretches: the other numbers of lanes keep their own");
    }
    {
        RoundSpans s;
        int t = 0;
        for (int i = 0; i < 6; ++i, t += 25) { s.note(2, at(t), at(t + 20), 6); }
        s.note(1, at(t), at(t + 20), 3); t += 25;
        for (int i = 0; i < 9; ++i, t += 25) { s.note(2, at(t), at(t + 20), 6); }
        check(s.best(2).rounds == 9 && s.best(2).tokens == 54, "a later stretch with more words replaces the earlier one");
    }
    {
        RoundSpans s;
        s.note(3, at(0), at(30), 9);
        s.note(3, at(30), at(60), 9);
        s.note(0, at(0), at(10), 1);
        s.note(99, at(0), at(10), 1);
        s.note(2, at(60), at(80), 6);
        const std::string l = s.lines();
        const auto p2 = l.find("lanes=2 "), p3 = l.find("lanes=3 ");
        check(p2 != std::string::npos && p3 != std::string::npos && p2 < p3, "lines: lanes=2 before lanes=3");
        check(l.find("lanes=3 rounds=2 tokens=18 span_ms=60.0 tok_per_s=300.0") != std::string::npos, "lines: lanes=3 carries its own numbers");
        check(s.best(0).rounds == 0 && s.best(99).rounds == 0, "lines: a lane count of 0 or beyond the table is ignored");
    }
    {
        RoundSpans s;
        s.note(2, at(10), at(60), 7);
        check(near(s.best(2).span_ms(), 50.0) && near(s.best(2).tokens_per_second(), 140.0, 1e-9), "one round: span is the round's length");
    }
    {
        RoundSpans s;
        s.note(8, at(0), at(40), 24);
        s.note(8, at(40), at(80), 24);
        check(s.lines().find("lanes=8 rounds=2 tokens=48 span_ms=80.0 tok_per_s=600.0") != std::string::npos, "the largest lane count of the table has its line");
    }
    if (failures != 0) { std::printf("round span: %d check(s) failed\n", failures); return 1; }
    std::printf("round span: all checks passed\n");
    return 0;
}
