#include "serve/tool_call_parser.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using starlight::serve::ToolCallStreamFilter;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

template <class F>
bool released_of(const F& filter) {
    if constexpr (requires { filter.released(); }) {
        return filter.released();
    } else {
        (void)filter;
        return false;
    }
}

const std::string kPreamble = "Let me write the table.";
const std::string kHead     = kPreamble + "\n<tool_call>\n<function=write>\n<parameter=path>\ncrc.py\n</parameter>\n<parameter=content>\n";

std::string repeat(const std::string& unit, std::size_t times) {
    std::string out;
    out.reserve(unit.size() * times);
    for (std::size_t i = 0; i < times; ++i) { out += unit; }
    return out;
}

std::string noisy_unit(std::size_t n) {
    std::string unit;
    std::uint32_t x = 2463534242U;
    while (unit.size() < n) {
        x ^= x << 13U;
        x ^= x >> 17U;
        x ^= x << 5U;
        unit.push_back(static_cast<char>('a' + static_cast<int>(x % 26U)));
    }
    return unit;
}

std::string distinct_code(int lines) {
    std::string code;
    for (int i = 0; i < lines; ++i) {
        char line[96];
        std::snprintf(line, sizeof line, "CRC_%d = 0x%08x  # entry %d of the catalogue\n", i, static_cast<unsigned>(i) * 2654435761U, i);
        code += line;
    }
    return code;
}

struct Run {
    std::string published;
    std::size_t before_finish{};
    std::size_t released_at{};
    std::string tail;
    bool released{};
    std::size_t emitted{};
};

Run drive(const std::string& reply, std::size_t chunk, bool is_tool_call_response, ToolCallStreamFilter filter = ToolCallStreamFilter{}) {
    Run run;
    for (std::size_t at = 0; at < reply.size(); at += chunk) {
        run.published += filter.feed(std::string_view(reply).substr(at, chunk));
        if (run.released_at == 0 && released_of(filter)) { run.released_at = run.published.size(); }
    }
    run.before_finish = run.published.size();
    run.tail          = filter.finish(is_tool_call_response);
    run.published += run.tail;
    run.released = released_of(filter);
    run.emitted  = filter.emitted_bytes();
    return run;
}

const std::vector<std::size_t> kChunks = {1, 7, 64, 500, 4096, 16384, std::size_t{1} << 30};

void loop_cells() {
    struct Loop {
        const char* name;
        std::string body;
    };
    const std::vector<Loop> loops = {
        {"zeros with commas (the M2 shape)", repeat("0,", 21000)},
        {"one byte", std::string(42000, 'a')},
        {"a phrase", repeat("Let me think about it. ", 2000)},
        {"seven lines of code", repeat("    for i in range(8):\n        t = (t >> 1) ^ (0xEDB88320 if t & 1 else 0)\n"
                                      "        table.append(t)\n    print(len(table))\n    x = 0\n    y = 1\n    z = 2\n", 300)},
        {"a unit as long as the guard looks for (512)", repeat(noisy_unit(512), 40)},
    };
    for (const Loop& loop : loops) {
        const std::string reply = kHead + loop.body;
        for (std::size_t chunk : kChunks) {
            const Run run = drive(reply, chunk, false);
            const std::string label = std::string(loop.name) + ", chunk " + std::to_string(chunk);
            check(run.before_finish >= kHead.size() + 8192 - 64,
                  label + ": the loop was still held when the reply ended (published " + std::to_string(run.before_finish) + " bytes before the end)");
            check(run.published == reply, label + ": the text that went out is not the text that came in");
            check(run.emitted == run.published.size(), label + ": emitted_bytes() is not the published size");
#ifndef B318_RED
            check(run.released, label + ": the filter does not report the release");
            if (chunk <= 4096) {
                check(run.released_at >= kHead.size() + 8192 - 64 && run.released_at <= kHead.size() + 8192 + 1024 + chunk,
                      label + ": released at " + std::to_string(run.released_at) + " bytes, not within one stride of the span");
            }
#endif
        }
    }
}

void loop_in_the_first_piece_after_the_marker() {
    ToolCallStreamFilter filter;
    const std::string reply = kHead + repeat("0,", 21000);
    const std::string out   = filter.feed(reply);
    check(out == reply, "the first piece after the marker carried a whole loop and it was not all published (" + std::to_string(out.size()) + " of " + std::to_string(reply.size()) + " bytes)");
    check(filter.finish(false).empty(), "finish() returned text after the loop went out");
}

void legitimate_calls_stay_held() {
    const std::string code = distinct_code(700);
    check(code.size() > 27000, "test data: the legitimate write is not 27 KB");
    const std::string call = kHead + code + "</parameter>\n</function>\n</tool_call>";
    for (std::size_t chunk : kChunks) {
        const Run run = drive(call, chunk, true);
        check(run.published == kPreamble, "legitimate 27 KB write, chunk " + std::to_string(chunk) + ": something other than the preamble was published (" + std::to_string(run.published.size()) + " bytes)");
        check(!run.released, "legitimate 27 KB write, chunk " + std::to_string(chunk) + ": released as a loop");
    }

    std::string table;
    for (int i = 0; i < 256; ++i) {
        char item[24];
        std::snprintf(item, sizeof item, "0x%08x, ", static_cast<unsigned>(i) * 40503U + 7U);
        table += item;
    }
    const std::vector<std::string> bodies = {
        table + table.substr(0, 100),
        repeat("0,", 3500) + code.substr(0, 3000),
        repeat("0,", 3000) + code.substr(0, 20000),
        repeat(noisy_unit(513), 40),
    };
    for (const std::string& body : bodies) {
        for (std::size_t chunk : {std::size_t{1}, std::size_t{500}, std::size_t{1} << 30}) {
            const Run run = drive(kHead + body, chunk, false);
            check(!run.released, "a region that is not a loop at its tail was released (chunk " + std::to_string(chunk) + ", " + std::to_string(body.size()) + " bytes)");
            check(run.before_finish == kPreamble.size(), "a region that is not a loop was published before the reply ended");
            check(run.published == kHead + body, "a region that is not a loop did not come out whole at the end");
        }
    }
}

void text_before_the_marker_is_never_held() {
    ToolCallStreamFilter filter;
    std::string out;
    const std::string text = repeat("I will check again. ", 800);
    for (std::size_t at = 0; at < text.size(); at += 50) { out += filter.feed(std::string_view(text).substr(at, 50)); }
    out += filter.finish(false);
    check(out == text, "visible text was changed by the filter");
    check(!released_of(filter), "visible text counted as a released region");
}

void a_legitimate_call_that_trips_the_guard_still_ends_as_a_call() {
    const std::string call = kHead + std::string(20000, '0') + "\n</parameter>\n</function>\n</tool_call>";
    const starlight::serve::ParsedToolCallOutput parsed = starlight::serve::parse_qwen_tool_call_output_serve_compat(call, 64);
    check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1, "test data: the call does not parse as one call");
    const Run run = drive(call, 4096, parsed.is_tool_call_response);
    check(run.tail.empty(), "finish(true) after a call returned text");
    check(run.emitted == run.published.size(), "emitted_bytes() is not the published size");
    check(run.emitted >= parsed.content.size(), "emitted_bytes() is smaller than the call's own preamble");
#ifndef B318_RED
    check(run.released, "20,000 zeros in a call were not released");
#endif
}

#ifndef B318_RED
void the_guard_can_be_switched_off_and_tuned() {
    const std::string reply = kHead + repeat("0,", 21000);
    starlight::serve::ToolRegionLoopGuard off;
    off.span = 0;
    const Run held = drive(reply, 500, false, ToolCallStreamFilter(off));
    check(!held.released && held.before_finish == kPreamble.size(), "span 0 did not switch the guard off");
    check(held.published == reply, "span 0: the text did not come out whole at the end");
    starlight::serve::ToolRegionLoopGuard small;
    small.span   = 1024;
    small.stride = 256;
    const Run early = drive(reply, 64, false, ToolCallStreamFilter(small));
    check(early.released && early.released_at >= kHead.size() + 1024 - 64 && early.released_at <= kHead.size() + 1024 + 256 + 64,
          "a span of 1024 did not release a 42,000-byte loop promptly (released at " + std::to_string(early.released_at) + ")");
}

void periodicity_cells() {
    using starlight::serve::tail_is_periodic;
    check(!tail_is_periodic("abc", 8192, 512), "text shorter than the span counted as periodic");
    check(tail_is_periodic(std::string(8192, 'x'), 8192, 512), "a run of one byte is not periodic");
    check(tail_is_periodic(repeat("0,", 4096), 8192, 512), "period 2 is not periodic");
    check(tail_is_periodic(repeat(noisy_unit(512), 16), 8192, 512), "period 512 is not periodic");
    check(!tail_is_periodic(repeat(noisy_unit(513), 16), 8192, 512), "period 513 counted as periodic");
    check(tail_is_periodic(repeat(noisy_unit(2048), 4), 8192, 4096), "four exact repeats are not enough");
    check(!tail_is_periodic(repeat(noisy_unit(2049), 4).substr(0, 8192), 8192, 4096), "fewer than four repeats counted as periodic");
    check(!tail_is_periodic(repeat("0,", 4096) + "x", 8192, 512), "a loop with a different last byte counted as periodic");
    check(tail_is_periodic(std::string("prefix that is not part of the loop ") + std::string(9000, 'z'), 8192, 512), "a loop after a prefix was not found");
    check(!tail_is_periodic(std::string(9000, 'z'), 0, 512) && !tail_is_periodic(std::string(9000, 'z'), 8192, 0), "span 0 or period 0 did not switch the check off");
}
#endif

}

int main() {
    loop_cells();
    loop_in_the_first_piece_after_the_marker();
    legitimate_calls_stay_held();
    text_before_the_marker_is_never_held();
    a_legitimate_call_that_trips_the_guard_still_ends_as_a_call();
#ifndef B318_RED
    the_guard_can_be_switched_off_and_tuned();
    periodicity_cells();
#endif
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
