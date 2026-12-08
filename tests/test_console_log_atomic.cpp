#include "serve/console_log.h"

#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cout << "FAIL: " << what << "\n";
    }
}

constexpr int kLoggerThreads = 3;
constexpr int kRawThreads    = 3;
constexpr int kLinesEach     = 6000;

bool is_whole_logger_line(const std::string& line, int* thread_out) {
    static const std::string tail = "] starlight-serve: ";
    if (line.size() < 30 || line[0] != '[' || line[5] != '-' || line[8] != '-' || line[11] != ' ' || line[14] != ':' || line[17] != ':' || line[20] != '.') {
        return false;
    }
    const auto at = line.find(tail);
    if (at == std::string::npos) {
        return false;
    }
    const std::string words = line.substr(at + tail.size());
    int t = -1, n = -1;
    char end[8] = {0};
    if (std::sscanf(words.c_str(), "words from logger thread %d line %d %7s", &t, &n, end) != 3) {
        return false;
    }
    if (std::string(end) != "end") {
        return false;
    }
    if (words.find('[') != std::string::npos || words.find("raw") != std::string::npos) {
        return false;
    }
    *thread_out = t;
    return true;
}

bool is_whole_raw_line(const std::string& line) {
    int t = -1, n = -1;
    char end[8] = {0};
    if (std::sscanf(line.c_str(), "raw line from card thread %d line %d %7s", &t, &n, end) != 3) {
        return false;
    }
    return std::string(end) == "end" && line.rfind("raw line", 0) == 0 && line.find("starlight-serve") == std::string::npos;
}

}

int main() {
    using starlight::serve::ConsoleLogLevel;
    using starlight::serve::write_console_log;

    int fds[2];
    if (pipe(fds) != 0) {
        std::cout << "FAIL: pipe\n";
        return 2;
    }
    const int saved_stderr = dup(2);
    if (saved_stderr < 0 || dup2(fds[1], 2) < 0) {
        std::cout << "FAIL: dup2\n";
        return 2;
    }
    close(fds[1]);

    std::string captured;
    std::thread reader([&] {
        char buf[65536];
        for (;;) {
            const ssize_t got = read(fds[0], buf, sizeof buf);
            if (got <= 0) {
                break;
            }
            captured.append(buf, static_cast<std::size_t>(got));
        }
    });

    std::atomic<bool> go{false};
    std::vector<std::thread> writers;
    for (int t = 0; t < kLoggerThreads; ++t) {
        writers.emplace_back([&, t] {
            while (!go.load()) {
            }
            for (int n = 0; n < kLinesEach; ++n) {
                write_console_log(ConsoleLogLevel::Info, "words from logger thread " + std::to_string(t) + " line " + std::to_string(n) + " end");
            }
        });
    }
    for (int t = 0; t < kRawThreads; ++t) {
        writers.emplace_back([&, t] {
            while (!go.load()) {
            }
            for (int n = 0; n < kLinesEach; ++n) {
                std::fprintf(stderr, "raw line from card thread %d line %d end\n", t, n);
            }
        });
    }
    go.store(true);
    for (auto& w : writers) {
        w.join();
    }

    dup2(saved_stderr, 2);
    close(saved_stderr);
    reader.join();
    close(fds[0]);

    int logger_lines = 0, raw_lines = 0, broken = 0;
    std::string first_broken;
    std::size_t pos = 0;
    while (pos < captured.size()) {
        auto eol = captured.find('\n', pos);
        const bool complete = eol != std::string::npos;
        if (!complete) {
            eol = captured.size();
        }
        const std::string line = captured.substr(pos, eol - pos);
        pos                    = eol + 1;
        int t                  = 0;
        if (complete && is_whole_logger_line(line, &t)) {
            ++logger_lines;
        } else if (complete && is_whole_raw_line(line)) {
            ++raw_lines;
        } else {
            if (broken == 0) {
                first_broken = line.substr(0, 200);
            }
            ++broken;
        }
    }
    std::cout << "lines: " << logger_lines << " through the logger, " << raw_lines << " raw, " << broken << " broken\n";
    check(broken == 0, "every line is a whole logger line or a whole raw line; first broken: \"" + first_broken + "\"");
    check(logger_lines == kLoggerThreads * kLinesEach, "every logger line arrived once (" + std::to_string(logger_lines) + " of " + std::to_string(kLoggerThreads * kLinesEach) + ")");
    check(raw_lines == kRawThreads * kLinesEach, "every raw line arrived once (" + std::to_string(raw_lines) + " of " + std::to_string(kRawThreads * kLinesEach) + ")");

    if (g_failures != 0) {
        std::cout << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "console log atomic test: all checks passed\n";
    return 0;
}
