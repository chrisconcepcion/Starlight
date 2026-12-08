#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace starlight::ops {

struct LogitDumpRow {
    std::int32_t chosen_id;
    float chosen_z;
    std::int32_t rival_id;
    float rival_z;
};

inline LogitDumpRow logit_dump_scan(const float* col, std::int32_t n) {
    LogitDumpRow r{-1, -1e30f, -1, -1e30f};
    for (std::int32_t i = 0; i < n; ++i) {
        const float v = col[i];
        if (v > r.chosen_z || (v == r.chosen_z && (r.chosen_id < 0 || i < r.chosen_id))) {
            r.rival_z = r.chosen_z; r.rival_id = r.chosen_id;
            r.chosen_z = v; r.chosen_id = i;
        } else if (i != r.chosen_id &&
                   (v > r.rival_z || (v == r.rival_z && (r.rival_id < 0 || i < r.rival_id)))) {
            r.rival_z = v; r.rival_id = i;
        }
    }
    if (r.rival_id < 0) { r.rival_id = r.chosen_id; r.rival_z = r.chosen_z; }
    return r;
}

inline std::string logit_dump_line(const char* arm, long long t, const LogitDumpRow& r) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "{\"arm\":\"%s\",\"t\":%lld,\"token\":%d,\"chosen_logit\":%.9g,"
                  "\"top\":[{\"id\":%d,\"z\":%.9g},{\"id\":%d,\"z\":%.9g}]}",
                  arm, t, r.chosen_id, r.chosen_z, r.chosen_id, r.chosen_z, r.rival_id,
                  r.rival_z);
    return std::string(buf);
}

struct LogitDumpWindow {
    std::vector<LogitDumpRow> rows;
    bool staged = false;
};

inline LogitDumpWindow& logit_dump_window() {
    static LogitDumpWindow w;
    return w;
}

inline int logit_dump_commit_to(FILE* fp, const char* arm, long long& t_next, int count) {
    auto& w = logit_dump_window();
    if (!w.staged) { return 0; }
    int n = count;
    if (static_cast<std::size_t>(n) > w.rows.size()) {
        std::fprintf(stderr, "[logit-dump] commit(%d) OVER staged width %zu -- accept-count "
                             "and verify-window width disagree; committing what exists\n",
                     count, w.rows.size());
        n = static_cast<int>(w.rows.size());
    }
    for (int i = 0; i < n; ++i) {
        std::string line = logit_dump_line(arm, t_next++, w.rows[i]);
        std::fwrite(line.data(), 1, line.size(), fp);
        std::fputc('\n', fp);
    }
    if (fp != nullptr) { std::fflush(fp); }
    w.staged = false;
    w.rows.clear();
    return n;
}

}
