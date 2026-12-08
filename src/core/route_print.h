#pragma once
#include <cstdio>
#include <mutex>
#include <set>
#include <string>

namespace starlight {

template <typename... Args>
void route_print_once(const char* fmt, Args... args) {
    char buf[256];
    std::snprintf(buf, sizeof buf, fmt, args...);
    static std::mutex mu;
    static std::set<std::string> seen;
    const std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(buf).second) {
        std::fprintf(stderr, "%s\n", buf);
        std::fflush(stderr);
    }
}

}
