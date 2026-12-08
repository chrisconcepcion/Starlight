#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace starlight::flash_next {

inline std::vector<int> parse_cpu_list(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long a = std::strtol(p, &e, 10);
        if (e == p) break;
        long b = a;
        if (*e == '-') {
            p = e + 1;
            b = std::strtol(p, &e, 10);
        }
        for (long c = a; c <= b && c < 4096; ++c) v.push_back(static_cast<int>(c));
        p = e;
        if (*p == ',') ++p;
    }
    return v;
}

inline std::string format_cpu_list(const std::vector<int>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

inline std::string read_first_line(const std::string& path) {
    std::string s;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[1024];
        if (std::fgets(buf, sizeof buf, f)) s = buf;
        std::fclose(f);
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

struct CpuPoolPlan {
    std::vector<int> cpus;
    int p_cores = 0, e_cores = 0;
    int p_used = 0, e_used = 0;
    bool hybrid = false;
    std::string note;
};

inline CpuPoolPlan plan_cpu_pool(const std::string& sysfs, const std::vector<int>& allowed, int reserve_p = 2, int reserve_e = 2) {
    CpuPoolPlan plan;
    const std::set<int> allow(allowed.begin(), allowed.end());
    const std::vector<int> pc = parse_cpu_list(read_first_line(sysfs + "/devices/cpu_core/cpus"));
    const std::vector<int> ec = parse_cpu_list(read_first_line(sysfs + "/devices/cpu_atom/cpus"));
    const std::set<int> eset(ec.begin(), ec.end());
    plan.hybrid = !pc.empty() && !ec.empty();
    struct Core { int key; int use; bool e; };
    std::map<int, Core> cores;
    for (const int c : allow) {
        const std::vector<int> sv = parse_cpu_list(read_first_line(sysfs + "/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"));
        const int key = sv.empty() ? c : *std::min_element(sv.begin(), sv.end());
        const auto it = cores.find(key);
        if (it == cores.end()) cores[key] = Core{key, c, plan.hybrid && eset.count(c) > 0};
        else if (c < it->second.use) it->second.use = c;
    }
    std::vector<Core> P, E;
    for (const auto& kv : cores) (kv.second.e ? E : P).push_back(kv.second);
    plan.p_cores = static_cast<int>(P.size());
    plan.e_cores = static_cast<int>(E.size());
    const int rp = std::min(std::max(0, reserve_p), std::max(0, plan.p_cores - 1));
    const int re = std::min(std::max(0, reserve_e), plan.e_cores);
    P.resize(P.size() - static_cast<std::size_t>(rp));
    E.resize(E.size() - static_cast<std::size_t>(re));
    for (const Core& c : P) plan.cpus.push_back(c.use);
    for (const Core& c : E) plan.cpus.push_back(c.use);
    plan.p_used = static_cast<int>(P.size());
    plan.e_used = static_cast<int>(E.size());
    char buf[320];
    std::snprintf(buf, sizeof buf, "CPU-expert pool (auto): %d of %d P-cores and %d of %d E-cores%s, one thread each: CPUs %s (the highest %d P-cores and %d E-cores are left to the engine's own threads)", plan.p_used, plan.p_cores,
                  plan.e_used, plan.e_cores, plan.hybrid ? "" : " (no hybrid CPU: all cores count as P)", format_cpu_list(plan.cpus).c_str(), rp, re);
    plan.note = buf;
    return plan;
}

}
