#include "cpu_pool_plan.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using starlight::flash_next::CpuPoolPlan;
using starlight::flash_next::format_cpu_list;
using starlight::flash_next::parse_cpu_list;
using starlight::flash_next::plan_cpu_pool;

namespace {

int g_fail = 0;

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text << "\n";
}

struct Fake {
    fs::path root;
    explicit Fake(const std::string& name) {
        root = fs::temp_directory_path() / ("cpu_pool_plan_test_" + std::to_string(::getpid()) + "_" + name);
        fs::remove_all(root);
        fs::create_directories(root);
    }
    ~Fake() { fs::remove_all(root); }
    void cpu(int i, const std::string& siblings) { if (!siblings.empty()) put(root / "devices/system/cpu" / ("cpu" + std::to_string(i)) / "topology/thread_siblings_list", siblings); }
    void hybrid(const std::string& core, const std::string& atom) {
        if (!core.empty()) put(root / "devices/cpu_core/cpus", core);
        if (!atom.empty()) put(root / "devices/cpu_atom/cpus", atom);
    }
};

void expect(const char* name, const CpuPoolPlan& got, const std::string& want, int pc, int ec, int pu, int eu) {
    const std::string have = format_cpu_list(got.cpus);
    const bool ok = have == want && got.p_cores == pc && got.e_cores == ec && got.p_used == pu && got.e_used == eu;
    std::printf("%s: %s  (cpus %s; P %d of %d, E %d of %d)%s\n", ok ? "ok" : "FAIL", name, have.c_str(), got.p_used, got.p_cores, got.e_used, got.e_cores, ok ? "" : ("  WANTED cpus " + want + "; P " + std::to_string(pu) + " of " + std::to_string(pc) + ", E " + std::to_string(eu) + " of " + std::to_string(ec)).c_str());
    if (!ok) ++g_fail;
}

std::vector<int> range(int a, int b) { std::vector<int> v; for (int i = a; i <= b; ++i) v.push_back(i); return v; }

}

int main() {
    {
        const std::vector<int> v = parse_cpu_list("0-3,8,10-11");
        const bool ok = format_cpu_list(v) == "0,1,2,3,8,10,11" && parse_cpu_list("").empty() && format_cpu_list(parse_cpu_list("5")) == "5";
        std::printf("%s: parse_cpu_list / format_cpu_list\n", ok ? "ok" : "FAIL");
        if (!ok) ++g_fail;
    }
    auto box = [](Fake& f) {
        for (int c = 0; c < 8; ++c) { const std::string s = std::to_string(2 * c) + "-" + std::to_string(2 * c + 1); f.cpu(2 * c, s); f.cpu(2 * c + 1, s); }
        for (int c = 16; c < 24; ++c) f.cpu(c, std::to_string(c));
        f.hybrid("0-15", "16-23");
    };
    {
        Fake f("box");
        box(f);
        expect("i9-12900K, every CPU allowed: the pool that measured best (P 0,2,..,10 + E 16..21)", plan_cpu_pool(f.root.string(), range(0, 23)), "0,2,4,6,8,10,16,17,18,19,20,21", 8, 8, 6, 6);
    }
    {
        Fake f("box_small");
        box(f);
        expect("i9-12900K under an affinity mask of CPUs 0-11: six P-cores, two reserved, no E-core", plan_cpu_pool(f.root.string(), range(0, 11)), "0,2,4,6", 6, 0, 4, 0);
    }
    {
        Fake f("box_e");
        box(f);
        expect("i9-12900K, only the E-cores allowed: no P-core, six of the eight E-cores", plan_cpu_pool(f.root.string(), range(16, 23)), "16,17,18,19,20,21", 0, 8, 0, 6);
    }
    {
        Fake f("box_odd");
        box(f);
        std::vector<int> odd;
        for (int c = 1; c < 16; c += 2) odd.push_back(c);
        expect("i9-12900K, only the odd siblings allowed: the lowest allowed sibling of each core carries the thread", plan_cpu_pool(f.root.string(), odd), "1,3,5,7,9,11", 8, 0, 6, 0);
    }
    {
        Fake f("box_noreserve");
        box(f);
        expect("i9-12900K, nothing reserved: all eight P-cores and all eight E-cores", plan_cpu_pool(f.root.string(), range(0, 23), 0, 0), "0,2,4,6,8,10,12,14,16,17,18,19,20,21,22,23", 8, 8, 8, 8);
    }
    {
        Fake f("plain8");
        for (int c = 0; c < 8; ++c) { const std::string s = std::to_string(c) + "," + std::to_string(c + 8); f.cpu(c, s); f.cpu(c + 8, s); }
        expect("plain 8-core CPU with SMT (siblings c and c+8, no hybrid devices): six cores on their first thread", plan_cpu_pool(f.root.string(), range(0, 15)), "0,1,2,3,4,5", 8, 0, 6, 0);
    }
    {
        Fake f("quad");
        for (int c = 0; c < 4; ++c) f.cpu(c, std::to_string(c));
        expect("4 cores without SMT: two", plan_cpu_pool(f.root.string(), range(0, 3)), "0,1", 4, 0, 2, 0);
    }
    {
        Fake f("duo");
        for (int c = 0; c < 2; ++c) f.cpu(c, std::to_string(c));
        expect("2 cores: one is left to the engine", plan_cpu_pool(f.root.string(), range(0, 1)), "0", 2, 0, 1, 0);
    }
    {
        Fake f("solo");
        f.cpu(0, "0");
        expect("1 core: it is used (never an empty pool)", plan_cpu_pool(f.root.string(), range(0, 0)), "0", 1, 0, 1, 0);
    }
    {
        Fake f("blind");
        expect("no topology files at all: every allowed CPU is a core of its own", plan_cpu_pool(f.root.string(), range(0, 3)), "0,1", 4, 0, 2, 0);
    }
    {
        Fake f("none");
        const CpuPoolPlan p = plan_cpu_pool(f.root.string(), {});
        const bool ok = p.cpus.empty();
        std::printf("%s: an empty affinity mask gives an empty plan\n", ok ? "ok" : "FAIL");
        if (!ok) ++g_fail;
    }
    std::printf("%s\n", g_fail == 0 ? "cpu_pool_plan_test: ALL OK" : "cpu_pool_plan_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
