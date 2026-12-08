#include "cpu_miss.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace starlight::flash_next::cpumiss;

namespace {
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct LayerRow {
    int layer = 0;
    int g_type = 0, u_type = 0, d_type = 0;
    std::uint64_t g_off = 0, u_off = 0, d_off = 0, g_bytes = 0, u_bytes = 0, d_bytes = 0;
    std::string g_name, d_name;
};

std::vector<LayerRow> read_layers(const char* path) {
    std::vector<LayerRow> v;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        LayerRow r;
        if (is >> r.layer >> r.g_type >> r.g_off >> r.g_bytes >> r.u_type >> r.u_off >> r.u_bytes >> r.d_type >> r.d_off >> r.d_bytes >> r.g_name >> r.d_name) v.push_back(r);
    }
    return v;
}

void* aligned(std::size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, (n + 4095) & ~std::size_t(4095)) != 0) std::abort();
    return p;
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    std::string t(s);
    std::istringstream is(t);
    std::string x;
    while (std::getline(is, x, ',')) v.push_back(std::atoi(x.c_str()));
    return v;
}

double pct(std::vector<double>& v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, std::size_t(p * double(v.size())))];
}
}

int main(int argc, char** argv) {
    const char *gguf = nullptr, *layers_file = nullptr;
    std::vector<int> want_layers, pairs_list = {1, 2, 3, 4, 6, 8};
    int pool = 64, iters = 400, tokens = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (std::fprintf(stderr, "missing value after %s\n", a.c_str()), std::exit(2), nullptr); };
        if (a == "--gguf") gguf = next();
        else if (a == "--layers") layers_file = next();
        else if (a == "--layer") want_layers.push_back(std::atoi(next()));
        else if (a == "--pool") pool = std::atoi(next());
        else if (a == "--iters") iters = std::atoi(next());
        else if (a == "--tokens") tokens = std::atoi(next());
        else if (a == "--pairs") pairs_list = parse_list(next());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!gguf || !layers_file) { std::fprintf(stderr, "usage: cpu_miss_bench --gguf FILE --layers layers.txt [--layer N]... [--pool P] [--iters N] [--tokens T] [--pairs a,b,c]\n"); return 2; }
    Executor* ex = Executor::instance();
    if (!ex) { std::fprintf(stderr, "the executor is not available (set STARLIGHT_FN_CPU_GGML)\n"); return 3; }
    const int fd = open(gguf, O_RDONLY);
    if (fd < 0) { std::perror("open"); return 2; }
    struct stat st {};
    fstat(fd, &st);
    const auto rows = read_layers(layers_file);
    const int D = 2560, FF = 640, NE = 512;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> rd(-1.f, 1.f);
    std::vector<float> x(std::size_t(tokens) * D);
    for (auto& v : x) v = rd(rng);
    std::printf("threads %d, library %s, pool %d experts a layer, %d iterations, %d tokens\n", ex->threads(), ex->library(), pool, iters, tokens);
    std::printf("%-5s %-9s %-7s %5s | %9s %9s %9s %9s | %9s\n", "layer", "gate/up", "down", "pairs", "med us", "p10 us", "p90 us", "max us", "us a pair");
    for (const auto& r : rows) {
        if (!want_layers.empty() && std::find(want_layers.begin(), want_layers.end(), r.layer) == want_layers.end()) continue;
        if (r.g_off + r.g_bytes > std::uint64_t(st.st_size) || r.d_off + r.d_bytes > std::uint64_t(st.st_size)) { std::printf("layer %d: offsets beyond the file\n", r.layer); continue; }
        const std::size_t gb = r.g_bytes / NE, ub = r.u_bytes / NE, db = r.d_bytes / NE;
        Shape sh;
        sh.gu_type = r.g_type;
        sh.d_type = r.d_type;
        sh.D = D;
        sh.FF = FF;
        sh.gu_row = gb / FF;
        sh.d_row = db / D;
        if (!ex->supports(sh.gu_type, sh.d_type, D, FF)) { std::printf("layer %d: no CPU kernels for %s / %s\n", r.layer, r.g_name.c_str(), r.d_name.c_str()); continue; }
        std::vector<std::uint8_t*> G(pool), U(pool), Dn(pool);
        std::vector<int> pick(pool);
        for (int p = 0; p < pool; ++p) pick[p] = (p * 7 + r.layer * 13) % NE;
        for (int p = 0; p < pool; ++p) {
            G[p] = static_cast<std::uint8_t*>(aligned(gb));
            U[p] = static_cast<std::uint8_t*>(aligned(ub));
            Dn[p] = static_cast<std::uint8_t*>(aligned(db));
            if (pread(fd, G[p], gb, off_t(r.g_off + std::uint64_t(pick[p]) * gb)) != ssize_t(gb) || pread(fd, U[p], ub, off_t(r.u_off + std::uint64_t(pick[p]) * ub)) != ssize_t(ub) ||
                pread(fd, Dn[p], db, off_t(r.d_off + std::uint64_t(pick[p]) * db)) != ssize_t(db)) { std::perror("pread"); return 2; }
        }
        std::vector<std::vector<float>> out(16, std::vector<float>(D));
        Call call;
        for (const int np : pairs_list) {
            std::vector<double> t;
            t.reserve(std::size_t(iters));
            std::vector<PairSpec> specs(static_cast<std::size_t>(np));
            for (int it = -20; it < iters; ++it) {
                for (int i = 0; i < np; ++i) {
                    const int e = static_cast<int>(rng() % std::uint32_t(pool));
                    PairSpec& ps = specs[std::size_t(i)];
                    ps.gate = G[std::size_t(e)];
                    ps.up = U[std::size_t(e)];
                    ps.down = Dn[std::size_t(e)];
                    ps.token = i % tokens;
                    ps.out = out[std::size_t(i)].data();
                }
                const double t0 = now_us();
                ex->run(call, sh, x.data(), specs.data(), np);
                const double t1 = now_us();
                if (it >= 0) t.push_back(t1 - t0);
                const double gap = now_us() + 40.0;
                while (now_us() < gap) {}
            }
            std::vector<double> t2 = t;
            const double med = pct(t, 0.5), p10 = pct(t, 0.1), p90 = pct(t, 0.9), mx = t.back();
            std::printf("%-5d %-9s %-7s %5d | %9.1f %9.1f %9.1f %9.1f | %9.1f\n", r.layer, r.g_name.c_str(), r.d_name.c_str(), np, med, p10, p90, mx, med / np);
            std::fflush(stdout);
            (void)t2;
        }
        for (int p = 0; p < pool; ++p) { std::free(G[p]); std::free(U[p]); std::free(Dn[p]); }
    }
    return 0;
}
