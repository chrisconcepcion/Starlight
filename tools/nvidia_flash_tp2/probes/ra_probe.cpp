#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

struct Disk { std::uint64_t sectors = 0, reads = 0, busy_ms = 0; };
static Disk disk_read(const std::string& dev) {
    std::ifstream f("/proc/diskstats");
    std::string l;
    while (std::getline(f, l)) {
        std::istringstream s(l);
        int maj, mnr;
        std::string name;
        std::uint64_t v[12] = {};
        s >> maj >> mnr >> name;
        if (name != dev) continue;
        for (int i = 0; i < 11 && (s >> v[i]); ++i) {}
        Disk d;
        d.reads = v[0];
        d.sectors = v[2];
        d.busy_ms = v[9];
        return d;
    }
    return {};
}

static std::string g_dev = "sda";
static std::size_t g_rec = 1970176;
static int g_n = 48;
static const std::size_t kSlice = std::size_t(3) << 30;
static const long kPage = sysconf(_SC_PAGESIZE);

static void report(const char* mode, std::size_t bytes, double sec, const Disk& a, const Disk& b) {
    const double mb = double(bytes) / 1e6;
    const double dr = double(b.reads - a.reads), ds = double(b.sectors - a.sectors) * 512.0;
    std::printf("%-14s %8.0f MB  %7.2f s  %7.1f MB/s   disk: %6.0f MB read, avg request %6.0f KiB, busy %3.0f %%\n", mode, mb, sec, mb / sec, ds / 1e6, dr > 0 ? ds / dr / 1024.0 : 0.0,
                100.0 * double(b.busy_ms - a.busy_ms) / (sec * 1000.0));
    std::fflush(stdout);
}

static std::size_t g_wstep = 0;
static std::string g_modes;
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ra_probe FILE [--disk sda] [--rec BYTES] [--n N]\n"); return 2; }
    const char* path = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--disk") g_dev = argv[i + 1];
        else if (k == "--rec") g_rec = std::strtoull(argv[i + 1], nullptr, 10);
        else if (k == "--n") g_n = std::atoi(argv[i + 1]);
        else if (k == "--wstep") g_wstep = std::strtoull(argv[i + 1], nullptr, 10);
        else if (k == "--modes") g_modes = argv[i + 1];
    }
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { std::perror("open"); return 1; }
    struct stat st;
    fstat(fd, &st);
    const std::size_t size = std::size_t(st.st_size);
    void* base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { std::perror("mmap"); return 1; }
    const std::uint8_t* mm = static_cast<const std::uint8_t*>(base);
    const std::size_t nslices = size / kSlice;
    std::printf("file %s  %.1f GB  record %zu B  slices of 3 GiB: %zu  disk %s\n", path, double(size) / 1e9, g_rec, nslices, g_dev.c_str());

    std::vector<std::uint8_t> buf(std::size_t(16) << 20);
    std::memset(buf.data(), 1, buf.size());
    int slice_ix = 1;

    auto drop_all = [&] { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); };
    auto records_in = [&](int ix, int n, unsigned seed) {
        std::mt19937_64 rng(seed + unsigned(ix) * 7919u);
        std::vector<std::size_t> offs;
        const std::size_t span = kSlice - g_rec;
        const std::size_t lo = std::size_t(ix) * kSlice;
        while (int(offs.size()) < n) {
            std::size_t o = lo + (rng() % span);
            o &= ~std::size_t(kPage - 1);
            bool clash = false;
            for (auto p : offs) if (o < p + g_rec && p < o + g_rec) { clash = true; break; }
            if (!clash) offs.push_back(o);
        }
        return offs;
    };
    auto want = [&](const std::string& n) { return g_modes.empty() || ("," + g_modes + ",").find("," + n + ",") != std::string::npos; };
    auto next_slice = [&] { const int s = slice_ix++; if (std::size_t(s) >= nslices) { std::fprintf(stderr, "file too small for all modes\n"); std::exit(1); } return s; };
    auto willneed = [&](std::size_t off, std::size_t len) {
        const std::size_t st = g_wstep ? g_wstep : len;
        for (std::size_t o = 0; o < len; o += st) madvise(const_cast<std::uint8_t*>(mm) + off + o, std::min(st, len - o), MADV_WILLNEED);
    };
    auto timed = [&](const char* name, std::size_t bytes, const std::function<void()>& fn) {
        drop_all();
        const Disk a = disk_read(g_dev);
        const auto t0 = clk::now();
        fn();
        const auto t1 = clk::now();
        report(name, bytes, secs(t0, t1), a, disk_read(g_dev));
    };

    if (want("fault_q1")) {
        const int s = next_slice();
        const auto offs = records_in(s, g_n, 1);
        timed("fault_q1", std::size_t(g_n) * g_rec, [&] { for (auto o : offs) std::memcpy(buf.data(), mm + o, g_rec); });
    }
    for (int R : {2, 4, 8}) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "wneed_%d", R);
        if (!want(nm)) continue;
        const int s = next_slice();
        const auto offs = records_in(s, g_n, 2);
        timed(nm, std::size_t(g_n) * g_rec, [&] {
            for (int i = 0; i < g_n; i += R) {
                const int e = std::min(g_n, i + R);
                for (int j = i; j < e; ++j) willneed(offs[std::size_t(j)], g_rec);
                for (int j = i; j < e; ++j) std::memcpy(buf.data(), mm + offs[std::size_t(j)], g_rec);
            }
        });
    }
    if (want("pread_q1")) {
        const int s = next_slice();
        const auto offs = records_in(s, g_n, 3);
        timed("pread_q1", std::size_t(g_n) * g_rec, [&] { for (auto o : offs) { if (pread(fd, buf.data(), g_rec, off_t(o)) < 0) std::perror("pread"); } });
    }
    for (int T : {4, 8}) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "pread_%d", T);
        if (!want(nm)) continue;
        const int s = next_slice();
        const auto offs = records_in(s, g_n, 4);
        timed(nm, std::size_t(g_n) * g_rec, [&] {
            std::atomic<int> next{0};
            std::vector<std::thread> th;
            for (int t = 0; t < T; ++t)
                th.emplace_back([&] {
                    std::vector<std::uint8_t> b(g_rec);
                    for (int i; (i = next.fetch_add(1)) < g_n;) { if (pread(fd, b.data(), g_rec, off_t(offs[std::size_t(i)])) < 0) std::perror("pread"); }
                });
            for (auto& t : th) t.join();
        });
    }

    const std::size_t region = std::size_t(1) << 30, step = std::size_t(32) << 20, win = std::size_t(512) << 20;
    if (want("seq_fault")) {
        const int s = next_slice();
        const std::size_t lo = std::size_t(s) * kSlice;
        timed("seq_fault", region, [&] { for (std::size_t o = 0; o < region; o += buf.size()) std::memcpy(buf.data(), mm + lo + o, std::min(buf.size(), region - o)); });
    }
    if (want("seq_wneed")) {
        const int s = next_slice();
        const std::size_t lo = std::size_t(s) * kSlice;
        timed("seq_wneed", region, [&] {
            std::atomic<std::size_t> consumed{0}, issued{0};
            std::atomic<bool> stop{false};
            std::thread helper([&] {
                while (!stop.load() && issued.load() < region) {
                    if (issued.load() - consumed.load() >= win) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }
                    const std::size_t o = issued.load();
                    willneed(lo + o, std::min(step, region - o));
                    issued.store(o + std::min(step, region - o));
                }
            });
            for (std::size_t o = 0; o < region; o += buf.size()) {
                const std::size_t n = std::min(buf.size(), region - o);
                std::memcpy(buf.data(), mm + lo + o, n);
                consumed.store(o + n);
            }
            stop.store(true);
            helper.join();
        });
    }
    for (int T : {1, 4}) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "seq_pread_%d", T);
        if (!want(nm)) continue;
        const int s = next_slice();
        const std::size_t lo = std::size_t(s) * kSlice;
        timed(nm, region, [&] {
            const std::size_t chunk = std::size_t(8) << 20;
            std::atomic<std::size_t> next{0};
            std::vector<std::thread> th;
            for (int t = 0; t < T; ++t)
                th.emplace_back([&] {
                    std::vector<std::uint8_t> b(chunk);
                    for (std::size_t o; (o = next.fetch_add(chunk)) < region;) { if (pread(fd, b.data(), std::min(chunk, region - o), off_t(lo + o)) < 0) std::perror("pread"); }
                });
            for (auto& t : th) t.join();
        });
    }
    drop_all();
    return 0;
}
