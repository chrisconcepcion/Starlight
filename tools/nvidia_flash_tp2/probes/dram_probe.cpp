#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

static std::vector<int> parse_cpus(const std::string& list) {
    std::vector<int> v;
    size_t i = 0;
    while (i < list.size()) {
        size_t j = list.find(',', i);
        std::string tok = list.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = tok.find('-');
        int a = std::atoi(tok.c_str()), b = d == std::string::npos ? a : std::atoi(tok.c_str() + d + 1);
        for (int c = a; c <= b; ++c) v.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return v;
}

static volatile uint64_t sink;

static void worker(int cpu, size_t bytes, double seconds, const std::string& op, std::atomic<int>* ready, std::atomic<int>* go, double* out_bytes) {
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof set, &set);
    }
    char* a = static_cast<char*>(aligned_alloc(64, bytes));
    char* b = static_cast<char*>(aligned_alloc(64, bytes));
    std::memset(a, 1, bytes);
    std::memset(b, 2, bytes);
    ready->fetch_add(1);
    while (go->load() == 0) std::this_thread::yield();
    auto t0 = std::chrono::steady_clock::now();
    double moved = 0;
    uint64_t acc = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        if (op == "read") {
            __m256i s = _mm256_setzero_si256();
            for (size_t i = 0; i < bytes; i += 128) {
                s = _mm256_add_epi64(s, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i)));
                s = _mm256_add_epi64(s, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 32)));
                s = _mm256_add_epi64(s, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 64)));
                s = _mm256_add_epi64(s, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 96)));
            }
            alignas(32) uint64_t t[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(t), s);
            acc += t[0] + t[1] + t[2] + t[3];
        } else if (op == "write") {
            std::memset(a, int(acc & 0xff) + 3, bytes);
            acc += 1;
        } else {
            std::memcpy(b, a, bytes);
            acc += b[bytes / 2];
        }
        moved += double(bytes);
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sink = acc;
    *out_bytes = moved / dt;
    std::free(a);
    std::free(b);
}

int main(int argc, char** argv) {
    std::string op = "read", cpus;
    int threads = 1;
    double mib = 128, seconds = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); } return std::string(argv[++i]); };
        if (a == "--op") op = nxt();
        else if (a == "--threads") threads = std::atoi(nxt().c_str());
        else if (a == "--cpu-list") cpus = nxt();
        else if (a == "--mib") mib = std::atof(nxt().c_str());
        else if (a == "--seconds") seconds = std::atof(nxt().c_str());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    std::vector<int> cl = parse_cpus(cpus);
    std::atomic<int> ready{0}, go{0};
    std::vector<double> bw(threads, 0.0);
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t) th.emplace_back(worker, cl.empty() ? -1 : cl[t % cl.size()], size_t(mib * 1048576.0), seconds, op, &ready, &go, &bw[t]);
    while (ready.load() < threads) std::this_thread::yield();
    go.store(1);
    for (auto& t : th) t.join();
    double sum = 0;
    for (double x : bw) sum += x;
    std::printf("{\"op\":\"%s\",\"threads\":%d,\"cpu_list\":\"%s\",\"mib_per_thread\":%.0f,\"seconds\":%.1f,\"gbps\":%.2f}\n", op.c_str(), threads, cpus.c_str(), mib, seconds, sum / 1e9);
    return 0;
}
