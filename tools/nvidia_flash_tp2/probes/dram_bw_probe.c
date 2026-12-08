#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static char* g_buf;
static size_t g_bytes;
static int g_chunks;
static volatile int g_stop;
static volatile int g_go;

struct Arg { int cpu; int idx; int n; double bytes; uint64_t sink; };

static inline uint64_t xs(uint64_t* s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }

static __m256i read_range(const char* p, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i + 128 <= n; i += 128) {
        __m256i a = _mm256_load_si256((const __m256i*)(p + i));
        __m256i b = _mm256_load_si256((const __m256i*)(p + i + 32));
        __m256i c = _mm256_load_si256((const __m256i*)(p + i + 64));
        __m256i d = _mm256_load_si256((const __m256i*)(p + i + 96));
        acc = _mm256_xor_si256(acc, _mm256_add_epi8(_mm256_add_epi8(a, b), _mm256_add_epi8(c, d)));
    }
    return acc;
}

static void* worker(void* vp) {
    struct Arg* a = (struct Arg*)vp;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(a->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    uint64_t rng = 0x9e3779b97f4a7c15ull * (uint64_t)(a->idx + 1);
    const size_t chunk = (size_t)1536 * 1024;
    size_t slice = g_bytes / (size_t)a->n / 128 * 128;
    const char* mine = g_buf + slice * (size_t)a->idx;
    __m256i acc = _mm256_setzero_si256();
    while (!g_go) { }
    double bytes = 0;
    while (!g_stop) {
        if (g_chunks) {
            size_t nch = g_bytes / chunk;
            size_t c = xs(&rng) % nch;
            acc = _mm256_xor_si256(acc, read_range(g_buf + c * chunk, chunk));
            bytes += (double)chunk;
        } else {
            acc = _mm256_xor_si256(acc, read_range(mine, slice));
            bytes += (double)slice;
        }
    }
    a->bytes = bytes;
    a->sink = (uint64_t)_mm256_extract_epi64(acc, 0);
    return NULL;
}

int main(int argc, char** argv) {
    const char* cpus = "0";
    double gib = 4, secs = 3;
    const char* mode = "stream";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpus") && i + 1 < argc) cpus = argv[++i];
        else if (!strcmp(argv[i], "--gib") && i + 1 < argc) gib = atof(argv[++i]);
        else if (!strcmp(argv[i], "--secs") && i + 1 < argc) secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    g_chunks = !strcmp(mode, "chunks");
    int list[64], n = 0;
    {
        char* s = strdup(cpus);
        for (char* tok = strtok(s, ","); tok && n < 64; tok = strtok(NULL, ",")) {
            int lo, hi;
            if (sscanf(tok, "%d-%d", &lo, &hi) == 2) { for (int c = lo; c <= hi && n < 64; c++) list[n++] = c; }
            else { lo = atoi(tok); list[n++] = lo; }
        }
        free(s);
    }
    g_bytes = (size_t)(gib * 1024.0 * 1024.0 * 1024.0) / 4096 * 4096;
    g_buf = mmap(NULL, g_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (g_buf == MAP_FAILED) { perror("mmap"); return 1; }
    memset(g_buf, 0x5a, g_bytes);
    pthread_t th[64]; struct Arg arg[64];
    for (int i = 0; i < n; i++) { arg[i].cpu = list[i]; arg[i].idx = i; arg[i].n = n; arg[i].bytes = 0; pthread_create(&th[i], NULL, worker, &arg[i]); }
    struct timespec t0, t1;
    nanosleep(&(struct timespec){0, 200 * 1000 * 1000}, NULL);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    g_go = 1;
    nanosleep(&(struct timespec){(time_t)secs, (long)((secs - (time_t)secs) * 1e9)}, NULL);
    g_stop = 1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    double total = 0, lo = 1e30, hi = 0; uint64_t sink = 0;
    for (int i = 0; i < n; i++) {
        pthread_join(th[i], NULL);
        total += arg[i].bytes; sink ^= arg[i].sink;
        double r = arg[i].bytes / dt / 1e9;
        if (r < lo) lo = r;
        if (r > hi) hi = r;
    }
    printf("mode=%s cpus=%s threads=%d gib=%.1f secs=%.1f  GB/s=%.1f  per-thread min %.1f max %.1f  (sink %llx)\n",
           mode, cpus, n, gib, dt, total / dt / 1e9, lo, hi, (unsigned long long)sink);
    return 0;
}
