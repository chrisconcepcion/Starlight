#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef PSI_DRILL_FALSIFIER_IGNORE_TRIGGER
#define TRIGGER_PRESENT(p) 0
#else
#define TRIGGER_PRESENT(p) (access((p), F_OK) == 0)
#endif

static FILE* planted(const char* what) {
    const char* psi_s = getenv("PSI_DRILL_PSI");
    const double psi = (psi_s && psi_s[0]) ? atof(psi_s) : 50.0;
    char text[256];
    const int n = snprintf(text, sizeof text,
                           "some avg10=%.2f avg60=%.2f avg300=%.2f total=1000000\nfull avg10=%.2f avg60=%.2f avg300=%.2f total=500000\n", psi, psi, psi, psi / 2, psi / 2, psi / 2);
    char* copy = (char*)malloc((size_t)n + 1);
    if (!copy) return NULL;
    memcpy(copy, text, (size_t)n + 1);
    const char* log = getenv("PSI_DRILL_LOG");
    if (log && log[0]) {
        FILE* (*real_fopen)(const char*, const char*) = (FILE* (*)(const char*, const char*))dlsym(RTLD_NEXT, "fopen");
        FILE* lf = real_fopen ? real_fopen(log, "a") : NULL;
        if (lf) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            fprintf(lf, "%ld.%03ld pid %d planted some avg10=%.2f (%s)\n", (long)ts.tv_sec, ts.tv_nsec / 1000000, (int)getpid(), psi, what);
            fclose(lf);
        }
    }
    return fmemopen(copy, (size_t)n, "r");
}

static FILE* answer(const char* path, const char* mode, const char* sym) {
    FILE* (*real)(const char*, const char*) = (FILE* (*)(const char*, const char*))dlsym(RTLD_NEXT, sym);
    if (!real) return NULL;
    if (path && strcmp(path, "/proc/pressure/memory") == 0 && mode && mode[0] == 'r') {
        const char* trig = getenv("PSI_DRILL_TRIGGER");
        if (!trig || !trig[0]) trig = "/tmp/starlight_psi_drill_on";
        if (TRIGGER_PRESENT(trig)) {
            FILE* f = planted(sym);
            if (f) return f;
        }
    }
    return real(path, mode);
}

FILE* fopen(const char* path, const char* mode) { return answer(path, mode, "fopen"); }
FILE* fopen64(const char* path, const char* mode) { return answer(path, mode, "fopen64"); }
