#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/mman.h>

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

static int env_int(const char* name, int fallback) {
    const char* v = getenv(name);
    return v ? atoi(v) : fallback;
}

int madvise(void* addr, size_t len, int advice) {
    static int (*real)(void*, size_t, int);
    static int collapse_calls;
    if (!real) real = (int (*)(void*, size_t, int))dlsym(RTLD_NEXT, "madvise");
    if (advice == MADV_COLLAPSE) {
        const int from = env_int("HOST_PROBE_SHIM_REFUSE_NTH", 2);
        const int count = env_int("HOST_PROBE_SHIM_REFUSE_COUNT", 1);
        ++collapse_calls;
        if (collapse_calls >= from && collapse_calls < from + count) {
            errno = env_int("HOST_PROBE_SHIM_ERRNO", ENOMEM);
            return -1;
        }
    }
    return real(addr, len, advice);
}
