#define _GNU_SOURCE
#include <execinfo.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <ucontext.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <time.h>

static void handler(int sig, siginfo_t* si, void* uc_) {
    ucontext_t* uc = (ucontext_t*)uc_;
    char name[32] = {0};
    prctl(PR_GET_NAME, name, 0, 0, 0);
    char buf[512];
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    int n = snprintf(buf, sizeof buf, "\n=== segv_bt: signal %d (%s) tid %ld thread '%s' fault addr %p code %d at %ld.%03ld\n", sig, strsignal(sig), (long)syscall(SYS_gettid), name, si->si_addr, si->si_code, (long)ts.tv_sec, ts.tv_nsec / 1000000);
    write(2, buf, n);
#ifdef __x86_64__
    n = snprintf(buf, sizeof buf, "rip %llx rsp %llx rbx %llx rax %llx rdi %llx rsi %llx rdx %llx rcx %llx r12 %llx r13 %llx r14 %llx r15 %llx\n",
                 (unsigned long long)uc->uc_mcontext.gregs[REG_RIP], (unsigned long long)uc->uc_mcontext.gregs[REG_RSP], (unsigned long long)uc->uc_mcontext.gregs[REG_RBX],
                 (unsigned long long)uc->uc_mcontext.gregs[REG_RAX], (unsigned long long)uc->uc_mcontext.gregs[REG_RDI], (unsigned long long)uc->uc_mcontext.gregs[REG_RSI],
                 (unsigned long long)uc->uc_mcontext.gregs[REG_RDX], (unsigned long long)uc->uc_mcontext.gregs[REG_RCX], (unsigned long long)uc->uc_mcontext.gregs[REG_R12],
                 (unsigned long long)uc->uc_mcontext.gregs[REG_R13], (unsigned long long)uc->uc_mcontext.gregs[REG_R14], (unsigned long long)uc->uc_mcontext.gregs[REG_R15]);
    write(2, buf, n);
#endif
    void* frames[64];
    int cnt = backtrace(frames, 64);
    backtrace_symbols_fd(frames, cnt, 2);
    FILE* f = fopen("/proc/self/maps", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof line, f)) if (strstr(line, "flash_next") || strstr(line, "libcudart") || strstr(line, "libcuda.so") || strstr(line, "[heap]")) write(2, line, strlen(line));
        fclose(f);
    }
    write(2, "=== end segv_bt\n", 16);
    signal(sig, SIG_DFL);
    raise(sig);
}


#include <dlfcn.h>
static void trace(const char* what) {
    char name[32] = {0};
    prctl(PR_GET_NAME, name, 0, 0, 0);
    char buf[256];
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    int n = snprintf(buf, sizeof buf, "\n=== segv_bt: %s called by tid %ld thread '%s' at %ld.%03ld\n", what, (long)syscall(SYS_gettid), name, (long)ts.tv_sec, ts.tv_nsec / 1000000);
    write(2, buf, n);
    void* frames[64];
    int cnt = backtrace(frames, 64);
    backtrace_symbols_fd(frames, cnt, 2);
    write(2, "=== end trace\n", 14);
}
void exit(int code) { static void (*real)(int) = 0; if (!real) real = (void (*)(int))dlsym(RTLD_NEXT, "exit"); trace("exit"); real(code); __builtin_unreachable(); }
void _exit(int code) { static void (*real)(int) = 0; if (!real) real = (void (*)(int))dlsym(RTLD_NEXT, "_exit"); trace("_exit"); real(code); __builtin_unreachable(); }
void _Exit(int code) { static void (*real)(int) = 0; if (!real) real = (void (*)(int))dlsym(RTLD_NEXT, "_Exit"); trace("_Exit"); real(code); __builtin_unreachable(); }
void quick_exit(int code) { static void (*real)(int) = 0; if (!real) real = (void (*)(int))dlsym(RTLD_NEXT, "quick_exit"); trace("quick_exit"); real(code); __builtin_unreachable(); }

static void sig_note(int sig, siginfo_t* si, void* uc_) {
    char name[32] = {0};
    prctl(PR_GET_NAME, name, 0, 0, 0);
    char buf[256];
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    int n = snprintf(buf, sizeof buf, "\n=== segv_bt: signal %d (%s) delivered to tid %ld thread '%s' from pid %d uid %d code %d at %ld.%03ld\n", sig, strsignal(sig), (long)syscall(SYS_gettid), name, (int)si->si_pid, (int)si->si_uid, si->si_code, (long)ts.tv_sec, ts.tv_nsec / 1000000);
    write(2, buf, n);
    signal(sig, SIG_DFL);
    raise(sig);
}

__attribute__((constructor)) static void init(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGSEGV, &sa, 0);
    sigaction(SIGBUS, &sa, 0);
    sigaction(SIGABRT, &sa, 0);
    sigaction(SIGFPE, &sa, 0);
    sigaction(SIGILL, &sa, 0);
    struct sigaction sn;
    memset(&sn, 0, sizeof sn);
    sn.sa_sigaction = sig_note;
    sn.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGTERM, &sn, 0);
    sigaction(SIGINT, &sn, 0);
    sigaction(SIGHUP, &sn, 0);
    sigaction(SIGQUIT, &sn, 0);
    sigaction(SIGPIPE, &sn, 0);
}
