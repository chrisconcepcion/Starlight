#include "cpu_trellis_isa.hpp"

#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace starlight::flash_next::trellis::detail {
namespace {

int isa_cap() {
    static const int cap = [] {
        const char* f = std::getenv("STARLIGHT_TRELLIS_FORCE_ISA");
        if (f == nullptr || f[0] == '\0') return 3;
        if (std::strcmp(f, "avx2") == 0) return 2;
        if (std::strcmp(f, "scalar") == 0) return 0;
        return 3;
    }();
    return cap;
}

}

#if !defined(__x86_64__) && !defined(__i386__)
bool trellis_cpu_avx512_ok() { return false; }
bool trellis_cpu_avx2_ok() { return false; }
#else
bool trellis_cpu_avx512_ok() {
    static const bool ok = [] {
        if (const char* f = std::getenv("STARLIGHT_TRELLIS_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        if (isa_cap() < 3) return false;
        unsigned r[4] = {0, 0, 0, 0};
        __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
        if (r[0] < 7) return false;
        __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
        if (!((r[2] >> 27) & 1u)) return false;
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
        if ((xcr0 & 0xE6) != 0xE6) return false;
        __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
        const unsigned ebx = r[1], ecx = r[2];
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u);
    }();
    return ok;
}

bool trellis_cpu_avx2_ok() {
    static const bool ok = [] {
        if (isa_cap() < 2) return false;
        unsigned r[4] = {0, 0, 0, 0};
        __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
        if (r[0] < 7) return false;
        __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
        const unsigned ecx1 = r[2];
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
        if ((xcr0 & 0x6) != 0x6) return false;
        __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
        return ((r[1] >> 5) & 1u) != 0;
    }();
    return ok;
}
#endif

}
