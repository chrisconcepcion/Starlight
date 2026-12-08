#include <cstdio>
#include <string>

#include "zerocopy_policy.h"

using starlight::flash_next::cgroup_unreclaimable_from_stat;
using starlight::flash_next::kZeroCopyCgroupFloorBytes;
using starlight::flash_next::kZeroCopySpareBytes;
using starlight::flash_next::zerocopy_cgroup_allows;
using starlight::flash_next::zerocopy_registration_allowed;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

constexpr std::size_t kGiB = std::size_t(1) << 30;
std::size_t gib(double g) { return static_cast<std::size_t>(g * double(kGiB)); }

constexpr double kSidecar = 39.98;

}

int main() {
    check("hang anchor: 31.2 GiB machine, MemAvailable 26.8 GiB, 39.98 GiB sidecar -> no registration", !zerocopy_registration_allowed(gib(26.8), gib(kSidecar), false));
    check("hang anchor: the same machine fully cold (MemAvailable 29.5 GiB, nothing resident) -> no registration", !zerocopy_registration_allowed(gib(29.5), gib(kSidecar), false));
    check("full-RAM anchor: 62 GiB machine, MemAvailable 56 GiB -> registration stays on (every ladder of the branch)", zerocopy_registration_allowed(gib(56.0), gib(kSidecar), false));
    check("full-RAM anchor: MemAvailable 59 GiB -> registration stays on", zerocopy_registration_allowed(gib(59.0), gib(kSidecar), false));

    check("boundary: MemAvailable exactly registered + spare -> allowed", zerocopy_registration_allowed(gib(kSidecar) + kZeroCopySpareBytes, gib(kSidecar), false));
    check("boundary: one byte below registered + spare -> not allowed", !zerocopy_registration_allowed(gib(kSidecar) + kZeroCopySpareBytes - 1, gib(kSidecar), false));
    check("a 64 GB box where another process holds 20 GiB (MemAvailable 38 GiB) -> not allowed (the mirror would be evicted)", !zerocopy_registration_allowed(gib(38.0), gib(kSidecar), false));

    check("STARLIGHT_FN_ZEROCOPY=1 forces the registration even on the hang anchor", zerocopy_registration_allowed(gib(26.8), gib(kSidecar), true));
    check("MemAvailable unreadable (0) keeps the long-standing behaviour (registers)", zerocopy_registration_allowed(0, gib(kSidecar), false));
    check("nothing to register (0 bytes) is allowed whenever there are 6 GiB available", zerocopy_registration_allowed(gib(6.0), 0, false));

    bool mono_avail = true, mono_reg = true, never_over = true;
    for (double reg = 0; reg <= 100.0; reg += 0.5) {
        bool seen = false;
        for (double av = 0; av <= 128.0; av += 0.25) {
            const bool ok = zerocopy_registration_allowed(gib(av), gib(reg), false);
            if (av > 0 && seen && !ok) mono_avail = false;
            if (av > 0) seen = seen || ok;
            if (av > 0 && ok && gib(av) < gib(reg) + kZeroCopySpareBytes) never_over = false;
        }
    }
    for (double av = 1.0; av <= 128.0; av += 0.25) {
        bool refused = false;
        for (double reg = 0; reg <= 100.0; reg += 0.5) {
            const bool ok = zerocopy_registration_allowed(gib(av), gib(reg), false);
            if (refused && ok) mono_reg = false;
            refused = refused || !ok;
        }
    }
    check("monotone in MemAvailable (0.25 GiB steps, 0..100 GiB registered)", mono_avail);
    check("monotone in the registered bytes (0.5 GiB steps, 1..128 GiB available)", mono_reg);
    check("never registers more than live MemAvailable minus the spare can hold (the class: a mirror that cannot stay resident)", never_over);

    constexpr double kLimit = 48234496.0 * 1024.0;
    const char* kKillStat =
        "anon 35904081920\nfile 13340868608\nkernel 147173376\nkernel_stack 0\nshmem 978149376\nfile_mapped 13340860416\nanon_thp 0\nunevictable 48385241088\n";
    const char* kBeforeStat =
        "anon 35904081920\nfile 0\nkernel 147173376\nkernel_stack 0\nshmem 978149376\nfile_mapped 0\nanon_thp 0\nunevictable 35044380672\n";
    const double kBeforeUnreclaimable = 35904081920.0 + 147173376.0 + 978149376.0;
    const double headroom_before = kLimit - kBeforeUnreclaimable;
    const std::size_t cold_incident = gib(12.45) - gib(0.94);

    check("cgroup parser: the memory.stat of the kill reads as max(anon+kernel+shmem, unevictable+kernel) = 48532414464 bytes (the unevictable side, locked file pages included)",
          cgroup_unreclaimable_from_stat(kKillStat) == 48532414464.0);
    check("cgroup parser: the decision-time memory.stat reads as anon+kernel+shmem = 37029404672 bytes", cgroup_unreclaimable_from_stat(kBeforeStat) == kBeforeUnreclaimable);
    check("cgroup parser: never the SUM of the two sides (locked anonymous pages are in both)", cgroup_unreclaimable_from_stat("anon 100\nkernel 10\nshmem 5\nunevictable 90\n") == 115.0);
    check("cgroup parser: no unevictable key (an old kernel) -> anon + kernel + shmem", cgroup_unreclaimable_from_stat("anon 100\nkernel 10\nshmem 5\n") == 115.0);
    check("cgroup parser: decoy keys (anon_thp, kernel_stack, shmem_thp, file_mapped) are not read", cgroup_unreclaimable_from_stat("anon_thp 999\nkernel_stack 999\nshmem_thp 999\nfile_mapped 999\nanon 7\n") == 7.0);
    check("cgroup parser: empty text, a null pointer and garbage lines read as 0", cgroup_unreclaimable_from_stat("") == 0.0 && cgroup_unreclaimable_from_stat(nullptr) == 0.0 &&
          cgroup_unreclaimable_from_stat("hello world\nanon\nanon x\n\n") == 0.0);

    check("cgroup anchor: the kill of 2026-11-25 (46 GiB limit, 11.5 GiB below it, 11.5 GiB of the ranges not in the page cache) -> no registration",
          !zerocopy_cgroup_allows(headroom_before, cold_incident));
    check("cgroup replay: the memory.stat the kernel printed at the kill, read as the decision-time numbers, with the cold bytes of the log -> no registration",
          !zerocopy_cgroup_allows(kLimit - cgroup_unreclaimable_from_stat(kBeforeStat), cold_incident));
    check("cgroup anchor: the same cgroup with the pages already in the page cache (cold 0.0 GiB: 13.07 GiB registered in 0.26 s in the passing starts) -> registration stays on",
          zerocopy_cgroup_allows(headroom_before, 0));
    check("cgroup anchor: 0.94 GiB of the ranges cold -> registration stays on", zerocopy_cgroup_allows(headroom_before, gib(0.94)));
    check("cgroup: no cgroup limit (headroom -1) -> allowed whatever is cold (the long-standing behaviour)", zerocopy_cgroup_allows(-1.0, gib(500.0)));
    check("cgroup boundary: headroom exactly cold + floor -> allowed", zerocopy_cgroup_allows(double(gib(10.0) + kZeroCopyCgroupFloorBytes), gib(10.0)));
    check("cgroup boundary: one byte below cold + floor -> not allowed", !zerocopy_cgroup_allows(double(gib(10.0) + kZeroCopyCgroupFloorBytes) - 1.0, gib(10.0)));

    bool cg_never_over = true, cg_mono_headroom = true, cg_mono_cold = true, cg_warm_ok = true;
    for (double cold = 0; cold <= 64.0; cold += 0.25) {
        bool seen = false;
        for (double hr = 0; hr <= 64.0; hr += 0.25) {
            const bool ok = zerocopy_cgroup_allows(hr * double(kGiB), gib(cold));
            if (ok && hr * double(kGiB) < double(gib(cold)) + double(kZeroCopyCgroupFloorBytes)) cg_never_over = false;
            if (seen && !ok) cg_mono_headroom = false;
            seen = seen || ok;
            if (cold == 0 && hr * double(kGiB) >= double(kZeroCopyCgroupFloorBytes) && !ok) cg_warm_ok = false;
        }
    }
    for (double hr = 0; hr <= 64.0; hr += 0.25) {
        bool refused = false;
        for (double cold = 0; cold <= 64.0; cold += 0.25) {
            const bool ok = zerocopy_cgroup_allows(hr * double(kGiB), gib(cold));
            if (refused && ok) cg_mono_cold = false;
            refused = refused || !ok;
        }
    }
    check("cgroup class: never registers more than the cgroup can hold with the floor to spare (0.25 GiB steps, 0..64 GiB cold, 0..64 GiB headroom)", cg_never_over);
    check("cgroup class: monotone in the headroom", cg_mono_headroom);
    check("cgroup class: monotone in the cold bytes", cg_mono_cold);
    check("cgroup class: a fully warm registration (nothing to read) is allowed whenever the floor is free (a warm start is never made slower)", cg_warm_ok);

    std::printf("%s\n", failures ? "RED" : "GREEN");
    return failures ? 1 : 0;
}
