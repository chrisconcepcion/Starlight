#include <cerrno>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "host_probe.h"
#include "kfd_pin.h"

namespace hp = starlight::flash_next::hostprobe;
namespace kp = starlight::flash_next::kfdpin;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

constexpr long long kRingLeftoverKb = 120 * 4;
constexpr long long kSettleSlackKb = 64;
static_assert(kSettleSlackKb < kRingLeftoverKb, "the settle slack must stay under the leftover of the 120-ring cell, or a pending release reads as settled");

template <class Cond>
bool wait_for(Cond holds, int max_ms = 20000) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!holds()) {
        if (std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(max_ms)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

const char* kMeminfo =
    "MemTotal:       65570164 kB\n"
    "MemFree:         1203352 kB\n"
    "MemAvailable:   15980444 kB\n"
    "Buffers:          101216 kB\n"
    "Cached:         16001236 kB\n"
    "SwapCached:      1054088 kB\n"
    "SwapTotal:      75497468 kB\n"
    "SwapFree:       68554268 kB\n"
    "Mlocked:        41943040 kB\n";

const char* kVmstat =
    "nr_free_pages 300838\n"
    "pswpin 11640000\n"
    "pswpout 12010000\n"
    "pswpin_extra 5\n"
    "pgmajfault 5400100\n";

const char* kStatus =
    "Name:\tflash_next_gen\n"
    "VmPeak:\t214748364 kB\n"
    "VmLck:\t41920000 kB\n"
    "VmPin:\t       0 kB\n"
    "VmRSS:\t49125072 kB\n"
    "VmSwap:\t  202752 kB\n";

hp::Snap snap_at(double t, long long evicted, long long swin_pages, long long swout_pages, long long engine_swap_kb) {
    hp::Snap s;
    s.t = t;
    s.evicted_ms = evicted;
    s.pswpin = swin_pages;
    s.pswpout = swout_pages;
    s.swap_kb = engine_swap_kb;
    return s;
}

}

int main() {
    check("meminfo: MemAvailable", hp::field_kb(kMeminfo, "MemAvailable:") == 15980444);
    check("meminfo: SwapTotal - SwapFree is the swap in use", hp::field_kb(kMeminfo, "SwapTotal:") - hp::field_kb(kMeminfo, "SwapFree:") == 6943200);
    check("meminfo: a line that is not there is -1, not 0", hp::field_kb(kMeminfo, "Hugetlb:") == -1);
    check("status: VmLck / VmSwap (tab separated, padded)", hp::field_kb(kStatus, "VmLck:") == 41920000 && hp::field_kb(kStatus, "VmSwap:") == 202752);
    check("vmstat: pswpin is the line named pswpin (not pswpin_extra)", hp::counter_value(kVmstat, "pswpin") == 11640000);
    check("vmstat: pgmajfault", hp::counter_value(kVmstat, "pgmajfault") == 5400100);
    check("vmstat: a counter that is not there is -1", hp::counter_value(kVmstat, "pswpin_missing") == -1);
    check("pressure: some avg10", hp::psi_some_avg10("some avg10=4.42 avg60=3.51 avg300=2.84 total=999241941\nfull avg10=1.00 avg60=1.00 avg300=1.00 total=1\n") > 4.41);
    check("pressure: no PSI is -1", hp::psi_some_avg10("") == -1);

    {
        char tmpl[] = "/tmp/host_probe_kfd.XXXXXX";
        const char* root = ::mkdtemp(tmpl);
        bool ok = root != nullptr;
        long long sum = -2, none = -2;
        if (ok) {
            const std::string r = root;
            ::mkdir((r + "/4242").c_str(), 0755);
            ::mkdir((r + "/4242/stats_8001").c_str(), 0755);
            ::mkdir((r + "/4242/stats_9002").c_str(), 0755);
            ::mkdir((r + "/4242/queues").c_str(), 0755);
            std::ofstream(r + "/4242/stats_8001/evicted_ms") << "208987\n";
            std::ofstream(r + "/4242/stats_9002/evicted_ms") << "13\n";
            sum = hp::kfd_evicted_ms(4242, r);
            none = hp::kfd_evicted_ms(31337, r);
            std::remove((r + "/4242/stats_8001/evicted_ms").c_str());
            std::remove((r + "/4242/stats_9002/evicted_ms").c_str());
            ::rmdir((r + "/4242/stats_8001").c_str());
            ::rmdir((r + "/4242/stats_9002").c_str());
            ::rmdir((r + "/4242/queues").c_str());
            ::rmdir((r + "/4242").c_str());
            ::rmdir(r.c_str());
        }
        check("kfd evicted_ms: the sum over the process's cards (208,987 + 13)", ok && sum == 209000);
        check("kfd evicted_ms: a process with no entry (no card yet, NVIDIA) is -1, not 0", ok && none == -1);
    }

    {
        const hp::Snap a = snap_at(0, 0, 0, 0, 0);
        const hp::Snap in_stall = snap_at(1, 0, 51200, 0, 1258291);
        check("a stall in progress is seen from the engine's own swap-in (the driver has not counted the stop yet)", hp::window_is_stall(hp::delta(a, in_stall), in_stall));
        const hp::Snap driver_says = snap_at(1, 250, 0, 0, 0);
        check("the driver reports 250 ms of stopped card in a second -> a stall", hp::window_is_stall(hp::delta(a, driver_says), driver_says));
        const hp::Snap driver_small = snap_at(1, 249, 0, 0, 0);
        check("249 ms is below the line", !hp::window_is_stall(hp::delta(a, driver_small), driver_small));
        const hp::Snap other_swaps = snap_at(1, 0, 30000, 0, 0);
        check("other programs swapping while none of this engine is in swap is not this engine's stall", !hp::window_is_stall(hp::delta(a, other_swaps), other_swaps));
        const hp::Snap quiet = snap_at(1, 0, 3, 0, 0);
        check("an ordinary second is no stall", !hp::window_is_stall(hp::delta(a, quiet), quiet));
        const hp::Snap no_kfd = snap_at(1, -1, 0, 0, 0);
        check("no KFD counter (NVIDIA build): never a stall by the driver's word", !hp::window_is_stall(hp::delta(snap_at(0, -1, 0, 0, 0), no_kfd), no_kfd));
    }

    {
        const hp::Snap a = snap_at(0, 0, 0, 0, 0);
        const hp::Snap owner_turn = snap_at(202.5, 208987, 11450000, 11800000, 12000000);
        check("the 202.5 s turn is notable", hp::request_is_notable(hp::delta(a, owner_turn)));
        const hp::Snap fine = snap_at(1.7, 0, 5, 0, 0);
        check("a 1.7 s turn is not notable", !hp::request_is_notable(hp::delta(a, fine)));
        const hp::Snap mid = snap_at(5, 600, 0, 0, 0);
        check("600 ms of stopped card is notable", hp::request_is_notable(hp::delta(a, mid)));
    }

    {
        const hp::Delta d = hp::delta(snap_at(10, 100, 100, 200, 0), snap_at(12.5, 400, 100 + 2560, 200 + 5120, 0));
        check("delta: seconds, evicted_ms", d.secs > 2.49 && d.secs < 2.51 && d.evicted_ms == 300);
        check("delta: pages -> MiB (2,560 pages of 4 KiB = 10 MiB)", d.swap_in_mib > 9.9 && d.swap_in_mib < 10.1 && d.swap_out_mib > 19.9 && d.swap_out_mib < 20.1);
        check("delta: a counter that went backwards (a reboot between two reads) is 0", hp::delta(snap_at(0, 0, 500, 500, 0), snap_at(1, 0, 100, 100, 0)).swap_in_mib == 0);
        check("delta: -1 on either side is -1", hp::delta(snap_at(0, -1, 0, 0, 0), snap_at(1, 5, 0, 0, 0)).evicted_ms == -1);
    }

    {
        hp::Snap end = snap_at(202.5, 208987, 11450000, 11800000, 202752);
        end.mem_avail_kb = 6291456;
        end.swap_total_kb = 75497468;
        end.swap_free_kb = 30000000;
        end.psi_mem = 27;
        const std::string f = hp::facts(hp::delta(snap_at(0, 0, 0, 0, 0), end), end);
        check("facts: the driver's stopped milliseconds with thousands separators", f.find("stopped the card for 208,987 ms") != std::string::npos);
        check("facts: what is in swap, what is available, the pressure", f.find("0.2 GiB of this engine is in swap") != std::string::npos && f.find("6.0 GiB RAM available") != std::string::npos && f.find("memory pressure 27 %") != std::string::npos);
        hp::Snap c0 = snap_at(0, 0, 0, 0, 0), c1 = snap_at(3.5, 1609, 0, 0, 0);
        c1.migrated_pages = 287169;
        c1.compact_stalls = 0;
        const std::string cf = hp::facts(hp::delta(c0, c1), c1);
        check("facts: the kernel's page moves are named when the card was stopped in a turn with no swap", cf.find("moved 287,169 pages") != std::string::npos && cf.find("read 0 MiB back from swap") != std::string::npos);
        c1.migrated_pages = 40;
        check("facts: a few moved pages (below 1,000) are not mentioned", hp::facts(hp::delta(c0, c1), c1).find("moved") == std::string::npos);
        check("facts: no KFD counter -> no 'stopped the card' claim", hp::facts(hp::delta(snap_at(0, -1, 0, 0, 0), snap_at(1, -1, 0, 0, 0)), snap_at(1, -1, 0, 0, 0)).find("stopped the card") == std::string::npos);
    }

    {
        hp::tier().registered_bytes = 40LL << 30;
        hp::tier().locked_bytes = 40LL << 30;
        hp::tier().pinned_bytes = 40LL << 30;
        check("tier words: locked and pinned", hp::tier_words().find("locked in RAM and pinned") != std::string::npos);
        hp::tier().pinned_bytes = 0;
        check("tier words: locked but not pinned says compaction can still move it", hp::tier_words().find("is locked in RAM") != std::string::npos && hp::tier_words().find("not pinned") != std::string::npos && hp::tier_words().find("compaction") != std::string::npos);
        hp::tier().locked_bytes = 10LL << 30;
        check("tier words: partly locked says NOT locked, with both numbers", hp::tier_words().find("NOT locked") != std::string::npos && hp::tier_words().find("10.0 of 40.0 GiB") != std::string::npos);
        hp::tier().registered_bytes = 0;
        hp::tier().locked_bytes = 0;
        hp::tier().pinned_bytes = 0;
        check("tier words: no tier at all", hp::tier_words() == "no pinned expert tier");
    }

    {
        const std::size_t n = std::size_t(64) << 20;
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        bool mapped = p != MAP_FAILED;
        if (mapped) std::memset(p, 0x5a, n);
        const long long before = hp::field_kb(hp::read_text("/proc/self/status"), "VmLck:");
        std::string why;
        const bool locked = mapped && hp::lock_range(p, n, &why);
        const long long after = hp::field_kb(hp::read_text("/proc/self/status"), "VmLck:");
        if (locked) {
            check("lock_range: 64 MiB resident anonymous range -> VmLck grows by 64 MiB", after - before >= 64 * 1024);
        } else {
            check("lock_range refused: the reason names RLIMIT_MEMLOCK and `ulimit -l`", mapped && why.find("RLIMIT_MEMLOCK") != std::string::npos && why.find("ulimit -l") != std::string::npos);
        }
        if (mapped) ::munmap(p, n);
        check("memlock words name soft and hard", hp::memlock_words().find("soft") != std::string::npos && hp::memlock_words().find("hard") != std::string::npos);
    }

    {
        const std::size_t n = std::size_t(64) << 20, al = std::size_t(2) << 20;
        auto make = [&](bool* ok) -> char* {
            void* raw = ::mmap(nullptr, n + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            *ok = raw != MAP_FAILED;
            if (!*ok) return nullptr;
            char* a = reinterpret_cast<char*>((reinterpret_cast<std::uintptr_t>(raw) + al - 1) & ~(al - 1));
            std::memset(a, 0x33, n);
            ::madvise(a, n, MADV_HUGEPAGE);
            std::string w;
            (void)hp::lock_range(a, n, &w);
            return a;
        };
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
        bool ok1 = false, ok2 = false;
        char* control = make(&ok1);
        char* pinned = make(&ok2);
        const long long before = hp::field_kb(hp::read_text("/proc/self/status"), "VmPin:");
        std::string why;
        const bool did_pin = ok1 && ok2 && hp::pin_range(pinned, n, &why);
        const long long after = hp::field_kb(hp::read_text("/proc/self/status"), "VmPin:");
        if (did_pin) {
            check("pin_range: 64 MiB resident anonymous range -> VmPin grows by 64 MiB", after - before >= 64 * 1024);
        } else {
            check("pin_range refused: the reason says what was refused and the way out", ok1 && ok2 && !why.empty() && (why.find("io_uring") != std::string::npos || why.find("IORING") != std::string::npos));
        }
        const std::size_t nc = std::size_t(8) << 20;
        auto collapse = [&](char* range) -> int {
            int e = 0;
            for (int ask = 0; ask < 40; ++ask) {
                if (ask > 0) ::usleep(25000);
                errno = 0;
                if (::madvise(range, nc, MADV_COLLAPSE) == 0) return 0;
                e = errno;
                if (e != ENOMEM && e != EBUSY) return e;
            }
            return e;
        };
        const int e_control = ok1 ? collapse(control) : -1;
        if (did_pin && e_control == 0) {
            int refusals = 0, e = 0;
            while (refusals < 3 && (e = collapse(pinned)) != 0 && e != ENOMEM && e != EBUSY) ++refusals;
            if (e == 0) check("a pinned range cannot be moved by the kernel (MADV_COLLAPSE refused) while a locked-only one can", false);
            else if (refusals == 3) check("a pinned range cannot be moved by the kernel (MADV_COLLAPSE refused) while a locked-only one can", true);
            else check("move cell skipped: the kernel had no free 2 MiB page in 40 asks (ENOMEM), so a refusal would say nothing about the pin", true);
        } else {
            check("move cell skipped: this kernel does not collapse the locked-only control (no THP / no MADV_COLLAPSE) or the pin was refused", true);
        }
    }

    {
        const std::size_t n = std::size_t(16) << 20;
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        const bool mapped = p != MAP_FAILED;
        if (mapped) std::memset(p, 0x42, n);
        auto st = [](const char* key) { return hp::field_kb(hp::read_text("/proc/self/status"), key); };
        const long long pin0 = st("VmPin:"), lck0 = st("VmLck:");
        if (mapped) hp::track_block(p, n);
        const long long pin1 = st("VmPin:"), lck1 = st("VmLck:");
        const bool accepted = mapped && hp::blocks().refused_locks.load() == 0 && hp::blocks().refused_pins.load() == 0;
        if (accepted) {
            check("track_block: a 16 MiB block is locked and pinned (VmLck and VmPin grow by 16 MiB)", pin1 - pin0 >= 16 * 1024 && lck1 - lck0 >= 16 * 1024);
            check("track_block: the words say the buffers are locked in RAM and pinned", hp::blocks_words().find("locked in RAM and pinned") != std::string::npos && hp::blocks().live_bytes.load() == static_cast<long long>(n));
            hp::untrack_block(p);
            long long pin2 = st("VmPin:");
            wait_for([&] { pin2 = st("VmPin:"); return pin2 - pin0 < 1024; });
            check("untrack_block: a freed block is unpinned (no pin outlives its block)", pin2 - pin0 < 1024);
            check("untrack_block: the counters go back to nothing", hp::blocks().live_bytes.load() == 0 && hp::blocks().pinned_bytes.load() == 0 && hp::blocks().locked_bytes.load() == 0 && hp::blocks().blocks.load() == 0);
        } else {
            check("track_block refused: counted, and the words say the buffers are not locked or not pinned", mapped && (hp::blocks().refused_locks.load() + hp::blocks().refused_pins.load() > 0) && (hp::blocks_words().find("NOT all locked") != std::string::npos || hp::blocks_words().find("not pinned") != std::string::npos));
            hp::untrack_block(p);
        }
        hp::untrack_block(nullptr);
        int never_tracked = 0;
        hp::untrack_block(&never_tracked);
        check("untrack_block: a block that was never tracked (or null) is ignored", true);
        if (mapped) ::munmap(p, n);
    }

    {
        struct rlimit orig {};
        const bool got = ::getrlimit(RLIMIT_NOFILE, &orig) == 0;
        const long long open_now = hp::open_file_count();
        const rlim_t low = static_cast<rlim_t>(open_now + 40);
        if (!got || open_now < 0 || (orig.rlim_max != RLIM_INFINITY && low > orig.rlim_max) || (orig.rlim_cur != RLIM_INFINITY && orig.rlim_cur <= low)) {
            check("open-files cell skipped: this shell's own limits leave no room to lower the soft limit", true);
        } else {
            struct rlimit lowered = orig;
            lowered.rlim_cur = low;
            const bool set = ::setrlimit(RLIMIT_NOFILE, &lowered) == 0;
            const std::size_t pg = 4096, count = 120;
            static_assert(120 * 4 == kRingLeftoverKb, "kRingLeftoverKb names this cell's own leftover (count x pg / 1024)");
            void* raw = ::mmap(nullptr, count * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (!set || raw == MAP_FAILED) {
                check("open-files cell skipped: the soft limit could not be lowered or the range not mapped", true);
            } else {
                std::memset(raw, 0x44, count * pg);
                const long long ring_pin_base = hp::field_kb(hp::read_text("/proc/self/status"), "VmPin:");
                std::vector<int> fds;
                std::string why, first_why;
                std::size_t pinned = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    int fd = -1;
                    if (hp::pin_range_fd(static_cast<char*>(raw) + i * pg, pg, &why, &fd)) {
                        ++pinned;
                        fds.push_back(fd);
                    } else if (first_why.empty()) {
                        first_why = why;
                    }
                }
                if (pinned == 0 && first_why.find("Too many open files") == std::string::npos) {
                    check("open-files cell skipped: this box refuses every pin (see green.log), no ring to count", true);
                    std::printf("  note  open-files cell: first refusal was: %s\n", first_why.c_str());
                } else {
                    check("pin_range: 120 ranges (a ring each) against 40 free open files -> every one is pinned (the engine raises its own soft limit)", pinned == count);
                    if (pinned != count) std::printf("  note  open-files cell: pinned %zu of %zu; the first refusal was: %s\n", pinned, count, first_why.c_str());
                }
                for (int fd : fds) hp::unpin_fd(fd);
                if (!wait_for([&] { return hp::field_kb(hp::read_text("/proc/self/status"), "VmPin:") - ring_pin_base < 64; }))
                    std::printf("  note  open-files cell: the closed rings had not handed their pages back after 20 s (VmPin %lld kB, was %lld kB)\n", hp::field_kb(hp::read_text("/proc/self/status"), "VmPin:"), ring_pin_base);
                ::munmap(raw, count * pg);
            }
            (void)::setrlimit(RLIMIT_NOFILE, &orig);
        }
    }

    {
        struct kfd_ioctl_alloc_memory_of_gpu_args u_alloc{};
        u_alloc.va_addr = 0x700000100100ULL;
        u_alloc.mmap_offset = 0x700000100100ULL;
        u_alloc.size = 4096;
        u_alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
        const kp::IoctlAction a_user = kp::plan_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &u_alloc);

        struct kfd_ioctl_alloc_memory_of_gpu_args v_alloc = u_alloc;
        v_alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
        const kp::IoctlAction a_vram = kp::plan_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &v_alloc);

        struct kfd_ioctl_free_memory_of_gpu_args u_free{};
        u_free.handle = 0xdeadbeefULL;
        const kp::IoctlAction a_free = kp::plan_ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &u_free);

        alignas(8) unsigned char svm_buf[sizeof(struct kfd_ioctl_svm_args) + 6 * sizeof(struct kfd_ioctl_svm_attribute)]{};
        auto* svm = reinterpret_cast<struct kfd_ioctl_svm_args*>(svm_buf);
        svm->start_addr = 0x7a628aa00000ULL;
        svm->size = 30765056ULL;
        svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
        svm->nattr = 6;
        svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_PREFETCH_LOC, 9304};
        svm->attrs[1] = {KFD_IOCTL_SVM_ATTR_PREFERRED_LOC, 0};
        svm->attrs[2] = {KFD_IOCTL_SVM_ATTR_CLR_FLAGS, 0xffffffaeU};
        svm->attrs[3] = {KFD_IOCTL_SVM_ATTR_SET_FLAGS, KFD_IOCTL_SVM_FLAG_HOST_ACCESS | KFD_IOCTL_SVM_FLAG_GPU_EXEC | KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED};
        svm->attrs[4] = {KFD_IOCTL_SVM_ATTR_ACCESS, 9304};
        svm->attrs[5] = {KFD_IOCTL_SVM_ATTR_GRANULARITY, 255};
        const unsigned long dyn_svm_req = _IOC(_IOC_READ | _IOC_WRITE, 'K', 0x20, sizeof(svm_buf));
        const kp::IoctlAction a_cwsr_fixed = kp::plan_ioctl(AMDKFD_IOC_SVM, svm);
        const kp::IoctlAction a_cwsr = kp::plan_ioctl(dyn_svm_req, svm);

        alignas(8) unsigned char tmp_buf[sizeof(struct kfd_ioctl_svm_args) + 2 * sizeof(struct kfd_ioctl_svm_attribute)]{};
        auto* tmp_svm = reinterpret_cast<struct kfd_ioctl_svm_args*>(tmp_buf);
        tmp_svm->start_addr = 0x7a628aa00000ULL;
        tmp_svm->size = 33558528ULL;
        tmp_svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
        tmp_svm->nattr = 2;
        tmp_svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_CLR_FLAGS, KFD_IOCTL_SVM_FLAG_COHERENT};
        tmp_svm->attrs[1] = {KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE, 9304};
        const kp::IoctlAction a_tmp = kp::plan_ioctl(AMDKFD_IOC_SVM, tmp_svm);

        check("kfd_pin: plan_ioctl selects USERPTR alloc, free, and always-mapped CWSR SVM",
              a_user.plan == kp::IoctlPlan::PinUserptr && a_user.lo == 0x700000100000ULL && a_user.hi == 0x700000102000ULL &&
              a_free.plan == kp::IoctlPlan::FreeUserptr && a_free.handle == 0xdeadbeefULL &&
              a_cwsr_fixed.plan == kp::IoctlPlan::PinSvm &&
              a_cwsr.plan == kp::IoctlPlan::PinSvm && a_cwsr.lo == 0x7a628aa00000ULL && a_cwsr.hi == 0x7a628c757000ULL);
        check("kfd_pin: plan_ioctl ignores VRAM alloc, transient non-always-mapped SVM, non-K ioctls and nulls",
              a_vram.plan == kp::IoctlPlan::Ignore && a_tmp.plan == kp::IoctlPlan::Ignore &&
              kp::plan_ioctl(0x5413, &u_alloc).plan == kp::IoctlPlan::Ignore &&
              kp::plan_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, nullptr).plan == kp::IoctlPlan::Ignore);

        struct SmapsCoverage {
            bool anon_rw = false;
            bool all_locked = false;
        };
        auto vmflags_has_token = [](const std::string& flags, const char* tok) -> bool {
            const std::size_t tlen = std::strlen(tok);
            std::size_t pos = 0;
            while (pos < flags.size()) {
                while (pos < flags.size() && (flags[pos] == ' ' || flags[pos] == '\t' || flags[pos] == '\r')) ++pos;
                std::size_t end = pos;
                while (end < flags.size() && flags[end] != ' ' && flags[end] != '\t' && flags[end] != '\r') ++end;
                if (end - pos == tlen && flags.compare(pos, tlen, tok) == 0) return true;
                pos = end;
            }
            return false;
        };
        auto inspect_smaps_range = [&](std::uintptr_t lo, std::uintptr_t hi, const std::string& smaps_text) -> SmapsCoverage {
            SmapsCoverage out{};
            if (lo >= hi) return out;
            std::uintptr_t covered = lo;
            bool cur_active = false, cur_ok = false, cur_locked = false, all_locked = true;
            std::size_t pos = 0;
            while (pos < smaps_text.size()) {
                std::size_t nl = smaps_text.find('\n', pos);
                if (nl == std::string::npos) nl = smaps_text.size();
                const std::string line = smaps_text.substr(pos, nl - pos);
                pos = nl + 1;
                unsigned long long a = 0, b = 0, off = 0, inode = 0;
                char perms[8] = {0}, dev[32] = {0};
                int n = 0;
                if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %31s %llu %n", &a, &b, perms, &off, dev, &inode, &n) == 6 &&
                    std::strchr(perms, '-') != nullptr) {
                    if (cur_active) {
                        if (!cur_locked) all_locked = false;
                        if (covered >= hi) { out.anon_rw = true; out.all_locked = all_locked; return out; }
                    }
                    cur_active = false;
                    const std::uintptr_t va = static_cast<std::uintptr_t>(a), vb = static_cast<std::uintptr_t>(b);
                    if (vb <= covered) continue;
                    if (va > covered) break;
                    if (perms[0] != 'r' || perms[1] != 'w' || perms[3] != 'p' || inode != 0) return out;
                    const char* path = line.c_str() + n;
                    while (*path == ' ' || *path == '\t') ++path;
                    if (*path != '\0' && std::strncmp(path, "[heap]", 6) != 0) return out;
                    cur_active = true; cur_ok = true; cur_locked = false; covered = vb;
                    continue;
                }
                if (cur_active && cur_ok && line.compare(0, 8, "VmFlags:") == 0) {
                    cur_locked = vmflags_has_token(line.substr(8), "lo");
                }
            }
            if (cur_active && !cur_locked) all_locked = false;
            if (covered >= hi) { out.anon_rw = true; out.all_locked = all_locked; }
            return out;
        };

        const std::string smaps_unlocked =
            "7a628aa00000-7a628c757000 rw-p 00000000 00:00 0 \nSize: 30044 kB\nVmFlags: rd wr mr mw me dc ac sd\n";
        const std::string smaps_locked =
            "7a628aa00000-7a628c757000 rw-p 00000000 00:00 0 \nSize: 30044 kB\nVmFlags: rd wr mr mw me lo ac sd\n";
        const std::string smaps_file =
            "7a78c6000000-7a810ff34000 r--p 00000000 103:02 80875364 /tmp/model.gguf\nSize: 1000 kB\nVmFlags: rd mr mw me sd\n";
        const auto cu = inspect_smaps_range(0x7a628aa00000ULL, 0x7a628c757000ULL, smaps_unlocked);
        const auto cl = inspect_smaps_range(0x7a628aa00000ULL, 0x7a628c757000ULL, smaps_locked);
        const auto cf = inspect_smaps_range(0x7a78c6000000ULL, 0x7a78c6100000ULL, smaps_file);
        check("kfd_pin: smaps distinguishes unlocked anon CWSR, already-locked engine tier, and file-backed mmap",
              cu.anon_rw && !cu.all_locked && cl.anon_rw && cl.all_locked && !cf.anon_rw);

#if !defined(HOST_PROBE_FALSIFIER_PRE_FIX)
        auto st = [](const char* key) { return hp::field_kb(hp::read_text("/proc/self/status"), key); };
        long long pin_settle = st("VmPin:");
        for (int i = 0; i < 300; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const long long next = st("VmPin:");
            if (next == pin_settle && next <= (64LL * 1024 + kSettleSlackKb)) break;
            pin_settle = next;
        }
        const std::size_t n = std::size_t(16) << 20;
        void* cwsr = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void* uptr = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        const bool ok_map = cwsr != MAP_FAILED && uptr != MAP_FAILED;
        if (ok_map) {
            ::madvise(cwsr, n, MADV_DONTFORK);
            std::memset(cwsr, 0x11, n);
            std::memset(uptr, 0x22, n);
        }
        auto fake_ioctl = [](int, unsigned long req, void* arg) -> int {
            if (_IOC_TYPE(req) == 'K' && _IOC_NR(req) == _IOC_NR(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) && arg) {
                static_cast<struct kfd_ioctl_alloc_memory_of_gpu_args*>(arg)->handle = 0x12345ULL;
            }
            return 0;
        };
        const long long pin0 = st("VmPin:");

        alignas(8) unsigned char cwsr_buf[sizeof(struct kfd_ioctl_svm_args) + sizeof(struct kfd_ioctl_svm_attribute)]{};
        auto* cwsr_arg = reinterpret_cast<struct kfd_ioctl_svm_args*>(cwsr_buf);
        cwsr_arg->start_addr = reinterpret_cast<std::uintptr_t>(cwsr);
        cwsr_arg->size = n;
        cwsr_arg->op = KFD_IOCTL_SVM_OP_SET_ATTR;
        cwsr_arg->nattr = 1;
        cwsr_arg->attrs[0] = {KFD_IOCTL_SVM_ATTR_SET_FLAGS, KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED};
        const int rc_svm = ok_map ? kp::handle_ioctl(99, AMDKFD_IOC_SVM, cwsr_arg, fake_ioctl) : -1;
        const int err_svm = errno;
        const long long pin1 = st("VmPin:");
        const bool cwsr_pinned = ok_map && rc_svm == 0 && (pin1 - pin0 >= 16 * 1024);
        check("kfd_pin: CWSR SVM range is locked and pinned before ioctl returns", cwsr_pinned);
        if (!cwsr_pinned) {
            std::printf("    detail: ok_map=%d rc_svm=%d errno=%d | VmPin before %lld kB, after %lld kB (needs +16384), settled at %lld kB | VmLck %lld kB | MemAvailable %lld kB\n",
                        int(ok_map), rc_svm, err_svm, pin0, pin1, pin_settle, st("VmLck:"), hp::field_kb(hp::read_text("/proc/meminfo"), "MemAvailable:"));
        }

        const std::size_t nu = std::size_t(4) << 20;
        struct kfd_ioctl_alloc_memory_of_gpu_args ua{};
        ua.va_addr = reinterpret_cast<std::uintptr_t>(uptr);
        ua.mmap_offset = ua.va_addr;
        ua.size = nu;
        ua.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
        const int rc_alloc = ok_map ? kp::handle_ioctl(99, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ua, fake_ioctl) : -1;
        const long long pin2 = st("VmPin:");
        struct kfd_ioctl_free_memory_of_gpu_args uf{};
        uf.handle = ua.handle;
        const int rc_free = ok_map ? kp::handle_ioctl(99, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &uf, fake_ioctl) : -1;
        long long pin3 = st("VmPin:");
        wait_for([&] { pin3 = st("VmPin:"); return (pin3 - pin1) < 1024; });
        const bool userptr_ok = ok_map && rc_alloc == 0 && rc_free == 0 && (pin2 - pin1 >= 4 * 1024) && (pin3 - pin1 < 1024);
        check("kfd_pin: USERPTR buffer is pinned before KFD alloc and unpinned after free", userptr_ok);
        if (!userptr_ok)
            std::printf("    detail: ok_map=%d rc_alloc=%d rc_free=%d | VmPin settled at the start %lld, before the SVM pin %lld, after it %lld, after the USERPTR alloc %lld (needs +4096 over the SVM line), after the free %lld (needs under +1024)\n",
                        int(ok_map), rc_alloc, rc_free, pin_settle, pin0, pin1, pin2, pin3);

        void* uptr_fail = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        const bool ok_fail_map = uptr_fail != MAP_FAILED;
        if (ok_fail_map) std::memset(uptr_fail, 0x33, n);
        const long long pin_before_fail = st("VmPin:");
        const long long lck_before_fail = st("VmLck:");
        auto fail_ioctl = [](int, unsigned long, void*) -> int { errno = EINVAL; return -1; };
        struct kfd_ioctl_alloc_memory_of_gpu_args ufail{};
        ufail.va_addr = reinterpret_cast<std::uintptr_t>(uptr_fail);
        ufail.mmap_offset = ufail.va_addr;
        ufail.size = nu;
        ufail.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
        const int rc_fail = ok_fail_map ? kp::handle_ioctl(99, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ufail, fail_ioctl) : 0;
        long long pin_after_fail = st("VmPin:");
        wait_for([&] { pin_after_fail = st("VmPin:"); return (pin_after_fail - pin_before_fail) < 1024; });
        const long long lck_after_fail = st("VmLck:");
        const bool fail_ok = ok_fail_map && rc_fail == -1 && (pin_after_fail - pin_before_fail < 1024) && (lck_after_fail <= lck_before_fail);
        check("kfd_pin: failed USERPTR ioctl releases both VmPin and VmLck", fail_ok);
        if (!fail_ok)
            std::printf("    detail: ok_fail_map=%d rc_fail=%d | VmPin before %lld after %lld kB (needs under +1024) | VmLck before %lld after %lld kB\n",
                        int(ok_fail_map), rc_fail, pin_before_fail, pin_after_fail, lck_before_fail, lck_after_fail);
        {
            const std::size_t resv_n = std::size_t(32) << 20;
            void* resv = ::mmap(nullptr, resv_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            const bool ok_resv = resv != MAP_FAILED;
            long long resident_pages = -1;
            long long dlck = -1, dpin = -1;
            int rc_resv = -1;
            if (ok_resv) {
                const long long lck0 = st("VmLck:"), pinr0 = st("VmPin:");
                struct kfd_ioctl_alloc_memory_of_gpu_args ra{};
                ra.va_addr = reinterpret_cast<std::uintptr_t>(resv);
                ra.mmap_offset = ra.va_addr;
                ra.size = resv_n;
                ra.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
                rc_resv = kp::handle_ioctl(99, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ra, fake_ioctl);
                std::vector<unsigned char> vec(resv_n / 4096);
                if (::mincore(resv, resv_n, vec.data()) == 0) {
                    resident_pages = 0;
                    for (unsigned char v : vec) resident_pages += (v & 1);
                }
                dlck = st("VmLck:") - lck0;
                dpin = st("VmPin:") - pinr0;
                struct kfd_ioctl_free_memory_of_gpu_args rf{};
                rf.handle = ra.handle;
                (void)kp::handle_ioctl(99, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &rf, fake_ioctl);
                ::munmap(resv, resv_n);
            }
            check("kfd_pin: a USERPTR reservation above the cap (32 MiB, nothing touched) comes back untouched: no page made resident, no VmLck, no VmPin",
                  ok_resv && rc_resv == 0 && resident_pages == 0 && dlck < 1024 && dpin < 1024);
            auto plan_for = [](std::uint64_t bytes) {
                struct kfd_ioctl_alloc_memory_of_gpu_args pa{};
                pa.va_addr = 0x7f0000100000ULL;
                pa.mmap_offset = pa.va_addr;
                pa.size = bytes;
                pa.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
                return kp::plan_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &pa).plan;
            };
            check("kfd_pin: the plan pins a runtime-sized USERPTR object (4 KiB, 1 MiB, exactly the cap)",
                  plan_for(4096) == kp::IoctlPlan::PinUserptr && plan_for(std::uint64_t(1) << 20) == kp::IoctlPlan::PinUserptr && plan_for(kp::kMaxUserptrPinBytes) == kp::IoctlPlan::PinUserptr);
            check("kfd_pin: the plan ignores a USERPTR object above the cap (cap + 4 KiB, 32 MiB, 60 MiB)",
                  plan_for(kp::kMaxUserptrPinBytes + 4096) == kp::IoctlPlan::Ignore && plan_for(std::uint64_t(32) << 20) == kp::IoctlPlan::Ignore && plan_for(std::uint64_t(60) << 20) == kp::IoctlPlan::Ignore);
        }
        if (uptr_fail != MAP_FAILED) ::munmap(uptr_fail, n);
        if (uptr != MAP_FAILED) ::munmap(uptr, n);
        (void)cwsr;
#endif
    }

    {
        const hp::Snap s = hp::take();
        check("take(): MemTotal, MemAvailable, SwapTotal parse on this machine", s.mem_total_kb > 0 && s.mem_avail_kb > 0 && s.swap_total_kb >= 0);
        check("take(): this process has a resident size", s.rss_kb > 0);
        check("take(): the counters since boot are non-negative", s.pswpin >= 0 && s.pswpout >= 0 && s.pgmajfault >= 0);
    }

    std::printf("%s\n", failures ? "RED" : "GREEN");
    return failures ? 1 : 0;
}
