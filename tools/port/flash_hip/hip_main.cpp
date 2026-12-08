#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdarg>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "build_stamp.h"
#include "kfd_pin.h"

extern "C" int ioctl(int fd, unsigned long request, ...) {
    va_list ap;
    va_start(ap, request);
    void* arg = va_arg(ap, void*);
    va_end(ap);
    using RealIoctl = int (*)(int, unsigned long, void*);
    static RealIoctl real_ioctl = reinterpret_cast<RealIoctl>(::dlsym(RTLD_NEXT, "ioctl"));
    if (!real_ioctl) {
        errno = ENOSYS;
        return -1;
    }
    return starlight::flash_next::kfdpin::handle_ioctl(fd, request, arg, real_ioctl);
}

#ifndef FLASH_HIP_ARCH_NAME
#define FLASH_HIP_ARCH_NAME "gfx1201"
#endif

extern int flash_next_gen_main(int argc, char** argv);


int main(int argc, char** argv) {
    int dev = 0, n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 1 || hipGetDevice(&dev) != hipSuccess) {
        std::fprintf(stderr, "starlight flash_next_gen: no HIP device visible (HIP_VISIBLE_DEVICES=%s)\n", std::getenv("HIP_VISIBLE_DEVICES") ? std::getenv("HIP_VISIBLE_DEVICES") : "-");
        return 3;
    }
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) {
        std::fprintf(stderr, "starlight flash_next_gen: hipGetDeviceProperties failed\n");
        return 3;
    }
    int rt = 0;
    (void) hipRuntimeGetVersion(&rt);
    const std::string arch(p.gcnArchName);
    if (arch.rfind(FLASH_HIP_ARCH_NAME, 0) != 0) {
        std::fprintf(stderr, "starlight flash_next_gen: refusing device \"%s\" (%s): this build carries " FLASH_HIP_ARCH_NAME " code only\n", p.name, p.gcnArchName);
        return 3;
    }
    const char* vis = std::getenv("HIP_VISIBLE_DEVICES");
    std::fprintf(stderr,
                 "starlight flash_next_gen backend=hip commit=%s branch=%s dirty=%d device=\"%s\" gcn_arch=%s pci=%04x:%02x:%02x.0 "
                 "vram_mib=%zu cus=%d hip_runtime=%d visible_devices=%s\n",
                 FLASH_HIP_COMMIT, FLASH_HIP_BRANCH, FLASH_HIP_DIRTY, p.name, p.gcnArchName, p.pciDomainID, p.pciBusID, p.pciDeviceID,
                 p.totalGlobalMem >> 20, p.multiProcessorCount, rt, vis ? vis : "-");
    if (argc >= 2 && std::strcmp(argv[1], "--banner") == 0) return 0;
    const int rc = flash_next_gen_main(argc, argv);
    std::fprintf(stderr, "flash_next: %s\n", starlight::flash_next::kfdpin::summary().c_str());
    return rc;
}
