#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "build_stamp.h"
#include "engine.h"

extern int flash_next_gen_main(int argc, char** argv);

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
        std::fprintf(stderr, "starlight flash_next_gen: no CUDA device visible (CUDA_VISIBLE_DEVICES=%s)\n", vis ? vis : "-");
        return 3;
    }
    int dev = 0;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--device") == 0) dev = std::atoi(argv[i + 1]);
    if (dev < 0 || dev >= n) {
        std::fprintf(stderr, "starlight flash_next_gen: --device %d is out of range (%d CUDA device(s) visible)\n", dev, n);
        return 3;
    }
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        std::fprintf(stderr, "starlight flash_next_gen: cudaGetDeviceProperties(%d) failed\n", dev);
        return 3;
    }
    int rt = 0, drv = 0;
    (void) cudaRuntimeGetVersion(&rt);
    (void) cudaDriverGetVersion(&drv);
    if (p.major != 12) {
        std::fprintf(stderr, "starlight flash_next_gen: refusing device \"%s\" (sm_%d%d): this build carries sm_120a code only (compute capability 12.x)\n", p.name, p.major, p.minor);
        return 3;
    }
    const char* vis = std::getenv("CUDA_VISIBLE_DEVICES");
    std::fprintf(stderr,
                 "starlight flash_next_gen backend=cuda commit=%s branch=%s dirty=%d device=\"%s\" sm=%d.%d pci=%04x:%02x:%02x.0 "
                 "vram_mib=%zu sms=%d cuda_runtime=%d cuda_driver=%d visible_devices=%s\n",
                 FLASH_NV_COMMIT, FLASH_NV_BRANCH, FLASH_NV_DIRTY, p.name, p.major, p.minor, p.pciDomainID, p.pciBusID, p.pciDeviceID,
                 p.totalGlobalMem >> 20, p.multiProcessorCount, rt, drv, vis ? vis : "-");
    if (argc >= 2 && std::strcmp(argv[1], "--banner") == 0) return 0;
    if (sizeof(starlight::flash_next::Engine) != starlight::flash_next::engine_abi_sizeof() || sizeof(starlight::flash_next::EngineOptions) != starlight::flash_next::engine_options_abi_sizeof()) {
        std::fprintf(stderr,
                     "starlight flash_next_gen: the engine's layout differs between translation units (sizeof(Engine) %zu here, %zu in engine.cpp; sizeof(EngineOptions) %zu here, %zu in engine.cpp): a data member sits under "
                     "a STARLIGHT_FN_* macro that not every translation unit defines; refusing to start (tools/nvidia_flash_tp2/abi_layout_cell.py)\n",
                     sizeof(starlight::flash_next::Engine), starlight::flash_next::engine_abi_sizeof(), sizeof(starlight::flash_next::EngineOptions), starlight::flash_next::engine_options_abi_sizeof());
        return 3;
    }
    return flash_next_gen_main(argc, argv);
}
