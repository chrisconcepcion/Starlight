#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
int main(int argc, char** argv) {
    const char* path = argv[1]; size_t off = size_t(std::atol(argv[2])) << 20, len = size_t(std::atol(argv[3])) << 20;
    int fd = open(path, O_RDONLY); struct stat st; fstat(fd, &st);
    cudaSetDevice(0); cudaFree(0);
    struct V { const char* name; int prot; int mflags; unsigned flags; };
    V vs[] = {
        {"MAP_SHARED  PROT_READ            flags=0", PROT_READ, MAP_SHARED, 0},
        {"MAP_SHARED  PROT_READ            Portable", PROT_READ, MAP_SHARED, cudaHostRegisterPortable},
        {"MAP_SHARED  PROT_READ            ReadOnly", PROT_READ, MAP_SHARED, cudaHostRegisterReadOnly},
        {"MAP_PRIVATE PROT_READ            flags=0", PROT_READ, MAP_PRIVATE, 0},
        {"MAP_PRIVATE PROT_READ            ReadOnly", PROT_READ, MAP_PRIVATE, cudaHostRegisterReadOnly},
        {"MAP_PRIVATE PROT_READ|PROT_WRITE flags=0", PROT_READ | PROT_WRITE, MAP_PRIVATE, 0},
        {"MAP_PRIVATE PROT_READ|PROT_WRITE Portable", PROT_READ | PROT_WRITE, MAP_PRIVATE, cudaHostRegisterPortable},
    };
    int ro = 0; cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, 0);
    int pm = 0; cudaDeviceGetAttribute(&pm, cudaDevAttrPageableMemoryAccess, 0);
    int pmh = 0; cudaDeviceGetAttribute(&pmh, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0);
    int dm = 0; cudaDeviceGetAttribute(&dm, cudaDevAttrDirectManagedMemAccessFromHost, 0);
    std::printf("attrs: HostRegisterReadOnlySupported=%d PageableMemoryAccess=%d UsesHostPageTables=%d DirectManagedMemAccessFromHost=%d\n", ro, pm, pmh, dm);
    for (auto& v : vs) {
        void* m = mmap(nullptr, size_t(st.st_size), v.prot, v.mflags, fd, 0);
        if (m == MAP_FAILED) { std::printf("%-46s mmap failed\n", v.name); continue; }
        uintptr_t a0 = (uintptr_t(m) + off) & ~uintptr_t(4095), a1 = (uintptr_t(m) + off + len + 4095) & ~uintptr_t(4095);
        cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(a0), a1 - a0, v.flags);
        std::printf("%-46s -> %s\n", v.name, cudaGetErrorString(e));
        if (e == cudaSuccess) cudaHostUnregister(reinterpret_cast<void*>(a0));
        cudaGetLastError();
        munmap(m, size_t(st.st_size));
    }
    void* a = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    cudaError_t e = cudaHostRegister(a, len, 0);
    std::printf("%-46s -> %s\n", "control: anonymous private flags=0", cudaGetErrorString(e));
    if (e == cudaSuccess) cudaHostUnregister(a);
    return 0;
}
