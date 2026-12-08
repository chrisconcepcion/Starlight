#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <int I> __global__ void kern(int* p, int v) { if (p) p[I] = v + I; }

static int driver_mode() {
    using Fn = int (*)(int*);
    void* h = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) return 0;
    Fn fn = reinterpret_cast<Fn>(::dlsym(h, "cuModuleGetLoadingMode"));
    int m = 0;
    const bool ok = fn && fn(&m) == 0;
    ::dlclose(h);
    return ok ? m : 0;
}

template <int I> static double first_launch_us(int* d, cudaStream_t s) {
    const auto t0 = std::chrono::steady_clock::now();
    kern<I><<<1, 32, 0, s>>>(d, 1);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}
template <int... Is> static void run_all(int* d, cudaStream_t s, double* out, std::integer_sequence<int, Is...>) { ((out[Is] = first_launch_us<Is>(d, s)), ...); }

int main(int argc, char** argv) {
    const char* how = argc > 1 ? argv[1] : "none";
    if (!std::strcmp(how, "late")) ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    else if (!std::strcmp(how, "reexec") && !std::getenv("CUDA_MODULE_LOADING")) {
        ::setenv("CUDA_MODULE_LOADING", "EAGER", 1);
        ::execv("/proc/self/exe", argv);
    }
    const char* env = std::getenv("CUDA_MODULE_LOADING");
    cudaSetDevice(0);
    cudaFree(0);
    int* d = nullptr;
    cudaMalloc((void**)&d, 4096);
    cudaStream_t s;
    cudaStreamCreate(&s);
    double us[24] = {0};
    run_all(d, s, us, std::make_integer_sequence<int, 24>{});
    cudaStreamSynchronize(s);
    double sum = 0, mx = 0;
    for (double u : us) { sum += u; if (u > mx) mx = u; }
    std::printf("how=%-6s env=%-5s driver_mode=%d (1 eager, 2 lazy)  first launch of 24 kernels: mean %.1f us, max %.1f us\n", how, env ? env : "unset", driver_mode(), sum / 24, mx);
    return 0;
}
