#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

typedef int (*cudaMalloc_t)(void**, size_t);
typedef int (*cudaFree_t)(void*);
typedef int (*cudaMallocHost_t)(void**, size_t);
typedef int (*cudaFreeHost_t)(void*);
typedef int (*cudaGetDevice_t)(int*);

FILE* g_out = nullptr;
pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
unsigned long long g_seq = 0;

void init(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, [] {
    const char* p = getenv("FN_ALLOC_TRACE");
    if (p != nullptr && p[0] != '\0') g_out = fopen(p, "a");
  });
}

int current_device(void) {
  void* sym = dlsym(RTLD_NEXT, "cudaGetDevice");
  if (sym == nullptr) return -1;
  int dev = -1;
  if (((cudaGetDevice_t)sym)(&dev) != 0) return -1;
  return dev;
}

void note_alloc(const char* api, void* ptr, size_t bytes, int rc, bool is_host = false) {
  init();
  if (g_out == nullptr) return;
  pthread_mutex_lock(&g_mu);
  unsigned long long s = ++g_seq;
  if (rc != 0) {
    fprintf(g_out, "E %llu %s rc=%d bytes=%zu\n", s, api, rc, bytes);
  } else {
    int dev = is_host ? -1 : current_device();
    fprintf(g_out, "A %llu %s dev=%d ptr=0x%llx bytes=%zu\n", s, api, dev,
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr)), bytes);
  }
  fflush(g_out);
  pthread_mutex_unlock(&g_mu);
}

void note_free(const char* api, void* ptr, int rc) {
  init();
  if (g_out == nullptr) return;
  pthread_mutex_lock(&g_mu);
  unsigned long long s = ++g_seq;
  fprintf(g_out, "F %llu %s rc=%d ptr=0x%llx\n", s, api, rc,
          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr)));
  fflush(g_out);
  pthread_mutex_unlock(&g_mu);
}

template <typename F>
F real(const char* name) {
  return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}

}

extern "C" int cudaMalloc(void** ptr, size_t bytes) {
  int rc = real<cudaMalloc_t>("cudaMalloc")(ptr, bytes);
  note_alloc("cudaMalloc", rc == 0 && ptr != nullptr ? *ptr : nullptr, bytes, rc);
  return rc;
}

extern "C" int cudaMallocHost(void** ptr, size_t bytes) {
  int rc = real<cudaMallocHost_t>("cudaMallocHost")(ptr, bytes);
  note_alloc("cudaMallocHost", rc == 0 && ptr != nullptr ? *ptr : nullptr, bytes, rc, true);
  return rc;
}

extern "C" int cudaHostAlloc(void** ptr, size_t bytes, unsigned int flags) {
  void* sym = dlsym(RTLD_NEXT, "cudaHostAlloc");
  if (sym == nullptr) return cudaMallocHost(ptr, bytes);
  typedef int (*fn_t)(void**, size_t, unsigned int);
  int rc = reinterpret_cast<fn_t>(sym)(ptr, bytes, flags);
  note_alloc("cudaHostAlloc", rc == 0 && ptr != nullptr ? *ptr : nullptr, bytes, rc, true);
  return rc;
}

extern "C" int cudaFree(void* ptr) {
  int rc = real<cudaFree_t>("cudaFree")(ptr);
  note_free("cudaFree", ptr, rc);
  return rc;
}

extern "C" int cudaFreeHost(void* ptr) {
  int rc = real<cudaFreeHost_t>("cudaFreeHost")(ptr);
  note_free("cudaFreeHost", ptr, rc);
  return rc;
}
