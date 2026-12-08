#pragma once

#include <cstdint>

typedef void* nvtxDomainHandle_t;
typedef void* nvtxStringHandle_t;

#define NVTX_VERSION 18
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE (sizeof(nvtxEventAttributes_t))
#define NVTX_COLOR_ARGB 1u
#define NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 6u
#define NVTX_MESSAGE_TYPE_REGISTERED 2u

typedef struct nvtxEventAttributes_t {
  unsigned int version;
  unsigned int size;
  unsigned int category;
  int colorType;
  unsigned int color;
  int payloadType;
  union payload_u { unsigned long long ullValue; } payload;
  int messageType;
  union message_u { nvtxStringHandle_t registered; } message;
} nvtxEventAttributes_t;

inline nvtxDomainHandle_t nvtxDomainCreateA(const char* ) { return nullptr; }
inline void nvtxDomainNameCategoryA(nvtxDomainHandle_t , unsigned int ,
                                    const char* ) {}
inline nvtxStringHandle_t nvtxDomainRegisterStringA(nvtxDomainHandle_t ,
                                                    const char* ) { return nullptr; }
inline void nvtxDomainRangePushEx(nvtxDomainHandle_t ,
                                  const nvtxEventAttributes_t* ) {}
inline void nvtxDomainRangePop(nvtxDomainHandle_t ) {}
