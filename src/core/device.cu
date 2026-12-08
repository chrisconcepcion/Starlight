#include "core/device.h"
#include "core/route_print.h"
#include "core/sku_launch_config.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace starlight {
namespace {

std::string cuda_error_message(const char* prefix, cudaError_t err) {
    return std::string(prefix) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
}

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_stream(cudaStream_t& stream) noexcept {
    if (stream != nullptr) {
        log_cuda_error("cudaStreamDestroy", cudaStreamDestroy(stream));
        stream = nullptr;
    }
}

void destroy_event(cudaEvent_t& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("cudaEventDestroy", cudaEventDestroy(event));
        event = nullptr;
    }
}

}

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) { return; }
    std::fprintf(stderr, "%s:%d: CUDA_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 cudaGetErrorName(err), cudaGetErrorString(err));
    std::abort();
}

namespace {

int emulate_sms_request() {
    static const int requested = [] {
        const char* e = std::getenv("STARLIGHT_EMULATE_SMS");
        const int n   = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
        return n > 0 ? n : 0;
    }();
    return requested;
}

#if !defined(__HIP__) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
cudaStream_t create_green_stream(int device_id, int sms) {
    cudaDevResource all{};
    cudaError_t err = cudaDeviceGetDevResource(device_id, &all, cudaDevResourceTypeSm);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("STARLIGHT_EMULATE_SMS: cudaDeviceGetDevResource failed", err));
    }
    if (static_cast<unsigned>(sms) > all.sm.smCount) {
        throw std::runtime_error("STARLIGHT_EMULATE_SMS=" + std::to_string(sms) + " exceeds the device's " +
                                 std::to_string(all.sm.smCount) + " SMs");
    }
    unsigned groups = 1;
    cudaDevResource part{}, rest{};
    err = cudaDevSmResourceSplitByCount(&part, &groups, &all, &rest, cudaDevSmResourceSplitIgnoreSmCoscheduling,
                                        static_cast<unsigned>(sms));
    if (err != cudaSuccess || groups != 1 || part.sm.smCount != static_cast<unsigned>(sms)) {
        throw std::runtime_error("STARLIGHT_EMULATE_SMS=" + std::to_string(sms) +
                                 ": cannot form an exact-size SM partition (" +
                                 cuda_error_message("cudaDevSmResourceSplitByCount", err) + ")");
    }
    cudaDevResourceDesc_t desc{};
    err = cudaDevResourceGenerateDesc(&desc, &part, 1);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("STARLIGHT_EMULATE_SMS: cudaDevResourceGenerateDesc failed", err));
    }
    cudaExecutionContext_t ctx{};
    err = cudaGreenCtxCreate(&ctx, desc, device_id, 0);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("STARLIGHT_EMULATE_SMS: cudaGreenCtxCreate failed", err));
    }
    cudaStream_t stream = nullptr;
    err                 = cudaExecutionCtxStreamCreate(&stream, ctx, cudaStreamNonBlocking, 0);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("STARLIGHT_EMULATE_SMS: cudaExecutionCtxStreamCreate failed", err));
    }
    std::fprintf(stderr, "[emulate-sms] compute stream restricted to a %u-SM green-context partition of device %d\n",
                 part.sm.smCount, device_id);
    return stream;
}
#endif

}

int effective_sm_count(int device) {
    if (emulate_sms_request() > 0) { return emulate_sms_request(); }
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return sms;
}

DeviceContext::DeviceContext(int device_id) : device(device_id) {
    int count       = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device_id < 0 || device_id >= count) { throw std::runtime_error("invalid CUDA device id"); }

    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice failed", err));
    }

    err = cudaGetDeviceProperties(&props, device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceProperties failed", err));
    }

#if !defined(__HIP__) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool != nullptr) {
            std::uint64_t keep = ~std::uint64_t{0};
            (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
        }
    }
#endif

    cudaStream_t compute = nullptr;
    cudaStream_t load    = nullptr;
#if !defined(__HIP__) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if (emulate_sms_request() > 0) {
        compute = create_green_stream(device_id, emulate_sms_request());
    } else
#endif
    {
        err = cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                cuda_error_message("cudaStreamCreateWithFlags(stream) failed", err));
        }
    }

    err = cudaStreamCreateWithFlags(&load, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(load_stream) failed", err));
    }

    stream      = compute;
    load_stream = load;
}

DeviceContext::~DeviceContext() {
    if (stream != nullptr || load_stream != nullptr) {
        log_cuda_error("cudaSetDevice", cudaSetDevice(device));
    }
    destroy_stream(load_stream);
    destroy_stream(stream);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device(other.device), stream(other.stream), load_stream(other.load_stream),
      props(other.props) {
    other.stream      = nullptr;
    other.load_stream = nullptr;
}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }

    if (stream != nullptr || load_stream != nullptr) {
        log_cuda_error("cudaSetDevice", cudaSetDevice(device));
    }
    destroy_stream(load_stream);
    destroy_stream(stream);

    device      = other.device;
    props       = other.props;
    stream      = other.stream;
    load_stream = other.load_stream;

    other.stream      = nullptr;
    other.load_stream = nullptr;
    return *this;
}

int DeviceContext::sm() const noexcept { return props.major * 10 + props.minor; }

std::size_t DeviceContext::total_vram() const noexcept { return props.totalGlobalMem; }

SkuLaunchConfig build_sku_launch_config(std::int32_t sm_count) {
    if (sm_count <= 0) {
        throw std::runtime_error("build_sku_launch_config: non-positive SM count " +
                                 std::to_string(sm_count));
    }
    SkuLaunchConfig cfg;
    cfg.sm_count = sm_count;
    switch (sm_count) {
    case 36:
        cfg.kvarn_decode_splits                = 54;
        cfg.rope_large_block_wave_capacity     = 1020;
        cfg.gdn_output_target_ctas             = 680;
        cfg.moe_prefill_persistent_blocks      = 510;
        return cfg;
    case 170:
        cfg.kvarn_decode_splits                = 54;
        cfg.rope_large_block_wave_capacity     = 1020;
        cfg.gdn_output_target_ctas             = 680;
        cfg.moe_prefill_persistent_blocks      = 510;
        return cfg;
    default:
        cfg.kvarn_decode_splits                = 54;
        cfg.rope_large_block_wave_capacity     = sm_count * 6;
        cfg.gdn_output_target_ctas             = sm_count * 4;
        cfg.moe_prefill_persistent_blocks      = sm_count * 3;
        return cfg;
    }
}

const SkuLaunchConfig& sku_launch_config() {
    static const SkuLaunchConfig cached = [] {
        const SkuLaunchConfig cfg =
            build_sku_launch_config(static_cast<std::int32_t>(effective_sm_count(0)));
        const bool legacy = cfg.sm_count == 36 || cfg.sm_count == 170;
        route_print_once("sku_launch_config: sm_count=%d row=%s rope_large_block=%d "
                         "gdn_output_ctas=%d moe_persistent=%d kvarn_splits=%d",
                         static_cast<int>(cfg.sm_count), legacy ? "legacy-pinned" : "law-derived",
                         static_cast<int>(cfg.rope_large_block_wave_capacity),
                         static_cast<int>(cfg.gdn_output_target_ctas),
                         static_cast<int>(cfg.moe_prefill_persistent_blocks),
                         static_cast<int>(cfg.kvarn_decode_splits));
        return cfg;
    }();
    return cached;
}

void DeviceContext::synchronize() const { CUDA_CHECK(cudaStreamSynchronize(stream)); }

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx) : stream_(ctx.stream) {
    cudaError_t err = cudaSetDevice(ctx.device);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDevice(timer) failed", err));
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;
    err               = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaEventCreate(start) failed", err));
    }

    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        destroy_event(start);
        throw std::runtime_error(cuda_error_message("cudaEventCreate(stop) failed", err));
    }

    start_ = start;
    stop_  = stop;
}

CudaEventTimer::~CudaEventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

CudaEventTimer::CudaEventTimer(CudaEventTimer&& other) noexcept
    : stream_(other.stream_), start_(other.start_), stop_(other.stop_) {
    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
}

CudaEventTimer& CudaEventTimer::operator=(CudaEventTimer&& other) noexcept {
    if (this == &other) { return *this; }

    destroy_event(stop_);
    destroy_event(start_);

    stream_ = other.stream_;
    start_  = other.start_;
    stop_   = other.stop_;

    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
    return *this;
}

void CudaEventTimer::start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

void CudaEventTimer::record_stop() { CUDA_CHECK(cudaEventRecord(stop_, stream_)); }

float CudaEventTimer::elapsed_ms() const {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
}

float CudaEventTimer::stop_ms() {
    record_stop();
    CUDA_CHECK(cudaEventSynchronize(stop_));
    return elapsed_ms();
}

}
