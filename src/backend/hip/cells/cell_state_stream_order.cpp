#include "cell_common.h"

#include "core/arena.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace cell;
using starlight::DeviceSpan;
using starlight::LinearAttentionStatePool;

namespace {

__global__ void spin_kernel(unsigned long long wait_ticks) {
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < wait_ticks) { __builtin_amdgcn_s_sleep(2); }
}

__global__ void fill_bytes_kernel(unsigned char* p, size_t n, unsigned char v) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) { p[i] = v; }
}

hipStream_t g_stream = nullptr;
unsigned long long g_spin_ticks = 0;

void fill_tensor(void* p, size_t bytes, unsigned char v, hipStream_t s) {
    fill_bytes_kernel<<<dim3(8), dim3(256), 0, s>>>(static_cast<unsigned char*>(p), bytes, v);
    CELL_HIP(hipGetLastError());
}

void fill_slot(const LinearAttentionStatePool& pool, int slot, unsigned char v, hipStream_t s) {
    for (std::uint32_t l = 0; l < pool.layer_count(); ++l) {
        const auto c = pool.conv_slot(l, slot);
        const auto r = pool.recurrent_slot(l, slot);
        fill_tensor(c.data, c.bytes(), v, s);
        fill_tensor(r.data, r.bytes(), v, s);
    }
}

std::vector<unsigned char> read_slot_on_stream(const LinearAttentionStatePool& pool, int slot) {
    std::vector<unsigned char> out;
    for (std::uint32_t l = 0; l < pool.layer_count(); ++l) {
        for (const auto& t : {pool.conv_slot(l, slot), pool.recurrent_slot(l, slot)}) {
            const size_t b = t.bytes();
            const size_t at = out.size();
            out.resize(at + b);
            CELL_HIP(hipMemcpyAsync(out.data() + at, t.data, b, hipMemcpyDeviceToHost, g_stream));
            CELL_HIP(hipStreamSynchronize(g_stream));
        }
    }
    return out;
}

std::vector<unsigned char> read_slot(const LinearAttentionStatePool& pool, int slot) {
    CELL_HIP(hipDeviceSynchronize());
    std::vector<unsigned char> out;
    for (std::uint32_t l = 0; l < pool.layer_count(); ++l) {
        for (const auto& t : {pool.conv_slot(l, slot), pool.recurrent_slot(l, slot)}) {
            const size_t b = t.bytes();
            const size_t at = out.size();
            out.resize(at + b);
            CELL_HIP(hipMemcpy(out.data() + at, t.data, b, hipMemcpyDeviceToHost));
        }
    }
    return out;
}

bool all_equal(const std::vector<unsigned char>& v, unsigned char x) {
    for (unsigned char b : v) {
        if (b != x) { return false; }
    }
    return !v.empty();
}

size_t count_not(const std::vector<unsigned char>& v, unsigned char x) {
    size_t n = 0;
    for (unsigned char b : v) { n += b != x; }
    return n;
}

void arm(const LinearAttentionStatePool& pool, int src, int dst, unsigned char a, unsigned char b, unsigned char z) {
    fill_slot(pool, src, a, g_stream);
    fill_slot(pool, dst, z, g_stream);
    CELL_HIP(hipStreamSynchronize(g_stream));
    spin_kernel<<<dim3(1), dim3(64), 0, g_stream>>>(g_spin_ticks);
    CELL_HIP(hipGetLastError());
    fill_slot(pool, src, b, g_stream);
}

void arm_null_busy(const LinearAttentionStatePool& pool, int src, int dst, unsigned char a, unsigned char z) {
    fill_slot(pool, src, a, g_stream);
    fill_slot(pool, dst, z, g_stream);
    CELL_HIP(hipDeviceSynchronize());
    spin_kernel<<<dim3(1), dim3(64), 0, nullptr>>>(g_spin_ticks);
    CELL_HIP(hipGetLastError());
}

}

int main() {
    std::puts("R4: LinearAttentionStatePool slot ops are ordered on their stream (non-blocking compute stream, late writer in flight)");
    CELL_HIP(hipSetDevice(0));
    CELL_HIP(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));

    int khz = 100000;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0) != hipSuccess || khz <= 0) { khz = 100000; }
    g_spin_ticks = static_cast<unsigned long long>(khz) * 80ull;
    {
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0));
        CELL_HIP(hipEventCreate(&e1));
        CELL_HIP(hipEventRecord(e0, g_stream));
        spin_kernel<<<dim3(1), dim3(64), 0, g_stream>>>(g_spin_ticks);
        CELL_HIP(hipEventRecord(e1, g_stream));
        CELL_HIP(hipEventSynchronize(e1));
        float ms = 0;
        CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
        std::printf("  late-writer spin: %.1f ms measured for 80 ms requested (wall clock %d kHz)\n", ms, khz);
        check(ms >= 40.0f, "the spin kernel delays the stream by at least 40 ms (the race window is real)");
    }

    starlight::LayoutBuilder builder;
    auto layout = starlight::plan_linear_attention_state_pool(
        builder, starlight::LinearAttentionStatePoolSpec{.layers = 8, .conv_channels = 256, .conv_width = 4, .value_heads = 4, .value_head_dim = 64,
                                                      .key_head_dim = 64, .slot_count = 4, .conv_dtype = starlight::DType::BF16});
    const size_t bytes = builder.finish(256);
    void* backing = nullptr;
    CELL_HIP(hipMalloc(&backing, bytes));
    CELL_HIP(hipMemset(backing, 0xee, bytes));
    CELL_HIP(hipDeviceSynchronize());
    LinearAttentionStatePool pool(DeviceSpan{backing, bytes}, layout);
    std::printf("  pool: %u layers x %d slots, %zu bytes, slot image %zu bytes\n", pool.layer_count(), pool.slot_count(), bytes, pool.slot_image_bytes());
    const int SRC = 1, DST = 2;
    constexpr unsigned char A = 0x11, B = 0x77, Z = 0x5a, C = 0x3c, D = 0xc4;

    {
        bool reproduced = false;
        size_t stale = 0;
        for (int attempt = 1; attempt <= 6 && !reproduced; ++attempt) {
            arm(pool, SRC, DST, A, B, Z);
            for (std::uint32_t l = 0; l < pool.layer_count(); ++l) {
                const auto cs = pool.conv_slot(l, SRC), cd = pool.conv_slot(l, DST);
                const auto rs = pool.recurrent_slot(l, SRC), rd = pool.recurrent_slot(l, DST);
                CELL_HIP(hipMemcpy(cd.data, cs.data, cs.bytes(), hipMemcpyDeviceToDevice));
                CELL_HIP(hipMemcpy(rd.data, rs.data, rs.bytes(), hipMemcpyDeviceToDevice));
            }
            const auto got = read_slot(pool, DST);
            stale = count_not(got, B);
            reproduced = stale > got.size() / 2 && all_equal(got, A);
            std::printf("  witness attempt %d: raw null-stream D2D copy raced the late writer: %zu of %zu bytes are not the writer's pattern "
                        "(pattern A %zu, B %zu, Z %zu)\n", attempt, stale, got.size(), got.size() - count_not(got, A), got.size() - count_not(got, B),
                        got.size() - count_not(got, Z));
            if (!reproduced) {
                size_t first = got.size(), last = 0, n_odd = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (got[i] != A) { if (first == got.size()) { first = i; } last = i; ++n_odd; }
                }
                if (n_odd) { std::printf("    odd bytes: %zu, first at %zu (0x%02x), last at %zu (0x%02x)\n", n_odd, first, got[first], last, got[last]); }
            }
        }
        check(reproduced, "W: a raw null-stream memcpy copies the STALE pattern while the writer is in flight (the scenario can fail)");
    }
    {
        arm(pool, SRC, DST, A, B, Z);
        pool.copy_slot(SRC, DST, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        const auto got = read_slot(pool, DST);
        std::printf("  C1: copy_slot(src, dst, stream) after a late writer: %zu of %zu bytes differ from the writer's pattern\n", count_not(got, B), got.size());
        check(all_equal(got, B), "C1: copy_slot(src, dst, stream) is ordered after the work already enqueued on the stream");
    }
    {
        arm(pool, SRC, DST, A, B, Z);
        pool.zero_slot(SRC, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        const auto got = read_slot(pool, SRC);
        std::printf("  C2: zero_slot(slot, stream) after a late writer: %zu of %zu bytes are non-zero\n", count_not(got, 0), got.size());
        check(all_equal(got, 0), "C2: zero_slot(slot, stream) is ordered after the work already enqueued on the stream");
    }
    {
        const size_t img = pool.slot_image_bytes();
        void* host = nullptr;
        CELL_HIP(hipHostMalloc(&host, img, hipHostMallocDefault));
        std::memset(host, 0, img);
        arm(pool, SRC, DST, A, B, Z);
        pool.copy_slot_to_host(SRC, host, img, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        std::vector<unsigned char> h(static_cast<unsigned char*>(host), static_cast<unsigned char*>(host) + img);
        check(all_equal(h, B), "C3: copy_slot_to_host(slot, stream) is ordered after the work already enqueued on the stream (control)");

        std::memset(host, C, img);
        fill_slot(pool, DST, A, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        spin_kernel<<<dim3(1), dim3(64), 0, g_stream>>>(g_spin_ticks);
        fill_slot(pool, DST, B, g_stream);
        pool.copy_slot_from_host(DST, host, img, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        const auto got = read_slot(pool, DST);
        check(all_equal(got, C), "C4: copy_slot_from_host(slot, stream) is ordered after the work already enqueued on the stream (control)");
        CELL_HIP(hipHostFree(host));
    }
    {
        arm_null_busy(pool, SRC, DST, A, Z);
        pool.copy_slot(SRC, DST, g_stream);
        fill_slot(pool, DST, D, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        const auto got = read_slot(pool, DST);
        std::printf("  C5: copy_slot(src, dst, stream) then a fill on the stream, null stream busy: %zu of %zu bytes are not the later fill's\n", count_not(got, D), got.size());
        check(all_equal(got, D), "C5: work enqueued on the stream after copy_slot runs after the copy (the copy is on the stream, not on the null stream)");
    }
    {
        arm_null_busy(pool, SRC, DST, A, Z);
        pool.zero_slot(DST, g_stream);
        fill_slot(pool, DST, D, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        const auto got = read_slot(pool, DST);
        std::printf("  C5z: zero_slot(slot, stream) then a fill on the stream, null stream busy: %zu of %zu bytes are not the later fill's\n", count_not(got, D), got.size());
        check(all_equal(got, D), "C5z: work enqueued on the stream after zero_slot runs after the zeroing");
    }
    {
        arm_null_busy(pool, SRC, DST, A, Z);
        pool.copy_slot(SRC, DST);
        const auto got = read_slot_on_stream(pool, DST);
        std::printf("  C6: copy_slot(src, dst) with no stream, read right after return from a non-blocking stream: %zu of %zu bytes are not the copied pattern\n", count_not(got, A), got.size());
        check(all_equal(got, A), "C6: copy_slot(src, dst) with no stream is complete when it returns");
        CELL_HIP(hipDeviceSynchronize());
    }
    {
        arm_null_busy(pool, SRC, DST, A, Z);
        pool.zero_slot(SRC);
        const auto got = read_slot_on_stream(pool, SRC);
        std::printf("  C6z: zero_slot(slot) with no stream, read right after return from a non-blocking stream: %zu of %zu bytes are non-zero\n", count_not(got, 0), got.size());
        check(all_equal(got, 0), "C6z: zero_slot(slot) with no stream is complete when it returns");
        CELL_HIP(hipDeviceSynchronize());
    }
    {
        fill_slot(pool, SRC, A, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        pool.copy_slot(SRC, SRC, g_stream);
        CELL_HIP(hipStreamSynchronize(g_stream));
        check(all_equal(read_slot(pool, SRC), A), "C7: copy_slot(slot, slot, stream) leaves the slot untouched");
    }
    {
        arm(pool, SRC, DST, A, B, Z);
        const auto t0 = std::chrono::steady_clock::now();
        pool.copy_slot(SRC, DST, g_stream);
        pool.zero_slot(SRC, g_stream);
        const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CELL_HIP(hipStreamSynchronize(g_stream));
        std::printf("  C8: copy_slot + zero_slot on a stream with an 80 ms writer ahead: host call time %.2f ms\n", host_ms);
        check(host_ms < 40.0, "C8: stream-ordered slot ops return before the late writer finishes (enqueue, not drain)");
        const auto got = read_slot(pool, DST);
        check(all_equal(got, B), "C8: ... and the copy still saw the writer's final pattern");
    }
    CELL_HIP(hipFree(backing));
    CELL_HIP(hipStreamDestroy(g_stream));
    return finish();
}
