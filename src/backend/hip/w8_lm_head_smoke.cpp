#include "core/tensor.h"
#include "ops/linear/w8/w8_dispatch.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u,&x,4);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((u >> 16) | 0x40U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f,&u,4);
    return f;
}

static uint16_t fp16_bits(float x) {
    __half h = __float2half(x);
    uint16_t b;
    std::memcpy(&b,&h,2);
    return b;
}

static float fp16_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h,&b,2);
    return __half2float(h);
}

int main() {
    constexpr int N = 248320;
    constexpr int K = 5120;
    constexpr int G = 32;
    constexpr int NG = K/G;

    constexpr size_t Q_ROW_BYTES = K;
    constexpr size_t S_ROW_BYTES = NG*2;

    const std::array<int,4> rows = {
        0,
        1,
        12345,
        N-1
    };

    std::vector<uint16_t> hx(K);

    for (int k=0;k<K;++k)
        hx[k] = f32_to_bf16(
            float(int((k*11+7)%47)-23) * 0.013f);

    std::vector<uint8_t> qrow(K);
    std::vector<uint16_t> srow(NG);

    uint16_t* dx=nullptr;
    uint16_t* dout=nullptr;
    uint16_t* dscales=nullptr;
    uint8_t* dqdata=nullptr;

    const size_t q_bytes =
        size_t(N)*Q_ROW_BYTES;

    const size_t scale_bytes =
        size_t(N)*S_ROW_BYTES;

    if (hipMalloc(&dx,K*2) != hipSuccess)
        return 90;

    if (hipMalloc(&dout,size_t(N)*2) != hipSuccess)
        return 91;

    if (hipMalloc(&dqdata,q_bytes) != hipSuccess)
        return 92;

    if (hipMalloc(&dscales,scale_bytes) != hipSuccess)
        return 93;

    hipMemcpy(
        dx,hx.data(),K*2,
        hipMemcpyHostToDevice);

    hipMemset(dqdata,0,q_bytes);
    hipMemset(dscales,0,scale_bytes);
    hipMemset(dout,0xff,size_t(N)*2);

    std::array<uint16_t,4> expected{};

    for (size_t ri=0;ri<rows.size();++ri) {
        const int row=rows[ri];

        for (int g=0;g<NG;++g) {
            const float sf =
                0.0007f *
                float(1 + ((row*3 + g*5)%29));

            srow[g]=fp16_bits(sf);

            for (int lane=0;lane<32;++lane) {
                const int k=g*32+lane;

                const int q =
                    ((row*17 + g*7 + lane*5)%255)-127;

                qrow[k]=
                    static_cast<uint8_t>(
                        static_cast<int8_t>(q));
            }
        }

        hipMemcpy(
            dqdata + size_t(row)*Q_ROW_BYTES,
            qrow.data(),
            Q_ROW_BYTES,
            hipMemcpyHostToDevice);

        hipMemcpy(
            reinterpret_cast<uint8_t*>(dscales)
                + size_t(row)*S_ROW_BYTES,
            srow.data(),
            S_ROW_BYTES,
            hipMemcpyHostToDevice);

        float lane_sum[32] = {};

        for (int lane=0;lane<32;++lane) {
            float sum=0.0f;

            for (int g=0;g<NG;++g) {
                const int k=g*32+lane;

                const int8_t q =
                    static_cast<int8_t>(
                        qrow[k]);

                const float s =
                    fp16_to_f32(srow[g]);

                sum=std::fma(
                    bf16_to_f32(hx[k]),
                    float(q)*s,
                    sum);
            }

            lane_sum[lane]=sum;
        }

        for (int d=16;d>0;d>>=1)
            for (int lane=0;lane<d;++lane)
                lane_sum[lane] +=
                    lane_sum[lane+d];

        expected[ri]=
            f32_to_bf16(lane_sum[0]);
    }

    Tensor x(
        dx,
        DType::BF16,
        {K,1});

    Tensor out(
        dout,
        DType::BF16,
        {N,1});

    Weight w{};
    w.qtype=QType::W8G32_F16S;
    w.layout=QuantLayout::RowSplit;
    w.group=w.group_size=32;
    w.scale_dtype=DType::FP16;

    w.n=N;
    w.k=K;

    w.shape[0]=N;
    w.shape[1]=K;

    w.padded_shape[0]=N;
    w.padded_shape[1]=K;

    w.qdata=dqdata;
    w.scales=dscales;

    starlight::ops::detail::w8_dispatch(
        x,
        w,
        out,
        starlight::ops::LinearPolicy::A16Only,
        nullptr);

    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);
    hipEventRecord(ev0, nullptr);
    for (int it = 0; it < 50; ++it) {
        starlight::ops::detail::w8_dispatch(x, w, out, starlight::ops::LinearPolicy::A16Only, nullptr);
    }
    hipEventRecord(ev1, nullptr);
    hipEventSynchronize(ev1);
    float lm_ms = 0;
    hipEventElapsedTime(&lm_ms, ev0, ev1);
    std::cout << "LM Head W8 latency: " << (lm_ms / 50.0f) * 1000.0f << " us (" << (lm_ms / 50.0f) << " ms)\n";

    hipError_t e=hipDeviceSynchronize();

    if (e != hipSuccess) {
        std::cerr
            << "HIP failure: "
            << hipGetErrorString(e)
            << "\n";
        return 2;
    }

    std::vector<uint16_t> got(N);

    hipMemcpy(
        got.data(),
        dout,
        size_t(N)*2,
        hipMemcpyDeviceToHost);

    size_t sentinel_bad=0;
    size_t zero_bad=0;

    for (size_t i=0;i<rows.size();++i) {
        const int r=rows[i];

        if (got[r] != expected[i]) {
            std::cerr
                << "sentinel mismatch row="
                << r
                << " got=0x"
                << std::hex << got[r]
                << " ref=0x"
                << expected[i]
                << std::dec
                << "\n";

            ++sentinel_bad;
        }
    }

    size_t sentinel_index=0;

    for (int r=0;r<N;++r) {
        bool sentinel=false;

        for (int sr:rows)
            if (r==sr) {
                sentinel=true;
                break;
            }

        if (!sentinel &&
            (got[r] & 0x7fffU) != 0) {
            if (zero_bad < 8)
                std::cerr
                    << "unexpected nonzero row="
                    << r
                    << " bits=0x"
                    << std::hex << got[r]
                    << std::dec
                    << "\n";

            ++zero_bad;
        }
    }

    const bool pass =
        sentinel_bad==0 &&
        zero_bad==0;

    std::cout
        << (pass ? "PASS" : "FAIL")
        << " W8 lm_head N=248320 K=5120 T=1"
        << " sentinel_bad=" << sentinel_bad
        << " zero_bad=" << zero_bad
        << "\n";

    hipFree(dx);
    hipFree(dout);
    hipFree(dqdata);
    hipFree(dscales);

    return pass ? 0 : 1;
}
