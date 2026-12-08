#include "core/tensor.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace starlight;

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U)
        return uint16_t((u >> 16) | 0x40U);
    u += 0x7fffU + ((u >> 16) & 1U);
    return uint16_t(u >> 16);
}

static float bf16_to_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float fp16_at(const std::vector<uint16_t>& s, size_t i) {
    __half h;
    uint16_t b = s[i];
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

static int q4_at(const uint8_t* p, int i) {
    uint8_t b = p[i >> 1];
    unsigned u = (i & 1) ? (b >> 4) : (b & 15);
    return (u & 8) ? int(u) - 16 : int(u);
}

static int q5_at(const uint8_t* lo, const uint8_t* hi, int i) {
    uint8_t b = lo[i >> 1];
    unsigned l = (i & 1) ? (b >> 4) : (b & 15);
    unsigned h = (hi[i >> 3] >> (i & 7)) & 1;
    unsigned u = l | (h << 4);
    return (u & 16) ? int(u) - 32 : int(u);
}

int main() {
    constexpr int K = 5120;
    constexpr int G = 64;
    constexpr int NG = K/G;
    constexpr int QKR = 4096;
    constexpr int VR = 6144;
    constexpr int VZR = 12288;
    constexpr int QKVR = 10240;
    constexpr int MAX_T = 512;

    std::vector<uint16_t> hx(size_t(K) * MAX_T);

    for (int t=0;t<MAX_T;++t)
        for (int k=0;k<K;++k)
            hx[size_t(t)*K+k] = f32_to_bf16(
                float((k*7+t*13+5)%37-18)*0.017f);

    std::vector<uint8_t> q4(size_t(QKR)*NG*32);
    std::vector<uint16_t> s4(size_t(QKR)*NG);

    std::vector<uint8_t> q5(size_t(VZR)*NG*32);
    std::vector<uint8_t> q5h(size_t(VZR)*NG*8);
    std::vector<uint16_t> s5(size_t(VZR)*NG);

    for (int r=0;r<QKR;++r) {
        for (int g=0;g<NG;++g) {
            float sf =
                0.001f * float(1 + ((r*3+g*5)%19));

            __half h = __float2half(sf);
            std::memcpy(&s4[size_t(r)*NG+g],&h,2);

            uint8_t* dst =
                &q4[(size_t(r)*NG+g)*32];

            for (int j=0;j<G;++j) {
                int q = ((r*11+g*7+j*5)%16)-8;
                uint8_t u = uint8_t(q & 15);

                if (j&1) dst[j>>1] |= uint8_t(u<<4);
                else     dst[j>>1] |= u;
            }
        }
    }

    for (int r=0;r<VZR;++r) {
        for (int g=0;g<NG;++g) {
            float sf =
                0.0008f * float(1 + ((r*5+g*3)%23));

            __half h = __float2half(sf);
            std::memcpy(&s5[size_t(r)*NG+g],&h,2);

            uint8_t* lo =
                &q5[(size_t(r)*NG+g)*32];

            uint8_t* hi =
                &q5h[(size_t(r)*NG+g)*8];

            for (int j=0;j<G;++j) {
                int q = ((r*13+g*7+j*3)%32)-16;
                uint8_t u = uint8_t(q & 31);

                if (j&1) lo[j>>1] |= uint8_t((u&15)<<4);
                else     lo[j>>1] |= uint8_t(u&15);

                if (u&16)
                    hi[j>>3] |= uint8_t(1u<<(j&7));
            }
        }
    }

    uint16_t *dx=nullptr,*ds4=nullptr,*ds5=nullptr;
    uint16_t *dqkv=nullptr,*dz=nullptr;
    uint8_t *dq4=nullptr,*dq5=nullptr,*dq5h=nullptr;

    auto hip_check = [](hipError_t status, const char* operation) {
        if (status != hipSuccess)
            throw std::runtime_error(
                std::string(operation) + ": " + hipGetErrorString(status));
    };

    hip_check(hipMalloc(&dx,hx.size()*2),"hipMalloc x");
    hip_check(hipMalloc(&dq4,q4.size()),"hipMalloc q4");
    hip_check(hipMalloc(&ds4,s4.size()*2),"hipMalloc q4 scales");
    hip_check(hipMalloc(&dq5,q5.size()),"hipMalloc q5");
    hip_check(hipMalloc(&dq5h,q5h.size()),"hipMalloc q5 high");
    hip_check(hipMalloc(&ds5,s5.size()*2),"hipMalloc q5 scales");
    hip_check(hipMalloc(&dqkv,size_t(QKVR)*MAX_T*2),"hipMalloc qkv");
    hip_check(hipMalloc(&dz,size_t(VR)*MAX_T*2),"hipMalloc z");

    hip_check(hipMemcpy(dx,hx.data(),hx.size()*2,hipMemcpyHostToDevice),"copy x");
    hip_check(hipMemcpy(dq4,q4.data(),q4.size(),hipMemcpyHostToDevice),"copy q4");
    hip_check(hipMemcpy(ds4,s4.data(),s4.size()*2,hipMemcpyHostToDevice),"copy q4 scales");
    hip_check(hipMemcpy(dq5,q5.data(),q5.size(),hipMemcpyHostToDevice),"copy q5");
    hip_check(hipMemcpy(dq5h,q5h.data(),q5h.size(),hipMemcpyHostToDevice),"copy q5 high");
    hip_check(hipMemcpy(ds5,s5.data(),s5.size()*2,hipMemcpyHostToDevice),"copy q5 scales");

    Tensor x(dx,DType::BF16,{K,1});
    Tensor qkv(dqkv,DType::BF16,{QKVR,1});
    Tensor z(dz,DType::BF16,{VR,1});

    Weight w4{};
    w4.qtype=QType::Q4G64_F16S;
    w4.layout=QuantLayout::RowSplit;
    w4.group=w4.group_size=64;
    w4.scale_dtype=DType::FP16;
    w4.n=QKR; w4.k=K;
    w4.padded_shape[1]=K;
    w4.qdata=dq4;
    w4.scales=ds4;

    Weight w5{};
    w5.qtype=QType::Q5G64_F16S;
    w5.layout=QuantLayout::RowSplit;
    w5.group=w5.group_size=64;
    w5.scale_dtype=DType::FP16;
    w5.n=VZR; w5.k=K;
    w5.padded_shape[1]=K;
    w5.qdata=dq5;
    w5.qhigh=dq5h;
    w5.scales=ds5;

    starlight::ops::detail::q4_q5_gdn_input_dispatch(
        x,w4,w5,qkv,z,nullptr);

    hip_check(hipDeviceSynchronize(),"T=1 synchronize");

    std::vector<uint16_t> got_qkv(QKVR);
    std::vector<uint16_t> got_z(VR);

    hip_check(hipMemcpy(got_qkv.data(),dqkv,QKVR*2,hipMemcpyDeviceToHost),"copy T=1 qkv");
    hip_check(hipMemcpy(got_z.data(),dz,VR*2,hipMemcpyDeviceToHost),"copy T=1 z");

    size_t bad=0;

    auto check_row = [&](int row, bool is_q4, int dst_kind) {
        long double reference = 0.0L;
        for (int k = 0; k < K; ++k) {
            const int g = k / G;
            const int gi = k % G;
            int q;
            float scale;
            if (is_q4) {
                q = q4_at(&q4[(size_t(row) * NG + g) * 32], gi);
                scale = fp16_at(s4, size_t(row) * NG + g);
            } else {
                q = q5_at(&q5[(size_t(row) * NG + g) * 32],
                          &q5h[(size_t(row) * NG + g) * 8], gi);
                scale = fp16_at(s5, size_t(row) * NG + g);
            }
            reference += static_cast<long double>(bf16_to_f32(hx[k])) *
                         static_cast<long double>(q) * static_cast<long double>(scale);
        }

        uint16_t got;
        if (dst_kind == 0)
            got = got_qkv[row];
        else if (dst_kind == 1)
            got = got_qkv[QKR + row];
        else
            got = got_z[row - VR];

        const float ref = static_cast<float>(reference);
        const float actual = bf16_to_f32(got);
        const float abs_error = std::abs(actual - ref);
        const float tolerance = std::max(0.03125f, 0.004f * std::abs(ref));
        if (!std::isfinite(actual) || abs_error > tolerance) {
            if (bad < 8)
                std::cerr
                    << "mismatch srcrow=" << row
                    << " kind=" << dst_kind
                    << " got=" << actual
                    << " ref=" << ref
                    << " abs=" << abs_error
                    << "\n";
            ++bad;
        }
    };

    for (int r=0;r<QKR;++r)
        check_row(r,true,0);

    for (int r=0;r<VR;++r)
        check_row(r,false,1);

    for (int r=VR;r<VZR;++r)
        check_row(r,false,2);

    std::cout
        << (bad ? "FAIL" : "PASS")
        << " Q4Q5 GDN input T=1"
        << " qk=" << QKR
        << " value=" << VR
        << " z=" << VR
        << " mismatches=" << bad
        << "\n";

    struct Sample {
        int source_row;
        bool q4;
        int destination;
    };
    constexpr std::array<Sample, 17> samples{{
        {0,true,0},{7,true,0},{8,true,0},{63,true,0},{64,true,0},
        {2047,true,0},{4095,true,0},
        {0,false,1},{63,false,1},{64,false,1},{3071,false,1},{6143,false,1},
        {6144,false,2},{6207,false,2},{8191,false,2},{11776,false,2},
        {12287,false,2},
    }};

    auto run_native_case = [&](int tokens) {
        const size_t qkv_count = size_t(QKVR) * tokens;
        const size_t z_count = size_t(VR) * tokens;
        hip_check(hipMemset(dqkv,0xff,qkv_count*2),"clear native qkv");
        hip_check(hipMemset(dz,0xff,z_count*2),"clear native z");

        Tensor case_x(dx,DType::BF16,{K,tokens});
        Tensor case_qkv_tensor(dqkv,DType::BF16,{QKVR,tokens});
        Tensor case_z_tensor(dz,DType::BF16,{VR,tokens});
        starlight::ops::detail::q4_q5_gdn_input_dispatch(
            case_x,w4,w5,case_qkv_tensor,case_z_tensor,nullptr);
        hip_check(hipDeviceSynchronize(),"native case synchronize");

        std::vector<uint16_t> case_qkv(qkv_count);
        std::vector<uint16_t> case_z(z_count);
        hip_check(hipMemcpy(case_qkv.data(),dqkv,qkv_count*2,hipMemcpyDeviceToHost),
                  "copy native qkv");
        hip_check(hipMemcpy(case_z.data(),dz,z_count*2,hipMemcpyDeviceToHost),
                  "copy native z");

        size_t unwritten = 0;
        for (uint16_t value : case_qkv)
            unwritten += value == 0xffffU;
        for (uint16_t value : case_z)
            unwritten += value == 0xffffU;

        size_t case_bad = 0;
        float max_abs = 0.0f;
        float max_rel = 0.0f;
        for (int token=0;token<tokens;++token) {
            for (const Sample& sample : samples) {
                long double reference = 0.0L;
                for (int k=0;k<K;++k) {
                    const int group = k/G;
                    const int group_index = sample.source_row*NG+group;
                    int code;
                    float scale;
                    if (sample.q4) {
                        code = q4_at(&q4[size_t(group_index)*32],k%G);
                        scale = fp16_at(s4,group_index);
                    } else {
                        code = q5_at(&q5[size_t(group_index)*32],
                                     &q5h[size_t(group_index)*8],k%G);
                        scale = fp16_at(s5,group_index);
                    }
                    reference += static_cast<long double>(
                        bf16_to_f32(hx[size_t(token)*K+k])) *
                        static_cast<long double>(code) *
                        static_cast<long double>(scale);
                }

                uint16_t bits;
                if (sample.destination == 0) {
                    bits = case_qkv[size_t(token)*QKVR+sample.source_row];
                } else if (sample.destination == 1) {
                    bits = case_qkv[size_t(token)*QKVR+QKR+sample.source_row];
                } else {
                    bits = case_z[size_t(token)*VR+sample.source_row-VR];
                }
                const float got = bf16_to_f32(bits);
                const float ref = static_cast<float>(reference);
                const float abs_error = std::abs(got-ref);
                const float rel_error = abs_error/std::max(std::abs(ref),0.25f);
                max_abs = std::max(max_abs,abs_error);
                max_rel = std::max(max_rel,rel_error);
                const float tolerance = tokens >= 17
                    ? std::max(0.125f,0.0125f*std::abs(ref))
                    : std::max(0.03125f,0.004f*std::abs(ref));
                if (!std::isfinite(got) || abs_error > tolerance) {
                    if (case_bad < 8)
                        std::cerr << "mismatch T=" << tokens
                                  << " token=" << token
                                  << " srcrow=" << sample.source_row
                                  << " kind=" << sample.destination
                                  << " got=" << got
                                  << " ref=" << ref
                                  << " abs=" << abs_error
                                  << " tolerance=" << tolerance << "\n";
                    ++case_bad;
                }
            }
        }

        const bool passed = case_bad == 0 && unwritten == 0;
        std::cout << (passed ? "PASS" : "FAIL")
                  << " Q4Q5 GDN input T=" << tokens
                  << " samples=" << samples.size()*tokens
                  << " unwritten=" << unwritten
                  << " mismatches=" << case_bad
                  << " max_abs=" << max_abs
                  << " max_rel=" << max_rel << "\n";
        bad += case_bad + unwritten;
    };

    run_native_case(4);
    run_native_case(25);
    run_native_case(32);
    run_native_case(128);
    run_native_case(512);

    hip_check(hipFree(dz),"hipFree z");
    hip_check(hipFree(dqkv),"hipFree qkv");
    hip_check(hipFree(ds5),"hipFree q5 scales");
    hip_check(hipFree(dq5h),"hipFree q5 high");
    hip_check(hipFree(dq5),"hipFree q5");
    hip_check(hipFree(ds4),"hipFree q4 scales");
    hip_check(hipFree(dq4),"hipFree q4");
    hip_check(hipFree(dx),"hipFree x");

    return bad ? 1 : 0;
}
