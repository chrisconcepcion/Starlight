#include "core/arena.h"
#include "core/tensor.h"

#include "starlight/ops/gated_delta_net.h"
#include "starlight/ops/gated_rmsnorm.h"
#include "starlight/ops/rmsnorm.h"

#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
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

static uint16_t fp16_bits(float x) {
    __half h = __float2half(x);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

static Weight bf16_weight(
    void* data,
    int rows,
    int k)
{
    Weight w{};
    w.qtype = QType::BF16_CTRL;
    w.layout = QuantLayout::Contiguous;
    w.payload = data;
    w.payload_bytes =
        uint64_t(rows) * k * sizeof(uint16_t);
    w.qdata = data;
    w.ndim = 2;
    w.shape[0] = rows;
    w.shape[1] = k;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = k;
    w.n = rows;
    w.k = k;
    return w;
}

static Weight q4_weight(
    void* qdata,
    void* scales,
    int rows,
    int k)
{
    Weight w{};
    w.qtype = QType::Q4G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.group = w.group_size = 64;
    w.scale_dtype = DType::FP16;
    w.n = rows;
    w.k = k;
    w.shape[0] = rows;
    w.shape[1] = k;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = k;
    w.qdata = qdata;
    w.scales = scales;
    return w;
}

static Weight q5_weight(
    void* qdata,
    void* qhigh,
    void* scales,
    int rows,
    int k)
{
    Weight w{};
    w.qtype = QType::Q5G64_F16S;
    w.layout = QuantLayout::RowSplit;
    w.group = w.group_size = 64;
    w.scale_dtype = DType::FP16;
    w.n = rows;
    w.k = k;
    w.shape[0] = rows;
    w.shape[1] = k;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = k;
    w.qdata = qdata;
    w.qhigh = qhigh;
    w.scales = scales;
    return w;
}

int main() {
    constexpr int H = 5120;
    constexpr int HEADS = 48;

    constexpr int QKR = 4096;
    constexpr int VR = 6144;
    constexpr int VZR = 12288;
    constexpr int CONV_C = 10240;

    constexpr int D = 128;
    constexpr int QH = 16;
    constexpr int VH = 48;

    constexpr int MLP = 17408;
    constexpr int GATE_UP = 34816;

    constexpr int SLOTS = 2;

    constexpr int G = 64;

    const float eps = 1.0e-6f;
    const float scale = 1.0f / std::sqrt(128.0f);

    std::vector<uint16_t> hx(H);

    for (int i=0;i<H;++i)
        hx[i] = f32_to_bf16(
            float(int((i*7+3)%41)-20) * 0.017f);

    const std::vector<uint16_t> hx_original = hx;

    std::vector<uint16_t> input_norm(H, f32_to_bf16(0.0f));
    std::vector<uint16_t> post_norm(H, f32_to_bf16(0.0f));
    std::vector<uint16_t> gdn_norm(D, f32_to_bf16(1.0f));

    std::vector<uint16_t> a_weight(size_t(HEADS)*H, f32_to_bf16(0.0f));
    std::vector<uint16_t> b_weight(size_t(HEADS)*H, f32_to_bf16(0.0f));

    std::vector<float> A_log(HEADS);
    std::vector<float> dt_bias(HEADS);

    for (int h=0;h<HEADS;++h) {
        A_log[h] = -1.2f + 0.005f*float(h);
        dt_bias[h] = -0.3f + 0.007f*float(h);
    }

    const int q4_gdn_ng = H/G;

    std::vector<uint8_t> q4_gdn(
        size_t(QKR)*q4_gdn_ng*32,
        0);

    std::vector<uint16_t> q4_gdn_s(
        size_t(QKR)*q4_gdn_ng,
        fp16_bits(0.01f));

    const int q5_gdn_ng = H/G;

    std::vector<uint8_t> q5_gdn(
        size_t(VZR)*q5_gdn_ng*32,
        0);

    std::vector<uint8_t> q5_gdn_hi(
        size_t(VZR)*q5_gdn_ng*8,
        0);

    std::vector<uint16_t> q5_gdn_s(
        size_t(VZR)*q5_gdn_ng,
        fp16_bits(0.0005f));

    for (int r=VR;r<VZR;++r) {
        for (int g=0;g<q5_gdn_ng;++g) {
            uint8_t* lo =
                &q5_gdn[(size_t(r)*q5_gdn_ng+g)*32];

            for (int j=0;j<32;++j)
                lo[j] = 0x11;
        }
    }

    std::vector<uint16_t> conv_weight(
        size_t(CONV_C)*4);

    for (int p=0;p<4;++p)
        for (int c=0;c<CONV_C;++c)
            conv_weight[size_t(p)*CONV_C+c] =
                f32_to_bf16(
                    float(int((p*13+c*5+7)%23)-11)
                    * 0.011f);

    constexpr size_t CONV_SLOT =
        size_t(CONV_C)*3;

    std::vector<uint16_t> conv_states(
        CONV_SLOT*SLOTS,
        uint16_t(0x7fc1));

    for (size_t i=0;i<CONV_SLOT;++i)
        conv_states[i] =
            f32_to_bf16(
                float(int((i*7+9)%31)-15)
                * 0.019f);

    const std::vector<uint16_t> conv_initial(
        conv_states.begin(),
        conv_states.begin()+CONV_SLOT);

    constexpr size_t REC_SLOT =
        size_t(D)*D*VH;

    std::vector<float> recurrent_states(
        REC_SLOT*SLOTS,
        1234.5f);

    for (size_t i=0;i<REC_SLOT;++i)
        recurrent_states[i] =
            float(int((i*11+3)%37)-18)
            * 0.0007f;

    const std::vector<float> recurrent_initial(
        recurrent_states.begin(),
        recurrent_states.begin()+REC_SLOT);

    const int out_ng = VR/G;

    std::vector<uint8_t> q5_out(
        size_t(H)*out_ng*32,0);
    std::vector<uint8_t> q5_out_hi(
        size_t(H)*out_ng*8,0);
    std::vector<uint16_t> q5_out_s(
        size_t(H)*out_ng,
        fp16_bits(0.01f));

    const int gate_ng = H/G;

    std::vector<uint8_t> q4_gate(
        size_t(GATE_UP)*gate_ng*32,0);
    std::vector<uint16_t> q4_gate_s(
        size_t(GATE_UP)*gate_ng,
        fp16_bits(0.01f));

    const int down_ng = MLP/G;

    std::vector<uint8_t> q5_down(
        size_t(H)*down_ng*32,0);
    std::vector<uint8_t> q5_down_hi(
        size_t(H)*down_ng*8,0);
    std::vector<uint16_t> q5_down_s(
        size_t(H)*down_ng,
        fp16_bits(0.01f));

#define HMALLOC(ptr, bytes) \
    do { if (hipMalloc(&(ptr),(bytes)) != hipSuccess) return 90; } while (0)

#define HCOPY(dst,src,bytes) \
    do { if (hipMemcpy((dst),(src),(bytes),hipMemcpyHostToDevice) != hipSuccess) return 91; } while (0)

    uint16_t
        *dx=nullptr,
        *dinput_norm=nullptr,
        *dpost_norm=nullptr,
        *dgdn_norm=nullptr,
        *da_weight=nullptr,
        *db_weight=nullptr,
        *dq4_gdn_s=nullptr,
        *dq5_gdn_s=nullptr,
        *dconv_weight=nullptr,
        *dconv_states=nullptr,
        *dq5_out_s=nullptr,
        *dq4_gate_s=nullptr,
        *dq5_down_s=nullptr,
        *dh=nullptr,
        *dq=nullptr,
        *dk=nullptr,
        *dv=nullptr,
        *dz=nullptr,
        *do_recurrent=nullptr,
        *don=nullptr,
        *dh_post=nullptr,
        *dmlp=nullptr;

    float
        *dA_log=nullptr,
        *ddt_bias=nullptr,
        *dg=nullptr,
        *dbeta=nullptr,
        *drecurrent_states=nullptr;

    uint8_t
        *dq4_gdn=nullptr,
        *dq5_gdn=nullptr,
        *dq5_gdn_hi=nullptr,
        *dq5_out=nullptr,
        *dq5_out_hi=nullptr,
        *dq4_gate=nullptr,
        *dq5_down=nullptr,
        *dq5_down_hi=nullptr;

    int32_t
        *dvalid=nullptr,
        *dinitial=nullptr,
        *dsnapshot=nullptr;

    void* dworkspace=nullptr;

    HMALLOC(dx,H*2);
    HMALLOC(dinput_norm,H*2);
    HMALLOC(dpost_norm,H*2);
    HMALLOC(dgdn_norm,D*2);

    HMALLOC(da_weight,a_weight.size()*2);
    HMALLOC(db_weight,b_weight.size()*2);
    HMALLOC(dA_log,A_log.size()*4);
    HMALLOC(ddt_bias,dt_bias.size()*4);

    HMALLOC(dq4_gdn,q4_gdn.size());
    HMALLOC(dq4_gdn_s,q4_gdn_s.size()*2);

    HMALLOC(dq5_gdn,q5_gdn.size());
    HMALLOC(dq5_gdn_hi,q5_gdn_hi.size());
    HMALLOC(dq5_gdn_s,q5_gdn_s.size()*2);

    HMALLOC(dconv_weight,conv_weight.size()*2);
    HMALLOC(dconv_states,conv_states.size()*2);

    HMALLOC(drecurrent_states,recurrent_states.size()*4);

    HMALLOC(dq5_out,q5_out.size());
    HMALLOC(dq5_out_hi,q5_out_hi.size());
    HMALLOC(dq5_out_s,q5_out_s.size()*2);

    HMALLOC(dq4_gate,q4_gate.size());
    HMALLOC(dq4_gate_s,q4_gate_s.size()*2);

    HMALLOC(dq5_down,q5_down.size());
    HMALLOC(dq5_down_hi,q5_down_hi.size());
    HMALLOC(dq5_down_s,q5_down_s.size()*2);

    HMALLOC(dh,H*2);
    HMALLOC(dg,HEADS*4);
    HMALLOC(dbeta,HEADS*4);

    HMALLOC(dq,QH*D*2);
    HMALLOC(dk,QH*D*2);
    HMALLOC(dv,VH*D*2);
    HMALLOC(dz,VH*D*2);

    HMALLOC(do_recurrent,VH*D*2);
    HMALLOC(don,VH*D*2);

    HMALLOC(dh_post,H*2);
    HMALLOC(dmlp,MLP*2);

    HMALLOC(dvalid,4);
    HMALLOC(dinitial,4);
    HMALLOC(dsnapshot,4);

    HMALLOC(dworkspace,1<<20);

    HCOPY(dx,hx.data(),H*2);
    HCOPY(dinput_norm,input_norm.data(),H*2);
    HCOPY(dpost_norm,post_norm.data(),H*2);
    HCOPY(dgdn_norm,gdn_norm.data(),D*2);

    HCOPY(da_weight,a_weight.data(),a_weight.size()*2);
    HCOPY(db_weight,b_weight.data(),b_weight.size()*2);
    HCOPY(dA_log,A_log.data(),A_log.size()*4);
    HCOPY(ddt_bias,dt_bias.data(),dt_bias.size()*4);

    HCOPY(dq4_gdn,q4_gdn.data(),q4_gdn.size());
    HCOPY(dq4_gdn_s,q4_gdn_s.data(),q4_gdn_s.size()*2);

    HCOPY(dq5_gdn,q5_gdn.data(),q5_gdn.size());
    HCOPY(dq5_gdn_hi,q5_gdn_hi.data(),q5_gdn_hi.size());
    HCOPY(dq5_gdn_s,q5_gdn_s.data(),q5_gdn_s.size()*2);

    HCOPY(dconv_weight,conv_weight.data(),conv_weight.size()*2);
    HCOPY(dconv_states,conv_states.data(),conv_states.size()*2);

    HCOPY(
        drecurrent_states,
        recurrent_states.data(),
        recurrent_states.size()*4);

    HCOPY(dq5_out,q5_out.data(),q5_out.size());
    HCOPY(dq5_out_hi,q5_out_hi.data(),q5_out_hi.size());
    HCOPY(dq5_out_s,q5_out_s.data(),q5_out_s.size()*2);

    HCOPY(dq4_gate,q4_gate.data(),q4_gate.size());
    HCOPY(dq4_gate_s,q4_gate_s.data(),q4_gate_s.size()*2);

    HCOPY(dq5_down,q5_down.data(),q5_down.size());
    HCOPY(dq5_down_hi,q5_down_hi.data(),q5_down_hi.size());
    HCOPY(dq5_down_s,q5_down_s.data(),q5_down_s.size()*2);

    int32_t valid=1;
    int32_t initial=0;
    int32_t snapshot=1;

    HCOPY(dvalid,&valid,4);
    HCOPY(dinitial,&initial,4);
    HCOPY(dsnapshot,&snapshot,4);

    WorkspaceArena ws(DeviceSpan{dworkspace,1<<20});

    Tensor x(dx,DType::BF16,{H,1});
    Tensor input_norm_t(dinput_norm,DType::BF16,{H});
    Tensor post_norm_t(dpost_norm,DType::BF16,{H});
    Tensor gdn_norm_t(dgdn_norm,DType::BF16,{D});

    Tensor h(dh,DType::BF16,{H,1});
    Tensor g_t(dg,DType::FP32,{HEADS,1});
    Tensor beta_t(dbeta,DType::FP32,{HEADS,1});

    Tensor A_log_t(dA_log,DType::FP32,{HEADS});
    Tensor dt_bias_t(ddt_bias,DType::FP32,{HEADS});

    Weight aw=bf16_weight(da_weight,HEADS,H);
    Weight bw=bf16_weight(db_weight,HEADS,H);

    Weight gdn_q4=q4_weight(
        dq4_gdn,dq4_gdn_s,QKR,H);

    Weight gdn_q5=q5_weight(
        dq5_gdn,dq5_gdn_hi,dq5_gdn_s,VZR,H);

    Tensor conv_weight_t(
        dconv_weight,DType::BF16,{CONV_C,4});

    Tensor conv_states_t(
        dconv_states,DType::BF16,{CONV_C,3,SLOTS});

    Tensor valid_t(dvalid,DType::I32,{1});
    Tensor initial_t(dinitial,DType::I32,{1});
    Tensor snapshot_t(dsnapshot,DType::I32,{1});

    Tensor q_flat(dq,DType::BF16,{QH*D,1});
    Tensor k_flat(dk,DType::BF16,{QH*D,1});
    Tensor v_flat(dv,DType::BF16,{VH*D,1});
    Tensor z_flat(dz,DType::BF16,{VH*D,1});

    Tensor q=q_flat.view({D,QH,1,1});
    Tensor k=k_flat.view({D,QH,1,1});
    Tensor v=v_flat.view({D,VH,1,1});
    Tensor z=z_flat.view({D,VH,1,1});

    Tensor recurrent_states_t(
        drecurrent_states,
        DType::FP32,
        {D,D,VH,SLOTS});

    Tensor o(
        do_recurrent,
        DType::BF16,
        {D,VH,1,1});

    Tensor on(
        don,
        DType::BF16,
        {D,VH,1,1});

    Weight out_w=q5_weight(
        dq5_out,dq5_out_hi,dq5_out_s,H,VR);

    Tensor h_post(
        dh_post,DType::BF16,{H,1});

    Weight gate_w=q4_weight(
        dq4_gate,dq4_gate_s,GATE_UP,H);

    Tensor mlp(
        dmlp,DType::BF16,{MLP,1});

    Weight down_w=q5_weight(
        dq5_down,dq5_down_hi,dq5_down_s,H,MLP);

    starlight::ops::detail::bf16_gdn_norm_gating_dispatch(
        x,
        input_norm_t,
        eps,
        h,
        aw,
        bw,
        A_log_t,
        dt_bias_t,
        ws,
        g_t,
        beta_t,
        nullptr);

    starlight::ops::detail::q4_q5_gdn_input_conv_snapshot_launch(
        h,
        gdn_q4,
        gdn_q5,
        conv_weight_t,
        conv_states_t,
        valid_t,
        initial_t,
        snapshot_t,
        q_flat,
        k_flat,
        v_flat,
        z_flat,
        nullptr);

    starlight::ops::gated_delta_net_snapshot(
        q,
        k,
        v,
        g_t,
        beta_t,
        scale,
        true,
        recurrent_states_t,
        valid_t,
        initial_t,
        snapshot_t,
        o,
        nullptr);

    starlight::ops::gated_rmsnorm(
        o,
        gdn_norm_t,
        z,
        eps,
        on,
        nullptr);

    Tensor on_flat=on.view({VR,1});

    starlight::ops::detail::q5_linear_add_dispatch(
        on_flat,
        out_w,
        x,
        ws,
        nullptr);

    starlight::ops::rmsnorm(
        x,
        post_norm_t,
        eps,
        true,
        h_post,
        nullptr);

    starlight::ops::detail::q4_linear_swiglu_dispatch(
        h_post,
        gate_w,
        mlp,
        ws,
        nullptr);

    starlight::ops::detail::q5_linear_add_dispatch(
        mlp,
        down_w,
        x,
        ws,
        nullptr);

    hipError_t sync = hipDeviceSynchronize();

    if (sync != hipSuccess) {
        std::cerr
            << "HIP sync failed: "
            << hipGetErrorString(sync)
            << "\n";
        return 2;
    }

    std::vector<uint16_t> got_x(H);
    std::vector<uint16_t> got_conv(conv_states.size());
    std::vector<float> got_rec(recurrent_states.size());
    std::vector<uint16_t> got_on(VH*D);
    std::vector<uint16_t> got_mlp(MLP);
    std::vector<float> got_g(HEADS);
    std::vector<float> got_beta(HEADS);

    hipMemcpy(
        got_x.data(),dx,H*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_conv.data(),
        dconv_states,
        got_conv.size()*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_rec.data(),
        drecurrent_states,
        got_rec.size()*4,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_on.data(),
        don,
        got_on.size()*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_mlp.data(),
        dmlp,
        got_mlp.size()*2,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_g.data(),dg,HEADS*4,
        hipMemcpyDeviceToHost);

    hipMemcpy(
        got_beta.data(),dbeta,HEADS*4,
        hipMemcpyDeviceToHost);

    size_t residual_bad=0;
    size_t conv_initial_bad=0;
    size_t conv_snapshot_bad=0;
    size_t rec_initial_bad=0;
    size_t rec_snapshot_poison=0;
    size_t nonfinite=0;
    size_t on_nonzero=0;
    size_t mlp_nonzero=0;

    for (int i=0;i<H;++i)
        if (got_x[i] != hx_original[i])
            ++residual_bad;

    for (size_t i=0;i<CONV_SLOT;++i)
        if (got_conv[i] != conv_initial[i])
            ++conv_initial_bad;

    for (int c=0;c<CONV_C;++c) {
        const size_t base1=CONV_SLOT;

        uint16_t exp0=conv_initial[CONV_C+c];
        uint16_t exp1=conv_initial[2*CONV_C+c];
        uint16_t exp2=f32_to_bf16(0.0f);

        if (got_conv[base1+c] != exp0)
            ++conv_snapshot_bad;

        if (got_conv[base1+CONV_C+c] != exp1)
            ++conv_snapshot_bad;

        if (got_conv[base1+2*CONV_C+c] != exp2)
            ++conv_snapshot_bad;
    }

    for (size_t i=0;i<REC_SLOT;++i)
        if (got_rec[i] != recurrent_initial[i])
            ++rec_initial_bad;

    for (size_t i=0;i<REC_SLOT;++i) {
        float v=got_rec[REC_SLOT+i];

        if (!std::isfinite(v))
            ++nonfinite;

        if (v == 1234.5f)
            ++rec_snapshot_poison;
    }

    for (float v:got_g)
        if (!std::isfinite(v))
            ++nonfinite;

    for (float v:got_beta)
        if (!std::isfinite(v))
            ++nonfinite;

    for (uint16_t b:got_on)
        if ((b & 0x7fffU) != 0)
            ++on_nonzero;

    for (uint16_t b:got_mlp)
        if ((b & 0x7fffU) != 0)
            ++mlp_nonzero;

    const bool pass =
        residual_bad == 0 &&
        conv_initial_bad == 0 &&
        conv_snapshot_bad == 0 &&
        rec_initial_bad == 0 &&
        rec_snapshot_poison == 0 &&
        nonfinite == 0 &&
        on_nonzero > 0 &&
        mlp_nonzero == 0;

    std::cout
        << (pass ? "PASS" : "FAIL")
        << " GDN Verify layer E2E T=1 batch=1"
        << " residual_bad=" << residual_bad
        << " conv_initial_bad=" << conv_initial_bad
        << " conv_snapshot_bad=" << conv_snapshot_bad
        << " rec_initial_bad=" << rec_initial_bad
        << " rec_poison_left=" << rec_snapshot_poison
        << " nonfinite=" << nonfinite
        << " gated_nonzero=" << on_nonzero
        << " mlp_nonzero=" << mlp_nonzero
        << "\n";

    return pass ? 0 : 1;
}
