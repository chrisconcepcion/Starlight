#include "ops/common/iq_verify_scope.h"
#include "ops/linear/iq/iq_format.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace starlight;
using namespace starlight::ops::detail;
#define CK(x) do { auto e=(x); if(e!=cudaSuccess) { std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e)); std::exit(2); } } while(0)

int main(int argc, char** argv) {
    bool scoped = true;
    int device = 0;
    for (int i=1; i<argc; ++i) {
        const std::string a=argv[i];
        if(a=="--unscoped") scoped=false;
        else if(a.rfind("--device=",0)==0) device=std::atoi(a.c_str()+9);
        else return 2;
    }
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess || device>=count) return 77;
    CK(cudaSetDevice(device));
    constexpr int n=8192, k=5120, block_bytes=110, max_t=24;
    std::uint64_t rng=0x963a72;
    const auto next=[&]() { rng=rng*6364136223846793005ULL+1442695040888963407ULL; return rng; };
    std::vector<std::uint8_t> weights(std::size_t(n)*(k/256)*block_bytes);
    for(auto& b:weights) b=next()>>56;
    for(std::size_t i=0; i<weights.size(); i+=block_bytes) {
        const std::uint16_t d=0x2000+((next()>>40)&255);
        std::memcpy(weights.data()+i,&d,2);
    }
    std::vector<std::uint16_t> input(std::size_t(max_t)*k);
    for(auto& v:input) {
        const float x=float((next()>>40)&0xffffff)/16777216.0f*8.0f-4.0f;
        std::uint32_t b; std::memcpy(&b,&x,4); b+=0x7fff+((b>>16)&1); v=b>>16;
    }
    void *wd=nullptr,*xd=nullptr,*yd=nullptr;
    CK(cudaMalloc(&wd,weights.size())); CK(cudaMalloc(&xd,input.size()*2)); CK(cudaMalloc(&yd,std::size_t(max_t)*n*2));
    CK(cudaMemcpy(wd,weights.data(),weights.size(),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xd,input.data(),input.size()*2,cudaMemcpyHostToDevice));
    Weight w{}; w.payload=wd; w.qdata=wd; w.payload_bytes=weights.size();
    w.qtype=QType::IQ3_S; w.layout=QuantLayout::GgmlBlocks; w.group_size=256; w.group=256; w.n=n; w.k=k; w.ndim=2;
    w.shape[0]=w.padded_shape[0]=n; w.shape[1]=w.padded_shape[1]=k;
    iq_prewarm();
    std::vector<std::uint16_t> ref;
    int bad=0;
    for(int t:{5,10,15,16,18,21,24}) {
        CK(cudaMemset(yd,0xa5,std::size_t(max_t)*n*2));
        Tensor x(xd,DType::BF16,{k,t}), y(yd,DType::BF16,{n,t});
        if(scoped) { starlight::ops::IqVerifyCanonicalKScope verify; iq_linear_dispatch(x,w,y,nullptr); }
        else iq_linear_dispatch(x,w,y,nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<std::uint16_t> got(std::size_t(5)*n);
        CK(cudaMemcpy(got.data(),yd,got.size()*2,cudaMemcpyDeviceToHost));
        if(ref.empty()) ref=got;
        std::size_t diff=0,nonzero=0,written=0;
        std::uint64_t hash=1469598103934665603ULL;
        for(std::size_t i=0;i<got.size();++i) {
            if((got[i]&0x7f80)==0x7f80) return 2;
            diff+=got[i]!=ref[i]; nonzero+=(got[i]&0x7fff)!=0; written+=got[i]!=0xa5a5;
            hash^=got[i]; hash*=1099511628211ULL;
        }
        if(!nonzero || !written) return 2;
        std::printf("%s verify=%d device=%d width=%d compared=%zu mismatch=%zu hash=%016llx\n",
                    diff?"RED":"GREEN",scoped,device,t,got.size(),diff,static_cast<unsigned long long>(hash));
        bad+=diff!=0;
    }
    CK(cudaFree(yd)); CK(cudaFree(xd)); CK(cudaFree(wd));
    return bad?1:0;
}
