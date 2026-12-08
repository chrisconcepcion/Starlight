#include <cmath>
#include <cstdio>
#include <random>
#include <vector>


struct Tile {
    std::vector<float> X;
    std::vector<float> r, c, best_r, best_c;
    float best_spread = 1e30f;
};

void quant_and_dequant(std::vector<float>& out, const std::vector<float>& in,
                       int D, int G, int max_iters) {
    Tile t;
    t.X = in; t.r.assign(D,0.f); t.c.assign(G,0.f); t.best_r=std::vector<float>(D,0.f); t.best_c=std::vector<float>(G,0.f);
    const float csmn=1e-4f,csmx=1e4f,clmn=-10.f,clmx=10.f;
    for (int iter=0; iter<max_iters; ++iter) {
        for (int i=0;i<D;++i){ float ss=0; const float re=std::exp(t.r[i]);
            for(int j=0;j<G;++j){float v=t.X[i*G+j]*re*std::exp(t.c[j]); ss+=v*v;}
            float sd=std::sqrt(ss/G); sd=std::fmin(std::fmax(sd,csmn),csmx);
            t.r[i]=std::fmin(std::fmax(t.r[i]-std::log(sd),clmn),clmx); }
        for (int j=0;j<G;++j){ float ss=0; const float ce=std::exp(t.c[j]);
            for(int i=0;i<D;++i){float v=t.X[i*G+j]*std::exp(t.r[i])*ce; ss+=v*v;}
            float sd=std::sqrt(ss/D); sd=std::fmin(std::fmax(sd,csmn),csmx);
            t.c[j]=std::fmin(std::fmax(t.c[j]-std::log(sd),clmn),clmx); }
        float mn=1e30f,mx=0.f;
        for (int i=0;i<D;++i){ float ss=0; const float re=std::exp(t.r[i]);
            for(int j=0;j<G;++j){float v=t.X[i*G+j]*re*std::exp(t.c[j]); ss+=v*v;} float sd=std::sqrt(ss/G); mn=std::fmin(mn,sd); mx=std::fmax(mx,sd);}
        for (int j=0;j<G;++j){ float ss=0; const float ce=std::exp(t.c[j]);
            for(int i=0;i<D;++i){float v=t.X[i*G+j]*std::exp(t.r[i])*ce; ss+=v*v;} float sd=std::sqrt(ss/D); mn=std::fmin(mn,sd); mx=std::fmax(mx,sd);}
        float sp=(mn>1e-8f)?(mx/mn):1e8f;
        if (sp<t.best_spread){ t.best_spread=sp; t.best_r=t.r; t.best_c=t.c; }
    }
    const int kMax=(1<<4)-1;
    std::vector<int> q(D*G); std::vector<float> s_col(D),zp(D),s_row(G);
    for (int i=0;i<D;++i){ float lo=1e30f,hi=-1e30f; const float rb=std::exp(t.best_r[i]);
        for(int j=0;j<G;++j){float b=t.X[i*G+j]*rb*std::exp(t.best_c[j]); lo=std::fmin(lo,b); hi=std::fmax(hi,b);}
        float sc=(hi>lo)?((hi-lo)/kMax):1e-6f; float z=lo; s_col[i]=sc; zp[i]=z; }
    for (int i=0;i<D;++i){ const float rb=std::exp(t.best_r[i]);
        for(int j=0;j<G;++j){float b=t.X[i*G+j]*rb*std::exp(t.best_c[j]);
            float qf=std::round((b-zp[i])/s_col[i]); q[i*G+j]=(int)std::fmin(std::fmax(qf,0.f),(float)kMax);} }
    for (int j=0;j<G;++j) s_row[j]=std::exp(-t.best_c[j]);
    for (int i=0;i<D;++i) for(int j=0;j<G;++j) out[i*G+j]=(q[i*G+j]*s_col[i]+zp[i])*s_row[j];
}

int main() {
    const int D=256, G=64;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    std::vector<float> in(D*G);
    for (int i=0;i<D*G;++i) in[i]=dist(rng);
    std::printf("kvarn_sinkhorn_convergence: D=%d G=%d, comparing quantize+dequant vs input\n",D,G);
    std::vector<float> ref(D*G); quant_and_dequant(ref, in, D, G, 16);
    double ref_l2=0; for(int i=0;i<D*G;++i) ref_l2+=(in[i]-ref[i])*(in[i]-ref[i]); ref_l2=std::sqrt(ref_l2);
    double inorm=0; for(int i=0;i<D*G;++i) inorm+=in[i]*in[i]; inorm=std::sqrt(inorm);
    std::printf("16-iter reconstruction rel-l2 = %.6g\n", ref_l2/inorm);
    for (int it : {16,12,8,6,4,2,1}) {
        std::vector<float> o(D*G); quant_and_dequant(o, in, D, G, it);
        double d=0; for(int i=0;i<D*G;++i) d+=(in[i]-o[i])*(in[i]-o[i]); d=std::sqrt(d);
        double dvs=0; for(int i=0;i<D*G;++i) dvs+=(o[i]-ref[i])*(o[i]-ref[i]); dvs=std::sqrt(dvs);
        std::printf("iters=%2d:  vs-orig rel-l2=%.6g   vs-16iter rel-l2=%.6g\n", it, d/inorm, dvs/inorm);
    }
    return 0;
}
