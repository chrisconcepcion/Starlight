#include "backend/hip/ops/q4_dot4_gemv.h"
#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/q4_f16_cvt.h"
#include "starlight/ops/gdn_input_proj.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/arena.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
namespace starlight::hip_backend::ops {
void q4_dot4_tag_weight(const void*, bool) __attribute__((weak));
void q4_dot4_tag_weight_range(const void*, std::size_t, bool) __attribute__((weak));
}
using namespace starlight::hip_backend::ops;
namespace {
std::uint16_t bf(float f) { unsigned b;std::memcpy(&b,&f,4);return (b+0x7fff+((b>>16)&1))>>16; }
float fp(std::uint16_t h) { unsigned b=unsigned(h)<<16;float f;std::memcpy(&f,&b,4);return f; }
template<class T> struct Dev {
 T* p=nullptr;std::size_t n;
 explicit Dev(std::size_t count):n(count){STARLIGHT_GPU_CHECK(hipMalloc(&p,n*sizeof(T)));}
 ~Dev(){if(p)hipFree(p);}
 void put(const std::vector<T>& v){STARLIGHT_GPU_CHECK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
 std::vector<T> get(){std::vector<T> v(n);STARLIGHT_GPU_CHECK(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
};
int bad=0;
void check(bool ok,const char* label,int count=0){std::printf("%s %s count=%d\n",ok?"PASS":"FAIL",label,count);if(!ok)++bad;}
void integer(hipStream_t st){
 constexpr int n=32,k=128,g=k/64;
 std::mt19937 rng(20261113);
 std::vector<std::uint8_t> w(n*k/2);for(auto& a:w)a=rng();
 std::vector<std::uint16_t> s(n*g,0x3c00);
 Dev<std::uint8_t> dw(w.size());dw.put(w);Dev<std::uint16_t> ds(s.size());ds.put(s);
 for(int t:{1,2,3,4,7,8,9,15,16}){
  std::vector<std::uint16_t> x(t*k);std::vector<int> qi(t*k);
  for(int i=0;i<t*k;++i){qi[i]=int(rng()%255)-127;x[i]=bf(float(qi[i]));}
  for(int j=0;j<t*g;++j){qi[j*64]=127;x[j*64]=bf(127.f);}
  Dev<std::uint16_t> dx(x.size());dx.put(x);Dev<std::uint16_t> dy(t*n);
  q4_dot4_gemv_batch_h(dw.p,ds.p,dx.p,dy.p,n,k,t,st,0);
  STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));auto y=dy.get();int diffs=0;
  for(int col=0;col<t;++col)for(int r=0;r<n;++r){
   int sum=0;for(int j=0;j<k;++j){int q=(w[r*k/2+j/2]>>(4*(j&1)))&15;q=q<8?q:q-16;sum+=q*qi[col*k+j];}
   if(y[col*n+r]!=bf(float(sum)))++diffs;
  }
  char text[80];std::snprintf(text,sizeof(text),"integer-dot4 T=%d vs exact scalar signed codes",t);check(diffs==0,text,diffs);
 }
}
void rotated(hipStream_t st,bool transformed=true){
 constexpr int k=128,t=2;std::vector<std::uint16_t> x(t*k,bf(1.f));
 Dev<std::uint16_t> dx(x.size());dx.put(x);
 float h=128.f*(1.f/11.3137085f);std::uint16_t expected=transformed?bf(fp(bf(h))):bf(128.f);
 for(int kind=0;kind<3;++kind){
  int n=kind==0?14336:kind==1?16384:32;
  Dev<std::uint8_t> w(n*k/2);w.put(std::vector<std::uint8_t>(w.n,0x11));
  Dev<std::uint16_t> scales(n*(k/64));scales.put(std::vector<std::uint16_t>(scales.n,0x3c00));
  if(q4_dot4_tag_weight)q4_dot4_tag_weight(w.p,transformed);
  std::vector<Dev<std::uint16_t>*> outputs;
  if(kind==0){outputs={new Dev<std::uint16_t>(t*6144),new Dev<std::uint16_t>(t*1024),new Dev<std::uint16_t>(t*6144),new Dev<std::uint16_t>(t*1024)};
   q4g64_gemv_batch_attn_split(w.p,scales.p,dx.p,outputs[0]->p,outputs[1]->p,outputs[2]->p,outputs[3]->p,k,t,st);
  }else if(kind==1){outputs={new Dev<std::uint16_t>(t*10240),new Dev<std::uint16_t>(t*6144)};
   q4g64_gemv_batch_gdn_split(w.p,scales.p,dx.p,outputs[0]->p,outputs[1]->p,k,t,st);
  }else{outputs={new Dev<std::uint16_t>(t*n)};outputs[0]->put(std::vector<std::uint16_t>(t*n,0));
   q4g64_gemv_batch_residual_add(w.p,scales.p,dx.p,outputs[0]->p,n,k,t,st);
  }
  STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));int diffs=0;
  for(auto* d:outputs){for(auto v:d->get())if(v!=expected)++diffs;delete d;}
  check(diffs==0,kind==0?"rotate-only attention scatter":kind==1?"rotate-only GDN scatter":"rotate-only residual",diffs);
 }
}
void residual(hipStream_t st){
 constexpr int n=32,k=128,t=2,pad=128;
 Dev<std::uint8_t> w(n*k/2);w.put(std::vector<std::uint8_t>(w.n,0x11));
 if(q4_dot4_tag_weight)q4_dot4_tag_weight(w.p,true);
 Dev<std::uint16_t> sc(n*2);sc.put(std::vector<std::uint16_t>(sc.n,0x3c00));
 Dev<std::uint16_t> x(t*k);x.put(std::vector<std::uint16_t>(x.n,bf(1.f)));
 Dev<std::uint16_t> y(t*n+pad);std::vector<std::uint16_t> initial(y.n,bf(.5f));y.put(initial);
 auto* scratch=q4_dot4_dense_scratch((t*n+pad)*sizeof(std::uint16_t),st);
 std::vector<std::uint16_t> ones(t*n+pad,bf(1.f));STARLIGHT_GPU_CHECK(hipMemcpy(scratch,ones.data(),ones.size()*2,hipMemcpyHostToDevice));
 q4g64_gemv_batch_residual_add(w.p,sc.p,x.p,y.p,n,k,t,st);
 STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));auto got=y.get();int changed=0;
 for(int i=t*n;i<t*n+pad;++i)if(got[i]!=initial[i])++changed;
 check(changed==0,"residual scatter preserves ALL trailing elements",changed);
}
void membership(hipStream_t st){
 for(const char* mode:{"1","2"}){
  setenv("STARLIGHT_HIP_Q4_DOT4",mode,1);
  rotated(st,false);
  constexpr int n=32,k=128,t=2;
  Dev<std::uint8_t> w(n*k/2);w.put(std::vector<std::uint8_t>(w.n,0x11));
  Dev<std::uint16_t> sc(n*2);sc.put(std::vector<std::uint16_t>(sc.n,0x3c00));
  Dev<std::uint16_t> x(t*k);x.put(std::vector<std::uint16_t>(x.n,bf(1.f)));
  Dev<std::uint16_t> y(t*n);
  if(q4_dot4_tag_weight){q4_dot4_tag_weight(w.p,true);q4_dot4_tag_weight(w.p,false);}
  q4g64_gemv_batch(w.p,sc.p,x.p,y.p,n,k,t,st);
  STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));int diffs=0;
  for(auto v:y.get())if(v!=bf(128.f))++diffs;
  check(diffs==0,"unrotated sidecar / MTP weights stay on incumbent, even after address reuse",diffs);
 }
}
void views(hipStream_t st){
 setenv("STARLIGHT_HIP_Q4_DOT4","2",1);
 constexpr int n=64,k=128,t=2,skip=32;
 Dev<std::uint8_t> w(n*k/2);w.put(std::vector<std::uint8_t>(w.n,0x11));
 Dev<std::uint16_t> sc(n*2);sc.put(std::vector<std::uint16_t>(sc.n,0x3c00));
 Dev<std::uint16_t> x(t*k);x.put(std::vector<std::uint16_t>(x.n,bf(1.f)));
 Dev<std::uint16_t> y(t*(n-skip));
 if(q4_dot4_tag_weight_range)q4_dot4_tag_weight_range(w.p,w.n,true);
 else if(q4_dot4_tag_weight)q4_dot4_tag_weight(w.p,true);
 check(q4_dot4_mode(w.p)==2,"root is a registered rotated matrix");
 const auto* view=w.p+skip*k/2;
 q4g64_gemv_batch(view,sc.p+skip*2,x.p,y.p,n-skip,k,t,st);
 STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));int diffs=0;
 const auto expected=bf(fp(bf(128.f/11.3137085f)));
 for(auto v:y.get())if(v!=expected)++diffs;
 check(diffs==0,"raw pointer row slices inherit the parent matrix transform",diffs);
 check(q4_dot4_mode(w.p+w.n)==0,"one-past-end never inherits transform membership");
 if(q4_dot4_tag_weight_range)q4_dot4_tag_weight_range(view,w.n-skip*k/2,false);
 else if(q4_dot4_tag_weight)q4_dot4_tag_weight(view,false);
 check(q4_dot4_mode(view)==0&&q4_dot4_mode(w.p)==2,"clearing a reused subrange preserves the other live rows");
}
void scratch(hipStream_t st){
 constexpr int bytes=8192;
 auto* rotated=q4_dot4_dense_scratch(bytes,st);auto* converted=q4_f16_scratch(bytes,st);
 check(rotated!=converted,"rotation and f16 conversion scratch cannot alias");
 std::vector<std::uint16_t> pattern(bytes/2,bf(3.f));STARLIGHT_GPU_CHECK(hipMemcpy(rotated,pattern.data(),bytes,hipMemcpyHostToDevice));
 STARLIGHT_GPU_CHECK(hipMemsetAsync(converted,0,bytes,st));STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
 std::vector<std::uint16_t> got(bytes/2);STARLIGHT_GPU_CHECK(hipMemcpy(got.data(),rotated,bytes,hipMemcpyDeviceToHost));
 check(got==pattern,"f16 conversion cannot destroy live rotated activation");
}
void swiglu(hipStream_t st){
 using namespace starlight;
 constexpr int K=5120,OUT=17408,N=34816;
 std::mt19937 rng(20261114);
 std::vector<std::uint8_t> codes(static_cast<std::size_t>(N)*K/2);for(auto&a:codes)a=static_cast<std::uint8_t>(rng());
 std::vector<std::uint16_t> scales(static_cast<std::size_t>(N)*(K/64),0x3c00);
 Dev<std::uint8_t> dc(codes.size());dc.put(codes);
 Dev<std::uint16_t> ds(scales.size());ds.put(scales);
 std::vector<std::uint16_t> x(K);for(int i=0;i<K;++i)x[i]=bf(0.5f*std::sin(i*0.013f)+0.1f);
 Dev<std::uint16_t> dx(x.size());dx.put(x);
 Weight w{};w.qtype=QType::Q4G64_F16S;w.layout=QuantLayout::RowSplit;w.n=N;w.k=K;
 w.group=64;w.group_size=64;w.ndim=2;w.shape[0]=N;w.shape[1]=K;w.padded_shape[0]=N;w.padded_shape[1]=K;
 w.qdata=dc.p;w.scales=ds.p;w.scale_dtype=DType::FP16;w.scale_ne[0]=K/64;w.scale_ne[1]=N;
 Tensor xt(dx.p,DType::BF16,{K,1});
 DeviceArena ws(256);
 auto run=[&](Tensor& out){ops::detail::q4_linear_swiglu_dispatch(xt,w,out,ws,st);STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));};
 if(q4_dot4_tag_weight)q4_dot4_tag_weight(dc.p,false);
 Dev<std::uint16_t> drot(K);
 hadamard_rotate_bf16_engine(dx.p,drot.p,K,1,st);STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
 Tensor xrot(drot.p,DType::BF16,{K,1});
 Dev<std::uint16_t> db(OUT);Tensor bout(db.p,DType::BF16,{OUT,1});
 {Tensor save=xt;xt=xrot;run(bout);xt=save;}
 if(q4_dot4_tag_weight)q4_dot4_tag_weight(dc.p,true);
 Dev<std::uint16_t> da(OUT);Tensor aout(da.p,DType::BF16,{OUT,1});run(aout);
 if(q4_dot4_tag_weight)q4_dot4_tag_weight(dc.p,false);
 Dev<std::uint16_t> dca(OUT);Tensor cout(dca.p,DType::BF16,{OUT,1});run(cout);
 auto a=da.get();auto b=db.get();auto c=dca.get();
 int diffAB=0,diffCB=0;for(int i=0;i<OUT;++i){if(a[i]!=b[i])++diffAB;if(c[i]!=b[i])++diffCB;}
 check(diffAB==0,"T=1 SwiGLU direct path rotates x for a baked rotated gate_up (bit-exact vs pre-rotated reference)",diffAB);
 check(diffCB>0,"falsifier: unrotated SwiGLU activation differs from the rotated reference (comparator sees the transform)",diffCB);
 if(q4_dot4_tag_weight)q4_dot4_tag_weight(dc.p,false);
}
#ifdef STARLIGHT_CELL_HAS_WRAPPER
void wrapper(hipStream_t st){
 using namespace starlight;
 constexpr int K=5120,QKV=10240,Z=6144,N=QKV+Z;
 std::mt19937 rng(20261115);
 std::vector<std::uint8_t> codes(static_cast<std::size_t>(N)*K/2);for(auto&a:codes)a=static_cast<std::uint8_t>(rng());
 std::vector<std::uint16_t> scales(static_cast<std::size_t>(N)*(K/64),0x3c00);
 Dev<std::uint8_t> dc(codes.size());dc.put(codes);
 Dev<std::uint16_t> ds(scales.size());ds.put(scales);
 Weight w{};w.qtype=QType::Q4G64_F16S;w.layout=QuantLayout::RowSplit;w.n=N;w.k=K;
 w.group=64;w.group_size=64;w.ndim=2;w.shape[0]=N;w.shape[1]=K;w.padded_shape[0]=N;w.padded_shape[1]=K;
 w.qdata=dc.p;w.scales=ds.p;w.scale_dtype=DType::FP16;w.scale_ne[0]=K/64;w.scale_ne[1]=N;
 if(q4_dot4_tag_weight)q4_dot4_tag_weight(dc.p,false);
 setenv("STARLIGHT_HIP_Q4_DOT4","0",1);
 for(int t:{1,2,16,17}){
  std::vector<std::uint16_t> x(static_cast<std::size_t>(t)*K);
  std::vector<float> act(static_cast<std::size_t>(t)*K);
  for(int i=0;i<t*K;++i){x[i]=bf(0.5f*std::sin(i*0.013f)+0.1f);act[i]=fp(x[i]);}
  Dev<std::uint16_t> dx(x.size());dx.put(x);
  Tensor xt(dx.p,DType::BF16,{K,t});
  Dev<std::uint16_t> dqkv(static_cast<std::size_t>(t)*QKV),dz(static_cast<std::size_t>(t)*Z);
  Tensor qkv(dqkv.p,DType::BF16,{QKV,t}),z(dz.p,DType::BF16,{Z,t});
  DeviceArena ws(64<<20);
  ops::gdn_input_proj(xt,w,qkv,z,LinearPolicy::A16Only,ws,st);
  STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
  auto qv=dqkv.get(),zv=dz.get();
  auto oracle=[&](int row,int col){const std::uint8_t* wr=codes.data()+static_cast<std::size_t>(row)*K/2;float s=0.f;for(int j=0;j<K;++j){int q=(wr[j/2]>>(4*(j&1)))&15;q=q<8?q:q-16;s+=float(q)*act[static_cast<std::size_t>(col)*K+j];}return s;};
  auto ok=[](float got,float exp){return std::fabs(got-exp)<=0.01f*std::fabs(exp)+1.0f;};
  int diffq=0,diffz=0;
  for(int col=0;col<t;++col){
   for(int r=0;r<QKV;++r)if(!ok(fp(qv[static_cast<std::size_t>(col)*QKV+r]),oracle(r,col)))++diffq;
   for(int r=0;r<Z;++r)if(!ok(fp(zv[static_cast<std::size_t>(col)*Z+r]),oracle(QKV+r,col)))++diffz;
  }
  char lab[96];
  std::snprintf(lab,sizeof(lab),"wrapper Q4G64 qkv vs oracle T=%d",t);check(diffq==0,lab,diffq);
  std::snprintf(lab,sizeof(lab),"wrapper Q4G64 z vs oracle (catches :337 offset) T=%d",t);check(diffz==0,lab,diffz);
 }
}
#endif
}
int main(int argc,char** argv){
 std::string c=argc>1?argv[1]:"integer";
 setenv("STARLIGHT_HIP_Q4_DOT4",(c=="rotated"||c=="swiglu")?"2":"1",1);
 unsetenv("DOT4_MODE2_IDENT");unsetenv("DOT4_NO_BATCH");unsetenv("DOT4_NO_ATTN");unsetenv("DOT4_NO_GDN");unsetenv("DOT4_NO_RES");
 hipStream_t st;STARLIGHT_GPU_CHECK(hipStreamCreate(&st));
 if(c=="integer")integer(st);else if(c=="rotated")rotated(st);else if(c=="residual")residual(st);else if(c=="scratch")scratch(st);else if(c=="membership")membership(st);else if(c=="views")views(st);else if(c=="swiglu")swiglu(st);else if(c=="wrapper"){
#ifdef STARLIGHT_CELL_HAS_WRAPPER
  wrapper(st);
#else
  std::printf("HADAMARD-CELL wrapper SKIP (build with STARLIGHT_CELL_HAS_WRAPPER + full wrapper libs; see FIX_RECEIPT X-063 f4)\n");return 77;
#endif
 }else return 77;
 STARLIGHT_GPU_CHECK(hipStreamDestroy(st));std::printf("HADAMARD-CELL %s %s failures=%d\n",c.c_str(),bad?"FAIL":"PASS",bad);return bad?1:0;
}
