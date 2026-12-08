#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
constexpr int kD=256, kG=64, kThreads=256, kIters=4;
struct TS { float X[kD*kG]; float rA[kD],cB[kG],rA2[kD],cB2[kG],best_rA[kD],best_cB[kG]; float best_spread; };
constexpr size_t kSmem=sizeof(TS);
__device__ __forceinline__ void cl_std(float&v){v=fminf(fmaxf(v,1e-4f),1e4f);}
__device__ __forceinline__ float cl_log(float v){return fminf(fmaxf(v,-10.f),10.f);}
__device__ void fwht_c(float*X){for(int l=1;l<kD;l<<=1){for(int i=threadIdx.x;i<kD*kG;i+=kThreads){int r=i/kG,c=i%kG;if((r%(2*l))<l){float u=X[r*kG+c],v=X[(r+l)*kG+c];X[r*kG+c]=u+v;X[(r+l)*kG+c]=u-v;}}__syncthreads();}float n=1.f/sqrtf(kD);for(int i=threadIdx.x;i<kD*kG;i+=kThreads)X[i]*=n;__syncthreads();}
__device__ void sink_it(TS&s){for(int i=threadIdx.x;i<kD;i+=kThreads){float ss=0,re=expf(s.rA[i]);for(int j=0;j<kG;++j){float v=s.X[i*kG+j]*re*expf(s.cB[j]);ss+=v*v;}float sd=sqrtf(ss/kG);cl_std(sd);s.rA2[i]=cl_log(s.rA[i]-logf(sd));}__syncthreads();for(int j=threadIdx.x;j<kG;j+=kThreads){float ss=0,ce=expf(s.cB[j]);for(int i=0;i<kD;++i){float v=s.X[i*kG+j]*expf(s.rA2[i])*ce;ss+=v*v;}float sd=sqrtf(ss/kD);cl_std(sd);s.cB2[j]=cl_log(s.cB[j]-logf(sd));}__syncthreads();for(int i=threadIdx.x;i<kD;i+=kThreads)s.rA[i]=s.rA2[i];for(int j=threadIdx.x;j<kG;j+=kThreads)s.cB[j]=s.cB2[j];__syncthreads();}
__global__ void batch_qk(const __nv_bfloat16* in_all, float* out_sink){ int t=blockIdx.x; extern __shared__ char sh[]; TS&s=*reinterpret_cast<TS*>(sh);
  const __nv_bfloat16* in=in_all+(size_t)t*kD*kG;
  for(int i=threadIdx.x;i<kD*kG;i+=kThreads)s.X[i]=__bfloat162float(in[i]);
  if(threadIdx.x==0)s.best_spread=1e30f;
  for(int i=threadIdx.x;i<kD;i+=kThreads){s.rA[i]=0;s.rA2[i]=0;s.best_rA[i]=0;}
  for(int j=threadIdx.x;j<kG;j+=kThreads){s.cB[j]=0;s.cB2[j]=0;s.best_cB[j]=0;}
  __syncthreads(); fwht_c(s.X);
  for(int it=0;it<kIters;++it)sink_it(s);
  float acc=0;for(int i=threadIdx.x;i<kD*kG;i+=kThreads)acc+=s.X[i];
  if(acc==1234.f)out_sink[0]=acc;
}
int main(){cudaDeviceProp p;cudaGetDeviceProperties(&p,0);int SM=p.multiProcessorCount;
  int nt=2048; size_t inb=(size_t)nt*kD*kG*2; __nv_bfloat16* din; cudaMalloc(&din,inb);
  std::vector<__nv_bfloat16> h(nt*kD*kG);for(auto&x:h)x=__float2bfloat16(0.5f);cudaMemcpy(din,h.data(),inb,cudaMemcpyHostToDevice);
  float* dsink;cudaMalloc(&dsink,4);
  cudaFuncSetAttribute(batch_qk,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmem);
  cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);
  cudaEventRecord(a);
  for(int i=0;i<nt;++i)batch_qk<<<1,kThreads,kSmem>>>(din,dsink);
  cudaEventRecord(b);cudaEventSynchronize(b);float ms1;cudaEventElapsedTime(&ms1,a,b);
  cudaEventRecord(a);
  batch_qk<<<nt,kThreads,kSmem>>>(din,dsink);
  cudaEventRecord(b);cudaEventSynchronize(b);float msN;cudaEventElapsedTime(&msN,a,b);
  printf("SMs=%d  ntiles=%d\n",SM,nt);
  printf("single <<<1>>> x %d tiles: %.3f ms  (%.2f us/tile)\n",nt,ms1,ms1*1000/nt);
  printf("batched <<<%d>>>: %.3f ms  (%.2f us/tile)  -> %0.1f x faster per tile\n",nt,msN,msN*1000/nt,ms1/msN);
  cudaFree(din);cudaFree(dsink);return 0;}
