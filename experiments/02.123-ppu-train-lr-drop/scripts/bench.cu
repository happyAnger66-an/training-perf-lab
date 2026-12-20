#include "../../02.109-ppu-train-lt/scripts/bench.cu"

__global__ void scheduled_weights(float4 *w,float4 *m,float4 *v,float4 *d,
                          const float *scale,const float *coeff,int n,BFGroup<4> *low,const float *step) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=w[i],b=m[i],c=v[i],g=d[i];
    float s=*scale;
    const bool late=*step>256.f;
    float lr=late?coeff[0]*.1f:coeff[0],corr=coeff[1];
    float wd=late?.000001f:.00001f;
    float ww[4]={a.x,a.y,a.z,a.w};
    float mm[4]={b.x,b.y,b.z,b.w};
    float vv[4]={c.x,c.y,c.z,c.w};
    float gg[4]={g.x,g.y,g.z,g.w};
    #pragma unroll
    for (int j=0;j<4;j++) {
        gg[j]*=s;
        mm[j]+=.1f*(gg[j]-mm[j]);
        vv[j]=.999f*vv[j]+.001f*gg[j]*gg[j];
        float update=lr*mm[j]/(sqrtf(vv[j])/corr+1.e-8f);
        ww[j]-=fmaf(wd,ww[j],update);
    }
    w[i]=make_float4(ww[0],ww[1],ww[2],ww[3]);
    m[i]=make_float4(mm[0],mm[1],mm[2],mm[3]);
    v[i]=make_float4(vv[0],vv[1],vv[2],vv[3]);
    BFGroup<4> copy;
    #pragma unroll
    for (int j=0;j<4;j++) copy.data[j]=__float2bfloat16(ww[j]);
    low[i]=copy;
    d[i]=make_float4(gg[0],gg[1],gg[2],gg[3]);
}

extern "C" void drop_at(cudaStream_t stream,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                          float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                          const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(w)%16 || uintptr_t(m)%16 ||
        uintptr_t(v)%16 || uintptr_t(low)%8 || uintptr_t(table)%8) exit(3);
    int n=count/4,blocks=(n+255)/256;
    auto g=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    partial_norm<true,false><<<blocks,256,0,stream>>>(g,reinterpret_cast<BFGroup<4>*>(lo),tmp,n);
    finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,blocks,step,coeff,table);
    scheduled_weights<<<blocks,256,0,stream>>>(w,m,v,g,scale,coeff,n,low,step);
    CUDA(cudaGetLastError());
}
