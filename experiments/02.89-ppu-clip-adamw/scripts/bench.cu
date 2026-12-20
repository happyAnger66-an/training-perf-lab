#include "../../02.77-ppu-clip-inplace/scripts/bench.cu"

__global__ void bias_step(float *step,float *coeff) {
    float t=*step+1.f;
    *step=t;
    coeff[0]=.001f/(1.f-powf(.9f,t));
    coeff[1]=sqrtf(1.f-powf(.999f,t));
}

template<bool Fuse>
__global__ void adam_step(float4 *w,float4 *m,float4 *v,float4 *d,
                          const float *scale,const float *coeff,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=w[i],b=m[i],c=v[i],g=d[i];
    float s=Fuse ? *scale : 1.f;
    float lr=coeff[0],corr=coeff[1];
    float ww[4]={a.x,a.y,a.z,a.w};
    float mm[4]={b.x,b.y,b.z,b.w};
    float vv[4]={c.x,c.y,c.z,c.w};
    float gg[4]={g.x,g.y,g.z,g.w};
    #pragma unroll
    for (int j=0;j<4;j++) {
        gg[j]*=s;
        mm[j]+=.1f*(gg[j]-mm[j]);
        vv[j]=.999f*vv[j]+.001f*gg[j]*gg[j];
        ww[j]=(1.f-.001f*.01f)*ww[j]-lr*mm[j]/(sqrtf(vv[j])/corr+1.e-8f);
    }
    w[i]=make_float4(ww[0],ww[1],ww[2],ww[3]);
    m[i]=make_float4(mm[0],mm[1],mm[2],mm[3]);
    v[i]=make_float4(vv[0],vv[1],vv[2],vv[3]);
    if constexpr (Fuse) d[i]=make_float4(gg[0],gg[1],gg[2],gg[3]);
}

extern "C" void adam(int fuse,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                     float4 *w,float4 *m,float4 *v,float *step,float *coeff) {
    if (uintptr_t(w)%16 || uintptr_t(m)%16 || uintptr_t(v)%16) exit(3);
    if (fuse) variant(0,0,count,d,lo,work,norm,scale);
    else inplace(0,0,count,d,lo,work,norm,scale);
    bias_step<<<1,1>>>(step,coeff);
    int n=count/4,blocks=(n+255)/256;
    auto g=reinterpret_cast<float4*>(d);
    if (fuse) adam_step<true><<<blocks,256>>>(w,m,v,g,scale,coeff,n);
    else adam_step<false><<<blocks,256>>>(w,m,v,g,scale,coeff,n);
    CUDA(cudaGetLastError());
}
