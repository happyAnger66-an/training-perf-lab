#include "../../02.89-ppu-clip-adamw/scripts/bench.cu"

// Same per-element math as 02.89. Retain dW, and also publish updated BF16 weights.
__global__ void publish_weights(float4 *w,float4 *m,float4 *v,float4 *d,
                          const float *scale,const float *coeff,int n,BFGroup<4> *low) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=w[i],b=m[i],c=v[i],g=d[i];
    float s=*scale;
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
    BFGroup<4> copy;
    #pragma unroll
    for (int j=0;j<4;j++) copy.data[j]=__float2bfloat16(ww[j]);
    low[i]=copy;
    d[i]=make_float4(gg[0],gg[1],gg[2],gg[3]);
}

extern "C" void publish(int count,float *d,BF *lo,double *work,float *norm,float *scale,
                        float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low) {
    if (uintptr_t(w)%16 || uintptr_t(m)%16 || uintptr_t(v)%16 || uintptr_t(low)%8) exit(3);
    variant(0,0,count,d,lo,work,norm,scale);
    bias_step<<<1,1>>>(step,coeff);
    int n=count/4;
    publish_weights<<<(n+255)/256,256>>>(w,m,v,reinterpret_cast<float4*>(d),scale,coeff,n,low);
    CUDA(cudaGetLastError());
}
