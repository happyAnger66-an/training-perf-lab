#include "../../02.69-ppu-dw-clip-precision/scripts/bench.cu"

template<bool Copy>
__global__ void apply_inplace(float4 *d,BFGroup<4> *lo,const float *scale,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=d[i];
    float s=*scale;
    float4 b=make_float4(a.x*s,a.y*s,a.z*s,a.w*s);
    d[i]=b;
    if (Copy) {
        BFGroup<4> out;
        out.data[0]=__float2bfloat16(b.x);
        out.data[1]=__float2bfloat16(b.y);
        out.data[2]=__float2bfloat16(b.z);
        out.data[3]=__float2bfloat16(b.w);
        lo[i]=out;
    }
}

extern "C" void inplace(int tail,int copy,int count,float *d,BF *lo,double *work,float *norm,float *scale) {
    variant(tail,0,count,d,lo,work,norm,scale);
    auto x=reinterpret_cast<float4*>(d);
    auto y=reinterpret_cast<BFGroup<4>*>(lo);
    int n=count/4,blocks=(n+255)/256;
    if (copy) apply_inplace<true><<<blocks,256>>>(x,y,scale,n);
    else apply_inplace<false><<<blocks,256>>>(x,y,scale,n);
    CUDA(cudaGetLastError());
}
