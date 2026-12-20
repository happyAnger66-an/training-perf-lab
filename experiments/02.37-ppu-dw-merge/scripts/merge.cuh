#pragma once
#include "../../02.34-ppu-cast/scripts/cast.cuh"

enum MergePath { MERGE_DIRECT, MERGE_SPLIT, MERGE_FUSED };
constexpr const char *merge_names[]={"direct","split","fused"};

__global__ void add_cast(const float4 *partial,const float4 *delta,BFGroup<4> *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=partial[i], b=delta[i];
    BFGroup<4> v;
    v.data[0]=__float2bfloat16(a.x+b.x);
    v.data[1]=__float2bfloat16(a.y+b.y);
    v.data[2]=__float2bfloat16(a.z+b.z);
    v.data[3]=__float2bfloat16(a.w+b.w);
    out[i]=v;
}

// All paths return only lo. The lifetime of the FP32 partial ends here.
void compute(cublasHandle_t handle,int path,int t,int h,int o,
             const BF *g,const BF *x,float *hi,float *delta,BF *lo) {
    const int n=h*o;
    if (n%8 || reinterpret_cast<uintptr_t>(hi)%16 || reinterpret_cast<uintptr_t>(lo)%16 ||
        reinterpret_cast<uintptr_t>(delta)%16 || path<MERGE_DIRECT || path>MERGE_FUSED) exit(3);
    for (int i=0;i<4;++i) {
        bool separate=i==3 && path!=MERGE_DIRECT;
        weight_grad(handle,g+i*t*o,x+i*t*h,separate?delta:hi,t,h,o,i && !separate?1.f:0.f);
    }
    const int blocks=(n/4+255)/256;
    auto a=reinterpret_cast<float4*>(hi),b=reinterpret_cast<float4*>(delta);
    if (path==MERGE_FUSED)
        add_cast<<<blocks,256>>>(a,b,reinterpret_cast<BFGroup<4>*>(lo),n/4);
    else {
        if (path==MERGE_SPLIT) sum4<<<blocks,256>>>(a,b,n/4);
        convert(4,hi,lo,n);
    }
}
