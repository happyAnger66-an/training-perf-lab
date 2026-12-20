#pragma once
#include "../../02.34-ppu-cast/scripts/cast.cuh"

// The first 5-P microbatches share an accumulator, the rest overwrite a fresh slot.
// Preserve summation order. Save to slot 0 in-place for FP32, or to a BF16 tensor.
template<int P,bool Low>
__global__ void finalize(float4 *slots,BFGroup<4> *dst,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=slots[i];
    #pragma unroll
    for (int p=1;p<P;++p) {
        float4 b=slots[i+p*n];
        a=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    }
    if constexpr (Low) {
        BFGroup<4> v;
        v.data[0]=__float2bfloat16(a.x);
        v.data[1]=__float2bfloat16(a.y);
        v.data[2]=__float2bfloat16(a.z);
        v.data[3]=__float2bfloat16(a.w);
        dst[i]=v;
    } else slots[i]=a;
}

template<bool Low>
void staged(cublasHandle_t handle,int p,int t,int h,int o,const BF *g,const BF *x,float *slots,BF *dst) {
    const int count=h*o,n=count/4,blocks=(n+255)/256;
    if (p<1 || p>4 || count%8 || reinterpret_cast<uintptr_t>(slots)%16 ||
        (Low && (!dst || reinterpret_cast<uintptr_t>(dst)%16))) exit(3);
    for (int i=0;i<4;++i) {
        int slot=std::max(0,i+p-4);
        weight_grad(handle,g+i*t*o,x+i*t*h,slots+slot*count,t,h,o,i && !slot?1.f:0.f);
    }
    auto a=reinterpret_cast<float4*>(slots);
    auto b=reinterpret_cast<BFGroup<4>*>(dst);
    if (p==1) {
        if constexpr (Low) convert(4,slots,dst,count);
    } else if (p==2) finalize<2,Low><<<blocks,256>>>(a,b,n);
    else if (p==3) finalize<3,Low><<<blocks,256>>>(a,b,n);
    else finalize<4,Low><<<blocks,256>>>(a,b,n);
}
