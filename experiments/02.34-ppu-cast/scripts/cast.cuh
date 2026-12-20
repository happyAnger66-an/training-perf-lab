#pragma once
#include "../../02.32-ppu-dw-rounding/scripts/accuracy.cuh"
#include <cstring>

// The harness only passes contiguous, aligned tensors with no partial vector.
template<int N> struct alignas(N*2) BFGroup { BF data[N]; };
template<int N>
__global__ void cast_group(const float4 *src,BFGroup<N> *dst,int vectors) {
    static_assert(N==4 || N==8);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=vectors) return;
    BFGroup<N> out;
    #pragma unroll
    for (int j=0;j<N/4;++j) {
        float4 v=src[i*(N/4)+j];
        out.data[4*j]=__float2bfloat16(v.x);
        out.data[4*j+1]=__float2bfloat16(v.y);
        out.data[4*j+2]=__float2bfloat16(v.z);
        out.data[4*j+3]=__float2bfloat16(v.w);
    }
    dst[i]=out;
}

void convert(int width,const float *src,BF *dst,int n) {
    if (n%8 || reinterpret_cast<uintptr_t>(src)%16 || reinterpret_cast<uintptr_t>(dst)%16) exit(3);
    int vectors=n/width,blocks=(vectors+255)/256;
    if (width==1) round_output<<<blocks,256>>>(src,dst,n);
    else if (width==4) cast_group<4><<<blocks,256>>>(reinterpret_cast<const float4*>(src),
                                            reinterpret_cast<BFGroup<4>*>(dst),vectors);
    else if (width==8) cast_group<8><<<blocks,256>>>(reinterpret_cast<const float4*>(src),
                                            reinterpret_cast<BFGroup<8>*>(dst),vectors);
    else exit(3);
}
