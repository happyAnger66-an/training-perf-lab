#include "../../02.45-ppu-dw-norm/scripts/bench.cu"

__global__ void finish_clip(const float *partial,float *norm,float *scale,int n) {
    float x=0.f;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) x+=partial[i];
    float sum=reduce_block(x);
    if (!threadIdx.x) {
        float value=sqrtf(sum);
        *norm=value;
        *scale=fminf(1.f,8192.f/(value+1.e-6f));
    }
}

__global__ void scaled_copy(const float4 *src,BFGroup<4> *dst,const float *scale,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=src[i];
    float s=*scale;
    BFGroup<4> b;
    b.data[0]=__float2bfloat16(a.x*s);
    b.data[1]=__float2bfloat16(a.y*s);
    b.data[2]=__float2bfloat16(a.z*s);
    b.data[3]=__float2bfloat16(a.w*s);
    dst[i]=b;
}

extern "C" void clip(int phase,int count,const float *d,BF *dst,float *partial,float *norm,float *scale) {
    if (count%4 || (uintptr_t(d)%16) || (uintptr_t(dst)%8)) exit(3);
    int n=count/4,blocks=std::min(4096,(n+255)/256);
    auto a=reinterpret_cast<const float4*>(d);
    auto b=reinterpret_cast<BFGroup<4>*>(dst);
    if (phase!=2) {
        partial_norm<true,false><<<blocks,256>>>(a,b,partial,n);
        if (phase==0) finish_norm<<<1,256>>>(partial,norm,blocks);
        else finish_clip<<<1,256>>>(partial,norm,scale,blocks);
    }
    if (phase!=0) scaled_copy<<<(n+255)/256,256>>>(a,b,scale,n);
    CUDA(cudaGetLastError());
}
