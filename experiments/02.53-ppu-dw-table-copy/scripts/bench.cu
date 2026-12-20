#include "../../02.51-ppu-dw-global-clip/scripts/bench.cu"

struct Addresses {
    const float4 *src[64];
    BFGroup<4> *dst[64];
};
static_assert(sizeof(Addresses)==1024);

template<int N>
__device__ void write_chunk(const float4 *src,BFGroup<4> *dst,const float *scale) {
    int first=blockIdx.x*blockDim.x*N+threadIdx.x;
    float s=*scale;
    float4 values[N];
    #pragma unroll
    for (int j=0;j<N;++j) values[j]=src[first+j*blockDim.x];
    #pragma unroll
    for (int j=0;j<N;++j) {
        float4 v=values[j];
        BFGroup<4> b;
        b.data[0]=__float2bfloat16(v.x*s);
        b.data[1]=__float2bfloat16(v.y*s);
        b.data[2]=__float2bfloat16(v.z*s);
        b.data[3]=__float2bfloat16(v.w*s);
        dst[first+j*blockDim.x]=b;
    }
}

template<int N>
__global__ void unrolled_copy(const float4 *const *src,BFGroup<4> *const *dst,const float *scale) {
    write_chunk<N>(src[blockIdx.y],dst[blockIdx.y],scale);
}

__global__ void argument_copy(Addresses addresses,const float *scale) {
    write_chunk<1>(addresses.src[blockIdx.y],addresses.dst[blockIdx.y],scale);
}

extern "C" void variant(int v,const Addresses *host,int p,int per,
                        const float4 *const *src,BFGroup<4> *const *dst,
                        float *partial,float *norm,float *scale) {
    if (p<=0 || p>64 || 4096%p || per%4096 || per*p!=8192*4096) exit(3);
    table_partial<<<dim3(4096/p,p),256>>>(src,partial,per/4);
    finish_clip<<<1,256>>>(partial,norm,scale,4096);
    if (v==0) table_copy<<<dim3(per/1024,p),256>>>(src,dst,scale,per/4);
    else if (v==1) argument_copy<<<dim3(per/1024,p),256>>>(*host,scale);
    else if (v==2) unrolled_copy<2><<<dim3(per/2048,p),256>>>(src,dst,scale);
    else if (v==4) unrolled_copy<4><<<dim3(per/4096,p),256>>>(src,dst,scale);
    else if (v==3) unrolled_copy<1><<<dim3(per/1024,p),256>>>(src,dst,scale);
    else exit(3);
    CUDA(cudaGetLastError());
}
