#include "../../02.34-ppu-cast/scripts/cast.cuh"

static cublasHandle_t handle;
extern "C" int init_handle() {
    BLAS(cublasCreate(&handle));
    int version; BLAS(cublasGetVersion(handle,&version)); return version;
}
extern "C" void close_handle() { BLAS(cublasDestroy(handle)); }

extern "C" void reference(int t,int h,int o,const BF *g,const BF *x,BF *gt,float *d) {
    pack(g,gt,t,o);
    reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt,x,d,h,t);
    CUDA(cudaGetLastError());
}

extern "C" void gemm(int t,int h,int o,const BF *g,const BF *x,float *d) {
    weight_grad(handle,g,x,d,t,h,o,0.f);
}

__device__ float reduce_block(float x) {
    __shared__ float warp_sums[8];
    int lane=threadIdx.x&31;
    #pragma unroll
    for (int delta=16;delta>0;delta/=2)
        x+=__shfl_down_sync(0xffffffff,x,delta);
    if (!lane) warp_sums[threadIdx.x/32]=x;
    __syncthreads();
    if (threadIdx.x<32) {
        x=lane<8?warp_sums[lane]:0.f;
        #pragma unroll
        for (int delta=4;delta>0;delta/=2)
            x+=__shfl_down_sync(0xffffffff,x,delta);
    }
    return x;
}

template<bool Norm,bool Copy>
__global__ void partial_norm(const float4 *src,BFGroup<4> *dst,float *partial,int n) {
    float acc=0.f;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        float4 v=src[i];
        if constexpr (Norm) acc+=(v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w);
        if constexpr (Copy) {
            BFGroup<4> b;
            b.data[0]=__float2bfloat16(v.x/128.f);
            b.data[1]=__float2bfloat16(v.y/128.f);
            b.data[2]=__float2bfloat16(v.z/128.f);
            b.data[3]=__float2bfloat16(v.w/128.f);
            dst[i]=b;
        }
    }
    if constexpr (Norm) {
        float sum=reduce_block(acc);
        if (!threadIdx.x) partial[blockIdx.x]=sum;
    }
}

__global__ void finish_norm(const float *partial,float *out,int n) {
    float x=0.f;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) x+=partial[i];
    float sum=reduce_block(x);
    if (!threadIdx.x) *out=sqrtf(sum);
}

extern "C" void post(int fuse,int count,const float *d,BF *dst,float *partial,float *norm) {
    if (count%4 || (uintptr_t(d)%16) || (uintptr_t(dst)%8)) exit(3);
    int n=count/4,blocks=std::min(4096,(n+255)/256);
    auto a=reinterpret_cast<const float4*>(d);
    auto b=reinterpret_cast<BFGroup<4>*>(dst);
    if (fuse) partial_norm<true,true><<<blocks,256>>>(a,b,partial,n);
    else partial_norm<true,false><<<blocks,256>>>(a,b,partial,n);
    finish_norm<<<1,256>>>(partial,norm,blocks);
    if (!fuse) partial_norm<false,true><<<blocks,256>>>(a,b,partial,n);
    CUDA(cudaGetLastError());
}
